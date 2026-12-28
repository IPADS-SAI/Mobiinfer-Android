package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class AdpfPerformanceHintTest {

    private class FakeSession(
        private val throwOnReport: Throwable? = null,
        private val throwOnClose: Throwable? = null,
    ) : AdpfPerformanceHint.HintSessionHandle {
        val reportedDurations = mutableListOf<Long>()
        val preferPowerEfficiencyCalls = mutableListOf<Boolean>()
        var closeCount = 0

        override fun reportActualWorkDuration(actualDurationNanos: Long) {
            throwOnReport?.let { throw it }
            reportedDurations.add(actualDurationNanos)
        }

        override fun setPreferPowerEfficiency(enabled: Boolean) {
            preferPowerEfficiencyCalls.add(enabled)
        }

        override fun close() {
            closeCount++
            throwOnClose?.let { throw it }
        }
    }

    private class FakeBackend(
        override val preferredUpdateRateNanos: Long = 16_000_000L,
        private val sessionFactory: (IntArray, Long) -> AdpfPerformanceHint.HintSessionHandle?,
    ) : AdpfPerformanceHint.HintBackend {
        var createCount = 0
        var lastTids: IntArray = IntArray(0)
        val createdTidHistory = mutableListOf<IntArray>()
        var lastTargetNanos: Long = 0L

        override fun createSession(
            tids: IntArray,
            targetWorkDurationNanos: Long,
        ): AdpfPerformanceHint.HintSessionHandle? {
            createCount++
            lastTids = tids.copyOf()
            createdTidHistory.add(tids.copyOf())
            lastTargetNanos = targetWorkDurationNanos
            return sessionFactory(tids, targetWorkDurationNanos)
        }
    }

    @Test
    fun noOpWhenBelowApi31OrBackendUnavailable() {
        var backendInvoked = false
        val belowApi31 = AdpfPerformanceHint(
            sdkIntProvider = { 30 },
            backendFactory = {
                backendInvoked = true
                null
            },
            tidProvider = { intArrayOf(42) },
            logWarn = { _, _ -> },
        )
        assertFalse(belowApi31.beginInference())
        assertFalse(belowApi31.isSessionActive)
        assertFalse("Backend factory must never be touched below API 31", backendInvoked)
        belowApi31.onInferenceProgress()
        belowApi31.endInference()
        belowApi31.close()

        var factoryCalls = 0
        val nullBackend = AdpfPerformanceHint(
            sdkIntProvider = { 35 },
            backendFactory = {
                factoryCalls++
                null
            },
            tidProvider = { intArrayOf(42) },
            logWarn = { _, _ -> },
        )
        assertFalse(nullBackend.beginInference())
        assertFalse(nullBackend.beginInference())
        assertEquals("Unavailable backend should be cached after first resolution", 1, factoryCalls)
        assertFalse(nullBackend.isSessionActive)
        nullBackend.endInference()
        nullBackend.close()
    }

    @Test
    fun lifecycleIdempotencyAndCleanCloseSemantics() {
        var nowNano = 1_000_000_000L
        val sessions = mutableListOf<FakeSession>()
        val backend = FakeBackend(preferredUpdateRateNanos = 16_000_000L) { _, _ ->
            FakeSession().also { sessions.add(it) }
        }
        val hint = AdpfPerformanceHint(
            sdkIntProvider = { 35 },
            backendFactory = { backend },
            tidProvider = { intArrayOf(1001, 1001, 0, -5, 1002) },
            nanoTimeProvider = { nowNano },
            logWarn = { _, _ -> },
        )

        // End before begin is a safe no-op.
        hint.endInference()
        assertFalse(hint.isSessionActive)

        // Repeated beginInference() is idempotent and opens only one session with sanitized TIDs.
        assertTrue(hint.beginInference())
        assertTrue(hint.beginInference())
        assertTrue(hint.isSessionActive)
        assertEquals(1, backend.createCount)
        assertArrayEquals(intArrayOf(1001, 1002), backend.lastTids)
        assertEquals(AdpfPerformanceHint.DEFAULT_TARGET_WORK_DURATION_NANOS, backend.lastTargetNanos)

        val firstSession = sessions[0]
        assertEquals(listOf(false), firstSession.preferPowerEfficiencyCalls)
        assertEquals(
            listOf(AdpfPerformanceHint.DEFAULT_INITIAL_BOOST_ACTUAL_DURATION_NANOS),
            firstSession.reportedDurations,
        )

        // Rate-limited progress reporting.
        nowNano += 5_000_000L // 5 ms < 16 ms -> skipped
        hint.onInferenceProgress()
        assertEquals(1, firstSession.reportedDurations.size)

        nowNano += 20_000_000L // 25 ms total >= 16 ms -> reported
        hint.onInferenceProgress()
        assertEquals(2, firstSession.reportedDurations.size)
        assertEquals(25_000_000L, firstSession.reportedDurations[1])

        // Repeated endInference() closes the active session exactly once.
        hint.endInference()
        hint.endInference()
        assertFalse(hint.isSessionActive)
        assertEquals(1, firstSession.closeCount)

        // Progress after endInference() is ignored.
        nowNano += 50_000_000L
        hint.onInferenceProgress()
        assertEquals(2, firstSession.reportedDurations.size)

        // A second turn opens a fresh session cleanly, and close() tears it down permanently.
        assertTrue(hint.beginInference())
        assertEquals(2, backend.createCount)
        val secondSession = sessions[1]
        assertTrue(hint.isSessionActive)

        hint.close()
        hint.close()
        assertFalse(hint.isSessionActive)
        assertEquals(1, secondSession.closeCount)

        // Post-close beginInference() is permanently a no-op.
        assertFalse(hint.beginInference())
        assertEquals(2, backend.createCount)
    }

    @Test
    fun discoverInferenceTidsFiltersMatchingProcCommAndEnforcesCapAndFallback() {
        val root = Files.createTempDirectory("adpf-proc-task").toFile()
        try {
            fun writeTask(name: String, comm: String?) {
                val dir = File(root, name).apply { mkdirs() }
                if (comm != null) {
                    File(dir, "comm").writeText(comm, Charsets.UTF_8)
                }
            }
            writeTask("100", "DefaultDispatcher\n")
            writeTask("201", "mobiinfer-infer\n")
            writeTask("202", "RenderThread\n")
            writeTask("203", "  mobiinfer-infer \n")
            writeTask("204", null) // missing comm file (simulates exited thread)
            writeTask("not-a-tid", "mobiinfer-infer\n")

            val tids = AdpfPerformanceHint.discoverInferenceTids(
                callerTid = 100,
                taskDir = root,
                targetThreadName = AdpfPerformanceHint.DEFAULT_INFERENCE_THREAD_NAME,
                maxTids = 8,
            )
            assertEquals(100, tids[0])
            assertEquals(setOf(100, 201, 203), tids.toSet())
            assertEquals(3, tids.size)

            // Bounded cap respected even when many matching threads exist.
            for (i in 300..320) {
                writeTask(i.toString(), "mobiinfer-infer\n")
            }
            val capped = AdpfPerformanceHint.discoverInferenceTids(
                callerTid = 100,
                taskDir = root,
                maxTids = 8,
            )
            assertEquals(8, capped.size)
            assertEquals(100, capped[0])

            // Missing/unreadable /proc task directory cleanly falls back to [callerTid].
            val fallback = AdpfPerformanceHint.discoverInferenceTids(
                callerTid = 777,
                taskDir = File(root, "does-not-exist"),
            )
            assertArrayEquals(intArrayOf(777), fallback)
        } finally {
            root.deleteRecursively()
        }

        // If multi-TID createSession fails (e.g., stale worker TID), retries once with fallback caller TID.
        val session = FakeSession()
        val backend = FakeBackend { tids, _ ->
            if (tids.size > 1) throw IllegalArgumentException("stale tid") else session
        }
        val hint = AdpfPerformanceHint(
            sdkIntProvider = { 35 },
            backendFactory = { backend },
            tidProvider = { intArrayOf(100, 201) },
            fallbackTidProvider = { 100 },
            logWarn = { _, _ -> },
        )
        assertTrue(hint.beginInference())
        assertEquals(2, backend.createCount)
        assertArrayEquals(intArrayOf(100, 201), backend.createdTidHistory[0])
        assertArrayEquals(intArrayOf(100), backend.createdTidHistory[1])
        hint.close()
        assertEquals(1, session.closeCount)
    }

    @Test
    fun concurrentEndOrCloseNeverOverlapsInFlightReportActualWorkDuration() {
        val enteredReport = CountDownLatch(1)
        val allowReportFinish = CountDownLatch(1)
        val reportAfterClose = AtomicBoolean(false)
        val closeDuringReport = AtomicBoolean(false)
        val inReportCount = AtomicInteger(0)
        val closedFlag = AtomicBoolean(false)
        val closeCalls = AtomicInteger(0)
        val reportCalls = AtomicInteger(0)

        val blockingSession = object : AdpfPerformanceHint.HintSessionHandle {
            override fun reportActualWorkDuration(actualDurationNanos: Long) {
                val n = reportCalls.incrementAndGet()
                if (closedFlag.get()) {
                    reportAfterClose.set(true)
                }
                inReportCount.incrementAndGet()
                try {
                    if (n == 2) {
                        // Second report comes from onInferenceProgress(); hold it open while endInference() runs.
                        enteredReport.countDown()
                        assertTrue(allowReportFinish.await(5, TimeUnit.SECONDS))
                    }
                } finally {
                    inReportCount.decrementAndGet()
                }
            }

            override fun close() {
                if (inReportCount.get() > 0) {
                    closeDuringReport.set(true)
                }
                closedFlag.set(true)
                closeCalls.incrementAndGet()
            }
        }

        var nowNano = 1_000_000_000L
        val hint = AdpfPerformanceHint(
            sdkIntProvider = { 35 },
            backendFactory = { FakeBackend { _, _ -> blockingSession } },
            tidProvider = { intArrayOf(50) },
            nanoTimeProvider = { nowNano },
            logWarn = { _, _ -> },
        )
        assertTrue(hint.beginInference())
        nowNano += 50_000_000L

        val reporterThread = Thread {
            hint.onInferenceProgress()
        }
        reporterThread.start()
        assertTrue("Reporter should enter reportActualWorkDuration", enteredReport.await(5, TimeUnit.SECONDS))

        // Calling endInference() and close() while reportActualWorkDuration is in flight
        // must NOT close the native session until the reporter exits.
        hint.endInference()
        hint.close()
        assertEquals("close() must be deferred while report is in flight", 0, closeCalls.get())
        assertFalse(closeDuringReport.get())

        allowReportFinish.countDown()
        reporterThread.join(5_000)
        assertFalse(reporterThread.isAlive)

        assertEquals("Session must be closed exactly once after last reporter exits", 1, closeCalls.get())
        assertFalse("close() must never overlap reportActualWorkDuration()", closeDuringReport.get())
        assertFalse("reportActualWorkDuration() must never run after close()", reportAfterClose.get())
    }

    @Test
    fun swallowsOemPlatformErrorsButNeverSwallowsCancellationException() {
        val warnings = mutableListOf<String>()
        val failingBackend = FakeBackend { _, _ ->
            throw SecurityException("OEM denied ADPF hint session")
        }
        val safeHint = AdpfPerformanceHint(
            sdkIntProvider = { 34 },
            backendFactory = { failingBackend },
            tidProvider = { intArrayOf(7) },
            logWarn = { msg, _ -> warnings.add(msg) },
        )
        assertFalse(safeHint.beginInference())
        assertFalse(safeHint.isSessionActive)
        assertTrue(warnings.isNotEmpty())
        safeHint.close()

        // Report/close exceptions from an active OEM session must never crash caller.
        val flakySession = FakeSession(
            throwOnReport = IllegalStateException("HAL died"),
            throwOnClose = RuntimeException("close failed"),
        )
        val flakyHint = AdpfPerformanceHint(
            sdkIntProvider = { 35 },
            backendFactory = { FakeBackend { _, _ -> flakySession } },
            tidProvider = { intArrayOf(9) },
            logWarn = { _, _ -> },
        )
        assertTrue(flakyHint.beginInference())
        flakyHint.close()
        assertEquals(1, flakySession.closeCount)

        // CancellationException MUST propagate without being swallowed.
        val cancellingHint = AdpfPerformanceHint(
            sdkIntProvider = { 35 },
            backendFactory = {
                FakeBackend { _, _ -> throw CancellationException("cancelled") }
            },
            tidProvider = { intArrayOf(11) },
            logWarn = { _, _ -> },
        )
        var caughtCancellation = false
        try {
            cancellingHint.beginInference()
        } catch (_: CancellationException) {
            caughtCancellation = true
        }
        assertTrue("CancellationException must never be swallowed", caughtCancellation)

        // CancellationException during initial priming must still close the unpublished session and rethrow.
        val cancelledSession = FakeSession(throwOnReport = CancellationException("cancelled-prime"))
        val primeCancelHint = AdpfPerformanceHint(
            sdkIntProvider = { 35 },
            backendFactory = { FakeBackend { _, _ -> cancelledSession } },
            tidProvider = { intArrayOf(12) },
            logWarn = { _, _ -> },
        )
        var caughtPrimeCancel = false
        try {
            primeCancelHint.beginInference()
        } catch (_: CancellationException) {
            caughtPrimeCancel = true
        }
        assertTrue("CancellationException during priming must propagate", caughtPrimeCancel)
        assertEquals("Unpublished session must be closed on cancellation", 1, cancelledSession.closeCount)
        assertFalse(primeCancelHint.isSessionActive)
    }
}
