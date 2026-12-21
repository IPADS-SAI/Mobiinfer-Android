package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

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
        var lastTargetNanos: Long = 0L

        override fun createSession(
            tids: IntArray,
            targetWorkDurationNanos: Long,
        ): AdpfPerformanceHint.HintSessionHandle? {
            createCount++
            lastTids = tids.copyOf()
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
    }
}
