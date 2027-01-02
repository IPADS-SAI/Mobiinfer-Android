package com.mobiinfer.demo

import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.async
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import java.util.concurrent.Callable
import java.util.concurrent.CountDownLatch
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CyclicBarrier
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class CameraAdaptiveFpsAndWarmPoolTest {
    @Test
    fun activeMotionUsesOneSecondCadence() {
        val gate = CameraAdaptiveFpsGate()
        val frame = ByteArray(256)
        assertTrue(gate.shouldSubmitFrame(frame, 0L))
        frame.fill(64)
        assertFalse(gate.shouldSubmitFrame(frame, 999L))
        frame.fill(0)
        assertTrue(gate.shouldSubmitFrame(frame, 1_000L))
        frame.fill(64)
        assertFalse(gate.shouldSubmitFrame(frame, 1_999L))
        frame.fill(0)
        assertTrue(gate.shouldSubmitFrame(frame, 2_000L))
        assertEquals(CameraAdaptiveFpsGate.Stats(1_000L, 0, false, 3L, 2L), gate.snapshot())
    }

    @Test
    fun threeStaticComparisonsStepDownAndRespectExactCadence() {
        val gate = CameraAdaptiveFpsGate()
        val frame = ByteArray(256)
        assertTrue(gate.shouldSubmitFrame(frame, 0L))
        assertTrue(gate.shouldSubmitFrame(frame, 1_000L))
        assertTrue(gate.shouldSubmitFrame(frame, 2_000L))
        assertEquals(1_000L, gate.snapshot().intervalMs)
        assertFalse(gate.shouldSubmitFrame(frame, 3_000L))
        assertEquals(3_000L, gate.snapshot().intervalMs)
        assertFalse(gate.shouldSubmitFrame(frame, 4_999L))
        assertTrue(gate.shouldSubmitFrame(frame, 5_000L))
        assertFalse(gate.shouldSubmitFrame(frame, 7_999L))
        assertTrue(gate.shouldSubmitFrame(frame, 8_000L))
    }

    @Test
    fun localizedMotionWakesAtTheBlockThresholdEvenWhenWholeFrameIsStatic() {
        val gate = CameraAdaptiveFpsGate()
        val frame = ByteArray(256)
        primeStatic(gate, frame)

        for (row in 0 until 4) frame.fill(12, row * 16, row * 16 + 4)
        assertTrue(gate.shouldSubmitFrame(frame, 301L))
        assertEquals(1_000L, gate.snapshot().intervalMs)
        assertEquals(0, gate.snapshot().staticStreak)
        frame.fill(0)
        assertFalse(gate.shouldSubmitFrame(frame, 1_300L))
        frame.fill(64)
        assertTrue(gate.shouldSubmitFrame(frame, 1_301L))
    }

    @Test
    fun globalMotionWakesAtTheMeanThresholdAndRestartsStaticStreak() {
        val gate = CameraAdaptiveFpsGate()
        val frame = ByteArray(256)
        primeStatic(gate, frame)
        frame.fill(4)
        assertTrue(gate.shouldSubmitFrame(frame, 301L))
        assertEquals(0, gate.snapshot().staticStreak)

        assertFalse(gate.shouldSubmitFrame(frame, 302L))
        assertFalse(gate.shouldSubmitFrame(frame, 303L))
        frame.fill(8)
        assertFalse(gate.shouldSubmitFrame(frame, 304L))
        assertEquals(CameraAdaptiveFpsGate.Stats(1_000L, 0, false, 2L, 6L), gate.snapshot())
    }

    @Test
    fun forceCoalescesRequestsAndWaitsForAFreshSample() {
        val gate = CameraAdaptiveFpsGate()
        val frame = ByteArray(256)
        primeStatic(gate, frame)
        gate.forceNextFrame()
        gate.forceNextFrame()
        assertEquals(1_000L, gate.snapshot().intervalMs)
        assertFalse(gate.shouldSubmitFrame(frame, 300L))
        assertFalse(gate.shouldSubmitFrame(frame, 299L))
        assertTrue(gate.snapshot().forcePending)
        assertTrue(gate.shouldSubmitFrame(frame, 301L))
        assertEquals(CameraAdaptiveFpsGate.Stats(1_000L, 0, false, 2L, 3L), gate.snapshot())
        assertFalse(gate.shouldSubmitFrame(frame, 302L))
    }

    @Test
    fun forceBypassesBothSamplingIntervalsAndSurvivesThermalRejection() {
        val gate = CameraAdaptiveFpsGate.forLiveVideo()
        val frame = ByteArray(256)
        assertTrue(gate.shouldSubmitFrame(frame, 1_000L))
        assertFalse(gate.isSampleDue(10L, 200L))
        assertFalse(gate.isSampleDue(10L, 250L))

        gate.forceNextFrame()
        assertTrue(gate.isSampleDue(10L, 200L))
        assertTrue(gate.isSampleDue(10L, 250L))
        assertFalse(gate.shouldSubmitFrame(frame, 1_010L, thermalLevel = 4))
        assertTrue(gate.snapshot().forcePending)
        assertFalse(gate.isSampleDue(10L, 200L))
        assertFalse(gate.isSampleDue(10L, 250L))

        assertTrue(gate.isSampleDue(250L, 250L))
        assertTrue(gate.shouldSubmitFrame(frame, 1_260L, thermalLevel = 3))
        assertFalse(gate.snapshot().forcePending)
        assertFalse(gate.isSampleDue(10L, 200L))
    }

    @Test
    fun thermalLevelFourLimitsMovingAndForcedFramesToThreeSeconds() {
        val gate = CameraAdaptiveFpsGate()
        val frame = ByteArray(256)
        assertTrue(gate.shouldSubmitFrame(frame, 0L, thermalLevel = 4))
        frame.fill(32)
        assertFalse(gate.shouldSubmitFrame(frame, 1_000L, thermalLevel = 4))
        gate.forceNextFrame()
        frame.fill(64)
        assertFalse(gate.shouldSubmitFrame(frame, 2_999L, thermalLevel = 5))
        assertEquals(3_000L, gate.snapshot().intervalMs)
        frame.fill(96)
        assertTrue(gate.shouldSubmitFrame(frame, 3_000L, thermalLevel = 4))
        frame.fill(128.toByte())
        assertTrue(gate.shouldSubmitFrame(frame, 4_000L, thermalLevel = 3))
        assertEquals(1_000L, gate.snapshot().intervalMs)
    }

    @Test
    fun reusedInputBufferKeepsAnIndependentUnsignedBaseline() {
        val gate = CameraAdaptiveFpsGate()
        val frame = ByteArray(256) { 127 }
        assertTrue(gate.shouldSubmitFrame(frame, 0L))
        frame.fill(128.toByte())
        assertFalse(gate.shouldSubmitFrame(frame, 100L))
        assertEquals(1, gate.snapshot().staticStreak)
        frame.fill(140.toByte())
        assertFalse(gate.shouldSubmitFrame(frame, 200L))
        assertEquals(0, gate.snapshot().staticStreak)
        frame.fill(141.toByte())
        assertFalse(gate.shouldSubmitFrame(frame, 300L))
        assertEquals(1, gate.snapshot().staticStreak)
    }

    @Test
    fun resetClearsCadenceTimestampTelemetryAndPendingForce() {
        val gate = CameraAdaptiveFpsGate()
        val frame = ByteArray(256)
        primeStatic(gate, frame)
        gate.forceNextFrame()
        gate.reset()
        assertEquals(CameraAdaptiveFpsGate.Stats(1_000L, 0, false, 0L, 0L), gate.snapshot())
        assertThrows(IllegalArgumentException::class.java) {
            gate.shouldSubmitFrame(ByteArray(255), 0L)
        }
        assertThrows(IllegalArgumentException::class.java) {
            gate.shouldSubmitFrame(frame, -1L)
        }
        assertTrue(gate.shouldSubmitFrame(frame, 0L))
        assertFalse(gate.shouldSubmitFrame(frame, 1L))
        assertEquals(1, gate.snapshot().staticStreak)
    }

    @Test
    fun rejectsAdmissionBelowFloorInBackgroundWhileHotOrForAnyKeyMismatch() {
        val h = PoolHarness()
        assertFalse(h.offer(memAvailableMiB = 1_199L))
        assertFalse(h.offer(thermalLevel = 4))
        for (key in changedKeys()) assertFalse(h.offer(key))
        h.pool.onAppBackground()
        assertFalse(h.offer())
        h.pool.onAppForeground()
        h.pool.onConfigChanged(null)
        assertFalse(h.offer())
        assertTrue(h.scheduler.timers.isEmpty())
        assertTrue(h.evicted.isEmpty())
    }

    @Test
    fun firstForegroundHangupParksAndNextCallHitsUntilLastActivityStops() {
        val scheduler = FakeScheduler()
        val evicted = mutableListOf<Any>()
        val logs = mutableListOf<String>()
        val pool = OmniWarmSessionPool<Any>(scheduler, { scheduler.nowMs }, { evicted.add(it) }, log = { logs.add(it) })
        val tracker = ImageIdleReleaseController.ProcessForegroundTracker(
            onProcessForeground = pool::onAppForeground,
            onProcessBackground = pool::onAppBackground,
        )
        val engine = Any()
        pool.onConfigChanged(DEFAULT_KEY)
        assertFalse(pool.offer(engine, DEFAULT_KEY, 8_235L, 0))

        tracker.onActivityStarted()
        assertTrue(pool.offer(engine, DEFAULT_KEY, 8_235L, 0))
        assertTrue(logs.last().startsWith("park accepted availableMiB=8235"))
        assertSame(engine, pool.acquireMatching(DEFAULT_KEY))
        assertTrue(logs.last().startsWith("hit "))

        assertTrue(pool.offer(engine, DEFAULT_KEY, 8_235L, 0))
        tracker.onActivityStopped(isChangingConfigurations = false)
        assertEquals(listOf(engine), evicted)
        assertNull(pool.acquireMatching(DEFAULT_KEY))
        assertFalse(pool.offer(Any(), DEFAULT_KEY, 8_235L, 0))
        assertEquals("park rejected reason=background availableMiB=8235", logs.last())

        tracker.onActivityStarted()
        assertTrue(pool.offer(Any(), DEFAULT_KEY, 8_235L, 0))
    }

    @Test
    fun acquisitionConsumesHandleAndCancelsTimerEvenIfCallbackWasAlreadyDispatched() {
        val h = PoolHarness()
        assertTrue(h.offer(thermalLevel = 3))
        val timer = h.scheduler.timers.single()
        assertEquals(60_000L, timer.deadlineMs)
        h.scheduler.advanceTo(59_999L)
        assertSame(h.handle, h.pool.acquireMatching(h.key))
        assertTrue(timer.cancelled)
        assertNull(h.pool.acquireMatching(h.key))

        h.scheduler.advanceTo(60_000L)
        timer.task()
        h.pool.onAppBackground()
        h.pool.reclaimForLlm()
        assertTrue(h.evicted.isEmpty())
    }

    @Test
    fun simultaneousAcquiresTransferOwnershipToOnlyOneCall() {
        val h = PoolHarness()
        assertTrue(h.offer())
        val results = race(List(4) { { h.pool.acquireMatching(h.key) } })
        assertEquals(listOf(h.handle), results.filterNotNull())
        assertTrue(h.scheduler.timers.single().cancelled)
        assertTrue(h.evicted.isEmpty())
    }

    @Test
    fun failedTimerRegistrationLeavesOwnershipWithTheCaller() {
        val h = PoolHarness()
        assertTrue(h.offer())
        val failure = IllegalStateException("scheduler unavailable")
        h.scheduler.registrationFailure = failure
        assertSame(failure, assertThrows(IllegalStateException::class.java) { h.offer(handle = Any()) })
        assertSame(h.handle, h.pool.acquireMatching(h.key))
        assertTrue(h.evicted.isEmpty())
    }

    @Test
    fun configChangesAndMismatchedAcquiresDisposeTheOldSessionOnce() {
        for (changedKey in changedKeys()) {
            for (updateConfigFirst in listOf(true, false)) {
                val h = PoolHarness()
                assertTrue(h.offer())
                h.pool.onConfigChanged(h.key)
                assertTrue(h.evicted.isEmpty())
                if (updateConfigFirst) h.pool.onConfigChanged(changedKey)
                assertNull(h.pool.acquireMatching(changedKey))
                h.scheduler.timers.single().task()
                h.pool.evictAll()
                assertEquals(listOf(h.handle), h.evicted)
            }
        }
    }

    @Test
    fun ttlExpiresAtTheBoundaryEvenIfTheSchedulerIsDelayed() {
        for (runTimer in listOf(true, false)) {
            val h = PoolHarness()
            assertTrue(h.offer())
            h.scheduler.advanceTo(59_999L)
            assertTrue(h.evicted.isEmpty())
            if (runTimer) h.scheduler.advanceTo(60_000L) else h.scheduler.nowMs = 60_000L
            assertNull(h.pool.acquireMatching(h.key))
            h.scheduler.timers.single().task()
            assertEquals(listOf(h.handle), h.evicted)
            assertTrue(h.scheduler.timers.single().cancelled)
        }
    }

    @Test
    fun residentFloorAndThermalEventsBlockAdmissionUntilCool() {
        val h = PoolHarness()
        assertTrue(h.offer())
        h.pool.onMemoryAvailable(1_200L)
        h.pool.onThermalLevelChanged(3)
        assertTrue(h.evicted.isEmpty())
        h.pool.onMemoryAvailable(1_199L)
        assertEquals(listOf(h.handle), h.evicted)
        val next = Any()
        assertTrue(h.offer(handle = next))
        h.pool.onThermalLevelChanged(4)
        assertEquals(listOf(h.handle, next), h.evicted)
        assertFalse(h.offer(handle = Any(), thermalLevel = 3))
        h.pool.onThermalLevelChanged(3)
        val third = Any()
        assertTrue(h.offer(handle = third))
        assertSame(third, h.pool.acquireMatching(h.key))
    }

    @Test
    fun replacingAnEntryDisposesItAndItsStaleTimerCannotAffectTheReplacement() {
        val h = PoolHarness()
        val next = Any()
        assertTrue(h.offer())
        h.scheduler.advanceTo(5_000L)
        assertTrue(h.offer(handle = next))
        assertEquals(listOf(h.handle), h.evicted)
        val oldTimer = h.scheduler.timers.first()
        assertTrue(oldTimer.cancelled)
        h.scheduler.advanceTo(60_000L)
        oldTimer.task()
        assertSame(next, h.pool.acquireMatching(h.key))
        assertEquals(listOf(h.handle), h.evicted)
    }

    @Test
    fun everyEvictionTriggerWinsExactlyOnceUnderConcurrentCalls() {
        val triggers: List<(PoolHarness) -> Unit> = listOf(
            { it.scheduler.timers.single().task() },
            { it.pool.onAppBackground() },
            { it.pool.onLowMemory() },
            { it.pool.onTrimMemory() },
            { it.pool.onMemoryAvailable(1_199L) },
            { it.pool.onThermalLevelChanged(4) },
            { it.pool.onConfigChanged(null) },
            { it.pool.reclaimForLlm() },
            { it.pool.evictAll() },
        )
        for (trigger in triggers) {
            val h = PoolHarness()
            assertTrue(h.offer())
            h.scheduler.nowMs = 60_000L
            race(List(4) { { trigger(h) } })
            assertEquals(listOf(h.handle), h.evicted)
            assertTrue(h.scheduler.timers.single().cancelled)
            assertNull(h.pool.acquireMatching(h.key))
        }
    }

    @Test
    fun racingAcquiresAndExpiryOrLifecycleEvictionHaveOneOwner() {
        for (expiryDue in listOf(false, true)) {
            repeat(12) {
                val h = PoolHarness()
                assertTrue(h.offer())
                h.scheduler.nowMs = if (expiryDue) 60_000L else 59_999L
                val results = race(
                    listOf(
                        { h.pool.acquireMatching(h.key) },
                        { h.pool.acquireMatching(h.key) },
                        {
                            if (expiryDue) h.scheduler.timers.single().task() else h.pool.onAppBackground()
                            null
                        },
                        {
                            h.pool.reclaimForLlm()
                            null
                        },
                    ),
                )
                val acquired = results.filterNotNull()
                if (expiryDue) assertTrue(acquired.isEmpty())
                assertEquals(listOf(h.handle), acquired + h.evicted)
                assertTrue(h.scheduler.timers.single().cancelled)
            }
        }
    }

    @Test
    fun evictionCallbackAllowsAnotherThreadToReenterThePool() {
        val executor = Executors.newSingleThreadExecutor()
        try {
            lateinit var h: PoolHarness
            h = PoolHarness {
                val result = executor.submit(Callable {
                    h.pool.evictAll()
                    h.pool.acquireMatching(h.key)
                })
                assertNull(result.get(5L, TimeUnit.SECONDS))
            }
            assertTrue(h.offer())
            h.pool.evictAll()
            assertEquals(listOf(h.handle), h.evicted)
        } finally {
            executor.shutdownNow()
        }
    }

    @Test
    fun lifecycleEvictionReturnsWhileCloseRunsAndAdmissionWaitsForDisposal() = runBlocking {
        val worker = Executors.newSingleThreadExecutor()
        val enteredClose = CountDownLatch(1)
        val allowClose = CountDownLatch(1)
        val lifecycleThread = Thread.currentThread()
        val disposal = WarmSessionDisposal(worker)
        val scheduler = FakeScheduler()
        val pool = OmniWarmSessionPool<Any>(scheduler, { scheduler.nowMs }, {
            disposal.enqueue {
                assertTrue(Thread.currentThread() !== lifecycleThread)
                enteredClose.countDown()
                assertTrue(allowClose.await(5, TimeUnit.SECONDS))
            }
        })
        try {
            pool.onAppForeground()
            pool.onConfigChanged(DEFAULT_KEY)
            assertTrue(pool.offer(Any(), DEFAULT_KEY, 1_200, 0))
            pool.onAppBackground()
            assertTrue(enteredClose.await(5, TimeUnit.SECONDS))
            assertNull(pool.acquireMatching(DEFAULT_KEY))

            val admission = async(start = CoroutineStart.UNDISPATCHED) { disposal.await() }
            assertFalse(admission.isCompleted)
            allowClose.countDown()
            withTimeout(5_000L) { admission.await() }
        } finally {
            allowClose.countDown()
            worker.shutdownNow()
        }
    }

    @Test
    fun routineCaptureCannotClaimAFrameReservedForQuickPrompt() {
        val slot = CameraCaptureSlot()
        slot.frameReady()
        assertTrue(slot.claim(null))

        val prompt = checkNotNull(slot.reserveForced())
        slot.frameReady()
        assertFalse(slot.clearRoutineSlot())
        assertFalse(slot.claim(prompt))
        slot.finishCapture()
        assertFalse(slot.claim(null))
        assertFalse(slot.claim(Any()))
        assertTrue(slot.claim(prompt))
        slot.finishCapture()
        slot.releaseForced(prompt)

        val nextPrompt = checkNotNull(slot.reserveForced())
        slot.frameReady()
        slot.releaseForced(prompt)
        assertTrue(slot.claim(nextPrompt))
        slot.finishCapture()
        slot.reset()
        assertFalse(slot.claim(nextPrompt))
        slot.frameReady()
        assertTrue(slot.claim(null))
    }

    @Test
    fun bargeInHintRefreshesAtExpiryAndIgnoresCancelledCallbacks() {
        var now = 20L
        var refreshes = 0
        val scheduled = linkedMapOf<Runnable, Long>()
        val hint = BargeInHint(
            { now },
            { task, deadline -> scheduled[task] = deadline },
            { task -> scheduled.remove(task) },
            { refreshes++ },
        )
        hint.show()
        val first = scheduled.keys.single()
        assertEquals(1_720L, scheduled[first])
        now = 100L
        hint.show()
        val second = scheduled.keys.single()
        assertEquals(1_800L, scheduled[second])
        now = 1_720L
        first.run()
        assertTrue(hint.isVisible())
        assertEquals(0, refreshes)

        now = 1_800L
        second.run()
        assertFalse(hint.isVisible())
        assertEquals(1, refreshes)
        assertTrue(scheduled.isEmpty())

        hint.show()
        val afterTeardown = scheduled.keys.single()
        hint.clear()
        afterTeardown.run()
        assertFalse(hint.isVisible())
        assertEquals(1, refreshes)
        assertTrue(scheduled.isEmpty())
    }

    private fun primeStatic(gate: CameraAdaptiveFpsGate, frame: ByteArray) {
        assertTrue(gate.shouldSubmitFrame(frame, 0L))
        for (time in 100L..300L step 100L) assertFalse(gate.shouldSubmitFrame(frame, time))
        assertEquals(3_000L, gate.snapshot().intervalMs)
    }

    private fun <T> race(tasks: List<() -> T>): List<T> {
        val executor = Executors.newFixedThreadPool(tasks.size)
        val barrier = CyclicBarrier(tasks.size)
        try {
            val pending = tasks.map { task ->
                executor.submit(Callable {
                    barrier.await(5L, TimeUnit.SECONDS)
                    task()
                })
            }
            return pending.map { it.get(5L, TimeUnit.SECONDS) }
        } finally {
            executor.shutdownNow()
        }
    }

    private class FakeScheduler : OmniWarmSessionPool.Scheduler {
        class Timer(val deadlineMs: Long, val task: () -> Unit) : OmniWarmSessionPool.TimerHandle {
            @Volatile var cancelled = false
            override fun cancel() {
                cancelled = true
            }
        }

        @Volatile var nowMs = 0L
        var registrationFailure: Exception? = null
        val timers = mutableListOf<Timer>()

        override fun schedule(delayMs: Long, task: () -> Unit): OmniWarmSessionPool.TimerHandle {
            registrationFailure?.let { throw it }
            return Timer(nowMs + delayMs, task).also(timers::add)
        }

        fun advanceTo(timeMs: Long) {
            nowMs = timeMs
            timers.filter { !it.cancelled && it.deadlineMs <= timeMs }.forEach { it.task() }
        }
    }

    @Test
    fun cameraRecoveryBackoffIsMonotonicAndBounded() {
        val schedule = (0..6).map(OmniVideoCallController::computeCameraRecoveryBackoffMs)
        assertEquals(listOf(1_000L, 2_000L, 4_000L, 6_000L, 10_000L, 10_000L, 10_000L), schedule)
        assertEquals(1_000L, OmniVideoCallController.computeCameraRecoveryBackoffMs(-3))
    }

    private class PoolHarness(onEvict: () -> Unit = {}) {
        val scheduler = FakeScheduler()
        val evicted = CopyOnWriteArrayList<Any>()
        val key = DEFAULT_KEY
        val handle = Any()
        val pool = OmniWarmSessionPool<Any>(scheduler, { scheduler.nowMs }, {
            evicted.add(it)
            onEvict()
        }).apply {
            onConfigChanged(key)
            onAppForeground()
        }

        fun offer(
            key: WarmSessionKey = this.key,
            handle: Any = this.handle,
            memAvailableMiB: Long = 1_200L,
            thermalLevel: Int = 0,
        ): Boolean = pool.offer(handle, key, memAvailableMiB, thermalLevel)
    }

    private companion object {
        val DEFAULT_KEY = WarmSessionKey("model", "voice", duplexMode = true, visionEnabled = true)

        fun changedKeys() = listOf(
            DEFAULT_KEY.copy(modelId = "other-model"),
            DEFAULT_KEY.copy(voicePresetId = "other-voice"),
            DEFAULT_KEY.copy(duplexMode = false),
            DEFAULT_KEY.copy(visionEnabled = false),
        )
    }
}
