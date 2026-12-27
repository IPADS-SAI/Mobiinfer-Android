package com.mobiinfer.demo

import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/** Exercises the production pressure owner boundary without loading a native model. */
class MoePressureLifecycleTest {
    private class RecordingOwner : MoeMemoryPressure.Owner {
        val requests = mutableListOf<MoePressureRequest>()
        override fun onPressureRequested(request: MoePressureRequest) {
            requests += request
        }
    }

    private lateinit var owner: RecordingOwner
    private var epoch = 0L

    @Before
    fun attachOwner() {
        owner = RecordingOwner()
        epoch = MoeMemoryPressure.attach(owner)
    }

    @After
    fun detachOwner() {
        MoeMemoryPressure.detach(owner)
    }

    @Test
    fun reloadDiscardsUnconsumedPressureAndWakesOnlyTheNewOwner() {
        MoeMemoryPressure.onLowMemory()
        assertEquals(1, owner.requests.size)
        val oldOwner = owner
        val previousEpoch = epoch
        owner = RecordingOwner()
        epoch = MoeMemoryPressure.attach(owner)

        assertTrue(epoch > previousEpoch)
        assertNull(MoeMemoryPressure.takeIfCurrent(epoch))
        assertTrue(owner.requests.isEmpty())
        MoeMemoryPressure.onTrimMemory(10)
        assertEquals(1, oldOwner.requests.size)
        assertEquals(1, owner.requests.size)
        assertEquals(epoch, owner.requests.single().epoch)
        assertEquals(MoePressureReason.RUNNING_LOW, MoeMemoryPressure.takeIfCurrent(epoch)?.reason)
        assertNull(MoeMemoryPressure.takeIfCurrent(epoch))
    }

    @Test
    fun failedLoadBeforeAttachInvalidatesTheUnownedQueue() {
        MoeMemoryPressure.detach(owner)
        MoeMemoryPressure.onLowMemory()
        val before = MoeMemoryPressure.snapshot()
        assertNotNull(before.pending)

        // A load can fail while resolving the projector before registering an owner.
        MoeMemoryPressure.detach(RecordingOwner())
        val after = MoeMemoryPressure.snapshot()
        assertTrue(after.epoch > before.epoch)
        assertNull(after.pending)
        assertEquals(before.clearedDuringLifecycle + 1, after.clearedDuringLifecycle)
        assertEquals(before.consumed, after.consumed)
    }

    @Test
    fun lateDetachCannotInvalidateTheReplacementOwner() {
        val old = owner
        owner = RecordingOwner()
        epoch = MoeMemoryPressure.attach(owner)
        MoeMemoryPressure.onLowMemory()
        MoeMemoryPressure.detach(old)
        assertEquals(epoch, MoeMemoryPressure.currentEpoch)
        assertEquals(owner.requests.single(), MoeMemoryPressure.takeIfCurrent(epoch))
        MoeMemoryPressure.onLowMemory()
        assertEquals(2, owner.requests.size)
        assertEquals(epoch, owner.requests.last().epoch)
    }

    @Test
    fun detachDropsPendingAndAttachDiscardsCallbacksReceivedWithoutAContext() {
        MoeMemoryPressure.onLowMemory()
        MoeMemoryPressure.detach(owner)
        assertNull(MoeMemoryPressure.snapshot().pending)
        MoeMemoryPressure.onLowMemory()
        assertEquals(1, owner.requests.size)

        owner = RecordingOwner()
        epoch = MoeMemoryPressure.attach(owner)
        assertTrue(owner.requests.isEmpty())
        assertNull(MoeMemoryPressure.takeIfCurrent(epoch))
        MoeMemoryPressure.onLowMemory()
        assertEquals(epoch, owner.requests.single().epoch)
    }

    @Test
    fun retriedRequestFromDestroyedContextCannotExecute() {
        MoeMemoryPressure.onLowMemory()
        val request = MoeMemoryPressure.takeIfCurrent(epoch)!!
        MoeMemoryPressure.detach(owner)
        owner = RecordingOwner()
        epoch = MoeMemoryPressure.attach(owner)
        val dropped = MoeMemoryPressure.snapshot().staleDropped
        MoeMemoryPressure.requeue(request)

        assertNull(MoeMemoryPressure.takeIfCurrent(epoch))
        assertEquals(dropped + 1, MoeMemoryPressure.snapshot().staleDropped)
        assertTrue(owner.requests.isEmpty())
        MoeMemoryPressure.onLowMemory()
        assertEquals(epoch, MoeMemoryPressure.takeIfCurrent(epoch)?.epoch)
    }

    @Test
    fun backgroundHintIsDeliveredWithoutRequestingMemoryReclamation() {
        val hints = MoeMemoryPressure.backgroundHintCount()
        MoeMemoryPressure.onTrimMemory(20)
        val request = MoeMemoryPressure.takeIfCurrent(epoch)!!
        assertEquals(MoePressureReason.UI_HIDDEN, request.reason)
        assertFalse(request.reason.actionable)
        assertEquals(hints + 1, MoeMemoryPressure.backgroundHintCount())
        assertEquals(request, owner.requests.single())
    }

    @Test
    fun ignoredTrimLevelsDoNotQueueOrWakeTheOwner() {
        val ignored = MoeMemoryPressure.ignoredTrimLevels()
        for (level in intArrayOf(5, 40, 80, -1, Int.MAX_VALUE)) {
            MoeMemoryPressure.onTrimMemory(level)
        }
        assertEquals(ignored + 5, MoeMemoryPressure.ignoredTrimLevels())
        assertTrue(owner.requests.isEmpty())
        assertNull(MoeMemoryPressure.takeIfCurrent(epoch))
    }
}

/**
 * Regression for the production [MemoryPressureController] + [MoeMemoryPressure]
 * handoff boundary: an old-session callback that is still queued when the new
 * session attaches must not act on the new epoch, while the new session must
 * still consume fresh pressure exactly once. No native library or Android
 * runtime is required because every native hook is an injected lambda.
 */
class MoePressureSessionHandoffTest {
    private fun createController(
        ownerDispatcher: kotlinx.coroutines.CoroutineDispatcher,
        ownerScope: kotlinx.coroutines.CoroutineScope,
        watchDispatcher: kotlinx.coroutines.CoroutineDispatcher,
        onStep: (lowMb: Int, highMb: Int, needMb: Int, cooldownMs: Int, requestedAtMs: Long) -> LongArray,
        onNotify: (Long) -> Unit,
        onCancel: () -> Unit,
    ): MemoryPressureController = MemoryPressureController(
        ownerDispatcher = ownerDispatcher,
        ownerScope = ownerScope,
        isNativeLoaded = { true },
        isModelReadyState = { true },
        isElasticResizeEnabled = { false },
        isKvPagedActive = { false },
        loadedContextSize = { 4_096 },
        nativePressureStep = onStep,
        nativePressureNotify = onNotify,
        nativeSetElasticCoResident = {},
        nativePressureHandledAtMs = { 0L },
        nativePressureCancel = onCancel,
        nativeMoeStats = { """{"ready":true}""" },
        watchDispatcher = watchDispatcher,
        readMemAvailableMb = { 4_096 },
        watchPollIntervalMs = 10_000L,
        stepCooldownMs = 1_000,
        retryExtraDelayMs = 0L,
        bgIdleKvOffloadDebounceMs = 10_000L,
        logInfo = {},
        logWarn = { _, _ -> },
        logError = { _, _ -> },
    )

    @Test
    fun busyReplyWaitsForAnotherSafePointWithoutRepeatedNativeWakeups() {
        val dispatcher = Dispatchers.Unconfined
        val scope = CoroutineScope(SupervisorJob() + dispatcher)
        var steps = 0
        var wakes = 0
        val controller = createController(
            dispatcher, scope, dispatcher,
            onStep = { _, _, _, _, _ ->
                ++steps
                // Bound the old immediate-retry loop so a regression fails promptly.
                longArrayOf(0, if (steps < 3) 1 else 0, 0, 0, 0, 0, 0)
            },
            onNotify = { ++wakes },
            onCancel = {},
        )
        try {
            controller.attach()
            MoeMemoryPressure.onLowMemory()
            assertEquals(1, steps)
            assertEquals(1, wakes)
            assertEquals(1, MoeMemoryPressure.snapshot().pending?.attempts)
            runBlocking { controller.consumePendingPressure() }
            assertEquals(2, steps)
            assertEquals(2, MoeMemoryPressure.snapshot().pending?.attempts)
            runBlocking { controller.consumePendingPressure() }
            assertEquals(3, steps)
            assertNull(MoeMemoryPressure.snapshot().pending)
        } finally {
            controller.shutdown()
            scope.cancel()
        }
    }

    @Test
    fun freshEventDuringNativeStepIsConsumedWithoutDuplicateNotification() {
        val dispatcher = Dispatchers.Unconfined
        val scope = CoroutineScope(SupervisorJob() + dispatcher)
        var steps = 0
        var wakes = 0
        val controller = createController(
            dispatcher, scope, dispatcher,
            onStep = { _, _, _, _, _ ->
                if (++steps == 1) MoeMemoryPressure.onLowMemory()
                LongArray(7)
            },
            onNotify = { ++wakes },
            onCancel = {},
        )
        try {
            controller.attach()
            MoeMemoryPressure.onTrimMemory(10)
            assertEquals(2, steps)
            assertEquals(2, wakes)
            assertNull(MoeMemoryPressure.snapshot().pending)
        } finally {
            controller.shutdown()
            scope.cancel()
        }
    }

    @Test
    fun lateShutdownLeavesReplacementNativeNotificationIntact() {
        val dispatcher = Dispatchers.Unconfined
        val scope = CoroutineScope(SupervisorJob() + dispatcher)
        var cancels = 0
        fun controller() = createController(
            dispatcher, scope, dispatcher,
            onStep = { _, _, _, _, _ -> LongArray(7) },
            onNotify = {}, onCancel = { ++cancels },
        )
        val first = controller()
        val second = controller()
        try {
            first.attach()
            second.attach()
            second.onInferenceStarted()
            MoeMemoryPressure.onLowMemory()
            val request = MoeMemoryPressure.snapshot().pending
            assertNotNull(request)
            first.shutdown()
            assertEquals(0, cancels)
            assertEquals(request, MoeMemoryPressure.snapshot().pending)
            second.detach()
            assertEquals(1, cancels)
            assertNull(MoeMemoryPressure.snapshot().pending)
        } finally {
            first.shutdown()
            second.shutdown()
            scope.cancel()
        }
    }

    @Test
    fun oldSessionCallbackAfterHandoffIsIgnoredAndCurrentSessionReleasesOnce() {
        val oldOwnerExec = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
            Thread(r, "t0004-old-owner").apply { isDaemon = true }
        }
        val oldWatchExec = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
            Thread(r, "t0004-old-watch").apply { isDaemon = true }
        }
        val newOwnerExec = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
            Thread(r, "t0004-new-owner").apply { isDaemon = true }
        }
        val newWatchExec = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
            Thread(r, "t0004-new-watch").apply { isDaemon = true }
        }
        val oldDispatcher = oldOwnerExec.asCoroutineDispatcher()
        val oldWatchDispatcher = oldWatchExec.asCoroutineDispatcher()
        val newDispatcher = newOwnerExec.asCoroutineDispatcher()
        val newWatchDispatcher = newWatchExec.asCoroutineDispatcher()
        val oldScope = CoroutineScope(oldDispatcher + SupervisorJob())
        val newScope = CoroutineScope(newDispatcher + SupervisorJob())

        val oldGate = CountDownLatch(1)
        val oldGateEntered = CountDownLatch(1)
        val oldSteps = AtomicInteger(0)
        val oldCancels = AtomicInteger(0)
        val oldNotifies = AtomicInteger(0)
        val newSteps = AtomicInteger(0)
        val newCancels = AtomicInteger(0)
        val newNotifies = AtomicInteger(0)
        val newStepLatch = CountDownLatch(1)
        val newStepRequestedAt = java.util.concurrent.atomic.AtomicLong(-1L)

        var oldCtrl: MemoryPressureController? = null
        var newCtrl: MemoryPressureController? = null
        var oldShutdown = false
        var newShutdown = false
        try {
            // Hold the old session's owner dispatcher so its callback stays in flight.
            oldOwnerExec.submit {
                oldGateEntered.countDown()
                try {
                    oldGate.await(5, TimeUnit.SECONDS)
                } catch (_: InterruptedException) {
                }
            }
            assertTrue("old dispatcher should start blocked", oldGateEntered.await(5, TimeUnit.SECONDS))

            val oldSession = createController(
                ownerDispatcher = oldDispatcher,
                ownerScope = oldScope,
                watchDispatcher = oldWatchDispatcher,
                onStep = { _, _, _, _, _ ->
                    oldSteps.incrementAndGet()
                    longArrayOf(1L, 0L, 64L * 1024 * 1024, 128L, 128L, 256L, 3L, 0L, 0L, 3L)
                },
                onNotify = { oldNotifies.incrementAndGet() },
                onCancel = { oldCancels.incrementAndGet() },
            )
            oldCtrl = oldSession
            oldSession.attach()
            val oldEpoch = MoeMemoryPressure.currentEpoch

            MoeMemoryPressure.onLowMemory()
            val staleRequest = MoeMemoryPressure.snapshot().pending
            assertNotNull("old session should have a pending request", staleRequest)
            assertEquals(oldEpoch, staleRequest!!.epoch)
            assertEquals(1, oldNotifies.get())
            assertEquals(0, oldSteps.get())

            val beforeHandoff = MoeMemoryPressure.snapshot()
            oldShutdown = true
            oldSession.shutdown()
            assertEquals("old session releases pressure resources exactly once", 1, oldCancels.get())
            assertEquals(
                "old pending request is dropped during lifecycle handoff",
                beforeHandoff.clearedDuringLifecycle + 1,
                MoeMemoryPressure.snapshot().clearedDuringLifecycle,
            )
            assertNull(MoeMemoryPressure.snapshot().pending)

            val newSession = createController(
                ownerDispatcher = newDispatcher,
                ownerScope = newScope,
                watchDispatcher = newWatchDispatcher,
                onStep = { _, _, _, _, requestedAtMs ->
                    newSteps.incrementAndGet()
                    newStepRequestedAt.set(requestedAtMs)
                    newStepLatch.countDown()
                    longArrayOf(1L, 0L, 64L * 1024 * 1024, 128L, 128L, 256L, 3L, 0L, 0L, 3L)
                },
                onNotify = { newNotifies.incrementAndGet() },
                onCancel = { newCancels.incrementAndGet() },
            )
            newCtrl = newSession
            newSession.attach()
            val newEpoch = MoeMemoryPressure.currentEpoch
            assertTrue("new session must advance the owner epoch", newEpoch > oldEpoch)
            assertNull(MoeMemoryPressure.snapshot().pending)

            // A retried request still stamped with the old epoch belongs to the dead session.
            val staleBefore = MoeMemoryPressure.snapshot().staleDropped
            MoeMemoryPressure.requeue(staleRequest)
            val consumedBefore = MoeMemoryPressure.snapshot().consumed
            runBlocking { newSession.consumePendingPressure() }
            assertEquals(
                "old-epoch request must be dropped",
                staleBefore + 1,
                MoeMemoryPressure.snapshot().staleDropped,
            )
            assertNull(MoeMemoryPressure.snapshot().pending)
            assertEquals(0, newSteps.get())

            // Current session still handles a fresh pressure event exactly once.
            MoeMemoryPressure.onLowMemory()
            assertTrue("current session should execute one pressure step", newStepLatch.await(5, TimeUnit.SECONDS))
            runBlocking { withContext(newDispatcher) { } }
            assertEquals("current session pressure release must run once", 1, newSteps.get())
            assertTrue(newStepRequestedAt.get() > 0L)
            assertEquals(consumedBefore + 1, MoeMemoryPressure.snapshot().consumed)
            assertEquals(1, newNotifies.get())

            // Let the old queued callback finish after the new session is already live.
            oldGate.countDown()
            runBlocking { withContext(oldDispatcher) { } }
            assertEquals("old queued callback must not execute a pressure step", 0, oldSteps.get())
            assertEquals("old queued callback must not release resources again", 1, oldCancels.get())
            assertEquals("old queued callback must not notify native pressure again", 1, oldNotifies.get())
            assertEquals("current session remains the only releaser", 1, newSteps.get())

            newShutdown = true
            newSession.shutdown()
            assertEquals("new session releases pressure resources exactly once", 1, newCancels.get())
        } finally {
            oldGate.countDown()
            if (oldCtrl != null && !oldShutdown) {
                oldShutdown = true
                runCatchingNonCancellation { oldCtrl?.shutdown() }
            }
            if (newCtrl != null && !newShutdown) {
                newShutdown = true
                runCatchingNonCancellation { newCtrl?.shutdown() }
            }
            oldScope.cancel()
            newScope.cancel()
            oldDispatcher.close()
            oldWatchDispatcher.close()
            newDispatcher.close()
            newWatchDispatcher.close()
            oldOwnerExec.shutdownNow()
            oldWatchExec.shutdownNow()
            newOwnerExec.shutdownNow()
            newWatchExec.shutdownNow()
        }
    }
}
