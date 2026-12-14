package com.mobiinfer.demo

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

class MemoryPressureControllerTest {
    private val ownerExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "test-pressure-owner").apply { isDaemon = true }
    }
    private val watchExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "test-pressure-watch").apply { isDaemon = true }
    }
    private val ownerDispatcher = ownerExecutor.asCoroutineDispatcher()
    private val watchDispatcher = watchExecutor.asCoroutineDispatcher()
    private lateinit var ownerScope: CoroutineScope

    private val controllersToCleanup = mutableListOf<MemoryPressureController>()

    @Before
    fun setUp() {
        ownerScope = CoroutineScope(ownerDispatcher + SupervisorJob())
    }

    @After
    fun tearDown() {
        controllersToCleanup.forEach { it.shutdown() }
        controllersToCleanup.clear()
        ownerScope.cancel()
        ownerDispatcher.close()
        watchDispatcher.close()
        ownerExecutor.shutdownNow()
        watchExecutor.shutdownNow()
    }

    private fun newController(
        elasticEnabled: () -> Boolean,
        kvPagedActive: () -> Boolean,
        availMb: () -> Int = { 4096 },
        clockMs: () -> Long = { System.nanoTime() / 1_000_000L },
        watchPollIntervalMs: Long = 10L,
        stepCooldownMs: Int = 40,
        retryExtraDelayMs: Long = 10L,
        onStep: (Int, Int, Int, Int, Long) -> LongArray = { _, _, _, _, _ ->
            longArrayOf(1L, 0L, 0L, 0L, 0L, 0L, 1L, 0L, 0L, 0L)
        },
        onNotify: (Long) -> Unit = {},
        onCancel: () -> Unit = {},
    ): MemoryPressureController {
        val ctrl = MemoryPressureController(
            ownerDispatcher = ownerDispatcher,
            ownerScope = ownerScope,
            isNativeLoaded = { true },
            isModelReadyState = { true },
            isElasticResizeEnabled = elasticEnabled,
            isKvPagedActive = kvPagedActive,
            nativePressureStep = onStep,
            nativePressureNotify = onNotify,
            nativeSetElasticCoResident = {},
            nativePressureHandledAtMs = { 0L },
            nativePressureCancel = onCancel,
            nativeMoeStats = { "{\"ready\":true}" },
            watchDispatcher = watchDispatcher,
            readMemAvailableMb = availMb,
            clockMs = clockMs,
            watchPollIntervalMs = watchPollIntervalMs,
            stepCooldownMs = stepCooldownMs,
            retryExtraDelayMs = retryExtraDelayMs,
            logInfo = {},
            logWarn = { _, _ -> },
            logError = { _, _ -> },
        )
        controllersToCleanup += ctrl
        return ctrl
    }

    @Test
    fun watcherUsesControlledScopeAndCleansUpOnDetachAndShutdown() = runBlocking {
        val ctrl = newController(
            elasticEnabled = { true },
            kvPagedActive = { false },
            availMb = { 1500 },
        )
        assertTrue(ctrl.isWatchScopeActive)
        assertFalse(ctrl.isWatcherActive)

        ctrl.attach()
        ctrl.updateElasticCoResidency(true)
        assertTrue("watcher should be active while co-resident", ctrl.isWatcherActive)

        ctrl.detach()
        assertFalse("detach must cancel watcher", ctrl.isWatcherActive)
        assertTrue("watchScope remains alive across reload until shutdown", ctrl.isWatchScopeActive)

        ctrl.shutdown()
        assertFalse("shutdown must cancel watchScope (no orphan scope leak)", ctrl.isWatchScopeActive)
        assertFalse(ctrl.isWatcherActive)
    }

    @Test
    fun watcherGateMatchesCppElasticOrKvPaged() = runBlocking {
        val dropStepLatch = CountDownLatch(1)
        val dropped = AtomicBoolean(false)
        val availMb = AtomicInteger(4096)
        val elasticOn = AtomicBoolean(false)
        val kvPagedOn = AtomicBoolean(false)
        val stepsCalled = AtomicInteger(0)

        val ctrl = newController(
            elasticEnabled = { elasticOn.get() },
            kvPagedActive = { kvPagedOn.get() },
            availMb = { availMb.get() },
            watchPollIntervalMs = 10L,
            onStep = { _, _, _, _, _ ->
                stepsCalled.incrementAndGet()
                if (dropped.get()) {
                    dropStepLatch.countDown()
                }
                // Simulate KV-First offload reclaiming 32 MiB with no MoE elastic window.
                longArrayOf(1L, 0L, 32L * 1024 * 1024, 0L, 0L, 0L, 1L, 0L, 32L * 1024 * 1024, 2L)
            },
        )

        // 1. Neither elastic nor kv_paged -> watcher stays off.
        ctrl.attach()
        ctrl.updateElasticCoResidency(true)
        assertFalse("watcher must not start when elastic=false and kv_paged=false", ctrl.isWatcherActive)
        ctrl.detach()

        // 2. elastic=false, kv_paged=true -> watcher starts, stays alive while RAM is high,
        //    and triggers KV pressure step when MemAvailable drops below PRESSURE_LOW_MB.
        kvPagedOn.set(true)
        ctrl.attach()
        ctrl.updateElasticCoResidency(true)
        assertTrue("watcher must start when kv_paged=true even if elastic=false", ctrl.isWatcherActive)

        // Wait several poll ticks with ample RAM to prove the watcher does not exit prematurely.
        delay(60L)
        assertTrue("kv_paged watcher must stay alive across idle high-RAM ticks", ctrl.isWatcherActive)
        val stepsBeforeDrop = stepsCalled.get()

        // Now drop MemAvailable below PRESSURE_LOW_MB (1000 MB).
        dropped.set(true)
        availMb.set(700)
        assertTrue(
            "kv_paged watcher should invoke nativePressureStep on memory drop",
            dropStepLatch.await(1500, TimeUnit.MILLISECONDS)
        )
        assertTrue(stepsCalled.get() > stepsBeforeDrop)
        ctrl.detach()
    }

    @Test
    fun elasticCheckRecoveryLoopCancelledImmediatelyOnInferenceStart() = runBlocking {
        val firstStepRan = CountDownLatch(1)
        val stepCount = AtomicInteger(0)

        val ctrl = newController(
            elasticEnabled = { true },
            kvPagedActive = { true },
            stepCooldownMs = 200,
            retryExtraDelayMs = 100L,
            onStep = { _, _, _, _, _ ->
                stepCount.incrementAndGet()
                firstStepRan.countDown()
                // Report shrunk MoE window (window < full) and offloaded KV so the 8-step loop wants to continue.
                longArrayOf(1L, 0L, -16L * 1024 * 1024, 64L, 128L, 256L, 2L, 0L, 32L * 1024 * 1024, 1L)
            },
        )
        ctrl.attach()
        ctrl.triggerElasticCheck(coResident = false, tag = "foreground_resume")

        assertTrue("first recovery step should run", firstStepRan.await(1500, TimeUnit.MILLISECONDS))
        assertTrue("recovery loop job should be active during cooldown", ctrl.isElasticCheckActive)

        // New turn starts -> must cancel recovery loop immediately so no later step runs.
        ctrl.onInferenceStarted()
        assertFalse("onInferenceStarted must cancel elasticCheckJob", ctrl.isElasticCheckActive)
        val countAtCancel = stepCount.get()

        delay(450L)
        assertEquals("no additional recovery steps should run after inference starts", countAtCancel, stepCount.get())
    }

    @Test
    fun elasticCheckRecoveryLoopCancelledImmediatelyOnDetach() = runBlocking {
        val firstStepRan = CountDownLatch(1)
        val stepCount = AtomicInteger(0)
        val cancelCalled = AtomicInteger(0)

        val ctrl = newController(
            elasticEnabled = { false },
            kvPagedActive = { true },
            stepCooldownMs = 200,
            retryExtraDelayMs = 100L,
            onStep = { _, _, _, _, _ ->
                stepCount.incrementAndGet()
                firstStepRan.countDown()
                // Offloaded KV remains > 0 so loop would otherwise keep retrying.
                longArrayOf(1L, 0L, -8L * 1024 * 1024, 0L, 0L, 0L, 2L, 0L, 16L * 1024 * 1024, 2L)
            },
            onCancel = { cancelCalled.incrementAndGet() },
        )
        ctrl.attach()
        ctrl.triggerElasticCheck(coResident = false, tag = "foreground_resume")

        assertTrue(firstStepRan.await(1500, TimeUnit.MILLISECONDS))
        assertTrue(ctrl.isElasticCheckActive)

        ctrl.detach()
        assertFalse("detach must cancel elasticCheckJob", ctrl.isElasticCheckActive)
        assertEquals(1, cancelCalled.get())
        val countAtDetach = stepCount.get()

        delay(450L)
        assertEquals("no recovery steps after detach", countAtDetach, stepCount.get())
    }

    @Test
    fun kvPagedForegroundResumeRestoresOffloadedKvOverMultipleSteps() = runBlocking {
        val doneLatch = CountDownLatch(1)
        val remainingOffload = AtomicLong(32L * 1024 * 1024)
        val steps = CopyOnWriteArrayList<Long>()

        val ctrl = newController(
            elasticEnabled = { false },
            kvPagedActive = { true },
            stepCooldownMs = 20,
            retryExtraDelayMs = 5L,
            onStep = { _, _, _, _, _ ->
                val rem = remainingOffload.addAndGet(-16L * 1024 * 1024).coerceAtLeast(0L)
                steps += rem
                if (rem == 0L) doneLatch.countDown()
                longArrayOf(1L, 0L, -16L * 1024 * 1024, 0L, 0L, 0L, 1L, 0L, rem, if (rem > 0) 2L else 0L)
            },
        )
        ctrl.attach()
        ctrl.triggerElasticCheck(coResident = false, tag = "foreground_resume")

        assertTrue("multi-step KV restore should complete", doneLatch.await(1500, TimeUnit.MILLISECONDS))
        delay(80L)
        assertEquals(listOf(16L * 1024 * 1024, 0L), steps.toList())
        assertFalse("recovery loop should finish once offloaded KV reaches 0", ctrl.isElasticCheckActive)
    }

    @Test
    fun pressureCallbackNotifiesAndConsumesActionableRequest() = runBlocking {
        val stepLatch = CountDownLatch(1)
        val notified = AtomicInteger(0)

        val ctrl = newController(
            elasticEnabled = { true },
            kvPagedActive = { false },
            onNotify = { notified.incrementAndGet() },
            onStep = { _, _, _, _, _ ->
                stepLatch.countDown()
                longArrayOf(1L, 0L, 64L * 1024 * 1024, 128L, 128L, 256L, 3L, 0L, 0L, 3L)
            },
        )
        ctrl.attach()
        MoeMemoryPressure.onLowMemory()

        assertTrue("pressure step should execute on owner dispatcher", stepLatch.await(1500, TimeUnit.MILLISECONDS))
        assertTrue("actionable pressure should notify native", notified.get() >= 1)
    }
}
