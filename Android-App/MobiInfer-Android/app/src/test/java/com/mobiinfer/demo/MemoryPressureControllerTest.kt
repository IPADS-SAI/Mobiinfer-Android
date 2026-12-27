package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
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
import org.junit.Assert.fail
import org.junit.Before
import org.junit.Test
import java.lang.reflect.Modifier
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
        loadedContextSize: () -> Int = { 4096 },
        availMb: () -> Int = { 4096 },
        clockMs: () -> Long = { System.nanoTime() / 1_000_000L },
        watchPollIntervalMs: Long = 10L,
        stepCooldownMs: Int = 40,
        retryExtraDelayMs: Long = 10L,
        bgIdleKvOffloadDebounceMs: Long = 80L,
        onStep: (Int, Int, Int, Int, Long) -> LongArray = { _, _, _, _, _ ->
            longArrayOf(1L, 0L, 0L, 0L, 0L, 0L, 1L, 0L, 0L, 0L)
        },
        onNotify: (Long) -> Unit = {},
        onHandledAtMs: () -> Long = { 0L },
        onCancel: () -> Unit = {},
        onMoeStats: () -> String = { "{\"ready\":true}" },
        logInfo: (String) -> Unit = {},
    ): MemoryPressureController {
        val ctrl = MemoryPressureController(
            ownerDispatcher = ownerDispatcher,
            ownerScope = ownerScope,
            isNativeLoaded = { true },
            isModelReadyState = { true },
            isElasticResizeEnabled = elasticEnabled,
            isKvPagedActive = kvPagedActive,
            loadedContextSize = loadedContextSize,
            nativePressureStep = onStep,
            nativePressureNotify = onNotify,
            nativeSetElasticCoResident = {},
            nativePressureHandledAtMs = onHandledAtMs,
            nativePressureCancel = onCancel,
            nativeMoeStats = onMoeStats,
            watchDispatcher = watchDispatcher,
            readMemAvailableMb = availMb,
            clockMs = clockMs,
            watchPollIntervalMs = watchPollIntervalMs,
            stepCooldownMs = stepCooldownMs,
            retryExtraDelayMs = retryExtraDelayMs,
            bgIdleKvOffloadDebounceMs = bgIdleKvOffloadDebounceMs,
            logInfo = logInfo,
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

    @Test
    fun uiHiddenDebouncesAndTriggersTier2IdleKvOffloadWithoutMoEShrink() = runBlocking {
        val offloadLatch = CountDownLatch(1)
        val notified = AtomicInteger(0)
        val recordedCalls = CopyOnWriteArrayList<Triple<Int, Int, String>>()
        val infoLogs = CopyOnWriteArrayList<String>()

        val ctrl = newController(
            elasticEnabled = { false },
            kvPagedActive = { true },
            loadedContextSize = { 32_768 },
            bgIdleKvOffloadDebounceMs = 150L,
            onNotify = { notified.incrementAndGet() },
            onStep = { lowMb, highMb, _, _, _ ->
                recordedCalls += Triple(lowMb, highMb, Thread.currentThread().name)
                offloadLatch.countDown()
                // Simulate Tier 2 idle KV offload reclaiming 297 MiB with MoE window untouched.
                longArrayOf(1L, 0L, 297L * 1024 * 1024, 0L, 0L, 0L, 1L, 0L, 297L * 1024 * 1024, 2L)
            },
            logInfo = { infoLogs += it },
        )
        ctrl.attach()

        // ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN == 20
        MoeMemoryPressure.onTrimMemory(20)
        // Wait briefly so ownerScope consumes UI_HIDDEN and schedules debounce timer.
        var scheduled = false
        for (i in 0 until 20) {
            if (ctrl.isBgIdleKvOffloadPending) {
                scheduled = true
                break
            }
            delay(10L)
        }
        assertTrue("UI_HIDDEN must schedule debounced idle KV offload", scheduled)
        assertEquals("UI_HIDDEN must not call nativePressureNotify", 0, notified.get())
        assertEquals("offload must not fire before debounce expires", 0, recordedCalls.size)

        assertTrue(
            "debounced Tier 2 idle KV offload should execute after debounce window",
            offloadLatch.await(1500, TimeUnit.MILLISECONDS)
        )
        assertEquals(1, recordedCalls.size)
        assertEquals(LlamaEngine.PRESSURE_BG_IDLE_KV_OFFLOAD_LOW_MB, recordedCalls[0].first)
        assertEquals(LlamaEngine.PRESSURE_BG_IDLE_KV_OFFLOAD_HIGH_MB, recordedCalls[0].second)
        assertTrue(
            "expected offload on owner thread, got ${recordedCalls[0].third}",
            recordedCalls[0].third.startsWith("test-pressure-owner")
        )
        for (i in 0 until 20) {
            if (ctrl.wasBgIdleKvOffloaded) break
            delay(5L)
        }
        assertTrue("wasBgIdleKvOffloaded should be set after offload", ctrl.wasBgIdleKvOffloaded)

        // Second UI_HIDDEN while already offloaded in background must be a no-op.
        MoeMemoryPressure.onTrimMemory(20)
        delay(220L)
        assertEquals("duplicate UI_HIDDEN while already offloaded must not re-run", 1, recordedCalls.size)

        // Returning to foreground clears offloaded flag and logs auto-restore notice.
        ctrl.onForeground()
        assertFalse(ctrl.wasBgIdleKvOffloaded)
        assertTrue(infoLogs.any { it.contains("auto-restore") })
    }

    @Test
    fun uiHiddenCancelledWhenReturningToForegroundWithinDebounceWindow() = runBlocking {
        val stepsCalled = AtomicInteger(0)

        val ctrl = newController(
            elasticEnabled = { false },
            kvPagedActive = { true },
            loadedContextSize = { 65_536 },
            bgIdleKvOffloadDebounceMs = 250L,
            onStep = { _, _, _, _, _ ->
                stepsCalled.incrementAndGet()
                longArrayOf(1L, 0L, 256L * 1024 * 1024, 0L, 0L, 0L, 1L, 0L, 256L * 1024 * 1024, 2L)
            },
        )
        ctrl.attach()

        MoeMemoryPressure.onTrimMemory(20)
        var pending = false
        for (i in 0 until 25) {
            if (ctrl.isBgIdleKvOffloadPending) {
                pending = true
                break
            }
            delay(10L)
        }
        assertTrue("debounce job should be pending before foreground resume", pending)

        // User pulls down notification shade and returns within debounce window.
        ctrl.onForeground()
        assertFalse("onForeground must immediately cancel pending offload job", ctrl.isBgIdleKvOffloadPending)

        delay(350L)
        assertEquals("cancelled debounce must not invoke nativePressureStep", 0, stepsCalled.get())
        assertFalse(ctrl.wasBgIdleKvOffloaded)
    }

    @Test
    fun uiHiddenCancelledWhenInferenceStartsWithinDebounceWindow() = runBlocking {
        val stepsCalled = AtomicInteger(0)

        val ctrl = newController(
            elasticEnabled = { false },
            kvPagedActive = { true },
            loadedContextSize = { 32_768 },
            bgIdleKvOffloadDebounceMs = 250L,
            onStep = { _, _, _, _, _ ->
                stepsCalled.incrementAndGet()
                longArrayOf(1L, 0L, 128L * 1024 * 1024, 0L, 0L, 0L, 1L, 0L, 128L * 1024 * 1024, 2L)
            },
        )
        ctrl.attach()

        MoeMemoryPressure.onTrimMemory(20)
        var pending = false
        for (i in 0 until 25) {
            if (ctrl.isBgIdleKvOffloadPending) {
                pending = true
                break
            }
            delay(10L)
        }
        assertTrue(pending)

        ctrl.onInferenceStarted()
        assertFalse("onInferenceStarted must cancel pending bg offload job", ctrl.isBgIdleKvOffloadPending)

        delay(350L)
        assertEquals("no bg offload may run after inference starts", 0, stepsCalled.get())
    }

    @Test
    fun uiHiddenDoesNotTriggerForShortContextWithoutKvPaged() = runBlocking {
        val stepsCalled = AtomicInteger(0)

        val ctrl = newController(
            elasticEnabled = { false },
            kvPagedActive = { false },
            loadedContextSize = { 4_096 },
            bgIdleKvOffloadDebounceMs = 50L,
            onStep = { _, _, _, _, _ ->
                stepsCalled.incrementAndGet()
                longArrayOf(1L, 0L, 0L, 0L, 0L, 0L, 1L, 0L, 0L, 0L)
            },
        )
        ctrl.attach()
        assertFalse(ctrl.isBackgroundIdleKvOffloadEligible())

        MoeMemoryPressure.onTrimMemory(20)
        delay(150L)
        assertFalse(ctrl.isBgIdleKvOffloadPending)
        assertEquals("short 4K chat without kv_paged must have zero interference", 0, stepsCalled.get())
    }

    @Test
    fun uiHiddenDuringActiveInferenceDefersSafelyUntilInferenceFinishes() = runBlocking {
        val offloadLatch = CountDownLatch(1)
        val offloadCalls = AtomicInteger(0)
        val regularCalls = AtomicInteger(0)

        val ctrl = newController(
            elasticEnabled = { false },
            kvPagedActive = { true },
            loadedContextSize = { 32_768 },
            bgIdleKvOffloadDebounceMs = 80L,
            onStep = { lowMb, highMb, _, _, _ ->
                if (lowMb == LlamaEngine.PRESSURE_BG_IDLE_KV_OFFLOAD_LOW_MB &&
                    highMb == LlamaEngine.PRESSURE_BG_IDLE_KV_OFFLOAD_HIGH_MB
                ) {
                    offloadCalls.incrementAndGet()
                    offloadLatch.countDown()
                    longArrayOf(1L, 0L, 310L * 1024 * 1024, 0L, 0L, 0L, 1L, 0L, 310L * 1024 * 1024, 2L)
                } else {
                    regularCalls.incrementAndGet()
                    longArrayOf(0L, 0L, 0L, 0L, 0L, 0L, 1L, 0L, 0L, 0L)
                }
            },
        )
        ctrl.attach()

        // Sub-case A: UI_HIDDEN arrives mid-inference and user stays in background.
        ctrl.onInferenceStarted()
        MoeMemoryPressure.onTrimMemory(20)
        delay(160L)
        assertFalse("bg offload must NOT schedule while inference is active", ctrl.isBgIdleKvOffloadPending)
        assertEquals("bg offload must NOT execute while inference is active", 0, offloadCalls.get())

        // Inference finishes -> deferred UI_HIDDEN is consumed and debounced offload runs.
        ctrl.onInferenceFinished()
        assertTrue(
            "deferred UI_HIDDEN should trigger Tier 2 idle KV offload after inference finishes",
            offloadLatch.await(1500, TimeUnit.MILLISECONDS)
        )
        assertEquals(1, offloadCalls.get())
        for (i in 0 until 20) {
            if (ctrl.wasBgIdleKvOffloaded) break
            delay(5L)
        }
        assertTrue(ctrl.wasBgIdleKvOffloaded)

        // Sub-case B: UI_HIDDEN arrives mid-inference, but user returns to foreground BEFORE finish.
        ctrl.onForeground()
        ctrl.onInferenceStarted()
        MoeMemoryPressure.onTrimMemory(20)
        delay(40L)
        ctrl.onForeground()
        ctrl.onInferenceFinished()
        delay(180L)
        assertEquals(
            "stale UI_HIDDEN after returning to foreground during inference must NOT trigger offload",
            1,
            offloadCalls.get()
        )
    }

    @Test
    fun onInferenceFinishedRethrowsCancellationException() = runBlocking {
        val ctrl = newController(
            elasticEnabled = { true },
            kvPagedActive = { true },
            onHandledAtMs = { throw CancellationException("simulated coroutine cancel") },
        )
        ctrl.attach()
        ctrl.onInferenceStarted()
        MoeMemoryPressure.onLowMemory()

        var caughtCancellation = false
        try {
            ctrl.onInferenceFinished()
            fail("onInferenceFinished must rethrow CancellationException instead of swallowing it")
        } catch (_: CancellationException) {
            caughtCancellation = true
        }
        assertTrue(caughtCancellation)

        // Non-cancellation failures remain safely contained.
        val ctrlErr = newController(
            elasticEnabled = { true },
            kvPagedActive = { true },
            onStep = { _, _, _, _, _ -> throw IllegalStateException("transient native failure") },
        )
        ctrlErr.attach()
        ctrlErr.onInferenceStarted()
        MoeMemoryPressure.onLowMemory()
        ctrlErr.onInferenceFinished()
    }

    @Test
    fun authoritativeKvPagedActiveOverridesLowVmemAndRuntimeJsonHeuristics() = runBlocking {
        // 1. low_vmem (e.g. Hexagon v73) forces kv_paged=true even at 4K context (heuristic=false).
        val lowVmemStats = """{"ready":true,"width":32,"kv_paged_active":true}"""
        assertTrue(
            "low_vmem native kv_paged_active=true must override 4K heuristic=false",
            MemoryPressureController.parseKvPagedActiveFromStats(lowVmemStats, fallback = false)
        )

        // 2. runtime.json disables kv_paged even at 32K context (heuristic=true).
        val runtimeJsonOffStats = """{"ready":true,"width":64,"kv_paged_active":false}"""
        assertFalse(
            "native kv_paged_active=false must override 32K heuristic=true",
            MemoryPressureController.parseKvPagedActiveFromStats(runtimeJsonOffStats, fallback = true)
        )

        // 3. Dense model JSON still reports authoritative kv_paged_active.
        val denseLowVmemStats = """{"ready":false,"reason":"no_moe_runtime","kv_paged_active":true}"""
        assertTrue(
            MemoryPressureController.parseKvPagedActiveFromStats(denseLowVmemStats, fallback = false)
        )

        // 4. Missing/malformed JSON preserves fallback cleanly.
        assertTrue(MemoryPressureController.parseKvPagedActiveFromStats("""{"ready":true}""", fallback = true))
        assertFalse(MemoryPressureController.parseKvPagedActiveFromStats(null, fallback = false))
        assertFalse(MemoryPressureController.parseKvPagedActiveFromStats("malformed", fallback = false))

        // 5. End-to-end: low_vmem 4K context with authoritative kv_paged_active=true enables
        //    both pressure monitoring and debounced UI_HIDDEN idle KV offload.
        val offloadLatch = CountDownLatch(1)
        val resolvedKvPaged = MemoryPressureController.parseKvPagedActiveFromStats(
            lowVmemStats,
            fallback = PrefillProgress.usesPagedKvCache(4_096),
        )
        val ctrl = newController(
            elasticEnabled = { false },
            kvPagedActive = { resolvedKvPaged },
            loadedContextSize = { 4_096 },
            bgIdleKvOffloadDebounceMs = 60L,
            onStep = { lowMb, highMb, _, _, _ ->
                if (lowMb == LlamaEngine.PRESSURE_BG_IDLE_KV_OFFLOAD_LOW_MB &&
                    highMb == LlamaEngine.PRESSURE_BG_IDLE_KV_OFFLOAD_HIGH_MB
                ) {
                    offloadLatch.countDown()
                    longArrayOf(1L, 0L, 64L * 1024 * 1024, 0L, 0L, 0L, 1L, 0L, 64L * 1024 * 1024, 2L)
                } else {
                    longArrayOf(0L, 0L, 0L, 0L, 0L, 0L, 1L, 0L, 0L, 0L)
                }
            },
        )
        ctrl.attach()
        assertTrue(ctrl.isPressureMonitoringEnabled())
        assertTrue(ctrl.isBackgroundIdleKvOffloadEligible())

        MoeMemoryPressure.onTrimMemory(20)
        assertTrue(
            "low_vmem 4K model with authoritative kv_paged_active=true should run bg idle KV offload",
            offloadLatch.await(1500, TimeUnit.MILLISECONDS)
        )
    }

    @Test
    fun parseContextSizeFromStatsExtractsAuthoritativeNativeContextWithSafeFallback() {
        val clampedMoe = """{"ready":true,"context_size":32768,"width":8,"kv_paged_active":false}"""
        assertEquals(32_768, MemoryPressureController.parseContextSizeFromStats(clampedMoe, fallback = 131_072))

        val denseClamped = """{"ready":false,"reason":"no_moe_runtime","kv_paged_active":false,"context_size":8192}"""
        assertEquals(8_192, MemoryPressureController.parseContextSizeFromStats(denseClamped, fallback = 16_384))

        // Zero, missing, null, or malformed JSON preserves requested fallback.
        assertEquals(16_384, MemoryPressureController.parseContextSizeFromStats("""{"ready":false,"context_size":0}""", fallback = 16_384))
        assertEquals(16_384, MemoryPressureController.parseContextSizeFromStats("""{"ready":true}""", fallback = 16_384))
        assertEquals(16_384, MemoryPressureController.parseContextSizeFromStats(null, fallback = 16_384))
        assertEquals(16_384, MemoryPressureController.parseContextSizeFromStats("malformed", fallback = 16_384))
    }

    @Test
    fun parseMmprojLoadedFromStatsTracksDeferredUnloadAndAbsence() {
        assertEquals(
            true,
            MemoryPressureController.parseMmprojLoadedFromStats("""{"ready":true,"mmproj_loaded":true,"kv_paged_active":true}""")
        )
        assertEquals(
            false,
            MemoryPressureController.parseMmprojLoadedFromStats("""{"ready":true,"mmproj_loaded":false,"kv_paged_active":true}""")
        )
        assertEquals(
            null,
            MemoryPressureController.parseMmprojLoadedFromStats("""{"ready":false,"reason":"no_moe_runtime"}""")
        )
        assertEquals(null, MemoryPressureController.parseMmprojLoadedFromStats(null))
        assertEquals(null, MemoryPressureController.parseMmprojLoadedFromStats("malformed"))
    }

    @Test
    fun bgIdleKvOffloadAllows16kContextEligibilityEvenWhenKvPagedFalse() {
        val ctrl16k = newController(
            elasticEnabled = { false },
            kvPagedActive = { false },
            loadedContextSize = { 16_384 },
        )
        assertTrue(ctrl16k.isBackgroundIdleKvOffloadEligible())

        val ctrl8k = newController(
            elasticEnabled = { false },
            kvPagedActive = { false },
            loadedContextSize = { 8_192 },
        )
        assertFalse(ctrl8k.isBackgroundIdleKvOffloadEligible())
    }

    @Test
    fun coResidentUsesSplitScreenWatermarksWhileSoloTrimKeepsDefaults() = runBlocking {
        val recordedSteps = CopyOnWriteArrayList<Pair<Int, Int>>()
        val soloLatch = CountDownLatch(1)
        val coResDropLatch = CountDownLatch(1)
        val availMb = AtomicInteger(900)

        val ctrl = newController(
            elasticEnabled = { true },
            kvPagedActive = { false },
            availMb = { availMb.get() },
            watchPollIntervalMs = 10L,
            onStep = { lowMb, highMb, _, _, _ ->
                recordedSteps += (lowMb to highMb)
                if (lowMb == LlamaEngine.PRESSURE_LOW_MB && highMb == LlamaEngine.PRESSURE_HIGH_MB) {
                    soloLatch.countDown()
                }
                if (lowMb == LlamaEngine.PRESSURE_CO_RESIDENT_LOW_MB &&
                    highMb == LlamaEngine.PRESSURE_CO_RESIDENT_HIGH_MB &&
                    availMb.get() < LlamaEngine.PRESSURE_CO_RESIDENT_LOW_MB
                ) {
                    coResDropLatch.countDown()
                }
                longArrayOf(1L, 0L, 0L, 128L, 128L, 256L, 1L, 0L, 0L, 0L)
            },
        )
        ctrl.attach()

        // 1. Solo foreground onLowMemory keeps 1000 / 2200 thresholds.
        MoeMemoryPressure.onLowMemory()
        assertTrue("solo low memory should use 1000/2200", soloLatch.await(1500, TimeUnit.MILLISECONDS))

        // 2. Co-resident split-screen uses 750 / 1350: 900 MB stays above shrink watermark.
        recordedSteps.clear()
        ctrl.updateElasticCoResidency(true)
        delay(80L)
        assertTrue(
            "co-resident initial check should pass 750/1350",
            recordedSteps.any {
                it.first == LlamaEngine.PRESSURE_CO_RESIDENT_LOW_MB &&
                    it.second == LlamaEngine.PRESSURE_CO_RESIDENT_HIGH_MB
            }
        )
        val countAt900 = recordedSteps.size
        delay(50L)
        assertEquals("900 MB must not trigger co-resident watcher shrink (low=750)", countAt900, recordedSteps.size)

        // 3. Dropping below 750 MB triggers co-resident watcher shrink with 750 / 1350.
        availMb.set(700)
        assertTrue(
            "availMb=700 should trigger co-resident watcher with 750/1350",
            coResDropLatch.await(1500, TimeUnit.MILLISECONDS)
        )
        ctrl.detach()
    }

    @Test
    fun standaloneAttachTriggersPostLoadShrinkWhenMemAvailableLowAndMultiStepShrinkCompletes() = runBlocking {
        // 1. Healthy post-load RAM (>= PRESSURE_POST_LOAD_CHECK_MB) stays silent on standalone attach.
        val healthyCalls = AtomicInteger(0)
        val healthyCtrl = newController(
            elasticEnabled = { true },
            kvPagedActive = { true },
            availMb = { 4096 },
            onStep = { _, _, _, _, _ ->
                healthyCalls.incrementAndGet()
                longArrayOf(1L, 0L, 0L, 256L, 256L, 256L, 1L, 0L, 0L, 0L)
            },
        )
        healthyCtrl.attach()
        delay(80L)
        assertEquals("healthy standalone attach must not invoke nativePressureStep", 0, healthyCalls.get())
        healthyCtrl.detach()

        // 2. Low post-load RAM (< PRESSURE_POST_LOAD_CHECK_MB, e.g. 493 MB) triggers standalone
        //    post_load check and runs bounded multi-step shrink while delta_bytes > 0.
        val shrinkSteps = AtomicInteger(0)
        val settledLatch = CountDownLatch(1)
        val lowCtrl = newController(
            elasticEnabled = { true },
            kvPagedActive = { true },
            availMb = { 493 },
            stepCooldownMs = 15,
            retryExtraDelayMs = 5L,
            onStep = { _, _, _, _, _ ->
                val n = shrinkSteps.incrementAndGet()
                if (n <= 2) {
                    // Active shrink (positive delta_bytes), even when window == full on KV-first step.
                    longArrayOf(1L, 0L, 128L * 1024 * 1024, 256L, 256L, 256L, n.toLong(), 0L, 0L, 3L)
                } else {
                    settledLatch.countDown()
                    longArrayOf(1L, 0L, 0L, 256L, 256L, 256L, n.toLong(), 0L, 0L, 0L)
                }
            },
        )
        lowCtrl.attach()
        assertTrue(
            "low-RAM standalone attach should trigger multi-step shrink until equilibrium",
            settledLatch.await(1500, TimeUnit.MILLISECONDS)
        )
        assertTrue("expected >= 3 steps (2 active shrinks + equilibrium check), got ${shrinkSteps.get()}", shrinkSteps.get() >= 3)
        lowCtrl.detach()
    }

    @Test
    fun llamaEngineJniExternalContractRemainsBackwardCompatible() {
        val nativeMethods = LlamaEngine::class.java.declaredMethods
            .filter { Modifier.isNative(it.modifiers) }
            .map { it.name }
        assertEquals(
            "LlamaEngine must keep exact 58-method native JNI contract (40 legacy + 9 local API + 3 KV snapshot + 1 sampling temperature + 1 residual projection + 1 low-VMEM probe + 1 request diagnostics + 1 direct RGB image prefill + 1 cancellation rollback status)",
            58,
            nativeMethods.size
        )
        assertTrue(nativeMethods.contains("prefillImageRgb"))
        assertTrue(nativeMethods.contains("nativeIsLowVmem"))
        assertTrue(nativeMethods.contains("nativeReadLastRequestDiagnostics"))
        assertTrue(nativeMethods.contains("nativeMoeStats"))
        assertTrue(nativeMethods.contains("nativePressureStep"))
        assertTrue(nativeMethods.contains("setSamplingTemperatureNative"))
        assertTrue(nativeMethods.contains("setResidualProjectionNative"))
        assertTrue(nativeMethods.contains("startLocalApiNative"))
        assertTrue(nativeMethods.contains("startLocalApiWithHostNative"))
        assertTrue(nativeMethods.contains("rebindLocalApiNative"))
        assertTrue(nativeMethods.contains("localApiPortNative"))
        assertTrue(nativeMethods.contains("localApiBindHostNative"))
        assertTrue(nativeMethods.contains("localApiInternalTokenNative"))
        assertTrue(nativeMethods.contains("stopLocalApiNative"))
        assertTrue(nativeMethods.contains("getLocalApiTelemetryJsonNative"))
        assertTrue(nativeMethods.contains("resetLocalApiTelemetryNative"))
        assertTrue(nativeMethods.contains("nativeConfigureKvSnapshots"))
        assertTrue(nativeMethods.contains("nativeGetKvSnapshotStats"))
        assertTrue(nativeMethods.contains("nativeClearKvSnapshots"))
    }
}
