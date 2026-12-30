package com.mobiinfer.demo

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.w3c.dom.Element
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import javax.xml.parsers.DocumentBuilderFactory

class HtpLifecycleDefenseTest {

    @After
    fun tearDown() {
        HtpLifecycleDefenseManager.controller.resetForTest()
        DualStackArbitrator.resetForTest()
        ImageEngine.resetSingletonForTest()
    }

    /** Deterministic manual-clock scheduler for instant, flake-free timer tests. */
    private class FakeScheduler(var nowMs: Long = 1_000L) : HtpLifecycleDefenseController.DefenseScheduler {
        private data class Entry(
            val id: Long,
            val fireAtMs: Long,
            val task: () -> Unit,
            var cancelled: Boolean = false,
            var fired: Boolean = false,
        )

        private var nextId = 1L
        private val entries = mutableListOf<Entry>()

        val activeCount: Int
            get() = entries.count { !it.cancelled && !it.fired }

        override fun schedule(delayMs: Long, task: () -> Unit): HtpLifecycleDefenseController.TimerHandle {
            val entry = Entry(id = nextId++, fireAtMs = nowMs + delayMs, task = task)
            entries += entry
            return object : HtpLifecycleDefenseController.TimerHandle {
                override fun cancel() {
                    entry.cancelled = true
                }
            }
        }

        fun advanceBy(deltaMs: Long) {
            nowMs += deltaMs
            while (true) {
                val due = entries
                    .filter { !it.cancelled && !it.fired && it.fireAtMs <= nowMs }
                    .minByOrNull { it.fireAtMs }
                    ?: break
                due.fired = true
                due.task()
            }
        }
    }

    private class Harness(
        val idleTimeoutMs: Long = HtpLifecycleDefenseController.DEFAULT_BACKGROUND_IDLE_UNLOAD_MS,
        val localeRestartGraceMs: Long = HtpLifecycleDefenseController.DEFAULT_LOCALE_RESTART_GRACE_MS,
        initialLoaded: Boolean = true,
        val autoCompleteAsyncUnload: Boolean = true,
        thermalUnloadEnabled: Boolean = HtpLifecycleDefenseController.DEFAULT_THERMAL_UNLOAD_ENABLED,
    ) {
        val scheduler = FakeScheduler()
        var localApiActive = false
        var imageApiActive = false
        var imageGenActive = false
        var generationActive = false
        var engineLoaded = initialLoaded
        var keepWarmUntilMs = Long.MIN_VALUE
        var guardServiceStartResult = true
        var onGuardStartSideEffect: (() -> Unit)? = null

        val warnings = mutableListOf<String>()
        val cancelCalls = mutableListOf<Unit>()
        val asyncUnloads = mutableListOf<HtpLifecycleDefenseController.UnloadReason>()
        val dispatchedTokens = mutableListOf<Pair<HtpLifecycleDefenseController.UnloadReason, Long>>()
        var onBoundedTeardown: (() -> Unit)? = null
        val boundedTeardowns = mutableListOf<HtpLifecycleDefenseController.UnloadReason>()
        val foregroundThermalNotices = mutableListOf<HtpLifecycleDefenseController.UnloadReason>()
        var guardStartCount = 0
        var guardStopCount = 0

        lateinit var controller: HtpLifecycleDefenseController

        init {
            controller = HtpLifecycleDefenseController(
                idleTimeoutMs = idleTimeoutMs,
                localeRestartGraceMs = localeRestartGraceMs,
                scheduler = scheduler,
                clockMs = { scheduler.nowMs },
                isLocalApiServiceActive = { localApiActive },
                isImageApiServiceActive = { imageApiActive },
                isImageGenerationActive = { imageGenActive },
                isGenerationActive = { generationActive },
                isNonOmniEngineLoaded = { engineLoaded },
                thermalUnloadEnabled = thermalUnloadEnabled,
                warnThermal = { warnings += it },
                cancelActiveGeneration = { cancelCalls += Unit },
                unloadAsync = { reason, token ->
                    dispatchedTokens += reason to token
                    if (autoCompleteAsyncUnload) {
                        val proceed = controller.shouldExecuteAsyncUnload(token, reason)
                        if (proceed) {
                            asyncUnloads += reason
                            engineLoaded = false
                        }
                        controller.onAsyncUnloadFinished(token, actuallyUnloaded = proceed)
                    }
                },
                tearDownBounded = { reason ->
                    boundedTeardowns += reason
                    onBoundedTeardown?.invoke()
                    engineLoaded = false
                },
                startGuardService = {
                    guardStartCount++
                    onGuardStartSideEffect?.invoke()
                    guardServiceStartResult
                },
                stopGuardService = {
                    guardStopCount++
                },
                onThermalNoticeTriggered = { reason ->
                    foregroundThermalNotices += reason
                },
                keepWarmUntilMs = { keepWarmUntilMs },
            )
        }
    }

    @Test
    fun coldOmniStartsGuardAndKeepsItArmedInBackground() {
        val h = Harness(initialLoaded = false)
        h.controller.onActivityStarted()
        assertEquals(0, h.guardStartCount)

        h.controller.registerOmniSession {}
        assertTrue(h.controller.isOmniSessionActive())
        assertEquals(1, h.guardStartCount)
        assertTrue(h.controller.isGuardServiceActive)

        h.controller.onActivityStopped(isChangingConfigurations = false)
        h.scheduler.advanceBy(h.idleTimeoutMs)
        assertTrue(h.controller.isGuardServiceActive)
        assertTrue(h.asyncUnloads.isEmpty())

        h.controller.unregisterOmniSession()
        assertFalse(h.controller.isOmniSessionActive())
        assertEquals(1, h.guardStopCount)
    }

    @Test
    fun taskRemovalCompletesOmniTeardownBeforeLlama() {
        val h = Harness()
        val order = mutableListOf<String>()
        h.controller.registerOmniSession {
            order += "omni"
            h.scheduler.nowMs += 1_500L
            h.controller.unregisterOmniSession()
            assertTrue(h.controller.isOmniSessionActive())
        }
        h.onBoundedTeardown = {
            val result = h.controller.performBoundedTaskRemovedTeardown(
                tearDownLlama = { timeoutMs ->
                    assertEquals(2_250L, timeoutMs)
                    h.scheduler.nowMs += timeoutMs
                    order += "llama"
                    true
                },
                tearDownImage = { timeoutMs ->
                    assertEquals(250L, timeoutMs)
                    order += "image"
                    true
                },
            )
            assertTrue(result.omniOk && result.llamaOk && result.imageOk)
        }

        assertTrue(h.controller.onTaskRemoved())
        assertEquals(listOf("omni", "llama", "image"), order)
        assertFalse(h.controller.isOmniSessionActive())
    }

    @Test
    fun timedOutOmniHookKeepsBorrowedModelAliveAndIsOnlyStartedOnce() {
        val h = Harness()
        val releaseOmni = CountDownLatch(1)
        val hookCalls = AtomicInteger()
        h.controller.registerOmniSession {
            hookCalls.incrementAndGet()
            check(releaseOmni.await(5, TimeUnit.SECONDS))
        }

        try {
            assertFalse(h.controller.awaitOmniTeardownBounded(1L))
            val result = h.controller.performBoundedTaskRemovedTeardown(
                tearDownLlama = { error("Omni is still borrowing the model") },
                tearDownImage = { true },
            )
            assertFalse(result.omniOk)
            assertFalse(result.llamaOk)
            assertTrue(result.imageOk)
            assertTrue(h.controller.isOmniSessionActive())
        } finally {
            releaseOmni.countDown()
        }
        assertTrue(h.controller.awaitOmniTeardownBounded(1_000L))
        assertEquals(1, hookCalls.get())
    }

    @Test
    fun failedOmniHookKeepsBorrowedModelAlive() {
        val h = Harness()
        h.controller.registerOmniSession { error("Omni teardown failed") }

        val result = h.controller.performBoundedTaskRemovedTeardown(
            tearDownLlama = { error("Omni may still be borrowing the model") },
            tearDownImage = { true },
        )
        assertFalse(result.omniOk)
        assertFalse(result.llamaOk)
        assertTrue(result.imageOk)
        assertTrue(h.controller.isOmniSessionActive())
    }

    @Test
    fun foregroundToBackgroundAndReturnWithin60sCancelsTimerWithoutUnload() {
        val h = Harness()
        h.controller.onActivityStarted()
        assertEquals(1, h.guardStartCount)
        assertTrue(h.controller.isGuardServiceActive)

        // Leave app -> 60s idle timer armed.
        h.controller.onActivityStopped(isChangingConfigurations = false)
        assertTrue(h.controller.isInBackground)
        assertTrue(h.controller.hasPendingIdleTimer)
        assertEquals(1, h.scheduler.activeCount)

        // Wait 59.999s -> still loaded.
        h.scheduler.advanceBy(59_999L)
        assertTrue(h.engineLoaded)
        assertTrue(h.asyncUnloads.isEmpty())

        // User returns before 60s -> timer cancelled immediately.
        h.controller.onActivityStarted()
        assertFalse(h.controller.isInBackground)
        assertFalse(h.controller.hasPendingIdleTimer)
        assertEquals(0, h.scheduler.activeCount)

        // Advance well past 60s while foregrounded -> still no unload.
        h.scheduler.advanceBy(120_000L)
        assertTrue(h.engineLoaded)
        assertTrue(h.asyncUnloads.isEmpty())
        assertNull(h.controller.consumePendingReturnState())
    }

    @Test
    fun backgroundIdle60sExpiresAndUnloadsExactlyOnceIdempotently() {
        val h = Harness()
        h.controller.onActivityStarted()
        h.controller.onActivityStopped(isChangingConfigurations = false)

        // Redundant TRIM_MEMORY_UI_HIDDEN right after onStop must not reset or duplicate timer.
        h.scheduler.advanceBy(10_000L)
        h.controller.onTrimMemory(HtpLifecycleDefenseController.TRIM_MEMORY_UI_HIDDEN)
        assertEquals(1, h.scheduler.activeCount)

        h.scheduler.advanceBy(49_999L)
        assertTrue(h.engineLoaded)
        assertTrue(h.asyncUnloads.isEmpty())

        // Crossing 60_000ms total triggers exactly one clean unload and stops guard service.
        h.scheduler.advanceBy(1L)
        assertFalse(h.engineLoaded)
        assertEquals(listOf(HtpLifecycleDefenseController.UnloadReason.BACKGROUND_IDLE), h.asyncUnloads)
        assertEquals(1, h.cancelCalls.size)
        assertEquals(1, h.guardStopCount)
        assertFalse(h.controller.isGuardServiceActive)

        // Subsequent background trim/low-memory after already unloaded must not re-trigger.
        h.controller.onTrimMemory(HtpLifecycleDefenseController.TRIM_MEMORY_COMPLETE)
        h.controller.onLowMemory()
        assertEquals(1, h.asyncUnloads.size)

        // Returning to foreground reports BACKGROUND_IDLE (no thermal notice) and clears one-shot state.
        h.controller.onActivityStarted()
        val returnState = h.controller.consumePendingReturnState()
        assertNotNull(returnState)
        assertEquals(HtpLifecycleDefenseController.UnloadReason.BACKGROUND_IDLE, returnState!!.reason)
        assertFalse(returnState.showThermalNotice)
        assertNull(h.controller.consumePendingReturnState())
    }

    @Test
    fun runAffinityKeepWarmLeaseDefersBackgroundIdleUnloadUntilDeadline() {
        val h = Harness()
        h.controller.onActivityStarted()
        h.keepWarmUntilMs = h.scheduler.nowMs + 75_000L
        h.controller.onActivityStopped(isChangingConfigurations = false)

        h.scheduler.advanceBy(60_000L)
        assertTrue("Lease must defer the 60 s background-idle unload", h.engineLoaded)
        assertTrue(h.asyncUnloads.isEmpty())
        assertEquals(1, h.scheduler.activeCount)

        h.scheduler.advanceBy(14_999L)
        assertTrue(h.engineLoaded)
        assertTrue(h.asyncUnloads.isEmpty())

        h.scheduler.advanceBy(1L)
        assertFalse("Lease expiry must restore the normal idle unload", h.engineLoaded)
        assertEquals(listOf(HtpLifecycleDefenseController.UnloadReason.BACKGROUND_IDLE), h.asyncUnloads)
    }

    @Test
    fun runAffinityLeaseNeverBlocksBackgroundMemoryPressureUnload() {
        val h = Harness()
        h.controller.onActivityStarted()
        h.keepWarmUntilMs = h.scheduler.nowMs + 75_000L
        h.controller.onActivityStopped(isChangingConfigurations = false)

        h.controller.onLowMemory()
        assertFalse("Memory pressure must still unload immediately", h.engineLoaded)
        assertEquals(
            listOf(HtpLifecycleDefenseController.UnloadReason.BACKGROUND_MEMORY_PRESSURE),
            h.asyncUnloads,
        )
    }

    @Test
    fun protectedApiServicesAndActiveImageGenBlockBackgroundIdleTrimAndTaskRemoved() {
        // 1. Local API foreground service active
        run {
            val h = Harness()
            h.localApiActive = true
            h.controller.onActivityStarted()
            h.controller.onActivityStopped(isChangingConfigurations = false)
            assertFalse("Idle timer must not arm while Local API FGS is active", h.controller.hasPendingIdleTimer)
            h.scheduler.advanceBy(120_000L)
            h.controller.onTrimMemory(HtpLifecycleDefenseController.TRIM_MEMORY_BACKGROUND)
            h.controller.onTrimMemory(HtpLifecycleDefenseController.TRIM_MEMORY_COMPLETE)
            h.controller.onLowMemory()
            assertFalse("onTaskRemoved must skip teardown while Local API FGS is active", h.controller.onTaskRemoved())
            assertTrue(h.engineLoaded)
            assertTrue(h.asyncUnloads.isEmpty())
            assertTrue(h.boundedTeardowns.isEmpty())
        }

        // 2. Image API foreground service active
        run {
            val h = Harness()
            h.imageApiActive = true
            h.controller.onActivityStarted()
            h.controller.onActivityStopped(isChangingConfigurations = false)
            h.scheduler.advanceBy(120_000L)
            h.controller.onTrimMemory(HtpLifecycleDefenseController.TRIM_MEMORY_COMPLETE)
            h.controller.onLowMemory()
            assertFalse("onTaskRemoved must skip teardown while Image API FGS is active", h.controller.onTaskRemoved())
            assertTrue(h.engineLoaded)
            assertTrue(h.asyncUnloads.isEmpty())
            assertTrue(h.boundedTeardowns.isEmpty())
        }

        // 3. Active image generation running
        run {
            val h = Harness()
            h.imageGenActive = true
            h.controller.onActivityStarted()
            h.controller.onActivityStopped(isChangingConfigurations = false)
            h.scheduler.advanceBy(120_000L)
            h.controller.onTrimMemory(HtpLifecycleDefenseController.TRIM_MEMORY_COMPLETE)
            h.controller.onLowMemory()
            assertFalse("onTaskRemoved must skip teardown while image generation is active", h.controller.onTaskRemoved())
            assertTrue(h.engineLoaded)
            assertTrue(h.asyncUnloads.isEmpty())
            assertTrue(h.boundedTeardowns.isEmpty())
        }

        // 4. Local API starts AFTER background timer was armed -> firing timer skips unload cleanly.
        run {
            val h = Harness()
            h.controller.onActivityStarted()
            h.controller.onActivityStopped(isChangingConfigurations = false)
            assertTrue(h.controller.hasPendingIdleTimer)
            h.localApiActive = true
            h.scheduler.advanceBy(60_000L)
            assertTrue(h.engineLoaded)
            assertTrue(h.asyncUnloads.isEmpty())
        }
    }

    @Test
    fun configChangeRotationLocaleRestartAndIntraAppNavigationNeverFalseUnload() {
        val h = Harness()
        h.controller.onActivityStarted()

        // Intra-app navigation (MainActivity -> ModelManagerActivity -> back).
        h.controller.onActivityStarted()
        h.controller.onActivityStopped(isChangingConfigurations = false)
        assertFalse(h.controller.isInBackground)
        assertFalse(h.controller.hasPendingIdleTimer)

        // Rotation / configuration change (1 -> 0 with isChangingConfigurations=true -> 1).
        h.controller.onActivityStopped(isChangingConfigurations = true)
        assertFalse(h.controller.isInBackground)
        assertFalse(h.controller.hasPendingIdleTimer)
        h.scheduler.advanceBy(120_000L)
        assertTrue(h.engineLoaded)
        h.controller.onActivityStarted()
        assertFalse(h.controller.isInBackground)

        // Locale restart (onLocaleRestartInitiated -> old Activity stops -> new Activity starts).
        h.controller.onLocaleRestartInitiated()
        h.controller.onActivityStopped(isChangingConfigurations = false)
        assertFalse("Locale restart must not enter background", h.controller.isInBackground)
        assertFalse("Locale restart must not arm idle timer", h.controller.hasPendingIdleTimer)
        h.controller.onTrimMemory(HtpLifecycleDefenseController.TRIM_MEMORY_BACKGROUND)
        assertTrue(h.engineLoaded)
        assertTrue(h.asyncUnloads.isEmpty())
        h.controller.onActivityStarted()
        assertFalse(h.controller.isInBackground)

        // Subsequent normal backgrounding works normally after locale restart cleared.
        h.controller.onActivityStopped(isChangingConfigurations = false)
        assertTrue(h.controller.isInBackground)
        assertTrue(h.controller.hasPendingIdleTimer)
        h.scheduler.advanceBy(60_000L)
        assertEquals(listOf(HtpLifecycleDefenseController.UnloadReason.BACKGROUND_IDLE), h.asyncUnloads)
    }

    @Test
    fun localeRestartGraceWindowExpiresAndClearsOnStartFailure() {
        // 1. Deadline expires automatically if replacement Activity never starts (no permanent latch).
        val h = Harness(localeRestartGraceMs = 8_000L)
        h.controller.onActivityStarted()
        h.controller.onLocaleRestartInitiated()
        h.scheduler.advanceBy(8_001L)
        h.controller.onActivityStopped(isChangingConfigurations = false)
        assertTrue("Expired locale restart deadline must allow background transition", h.controller.isInBackground)
        assertTrue(h.controller.hasPendingIdleTimer)

        // 2. Explicit failure cleanup clears deadline immediately.
        val h2 = Harness(localeRestartGraceMs = 8_000L)
        h2.controller.onActivityStarted()
        h2.controller.onLocaleRestartInitiated()
        h2.controller.onLocaleRestartFailed()
        h2.controller.onActivityStopped(isChangingConfigurations = false)
        assertTrue("onLocaleRestartFailed must clear grace window immediately", h2.controller.isInBackground)
        assertTrue(h2.controller.hasPendingIdleTimer)
    }

    @Test
    fun backgroundSevereTrimAndLowMemoryUnloadImmediatelyWhileForegroundTrimNeverForcesFullUnload() {
        val h = Harness()
        h.controller.onActivityStarted()

        // Foreground memory callbacks must NOT force full HTP unload (MoeMemoryPressure owns dynamic shrink).
        for (level in intArrayOf(
            HtpLifecycleDefenseController.TRIM_MEMORY_RUNNING_MODERATE,
            HtpLifecycleDefenseController.TRIM_MEMORY_RUNNING_LOW,
            HtpLifecycleDefenseController.TRIM_MEMORY_RUNNING_CRITICAL,
            HtpLifecycleDefenseController.TRIM_MEMORY_BACKGROUND,
            HtpLifecycleDefenseController.TRIM_MEMORY_MODERATE,
            HtpLifecycleDefenseController.TRIM_MEMORY_COMPLETE,
        )) {
            h.controller.onTrimMemory(level)
        }
        h.controller.onLowMemory()
        assertTrue("Foreground trim/lowMemory must never force full unload", h.engineLoaded)
        assertTrue(h.asyncUnloads.isEmpty())

        // Background TRIM_MEMORY_BACKGROUND -> immediate unload (cancels 60s timer).
        h.controller.onActivityStopped(isChangingConfigurations = false)
        assertTrue(h.controller.hasPendingIdleTimer)
        h.controller.onTrimMemory(HtpLifecycleDefenseController.TRIM_MEMORY_BACKGROUND)
        assertFalse(h.engineLoaded)
        assertFalse(h.controller.hasPendingIdleTimer)
        assertEquals(listOf(HtpLifecycleDefenseController.UnloadReason.BACKGROUND_MEMORY_PRESSURE), h.asyncUnloads)
        assertEquals(HtpLifecycleDefenseController.UnloadReason.BACKGROUND_MEMORY_PRESSURE, h.controller.consumePendingReturnState()?.reason)

        // Reload in foreground -> background -> TRIM_MEMORY_COMPLETE -> immediate unload.
        h.controller.onActivityStarted()
        h.engineLoaded = true
        h.controller.onEngineLoaded()
        h.controller.onActivityStopped(isChangingConfigurations = false)
        h.controller.onTrimMemory(HtpLifecycleDefenseController.TRIM_MEMORY_COMPLETE)
        assertFalse(h.engineLoaded)
        assertEquals(2, h.asyncUnloads.size)
        assertEquals(HtpLifecycleDefenseController.UnloadReason.BACKGROUND_MEMORY_PRESSURE, h.asyncUnloads.last())

        // Reload in foreground -> background -> onLowMemory -> immediate unload.
        h.controller.onActivityStarted()
        h.engineLoaded = true
        h.controller.onEngineLoaded()
        h.controller.onActivityStopped(isChangingConfigurations = false)
        h.controller.onLowMemory()
        assertFalse(h.engineLoaded)
        assertEquals(3, h.asyncUnloads.size)
        assertEquals(HtpLifecycleDefenseController.UnloadReason.BACKGROUND_MEMORY_PRESSURE, h.asyncUnloads.last())
    }

    @Test
    fun inFlightBackgroundUnloadAbortsOnForegroundReturnAndPostReturnLoadSupersedesToken() {
        // 1. Background idle timer fires, user returns BEFORE async coroutine runs -> abort cleanly.
        val h = Harness(autoCompleteAsyncUnload = false)
        h.controller.onActivityStarted()
        assertEquals(1, h.guardStartCount)

        h.controller.onActivityStopped(isChangingConfigurations = false)
        h.scheduler.advanceBy(60_000L)
        assertEquals(1, h.dispatchedTokens.size)
        val (reason, token) = h.dispatchedTokens.single()
        assertEquals(HtpLifecycleDefenseController.UnloadReason.BACKGROUND_IDLE, reason)
        assertTrue(h.controller.isUnloadInFlight)
        assertEquals(1, h.guardStopCount)
        assertFalse(h.controller.isGuardServiceActive)

        // Returning to foreground while unload is still in flight must NOT start guard service yet.
        h.controller.onActivityStarted()
        assertEquals("Must not start guard service while unload is in flight", 1, h.guardStartCount)
        assertFalse(h.controller.isGuardServiceActive)

        // Coroutine wakes up, checks shouldExecuteAsyncUnload -> false -> aborts cleanly and re-arms guard.
        assertFalse(
            "Background unload must abort once app returned to foreground",
            h.controller.shouldExecuteAsyncUnload(token, reason),
        )
        h.controller.onAsyncUnloadFinished(token, actuallyUnloaded = false)
        assertFalse(h.controller.isUnloadInFlight)
        assertTrue("Engine must remain loaded after aborted background unload", h.engineLoaded)
        assertNull("Aborted background unload must clear stale return state", h.controller.consumePendingReturnState())
        assertEquals("Guard service should restart once aborted unload clears", 2, h.guardStartCount)
        assertTrue(h.controller.isGuardServiceActive)

        // 2. Background unload queued, user returns and finishes fresh loadModel() -> stale token invalidated.
        val h2 = Harness(autoCompleteAsyncUnload = false)
        h2.controller.onActivityStarted()
        h2.controller.onActivityStopped(isChangingConfigurations = false)
        h2.controller.onTrimMemory(HtpLifecycleDefenseController.TRIM_MEMORY_COMPLETE)
        val (trimReason, trimToken) = h2.dispatchedTokens.single()
        h2.controller.onActivityStarted()
        h2.engineLoaded = true
        h2.controller.onEngineLoaded()
        assertFalse(
            "Stale background unload token must never kill a freshly loaded post-return model",
            h2.controller.shouldExecuteAsyncUnload(trimToken, trimReason),
        )
        assertTrue(h2.controller.isGuardServiceActive)
        h2.controller.onAsyncUnloadFinished(trimToken, actuallyUnloaded = false)
        assertTrue(h2.engineLoaded)
        assertTrue(h2.controller.isGuardServiceActive)
    }

    @Test
    fun overlappingOnEngineLoadedDoesNotClearInFlightThermalCriticalUnloadOrNotice() {
        val h = Harness(thermalUnloadEnabled = true, autoCompleteAsyncUnload = false)
        h.controller.onActivityStarted()
        assertEquals(1, h.guardStartCount)

        // Thermal critical fires while a loadModel() is in flight on the native dispatcher.
        assertTrue(h.controller.onThermalStatusChanged(HtpLifecycleDefenseController.THERMAL_STATUS_CRITICAL))
        val (reason, token) = h.dispatchedTokens.single()
        assertEquals(HtpLifecycleDefenseController.UnloadReason.THERMAL_CRITICAL, reason)
        assertTrue(h.controller.isUnloadInFlight)
        assertFalse(h.controller.isGuardServiceActive)

        // loadModel() finishes just before the queued thermal unload enters native dispatcher.
        h.engineLoaded = true
        h.controller.onEngineLoaded()
        assertTrue(
            "Thermal unload must still proceed even after overlapping loadModel() completes",
            h.controller.shouldExecuteAsyncUnload(token, reason),
        )
        assertEquals("Must not restart guard service during thermal unload", 1, h.guardStartCount)
        assertFalse(h.controller.isGuardServiceActive)

        // Queued thermal unload drains and completes -> thermal return state and notice remain intact.
        h.engineLoaded = false
        h.controller.onAsyncUnloadFinished(token, actuallyUnloaded = true)
        assertFalse(h.controller.isUnloadInFlight)
        val returnState = h.controller.consumePendingReturnState()
        assertNotNull("Thermal return state must not be wiped by overlapping onEngineLoaded()", returnState)
        assertEquals(HtpLifecycleDefenseController.UnloadReason.THERMAL_CRITICAL, returnState!!.reason)
        assertTrue(returnState.showThermalNotice)
    }

    @Test
    fun backgroundGenerationDefersUnloadAndGetsFullIdleTimeoutOnCompletion() {
        val h = Harness()
        h.controller.onActivityStarted()
        h.generationActive = true
        h.controller.onGenerationStateChanged()
        h.controller.onActivityStopped(isChangingConfigurations = false)
        h.scheduler.advanceBy(2 * h.idleTimeoutMs)
        assertFalse(h.controller.hasPendingIdleTimer)
        assertTrue(h.engineLoaded)
        assertTrue(h.cancelCalls.isEmpty())

        h.generationActive = false
        h.controller.onGenerationStateChanged()
        assertTrue(h.controller.hasPendingIdleTimer)
        h.scheduler.advanceBy(h.idleTimeoutMs - 1)
        assertTrue(h.engineLoaded)
        h.scheduler.advanceBy(1)
        h.scheduler.advanceBy(h.idleTimeoutMs)
        assertFalse(h.engineLoaded)
        assertEquals(listOf(HtpLifecycleDefenseController.UnloadReason.BACKGROUND_IDLE), h.asyncUnloads)
    }

    @Test
    fun returningAfterBackgroundGenerationCancelsItsIdleUnload() {
        val h = Harness()
        h.controller.onActivityStarted()
        h.controller.onActivityStopped(isChangingConfigurations = false)
        assertTrue(h.controller.hasPendingIdleTimer)

        h.generationActive = true
        h.controller.onGenerationStateChanged()
        assertFalse(h.controller.hasPendingIdleTimer)
        h.generationActive = false
        h.controller.onGenerationStateChanged()
        assertTrue(h.controller.hasPendingIdleTimer)

        h.controller.onActivityStarted()
        h.scheduler.advanceBy(h.idleTimeoutMs)
        assertFalse(h.controller.hasPendingIdleTimer)
        assertTrue(h.engineLoaded)
    }

    @Test
    fun removingTaskStillTearsDownWithAnActiveGeneration() {
        val h = Harness()
        h.generationActive = true
        h.controller.onActivityStarted()
        h.controller.onActivityStopped(isChangingConfigurations = false)

        assertTrue(h.controller.onTaskRemoved())
        h.generationActive = false
        h.controller.onGenerationStateChanged()
        assertFalse(h.controller.hasPendingIdleTimer)
        assertEquals(listOf(HtpLifecycleDefenseController.UnloadReason.TASK_REMOVED), h.boundedTeardowns)
        assertFalse(h.engineLoaded)
    }

    @Test
    fun onTaskRemovedTriggersImmediateBoundedTeardownWhenApiServicesInactive() {
        val h = Harness()
        h.controller.onActivityStarted()
        h.controller.onActivityStopped(isChangingConfigurations = false)
        assertTrue(h.controller.hasPendingIdleTimer)

        assertTrue(h.controller.onTaskRemoved())
        assertFalse(h.controller.hasPendingIdleTimer)
        assertEquals(0, h.scheduler.activeCount)
        assertFalse(h.engineLoaded)
        assertEquals(listOf(HtpLifecycleDefenseController.UnloadReason.TASK_REMOVED), h.boundedTeardowns)
        assertTrue(h.asyncUnloads.isEmpty())
    }

    @Test
    fun defaultThermalPolicyOnlyWarnsWithoutChangingForegroundOrBackgroundState() {
        val h = Harness()
        h.controller.onActivityStarted()
        for (status in listOf(0, 1, 2, 3, 4, 5, 6, 0, 4)) {
            assertFalse(h.controller.onThermalStatusChanged(status))
        }
        assertEquals(4, h.warnings.size)
        assertTrue(h.controller.isGuardServiceActive)
        assertEquals(0, h.guardStopCount)

        h.controller.onActivityStopped(isChangingConfigurations = false)
        assertFalse(h.controller.onThermalStatusChanged(5))
        assertEquals(5, h.warnings.size)
        assertTrue(h.warnings.last().contains("status=5"))
        assertTrue(h.controller.hasPendingIdleTimer)
        assertTrue(h.engineLoaded)
        assertTrue(h.cancelCalls.isEmpty())
        assertTrue(h.dispatchedTokens.isEmpty())
        assertTrue(h.boundedTeardowns.isEmpty())
        assertTrue(h.foregroundThermalNotices.isEmpty())
        assertFalse(h.controller.consumePendingThermalNotice())
        assertNull(h.controller.consumePendingReturnState())
    }

    @Test
    fun thermalCriticalAndEmergencyCancelAndUnloadOnceWhileModerateAndSevereDoNotUnload() {
        val h = Harness(thermalUnloadEnabled = true)
        h.controller.onActivityStarted()

        // NONE / LIGHT / MODERATE / SEVERE must NOT trigger pre-emptive unload.
        for (status in intArrayOf(
            HtpLifecycleDefenseController.THERMAL_STATUS_NONE,
            HtpLifecycleDefenseController.THERMAL_STATUS_LIGHT,
            HtpLifecycleDefenseController.THERMAL_STATUS_MODERATE,
            HtpLifecycleDefenseController.THERMAL_STATUS_SEVERE,
        )) {
            assertFalse("status=$status must not unload", h.controller.onThermalStatusChanged(status))
        }
        assertTrue(h.engineLoaded)
        assertTrue(h.asyncUnloads.isEmpty())
        assertTrue(h.foregroundThermalNotices.isEmpty())

        // CRITICAL while foregrounded cancels active generation, unloads once, and fires foreground notice.
        assertTrue(h.controller.onThermalStatusChanged(HtpLifecycleDefenseController.THERMAL_STATUS_CRITICAL))
        assertFalse(h.engineLoaded)
        assertEquals(1, h.cancelCalls.size)
        assertEquals(listOf(HtpLifecycleDefenseController.UnloadReason.THERMAL_CRITICAL), h.asyncUnloads)
        assertEquals(listOf(HtpLifecycleDefenseController.UnloadReason.THERMAL_CRITICAL), h.foregroundThermalNotices)

        // Duplicate CRITICAL / EMERGENCY / SHUTDOWN in same episode must be ignored.
        assertFalse(h.controller.onThermalStatusChanged(HtpLifecycleDefenseController.THERMAL_STATUS_CRITICAL))
        assertFalse(h.controller.onThermalStatusChanged(HtpLifecycleDefenseController.THERMAL_STATUS_EMERGENCY))
        assertFalse(h.controller.onThermalStatusChanged(HtpLifecycleDefenseController.THERMAL_STATUS_SHUTDOWN))
        assertEquals(1, h.asyncUnloads.size)
        assertEquals(1, h.foregroundThermalNotices.size)

        // Foreground consumer acknowledges notice -> next onResume consumePendingReturnState does not re-toast.
        assertTrue(h.controller.consumePendingThermalNotice())
        assertFalse(h.controller.consumePendingThermalNotice())
        val afterForegroundNotice = h.controller.consumePendingReturnState()
        assertNotNull(afterForegroundNotice)
        assertEquals(HtpLifecycleDefenseController.UnloadReason.THERMAL_CRITICAL, afterForegroundNotice!!.reason)
        assertFalse("Notice already shown in foreground must not duplicate on return", afterForegroundNotice.showThermalNotice)

        // Device cools down, model reloads, app backgrounds, then EMERGENCY hits -> deferred notice shown on return.
        assertFalse(h.controller.onThermalStatusChanged(HtpLifecycleDefenseController.THERMAL_STATUS_MODERATE))
        h.engineLoaded = true
        h.controller.onEngineLoaded()
        h.controller.onActivityStopped(isChangingConfigurations = false)
        assertTrue(h.controller.onThermalStatusChanged(HtpLifecycleDefenseController.THERMAL_STATUS_EMERGENCY))
        assertFalse(h.engineLoaded)
        assertEquals(2, h.asyncUnloads.size)
        assertEquals("Background thermal unload must not fire foreground toast immediately", 1, h.foregroundThermalNotices.size)

        h.controller.onActivityStarted()
        val deferredReturn = h.controller.consumePendingReturnState()
        assertNotNull(deferredReturn)
        assertEquals(HtpLifecycleDefenseController.UnloadReason.THERMAL_CRITICAL, deferredReturn!!.reason)
        assertTrue("Deferred thermal notice must be delivered on return", deferredReturn.showThermalNotice)
        assertFalse(h.controller.consumePendingThermalNotice())
    }

    @Test
    fun thermalCriticalWhenNoEngineLoadedDoesNotEmitBogusNoticeOrLatch() {
        val h = Harness(thermalUnloadEnabled = true, initialLoaded = false)
        h.controller.onActivityStarted()

        assertFalse(h.controller.onThermalStatusChanged(HtpLifecycleDefenseController.THERMAL_STATUS_CRITICAL))
        assertTrue(h.asyncUnloads.isEmpty())
        assertTrue(h.foregroundThermalNotices.isEmpty())
        assertNull(h.controller.consumePendingReturnState())
        assertFalse(h.controller.consumePendingThermalNotice())

        // Later when an engine IS loaded and another CRITICAL arrives, it MUST still protect the device.
        h.engineLoaded = true
        h.controller.onEngineLoaded()
        assertTrue(h.controller.onThermalStatusChanged(HtpLifecycleDefenseController.THERMAL_STATUS_CRITICAL))
        assertEquals(1, h.asyncUnloads.size)
    }

    @Test
    fun guardServiceStartsOnlyInForegroundStopsOnUnloadAndHandlesOsDestroyAndToctou() {
        val h = Harness(initialLoaded = false)
        h.controller.onActivityStarted()
        assertEquals("No guard service needed before any model is loaded", 0, h.guardStartCount)

        // Engine loads while foregrounded -> starts guard service once.
        h.engineLoaded = true
        h.controller.onEngineLoaded()
        assertEquals(1, h.guardStartCount)
        assertTrue(h.controller.isGuardServiceActive)

        // OS stops the service independently -> onGuardServiceDestroyed clears stale flag so next foreground restarts it.
        h.controller.onGuardServiceDestroyed()
        assertFalse(h.controller.isGuardServiceActive)
        h.controller.onActivityStarted()
        assertEquals(2, h.guardStartCount)
        assertTrue(h.controller.isGuardServiceActive)

        // Engine unloads -> stops guard service.
        h.engineLoaded = false
        h.controller.onEngineUnloadedOrDestroyed()
        assertEquals(1, h.guardStopCount)
        assertFalse(h.controller.isGuardServiceActive)

        // Engine finishes loading while backgrounded -> does NOT call startService in background; arms idle timer.
        h.controller.onActivityStopped(isChangingConfigurations = false)
        h.controller.onActivityStopped(isChangingConfigurations = false)
        h.engineLoaded = true
        h.controller.onEngineLoaded()
        assertEquals("Must never startService while backgrounded", 2, h.guardStartCount)
        assertTrue(h.controller.hasPendingIdleTimer)

        // Returning to foreground cancels timer and starts guard service safely.
        h.controller.onActivityStarted()
        assertEquals(3, h.guardStartCount)
        assertFalse(h.controller.hasPendingIdleTimer)
        assertTrue(h.controller.isGuardServiceActive)

        // Failed startService (e.g. OS restriction) does not poison state; retries on next foreground.
        h.engineLoaded = false
        h.controller.onEngineUnloadedOrDestroyed()
        h.guardServiceStartResult = false
        h.engineLoaded = true
        h.controller.onEngineLoaded()
        assertEquals(4, h.guardStartCount)
        assertFalse(h.controller.isGuardServiceActive)
        h.guardServiceStartResult = true
        h.controller.onActivityStarted()
        assertEquals(5, h.guardStartCount)
        assertTrue(h.controller.isGuardServiceActive)

        // TOCTOU #1: engine unloads while startGuardService() IPC is executing -> immediately stops and stays inactive.
        val hToctouUnload = Harness(initialLoaded = false)
        hToctouUnload.controller.onActivityStarted()
        hToctouUnload.engineLoaded = true
        hToctouUnload.onGuardStartSideEffect = {
            hToctouUnload.engineLoaded = false
            hToctouUnload.controller.onEngineUnloadedOrDestroyed()
        }
        hToctouUnload.controller.onEngineLoaded()
        assertEquals(1, hToctouUnload.guardStartCount)
        assertEquals("Invalidated guard start must immediately call stopGuardService()", 1, hToctouUnload.guardStopCount)
        assertFalse(hToctouUnload.controller.isGuardServiceActive)

        // TOCTOU #2: app moves to background during startGuardService() -> immediately stops and stays inactive.
        val hToctouBg = Harness(initialLoaded = false)
        hToctouBg.controller.onActivityStarted()
        hToctouBg.engineLoaded = true
        hToctouBg.onGuardStartSideEffect = {
            hToctouBg.controller.onActivityStopped(isChangingConfigurations = false)
        }
        hToctouBg.controller.onEngineLoaded()
        assertEquals(1, hToctouBg.guardStartCount)
        assertEquals(1, hToctouBg.guardStopCount)
        assertFalse(hToctouBg.controller.isGuardServiceActive)
    }

    @Test
    fun reloadContinuityAfterBackgroundOrThermalUnloadPreservesConversationAndForcesCleanReload() {
        val modelId = "qwen4-35b-a3b-q2k"

        // After defensive unload, engine is Initialized with loadedModelId == null:
        // 1. MainActivity marks pendingRestore=true when conversation turns exist, false on empty draft.
        assertTrue(
            HtpLifecycleDefenseController.shouldMarkPendingRestoreOnReturn(
                engineIsReady = false,
                hasRestorableConversation = true,
                hasVisibleTurns = true,
            )
        )
        assertTrue(
            HtpLifecycleDefenseController.shouldMarkPendingRestoreOnReturn(
                engineIsReady = false,
                hasRestorableConversation = false,
                hasVisibleTurns = true,
            )
        )
        assertFalse(
            HtpLifecycleDefenseController.shouldMarkPendingRestoreOnReturn(
                engineIsReady = false,
                hasRestorableConversation = false,
                hasVisibleTurns = false,
            )
        )
        assertFalse(
            HtpLifecycleDefenseController.shouldMarkPendingRestoreOnReturn(
                engineIsReady = true,
                hasRestorableConversation = true,
                hasVisibleTurns = true,
            )
        )

        // 2. Next message MUST NOT reuse unloaded model — routes through loadModelThenSend + restoreHistory.
        assertFalse(
            MainActivityLifecycleGuard.shouldReuseLoadedModel(
                activityModelReady = false,
                engineInitialized = true,
                engineIsReady = false,
                engineState = LlamaState.Initialized,
                reacquired = false,
                engineLoadedModelId = null,
                selectedModelId = modelId,
                budgetReloadPending = false,
                configStale = false,
            )
        )
    }

    @Test
    fun coroutineDefenseSchedulerCancelsAndFiresCleanly() = runBlocking {
        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val scheduler = HtpLifecycleDefenseController.CoroutineDefenseScheduler(scope)
            val cancelledRan = AtomicBoolean(false)
            val cancelledHandle = scheduler.schedule(120L) { cancelledRan.set(true) }
            cancelledHandle.cancel()

            val firedLatch = CountDownLatch(1)
            scheduler.schedule(30L) { firedLatch.countDown() }
            assertTrue("Expected scheduled task to fire", firedLatch.await(2, TimeUnit.SECONDS))
            Thread.sleep(150L)
            assertFalse("Cancelled timer must never fire", cancelledRan.get())
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun imageEngineBoundedTaskRemovedTeardownRespectsProcessBusyAndPreservesDualStackFence() {
        // Cold process with no engine -> returns true immediately without initializing.
        assertTrue(LlamaEngine.tearDownForTaskRemovalBounded(500L))
        assertTrue(ImageEngine.tearDownIdleForTaskRemovalBounded(500L))

        val freeCount = AtomicInteger(0)
        val session = ImageModelSession("sd-moss-image-q4", "/models/dit.gguf")
        val engine = ImageEngine.getOrCreateInstance {
            ImageEngine.createForTest(
                initiallyLoaded = true,
                session = session,
                onNativeFree = { freeCount.incrementAndGet() },
            )
        }
        assertTrue(engine.isLoaded)

        assertTrue(ImageEngine.tearDownIdleForTaskRemovalBounded(2_000L))
        assertEquals(1, freeCount.get())
        assertTrue(engine.isDestroyed)
        assertNull(ImageEngine.getInstanceOrNull())
        assertTrue(
            "Teardown must route through DualStackArbitrator.destroyImageEngineAsync to preserve FIFO fence",
            DualStackArbitrator.leaseEngine.hasPendingImageTeardown(),
        )
    }

    @Test
    fun manifestDeclaresHtpLifecycleGuardServiceAsNonExportedStopWithTaskFalseNonFgs() {
        val candidates = listOf(
            File("src/main/AndroidManifest.xml"),
            File("app/src/main/AndroidManifest.xml"),
        )
        val manifestFile = candidates.firstOrNull { it.isFile }
            ?: error("Could not locate AndroidManifest.xml")

        val dbf = DocumentBuilderFactory.newInstance().apply { isNamespaceAware = true }
        val doc = dbf.newDocumentBuilder().parse(manifestFile)
        val androidNs = "http://schemas.android.com/apk/res/android"

        val services = doc.getElementsByTagName("service")
        var guardService: Element? = null
        for (i in 0 until services.length) {
            val el = services.item(i) as Element
            if (el.getAttributeNS(androidNs, "name") == ".HtpLifecycleGuardService") {
                guardService = el
                break
            }
        }
        assertNotNull("Expected .HtpLifecycleGuardService in AndroidManifest.xml", guardService)
        assertEquals("false", guardService!!.getAttributeNS(androidNs, "exported"))
        assertEquals("false", guardService.getAttributeNS(androidNs, "stopWithTask"))
        assertEquals("", guardService.getAttributeNS(androidNs, "foregroundServiceType"))
    }
}
