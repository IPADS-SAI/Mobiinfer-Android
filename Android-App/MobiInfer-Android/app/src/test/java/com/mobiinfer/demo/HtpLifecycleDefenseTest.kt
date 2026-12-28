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
        initialLoaded: Boolean = true,
    ) {
        val scheduler = FakeScheduler()
        var localApiActive = false
        var imageApiActive = false
        var imageGenActive = false
        var engineLoaded = initialLoaded
        var guardServiceStartResult = true

        val cancelCalls = mutableListOf<Unit>()
        val asyncUnloads = mutableListOf<HtpLifecycleDefenseController.UnloadReason>()
        val boundedTeardowns = mutableListOf<HtpLifecycleDefenseController.UnloadReason>()
        val foregroundThermalNotices = mutableListOf<HtpLifecycleDefenseController.UnloadReason>()
        var guardStartCount = 0
        var guardStopCount = 0

        val controller = HtpLifecycleDefenseController(
            idleTimeoutMs = idleTimeoutMs,
            scheduler = scheduler,
            clockMs = { scheduler.nowMs },
            isLocalApiServiceActive = { localApiActive },
            isImageApiServiceActive = { imageApiActive },
            isImageGenerationActive = { imageGenActive },
            isEngineLoaded = { engineLoaded },
            cancelActiveGeneration = { cancelCalls += Unit },
            unloadAsync = { reason ->
                asyncUnloads += reason
                engineLoaded = false
            },
            tearDownBounded = { reason ->
                boundedTeardowns += reason
                engineLoaded = false
            },
            startGuardService = {
                guardStartCount++
                guardServiceStartResult
            },
            stopGuardService = {
                guardStopCount++
            },
            onThermalNoticeTriggered = { reason ->
                foregroundThermalNotices += reason
            },
        )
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
    fun thermalCriticalAndEmergencyCancelAndUnloadOnceWhileModerateAndSevereDoNotUnload() {
        val h = Harness()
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
        val h = Harness(initialLoaded = false)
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
    fun guardServiceStartsOnlyInForegroundAndStopsWhenEngineUnloads() {
        val h = Harness(initialLoaded = false)
        h.controller.onActivityStarted()
        assertEquals("No guard service needed before any model is loaded", 0, h.guardStartCount)

        // Engine loads while foregrounded -> starts guard service once.
        h.engineLoaded = true
        h.controller.onEngineLoaded()
        assertEquals(1, h.guardStartCount)
        assertTrue(h.controller.isGuardServiceActive)

        // Engine unloads -> stops guard service.
        h.engineLoaded = false
        h.controller.onEngineUnloadedOrDestroyed()
        assertEquals(1, h.guardStopCount)
        assertFalse(h.controller.isGuardServiceActive)

        // Engine finishes loading while backgrounded -> does NOT call startService in background; arms idle timer.
        h.controller.onActivityStopped(isChangingConfigurations = false)
        h.engineLoaded = true
        h.controller.onEngineLoaded()
        assertEquals("Must never startService while backgrounded", 1, h.guardStartCount)
        assertTrue(h.controller.hasPendingIdleTimer)

        // Returning to foreground cancels timer and starts guard service safely.
        h.controller.onActivityStarted()
        assertEquals(2, h.guardStartCount)
        assertFalse(h.controller.hasPendingIdleTimer)
        assertTrue(h.controller.isGuardServiceActive)

        // Failed startService (e.g. OS restriction) does not poison state; retries on next foreground.
        h.engineLoaded = false
        h.controller.onEngineUnloadedOrDestroyed()
        h.guardServiceStartResult = false
        h.engineLoaded = true
        h.controller.onEngineLoaded()
        assertEquals(3, h.guardStartCount)
        assertFalse(h.controller.isGuardServiceActive)
        h.guardServiceStartResult = true
        h.controller.onActivityStarted()
        assertEquals(4, h.guardStartCount)
        assertTrue(h.controller.isGuardServiceActive)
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
    fun imageEngineBoundedTaskRemovedTeardownReleasesIdleEngineAndSkipsColdNull() {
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
