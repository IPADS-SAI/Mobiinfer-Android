package com.mobiinfer.demo

import android.content.ComponentCallbacks2
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

class ImageIdleReleaseControllerTest {

    @After
    fun tearDown() {
        ImageIdleReleaseController.resetForTest()
        DualStackArbitrator.resetForTest()
        ImageEngine.resetSingletonForTest()
    }

    private fun awaitCondition(timeoutMs: Long = 3_000L, predicate: () -> Boolean): Boolean {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (System.nanoTime() < deadline) {
            if (predicate()) return true
            Thread.sleep(10L)
        }
        return predicate()
    }

    @Test
    fun standaloneDrawStaysWarmWithinIdleTtlAndUnloadsAfterExpiry() = runBlocking {
        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val loaded = AtomicBoolean(true)
            val busy = AtomicBoolean(false)
            val reasons = Collections.synchronizedList(mutableListOf<String>())
            val controller = ImageIdleReleaseController.Controller(
                scope = scope,
                idleTtlMs = 250L,
                backgroundDelayMs = 80L,
                retryDelayMs = 40L,
                isImageApiRunning = { false },
                isImageBusy = { busy.get() },
                isImageLoaded = { loaded.get() },
                releaseIdleImage = { reason ->
                    reasons.add(reason)
                    loaded.set(false)
                    true
                },
                log = {},
            )

            // Draw #1 completes -> idle TTL armed; stays warm before expiry.
            controller.onDrawStarted()
            controller.onStandaloneDrawFinished()
            assertEquals(ImageIdleReleaseController.ScheduleKind.IDLE_TTL, controller.activeScheduleKind)
            delay(50L)
            assertTrue("Engine must stay warm during consecutive draw window", loaded.get())
            assertTrue(reasons.isEmpty())

            // Draw #2 starts within TTL -> cancels timer; engine stays warm past draw #1 TTL.
            controller.onDrawStarted()
            assertNull(controller.activeScheduleKind)
            delay(300L)
            assertTrue("Active draw #2 must never be unloaded by stale timer from draw #1", loaded.get())
            assertTrue(reasons.isEmpty())

            // Draw #2 completes -> unloads automatically once idle TTL elapses.
            controller.onStandaloneDrawFinished()
            assertTrue(
                "Engine must unload after idle TTL expires",
                awaitCondition(2_000L) { !loaded.get() && reasons.size == 1 },
            )
            assertEquals(listOf("idle_ttl"), reasons.toList())
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun backgroundDebounceSupersedesIdleTtlAndSkipsWhenImageApiIsRunning() = runBlocking {
        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val loaded = AtomicBoolean(true)
            val apiRunning = AtomicBoolean(false)
            val reasons = Collections.synchronizedList(mutableListOf<String>())
            val controller = ImageIdleReleaseController.Controller(
                scope = scope,
                idleTtlMs = 10_000L,
                backgroundDelayMs = 80L,
                retryDelayMs = 40L,
                isImageApiRunning = { apiRunning.get() },
                isImageBusy = { false },
                isImageLoaded = { loaded.get() },
                releaseIdleImage = { reason ->
                    reasons.add(reason)
                    loaded.set(false)
                    true
                },
                log = {},
            )

            // Image API running -> backgrounding must NOT unload the warm API model.
            apiRunning.set(true)
            controller.onStandaloneDrawFinished()
            controller.onBackground()
            delay(160L)
            assertTrue("Warm model must stay loaded while Image Local API is running", loaded.get())
            assertTrue(reasons.isEmpty())

            // Image API stopped -> foreground draw arms long TTL, then backgrounding supersedes with 80ms debounce.
            apiRunning.set(false)
            controller.onForeground()
            controller.onStandaloneDrawFinished()
            assertEquals(ImageIdleReleaseController.ScheduleKind.IDLE_TTL, controller.activeScheduleKind)

            controller.onBackground()
            assertEquals(ImageIdleReleaseController.ScheduleKind.BACKGROUND_DEBOUNCE, controller.activeScheduleKind)
            assertTrue(
                "Background debounce must unload without waiting for 60s idle TTL",
                awaitCondition(2_000L) { !loaded.get() && reasons.size == 1 },
            )
            assertEquals(listOf("background"), reasons.toList())
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun returningToForegroundCancelsBackgroundDebounceAndRearmsIdleTtl() = runBlocking {
        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val loaded = AtomicBoolean(true)
            val reasons = Collections.synchronizedList(mutableListOf<String>())
            val controller = ImageIdleReleaseController.Controller(
                scope = scope,
                idleTtlMs = 350L,
                backgroundDelayMs = 150L,
                retryDelayMs = 40L,
                isImageApiRunning = { false },
                isImageBusy = { false },
                isImageLoaded = { loaded.get() },
                releaseIdleImage = { reason ->
                    reasons.add(reason)
                    loaded.set(false)
                    true
                },
                log = {},
            )

            controller.onBackground()
            assertEquals(ImageIdleReleaseController.ScheduleKind.BACKGROUND_DEBOUNCE, controller.activeScheduleKind)
            delay(30L)
            controller.onForeground()
            assertEquals(ImageIdleReleaseController.ScheduleKind.IDLE_TTL, controller.activeScheduleKind)

            // Past original background debounce (150ms) engine must still be warm.
            delay(160L)
            assertTrue("Foreground return must cancel background release", loaded.get())
            assertTrue(reasons.isEmpty())

            // Once the re-armed idle TTL finishes, engine must still release.
            assertTrue(
                "Re-armed idle TTL must still unload when user stops drawing",
                awaitCondition(2_000L) { !loaded.get() && reasons.size == 1 },
            )
            assertEquals(listOf("idle_ttl_after_foreground"), reasons.toList())
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun backgroundDuringInFlightDrawWaitsUntilDrawFinishes() = runBlocking {
        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val loaded = AtomicBoolean(true)
            val busy = AtomicBoolean(true)
            val reasons = Collections.synchronizedList(mutableListOf<String>())
            val controller = ImageIdleReleaseController.Controller(
                scope = scope,
                idleTtlMs = 10_000L,
                backgroundDelayMs = 60L,
                retryDelayMs = 40L,
                isImageApiRunning = { false },
                isImageBusy = { busy.get() },
                isImageLoaded = { loaded.get() },
                releaseIdleImage = { reason ->
                    reasons.add(reason)
                    loaded.set(false)
                    true
                },
                log = {},
            )

            controller.onDrawStarted()
            controller.onBackground()
            delay(140L)
            assertTrue("In-flight draw must never be unloaded when app goes to background", loaded.get())
            assertTrue(reasons.isEmpty())

            busy.set(false)
            controller.onStandaloneDrawFinished()
            assertEquals(ImageIdleReleaseController.ScheduleKind.BACKGROUND_DEBOUNCE, controller.activeScheduleKind)
            assertTrue(
                "Backgrounded draw must unload shortly after finishing",
                awaitCondition(2_000L) { !loaded.get() && reasons.size == 1 },
            )
            assertEquals(listOf("background_after_draw"), reasons.toList())
        } finally {
            scope.cancel()
        }
    }

    @Suppress("DEPRECATION")
    @Test
    fun trimMemoryAndLowMemoryClassificationAndDeferredInFlightRelease() = runBlocking {
        assertEquals(
            ImageIdleReleaseController.TrimAction.IGNORE,
            ImageIdleReleaseController.classifyTrimMemory(ComponentCallbacks2.TRIM_MEMORY_RUNNING_MODERATE),
        )
        assertEquals(
            ImageIdleReleaseController.TrimAction.BACKGROUND,
            ImageIdleReleaseController.classifyTrimMemory(ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN),
        )
        assertEquals(
            ImageIdleReleaseController.TrimAction.IMMEDIATE_IF_NO_API,
            ImageIdleReleaseController.classifyTrimMemory(ComponentCallbacks2.TRIM_MEMORY_BACKGROUND),
        )
        for (level in listOf(
            ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW,
            ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL,
            ComponentCallbacks2.TRIM_MEMORY_MODERATE,
            ComponentCallbacks2.TRIM_MEMORY_COMPLETE,
        )) {
            assertEquals(
                "level=$level",
                ImageIdleReleaseController.TrimAction.IMMEDIATE_ALWAYS,
                ImageIdleReleaseController.classifyTrimMemory(level),
            )
        }

        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val loaded = AtomicBoolean(true)
            val busy = AtomicBoolean(true)
            val apiRunning = AtomicBoolean(true)
            val reasons = Collections.synchronizedList(mutableListOf<String>())
            val controller = ImageIdleReleaseController.Controller(
                scope = scope,
                idleTtlMs = 10_000L,
                backgroundDelayMs = 10_000L,
                retryDelayMs = 40L,
                isImageApiRunning = { apiRunning.get() },
                isImageBusy = { busy.get() },
                isImageLoaded = { loaded.get() },
                releaseIdleImage = { reason ->
                    reasons.add(reason)
                    loaded.set(false)
                    true
                },
                log = {},
            )

            // Critical pressure while drawing must defer and MUST NOT be downgraded by later API-respecting events.
            controller.onDrawStarted()
            controller.onTrimMemory(ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL)
            controller.onTrimMemory(ComponentCallbacks2.TRIM_MEMORY_BACKGROUND)
            assertTrue(controller.isPendingImmediateAfterDraw)
            delay(60L)
            assertTrue("Active draw must not be freed under memory pressure", loaded.get())
            assertTrue(reasons.isEmpty())

            // Even non-standalone (:8081 API / tool) draw completion must drain deferred critical pressure.
            busy.set(false)
            controller.onNonStandaloneDrawFinished()
            assertTrue(
                "Deferred critical release must drain after non-standalone draw finishes",
                awaitCondition(2_000L) { !loaded.get() && reasons.size == 1 },
            )
            assertEquals(listOf("trim_memory_${ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL}"), reasons.toList())

            // Idle onLowMemory triggers immediate release even when Image Local API server is running.
            loaded.set(true)
            reasons.clear()
            controller.onLowMemory()
            assertTrue(
                "onLowMemory must immediately release idle image model",
                awaitCondition(2_000L) { !loaded.get() && reasons.size == 1 },
            )
            assertEquals(listOf("on_low_memory"), reasons.toList())
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun skippedReleaseRetriesUntilOppositeStackLeaseFinishes() = runBlocking {
        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val loaded = AtomicBoolean(true)
            val llmHoldingLease = AtomicBoolean(true)
            val attempts = AtomicInteger(0)
            val controller = ImageIdleReleaseController.Controller(
                scope = scope,
                idleTtlMs = 40L,
                backgroundDelayMs = 40L,
                retryDelayMs = 40L,
                isImageApiRunning = { false },
                isImageBusy = { false },
                isImageLoaded = { loaded.get() },
                releaseIdleImage = {
                    attempts.incrementAndGet()
                    if (llmHoldingLease.get()) {
                        false
                    } else {
                        loaded.set(false)
                        true
                    }
                },
                log = {},
            )

            controller.onStandaloneDrawFinished()
            // Wait for at least one blocked attempt while LLM holds the lease.
            assertTrue("Expected initial release attempt while LLM busy", awaitCondition(2_000L) { attempts.get() >= 1 })
            assertTrue("Engine must remain loaded while LLM blocks release", loaded.get())

            // Release LLM lease -> retry loop must succeed automatically without dropping the schedule.
            llmHoldingLease.set(false)
            assertTrue(
                "Retry must unload idle engine once LLM lease clears",
                awaitCondition(2_000L) { !loaded.get() && attempts.get() >= 2 },
            )
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun deferredApiRespectingReleaseUpgradesToCriticalWithoutDowngrade() = runBlocking {
        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val loaded = AtomicBoolean(true)
            val busy = AtomicBoolean(true)
            val apiRunning = AtomicBoolean(false)
            val reasons = Collections.synchronizedList(mutableListOf<String>())
            val controller = ImageIdleReleaseController.Controller(
                scope = scope,
                idleTtlMs = 10_000L,
                backgroundDelayMs = 10_000L,
                retryDelayMs = 40L,
                isImageApiRunning = { apiRunning.get() },
                isImageBusy = { busy.get() },
                isImageLoaded = { loaded.get() },
                loadedModelId = { "sd-moss-image-q4" },
                releaseIdleImage = { reason ->
                    reasons.add(reason)
                    loaded.set(false)
                    true
                },
                log = {},
            )

            // API-respecting deferral first, then upgraded by onLowMemory(), then API turns on before finish.
            controller.onDrawStarted()
            controller.onModelSelectionChanged("qwen4-35b-a3b-q40")
            controller.onLowMemory()
            apiRunning.set(true)
            busy.set(false)
            controller.onNonStandaloneDrawFinished()
            assertTrue(
                "Upgraded onLowMemory deferral must still unload even if Image API started mid-draw",
                awaitCondition(2_000L) { !loaded.get() && reasons.size == 1 },
            )
            assertEquals(listOf("on_low_memory"), reasons.toList())
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun modelSwitchReleasesDifferentLoadedImageModelImmediatelyUnlessApiRunning() = runBlocking {
        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val loaded = AtomicBoolean(true)
            val loadedId = AtomicReference<String?>("sd-moss-image-q4")
            val apiRunning = AtomicBoolean(false)
            val reasons = Collections.synchronizedList(mutableListOf<String>())
            val controller = ImageIdleReleaseController.Controller(
                scope = scope,
                retryDelayMs = 40L,
                isImageApiRunning = { apiRunning.get() },
                isImageBusy = { false },
                isImageLoaded = { loaded.get() },
                loadedModelId = { loadedId.get() },
                releaseIdleImage = { reason ->
                    reasons.add(reason)
                    loaded.set(false)
                    loadedId.set(null)
                    true
                },
                log = {},
            )

            // Selecting the same model keeps it warm.
            controller.onModelSelectionChanged("sd-moss-image-q4")
            delay(50L)
            assertTrue(loaded.get())
            assertTrue(reasons.isEmpty())

            // Switching while Image Local API is running keeps it warm for API traffic.
            apiRunning.set(true)
            controller.onModelSelectionChanged("qwen4-35b-a3b-q40")
            delay(50L)
            assertTrue(loaded.get())
            assertTrue(reasons.isEmpty())

            // Switching away to a chat model when API is off releases immediately.
            apiRunning.set(false)
            controller.onModelSelectionChanged("qwen4-35b-a3b-q40")
            assertTrue(
                "Switching away from loaded image model must release immediately",
                awaitCondition(2_000L) { !loaded.get() && reasons.size == 1 },
            )
            assertEquals(listOf("model_switched:sd-moss-image-q4->qwen4-35b-a3b-q40"), reasons.toList())
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun processForegroundTrackerHandlesMultiActivityConfigChangesAndBackgroundRecovery() {
        val events = mutableListOf<String>()
        val tracker = ImageIdleReleaseController.ProcessForegroundTracker(
            onProcessForeground = { events += "fg" },
            onProcessBackground = { events += "bg" },
        )

        // Cold start of MainActivity.
        tracker.onActivityStarted()
        assertEquals(listOf("fg"), events)
        events.clear()

        // Opening ImageViewerActivity / ModelManagerActivity (1 -> 2 -> 1) stays in foreground.
        tracker.onActivityStarted()
        tracker.onActivityStopped(isChangingConfigurations = false)
        assertTrue("Intra-app Activity transition must not fire background", events.isEmpty())

        // Multi-Activity config change: B starts (1->2), B stops changingConfig (2->1),
        // then A truly backgrounds (1->0) and later resumes (0->1) -> MUST fire both bg and fg.
        tracker.onActivityStarted()
        tracker.onActivityStopped(isChangingConfigurations = true)
        assertTrue(events.isEmpty())
        tracker.onActivityStopped(isChangingConfigurations = false)
        assertEquals(listOf("bg"), events)
        tracker.onActivityStarted()
        assertEquals(listOf("bg", "fg"), events)

        // Single-Activity config change (1 -> 0 with changingConfig -> 1) must NOT fire bg/fg.
        events.clear()
        tracker.onActivityStopped(isChangingConfigurations = true)
        tracker.onActivityStarted()
        assertTrue("Configuration change must not trigger background unload", events.isEmpty())

        // Normal app background (1 -> 0) and return (0 -> 1).
        tracker.onActivityStopped(isChangingConfigurations = false)
        assertEquals(listOf("bg"), events)
        tracker.onActivityStarted()
        assertEquals(listOf("bg", "fg"), events)
    }

    @Test
    fun idleReleaseIntegratesWithDualStackArbitratorAndImageEngine() = runBlocking {
        val freeCount = AtomicInteger(0)
        val freedLatch = CountDownLatch(1)
        val session = ImageModelSession("sd-moss-image-q4", "/models/dit.gguf")
        val engine = ImageEngine.getOrCreateInstance {
            ImageEngine.createForTest(
                initiallyLoaded = true,
                session = session,
                onNativeFree = {
                    freeCount.incrementAndGet()
                    freedLatch.countDown()
                },
            )
        }
        assertTrue(engine.isLoaded)

        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val controller = ImageIdleReleaseController.Controller(
                scope = scope,
                idleTtlMs = 50L,
                backgroundDelayMs = 20L,
                retryDelayMs = 20L,
                isImageApiRunning = { false },
                isImageBusy = { DualStackArbitrator.isProcessImageBusy() },
                isImageLoaded = { DualStackArbitrator.isProcessImageLoaded() },
                releaseIdleImage = {
                    DualStackArbitrator.releaseIdleImageEngineIfUnowned(ImageEngine.getInstanceOrNull())
                },
                log = {},
            )

            controller.onStandaloneDrawFinished()
            assertTrue("Expected native free after idle TTL", freedLatch.await(2, TimeUnit.SECONDS))
            assertEquals(1, freeCount.get())
            assertFalse("ImageEngine must no longer be loaded after idle release", engine.isLoaded)
            assertFalse("ImageEngine singleton should stay reusable without destroy()", engine.isDestroyed)
            assertNull(engine.loadedSession)
        } finally {
            scope.cancel()
        }
    }
}
