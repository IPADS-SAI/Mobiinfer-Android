package com.mobiinfer.demo

import android.app.Activity
import android.app.Application
import android.content.ComponentCallbacks2
import android.os.Bundle
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/**
 * Process-wide idle-unload and memory-pressure lifecycle manager for the
 * text-to-image engine ([ImageEngine] / `libimagegen.so`).
 *
 * Policy:
 * - Consecutive standalone draws (reseed / prompt tweak within [IDLE_TTL_MS] =
 *   60 s) keep `ImageEngine` warm with zero reload overhead.
 * - After [IDLE_TTL_MS] of foreground inactivity, the idle native context
 *   (DiT / VAE / HTP buffers) is automatically released via
 *   [DualStackArbitrator.releaseIdleImageEngineIfUnowned].
 * - Explicit non-redraw transitions release immediately (without waiting 60 s):
 *   - Chat `generate_image` tool draws finishing (even if a dense chat model
 *     remained resident);
 *   - Switching back to a chat model or another checkpoint;
 *   - App moving to background for [BACKGROUND_RELEASE_DELAY_MS] (5 s) while
 *     the `:8081` Image Local API server is not running;
 *   - System memory pressure (`onTrimMemory` / `onLowMemory`).
 *
 * Concurrency invariant:
 * - Never blocks the main thread; all native releases execute asynchronously
 *   through [DualStackArbitrator.releaseIdleImageEngineIfUnowned], which
 *   strictly refuses to free a context while an IMAGE or LLM lease is active.
 */
object ImageIdleReleaseController {
    private const val TAG = "ImageIdleRelease"

    internal const val IDLE_TTL_MS = 60_000L
    internal const val BACKGROUND_RELEASE_DELAY_MS = 5_000L

    internal enum class ScheduleKind {
        IDLE_TTL,
        BACKGROUND_DEBOUNCE,
        IMMEDIATE,
    }

    internal enum class TrimAction {
        IGNORE,
        BACKGROUND,
        IMMEDIATE_IF_NO_API,
        IMMEDIATE_ALWAYS,
    }

    /**
     * Maps Android's `ComponentCallbacks2.onTrimMemory(level)` to an image
     * release action.
     *
     * `TRIM_MEMORY_UI_HIDDEN` triggers the short background debounce (skipped
     * when `:8081` Image Local API is running). `TRIM_MEMORY_BACKGROUND`
     * releases immediately when no Image API server is active. Real memory
     * pressure (`RUNNING_LOW`, `RUNNING_CRITICAL`, `MODERATE`, `COMPLETE`)
     * releases any idle `ImageEngine` immediately even if the Image API HTTP
     * listener is active (keeping the server alive to reload cleanly on demand).
     */
    @Suppress("DEPRECATION")
    internal fun classifyTrimMemory(level: Int): TrimAction = when (level) {
        ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN -> TrimAction.BACKGROUND
        ComponentCallbacks2.TRIM_MEMORY_BACKGROUND -> TrimAction.IMMEDIATE_IF_NO_API
        ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW,
        ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL,
        ComponentCallbacks2.TRIM_MEMORY_MODERATE,
        ComponentCallbacks2.TRIM_MEMORY_COMPLETE -> TrimAction.IMMEDIATE_ALWAYS
        else -> TrimAction.IGNORE
    }

    /**
     * Pure JVM-testable tracker that translates Android Activity start/stop
     * callbacks into process-level foreground/background transitions while
     * ignoring configuration-change recreations and intra-app navigation
     * (e.g. opening `ImageViewerActivity` or `ModelManagerActivity`).
     */
    internal class ProcessForegroundTracker(
        private val onProcessForeground: () -> Unit,
        private val onProcessBackground: () -> Unit,
    ) {
        private val lock = Any()
        private var startedCount = 0
        private var changingConfigurations = false
        private var inBackground = false

        fun onActivityStarted() {
            val enteredForeground = synchronized(lock) {
                val prev = startedCount
                startedCount = prev + 1
                val wasConfigChange = changingConfigurations
                changingConfigurations = false
                if (prev == 0 && !wasConfigChange) {
                    val wasBg = inBackground
                    inBackground = false
                    wasBg
                } else {
                    false
                }
            }
            if (enteredForeground) {
                onProcessForeground()
            }
        }

        fun onActivityStopped(isChangingConfigurations: Boolean) {
            val enteredBackground = synchronized(lock) {
                if (startedCount > 0) {
                    startedCount--
                }
                if (isChangingConfigurations) {
                    changingConfigurations = true
                    false
                } else if (startedCount == 0) {
                    inBackground = true
                    true
                } else {
                    false
                }
            }
            if (enteredBackground) {
                onProcessBackground()
            }
        }

        internal fun resetForTest() {
            synchronized(lock) {
                startedCount = 0
                changingConfigurations = false
                inBackground = false
            }
        }
    }

    /**
     * Pure JVM-testable state machine managing idle TTL, background debounce,
     * and immediate memory-pressure / model-switch release scheduling.
     */
    internal class Controller(
        private val scope: CoroutineScope,
        private val idleTtlMs: Long = IDLE_TTL_MS,
        private val backgroundDelayMs: Long = BACKGROUND_RELEASE_DELAY_MS,
        private val isImageApiRunning: () -> Boolean,
        private val isImageBusy: () -> Boolean,
        private val isImageLoaded: () -> Boolean,
        private val loadedModelId: () -> String? = { null },
        private val releaseIdleImage: suspend (reason: String) -> Boolean,
        private val log: (String) -> Unit = { msg -> CriticalLog.log("image-idle", msg) },
    ) {
        private val lock = Any()
        private var inBackground = false
        private var pendingImmediateRelease = false
        private var pendingImmediateReason: String? = null
        private var pendingImmediateRespectApi = false
        private var scheduledJob: Job? = null
        private var scheduledKind: ScheduleKind? = null
        private var generation = 0L

        internal val activeScheduleKind: ScheduleKind?
            get() = synchronized(lock) {
                if (scheduledJob?.isActive == true) scheduledKind else null
            }

        internal val isPendingImmediateAfterDraw: Boolean
            get() = synchronized(lock) { pendingImmediateRelease }

        internal val isInBackground: Boolean
            get() = synchronized(lock) { inBackground }

        fun onDrawStarted() {
            synchronized(lock) {
                generation++
                cancelScheduledLocked()
                pendingImmediateRelease = false
                pendingImmediateReason = null
                pendingImmediateRespectApi = false
            }
        }

        fun onStandaloneDrawFinished() {
            if (!isImageLoaded()) return
            val apiRunningNow = isImageApiRunning()
            synchronized(lock) {
                if (pendingImmediateRelease) {
                    val reason = pendingImmediateReason ?: "memory_pressure_after_draw"
                    val respectApi = pendingImmediateRespectApi
                    pendingImmediateRelease = false
                    pendingImmediateReason = null
                    pendingImmediateRespectApi = false
                    if (!respectApi || !apiRunningNow) {
                        scheduleLocked(ScheduleKind.IMMEDIATE, 0L, reason)
                    }
                    return
                }
                if (apiRunningNow) {
                    return
                }
                if (inBackground) {
                    scheduleLocked(ScheduleKind.BACKGROUND_DEBOUNCE, backgroundDelayMs, "background_after_draw")
                } else {
                    scheduleLocked(ScheduleKind.IDLE_TTL, idleTtlMs, "idle_ttl")
                }
            }
        }

        fun onForeground() {
            val loadedNow = isImageLoaded()
            val busyNow = isImageBusy()
            val apiRunningNow = isImageApiRunning()
            synchronized(lock) {
                inBackground = false
                if (scheduledKind == ScheduleKind.BACKGROUND_DEBOUNCE) {
                    cancelScheduledLocked()
                    if (loadedNow && !busyNow && !apiRunningNow) {
                        scheduleLocked(ScheduleKind.IDLE_TTL, idleTtlMs, "idle_ttl_after_foreground")
                    }
                }
            }
        }

        fun onBackground() {
            val loadedNow = isImageLoaded()
            val busyNow = isImageBusy()
            val apiRunningNow = isImageApiRunning()
            synchronized(lock) {
                inBackground = true
                if (apiRunningNow || !loadedNow || busyNow) {
                    return
                }
                if (scheduledJob?.isActive == true &&
                    (scheduledKind == ScheduleKind.IMMEDIATE || scheduledKind == ScheduleKind.BACKGROUND_DEBOUNCE)
                ) {
                    return
                }
                scheduleLocked(ScheduleKind.BACKGROUND_DEBOUNCE, backgroundDelayMs, "background")
            }
        }

        fun onModelSelectionChanged(selectedModelId: String) {
            if (isImageApiRunning()) return
            val loaded = loadedModelId() ?: return
            if (loaded == selectedModelId) return
            requestImmediateRelease("model_switched:$loaded->$selectedModelId", respectApiServer = true)
        }

        fun onTrimMemory(level: Int) {
            when (classifyTrimMemory(level)) {
                TrimAction.IGNORE -> Unit
                TrimAction.BACKGROUND -> onBackground()
                TrimAction.IMMEDIATE_IF_NO_API ->
                    requestImmediateRelease("trim_memory_$level", respectApiServer = true)
                TrimAction.IMMEDIATE_ALWAYS ->
                    requestImmediateRelease("trim_memory_$level", respectApiServer = false)
            }
        }

        fun onLowMemory() {
            requestImmediateRelease("on_low_memory", respectApiServer = false)
        }

        fun onExplicitRelease() {
            synchronized(lock) {
                generation++
                cancelScheduledLocked()
                pendingImmediateRelease = false
                pendingImmediateReason = null
                pendingImmediateRespectApi = false
            }
        }

        private fun requestImmediateRelease(reason: String, respectApiServer: Boolean) {
            if (respectApiServer && isImageApiRunning()) return
            if (!isImageLoaded()) return
            val busyNow = isImageBusy()
            synchronized(lock) {
                if (busyNow) {
                    pendingImmediateRelease = true
                    pendingImmediateReason = reason
                    pendingImmediateRespectApi = respectApiServer
                    log("deferring immediate release ($reason): draw is in progress")
                    return
                }
                if (scheduledJob?.isActive == true && scheduledKind == ScheduleKind.IMMEDIATE) {
                    return
                }
                scheduleLocked(ScheduleKind.IMMEDIATE, 0L, reason)
            }
        }

        private fun cancelScheduledLocked() {
            scheduledJob?.cancel()
            scheduledJob = null
            scheduledKind = null
        }

        private fun scheduleLocked(kind: ScheduleKind, delayMs: Long, reason: String) {
            cancelScheduledLocked()
            val expectedGen = ++generation
            scheduledKind = kind
            val safeDelayMs = delayMs.coerceAtLeast(0L)
            if (safeDelayMs > 0L) {
                log("scheduled $kind release in ${safeDelayMs}ms ($reason)")
            } else {
                log("scheduled immediate release ($reason)")
            }
            val job = scope.launch(start = CoroutineStart.LAZY) {
                val selfJob = coroutineContext[Job]
                try {
                    if (safeDelayMs > 0L) {
                        delay(safeDelayMs)
                    }
                    val proceed = synchronized(lock) {
                        if (generation != expectedGen) {
                            false
                        } else if (kind == ScheduleKind.BACKGROUND_DEBOUNCE && !inBackground) {
                            false
                        } else {
                            if (scheduledJob === selfJob) {
                                scheduledJob = null
                                scheduledKind = null
                            }
                            true
                        }
                    }
                    if (!proceed) return@launch
                    if (kind != ScheduleKind.IMMEDIATE && isImageApiRunning()) {
                        log("skipping $kind release ($reason): Image Local API is running")
                        return@launch
                    }
                    if (!isImageLoaded()) return@launch
                    if (isImageBusy()) {
                        if (kind == ScheduleKind.IMMEDIATE) {
                            synchronized(lock) {
                                if (generation == expectedGen) {
                                    pendingImmediateRelease = true
                                    pendingImmediateReason = reason
                                }
                            }
                        }
                        log("skipping $kind release ($reason): image stack became busy")
                        return@launch
                    }
                    val released = try {
                        releaseIdleImage(reason)
                    } catch (e: CancellationException) {
                        throw e
                    } catch (t: Throwable) {
                        try {
                            Log.w(TAG, "Idle image release failed ($reason)", t)
                        } catch (_: RuntimeException) {
                        }
                        false
                    }
                    log("release ($reason) -> ${if (released) "freed" else "skipped"}")
                } finally {
                    synchronized(lock) {
                        if (scheduledJob === selfJob) {
                            scheduledJob = null
                            scheduledKind = null
                        }
                    }
                }
            }
            scheduledJob = job
            job.start()
        }

        internal fun resetForTest() {
            synchronized(lock) {
                generation++
                cancelScheduledLocked()
                inBackground = false
                pendingImmediateRelease = false
                pendingImmediateReason = null
                pendingImmediateRespectApi = false
            }
        }
    }

    private val controllerDispatcher: CoroutineDispatcher = Dispatchers.IO
    private val controllerScope = CoroutineScope(controllerDispatcher + SupervisorJob())

    internal val controller = Controller(
        scope = controllerScope,
        idleTtlMs = IDLE_TTL_MS,
        backgroundDelayMs = BACKGROUND_RELEASE_DELAY_MS,
        isImageApiRunning = { ImageLocalApiController.isRunning },
        isImageBusy = { DualStackArbitrator.isProcessImageBusy() },
        isImageLoaded = { DualStackArbitrator.isProcessImageLoaded() },
        loadedModelId = { ImageLocalApiController.loadedModelId() },
        releaseIdleImage = { reason ->
            val engine = ImageEngine.getInstanceOrNull()
            if (engine == null || engine.isDestroyed || !engine.isLoaded) {
                false
            } else {
                val released = DualStackArbitrator.releaseIdleImageEngineIfUnowned(engine)
                if (released) {
                    RuntimeLogBuffer.log("image", "Released idle image model ($reason)")
                }
                released
            }
        },
    )

    private val foregroundTracker = ProcessForegroundTracker(
        onProcessForeground = { controller.onForeground() },
        onProcessBackground = { controller.onBackground() },
    )

    fun install(application: Application) {
        application.registerActivityLifecycleCallbacks(object : Application.ActivityLifecycleCallbacks {
            override fun onActivityCreated(activity: Activity, savedInstanceState: Bundle?) = Unit
            override fun onActivityStarted(activity: Activity) = foregroundTracker.onActivityStarted()
            override fun onActivityResumed(activity: Activity) = Unit
            override fun onActivityPaused(activity: Activity) = Unit
            override fun onActivityStopped(activity: Activity) =
                foregroundTracker.onActivityStopped(activity.isChangingConfigurations)
            override fun onActivitySaveInstanceState(activity: Activity, outState: Bundle) = Unit
            override fun onActivityDestroyed(activity: Activity) = Unit
        })
    }

    fun onDrawStarted() = controller.onDrawStarted()

    fun onStandaloneDrawFinished() = controller.onStandaloneDrawFinished()

    fun onForeground() = controller.onForeground()

    fun onBackground() = controller.onBackground()

    fun onModelSelectionChanged(selectedModelId: String) =
        controller.onModelSelectionChanged(selectedModelId)

    fun onTrimMemory(level: Int) = controller.onTrimMemory(level)

    fun onLowMemory() = controller.onLowMemory()

    fun onExplicitRelease() = controller.onExplicitRelease()

    internal fun resetForTest() {
        controller.resetForTest()
        foregroundTracker.resetForTest()
    }
}
