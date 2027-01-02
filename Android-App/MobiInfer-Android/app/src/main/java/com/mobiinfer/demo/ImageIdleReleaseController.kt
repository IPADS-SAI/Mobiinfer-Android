package com.mobiinfer.demo

import android.content.ComponentCallbacks2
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
 * - If an active opposite-stack lease temporarily blocks release, the
 *   controller retries on [RETRY_DELAY_MS] while the engine remains loaded so
 *   scheduled or critical releases are never silently dropped.
 */
object ImageIdleReleaseController {
    private const val TAG = "ImageIdleRelease"

    internal const val IDLE_TTL_MS = 60_000L
    internal const val BACKGROUND_RELEASE_DELAY_MS = 5_000L
    internal const val RETRY_DELAY_MS = 1_500L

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
        // Publish the foreground transition on the first Activity start as well as on return.
        private var inBackground = true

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
                    if (startedCount == 0) {
                        changingConfigurations = true
                    }
                    false
                } else if (startedCount == 0 && !inBackground) {
                    changingConfigurations = false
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

    }

    /**
     * Pure JVM-testable state machine managing idle TTL, background debounce,
     * and immediate memory-pressure / model-switch release scheduling.
     */
    internal class Controller(
        private val scope: CoroutineScope,
        private val idleTtlMs: Long = IDLE_TTL_MS,
        private val backgroundDelayMs: Long = BACKGROUND_RELEASE_DELAY_MS,
        private val retryDelayMs: Long = RETRY_DELAY_MS,
        private val isImageApiRunning: () -> Boolean,
        private val isImageBusy: () -> Boolean,
        private val isImageLoaded: () -> Boolean,
        private val loadedModelId: () -> String? = { null },
        private val releaseIdleImage: suspend (reason: String) -> Boolean,
        private val log: (String) -> Unit = { msg -> CriticalLog.log("image-idle", msg) },
        private val nowNs: () -> Long = { System.nanoTime() },
        private val keepWarmUntilNs: () -> Long = { Long.MIN_VALUE },
    ) {
        private val lock = Any()
        private var inBackground = false
        private var pendingImmediateRelease = false
        private var pendingImmediateReason: String? = null
        private var pendingImmediateRespectApi = false
        private var scheduledJob: Job? = null
        private var scheduledKind: ScheduleKind? = null
        private var scheduledRespectApi = true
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

        fun onStandaloneDrawFinished() = onDrawFinished(armIdleTtl = true)

        fun onNonStandaloneDrawFinished() = onDrawFinished(armIdleTtl = false)

        fun onDrawFinished(armIdleTtl: Boolean) {
            var logMsg: String? = null
            synchronized(lock) {
                if (!isImageLoaded()) return
                val apiRunningNow = isImageApiRunning()
                if (pendingImmediateRelease) {
                    val reason = pendingImmediateReason ?: "memory_pressure_after_draw"
                    val respectApi = pendingImmediateRespectApi
                    pendingImmediateRelease = false
                    pendingImmediateReason = null
                    pendingImmediateRespectApi = false
                    if (!respectApi || !apiRunningNow) {
                        logMsg = scheduleLocked(ScheduleKind.IMMEDIATE, 0L, reason, respectApi)
                    }
                } else if (armIdleTtl && !apiRunningNow) {
                    logMsg = if (inBackground) {
                        scheduleLocked(
                            ScheduleKind.BACKGROUND_DEBOUNCE,
                            backgroundDelayMs,
                            "background_after_draw",
                            respectApiServer = true,
                        )
                    } else {
                        scheduleLocked(
                            ScheduleKind.IDLE_TTL,
                            maxOf(idleTtlMs, leaseRemainingMs()),
                            "idle_ttl",
                            respectApiServer = true,
                        )
                    }
                }
            }
            logMsg?.let(log)
        }

        /**
         * Remaining keep-warm lease for the image stack, in ms. 0 when no lease is
         * active (the default: RunAffinityLease is disabled and returns MIN_VALUE).
         * Only time-based IDLE_TTL releases are extended; pressure/background/explicit
         * releases are never gated by this lease.
         */
        private fun leaseRemainingMs(): Long {
            val now = nowNs()
            val until = keepWarmUntilNs()
            if (until <= now) return 0L
            val deltaNs = until - now
            if (deltaNs <= 0L) return Long.MAX_VALUE / 1_000_000L
            val wholeMs = deltaNs / 1_000_000L
            val remNs = deltaNs % 1_000_000L
            return (if (remNs > 0L) wholeMs + 1L else wholeMs).coerceAtLeast(1L)
        }

        fun onForeground() {
            var logMsg: String? = null
            synchronized(lock) {
                inBackground = false
                if (scheduledKind == ScheduleKind.BACKGROUND_DEBOUNCE) {
                    cancelScheduledLocked()
                    if (isImageLoaded() && !isImageBusy() && !isImageApiRunning()) {
                        logMsg = scheduleLocked(
                            ScheduleKind.IDLE_TTL,
                            maxOf(idleTtlMs, leaseRemainingMs()),
                            "idle_ttl_after_foreground",
                            respectApiServer = true,
                        )
                    }
                }
            }
            logMsg?.let(log)
        }

        fun onBackground() {
            var logMsg: String? = null
            synchronized(lock) {
                inBackground = true
                if (isImageApiRunning() || !isImageLoaded() || isImageBusy()) {
                    return
                }
                if (scheduledJob?.isActive == true &&
                    (scheduledKind == ScheduleKind.IMMEDIATE || scheduledKind == ScheduleKind.BACKGROUND_DEBOUNCE)
                ) {
                    return
                }
                logMsg = scheduleLocked(
                    ScheduleKind.BACKGROUND_DEBOUNCE,
                    backgroundDelayMs,
                    "background",
                    respectApiServer = true,
                )
            }
            logMsg?.let(log)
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
            var logMsg: String? = null
            synchronized(lock) {
                if (respectApiServer && isImageApiRunning()) return
                if (!isImageLoaded()) return
                if (isImageBusy()) {
                    recordDeferredImmediateLocked(reason, respectApiServer)
                    logMsg = "deferring immediate release ($reason): draw is in progress"
                } else {
                    val alreadyImmediate = scheduledJob?.isActive == true && scheduledKind == ScheduleKind.IMMEDIATE
                    if (alreadyImmediate && (respectApiServer || !scheduledRespectApi)) {
                        return
                    }
                    logMsg = scheduleLocked(ScheduleKind.IMMEDIATE, 0L, reason, respectApiServer)
                }
            }
            logMsg?.let(log)
        }

        private fun recordDeferredImmediateLocked(reason: String, respectApiServer: Boolean) {
            if (!pendingImmediateRelease) {
                pendingImmediateRelease = true
                pendingImmediateReason = reason
                pendingImmediateRespectApi = respectApiServer
            } else if (!respectApiServer && pendingImmediateRespectApi) {
                // Monotonically upgrade: critical pressure overrides API-respecting deferral.
                pendingImmediateRespectApi = false
                pendingImmediateReason = reason
            }
        }

        private fun cancelScheduledLocked() {
            scheduledJob?.cancel()
            scheduledJob = null
            scheduledKind = null
            scheduledRespectApi = true
        }

        private fun scheduleLocked(
            kind: ScheduleKind,
            delayMs: Long,
            reason: String,
            respectApiServer: Boolean,
        ): String {
            cancelScheduledLocked()
            val expectedGen = ++generation
            scheduledKind = kind
            scheduledRespectApi = respectApiServer
            val safeDelayMs = delayMs.coerceAtLeast(0L)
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
                                scheduledRespectApi = true
                            }
                            true
                        }
                    }
                    if (!proceed) return@launch
                    if (respectApiServer && isImageApiRunning()) {
                        log("skipping $kind release ($reason): Image Local API is running")
                        return@launch
                    }
                    if (!isImageLoaded()) return@launch
                    if (isImageBusy()) {
                        if (kind == ScheduleKind.IMMEDIATE) {
                            synchronized(lock) {
                                if (generation == expectedGen) {
                                    recordDeferredImmediateLocked(reason, respectApiServer)
                                }
                            }
                        }
                        log("skipping $kind release ($reason): image stack became busy")
                        return@launch
                    }
                    if (kind == ScheduleKind.IDLE_TTL) {
                        // A producer queued another same-stack run after this timer was
                        // armed: defer the time-based release to the bounded lease end.
                        // Immediate/pressure/background releases never reach this branch.
                        val remainingMs = leaseRemainingMs()
                        if (remainingMs > 0L) {
                            val leaseLog = synchronized(lock) {
                                if (generation != expectedGen) null
                                else scheduleLocked(
                                    kind,
                                    remainingMs,
                                    reason,
                                    respectApiServer,
                                )
                            }
                            if (leaseLog != null) {
                                log("deferring $kind release ($reason): keep-warm lease active")
                                log(leaseLog)
                            }
                            return@launch
                        }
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
                    if (!released && isImageLoaded()) {
                        // Opposite stack (e.g. an active LLM lease) temporarily blocked
                        // releaseIdleImageEngineIfUnowned: retry while still loaded.
                        var retryLog: String? = null
                        synchronized(lock) {
                            val stillValid = generation == expectedGen &&
                                (kind != ScheduleKind.BACKGROUND_DEBOUNCE || inBackground) &&
                                (!respectApiServer || !isImageApiRunning())
                            if (stillValid && isImageLoaded()) {
                                if (isImageBusy()) {
                                    if (kind == ScheduleKind.IMMEDIATE) {
                                        recordDeferredImmediateLocked(reason, respectApiServer)
                                    }
                                } else {
                                    retryLog = scheduleLocked(kind, retryDelayMs, reason, respectApiServer)
                                }
                            }
                        }
                        retryLog?.let(log)
                    }
                } finally {
                    synchronized(lock) {
                        if (scheduledJob === selfJob) {
                            scheduledJob = null
                            scheduledKind = null
                            scheduledRespectApi = true
                        }
                    }
                }
            }
            scheduledJob = job
            job.start()
            return if (safeDelayMs > 0L) {
                "scheduled $kind release in ${safeDelayMs}ms ($reason)"
            } else {
                "scheduled immediate release ($reason)"
            }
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
        retryDelayMs = RETRY_DELAY_MS,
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
        keepWarmUntilNs = { RunAffinityLease.keepWarmUntilNs(RunStackKind.IMAGE) },
        nowNs = { System.nanoTime() },
    )

    fun onDrawStarted() = controller.onDrawStarted()

    fun onStandaloneDrawFinished() = controller.onStandaloneDrawFinished()

    fun onNonStandaloneDrawFinished() = controller.onNonStandaloneDrawFinished()

    fun onDrawFinished(armIdleTtl: Boolean) = controller.onDrawFinished(armIdleTtl)

    fun onForeground() = controller.onForeground()

    fun onBackground() = controller.onBackground()

    fun onModelSelectionChanged(selectedModelId: String) =
        controller.onModelSelectionChanged(selectedModelId)

    fun onTrimMemory(level: Int) = controller.onTrimMemory(level)

    fun onLowMemory() = controller.onLowMemory()

    fun onExplicitRelease() = controller.onExplicitRelease()

    internal fun resetForTest() {
        controller.resetForTest()
    }
}
