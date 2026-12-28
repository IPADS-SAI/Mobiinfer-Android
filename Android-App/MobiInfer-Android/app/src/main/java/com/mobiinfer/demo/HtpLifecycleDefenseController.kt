package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/**
 * Pure JVM-testable state machine coordinating the three Android HTP / DMA-BUF
 * graceful-teardown defense lines:
 *
 * 1. **Swipe-away (`onTaskRemoved`)**: immediate bounded teardown when no
 *    foreground API service or active image generation is running.
 * 2. **Background idle + severe background memory trim**: cancellable 60-second
 *    idle auto-unload timer on background transitions (skipping configuration
 *    changes and locale restarts), plus immediate full unload on background
 *    `TRIM_MEMORY_BACKGROUND` / `TRIM_MEMORY_COMPLETE` / `onLowMemory()`.
 *    Foreground `onTrimMemory()` / `onLowMemory()` never force full unload so
 *    [MoeMemoryPressure] foreground dynamic shrink stays intact.
 * 3. **Thermal critical pre-emptive unload**: immediate generation cancel +
 *    clean HTP unload when thermal status reaches `THERMAL_STATUS_CRITICAL`
 *    (or `EMERGENCY` / `SHUTDOWN`), deduplicated per thermal episode with a
 *    one-shot user notice flag for foreground or next-return display.
 *
 * Locking invariant:
 * - [lock] guards ONLY fast in-memory state transitions and is NEVER held while
 *   invoking injected callbacks, timers, engine unloads, or Android IPC.
 */
internal class HtpLifecycleDefenseController(
    private val idleTimeoutMs: Long = DEFAULT_BACKGROUND_IDLE_UNLOAD_MS,
    private val scheduler: DefenseScheduler,
    private val clockMs: () -> Long = { System.nanoTime() / 1_000_000L },
    private val isLocalApiServiceActive: () -> Boolean,
    private val isImageApiServiceActive: () -> Boolean,
    private val isImageGenerationActive: () -> Boolean,
    private val isEngineLoaded: () -> Boolean,
    private val cancelActiveGeneration: () -> Unit,
    private val unloadAsync: (UnloadReason) -> Unit,
    private val tearDownBounded: (UnloadReason) -> Unit,
    private val startGuardService: () -> Boolean,
    private val stopGuardService: () -> Unit,
    private val onThermalNoticeTriggered: (UnloadReason) -> Unit = {},
    private val log: (String) -> Unit = {},
) {

    enum class UnloadReason(val wireName: String) {
        BACKGROUND_IDLE("background_idle"),
        BACKGROUND_MEMORY_PRESSURE("background_memory_pressure"),
        TASK_REMOVED("task_removed"),
        THERMAL_CRITICAL("thermal_critical"),
    }

    data class ReturnFromUnloadState(
        val reason: UnloadReason,
        val showThermalNotice: Boolean,
    )

    interface TimerHandle {
        fun cancel()
    }

    interface DefenseScheduler {
        fun schedule(delayMs: Long, task: () -> Unit): TimerHandle
    }

    class CoroutineDefenseScheduler(
        private val scope: CoroutineScope,
    ) : DefenseScheduler {
        override fun schedule(delayMs: Long, task: () -> Unit): TimerHandle {
            val safeDelay = delayMs.coerceAtLeast(0L)
            val job: Job = scope.launch(start = CoroutineStart.LAZY) {
                try {
                    if (safeDelay > 0L) {
                        delay(safeDelay)
                    }
                    task()
                } catch (e: CancellationException) {
                    throw e
                }
            }
            job.start()
            return object : TimerHandle {
                override fun cancel() {
                    job.cancel()
                }
            }
        }
    }

    private val lock = Any()
    private var startedActivities = 0
    private var changingConfigurations = false
    private var localeRestartInFlight = false
    private var inBackground = false
    private var backgroundEnteredAtMs = 0L
    private var idleTimer: TimerHandle? = null
    private var idleTimerGeneration = 0L
    private var unloadDispatchedForResidency = false
    private var thermalUnloadLatched = false
    private var pendingReturnState: ReturnFromUnloadState? = null
    private var pendingThermalNotice = false
    private var guardServiceActive = false

    val isInBackground: Boolean
        get() = synchronized(lock) { inBackground }

    val hasPendingIdleTimer: Boolean
        get() = synchronized(lock) { idleTimer != null }

    val isGuardServiceActive: Boolean
        get() = synchronized(lock) { guardServiceActive }

    fun onActivityStarted() {
        var timerToCancel: TimerHandle? = null
        var shouldStartGuard = false
        var logMsg: String? = null
        val engineLoadedNow = isEngineLoaded()
        synchronized(lock) {
            startedActivities++
            changingConfigurations = false
            localeRestartInFlight = false
            if (inBackground || idleTimer != null) {
                inBackground = false
                idleTimerGeneration++
                timerToCancel = idleTimer
                idleTimer = null
                if (timerToCancel != null) {
                    logMsg = "cancelled background idle unload timer on foreground resume"
                }
            }
            if (engineLoadedNow && !guardServiceActive) {
                shouldStartGuard = true
            }
        }
        timerToCancel?.cancel()
        logMsg?.let(log)
        if (shouldStartGuard) {
            tryStartGuardService()
        }
    }

    fun onActivityStopped(isChangingConfigurations: Boolean) {
        var scheduleDelayMs: Long? = null
        var scheduleGen = 0L
        var logMsg: String? = null
        val protectedWork = isProtectedFromBackgroundUnload()
        val engineLoadedNow = isEngineLoaded()
        synchronized(lock) {
            if (startedActivities > 0) {
                startedActivities--
            }
            if (isChangingConfigurations || localeRestartInFlight) {
                if (startedActivities == 0) {
                    changingConfigurations = true
                }
                return
            }
            if (startedActivities == 0) {
                changingConfigurations = false
                val decision = enterBackgroundLocked(
                    source = "activity_stopped",
                    protectedWork = protectedWork,
                    engineLoadedNow = engineLoadedNow,
                )
                scheduleDelayMs = decision.first
                scheduleGen = decision.second
                logMsg = decision.third
            }
        }
        logMsg?.let(log)
        scheduleDelayMs?.let { delayMs ->
            armIdleTimer(scheduleGen, delayMs)
        }
    }

    /**
     * Marks an imminent Activity restart caused by an in-app or OS locale
     * change so the outgoing Activity's `onStop()` is treated identically to a
     * configuration change and never triggers a spurious background unload.
     */
    fun onLocaleRestartInitiated() {
        synchronized(lock) {
            localeRestartInFlight = true
        }
    }

    fun onEngineLoaded() {
        var shouldStartGuard = false
        var scheduleDelayMs: Long? = null
        var scheduleGen = 0L
        var logMsg: String? = null
        val protectedWork = isProtectedFromBackgroundUnload()
        synchronized(lock) {
            unloadDispatchedForResidency = false
            pendingReturnState = null
            if (startedActivities > 0 && !inBackground) {
                if (!guardServiceActive) {
                    shouldStartGuard = true
                }
            } else if (inBackground && !protectedWork && idleTimer == null) {
                scheduleGen = ++idleTimerGeneration
                scheduleDelayMs = idleTimeoutMs
                logMsg = "model finished loading while backgrounded; arming ${idleTimeoutMs}ms idle unload timer"
            }
        }
        logMsg?.let(log)
        if (shouldStartGuard) {
            tryStartGuardService()
        }
        scheduleDelayMs?.let { delayMs ->
            armIdleTimer(scheduleGen, delayMs)
        }
    }

    fun onEngineUnloadedOrDestroyed() {
        var timerToCancel: TimerHandle? = null
        var shouldStopGuard = false
        val engineStillLoaded = isEngineLoaded()
        synchronized(lock) {
            if (!engineStillLoaded) {
                idleTimerGeneration++
                timerToCancel = idleTimer
                idleTimer = null
                if (guardServiceActive) {
                    guardServiceActive = false
                    shouldStopGuard = true
                }
            }
        }
        timerToCancel?.cancel()
        if (shouldStopGuard) {
            stopGuardService()
        }
    }

    fun onTrimMemory(level: Int) {
        when {
            level == TRIM_MEMORY_UI_HIDDEN -> handleUiHiddenTrim()
            level >= TRIM_MEMORY_BACKGROUND -> handleBackgroundSevereMemoryPressure("trim_memory_$level")
            else -> Unit // Foreground RUNNING_* levels stay in MoeMemoryPressure dynamic shrink.
        }
    }

    fun onLowMemory() {
        // Only force full unload when backgrounded; foreground low-memory stays
        // delegated to MoeMemoryPressure dynamic shrink.
        handleBackgroundSevereMemoryPressure("on_low_memory")
    }

    /**
     * Invoked from `HtpLifecycleGuardService.onTaskRemoved()`.
     * Runs immediate bounded graceful teardown unless a user-enabled foreground
     * API service or active image generation is running.
     *
     * @return `true` when bounded teardown was executed, `false` when skipped
     *         because protected foreground API or image work is active.
     */
    fun onTaskRemoved(): Boolean {
        var timerToCancel: TimerHandle? = null
        val protectedWork = isProtectedFromBackgroundUnload()
        var shouldTeardown = false
        synchronized(lock) {
            idleTimerGeneration++
            timerToCancel = idleTimer
            idleTimer = null
            guardServiceActive = false
            if (!protectedWork) {
                unloadDispatchedForResidency = true
                shouldTeardown = true
            }
        }
        timerToCancel?.cancel()
        if (!shouldTeardown) {
            return false
        }
        log("onTaskRemoved: invoking bounded HTP/DMA-BUF teardown")
        tearDownBounded(UnloadReason.TASK_REMOVED)
        return true
    }

    /**
     * Handles `PowerManager.OnThermalStatusChangedListener` updates (API 29+).
     * Cancels active generation and cleanly unloads HTP when status reaches
     * `THERMAL_STATUS_CRITICAL` (or higher), deduplicated until thermal status
     * cools below critical.
     *
     * @return `true` when a thermal unload was triggered, `false` otherwise.
     */
    fun onThermalStatusChanged(status: Int): Boolean {
        if (!isThermalUnloadRequired(status)) {
            synchronized(lock) {
                thermalUnloadLatched = false
            }
            return false
        }
        var timerToCancel: TimerHandle? = null
        var shouldStopGuard = false
        var notifyForegroundNow = false
        val engineLoadedNow = isEngineLoaded()
        synchronized(lock) {
            if (thermalUnloadLatched || unloadDispatchedForResidency || !engineLoadedNow) {
                return false
            }
            thermalUnloadLatched = true
            unloadDispatchedForResidency = true
            idleTimerGeneration++
            timerToCancel = idleTimer
            idleTimer = null
            pendingReturnState = ReturnFromUnloadState(
                reason = UnloadReason.THERMAL_CRITICAL,
                showThermalNotice = true,
            )
            pendingThermalNotice = true
            if (guardServiceActive) {
                guardServiceActive = false
                shouldStopGuard = true
            }
            notifyForegroundNow = !inBackground && startedActivities > 0
        }
        timerToCancel?.cancel()
        log("thermal status=$status (>= CRITICAL): cancelling generation and unloading HTP")
        cancelActiveGeneration()
        unloadAsync(UnloadReason.THERMAL_CRITICAL)
        if (shouldStopGuard) {
            stopGuardService()
        }
        if (notifyForegroundNow) {
            onThermalNoticeTriggered(UnloadReason.THERMAL_CRITICAL)
        }
        return true
    }

    /**
     * Atomically consumes any pending return-from-defensive-unload record so
     * `MainActivity.onResume()` can preserve chat UI, mark `pendingRestore`,
     * and display a deferred thermal notice if it was not already shown.
     */
    fun consumePendingReturnState(): ReturnFromUnloadState? = synchronized(lock) {
        val current = pendingReturnState ?: return@synchronized null
        pendingReturnState = null
        val showNotice = current.showThermalNotice && pendingThermalNotice
        if (showNotice) {
            pendingThermalNotice = false
        }
        current.copy(showThermalNotice = showNotice)
    }

    /**
     * Atomically consumes the one-shot thermal notice flag (used by foreground
     * `MainActivity` when surfacing an immediate thermal unload notice so it
     * will not be repeated on the next `onResume()`).
     */
    fun consumePendingThermalNotice(): Boolean = synchronized(lock) {
        if (!pendingThermalNotice) return@synchronized false
        pendingThermalNotice = false
        pendingReturnState = pendingReturnState?.copy(showThermalNotice = false)
        true
    }

    fun resetForTest() {
        val timerToCancel = synchronized(lock) {
            val handle = idleTimer
            startedActivities = 0
            changingConfigurations = false
            localeRestartInFlight = false
            inBackground = false
            backgroundEnteredAtMs = 0L
            idleTimer = null
            idleTimerGeneration++
            unloadDispatchedForResidency = false
            thermalUnloadLatched = false
            pendingReturnState = null
            pendingThermalNotice = false
            guardServiceActive = false
            handle
        }
        timerToCancel?.cancel()
    }

    private fun handleUiHiddenTrim() {
        var scheduleDelayMs: Long? = null
        var scheduleGen = 0L
        var logMsg: String? = null
        val protectedWork = isProtectedFromBackgroundUnload()
        val engineLoadedNow = isEngineLoaded()
        synchronized(lock) {
            if (startedActivities > 0 && (changingConfigurations || localeRestartInFlight)) {
                return
            }
            if (startedActivities == 0) {
                changingConfigurations = false
                localeRestartInFlight = false
            }
            val decision = enterBackgroundLocked(
                source = "trim_ui_hidden",
                protectedWork = protectedWork,
                engineLoadedNow = engineLoadedNow,
            )
            scheduleDelayMs = decision.first
            scheduleGen = decision.second
            logMsg = decision.third
        }
        logMsg?.let(log)
        scheduleDelayMs?.let { delayMs ->
            armIdleTimer(scheduleGen, delayMs)
        }
    }

    private fun handleBackgroundSevereMemoryPressure(source: String) {
        var timerToCancel: TimerHandle? = null
        var shouldUnload = false
        var shouldStopGuard = false
        val protectedWork = isProtectedFromBackgroundUnload()
        val engineLoadedNow = isEngineLoaded()
        synchronized(lock) {
            if (!inBackground || protectedWork || !engineLoadedNow || unloadDispatchedForResidency) {
                return
            }
            unloadDispatchedForResidency = true
            idleTimerGeneration++
            timerToCancel = idleTimer
            idleTimer = null
            pendingReturnState = ReturnFromUnloadState(
                reason = UnloadReason.BACKGROUND_MEMORY_PRESSURE,
                showThermalNotice = false,
            )
            if (guardServiceActive) {
                guardServiceActive = false
                shouldStopGuard = true
            }
            shouldUnload = true
        }
        timerToCancel?.cancel()
        if (shouldUnload) {
            log("background severe memory pressure ($source): unloading HTP immediately")
            cancelActiveGeneration()
            unloadAsync(UnloadReason.BACKGROUND_MEMORY_PRESSURE)
        }
        if (shouldStopGuard) {
            stopGuardService()
        }
    }

    private fun enterBackgroundLocked(
        source: String,
        protectedWork: Boolean,
        engineLoadedNow: Boolean,
    ): Triple<Long?, Long, String?> {
        val wasInBackground = inBackground
        inBackground = true
        if (!wasInBackground) {
            backgroundEnteredAtMs = clockMs()
        }
        if (protectedWork || !engineLoadedNow || unloadDispatchedForResidency) {
            return Triple(null, 0L, null)
        }
        if (idleTimer != null) {
            return Triple(null, 0L, null)
        }
        val nextGen = ++idleTimerGeneration
        return Triple(
            idleTimeoutMs,
            nextGen,
            "entered background ($source); scheduling ${idleTimeoutMs}ms idle HTP unload",
        )
    }

    private fun armIdleTimer(expectedGen: Long, delayMs: Long) {
        val handle = scheduler.schedule(delayMs) {
            onIdleTimerFired(expectedGen)
        }
        var cancelNewlyCreated = false
        synchronized(lock) {
            if (idleTimerGeneration != expectedGen || !inBackground) {
                cancelNewlyCreated = true
            } else {
                idleTimer = handle
            }
        }
        if (cancelNewlyCreated) {
            handle.cancel()
        }
    }

    private fun onIdleTimerFired(expectedGen: Long) {
        var shouldUnload = false
        var shouldStopGuard = false
        var elapsedMs = 0L
        val protectedWork = isProtectedFromBackgroundUnload()
        val engineLoadedNow = isEngineLoaded()
        synchronized(lock) {
            if (idleTimerGeneration != expectedGen) return
            idleTimerGeneration++
            idleTimer = null
            if (!inBackground || protectedWork || !engineLoadedNow || unloadDispatchedForResidency) {
                return
            }
            unloadDispatchedForResidency = true
            elapsedMs = (clockMs() - backgroundEnteredAtMs).coerceAtLeast(0L)
            pendingReturnState = ReturnFromUnloadState(
                reason = UnloadReason.BACKGROUND_IDLE,
                showThermalNotice = false,
            )
            if (guardServiceActive) {
                guardServiceActive = false
                shouldStopGuard = true
            }
            shouldUnload = true
        }
        if (shouldUnload) {
            log("background idle timer expired after ${elapsedMs}ms: unloading HTP cleanly")
            cancelActiveGeneration()
            unloadAsync(UnloadReason.BACKGROUND_IDLE)
        }
        if (shouldStopGuard) {
            stopGuardService()
        }
    }

    private fun tryStartGuardService() {
        val started = startGuardService()
        if (started) {
            synchronized(lock) {
                guardServiceActive = true
            }
        }
    }

    private fun isProtectedFromBackgroundUnload(): Boolean =
        isLocalApiServiceActive() || isImageApiServiceActive() || isImageGenerationActive()

    companion object {
        const val DEFAULT_BACKGROUND_IDLE_UNLOAD_MS = 60_000L

        // Mirror ComponentCallbacks2.TRIM_MEMORY_* values so pure JVM tests stay
        // independent of Android framework stubs.
        const val TRIM_MEMORY_RUNNING_MODERATE = 5
        const val TRIM_MEMORY_RUNNING_LOW = 10
        const val TRIM_MEMORY_RUNNING_CRITICAL = 15
        const val TRIM_MEMORY_UI_HIDDEN = 20
        const val TRIM_MEMORY_BACKGROUND = 40
        const val TRIM_MEMORY_MODERATE = 60
        const val TRIM_MEMORY_COMPLETE = 80

        // Mirror PowerManager.THERMAL_STATUS_* values (API 29+).
        const val THERMAL_STATUS_NONE = 0
        const val THERMAL_STATUS_LIGHT = 1
        const val THERMAL_STATUS_MODERATE = 2
        const val THERMAL_STATUS_SEVERE = 3
        const val THERMAL_STATUS_CRITICAL = 4
        const val THERMAL_STATUS_EMERGENCY = 5
        const val THERMAL_STATUS_SHUTDOWN = 6

        fun isThermalUnloadRequired(status: Int): Boolean = status >= THERMAL_STATUS_CRITICAL

        /**
         * Pure reload-continuity helper: returns `true` when `MainActivity`
         * returning after a defensive background/thermal unload should mark
         * `pendingRestore = true` so conversation history is replayed on reload
         * while keeping existing chat bubbles visible.
         */
        fun shouldMarkPendingRestoreOnReturn(
            engineIsReady: Boolean,
            hasRestorableConversation: Boolean,
            hasVisibleTurns: Boolean,
        ): Boolean = !engineIsReady && (hasRestorableConversation || hasVisibleTurns)
    }
}
