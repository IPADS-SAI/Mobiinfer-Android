package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import java.util.concurrent.ExecutionException
import java.util.concurrent.FutureTask
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException

/**
 * Pure JVM-testable state machine coordinating the three Android HTP / DMA-BUF
 * graceful-teardown defense lines:
 *
 * 1. **Swipe-away (`onTaskRemoved`)**: immediate bounded teardown when no
 *    foreground API service or active image generation is running.
 * 2. **Background idle + severe background memory trim**: cancellable 60-second
 *    idle auto-unload timer on background transitions (skipping configuration
 *    changes and bounded locale restarts), plus immediate full unload on
 *    background `TRIM_MEMORY_BACKGROUND` / `TRIM_MEMORY_COMPLETE` /
 *    `onLowMemory()`. Foreground `onTrimMemory()` / `onLowMemory()` never force
 *    full unload so [MoeMemoryPressure] foreground dynamic shrink stays intact.
 * 3. **Thermal diagnostics**: warn only by default (#820). Keep the pre-emptive
 *    unload policy available for explicit testing while investigating vendor thresholds.
 *
 * Locking invariant:
 * - [lock] guards ONLY fast in-memory state transitions and is NEVER held while
 *   invoking injected callbacks, timers, engine unloads, or Android IPC.
 */
internal class HtpLifecycleDefenseController(
    private val idleTimeoutMs: Long = DEFAULT_BACKGROUND_IDLE_UNLOAD_MS,
    private val localeRestartGraceMs: Long = DEFAULT_LOCALE_RESTART_GRACE_MS,
    private val scheduler: DefenseScheduler,
    private val clockMs: () -> Long = { System.nanoTime() / 1_000_000L },
    private val isLocalApiServiceActive: () -> Boolean,
    private val isImageApiServiceActive: () -> Boolean,
    private val isImageGenerationActive: () -> Boolean,
    private val isGenerationActive: () -> Boolean = { false },
    private val isNonOmniEngineLoaded: () -> Boolean,
    private val cancelActiveGeneration: () -> Unit,
    private val unloadAsync: (UnloadReason, Long) -> Unit,
    private val tearDownBounded: (UnloadReason) -> Unit,
    private val startGuardService: () -> Boolean,
    private val stopGuardService: () -> Unit,
    private val onThermalNoticeTriggered: (UnloadReason) -> Unit = {},
    private val thermalUnloadEnabled: Boolean = DEFAULT_THERMAL_UNLOAD_ENABLED,
    private val warnThermal: (String) -> Unit,
    private val log: (String) -> Unit = {},
    /**
     * Optional monotonic-ms run-affinity keep-warm deadline for background-idle
     * unload only. Default MIN_VALUE = old behavior. This never blocks
     * pressure/thermal/task-removed unloads, which do not consult this lease.
     */
    private val keepWarmUntilMs: () -> Long = { Long.MIN_VALUE },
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

    private class OmniSession(val teardown: () -> Unit) {
        var task: FutureTask<Unit>? = null
    }

    private val lock = Any()
    private var omniSession: OmniSession? = null
    private var startedActivities = 0
    private var changingConfigurations = false
    private var localeRestartDeadlineMs = 0L
    private var inBackground = false
    private var backgroundEnteredAtMs = 0L
    private var idleTimer: TimerHandle? = null
    private var idleTimerGeneration = 0L
    private var unloadDispatchedForResidency = false
    private var unloadInFlightToken = 0L
    private var unloadInFlightReason: UnloadReason? = null
    private var nextUnloadToken = 1L
    private var thermalUnloadLatched = false
    private var pendingReturnState: ReturnFromUnloadState? = null
    private var pendingThermalNotice = false
    private var guardServiceActive = false
    private var guardStartGeneration = 0L

    val isInBackground: Boolean
        get() = synchronized(lock) { inBackground }

    val hasPendingIdleTimer: Boolean
        get() = synchronized(lock) { idleTimer != null }

    val isGuardServiceActive: Boolean
        get() = synchronized(lock) { guardServiceActive }

    val isUnloadInFlight: Boolean
        get() = synchronized(lock) { unloadInFlightToken != 0L }

    fun registerOmniSession(onTaskRemovedTeardown: () -> Unit) {
        synchronized(lock) {
            check(omniSession == null) { "An Omni session is already registered" }
            omniSession = OmniSession(onTaskRemovedTeardown)
        }
        onEngineLoaded()
    }

    fun unregisterOmniSession() {
        synchronized(lock) {
            // A running hook keeps the residency fence until its teardown has returned.
            if (omniSession?.task?.isDone == false) return
            omniSession = null
        }
        onEngineUnloadedOrDestroyed()
        if (isInBackground) handleUiHiddenTrim()
    }

    fun isOmniSessionActive(): Boolean = synchronized(lock) { omniSession != null }

    fun isAnyHtpEngineResident(): Boolean = isOmniSessionActive() || isNonOmniEngineLoaded()

    fun awaitOmniTeardownBounded(timeoutMs: Long): Boolean {
        var taskToStart: FutureTask<Unit>? = null
        val task = synchronized(lock) {
            val session = omniSession ?: return true
            session.task ?: FutureTask {
                session.teardown()
                synchronized(lock) {
                    omniSession = null
                }
                onEngineUnloadedOrDestroyed()
            }.also {
                session.task = it
                taskToStart = it
            }
        }
        taskToStart?.let {
            Thread(it, "Omni-task-removal").apply { isDaemon = true }.start()
        }
        return try {
            task.get(timeoutMs.coerceIn(0L, TASK_REMOVED_OMNI_TIMEOUT_MS), TimeUnit.MILLISECONDS)
            !isOmniSessionActive()
        } catch (_: TimeoutException) {
            false
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
            false
        } catch (e: ExecutionException) {
            log("Omni teardown failed: ${e.cause?.javaClass?.simpleName}")
            false
        }
    }

    data class TaskRemovalTeardownResult(val omniOk: Boolean, val llamaOk: Boolean, val imageOk: Boolean)

    fun performBoundedTaskRemovedTeardown(
        tearDownLlama: (Long) -> Boolean,
        tearDownImage: (Long) -> Boolean,
    ): TaskRemovalTeardownResult {
        val deadlineMs = clockMs() + TASK_REMOVED_TOTAL_TIMEOUT_MS
        val omniOk = awaitOmniTeardownBounded(TASK_REMOVED_OMNI_TIMEOUT_MS)
        val llamaTimeoutMs = (deadlineMs - clockMs() - TASK_REMOVED_IMAGE_MIN_TIMEOUT_MS)
            .coerceIn(0L, TASK_REMOVED_LLAMA_TIMEOUT_MS)
        // Omni may still own a borrowed model after a timeout or failed hook.
        val llamaOk = omniOk && !isOmniSessionActive() && tearDownLlama(llamaTimeoutMs)
        val imageOk = tearDownImage((deadlineMs - clockMs()).coerceAtLeast(0L))
        return TaskRemovalTeardownResult(omniOk, llamaOk, imageOk)
    }

    fun onActivityStarted() {
        var timerToCancel: TimerHandle? = null
        var shouldStartGuard = false
        var startGuardGen = 0L
        var logMsg: String? = null
        val engineLoadedNow = isAnyHtpEngineResident()
        synchronized(lock) {
            startedActivities++
            changingConfigurations = false
            localeRestartDeadlineMs = 0L
            if (inBackground || idleTimer != null) {
                inBackground = false
                idleTimerGeneration++
                timerToCancel = idleTimer
                idleTimer = null
                if (timerToCancel != null) {
                    logMsg = "cancelled background idle unload timer on foreground resume"
                }
            }
            // Do not start the guard service while a defensive unload is still in flight;
            // if a background unload aborts on foreground return, onAsyncUnloadFinished()
            // will start the guard service once the in-flight marker clears.
            if (engineLoadedNow && !guardServiceActive && unloadInFlightToken == 0L && !unloadDispatchedForResidency) {
                shouldStartGuard = true
                startGuardGen = guardStartGeneration
            }
        }
        timerToCancel?.cancel()
        logMsg?.let(log)
        if (shouldStartGuard) {
            tryStartGuardService(startGuardGen)
        }
    }

    fun onActivityStopped(isChangingConfigurations: Boolean) {
        var scheduleDelayMs: Long? = null
        var scheduleGen = 0L
        var logMsg: String? = null
        val nowMs = clockMs()
        val protectedWork = isProtectedFromBackgroundUnload()
        val engineLoadedNow = isAnyHtpEngineResident()
        synchronized(lock) {
            if (startedActivities > 0) {
                startedActivities--
            }
            if (isChangingConfigurations) {
                if (startedActivities == 0) {
                    changingConfigurations = true
                }
                return
            }
            if (isLocaleRestartActiveLocked(nowMs)) {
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
     * Arms a short monotonic grace window for an imminent Activity restart
     * caused by an in-app or OS locale change so the outgoing Activity's
     * `onStop()` never triggers a spurious background unload, while expiring
     * automatically if the restart never completes.
     */
    fun onLocaleRestartInitiated() {
        val deadline = clockMs() + localeRestartGraceMs.coerceAtLeast(0L)
        synchronized(lock) {
            localeRestartDeadlineMs = deadline
        }
    }

    /** Clears the locale-restart grace deadline immediately if `startActivity()` fails. */
    fun onLocaleRestartFailed() {
        synchronized(lock) {
            localeRestartDeadlineMs = 0L
        }
    }

    fun onEngineLoaded() {
        var shouldStartGuard = false
        var startGuardGen = 0L
        var scheduleDelayMs: Long? = null
        var scheduleGen = 0L
        var logMsg: String? = null
        val protectedWork = isProtectedFromBackgroundUnload()
        synchronized(lock) {
            // Never clear a pending/in-flight THERMAL_CRITICAL unload or its return
            // notice when an overlapping loadModel() finishes right before the queued
            // thermal unload drains on the native dispatcher.
            if (unloadInFlightReason == UnloadReason.THERMAL_CRITICAL) {
                return
            }
            if (unloadInFlightToken != 0L) {
                if (inBackground) {
                    // Still backgrounded with a background unload already in flight;
                    // let the queued unload complete instead of cancelling it.
                    return
                }
                // Returned to foreground and loaded a fresh model: invalidate the
                // stale background unload token so it cannot unload this new model.
                unloadInFlightToken = 0L
                unloadInFlightReason = null
            }
            unloadDispatchedForResidency = false
            pendingReturnState = null
            if (startedActivities > 0 && !inBackground) {
                if (!guardServiceActive) {
                    shouldStartGuard = true
                    startGuardGen = guardStartGeneration
                }
            } else if (inBackground && !protectedWork && !isGenerationActive() && idleTimer == null) {
                scheduleGen = ++idleTimerGeneration
                scheduleDelayMs = idleTimeoutMs
                logMsg = "model finished loading while backgrounded; arming ${idleTimeoutMs}ms idle unload timer"
            }
        }
        logMsg?.let(log)
        if (shouldStartGuard) {
            tryStartGuardService(startGuardGen)
        }
        scheduleDelayMs?.let { delayMs ->
            armIdleTimer(scheduleGen, delayMs)
        }
    }

    /** Reconcile the idle deadline when the first job starts or the last job drains. */
    fun onGenerationStateChanged() {
        val engineLoadedNow = isAnyHtpEngineResident()
        val protectedWork = isProtectedFromBackgroundUnload()
        val (timerToCancel, scheduleGen) = synchronized(lock) {
            if (!inBackground) return
            val timer = idleTimer
            idleTimer = null
            val gen = ++idleTimerGeneration
            val mayUnload = !isGenerationActive() && !protectedWork &&
                engineLoadedNow && !unloadDispatchedForResidency
            if (mayUnload) backgroundEnteredAtMs = clockMs()
            timer to if (mayUnload) gen else null
        }
        timerToCancel?.cancel()
        scheduleGen?.let { armIdleTimer(it, idleTimeoutMs) }
    }

    fun onEngineUnloadedOrDestroyed() {
        var timerToCancel: TimerHandle? = null
        var shouldStopGuard = false
        val engineStillLoaded = isAnyHtpEngineResident()
        synchronized(lock) {
            if (!engineStillLoaded) {
                idleTimerGeneration++
                timerToCancel = idleTimer
                idleTimer = null
                guardStartGeneration++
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

    /**
     * Called from `HtpLifecycleGuardService.onDestroy()` so an OS-initiated
     * service stop clears stale [guardServiceActive] state and allows the next
     * foreground entry or model load to re-arm the guard cleanly.
     */
    fun onGuardServiceDestroyed() {
        synchronized(lock) {
            guardStartGeneration++
            guardServiceActive = false
        }
    }

    /**
     * Re-validated by [HtpLifecycleDefenseManager] right before executing an
     * async unload (and again on `LlamaEngine`'s native dispatcher): aborts
     * background unloads if the app already returned to foreground, a protected
     * API service / image draw started, or a fresh foreground load superseded
     * the token.
     */
    fun shouldExecuteAsyncUnload(token: Long, reason: UnloadReason): Boolean {
        val protectedWork = if (reason == UnloadReason.THERMAL_CRITICAL) {
            false
        } else {
            isProtectedFromBackgroundUnload()
        }
        return synchronized(lock) {
            if (token == 0L || unloadInFlightToken != token) {
                return@synchronized false
            }
            if (reason == UnloadReason.THERMAL_CRITICAL) {
                true
            } else {
                inBackground && !protectedWork && !isGenerationActive()
            }
        }
    }

    /**
     * Always invoked in `finally` when an async unload coroutine completes or
     * aborts cleanly. Clears the in-flight unload token and reconciles guard
     * service residency.
     */
    fun onAsyncUnloadFinished(token: Long, actuallyUnloaded: Boolean) {
        var shouldStartGuard = false
        var startGuardGen = 0L
        var shouldStopGuard = false
        var rearmIdle = false
        val engineLoadedNow = isAnyHtpEngineResident()
        synchronized(lock) {
            if (token != 0L && unloadInFlightToken == token) {
                val finishedReason = unloadInFlightReason
                unloadInFlightToken = 0L
                unloadInFlightReason = null
                if (!actuallyUnloaded) {
                    unloadDispatchedForResidency = false
                    rearmIdle = inBackground && finishedReason != UnloadReason.THERMAL_CRITICAL
                    if (pendingReturnState?.reason == finishedReason &&
                        finishedReason != UnloadReason.THERMAL_CRITICAL
                    ) {
                        pendingReturnState = null
                    }
                }
            }
            if (engineLoadedNow && startedActivities > 0 && !inBackground &&
                unloadInFlightToken == 0L && !unloadDispatchedForResidency && !guardServiceActive
            ) {
                shouldStartGuard = true
                startGuardGen = guardStartGeneration
            } else if (!engineLoadedNow && guardServiceActive) {
                guardStartGeneration++
                guardServiceActive = false
                shouldStopGuard = true
            }
        }
        if (rearmIdle) onGenerationStateChanged()
        if (shouldStopGuard) {
            stopGuardService()
        } else if (shouldStartGuard) {
            tryStartGuardService(startGuardGen)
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
        val protectedWork = hasActiveApiOrImageWork()
        var shouldTeardown = false
        synchronized(lock) {
            idleTimerGeneration++
            timerToCancel = idleTimer
            idleTimer = null
            guardStartGeneration++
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

    /** Returns true only when this callback dispatched a model unload. */
    fun onThermalStatusChanged(status: Int): Boolean {
        if (!thermalUnloadEnabled) {
            if (status >= THERMAL_STATUS_CRITICAL) {
                warnThermal("thermal status=$status (>= CRITICAL): log only, skipping cancellation and HTP unload")
            }
            return false
        }
        if (status < THERMAL_STATUS_CRITICAL) {
            synchronized(lock) {
                thermalUnloadLatched = false
            }
            return false
        }
        var timerToCancel: TimerHandle? = null
        var shouldStopGuard = false
        var notifyForegroundNow = false
        var unloadToken = 0L
        val engineLoadedNow = isAnyHtpEngineResident()
        synchronized(lock) {
            if (thermalUnloadLatched || unloadDispatchedForResidency || !engineLoadedNow) {
                return false
            }
            thermalUnloadLatched = true
            unloadDispatchedForResidency = true
            unloadToken = nextUnloadToken++
            unloadInFlightToken = unloadToken
            unloadInFlightReason = UnloadReason.THERMAL_CRITICAL
            idleTimerGeneration++
            timerToCancel = idleTimer
            idleTimer = null
            pendingReturnState = ReturnFromUnloadState(
                reason = UnloadReason.THERMAL_CRITICAL,
                showThermalNotice = true,
            )
            pendingThermalNotice = true
            // Thermal unload can release the image stack while Omni still needs swipe-away protection.
            if (omniSession == null) {
                guardStartGeneration++
                if (guardServiceActive) {
                    guardServiceActive = false
                    shouldStopGuard = true
                }
            }
            notifyForegroundNow = !inBackground && startedActivities > 0
        }
        timerToCancel?.cancel()
        log("thermal status=$status (>= CRITICAL): cancelling generation and unloading HTP")
        cancelActiveGeneration()
        unloadAsync(UnloadReason.THERMAL_CRITICAL, unloadToken)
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
            localeRestartDeadlineMs = 0L
            inBackground = false
            backgroundEnteredAtMs = 0L
            idleTimer = null
            idleTimerGeneration++
            unloadDispatchedForResidency = false
            unloadInFlightToken = 0L
            unloadInFlightReason = null
            thermalUnloadLatched = false
            pendingReturnState = null
            pendingThermalNotice = false
            guardServiceActive = false
            guardStartGeneration++
            handle
        }
        timerToCancel?.cancel()
    }

    private fun isLocaleRestartActiveLocked(nowMs: Long): Boolean {
        if (localeRestartDeadlineMs == 0L) return false
        if (nowMs <= localeRestartDeadlineMs) return true
        localeRestartDeadlineMs = 0L
        return false
    }

    private fun handleUiHiddenTrim() {
        var scheduleDelayMs: Long? = null
        var scheduleGen = 0L
        var logMsg: String? = null
        val nowMs = clockMs()
        val protectedWork = isProtectedFromBackgroundUnload()
        val engineLoadedNow = isAnyHtpEngineResident()
        synchronized(lock) {
            if (startedActivities > 0 && (changingConfigurations || isLocaleRestartActiveLocked(nowMs))) {
                return
            }
            if (startedActivities == 0) {
                changingConfigurations = false
                localeRestartDeadlineMs = 0L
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
        var unloadToken = 0L
        var shouldStopGuard = false
        val protectedWork = isProtectedFromBackgroundUnload()
        val engineLoadedNow = isAnyHtpEngineResident()
        synchronized(lock) {
            if (!inBackground || protectedWork || isGenerationActive() || !engineLoadedNow || unloadDispatchedForResidency) {
                return
            }
            unloadDispatchedForResidency = true
            unloadToken = nextUnloadToken++
            unloadInFlightToken = unloadToken
            unloadInFlightReason = UnloadReason.BACKGROUND_MEMORY_PRESSURE
            idleTimerGeneration++
            timerToCancel = idleTimer
            idleTimer = null
            pendingReturnState = ReturnFromUnloadState(
                reason = UnloadReason.BACKGROUND_MEMORY_PRESSURE,
                showThermalNotice = false,
            )
            guardStartGeneration++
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
            unloadAsync(UnloadReason.BACKGROUND_MEMORY_PRESSURE, unloadToken)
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
        if (protectedWork || isGenerationActive() || !engineLoadedNow || unloadDispatchedForResidency) {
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
            if (idleTimerGeneration != expectedGen || !inBackground || isGenerationActive()) {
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
        var unloadToken = 0L
        var shouldStopGuard = false
        var elapsedMs = 0L
        var leaseReArmGeneration = 0L
        var leaseReArmDelayMs = 0L
        val protectedWork = isProtectedFromBackgroundUnload()
        val engineLoadedNow = isAnyHtpEngineResident()
        synchronized(lock) {
            if (idleTimerGeneration != expectedGen) return
            idleTimerGeneration++
            idleTimer = null
            if (!inBackground || protectedWork || isGenerationActive() || !engineLoadedNow || unloadDispatchedForResidency) {
                return
            }
            // Guard the subtraction: Long.MIN_VALUE - now would wrap positive.
            val nowMs = clockMs()
            val leaseUntilMs = keepWarmUntilMs()
            val leaseRemainingMs = if (leaseUntilMs > nowMs) leaseUntilMs - nowMs else 0L
            if (leaseRemainingMs > 0L) {
                // Time-based background idle only: a run-affinity keep-warm lease
                // defers the unload to its deadline, then the normal unload fires.
                // Pressure/thermal/task-removed paths never consult this lease.
                leaseReArmGeneration = idleTimerGeneration
                leaseReArmDelayMs = leaseRemainingMs
            } else {
                unloadDispatchedForResidency = true
                unloadToken = nextUnloadToken++
                unloadInFlightToken = unloadToken
                unloadInFlightReason = UnloadReason.BACKGROUND_IDLE
                elapsedMs = (nowMs - backgroundEnteredAtMs).coerceAtLeast(0L)
                pendingReturnState = ReturnFromUnloadState(
                    reason = UnloadReason.BACKGROUND_IDLE,
                    showThermalNotice = false,
                )
                guardStartGeneration++
                if (guardServiceActive) {
                    guardServiceActive = false
                    shouldStopGuard = true
                }
                shouldUnload = true
            }
        }
        if (leaseReArmDelayMs > 0L) {
            log("background idle unload deferred: run-affinity keep-warm lease active for ${leaseReArmDelayMs}ms")
            armIdleTimer(leaseReArmGeneration, leaseReArmDelayMs)
            return
        }
        if (shouldUnload) {
            log("background idle timer expired after ${elapsedMs}ms: unloading HTP cleanly")
            cancelActiveGeneration()
            unloadAsync(UnloadReason.BACKGROUND_IDLE, unloadToken)
        }
        if (shouldStopGuard) {
            stopGuardService()
        }
    }

    private fun tryStartGuardService(expectedGuardGen: Long) {
        val started = startGuardService()
        if (!started) return
        val engineLoadedNow = isAnyHtpEngineResident()
        val stillValid = synchronized(lock) {
            val valid = guardStartGeneration == expectedGuardGen &&
                engineLoadedNow &&
                startedActivities > 0 &&
                !inBackground &&
                unloadInFlightToken == 0L &&
                !unloadDispatchedForResidency
            guardServiceActive = valid
            valid
        }
        if (!stillValid) {
            stopGuardService()
        }
    }

    private fun isProtectedFromBackgroundUnload(): Boolean =
        isOmniSessionActive() || hasActiveApiOrImageWork()

    private fun hasActiveApiOrImageWork(): Boolean =
        isLocalApiServiceActive() || isImageApiServiceActive() || isImageGenerationActive()

    companion object {
        const val TASK_REMOVED_OMNI_TIMEOUT_MS = 2_000L
        private const val TASK_REMOVED_TOTAL_TIMEOUT_MS = 4_000L
        private const val TASK_REMOVED_LLAMA_TIMEOUT_MS = 3_500L
        private const val TASK_REMOVED_IMAGE_MIN_TIMEOUT_MS = 250L

        const val DEFAULT_BACKGROUND_IDLE_UNLOAD_MS = 60_000L
        const val DEFAULT_LOCALE_RESTART_GRACE_MS = 8_000L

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

        // Temporary app-level bypass for #820. Android thermal mitigation remains active.
        const val DEFAULT_THERMAL_UNLOAD_ENABLED = false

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
