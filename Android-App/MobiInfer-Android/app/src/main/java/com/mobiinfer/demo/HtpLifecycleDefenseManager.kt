package com.mobiinfer.demo

import android.app.Activity
import android.app.Application
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.util.Log
import androidx.annotation.RequiresApi
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.launch
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Process-wide Android wiring for [HtpLifecycleDefenseController].
 *
 * Installed once in [MiniCPMApplication.onCreate], this object connects:
 * - `Application.ActivityLifecycleCallbacks` for foreground/background tracking
 *   (skipping configuration changes and in-app/OS locale restarts),
 * - [HtpLifecycleGuardService] for recents swipe-away (`onTaskRemoved`) bounded
 *   graceful HTP / DMA-BUF teardown,
 * - `PowerManager.OnThermalStatusChangedListener` (API 29+) for thermal diagnostics.
 */
object HtpLifecycleDefenseManager {
    private const val TAG = "HtpLifecycleDefense"

    private val installed = AtomicBoolean(false)
    private val defenseScope = CoroutineScope(Dispatchers.IO + SupervisorJob())

    @Volatile
    private var appContext: android.content.Context? = null

    private val _thermalUnloadEvents = MutableSharedFlow<HtpLifecycleDefenseController.UnloadReason>(
        extraBufferCapacity = 4,
    )
    internal val thermalUnloadEvents: SharedFlow<HtpLifecycleDefenseController.UnloadReason> =
        _thermalUnloadEvents.asSharedFlow()

    internal val controller = HtpLifecycleDefenseController(
        idleTimeoutMs = HtpLifecycleDefenseController.DEFAULT_BACKGROUND_IDLE_UNLOAD_MS,
        scheduler = HtpLifecycleDefenseController.CoroutineDefenseScheduler(defenseScope),
        isLocalApiServiceActive = {
            LocalApiForegroundService.isForegroundActive ||
                LlamaEngine.getInstanceOrNull()?.isLocalApiUserExposed == true
        },
        isImageApiServiceActive = {
            ImageApiForegroundService.isForegroundActive || ImageLocalApiController.isRunning
        },
        isImageGenerationActive = { DualStackArbitrator.isProcessImageBusy() },
        isGenerationActive = GenerationForegroundService::isActive,
        isNonOmniEngineLoaded = { isNonOmniHtpEngineResident() },
        cancelActiveGeneration = {
            LlamaEngine.getInstanceOrNull()?.cancelGeneration()
        },
        unloadAsync = { reason, token ->
            dispatchAsyncUnload(reason, token)
        },
        tearDownBounded = { reason ->
            performBoundedTaskRemovedTeardown(reason)
        },
        startGuardService = {
            val ctx = appContext
            if (ctx != null) HtpLifecycleGuardService.startIfAllowed(ctx) else false
        },
        stopGuardService = {
            appContext?.let { HtpLifecycleGuardService.stop(it) }
        },
        onThermalNoticeTriggered = { reason ->
            _thermalUnloadEvents.tryEmit(reason)
        },
        warnThermal = { msg ->
            CriticalLog.log("htp-defense", msg)
            Log.w(TAG, msg)
        },
        log = { msg ->
            CriticalLog.log("htp-defense", msg)
            try {
                Log.i(TAG, msg)
            } catch (_: RuntimeException) {
            }
        },
        // RunAffinityLease stores monotonic-ns deadlines; this controller uses a
        // monotonic-ms clock (System.nanoTime() / 1_000_000 in production).
        keepWarmUntilMs = { RunAffinityLease.keepWarmUntilNs(RunStackKind.LLM) / 1_000_000L },
    )

    fun install(application: Application) {
        if (!installed.compareAndSet(false, true)) return
        appContext = application.applicationContext
        application.registerActivityLifecycleCallbacks(object : Application.ActivityLifecycleCallbacks {
            override fun onActivityCreated(activity: Activity, savedInstanceState: Bundle?) = Unit
            override fun onActivityStarted(activity: Activity) = controller.onActivityStarted()
            override fun onActivityResumed(activity: Activity) = Unit
            override fun onActivityPaused(activity: Activity) = Unit
            override fun onActivityStopped(activity: Activity) =
                controller.onActivityStopped(activity.isChangingConfigurations)
            override fun onActivitySaveInstanceState(activity: Activity, outState: Bundle) = Unit
            override fun onActivityDestroyed(activity: Activity) = Unit
        })
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            Api29ThermalHelper.register(application) { status ->
                OmniWarmSessions.onThermalLevelChanged(status)
                controller.onThermalStatusChanged(status)
            }
        }
    }

    fun onTrimMemory(level: Int) {
        OmniWarmSessions.onTrimMemory()
        controller.onTrimMemory(level)
    }

    fun onLowMemory() {
        OmniWarmSessions.onLowMemory()
        controller.onLowMemory()
    }

    fun onLocaleRestartInitiated() = controller.onLocaleRestartInitiated()

    fun onLocaleRestartFailed() = controller.onLocaleRestartFailed()

    internal fun onGenerationStateChanged() = controller.onGenerationStateChanged()

    fun onEngineLoaded() = controller.onEngineLoaded()

    fun onEngineUnloadedOrDestroyed() {
        OmniWarmSessions.evictAll()
        controller.onEngineUnloadedOrDestroyed()
    }

    /**
     * Registers the one resident Omni session. The hook runs on a worker and must return
     * only after native teardown and any borrowed-model release have completed. It must
     * be safe to call during ordinary shutdown and able to finish independently of main.
     */
    fun registerOmniSession(onTaskRemovedTeardown: () -> Unit) =
        controller.registerOmniSession(onTaskRemovedTeardown)

    /** Call after normal native teardown and borrowed-model release have completed. */
    fun unregisterOmniSession() = controller.unregisterOmniSession()

    fun isOmniSessionActive(): Boolean = controller.isOmniSessionActive()

    /** Starts registered teardown if needed and waits up to two seconds for safe release. */
    fun awaitOmniTeardownBounded(timeoutMs: Long = 2_000L): Boolean =
        controller.awaitOmniTeardownBounded(timeoutMs)

    fun onGuardServiceDestroyed() = controller.onGuardServiceDestroyed()

    fun onTaskRemoved(): Boolean {
        OmniWarmSessions.evictAll()
        return controller.onTaskRemoved()
    }

    internal fun consumePendingReturnUnload(): HtpLifecycleDefenseController.ReturnFromUnloadState? =
        controller.consumePendingReturnState()

    internal fun consumePendingThermalNotice(): Boolean =
        controller.consumePendingThermalNotice()

    private fun isNonOmniHtpEngineResident(): Boolean {
        val llama = LlamaEngine.getInstanceOrNull()
        val llamaLoaded = llama != null && llama.isLoadedForLifecycleDefense()
        return llamaLoaded || DualStackArbitrator.isProcessImageLoaded()
    }

    private fun dispatchAsyncUnload(reason: HtpLifecycleDefenseController.UnloadReason, token: Long) {
        if (reason == HtpLifecycleDefenseController.UnloadReason.THERMAL_CRITICAL) {
            GenerationForegroundService.cancelActiveWork()
        }
        defenseScope.launch {
            var actuallyUnloaded = false
            try {
                if (!controller.shouldExecuteAsyncUnload(token, reason)) {
                    return@launch
                }
                OmniWarmSessions.evictAndAwait()
                val llama = LlamaEngine.getInstanceOrNull()
                if (llama != null && llama.isLoadedForLifecycleDefense() && !isOmniSessionActive()) {
                    try {
                        val unloaded = llama.unloadForLifecycleDefense(
                            reason = reason.wireName,
                            shouldProceed = {
                                !isOmniSessionActive() && controller.shouldExecuteAsyncUnload(token, reason)
                            },
                        )
                        if (unloaded) {
                            actuallyUnloaded = true
                        }
                    } catch (e: CancellationException) {
                        throw e
                    } catch (t: Throwable) {
                        Log.w(TAG, "Async LlamaEngine unload failed (${reason.wireName})", t)
                    }
                }
                if (!controller.shouldExecuteAsyncUnload(token, reason)) {
                    return@launch
                }
                if (reason == HtpLifecycleDefenseController.UnloadReason.THERMAL_CRITICAL) {
                    // Delegates to ImageIdleReleaseController so an idle image stack
                    // frees immediately while an active draw finishes without UAF.
                    ImageIdleReleaseController.onLowMemory()
                    actuallyUnloaded = true
                } else {
                    val imageEngine = ImageEngine.getInstanceOrNull()
                    if (imageEngine != null && imageEngine.isLoaded && !imageEngine.isDestroyed) {
                        try {
                            if (DualStackArbitrator.releaseIdleImageEngineIfUnowned(imageEngine)) {
                                actuallyUnloaded = true
                            }
                        } catch (e: CancellationException) {
                            throw e
                        } catch (t: Throwable) {
                            Log.w(TAG, "Async idle ImageEngine release failed (${reason.wireName})", t)
                        }
                    }
                }
            } finally {
                controller.onAsyncUnloadFinished(token, actuallyUnloaded)
            }
        }
    }

    private fun performBoundedTaskRemovedTeardown(reason: HtpLifecycleDefenseController.UnloadReason) {
        val startMs = System.nanoTime() / 1_000_000L
        val result = controller.performBoundedTaskRemovedTeardown(
            tearDownLlama = { LlamaEngine.tearDownForTaskRemovalBounded(it) },
            tearDownImage = { ImageEngine.tearDownIdleForTaskRemovalBounded(it) },
        )
        val elapsedMs = (System.nanoTime() / 1_000_000L) - startMs
        val summary = "onTaskRemoved teardown (${reason.wireName}): " +
            "omniOk=${result.omniOk} llamaOk=${result.llamaOk} imageOk=${result.imageOk} elapsedMs=$elapsedMs"
        CriticalLog.log("htp-defense", summary)
        try {
            Log.i(TAG, summary)
        } catch (_: RuntimeException) {
        }
    }

    @RequiresApi(Build.VERSION_CODES.Q)
    private object Api29ThermalHelper {
        fun register(application: Application, onStatusChanged: (Int) -> Unit) {
            try {
                val pm = application.getSystemService(PowerManager::class.java) ?: return
                onStatusChanged(pm.currentThermalStatus)
                pm.addThermalStatusListener(PowerManager.OnThermalStatusChangedListener { status ->
                    onStatusChanged(status)
                })
                CriticalLog.log("htp-defense", "registered PowerManager thermal status listener")
            } catch (t: Throwable) {
                Log.w(TAG, "Failed to register PowerManager thermal status listener", t)
            }
        }
    }
}
