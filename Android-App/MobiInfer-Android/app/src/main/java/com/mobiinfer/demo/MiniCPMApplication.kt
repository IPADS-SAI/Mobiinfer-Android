package com.mobiinfer.demo

import android.app.Application
import android.content.ComponentCallbacks2
import android.util.Log

/**
 * Process-level memory callback entry point.
 *
 * Callbacks run on the main thread, so this only enqueues requests without
 * calling any llama/JNI API or blocking the UI thread. Actual context work is
 * serialized on LlamaEngine's single-threaded dispatcher at safe points.
 */
class MiniCPMApplication : Application() {
    override fun onCreate() {
        super.onCreate()
        LocaleManager.applyOnAppStart(this)
        ModelPrefsStore.seedDeviceDefaults(this)
        DebugLogBridge.install(this)
        // Persistent pipeline trail: logcat is flooded by the DSP driver while
        // an image model runs, and process deaths must not erase the evidence.
        CriticalLog.install(this)
        // Snapshot any leftover HTP probe marker from a crashed previous launch
        // BEFORE LlamaEngine can start a fresh healthy probe on this run.
        CrashReportStore.captureStartupProbeMarker(this)
        // Persist sanitized uncaught-exception diagnostics so the next launch
        // can ask the user for explicit consent to upload the crash log.
        CrashReportStore.installUncaughtExceptionHandler(this)
        // Track process-wide foreground/background transitions for image stack idle release.
        ImageIdleReleaseController.install(this)
        // Install HTP / DMA-BUF graceful teardown defense lines (swipe-away,
        // background idle/trim unload, and thermal critical pre-emptive unload).
        HtpLifecycleDefenseManager.install(this)
    }

    @Suppress("DEPRECATION")
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        MoeMemoryPressure.onTrimMemory(level)
        ImageIdleReleaseController.onTrimMemory(level)
        HtpLifecycleDefenseManager.onTrimMemory(level)
        if (level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL ||
            level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW
        ) {
            Log.i(TAG, "onTrimMemory level=$level enqueued; snapshot=${MoeMemoryPressure.snapshot()}")
        }
    }

    override fun onLowMemory() {
        super.onLowMemory()
        MoeMemoryPressure.onLowMemory()
        ImageIdleReleaseController.onLowMemory()
        HtpLifecycleDefenseManager.onLowMemory()
        Log.i(TAG, "onLowMemory enqueued; snapshot=${MoeMemoryPressure.snapshot()}")
    }

    companion object {
        private val TAG = MiniCPMApplication::class.java.simpleName
    }
}
