package com.mobiinfer.demo

import android.app.Application
import android.content.ComponentCallbacks2
import android.os.Build
import android.util.Log
import java.io.FileInputStream

/**
 * Process-level memory callback entry point.
 *
 * Callbacks run on the main thread, so this only enqueues requests without
 * calling any llama/JNI API or blocking the UI thread. Actual context work is
 * serialized on LlamaEngine's single-threaded dispatcher at safe points.
 */
class MiniCPMApplication : Application() {
    private var probeProcess = false

    override fun onCreate() {
        super.onCreate()
        probeProcess = isProbeProcess()
        if (probeProcess) return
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
        if (probeProcess) return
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
        if (probeProcess) return
        MoeMemoryPressure.onLowMemory()
        ImageIdleReleaseController.onLowMemory()
        HtpLifecycleDefenseManager.onLowMemory()
        Log.i(TAG, "onLowMemory enqueued; snapshot=${MoeMemoryPressure.snapshot()}")
    }

    companion object {
        private val TAG = MiniCPMApplication::class.java.simpleName

        internal fun isProbeProcessName(processName: String?): Boolean {
            val name = processName.orEmpty()
            return name.endsWith(":probe_htp") || name.endsWith(":probe_vk")
        }
    }

    private fun isProbeProcess(): Boolean {
        val processName = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            getProcessName()
        } else {
            runCatching {
                FileInputStream("/proc/self/cmdline").use { input ->
                    val bytes = input.readBytes()
                    bytes.takeWhile { it.toInt() != 0 }.toByteArray().toString(Charsets.UTF_8)
                }
            }.getOrDefault("")
        }
        return isProbeProcessName(processName)
    }
}
