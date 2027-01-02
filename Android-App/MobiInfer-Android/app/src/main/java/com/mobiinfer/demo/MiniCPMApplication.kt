package com.mobiinfer.demo

import android.app.Activity
import android.app.ActivityManager
import android.app.Application
import android.content.ComponentCallbacks2
import android.os.Build
import android.os.Bundle
import android.system.Os
import android.util.Log
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.File
import java.io.FileInputStream

/**
 * Process-level memory callback entry point.
 *
 * Callbacks run on the main thread, so this only enqueues requests without
 * calling any llama/JNI API or blocking the UI thread. Actual context work is
 * serialized on LlamaEngine's single-threaded dispatcher at safe points.
 */
class MiniCPMApplication : Application() {
    private val _isInBackground = MutableStateFlow(false)
    internal val isInBackground = _isInBackground.asStateFlow()
    private var visibleModelManagers = 0
    internal val isModelManagerVisible: Boolean
        get() = visibleModelManagers > 0
    private var probeProcess = false
    internal var detectedProcessName: String? = null
        private set

    private val warmConfigListener = android.content.SharedPreferences.OnSharedPreferenceChangeListener { _, key ->
        if (key == ModelPrefsStore.KEY_SELECTED_MODEL || key == OmniVoicePresetRegistry.PREF_SELECTED_PRESET_ID) {
            OmniWarmSessions.onConfigChanged()
        }
    }

    override fun onCreate() {
        super.onCreate()
        probeProcess = isProbeProcess()
        if (probeProcess) return
        configureVulkanPipelineCache()
        LocaleManager.applyOnAppStart(this)
        ModelPrefsStore.seedDeviceDefaults(this)
        // Restore the last local-GGUF scan snapshot synchronously so a selected
        // scanned model still resolves before the first async filesystem scan.
        ScannedModelRegistry.loadCached(this)
        CoroutineScope(Dispatchers.IO).launch {
            runCatchingNonCancellation { ModelStorage.reapAbandonedOmniSidecarViews(cacheDir) }
                .onFailure { Log.w(TAG, "Could not reap abandoned Omni sidecar views", it) }
            // A killed process can leave an unpublished copy, or a published
            // model whose preference snapshot was not flushed before exit.
            runCatchingNonCancellation {
                LocalModelImport.cleanInterrupted(ModelStorage.importRoot(this@MiniCPMApplication))
                ScannedModelRegistry.refresh(this@MiniCPMApplication)
            }.onFailure { Log.w("LocalModels", "Could not refresh imported models", it) }
        }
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
        ModelPrefsStore.prefs(this).registerOnSharedPreferenceChangeListener(warmConfigListener)
        trackForegroundActivities()
        // Install HTP / DMA-BUF graceful teardown defense lines (swipe-away,
        // background idle/trim unload, and thermal critical pre-emptive unload).
        HtpLifecycleDefenseManager.install(this)
    }

    @Suppress("DEPRECATION")
    private fun configureVulkanPipelineCache() {
        // Optional startup optimization. Local JVM tests may lack Android's Os implementation.
        runCatching {
            val directory = File(cacheDir, "vk-pipeline-cache")
            if (!directory.isDirectory && !directory.mkdirs() && !directory.isDirectory) return
            pruneVulkanPipelineCaches(directory)
            val info = packageManager.getPackageInfo(packageName, 0)
            val version = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                info.longVersionCode
            } else {
                info.versionCode.toLong()
            }
            Os.setenv("GGML_VK_PIPELINE_CACHE_BUILD", "a64-v${version}-t${info.lastUpdateTime}", false)
            Os.setenv("GGML_VK_PIPELINE_CACHE_DIR", directory.absolutePath, false)
        }.onFailure { Log.w(TAG, "Could not configure Vulkan pipeline cache", it) }
    }

    private fun trackForegroundActivities() {
        val tracker = ImageIdleReleaseController.ProcessForegroundTracker(
            onProcessForeground = {
                ModelDownloadService.budget.onForeground()
                OmniWarmSessions.onAppForeground()
                ImageIdleReleaseController.onForeground()
                _isInBackground.value = false
            },
            onProcessBackground = {
                ModelDownloadService.budget.onBackground()
                OmniWarmSessions.onAppBackground()
                ImageIdleReleaseController.onBackground()
                _isInBackground.value = true
            },
        )
        registerActivityLifecycleCallbacks(object : ActivityLifecycleCallbacks {
            override fun onActivityCreated(activity: Activity, savedInstanceState: Bundle?) = Unit
            override fun onActivityStarted(activity: Activity) {
                if (activity is ModelManagerActivity) visibleModelManagers++
                tracker.onActivityStarted()
            }
            override fun onActivityResumed(activity: Activity) = Unit
            override fun onActivityPaused(activity: Activity) = Unit
            override fun onActivityStopped(activity: Activity) {
                if (activity is ModelManagerActivity) visibleModelManagers--
                tracker.onActivityStopped(activity.isChangingConfigurations)
            }
            override fun onActivitySaveInstanceState(activity: Activity, outState: Bundle) = Unit
            override fun onActivityDestroyed(activity: Activity) = Unit
        })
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
        internal fun pruneVulkanPipelineCaches(directory: File) {
            directory.listFiles { file ->
                file.isFile && file.name.startsWith("vkpc-v1-") && file.name.endsWith(".bin")
            }
                ?.sortedWith(compareByDescending<File> { it.lastModified() }.thenBy { it.name })
                ?.drop(2)
                ?.forEach { it.delete() }
        }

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
            }.getOrNull()?.takeIf { it.isNotBlank() } ?: runCatching {
                val pid = android.os.Process.myPid()
                getSystemService(ActivityManager::class.java)?.runningAppProcesses
                    ?.firstOrNull { it.pid == pid }?.processName
            }.getOrNull()
        }
        detectedProcessName = processName
        return isProbeProcessName(processName)
    }
}
