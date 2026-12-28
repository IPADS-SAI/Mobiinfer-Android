package com.mobiinfer.demo

import android.app.ActivityManager
import android.content.ActivityNotFoundException
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.graphics.Typeface
import android.os.Build
import android.util.Log
import android.view.View
import android.view.WindowManager
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.FileProvider
import androidx.core.content.pm.PackageInfoCompat
import androidx.lifecycle.lifecycleScope
import com.google.android.material.button.MaterialButton
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.roundToInt

/**
 * Coordinates diagnostic report export, the in-app benchmark dialog, and the
 * live runtime log viewer dialog for [ModelManagerActivity].
 */
internal class ModelDiagnosticsAndBenchmarkCoordinator(
    private val activity: AppCompatActivity,
    private val engineProvider: () -> LlamaEngine,
    private val localApiControllerProvider: () -> LocalApiSettingsController,
) {
    private var diagnosticsExportInProgress = false
    private var benchmarkJob: Job? = null
    private var benchmarkDialog: AlertDialog? = null
    private var logViewerDialog: AlertDialog? = null

    val isBenchmarkRunning: Boolean
        get() = benchmarkJob?.isActive == true

    fun exportDiagnosticsReport(btnExport: MaterialButton) {
        if (activity.isDestroyed || activity.isFinishing || diagnosticsExportInProgress) return
        diagnosticsExportInProgress = true
        btnExport.isEnabled = false
        val appCtx = activity.applicationContext
        val packageName = activity.packageName
        val processName = activity.applicationInfo.processName
        activity.lifecycleScope.launch {
            try {
                val timestamp = SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US).format(Date())
                val apiRunning = localApiControllerProvider().isRunning
                val (report, uri) = withContext(Dispatchers.IO) {
                    val snapshot = collectDiagnosticSnapshot(timestamp, apiRunning)
                    val logs = RuntimeLogBuffer.collectSnapshot(includeLogcat = true, header = "")
                    val probe = HtpProbeLog(activity.noBackupFilesDir).report()
                    val exit = if (Build.VERSION.SDK_INT >= 30) {
                        try {
                            activity.getSystemService(ActivityManager::class.java)
                                ?.getHistoricalProcessExitReasons(packageName, 0, 10)
                                ?.firstOrNull { it.processName == processName }
                                ?.let { "Last exit: reason=${it.reason} status=${it.status} timestampMs=${it.timestamp}\n" }
                        } catch (e: CancellationException) {
                            throw e
                        } catch (_: Exception) {
                            null
                        }
                    } else {
                        null
                    }
                    val device = "Firmware=${Build.DISPLAY} kernel=${System.getProperty("os.version")}\n"
                    val built = DiagnosticReportBuilder.buildReport(snapshot, device + exit.orEmpty() + probe + logs)
                    val stagedUri = try {
                        val exportDir = File(activity.cacheDir, "chat_exports").apply { mkdirs() }
                        exportDir.listFiles()?.forEach { old ->
                            if (old.isFile && old.name.startsWith("mobiinfer-diagnostics-")) {
                                old.delete()
                            }
                        }
                        val fileName = DiagnosticReportBuilder.buildSafeDiagnosticFileName(timestamp)
                        val target = File(exportDir, fileName)
                        target.writeText(built, Charsets.UTF_8)
                        FileProvider.getUriForFile(
                            appCtx,
                            "${packageName}.fileprovider",
                            target
                        )
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Exception) {
                        Log.w(TAG, "Failed to stage diagnostic report file", e)
                        null
                    }
                    built to stagedUri
                }
                if (activity.isDestroyed || activity.isFinishing) return@launch
                if (uri == null) {
                    copyDiagnosticsToClipboard(report)
                    return@launch
                }
                val shareIntent = Intent(Intent.ACTION_SEND).apply {
                    type = "text/plain"
                    putExtra(Intent.EXTRA_SUBJECT, activity.getString(R.string.diagnostics_export_subject))
                    putExtra(Intent.EXTRA_STREAM, uri)
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                }
                try {
                    activity.startActivity(
                        Intent.createChooser(
                            shareIntent,
                            activity.getString(R.string.diagnostics_export_chooser_title)
                        )
                    )
                } catch (_: ActivityNotFoundException) {
                    copyDiagnosticsToClipboard(report)
                } catch (_: RuntimeException) {
                    copyDiagnosticsToClipboard(report)
                }
            } finally {
                diagnosticsExportInProgress = false
                if (!activity.isDestroyed && !activity.isFinishing) {
                    btnExport.isEnabled = true
                }
            }
        }
    }

    fun onRunBenchmarkClicked() {
        if (activity.isDestroyed || activity.isFinishing) return
        val engine = engineProvider()
        val localApiController = localApiControllerProvider()
        if (benchmarkJob?.isActive == true || localApiController.isBusy || isEngineBusyForBenchmark(engine.state.value)) {
            Toast.makeText(activity, R.string.benchmark_engine_busy, Toast.LENGTH_SHORT).show()
            return
        }
        if (!engine.isModelLoaded) {
            Toast.makeText(activity, R.string.benchmark_model_not_loaded, Toast.LENGTH_SHORT).show()
            return
        }
        showBenchmarkDialog()
    }

    fun showRuntimeLogViewerDialog() {
        if (activity.isDestroyed || activity.isFinishing) return
        val dp = activity.resources.displayMetrics.density
        val padH = (16 * dp).roundToInt()
        val padV = (12 * dp).roundToInt()

        val tvLogs = TextView(activity).apply {
            typeface = Typeface.MONOSPACE
            textSize = 11f
            setTextIsSelectable(true)
            setText(R.string.runtime_logs_loading)
            setPaddingRelative(padH, padV, padH, padV)
        }
        val scrollView = ScrollView(activity).apply {
            addView(tvLogs)
        }

        val dialog = AlertDialog.Builder(activity)
            .setTitle(R.string.runtime_logs_title)
            .setView(scrollView)
            .setPositiveButton(R.string.runtime_logs_copy, null)
            .setNeutralButton(R.string.runtime_logs_refresh, null)
            .setNegativeButton(R.string.runtime_logs_close, null)
            .create()

        var latestSnapshot: String? = null
        var loadJob: Job? = null

        fun reloadLogs() {
            loadJob?.cancel()
            latestSnapshot = null
            tvLogs.setText(R.string.runtime_logs_loading)
            val backendDesc = resolveBackendDescription(
                loadedDesc = LlamaEngine.getLoadedBackendDescription(),
                activeDesc = LlamaEngine.getActiveBackendDescription(),
                fallbackName = LlamaEngine.getActiveBackend().name,
            )
            val modelId = LlamaEngine.loadedModelId ?: LlamaEngine.getSelectedModel(activity).id
            val localApiController = localApiControllerProvider()
            val header = formatRuntimeLogHeader(
                manufacturer = Build.MANUFACTURER,
                model = Build.MODEL,
                sdkInt = Build.VERSION.SDK_INT,
                backendDesc = backendDesc,
                modelId = modelId,
                localApiRunning = localApiController.isRunning,
                localApiBindHost = localApiController.bindHost,
                localApiPort = localApiController.port,
            )
            loadJob = activity.lifecycleScope.launch {
                val snapshot = withContext(Dispatchers.IO) {
                    RuntimeLogBuffer.collectSnapshot(includeLogcat = true, header = header)
                }
                if (activity.isDestroyed || activity.isFinishing || !dialog.isShowing) return@launch
                latestSnapshot = snapshot
                tvLogs.text = snapshot
                scrollView.post {
                    if (!activity.isDestroyed && !activity.isFinishing && dialog.isShowing) {
                        scrollView.fullScroll(View.FOCUS_DOWN)
                    }
                }
            }
        }

        dialog.setOnDismissListener {
            loadJob?.cancel()
            loadJob = null
            if (logViewerDialog === dialog) {
                logViewerDialog = null
            }
        }

        logViewerDialog?.dismiss()
        logViewerDialog = dialog
        dialog.show()
        dialog.getButton(AlertDialog.BUTTON_NEUTRAL)?.setOnClickListener {
            reloadLogs()
        }
        dialog.getButton(AlertDialog.BUTTON_POSITIVE)?.setOnClickListener {
            val content = latestSnapshot ?: return@setOnClickListener
            val clipboard = activity.getSystemService(ClipboardManager::class.java)
            val (safeLogs, _) = ConversationMarkdownExporter.clampForBinderClipboard(
                markdown = content,
                truncatedNotice = activity.getString(R.string.export_chat_truncated_notice)
            )
            val copied = if (clipboard != null) {
                try {
                    clipboard.setPrimaryClip(ClipData.newPlainText("MobiInfer Runtime Logs", safeLogs))
                    true
                } catch (_: RuntimeException) {
                    false
                }
            } else {
                false
            }
            if (!activity.isDestroyed && !activity.isFinishing) {
                Toast.makeText(
                    activity,
                    if (copied) R.string.runtime_logs_copied else R.string.diagnostics_export_failed_toast,
                    Toast.LENGTH_SHORT
                ).show()
            }
        }
        reloadLogs()
    }

    fun onDestroy() {
        if (benchmarkJob?.isActive == true) {
            engineProvider().cancelGeneration()
            benchmarkJob?.cancel()
        }
        benchmarkJob = null
        benchmarkDialog?.dismiss()
        benchmarkDialog = null
        logViewerDialog?.dismiss()
        logViewerDialog = null
    }

    private fun collectDiagnosticSnapshot(
        generatedAt: String,
        localApiRunning: Boolean,
    ): DiagnosticReportBuilder.DiagnosticSnapshot {
        val appCtx = activity.applicationContext
        val engine = engineProvider()
        val (versionName, versionCode) = try {
            val info = activity.packageManager.getPackageInfo(activity.packageName, 0)
            (info.versionName ?: "unknown") to PackageInfoCompat.getLongVersionCode(info)
        } catch (_: Exception) {
            "unknown" to 0L
        }
        val memInfo = ActivityManager.MemoryInfo()
        val hasMem = try {
            activity.getSystemService(ActivityManager::class.java)?.getMemoryInfo(memInfo)
            memInfo.totalMem > 0L
        } catch (_: Exception) {
            false
        }
        val selected = LlamaEngine.getSelectedModel(appCtx)
        val activeModel = engine.loadedModelDiagnostics?.model ?: resolveActiveDiagnosticModel(
            loadedModelId = LlamaEngine.loadedModelId,
            selectedModel = selected,
            activeBackend = LlamaEngine.getActiveBackend(),
        )
        val backendDesc = resolveBackendDescription(
            loadedDesc = LlamaEngine.getLoadedBackendDescription(),
            activeDesc = LlamaEngine.getActiveBackendDescription(),
            fallbackName = LlamaEngine.getActiveBackend().name,
        )
        val kvStats = engine.readKvSnapshotStats()
        val socName = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MODEL
        } else {
            Build.HARDWARE
        }
        val primaryAbi = Build.SUPPORTED_ABIS.firstOrNull().orEmpty().ifBlank { "unknown" }
        return DiagnosticReportBuilder.DiagnosticSnapshot(
            appVersionName = versionName,
            appVersionCode = versionCode,
            androidRelease = Build.VERSION.RELEASE ?: "unknown",
            sdkInt = Build.VERSION.SDK_INT,
            deviceManufacturer = Build.MANUFACTURER ?: "unknown",
            deviceModel = Build.MODEL ?: "unknown",
            socName = socName,
            primaryAbi = primaryAbi,
            totalRamBytes = if (hasMem) memInfo.totalMem else 0L,
            availRamBytes = if (hasMem) memInfo.availMem else -1L,
            runtimeBackend = backendDesc,
            capabilitySnapshot = LlamaEngine.runtimeCapabilities?.let {
                DiagnosticReportBuilder.runtimeCapabilityHeader(it, lowMemory = hasMem && memInfo.lowMemory)
            },
            activeModelId = activeModel.id,
            activeModelName = activeModel.displayName,
            modelLoaded = engine.isModelLoaded,
            contextSizeTokens = LlamaEngine.getContextSize(appCtx),
            maxContextSizeTokens = LlamaEngine.getMaxContextSize(appCtx),
            speculativeMode = BenchmarkRunner.resolveSpeculativeLabel(engine.activeDraftFamilyFor(activeModel.id)),
            elasticResizeEnabled = LlamaEngine.isElasticResizeEnabled(appCtx),
            kvSnapshotEnabled = LlamaEngine.isKvSnapshotEnabled(appCtx),
            kvSnapshotEntryCount = kvStats.entryCount,
            kvSnapshotTotalBytes = kvStats.totalBytes,
            kvSnapshotMaxBytes = kvStats.maxBytes,
            thermalStatus = BenchmarkRunner.readThermalStatusLabel(appCtx),
            localApiRunning = localApiRunning,
            localApiLanEnabled = LlamaEngine.isLocalApiLanEnabled(appCtx),
            generatedAt = generatedAt,
            recentRequestDiagnostics = engine.recentRequestDiagnosticsSnapshot()
        )
    }

    private fun copyDiagnosticsToClipboard(report: String) {
        if (activity.isDestroyed || activity.isFinishing) return
        val clipboard = activity.getSystemService(ClipboardManager::class.java)
        if (clipboard == null) {
            Toast.makeText(activity, R.string.diagnostics_export_failed_toast, Toast.LENGTH_SHORT).show()
            return
        }
        val (safeText, _) = ConversationMarkdownExporter.clampForBinderClipboard(
            markdown = report,
            truncatedNotice = activity.getString(R.string.export_chat_truncated_notice)
        )
        val copied = try {
            clipboard.setPrimaryClip(ClipData.newPlainText("MobiInfer Diagnostics", safeText))
            true
        } catch (e: RuntimeException) {
            Log.w(TAG, "Clipboard copy failed for diagnostic report", e)
            false
        }
        Toast.makeText(
            activity,
            if (copied) R.string.diagnostics_copied_fallback_toast else R.string.diagnostics_export_failed_toast,
            Toast.LENGTH_SHORT
        ).show()
    }

    private fun showBenchmarkDialog() {
        if (activity.isDestroyed || activity.isFinishing) return
        val engine = engineProvider()
        val dp = activity.resources.displayMetrics.density
        val padH = (16 * dp).roundToInt()
        val padV = (12 * dp).roundToInt()

        val tvReport = TextView(activity).apply {
            typeface = Typeface.MONOSPACE
            textSize = 12f
            setTextIsSelectable(true)
            setText(R.string.benchmark_status_preparing)
            setPaddingRelative(padH, padV, padH, padV)
        }
        val scrollView = ScrollView(activity).apply {
            addView(tvReport)
        }

        val dialog = AlertDialog.Builder(activity)
            .setTitle(R.string.benchmark_title)
            .setView(scrollView)
            .setPositiveButton(R.string.benchmark_copy_report, null)
            .setNeutralButton(R.string.benchmark_rerun, null)
            .setNegativeButton(R.string.benchmark_stop, null)
            .create()
        benchmarkDialog = dialog

        var latestReport: BenchmarkReport? = null
        val displayLabels = BenchmarkReport.DisplayLabels(
            model = activity.getString(R.string.benchmark_label_model),
            backend = activity.getString(R.string.benchmark_label_backend),
            device = activity.getString(R.string.benchmark_label_device),
            config = activity.getString(R.string.benchmark_label_config),
            requestedBudget = activity.getString(R.string.benchmark_label_requested_budget),
            startupBudget = activity.getString(R.string.benchmark_label_startup_budget),
            prefill = activity.getString(R.string.benchmark_label_prefill),
            ttft = activity.getString(R.string.benchmark_label_ttft),
            decode = activity.getString(R.string.benchmark_label_decode),
            tokens = activity.getString(R.string.benchmark_label_tokens),
            totalTime = activity.getString(R.string.benchmark_label_total_time),
            unavailable = activity.getString(R.string.benchmark_unavailable),
            peakRam = activity.getString(R.string.benchmark_label_peak_ram),
            thermal = activity.getString(R.string.benchmark_label_thermal),
        )

        fun setRunningUi(running: Boolean) {
            if (activity.isDestroyed || activity.isFinishing || !dialog.isShowing) return
            dialog.getButton(AlertDialog.BUTTON_POSITIVE)?.isEnabled = !running && latestReport != null
            dialog.getButton(AlertDialog.BUTTON_NEUTRAL)?.isEnabled = !running
            dialog.getButton(AlertDialog.BUTTON_NEGATIVE)?.setText(
                if (running) R.string.benchmark_stop else R.string.benchmark_close
            )
        }

        fun startRun() {
            if (activity.isDestroyed || activity.isFinishing || !dialog.isShowing) return
            if (!engine.isModelLoaded) {
                Toast.makeText(activity, R.string.benchmark_model_not_loaded, Toast.LENGTH_SHORT).show()
                return
            }
            if (!LlamaEngine.resolveLoadedOrSelectedModel(activity).checkActivation(activity)) return
            latestReport = null
            tvReport.setText(R.string.benchmark_status_preparing)
            setRunningUi(true)
            activity.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

            benchmarkJob?.cancel()
            benchmarkJob = activity.lifecycleScope.launch {
                try {
                    val report = BenchmarkRunner.run(activity.applicationContext, engine) { progress ->
                        activity.runOnUiThread {
                            if (activity.isDestroyed || activity.isFinishing || !dialog.isShowing) return@runOnUiThread
                            tvReport.text = when (progress) {
                                BenchmarkRunner.Progress.Preparing ->
                                    activity.getString(R.string.benchmark_status_preparing)
                                BenchmarkRunner.Progress.Prefilling ->
                                    activity.getString(R.string.benchmark_status_prefilling)
                                is BenchmarkRunner.Progress.Decoding ->
                                    activity.getString(
                                        R.string.benchmark_status_decoding,
                                        progress.emittedChunks,
                                        progress.targetTokens,
                                        progress.ttftMs
                                    )
                            }
                        }
                    }
                    latestReport = report
                    if (!activity.isDestroyed && !activity.isFinishing && dialog.isShowing) {
                        tvReport.text = report.toDisplayText(displayLabels)
                    }
                } catch (e: CancellationException) {
                    if (!activity.isDestroyed && !activity.isFinishing && dialog.isShowing) {
                        tvReport.setText(R.string.benchmark_cancelled)
                    }
                    throw e
                } catch (e: Exception) {
                    Log.e(TAG, "In-app benchmark failed", e)
                    if (!activity.isDestroyed && !activity.isFinishing && dialog.isShowing) {
                        tvReport.text = activity.getString(
                            R.string.benchmark_failed,
                            e.message ?: e.javaClass.simpleName
                        )
                    }
                } finally {
                    if (!activity.isDestroyed && !activity.isFinishing) {
                        activity.window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    }
                    setRunningUi(false)
                }
            }
        }

        dialog.setOnDismissListener {
            if (benchmarkJob?.isActive == true) {
                engine.cancelGeneration()
                benchmarkJob?.cancel()
            }
            benchmarkJob = null
            if (!activity.isDestroyed && !activity.isFinishing) {
                activity.window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            }
            if (benchmarkDialog === dialog) {
                benchmarkDialog = null
            }
        }

        dialog.show()
        dialog.getButton(AlertDialog.BUTTON_POSITIVE)?.setOnClickListener {
            val report = latestReport ?: return@setOnClickListener
            activity.getSystemService(ClipboardManager::class.java)
                ?.setPrimaryClip(ClipData.newPlainText("MobiInfer Benchmark", report.toMarkdownReport()))
            if (!activity.isDestroyed && !activity.isFinishing) {
                Toast.makeText(activity, R.string.benchmark_report_copied, Toast.LENGTH_SHORT).show()
            }
        }
        dialog.getButton(AlertDialog.BUTTON_NEUTRAL)?.setOnClickListener {
            startRun()
        }
        dialog.getButton(AlertDialog.BUTTON_NEGATIVE)?.setOnClickListener {
            if (benchmarkJob?.isActive == true) {
                engine.cancelGeneration()
                benchmarkJob?.cancel()
            } else {
                dialog.dismiss()
            }
        }
        startRun()
    }

    companion object {
        private const val TAG = "ModelDiagBenchCoord"

        internal fun isEngineBusyForBenchmark(state: LlamaState): Boolean =
            state is LlamaState.Generating ||
                state is LlamaState.ProcessingUserPrompt ||
                state is LlamaState.ProcessingSystemPrompt ||
                state is LlamaState.LoadingModel ||
                state is LlamaState.UnloadingModel

        internal fun resolveBackendDescription(
            loadedDesc: String,
            activeDesc: String,
            fallbackName: String,
        ): String = loadedDesc.ifBlank { activeDesc }.ifBlank { fallbackName }

        internal fun resolveActiveDiagnosticModel(
            loadedModelId: String?,
            selectedModel: ModelInfo,
            activeBackend: RuntimeBackend,
        ): ModelInfo = loadedModelId?.let { id ->
            ModelInfo.findModelFor(id, activeBackend, includeRetired = true)
                ?: ModelInfo.ALL_KNOWN_MODELS.firstOrNull { it.id == id }
        } ?: selectedModel

        internal fun formatRuntimeLogHeader(
            manufacturer: String?,
            model: String?,
            sdkInt: Int,
            backendDesc: String,
            modelId: String,
            localApiRunning: Boolean,
            localApiBindHost: String,
            localApiPort: Int,
        ): String {
            val apiInfo = if (localApiRunning) "$localApiBindHost:$localApiPort" else "stopped"
            return "device=${manufacturer.orEmpty()} ${model.orEmpty()} (SDK $sdkInt)\n" +
                "backend=$backendDesc | model=$modelId | local_api=$apiInfo"
        }
    }
}
