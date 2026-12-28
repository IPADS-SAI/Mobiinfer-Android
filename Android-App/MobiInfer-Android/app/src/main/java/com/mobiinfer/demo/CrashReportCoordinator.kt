package com.mobiinfer.demo

import android.app.ActivityManager
import android.content.Context
import android.graphics.Typeface
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Coordinates restart-time crash detection and explicit user-consent log upload.
 *
 * Never uploads logs silently: on the launch following an abnormal exit, prompts
 * the user with a summary, an optional full sanitized log preview, and explicit
 * Upload / Dismiss choices.
 */
internal class CrashReportCoordinator(
    private val activity: AppCompatActivity,
) {
    private var consentDialog: AlertDialog? = null
    private var previewDialog: AlertDialog? = null
    private var uploading = false

    fun checkAndPromptOnLaunch() {
        if (!promptedThisProcess.compareAndSet(false, true)) return
        val appCtx = activity.applicationContext
        activity.lifecycleScope.launch {
            val pending = withContext(Dispatchers.IO) {
                val detected = CrashReportStore.detectPendingCrashOnLaunch(appCtx) ?: return@withContext null
                runCatchingNonCancellation {
                    enrichPendingReportWithCapabilityHeader(appCtx, detected)
                }.getOrDefault(detected)
            } ?: return@launch
            if (activity.isFinishing || activity.isDestroyed) {
                // Allow retry on the next Activity instance if this one finished early.
                promptedThisProcess.set(false)
                return@launch
            }
            showConsentDialog(pending)
        }
    }

    fun dismissDialogs() {
        consentDialog?.dismiss()
        consentDialog = null
        previewDialog?.dismiss()
        previewDialog = null
    }

    private fun showConsentDialog(report: CrashReportStore.PendingCrashReport) {
        if (activity.isFinishing || activity.isDestroyed) return
        if (consentDialog?.isShowing == true) return

        val summaryLine = report.summary.ifBlank { report.crashType }.take(140)
        val message = activity.getString(
            R.string.crash_upload_prompt_message,
            summaryLine,
            CrashReportUploader.displayHost(),
        )

        consentDialog = AlertDialog.Builder(activity)
            .setTitle(R.string.crash_upload_prompt_title)
            .setMessage(message)
            .setCancelable(false)
            .setPositiveButton(R.string.crash_upload_action_upload) { _, _ ->
                uploadWithConsent(report)
            }
            .setNeutralButton(R.string.crash_upload_action_preview) { _, _ ->
                showPreviewDialog(report)
            }
            .setNegativeButton(R.string.crash_upload_action_dismiss) { _, _ ->
                dismissPending(report)
            }
            .show()
    }

    private fun showPreviewDialog(report: CrashReportStore.PendingCrashReport) {
        if (activity.isFinishing || activity.isDestroyed) return
        val density = activity.resources.displayMetrics.density
        val padH = (20 * density).toInt()
        val padV = (12 * density).toInt()
        val tv = TextView(activity).apply {
            text = report.reportText.take(24_000)
            typeface = Typeface.MONOSPACE
            textSize = 11f
            setPadding(padH, padV, padH, padV)
            setTextIsSelectable(true)
        }
        val scroll = ScrollView(activity).apply {
            addView(tv)
        }
        previewDialog = AlertDialog.Builder(activity)
            .setTitle(R.string.crash_upload_preview_title)
            .setView(scroll)
            .setPositiveButton(R.string.crash_upload_action_upload) { _, _ ->
                uploadWithConsent(report)
            }
            .setNegativeButton(R.string.crash_upload_preview_back) { _, _ ->
                showConsentDialog(report)
            }
            .setOnCancelListener {
                showConsentDialog(report)
            }
            .show()
    }

    private fun uploadWithConsent(report: CrashReportStore.PendingCrashReport) {
        if (uploading) return
        uploading = true
        val appCtx = activity.applicationContext
        Toast.makeText(activity, R.string.crash_upload_in_progress, Toast.LENGTH_SHORT).show()
        activity.lifecycleScope.launch {
            try {
                when (val result = CrashReportUploader.upload(report)) {
                    is CrashReportUploader.UploadResult.Success -> {
                        withContext(Dispatchers.IO) {
                            CrashReportStore.markUploaded(appCtx, report)
                        }
                        if (!activity.isFinishing && !activity.isDestroyed) {
                            val shortId = result.reportId.take(8)
                            Toast.makeText(
                                activity,
                                activity.getString(R.string.crash_upload_success_toast, shortId),
                                Toast.LENGTH_LONG
                            ).show()
                        }
                    }
                    is CrashReportUploader.UploadResult.Failure -> {
                        if (!activity.isFinishing && !activity.isDestroyed) {
                            Toast.makeText(
                                activity,
                                activity.getString(R.string.crash_upload_failed_toast, result.message),
                                Toast.LENGTH_LONG
                            ).show()
                        }
                    }
                }
            } finally {
                uploading = false
            }
        }
    }

    private fun dismissPending(report: CrashReportStore.PendingCrashReport) {
        val appCtx = activity.applicationContext
        activity.lifecycleScope.launch(Dispatchers.IO) {
            CrashReportStore.markDismissed(appCtx, report)
        }
    }

    companion object {
        private val promptedThisProcess = AtomicBoolean(false)

        /**
         * Best-effort enrichment of a pending crash report with a sanitized
         * capability snapshot header (cached Tier 1/Tier 0 JSON, falling back
         * cleanly to Tier 0 static metadata). Never throws or blocks crash reporting.
         */
        internal fun enrichPendingReportWithCapabilityHeader(
            context: Context,
            report: CrashReportStore.PendingCrashReport,
            quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
        ): CrashReportStore.PendingCrashReport {
            val totalRamBytes = try {
                val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
                val memInfo = ActivityManager.MemoryInfo()
                am?.getMemoryInfo(memInfo)
                memInfo.totalMem.coerceAtLeast(0L)
            } catch (_: Throwable) {
                0L
            }
            val noBackupDir = try {
                context.noBackupFilesDir
            } catch (_: Throwable) {
                null
            }
            val shippedSkels = try {
                DiagnosticReportBuilder.discoverShippedSkels(context.applicationInfo?.nativeLibraryDir)
            } catch (_: Throwable) {
                emptyList()
            }
            val cpuIsa = collectSanitizedCpuIsaTokens()
            return enrichPendingReport(
                report = report,
                noBackupDir = noBackupDir,
                totalRamBytes = totalRamBytes,
                cpuIsa = cpuIsa,
                shippedSkels = shippedSkels,
                quarantine = quarantine,
            )
        }

        internal fun enrichPendingReport(
            report: CrashReportStore.PendingCrashReport,
            noBackupDir: File?,
            totalRamBytes: Long = 0L,
            cpuIsa: Collection<String> = emptyList(),
            shippedSkels: Collection<Int> = emptyList(),
            quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
            hyperOsDmaBufCapped: Boolean = false,
        ): CrashReportStore.PendingCrashReport {
            return try {
                val header = DiagnosticReportBuilder.loadCapabilitySnapshotHeaderOrTier0(
                    noBackupDir = noBackupDir,
                    socModel = report.socModel,
                    sdkInt = report.sdkInt,
                    abi = report.abi,
                    totalRamBytes = totalRamBytes,
                    cpuIsa = cpuIsa,
                    shippedSkels = shippedSkels,
                    quarantine = quarantine,
                    hyperOsDmaBufCapped = hyperOsDmaBufCapped,
                )
                val updatedText = DiagnosticReportBuilder.attachCapabilitySnapshotHeader(
                    reportText = report.reportText,
                    header = header,
                    maxChars = CrashReportStore.MAX_REPORT_TEXT_CHARS,
                )
                report.copy(reportText = updatedText)
            } catch (_: Throwable) {
                report
            }
        }

        private fun collectSanitizedCpuIsaTokens(): List<String> {
            return try {
                buildList {
                    if (CpuFeatures.hasCrc32) add("crc32")
                    if (CpuFeatures.hasAtomics) add("atomics")
                    if (CpuFeatures.hasAsimdRdm) add("asimdrdm")
                    if (CpuFeatures.hasDotprod) add("asimddp")
                    if (CpuFeatures.hasFphp) add("fphp")
                    if (CpuFeatures.hasAsimdHp) add("asimdhp")
                    if (CpuFeatures.hasI8mm) add("i8mm")
                    if (CpuFeatures.hasBf16) add("bf16")
                    if (CpuFeatures.hasSve2) add("sve2")
                }
            } catch (_: Throwable) {
                emptyList()
            }
        }
    }
}
