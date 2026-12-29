package com.mobiinfer.demo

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
                    enrichPendingReport(detected)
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

        // A previous process's final runtime state is unknown. A fresh startup
        // or a surviving cache cannot establish what was active at the crash.
        internal fun enrichPendingReport(
            report: CrashReportStore.PendingCrashReport,
        ): CrashReportStore.PendingCrashReport {
            return try {
                val header = DiagnosticReportBuilder.CapabilitySnapshotHeader(
                    source = "PREVIOUS_PROCESS_UNAVAILABLE",
                    socModel = report.socModel,
                    sdkInt = report.sdkInt,
                    abi = report.abi,
                    quarantineSummary = "unknown",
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
    }
}
