package com.mobiinfer.demo

import android.content.Context
import android.content.Intent
import android.net.ConnectivityManager
import android.text.method.LinkMovementMethod
import android.util.TypedValue
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import io.noties.markwon.Markwon
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import java.io.File

/**
 * Coordinates OTA manifest checks, update confirmation dialogs, metered-network
 * prompts, APK download progress, and install-permission handoff/retry.
 *
 * Extracted from [MainActivity] to isolate OTA UI & dialog lifecycle cleanly.
 */
internal class OtaUpdateCoordinator(
    private val activity: AppCompatActivity,
    private val isBusy: () -> Boolean,
    private val launchInstallPermission: (Intent) -> Unit,
) {
    private var updateCheckStarted = false
    private var checkJob: Job? = null
    private var updatePrompt: AlertDialog? = null
    private var updateProgressDialog: AlertDialog? = null
    private var pendingInstall: File? = null

    fun checkForUpdates(manual: Boolean) {
        if (activity.isFinishing || activity.isDestroyed) return
        val downloadInProgress = isDownloadInProgress()
        if (manual && downloadInProgress) {
            Toast.makeText(activity, R.string.update_downloading, Toast.LENGTH_SHORT).show()
        }
        if (!shouldRunCheck(manual, updateCheckStarted, checkJob?.isActive == true, downloadInProgress) ||
            updatePrompt?.isShowing == true
        ) return
        if (manual) {
            Toast.makeText(activity, R.string.update_checking, Toast.LENGTH_SHORT).show()
        } else {
            updateCheckStarted = true
        }
        checkJob = activity.lifecycleScope.launch {
            when (val result = UpdateChecker.check(activity, force = manual)) {
                is UpdateCheck.Available -> {
                    val effectiveSize = kotlinx.coroutines.withContext(kotlinx.coroutines.Dispatchers.IO) {
                        ApkUpdater.findMatchingPatch(activity, result.info)?.patchSizeBytes
                            ?: result.info.sizeBytes
                    }
                    showUpdateDialog(result.info, effectiveSize)
                }
                UpdateCheck.UpToDate -> if (manual && !activity.isFinishing && !activity.isDestroyed) {
                    Toast.makeText(activity, R.string.update_up_to_date, Toast.LENGTH_SHORT).show()
                }
                UpdateCheck.Failed -> if (manual && !activity.isFinishing && !activity.isDestroyed) {
                    Toast.makeText(activity, R.string.update_check_failed, Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    /**
     * Called from the settings-result callback and from onResume. Re-verifies
     * the cached APK because the process may have died or cache cleared.
     */
    fun retryPendingInstall() {
        val apk = pendingInstall
            ?: updaterPrefs().getString(KEY_PENDING_APK, null)?.let(::File)
            ?: return
        if (!ApkUpdater.canInstall(activity)) return
        if (!apk.exists() || !ApkUpdater.isInstallable(activity, apk)) {
            clearPendingInstall()
            Toast.makeText(activity, R.string.update_download_failed, Toast.LENGTH_LONG).show()
            return
        }
        clearPendingInstall()
        if (!ApkUpdater.install(activity, apk)) {
            Toast.makeText(activity, R.string.update_install_failed, Toast.LENGTH_LONG).show()
        }
    }

    fun dismissDialogs() {
        checkJob?.cancel()
        checkJob = null
        updatePrompt?.dismiss()
        updatePrompt = null
        updateProgressDialog?.dismiss()
        updateProgressDialog = null
    }

    private fun showUpdateDialog(info: UpdateInfo, displaySizeBytes: Long = info.sizeBytes) {
        if (activity.isFinishing || activity.isDestroyed) return
        if (!canShowUpdateDialog(updatePrompt?.isShowing == true, isDownloadInProgress())) return
        val mandatory = isMandatoryUpdate(
            installedVersionCode = UpdateChecker.installedVersionCode(activity),
            minSupportedVersionCode = info.minSupportedVersionCode,
        )
        val message = formatUpdateMessage(
            notes = info.notes,
            sizeBytes = displaySizeBytes,
            formatSizeMb = { mb -> activity.getString(R.string.update_size, mb) },
        )
        val density = activity.resources.displayMetrics.density
        val padH = (24 * density).toInt()
        val padTop = (14 * density).toInt()
        val padBottom = (4 * density).toInt()
        val notesView = TextView(activity).apply {
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
            setTextColor(ContextCompat.getColor(activity, R.color.settings_text_primary))
            setLineSpacing(0f, 1.3f)
            setPadding(padH, padTop, padH, padBottom)
            movementMethod = LinkMovementMethod.getInstance()
        }
        Markwon.create(activity).setMarkdown(notesView, message)
        val scrollView = ScrollView(activity).apply {
            addView(notesView)
        }
        val builder = AlertDialog.Builder(activity)
            .setTitle(activity.getString(R.string.update_available_title, info.versionName))
            .setView(scrollView)
            .setPositiveButton(R.string.update_action) { prompt, _ ->
                if (updatePrompt !== prompt) return@setPositiveButton
                updatePrompt = null
                startUpdate(info)
            }
        if (mandatory) {
            builder.setCancelable(false)
        } else {
            builder.setNegativeButton(R.string.update_later, null)
        }
        val dialog = builder.create()
        dialog.setOnDismissListener {
            if (updatePrompt === dialog) updatePrompt = null
        }
        updatePrompt = dialog
        dialog.show()
    }

    private fun startUpdate(info: UpdateInfo) {
        if (!canShowUpdateDialog(updatePrompt?.isShowing == true, isDownloadInProgress())) return
        if (isBusy()) {
            Toast.makeText(activity, R.string.update_busy, Toast.LENGTH_SHORT).show()
            return
        }
        if (!onMeteredNetwork()) {
            downloadAndInstall(info)
            return
        }
        val dialog = AlertDialog.Builder(activity)
            .setTitle(R.string.update_mobile_title)
            .setMessage(R.string.update_mobile_message)
            .setPositiveButton(R.string.update_action) { prompt, _ ->
                if (updatePrompt !== prompt) return@setPositiveButton
                updatePrompt = null
                downloadAndInstall(info)
            }
            .setNegativeButton(R.string.cancel, null)
            .create()
        dialog.setOnDismissListener {
            if (updatePrompt === dialog) updatePrompt = null
        }
        updatePrompt = dialog
        dialog.show()
    }

    private fun isDownloadInProgress(): Boolean =
        isDownloadInProgress(updateProgressDialog?.isShowing == true, ApkUpdater.isDownloading)

    private fun downloadAndInstall(info: UpdateInfo) {
        if (activity.isFinishing || activity.isDestroyed || isDownloadInProgress()) return
        val bar = ProgressBar(activity, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            isIndeterminate = info.sizeBytes <= 0
            val pad = (24 * activity.resources.displayMetrics.density).toInt()
            setPadding(pad, pad / 2, pad, pad / 4)
        }
        val progressDialog = AlertDialog.Builder(activity)
            .setTitle(R.string.update_downloading)
            .setView(bar)
            .setCancelable(false)
            .create()
        updateProgressDialog = progressDialog
        progressDialog.show()

        activity.lifecycleScope.launch {
            val apk = try {
                ApkUpdater.download(activity, info) { percent ->
                    activity.runOnUiThread {
                        if (!activity.isFinishing && !activity.isDestroyed && progressDialog.isShowing) {
                            bar.progress = percent
                        }
                    }
                }
            } finally {
                if (progressDialog.isShowing) {
                    progressDialog.dismiss()
                }
                if (updateProgressDialog === progressDialog) {
                    updateProgressDialog = null
                }
            }
            if (activity.isFinishing || activity.isDestroyed) return@launch
            if (apk == null) {
                Toast.makeText(activity, R.string.update_download_failed, Toast.LENGTH_LONG).show()
                return@launch
            }
            if (!ApkUpdater.canInstall(activity)) {
                queueInstall(apk)
                return@launch
            }
            if (!ApkUpdater.install(activity, apk)) {
                Toast.makeText(activity, R.string.update_install_failed, Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun updaterPrefs() = activity.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    private fun queueInstall(apk: File) {
        pendingInstall = apk
        updaterPrefs().edit().putString(KEY_PENDING_APK, apk.absolutePath).apply()
        Toast.makeText(activity, R.string.update_allow_install, Toast.LENGTH_LONG).show()
        val intent = ApkUpdater.installPermissionIntent(activity)
        if (intent == null) {
            clearPendingInstall()
            Toast.makeText(activity, R.string.update_install_failed, Toast.LENGTH_LONG).show()
            return
        }
        try {
            launchInstallPermission(intent)
        } catch (_: Exception) {
            clearPendingInstall()
            Toast.makeText(activity, R.string.update_install_failed, Toast.LENGTH_LONG).show()
        }
    }

    private fun clearPendingInstall() {
        pendingInstall = null
        updaterPrefs().edit().remove(KEY_PENDING_APK).apply()
    }

    private fun onMeteredNetwork(): Boolean = try {
        val cm = activity.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        cm.isActiveNetworkMetered
    } catch (_: Exception) {
        false
    }

    companion object {
        private const val PREFS_NAME = "updater"
        private const val KEY_PENDING_APK = "pendingApk"

        internal fun shouldRunCheck(
            manual: Boolean,
            alreadyStarted: Boolean,
            checkInProgress: Boolean,
            downloadInProgress: Boolean,
        ): Boolean = !checkInProgress && !downloadInProgress && (manual || !alreadyStarted)

        internal fun isDownloadInProgress(progressShowing: Boolean, downloading: Boolean): Boolean =
            progressShowing || downloading

        internal fun canShowUpdateDialog(promptShowing: Boolean, downloadInProgress: Boolean): Boolean =
            !promptShowing && !downloadInProgress

        internal fun isMandatoryUpdate(
            installedVersionCode: Long,
            minSupportedVersionCode: Long,
        ): Boolean = installedVersionCode < minSupportedVersionCode

        internal fun formatUpdateMessage(
            notes: String,
            sizeBytes: Long,
            formatSizeMb: (Double) -> String,
        ): String = buildString {
            append(notes.trim())
            if (sizeBytes > 0L) {
                if (isNotEmpty()) append("\n\n")
                append(formatSizeMb(sizeBytes / 1024.0 / 1024.0))
            }
        }
    }
}
