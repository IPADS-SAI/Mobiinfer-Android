package com.mobiinfer.demo

import android.Manifest
import android.content.pm.PackageManager
import android.os.Build
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat

internal class DownloadNotificationPrompt(
    private val activity: AppCompatActivity,
    private val onDecision: (proceed: Boolean) -> Unit
) {
    private var skipped = false
    private var requesting = false
    var awaitingSystemResult = false
        private set

    private val launcher = activity.registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        requesting = false
        awaitingSystemResult = false
        if (!granted) {
            skipped = true
            Toast.makeText(activity, R.string.toast_notification_denied, Toast.LENGTH_LONG).show()
        }
        onDecision(true)
    }

    fun request() {
        if (requesting) return
        if (skipped || Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU ||
            ContextCompat.checkSelfPermission(activity, Manifest.permission.POST_NOTIFICATIONS) ==
                PackageManager.PERMISSION_GRANTED
        ) {
            onDecision(true)
            return
        }

        requesting = true
        fun continueWithoutNotifications() {
            requesting = false
            skipped = true
            onDecision(true)
        }
        AlertDialog.Builder(activity)
            .setTitle(R.string.download_notification_title)
            .setMessage(R.string.download_notification_message)
            .setPositiveButton(R.string.download_notification_enable) { _, _ ->
                awaitingSystemResult = true
                launcher.launch(Manifest.permission.POST_NOTIFICATIONS)
            }
            .setNegativeButton(R.string.download_notification_skip) { _, _ -> continueWithoutNotifications() }
            .setOnCancelListener {
                requesting = false
                onDecision(false)
            }
            .show()
    }
}
