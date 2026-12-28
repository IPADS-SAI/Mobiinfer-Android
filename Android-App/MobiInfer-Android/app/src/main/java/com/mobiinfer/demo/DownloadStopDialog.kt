package com.mobiinfer.demo

import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity

internal object DownloadStopDialog {
    fun confirmDiscard(
        activity: AppCompatActivity,
        modelName: String,
        onDiscard: () -> Unit,
    ): AlertDialog? {
        if (activity.isDestroyed || activity.isFinishing) return null
        return AlertDialog.Builder(activity)
            .setTitle(activity.getString(R.string.download_stop_dialog_title, modelName))
            .setMessage(R.string.download_discard_task_message)
            .setNegativeButton(R.string.download_stop_back, null)
            .setPositiveButton(R.string.download_discard_task_files) { _, _ -> onDiscard() }
            .show()
    }
}
