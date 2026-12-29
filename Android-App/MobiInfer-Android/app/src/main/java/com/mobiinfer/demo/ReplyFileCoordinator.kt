package com.mobiinfer.demo

import android.content.ClipData
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.view.View
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.PopupMenu
import androidx.core.content.FileProvider
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** Shares exactly the answer chosen from one assistant bubble. */
internal class ReplyFileCoordinator(
    private val activity: AppCompatActivity,
    private val save: PendingReplySave,
    private val launchDocument: (String) -> Unit,
    private val currentConversation: () -> String?,
    private val loadToken: () -> Long,
    private val messages: List<ChatMessage>,
) {
    private fun showToast(label: Int) {
        if (!activity.isFinishing && !activity.isDestroyed) {
            Toast.makeText(activity, label, Toast.LENGTH_SHORT).show()
        }
    }

    fun show(anchor: View, row: ChatMessage.AiMessage) {
        val target = ReplyFileTarget(row, currentConversation(), loadToken())
        fun answer(): String? {
            if (!anchor.isAttachedToWindow || anchor.tag !== row || activity.isFinishing || activity.isDestroyed) return null
            return target.snapshot(currentConversation(), loadToken(), messages)
        }
        if (answer() == null) return
        val popup = PopupMenu(activity, anchor)
        popup.menu.add(0, R.string.reply_share_markdown, 0, R.string.reply_share_markdown)
        popup.menu.add(0, R.string.reply_save_markdown, 1, R.string.reply_save_markdown)
        popup.setOnMenuItemClickListener { item ->
            val markdown = answer() ?: return@setOnMenuItemClickListener false
            when (item.itemId) {
                R.string.reply_share_markdown -> share(markdown)
                R.string.reply_save_markdown -> {
                    val started = runCatchingNonCancellation {
                        save.begin(markdown) { launchDocument(ReplyFileExport.FILE_NAME) }
                    }.getOrDefault(false)
                    if (!started) showToast(R.string.reply_save_failed)
                }
                else -> return@setOnMenuItemClickListener false
            }
            true
        }
        popup.show()
    }

    fun onDocumentChosen(uri: Uri?) {
        // Consume cancellation too. Missing state after process death must
        // never fall back to the newest message or a previous cache file.
        val markdown = save.take()
        if (uri == null) return
        if (markdown == null) {
            showToast(R.string.reply_save_expired)
            return
        }
        activity.lifecycleScope.launch {
            val saved = withContext(Dispatchers.IO) {
                runCatchingNonCancellation {
                    ReplyFileExport.write(markdown, activity.contentResolver.openOutputStream(uri))
                }.isSuccess
            }
            showToast(if (saved) R.string.reply_saved else R.string.reply_save_failed)
        }
    }

    private fun share(markdown: String) {
        activity.lifecycleScope.launch {
            val intent = withContext(Dispatchers.IO) {
                runCatchingNonCancellation {
                    val target = ReplyFileExport.stage(activity.cacheDir, markdown)
                    val uri = FileProvider.getUriForFile(activity, "${activity.packageName}.fileprovider", target)
                    val action = shareIntent(uri)
                    val receivers = activity.packageManager.queryIntentActivities(action, PackageManager.MATCH_DEFAULT_ONLY)
                    action.takeIf {
                        ReplyFileExport.hasOtherReceiver(activity.packageName, receivers.mapNotNull { it.activityInfo?.packageName })
                    }
                }.getOrNull()
            }
            if (activity.isDestroyed || activity.isFinishing) return@launch
            val sent = intent != null && runCatchingNonCancellation {
                val chooser = Intent.createChooser(intent, activity.getString(R.string.reply_share_markdown))
                chooser.putExtra(Intent.EXTRA_EXCLUDE_COMPONENTS, arrayOf(activity.componentName))
                activity.startActivity(chooser)
            }.isSuccess
            if (!sent) showToast(R.string.reply_share_failed)
        }
    }

    companion object {
        internal fun shareIntent(uri: Uri): Intent = Intent(Intent.ACTION_SEND).apply {
            type = ReplyFileExport.MIME
            putExtra(Intent.EXTRA_STREAM, uri)
            clipData = ClipData.newRawUri(ReplyFileExport.FILE_NAME, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
    }
}
