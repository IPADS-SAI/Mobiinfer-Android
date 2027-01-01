package com.mobiinfer.demo

import android.net.Uri
import android.view.View
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.PopupMenu
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** Presents the reply file menu and handles the document picker result. */
internal class ReplyFileCoordinator(
    private val activity: AppCompatActivity,
    private val save: PendingReplySave,
    private val launchDocument: (String) -> Unit,
    private val shareMarkdown: (String) -> Unit,
    private val currentConversation: () -> String?,
    private val loadToken: () -> Long,
    private val messages: List<ChatMessage>,
) {
    private fun showToast(label: Int) {
        if (!activity.isFinishing && !activity.isDestroyed) {
            Toast.makeText(activity, label, Toast.LENGTH_SHORT).show()
        }
    }

    fun show(anchor: View, row: ChatMessage.AiMessage, markdown: String) {
        val target = ReplyFileTarget(row, currentConversation(), loadToken(), markdown)
        fun answer(): String? {
            if (!anchor.isAttachedToWindow || anchor.tag !== row || activity.isFinishing || activity.isDestroyed) return null
            return target.snapshot(currentConversation(), loadToken(), messages)
        }
        if (answer() == null) return
        val popup = PopupMenu(activity, anchor)
        popup.menu.add(0, R.string.reply_share_markdown, 0, R.string.reply_share_markdown)
        popup.menu.add(0, R.string.reply_save_markdown, 1, R.string.reply_save_markdown)
        popup.setOnMenuItemClickListener { item ->
            val selectedMarkdown = answer() ?: return@setOnMenuItemClickListener false
            when (item.itemId) {
                R.string.reply_share_markdown -> shareMarkdown(selectedMarkdown)
                R.string.reply_save_markdown -> {
                    val started = runCatchingNonCancellation {
                        save.begin(selectedMarkdown) { launchDocument(ReplyFileExport.FILE_NAME) }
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
}
