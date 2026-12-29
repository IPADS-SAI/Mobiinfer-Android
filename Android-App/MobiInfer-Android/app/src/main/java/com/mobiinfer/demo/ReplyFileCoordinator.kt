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
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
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
            val sent = shareWith(
                cacheDir = activity.cacheDir,
                markdown = markdown,
                ownPackage = activity.packageName,
                queryReceivers = {
                    val probe = Intent(Intent.ACTION_SEND).apply { type = ReplyFileExport.MIME }
                    activity.packageManager
                        .queryIntentActivities(probe, PackageManager.MATCH_DEFAULT_ONLY)
                        .mapNotNull { it.activityInfo?.packageName }
                },
                buildPayload = { target ->
                    val uri = FileProvider.getUriForFile(activity, "${activity.packageName}.fileprovider", target)
                    shareIntent(uri)
                },
                isAlive = { !activity.isDestroyed && !activity.isFinishing },
                launchChooser = { action ->
                    val chooser = Intent.createChooser(action, activity.getString(R.string.reply_share_markdown))
                    chooser.putExtra(Intent.EXTRA_EXCLUDE_COMPONENTS, arrayOf(activity.componentName))
                    activity.startActivity(chooser)
                },
                runIo = { block -> withContext(Dispatchers.IO) { block() } },
                deleteFile = { file -> withContext(Dispatchers.IO + NonCancellable) { file.delete() } },
            )
            if (sent == false) showToast(R.string.reply_share_failed)
        }
    }

    companion object {
        internal fun shareIntent(uri: Uri): Intent = Intent(Intent.ACTION_SEND).apply {
            type = ReplyFileExport.MIME
            putExtra(Intent.EXTRA_STREAM, uri)
            clipData = ClipData.newRawUri(ReplyFileExport.FILE_NAME, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }

        /**
         * Stages [markdown] only after confirming an external receiver exists,
         * and deletes any staged file on failure or host teardown.
         * Returns `true` on launch, `false` on failure, or `null` if host is not alive.
         */
        internal suspend fun <T> shareWith(
            cacheDir: File,
            markdown: String,
            ownPackage: String,
            queryReceivers: () -> List<String>,
            buildPayload: (File) -> T,
            isAlive: () -> Boolean,
            launchChooser: (T) -> Unit,
            runIo: suspend (suspend () -> Pair<File, T>?) -> Pair<File, T>? = { it() },
            deleteFile: suspend (File) -> Unit = { file -> file.delete() },
        ): Boolean? {
            val staged = runCatchingNonCancellation {
                runIo {
                    if (!ReplyFileExport.hasOtherReceiver(ownPackage, queryReceivers())) {
                        return@runIo null
                    }
                    val target = ReplyFileExport.stage(cacheDir, markdown)
                    try {
                        target to buildPayload(target)
                    } catch (t: Throwable) {
                        target.delete()
                        throw t
                    }
                }
            }.getOrNull() ?: return if (isAlive()) false else null
            val (target, payload) = staged
            if (!isAlive()) {
                deleteFile(target)
                return null
            }
            val sent = runCatchingNonCancellation {
                launchChooser(payload)
            }.isSuccess
            if (!sent) {
                deleteFile(target)
            }
            return sent
        }
    }
}
