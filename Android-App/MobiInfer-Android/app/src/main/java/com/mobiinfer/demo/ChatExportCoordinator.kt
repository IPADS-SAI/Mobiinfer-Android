package com.mobiinfer.demo

import android.content.ActivityNotFoundException
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.util.Log
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.FileProvider
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Shares a completed assistant reply or the active conversation as Markdown.
 * Replies and oversized conversations use files staged in `cacheDir/chat_exports/`
 * via [FileProvider]. Conversations can also use inline text or clipboard copy.
 *
 * Extracted from [MainActivity] with zero bidirectional callbacks.
 */
internal class ChatExportCoordinator(
    private val activity: AppCompatActivity,
) {
    fun shareReplyMarkdown(markdown: String) {
        activity.lifecycleScope.launch {
            val sent = shareReplyWith(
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
                    replyShareIntent(activity, target)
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
            if (sent == false && !activity.isDestroyed && !activity.isFinishing) {
                Toast.makeText(activity, R.string.reply_share_failed, Toast.LENGTH_SHORT).show()
            }
        }
    }

    fun exportConversationMarkdown(
        messages: List<ChatMessage>,
        modelName: String,
        conversationTitle: String? = null,
    ) {
        val turns = ConversationMarkdownExporter.fromChatMessages(messages)
        if (turns.isEmpty()) {
            Toast.makeText(activity, R.string.export_chat_empty_toast, Toast.LENGTH_SHORT).show()
            return
        }
        val exportedAt = SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US).format(Date())
        val labels = ConversationMarkdownExporter.ExportLabels(
            defaultTitle = activity.getString(R.string.export_chat_default_title),
            modelLabel = activity.getString(R.string.export_chat_label_model),
            exportedAtLabel = activity.getString(R.string.export_chat_label_exported_at),
            userLabel = activity.getString(R.string.export_chat_label_user),
            assistantLabel = activity.getString(R.string.export_chat_label_assistant),
            thinkingSummaryLabel = activity.getString(R.string.export_chat_label_thinking),
            documentAttachmentLabel = activity.getString(R.string.export_chat_label_document),
            imageAttachmentLabel = activity.getString(R.string.export_chat_label_image),
            videoAttachmentLabel = activity.getString(R.string.export_chat_label_video),
            generatedImageLabel = activity.getString(R.string.export_chat_label_generated_image),
            truncatedNotice = activity.getString(R.string.export_chat_truncated_notice),
        )
        val result = ConversationMarkdownExporter.export(
            turns = turns,
            modelName = modelName,
            exportedAt = exportedAt,
            conversationTitle = conversationTitle,
            labels = labels,
        )
        if (result == null) {
            Toast.makeText(activity, R.string.export_chat_empty_toast, Toast.LENGTH_SHORT).show()
            return
        }

        if (!result.fitsIntentShare) {
            shareLargeMarkdownAsFile(result, exportedAt)
            return
        }

        val shareIntent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_SUBJECT, result.title)
            putExtra(Intent.EXTRA_TEXT, result.markdown)
        }
        try {
            activity.startActivity(
                Intent.createChooser(
                    shareIntent,
                    activity.getString(R.string.export_chat_chooser_title),
                )
            )
        } catch (_: ActivityNotFoundException) {
            copyMarkdownToClipboard(result.title, result.markdown, R.string.export_chat_copied_fallback_toast)
        } catch (_: RuntimeException) {
            copyMarkdownToClipboard(result.title, result.markdown, R.string.export_chat_copied_fallback_toast)
        }
    }

    private fun shareLargeMarkdownAsFile(
        result: ConversationMarkdownExporter.ExportResult,
        exportedAt: String,
    ) {
        activity.lifecycleScope.launch {
            val uri = withContext(Dispatchers.IO) {
                try {
                    val target = stageExportFile(
                        cacheDir = activity.cacheDir,
                        exportedAt = exportedAt,
                        markdown = result.markdown,
                    )
                    FileProvider.getUriForFile(
                        activity.applicationContext,
                        "${activity.packageName}.fileprovider",
                        target,
                    )
                } catch (e: Exception) {
                    Log.w(TAG, "Failed to stage Markdown export file", e)
                    null
                }
            }
            if (activity.isDestroyed || activity.isFinishing) return@launch
            if (uri == null) {
                copyMarkdownToClipboard(
                    result.title,
                    result.markdown,
                    R.string.export_chat_copied_too_large_toast,
                )
                return@launch
            }
            val shareIntent = Intent(Intent.ACTION_SEND).apply {
                type = "text/markdown"
                putExtra(Intent.EXTRA_SUBJECT, result.title)
                putExtra(Intent.EXTRA_STREAM, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            try {
                activity.startActivity(
                    Intent.createChooser(
                        shareIntent,
                        activity.getString(R.string.export_chat_chooser_title),
                    )
                )
            } catch (_: ActivityNotFoundException) {
                copyMarkdownToClipboard(
                    result.title,
                    result.markdown,
                    R.string.export_chat_copied_too_large_toast,
                )
            } catch (_: RuntimeException) {
                copyMarkdownToClipboard(
                    result.title,
                    result.markdown,
                    R.string.export_chat_copied_too_large_toast,
                )
            }
        }
    }

    private fun copyMarkdownToClipboard(label: String, markdown: String, toastRes: Int) {
        if (activity.isDestroyed || activity.isFinishing) return
        val clipboard = activity.getSystemService(ClipboardManager::class.java)
        if (clipboard == null) {
            Toast.makeText(activity, R.string.export_chat_copy_failed_toast, Toast.LENGTH_SHORT).show()
            return
        }
        val (safeMarkdown, clamped) = ConversationMarkdownExporter.clampForBinderClipboard(
            markdown = markdown,
            truncatedNotice = activity.getString(R.string.export_chat_truncated_notice),
        )
        val copied = try {
            clipboard.setPrimaryClip(ClipData.newPlainText(label, safeMarkdown))
            true
        } catch (e: RuntimeException) {
            Log.w(TAG, "Clipboard copy failed for Markdown export", e)
            false
        }
        val messageRes = resolveClipboardToastRes(
            copied = copied,
            clamped = clamped,
            defaultToastRes = toastRes,
            tooLargeToastRes = R.string.export_chat_copied_too_large_toast,
            failedToastRes = R.string.export_chat_copy_failed_toast,
        )
        Toast.makeText(activity, messageRes, Toast.LENGTH_SHORT).show()
    }

    companion object {
        private const val TAG = "ChatExportCoordinator"
        private const val EXPORT_DIR_NAME = "chat_exports"
        private const val EXPORT_FILE_PREFIX = "mobiinfer-chat-"

        internal fun replyShareIntent(context: Context, file: File): Intent {
            val uri = FileProvider.getUriForFile(
                context,
                "${context.packageName}.fileprovider",
                file,
                ReplyFileExport.FILE_NAME,
            )
            return Intent(Intent.ACTION_SEND).apply {
                type = ReplyFileExport.MIME
                putExtra(Intent.EXTRA_STREAM, uri)
                clipData = ClipData.newRawUri(ReplyFileExport.FILE_NAME, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
        }

        /**
         * Stages [markdown] only after confirming an external receiver exists,
         * and deletes any staged file on failure or host teardown.
         * Returns `true` on launch, `false` on failure, or `null` if host is not alive.
         */
        internal suspend fun <T> shareReplyWith(
            cacheDir: File,
            markdown: String,
            ownPackage: String,
            queryReceivers: () -> List<String>,
            buildPayload: (File) -> T,
            isAlive: () -> Boolean,
            launchChooser: (T) -> Unit,
            runIo: suspend (suspend () -> T?) -> T? = { it() },
            deleteFile: suspend (File) -> Unit = { file -> file.delete() },
        ): Boolean? {
            var unsharedFile: File? = null
            try {
                val payload = runCatchingNonCancellation {
                    runIo {
                        if (!ReplyFileExport.hasOtherReceiver(ownPackage, queryReceivers())) {
                            return@runIo null
                        }
                        val staged = ReplyFileExport.stage(cacheDir, markdown)
                        unsharedFile = staged
                        buildPayload(staged)
                    }
                }.getOrNull() ?: return if (isAlive()) false else null
                if (!isAlive()) return null
                val sent = runCatchingNonCancellation { launchChooser(payload) }.isSuccess
                if (sent) unsharedFile = null
                return sent
            } finally {
                // IO may finish staging just as the lifecycle scope is cancelled.
                unsharedFile?.let { deleteFile(it) }
            }
        }

        /**
         * Prunes prior staged `mobiinfer-chat-*` exports inside `cacheDir/chat_exports/`
         * and writes the fresh UTF-8 Markdown file.
         */
        internal fun stageExportFile(
            cacheDir: File,
            exportedAt: String,
            markdown: String,
        ): File {
            val exportDir = File(cacheDir, EXPORT_DIR_NAME).apply { mkdirs() }
            exportDir.listFiles()?.forEach { old ->
                if (old.isFile && old.name.startsWith(EXPORT_FILE_PREFIX)) {
                    old.delete()
                }
            }
            val fileName = ConversationMarkdownExporter.buildSafeExportFileName(exportedAt)
            return File(exportDir, fileName).apply {
                writeText(markdown, Charsets.UTF_8)
            }
        }

        internal fun resolveClipboardToastRes(
            copied: Boolean,
            clamped: Boolean,
            defaultToastRes: Int,
            tooLargeToastRes: Int,
            failedToastRes: Int,
        ): Int = when {
            !copied -> failedToastRes
            clamped -> tooLargeToastRes
            else -> defaultToastRes
        }
    }
}
