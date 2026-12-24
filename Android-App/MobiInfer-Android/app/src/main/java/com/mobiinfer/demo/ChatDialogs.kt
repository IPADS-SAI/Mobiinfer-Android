package com.mobiinfer.demo

import android.widget.EditText
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Stateless confirmation and prompt dialog builders extracted from
 * [MainActivity] (clear chat, rename conversation, delete conversation,
 * insufficient-storage warning).
 */
internal object ChatDialogs {

    fun showClearChatDialog(
        activity: AppCompatActivity,
        onConfirmed: () -> Unit,
    ) {
        if (activity.isDestroyed || activity.isFinishing) return
        AlertDialog.Builder(activity)
            .setTitle(R.string.clear_chat)
            .setMessage(R.string.clear_chat_confirm)
            .setPositiveButton(R.string.confirm) { _, _ -> onConfirmed() }
            .setNegativeButton(R.string.cancel, null)
            .show()
    }

    fun showInsufficientStorageDialog(
        activity: AppCompatActivity,
        modelName: String,
        decision: StoragePreflight.SpaceDecision,
    ) {
        if (activity.isDestroyed || activity.isFinishing) return
        AlertDialog.Builder(activity)
            .setTitle(R.string.storage_preflight_title)
            .setMessage(
                activity.getString(
                    R.string.storage_preflight_message,
                    modelName,
                    StoragePreflight.formatStorageSize(decision.requiredBytesWithMargin),
                    StoragePreflight.formatStorageSize(decision.availableBytes),
                    StoragePreflight.formatStorageSize(decision.deficitBytes),
                )
            )
            .setPositiveButton(R.string.storage_preflight_ok, null)
            .show()
    }

    fun showRenameConversationDialog(
        activity: AppCompatActivity,
        meta: ConversationMeta,
        onRenamed: () -> Unit,
    ) {
        if (activity.isDestroyed || activity.isFinishing) return
        val untitled = ConversationStore.isUntitled(meta)
        val initialText = if (untitled) "" else meta.title
        val input = EditText(activity).apply {
            setText(initialText)
            setHint(if (untitled) R.string.default_conversation_title else R.string.rename_conversation_hint)
            setSelection(text.length)
        }
        AlertDialog.Builder(activity)
            .setTitle(R.string.rename_conversation)
            .setView(input)
            .setPositiveButton(R.string.confirm) { _, _ ->
                val name = sanitizeConversationTitle(input.text.toString())
                if (name != null && name != initialText) {
                    val appCtx = activity.applicationContext
                    activity.lifecycleScope.launch {
                        val renamed = withContext(ConversationStore.ioDispatcher + NonCancellable) {
                            runCatchingNonCancellation { ConversationStore.rename(appCtx, meta.id, name) }.isSuccess
                        }
                        if (activity.isDestroyed || activity.isFinishing) return@launch
                        if (renamed) onRenamed()
                        else Toast.makeText(activity, R.string.conversation_storage_error, Toast.LENGTH_LONG).show()
                    }
                }
            }
            .setNegativeButton(R.string.cancel, null)
            .show()
    }

    fun showDeleteConversationDialog(
        activity: AppCompatActivity,
        meta: ConversationMeta,
        isCurrentConversation: () -> Boolean,
        prepareDetachCurrent: () -> Long,
        onDeletedCurrent: (deleteToken: Long, nextConversationId: String?) -> Unit,
        onDeletedOther: () -> Unit,
    ) {
        if (activity.isDestroyed || activity.isFinishing) return
        AlertDialog.Builder(activity)
            .setTitle(R.string.delete_conversation_title)
            .setMessage(R.string.delete_conversation_confirm)
            .setPositiveButton(R.string.delete) { _, _ ->
                val appCtx = activity.applicationContext
                val deletingCurrent = isCurrentConversation()
                val deleteToken = if (deletingCurrent) prepareDetachCurrent() else -1L
                activity.lifecycleScope.launch {
                    val (deleted, nextId) = withContext(ConversationStore.ioDispatcher + NonCancellable) {
                        val success = runCatchingNonCancellation { ConversationStore.delete(appCtx, meta.id) }.isSuccess
                        val remaining = if (deletingCurrent) ConversationStore.list(appCtx) else emptyList()
                        val next = remaining.firstOrNull { it.id == meta.id } ?: remaining.firstOrNull()
                        success to next?.id
                    }
                    if (activity.isDestroyed || activity.isFinishing) return@launch
                    if (!deleted) Toast.makeText(activity, R.string.conversation_storage_error, Toast.LENGTH_LONG).show()
                    if (deletingCurrent) {
                        onDeletedCurrent(deleteToken, nextId)
                    } else {
                        onDeletedOther()
                    }
                }
            }
            .setNegativeButton(R.string.cancel, null)
            .show()
    }

    internal fun sanitizeConversationTitle(raw: String?): String? =
        raw?.trim()?.takeIf { it.isNotEmpty() }
}
