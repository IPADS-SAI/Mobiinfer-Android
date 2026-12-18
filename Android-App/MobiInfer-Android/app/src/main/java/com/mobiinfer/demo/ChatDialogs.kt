package com.mobiinfer.demo

import android.widget.EditText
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
        val input = EditText(activity).apply {
            setText(meta.title)
            setHint(R.string.rename_conversation_hint)
            setSelection(text.length)
        }
        AlertDialog.Builder(activity)
            .setTitle(R.string.rename_conversation)
            .setView(input)
            .setPositiveButton(R.string.confirm) { _, _ ->
                val name = sanitizeConversationTitle(input.text.toString())
                if (name != null) {
                    val appCtx = activity.applicationContext
                    activity.lifecycleScope.launch {
                        val renamed = try {
                            withContext(ConversationStore.ioDispatcher + NonCancellable) {
                                try {
                                    ConversationStore.rename(appCtx, meta.id, name)
                                    true
                                } catch (e: kotlinx.coroutines.CancellationException) {
                                    throw e
                                } catch (e: Exception) {
                                    false
                                }
                            }
                        } catch (e: Exception) {
                            false
                        }
                        if (!activity.isDestroyed && !activity.isFinishing) {
                            if (renamed) {
                                onRenamed()
                            } else {
                                android.widget.Toast.makeText(
                                    activity,
                                    R.string.rename_conversation_failed,
                                    android.widget.Toast.LENGTH_LONG
                                ).show()
                            }
                        }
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
                    val nextId = withContext(ConversationStore.ioDispatcher + NonCancellable) {
                        ConversationStore.delete(appCtx, meta.id)
                        if (deletingCurrent) {
                            ConversationStore.list(appCtx).firstOrNull()?.id
                        } else {
                            null
                        }
                    }
                    if (activity.isDestroyed || activity.isFinishing) return@launch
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
