package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.IOException

/** Main-thread ownership of the history restored before a chat request. */
internal class ConversationReplay(
    private val currentConversationId: () -> String?,
    private val currentConversationLoadToken: () -> Long,
    private val messages: List<ChatMessage>,
    private val hiddenHistory: () -> List<ChatMessage>,
    private val load: (String) -> List<ChatMessage>?,
) {
    private var restoredHiddenHistory: Target? = null

    data class Target(val id: String, val loadToken: Long, val expectsHistory: Boolean)

    // Capture on Main before adding the pending user row. A new draft has no file yet.
    fun capture(): Target? = currentConversationId()?.let {
        Target(it, currentConversationLoadToken(), hasPersistableHistory())
    }

    fun isCurrent(target: Target): Boolean =
        target.id == currentConversationId() && target.loadToken == currentConversationLoadToken()

    // Called on Main. Never credit a replay that completed after a switch, even A -> B -> A.
    suspend fun restore(
        target: Target,
        pendingUserId: Long? = null,
        apply: suspend (List<ChatHistoryTurn>) -> Unit,
    ) {
        fun checkOwner() {
            if (!isCurrent(target)) throw CancellationException("Conversation changed")
        }
        checkOwner()
        restoredHiddenHistory = null
        val turns = withContext(ConversationStore.ioDispatcher) {
            val saved = load(target.id)
            if (saved == null && target.expectsHistory) throw IOException("Cannot read conversation history")
            // onStop can checkpoint the pending prompt. An older identical prompt still belongs.
            val rows = saved.orEmpty()
            ConversationStore.toHistoryTurns(
                if (pendingUserId == null) rows else rows.filterNot { it is ChatMessage.UserMessage && it.id == pendingUserId }
            )
        }
        checkOwner()
        withContext(Dispatchers.IO) { apply(turns) }
        checkOwner()
        if (hiddenHistory().any { it is ChatMessage.UserMessage && !it.excludeFromHistory } &&
            turns.any { it.role == "user" }
        ) {
            restoredHiddenHistory = target
        }
    }

    fun isFirstUserTurn(pendingRestore: Boolean): Boolean {
        if (!pendingRestore && restoredHiddenHistory?.let(::isCurrent) == true) return false
        // The last user row is the current text, image or video, even during image prefill.
        val current = messages.indexOfLast { it is ChatMessage.UserMessage }
        return (0 until current).none { index ->
            val row = messages[index]
            row is ChatMessage.UserMessage && !row.excludeFromHistory
        }
    }

    fun hasPersistableHistory(): Boolean =
        ConversationStore.hasPersistableContent(hiddenHistory()) ||
            ConversationStore.hasPersistableContent(messages)

    fun clear() {
        restoredHiddenHistory = null
    }
}
