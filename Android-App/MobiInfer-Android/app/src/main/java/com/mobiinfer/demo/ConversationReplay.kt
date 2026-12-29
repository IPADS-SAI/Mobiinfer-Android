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
    private val load: (String, ConversationStore.DisplayLoad?) -> List<ChatMessage>?,
) {
    private var restoredHiddenHistory: Target? = null
    private class Source(val owner: Target, val load: ConversationStore.DisplayLoad)
    private var source: Source? = null

    private fun ChatMessage.withoutPreview(): ChatMessage = when {
        this is ChatMessage.UserMessage && imageBitmap != null -> copy(imageBitmap = null)
        this is ChatMessage.ImageResult && previewBitmap != null -> copy(previewBitmap = null)
        else -> this
    }

    // After the UI takes its own references, reuse the parser's list for at most
    // one replay. Never keep a preview alive across a model switch.
    fun rememberLoaded(loaded: ConversationStore.DisplayLoad) {
        source = null
        val owner = capture() ?: return
        if (loaded.version == null) return
        loaded.rows.replaceAll { it.withoutPreview() }
        source = Source(owner, loaded)
    }

    private fun takeMatchingLoad(pendingUserId: Long?): ConversationStore.DisplayLoad? {
        val previous = source ?: return null
        source = null
        if (!isCurrent(previous.owner)) return null
        val rows = previous.load.rows
        var index = 0
        fun matches(current: List<ChatMessage>): Boolean {
            for (row in current) {
                if (row is ChatMessage.WelcomeCard || row is ChatMessage.ModelDownloadPrompt ||
                    row is ChatMessage.AiMessage && row.isLoadingPlaceholder ||
                    row is ChatMessage.UserMessage && row.id == pendingUserId
                ) continue
                if (rows.getOrNull(index++) != row.withoutPreview()) return false
            }
            return true
        }
        return previous.load.takeIf { matches(hiddenHistory()) && matches(messages) && index == rows.size }
    }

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
        val loaded = takeMatchingLoad(pendingUserId)
        val turns = withContext(ConversationStore.ioDispatcher) {
            val saved = load(target.id, loaded)
            if (saved == null && target.expectsHistory) throw IOException("Cannot read conversation history")
            // onStop can checkpoint the pending prompt. An older identical prompt still belongs.
            val rows = saved.orEmpty()
            // Matching the UI already established that the loaded rows exclude
            // this prompt. Only a disk checkpoint can contain it.
            val history = if (pendingUserId == null || rows === loaded?.rows) rows else {
                rows.filterNot { it is ChatMessage.UserMessage && it.id == pendingUserId }
            }
            ConversationStore.toHistoryTurns(history)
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

    fun clear(keepLoaded: Boolean = false) {
        restoredHiddenHistory = null
        if (!keepLoaded) source = null
    }
}
