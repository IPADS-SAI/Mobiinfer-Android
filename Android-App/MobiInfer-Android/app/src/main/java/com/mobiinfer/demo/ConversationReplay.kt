package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.IOException

/**
 * Generation-guarded transactional state for `pendingRestore`.
 *
 * Every [markPending] advances [generation], so an older in-flight clear,
 * restore, compaction, or pre-turn sync cannot clear a newer pending flag via
 * [clearIfGenerationMatches], and failed or cancelled operations never drop an
 * active flag.
 */
internal class PendingRestoreState {
    var isPending: Boolean = false
        private set

    var generation: Long = 0L
        private set

    private var inFlightRestoreGeneration: Long = -1L

    fun markPending(): Long {
        isPending = true
        generation++
        return generation
    }

    fun setPending(pending: Boolean): Long =
        if (pending) {
            markPending()
        } else {
            clearUnconditionally()
            generation
        }

    fun capture(): Pair<Boolean, Long> = isPending to generation

    fun beginInFlightRestore(): Long? {
        if (!isPending || inFlightRestoreGeneration != -1L) return null
        return generation.also { inFlightRestoreGeneration = it }
    }

    fun endInFlightRestore(gen: Long) {
        if (inFlightRestoreGeneration == gen) {
            inFlightRestoreGeneration = -1L
        }
    }

    fun clearIfGenerationMatches(capturedGeneration: Long): Boolean {
        if (generation != capturedGeneration) return false
        isPending = false
        return true
    }

    fun markPendingIfGenerationMatches(capturedGeneration: Long): Boolean {
        if (generation != capturedGeneration) return false
        markPending()
        return true
    }

    fun clearUnconditionally() {
        isPending = false
        generation++
    }
}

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

    companion object {
        internal fun ensureConversationId(
            currentId: String?,
            allocate: () -> String = ConversationStore::newDraftId,
        ): String = currentId?.takeIf(ConversationStore::isValidConversationId) ?: allocate()
    }

    // Capture on Main before adding the pending user row. A new draft has no file yet.
    fun capture(): Target? = currentConversationId()?.let {
        Target(it, currentConversationLoadToken(), hasPersistableHistory())
    }

    fun isCurrent(target: Target): Boolean =
        target.id == currentConversationId() && target.loadToken == currentConversationLoadToken()

    /**
     * Snapshots the authoritative in-memory conversation timeline (`hiddenHistory + messages`)
     * into replayable [ChatHistoryTurn]s while excluding any in-flight outgoing turn rows by ID.
     * Must be called on the main thread.
     */
    fun snapshotHistoryTurns(excludeMessageIds: Set<Long> = emptySet()): List<ChatHistoryTurn> {
        val hidden = hiddenHistory()
        val combined = ArrayList<ChatMessage>(hidden.size + messages.size)
        combined.addAll(hidden)
        for (row in messages) {
            if (row.id !in excludeMessageIds) {
                combined.add(row)
            }
        }
        return ConversationStore.toHistoryTurns(combined)
    }

    internal fun hasCachedDisplaySourceForTest(): Boolean = source != null

    /**
     * Records that [turns] were restored for [target] so subsequent turns on a
     * lazy-switched conversation preserve [hiddenHistory] without resetting it.
     */
    fun markRestored(target: Target?, turns: List<ChatHistoryTurn>) {
        if (target != null && isCurrent(target)) {
            source = null
            restoredHiddenHistory = if (
                ConversationStore.toHistoryTurns(hiddenHistory()).isNotEmpty() &&
                turns.isNotEmpty()
            ) {
                target
            } else {
                null
            }
        } else if (target == null) {
            source = null
            restoredHiddenHistory = null
        }
    }

    /**
     * Main-thread replay backed directly by the authoritative in-memory timeline
     * (`hiddenHistory + messages`), avoiding races with asynchronous disk saves on
     * [ConversationStore.writeScope] while preserving conversation-switch ownership checks.
     */
    suspend fun restoreFromMemory(
        target: Target,
        excludeMessageIds: Set<Long> = emptySet(),
        apply: suspend (List<ChatHistoryTurn>) -> Unit,
    ) {
        fun checkOwner() {
            if (!isCurrent(target)) throw CancellationException("Conversation changed")
        }
        checkOwner()
        source = null
        restoredHiddenHistory = null
        val turns = snapshotHistoryTurns(excludeMessageIds)
        checkOwner()
        withContext(Dispatchers.IO) { apply(turns) }
        currentCoroutineContext().ensureActive()
        checkOwner()
        markRestored(target, turns)
    }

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
        currentCoroutineContext().ensureActive()
        checkOwner()
        markRestored(target, turns)
    }

    fun isFirstUserTurn(pendingRestore: Boolean): Boolean {
        if (!pendingRestore && restoredHiddenHistory?.let(::isCurrent) == true) return false
        // The last user row is the current text, image or video, even during image prefill.
        val current = messages.indexOfLast { it is ChatMessage.UserMessage }
        val priorVisible = if (current >= 0) messages.subList(0, current) else messages
        return ConversationStore.toHistoryTurns(priorVisible).isEmpty()
    }

    fun hasPersistableHistory(): Boolean =
        ConversationStore.hasPersistableContent(hiddenHistory()) ||
            ConversationStore.hasPersistableContent(messages)

    fun clear(keepLoaded: Boolean = false) {
        restoredHiddenHistory = null
        if (!keepLoaded) source = null
    }
}
