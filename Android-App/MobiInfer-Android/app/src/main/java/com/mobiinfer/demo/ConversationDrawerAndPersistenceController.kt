package com.mobiinfer.demo

import android.os.Looper
import android.util.Log
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.mobiinfer.demo.ui.home.ConversationDrawerContentState
import com.mobiinfer.demo.ui.home.ConversationDrawerUiPort
import com.mobiinfer.demo.ui.home.HomeDrawerConversationItem
import com.mobiinfer.demo.ui.home.HomeDrawerSelectionState
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Coordinates the conversation history drawer UI (adapter, multi-select batch
 * delete controls, refresh, rename) and throttled/sequenced conversation
 * persistence for [MainActivity].
 */
internal class ConversationDrawerAndPersistenceController(
    private val activity: AppCompatActivity,
    private val messages: MutableList<ChatMessage>,
    private val currentConversationId: () -> String?,
    currentConversationLoadToken: () -> Long,
    private val isLoadingConversation: () -> Boolean,
    private val advanceMessageIdCounter: (Long) -> Unit,
    private val onOpenConversation: (id: String) -> Unit,
    private val onConfirmDeleteConversations: (ids: Set<String>) -> Unit,
    private val onExportConversations: (ids: Set<String>) -> Unit,
) {
    private var uiPort: ConversationDrawerUiPort? = null
    private val items = mutableListOf<ConversationMeta>()
    private var selectedId: String? = null
    private val checkedIds = mutableSetOf<String>()
    private var conversationListJob: Job? = null
    private var lastStreamPersistAt: Long = 0L

    var isDeletingConversations: Boolean = false
    var isExportingConversations: Boolean = false
        private set
    var isSelecting: Boolean = false
        private set

    val checkedCount: Int get() = checkedIds.size
    val allChecked: Boolean get() = items.isNotEmpty() && checkedCount == items.size

    fun setup(port: ConversationDrawerUiPort) {
        uiPort = port
        renderState()
    }

    fun setSelecting(selecting: Boolean) {
        if (isSelecting == selecting || (selecting && items.isEmpty())) return
        isSelecting = selecting
        checkedIds.clear()
        renderState()
    }

    fun submitList(list: List<ConversationMeta>, activeId: String?) {
        items.clear()
        items.addAll(list)
        selectedId = activeId
        checkedIds.retainAll(list.mapTo(HashSet()) { it.id })
        if (items.isEmpty()) isSelecting = false
        renderState()
    }

    fun toggleAll() {
        if (!isSelecting) return
        if (allChecked) checkedIds.clear() else items.mapTo(checkedIds) { it.id }
        renderState()
    }

    fun checkedConversations(): Set<String> = checkedIds.toSet()

    fun onSelectModeClick() {
        setSelecting(!isSelecting)
    }

    fun onSelectAllClick() {
        toggleAll()
    }

    fun onBulkDeleteClick() {
        if (checkedIds.isEmpty() || isDeletingConversations || isExportingConversations) return
        onConfirmDeleteConversations(checkedIds.toSet())
    }

    fun onBulkExportClick() {
        if (checkedIds.isEmpty() || isDeletingConversations || isExportingConversations) return
        isExportingConversations = true
        renderState()
        try {
            onExportConversations(checkedIds.toSet())
        } catch (e: Exception) {
            Log.w(TAG, "Batch export failed to start", e)
            isExportingConversations = false
            renderState()
        }
    }

    fun setExportingConversations(exporting: Boolean) {
        if (isExportingConversations == exporting) return
        isExportingConversations = exporting
        renderState()
    }

    fun onConversationClicked(id: String) {
        val meta = items.firstOrNull { it.id == id } ?: return
        if (isSelecting) {
            if (!checkedIds.add(id)) checkedIds.remove(id)
            renderState()
            return
        }
        if (id != currentConversationId()) {
            onOpenConversation(meta.id)
        }
        uiPort?.closeDrawer()
    }

    fun onConversationDeleteClicked(id: String) {
        val meta = items.firstOrNull { it.id == id } ?: return
        onConfirmDeleteConversations(setOf(meta.id))
    }

    fun onConversationRenameClicked(id: String) {
        val meta = items.firstOrNull { it.id == id } ?: return
        showRenameDialog(meta)
    }

    fun onConversationSelectionToggled(id: String) {
        if (!isSelecting) return
        if (!checkedIds.add(id)) checkedIds.remove(id)
        renderState()
    }

    fun onConversationMultiSelectClicked(id: String) {
        val meta = items.firstOrNull { it.id == id } ?: return
        if (isDeletingConversations) return
        if (!isSelecting) {
            isSelecting = true
            checkedIds.clear()
        }
        checkedIds.add(meta.id)
        renderState()
    }

    fun onDrawerClosed() {
        setSelecting(false)
    }

    fun updateSelectionControls() {
        renderState()
    }

    private fun renderState() {
        val port = uiPort ?: return
        val defaultTitle = activity.getString(R.string.default_conversation_title)
        val conversations = items.map { meta ->
            HomeDrawerConversationItem(
                id = meta.id,
                title = ConversationStore.displayTitle(meta, defaultTitle),
                isCurrent = meta.id == selectedId,
                isChecked = meta.id in checkedIds,
            )
        }
        val selectionBusy = isDeletingConversations || isExportingConversations
        val selection = HomeDrawerSelectionState(
            isSelecting = isSelecting,
            checkedCount = checkedIds.size,
            allChecked = allChecked,
            selectModeEnabled = items.isNotEmpty() && !isDeletingConversations,
            bulkDeleteEnabled = checkedIds.isNotEmpty() && !selectionBusy,
            bulkExportEnabled = checkedIds.isNotEmpty() && !selectionBusy,
            isExporting = isExportingConversations,
        )
        port.render(ConversationDrawerContentState(conversations, selection))
    }

    fun refreshList() {
        val appCtx = activity.applicationContext
        conversationListJob?.cancel()
        conversationListJob = activity.lifecycleScope.launch {
            val items = withContext(ConversationStore.ioDispatcher) {
                ConversationStore.list(appCtx)
            }
            if (activity.isDestroyed || activity.isFinishing) return@launch
            submitList(items, currentConversationId())
        }
    }

    fun showStorageError() {
        activity.runOnUiThread {
            if (!activity.isDestroyed && !activity.isFinishing) {
                Toast.makeText(activity, R.string.conversation_storage_error, Toast.LENGTH_LONG).show()
            }
        }
    }

    // A lazy model switch shows a welcome card but keeps the same conversation.
    // Retain the hidden rows for checkpoints without holding their bitmap previews.
    private var hiddenHistory: List<ChatMessage> = emptyList()
    val historyReplay = ConversationReplay(
        currentConversationId = currentConversationId,
        currentConversationLoadToken = currentConversationLoadToken,
        messages = messages,
        hiddenHistory = { hiddenHistory },
        load = { id, loaded -> ConversationStore.loadForReplay(activity.applicationContext, id, loaded) },
    )

    fun hasPersistableHistory(): Boolean = historyReplay.hasPersistableHistory()

    internal fun currentConversationMessages(): List<ChatMessage> = hiddenHistory + messages

    fun retainHistoryForModelSwitch() {
        historyReplay.clear(keepLoaded = true)
        if (currentConversationId() == null || isLoadingConversation()) return
        hiddenHistory = hiddenHistory + messages.mapNotNull { message ->
            when (message) {
                is ChatMessage.UserMessage -> message.copy(imageBitmap = null)
                is ChatMessage.AiMessage -> message.takeUnless { it.isLoadingPlaceholder }
                is ChatMessage.ImageResult -> message.takeUnless { it.isGenerating }?.copy(previewBitmap = null)
                else -> null
            }
        }
    }

    fun forgetHiddenHistory() {
        historyReplay.clear()
        hiddenHistory = emptyList()
    }

    internal fun replaceCallTurnTranscriptInHiddenHistory(
        userMessageId: Long?,
        placeholderText: String,
        transcript: String,
        recapMessageId: Long? = null,
        updatedRecap: MeetingMinutesExporter.Session? = null,
    ): Boolean {
        if (hiddenHistory.isEmpty()) return false
        val updated = hiddenHistory.toMutableList()
        if (!updated.replaceCallTurnTranscript(
                userMessageId = userMessageId,
                placeholderText = placeholderText,
                transcript = transcript,
                recapMessageId = recapMessageId,
                updatedRecap = updatedRecap,
            )
        ) {
            return false
        }
        hiddenHistory = updated
        historyReplay.clear()
        return true
    }

    fun addCompletedImage(result: ChatMessage.ImageResult, beforeAiId: Long?): Boolean {
        val rows = hiddenHistory + messages
        if (rows.any { it is ChatMessage.ImageResult && it.pngPath == result.pngPath }) return false
        val id = ConversationStore.availableMessageId(result.id, rows.mapTo(HashSet()) { it.id })
        val item = result.copy(id = id)
        val anchor = rows.indexOfFirst {
            result.requestedByModel == true && it is ChatMessage.AiMessage && it.id == beforeAiId
        }
        when {
            anchor < 0 -> messages.add(item)
            anchor < hiddenHistory.size -> hiddenHistory = hiddenHistory.toMutableList().apply { add(anchor, item) }
            else -> messages.add(anchor - hiddenHistory.size, item)
        }
        advanceMessageIdCounter(id + 1)
        return true
    }

    /**
     * Saves now, then runs [afterwards] in the same IO task so image pruning
     * never observes a stale `messages.json`.
     */
    fun persistCurrentThen(afterwards: () -> Unit) {
        val id = currentConversationId()
        if (id == null || isLoadingConversation()) {
            afterwards()
            return
        }
        val appCtx = activity.applicationContext
        val snapshot = hiddenHistory + messages
        ConversationStore.writeScope.launch {
            try {
                ConversationStore.save(appCtx, id, snapshot)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Conversation save failed", e)
                showStorageError()
                return@launch
            }
            try {
                afterwards()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Post-save maintenance failed", e)
            }
        }
    }

    fun persistCurrent() {
        val id = currentConversationId() ?: return
        if (isLoadingConversation()) return
        // `messages` is only mutated on the main thread; marshal snapshots to Main.
        if (Looper.myLooper() != Looper.getMainLooper()) {
            activity.runOnUiThread { persistCurrent() }
            return
        }
        val appCtx = activity.applicationContext
        val snapshot = hiddenHistory + messages
        ConversationStore.writeScope.launch {
            try {
                ConversationStore.save(appCtx, id, snapshot)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Conversation save failed", e)
                showStorageError()
            }
        }
    }

    fun resetStreamingPersistThrottle() {
        lastStreamPersistAt = 0L
    }

    /**
     * Checkpoints the conversation while the assistant answer is streaming,
     * throttled to [STREAM_PERSIST_INTERVAL_MS].
     */
    fun persistDuringStreaming(nowMs: Long = System.currentTimeMillis()) {
        if (nowMs - lastStreamPersistAt < STREAM_PERSIST_INTERVAL_MS) return
        lastStreamPersistAt = nowMs
        persistCurrent()
    }

    fun showRenameDialog(meta: ConversationMeta) {
        ChatDialogs.showRenameConversationDialog(activity, meta, onRenamed = ::refreshList)
    }

    companion object {
        private const val TAG = "ConvDrawerPersist"
        internal const val STREAM_PERSIST_INTERVAL_MS = 1000L
    }
}
