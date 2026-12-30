package com.mobiinfer.demo

import android.os.Looper
import android.util.Log
import android.view.View
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.drawerlayout.widget.DrawerLayout
import androidx.lifecycle.lifecycleScope
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.button.MaterialButton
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
    private val drawerLayout: DrawerLayout,
    private val recyclerConversations: RecyclerView,
    private val messages: MutableList<ChatMessage>,
    private val currentConversationId: () -> String?,
    currentConversationLoadToken: () -> Long,
    private val isLoadingConversation: () -> Boolean,
    private val advanceMessageIdCounter: (Long) -> Unit,
    private val onOpenConversation: (id: String) -> Unit,
    private val onConfirmDeleteConversations: (ids: Set<String>) -> Unit,
) {
    private lateinit var conversationAdapter: ConversationAdapter
    private var conversationListJob: Job? = null
    private var lastStreamPersistAt: Long = 0L

    var isDeletingConversations: Boolean = false

    fun setup() {
        conversationAdapter = ConversationAdapter(
            onOpen = { meta ->
                if (meta.id != currentConversationId()) {
                    onOpenConversation(meta.id)
                }
                drawerLayout.closeDrawers()
            },
            onDelete = { meta -> onConfirmDeleteConversations(setOf(meta.id)) },
            onRename = { meta -> showRenameDialog(meta) },
            onSelectionChanged = ::updateSelectionControls,
        )
        recyclerConversations.layoutManager = LinearLayoutManager(activity)
        recyclerConversations.adapter = conversationAdapter
        activity.findViewById<View>(R.id.btn_conv_select_mode).setOnClickListener {
            conversationAdapter.setSelecting(!conversationAdapter.isSelecting)
        }
        activity.findViewById<View>(R.id.btn_conv_select_all).setOnClickListener {
            conversationAdapter.toggleAll()
        }
        activity.findViewById<View>(R.id.btn_conv_bulk_delete).setOnClickListener {
            onConfirmDeleteConversations(conversationAdapter.checkedConversations())
        }
        drawerLayout.addDrawerListener(object : DrawerLayout.SimpleDrawerListener() {
            override fun onDrawerClosed(drawerView: View) = conversationAdapter.setSelecting(false)
        })
        updateSelectionControls()
    }

    fun setSelecting(selecting: Boolean) {
        if (::conversationAdapter.isInitialized) {
            conversationAdapter.setSelecting(selecting)
        }
    }

    fun submitList(items: List<ConversationMeta>, activeId: String?) {
        if (::conversationAdapter.isInitialized) {
            conversationAdapter.submit(items, activeId)
        }
    }

    fun updateSelectionControls() {
        if (!::conversationAdapter.isInitialized) return
        val selecting = conversationAdapter.isSelecting
        activity.findViewById<View>(R.id.tv_recent_conversations).visibility =
            if (selecting) View.GONE else View.VISIBLE
        activity.findViewById<MaterialButton>(R.id.btn_conv_select_mode).apply {
            setText(if (selecting) R.string.cancel else R.string.batch_delete_conversations)
            isEnabled = conversationAdapter.itemCount > 0 && !isDeletingConversations
        }
        activity.findViewById<MaterialButton>(R.id.btn_conv_select_all).apply {
            visibility = if (selecting) View.VISIBLE else View.GONE
            setText(
                if (conversationAdapter.allChecked) {
                    R.string.deselect_all_conversations
                } else {
                    R.string.select_all_conversations
                }
            )
        }
        activity.findViewById<MaterialButton>(R.id.btn_conv_bulk_delete).apply {
            visibility = if (selecting) View.VISIBLE else View.GONE
            val count = conversationAdapter.checkedCount
            text = activity.getString(R.string.delete_conversations_count, count)
            isEnabled = count > 0 && !isDeletingConversations
        }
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
