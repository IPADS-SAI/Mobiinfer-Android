package com.mobiinfer.demo.ui.home

import android.graphics.Bitmap
import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.ContextWrapper
import android.content.res.ColorStateList
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.text.Layout
import android.text.SpannableString
import android.text.Spanned
import android.util.LruCache
import android.util.TypedValue
import android.view.View
import android.view.ViewGroup
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.widget.AppCompatImageButton
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.LocalTextSelectionColors
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.text.selection.TextSelectionColors
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.ripple
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.Stable
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.res.colorResource
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.testTagsAsResourceId
import androidx.compose.ui.semantics.text
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.mobiinfer.demo.AiMetricsLabels
import com.mobiinfer.demo.AssistantReply
import com.mobiinfer.demo.ChatMessage
import com.mobiinfer.demo.ChatMessageDiffCallback
import com.mobiinfer.demo.DownloadAction
import com.mobiinfer.demo.ImageOutput
import com.mobiinfer.demo.InferenceBackendPolicy
import com.mobiinfer.demo.LlamaEngine
import com.mobiinfer.demo.MarkdownCodeBlockExtractor
import com.mobiinfer.demo.MarkdownEscape
import com.mobiinfer.demo.MarkdownTablePrewarmer
import com.mobiinfer.demo.MeetingMinutesExporter
import com.mobiinfer.demo.R
import com.mobiinfer.demo.ReplyMarkdown
import com.mobiinfer.demo.StreamingTableMarkdown
import com.mobiinfer.demo.diagnostics.MessageDiagnosticsSnapshot
import com.mobiinfer.demo.formatAiMetricsLayout
import com.mobiinfer.demo.resolveChipsetLabel
import io.noties.markwon.Markwon
import io.noties.markwon.ext.tables.TablePlugin
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/**
 * Compose implementation of the homepage chat list and its message rows.
 *
 * Boundaries kept from the legacy implementation:
 * - Sending, stopping, downloading, image generation, persistence, model
 *   selection and conversation ownership stay in MainActivity and the existing
 *   coordinators. This file only renders state and forwards callbacks.
 * - [HomeChatListState] mirrors the previous adapter's outward update surface
 *   (submitList, active AI/download/image rows, live prefill/stream text).
 *   It keeps the 66 ms streaming throttle, per-message live overrides and
 *   identity checks around callbacks that used to rely on RecyclerView
 *   rebinding (DownloadPrompt actions, finished ImageResult reseed, AI reply
 *   export/recap, clear/reload races). The state holder is meant to be owned
 *   by the Activity/coordinators on the main thread, just like the previous adapter.
 * - [HomeChatListCallbacks] covers every callback previously installed through
 *   the previous adapter's setters/properties. Callers pass the exact message instance
 *   where the old code did (download card prompt, image result row, AI row), so
 *   InlineDownloadCoordinator's `messages.none { it === prompt }`,
 *   ImageToolCoordinator's reseed target checks and ReplyFileCoordinator's
 *   identity/token checks keep rejecting stale clicks.
 * - Markdown rendering stays on Markwon inside an isolated AndroidView
 *   TextView. [MarkdownTextView] preserves the full and streaming renderer
 *   split, StreamingTableMarkdown splitting, MarkdownTablePrewarmer, table
 *   scheduled-row cleanup, selectability during streaming, and the
 *   `onStreamingRender` (follow-bottom) invocation points. The caller owns the
 *   two Markwon instances exactly like the previous adapter's constructor arguments.
 *
 * Conversation state: callers should call [HomeChatListState.setConversationListToken]
 * when switching conversations or reloading history. Item keys include that
 * token so recycled rows from another load cannot keep a stale selection /
 * expand / image-decode state; message ids alone remain the identity used by
 * ChatMessageDiffCallback. Even without the explicit token, replacing a list
 * with a disjoint id set bumps the key epoch automatically.
 */

/**
 * All click/copy callbacks previously wired with the previous adapter.setOnXxx(),
 * setCallRecapAction(), onReplyFile and imageReseedAction.
 */
@Stable
internal data class HomeChatListCallbacks(
    val onSuggestionClick: ((String) -> Unit)? = null,
    val onSuggestionImageClick: (() -> Unit)? = null,
    val onWelcomeVideoCallClick: (() -> Unit)? = null,
    val onWelcomeVoiceCallClick: (() -> Unit)? = null,
    val onCallRecapAction: (MeetingMinutesExporter.Session, Boolean) -> Unit = { _, _ -> },
    val onStopClick: (() -> Unit)? = null,
    val onDownloadAction: ((ChatMessage.ModelDownloadPrompt, DownloadAction) -> Unit)? = null,
    val onImageClick: ((String) -> Unit)? = null,
    val onImageLongClick: ((String) -> Unit)? = null,
    val onCopyResponse: ((String) -> Unit)? = null,
    val onReplyFile: ((View, ChatMessage.AiMessage, String) -> Unit)? = null,
    val onSpeakClick: ((ChatMessage.AiMessage) -> Unit)? = null,
    val onImageErrorClick: ((String) -> Unit)? = null,
    val imageReseedAction: ((ChatMessage.ImageResult) -> (() -> Unit)?)? = null,
)

/**
 * State holder for [HomeChatList], API-compatible with the parts of the previous adapter
 * that coordinators call. Most methods must be called on the main thread, as
 * was already required for ListAdapter.
 */
@Stable
internal class HomeChatListState(
    val onStreamingRender: () -> Unit = {},
    private val isMainThread: () -> Boolean = { Looper.myLooper() == Looper.getMainLooper() },
) : ChatListUiPort {
    private companion object {
        // Coalesce bursts of tokens into a single text update, matching
        // legacy streaming render interval.
        const val STREAM_RENDER_INTERVAL_MS = 66L
    }

    private val mainHandler by lazy { Handler(Looper.getMainLooper()) }
    private val diffCallback = ChatMessageDiffCallback()

    // Message order and per-id snapshots. Updating one id only invalidates that
    // item's Composition scope; streaming/live rows do not resubmit the list.
    private val order = mutableStateListOf<Long>()
    private val itemsById = mutableStateMapOf<Long, ChatMessage>()
    private val itemRevisions = mutableStateMapOf<Long, Long>()

    private val conversationEpochState = mutableStateOf(0L)
    private var lastConversationToken: Any? = null

    // ---- active assistant row (mirrors the previous adapter active holder/id) ----
    private val activeAiIdState = mutableStateOf(-1L)
    private val speakingMessageIdState = mutableStateOf<Long?>(null)
    private val renderedStreamTextState = mutableStateOf<String?>(null)
    private val streamRenderVersionState = mutableStateOf(0L)
    private val streamBindVersionState = mutableStateOf(0L)
    private val pendingWaitingState = mutableStateOf<Boolean?>(null)
    private val livePrefillActiveState = mutableStateOf(false)
    private val livePrefillValueState = mutableStateOf<String?>(null)
    private var activeAiBoundId = -1L
    private var latestStreamText: String? = null
    private var latestPrefillActive = false
    private var latestPrefillStatus: String? = null
    private var streamingVisible = true
    private var streamRenderScheduled = false
    private var lastStreamRenderAt = 0L
    private val flushStreamRunnable = Runnable { flushStreamRenderNow() }

    // ---- active download row ----
    private val activeDownloadIdState = mutableStateOf(-1L)
    private val latestDownloadProgressState = mutableStateOf<Pair<Float, String?>?>(null)

    // ---- live image rows ----
    // Newest progress/preview per generating ImageResult id. A row reads this
    // map in place instead of waiting for a list resubmission (previous adapter
    // planted these into bound holders and throttled fallback rebinds; Compose
    // state updates repaint only the affected row, so the fallback rebind
    // throttle is unnecessary here).
    private val liveImageStates = mutableStateMapOf<Long, ChatMessage.ImageResult>()
    private val imageProgressFloors = mutableStateMapOf<Long, Float>()

    override val currentList: List<ChatMessage>
        get() = order.mapNotNull { itemsById[it] }

    override val itemCount: Int
        get() = order.size

    internal val orderedIds: List<Long>
        get() = order

    internal val conversationEpoch: Long
        get() = conversationEpochState.value

    internal fun itemForId(id: Long): ChatMessage? = itemsById[id]

    internal fun revisionOf(id: Long): Long = itemRevisions[id] ?: 0L

    internal fun isCurrentInstance(item: ChatMessage): Boolean = itemsById[item.id] === item

    /** Clears per-item selection/expand/decode state when a new conversation load starts. */
    fun setConversationListToken(token: Any?) {
        if (token == lastConversationToken) return
        lastConversationToken = token
        conversationEpochState.value = conversationEpochState.value + 1L
    }

    private fun bumpRevision(id: Long) {
        itemRevisions[id] = (itemRevisions[id] ?: 0L) + 1L
    }

    private fun bumpConversationEpoch() {
        conversationEpochState.value = conversationEpochState.value + 1L
    }

    /**
     * Replaces the displayed snapshot. Mirrors ListAdapter.submitList(list,
     * commitCallback): the callback runs on the main thread after the state is
     * updated. Unlike DiffUtil there is no background diff step, so callers
     * needing post-layout work should still use their scroll coordinator's
     * pre-draw/frame hook.
     */
    override fun submitList(list: List<ChatMessage>, commit: (() -> Unit)?) {
        if (!isMainThread()) {
            mainHandler.post { submitList(list, commit) }
            return
        }
        val previousActiveId = activeAiIdState.value
        val previousActive = if (previousActiveId >= 0L) itemsById[previousActiveId] else null
        val newIds = list.map { it.id }
        val newActive = if (previousActiveId >= 0L) {
            list.firstOrNull { it.id == previousActiveId }
        } else {
            null
        }
        val activeRebound = previousActive is ChatMessage.AiMessage &&
            newActive is ChatMessage.AiMessage &&
            previousActive !== newActive &&
            (!diffCallback.areItemsTheSame(previousActive, newActive) ||
                !diffCallback.areContentsTheSame(previousActive, newActive))

        // A pending-reply override lives in the bound holder; a rebind clears
        // it in the legacy code. Use the exact ChatMessageDiffCallback rules so
        // a status/waiting/loading change clears it while in-place text updates
        // do not.
        if (activeRebound || newActive !is ChatMessage.AiMessage) {
            pendingWaitingState.value = null
            livePrefillActiveState.value = false
            livePrefillValueState.value = null
        }

        val oldIds = order.toList()
        if (oldIds.isNotEmpty() && newIds.isNotEmpty() && oldIds.none { it in newIds }) {
            // Wholesale replacement (conversation switch) without an explicit
            // token still resets per-item composition state.
            bumpConversationEpoch()
        }

        val newIdSet = newIds.toHashSet()
        for (item in list) {
            val old = itemsById[item.id]
            if (old !== item) {
                // SnapshotStateMap skips writes for equal values; drop the old
                // instance first so identity checks still observe the new row.
                if (old != null && old == item) {
                    itemsById.remove(item.id)
                }
                itemsById[item.id] = item
                bumpRevision(item.id)
            }
            if (item is ChatMessage.ImageResult) {
                if (item.isGenerating) {
                    if (item.progress >= 0f) {
                        val floor = imageProgressFloors[item.id] ?: 0f
                        imageProgressFloors[item.id] =
                            maxOf(floor, item.progress.coerceIn(0f, 1f))
                    }
                } else {
                    // Bound finished rows drop their live overlay in the old
                    // onBindViewHolder; doing it at submission is equivalent
                    // and avoids a stale preview frame outliving the row.
                    liveImageStates.remove(item.id)
                    imageProgressFloors.remove(item.id)
                }
            }
        }

        val removedIds = itemsById.keys.filter { it !in newIdSet }
        for (id in removedIds) {
            itemsById.remove(id)
            itemRevisions.remove(id)
            liveImageStates.remove(id)
            imageProgressFloors.remove(id)
        }

        val orderChanged =
            order.size != newIds.size || order.indices.any { order[it] != newIds[it] }
        if (orderChanged) {
            order.clear()
            order.addAll(newIds)
        }
        if (activeRebound &&
            activeAiBoundId == previousActiveId &&
            newActive.isGenerating
        ) {
            // Legacy onBindViewHolder() for the active generating row feeds
            // latestStreamText into bind() and calls onStreamingRender().
            val latest = latestStreamText
            if (latest != null) {
                renderedStreamTextState.value = latest
                streamBindVersionState.value = streamBindVersionState.value + 1L
            }
        }
        commit?.invoke()
    }

    /** Equivalent to the previous adapter notifyItemChanged; used for WelcomeCard refresh. */
    override fun notifyItemChanged(position: Int) {
        val id = order.getOrNull(position) ?: return
        bumpRevision(id)
    }

    override fun setActiveAiMessage(id: Long) {
        if (id == activeAiIdState.value) return
        clearActiveAiMessage()
        activeAiIdState.value = id
    }

    override fun clearActiveAiMessage() {
        if (streamRenderScheduled) mainHandler.removeCallbacks(flushStreamRunnable)
        latestStreamText = null
        latestPrefillActive = false
        latestPrefillStatus = null
        streamRenderScheduled = false
        lastStreamRenderAt = 0L
        activeAiIdState.value = -1L
        activeAiBoundId = -1L
        renderedStreamTextState.value = null
        pendingWaitingState.value = null
        livePrefillActiveState.value = false
        livePrefillValueState.value = null
    }

    internal val speakingMessageId: Long?
        get() = speakingMessageIdState.value

    internal fun setSpeakingMessage(id: Long?) {
        if (speakingMessageIdState.value == id) return
        speakingMessageIdState.value = id
    }

    fun setStreamingVisible(visible: Boolean) {
        if (!isMainThread()) {
            mainHandler.post { setStreamingVisible(visible) }
            return
        }
        streamingVisible = visible
        if (streamRenderScheduled) {
            mainHandler.removeCallbacks(flushStreamRunnable)
            streamRenderScheduled = false
        }
        if (visible && activeAiIdState.value != -1L) {
            if (latestPrefillActive) {
                livePrefillActiveState.value = true
                livePrefillValueState.value = latestPrefillStatus
            }
            flushStreamRenderNow()
        }
    }

    override fun updateStreamingText(id: Long, text: String) {
        if (id != activeAiIdState.value || text == latestStreamText) return
        latestStreamText = text
        if (!streamingVisible || activeAiBoundId != id || streamRenderScheduled) return
        val now = SystemClock.elapsedRealtime()
        val elapsed = now - lastStreamRenderAt
        if (lastStreamRenderAt == 0L || elapsed >= STREAM_RENDER_INTERVAL_MS) {
            flushStreamRenderNow()
        } else {
            streamRenderScheduled = true
            mainHandler.postDelayed(flushStreamRunnable, STREAM_RENDER_INTERVAL_MS - elapsed)
        }
    }

    private fun flushStreamRenderNow() {
        streamRenderScheduled = false
        if (!streamingVisible) return
        val text = latestStreamText ?: return
        if (activeAiIdState.value == -1L || activeAiBoundId != activeAiIdState.value) return
        lastStreamRenderAt = SystemClock.elapsedRealtime()
        // The first rendered token replaces the showPending() placeholder.
        pendingWaitingState.value = null
        renderedStreamTextState.value = text
        streamRenderVersionState.value = streamRenderVersionState.value + 1L
    }

    override fun showPendingReply(id: Long, waiting: Boolean) {
        if (id != activeAiIdState.value) return
        if (activeAiBoundId != id) {
            // Legacy fallback: holder not bound yet -> notifyItemChanged, which
            // rebinds with the normal item rather than the pending override.
            bumpRevision(id)
            return
        }
        pendingWaitingState.value = waiting
    }

    override fun updatePrefillStatus(id: Long, status: String?) {
        if (id != activeAiIdState.value) return
        latestPrefillActive = true
        latestPrefillStatus = status
        if (streamingVisible) {
            livePrefillActiveState.value = true
            livePrefillValueState.value = status
        }
    }

    internal fun onAiItemBound(id: Long) {
        if (activeAiIdState.value != id) return
        activeAiBoundId = id
        val latest = latestStreamText
        if (latest != null) {
            renderedStreamTextState.value = latest
            streamBindVersionState.value = streamBindVersionState.value + 1L
        }
    }

    internal fun onAiItemUnbound(id: Long) {
        if (activeAiBoundId != id) return
        activeAiBoundId = -1L
        renderedStreamTextState.value = null
        pendingWaitingState.value = null
    }

    val activeAiId: Long
        get() = activeAiIdState.value

    val renderedStreamText: String?
        get() = renderedStreamTextState.value

    val streamRenderVersion: Long
        get() = streamRenderVersionState.value

    val streamBindVersion: Long
        get() = streamBindVersionState.value

    val pendingWaiting: Boolean?
        get() = pendingWaitingState.value

    val livePrefillActive: Boolean
        get() = livePrefillActiveState.value

    val livePrefillValue: String?
        get() = livePrefillValueState.value

    internal fun latestStreamTextSnapshot(): String? = latestStreamText

    internal fun hasPendingLiveStreamText(id: Long): Boolean =
        id == activeAiIdState.value && latestStreamText != null

    override fun setActiveDownload(id: Long) {
        clearActiveDownload()
        activeDownloadIdState.value = id
    }

    override fun clearActiveDownload() {
        activeDownloadIdState.value = -1L
        latestDownloadProgressState.value = null
    }

    override fun updateDownloadProgress(id: Long, fraction: Float, status: String?) {
        if (id == activeDownloadIdState.value) {
            latestDownloadProgressState.value = fraction to status
        }
    }

    val activeDownloadId: Long
        get() = activeDownloadIdState.value

    val latestDownloadProgress: Pair<Float, String?>?
        get() = latestDownloadProgressState.value

    /**
     * Newest display state of a generating image row: the live map has the
     * merged progress/preview and the floor prevents a stale snapshot from
     * lowering the bar within one draw (matching ImageResultViewHolder's
     * maxProgress high-water mark).
     */
    internal fun displayImageItem(item: ChatMessage.ImageResult): ChatMessage.ImageResult {
        if (!item.isGenerating) return item
        val live = liveImageStates[item.id] ?: item
        val floor = imageProgressFloors[item.id] ?: 0f
        val progress = if (live.progress < 0f) {
            live.progress
        } else {
            maxOf(live.progress, floor).coerceIn(0f, 1f)
        }
        return if (progress == live.progress) live else live.copy(progress = progress)
    }

    override fun updateImageItem(item: ChatMessage.ImageResult, allMessages: List<ChatMessage>?) {
        // allMessages is retained for signature compatibility with the previous adapter;
        // live Compose state replaces the "plant into caller list + submitList"
        // fallback that throttled rebinds while a row was unbound.
        val known = liveImageStates[item.id] ?: itemsById[item.id] as? ChatMessage.ImageResult
        val merged = if (known != null && known.isGenerating && item.isGenerating) {
            item.copy(
                progress = when {
                    item.progress >= 0f -> maxOf(item.progress, known.progress).coerceIn(0f, 1f)
                    known.progress >= 0f -> known.progress
                    else -> item.progress
                },
                previewBitmap = item.previewBitmap ?: known.previewBitmap,
            )
        } else {
            item
        }
        if (merged.isGenerating) {
            liveImageStates[item.id] = merged
            if (merged.progress >= 0f) {
                val floor = imageProgressFloors[item.id] ?: 0f
                imageProgressFloors[item.id] = maxOf(floor, merged.progress.coerceIn(0f, 1f))
            }
        } else {
            liveImageStates.remove(item.id)
            imageProgressFloors.remove(item.id)
        }
    }

    /** Selection or installed weights can change without any message changing. */
    override fun refreshImageReseedActions() {
        for (id in order) {
            val item = itemsById[id]
            if (item is ChatMessage.ImageResult && !item.isGenerating) {
                bumpRevision(id)
            }
        }
    }

    internal fun onListDetached() {
        // Mirrors the previous adapter detach handling: active AI tracking
        // and the active image holder are dropped; download id/progress stay
        // for the next bind to pick up.
        clearActiveAiMessage()
    }
}

@Immutable
internal class HomeMarkdownRenderers(
    val markwon: Markwon,
    val streamingMarkwon: Markwon = markwon,
) {
    val tablePlugin: TablePlugin? = markwon.getPlugin(TablePlugin::class.java)
}

@OptIn(ExperimentalComposeUiApi::class)
@Composable
internal fun HomeChatList(
    state: HomeChatListState,
    markdownRenderers: HomeMarkdownRenderers,
    callbacks: HomeChatListCallbacks = HomeChatListCallbacks(),
    modifier: Modifier = Modifier,
    listState: LazyListState = rememberLazyListState(),
    contentPadding: PaddingValues = PaddingValues(),
    onContentLayoutChanged: () -> Unit = {},
) {
    val epoch = state.conversationEpoch
    val orderedIds = state.orderedIds
    DisposableEffect(state) {
        onDispose { state.onListDetached() }
    }
    LazyColumn(
        state = listState,
        modifier = modifier
            .homeResourceId("recycler_chat")
            .semantics { testTagsAsResourceId = true },
        contentPadding = contentPadding,
        verticalArrangement = Arrangement.Top,
    ) {
        items(
            items = orderedIds,
            key = { id -> "$epoch:$id" },
        ) { id ->
            val item = state.itemForId(id)
            if (item != null) {
                val revision = state.revisionOf(id)
                when (item) {
                    is ChatMessage.WelcomeCard -> WelcomeCardItem(item, revision, callbacks)
                    is ChatMessage.UserMessage -> UserMessageItem(item)
                    is ChatMessage.AiMessage -> AiMessageItem(
                        item = item,
                        revision = revision,
                        state = state,
                        callbacks = callbacks,
                        markdownRenderers = markdownRenderers,
                        onContentLayoutChanged = onContentLayoutChanged,
                    )
                    is ChatMessage.ModelDownloadPrompt -> DownloadPromptItem(item, state, callbacks)
                    is ChatMessage.ImageResult -> ImageResultItem(item, revision, state, callbacks)
                }
            }
        }
    }
}

// ---------------------------------------------------------------- palette

@Immutable
private data class ChatColors(
    val primary: Color,
    val onPrimary: Color,
    val primaryContainer: Color,
    val onPrimaryContainer: Color,
    val secondaryContainer: Color,
    val onSecondaryContainer: Color,
    val onSurface: Color,
    val surfaceVariant: Color,
    val onSurfaceVariant: Color,
    val outline: Color,
    val error: Color,
    val surfaceContainerHighest: Color,
    val videoBadgeScrim: Color,
    val monitorBadgeOkBg: Color,
    val welcomeChipsetStandard: Color,
    val welcomeChipsetSupported: Color,
    val textPrimary: Color,
    val textSecondary: Color,
    val textTertiary: Color,
    val hairline: Color,
    val userBubble: Color,
    val onUserBubble: Color,
    val composerBg: Color,
    val composerStroke: Color,
    val sendBg: Color,
    val sendIcon: Color,
    val link: Color,
)

@Composable
private fun chatColors(): ChatColors = ChatColors(
    primary = colorResource(R.color.primary),
    onPrimary = colorResource(R.color.on_primary),
    primaryContainer = colorResource(R.color.primary_container),
    onPrimaryContainer = colorResource(R.color.on_primary_container),
    secondaryContainer = colorResource(R.color.secondary_container),
    onSecondaryContainer = colorResource(R.color.on_secondary_container),
    onSurface = colorResource(R.color.on_surface),
    surfaceVariant = colorResource(R.color.surface_variant),
    onSurfaceVariant = colorResource(R.color.on_surface_variant),
    outline = colorResource(R.color.outline),
    error = colorResource(R.color.error),
    surfaceContainerHighest = colorResource(R.color.surface_container_highest),
    videoBadgeScrim = colorResource(R.color.video_badge_scrim),
    monitorBadgeOkBg = colorResource(R.color.monitor_badge_ok_bg),
    welcomeChipsetStandard = colorResource(R.color.welcome_chipset_standard),
    welcomeChipsetSupported = colorResource(R.color.welcome_chipset_supported),
    textPrimary = colorResource(R.color.chat_text_primary),
    textSecondary = colorResource(R.color.chat_text_secondary),
    textTertiary = colorResource(R.color.chat_text_tertiary),
    hairline = colorResource(R.color.chat_hairline),
    userBubble = colorResource(R.color.chat_user_bubble),
    onUserBubble = colorResource(R.color.chat_on_user_bubble),
    composerBg = colorResource(R.color.chat_composer_bg),
    composerStroke = colorResource(R.color.chat_composer_stroke),
    sendBg = colorResource(R.color.chat_send_bg),
    sendIcon = colorResource(R.color.chat_send_icon),
    link = colorResource(R.color.chat_link),
)

@Composable
private fun rememberChatSelectionColors(primary: Color): TextSelectionColors =
    remember(primary) {
        TextSelectionColors(
            handleColor = primary,
            backgroundColor = primary.copy(alpha = 0.40f),
        )
    }

// ---------------------------------------------------------------- welcome card

private data class WelcomeChipset(
    val chip: String,
    val status: String,
    val summary: String,
    val probing: Boolean,
    val standard: Boolean,
)

@Composable
private fun WelcomeCardItem(
    item: ChatMessage.WelcomeCard,
    revision: Long,
    callbacks: HomeChatListCallbacks,
) {
    val context = LocalContext.current
    val colors = chatColors()

    val activeBackend by LlamaEngine.activeBackendFlow.collectAsState(
        initial = LlamaEngine.activeBackendFlow.value,
    )
    val probed by LlamaEngine.backendProbedFlow.collectAsState(
        initial = LlamaEngine.backendProbedFlow.value,
    )
    val htpRejected by LlamaEngine.htpLoadRejectedFlow.collectAsState(
        initial = LlamaEngine.htpLoadRejectedFlow.value,
    )
    val htpProbeCrashed by LlamaEngine.htpProbeCrashedFallbackFlow.collectAsState(
        initial = LlamaEngine.htpProbeCrashedFallbackFlow.value,
    )

    val chipset = remember(
        context,
        revision,
        activeBackend,
        probed,
        htpRejected,
        htpProbeCrashed,
        item.isImageMode,
        item.isH3Video,
    ) {
        if (item.isImageMode || item.isH3Video) {
            null
        } else {
            val isMediaTek = LlamaEngine.isMediaTekDevice()
            val unverifiedNpu = probed && LlamaEngine.isUnverifiedNpuHardware()
            val chip = resolveChipsetLabel(
                soc = LlamaEngine.deviceSocModel,
                backendDescription = LlamaEngine.getActiveBackendDescription(),
                isMediaTek = isMediaTek,
                hasProbedHtpHardware = unverifiedNpu,
            )
            if (chip == null) {
                null
            } else {
                val probing = !probed && !isMediaTek
                val decision = InferenceBackendPolicy.resolveChipsetBanner(
                    probing = probing,
                    htpProbeCrashed = htpProbeCrashed,
                    htpRejected = htpRejected,
                    activeBackend = activeBackend,
                    preference = LlamaEngine.getInferenceBackendPreference(context),
                    unverifiedNpuHardware = unverifiedNpu,
                    willRetryHtpOnRestart = LlamaEngine.willRetryHtpProbeOnRestart(),
                )
                val status = context.getString(decision.statusRes)
                WelcomeChipset(
                    chip = chip,
                    status = status,
                    summary = context.getString(R.string.home_chipset_summary, chip, status),
                    probing = probing,
                    standard = decision.standardTone,
                )
            }
        }
    }

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 24.dp, vertical = 32.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        if (item.isImageMode || item.isH3Video) {
            Icon(
                painter = painterResource(
                    if (item.isH3Video) R.drawable.ic_play_arrow else R.drawable.ic_image,
                ),
                contentDescription = null,
                tint = colors.textPrimary,
                modifier = Modifier.size(44.dp),
            )
        }
        if (chipset != null) {
            val annotated = buildAnnotatedString {
                append(chipset.summary)
                val chipStart = chipset.summary.indexOf(chipset.chip)
                val statusStart = chipset.summary.lastIndexOf(chipset.status)
                if (chipStart >= 0) {
                    addStyle(
                        SpanStyle(color = colors.textPrimary, fontWeight = FontWeight.Medium),
                        chipStart,
                        chipStart + chipset.chip.length,
                    )
                }
                if (!chipset.probing && statusStart >= 0) {
                    val statusColor = if (chipset.standard) {
                        colors.welcomeChipsetStandard
                    } else {
                        colors.welcomeChipsetSupported
                    }
                    addStyle(
                        SpanStyle(color = statusColor, fontWeight = FontWeight.Medium),
                        statusStart,
                        statusStart + chipset.status.length,
                    )
                }
            }
            val pillShape = RoundedCornerShape(999.dp)
            Box(
                modifier = Modifier
                    .clip(pillShape)
                    .background(colors.composerBg, pillShape)
                    .border(1.dp, colors.composerStroke, pillShape)
                    .padding(horizontal = 12.dp, vertical = 5.dp),
            ) {
                Text(
                    text = annotated,
                    color = colors.textSecondary,
                    fontSize = 12.sp,
                    lineHeight = 16.sp,
                    textAlign = TextAlign.Center,
                )
            }
        }

        Spacer(Modifier.height(18.dp))

        when {
            item.isH3Video -> {
                WelcomeHeader(
                    title = stringResource(R.string.welcome_title_h3_video),
                    description = stringResource(R.string.welcome_desc_h3_video),
                    colors = colors,
                )
                val s1 = stringResource(R.string.suggestion_h3_video_1)
                val s2 = stringResource(R.string.suggestion_h3_video_2)
                WelcomeSuggestionRow(
                    firstText = s1,
                    secondText = s2,
                    firstIcon = R.drawable.ic_play_arrow,
                    secondIcon = R.drawable.ic_play_arrow,
                    colors = colors,
                    onFirst = { callbacks.onSuggestionClick?.invoke(s1) },
                    onSecond = { callbacks.onSuggestionClick?.invoke(s2) },
                )
            }
            item.isImageMode -> {
                WelcomeHeader(
                    title = stringResource(R.string.welcome_title_image),
                    description = stringResource(R.string.welcome_desc_image),
                    colors = colors,
                )
                val s1 = stringResource(R.string.suggestion_image_1)
                val s2 = stringResource(R.string.suggestion_image_2)
                WelcomeSuggestionRow(
                    firstText = s1,
                    secondText = s2,
                    firstIcon = R.drawable.ic_image,
                    secondIcon = R.drawable.ic_image,
                    colors = colors,
                    onFirst = { callbacks.onSuggestionClick?.invoke(s1) },
                    onSecond = { callbacks.onSuggestionClick?.invoke(s2) },
                )
            }
            item.isOmniDuplex -> {
                WelcomeHeader(
                    title = stringResource(R.string.welcome_title),
                    description = stringResource(R.string.welcome_desc),
                    colors = colors,
                )
                Row(
                    modifier = Modifier.fillMaxWidth().padding(top = 28.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    DuplexCtaButton(
                        text = stringResource(R.string.welcome_duplex_video_cta),
                        iconRes = R.drawable.ic_videocam,
                        colors = colors,
                        isPrimary = true,
                        modifier = Modifier.weight(1f).padding(end = 6.dp).homeResourceId("btn_welcome_video_call"),
                        onClick = { callbacks.onWelcomeVideoCallClick?.invoke() },
                    )
                    DuplexCtaButton(
                        text = stringResource(R.string.welcome_duplex_voice_cta),
                        iconRes = R.drawable.ic_mic,
                        colors = colors,
                        isPrimary = false,
                        modifier = Modifier.weight(1f).padding(start = 6.dp).homeResourceId("btn_welcome_voice_call"),
                        onClick = { callbacks.onWelcomeVoiceCallClick?.invoke() },
                    )
                }
            }
            item.isTextOnly -> {
                WelcomeHeader(
                    title = stringResource(R.string.welcome_title_text),
                    description = stringResource(R.string.welcome_desc_text),
                    colors = colors,
                )
                val prompt1 = stringResource(R.string.suggestion_1_prompt)
                val prompt2 = stringResource(R.string.suggestion_text_prompt)
                WelcomeSuggestionRow(
                    firstText = stringResource(R.string.suggestion_1),
                    secondText = stringResource(R.string.suggestion_1_text),
                    firstIcon = R.drawable.ic_lightbulb,
                    secondIcon = R.drawable.ic_lightbulb,
                    colors = colors,
                    onFirst = { callbacks.onSuggestionClick?.invoke(prompt1) },
                    onSecond = { callbacks.onSuggestionClick?.invoke(prompt2) },
                )
            }
            else -> {
                WelcomeHeader(
                    title = stringResource(R.string.welcome_title),
                    description = stringResource(R.string.welcome_desc),
                    colors = colors,
                )
                val prompt1 = stringResource(R.string.suggestion_1_prompt)
                WelcomeSuggestionRow(
                    firstText = stringResource(R.string.suggestion_1),
                    secondText = stringResource(R.string.suggestion_2),
                    firstIcon = R.drawable.ic_lightbulb,
                    secondIcon = R.drawable.ic_image,
                    colors = colors,
                    onFirst = { callbacks.onSuggestionClick?.invoke(prompt1) },
                    onSecond = { callbacks.onSuggestionImageClick?.invoke() },
                )
            }
        }
    }
}

@Composable
private fun WelcomeHeader(
    title: String,
    description: String,
    colors: ChatColors,
) {
    Text(
        text = title,
        color = colors.textPrimary,
        fontSize = 24.sp,
        lineHeight = 30.sp,
        fontWeight = FontWeight.Bold,
        textAlign = TextAlign.Center,
    )
    Text(
        text = description,
        modifier = Modifier
            .fillMaxWidth()
            .padding(top = 10.dp, start = 8.dp, end = 8.dp),
        color = colors.textSecondary,
        fontSize = 14.sp,
        lineHeight = 20.sp,
        textAlign = TextAlign.Center,
    )
}

@Composable
private fun WelcomeSuggestionRow(
    firstText: String,
    secondText: String,
    firstIcon: Int,
    secondIcon: Int,
    colors: ChatColors,
    onFirst: () -> Unit,
    onSecond: () -> Unit,
) {
    Row(
        modifier = Modifier.fillMaxWidth().padding(top = 28.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        SuggestionButton(
            text = firstText,
            iconRes = firstIcon,
            colors = colors,
            modifier = Modifier.weight(1f).padding(end = 6.dp).homeResourceId("btn_suggestion_1"),
            onClick = onFirst,
        )
        SuggestionButton(
            text = secondText,
            iconRes = secondIcon,
            colors = colors,
            modifier = Modifier.weight(1f).padding(start = 6.dp).homeResourceId("btn_suggestion_2"),
            onClick = onSecond,
        )
    }
}

@Composable
private fun SuggestionButton(
    text: String,
    iconRes: Int,
    colors: ChatColors,
    modifier: Modifier = Modifier,
    onClick: () -> Unit,
) {
    OutlinedButton(
        onClick = onClick,
        modifier = modifier.defaultMinSize(minHeight = 64.dp),
        shape = RoundedCornerShape(16.dp),
        border = BorderStroke(1.dp, colors.composerStroke),
        colors = ButtonDefaults.outlinedButtonColors(
            containerColor = colors.composerBg,
            contentColor = colors.textPrimary,
        ),
        contentPadding = PaddingValues(start = 14.dp, end = 12.dp, top = 10.dp, bottom = 10.dp),
    ) {
        Icon(
            painter = painterResource(iconRes),
            contentDescription = null,
            tint = colors.textSecondary,
            modifier = Modifier.size(18.dp),
        )
        Spacer(Modifier.width(10.dp))
        Text(
            text = text,
            modifier = Modifier.weight(1f),
            color = colors.textPrimary,
            fontSize = 13.sp,
            lineHeight = 18.sp,
            fontWeight = FontWeight.Medium,
            textAlign = TextAlign.Start,
        )
    }
}

@Composable
private fun DuplexCtaButton(
    text: String,
    iconRes: Int,
    colors: ChatColors,
    isPrimary: Boolean,
    modifier: Modifier = Modifier,
    onClick: () -> Unit,
) {
    val container = if (isPrimary) colors.sendBg else colors.composerBg
    val border = if (isPrimary) colors.sendBg else colors.composerStroke
    val content = if (isPrimary) colors.sendIcon else colors.textPrimary
    OutlinedButton(
        onClick = onClick,
        modifier = modifier.defaultMinSize(minHeight = 52.dp),
        shape = RoundedCornerShape(26.dp),
        border = BorderStroke(1.dp, border),
        colors = ButtonDefaults.outlinedButtonColors(
            containerColor = container,
            contentColor = content,
        ),
        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 10.dp),
    ) {
        Icon(
            painter = painterResource(iconRes),
            contentDescription = null,
            tint = content,
            modifier = Modifier.size(18.dp),
        )
        Spacer(Modifier.width(6.dp))
        Text(
            text = text,
            color = content,
            fontSize = 14.sp,
            lineHeight = 18.sp,
            fontWeight = FontWeight.Medium,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            textAlign = TextAlign.Center,
        )
    }
}

// ---------------------------------------------------------------- user message

@Composable
private fun UserMessageItem(item: ChatMessage.UserMessage) {
    val colors = chatColors()
    val imageDesc = stringResource(R.string.image_desc)
    val imageBitmap = item.imageBitmap?.takeIf { !it.isRecycled }
    val selectionColors = rememberChatSelectionColors(colors.primary)

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .padding(start = 16.dp, top = 10.dp, end = 16.dp, bottom = 6.dp),
        contentAlignment = Alignment.TopEnd,
    ) {
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .padding(start = 64.dp),
            contentAlignment = Alignment.TopEnd,
        ) {
            Column(
                modifier = Modifier
                    .clip(RoundedCornerShape(20.dp))
                    .background(colors.userBubble)
                    .padding(horizontal = 16.dp, vertical = 10.dp),
            ) {
                if (imageBitmap != null) {
                    val image = remember(imageBitmap) { imageBitmap.asImageBitmap() }
                    Box(modifier = Modifier.padding(bottom = 8.dp)) {
                        Box(modifier = Modifier.size(200.dp)) {
                            Image(
                                bitmap = image,
                                contentDescription = imageDesc,
                                contentScale = ContentScale.Crop,
                                modifier = Modifier.fillMaxSize(),
                            )
                            if (item.isVideo) {
                                Box(
                                    modifier = Modifier
                                        .align(Alignment.Center)
                                        .size(48.dp)
                                        .clip(CircleShape)
                                        .background(colors.videoBadgeScrim)
                                        .padding(10.dp),
                                    contentAlignment = Alignment.Center,
                                ) {
                                    Icon(
                                        painter = painterResource(R.drawable.ic_play_arrow),
                                        contentDescription = imageDesc,
                                        tint = Color.White,
                                        modifier = Modifier.fillMaxSize(),
                                    )
                                }
                            }
                        }
                    }
                }

                if (imageBitmap != null && item.isPrefilling) {
                    LinearProgressIndicator(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(bottom = 8.dp)
                            .height(4.dp),
                        color = colors.textSecondary,
                        trackColor = colors.hairline,
                    )
                }

                if (imageBitmap != null) {
                    Text(
                        text = item.imageInfo ?: "",
                        modifier = Modifier.padding(bottom = 4.dp),
                        color = colors.textSecondary,
                        fontSize = 11.sp,
                        lineHeight = 13.sp,
                    )
                }

                val documentName = item.documentName
                if (!documentName.isNullOrBlank()) {
                    val docShape = RoundedCornerShape(12.dp)
                    Row(
                        modifier = Modifier
                            .padding(bottom = 6.dp)
                            .clip(docShape)
                            .background(colors.composerBg, docShape)
                            .border(1.dp, colors.composerStroke, docShape)
                            .padding(horizontal = 10.dp, vertical = 6.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Icon(
                            painter = painterResource(R.drawable.ic_document),
                            contentDescription = null,
                            tint = colors.textSecondary,
                            modifier = Modifier.size(18.dp),
                        )
                        Spacer(Modifier.width(8.dp))
                        Column {
                            Text(
                                text = documentName,
                                modifier = Modifier.widthIn(max = 220.dp),
                                color = colors.textPrimary,
                                fontSize = 13.sp,
                                lineHeight = 15.sp,
                                fontWeight = FontWeight.Bold,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                            val documentMeta = item.documentMeta
                            if (!documentMeta.isNullOrBlank()) {
                                Text(
                                    text = documentMeta,
                                    modifier = Modifier.widthIn(max = 220.dp),
                                    color = colors.textSecondary,
                                    fontSize = 11.sp,
                                    lineHeight = 13.sp,
                                    maxLines = 2,
                                    overflow = TextOverflow.Ellipsis,
                                )
                            }
                        }
                    }
                }

                if (item.text.isNotBlank()) {
                    CompositionLocalProvider(LocalTextSelectionColors provides selectionColors) {
                        SelectionContainer {
                            Text(
                                text = item.text,
                                color = colors.onUserBubble,
                                fontSize = 15.5.sp,
                                lineHeight = 22.sp,
                            )
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- download card

@Composable
private fun DownloadPromptItem(
    item: ChatMessage.ModelDownloadPrompt,
    state: HomeChatListState,
    callbacks: HomeChatListCallbacks,
) {
    val colors = chatColors()
    val activeDownloadId = state.activeDownloadId
    val liveProgress = if (activeDownloadId == item.id && item.downloading && !item.paused) {
        state.latestDownloadProgress
    } else {
        null
    }
    val fraction = liveProgress?.first ?: item.fraction
    val status = if (liveProgress != null) liveProgress.second else item.status

    val cardShape = RoundedCornerShape(16.dp)
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 8.dp)
            .clip(cardShape)
            .background(colors.composerBg, cardShape)
            .border(1.dp, colors.composerStroke, cardShape)
            .padding(16.dp),
    ) {
        Text(
            text = stringResource(R.string.model_download_prompt, item.modelName),
            modifier = Modifier.fillMaxWidth(),
            color = colors.textPrimary,
            fontSize = 14.sp,
            lineHeight = 19.sp,
        )
        if (item.downloading && status != null) {
            Text(
                text = status,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 6.dp),
                color = colors.textSecondary,
                fontSize = 12.sp,
                lineHeight = 16.sp,
            )
        }
        if (item.downloading) {
            val percent = (fraction * 100f).toInt().coerceIn(0, 100)
            LinearProgressIndicator(
                progress = { percent / 100f },
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 10.dp)
                    .height(4.dp)
                    .homeResourceId("progress_download"),
                color = colors.textPrimary,
                trackColor = colors.hairline,
            )
        }
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(top = 12.dp),
            horizontalArrangement = Arrangement.End,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            if (item.downloading && !item.paused && item.canStop) {
                DownloadTextButton(
                    text = stringResource(R.string.model_pause),
                    modifier = Modifier.homeResourceId("btn_download_pause"),
                    colors = colors,
                    onClick = {
                        callbacks.onDownloadAction?.invoke(item, DownloadAction.PAUSE)
                    },
                )
            }
            if (!item.downloading || item.paused || item.canStop) {
                DownloadTextButton(
                    text = stringResource(
                        if (item.downloading) R.string.download_cancel_task
                        else R.string.model_download_cancel,
                    ),
                    colors = colors,
                    onClick = {
                        callbacks.onDownloadAction?.invoke(item, DownloadAction.CANCEL)
                    },
                    modifier = Modifier.homeResourceId("btn_download_cancel"),
                )
            }
            if (item.downloading && item.paused) {
                DownloadTextButton(
                    text = stringResource(R.string.model_resume),
                    modifier = Modifier.homeResourceId("btn_download_resume"),
                    colors = colors,
                    onClick = {
                        callbacks.onDownloadAction?.invoke(item, DownloadAction.START)
                    },
                )
            }
            if (!item.downloading) {
                val confirmLabel = stringResource(R.string.model_download_confirm)
                Button(
                    onClick = {
                        callbacks.onDownloadAction?.invoke(item, DownloadAction.START)
                    },
                    modifier = Modifier
                        .padding(start = 8.dp)
                        .homeResourceId("btn_download_confirm")
                        .semantics(mergeDescendants = true) {
                            this.text = AnnotatedString(confirmLabel)
                        },
                    shape = RoundedCornerShape(20.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = colors.sendBg,
                        contentColor = colors.sendIcon,
                    ),
                ) {
                    Text(confirmLabel, modifier = Modifier.clearAndSetSemantics {})
                }
            }
        }
    }
}

@Composable
private fun DownloadTextButton(
    text: String,
    colors: ChatColors,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    TextButton(
        onClick = onClick,
        modifier = modifier.semantics(mergeDescendants = true) {
            this.text = AnnotatedString(text)
        },
        shape = RoundedCornerShape(20.dp),
        colors = ButtonDefaults.textButtonColors(
            containerColor = Color.Transparent,
            contentColor = colors.textSecondary,
        ),
    ) {
        Text(text, modifier = Modifier.clearAndSetSemantics {})
    }
}

// ---------------------------------------------------------------- AI message

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun AiMessageItem(
    item: ChatMessage.AiMessage,
    revision: Long,
    state: HomeChatListState,
    callbacks: HomeChatListCallbacks,
    markdownRenderers: HomeMarkdownRenderers,
    onContentLayoutChanged: () -> Unit,
) {
    val context = LocalContext.current
    val colors = chatColors()

    val activeAiId = state.activeAiId
    val isActiveGenerating = item.isGenerating && item.id == activeAiId

    // Mirrors the previous adapter bound-holder tracking: activeAiHolder is set even
    // when the whole bubble is momentarily hidden (waitingForImage + blank).
    DisposableEffect(item.id, isActiveGenerating) {
        if (isActiveGenerating) state.onAiItemBound(item.id)
        onDispose {
            if (isActiveGenerating) state.onAiItemUnbound(item.id)
        }
    }

    // The previous adapter called onStreamingRender after flush() rendered new text,
    // after onBind with a pending live text, and after a thinking-header toggle
    // during generation. Run it after this composition's AndroidView update so
    // the follow-bottom hook sees the new content.
    val streamRenderVersion = if (isActiveGenerating) state.streamRenderVersion else 0L
    val streamBindVersion = if (isActiveGenerating) state.streamBindVersion else 0L
    LaunchedEffect(
        item.id,
        isActiveGenerating,
        streamRenderVersion,
        streamBindVersion,
    ) {
        if (isActiveGenerating && state.hasPendingLiveStreamText(item.id)) {
            state.onStreamingRender()
        }
    }

    val pending = if (isActiveGenerating) state.pendingWaiting else null
    val liveText = if (isActiveGenerating) {
        state.renderedStreamText ?: state.latestStreamTextSnapshot()
    } else {
        null
    }
    val effectiveText = liveText ?: item.text
    val parsed = remember(effectiveText, item.isGenerating) {
        AssistantReply.parse(effectiveText, item.isGenerating)
    }

    // Expand once when live thinking first appears; preserve user toggles
    // afterwards, keyed by message id like boundMessageId.
    var thinkingAutoExpanded by remember(item.id) { mutableStateOf(false) }
    var thinkingExpanded by remember(item.id) { mutableStateOf(false) }
    var toolActivityExpanded by remember(item.id) { mutableStateOf(false) }

    // Legacy bind receives item.copy(text = latestStreamText) for the active
    // generating row; remember that bind-snapshot emptiness so in-place token
    // updates do not flip hideWholeBubble / status-row visibility mid-stream.
    val bindTextIsEmpty = remember(item.id, revision, isActiveGenerating) {
        val boundText = if (isActiveGenerating) {
            state.latestStreamTextSnapshot() ?: item.text
        } else {
            item.text
        }
        boundText.isEmpty()
    }

    val hideWholeBubble = item.waitingForImage && bindTextIsEmpty
    if (hideWholeBubble && pending == null) return

    if (pending != null) {
        // Mirrors AiMessageViewHolder.showPending(): the assistant row becomes
        // visible with the spinner row and an empty text line, no metrics /
        // actions / tables. The status line and stop action stay reachable.
        val pendingTextHeight = with(LocalDensity.current) { 21.sp.toDp() }
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(start = 20.dp, top = 10.dp, end = 20.dp, bottom = 10.dp),
        ) {
            PrefillStatusRow(
                text = stringResource(
                    if (pending) R.string.tool_generating_image_short
                    else R.string.thinking_in_progress,
                ),
                liveUpdate = false,
                colors = colors,
            )
            val pendingStatus = item.status
            if (!pendingStatus.isNullOrBlank()) {
                Text(
                    text = pendingStatus,
                    modifier = Modifier
                        .padding(top = 4.dp, bottom = 6.dp)
                        .semantics { liveRegion = LiveRegionMode.Polite },
                    color = colors.textSecondary,
                    fontSize = 13.sp,
                    lineHeight = 16.sp,
                )
            }
            Spacer(Modifier.height(pendingTextHeight))
            if (item.isGenerating && !item.isLoadingPlaceholder) {
                StopGeneratingAction(
                    callbacks = callbacks,
                    colors = colors,
                    modifier = Modifier.padding(top = 8.dp),
                )
            }
        }
        return
    }

    val showStatusInPrefillSpinner = item.isGenerating &&
        bindTextIsEmpty &&
        !item.isLoadingPlaceholder &&
        !item.waitingForImage &&
        !item.status.isNullOrBlank()
    val statusLineVisible = !item.status.isNullOrBlank() && !showStatusInPrefillSpinner

    val hasThinking = parsed.thinking != null
    val normalizedThinking = remember(parsed.thinking) {
        parsed.thinking?.let(MarkdownEscape::normalizeResponseText)
    }
    val normalizedAnswer = remember(parsed.answer) {
        parsed.answer.takeIf { it.isNotBlank() }?.let(MarkdownEscape::normalizeResponseText)
    }
    val answerPlan = remember(normalizedAnswer, item.isGenerating) {
        normalizedAnswer?.let { StreamingTableMarkdown.plan(it, item.isGenerating) }
    }
    val prefillVisible = item.isGenerating &&
        !hasThinking &&
        parsed.answer.isBlank() &&
        !statusLineVisible

    val statusLineText = item.status
    val basePrefillText = if (showStatusInPrefillSpinner) {
        statusLineText.orEmpty()
    } else {
        stringResource(
            when {
                item.waitingForImage -> R.string.tool_generating_image_short
                item.isLoadingPlaceholder -> R.string.model_loading_in_progress
                else -> R.string.thinking_in_progress
            },
        )
    }
    val livePrefill = isActiveGenerating && prefillVisible && state.livePrefillActive
    val prefillText = if (livePrefill) {
        state.livePrefillValue?.takeIf { it.isNotBlank() }
            ?: stringResource(R.string.thinking_in_progress)
    } else {
        basePrefillText
    }

    val liveThinking = hasThinking && parsed.isThinking
    val thinkingExpandedVisual = thinkingExpanded || (liveThinking && !thinkingAutoExpanded)
    SideEffect {
        if (liveThinking && !thinkingAutoExpanded) {
            thinkingAutoExpanded = true
            thinkingExpanded = true
        }
    }

    val thinkingWithTables = !item.isGenerating
    val thinkingRenderer = if (thinkingWithTables) markdownRenderers.markwon
        else markdownRenderers.streamingMarkwon

    val metricsLabels = remember(context, LocalConfiguration.current) { buildAiMetricsLabels(context) }
    val renderedMetrics = remember(item.isGenerating, item.metrics, item.diagnostics, metricsLabels) {
        formatAiMetricsLayout(item.isGenerating, item.metrics, item.diagnostics, metricsLabels)
    }
    val metricsText = renderedMetrics.metricsText
    val compactionBadgeText = renderedMetrics.compactionBadgeText

    val answerText = normalizedAnswer
    val actionsVisible = !item.isGenerating && !answerText.isNullOrBlank()
    val recap = item.callRecap?.takeUnless { item.isGenerating }
    val codeBlocks = remember(answerText, actionsVisible) {
        if (actionsVisible) {
            MarkdownCodeBlockExtractor.extract(answerText)
        } else {
            emptyList()
        }
    }
    val canExport = actionsVisible && callbacks.onReplyFile != null
    val exportMarkdown = remember(
        canExport, answerText, item.text, item.replyComplete, item.isGenerating,
        item.isLoadingPlaceholder, item.waitingForImage, item.status,
    ) {
        if (canExport) ReplyMarkdown.extract(item, answerText) else null
    }

    // Assistant replies render directly on the canvas (no bubble); the top bar already shows the model.
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(start = 20.dp, top = 10.dp, end = 20.dp, bottom = 10.dp),
    ) {
        if (prefillVisible) {
            PrefillStatusRow(
                text = prefillText,
                liveUpdate = livePrefill,
                colors = colors,
            )
        }

        if (hasThinking && normalizedThinking != null) {
            Row(
                modifier = Modifier
                    .clickable(
                        interactionSource = remember { MutableInteractionSource() },
                        indication = null,
                        onClick = {
                            if (liveThinking) thinkingAutoExpanded = true
                            thinkingExpanded = !thinkingExpandedVisual
                            if (item.isGenerating) state.onStreamingRender()
                        },
                    )
                    .padding(vertical = 4.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = if (thinkingExpandedVisual) "▾" else "▸",
                    color = colors.textTertiary,
                    fontSize = 13.sp,
                    lineHeight = 13.sp,
                )
                Text(
                    text = stringResource(
                        if (parsed.isThinking) R.string.thinking_in_progress
                        else R.string.thinking_process,
                    ),
                    modifier = Modifier.padding(start = 4.dp),
                    color = colors.textTertiary,
                    fontSize = 13.sp,
                    lineHeight = 15.sp,
                    fontWeight = FontWeight.Bold,
                )
            }
            if (thinkingExpandedVisual) {
                MarkdownTextView(
                    markdown = normalizedThinking,
                    viewId = R.id.tv_thinking_text,
                    renderer = thinkingRenderer,
                    useTables = thinkingWithTables,
                    tablePlugin = markdownRenderers.tablePlugin,
                    onContentLayoutChanged = onContentLayoutChanged,
                    isGenerating = item.isGenerating,
                    color = colors.textSecondary,
                    linkColor = colors.link,
                    fontSizeSp = 14f,
                    lineSpacingExtraDp = 3.5f,
                    lineSpacingMultiplier = 1f,
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(start = 4.dp, top = 4.dp, bottom = 8.dp),
                )
            }
            if (!parsed.answer.isBlank()) {
                Box(
                    modifier = Modifier
                        .padding(bottom = 10.dp)
                        .fillMaxWidth()
                        .height(1.dp)
                        .background(colors.hairline),
                )
            }
        }

        val toolSummary = item.toolSummary
        if (!toolSummary.isNullOrBlank()) {
            val detailsText = item.toolDetails.orEmpty()
            val hasDetails = detailsText.isNotBlank()
            val toolExpandedVisual = hasDetails && toolActivityExpanded
            val toolShape = RoundedCornerShape(8.dp)
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(bottom = 6.dp),
            ) {
                Row(
                    modifier = Modifier
                        .clip(toolShape)
                        .background(colors.composerBg, toolShape)
                        .border(1.dp, colors.composerStroke, toolShape)
                        .clickable(
                            interactionSource = remember { MutableInteractionSource() },
                            indication = null,
                            onClick = {
                                if (hasDetails) {
                                    toolActivityExpanded = !toolActivityExpanded
                                }
                            },
                        )
                        .padding(horizontal = 8.dp, vertical = 4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = if (toolExpandedVisual) "▾" else "▸",
                        color = colors.textSecondary,
                        fontSize = 11.5.sp,
                        lineHeight = 12.sp,
                    )
                    Text(
                        text = toolSummary,
                        modifier = Modifier.padding(start = 4.dp),
                        color = colors.textSecondary,
                        fontSize = 11.5.sp,
                        lineHeight = 14.sp,
                        fontWeight = FontWeight.Medium,
                    )
                }
                if (toolExpandedVisual) {
                    val selectionColors = rememberChatSelectionColors(colors.primary)
                    CompositionLocalProvider(
                        LocalTextSelectionColors provides selectionColors,
                    ) {
                        SelectionContainer {
                            Text(
                                text = detailsText,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(start = 4.dp, top = 4.dp),
                                color = colors.textSecondary,
                                fontSize = 11.5.sp,
                                lineHeight = 16.sp,
                                fontFamily = FontFamily.Monospace,
                            )
                        }
                    }
                }
            }
        }

        if (statusLineVisible) {
            Text(
                text = statusLineText.orEmpty(),
                modifier = Modifier
                    .padding(bottom = 6.dp)
                    .semantics { liveRegion = LiveRegionMode.Polite },
                color = colors.textSecondary,
                fontSize = 13.sp,
                lineHeight = 16.sp,
            )
        }

        if (answerPlan != null) {
            MarkdownTextView(
                markdown = answerPlan.committedText,
                viewId = R.id.tv_ai_text,
                renderer = if (answerPlan.useTablePlugin) markdownRenderers.markwon
                    else markdownRenderers.streamingMarkwon,
                useTables = answerPlan.useTablePlugin,
                tablePlugin = markdownRenderers.tablePlugin,
                onContentLayoutChanged = onContentLayoutChanged,
                isGenerating = item.isGenerating,
                color = colors.textPrimary,
                linkColor = colors.link,
                fontSizeSp = 15.5f,
                lineSpacingExtraDp = 4.5f,
                lineSpacingMultiplier = 1f,
                modifier = Modifier.fillMaxWidth(),
            )
        }

        val pendingTail = answerPlan?.pendingTailText
        if (pendingTail != null) {
            Text(
                text = pendingTail,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 2.dp),
                color = colors.textPrimary,
                fontSize = 15.5.sp,
                lineHeight = 22.sp,
            )
        }

        if (metricsText != null) {
            Text(
                text = metricsText,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 8.dp),
                color = colors.textTertiary,
                fontSize = 11.sp,
                lineHeight = 15.sp,
            )
        }
        if (compactionBadgeText != null) {
            Text(
                text = compactionBadgeText,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 3.dp),
                color = colors.textTertiary,
                fontSize = 11.sp,
                lineHeight = 15.sp,
            )
        }

        if (actionsVisible) {
            FlowRow(
                modifier = Modifier.padding(top = 2.dp),
                itemVerticalAlignment = Alignment.CenterVertically,
            ) {
                ChatTextAction(
                    text = stringResource(
                        if (recap != null) R.string.omni_meeting_minutes_copy_markdown
                        else R.string.copy_response,
                    ),
                    modifier = Modifier.homeResourceId("btn_copy_response"),
                    iconRes = R.drawable.ic_copy,
                    iconSize = 15.dp,
                    iconSpacing = 5.dp,
                    fontSize = 12.sp,
                    lineHeight = 14.sp,
                    minHeight = 40.dp,
                    contentPadding = PaddingValues(
                        start = 0.dp,
                        top = 4.dp,
                        end = 12.dp,
                        bottom = 4.dp,
                    ),
                    colors = colors,
                    onClick = {
                        if (recap != null) {
                            callbacks.onCallRecapAction(recap, false)
                        } else {
                            callbacks.onCopyResponse?.invoke(answerText)
                        }
                    },
                )
                if (recap != null) {
                    ChatTextAction(
                        text = stringResource(R.string.omni_meeting_minutes_organize),
                        fontSize = 12.sp,
                        lineHeight = 15.sp,
                        minHeight = 40.dp,
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                        colors = colors,
                        onClick = { callbacks.onCallRecapAction(recap, true) },
                    )
                }
                if (codeBlocks.isNotEmpty()) {
                    val copyCodeText = if (codeBlocks.size == 1) {
                        stringResource(R.string.copy_code)
                    } else {
                        stringResource(R.string.copy_code_count, codeBlocks.size)
                    }
                    ChatTextAction(
                        text = copyCodeText,
                        modifier = Modifier.homeResourceId("btn_copy_code"),
                        iconRes = R.drawable.ic_copy,
                        iconSize = 15.dp,
                        iconSpacing = 5.dp,
                        fontSize = 12.sp,
                        lineHeight = 14.sp,
                        minHeight = 40.dp,
                        contentPadding = PaddingValues(
                            start = 8.dp,
                            top = 4.dp,
                            end = 10.dp,
                            bottom = 4.dp,
                        ),
                        colors = colors,
                        onClick = {
                            if (codeBlocks.size == 1) {
                                copyCodeBlock(context, codeBlocks[0])
                            } else {
                                showCodeBlockPicker(context, codeBlocks)
                            }
                        },
                    )
                }
                val onReplyFile = callbacks.onReplyFile
                if (exportMarkdown != null && onReplyFile != null) {
                    ReplyFileButton(
                        item = item,
                        exportMarkdown = exportMarkdown,
                        onReplyFile = onReplyFile,
                        state = state,
                    )
                }
                val onSpeakClick = callbacks.onSpeakClick
                if (!item.isLoadingPlaceholder && !item.waitingForImage && onSpeakClick != null) {
                    SpeakResponseButton(
                        item = item,
                        speaking = state.speakingMessageId == item.id,
                        colors = colors,
                        state = state,
                        onSpeakClick = onSpeakClick,
                    )
                }
            }
        }

        if (item.isGenerating && !item.isLoadingPlaceholder) {
            StopGeneratingAction(
                callbacks = callbacks,
                colors = colors,
                modifier = Modifier.padding(top = 8.dp),
            )
        }
    }
}

@Composable
private fun SpeakResponseButton(
    item: ChatMessage.AiMessage,
    speaking: Boolean,
    colors: ChatColors,
    state: HomeChatListState,
    onSpeakClick: (ChatMessage.AiMessage) -> Unit,
    modifier: Modifier = Modifier,
) {
    val description = stringResource(
        if (speaking) R.string.read_aloud_stop else R.string.read_aloud_action,
    )
    val interactionSource = remember { MutableInteractionSource() }
    Box(
        modifier = modifier
            .size(48.dp)
            .homeResourceId("btn_speak_response")
            .clip(CircleShape)
            .clickable(
                interactionSource = interactionSource,
                indication = ripple(bounded = false, color = colors.textSecondary.copy(alpha = 0.16f)),
                role = Role.Button,
                onClick = {
                    if (state.isCurrentInstance(item)) {
                        onSpeakClick(item)
                    }
                },
            )
            .semantics(mergeDescendants = true) {
                contentDescription = description
            }
            .padding(12.dp),
        contentAlignment = Alignment.Center,
    ) {
        Icon(
            painter = painterResource(
                if (speaking) R.drawable.ic_stop_circle else R.drawable.ic_volume_up,
            ),
            contentDescription = null,
            tint = if (speaking) colors.textPrimary else colors.textSecondary,
            modifier = Modifier.size(18.dp),
        )
    }
}

@Composable
private fun StopGeneratingAction(
    callbacks: HomeChatListCallbacks,
    colors: ChatColors,
    modifier: Modifier = Modifier,
) {
    val label = stringResource(R.string.stop_generating)
    OutlinedButton(
        onClick = { callbacks.onStopClick?.invoke() },
        modifier = modifier
            .defaultMinSize(minHeight = 36.dp)
            .homeResourceId("btn_stop_generating")
            .semantics(mergeDescendants = true) {
                this.text = AnnotatedString(label)
            },
        shape = RoundedCornerShape(18.dp),
        border = BorderStroke(1.dp, colors.composerStroke),
        colors = ButtonDefaults.outlinedButtonColors(
            containerColor = Color.Transparent,
            contentColor = colors.textPrimary,
        ),
        contentPadding = PaddingValues(start = 12.dp, end = 14.dp, top = 6.dp, bottom = 6.dp),
    ) {
        Icon(
            painter = painterResource(R.drawable.ic_pause),
            contentDescription = null,
            tint = colors.textPrimary,
            modifier = Modifier.size(16.dp),
        )
        Spacer(Modifier.width(6.dp))
        Text(
            text = label,
            color = colors.textPrimary,
            fontSize = 13.sp,
            lineHeight = 16.sp,
            fontWeight = FontWeight.Medium,
            modifier = Modifier.clearAndSetSemantics {},
        )
    }
}

@Composable
private fun PrefillStatusRow(
    text: String,
    liveUpdate: Boolean,
    colors: ChatColors,
) {
    val prefillAlpha = remember { Animatable(1f) }
    var lastLiveText by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(text, liveUpdate) {
        if (liveUpdate) {
            if (lastLiveText != null && lastLiveText != text) {
                prefillAlpha.snapTo(0.45f)
                prefillAlpha.animateTo(1f, animationSpec = tween(180))
            } else {
                prefillAlpha.snapTo(1f)
            }
            lastLiveText = text
        } else {
            prefillAlpha.snapTo(1f)
            // Keep the current base text so the first live progress string that
            // actually differs gets the legacy 0.45 -> 1 fade.
            lastLiveText = text
        }
    }
    Row(verticalAlignment = Alignment.CenterVertically) {
        Box(
            modifier = Modifier.size(20.dp),
            contentAlignment = Alignment.Center,
        ) {
            CircularProgressIndicator(
                modifier = Modifier.size(16.dp),
                color = colors.textSecondary,
                trackColor = Color.Transparent,
                strokeWidth = 2.dp,
            )
        }
        Text(
            text = text,
            modifier = Modifier
                .padding(start = 8.dp)
                .alpha(prefillAlpha.value)
                .semantics { liveRegion = LiveRegionMode.Polite },
            color = colors.textSecondary,
            fontSize = 13.sp,
            lineHeight = 15.sp,
        )
    }
}

@Composable
private fun ChatTextAction(
    text: String,
    onClick: () -> Unit,
    colors: ChatColors,
    modifier: Modifier = Modifier,
    iconRes: Int? = null,
    iconSize: Dp = 15.dp,
    iconSpacing: Dp = 4.dp,
    fontSize: TextUnit = 12.sp,
    lineHeight: TextUnit = 14.sp,
    minHeight: Dp = 36.dp,
    contentPadding: PaddingValues = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
    fontWeight: FontWeight = FontWeight.Medium,
) {
    val interactionSource = remember { MutableInteractionSource() }
    Row(
        modifier = modifier
            .defaultMinSize(minHeight = minHeight)
            .clip(RoundedCornerShape(20.dp))
            .clickable(
                interactionSource = interactionSource,
                indication = ripple(color = colors.textSecondary.copy(alpha = 0.14f)),
                role = Role.Button,
                onClick = onClick,
            )
            .semantics(mergeDescendants = true) {
                this.text = AnnotatedString(text)
            }
            .padding(contentPadding),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.Center,
    ) {
        if (iconRes != null) {
            Icon(
                painter = painterResource(iconRes),
                contentDescription = null,
                tint = colors.textSecondary,
                modifier = Modifier.size(iconSize),
            )
            Spacer(Modifier.width(iconSpacing))
        }
        Text(
            text = text,
            color = colors.textSecondary,
            fontSize = fontSize,
            lineHeight = lineHeight,
            fontWeight = fontWeight,
            textAlign = TextAlign.Center,
            modifier = Modifier.clearAndSetSemantics {},
        )
    }
}

// ---------------------------------------------------------------- image result

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun ImageResultItem(
    item: ChatMessage.ImageResult,
    revision: Long,
    state: HomeChatListState,
    callbacks: HomeChatListCallbacks,
) {
    val context = LocalContext.current
    val colors = chatColors()
    val imageDesc = stringResource(R.string.image_result_desc)

    val displayed = state.displayImageItem(item)

    val decodePath = if (!displayed.isGenerating && displayed.error == null) {
        displayed.pngPath
    } else {
        null
    }
    var decodedBitmap by remember(displayed.id, decodePath) {
        mutableStateOf(decodePath?.let { ImageResultImageLoader.cached(it) })
    }
    LaunchedEffect(displayed.id, decodePath) {
        val path = decodePath ?: return@LaunchedEffect
        if (decodedBitmap != null) return@LaunchedEffect
        val decoded = withContext(Dispatchers.IO) { ImageResultImageLoader.load(path) }
        decodedBitmap = decoded
    }

    val decodedImage = decodedBitmap?.takeIf { !it.isRecycled }
    val availablePath = decodePath?.takeIf { decodedImage != null }
    val redrawAction = remember(displayed, revision, state.conversationEpoch, availablePath) {
        if (availablePath != null) callbacks.imageReseedAction?.invoke(displayed) else null
    }

    val params = buildList {
        displayed.paramsText?.let { add(it) }
        displayed.elapsedMs?.let {
            add(context.getString(R.string.image_result_elapsed, formatDuration(it)))
        }
    }
    val paramsText = params.joinToString(" · ")
    val showParams = params.isNotEmpty() && !displayed.isGenerating && displayed.error == null
    val modelLabel = displayed.imageModelName ?: imageDesc

    val imageCardShape = RoundedCornerShape(16.dp)
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .padding(start = 20.dp, top = 10.dp, end = 20.dp, bottom = 10.dp),
    ) {
        Text(
            text = modelLabel,
            modifier = Modifier.padding(bottom = 6.dp),
            color = colors.textTertiary,
            fontSize = 12.sp,
            lineHeight = 14.sp,
            fontWeight = FontWeight.Medium,
        )
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .clip(imageCardShape)
                .background(colors.composerBg, imageCardShape)
                .border(1.dp, colors.composerStroke, imageCardShape)
                .padding(8.dp),
        ) {
                if (displayed.isGenerating) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(12.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                    ) {
                        val fraction = displayed.progress
                        if (fraction < 0f) {
                            LinearProgressIndicator(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(4.dp),
                                color = colors.primary,
                                trackColor = colors.composerStroke,
                            )
                        } else {
                            val percent = (fraction * 100f).toInt().coerceIn(0, 100)
                            LinearProgressIndicator(
                                progress = { percent / 100f },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(4.dp),
                                color = colors.primary,
                                trackColor = colors.composerStroke,
                            )
                        }
                        Text(
                            text = displayed.stage
                                ?: stringResource(R.string.image_stage_loading),
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(top = 8.dp)
                                .semantics { liveRegion = LiveRegionMode.Polite },
                            color = colors.onSurfaceVariant,
                            fontSize = 13.sp,
                            lineHeight = 15.sp,
                            textAlign = TextAlign.Center,
                        )
                    }
                }

                val shownBitmap = if (displayed.isGenerating) {
                    displayed.previewBitmap?.takeIf { !it.isRecycled }
                } else if (displayed.error == null) {
                    decodedImage
                } else {
                    null
                }
                if (shownBitmap != null) {
                    val imageBitmap = remember(shownBitmap) { shownBitmap.asImageBitmap() }
                    BoxWithConstraints(modifier = Modifier.fillMaxWidth()) {
                        val ratio = if (shownBitmap.width > 0 && shownBitmap.height > 0) {
                            shownBitmap.width.toFloat() / shownBitmap.height.toFloat()
                        } else {
                            1f
                        }
                        val imageHeight = (maxWidth.value / ratio)
                            .coerceAtMost(420f)
                            .coerceAtLeast(1f)
                            .dp
                        val imageModifier = if (availablePath != null) {
                            Modifier
                                .fillMaxWidth()
                                .height(imageHeight)
                                .combinedClickable(
                                    interactionSource = remember { MutableInteractionSource() },
                                    indication = null,
                                    onClick = { callbacks.onImageClick?.invoke(availablePath) },
                                    onLongClick = { callbacks.onImageLongClick?.invoke(availablePath) },
                                )
                        } else {
                            Modifier
                                .fillMaxWidth()
                                .height(imageHeight)
                        }
                        Image(
                            bitmap = imageBitmap,
                            contentDescription = imageDesc,
                            contentScale = ContentScale.Fit,
                            modifier = imageModifier,
                        )
                    }
                }

                if (availablePath != null) {
                    Text(
                        text = stringResource(R.string.image_result_hint),
                        modifier = Modifier
                            .align(Alignment.End)
                            .padding(top = 4.dp)
                            .clickable(
                                interactionSource = remember { MutableInteractionSource() },
                                indication = null,
                                onClick = { callbacks.onImageClick?.invoke(availablePath) },
                            )
                            .padding(horizontal = 6.dp, vertical = 4.dp),
                        color = colors.textSecondary,
                        fontSize = 11.sp,
                        lineHeight = 13.sp,
                    )
                    if (redrawAction != null) {
                        val interactionSource = remember { MutableInteractionSource() }
                        Text(
                            text = stringResource(R.string.image_reseed_action),
                            modifier = Modifier
                                .align(Alignment.End)
                                .clip(RoundedCornerShape(4.dp))
                                .clickable(
                                    interactionSource = interactionSource,
                                    indication = ripple(
                                        color = colors.textSecondary.copy(alpha = 0.14f),
                                    ),
                                    onClick = {
                                        if (state.isCurrentInstance(displayed)) {
                                            redrawAction.invoke()
                                        }
                                    },
                                )
                                .padding(horizontal = 6.dp, vertical = 8.dp),
                            color = colors.textPrimary,
                            fontSize = 12.sp,
                            lineHeight = 14.sp,
                        )
                    }
                }

                val error = displayed.error
                if (!displayed.isGenerating && error != null) {
                    Text(
                        text = context.getString(R.string.image_error, error) + "\n" +
                            context.getString(R.string.image_copy_error),
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable(
                                interactionSource = remember { MutableInteractionSource() },
                                indication = null,
                                onClick = { callbacks.onImageErrorClick?.invoke(error) },
                            )
                            .padding(8.dp),
                        color = colors.error,
                        fontSize = 13.sp,
                        lineHeight = 15.sp,
                    )
                }
        }
        if (showParams) {
            Text(
                text = paramsText,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 6.dp),
                color = colors.textTertiary,
                fontSize = 11.sp,
                lineHeight = 13.sp,
            )
        }
    }
}

// ---------------------------------------------------------------- markdown

private val EMPTY_SPANNED: Spanned = SpannableString("")

private class MarkdownSlot(private val tablePlugin: TablePlugin?) {
    private var attachedView: TextView? = null
    private var lastMarkdown: String? = null
    private var lastUseTables: Boolean = false
    private var lastRenderer: Markwon? = null

    fun render(
        textView: TextView,
        markdown: String,
        renderer: Markwon,
        useTables: Boolean,
        isGenerating: Boolean,
    ) {
        if (attachedView !== textView) {
            unscheduleOldView()
            attachedView = textView
            lastMarkdown = null
            lastUseTables = false
            lastRenderer = null
        }
        syncTextSelectability(textView, isGenerating)
        if (lastUseTables && !useTables) {
            tablePlugin?.beforeSetText(textView, EMPTY_SPANNED)
        }
        if (markdown == lastMarkdown && useTables == lastUseTables && renderer === lastRenderer) {
            return
        }
        MarkdownTablePrewarmer.setMarkdownWithPrewarmedTables(
            markwon = renderer,
            textView = textView,
            markdown = markdown,
        )
        lastMarkdown = markdown
        lastUseTables = useTables
        lastRenderer = renderer
    }

    fun release() {
        unscheduleOldView()
        attachedView = null
        lastMarkdown = null
        lastUseTables = false
        lastRenderer = null
    }

    private fun unscheduleOldView() {
        val view = attachedView ?: return
        if (lastUseTables) {
            tablePlugin?.beforeSetText(view, EMPTY_SPANNED)
        }
    }
}

private fun syncTextSelectability(view: TextView, isGenerating: Boolean) {
    // Keep selectable/focusable mode disabled while streaming so touching the
    // growing bubble to scroll never gives the TextView focus or triggers
    // Editor.bringPointIntoView() scroll-hijacking on every update. Restore
    // selectability whenever generation ends, even when the final Markdown
    // equals the last committed streaming snapshot.
    if (isGenerating) {
        if (view.isFocused) {
            view.clearFocus()
        }
        if (view.isTextSelectable) {
            view.setTextIsSelectable(false)
        }
    } else if (!view.isTextSelectable) {
        view.setTextIsSelectable(true)
    }
}

@Composable
private fun MarkdownTextView(
    markdown: String,
    viewId: Int,
    renderer: Markwon,
    useTables: Boolean,
    tablePlugin: TablePlugin?,
    isGenerating: Boolean,
    color: Color,
    linkColor: Color,
    fontSizeSp: Float,
    lineSpacingExtraDp: Float = 0f,
    lineSpacingMultiplier: Float = 1f,
    viewAlpha: Float = 1f,
    modifier: Modifier = Modifier,
    onContentLayoutChanged: () -> Unit,
) {
    val notifyLayoutChanged = rememberUpdatedState(onContentLayoutChanged)
    val tablesActive = rememberUpdatedState(useTables)
    val slot = remember(tablePlugin) { MarkdownSlot(tablePlugin) }
    DisposableEffect(slot) {
        onDispose { slot.release() }
    }
    AndroidView(
        modifier = modifier,
        factory = { context ->
            TextView(context).apply {
                id = viewId
                layoutParams = ViewGroup.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                )
                addOnLayoutChangeListener { _, _, top, _, bottom, _, oldTop, _, oldBottom ->
                    if (tablesActive.value && bottom - top != oldBottom - oldTop) {
                        notifyLayoutChanged.value()
                    }
                }
                breakStrategy = Layout.BREAK_STRATEGY_SIMPLE
                setTextSize(TypedValue.COMPLEX_UNIT_SP, fontSizeSp)
                val extraPx = TypedValue.applyDimension(
                    TypedValue.COMPLEX_UNIT_DIP,
                    lineSpacingExtraDp,
                    context.resources.displayMetrics,
                )
                setLineSpacing(extraPx, lineSpacingMultiplier)
                setTextColor(color.toArgb())
                setLinkTextColor(linkColor.toArgb())
                alpha = viewAlpha
                setTextIsSelectable(true)
                text = ""
            }
        },
        update = { view ->
            val colorArgb = color.toArgb()
            val linkArgb = linkColor.toArgb()
            view.setTextSize(TypedValue.COMPLEX_UNIT_SP, fontSizeSp)
            val extraPx = TypedValue.applyDimension(
                TypedValue.COMPLEX_UNIT_DIP,
                lineSpacingExtraDp,
                view.resources.displayMetrics,
            )
            view.setLineSpacing(extraPx, lineSpacingMultiplier)
            if (view.currentTextColor != colorArgb) {
                view.setTextColor(colorArgb)
            }
            if (view.linkTextColors?.defaultColor != linkArgb) {
                view.setLinkTextColor(linkArgb)
            }
            if (view.alpha != viewAlpha) {
                view.alpha = viewAlpha
            }
            slot.render(
                textView = view,
                markdown = markdown,
                renderer = renderer,
                useTables = useTables,
                isGenerating = isGenerating,
            )
        },
    )
}

// ---------------------------------------------------------------- reply file button

/**
 * Kept as an AppCompatImageButton inside the Compose row because
 * ReplyFileCoordinator.show() needs a real attached View anchor for its
 * PopupMenu and checks anchor.tag === row. This preserves the legacy 48dp
 * borderless button and popup anchor position.
 */
@Composable
private fun ReplyFileButton(
    item: ChatMessage.AiMessage,
    exportMarkdown: String,
    onReplyFile: (View, ChatMessage.AiMessage, String) -> Unit,
    state: HomeChatListState,
    modifier: Modifier = Modifier,
) {
    val colors = chatColors()
    val replyFileDescription = stringResource(R.string.reply_file_actions)
    AndroidView(
        modifier = modifier.size(48.dp),
        factory = { context ->
            AppCompatImageButton(context).apply {
                id = R.id.btn_reply_file
                layoutParams = ViewGroup.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.MATCH_PARENT,
                )
                scaleType = ImageView.ScaleType.FIT_CENTER
                val pad = (16f * context.resources.displayMetrics.density).toInt()
                setPadding(pad, pad, pad, pad)
                this.contentDescription = replyFileDescription
                val tv = TypedValue()
                if (context.theme.resolveAttribute(
                        android.R.attr.selectableItemBackgroundBorderless,
                        tv,
                        true,
                    )
                ) {
                    setBackgroundResource(tv.resourceId)
                }
            }
        },
        update = { view ->
            view.tag = item
            view.setImageResource(R.drawable.ic_share)
            view.imageTintList = ColorStateList.valueOf(colors.textSecondary.toArgb())
            view.contentDescription = replyFileDescription
            view.setOnClickListener { anchor ->
                if (anchor.tag === item && state.isCurrentInstance(item)) {
                    onReplyFile(anchor, item, exportMarkdown)
                }
            }
        },
        onRelease = { view ->
            view.setOnClickListener(null)
            view.tag = null
        },
    )
}

// ---------------------------------------------------------------- helpers

private fun buildAiMetricsLabels(context: Context): AiMetricsLabels {
    val sep = context.getString(R.string.metric_separator)
    return AiMetricsLabels(
        separator = sep,
        formatImageTime = { dur -> context.getString(R.string.metric_image_time, dur) },
        formatPrefillRate = { tps -> context.getString(R.string.metric_prefill, tps) },
        formatDecodeRate = { tps -> context.getString(R.string.metric_decode, tps) },
        formatTotal = { dur -> context.getString(R.string.metric_total, dur) },
        formatLegacyPrefillTokens = { tok ->
            context.getString(R.string.metric_prefill_tokens, tok)
        },
        formatLegacyDecodeTokens = { tok ->
            context.getString(R.string.metric_decode_tokens, tok)
        },
        formatCompactionSaved = { saved ->
            context.getString(R.string.metric_context_folded_saved, saved)
        },
        formatDuration = ::formatDuration,
        summaryLabels = MessageDiagnosticsSnapshot.SummaryLabels(
            separator = sep,
            formatRamDelta = { size -> context.getString(R.string.diag_footer_ram_delta, size) },
            formatRssFallback = { size ->
                context.getString(R.string.diag_footer_rss_fallback, size)
            },
            formatContext = { used, cap, pct ->
                context.getString(R.string.diag_footer_context, used, cap, pct)
            },
            formatNCtx = { eff -> context.getString(R.string.diag_footer_n_ctx, eff) },
            formatNCtxClamped = { eff, req ->
                context.getString(R.string.diag_footer_n_ctx_clamped, eff, req)
            },
        ),
    )
}

private fun formatDuration(milliseconds: Long): String =
    String.format(java.util.Locale.getDefault(), "%.1fs", milliseconds / 1000.0)

/**
 * Copy-code affordance was self-contained in the previous adapter (clipboard + Toast +
 * multi-block picker). It is UI-local and has no coordinator callback, so it
 * is ported here verbatim instead of inventing a new Activity responsibility.
 */
private fun copyCodeBlock(context: Context, block: MarkdownCodeBlockExtractor.CodeBlock) {
    val clipboard = context.getSystemService(ClipboardManager::class.java)
    clipboard?.setPrimaryClip(ClipData.newPlainText("Code", block.code))
    val toastText = if (block.language.isNotBlank()) {
        context.getString(R.string.code_copied_with_lang, block.language)
    } else {
        context.getString(R.string.code_copied)
    }
    Toast.makeText(context, toastText, Toast.LENGTH_SHORT).show()
}

private fun showCodeBlockPicker(
    context: Context,
    blocks: List<MarkdownCodeBlockExtractor.CodeBlock>,
) {
    val activity = findActivity(context)
    if (activity != null && (activity.isFinishing || activity.isDestroyed)) return
    val genericLabel = context.getString(R.string.copy_code_generic_label)
    val labels = blocks.map { block ->
        val title = MarkdownCodeBlockExtractor.formatBlockLabel(block, genericLabel)
        val preview = MarkdownCodeBlockExtractor.firstLinePreview(block.code)
        if (preview.isNotEmpty()) "$title · $preview" else title
    }.toTypedArray()
    AlertDialog.Builder(context)
        .setTitle(R.string.copy_code_picker_title)
        .setItems(labels) { _, which ->
            blocks.getOrNull(which)?.let { copyCodeBlock(context, it) }
        }
        .setNegativeButton(android.R.string.cancel, null)
        .show()
}

private fun findActivity(context: Context): Activity? {
    var current: Context? = context
    while (current is ContextWrapper) {
        if (current is Activity) return current
        current = current.baseContext
    }
    return current as? Activity
}

internal object ImageResultImageLoader {
    private val cache = LruCache<String, Bitmap>(6)
    private var cacheGeneration = 0L

    @Synchronized
    fun clear() {
        cacheGeneration++
        cache.evictAll()
    }

    fun cached(path: String): Bitmap? = cache.get(path)?.takeIf { !it.isRecycled }

    fun load(path: String): Bitmap? {
        val generationAtStart = synchronized(this) {
            cached(path)?.let { return it }
            cacheGeneration
        }
        val decoded = runCatching { ImageOutput.decodeForDisplay(path) }.getOrNull() ?: return null
        synchronized(this) {
            if (generationAtStart == cacheGeneration) cache.put(path, decoded)
        }
        return decoded
    }
}
