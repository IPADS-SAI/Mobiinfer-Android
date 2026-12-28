package com.mobiinfer.demo

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.ContextWrapper
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.drawable.BitmapDrawable
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.text.SpannableString
import android.text.Spanned
import android.text.style.ForegroundColorSpan
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.core.content.ContextCompat
import androidx.recyclerview.widget.DiffUtil
import androidx.recyclerview.widget.ListAdapter
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.button.MaterialButton
import com.google.android.material.color.MaterialColors
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.mobiinfer.demo.diagnostics.MessageDiagnosticsSnapshot
import io.noties.markwon.Markwon
import io.noties.markwon.ext.tables.TablePlugin
import java.util.concurrent.Executors

class ChatAdapter(
    private val markwon: Markwon,
    private val streamingMarkwon: Markwon = markwon,
    private val onStreamingRender: () -> Unit = {},
) : ListAdapter<ChatMessage, RecyclerView.ViewHolder>(DiffCallback()) {

    private val tablePlugin: TablePlugin? = markwon.getPlugin(TablePlugin::class.java)
    private val emptySpanned: Spanned = SpannableString("")

    private fun unscheduleTableRows(tv: TextView) {
        // TableRowsScheduler is package-private; TablePlugin.beforeSetText() is
        // Markwon's public entry point to TableRowsScheduler.unschedule(tv).
        tablePlugin?.beforeSetText(tv, emptySpanned)
    }

    companion object {
        private const val TYPE_WELCOME = 0
        private const val TYPE_USER = 1
        private const val TYPE_AI = 2
        private const val TYPE_DOWNLOAD = 3
        private const val TYPE_IMAGE_RESULT = 4
        // Minimum gap between forced rebinds of an unbound image row. Matches
        // the Activity's preview throttle: frames do not arrive faster anyway.
        private const val REBIND_INTERVAL_MS = 500L
        // Coalesce bursts of tokens into a single text layout.
        private const val STREAM_RENDER_INTERVAL_MS = 66L

        internal fun resolveChipsetLabel(
            soc: String,
            backendDescription: String = "",
            isMediaTek: Boolean = false,
        ): String? {
            val trimmed = soc.trim()
            val arch = HexagonArch.resolve(backendDescription, trimmed)
            return when {
                arch != null -> HexagonArch.displayName(trimmed).ifBlank { "Hexagon ${arch.skelTag}" }
                isMediaTek -> trimmed.ifBlank { "MediaTek" }
                else -> null
            }
        }

        /**
         * Prunes stale expanded-footer IDs whenever the submitted message list changes
         * (New Chat, conversation switch, or message removal), preventing recycled
         * relative IDs (e.g. `id = 2L`) from rendering pre-expanded on fresh turns.
         */
        internal fun pruneExpandedDiagnosticsIds(
            expandedIds: MutableSet<Long>,
            previousList: List<ChatMessage>,
            currentList: List<ChatMessage>,
        ) {
            if (expandedIds.isEmpty()) return
            val prevDiagById = HashMap<Long, MessageDiagnosticsSnapshot?>(previousList.size)
            for (item in previousList) {
                if (item is ChatMessage.AiMessage) {
                    prevDiagById[item.id] = item.diagnostics
                }
            }
            val liveIds = HashSet<Long>(currentList.size)
            for (item in currentList) {
                if (item is ChatMessage.AiMessage && item.diagnostics != null) {
                    val prevDiag = prevDiagById[item.id]
                    if (prevDiag == null || prevDiag == item.diagnostics) {
                        liveIds.add(item.id)
                    }
                }
            }
            expandedIds.retainAll(liveIds)
        }

        internal data class AiMetricsLabels(
            val separator: String = " · ",
            val formatImageTime: (durationText: String) -> String = { "Image processing $it" },
            val formatPrefillRate: (tps: Double) -> String = {
                String.format(java.util.Locale.US, "Prefill %.1f tok/s", it)
            },
            val formatDecodeRate: (tps: Double) -> String = {
                String.format(java.util.Locale.US, "Decode %.1f tok/s", it)
            },
            val formatTotal: (durationText: String) -> String = { "Total $it" },
            val formatLegacyPrefillTokens: (tokens: Int) -> String = { "Prefill: $it tokens" },
            val formatLegacyDecodeTokens: (tokens: Int) -> String = { "Decode: $it tokens" },
            val formatLegacyContext: (usedCompact: String, capCompact: String, pct: Int) -> String =
                { used, cap, pct -> "Context $used / $cap ($pct%)" },
            val formatCompactionSaved: (savedTokens: Int) -> String =
                { "✦ Context auto-compacted (~$it tokens saved)" },
            val formatDuration: (milliseconds: Long) -> String = {
                String.format(java.util.Locale.US, "%.1fs", it / 1000.0)
            },
        )

        internal data class RenderedAiMetrics(
            val metricsText: String?,
            val showDiagnosticsFooter: Boolean,
            val compactionBadgeText: String?,
        )

        /**
         * Formats the completed assistant turn's metrics layout:
         * - Line 1 (`metricsText` first line): speed & total duration only.
         * - Line 2: always-on expandable diagnostics summary chip (`showDiagnosticsFooter = true`)
         *   whenever [diagnostics] is present, replacing the legacy verbose token/context line
         *   so `Context` is never duplicated.
         * - Legacy persisted fallback (`diagnostics == null`): renders a concise single-line
         *   `Context X / Y (Z%)` fallback (or legacy token counts when context limit is absent)
         *   in `metricsText` without showing a blank diagnostics chip.
         * - Compaction badge: returned separately so it always renders cleanly right below Line 2.
         */
        internal fun formatAiMetricsLayout(
            isGenerating: Boolean,
            metrics: InferenceMetrics?,
            diagnostics: MessageDiagnosticsSnapshot?,
            labels: AiMetricsLabels = AiMetricsLabels(),
        ): RenderedAiMetrics {
            if (isGenerating) {
                return RenderedAiMetrics(
                    metricsText = null,
                    showDiagnosticsFooter = false,
                    compactionBadgeText = null,
                )
            }
            val showDiagnostics = diagnostics != null
            val compactionBadge = metrics?.contextFoldSavedTokens
                ?.takeIf { it > 0 }
                ?.let(labels.formatCompactionSaved)
            val metricsText = if (metrics != null) {
                val line1Parts = mutableListOf<String>()
                metrics.imageProcessingMs?.let {
                    line1Parts += labels.formatImageTime(labels.formatDuration(it))
                }
                metrics.prefillTokensPerSecond?.let {
                    line1Parts += labels.formatPrefillRate(it)
                }
                metrics.decodeTokensPerSecond?.let {
                    line1Parts += labels.formatDecodeRate(it)
                }
                line1Parts += labels.formatTotal(labels.formatDuration(metrics.totalMs))

                val lines = mutableListOf(line1Parts.joinToString(labels.separator))
                if (!showDiagnostics) {
                    val ctxUsed = metrics.contextUsedTokens?.takeIf { it > 0 }
                    val ctxLimit = metrics.contextLimitTokens?.takeIf { it > 0 }
                    if (ctxUsed != null && ctxLimit != null) {
                        val pct = MessageDiagnosticsSnapshot.computeContextUsagePercent(ctxUsed, ctxLimit)
                        lines += labels.formatLegacyContext(
                            MessageDiagnosticsSnapshot.formatCompactTokens(ctxUsed),
                            MessageDiagnosticsSnapshot.formatCompactTokens(ctxLimit),
                            pct,
                        )
                    } else {
                        val legacyTokenParts = mutableListOf<String>()
                        metrics.prefillTokens?.takeIf { it > 0 }?.let {
                            legacyTokenParts += labels.formatLegacyPrefillTokens(it)
                        }
                        metrics.decodeTokens?.takeIf { it > 0 }?.let {
                            legacyTokenParts += labels.formatLegacyDecodeTokens(it)
                        }
                        if (legacyTokenParts.isNotEmpty()) {
                            lines += legacyTokenParts.joinToString(labels.separator)
                        }
                    }
                }
                lines.joinToString("\n")
            } else {
                null
            }
            return RenderedAiMetrics(
                metricsText = metricsText,
                showDiagnosticsFooter = showDiagnostics,
                compactionBadgeText = compactionBadge,
            )
        }
        // Decoded results are cached by path: ListAdapter rebinds every time the
        // list is submitted, and re-decoding a 1-2 MB PNG on the main thread on
        // each pass would stutter while the next image streams in.
        private val bitmapCache = androidx.collection.LruCache<String, Bitmap>(6)
        private val imageDecodeExecutor = Executors.newFixedThreadPool(2) { r ->
            Thread(r, "chat-image-decode").apply { isDaemon = true }
        }

        /**
         * The name of the selected checkpoint for a bound row, or null.
         *
         * A View's context is not usable before it is attached
         * (applicationContext is still null), and binding does run that early
         * for the first submitList(); resolving the model there threw.
         */
        private fun modelNameOrNull(view: View): String? {
            val context = (view.context as? Context)?.applicationContext ?: return null
            return LlamaEngine.getSelectedModel(context).displayName
        }
    }

    private var onSuggestionClick: ((String) -> Unit)? = null
    private var onSuggestionImageClick: (() -> Unit)? = null
    private var onStopClick: (() -> Unit)? = null
    internal enum class DownloadAction { START, CANCEL, PAUSE }
    private var onDownloadAction: ((ChatMessage.ModelDownloadPrompt, DownloadAction) -> Unit)? = null
    private var onImageClick: ((String) -> Unit)? = null
    private var onImageLongClick: ((String) -> Unit)? = null
    private var onCopyResponse: ((String) -> Unit)? = null
    private var onImageErrorClick: ((String) -> Unit)? = null
    private var onImageReseed: ((Long) -> Unit)? = null
    private val expandedDiagnosticsIds = HashSet<Long>()

    private var activeAiHolder: AiMessageViewHolder? = null
    private var activeAiId: Long = -1L
    private val streamRenderHandler = Handler(Looper.getMainLooper())
    private var lastStreamRenderAt = 0L
    private var latestStreamText: String? = null
    private var latestPrefillStatus: String? = null
    private var streamRenderScheduled = false
    private val flushStreamRender = Runnable {
        streamRenderScheduled = false
        val text = latestStreamText
        val holder = activeAiHolder
        if (text != null && holder != null) {
            lastStreamRenderAt = SystemClock.elapsedRealtime()
            holder.updateText(text)
            onStreamingRender()
        }
    }
    private var activeDownloadHolder: DownloadPromptViewHolder? = null
    private var activeDownloadId: Long = -1L
    private var latestDownloadProgress: Pair<Float, String?>? = null
    // Row currently showing an in-flight image; progress and preview frames
    // are pushed straight into it instead of re-submitting the list.
    private var activeImageHolder: ImageResultViewHolder? = null
    private var activeImageId: Long = -1L
    // Last time a rebind was forced for a row that was not bound, per id.
    // Without this the "row not bound yet" fallback would submit a new list on
    // every preview frame and reintroduce the flicker it exists to avoid.
    private val lastRebindAt = HashMap<Long, Long>()

    fun setOnSuggestionClick(listener: (String) -> Unit) {
        onSuggestionClick = listener
    }

    fun setOnSuggestionImageClick(listener: () -> Unit) {
        onSuggestionImageClick = listener
    }

    fun setOnStopClick(listener: () -> Unit) {
        onStopClick = listener
    }

    internal fun setOnDownloadAction(listener: (ChatMessage.ModelDownloadPrompt, DownloadAction) -> Unit) {
        onDownloadAction = listener
    }

    /** Full-screen preview of a generated picture. */
    fun setOnImageClick(listener: (String) -> Unit) {
        onImageClick = listener
    }

    /** Save a generated picture to the gallery. */
    fun setOnImageLongClick(listener: (String) -> Unit) {
        onImageLongClick = listener
    }

    fun setOnCopyResponse(listener: (String) -> Unit) {
        onCopyResponse = listener
    }

    /** Copy a generation error somewhere the user can paste it. */
    fun setOnImageErrorClick(listener: (String) -> Unit) {
        onImageErrorClick = listener
    }

    /** Draw the same prompt again under a fresh seed, as a new row. */
    fun setOnImageReseed(listener: (Long) -> Unit) {
        onImageReseed = listener
    }

    fun setActiveAiMessage(id: Long) {
        if (id == activeAiId) return
        clearActiveAiMessage()
        activeAiId = id
    }

    fun clearActiveAiMessage() {
        streamRenderHandler.removeCallbacks(flushStreamRender)
        latestStreamText = null
        latestPrefillStatus = null
        streamRenderScheduled = false
        lastStreamRenderAt = 0L
        activeAiId = -1L
        activeAiHolder = null
    }

    fun setActiveDownload(id: Long) {
        clearActiveDownload()
        activeDownloadId = id
    }

    fun clearActiveDownload() {
        activeDownloadId = -1L
        activeDownloadHolder = null
        latestDownloadProgress = null
    }

    /**
     * Direct, in-place progress update for the download card.  Going through
     * submitList() on every progress tick rebinds the item and restarts the
     * progress animation, which makes the card flicker.
     */
    fun updateDownloadProgress(id: Long, fraction: Float, status: String?) {
        if (id == activeDownloadId) {
            latestDownloadProgress = fraction to status
            activeDownloadHolder?.updateProgress(fraction, status)
        }
    }

    /**
     * In-place progress update for the image bubble. Re-submitting the list
     * would rebind every row and restart the bar animation on each step.
     */
    /**
     * Latest state of every image row that is still drawing, by message id.
     *
     * The submitted list is only replaced when messages appear or disappear;
     * progress and preview frames change several times per second, and pushing
     * each of them through submitList() rebinds the row (restarting the
     * Material progress animation and re-setting the thumbnail), which is what
     * made the bar flicker continuously. onBindViewHolder() reads this map
     * instead, so a rebind - scrolling, a neighbouring message arriving - shows
     * the newest state rather than the progress 0 the list was submitted with.
     */
    private val liveImageItems = HashMap<Long, ChatMessage.ImageResult>()

    /** Records the newest state of a drawing row; repaints only its label. */
    fun updateImageItem(item: ChatMessage.ImageResult, allMessages: List<ChatMessage>? = null) {
        // Two paths write this row - the progress label and the preview frames -
        // and each carries whatever copy of the message its caller had. Keeping
        // the larger progress (and the newer frame) stops the older write from
        // undoing the newer one when a rebind reads the map back.
        val known = liveImageItems[item.id]
        val merged = if (known != null && known.isGenerating && item.isGenerating) {
            item.copy(
                progress = maxOf(item.progress, known.progress).coerceIn(0f, 1f),
                previewBitmap = item.previewBitmap ?: known.previewBitmap
            )
        } else {
            item
        }
        liveImageItems[item.id] = merged
        val holder = activeImageHolder
        // A finished row is not "live" even when its holder is still the active
        // one: failImageResult()/finishImageResult() do not notify the adapter,
        // so a failed draw left activeImageId pointing at the dead row and every
        // later write took the bound branch - repainting a row that no longer
        // needs it and never scheduling the rebind that shows the error. (An
        // earlier attempt compared `merged.id` here instead of `item.id`, which
        // was a no-op: merged is item or item.copy, so the ids are always equal.)
        val isBound = merged.isGenerating && merged.id == activeImageId && holder != null
        if (!isBound) {
            // The row is not the one currently bound: either another image is
            // drawing, or this row is not on screen yet. The frames must not be
            // dropped here - that is what made the preview appear only
            // sometimes, depending on whether the row happened to be bound when
            // the first frames arrived.
            //
            // notifyItemChanged() alone is not enough: it resolves the position
            // through currentList, and the image row is inserted ahead of the
            // assistant bubble, so while that insert is still pending the index
            // is -1 and the rebind is skipped.
            //
            // Re-submitting currentList().toMutableList() is NOT enough either -
            // that was a real defect. The list is a new object but its
            // ImageResult is still the stale copy the adapter holds, so the diff
            // sees nothing changed, onBindViewHolder is never called, and the
            // new progress sat in liveImageItems with nobody to read it. The
            // merged item has to be planted into the list being submitted.
            // Throttled, because a rebind re-creates the row and a submit per
            // frame is exactly the flicker this avoids.
            if (item.isGenerating) {
                val now = SystemClock.elapsedRealtime()
                val last = lastRebindAt[item.id] ?: 0L
                if (now - last >= REBIND_INTERVAL_MS) {
                    // Plant the merged image into the CALLER's list, not into
                    // currentList: currentList carries copies of every other row
                    // taken at the time of the last submit, so re-submitting it
                    // makes later diffs compare a stale row against an equally
                    // stale row and skip the rebind - which is how the assistant
                    // bubble kept its spinner after the draw.
                    val list = (allMessages ?: currentList).toMutableList()
                    val at = list.indexOfFirst { it.id == item.id }
                    if (at >= 0) {
                        lastRebindAt[item.id] = now
                        list[at] = merged
                        submitList(list)
                    }
                }
            } else {
                liveImageItems.remove(item.id)
            }
            return
        }
        holder.updateProgress(merged.id, merged.progress, merged.stage)
        merged.previewBitmap?.let { holder.showPreview(it) }
    }

    /** Drops the live state of a row that finished or was removed. */
    fun forgetImageItem(id: Long) {
        liveImageItems.remove(id)
    }
    /**
     * Swaps in a live preview frame. Returns false when the row is no longer
     * bound, so the caller can recycle the bitmap.
     */
    fun showImagePreview(id: Long, bitmap: Bitmap): Boolean {
        val holder = activeImageHolder
        if (id != activeImageId || holder == null) return false
        return holder.showPreview(bitmap)
    }

    fun updateStreamingText(id: Long, text: String) {
        if (id != activeAiId || text == latestStreamText) return
        latestStreamText = text
        if (activeAiHolder == null || streamRenderScheduled) return
        val now = SystemClock.elapsedRealtime()
        val elapsed = now - lastStreamRenderAt
        if (lastStreamRenderAt == 0L || elapsed >= STREAM_RENDER_INTERVAL_MS) {
            flushStreamRender.run()
        } else {
            streamRenderScheduled = true
            streamRenderHandler.postDelayed(flushStreamRender, STREAM_RENDER_INTERVAL_MS - elapsed)
        }
    }

    /**
     * Shows the "reply is coming" spinner on the bubble that [updateStreamingText] will feed.
     */
    fun showPendingReply(id: Long, waiting: Boolean) {
        if (id != activeAiId) return
        val holder = activeAiHolder
        if (holder == null) {
            val position = indexOf(id)
            if (position >= 0) notifyItemChanged(position)
            return
        }
        holder.showPending(waiting)
    }

    private fun indexOf(id: Long): Int {
        val items = currentList
        for (i in items.indices) {
            if (items[i].id == id) return i
        }
        return -1
    }

    fun updatePrefillStatus(id: Long, status: String?) {
        if (id != activeAiId) return
        latestPrefillStatus = status
        activeAiHolder?.updatePrefillStatus(status)
    }

    override fun getItemViewType(position: Int): Int {
        return when (getItem(position)) {
            is ChatMessage.WelcomeCard -> TYPE_WELCOME
            is ChatMessage.UserMessage -> TYPE_USER
            is ChatMessage.AiMessage -> TYPE_AI
            is ChatMessage.ModelDownloadPrompt -> TYPE_DOWNLOAD
            is ChatMessage.ImageResult -> TYPE_IMAGE_RESULT
        }
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): RecyclerView.ViewHolder {
        return when (viewType) {
            TYPE_WELCOME -> {
                val view = LayoutInflater.from(parent.context)
                    .inflate(R.layout.item_welcome_card, parent, false)
                WelcomeViewHolder(view)
            }
            TYPE_USER -> {
                val view = LayoutInflater.from(parent.context)
                    .inflate(R.layout.item_user_message, parent, false)
                UserMessageViewHolder(view)
            }
            TYPE_AI -> {
                val view = LayoutInflater.from(parent.context)
                    .inflate(R.layout.item_ai_message, parent, false)
                AiMessageViewHolder(view)
            }
            TYPE_DOWNLOAD -> {
                val view = LayoutInflater.from(parent.context)
                    .inflate(R.layout.item_download_prompt, parent, false)
                DownloadPromptViewHolder(view)
            }
            TYPE_IMAGE_RESULT -> {
                val view = LayoutInflater.from(parent.context)
                    .inflate(R.layout.item_image_result, parent, false)
                ImageResultViewHolder(view)
            }
            else -> throw IllegalArgumentException("Unknown view type: $viewType")
        }
    }

    override fun onBindViewHolder(holder: RecyclerView.ViewHolder, position: Int) {
        when (val item = getItem(position)) {
            is ChatMessage.WelcomeCard -> (holder as WelcomeViewHolder).bind(item)
            is ChatMessage.UserMessage -> (holder as UserMessageViewHolder).bind(item)
            is ChatMessage.AiMessage -> {
                val aiHolder = holder as AiMessageViewHolder
                if (item.id == activeAiId && item.isGenerating) {
                    activeAiHolder = aiHolder
                    val text = latestStreamText
                    aiHolder.bind(if (text == null) item else item.copy(text = text))
                    if (text != null) onStreamingRender()
                    else latestPrefillStatus?.let(aiHolder::updatePrefillStatus)
                } else {
                    if (aiHolder == activeAiHolder) activeAiHolder = null
                    aiHolder.bind(item)
                }
            }
            is ChatMessage.ModelDownloadPrompt -> {
                val promptHolder = holder as DownloadPromptViewHolder
                promptHolder.bind(item)
                if (item.id == activeDownloadId && item.downloading && !item.paused) {
                    activeDownloadHolder = promptHolder
                    latestDownloadProgress?.let { (fraction, status) ->
                        promptHolder.updateProgress(fraction, status)
                    }
                } else if (activeDownloadHolder === promptHolder) {
                    activeDownloadHolder = null
                }
            }
            is ChatMessage.ImageResult -> {
                val imageHolder = holder as ImageResultViewHolder
                // A rebind must show the newest progress/preview of a drawing
                // row, not the snapshot the list was submitted with.
                val live = if (item.isGenerating) liveImageItems[item.id] else null
                imageHolder.bind(live ?: item)
                // Identity check, not id: a finishing row can be bound into the
                // very holder that was tracking it, and leaving that holder as
                // the active target made the next draw's progress land on a row
                // that was no longer generating.
                if (imageHolder == activeImageHolder && !item.isGenerating) {
                    activeImageHolder = null
                    activeImageId = -1L
                }
                if (item.isGenerating) {
                    activeImageHolder = imageHolder
                    activeImageId = item.id
                } else {
                    liveImageItems.remove(item.id)
                    lastRebindAt.remove(item.id)
                }
            }
        }
    }

    override fun onViewRecycled(holder: RecyclerView.ViewHolder) {
        if (holder is AiMessageViewHolder) {
            holder.onRecycled()
            if (holder == activeAiHolder) {
                activeAiHolder = null
            }
        }
        if (holder is DownloadPromptViewHolder && holder == activeDownloadHolder) {
            activeDownloadHolder = null
        }
        if (holder is ImageResultViewHolder) {
            holder.clearPendingDecode()
            if (holder == activeImageHolder) {
                activeImageHolder = null
                activeImageId = -1L
            }
        }
    }

    override fun onCurrentListChanged(
        previousList: MutableList<ChatMessage>,
        currentList: MutableList<ChatMessage>,
    ) {
        super.onCurrentListChanged(previousList, currentList)
        pruneExpandedDiagnosticsIds(expandedDiagnosticsIds, previousList, currentList)
    }

    override fun onDetachedFromRecyclerView(recyclerView: RecyclerView) {
        super.onDetachedFromRecyclerView(recyclerView)
        clearActiveAiMessage()
        expandedDiagnosticsIds.clear()
        activeDownloadHolder = null
        activeImageHolder = null
        activeImageId = -1L
    }

    inner class WelcomeViewHolder(itemView: View) : RecyclerView.ViewHolder(itemView) {
        private val tvWelcomeTitle: TextView = itemView.findViewById(R.id.tv_welcome_title)
        private val tvWelcomeDesc: TextView = itemView.findViewById(R.id.tv_welcome_desc)
        private val tvChipset: TextView = itemView.findViewById(R.id.tv_welcome_chipset)
        private val btnSuggestion1: MaterialButton = itemView.findViewById(R.id.btn_suggestion_1)
        private val btnSuggestion2: MaterialButton = itemView.findViewById(R.id.btn_suggestion_2)

        private val ivWelcomeIcon: ImageView = itemView.findViewById(R.id.iv_welcome_icon)

        private fun bindChipset(isImageMode: Boolean) {
            val chip = resolveChipsetLabel(
                soc = LlamaEngine.deviceSocModel,
                backendDescription = LlamaEngine.getActiveBackendDescription(),
                isMediaTek = LlamaEngine.isMediaTekDevice(),
            )
            if (isImageMode || chip == null) {
                tvChipset.visibility = View.GONE
                return
            }

            val context = itemView.context
            val probing = !LlamaEngine.backendProbedFlow.value && !LlamaEngine.isMediaTekDevice()
            val htpProbeCrashed = LlamaEngine.htpProbeCrashedFallbackFlow.value
            val htpRejected = LlamaEngine.htpLoadRejectedFlow.value
            val standard = htpProbeCrashed || htpRejected || !LlamaEngine.getActiveBackend().isHexagonNpu
            val status = context.getString(when {
                probing -> R.string.home_chipset_checking
                htpProbeCrashed -> R.string.htp_probe_crashed_fallback
                htpRejected -> R.string.home_chipset_htp_rejected
                standard -> R.string.home_chipset_standard
                else -> R.string.home_chipset_htp
            })
            val text = SpannableString(context.getString(R.string.home_chipset_summary, chip, status))
            val chipStart = text.indexOf(chip)
            val statusStart = text.lastIndexOf(status)
            text.setSpan(
                ForegroundColorSpan(MaterialColors.getColor(tvChipset, com.google.android.material.R.attr.colorPrimary)),
                chipStart, chipStart + chip.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE
            )
            if (!probing) {
                val statusColor = if (standard) R.color.welcome_chipset_standard else R.color.welcome_chipset_supported
                text.setSpan(
                    ForegroundColorSpan(ContextCompat.getColor(context, statusColor)),
                    statusStart, statusStart + status.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE
                )
            }
            tvChipset.text = text
            tvChipset.visibility = View.VISIBLE
        }

        fun bind(item: ChatMessage.WelcomeCard) {
            bindChipset(item.isImageMode)
            val ctx = itemView.context
            ivWelcomeIcon.visibility = if (item.isImageMode) View.VISIBLE else View.GONE
            if (item.isImageMode) {
                tvWelcomeTitle.setText(R.string.welcome_title_image)
                tvWelcomeDesc.setText(R.string.welcome_desc_image)
                btnSuggestion1.setText(R.string.suggestion_image_1)
                btnSuggestion2.setText(R.string.suggestion_image_2)
                btnSuggestion1.setIconResource(R.drawable.ic_image)
                btnSuggestion2.setIconResource(R.drawable.ic_image)
                btnSuggestion1.setOnClickListener { onSuggestionClick?.invoke(btnSuggestion1.text.toString()) }
                btnSuggestion2.setOnClickListener { onSuggestionClick?.invoke(btnSuggestion2.text.toString()) }
                return
            }
            if (item.isTextOnly) {
                tvWelcomeTitle.setText(R.string.welcome_title_text)
                tvWelcomeDesc.setText(R.string.welcome_desc_text)
                btnSuggestion1.setText(R.string.suggestion_1)
                btnSuggestion2.setText(R.string.suggestion_1_text)
                btnSuggestion1.setIconResource(R.drawable.ic_lightbulb)
                btnSuggestion2.setIconResource(R.drawable.ic_lightbulb)
            } else {
                tvWelcomeTitle.setText(R.string.welcome_title)
                tvWelcomeDesc.setText(R.string.welcome_desc)
                btnSuggestion1.setText(R.string.suggestion_1)
                btnSuggestion2.setText(R.string.suggestion_2)
                btnSuggestion1.setIconResource(R.drawable.ic_lightbulb)
                btnSuggestion2.setIconResource(R.drawable.ic_image)
            }
            val s1 = ctx.getString(R.string.suggestion_1_prompt)
            btnSuggestion1.setOnClickListener { onSuggestionClick?.invoke(s1) }
            if (item.isTextOnly) {
                btnSuggestion2.setOnClickListener { onSuggestionClick?.invoke(ctx.getString(R.string.suggestion_text_prompt)) }
            } else {
                btnSuggestion2.setOnClickListener { onSuggestionImageClick?.invoke() }
            }
        }
    }

    inner class DownloadPromptViewHolder(itemView: View) : RecyclerView.ViewHolder(itemView) {
        private val tvTitle: TextView = itemView.findViewById(R.id.tv_download_title)
        private val tvStatus: TextView = itemView.findViewById(R.id.tv_download_status)
        private val progress: LinearProgressIndicator = itemView.findViewById(R.id.progress_download)
        private val layoutButtons: View = itemView.findViewById(R.id.layout_download_buttons)
        private val btnConfirm: MaterialButton = itemView.findViewById(R.id.btn_download_confirm)
        private val btnCancel: MaterialButton = itemView.findViewById(R.id.btn_download_cancel)
        private val btnPause: MaterialButton = itemView.findViewById(R.id.btn_download_pause)
        private val btnResume: MaterialButton = itemView.findViewById(R.id.btn_download_resume)

        fun bind(item: ChatMessage.ModelDownloadPrompt) {
            tvTitle.text = itemView.context.getString(R.string.model_download_prompt, item.modelName)
            layoutButtons.visibility = View.VISIBLE
            if (item.downloading) {
                progress.visibility = View.VISIBLE
                progress.isIndeterminate = false
                progress.setProgressCompat((item.fraction * 100f).toInt().coerceIn(0, 100), false)
                applyStatus(item.status)
            } else {
                progress.visibility = View.GONE
                tvStatus.visibility = View.GONE
            }
            btnConfirm.visibility = if (!item.downloading) View.VISIBLE else View.GONE
            btnCancel.visibility = if (!item.downloading || item.paused || item.canStop) View.VISIBLE else View.GONE
            btnCancel.setText(if (item.downloading) R.string.download_cancel_task else R.string.model_download_cancel)
            btnPause.visibility = if (item.downloading && !item.paused && item.canStop) View.VISIBLE else View.GONE
            btnResume.visibility = if (item.downloading && item.paused) View.VISIBLE else View.GONE

            btnConfirm.setOnClickListener { onDownloadAction?.invoke(item, DownloadAction.START) }
            btnCancel.setOnClickListener { onDownloadAction?.invoke(item, DownloadAction.CANCEL) }
            btnPause.setOnClickListener { onDownloadAction?.invoke(item, DownloadAction.PAUSE) }
            btnResume.setOnClickListener { onDownloadAction?.invoke(item, DownloadAction.START) }
        }

        /** In-place progress update; avoids rebinding / animation restart. */
        fun updateProgress(fraction: Float, status: String?) {
            progress.visibility = View.VISIBLE
            progress.isIndeterminate = false
            progress.setProgressCompat((fraction * 100f).toInt().coerceIn(0, 100), false)
            applyStatus(status)
        }

        private fun applyStatus(status: String?) {
            if (status != null) {
                tvStatus.visibility = View.VISIBLE
                tvStatus.text = status
            } else {
                tvStatus.visibility = View.GONE
            }
        }
    }

    inner class ImageResultViewHolder(itemView: View) : RecyclerView.ViewHolder(itemView) {
        private val tvModel: TextView = itemView.findViewById(R.id.tv_image_model)
        private val layoutProgress: View = itemView.findViewById(R.id.layout_image_progress)
        private val tvProgress: TextView = itemView.findViewById(R.id.tv_image_progress)
        private val ivResult: ImageView = itemView.findViewById(R.id.iv_image_result)
        private val tvError: TextView = itemView.findViewById(R.id.tv_image_error)
        private val tvParams: TextView = itemView.findViewById(R.id.tv_image_params)
        private val tvHint: TextView = itemView.findViewById(R.id.tv_image_hint)
        private val tvReseed: TextView = itemView.findViewById(R.id.tv_image_reseed)
        private val progressBar: LinearProgressIndicator = itemView.findViewById(R.id.progress_image_gen)
        // The model that drew this picture is recorded on the message itself
        // (the selection may have changed since), but ImageResult carries no
        // model name; the label is therefore only shown while generating.
        private var boundPath: String? = null
        // Id of the draw this row is showing, and the furthest the bar has got.
        // bind() receives whatever copy of the item the list holds, and the
        // progress label and the preview frames are written by two different
        // paths, so that copy is not always the newest one. Without a floor the
        // bar stepped back to the older value on every rebind - the flicker.
        private var progressItemId: Long = -1L
        private var maxProgress: Float = 0f

        fun clearPendingDecode() {
            boundPath = null
        }

        private fun applyFinishedImageUi(item: ChatMessage.ImageResult, path: String, bitmap: Bitmap?) {
            ivResult.setImageBitmap(bitmap)
            val available = bitmap != null
            ivResult.visibility = if (available) View.VISIBLE else View.GONE
            tvHint.visibility = if (available) View.VISIBLE else View.GONE
            // Only a finished picture can be redrawn, and only for a
            // draw the user asked for: a tool call belongs to the model
            // turn that asked for it.
            tvReseed.visibility =
                if (available && !item.requestedByModel && onImageReseed != null) View.VISIBLE else View.GONE
            tvReseed.setOnClickListener { onImageReseed?.invoke(item.id) }
            // Tap opens the picture full screen, long-press offers to
            // save it; both are also reachable from the viewer.
            ivResult.setOnClickListener { if (available) onImageClick?.invoke(path) }
            ivResult.setOnLongClickListener {
                if (available) onImageLongClick?.invoke(path)
                available
            }
            tvHint.setOnClickListener { if (available) onImageClick?.invoke(path) }
        }

        fun bind(item: ChatMessage.ImageResult) {
            val ctx = itemView.context
            // A recycled view may still hold the previous draw's high-water mark;
            // the floor only makes sense within one message.
            if (item.id != progressItemId) {
                progressItemId = item.id
                maxProgress = 0f
            }
            // The card names the checkpoint that draws the picture, not the
            // selection: during a tool turn the selection is the language model.
            tvModel.text = item.imageModelName
                ?: modelNameOrNull(itemView)?.takeIf { it.isNotEmpty() }

            val params = mutableListOf<String>()
            item.paramsText?.let { params += it }
            item.elapsedMs?.let {
                params += ctx.getString(R.string.image_result_elapsed, formatDuration(it))
            }
            if (params.isNotEmpty() && !item.isGenerating && item.error == null) {
                tvParams.text = params.joinToString(" · ")
                tvParams.visibility = View.VISIBLE
            } else {
                tvParams.visibility = View.GONE
            }

            when {
                item.isGenerating -> {
                    boundPath = null
                    layoutProgress.visibility = View.VISIBLE
                    tvError.visibility = View.GONE
                    tvHint.visibility = View.GONE
                    tvReseed.visibility = View.GONE
                    updateProgress(item.id, item.progress, item.stage)
                    val preview = item.previewBitmap
                    if (preview != null) {
                        // Only replace what the view shows when it is a newer
                        // frame. bind() can run after showPreview() painted a
                        // fresh one straight into the ImageView, and rebinding
                        // the slightly older frame made the thumbnail step
                        // backwards (a visible stutter on every rebind).
                        if (ivResult.drawable?.let { it as? BitmapDrawable }?.bitmap !== preview) {
                            ivResult.setImageBitmap(preview)
                        }
                        ivResult.visibility = View.VISIBLE
                    } else {
                        ivResult.setImageDrawable(null)
                        ivResult.visibility = View.GONE
                    }
                }
                item.error != null -> {
                    boundPath = null
                    layoutProgress.visibility = View.GONE
                    ivResult.visibility = View.GONE
                    tvHint.visibility = View.GONE
                    tvReseed.visibility = View.GONE
                    tvError.visibility = View.VISIBLE
                    // Show the engine's own words: "image generation failed"
                    // alone gives the user (and us) nothing to act on. Tap
                    // copies it for a bug report.
                    tvError.text = ctx.getString(R.string.image_error, item.error) +
                        "\n" + ctx.getString(R.string.image_copy_error)
                    tvError.setOnClickListener { onImageErrorClick?.invoke(item.error) }
                }
                else -> {
                    layoutProgress.visibility = View.GONE
                    tvError.visibility = View.GONE
                    val path = item.pngPath
                    if (path == null) {
                        boundPath = null
                        ivResult.setImageDrawable(null)
                        ivResult.visibility = View.GONE
                        tvHint.visibility = View.GONE
                        tvReseed.visibility = View.GONE
                        return
                    }
                    val cached = bitmapCache[path]
                    if (cached != null) {
                        boundPath = path
                        applyFinishedImageUi(item, path, cached)
                    } else if (boundPath != path) {
                        // Decode off the main thread to avoid jank/ANR while
                        // scrolling or opening conversations with generated PNGs.
                        boundPath = path
                        ivResult.setImageDrawable(null)
                        ivResult.visibility = View.GONE
                        tvHint.visibility = View.GONE
                        tvReseed.visibility = View.GONE
                        imageDecodeExecutor.execute {
                            val decoded = runCatching {
                                ImageOutput.decodeForDisplay(path)
                            }.getOrNull()?.also { bitmapCache.put(path, it) }
                            streamRenderHandler.post {
                                if (boundPath == path) {
                                    applyFinishedImageUi(item, path, decoded)
                                }
                            }
                        }
                    }
                }
            }
        }

        fun updateProgress(itemId: Long, fraction: Float, stage: String?) {
            layoutProgress.visibility = View.VISIBLE
            // This path repaints the row without a bind(), so the high-water mark
            // has to be reset here too: a recycled holder still carrying the
            // previous draw's ceiling made maxOf() pin the bar at that old value
            // for the whole draw, while the label underneath kept counting up.
            if (itemId != progressItemId) {
                progressItemId = itemId
                maxProgress = 0f
            }
            if (fraction < 0f) {
                progressBar.isIndeterminate = true
            } else {
                progressBar.isIndeterminate = false
                // The bar never goes backwards within one draw: a stale copy of
                // the item (another write path got there first) must not pull it
                // back down to an earlier percentage.
                val shown = maxOf(fraction, maxProgress).coerceIn(0f, 1f)
                maxProgress = shown
                // No animation: a 500 ms cross-fade per step reads as jitter
                // while the bar is being restarted every step.
                progressBar.setProgressCompat((shown * 100f).toInt().coerceIn(0, 100), false)
            }
            stage?.let { tvProgress.text = it }
        }

        /** Shows a step preview in place of the (not yet existing) result. */
        fun showPreview(bitmap: Bitmap): Boolean {
            ivResult.setImageBitmap(bitmap)
            ivResult.visibility = View.VISIBLE
            return true
        }
        private fun formatDuration(milliseconds: Long): String =
            String.format(java.util.Locale.getDefault(), "%.1fs", milliseconds / 1000.0)
    }

    inner class UserMessageViewHolder(itemView: View) : RecyclerView.ViewHolder(itemView) {
        private val tvText: TextView = itemView.findViewById(R.id.tv_user_text)
        private val flImageContainer: View = itemView.findViewById(R.id.fl_user_image_container)
        private val ivImage: ImageView = itemView.findViewById(R.id.iv_user_image)
        private val ivVideoBadge: ImageView = itemView.findViewById(R.id.iv_video_play_badge)
        private val tvImageInfo: TextView = itemView.findViewById(R.id.tv_image_info)
        private val progressImage: LinearProgressIndicator = itemView.findViewById(R.id.progress_image)
        private val layoutDocument: View = itemView.findViewById(R.id.layout_user_document)
        private val tvDocumentName: TextView = itemView.findViewById(R.id.tv_user_document_name)
        private val tvDocumentMeta: TextView = itemView.findViewById(R.id.tv_user_document_meta)

        fun bind(item: ChatMessage.UserMessage) {
            tvText.text = item.text
            tvText.visibility = if (item.text.isNotBlank()) View.VISIBLE else View.GONE

            if (!item.documentName.isNullOrBlank()) {
                layoutDocument.visibility = View.VISIBLE
                tvDocumentName.text = item.documentName
                if (!item.documentMeta.isNullOrBlank()) {
                    tvDocumentMeta.visibility = View.VISIBLE
                    tvDocumentMeta.text = item.documentMeta
                } else {
                    tvDocumentMeta.visibility = View.GONE
                }
            } else {
                layoutDocument.visibility = View.GONE
            }

            if (item.imageBitmap != null) {
                ivImage.setImageBitmap(item.imageBitmap)
                flImageContainer.visibility = View.VISIBLE
                ivVideoBadge.visibility = if (item.isVideo) View.VISIBLE else View.GONE
                tvImageInfo.visibility = View.VISIBLE
                tvImageInfo.text = item.imageInfo ?: ""
                progressImage.visibility = if (item.isPrefilling) View.VISIBLE else View.GONE
            } else {
                flImageContainer.visibility = View.GONE
                ivVideoBadge.visibility = View.GONE
                tvImageInfo.visibility = View.GONE
                progressImage.visibility = View.GONE
            }
        }
    }

    inner class AiMessageViewHolder(itemView: View) : RecyclerView.ViewHolder(itemView) {
        private val tvAiModel: TextView = itemView.findViewById(R.id.tv_ai_model)
        private val tvText: TextView = itemView.findViewById(R.id.tv_ai_text)
        private val tvPendingTail: TextView = itemView.findViewById(R.id.tv_ai_pending_tail)
        private val tvStatus: TextView = itemView.findViewById(R.id.tv_ai_status)
        private val tvMetrics: TextView = itemView.findViewById(R.id.tv_ai_metrics)
        private val layoutDiagnosticsFooter: View = itemView.findViewById(R.id.layout_diagnostics_footer)
        private val tvDiagnosticsSummary: TextView = itemView.findViewById(R.id.tv_diagnostics_summary)
        private val layoutDiagnosticsDetails: View = itemView.findViewById(R.id.layout_diagnostics_details)
        private val tvDiagnosticsDetails: TextView = itemView.findViewById(R.id.tv_diagnostics_details)
        private val btnCopyDiagnostics: MaterialButton = itemView.findViewById(R.id.btn_copy_diagnostics)
        private val tvCompactionBadge: TextView = itemView.findViewById(R.id.tv_ai_compaction_badge)
        private val layoutActions: View = itemView.findViewById(R.id.layout_ai_actions)
        private val btnCopyResponse: MaterialButton = itemView.findViewById(R.id.btn_copy_response)
        private val btnCopyCode: MaterialButton = itemView.findViewById(R.id.btn_copy_code)
        private val btnStop: MaterialButton = itemView.findViewById(R.id.btn_stop_generating)
        private val layoutThinking: View = itemView.findViewById(R.id.layout_thinking)
        private val layoutThinkingHeader: View = itemView.findViewById(R.id.layout_thinking_header)
        private val tvThinkingArrow: TextView = itemView.findViewById(R.id.tv_thinking_arrow)
        private val tvThinkingLabel: TextView = itemView.findViewById(R.id.tv_thinking_label)
        private val tvThinkingText: TextView = itemView.findViewById(R.id.tv_thinking_text)
        private val dividerThinking: View = itemView.findViewById(R.id.divider_thinking)
        private val layoutToolActivity: View = itemView.findViewById(R.id.layout_tool_activity)
        private val layoutToolActivityHeader: View = itemView.findViewById(R.id.layout_tool_activity_header)
        private val tvToolActivityArrow: TextView = itemView.findViewById(R.id.tv_tool_activity_arrow)
        private val tvToolActivityLabel: TextView = itemView.findViewById(R.id.tv_tool_activity_label)
        private val tvToolActivityDetails: TextView = itemView.findViewById(R.id.tv_tool_activity_details)

        private val prefillStatus: View = itemView.findViewById(R.id.layout_prefill_status)
        private val tvPrefillStatus: TextView = itemView.findViewById(R.id.tv_prefill_status)
        private var thinkingExpanded = false
        private var toolActivityExpanded = false
        private var boundToolMessageId: Long = -1L
        private var streamingMinWidth = 0
        private var boundMessageId: Long? = null
        private var hasShownLiveThinking = false
        private var lastRenderedDisplay: String? = null
        private var lastRenderedWithTables = false
        private var lastRenderedPendingTail: String? = null
        private var lastRenderedThinking: String? = null
        private var lastRenderedThinkingWithTables = false
        private var lastCodeBlockSource: String? = null
        private var lastExtractedCodeBlocks: List<MarkdownCodeBlockExtractor.CodeBlock> = emptyList()

        fun bind(item: ChatMessage.AiMessage) {
            if (boundMessageId != item.id) {
                boundMessageId = item.id
                thinkingExpanded = false
                hasShownLiveThinking = false
            }
            // A tool turn leaves the assistant bubble empty while the image is
            // being drawn: showing it would stack a second model header with no
            // content above the picture.
            val hideWholeBubble = item.waitingForImage && item.text.isBlank()
            itemView.visibility = if (hideWholeBubble) View.GONE else View.VISIBLE
            if (hideWholeBubble) {
                if (lastRenderedWithTables) {
                    unscheduleTableRows(tvText)
                    lastRenderedWithTables = false
                }
                if (lastRenderedThinkingWithTables) {
                    unscheduleTableRows(tvThinkingText)
                    lastRenderedThinkingWithTables = false
                }
                lastRenderedDisplay = null
                clearPendingTail()
                lastRenderedThinking = null
                lastCodeBlockSource = null
                lastExtractedCodeBlocks = emptyList()
                clearCopyActions()
                clearDiagnosticsFooter()
                tvMetrics.visibility = View.GONE
                tvCompactionBadge.text = ""
                tvCompactionBadge.visibility = View.GONE
                return
            }
            tvAiModel.text = modelNameOrNull(itemView).orEmpty()
            val showStatusInPrefillSpinner = item.isGenerating &&
                item.text.isEmpty() &&
                !item.isLoadingPlaceholder &&
                !item.waitingForImage &&
                !item.status.isNullOrBlank()
            if (!item.status.isNullOrBlank() && !showStatusInPrefillSpinner) {
                tvStatus.text = item.status
                tvStatus.visibility = View.VISIBLE
            } else {
                tvStatus.visibility = View.GONE
            }
            if (boundToolMessageId != item.id) {
                boundToolMessageId = item.id
                toolActivityExpanded = false
            }
            if (!item.toolSummary.isNullOrBlank()) {
                layoutToolActivity.visibility = View.VISIBLE
                tvToolActivityLabel.text = item.toolSummary
                val detailsText = item.toolDetails.orEmpty()
                val hasDetails = detailsText.isNotBlank()
                tvToolActivityDetails.text = detailsText
                tvToolActivityDetails.visibility = if (hasDetails && toolActivityExpanded) View.VISIBLE else View.GONE
                tvToolActivityArrow.text = if (hasDetails && toolActivityExpanded) "▾" else "▸"
                layoutToolActivityHeader.setOnClickListener {
                    if (!hasDetails) return@setOnClickListener
                    toolActivityExpanded = !toolActivityExpanded
                    tvToolActivityDetails.visibility = if (toolActivityExpanded) View.VISIBLE else View.GONE
                    tvToolActivityArrow.text = if (toolActivityExpanded) "▾" else "▸"
                }
            } else {
                layoutToolActivity.visibility = View.GONE
                tvToolActivityDetails.visibility = View.GONE
            }
            if (!item.isGenerating) {
                streamingMinWidth = 0
                (tvText.parent as? ViewGroup)?.minimumWidth = 0
            }
            // The same spinner block is used for model loading, prefill progress
            // (e.g. "Reading prompt… 2048 / 3072 (480 tok/s)"), and thinking.
            tvPrefillStatus.animate().cancel()
            tvPrefillStatus.alpha = 1f
            tvPrefillStatus.text = if (showStatusInPrefillSpinner) {
                item.status
            } else {
                itemView.context.getString(
                    when {
                        item.waitingForImage -> R.string.tool_generating_image_short
                        item.isLoadingPlaceholder -> R.string.model_loading_in_progress
                        else -> R.string.thinking_in_progress
                    }
                )
            }
            renderWithThinking(item.text, item.isGenerating)
            val ctx = itemView.context
            val renderedMetrics = formatAiMetricsLayout(
                isGenerating = item.isGenerating,
                metrics = item.metrics,
                diagnostics = item.diagnostics,
                labels = AiMetricsLabels(
                    separator = ctx.getString(R.string.metric_separator),
                    formatImageTime = { dur -> ctx.getString(R.string.metric_image_time, dur) },
                    formatPrefillRate = { tps -> ctx.getString(R.string.metric_prefill, tps) },
                    formatDecodeRate = { tps -> ctx.getString(R.string.metric_decode, tps) },
                    formatTotal = { dur -> ctx.getString(R.string.metric_total, dur) },
                    formatLegacyPrefillTokens = { tok -> ctx.getString(R.string.metric_prefill_tokens, tok) },
                    formatLegacyDecodeTokens = { tok -> ctx.getString(R.string.metric_decode_tokens, tok) },
                    formatLegacyContext = { used, cap, pct ->
                        ctx.getString(R.string.diag_footer_context, used, cap, pct)
                    },
                    formatCompactionSaved = { saved ->
                        ctx.getString(R.string.metric_context_folded_saved, saved)
                    },
                    formatDuration = ::formatDuration,
                ),
            )
            if (renderedMetrics.metricsText != null) {
                tvMetrics.text = renderedMetrics.metricsText
                tvMetrics.visibility = View.VISIBLE
            } else {
                tvMetrics.visibility = View.GONE
            }
            if (renderedMetrics.showDiagnosticsFooter) {
                bindDiagnosticsFooter(item)
            } else {
                clearDiagnosticsFooter()
            }
            if (renderedMetrics.compactionBadgeText != null) {
                tvCompactionBadge.text = renderedMetrics.compactionBadgeText
                tvCompactionBadge.visibility = View.VISIBLE
            } else {
                tvCompactionBadge.text = ""
                tvCompactionBadge.visibility = View.GONE
            }
            btnStop.visibility = if (item.isGenerating && !item.isLoadingPlaceholder) View.VISIBLE else View.GONE
            btnStop.setOnClickListener {
                onStopClick?.invoke()
            }
        }

        /**
         * Grows the bubble to say a reply is coming before the first token.
         *
         * The tool flow leaves the assistant bubble empty and collapsed while
         * the picture is drawn, and an empty bubble has nothing to render the
         * spinner into: the picture appeared and then nothing happened until
         * the first token, which on a reloaded model is many seconds later. It
         * shows the text line (blank) and the spinner below the model name,
         * and only once the model is clearly answering ([waiting] false).
         */
        fun showPending(waiting: Boolean) {
            itemView.visibility = View.VISIBLE
            unscheduleTableRows(tvText)
            unscheduleTableRows(tvThinkingText)
            lastRenderedDisplay = null
            lastRenderedWithTables = false
            clearPendingTail()
            lastRenderedThinking = null
            lastRenderedThinkingWithTables = false
            lastCodeBlockSource = null
            lastExtractedCodeBlocks = emptyList()
            clearCopyActions()
            clearDiagnosticsFooter()
            tvMetrics.visibility = View.GONE
            tvCompactionBadge.text = ""
            tvCompactionBadge.visibility = View.GONE
            tvText.text = ""
            tvText.visibility = View.VISIBLE
            prefillStatus.visibility = View.VISIBLE
            tvPrefillStatus.animate().cancel()
            tvPrefillStatus.alpha = 1f
            tvPrefillStatus.text = itemView.context.getString(
                if (waiting) R.string.tool_generating_image_short else R.string.thinking_in_progress
            )
        }

        private fun formatDuration(milliseconds: Long): String =
            String.format(java.util.Locale.getDefault(), "%.1fs", milliseconds / 1000.0)

        fun updatePrefillStatus(status: String?) {
            if (tvText.visibility == View.VISIBLE ||
                tvStatus.visibility == View.VISIBLE ||
                layoutThinking.visibility == View.VISIBLE
            ) {
                return
            }
            prefillStatus.visibility = View.VISIBLE
            val nextText = status?.takeIf { it.isNotBlank() }
                ?: itemView.context.getString(R.string.thinking_in_progress)
            if (tvPrefillStatus.text?.toString() != nextText) {
                tvPrefillStatus.animate().cancel()
                tvPrefillStatus.alpha = 0.45f
                tvPrefillStatus.text = nextText
                tvPrefillStatus.animate().alpha(1f).setDuration(180L).start()
            }
        }

        fun updateText(text: String) {
            val contentLayout = tvText.parent as? ViewGroup
            if (contentLayout != null && contentLayout.width > streamingMinWidth) {
                streamingMinWidth = contentLayout.width
            }
            contentLayout?.minimumWidth = streamingMinWidth
            renderWithThinking(text, true)
        }

        fun onRecycled() {
            boundMessageId = null
            streamingMinWidth = 0
            (tvText.parent as? ViewGroup)?.minimumWidth = 0
            tvPrefillStatus.animate().cancel()
            tvPrefillStatus.alpha = 1f
            clearCopyActions()
            clearDiagnosticsFooter()
            tvMetrics.visibility = View.GONE
            tvCompactionBadge.text = ""
            tvCompactionBadge.visibility = View.GONE
            if (lastRenderedWithTables) {
                unscheduleTableRows(tvText)
            }
            if (lastRenderedThinkingWithTables) {
                unscheduleTableRows(tvThinkingText)
            }
            lastRenderedDisplay = null
            lastRenderedWithTables = false
            clearPendingTail()
            lastRenderedThinking = null
            lastRenderedThinkingWithTables = false
        }

        private fun clearPendingTail() {
            if (lastRenderedPendingTail != null || tvPendingTail.visibility != View.GONE) {
                tvPendingTail.visibility = View.GONE
                tvPendingTail.text = ""
                lastRenderedPendingTail = null
            }
        }

        private fun renderWithThinking(raw: String, isGenerating: Boolean) {
            val parsed = AssistantReply.parse(raw, isGenerating)
            val hasThinking = parsed.thinking != null
            prefillStatus.visibility =
                if (isGenerating && !hasThinking && parsed.answer.isBlank() && tvStatus.visibility != View.VISIBLE) {
                    View.VISIBLE
                } else View.GONE

            layoutThinking.visibility = if (hasThinking) View.VISIBLE else View.GONE
            if (hasThinking) {
                if (parsed.isThinking && !hasShownLiveThinking) {
                    thinkingExpanded = true
                    hasShownLiveThinking = true
                }
                val label = itemView.context.getText(
                    if (parsed.isThinking) R.string.thinking_in_progress else R.string.thinking_process,
                )
                if (tvThinkingLabel.text != label) tvThinkingLabel.text = label
                updateThinkingVisibility()
                dividerThinking.visibility = if (parsed.answer.isBlank()) View.GONE else View.VISIBLE
                layoutThinkingHeader.setOnClickListener {
                    thinkingExpanded = !thinkingExpanded
                    updateThinkingVisibility()
                    if (isGenerating) onStreamingRender()
                }
            }

            val thinkingWithTables = !isGenerating
            val thinkingMarkwon = if (thinkingWithTables) markwon else streamingMarkwon
            val thinking = parsed.thinking?.let { MarkdownEscape.normalizeResponseText(it) }
            if (thinking != null) {
                syncTextSelectability(tvThinkingText, isGenerating)
            }
            if (thinking != lastRenderedThinking || thinkingWithTables != lastRenderedThinkingWithTables) {
                renderMarkdownReply(
                    view = tvThinkingText,
                    markdown = thinking,
                    renderer = thinkingMarkwon,
                    useTables = thinkingWithTables,
                    hadTables = lastRenderedThinkingWithTables,
                    isGenerating = isGenerating,
                )
                lastRenderedThinking = thinking
                lastRenderedThinkingWithTables = thinkingWithTables
            }

            val answer = parsed.answer.takeIf { it.isNotBlank() }
                ?.let { MarkdownEscape.normalizeResponseText(it) }
            if (answer != null) {
                tvText.visibility = View.VISIBLE
                syncTextSelectability(tvText, isGenerating)
                val plan = StreamingTableMarkdown.plan(answer, isGenerating)
                val responseMarkwon = if (plan.useTablePlugin) markwon else streamingMarkwon
                if (plan.committedText != lastRenderedDisplay || plan.useTablePlugin != lastRenderedWithTables) {
                    renderMarkdownReply(
                        view = tvText,
                        markdown = plan.committedText,
                        renderer = responseMarkwon,
                        useTables = plan.useTablePlugin,
                        hadTables = lastRenderedWithTables,
                        isGenerating = isGenerating,
                    )
                    lastRenderedDisplay = plan.committedText
                    lastRenderedWithTables = plan.useTablePlugin
                }
                val pendingTail = plan.pendingTailText
                if (pendingTail != null) {
                    tvPendingTail.visibility = View.VISIBLE
                    if (pendingTail != lastRenderedPendingTail) {
                        tvPendingTail.text = pendingTail
                        lastRenderedPendingTail = pendingTail
                    }
                } else {
                    clearPendingTail()
                }
            } else {
                if (lastRenderedWithTables) {
                    unscheduleTableRows(tvText)
                }
                lastRenderedDisplay = null
                lastRenderedWithTables = false
                clearPendingTail()
                tvText.text = ""
                tvText.visibility = View.GONE
            }
            updateCopyActions(answer, isGenerating)
        }

        private fun updateThinkingVisibility() {
            val arrow = if (thinkingExpanded) "▾" else "▸"
            if (tvThinkingArrow.text != arrow) tvThinkingArrow.text = arrow
            tvThinkingText.visibility = if (thinkingExpanded) View.VISIBLE else View.GONE
        }

        private fun syncTextSelectability(view: TextView, isGenerating: Boolean) {
            // Keep selectable/focusable mode disabled while streaming so touching
            // the growing bubble to scroll never gives the TextView focus or triggers
            // Editor.bringPointIntoView() scroll-hijacking on every 66ms update,
            // and always restore selectability when streaming finishes even when
            // the final Markdown content matches the last committed streaming snapshot.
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

        private fun renderMarkdownReply(
            view: TextView,
            markdown: String?,
            renderer: Markwon,
            useTables: Boolean,
            hadTables: Boolean,
            isGenerating: Boolean,
        ) {
            syncTextSelectability(view, isGenerating)
            if (hadTables && (!useTables || markdown == null)) {
                unscheduleTableRows(view)
            }
            if (markdown == null) {
                view.text = ""
                return
            }
            MarkdownTablePrewarmer.setMarkdownWithPrewarmedTables(
                markwon = renderer,
                textView = view,
                markdown = markdown,
            )
        }

        private fun clearCopyActions() {
            layoutActions.visibility = View.GONE
            btnCopyResponse.setOnClickListener(null)
            btnCopyCode.visibility = View.GONE
            btnCopyCode.setOnClickListener(null)
        }

        private fun clearDiagnosticsFooter() {
            layoutDiagnosticsFooter.visibility = View.GONE
            layoutDiagnosticsDetails.visibility = View.GONE
            tvDiagnosticsSummary.text = ""
            tvDiagnosticsSummary.setOnClickListener(null)
            tvDiagnosticsDetails.text = ""
            btnCopyDiagnostics.setOnClickListener(null)
        }

        private fun bindDiagnosticsFooter(item: ChatMessage.AiMessage) {
            val diag = item.diagnostics
            if (item.isGenerating || diag == null) {
                clearDiagnosticsFooter()
                return
            }
            val ctx = itemView.context
            val labels = MessageDiagnosticsSnapshot.SummaryLabels(
                separator = ctx.getString(R.string.metric_separator),
                formatRamDelta = { size -> ctx.getString(R.string.diag_footer_ram_delta, size) },
                formatRssFallback = { size -> ctx.getString(R.string.diag_footer_rss_fallback, size) },
                formatAvail = { size -> ctx.getString(R.string.diag_footer_avail, size) },
                formatContext = { used, cap, pct ->
                    ctx.getString(R.string.diag_footer_context, used, cap, pct)
                },
                formatNCtx = { eff -> ctx.getString(R.string.diag_footer_n_ctx, eff) },
                formatNCtxClamped = { eff, req ->
                    ctx.getString(R.string.diag_footer_n_ctx_clamped, eff, req)
                },
            )
            fun renderExpandedState(expanded: Boolean) {
                tvDiagnosticsSummary.text = MessageDiagnosticsSnapshot.formatCollapsedSummary(
                    snapshot = diag,
                    labels = labels,
                    expanded = expanded,
                )
                if (expanded) {
                    tvDiagnosticsDetails.text = MessageDiagnosticsSnapshot.formatExpandedDetails(diag)
                    layoutDiagnosticsDetails.visibility = View.VISIBLE
                } else {
                    layoutDiagnosticsDetails.visibility = View.GONE
                }
            }
            layoutDiagnosticsFooter.visibility = View.VISIBLE
            renderExpandedState(expandedDiagnosticsIds.contains(item.id))
            tvDiagnosticsSummary.setOnClickListener {
                val nowExpanded = if (expandedDiagnosticsIds.contains(item.id)) {
                    expandedDiagnosticsIds.remove(item.id)
                    false
                } else {
                    expandedDiagnosticsIds.add(item.id)
                    true
                }
                renderExpandedState(nowExpanded)
            }
            btnCopyDiagnostics.setOnClickListener {
                val payload = MessageDiagnosticsSnapshot.formatClipboardDiagnostics(diag)
                val toastRes = try {
                    val clipboard = checkNotNull(ctx.getSystemService(ClipboardManager::class.java))
                    clipboard.setPrimaryClip(
                        ClipData.newPlainText(ctx.getString(R.string.copy_diagnostics), payload)
                    )
                    R.string.diagnostics_copied
                } catch (_: RuntimeException) {
                    R.string.diagnostics_copy_failed
                }
                Toast.makeText(ctx, toastRes, Toast.LENGTH_SHORT).show()
            }
        }

        private fun updateCopyActions(normalizedDisplay: String?, isGenerating: Boolean) {
            // Keep the action row hidden while streaming so token updates never
            // cause RecyclerView height jitter or re-layout mid-generation.
            if (isGenerating || normalizedDisplay.isNullOrBlank()) {
                clearCopyActions()
                return
            }
            // Markwon table rows are replacement spans. Copy the underlying
            // response Markdown so cells survive and hidden thinking stays out.
            layoutActions.visibility = View.VISIBLE
            btnCopyResponse.setOnClickListener { onCopyResponse?.invoke(normalizedDisplay) }
            val blocks = if (normalizedDisplay == lastCodeBlockSource) {
                lastExtractedCodeBlocks
            } else {
                MarkdownCodeBlockExtractor.extract(normalizedDisplay).also {
                    lastCodeBlockSource = normalizedDisplay
                    lastExtractedCodeBlocks = it
                }
            }
            if (blocks.isEmpty()) {
                btnCopyCode.visibility = View.GONE
                btnCopyCode.setOnClickListener(null)
                return
            }
            val ctx = itemView.context
            btnCopyCode.text = if (blocks.size == 1) {
                ctx.getString(R.string.copy_code)
            } else {
                ctx.getString(R.string.copy_code_count, blocks.size)
            }
            btnCopyCode.visibility = View.VISIBLE
            btnCopyCode.setOnClickListener {
                if (blocks.size == 1) {
                    copyCodeBlock(ctx, blocks[0])
                } else {
                    showCodeBlockPicker(ctx, blocks)
                }
            }
        }

        private fun copyCodeBlock(ctx: Context, block: MarkdownCodeBlockExtractor.CodeBlock) {
            val clipboard = ctx.getSystemService(ClipboardManager::class.java)
            clipboard?.setPrimaryClip(ClipData.newPlainText("Code", block.code))
            val toastText = if (block.language.isNotBlank()) {
                ctx.getString(R.string.code_copied_with_lang, block.language)
            } else {
                ctx.getString(R.string.code_copied)
            }
            Toast.makeText(ctx, toastText, Toast.LENGTH_SHORT).show()
        }

        private fun showCodeBlockPicker(
            ctx: Context,
            blocks: List<MarkdownCodeBlockExtractor.CodeBlock>
        ) {
            val activity = findActivity(ctx)
            if (activity != null && (activity.isFinishing || activity.isDestroyed)) return
            val genericLabel = ctx.getString(R.string.copy_code_generic_label)
            val labels = blocks.map { block ->
                val title = MarkdownCodeBlockExtractor.formatBlockLabel(block, genericLabel)
                val preview = MarkdownCodeBlockExtractor.firstLinePreview(block.code)
                if (preview.isNotEmpty()) "$title · $preview" else title
            }.toTypedArray()
            AlertDialog.Builder(ctx)
                .setTitle(R.string.copy_code_picker_title)
                .setItems(labels) { _, which ->
                    blocks.getOrNull(which)?.let { copyCodeBlock(ctx, it) }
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

    }

    class DiffCallback : DiffUtil.ItemCallback<ChatMessage>() {
        override fun areItemsTheSame(oldItem: ChatMessage, newItem: ChatMessage): Boolean {
            return oldItem.id == newItem.id
        }

        override fun areContentsTheSame(oldItem: ChatMessage, newItem: ChatMessage): Boolean {
            return when {
                oldItem is ChatMessage.UserMessage && newItem is ChatMessage.UserMessage ->
                    oldItem.text == newItem.text &&
                            oldItem.imageBitmap == newItem.imageBitmap &&
                            oldItem.imageInfo == newItem.imageInfo &&
                            oldItem.isPrefilling == newItem.isPrefilling &&
                            oldItem.isVideo == newItem.isVideo &&
                            oldItem.documentName == newItem.documentName &&
                            oldItem.documentMeta == newItem.documentMeta
                oldItem is ChatMessage.AiMessage && newItem is ChatMessage.AiMessage ->
                    // waitingForImage and status are part of the bubble: a
                    // submitList() that only changed them was treated as
                    // "same content" and never rebound, so the spinner the
                    // model's turn needs never appeared after the picture.
                    oldItem.isGenerating == newItem.isGenerating &&
                            oldItem.isLoadingPlaceholder == newItem.isLoadingPlaceholder &&
                            oldItem.waitingForImage == newItem.waitingForImage &&
                            oldItem.status == newItem.status &&
                            (oldItem.isGenerating || (oldItem.text == newItem.text &&
                                    oldItem.metrics == newItem.metrics &&
                                    oldItem.diagnostics == newItem.diagnostics))
                oldItem is ChatMessage.WelcomeCard && newItem is ChatMessage.WelcomeCard ->
                    oldItem.isTextOnly == newItem.isTextOnly &&
                            oldItem.isImageMode == newItem.isImageMode
                oldItem is ChatMessage.ImageResult && newItem is ChatMessage.ImageResult ->
                    oldItem.isGenerating == newItem.isGenerating &&
                            oldItem.progress == newItem.progress &&
                            oldItem.stage == newItem.stage &&
                            // Presence, not identity: every step brings a new
                            // Bitmap, and comparing identities rebound the row
                            // on every frame. The new frame is painted directly
                            // into the bound view by showPreview(), so a rebind
                            // is only needed when a preview first appears or
                            // disappears (which decides GONE vs VISIBLE).
                            (oldItem.previewBitmap != null) == (newItem.previewBitmap != null) &&
                            oldItem.pngPath == newItem.pngPath &&
                            oldItem.error == newItem.error &&
                            oldItem.paramsText == newItem.paramsText &&
                            oldItem.elapsedMs == newItem.elapsedMs
                oldItem is ChatMessage.ModelDownloadPrompt && newItem is ChatMessage.ModelDownloadPrompt ->
                    // A replacement can have identical fields but needs its own click listeners.
                    oldItem === newItem
                else -> false
            }
        }
    }
}
