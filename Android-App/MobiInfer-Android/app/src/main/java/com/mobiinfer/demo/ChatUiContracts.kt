package com.mobiinfer.demo

import androidx.recyclerview.widget.DiffUtil
import com.mobiinfer.demo.diagnostics.MessageDiagnosticsSnapshot

// UI contracts shared by the chat list, its coordinators and unit tests.
// Kept independent from the RecyclerView adapter so the page can move to
// Compose without changing message identity or formatting semantics.

internal fun resolveChipsetLabel(
    soc: String,
    backendDescription: String = "",
    isMediaTek: Boolean = false,
    hasProbedHtpHardware: Boolean = false,
): String? {
    val trimmed = soc.trim()
    val arch = HexagonArch.resolve(backendDescription, trimmed)
    return when {
        arch != null -> HexagonArch.displayName(trimmed).ifBlank { "Hexagon ${arch.skelTag}" }
        hasProbedHtpHardware && trimmed.isNotEmpty() -> HexagonArch.displayName(trimmed)
        isMediaTek -> trimmed.ifBlank { "MediaTek" }
        else -> null
    }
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
    val formatCompactionSaved: (savedTokens: Int) -> String =
        { "✦ Context auto-compacted (~$it tokens saved)" },
    val formatDuration: (milliseconds: Long) -> String = {
        String.format(java.util.Locale.US, "%.1fs", it / 1000.0)
    },
    val summaryLabels: MessageDiagnosticsSnapshot.SummaryLabels =
        MessageDiagnosticsSnapshot.SummaryLabels(separator = separator),
)

internal data class RenderedAiMetrics(
    val metricsText: String?,
    val compactionBadgeText: String?,
)

/**
 * Formats the completed assistant turn's plain 2-line metrics layout:
 * - Line 1: speed & total duration only.
 * - Line 2: plain Peak RAM + Context summary (`Peak RAM 7.8 GB · Context 2.7K / 4K (65%)`)
 *   whenever [diagnostics] is present, or a concise legacy fallback (`Context X / Y (Z%)`
 *   or token counts) for persisted messages without a diagnostics snapshot.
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
            compactionBadgeText = null,
        )
    }
    val compactionBadge = metrics?.contextFoldSavedTokens
        ?.takeIf { it > 0 }
        ?.let(labels.formatCompactionSaved)
    val diagLine = diagnostics?.let {
        MessageDiagnosticsSnapshot.formatCollapsedSummary(it, labels.summaryLabels)
    }?.takeIf { it.isNotEmpty() }

    val lines = mutableListOf<String>()
    if (metrics != null) {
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
        lines += line1Parts.joinToString(labels.separator)
    }
    if (diagLine != null) {
        lines += diagLine
    } else if (metrics != null) {
        val ctxUsed = metrics.contextUsedTokens?.takeIf { it > 0 }
        val ctxLimit = metrics.contextLimitTokens?.takeIf { it > 0 }
        if (ctxUsed != null && ctxLimit != null) {
            val pct = MessageDiagnosticsSnapshot.computeContextUsagePercent(ctxUsed, ctxLimit)
            lines += labels.summaryLabels.formatContext(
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
    return RenderedAiMetrics(
        metricsText = lines.takeIf { it.isNotEmpty() }?.joinToString("\n"),
        compactionBadgeText = compactionBadge,
    )
}

internal enum class DownloadAction { START, CANCEL, PAUSE }

internal class ChatMessageDiffCallback : DiffUtil.ItemCallback<ChatMessage>() {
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
                // Completed replies own their file action. Rebind an identical
                // looking row from a different load, even if ids are reused.
                (oldItem === newItem || !oldItem.replyComplete && !newItem.replyComplete) &&
                        oldItem.isGenerating == newItem.isGenerating &&
                        oldItem.isLoadingPlaceholder == newItem.isLoadingPlaceholder &&
                        oldItem.waitingForImage == newItem.waitingForImage &&
                        oldItem.status == newItem.status &&
                        (oldItem.isGenerating || (oldItem.text == newItem.text &&
                                oldItem.metrics == newItem.metrics &&
                                oldItem.diagnostics == newItem.diagnostics))
            oldItem is ChatMessage.WelcomeCard && newItem is ChatMessage.WelcomeCard ->
                oldItem.isTextOnly == newItem.isTextOnly &&
                        oldItem.isImageMode == newItem.isImageMode &&
                        oldItem.isH3Video == newItem.isH3Video &&
                        oldItem.isOmniDuplex == newItem.isOmniDuplex
            oldItem is ChatMessage.ImageResult && newItem is ChatMessage.ImageResult ->
                // Finished rows hold callbacks bound to this exact item.
                // Rebind even for an identical-looking row in a reloaded chat.
                if (!oldItem.isGenerating || !newItem.isGenerating) oldItem === newItem
                else oldItem.prompt == newItem.prompt &&
                        oldItem.imageModelName == newItem.imageModelName &&
                        oldItem.imageModelId == newItem.imageModelId &&
                        oldItem.requestedByModel == newItem.requestedByModel &&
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
