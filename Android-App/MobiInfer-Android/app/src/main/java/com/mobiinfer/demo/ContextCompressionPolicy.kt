package com.mobiinfer.demo

/**
 * Immutable configuration controlling the two-stage deterministic context
 * folding pipeline ([ContextFolder]):
 *
 * 1. **Stage 1 — Tool / Web-Search Observation Folding**: Older tool/search
 *    observations outside the last [recentToolTurns] tool messages are
 *    deterministically compacted into structured digests capped at
 *    [maxFoldedToolChars] (retaining titles, URLs, and salient sentences,
 *    typically achieving 5x–10x token reduction while preserving security
 *    envelopes).
 * 2. **Stage 2 — Long-History Turn Folding**: When estimated prompt tokens
 *    exceed `contextSize * foldTriggerRatio`, preserves the system prompt, the
 *    last [recentTurns] complete turns, any multimodal image turns (when
 *    [preserveMultimodalTurns] is true), and the current user query verbatim,
 *    while folding older middle turns into a compact
 *    `[Earlier Conversation Summary]` block.
 */
data class ContextCompressionPolicy(
    val enabled: Boolean = true,
    val foldTriggerRatio: Float = DEFAULT_FOLD_TRIGGER_RATIO,
    val targetBudgetRatio: Float = DEFAULT_TARGET_BUDGET_RATIO,
    val recentTurns: Int = DEFAULT_RECENT_TURNS,
    val recentToolTurns: Int = DEFAULT_RECENT_TOOL_TURNS,
    val maxFoldedToolChars: Int = DEFAULT_MAX_FOLDED_TOOL_CHARS,
    val minFoldableToolChars: Int = DEFAULT_MIN_FOLDABLE_TOOL_CHARS,
    val maxSummaryChars: Int = DEFAULT_MAX_SUMMARY_CHARS,
    val maxCharsPerFoldedTurn: Int = DEFAULT_MAX_CHARS_PER_FOLDED_TURN,
    val preserveMultimodalTurns: Boolean = true,
) {
    init {
        require(foldTriggerRatio.isFinite() && foldTriggerRatio in 0.25f..0.98f) {
            "foldTriggerRatio must be in [0.25, 0.98], got $foldTriggerRatio"
        }
        require(targetBudgetRatio.isFinite() && targetBudgetRatio in 0.15f..foldTriggerRatio) {
            "targetBudgetRatio must be in [0.15, foldTriggerRatio=$foldTriggerRatio], got $targetBudgetRatio"
        }
        require(recentTurns >= 0) {
            "recentTurns must be >= 0, got $recentTurns"
        }
        require(recentToolTurns >= 0) {
            "recentToolTurns must be >= 0, got $recentToolTurns"
        }
        require(maxFoldedToolChars >= 80) {
            "maxFoldedToolChars must be >= 80, got $maxFoldedToolChars"
        }
        require(minFoldableToolChars >= 0) {
            "minFoldableToolChars must be >= 0, got $minFoldableToolChars"
        }
        require(maxSummaryChars >= 200) {
            "maxSummaryChars must be >= 200, got $maxSummaryChars"
        }
        require(maxCharsPerFoldedTurn >= 64) {
            "maxCharsPerFoldedTurn must be >= 64, got $maxCharsPerFoldedTurn"
        }
    }

    /** Estimated token threshold above which Stage-2 turn folding activates. */
    fun foldTriggerTokens(contextSize: Int): Int {
        if (contextSize <= 0) return 0
        return (contextSize.toDouble() * foldTriggerRatio.toDouble()).toInt().coerceAtLeast(1)
    }

    /** Target post-folding prompt token budget leaving headroom for generation. */
    fun targetBudgetTokens(contextSize: Int): Int {
        if (contextSize <= 0) return 0
        return (contextSize.toDouble() * targetBudgetRatio.toDouble()).toInt().coerceAtLeast(1)
    }

    companion object {
        const val DEFAULT_FOLD_TRIGGER_RATIO: Float = 0.75f
        const val DEFAULT_TARGET_BUDGET_RATIO: Float = 0.55f
        const val DEFAULT_RECENT_TURNS: Int = 3
        const val DEFAULT_RECENT_TOOL_TURNS: Int = 1
        const val DEFAULT_MAX_FOLDED_TOOL_CHARS: Int = 480
        const val DEFAULT_MIN_FOLDABLE_TOOL_CHARS: Int = 600
        const val DEFAULT_MAX_SUMMARY_CHARS: Int = 2_400
        const val DEFAULT_MAX_CHARS_PER_FOLDED_TURN: Int = 280

        val DEFAULT: ContextCompressionPolicy = ContextCompressionPolicy(enabled = true)
        val DISABLED: ContextCompressionPolicy = ContextCompressionPolicy(enabled = false)
    }
}
