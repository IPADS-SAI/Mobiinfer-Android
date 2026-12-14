package com.mobiinfer.demo

import kotlin.math.roundToInt

/**
 * Snapshot of prompt prefill progress emitted between native prompt batches.
 *
 * [processed] and [total] count the full request prompt (including any KV
 * prefix reused from [cached]), while [tokensPerSecond] measures only the
 * newly evaluated suffix `(processed - cached) / elapsedMs` so KV cache hits
 * never inflate the displayed throughput.
 */
data class PrefillProgress(
    val processed: Int,
    val total: Int,
    val cached: Int = 0,
    val elapsedMs: Long = 0L
) {
    val evaluatedNew: Int
        get() = (processed - cached).coerceAtLeast(0)

    val totalNew: Int
        get() = (total - cached).coerceAtLeast(0)

    val fraction: Float
        get() = if (total > 0) (processed.toFloat() / total.toFloat()).coerceIn(0f, 1f) else 0f

    val tokensPerSecond: Int?
        get() = if (evaluatedNew > 0 && elapsedMs >= MIN_RATE_ELAPSED_MS) {
            (evaluatedNew * 1000.0 / elapsedMs).roundToInt().coerceAtLeast(1)
        } else {
            null
        }

    /**
     * Suppresses noisy progress flicker on short prompts that finish in one
     * quick batch while surfacing live feedback for long prompts (or any prompt
     * that takes >= [minElapsedMs]).
     */
    fun shouldDisplay(
        minNewTokens: Int = DEFAULT_MIN_DISPLAY_TOKENS,
        minElapsedMs: Long = DEFAULT_MIN_DISPLAY_ELAPSED_MS
    ): Boolean = total > 0 && (totalNew >= minNewTokens || elapsedMs >= minElapsedMs)

    /** Formats a localized bubble status line, or null when below the display threshold. */
    fun formatLabel(
        formatWithRate: (processed: Int, total: Int, tokPerSec: Int) -> String,
        formatWithoutRate: (processed: Int, total: Int) -> String,
        minNewTokens: Int = DEFAULT_MIN_DISPLAY_TOKENS,
        minElapsedMs: Long = DEFAULT_MIN_DISPLAY_ELAPSED_MS
    ): String? {
        if (!shouldDisplay(minNewTokens, minElapsedMs)) return null
        val shownProcessed = processed.coerceIn(0, total)
        val rate = tokensPerSecond
        return if (rate != null) {
            formatWithRate(shownProcessed, total, rate)
        } else {
            formatWithoutRate(shownProcessed, total)
        }
    }

    companion object {
        const val DEFAULT_MIN_DISPLAY_TOKENS = 256
        const val DEFAULT_MIN_DISPLAY_ELAPSED_MS = 500L
        const val MIN_RATE_ELAPSED_MS = 100L

        /** Context length presets exposed in Model Configuration. */
        val CONTEXT_PRESETS = listOf(4096, 8192, 16384, 32768)

        /** Presets valid for a model's [maxContextSize]. */
        fun contextPresetsFor(maxContextSize: Int): List<Int> =
            CONTEXT_PRESETS.filter { it <= maxContextSize }

        /** Matches native `moe_should_use_q8_kv`: auto Q8_0 KV cache above 8K. */
        fun usesQ8KvCache(contextSize: Int): Boolean = contextSize > 8192
    }
}
