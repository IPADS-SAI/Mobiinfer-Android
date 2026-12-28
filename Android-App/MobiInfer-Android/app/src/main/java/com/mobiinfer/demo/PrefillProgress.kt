package com.mobiinfer.demo

import com.mobiinfer.demo.model.ModelCatalog
import com.mobiinfer.demo.model.definitions.miniCpm5Family
import com.mobiinfer.demo.model.definitions.qwen35Family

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

    val tokensPerSecond: Double?
        get() = if (evaluatedNew > 0 && elapsedMs >= MIN_RATE_ELAPSED_MS) {
            evaluatedNew * 1000.0 / elapsedMs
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
        formatWithRate: (processed: Int, total: Int, tokPerSec: Double) -> String,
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
        val CONTEXT_PRESETS = listOf(4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576)

        /** Presets valid for a model's [maxContextSize]. */
        fun contextPresetsFor(maxContextSize: Int): List<Int> =
            CONTEXT_PRESETS.filter { it <= maxContextSize }

        /** Matches native `moe_should_use_q8_kv`: auto Q8_0 KV cache at >= 8K on non-low-VMEM devices. */
        @JvmOverloads
        fun usesQ8KvCache(contextSize: Int, lowVmem: Boolean = false): Boolean =
            !lowVmem && contextSize >= 8192

        /** Matches native `moe_should_use_paged_kv`: on-demand paged KV above 4K (~4-6 MiB init) on non-low-VMEM devices. */
        @JvmOverloads
        fun usesPagedKvCache(contextSize: Int, lowVmem: Boolean = false): Boolean =
            !lowVmem && contextSize > 4096

        /** True when context exceeds the 32K long-context tier (64K–1M ultra-long tier). */
        fun isUltraLongContext(contextSize: Int): Boolean = contextSize > 32768

        /**
         * Matches native `moe_should_use_streaming_kv`: experimental >128K (256K–1M)
         * context tier that engages upfront Flash KV streaming offload.
         */
        fun usesStreamingKvOffload(contextSize: Int): Boolean = contextSize > 131072

        /**
         * Snaps a raw persisted context size onto `[minSize, maxSize]` on the [step] grid
         * so Material `Slider` (`valueFrom`, `valueTo`, `stepSize`) never throws
         * `IllegalStateException` on legacy/corrupted preferences or model-switch downsizing.
         */
        fun alignContextSize(
            rawSize: Int,
            minSize: Int = 2048,
            maxSize: Int = 131072,
            step: Int = 1024
        ): Int {
            val safeStep = step.coerceAtLeast(1)
            val safeMax = maxSize.coerceAtLeast(minSize)
            val alignedMax = minSize + ((safeMax - minSize) / safeStep) * safeStep
            val clamped = rawSize.coerceIn(minSize, alignedMax)
            val offset = clamped - minSize
            val snapped = minSize + ((offset + safeStep / 2) / safeStep) * safeStep
            return snapped.coerceIn(minSize, alignedMax)
        }

        /**
         * RAM-tier safety gate for ultra-long contexts (>32K):
         * - >= 14 GB physical RAM (16 GB+ devices): unlocks up to 1M (experimental streaming KV) for Qwen4 (128K for Qwen3.5)
         * - >= 11 GB physical RAM (12 GB devices): unlocks up to 256K for Qwen4 (128K for Qwen3.5)
         * - >= 9 GB physical RAM: caps at 64K
         * - < 9 GB physical RAM (8 GB devices): caps at 32K to prevent OOM
         */
        fun effectiveMaxContextSize(modelMaxContextSize: Int, totalRamMb: Long): Int {
            if (modelMaxContextSize <= 32768) return modelMaxContextSize
            val ramCap = when {
                totalRamMb >= 14_000L -> 1_048_576
                totalRamMb >= 11_000L -> 262_144
                totalRamMb >= 9_000L -> 65536
                else -> 32768
            }
            return minOf(modelMaxContextSize, ramCap)
        }

        /**
         * Estimated peak Qwen4 Q8_0 KV + indexer-K footprint in MiB at full [contextSize].
         * - <= 128K: all 10 full-attention layers resident (10 * (1088 B KV + 136 B indexer-K) = 12,240 B/tok)
         * - > 128K (streaming KV offload active): 3 of 10 full-attention layers resident (1 backend +
         *   2 host staging = 3 * 1088 B) + 100% resident indexer-K (10 * 136 B) = 4,624 B/tok
         *   (~1.13 GiB @ 256K, ~2.26 GiB @ 512K, ~4.52 GiB @ 1M).
         */
        fun estimatedQwen4PeakKvMb(contextSize: Int): Int {
            val bytesPerToken = if (usesStreamingKvOffload(contextSize)) 4_624L else 12_240L
            return ((contextSize.toLong() * bytesPerToken + (1024L * 1024L - 1L)) / (1024L * 1024L)).toInt()
        }

        /**
         * Estimated peak Qwen3.5 Q8_0 KV footprint in MiB at full [contextSize]
         * (10 full-attention layers * 1088 B KV = 10,880 B/tok; no QSA indexer;
         * DSpark draft auto-suspends and clears its F16 KV above 32K, so target
         * Q8_0 KV dominates at 64K–128K: ~680 MiB @ 64K, ~1360 MiB @ 128K).
         */
        fun estimatedQwen35PeakKvMb(contextSize: Int): Int =
            ((contextSize.toLong() * 10_880L + (1024L * 1024L - 1L)) / (1024L * 1024L)).toInt()

        /**
         * Estimated peak MiniCPM5-15B-A2.5B Q8_0 KV footprint in MiB at full
         * [contextSize] (28 full-attention layers * 544 B/tok = 15,232 B/tok;
         * 2 KV heads x 128 head_dim; DSpark draft auto-suspends above 32K, so
         * target Q8_0 KV dominates at 64K–128K: ~952 MiB @ 64K, ~1904 MiB @ 128K).
         */
        fun estimatedMiniCpm5PeakKvMb(contextSize: Int): Int =
            ((contextSize.toLong() * 15_232L + (1024L * 1024L - 1L)) / (1024L * 1024L)).toInt()

        /** Model-aware peak Q8_0 KV footprint estimate in MiB for ultra-long context hints. */
        fun estimatedUltraLongPeakKvMb(contextSize: Int, modelId: String?): Int =
            when (modelId?.let { ModelCatalog[it]?.family }) {
                qwen35Family -> estimatedQwen35PeakKvMb(contextSize)
                miniCpm5Family -> estimatedMiniCpm5PeakKvMb(contextSize)
                else -> estimatedQwen4PeakKvMb(contextSize)
            }
    }
}
