package com.mobiinfer.demo

import java.util.Locale

/**
 * Immutable result of an in-app deterministic performance self-test.
 * Pure Kotlin for direct JVM unit testing.
 */
data class BenchmarkReport(
    val modelName: String,
    val modelId: String,
    val backendLabel: String,
    val deviceLabel: String,
    val contextSizeTokens: Int,
    val memoryBudgetMb: Int?,
    val promptTokens: Int,
    val generatedTokens: Int,
    val prefillMs: Double,
    val decodeMs: Double,
    val ttftMs: Long,
    val totalMs: Long,
) {
    val prefillTokensPerSec: Double?
        get() = computeTokensPerSecond(promptTokens, prefillMs)

    val decodeTokensPerSec: Double?
        get() = computeTokensPerSecond(generatedTokens, decodeMs)

    val totalTokens: Int
        get() = promptTokens.coerceAtLeast(0) + generatedTokens.coerceAtLeast(0)

    data class DisplayLabels(
        val model: String,
        val backend: String,
        val device: String,
        val config: String,
        val prefill: String,
        val ttft: String,
        val decode: String,
        val tokens: String,
        val totalTime: String,
        val unavailable: String,
    )

    fun toDisplayText(labels: DisplayLabels): String {
        val cfg = buildString {
            append("n_ctx=").append(contextSizeTokens)
            if (memoryBudgetMb != null && memoryBudgetMb > 0) {
                append(" · budget=").append(memoryBudgetMb).append(" MB")
            }
        }
        val pfStr = formatRate(prefillTokensPerSec, labels.unavailable)
        val decStr = formatRate(decodeTokensPerSec, labels.unavailable)
        val ttftStr = if (ttftMs > 0L) "$ttftMs ms" else labels.unavailable
        val totalSec = if (totalMs > 0L) String.format(Locale.US, "%.2f s", totalMs / 1000.0) else labels.unavailable
        val tokStr = "$totalTokens (prompt $promptTokens + gen $generatedTokens)"

        return buildString {
            append(labels.model).append(": ").append(modelName).append('\n')
            append(labels.backend).append(": ").append(backendLabel).append('\n')
            append(labels.device).append(": ").append(deviceLabel).append('\n')
            append(labels.config).append(": ").append(cfg).append('\n')
            append('\n')
            append(labels.prefill).append(": ").append(pfStr).append('\n')
            append(labels.ttft).append(": ").append(ttftStr).append('\n')
            append(labels.decode).append(": ").append(decStr).append('\n')
            append(labels.tokens).append(": ").append(tokStr).append('\n')
            append(labels.totalTime).append(": ").append(totalSec)
        }
    }

    /** Formats a clean Markdown table ready for GitHub Issue diagnostics. */
    fun toMarkdownReport(): String {
        val cfg = buildString {
            append("`n_ctx=").append(contextSizeTokens).append('`')
            if (memoryBudgetMb != null && memoryBudgetMb > 0) {
                append(", `budget=").append(memoryBudgetMb).append(" MB`")
            }
        }
        val pfStr = formatRate(prefillTokensPerSec, "N/A")
        val decStr = formatRate(decodeTokensPerSec, "N/A")
        val ttftStr = if (ttftMs > 0L) "$ttftMs ms" else "N/A"
        val totalSec = if (totalMs > 0L) String.format(Locale.US, "%.2f s", totalMs / 1000.0) else "N/A"

        val md = buildString {
            append("### MobiInfer On-Device Benchmark\n\n")
            append("| Metric | Value |\n")
            append("| --- | --- |\n")
            append("| Model | ").append(escapeMarkdownCell(modelName)).append(" (`").append(escapeMarkdownCell(modelId)).append("`) |\n")
            append("| Backend | ").append(escapeMarkdownCell(backendLabel)).append(" |\n")
            append("| Device | ").append(escapeMarkdownCell(deviceLabel)).append(" |\n")
            append("| Config | ").append(cfg).append(" |\n")
            append("| Prefill | **").append(pfStr).append("** (").append(promptTokens).append(" tok) |\n")
            append("| TTFT | **").append(ttftStr).append("** |\n")
            append("| Decode | **").append(decStr).append("** (").append(generatedTokens).append(" tok) |\n")
            append("| Total Tokens | ").append(totalTokens).append(" |\n")
            append("| Wall Time | ").append(totalSec).append(" |\n")
        }
        return RuntimeLogBuffer.redactSensitive(md)
    }

    fun toLogLine(): String {
        val pfStr = formatRate(prefillTokensPerSec, "N/A")
        val decStr = formatRate(decodeTokensPerSec, "N/A")
        return "model=$modelId backend=$backendLabel ctx=$contextSizeTokens " +
            "pf=$pfStr ($promptTokens tok) ttft=${ttftMs}ms dec=$decStr ($generatedTokens tok) total=${totalMs}ms"
    }

    companion object {
        fun computeTokensPerSecond(tokens: Int, elapsedMs: Double): Double? {
            if (tokens <= 0 || !elapsedMs.isFinite() || elapsedMs <= 0.0) return null
            val rate = tokens.toDouble() * 1000.0 / elapsedMs
            return if (rate.isFinite() && rate > 0.0) rate else null
        }

        fun formatRate(rate: Double?, fallback: String = "N/A"): String =
            if (rate != null && rate.isFinite() && rate > 0.0) {
                String.format(Locale.US, "%.1f tok/s", rate)
            } else {
                fallback
            }

        /**
         * Builds a [BenchmarkReport] from native engine performance counters with
         * safe fallbacks when wall-clock timing is needed (e.g., non-MoE backends
         * or very short runs).
         */
        fun fromStats(
            modelName: String,
            modelId: String,
            backendLabel: String,
            deviceLabel: String,
            contextSizeTokens: Int,
            memoryBudgetMb: Int?,
            nativePrefillMs: Double,
            nativePrefillTokens: Int,
            nativeDecodeMs: Double,
            nativeDecodeTokens: Int,
            emittedChunks: Int,
            ttftMs: Long,
            totalMs: Long,
        ): BenchmarkReport {
            val safeTotalMs = totalMs.coerceAtLeast(0L)
            val safeTtftMs = ttftMs.coerceIn(0L, safeTotalMs.coerceAtLeast(ttftMs.coerceAtLeast(0L)))
            val safePromptTokens = nativePrefillTokens.coerceAtLeast(0)
            val safePrefillMs = when {
                nativePrefillMs.isFinite() && nativePrefillMs > 0.0 -> nativePrefillMs
                safePromptTokens > 0 && safeTtftMs > 0L -> safeTtftMs.toDouble()
                else -> 0.0
            }
            val safeGenTokens = when {
                nativeDecodeTokens > 0 -> nativeDecodeTokens
                emittedChunks > 0 -> emittedChunks
                else -> 0
            }
            val wallDecodeMs = (safeTotalMs - safeTtftMs).coerceAtLeast(0L).toDouble()
            val safeDecodeMs = when {
                nativeDecodeMs.isFinite() && nativeDecodeMs > 0.0 -> nativeDecodeMs
                safeGenTokens > 0 && wallDecodeMs > 0.0 -> wallDecodeMs
                else -> 0.0
            }
            return BenchmarkReport(
                modelName = modelName.ifBlank { modelId },
                modelId = modelId,
                backendLabel = backendLabel.ifBlank { "Unknown" },
                deviceLabel = deviceLabel.ifBlank { "Android" },
                contextSizeTokens = contextSizeTokens.coerceAtLeast(0),
                memoryBudgetMb = memoryBudgetMb?.takeIf { it > 0 },
                promptTokens = safePromptTokens,
                generatedTokens = safeGenTokens,
                prefillMs = safePrefillMs,
                decodeMs = safeDecodeMs,
                ttftMs = safeTtftMs,
                totalMs = safeTotalMs,
            )
        }

        private fun escapeMarkdownCell(value: String): String =
            value.replace("|", "\\|").replace("\n", " ").replace("\r", " ").trim()
    }
}
