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
    /** Requested budget for this load in decimal MB, before native startup limits. */
    val memoryBudgetMb: Int?,
    val promptTokens: Int,
    val generatedTokens: Int,
    val prefillMs: Double,
    val decodeMs: Double,
    val ttftMs: Long,
    val totalMs: Long,
    val peakRamMb: Int? = null,
    val thermalBefore: String? = null,
    val thermalAfter: String? = null,
    val speculativeLabel: String? = null,
    val startupBudgetMb: Int? = null,
) {
    val prefillTokensPerSec: Double?
        get() = computeTokensPerSecond(promptTokens, prefillMs)

    val decodeTokensPerSec: Double?
        get() = computeTokensPerSecond(generatedTokens, decodeMs)

    val totalTokens: Int
        get() = promptTokens.coerceAtLeast(0) + generatedTokens.coerceAtLeast(0)

    val thermalSummary: String?
        get() = formatThermalSummary(thermalBefore, thermalAfter)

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
        val peakRam: String = "Peak RAM",
        val thermal: String = "Thermal",
        val requestedBudget: String = "Requested memory budget",
        val startupBudget: String = "Startup memory budget",
    )

    private fun formatStartupBudget(unavailable: String): String =
        startupBudgetMb?.takeIf { it > 0 }?.let { "$it MB" } ?: unavailable

    fun toDisplayText(labels: DisplayLabels): String {
        val cfg = buildString {
            append("n_ctx=").append(contextSizeTokens)
            if (!speculativeLabel.isNullOrBlank()) {
                append(" · spec=").append(speculativeLabel)
            }
        }
        val pfStr = formatRate(prefillTokensPerSec, labels.unavailable)
        val decStr = formatRate(decodeTokensPerSec, labels.unavailable)
        val ttftStr = if (ttftMs > 0L) "$ttftMs ms" else labels.unavailable
        val totalSec = if (totalMs > 0L) String.format(Locale.US, "%.2f s", totalMs / 1000.0) else labels.unavailable
        val tokStr = "$totalTokens (prompt $promptTokens + gen $generatedTokens)"
        val ramStr = peakRamMb?.takeIf { it > 0 }?.let { "$it MiB" } ?: labels.unavailable
        val thermStr = thermalSummary ?: labels.unavailable

        return buildString {
            append(labels.model).append(": ").append(modelName).append('\n')
            append(labels.backend).append(": ").append(backendLabel).append('\n')
            append(labels.device).append(": ").append(deviceLabel).append('\n')
            append(labels.config).append(": ").append(cfg).append('\n')
            if (memoryBudgetMb != null && memoryBudgetMb > 0) {
                append(labels.requestedBudget).append(": ").append(memoryBudgetMb).append(" MB\n")
                append(labels.startupBudget).append(": ").append(formatStartupBudget(labels.unavailable)).append('\n')
            }
            append('\n')
            append(labels.prefill).append(": ").append(pfStr).append('\n')
            append(labels.ttft).append(": ").append(ttftStr).append('\n')
            append(labels.decode).append(": ").append(decStr).append('\n')
            append(labels.tokens).append(": ").append(tokStr).append('\n')
            append(labels.totalTime).append(": ").append(totalSec).append('\n')
            append(labels.peakRam).append(": ").append(ramStr).append('\n')
            append(labels.thermal).append(": ").append(thermStr)
        }
    }

    /** Formats a clean Markdown table ready for GitHub Issue diagnostics. */
    fun toMarkdownReport(): String {
        val cfg = buildString {
            append("`n_ctx=").append(contextSizeTokens).append('`')
            if (!speculativeLabel.isNullOrBlank()) {
                append(", `spec=").append(escapeMarkdownCell(speculativeLabel)).append('`')
            }
        }
        val pfStr = formatRate(prefillTokensPerSec, "N/A")
        val decStr = formatRate(decodeTokensPerSec, "N/A")
        val ttftStr = if (ttftMs > 0L) "$ttftMs ms" else "N/A"
        val totalSec = if (totalMs > 0L) String.format(Locale.US, "%.2f s", totalMs / 1000.0) else "N/A"
        val ramStr = peakRamMb?.takeIf { it > 0 }?.let { "$it MiB" } ?: "N/A"
        val thermStr = thermalSummary ?: "N/A"

        val md = buildString {
            append("### MobiInfer On-Device Benchmark\n\n")
            append("| Metric | Value |\n")
            append("| --- | --- |\n")
            append("| Model | ").append(escapeMarkdownCell(modelName)).append(" (`").append(escapeMarkdownCell(modelId)).append("`) |\n")
            append("| Backend | ").append(escapeMarkdownCell(backendLabel)).append(" |\n")
            append("| Device | ").append(escapeMarkdownCell(deviceLabel)).append(" |\n")
            append("| Config | ").append(cfg).append(" |\n")
            if (memoryBudgetMb != null && memoryBudgetMb > 0) {
                append("| Requested memory budget | ").append(memoryBudgetMb).append(" MB |\n")
                append("| Startup memory budget | ").append(formatStartupBudget("N/A")).append(" |\n")
            }
            append("| Prefill | **").append(pfStr).append("** (").append(promptTokens).append(" tok) |\n")
            append("| TTFT | **").append(ttftStr).append("** |\n")
            append("| Decode | **").append(decStr).append("** (").append(generatedTokens).append(" tok) |\n")
            append("| Total Tokens | ").append(totalTokens).append(" |\n")
            append("| Wall Time | ").append(totalSec).append(" |\n")
            append("| Peak RAM | ").append(ramStr).append(" |\n")
            append("| Thermal | ").append(escapeMarkdownCell(thermStr)).append(" |\n")
        }
        return RuntimeLogBuffer.redactSensitive(md)
    }

    fun toLogLine(): String {
        val pfStr = formatRate(prefillTokensPerSec, "N/A")
        val decStr = formatRate(decodeTokensPerSec, "N/A")
        val ramPart = peakRamMb?.takeIf { it > 0 }?.let { " peak_ram=${it}MiB" }.orEmpty()
        val thermPart = thermalSummary?.let { " thermal=$it" }.orEmpty()
        return "model=$modelId backend=$backendLabel ctx=$contextSizeTokens " +
            "pf=$pfStr ($promptTokens tok) ttft=${ttftMs}ms dec=$decStr ($generatedTokens tok) total=${totalMs}ms$ramPart$thermPart"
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
            peakRamMb: Int? = null,
            thermalBefore: String? = null,
            thermalAfter: String? = null,
            speculativeLabel: String? = null,
            startupBudgetMb: Int? = null,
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
                startupBudgetMb = startupBudgetMb?.takeIf { it > 0 && (memoryBudgetMb ?: 0) > 0 },
                promptTokens = safePromptTokens,
                generatedTokens = safeGenTokens,
                prefillMs = safePrefillMs,
                decodeMs = safeDecodeMs,
                ttftMs = safeTtftMs,
                totalMs = safeTotalMs,
                peakRamMb = peakRamMb?.takeIf { it > 0 },
                thermalBefore = thermalBefore?.takeIf { it.isNotBlank() },
                thermalAfter = thermalAfter?.takeIf { it.isNotBlank() },
                speculativeLabel = speculativeLabel?.takeIf { it.isNotBlank() },
            )
        }

        /**
         * Reads `/proc/self/status` and parses `VmHWM` (peak RSS, falling back to `VmRSS`),
         * returning MiB (rounded down), or null when unavailable.
         */
        fun readPeakRamMb(): Int? = try {
            parseProcStatusPeakRssMb(java.io.File("/proc/self/status").readText())
        } catch (_: Throwable) {
            null
        }

        /**
         * Parses `VmHWM` (peak RSS) or falls back to `VmRSS` from Linux `/proc/self/status`,
         * returning MiB (rounded down), or null when unavailable.
         */
        fun parseProcStatusPeakRssMb(statusText: String): Int? {
            if (statusText.isBlank()) return null
            var vmHwmKb: Long? = null
            var vmRssKb: Long? = null
            for (rawLine in statusText.lineSequence()) {
                val line = rawLine.trim()
                if (line.startsWith("VmHWM:")) {
                    vmHwmKb = parseProcStatusKb(line)
                } else if (line.startsWith("VmRSS:")) {
                    vmRssKb = parseProcStatusKb(line)
                }
            }
            val kb = vmHwmKb ?: vmRssKb ?: return null
            return if (kb > 0L) (kb / 1024L).toInt().coerceAtLeast(1) else null
        }

        /** Maps Android PowerManager.THERMAL_STATUS_* integer codes (API 29+) to readable labels. */
        fun formatThermalStatusCode(statusCode: Int): String? = when (statusCode) {
            0 -> "Normal"
            1 -> "Light"
            2 -> "Moderate"
            3 -> "Severe"
            4 -> "Critical"
            5 -> "Emergency"
            6 -> "Shutdown"
            else -> null
        }

        fun formatThermalSummary(before: String?, after: String?): String? {
            val b = before?.trim()?.takeIf { it.isNotEmpty() }
            val a = after?.trim()?.takeIf { it.isNotEmpty() }
            return when {
                b != null && a != null -> if (b == a) b else "$b -> $a"
                a != null -> a
                b != null -> b
                else -> null
            }
        }

        private fun parseProcStatusKb(line: String): Long? {
            val parts = line.substringAfter(':', "").trim().split(Regex("\\s+"))
            return parts.firstOrNull()?.toLongOrNull()
        }

        private fun escapeMarkdownCell(value: String): String =
            value.replace("|", "\\|").replace("\n", " ").replace("\r", " ").trim()
    }
}
