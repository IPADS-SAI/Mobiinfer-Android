package com.mobiinfer.demo.diagnostics

import com.mobiinfer.demo.BenchmarkReport
import com.mobiinfer.demo.ContextTruncationInfo
import com.mobiinfer.demo.DiagnosticReportBuilder
import com.mobiinfer.demo.InferenceMetrics
import com.mobiinfer.demo.TruncationReason
import java.io.File
import java.util.Locale
import kotlin.math.roundToInt

/**
 * Privacy-safe per-message runtime, memory, and KV-context diagnostics snapshot
 * captured when an assistant turn finishes.
 *
 * On Qualcomm Hexagon NPU, `/proc/self/status` `VmHWM` misses `rpcmem` (ION/DMA-BUF)
 * allocations. Tracking [ramDeltaMb] = `(preLoadMemAvailableMb - postTurnMemAvailableMb)`
 * from `/proc/meminfo` captures the true NPU DMA-BUF + AnonRSS footprint without root.
 *
 * Pure Kotlin (no Android UI types) so all parsing and formatting paths are directly
 * JVM-testable.
 */
data class MessageDiagnosticsSnapshot(
    val ramDeltaMb: Int? = null,
    val sysMemAvailableMb: Int? = null,
    val peakVmHwmMb: Int? = null,
    val kvUsedTokens: Int = 0,
    val kvCapacityTokens: Int = 0,
    val requestedContextSize: Int = 0,
    val effectiveContextSize: Int = 0,
    val kvOffloadMode: String = "resident",
    val kvPagedActive: Boolean = false,
    val kvTypeK: String? = null,
    val kvTypeV: String? = null,
    val cachedTokens: Int = 0,
    val prefillTokens: Int = 0,
    val decodeTokens: Int = 0,
    val ttftMs: Double = 0.0,
    val truncationReason: TruncationReason = TruncationReason.NONE,
    val kvOverflow: String = "none",
    val pressureEvicted: Boolean = false,
    val pressureTier: Int = 0,
    val executionPath: ExecutionPath = ExecutionPath.UNKNOWN,
    val backend: String = "unknown",
    val modelId: String = "unknown",
    val rawRequestDiagLine: String? = null,
) {
    /**
     * Localized formatters for the collapsed 1-line bubble footer.
     * Defaults to concise English templates for direct JVM testing.
     */
    data class SummaryLabels(
        val separator: String = " · ",
        val formatRamDelta: (sizeText: String) -> String = { "RAM +$it (NPU+RSS)" },
        val formatRssFallback: (sizeText: String) -> String = { "RSS $it" },
        val formatAvail: (sizeText: String) -> String = { "Avail $it" },
        val formatContext: (usedCompact: String, capCompact: String, pct: Int) -> String =
            { used, cap, pct -> "Context $used / $cap ($pct%)" },
        val formatNCtx: (effectiveFormatted: String) -> String = { "n_ctx $it" },
        val formatNCtxClamped: (effectiveFormatted: String, requestedFormatted: String) -> String =
            { effective, requested -> "n_ctx $effective (req $requested)" },
    )

    companion object {
        private const val PROC_MEMINFO_PATH = "/proc/meminfo"

        /**
         * Parses `MemAvailable: <N> kB` from Linux `/proc/meminfo` text, returning MiB
         * (rounded down, minimum 1 when positive), or `null` when absent/invalid.
         */
        fun parseProcMemAvailableMb(meminfoText: String): Int? {
            if (meminfoText.isBlank()) return null
            for (rawLine in meminfoText.lineSequence()) {
                val line = rawLine.trim()
                if (line.startsWith("MemAvailable:")) {
                    val parts = line.substringAfter(':', "").trim().split(Regex("\\s+"))
                    val kb = parts.firstOrNull()?.toLongOrNull() ?: return null
                    return if (kb > 0L) (kb / 1024L).toInt().coerceAtLeast(1) else null
                }
            }
            return null
        }

        /** Reads `/proc/meminfo` `MemAvailable` in MiB, or `null` when unreadable. */
        fun readProcMemAvailableMb(): Int? = try {
            parseProcMemAvailableMb(File(PROC_MEMINFO_PATH).readText(Charsets.UTF_8))
        } catch (_: Throwable) {
            null
        }

        /**
         * Computes non-negative RAM delta (MiB) from pre-load to post-turn `MemAvailable`.
         * Returns `null` when either sample is missing or non-positive.
         */
        fun computeRamDeltaMb(preLoadMemAvailableMb: Int?, postTurnMemAvailableMb: Int?): Int? {
            if (preLoadMemAvailableMb == null || preLoadMemAvailableMb <= 0) return null
            if (postTurnMemAvailableMb == null || postTurnMemAvailableMb <= 0) return null
            return (preLoadMemAvailableMb - postTurnMemAvailableMb).coerceAtLeast(0)
        }

        /** Captures a turn snapshot from engine diagnostics, metrics, and `/proc` samples. */
        fun fromTurn(
            requestDiag: RequestDiagnostics?,
            metrics: InferenceMetrics?,
            truncation: ContextTruncationInfo?,
            preLoadMemAvailableMb: Int?,
            postTurnMemAvailableMb: Int?,
            peakVmHwmMb: Int?,
            requestedContextSize: Int,
            effectiveContextSize: Int,
            kvPagedActive: Boolean,
            pressureTierFallback: Int = 0,
            modelIdFallback: String = "unknown",
            backendFallback: String = "unknown",
        ): MessageDiagnosticsSnapshot {
            val ramDelta = computeRamDeltaMb(preLoadMemAvailableMb, postTurnMemAvailableMb)
            val sysAvail = postTurnMemAvailableMb?.takeIf { it > 0 }
            val peakRss = peakVmHwmMb?.takeIf { it > 0 }

            val resolvedEffectiveCtx = effectiveContextSize.takeIf { it > 0 }
                ?: metrics?.contextLimitTokens?.takeIf { it > 0 }
                ?: requestDiag?.kvCapacityTokens?.takeIf { it > 0 }
                ?: 0
            val resolvedRequestedCtx = requestedContextSize.takeIf { it > 0 } ?: resolvedEffectiveCtx

            val prefillTok = requestDiag?.promptTokensTotal?.takeIf { it > 0 }
                ?: metrics?.prefillTokens?.takeIf { it > 0 }
                ?: 0
            val decodeTok = requestDiag?.decodeTokens?.takeIf { it > 0 }
                ?: metrics?.decodeTokens?.takeIf { it > 0 }
                ?: 0
            val cachedTok = (requestDiag?.cachedTokens ?: 0).coerceAtLeast(0)

            val kvUsed = requestDiag?.kvUsedTokens?.takeIf { it > 0 }
                ?: metrics?.contextUsedTokens?.takeIf { it > 0 }
                ?: (prefillTok + decodeTok).coerceAtLeast(0)
            val kvCap = requestDiag?.kvCapacityTokens?.takeIf { it > 0 }
                ?: resolvedEffectiveCtx

            val resolvedTruncation = when {
                truncation != null && truncation.reason != TruncationReason.NONE -> truncation.reason
                requestDiag != null -> requestDiag.truncationReason
                else -> TruncationReason.NONE
            }
            val resolvedOverflow = when {
                requestDiag != null && requestDiag.kvOverflow.isNotBlank() && requestDiag.kvOverflow != "none" ->
                    requestDiag.kvOverflow
                resolvedTruncation == TruncationReason.CONTEXT_LIMIT -> "context_limit_truncated"
                else -> "none"
            }

            val resolvedBackend = requestDiag?.backend
                ?.takeIf { it.isNotBlank() && it != "unknown" }
                ?: backendFallback.trim().ifBlank { "unknown" }
            val resolvedModelId = requestDiag?.modelId
                ?.takeIf { it.isNotBlank() && it != "unknown" }
                ?: modelIdFallback.trim().ifBlank { "unknown" }
            val resolvedTtft = requestDiag?.ttftMs?.takeIf { it.isFinite() && it >= 0.0 } ?: 0.0

            return MessageDiagnosticsSnapshot(
                ramDeltaMb = ramDelta,
                sysMemAvailableMb = sysAvail,
                peakVmHwmMb = peakRss,
                kvUsedTokens = kvUsed.coerceAtLeast(0),
                kvCapacityTokens = kvCap.coerceAtLeast(0),
                requestedContextSize = resolvedRequestedCtx.coerceAtLeast(0),
                effectiveContextSize = resolvedEffectiveCtx.coerceAtLeast(0),
                kvOffloadMode = requestDiag?.kvOffloadMode?.takeIf { it.isNotBlank() } ?: "resident",
                kvPagedActive = kvPagedActive,
                kvTypeK = requestDiag?.kvTypeK?.takeIf { it.isNotBlank() },
                kvTypeV = requestDiag?.kvTypeV?.takeIf { it.isNotBlank() },
                cachedTokens = cachedTok,
                prefillTokens = prefillTok.coerceAtLeast(0),
                decodeTokens = decodeTok.coerceAtLeast(0),
                ttftMs = resolvedTtft,
                truncationReason = resolvedTruncation,
                kvOverflow = resolvedOverflow,
                pressureEvicted = requestDiag?.lifecycle?.pressureEvicted ?: false,
                pressureTier = maxOf(requestDiag?.pressureTier ?: 0, pressureTierFallback).coerceAtLeast(0),
                executionPath = requestDiag?.path ?: ExecutionPath.UNKNOWN,
                backend = resolvedBackend,
                modelId = resolvedModelId,
                rawRequestDiagLine = requestDiag?.let { RequestDiagnosticsFormatter.formatRequestLine(it) },
            )
        }

        /** Formats MiB as `X.X GB` (>= 1024 MiB) or `N MB` (< 1024 MiB). */
        fun formatMemoryMb(mb: Int): String {
            val safe = mb.coerceAtLeast(0)
            return if (safe >= 1024) {
                String.format(Locale.US, "%.1f GB", safe / 1024.0)
            } else {
                "$safe MB"
            }
        }

        /**
         * Formats token counts compactly (`32768` -> `32K`, `6400` -> `6.4K`, `1048576` -> `1M`,
         * `512` -> `512`).
         */
        fun formatCompactTokens(tokens: Int): String {
            val safe = tokens.coerceAtLeast(0)
            return when {
                safe >= 1_048_576 && safe % 1_048_576 == 0 -> "${safe / 1_048_576}M"
                safe >= 1_000_000 -> {
                    val formatted = String.format(Locale.US, "%.1f", safe / 1_000_000.0)
                    if (formatted.endsWith(".0")) "${formatted.dropLast(2)}M" else "${formatted}M"
                }
                safe >= 1024 && safe % 1024 == 0 -> "${safe / 1024}K"
                safe >= 1000 -> {
                    val formatted = String.format(Locale.US, "%.1f", safe / 1000.0)
                    if (formatted.endsWith(".0")) "${formatted.dropLast(2)}K" else "${formatted}K"
                }
                else -> safe.toString()
            }
        }

        /** Computes clamped 0..100 integer percentage of KV context utilization. */
        fun computeContextUsagePercent(usedTokens: Int, capacityTokens: Int): Int {
            if (capacityTokens <= 0) return 0
            val safeUsed = usedTokens.coerceAtLeast(0)
            return ((safeUsed.toDouble() * 100.0) / capacityTokens.toDouble())
                .roundToInt()
                .coerceIn(0, 100)
        }

        /** Formats integer with US comma grouping (e.g. `32768` -> `32,768`). */
        fun formatGroupedInt(value: Int): String =
            String.format(Locale.US, "%,d", value.coerceAtLeast(0))

        /**
         * Formats the collapsed 1-line summary chip shown below `tv_ai_metrics`, e.g.:
         * `RAM +7.8 GB (NPU+RSS) · Avail 5.4 GB · Context 6.4K / 32K (20%) · n_ctx 32,768 ▾`
         *
         * When [ramDeltaMb] is unavailable or `<= 0`, falls back gracefully to
         * `RSS X.X GB` (if [peakVmHwmMb] is available) instead of showing `+0.0 GB`.
         * When [requestedContextSize] differs from [effectiveContextSize], shows
         * `n_ctx 32,768 (req 65,536)`.
         */
        fun formatCollapsedSummary(
            snapshot: MessageDiagnosticsSnapshot,
            labels: SummaryLabels = SummaryLabels(),
            expanded: Boolean = false,
        ): String {
            val parts = mutableListOf<String>()
            val delta = snapshot.ramDeltaMb
            if (delta != null && delta > 0) {
                parts += labels.formatRamDelta(formatMemoryMb(delta))
            } else {
                snapshot.peakVmHwmMb?.takeIf { it > 0 }?.let { rss ->
                    parts += labels.formatRssFallback(formatMemoryMb(rss))
                }
            }
            snapshot.sysMemAvailableMb?.takeIf { it > 0 }?.let { avail ->
                parts += labels.formatAvail(formatMemoryMb(avail))
            }
            if (snapshot.kvCapacityTokens > 0) {
                val pct = computeContextUsagePercent(snapshot.kvUsedTokens, snapshot.kvCapacityTokens)
                parts += labels.formatContext(
                    formatCompactTokens(snapshot.kvUsedTokens),
                    formatCompactTokens(snapshot.kvCapacityTokens),
                    pct,
                )
            }
            if (snapshot.effectiveContextSize > 0) {
                val eff = formatGroupedInt(snapshot.effectiveContextSize)
                if (snapshot.requestedContextSize > 0 &&
                    snapshot.requestedContextSize != snapshot.effectiveContextSize
                ) {
                    val req = formatGroupedInt(snapshot.requestedContextSize)
                    parts += labels.formatNCtxClamped(eff, req)
                } else {
                    parts += labels.formatNCtx(eff)
                }
            }
            val arrow = if (expanded) "▴" else "▾"
            val body = if (parts.isNotEmpty()) parts.joinToString(labels.separator) else "Diagnostics"
            return "$body $arrow"
        }

        /** Formats the multi-line monospace details shown inside the expanded drawer. */
        fun formatExpandedDetails(snapshot: MessageDiagnosticsSnapshot): String {
            val ramDeltaText = snapshot.ramDeltaMb?.takeIf { it > 0 }?.let { mb ->
                "+${formatMemoryMb(mb)} ($mb MB)"
            } ?: "N/A"
            val peakRssText = snapshot.peakVmHwmMb?.takeIf { it > 0 }?.let { mb ->
                "${formatMemoryMb(mb)} ($mb MB)"
            } ?: "N/A"
            val sysAvailText = snapshot.sysMemAvailableMb?.takeIf { it > 0 }?.let { mb ->
                "${formatMemoryMb(mb)} ($mb MB)"
            } ?: "N/A"

            val kvUsageText = if (snapshot.kvCapacityTokens > 0) {
                val pct = computeContextUsagePercent(snapshot.kvUsedTokens, snapshot.kvCapacityTokens)
                "${formatGroupedInt(snapshot.kvUsedTokens)} / ${formatGroupedInt(snapshot.kvCapacityTokens)} ($pct%)"
            } else if (snapshot.kvUsedTokens > 0) {
                formatGroupedInt(snapshot.kvUsedTokens)
            } else {
                "N/A"
            }

            val nCtxText = when {
                snapshot.effectiveContextSize > 0 &&
                    snapshot.requestedContextSize > 0 &&
                    snapshot.requestedContextSize != snapshot.effectiveContextSize ->
                    "${formatGroupedInt(snapshot.effectiveContextSize)} (requested ${formatGroupedInt(snapshot.requestedContextSize)})"
                snapshot.effectiveContextSize > 0 -> formatGroupedInt(snapshot.effectiveContextSize)
                else -> "N/A"
            }

            val kvModeParts = mutableListOf(snapshot.kvOffloadMode.ifBlank { "resident" })
            kvModeParts += "paged=${if (snapshot.kvPagedActive) "yes" else "no"}"
            val kvTypeText = formatKvTypePair(snapshot.kvTypeK, snapshot.kvTypeV)
            if (kvTypeText != null) {
                kvModeParts += "type=$kvTypeText"
            }

            val ttftText = if (snapshot.ttftMs.isFinite() && snapshot.ttftMs > 0.0) {
                String.format(Locale.US, "%.0fms", snapshot.ttftMs)
            } else {
                "N/A"
            }
            val tokenLine = "cached=${formatGroupedInt(snapshot.cachedTokens)} · " +
                "prefill=${formatGroupedInt(snapshot.prefillTokens)} · " +
                "decode=${formatGroupedInt(snapshot.decodeTokens)} · " +
                "ttft=$ttftText"

            val truncName = snapshot.truncationReason.name.lowercase(Locale.US)
            val overflowName = snapshot.kvOverflow.ifBlank { "none" }
            val pressureLine = "evicted=${if (snapshot.pressureEvicted) "yes" else "no"} · tier=${snapshot.pressureTier}"
            val runtimeLine = "${snapshot.executionPath.wireValue} · ${snapshot.backend} · ${snapshot.modelId}"

            val raw = buildString(320) {
                append("RAM ΔAvail (NPU+RSS): ").append(ramDeltaText).append('\n')
                append("Peak VmHWM RSS: ").append(peakRssText).append('\n')
                append("Sys MemAvailable: ").append(sysAvailText).append('\n')
                append("KV Used / Cap: ").append(kvUsageText).append('\n')
                append("n_ctx: ").append(nCtxText).append('\n')
                append("KV Mode: ").append(kvModeParts.joinToString(" · ")).append('\n')
                append("Tokens: ").append(tokenLine).append('\n')
                append("Truncation / Overflow: ").append(truncName).append(" / ").append(overflowName).append('\n')
                append("Pressure: ").append(pressureLine).append('\n')
                append("Runtime: ").append(runtimeLine)
            }
            return DiagnosticReportBuilder.sanitizeDiagnosticText(raw)
        }

        /**
         * Formats the privacy-safe clipboard payload copied by the "Copy diagnostics" button,
         * combining the human-readable memory/KV summary with the canonical
         * [RequestDiagnosticsFormatter.formatRequestLine] record when present.
         */
        fun formatClipboardDiagnostics(snapshot: MessageDiagnosticsSnapshot): String {
            val raw = buildString(512) {
                append("[message-diagnostics]\n")
                append(formatExpandedDetails(snapshot))
                val reqLine = snapshot.rawRequestDiagLine?.trim().orEmpty()
                if (reqLine.isNotEmpty()) {
                    append('\n').append(reqLine)
                }
            }
            return DiagnosticReportBuilder.sanitizeDiagnosticText(raw)
        }

        /** Convenience helper reusing [BenchmarkReport.readPeakRamMb] for `/proc/self/status` `VmHWM`. */
        fun readPeakVmHwmMb(): Int? = BenchmarkReport.readPeakRamMb()

        private fun formatKvTypePair(typeK: String?, typeV: String?): String? {
            val k = typeK?.trim()?.takeIf { it.isNotEmpty() }
            val v = typeV?.trim()?.takeIf { it.isNotEmpty() }
            return when {
                k != null && v != null -> if (k == v) k else "$k/$v"
                k != null -> k
                v != null -> v
                else -> null
            }
        }
    }
}
