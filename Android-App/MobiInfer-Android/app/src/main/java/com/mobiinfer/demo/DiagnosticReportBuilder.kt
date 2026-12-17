package com.mobiinfer.demo

import java.util.Locale

/**
 * Pure-Kotlin builder for privacy-safe diagnostic reports suitable for attaching
 * to GitHub bug reports.
 *
 * Security & privacy invariants:
 * - Never includes user chat messages, prompt text, or model responses.
 * - Redacts authorization headers / API keys (via [RuntimeLogBuffer.redactSensitive]),
 *   local filesystem paths (`/data/user/...`, `/data/data/...`, `/storage/emulated/...`,
 *   `/sdcard/...`, `/home/...`, Windows drive paths), `content://` and `file://` URIs,
 *   and non-loopback IPv4 addresses (preserving `127.0.0.1` and `0.0.0.0` bind-host info).
 * - Bounds total output cleanly ([MAX_REPORT_CHARS]) without splitting UTF-16 surrogate pairs.
 */
object DiagnosticReportBuilder {

    const val MAX_REPORT_CHARS: Int = 160_000

    private val URI_SCHEME_REGEX = Regex(
        """(?i)\b(?:content|file)://[^\s"'<>)\]]+"""
    )
    private val LOCAL_UNIX_PATH_REGEX = Regex(
        """(?<![A-Za-z0-9_])/(?:data/(?:user/\d+|data|local/tmp)|storage/emulated/\d+|sdcard|mnt/(?:user|sdcard|media_rw)|home|Users)/[^\s"'<>),;:\]]+"""
    )
    private val LOCAL_WINDOWS_PATH_REGEX = Regex(
        """(?<![A-Za-z0-9_])[A-Za-z]:\\[^\s"'<>),;:\]]+"""
    )
    private val IPV4_REGEX = Regex(
        """(?<![\d.])(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?![\d.])"""
    )

    data class DiagnosticSnapshot(
        val appVersionName: String,
        val appVersionCode: Long,
        val androidRelease: String,
        val sdkInt: Int,
        val deviceManufacturer: String,
        val deviceModel: String,
        val socName: String? = null,
        val primaryAbi: String = "arm64-v8a",
        val totalRamBytes: Long = 0L,
        val availRamBytes: Long = 0L,
        val runtimeBackend: String,
        val activeModelId: String,
        val activeModelName: String,
        val modelLoaded: Boolean,
        val contextSizeTokens: Int,
        val maxContextSizeTokens: Int,
        val speculativeMode: String? = null,
        val elasticResizeEnabled: Boolean = true,
        val kvSnapshotEnabled: Boolean = true,
        val kvSnapshotEntryCount: Int = 0,
        val kvSnapshotTotalBytes: Long = 0L,
        val kvSnapshotMaxBytes: Long = ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_BYTES,
        val thermalStatus: String? = null,
        val localApiRunning: Boolean = false,
        val localApiLanEnabled: Boolean = false,
        val generatedAt: String
    )

    /**
     * Strips sensitive tokens, local filesystem paths, `content://`/`file://` URIs,
     * and non-loopback IPv4 addresses from diagnostic text or log lines.
     */
    fun sanitizeDiagnosticText(raw: String): String {
        if (raw.isEmpty()) return raw
        var out = RuntimeLogBuffer.redactSensitive(raw)
        out = URI_SCHEME_REGEX.replace(out, "<redacted-uri>")
        out = LOCAL_UNIX_PATH_REGEX.replace(out, "<redacted-path>")
        out = LOCAL_WINDOWS_PATH_REGEX.replace(out, "<redacted-path>")
        out = IPV4_REGEX.replace(out) { match ->
            val o1 = match.groupValues[1].toIntOrNull()
            val o2 = match.groupValues[2].toIntOrNull()
            val o3 = match.groupValues[3].toIntOrNull()
            val o4 = match.groupValues[4].toIntOrNull()
            if (o1 == null || o2 == null || o3 == null || o4 == null ||
                o1 !in 0..255 || o2 !in 0..255 || o3 !in 0..255 || o4 !in 0..255
            ) {
                match.value
            } else if ((o1 == 127 && o2 == 0 && o3 == 0 && o4 == 1) ||
                (o1 == 0 && o2 == 0 && o3 == 0 && o4 == 0)
            ) {
                match.value
            } else {
                "<redacted-ip>"
            }
        }
        return out
    }

    /**
     * Derives a concise physical RAM tier label (e.g., `12 GB tier`, `16 GB tier`).
     */
    fun formatRamTier(totalRamBytes: Long): String {
        if (totalRamBytes <= 0L) return "Unknown"
        val gib = totalRamBytes / (1024.0 * 1024.0 * 1024.0)
        return when {
            gib >= 20.0 -> "24 GB+ tier"
            gib >= 14.0 -> "16 GB tier"
            gib >= 10.5 -> "12 GB tier"
            gib >= 7.0 -> "8 GB tier"
            gib >= 5.0 -> "6 GB tier"
            else -> "<=4 GB tier"
        }
    }

    /**
     * Generates a safe ASCII filename for temporary `FileProvider` `.txt` diagnostic exports.
     */
    fun buildSafeDiagnosticFileName(timestamp: String): String {
        val digits = timestamp.filter { it.isDigit() }.take(14)
        val suffix = digits.ifEmpty { "report" }
        return "mobiinfer-diagnostics-$suffix.txt"
    }

    /**
     * Builds a sanitized, bounded plain-text diagnostic report ready for bug reports.
     */
    fun buildReport(
        snapshot: DiagnosticSnapshot,
        recentLogs: String,
        maxChars: Int = MAX_REPORT_CHARS
    ): String {
        val sb = StringBuilder(4096)
        sb.append("# MobiInfer Diagnostic Report\n")
        sb.append("Generated: ").append(sanitizeSingleLine(snapshot.generatedAt).ifEmpty { "Unknown" }).append('\n')
        sb.append("Note: User chat messages and prompts are never included in this report.\n\n")

        sb.append("## App & Device\n")
        sb.append("- App Version: ")
            .append(sanitizeSingleLine(snapshot.appVersionName).ifEmpty { "Unknown" })
            .append(" (code ")
            .append(snapshot.appVersionCode.coerceAtLeast(0L))
            .append(")\n")
        sb.append("- Android: ")
            .append(sanitizeSingleLine(snapshot.androidRelease).ifEmpty { "Unknown" })
            .append(" (API ")
            .append(snapshot.sdkInt.coerceAtLeast(0))
            .append(")\n")
        val device = listOf(snapshot.deviceManufacturer, snapshot.deviceModel)
            .map { sanitizeSingleLine(it) }
            .filter { it.isNotEmpty() }
            .joinToString(" ")
            .ifEmpty { "Unknown" }
        sb.append("- Device: ").append(device).append('\n')
        val soc = sanitizeSingleLine(snapshot.socName).ifEmpty { "Unknown" }
        val abi = sanitizeSingleLine(snapshot.primaryAbi).ifEmpty { "Unknown" }
        sb.append("- SoC / ABI: ").append(soc).append(" / ").append(abi).append('\n')
        val ramSummary = if (snapshot.totalRamBytes > 0L) {
            val availText = if (snapshot.availRamBytes >= 0L) {
                StoragePreflight.formatStorageSize(snapshot.availRamBytes)
            } else {
                "Unknown"
            }
            val totalText = StoragePreflight.formatStorageSize(snapshot.totalRamBytes)
            "${formatRamTier(snapshot.totalRamBytes)} ($availText available / $totalText total)"
        } else {
            "Unknown"
        }
        sb.append("- Memory: ").append(ramSummary).append("\n\n")

        sb.append("## Runtime & Model\n")
        sb.append("- Backend: ").append(sanitizeSingleLine(snapshot.runtimeBackend).ifEmpty { "Unknown" }).append('\n')
        val modelName = sanitizeSingleLine(snapshot.activeModelName).ifEmpty { "Unknown" }
        val modelId = sanitizeSingleLine(snapshot.activeModelId).ifEmpty { "unknown" }
        val loadedLabel = if (snapshot.modelLoaded) "loaded" else "not loaded"
        sb.append("- Active Model: ").append(modelName)
            .append(" (`").append(modelId).append("`, ").append(loadedLabel).append(")\n")
        sb.append("- Context Size: ")
            .append(snapshot.contextSizeTokens.coerceAtLeast(0))
            .append(" / max ")
            .append(snapshot.maxContextSizeTokens.coerceAtLeast(0))
            .append(" tokens\n")
        sb.append("- Speculative Decoding: ")
            .append(sanitizeSingleLine(snapshot.speculativeMode).ifEmpty { "Off" })
            .append('\n')
        sb.append("- Elastic Expert Cache: ")
            .append(if (snapshot.elasticResizeEnabled) "Enabled" else "Disabled")
            .append('\n')
        val kvUsed = ModelPrefsStore.formatKvSnapshotBytes(snapshot.kvSnapshotTotalBytes)
        val kvMax = ModelPrefsStore.formatKvSnapshotBytes(snapshot.kvSnapshotMaxBytes)
        sb.append("- KV Snapshot Store: ")
            .append(if (snapshot.kvSnapshotEnabled) "Enabled" else "Disabled")
            .append(" (")
            .append(snapshot.kvSnapshotEntryCount.coerceAtLeast(0))
            .append(" sessions, ")
            .append(kvUsed)
            .append(" / ")
            .append(kvMax)
            .append(")\n")
        sb.append("- Thermal Status: ")
            .append(sanitizeSingleLine(snapshot.thermalStatus).ifEmpty { "Unavailable" })
            .append('\n')
        val apiMode = when {
            !snapshot.localApiRunning -> "Stopped"
            snapshot.localApiLanEnabled -> "Running (LAN opt-in)"
            else -> "Running (127.0.0.1 loopback)"
        }
        sb.append("- Local API: ").append(apiMode).append("\n\n")

        sb.append("## Recent Runtime Logs (Sanitized)\n")
        val sanitizedLogs = sanitizeDiagnosticText(recentLogs).trim()
        if (sanitizedLogs.isEmpty()) {
            sb.append("(no runtime logs captured)\n")
        } else {
            sb.append(sanitizedLogs).append('\n')
        }

        val (bounded, _) = ConversationMarkdownExporter.truncateWithNotice(
            text = sb.toString(),
            maxChars = maxChars.coerceAtLeast(256),
            truncatedNotice = "... [Diagnostic report truncated to size limit]"
        )
        return bounded
    }

    private fun sanitizeSingleLine(raw: String?): String {
        if (raw.isNullOrBlank()) return ""
        return sanitizeDiagnosticText(raw)
            .replace('\r', ' ')
            .replace('\n', ' ')
            .replace('\t', ' ')
            .filter { it.code >= 0x20 && it.code != 0x7F }
            .replace(Regex(" {2,}"), " ")
            .trim()
    }
}
