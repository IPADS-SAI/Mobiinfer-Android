package com.mobiinfer.demo

import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.max
import kotlin.math.roundToLong

/**
 * Pure Kotlin model, zero-dependency JSON parser, and formatting helpers for
 * the zero-overhead Local API live observability subsystem (Capsule, Monitor
 * BottomSheet, and Foreground Notification).
 */
data class LocalApiRequestItem(
    val timestampMs: Long,
    val method: String,
    val path: String,
    val remoteAddr: String,
    val statusCode: Int,
    val durationMs: Long,
    val promptTokens: Int,
    val genTokens: Int,
    val prefillTps: Double,
    val decodeTps: Double,
)

data class LocalApiTelemetrySnapshot(
    val ready: Boolean = false,
    val activeExternal: Int = 0,
    val activeApp: Int = 0,
    val totalRequests: Long = 0L,
    val totalErrors: Long = 0L,
    val uptimeSec: Long = 0L,
    val lastRequestMs: Long = 0L,
    val lastStatusCode: Int = 0,
    val lastDurationMs: Long = 0L,
    val lastPromptTokens: Int = 0,
    val lastGenTokens: Int = 0,
    val lastPrefillTps: Double = 0.0,
    val lastDecodeTps: Double = 0.0,
    val moeSlotsCur: Int = 0,
    val moeSlotsMax: Int = 0,
    val memAvailableMb: Long = -1L,
    val modelId: String = "",
    val endpoint: String = "",
    val lanEnabled: Boolean = false,
    val recent: List<LocalApiRequestItem> = emptyList(),
) {
    companion object {
        val EMPTY = LocalApiTelemetrySnapshot()
    }
}

object LocalApiTelemetry {

    enum class CapsuleDotState {
        IDLE,
        SERVING,
        ERROR,
    }

    enum class StatusBadgeKind {
        OK,
        WARN,
        ERROR,
        NEUTRAL,
    }

    data class NotificationSyncKey(
        val activeExternal: Int,
        val totalRequests: Long,
        val lastStatusCode: Int,
    )

    data class CapsuleFormatTemplates(
        val idle: (endpoint: String) -> String,
        val idleWithCount: (endpoint: String, count: Long) -> String,
        val serving: (active: Int) -> String,
        val servingWithSpeed: (active: Int, speed: String) -> String,
        val recentError: (endpoint: String, statusCode: Int) -> String,
    )

    data class NotificationFormatTemplates(
        val serving: (active: Int, total: Long) -> String,
        val idleWithCount: (total: Long) -> String,
        val idleWithSpeed: (total: Long, speed: String) -> String,
        val idleWithError: (total: Long, statusCode: Int) -> String,
    )

    fun parseJson(raw: String?): LocalApiTelemetrySnapshot {
        if (raw.isNullOrBlank()) return LocalApiTelemetrySnapshot.EMPTY
        val root = try {
            LocalServerChatClient.MinimalJson.parse(raw) as? Map<*, *>
        } catch (_: Exception) {
            null
        } ?: return LocalApiTelemetrySnapshot.EMPTY

        val recentRaw = root["recent"] as? List<*> ?: emptyList<Any?>()
        val recent = ArrayList<LocalApiRequestItem>(recentRaw.size)
        for (entry in recentRaw) {
            val map = entry as? Map<*, *> ?: continue
            recent += LocalApiRequestItem(
                timestampMs = map.longField("ts_ms").coerceAtLeast(0L),
                method = map.stringField("method").ifBlank { "GET" },
                path = map.stringField("path").ifBlank { "/" },
                remoteAddr = map.stringField("remote_addr"),
                statusCode = map.intField("status").coerceAtLeast(0),
                durationMs = map.longField("duration_ms").coerceAtLeast(0L),
                promptTokens = map.intField("prompt_tokens").coerceAtLeast(0),
                genTokens = map.intField("gen_tokens").coerceAtLeast(0),
                prefillTps = map.doubleField("prefill_tps").coerceAtLeast(0.0),
                decodeTps = map.doubleField("decode_tps").coerceAtLeast(0.0),
            )
        }

        return LocalApiTelemetrySnapshot(
            ready = root.boolField("ready"),
            activeExternal = root.intField("active_external").coerceAtLeast(0),
            activeApp = root.intField("active_app").coerceAtLeast(0),
            totalRequests = root.longField("total_requests").coerceAtLeast(0L),
            totalErrors = root.longField("total_errors").coerceAtLeast(0L),
            uptimeSec = root.longField("uptime_sec").coerceAtLeast(0L),
            lastRequestMs = root.longField("last_request_ms").coerceAtLeast(0L),
            lastStatusCode = root.intField("last_status_code").coerceAtLeast(0),
            lastDurationMs = root.longField("last_duration_ms").coerceAtLeast(0L),
            lastPromptTokens = root.intField("last_prompt_tokens").coerceAtLeast(0),
            lastGenTokens = root.intField("last_gen_tokens").coerceAtLeast(0),
            lastPrefillTps = root.doubleField("last_prefill_tps").coerceAtLeast(0.0),
            lastDecodeTps = root.doubleField("last_decode_tps").coerceAtLeast(0.0),
            moeSlotsCur = root.intField("moe_slots_cur").coerceAtLeast(0),
            moeSlotsMax = root.intField("moe_slots_max").coerceAtLeast(0),
            memAvailableMb = root.longField("mem_available_mb", default = -1L),
            modelId = root.stringField("model_id"),
            endpoint = root.stringField("endpoint"),
            lanEnabled = root.boolField("lan_enabled"),
            recent = recent,
        )
    }

    fun resolveDotState(snapshot: LocalApiTelemetrySnapshot?): CapsuleDotState {
        if (snapshot == null) return CapsuleDotState.IDLE
        return when {
            snapshot.activeExternal > 0 -> CapsuleDotState.SERVING
            snapshot.lastStatusCode >= 400 -> CapsuleDotState.ERROR
            else -> CapsuleDotState.IDLE
        }
    }

    fun resolveStatusBadgeKind(statusCode: Int): StatusBadgeKind = when (statusCode) {
        in 200..299 -> StatusBadgeKind.OK
        in 400..499 -> StatusBadgeKind.WARN
        in 500..599 -> StatusBadgeKind.ERROR
        else -> StatusBadgeKind.NEUTRAL
    }

    fun notificationSyncKey(snapshot: LocalApiTelemetrySnapshot): NotificationSyncKey =
        NotificationSyncKey(
            activeExternal = snapshot.activeExternal,
            totalRequests = snapshot.totalRequests,
            lastStatusCode = snapshot.lastStatusCode,
        )

    fun formatRate(tps: Double): String {
        if (!tps.isFinite() || tps <= 0.0) return "—"
        return String.format(Locale.US, "%.1f", tps)
    }

    fun formatUptime(uptimeSec: Long): String {
        val sec = max(0L, uptimeSec)
        val hours = sec / 3600L
        val mins = (sec % 3600L) / 60L
        val remSec = sec % 60L
        return when {
            hours > 0L -> String.format(Locale.US, "%dh %02dm", hours, mins)
            mins > 0L -> String.format(Locale.US, "%dm %02ds", mins, remSec)
            else -> String.format(Locale.US, "%ds", remSec)
        }
    }

    fun formatDuration(durationMs: Long): String {
        val ms = max(0L, durationMs)
        return if (ms < 1000L) {
            "$ms ms"
        } else {
            String.format(Locale.US, "%.2f s", ms / 1000.0)
        }
    }

    fun formatMemoryMb(memAvailableMb: Long): String {
        if (memAvailableMb < 0L) return "—"
        return if (memAvailableMb >= 1024L) {
            String.format(Locale.US, "%.1f GB", memAvailableMb / 1024.0)
        } else {
            "$memAvailableMb MB"
        }
    }

    fun formatTimestampHms(timestampMs: Long): String {
        if (timestampMs <= 0L) return "--:--:--"
        val fmt = SimpleDateFormat("HH:mm:ss", Locale.US)
        return fmt.format(Date(timestampMs))
    }

    fun formatRequestMetricsLine(item: LocalApiRequestItem): String {
        val parts = ArrayList<String>(3)
        parts += formatDuration(item.durationMs)
        if (item.decodeTps > 0.0) {
            parts += "${formatRate(item.decodeTps)} tok/s"
        }
        if (item.promptTokens > 0 || item.genTokens > 0) {
            parts += "${item.promptTokens}→${item.genTokens} tok"
        }
        return parts.joinToString(" · ")
    }

    fun formatCapsuleSummary(
        compactEndpoint: String,
        snapshot: LocalApiTelemetrySnapshot?,
        templates: CapsuleFormatTemplates,
    ): String {
        if (snapshot == null) {
            return templates.idle(compactEndpoint)
        }
        return when (resolveDotState(snapshot)) {
            CapsuleDotState.SERVING -> {
                if (snapshot.lastDecodeTps > 0.0) {
                    templates.servingWithSpeed(snapshot.activeExternal, formatRate(snapshot.lastDecodeTps))
                } else {
                    templates.serving(snapshot.activeExternal)
                }
            }
            CapsuleDotState.ERROR -> {
                templates.recentError(compactEndpoint, snapshot.lastStatusCode)
            }
            CapsuleDotState.IDLE -> {
                if (snapshot.totalRequests > 0L) {
                    templates.idleWithCount(compactEndpoint, snapshot.totalRequests)
                } else {
                    templates.idle(compactEndpoint)
                }
            }
        }
    }

    fun formatNotificationSummary(
        snapshot: LocalApiTelemetrySnapshot?,
        templates: NotificationFormatTemplates,
    ): String {
        if (snapshot == null) return ""
        return when (resolveDotState(snapshot)) {
            CapsuleDotState.SERVING -> templates.serving(snapshot.activeExternal, snapshot.totalRequests)
            CapsuleDotState.ERROR -> templates.idleWithError(snapshot.totalRequests, snapshot.lastStatusCode)
            CapsuleDotState.IDLE -> when {
                snapshot.totalRequests <= 0L -> ""
                snapshot.lastDecodeTps > 0.0 ->
                    templates.idleWithSpeed(snapshot.totalRequests, formatRate(snapshot.lastDecodeTps))
                else -> templates.idleWithCount(snapshot.totalRequests)
            }
        }
    }

    private fun Map<*, *>.boolField(key: String): Boolean = this[key] as? Boolean ?: false

    private fun Map<*, *>.stringField(key: String): String = (this[key] as? String)?.trim().orEmpty()

    private fun Map<*, *>.intField(key: String, default: Int = 0): Int =
        when (val v = this[key]) {
            is Number -> {
                val d = v.toDouble()
                if (d.isFinite()) d.roundToLong().coerceIn(Int.MIN_VALUE.toLong(), Int.MAX_VALUE.toLong()).toInt() else default
            }
            else -> default
        }

    private fun Map<*, *>.longField(key: String, default: Long = 0L): Long =
        when (val v = this[key]) {
            is Long -> v
            is Int -> v.toLong()
            is Number -> {
                val d = v.toDouble()
                if (d.isFinite()) d.roundToLong() else default
            }
            else -> default
        }

    private fun Map<*, *>.doubleField(key: String, default: Double = 0.0): Double =
        when (val v = this[key]) {
            is Number -> {
                val d = v.toDouble()
                if (d.isFinite()) d else default
            }
            else -> default
        }
}
