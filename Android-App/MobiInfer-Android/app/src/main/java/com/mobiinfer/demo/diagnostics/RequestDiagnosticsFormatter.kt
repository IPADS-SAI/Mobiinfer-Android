package com.mobiinfer.demo.diagnostics

import com.mobiinfer.demo.DiagnosticReportBuilder
import com.mobiinfer.demo.LocalServerChatClient
import com.mobiinfer.demo.TruncationReason
import java.util.Locale

/**
 * Pure, JVM-testable parser, merger, and sanitizer for structured per-request
 * prefill and KV-reuse diagnostics.
 *
 * Privacy invariant: formats only closed enum tokens, model/backend IDs, and
 * numeric counters/timings — never user prompts, assistant text, or file paths.
 */
object RequestDiagnosticsFormatter {

    private val SAFE_TOKEN_REGEX = Regex("[^A-Za-z0-9_.:/+\\-]")

    fun parseNativeDiagnosticsJson(rawJson: String?): ServerRequestDiagnostics? {
        val trimmed = rawJson?.trim().orEmpty()
        if (trimmed.isEmpty() || trimmed == "{}") return null
        val parsed = try {
            LocalServerChatClient.MinimalJson.parse(trimmed)
        } catch (_: IllegalArgumentException) {
            return null
        }
        val map = parsed as? Map<*, *> ?: return null
        if (map.isEmpty()) return null
        return parseServerDiagnosticsMap(map)
    }

    fun parseServerDiagnosticsMap(root: Map<*, *>): ServerRequestDiagnostics {
        val snapMap = root["kv_snapshot"] as? Map<*, *>
        val sysMap = root["sysprompt_kvsnap"] as? Map<*, *>

        val snapEnabled = snapMap?.get("enabled").asBooleanOrDefault(false)
        val snapPropagated = snapMap?.get("propagated").asBooleanOrDefault(false)
        val sysStatus = sysMap?.get("status").asEnumOrDefault("not_applicable")
        val sysTokens = sysMap?.get("tokens").asIntOrDefault(0).coerceAtLeast(0)
        val sysLoadMs = sysMap?.get("load_ms").asDoubleOrDefault(0.0).coerceNonNegativeFinite()

        val hasSysprompt = sysStatus != "not_applicable" && sysStatus != "none" && sysStatus != "not_attempted"
        val inferredStore = when {
            snapPropagated && hasSysprompt -> "session_disk+sysprompt"
            snapPropagated -> "session_disk"
            hasSysprompt -> "sysprompt_kvsnap"
            else -> "none"
        }

        val kvSnapshot = KvSnapshotDiagnostics(
            enabled = snapEnabled,
            propagated = snapPropagated,
            minTokens = snapMap?.get("min_tokens").asIntOrDefault(DEFAULT_KV_SNAPSHOT_MIN_TOKENS).coerceAtLeast(0),
            store = inferredStore,
            restoreStatus = snapMap?.get("restore_status").asEnumOrDefault("not_attempted"),
            restoredTokens = snapMap?.get("restored_tokens").asIntOrDefault(0).coerceAtLeast(0),
            restoreMs = snapMap?.get("restore_ms").asDoubleOrDefault(
                root["snapshot_restore_ms"].asDoubleOrDefault(0.0)
            ).coerceNonNegativeFinite(),
            saveStatus = snapMap?.get("save_status").asEnumOrDefault("not_attempted"),
            savedTokens = snapMap?.get("saved_tokens").asIntOrDefault(0).coerceAtLeast(0),
            saveMs = snapMap?.get("save_ms").asDoubleOrDefault(
                root["snapshot_save_ms"].asDoubleOrDefault(0.0)
            ).coerceNonNegativeFinite(),
            invalidation = snapMap?.get("invalidation").asEnumOrDefault("none"),
            storeHits = snapMap?.get("store_hits").asLongOrDefault(0L).coerceAtLeast(0L),
            storeMisses = snapMap?.get("store_misses").asLongOrDefault(0L).coerceAtLeast(0L),
            storeSaves = snapMap?.get("store_saves").asLongOrDefault(0L).coerceAtLeast(0L),
            storeEvictions = snapMap?.get("store_evictions").asLongOrDefault(0L).coerceAtLeast(0L),
            storeCorrupt = snapMap?.get("store_corrupt").asLongOrDefault(0L).coerceAtLeast(0L),
            syspromptStatus = sysStatus,
            syspromptTokens = sysTokens,
            syspromptLoadMs = sysLoadMs,
        )

        val cached = root["cached_tokens"].asIntOrDefault(0).coerceAtLeast(0)
        val eval = root["eval_tokens"].asIntOrDefault(0).coerceAtLeast(0)
        val rawTotal = root["prompt_tokens_total"].asIntOrDefault(0).coerceAtLeast(0)
        val total = maxOf(rawTotal, cached + eval)
        val prefillMs = root["prefill_ms"].asDoubleOrDefault(0.0).coerceNonNegativeFinite()
        val restoreMs = root["snapshot_restore_ms"].asDoubleOrDefault(kvSnapshot.restoreMs).coerceNonNegativeFinite()
        val visionMs = root["vision_encode_ms"].asDoubleOrDefault(0.0).coerceNonNegativeFinite()
        val evalMs = root["prompt_eval_ms"].asDoubleOrDefault(
            (prefillMs - restoreMs - visionMs).coerceAtLeast(0.0)
        ).coerceNonNegativeFinite()
        val ttftMs = root["ttft_ms"].asDoubleOrDefault(prefillMs).coerceNonNegativeFinite()

        return ServerRequestDiagnostics(
            promptTokensTotal = total,
            cachedTokens = cached,
            evalTokens = eval,
            predictedTokens = root["predicted_tokens"].asIntOrDefault(0).coerceAtLeast(0),
            prefillMs = prefillMs,
            promptEvalMs = evalMs,
            snapshotRestoreMs = restoreMs,
            snapshotSaveMs = root["snapshot_save_ms"].asDoubleOrDefault(kvSnapshot.saveMs).coerceNonNegativeFinite(),
            ttftMs = ttftMs,
            decodeMs = root["decode_ms"].asDoubleOrDefault(0.0).coerceNonNegativeFinite(),
            visionEncodeMs = visionMs,
            prefixCacheSource = root["prefix_cache_source"].asEnumOrDefault(if (cached > 0) "ram_slot" else "none"),
            kvUsedTokens = root["kv_used_tokens"].asIntOrDefault(0).coerceAtLeast(0),
            kvCapacityTokens = root["kv_capacity_tokens"].asIntOrDefault(0).coerceAtLeast(0),
            kvOverflow = root["kv_overflow"].asEnumOrDefault("none"),
            kvOffloadMode = root["kv_offload_mode"].asEnumOrDefault("resident"),
            cachePromptRequested = root["cache_prompt_requested"].asBooleanOrDefault(true),
            slotKvReused = root["slot_kv_reused"].asBooleanOrDefault(cached > 0),
            slotResetForced = root["slot_reset_forced"].asBooleanOrDefault(false),
            slotResetReason = root["slot_reset_reason"].asEnumOrDefault("none"),
            kvSnapshot = kvSnapshot,
            kvTypeK = root["kv_type_k"].asOptionalEnumOrNull(),
            kvTypeV = root["kv_type_v"].asOptionalEnumOrNull(),
            pressureTier = root["pressure_tier"].asIntOrDefault(0).coerceAtLeast(0),
            denseEog = root["dense_eog"] == true,
        )
    }

    fun assemble(
        requestSeq: Long,
        path: ExecutionPath,
        outcome: RequestOutcome,
        modelId: String,
        backend: String,
        serverDiag: ServerRequestDiagnostics?,
        fallbackPromptTotal: Int = 0,
        fallbackCachedTokens: Int = 0,
        fallbackEvalTokens: Int = 0,
        fallbackPrefillMs: Double = 0.0,
        fallbackDecodeTokens: Int = 0,
        fallbackDecodeMs: Double = 0.0,
        fallbackVisionMs: Double = 0.0,
        clientTtftMs: Double? = null,
        totalMs: Double = 0.0,
        contextLimit: Int = 0,
        truncationReason: TruncationReason = TruncationReason.NONE,
        kvSnapshotEnabledFallback: Boolean = false,
        lifecycle: LifecycleDelta = LifecycleDelta(),
    ): RequestDiagnostics {
        val cached = (serverDiag?.cachedTokens ?: fallbackCachedTokens).coerceAtLeast(0)
        val eval = (serverDiag?.evalTokens ?: fallbackEvalTokens).coerceAtLeast(0)
        val totalPrompt = maxOf(
            (serverDiag?.promptTokensTotal ?: fallbackPromptTotal).coerceAtLeast(0),
            cached + eval,
        )
        val prefillMs = (serverDiag?.prefillMs ?: fallbackPrefillMs).coerceNonNegativeFinite()
        val restoreMs = (serverDiag?.snapshotRestoreMs ?: 0.0).coerceNonNegativeFinite()
        val visionMs = (serverDiag?.visionEncodeMs ?: fallbackVisionMs).coerceNonNegativeFinite()
        val evalMs = (serverDiag?.promptEvalMs ?: (prefillMs - restoreMs - visionMs)).coerceNonNegativeFinite()
        val decodeTokens = (serverDiag?.predictedTokens ?: fallbackDecodeTokens).coerceAtLeast(0)
        val decodeMs = (serverDiag?.decodeMs ?: fallbackDecodeMs).coerceNonNegativeFinite()
        val resolvedTotalMs = totalMs.coerceNonNegativeFinite()
        val resolvedTtftMs = when {
            clientTtftMs != null && clientTtftMs.isFinite() && clientTtftMs > 0.0 -> clientTtftMs
            serverDiag != null && serverDiag.ttftMs > 0.0 -> serverDiag.ttftMs
            prefillMs > 0.0 -> prefillMs
            else -> resolvedTotalMs
        }.coerceNonNegativeFinite()

        val kvUsed = (serverDiag?.kvUsedTokens ?: (totalPrompt + decodeTokens)).coerceAtLeast(0)
        val kvCap = (serverDiag?.kvCapacityTokens?.takeIf { it > 0 } ?: contextLimit).coerceAtLeast(0)
        val kvOverflow = when {
            outcome == RequestOutcome.CONTEXT_OVERFLOW -> "exceed_context_error"
            serverDiag != null && serverDiag.kvOverflow != "none" -> serverDiag.kvOverflow
            truncationReason == TruncationReason.CONTEXT_LIMIT -> "context_limit_truncated"
            else -> "none"
        }

        val kvSnapshot = serverDiag?.kvSnapshot ?: KvSnapshotDiagnostics(
            enabled = kvSnapshotEnabledFallback,
            propagated = false,
            store = "none",
            restoreStatus = if (kvSnapshotEnabledFallback) "not_attempted" else "skip_disabled",
            saveStatus = if (kvSnapshotEnabledFallback) "not_attempted" else "skip_disabled",
        )

        return RequestDiagnostics(
            requestSeq = requestSeq.coerceAtLeast(0L),
            path = path,
            outcome = outcome,
            modelId = sanitizeToken(modelId, "unknown"),
            backend = sanitizeToken(backend, "unknown"),
            promptTokensTotal = totalPrompt,
            cachedTokens = cached,
            evalTokens = eval,
            prefillMs = prefillMs,
            promptEvalMs = evalMs,
            ttftMs = resolvedTtftMs,
            decodeTokens = decodeTokens,
            decodeMs = decodeMs,
            totalMs = resolvedTotalMs,
            visionEncodeMs = visionMs,
            prefixCacheSource = sanitizeToken(
                serverDiag?.prefixCacheSource ?: if (cached > 0) "ram_slot" else "none",
                "none",
            ),
            kvUsedTokens = kvUsed,
            kvCapacityTokens = kvCap,
            kvOverflow = sanitizeToken(kvOverflow, "none"),
            kvOffloadMode = sanitizeToken(serverDiag?.kvOffloadMode ?: "resident", "resident"),
            cachePromptRequested = serverDiag?.cachePromptRequested ?: true,
            truncationReason = truncationReason,
            slotKvReused = serverDiag?.slotKvReused ?: (cached > 0),
            slotResetForced = serverDiag?.slotResetForced ?: false,
            slotResetReason = sanitizeToken(serverDiag?.slotResetReason ?: "none", "none"),
            kvSnapshot = kvSnapshot,
            lifecycle = lifecycle,
            kvTypeK = serverDiag?.kvTypeK,
            kvTypeV = serverDiag?.kvTypeV,
            pressureTier = (serverDiag?.pressureTier ?: 0).coerceAtLeast(0),
        )
    }

    /** Formats the payload fields (without `[request]` prefix) for `RuntimeLogBuffer.log("request", ...)`. */
    fun formatRequestFields(d: RequestDiagnostics): String {
        val pfTps = d.prefillTokensPerSec?.let { format1(it) } ?: "na"
        val decTps = d.decodeTokensPerSec?.let { format1(it) } ?: "na"
        val raw = buildString(256) {
            append("seq=").append(d.requestSeq)
            append(" path=").append(d.path.wireValue)
            append(" outcome=").append(d.outcome.wireValue)
            append(" model=").append(sanitizeToken(d.modelId, "unknown"))
            append(" backend=").append(sanitizeToken(d.backend, "unknown"))
            append(" prompt_tokens=").append(d.promptTokensTotal)
            append(" cached_tokens=").append(d.cachedTokens)
            append(" eval_tokens=").append(d.evalTokens)
            append(" prefill_ms=").append(format1(d.prefillMs))
            append(" eval_ms=").append(format1(d.promptEvalMs))
            append(" restore_ms=").append(format1(d.kvSnapshot.restoreMs))
            if (d.visionEncodeMs > 0.0) {
                append(" vision_ms=").append(format1(d.visionEncodeMs))
            }
            append(" ttft_ms=").append(format1(d.ttftMs))
            append(" prefill_tps=").append(pfTps)
            append(" gen_tokens=").append(d.decodeTokens)
            append(" decode_ms=").append(format1(d.decodeMs))
            append(" decode_tps=").append(decTps)
            append(" total_ms=").append(format1(d.totalMs))
            append(" kv_used=").append(d.kvUsedTokens)
            append(" kv_cap=").append(d.kvCapacityTokens)
            append(" kv_overflow=").append(sanitizeToken(d.kvOverflow, "none"))
            append(" kv_mode=").append(sanitizeToken(d.kvOffloadMode, "resident"))
            append(" prefix_src=").append(sanitizeToken(d.prefixCacheSource, "none"))
            append(" cache_prompt=").append(if (d.cachePromptRequested) 1 else 0)
            append(" model_reloaded=").append(if (d.lifecycle.modelReloaded) 1 else 0)
            append(" ctx_reset=").append(if (d.lifecycle.contextReset) 1 else 0)
            append(" session_recreated=").append(if (d.lifecycle.sessionRecreated) 1 else 0)
            append(" pressure_evicted=").append(if (d.lifecycle.pressureEvicted) 1 else 0)
            append(" slot_reset=").append(if (d.slotResetForced) 1 else 0)
                .append('(').append(sanitizeToken(d.slotResetReason, "none")).append(')')
            if (d.lifecycle.lastLifecycleReason != "none") {
                append(" lifecycle_reason=").append(sanitizeToken(d.lifecycle.lastLifecycleReason, "none"))
            }
        }
        return DiagnosticReportBuilder.sanitizeDiagnosticText(raw)
    }

    /** Formats the payload fields (without `[kv-snapshot]` prefix) for `RuntimeLogBuffer.log("kv-snapshot", ...)`. */
    fun formatKvSnapshotFields(d: RequestDiagnostics): String {
        val s = d.kvSnapshot
        val raw = buildString(200) {
            append("seq=").append(d.requestSeq)
            append(" enabled=").append(if (s.enabled) 1 else 0)
            append(" propagated=").append(if (s.propagated) 1 else 0)
            append(" store=").append(sanitizeToken(s.store, "none"))
            append(" min_tokens=").append(s.minTokens)
            append(" restore=").append(sanitizeToken(s.restoreStatus, "not_attempted"))
            append(" restored_tokens=").append(s.restoredTokens)
            append(" restore_ms=").append(format1(s.restoreMs))
            append(" save=").append(sanitizeToken(s.saveStatus, "not_attempted"))
            append(" saved_tokens=").append(s.savedTokens)
            append(" save_ms=").append(format1(s.saveMs))
            append(" invalidation=").append(sanitizeToken(s.invalidation, "none"))
            append(" stats=h").append(s.storeHits)
                .append("/m").append(s.storeMisses)
                .append("/s").append(s.storeSaves)
                .append("/e").append(s.storeEvictions)
                .append("/c").append(s.storeCorrupt)
            if (s.syspromptStatus != "not_applicable") {
                append(" sysprompt=").append(sanitizeToken(s.syspromptStatus, "not_applicable"))
                if (s.syspromptTokens > 0 || s.syspromptLoadMs > 0.0) {
                    append('(').append(s.syspromptTokens).append("tok/")
                        .append(format1(s.syspromptLoadMs)).append("ms)")
                }
            }
        }
        return DiagnosticReportBuilder.sanitizeDiagnosticText(raw)
    }

    fun formatRequestLine(d: RequestDiagnostics): String = "[request] ${formatRequestFields(d)}"

    fun formatKvSnapshotLine(d: RequestDiagnostics): String = "[kv-snapshot] ${formatKvSnapshotFields(d)}"

    private fun format1(value: Double): String =
        String.format(Locale.US, "%.1f", value.coerceNonNegativeFinite())

    private fun Double.coerceNonNegativeFinite(): Double =
        if (this.isFinite() && this >= 0.0) this else 0.0

    private fun sanitizeToken(raw: String?, fallback: String): String {
        val redacted = DiagnosticReportBuilder.sanitizeDiagnosticText(raw.orEmpty())
        val cleaned = redacted.trim().replace(SAFE_TOKEN_REGEX, "_")
        return cleaned.ifEmpty { fallback }.take(64)
    }

    private fun Any?.asIntOrDefault(default: Int): Int = when (this) {
        is Number -> this.toInt()
        is String -> this.toIntOrNull() ?: default
        else -> default
    }

    private fun Any?.asLongOrDefault(default: Long): Long = when (this) {
        is Number -> this.toLong()
        is String -> this.toLongOrNull() ?: default
        else -> default
    }

    private fun Any?.asDoubleOrDefault(default: Double): Double = when (this) {
        is Number -> this.toDouble()
        is String -> this.toDoubleOrNull() ?: default
        else -> default
    }

    private fun Any?.asBooleanOrDefault(default: Boolean): Boolean = when (this) {
        is Boolean -> this
        is Number -> this.toInt() != 0
        is String -> when (this.trim().lowercase(Locale.US)) {
            "true", "1", "yes" -> true
            "false", "0", "no" -> false
            else -> default
        }
        else -> default
    }

    private fun Any?.asEnumOrDefault(default: String): String {
        val s = (this as? String)?.trim().orEmpty()
        return if (s.isEmpty()) default else sanitizeToken(s, default)
    }

    private fun Any?.asOptionalEnumOrNull(): String? {
        val s = (this as? String)?.trim().orEmpty()
        if (s.isEmpty()) return null
        val sanitized = sanitizeToken(s, "")
        return sanitized.ifEmpty { null }
    }
}
