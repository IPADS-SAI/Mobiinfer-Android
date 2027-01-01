package com.mobiinfer.demo.diagnostics

import com.mobiinfer.demo.TruncationReason

enum class ExecutionPath(val wireValue: String) {
    SERVER_FIRST("server_first"),
    LEGACY_MOE_JNI("legacy_moe_jni"),
    DENSE_JNI("dense_jni"),
    UNKNOWN("unknown"),
}

enum class RequestOutcome(val wireValue: String) {
    OK("ok"),
    CANCELLED("cancelled"),
    CONTEXT_OVERFLOW("context_overflow"),
    ERROR("error"),
}

const val DEFAULT_KV_SNAPSHOT_MIN_TOKENS: Int = 4096

data class KvSnapshotDiagnostics(
    val enabled: Boolean = false,
    val propagated: Boolean = false,
    val minTokens: Int = DEFAULT_KV_SNAPSHOT_MIN_TOKENS,
    val store: String = "none",
    val restoreStatus: String = "not_attempted",
    val restoredTokens: Int = 0,
    val restoreMs: Double = 0.0,
    val saveStatus: String = "not_attempted",
    val savedTokens: Int = 0,
    val saveMs: Double = 0.0,
    val invalidation: String = "none",
    val storeHits: Long = 0L,
    val storeMisses: Long = 0L,
    val storeSaves: Long = 0L,
    val storeEvictions: Long = 0L,
    val storeCorrupt: Long = 0L,
    val syspromptStatus: String = "not_applicable",
    val syspromptTokens: Int = 0,
    val syspromptLoadMs: Double = 0.0,
)

data class LifecycleDelta(
    val modelReloaded: Boolean = false,
    val contextReset: Boolean = false,
    val sessionRecreated: Boolean = false,
    val pressureEvicted: Boolean = false,
    val modelLoadGen: Long = 0L,
    val contextResetGen: Long = 0L,
    val sessionGen: Long = 0L,
    val lastLifecycleReason: String = "none",
)

/**
 * Authoritative per-request diagnostics parsed either from embedded server
 * `mobi_diagnostics` JSON (Server-First HTTP) or from
 * `LlamaEngine.nativeReadLastRequestDiagnostics()` (Legacy MoE JNI / Dense JNI).
 */
data class ServerRequestDiagnostics(
    val promptTokensTotal: Int = 0,
    val cachedTokens: Int = 0,
    val evalTokens: Int = 0,
    val predictedTokens: Int = 0,
    val prefillMs: Double = 0.0,
    val promptEvalMs: Double = 0.0,
    val snapshotRestoreMs: Double = 0.0,
    val snapshotSaveMs: Double = 0.0,
    val ttftMs: Double = 0.0,
    val decodeMs: Double = 0.0,
    val visionEncodeMs: Double = 0.0,
    val prefixCacheSource: String = "none",
    val kvUsedTokens: Int = 0,
    val kvCapacityTokens: Int = 0,
    val kvOverflow: String = "none",
    val kvOffloadMode: String = "resident",
    val cachePromptRequested: Boolean = true,
    val slotKvReused: Boolean = false,
    val slotResetForced: Boolean = false,
    val slotResetReason: String = "none",
    val kvSnapshot: KvSnapshotDiagnostics = KvSnapshotDiagnostics(),
    val kvTypeK: String? = null,
    val kvTypeV: String? = null,
    val pressureTier: Int = 0,
    val denseEog: Boolean = false,
)

/**
 * Privacy-safe, unified per-request diagnostic record covering all execution paths.
 * Strictly excludes user prompts, assistant outputs, and local filesystem paths.
 */
data class RequestDiagnostics(
    val requestSeq: Long,
    val path: ExecutionPath,
    val outcome: RequestOutcome,
    val modelId: String,
    val backend: String,
    val promptTokensTotal: Int,
    val cachedTokens: Int,
    val evalTokens: Int,
    val prefillMs: Double,
    val promptEvalMs: Double,
    val ttftMs: Double,
    val decodeTokens: Int,
    val decodeMs: Double,
    val totalMs: Double,
    val visionEncodeMs: Double = 0.0,
    val prefixCacheSource: String = "none",
    val kvUsedTokens: Int = 0,
    val kvCapacityTokens: Int = 0,
    val kvOverflow: String = "none",
    val kvOffloadMode: String = "resident",
    val cachePromptRequested: Boolean = true,
    val truncationReason: TruncationReason = TruncationReason.NONE,
    val slotKvReused: Boolean = false,
    val slotResetForced: Boolean = false,
    val slotResetReason: String = "none",
    val kvSnapshot: KvSnapshotDiagnostics = KvSnapshotDiagnostics(),
    val lifecycle: LifecycleDelta = LifecycleDelta(),
    val kvTypeK: String? = null,
    val kvTypeV: String? = null,
    val pressureTier: Int = 0,
) {
    /**
     * Exact formula matching UI `Prefill tok/s` (`eval_tokens * 1000.0 / prefill_ms`).
     * Uses only newly evaluated tokens (`evalTokens`), never inflating by `cachedTokens`.
     */
    val prefillTokensPerSec: Double?
        get() = if (prefillMs > 0.0 && evalTokens > 0) evalTokens * 1000.0 / prefillMs else null

    val decodeTokensPerSec: Double?
        get() = if (decodeMs > 0.0 && decodeTokens > 0) decodeTokens * 1000.0 / decodeMs else null
}
