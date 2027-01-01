package com.mobiinfer.demo

import android.util.Log
import com.mobiinfer.demo.diagnostics.ExecutionPath
import com.mobiinfer.demo.diagnostics.LifecycleDelta
import com.mobiinfer.demo.diagnostics.RequestDiagnostics
import com.mobiinfer.demo.diagnostics.RequestDiagnosticsFormatter
import com.mobiinfer.demo.diagnostics.RequestOutcome
import com.mobiinfer.demo.diagnostics.ServerRequestDiagnostics
import java.io.File
import java.util.concurrent.atomic.AtomicLong

/**
 * Pure parsers and helpers for [LlamaEngine] performance statistics,
 * KV snapshot stats, truncation metadata, video capability checks, and
 * backend descriptions.
 */
internal object LlamaPerformanceStatsParser {

    private const val BENCHMARK_RUNTIME_JSON_MAX_BYTES = 256L * 1024L

    fun parseVisionEncodingMs(
        serverMetrics: ServerFirstChatBridge.TurnPerformanceMetrics?,
        nativeValues: DoubleArray?,
    ): Long? {
        serverMetrics?.let { return it.visionEncodeMs?.toLong() }
        return nativeValues?.getOrNull(4)?.takeIf { it.isFinite() && it >= 0.0 }?.toLong()
    }

    fun parseNativeStats(
        serverMetrics: ServerFirstChatBridge.TurnPerformanceMetrics?,
        nativeValues: DoubleArray?,
        loadedContextSize: Int = 0,
    ): LlamaEngine.NativePerformanceStats {
        serverMetrics?.let { m ->
            return LlamaEngine.NativePerformanceStats(
                prefillMs = m.prefillMs,
                prefillTokens = m.prefillTokens,
                decodeMs = m.decodeMs,
                decodeTokens = m.decodeTokens,
                contextUsedTokens = m.totalContextTokens.coerceAtLeast(0),
                contextLimitTokens = m.contextLimit.takeIf { it > 0 } ?: loadedContextSize.coerceAtLeast(0),
            )
        }
        if (nativeValues == null || nativeValues.size < 4) {
            return LlamaEngine.NativePerformanceStats(0.0, 0, 0.0, 0, 0, loadedContextSize.coerceAtLeast(0))
        }
        val prefillTok = nativeValues[1].takeIf { it.isFinite() && it >= 0.0 }?.toInt() ?: 0
        val decodeTok = nativeValues[3].takeIf { it.isFinite() && it >= 0.0 }?.toInt() ?: 0
        return LlamaEngine.NativePerformanceStats(
            prefillMs = nativeValues[0].takeIf { it.isFinite() && it >= 0.0 } ?: 0.0,
            prefillTokens = prefillTok,
            decodeMs = nativeValues[2].takeIf { it.isFinite() && it >= 0.0 } ?: 0.0,
            decodeTokens = decodeTok,
            contextUsedTokens = prefillTok + decodeTok,
            contextLimitTokens = loadedContextSize.coerceAtLeast(0),
        )
    }

    fun parsePerformanceRates(
        serverMetrics: ServerFirstChatBridge.TurnPerformanceMetrics?,
        nativeValues: DoubleArray?,
    ): Pair<Double?, Double?> {
        serverMetrics?.let { m ->
            return m.prefillRate to m.decodeRate
        }
        if (nativeValues == null || nativeValues.size < 4) return null to null
        val prefillMs = nativeValues[0]
        val prefillTokens = nativeValues[1]
        val decodeMs = nativeValues[2]
        val decodeTokens = nativeValues[3]
        val prefillRate = if (prefillMs > 0.0 && prefillTokens > 0.0) prefillTokens * 1000.0 / prefillMs else null
        val decodeRate = if (decodeMs > 0.0 && decodeTokens > 0.0) decodeTokens * 1000.0 / decodeMs else null
        return prefillRate to decodeRate
    }

    fun buildTruncationInfo(
        serverMetrics: ServerFirstChatBridge.TurnPerformanceMetrics?,
        wasNativeTruncated: Boolean,
        nativeStats: DoubleArray?,
        loadedContextSize: Int,
    ): ContextTruncationInfo {
        serverMetrics?.let { m ->
            return ContextTruncationInfo(
                reason = m.truncationReason,
                usedTokens = m.totalContextTokens,
                contextLimit = m.contextLimit.takeIf { it > 0 } ?: loadedContextSize,
            )
        }
        if (!wasNativeTruncated) {
            return ContextTruncationInfo(TruncationReason.NONE)
        }
        val usedTokens = if (nativeStats != null && nativeStats.size >= 4) {
            val prefill = nativeStats[1].takeIf { it.isFinite() }?.toInt()?.coerceAtLeast(0) ?: 0
            val decode = nativeStats[3].takeIf { it.isFinite() }?.toInt()?.coerceAtLeast(0) ?: 0
            prefill + decode
        } else {
            0
        }
        return ContextTruncationInfo(
            reason = TruncationReason.CONTEXT_LIMIT,
            usedTokens = usedTokens,
            contextLimit = loadedContextSize,
        )
    }

    fun parseKvSnapshotStats(raw: LongArray?): ModelPrefsStore.KvSnapshotStats {
        if (raw != null && raw.size >= 4) {
            return ModelPrefsStore.KvSnapshotStats(
                totalBytes = raw[0].coerceAtLeast(0L),
                maxBytes = raw[1].coerceAtLeast(1L),
                entryCount = raw[2].coerceAtLeast(0L).toInt(),
                maxEntries = raw[3].coerceAtLeast(1L).toInt(),
            )
        }
        return ModelPrefsStore.KvSnapshotStats(
            totalBytes = 0L,
            maxBytes = ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_BYTES,
            entryCount = 0,
            maxEntries = ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_ENTRIES,
        )
    }

    fun isVideoUnderstandingVersion(minicpmvVersion: Int): Boolean =
        minicpmvVersion == 46 || minicpmvVersion == 460 || minicpmvVersion == 461 || minicpmvVersion == 55

    fun formatBackendDescription(
        probedDesc: String,
        probeCrashedFallback: Boolean,
        fallbackNote: String,
    ): String {
        if (!probeCrashedFallback) return probedDesc
        return if (probedDesc.isNotBlank()) "$fallbackNote ($probedDesc)" else fallbackNote
    }

    fun hasBenchmarkRuntimeJson(modelPath: String): Boolean {
        val modelDir = File(modelPath).parentFile ?: return false
        val rtFile = File(modelDir, "runtime.json")
        if (!rtFile.isFile || !rtFile.canRead() || rtFile.length() > BENCHMARK_RUNTIME_JSON_MAX_BYTES) {
            return false
        }
        return try {
            ServerFirstChatBridge.hasBenchmarkRuntimeOverrideKeys(rtFile.readText(Charsets.UTF_8))
        } catch (_: Exception) {
            false
        }
    }
}

/**
 * Thread-safe bounded ring buffer and formatter sink for per-request
 * inference diagnostics recorded by [LlamaEngine].
 */
internal class LlamaRequestDiagnosticsStore(
    private val maxLines: Int = DEFAULT_MAX_RECENT_LINES,
    private val sink: (reqFields: String, snapFields: String, reqLine: String, snapLine: String) -> Unit = { reqFields, snapFields, reqLine, snapLine ->
        RuntimeLogBuffer.log("request", reqFields)
        RuntimeLogBuffer.log("kv-snapshot", snapFields)
        Log.i(TAG, reqLine)
        Log.i(TAG, snapLine)
        DebugLogBridge.dump("request-diag", "$reqLine\n$snapLine")
    },
) {
    private val seq = AtomicLong(0L)
    private val lock = Any()
    private val recentLines = ArrayDeque<String>()

    @Volatile
    private var lastDiag: RequestDiagnostics? = null

    fun nextSequence(): Long = seq.incrementAndGet()

    fun lastDiagnostics(): RequestDiagnostics? = lastDiag

    fun recentSnapshot(): List<String> = synchronized(lock) {
        recentLines.toList()
    }

    fun record(diag: RequestDiagnostics) {
        lastDiag = diag
        val reqFields = RequestDiagnosticsFormatter.formatRequestFields(diag)
        val snapFields = RequestDiagnosticsFormatter.formatKvSnapshotFields(diag)
        val reqLine = "[request] $reqFields"
        val snapLine = "[kv-snapshot] $snapFields"
        sink(reqFields, snapFields, reqLine, snapLine)
        synchronized(lock) {
            recentLines.addLast(reqLine)
            recentLines.addLast(snapLine)
            while (recentLines.size > maxLines) {
                recentLines.removeFirst()
            }
        }
    }

    fun recordTurn(
        requestSeq: Long,
        path: ExecutionPath,
        outcome: RequestOutcome,
        modelId: String,
        backend: String,
        reqStartNs: Long,
        firstTokenNs: Long,
        contextLimit: Int,
        kvSnapshotEnabledFallback: Boolean,
        lifecycle: LifecycleDelta,
        serverDiag: ServerRequestDiagnostics? = null,
        fallbackPromptTotal: Int = 0,
        fallbackCachedTokens: Int = 0,
        fallbackEvalTokens: Int = 0,
        fallbackPrefillMs: Double = 0.0,
        fallbackDecodeTokens: Int = 0,
        fallbackDecodeMs: Double = 0.0,
        fallbackVisionMs: Double = 0.0,
        truncationReason: TruncationReason = TruncationReason.NONE,
        nowNs: Long = System.nanoTime(),
    ) {
        val totalMs = ((nowNs - reqStartNs).coerceAtLeast(0L)) / 1_000_000.0
        val clientTtftMs = if (firstTokenNs > 0L) {
            ((firstTokenNs - reqStartNs).coerceAtLeast(0L)) / 1_000_000.0
        } else {
            null
        }
        record(
            RequestDiagnosticsFormatter.assemble(
                requestSeq = requestSeq,
                path = path,
                outcome = outcome,
                modelId = modelId,
                backend = backend,
                serverDiag = serverDiag,
                fallbackPromptTotal = fallbackPromptTotal,
                fallbackCachedTokens = fallbackCachedTokens,
                fallbackEvalTokens = fallbackEvalTokens,
                fallbackPrefillMs = fallbackPrefillMs,
                fallbackDecodeTokens = fallbackDecodeTokens,
                fallbackDecodeMs = fallbackDecodeMs,
                fallbackVisionMs = fallbackVisionMs,
                clientTtftMs = clientTtftMs,
                totalMs = totalMs,
                contextLimit = contextLimit,
                truncationReason = truncationReason,
                kvSnapshotEnabledFallback = kvSnapshotEnabledFallback,
                lifecycle = lifecycle,
            )
        )
    }

    companion object {
        // 16 turns x ([request] + [kv-snapshot])
        const val DEFAULT_MAX_RECENT_LINES = 32
        private const val TAG = "LlamaEngine"
    }
}
