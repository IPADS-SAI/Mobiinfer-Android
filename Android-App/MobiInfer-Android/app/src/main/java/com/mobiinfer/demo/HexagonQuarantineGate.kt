package com.mobiinfer.demo

import java.util.Locale

/**
 * Process-scoped in-memory admission gate for Hexagon permanent `rpcmem`
 * quarantine.
 *
 * When a fatal Hexagon DSP error (such as `0x27`) prevents `htp_iface_close`
 * from confirming unmaps, the native backend intentionally retains the
 * unconfirmed ION/DMA-BUF allocations rather than risking DSP DMA UAF. Those
 * bytes remain pinned in this process until process exit. Reloading another
 * large model in the same process stacks gigabytes on top of the leaked memory
 * and triggers an Android `lmkd` `LOW_MEMORY` kill.
 *
 * Hard invariant:
 * - Strictly reflects the current process's native `rpcmem` quarantine ledger.
 * - Zero filesystem, `Context`, or `SharedPreferences` dependencies; NEVER
 *   reads, writes, or mutates persistent `no_backup/capability/tier0.json` or
 *   `tier1.json`.
 */
object HexagonQuarantineGate {

    /**
     * Mirrors `GGML_HEXAGON_RPCMEM_QUARANTINE_RELOAD_THRESHOLD_BYTES` (64 MiB).
     * Permanent `rpcmem` leaks at or above this size reject in-process reloads
     * and guide the user to restart the app cleanly.
     */
    const val DEFAULT_BLOCK_THRESHOLD_BYTES: Long = 64L * 1024L * 1024L

    /** Native `LlamaEngine.load()` return code emitted by the JNI backstop. */
    const val NATIVE_LOAD_CODE_QUARANTINE_BLOCKED: Int = 5

    private const val ONE_MIB_BYTES: Double = 1024.0 * 1024.0
    private const val ONE_GIB_BYTES: Long = 1024L * 1024L * 1024L
    private const val ONE_GIB_BYTES_DOUBLE: Double = 1024.0 * 1024.0 * 1024.0

    data class Snapshot(
        val quarantinedBytes: Long,
        val quarantinedCount: Long,
        val unrecoverable: Boolean,
        val bytesUnknown: Boolean = false,
    ) {
        companion object {
            val CLEAN = Snapshot(
                quarantinedBytes = 0L,
                quarantinedCount = 0L,
                unrecoverable = false,
                bytesUnknown = false,
            )
        }
    }

    data class AdmissionDecision(
        val allowed: Boolean,
        val snapshot: Snapshot,
        val thresholdBytes: Long,
    ) {
        val blocked: Boolean
            get() = !allowed
    }

    class ReloadBlockedException(
        val snapshot: Snapshot,
        val thresholdBytes: Long,
    ) : RuntimeException(formatDiagnosticMessage(snapshot, thresholdBytes)) {

        fun formatDetail(): String = message ?: formatDiagnosticMessage(snapshot, thresholdBytes)
    }

    /**
     * Decodes and pre-validates the 3-element `[bytes, count, unrecoverable]`
     * array returned by [nativeQueryHexagonRpcmemQuarantine].
     *
     * Defensive pre-validation:
     * - Null or short arrays degrade cleanly to [Snapshot.CLEAN].
     * - Negative byte/count readings paired with `unrecoverable == 0` sanitize
     *   to [Snapshot.CLEAN].
     * - Negative byte readings paired with `unrecoverable != 0` mark
     *   `bytesUnknown = true` so reload admission fails closed instead of
     *   treating corrupted negative telemetry as below threshold.
     */
    fun decodeNativeSnapshot(raw: LongArray?): Snapshot {
        if (raw == null || raw.size < 3) {
            return Snapshot.CLEAN
        }
        val rawBytes = raw[0]
        val rawCount = raw[1]
        val rawUnrecoverable = raw[2] != 0L
        if (!rawUnrecoverable && rawBytes <= 0L && rawCount <= 0L) {
            return Snapshot.CLEAN
        }
        val bytesCorrupted = rawBytes < 0L
        val safeBytes = if (bytesCorrupted) 0L else rawBytes
        val safeCount = rawCount.coerceAtLeast(0L)
        val unrecoverable = rawUnrecoverable || safeBytes > 0L || safeCount > 0L
        val bytesUnknown = unrecoverable && (bytesCorrupted || (safeBytes == 0L && safeCount == 0L))
        return Snapshot(
            quarantinedBytes = safeBytes,
            quarantinedCount = safeCount,
            unrecoverable = unrecoverable,
            bytesUnknown = bytesUnknown,
        )
    }

    fun evaluateReloadAdmission(
        snapshot: Snapshot,
        thresholdBytes: Long = DEFAULT_BLOCK_THRESHOLD_BYTES,
    ): AdmissionDecision {
        val effectiveThreshold = thresholdBytes.coerceAtLeast(1L)
        val blocked = if (!snapshot.unrecoverable &&
            snapshot.quarantinedBytes <= 0L &&
            snapshot.quarantinedCount <= 0L &&
            !snapshot.bytesUnknown
        ) {
            false
        } else {
            snapshot.bytesUnknown ||
                snapshot.quarantinedBytes >= effectiveThreshold ||
                (snapshot.unrecoverable && snapshot.quarantinedBytes <= 0L && snapshot.quarantinedCount <= 0L)
        }
        return AdmissionDecision(
            allowed = !blocked,
            snapshot = snapshot,
            thresholdBytes = effectiveThreshold,
        )
    }

    fun queryNativeSnapshot(settleQuiescentFatal: Boolean = false): Snapshot {
        val raw = try {
            nativeQueryHexagonRpcmemQuarantine(settleQuiescentFatal)
        } catch (_: UnsatisfiedLinkError) {
            return Snapshot.CLEAN
        }
        return decodeNativeSnapshot(raw)
    }

    fun requireReloadAllowed(
        settleQuiescentFatal: Boolean = true,
        thresholdBytes: Long = DEFAULT_BLOCK_THRESHOLD_BYTES,
        snapshotProvider: (Boolean) -> Snapshot = ::queryNativeSnapshot,
    ): AdmissionDecision {
        val snapshot = snapshotProvider(settleQuiescentFatal)
        val decision = evaluateReloadAdmission(snapshot, thresholdBytes)
        if (decision.blocked) {
            throw ReloadBlockedException(decision.snapshot, decision.thresholdBytes)
        }
        return decision
    }

    internal fun resolveBlockedException(
        error: Throwable,
        thresholdBytes: Long = DEFAULT_BLOCK_THRESHOLD_BYTES,
        snapshotProvider: (Boolean) -> Snapshot = ::queryNativeSnapshot,
    ): ReloadBlockedException? {
        if (error is ReloadBlockedException) {
            return error
        }
        val appError = AppErrorFormatter.findAppError(error)
        if (appError == AppError.NativeLoadFailed(AppError.LoadStage.MODEL, NATIVE_LOAD_CODE_QUARANTINE_BLOCKED)) {
            val decision = evaluateReloadAdmission(snapshotProvider(false), thresholdBytes)
            if (decision.blocked) {
                return ReloadBlockedException(decision.snapshot, decision.thresholdBytes)
            }
        }
        return null
    }

    internal fun formatByteAmount(bytes: Long): String {
        val safe = bytes.coerceAtLeast(0L)
        return if (safe >= ONE_GIB_BYTES) {
            String.format(Locale.US, "%.2f GiB", safe.toDouble() / ONE_GIB_BYTES_DOUBLE)
        } else {
            String.format(Locale.US, "%.1f MiB", safe.toDouble() / ONE_MIB_BYTES)
        }
    }

    internal fun formatDiagnosticMessage(snapshot: Snapshot, thresholdBytes: Long): String {
        val thresholdText = formatByteAmount(thresholdBytes.coerceAtLeast(1L))
        return if (snapshot.quarantinedBytes > 0L && !snapshot.bytesUnknown) {
            val sizeText = formatByteAmount(snapshot.quarantinedBytes)
            "Hexagon NPU permanently quarantined $sizeText (${snapshot.quarantinedCount} block(s); " +
                "gate threshold $thresholdText) of shared memory in this process after a fatal DSP error. " +
                "Reloading a model in the same process risks an out-of-memory kill. " +
                "Restart the app before loading another model."
        } else {
            "Hexagon NPU entered an unrecoverable shared-memory quarantine state after a fatal DSP error. " +
                "Reloading a model in the same process risks an out-of-memory kill. " +
                "Restart the app before loading another model."
        }
    }

    @JvmStatic
    private external fun nativeQueryHexagonRpcmemQuarantine(settleQuiescentFatal: Boolean): LongArray?
}
