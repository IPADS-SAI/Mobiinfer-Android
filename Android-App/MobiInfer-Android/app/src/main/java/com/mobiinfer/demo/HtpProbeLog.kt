package com.mobiinfer.demo

import java.io.File

internal data class HtpInitDecision(
    val allowHtp: Boolean,
    val probePath: String,
    val crashedFallback: Boolean,
)

/**
 * JNI creates [pending] around HTP backend initialization and HTP0 session probing,
 * then renames it to `htp-probe.pending.done` on normal return. If the process crashes
 * natively inside `libcdsprpc.so`, [pending] remains on disk so the next launch can
 * bypass HTP (falling back safely to Vulkan GPU / CPU) while preserving the trace for
 * diagnostics export and crash reporting.
 */
internal class HtpProbeLog(dir: File, private val buildStamp: Long = 0L) {
    val pending = File(dir, "htp-probe.pending")
    private val completed = File(dir, pending.name + ".done")
    private val attempted = File(dir, "htp-probe.attempted.stamp")

    fun hasInterruptedProbe(): Boolean = pending.isFile

    fun shouldDefer(mediaTek: Boolean): Boolean {
        if (mediaTek) return false
        if (!pending.isFile) return false
        val prev = runCatching { attempted.takeIf { it.isFile }?.readText()?.trim() }.getOrNull()
        return prev == null || prev == buildStamp.toString()
    }

    fun markAttempt() {
        runCatching { attempted.writeText(buildStamp.toString()) }
    }

    /**
     * Resolves the startup HTP probe decision without mutating on-disk markers.
     * When a previous probe crashed ([pending] still exists on a non-MediaTek device),
     * startup disables HTP (`allowHtp = false`, `probePath = ""`) so `libcdsprpc.so` is
     * never touched and [pending] remains intact for diagnostics/crash upload.
     */
    fun resolveInitDecision(mediaTek: Boolean): HtpInitDecision {
        if (mediaTek) {
            return HtpInitDecision(allowHtp = false, probePath = "", crashedFallback = false)
        }
        if (shouldDefer(mediaTek = false)) {
            return HtpInitDecision(allowHtp = false, probePath = "", crashedFallback = true)
        }
        markAttempt()
        return HtpInitDecision(
            allowHtp = true,
            probePath = pending.absolutePath,
            crashedFallback = false,
        )
    }

    /**
     * Explicitly removes the interrupted-probe marker so a future launch (e.g. after a
     * user-initiated retry/reset action) will probe HTP again. Fallback startup never
     * calls this automatically so the crash trace stays intact for diagnostics export.
     */
    fun clearInterruptedMarker(): Boolean = runCatching {
        pending.isFile && pending.delete()
    }.getOrDefault(false)

    fun report(): String = runCatching {
        val interrupted = pending.isFile
        val file = if (interrupted) pending else completed
        if (!file.isFile) return ""
        val trace = file.bufferedReader().use { reader ->
            val buf = CharArray(8192)
            String(buf, 0, reader.read(buf).coerceAtLeast(0))
        }
        val state = if (interrupted) "pending or interrupted" else "completed"
        "HTP probe ($state, timestampMs=${file.lastModified()})\n$trace\n"
    }.getOrDefault("")
}
