package com.mobiinfer.demo

import java.util.Locale

/**
 * Thread-safe, session-scoped runtime backend quarantine registry.
 *
 * Tracks transient runtime faults (such as Hexagon DSP `0xc` fatal timeout,
 * DMA-BUF OOM, or Vulkan `VK_ERROR_DEVICE_LOST`) for the current process
 * session so engines can isolate a failing backend without rebooting.
 *
 * Hard invariant:
 * - Quarantine state lives strictly in process memory for the current session.
 * - This class has ZERO filesystem, Context, or SharedPreferences dependencies
 *   and NEVER writes to or mutates persistent capability cache files
 *   (`no_backup/capability/tier0.json` / `tier1.json`).
 */
class RuntimeBackendQuarantine(
    private val clockMs: () -> Long = { System.currentTimeMillis() },
) {
    enum class Backend(val wireName: String) {
        HEXAGON("HEXAGON"),
        VULKAN("VULKAN"),
        IMAGE_HEXAGON("IMAGE_HEXAGON");

        companion object {
            fun fromWire(raw: String?): Backend? =
                entries.firstOrNull { it.wireName.equals(raw?.trim(), ignoreCase = true) }
        }
    }

    object ReasonCodes {
        const val DSP_FATAL_TIMEOUT_0XC = "dsp_fatal_timeout_0xc"
        const val DMABUF_OOM = "dmabuf_oom"
        const val VULKAN_DEVICE_LOST = "vulkan_device_lost"
        const val FASTRPC_DISCONNECT = "fastrpc_disconnect"
        const val IMAGE_HTP_INIT_FAILED = "image_htp_init_failed"
        const val UNEXPECTED_NATIVE_ERROR = "unexpected_native_error"
    }

    data class QuarantineRecord(
        val backend: Backend,
        val reasonCode: String,
        val recordedAtMs: Long,
        val expiresAtMs: Long?,
        val occurrenceCount: Int,
    ) {
        fun isActiveAt(nowMs: Long): Boolean = expiresAtMs == null || nowMs < expiresAtMs

        fun remainingMs(nowMs: Long): Long? =
            expiresAtMs?.let { (it - nowMs).coerceAtLeast(0L) }
    }

    private val lock = Any()
    private val records = LinkedHashMap<Backend, QuarantineRecord>()

    /**
     * Places [backend] under session quarantine with a sanitized [reasonCode].
     *
     * @param durationMs positive duration in milliseconds for a bounded quarantine
     *   window, or `null` / `<= 0` for a full-session quarantine until cleared or
     *   process restart.
     */
    fun quarantine(
        backend: Backend,
        reasonCode: String,
        durationMs: Long? = null,
    ): QuarantineRecord {
        val cleanReason = sanitizeReasonCode(reasonCode)
        val now = clockMs()
        val expiresAt: Long? = if (durationMs != null && durationMs > 0L) {
            if (Long.MAX_VALUE - now < durationMs) Long.MAX_VALUE else now + durationMs
        } else {
            null
        }
        return synchronized(lock) {
            evictExpiredLocked(now)
            val prev = records[backend]
            val nextCount = if (prev != null) prev.occurrenceCount + 1 else 1
            val record = QuarantineRecord(
                backend = backend,
                reasonCode = cleanReason,
                recordedAtMs = now,
                expiresAtMs = expiresAt,
                occurrenceCount = nextCount,
            )
            records[backend] = record
            record
        }
    }

    // Only the native bridge's fixed signal counts. Missing weights, cancellation,
    // invalid settings and generic model failures never disable a healthy backend.
    fun recordImageInitFailure(code: String) {
        if (code == ReasonCodes.IMAGE_HTP_INIT_FAILED) {
            quarantine(Backend.IMAGE_HEXAGON, code)
        }
    }

    fun isQuarantined(backend: Backend): Boolean {
        val now = clockMs()
        return synchronized(lock) {
            evictExpiredLocked(now)
            records.containsKey(backend)
        }
    }

    fun activeRecord(backend: Backend): QuarantineRecord? {
        val now = clockMs()
        return synchronized(lock) {
            evictExpiredLocked(now)
            records[backend]
        }
    }

    fun activeRecords(): Map<Backend, QuarantineRecord> {
        val now = clockMs()
        return synchronized(lock) {
            evictExpiredLocked(now)
            val snapshot = LinkedHashMap<Backend, QuarantineRecord>()
            for (backend in Backend.entries) {
                records[backend]?.let { snapshot[backend] = it }
            }
            snapshot
        }
    }

    fun clear(backend: Backend): Boolean = synchronized(lock) {
        records.remove(backend) != null
    }

    internal fun clearIfUnchanged(record: QuarantineRecord): Boolean = synchronized(lock) {
        if (records[record.backend] !== record) return@synchronized false
        records.remove(record.backend)
        true
    }

    fun clearAll() = synchronized(lock) {
        records.clear()
    }

    fun isEmpty(): Boolean = activeRecords().isEmpty()

    /**
     * Converts active quarantine entries into `IMAGEGEN_CAP_FLAG_*_QUARANTINED`
     * bitflags suitable for `imagegen_capability_config_v1.flags`.
     */
    fun toImageGenCapabilityFlags(): Int {
        val active = activeRecords()
        var mask = VmemTier.FLAG_NONE
        if (Backend.HEXAGON in active || Backend.IMAGE_HEXAGON in active) {
            mask = mask or VmemTier.FLAG_HEXAGON_QUARANTINED
        }
        if (Backend.VULKAN in active) mask = mask or VmemTier.FLAG_VULKAN_QUARANTINED
        return mask
    }

    /**
     * Formats a compact, strictly sanitized single-line quarantine summary for
     * diagnostic and crash report headers. Never emits paths, serials, or secrets.
     */
    fun formatSanitizedSummary(): String {
        val now = clockMs()
        val active = synchronized(lock) {
            evictExpiredLocked(now)
            Backend.entries.mapNotNull { records[it] }
        }
        if (active.isEmpty()) return "none"
        return active.joinToString("; ") { rec ->
            val ttlPart = rec.remainingMs(now)?.let { remMs ->
                val secs = ((remMs + 999L) / 1000L).coerceAtLeast(1L)
                "${secs}s"
            } ?: "session"
            "${rec.backend.wireName}(${rec.reasonCode},hits=${rec.occurrenceCount},ttl=$ttlPart)"
        }
    }

    private fun evictExpiredLocked(nowMs: Long) {
        val it = records.entries.iterator()
        while (it.hasNext()) {
            val entry = it.next()
            if (!entry.value.isActiveAt(nowMs)) {
                it.remove()
            }
        }
    }

    companion object {
        private const val MAX_REASON_LEN = 64
        private val INVALID_REASON_CHARS = Regex("[^a-z0-9_.-]+")

        /** Process-scoped session quarantine registry shared by runtime consumers. */
        val shared: RuntimeBackendQuarantine = RuntimeBackendQuarantine()

        internal fun sanitizeReasonCode(raw: String?): String {
            if (raw.isNullOrBlank()) return "unknown_runtime_fault"
            val redacted = DiagnosticReportBuilder.sanitizeDiagnosticText(raw)
                .lowercase(Locale.US)
                .replace("<redacted-path>", "redacted")
                .replace("<redacted-uri>", "redacted")
                .replace("<redacted-ip>", "redacted")
                .replace("[redacted]", "redacted")
            val token = INVALID_REASON_CHARS.replace(redacted, "_")
                .trim('_', '.', '-')
                .take(MAX_REASON_LEN)
            return token.ifEmpty { "unknown_runtime_fault" }
        }
    }
}
