package com.mobiinfer.demo.diagnostics

/**
 * Thread-safe monotonic lifecycle ledger tracking whether model reload,
 * context reset, conversation/session recreation, or memory-pressure KV
 * eviction occurred between two consecutive inference requests.
 */
class SessionLifecycleTracker {
    companion object {
        // Mirrors `enum llama_kv_offload_mode` in include/llama.h:
        //   0 = NONE (resident), 1 = STREAMING (lossless flash streaming), 2 = IDLE_EVICT (KV evicted).
        const val KV_OFFLOAD_MODE_NONE: Long = 0L
        const val KV_OFFLOAD_MODE_STREAMING: Long = 1L
        const val KV_OFFLOAD_MODE_IDLE_EVICT: Long = 2L
    }

    private val lock = Any()

    private var modelLoadGen: Long = 0L
    private var contextResetGen: Long = 0L
    private var sessionGen: Long = 0L
    private var lastLoadedModelId: String? = null
    private var sawUnload: Boolean = false
    private var lastLegacyIdleOffloadedBytes: Long = 0L

    private var modelReloadedSinceLast: Boolean = false
    private var contextResetSinceLast: Boolean = false
    private var sessionRecreatedSinceLast: Boolean = false
    private var pressureEvictedSinceLast: Boolean = false
    private var lastReason: String = "none"

    fun recordModelLoaded(modelId: String, reason: String = "load") {
        synchronized(lock) {
            val isReload = modelLoadGen > 0L || sawUnload || (lastLoadedModelId != null && lastLoadedModelId != modelId)
            modelLoadGen++
            lastLoadedModelId = modelId
            sawUnload = false
            lastLegacyIdleOffloadedBytes = 0L
            if (isReload) {
                modelReloadedSinceLast = true
                lastReason = sanitizeReason(reason)
            }
        }
    }

    fun recordModelUnloaded(reason: String = "unload") {
        synchronized(lock) {
            sawUnload = true
            lastLegacyIdleOffloadedBytes = 0L
            lastReason = sanitizeReason(reason)
        }
    }

    fun recordContextReset(reason: String = "clear_context") {
        synchronized(lock) {
            contextResetGen++
            contextResetSinceLast = true
            lastLegacyIdleOffloadedBytes = 0L
            lastReason = sanitizeReason(reason)
        }
    }

    fun recordSessionRecreated(reason: String = "restore_session") {
        synchronized(lock) {
            sessionGen++
            sessionRecreatedSinceLast = true
            lastReason = sanitizeReason(reason)
        }
    }

    fun recordPressureEvicted(reason: String = "pressure_kv_evict") {
        synchronized(lock) {
            pressureEvictedSinceLast = true
            lastReason = sanitizeReason(reason)
        }
    }

    /**
     * Inspects the `nativePressureStep()` result array and marks `pressure_evicted`
     * ONLY when an actual KV eviction occurred during this step:
     * - 12-element native ABI (`[10] = kv_offload_mode`, `[11] = last_kv_offloaded_bytes`):
     *   requires `executed == 1 && kv_offload_mode == IDLE_EVICT (2) && last_kv_offloaded_bytes > 0`.
     *   Lossless `STREAMING` KV offload (`mode == 1`), no-op steps (`delta == 0`), and
     *   Tier-3 MoE expert-pool-only resizes never trigger false `pressure_evicted=1`.
     * - Legacy 10-element fallback (for unit tests/mocks): requires background idle
     *   sentinel (`lowMb/highMb == -1/-1`), `executed == 1`, and positive newly
     *   offloaded bytes above the tracked baseline.
     */
    fun observePressureStep(
        lowMb: Int,
        highMb: Int,
        raw: LongArray,
        bgIdleLowSentinel: Int = -1,
        bgIdleHighSentinel: Int = -1,
    ): Boolean {
        if (raw.size < 10 || raw[0] == 0L) {
            return false
        }
        if (raw.size >= 12) {
            val kvOffloadMode = raw[10]
            val lastKvOffloadedBytes = raw[11]
            if (kvOffloadMode == KV_OFFLOAD_MODE_IDLE_EVICT && lastKvOffloadedBytes > 0L) {
                recordPressureEvicted("pressure_kv_evict")
                return true
            }
            return false
        }
        val isBgIdleSentinel = lowMb == bgIdleLowSentinel && highMb == bgIdleHighSentinel
        if (!isBgIdleSentinel) {
            return false
        }
        val deltaBytes = raw[2]
        val kvOffloadedBytes = raw[8]
        synchronized(lock) {
            val evictedNow = deltaBytes > 0L || kvOffloadedBytes > lastLegacyIdleOffloadedBytes
            if (kvOffloadedBytes > lastLegacyIdleOffloadedBytes) {
                lastLegacyIdleOffloadedBytes = kvOffloadedBytes
            }
            if (evictedNow) {
                pressureEvictedSinceLast = true
                lastReason = "pressure_kv_evict"
                return true
            }
            return false
        }
    }

    /**
     * Atomically captures lifecycle changes since the previous request and
     * clears the per-interval dirty flags while keeping monotonic generations.
     */
    fun consumeForRequest(): LifecycleDelta = synchronized(lock) {
        val delta = LifecycleDelta(
            modelReloaded = modelReloadedSinceLast,
            contextReset = contextResetSinceLast,
            sessionRecreated = sessionRecreatedSinceLast,
            pressureEvicted = pressureEvictedSinceLast,
            modelLoadGen = modelLoadGen,
            contextResetGen = contextResetGen,
            sessionGen = sessionGen,
            lastLifecycleReason = lastReason,
        )
        modelReloadedSinceLast = false
        contextResetSinceLast = false
        sessionRecreatedSinceLast = false
        pressureEvictedSinceLast = false
        lastReason = "none"
        delta
    }

    fun peek(): LifecycleDelta = synchronized(lock) {
        LifecycleDelta(
            modelReloaded = modelReloadedSinceLast,
            contextReset = contextResetSinceLast,
            sessionRecreated = sessionRecreatedSinceLast,
            pressureEvicted = pressureEvictedSinceLast,
            modelLoadGen = modelLoadGen,
            contextResetGen = contextResetGen,
            sessionGen = sessionGen,
            lastLifecycleReason = lastReason,
        )
    }

    private fun sanitizeReason(raw: String): String {
        val clean = raw.trim().lowercase().replace(Regex("[^a-z0-9_.:-]"), "_")
        return clean.ifEmpty { "none" }.take(48)
    }
}
