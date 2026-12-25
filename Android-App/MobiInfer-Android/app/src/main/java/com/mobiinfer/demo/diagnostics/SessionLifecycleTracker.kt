package com.mobiinfer.demo.diagnostics

/**
 * Thread-safe monotonic lifecycle ledger tracking whether model reload,
 * context reset, conversation/session recreation, or memory-pressure KV
 * eviction occurred between two consecutive inference requests.
 */
class SessionLifecycleTracker {
    private val lock = Any()

    private var modelLoadGen: Long = 0L
    private var contextResetGen: Long = 0L
    private var sessionGen: Long = 0L
    private var lastLoadedModelId: String? = null
    private var sawUnload: Boolean = false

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
            if (isReload) {
                modelReloadedSinceLast = true
                lastReason = sanitizeReason(reason)
            }
        }
    }

    fun recordModelUnloaded(reason: String = "unload") {
        synchronized(lock) {
            sawUnload = true
            lastReason = sanitizeReason(reason)
        }
    }

    fun recordContextReset(reason: String = "clear_context") {
        synchronized(lock) {
            contextResetGen++
            contextResetSinceLast = true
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
