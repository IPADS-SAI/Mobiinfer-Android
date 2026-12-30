package com.mobiinfer.demo

/**
 * Default-off, time-bounded keep-warm lease registry for run-affinity
 * scheduling. No production producer arms this yet; the feature gate
 * is false, so every read returns [Long.MIN_VALUE] and all existing idle-release
 * behavior is unchanged.
 *
 * A producer that queues same-stack runs (a future parallel-image-tool batch, a
 * batch benchmark runner, an agent worklist driven by [RunAffinityScheduler])
 * calls [arm] with the stack kind and a bounded window, e.g.
 *
 *     RunAffinityLease.arm(RunStackKind.IMAGE, nowNs = System.nanoTime(),
 *                          windowNs = keepWarmWindowNs)
 *
 * The ImageIdleReleaseController passes keepWarmUntilNs = { ... } to its
 * Controller; while [keepWarmUntilNs] is in the future its idle-TTL release is
 * deferred (never immediate/pressure/background releases). The lease is always
 * time-bounded; expiry restores the existing release behavior.
 */
internal object RunAffinityLease {
    private val lock = Any()

    @Volatile
    private var enabled: Boolean = false

    private val untilNs = LongArray(RunStackKind.entries.size) { Long.MIN_VALUE }

    val isEnabled: Boolean get() = enabled

    /** Test/producer opt-in only. Production default is false. */
    fun setEnabledForTest(value: Boolean) {
        synchronized(lock) {
            enabled = value
            if (!value) untilNs.fill(Long.MIN_VALUE)
        }
    }

    /**
     * Extends the keep-warm lease for [kind] to at least [nowNs] + [windowNs].
     * Does nothing while disabled (default) or when the window is non-positive.
     * Monotonic: a shorter window never shortens an existing lease.
     */
    fun arm(kind: RunStackKind, nowNs: Long, windowNs: Long) {
        if (windowNs <= 0L) return
        synchronized(lock) {
            if (!enabled) return
            val until = nowNs + windowNs
            if (until > untilNs[kind.ordinal]) untilNs[kind.ordinal] = until
        }
    }

    /** Absolute monotonic-ns deadline, or [Long.MIN_VALUE] when disabled/expired. */
    fun keepWarmUntilNs(kind: RunStackKind): Long {
        if (!enabled) return Long.MIN_VALUE
        return synchronized(lock) { untilNs[kind.ordinal] }
    }

    /** True only when enabled and the lease deadline is strictly in the future. */
    fun isLeaseActive(kind: RunStackKind, nowNs: Long): Boolean {
        if (!enabled) return false
        val until = synchronized(lock) { untilNs[kind.ordinal] }
        return until > nowNs
    }

    fun clear(kind: RunStackKind? = null) {
        synchronized(lock) {
            if (kind == null) untilNs.fill(Long.MIN_VALUE) else untilNs[kind.ordinal] = Long.MIN_VALUE
        }
    }

    internal fun resetForTest() {
        synchronized(lock) {
            enabled = false
            untilNs.fill(Long.MIN_VALUE)
        }
    }
}
