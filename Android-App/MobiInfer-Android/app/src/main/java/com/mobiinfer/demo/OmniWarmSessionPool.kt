package com.mobiinfer.demo

internal data class WarmSessionKey(
    val modelId: String,
    val voicePresetId: String,
    val duplexMode: Boolean,
    val visionEnabled: Boolean,
)

/**
 * Holds one idle session. Only offer an exclusively owned, quiescent handle. A successful
 * offer transfers ownership to the pool, a rejected offer leaves ownership with the caller,
 * and a successful acquire transfers ownership to the acquiring call.
 * [evictFn] must complete disposal synchronously without throwing. The thread that detaches
 * an entry runs its disposal outside the lock. Other callers may proceed while it runs.
 */
internal class OmniWarmSessionPool<T : Any>(
    private val scheduler: Scheduler,
    private val nowMs: () -> Long,
    private val evictFn: (T) -> Unit,
    private val ttlMs: Long = 60_000L,
) {
    /**
     * Register a callback for at least [delayMs] in the future without running it inline
     * or waiting for it. Registration and the monotonic clock run under the pool lock.
     */
    fun interface Scheduler {
        fun schedule(delayMs: Long, task: () -> Unit): TimerHandle
    }

    fun interface TimerHandle {
        /** Cancel without blocking or throwing. A callback already dispatched may still run. */
        fun cancel()
    }

    init {
        require(ttlMs > 0L)
    }

    private class Entry<T : Any>(val handle: T, val key: WarmSessionKey, val admittedAtMs: Long) {
        val timerToken = Any()
        lateinit var timer: TimerHandle
    }

    private val lock = Any()
    private var entry: Entry<T>? = null
    private var activeKey: WarmSessionKey? = null
    private var inForeground = false
    private var hot = false

    /**
     * Pass fresh memory, foreground and thermal readings at the end of the call.
     * If scheduling throws before registration succeeds, ownership stays with the caller.
     */
    fun offer(
        handle: T,
        key: WarmSessionKey,
        memAvailableMiB: Long,
        appInForeground: Boolean,
        thermalLevel: Int,
    ): Boolean {
        val replaced = synchronized(lock) {
            if (memAvailableMiB < MIN_ADMISSION_MIB || !appInForeground || !inForeground ||
                hot || thermalLevel >= HOT_LEVEL || key != activeKey
            ) return false

            val next = Entry(handle, key, nowMs())
            val timerToken = next.timerToken
            next.timer = scheduler.schedule(ttlMs) { expire(timerToken) }
            val previous = entry
            entry = next
            previous
        }
        dispose(replaced)
        return true
    }

    /** A different requested key drops the old idle session. Check TTL even if its timer lags. */
    fun acquireMatching(key: WarmSessionKey): T? {
        val expiredOrMismatched: Boolean
        val taken = synchronized(lock) {
            val current = entry ?: return null
            expiredOrMismatched = current.key != key || nowMs() - current.admittedAtMs >= ttlMs
            entry = null
            current
        }
        if (expiredOrMismatched) {
            dispose(taken)
            return null
        }
        taken.timer.cancel()
        return taken.handle
    }

    fun onConfigChanged(key: WarmSessionKey?) {
        val stale = synchronized(lock) {
            activeKey = key
            if (entry?.key != key) detachLocked() else null
        }
        dispose(stale)
    }

    fun onAppForeground() {
        synchronized(lock) { inForeground = true }
    }

    fun onAppBackground() {
        val idle = synchronized(lock) {
            inForeground = false
            detachLocked()
        }
        dispose(idle)
    }

    fun onMemoryAvailable(memAvailableMiB: Long) {
        if (memAvailableMiB < MIN_RETAIN_MIB) evictAll()
    }

    fun onThermalLevelChanged(thermalLevel: Int) {
        val idle = synchronized(lock) {
            hot = thermalLevel >= HOT_LEVEL
            if (hot) detachLocked() else null
        }
        dispose(idle)
    }

    fun onTrimMemory() = evictAll()

    fun onLowMemory() = evictAll()

    fun reclaimForLlm() = evictAll()

    fun evictAll() {
        dispose(synchronized(lock) { detachLocked() })
    }

    private fun expire(timerToken: Any) {
        val expired = synchronized(lock) {
            if (entry?.timerToken === timerToken) detachLocked() else null
        }
        dispose(expired)
    }

    // Detaching is the once-guard shared by all eviction triggers and acquisition.
    private fun detachLocked(): Entry<T>? {
        val current = entry
        entry = null
        return current
    }

    // The detaching thread owns disposal. Native callers can re-enter the pool from evictFn.
    private fun dispose(detached: Entry<T>?) {
        if (detached == null) return
        detached.timer.cancel()
        evictFn(detached.handle)
    }

    private companion object {
        const val MIN_ADMISSION_MIB = 4_096L
        const val MIN_RETAIN_MIB = 3_584L
        const val HOT_LEVEL = 4
    }
}
