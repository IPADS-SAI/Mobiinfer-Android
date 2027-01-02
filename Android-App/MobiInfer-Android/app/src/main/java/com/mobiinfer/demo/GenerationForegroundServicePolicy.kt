package com.mobiinfer.demo

/** Tracks work through cancellation until the underlying job has finished unwinding. */
internal class GenerationForegroundServicePolicy {
    enum class Task { CHAT, IMAGE, VIDEO }

    class Token internal constructor(val task: Task, internal val stop: () -> Unit) {
        internal var stopRequested = false
    }

    private val active = mutableSetOf<Token>()
    private var foregroundRequested = false

    @Synchronized
    fun isActive(): Boolean = active.isNotEmpty()

    @Synchronized
    fun hasUncancelledWork(): Boolean = active.any { !it.stopRequested }

    @Synchronized
    fun acquire(task: Task, stop: () -> Unit): Token = Token(task, stop).also { active.add(it) }

    /** Returns true only when the last active token was released. */
    @Synchronized
    fun release(token: Token): Boolean = active.remove(token) && active.isEmpty()

    @Synchronized
    fun requestForeground(start: () -> Unit): Result<Boolean> {
        if (foregroundRequested || active.isEmpty()) return Result.success(false)
        return runCatchingNonCancellation {
            start()
            foregroundRequested = true
            true
        }
    }

    @Synchronized
    fun foregroundStopped() {
        foregroundRequested = false
    }

    fun requestStop(onFailure: (Throwable) -> Unit) {
        val callbacks = synchronized(this) {
            active.filter { !it.stopRequested }.onEach { it.stopRequested = true }.map { it.stop }
        }
        callbacks.forEach { runCatchingNonCancellation(it).onFailure(onFailure) }
    }
}

/** Minimal seam over [android.os.PowerManager.WakeLock] for JVM unit testing. */
internal interface WakeLockHandle {
    val isHeld: Boolean
    fun acquire(timeoutMs: Long)
    fun release()
}

/**
 * Bounded, idempotent controller for a single non-reference-counted
 * `PARTIAL_WAKE_LOCK`. Guards all [WakeLockHandle] interactions with
 * [runCatchingNonCancellation] so missing permissions or OEM quirks never crash
 * the app, and guarantees release on stop/cancel/destroy/error.
 */
internal class GenerationWakeLockController(
    private val timeoutMs: Long,
    private val factory: () -> WakeLockHandle?,
    private val onError: (String, Throwable) -> Unit = { _, _ -> },
) {
    private var handle: WakeLockHandle? = null

    @Synchronized
    fun acquireOrRefresh(): Boolean {
        if (timeoutMs <= 0L) return false
        val existing = handle
        if (existing != null) {
            return runCatchingNonCancellation {
                existing.acquire(timeoutMs)
                true
            }.onFailure {
                onError("WakeLock acquire/refresh failed", it)
            }.getOrDefault(false)
        }
        return runCatchingNonCancellation {
            val created = factory() ?: return false
            created.acquire(timeoutMs)
            handle = created
            true
        }.onFailure {
            onError("WakeLock acquire failed", it)
        }.getOrDefault(false)
    }

    @Synchronized
    fun release(): Boolean {
        val existing = handle ?: return false
        handle = null
        return runCatchingNonCancellation {
            if (existing.isHeld) {
                existing.release()
                true
            } else {
                false
            }
        }.onFailure {
            onError("WakeLock release failed", it)
        }.getOrDefault(false)
    }

    @Synchronized
    fun isHeld(): Boolean = runCatchingNonCancellation {
        handle?.isHeld == true
    }.getOrDefault(false)
}
