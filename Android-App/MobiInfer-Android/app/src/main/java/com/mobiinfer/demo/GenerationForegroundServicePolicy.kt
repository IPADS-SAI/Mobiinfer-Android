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
