package com.mobiinfer.demo

import android.os.SystemClock
import android.util.Log
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Deferred
import java.io.File
import java.util.concurrent.Executor
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

private const val WARM_SESSION_FLOOR_MIB = 1_200L
private const val WARM_SESSION_TAG = "OmniWarmSessionPool"

internal data class WarmSessionKey(
    val modelId: String,
    val voicePresetId: String,
    val duplexMode: Boolean,
    val visionEnabled: Boolean,
    val isolateLlm: Boolean = false,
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
    private val log: (String) -> Unit = {},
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
            val reason = when {
                memAvailableMiB < WARM_SESSION_FLOOR_MIB -> "memory"
                !appInForeground || !inForeground -> "background"
                hot || thermalLevel >= HOT_LEVEL -> "thermal"
                key != activeKey -> "config"
                else -> null
            }
            if (reason != null) {
                log("park rejected reason=$reason availableMiB=$memAvailableMiB")
                return false
            }

            val next = Entry(handle, key, nowMs())
            val timerToken = next.timerToken
            next.timer = scheduler.schedule(ttlMs) { expire(timerToken) }
            val previous = entry
            entry = next
            previous
        }
        dispose(replaced, "replaced")
        log("park availableMiB=$memAvailableMiB ttlMs=$ttlMs")
        return true
    }

    /** A different requested key drops the old idle session. Check TTL even if its timer lags. */
    fun acquireMatching(key: WarmSessionKey): T? {
        val reason: String?
        val taken = synchronized(lock) {
            val current = entry ?: run {
                log("miss reason=empty")
                return null
            }
            reason = when {
                current.key != key -> "config"
                nowMs() - current.admittedAtMs >= ttlMs -> "ttl"
                else -> null
            }
            entry = null
            current
        }
        if (reason != null) {
            dispose(taken, reason)
            log("miss reason=$reason")
            return null
        }
        taken.timer.cancel()
        log("hit ageMs=${nowMs() - taken.admittedAtMs}")
        return taken.handle
    }

    fun onConfigChanged(key: WarmSessionKey?) {
        val stale = synchronized(lock) {
            activeKey = key
            if (entry?.key != key) detachLocked() else null
        }
        dispose(stale, "config")
    }

    fun onAppForeground() {
        synchronized(lock) { inForeground = true }
    }

    fun onAppBackground() {
        val idle = synchronized(lock) {
            inForeground = false
            detachLocked()
        }
        dispose(idle, "background")
    }

    fun onMemoryAvailable(memAvailableMiB: Long) {
        if (memAvailableMiB < WARM_SESSION_FLOOR_MIB) evictAll("memory availableMiB=$memAvailableMiB")
    }

    fun onThermalLevelChanged(thermalLevel: Int) {
        val idle = synchronized(lock) {
            hot = thermalLevel >= HOT_LEVEL
            if (hot) detachLocked() else null
        }
        dispose(idle, "thermal")
    }

    fun onTrimMemory() = evictAll("trim-memory")

    fun onLowMemory() = evictAll("low-memory")

    fun reclaimForLlm() = evictAll("chat-load")

    fun evictAll(reason: String = "explicit") {
        dispose(synchronized(lock) { detachLocked() }, reason)
    }

    private fun expire(timerToken: Any) {
        val expired = synchronized(lock) {
            if (entry?.timerToken === timerToken) detachLocked() else null
        }
        dispose(expired, "ttl")
    }

    // Detaching is the once-guard shared by all eviction triggers and acquisition.
    private fun detachLocked(): Entry<T>? {
        val current = entry
        entry = null
        return current
    }

    // The detaching thread owns disposal. Native callers can re-enter the pool from evictFn.
    private fun dispose(detached: Entry<T>?, reason: String) {
        if (detached == null) return
        log("evict reason=$reason ageMs=${nowMs() - detached.admittedAtMs}")
        detached.timer.cancel()
        evictFn(detached.handle)
    }

    private companion object {
        const val HOT_LEVEL = 4
    }
}

/** FIFO disposal and a suspending barrier for engine admission. */
internal class WarmSessionDisposal(private val worker: Executor) {
    private var pending: Deferred<Unit>? = null

    @Synchronized
    fun enqueue(close: () -> Unit) {
        val completion = CompletableDeferred<Unit>()
        pending = completion
        worker.execute {
            try {
                close()
                completion.complete(Unit)
            } catch (failure: Throwable) {
                completion.completeExceptionally(failure)
            }
        }
    }

    suspend fun await() {
        while (true) {
            val current = synchronized(this) { pending } ?: return
            try {
                current.await()
            } finally {
                synchronized(this) {
                    if (pending === current && current.isCompleted) pending = null
                }
            }
        }
    }
}

// Serialize detaching and enqueueing with admission, including TTL callbacks.
internal object OmniWarmSessions {
    private val lock = Any()
    private val timer = Executors.newSingleThreadScheduledExecutor()
    private val disposal = WarmSessionDisposal(
        Executors.newSingleThreadExecutor { Thread(it, "omni-warm-disposal") },
    )
    private var generation = 0L
    private var inForeground = false
    private var memoryWatch: java.util.concurrent.ScheduledFuture<*>? = null
    @Volatile var thermalLevel = 0
        private set

    private val pool by lazy {
        OmniWarmSessionPool(
            scheduler = { delayMs, task ->
                val future = timer.schedule({ synchronized(lock) { task() } }, delayMs, TimeUnit.MILLISECONDS)
                OmniWarmSessionPool.TimerHandle { future.cancel(false) }
            },
            nowMs = SystemClock::elapsedRealtime,
            log = { Log.i(WARM_SESSION_TAG, it) },
            evictFn = { engine: OmniEngine ->
                stopMemoryWatch()
                disposal.enqueue {
                    try {
                        engine.close()
                    } catch (error: Exception) {
                        Log.w("OmniWarmSessions", "Warm Omni teardown failed", error)
                        throw error
                    }
                }
            },
        )
    }

    fun begin(key: WarmSessionKey): Pair<Long, OmniEngine?> = synchronized(lock) {
        pool.onConfigChanged(key)
        pool.onMemoryAvailable(readProcMemAvailableMiB())
        val engine = pool.acquireMatching(key)
        stopMemoryWatch()
        generation to engine
    }

    fun offer(engine: OmniEngine, key: WarmSessionKey, startedAt: Long): Boolean = synchronized(lock) {
        if (startedAt != generation) {
            Log.i(WARM_SESSION_TAG, "park rejected reason=invalidated")
            return false
        }
        if (!pool.offer(engine, key, readProcMemAvailableMiB(), inForeground, thermalLevel)) return false
        memoryWatch = timer.scheduleWithFixedDelay({
            synchronized(lock) {
                pool.onMemoryAvailable(readProcMemAvailableMiB())
            }
        }, 1L, 1L, TimeUnit.SECONDS)
        true
    }

    private fun stopMemoryWatch() {
        memoryWatch?.cancel(false)
        memoryWatch = null
    }

    fun onAppForeground() = synchronized(lock) {
        inForeground = true
        pool.onAppForeground()
    }

    fun onAppBackground() = synchronized(lock) {
        inForeground = false
        generation++
        pool.onAppBackground()
    }

    fun onThermalLevelChanged(level: Int) = synchronized(lock) {
        thermalLevel = level
        if (level >= 4) generation++
        pool.onThermalLevelChanged(level)
    }

    fun onConfigChanged() = invalidate { pool.onConfigChanged(null) }

    fun onTrimMemory() = invalidate { pool.onTrimMemory() }

    fun onLowMemory() = invalidate { pool.onLowMemory() }

    suspend fun awaitDisposal() = disposal.await()

    suspend fun evictAndAwait() {
        evictAll()
        awaitDisposal()
    }

    fun evictAll() = invalidate { pool.evictAll() }

    private inline fun invalidate(action: () -> Unit) = synchronized(lock) {
        generation++
        action()
    }
}

internal fun readProcMemAvailableMiB(): Long = runCatchingNonCancellation {
    File("/proc/meminfo").useLines { lines ->
        for (line in lines) {
            if (line.startsWith("MemAvailable:")) {
                val kb = line.substringAfter(':').trim().substringBefore(' ').trim().toLongOrNull()
                if (kb != null && kb > 0L) return@useLines kb / 1024L
            }
        }
        -1L
    }
}.getOrDefault(-1L)
