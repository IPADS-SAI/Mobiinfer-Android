package com.mobiinfer.demo

import java.util.concurrent.TimeUnit

/**
 * Main-thread only. One dataSync allowance is shared by all models and service
 * instances. Give Android 15's six-hour limit a 15 minute margin. Android owns
 * the actual quota, so its timeout or start denial always wins.
 */
internal class DownloadForegroundBudget(
    private val now: () -> Long,
    private val schedule: (Runnable, Long) -> Unit,
    private val cancel: (Runnable) -> Unit,
) {
    private val limitMs = TimeUnit.MINUTES.toMillis(345)
    private var remainingMs = limitMs
    private var background = true
    private var countingSince: Long? = null
    private var owner: Runnable? = null
    private var generation = 0
    var blocked = false
        private set

    // An intent queued before a timeout stays invalid even after a foreground reset.
    fun submit(start: (Int) -> Boolean): Boolean = !blocked && start(generation)

    fun accepts(ticket: Int) = !blocked && ticket == generation

    fun exhaust() {
        if (!blocked) generation++
        blocked = true
    }

    fun onForeground() {
        owner?.let(cancel)
        countingSince = null
        background = false
        blocked = false
        remainingMs = limitMs
    }

    fun onBackground() {
        background = true
        arm()
    }

    fun started(deadline: Runnable): Boolean {
        if (owner !== deadline) owner?.let(::stopped)
        // Elapsed time can cross the limit during sleep before the timer runs.
        if (blocked) return false
        owner = deadline
        arm()
        return true
    }

    private fun arm() {
        val deadline = owner ?: return
        if (!background || countingSince != null) return
        countingSince = now()
        schedule(deadline, remainingMs)
    }

    fun stopped(deadline: Runnable) {
        if (owner !== deadline) return
        cancel(deadline)
        owner = null
        countingSince?.let { remainingMs = (remainingMs - (now() - it)).coerceAtLeast(0) }
        countingSince = null
        if (remainingMs == 0L) exhaust()
    }
}

/** Stop Android's clock synchronously, before cancelling any network or notification work. */
internal class DownloadServiceLifetime(
    private val budget: DownloadForegroundBudget,
    private val removeForeground: () -> Unit,
    private val stopSelf: (Int) -> Unit,
    private val cleanup: () -> Unit,
) {
    private val deferred = mutableListOf<() -> Unit>()
    var lastStartId = 0
    var closing = false
        private set

    fun deferStart(ticket: Int, forwarded: Boolean, dispatch: () -> Unit): Boolean {
        if (!closing || forwarded || !budget.accepts(ticket)) return false
        deferred.add(dispatch)
        return true
    }

    fun onTimeout(startId: Int) {
        budget.exhaust()
        stop(startId)
    }

    fun stop(startId: Int) {
        val first = !closing
        closing = true
        try {
            removeForeground()
        } finally {
            // stopSelf(id) ignores an old ID. A pause or a second model may
            // already have advanced it while the timeout was in transit.
            // A still-queued ID is stopped when onStartCommand receives it.
            try {
                stopSelf(startId)
                if (lastStartId > startId) stopSelf(lastStartId)
            } finally {
                if (first) cleanup()
            }
        }
    }

    fun onDestroy() {
        if (!closing) {
            closing = true
            cleanup()
        }
        deferred.forEach { it() }
        deferred.clear()
    }
}
