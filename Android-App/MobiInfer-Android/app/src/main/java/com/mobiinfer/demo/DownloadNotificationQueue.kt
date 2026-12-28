package com.mobiinfer.demo

/**
 * All service instances share one serial scheduler. Only the pending update
 * is protected by the monitor. Binder calls always run outside it.
 */
internal class DownloadNotificationQueue(
    private val schedule: (delayMs: Long, task: () -> Unit) -> Unit,
) {
    private var owner: Int? = null
    private var pending: (() -> Unit)? = null
    private var scheduled = false

    @Synchronized
    fun start(id: Int, clearPreviousResult: () -> Unit) {
        owner = id
        pending = null
        scheduled = false
        schedule(0, clearPreviousResult)
    }

    @Synchronized
    fun progress(id: Int, post: () -> Unit) {
        if (owner != id) return
        pending = post
        if (!scheduled) enqueue(id)
    }

    private fun enqueue(id: Int) {
        scheduled = true
        schedule(750) {
            val post = synchronized(this) {
                if (owner != id) return@schedule
                pending.also { pending = null }
            }
            try {
                post?.invoke()
            } finally {
                // Rate-limit from completion, even if notify itself was slow.
                synchronized(this) {
                    if (owner == id) {
                        if (pending == null) scheduled = false else enqueue(id)
                    }
                }
            }
        }
    }

    @Synchronized
    fun stop(id: Int, finish: () -> Unit) {
        if (owner != id) return
        owner = null
        pending = null
        // Runs after any blocked notify returns. Its ID belongs only to this
        // session, so it cannot cancel a later foreground download.
        schedule(0, finish)
    }
}
