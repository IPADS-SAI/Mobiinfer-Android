package com.mobiinfer.demo

import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Runs a manual-compaction preview calculation off the caller's thread and
 * delivers only the newest request's result.
 *
 * The caller invokes [request] on its UI thread with an immutable input
 * snapshot captured there. [compute] runs on [computeDispatcher]; delivery
 * happens on the scope's dispatcher. A newer request cancels the previous one;
 * a cancelled or overtaken computation never reaches the callback.
 */
internal class ManualCompactPreview(
    private val scope: CoroutineScope,
    private val computeDispatcher: CoroutineDispatcher = Dispatchers.Default,
) {
    private val lock = Any()
    private var job: Job? = null
    private var generation = 0L

    fun request(compute: () -> Boolean, onResult: (Boolean) -> Unit) {
        val expected: Long
        val previous: Job?
        synchronized(lock) {
            previous = job
            expected = ++generation
            job = null
        }
        previous?.cancel()
        val newJob = scope.launch {
            val result = withContext(computeDispatcher) { compute() }
            val deliver = synchronized(lock) { generation == expected }
            if (deliver) onResult(result)
        }
        synchronized(lock) {
            if (generation == expected) job = newJob else newJob.cancel()
        }
    }

    fun cancel() {
        synchronized(lock) {
            generation++
            job?.cancel()
            job = null
        }
    }
}
