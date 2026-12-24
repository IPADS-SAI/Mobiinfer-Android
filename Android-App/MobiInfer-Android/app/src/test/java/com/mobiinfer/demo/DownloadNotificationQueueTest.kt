package com.mobiinfer.demo

import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DownloadNotificationQueueTest {
    private val tasks = mutableListOf<Pair<Long, () -> Unit>>()
    private val queue = DownloadNotificationQueue { delay, task -> tasks.add(delay to task) }
    private val events = mutableListOf<String>()

    private fun next(delay: Long) {
        val (scheduled, task) = tasks.removeAt(0)
        assertEquals(delay, scheduled)
        task()
    }

    @Test
    fun seededPauseResumeAndLateProgressNeverPublishStaleValues() {
        // Advance virtual time in bursts. Dispatch immediate cleanup before delayed timers.
        repeat(32) { seed ->
            val rng = java.util.Random(seed.toLong())
            var session = 0
            var active = false
            var latest: Int? = null
            var stops = 0
            var cleaned = 0
            fun drain(step: Int) {
                val context = "seed=$seed step=$step session=$session"
                val expected = latest
                val published = events.size
                tasks.sortBy { it.first }
                while (tasks.isNotEmpty()) next(tasks.first().first)
                assertEquals(context, stops, cleaned)
                assertEquals(context, published + (if (expected == null) 0 else 1), events.size)
                if (expected != null) assertEquals(context, "$session/$expected", events.last())
                latest = null
            }
            repeat(256) { step ->
                when (rng.nextInt(8)) {
                    0 -> drain(step)
                    1, 2 -> {
                        val id = session
                        queue.stop(id) { cleaned++ }
                        if (active) stops++
                        active = false
                        latest = null
                    }
                    3 -> if (!active) {
                        queue.start(++session) {}
                        active = true
                    }
                    4 -> queue.stop(session - 1) { error("stale cleanup seed=$seed step=$step") }
                    else -> {
                        val id = if (rng.nextBoolean()) session else session - 1
                        queue.progress(id) { events.add("$id/$step") }
                        if (active && id == session) latest = step
                    }
                }
            }
            if (active) {
                queue.stop(session) { cleaned++ }
                stops++
                latest = null
            }
            drain(256)
            events.clear()
        }
    }

    @Test
    fun burstsCoalesceAndDelayedWorkCannotCrossSessions() {
        queue.start(10) {}
        next(0)
        repeat(500) { value -> queue.progress(10) { events.add("progress $value") } }
        assertEquals(1, tasks.size)
        next(750)
        assertEquals(listOf("progress 499"), events)
        queue.progress(10) { events.add("old") }
        queue.stop(10) { events.add("stop") }
        queue.start(11) {}
        queue.progress(11) { events.add("new") }
        queue.progress(10) { events.add("stale") }
        queue.stop(10) { events.add("stale stop") }
        next(750) // manually run the old timer before dispatching its cleanup
        next(0)
        next(0)
        next(750)
        assertEquals(listOf("progress 499", "stop", "new"), events)
        assertTrue(tasks.isEmpty())
    }

    @Test
    fun slowNotifyDoesNotBlockStopOrOverwriteTheNextSession() {
        val entered = CountDownLatch(1)
        val unblock = CountDownLatch(1)
        queue.start(20) {}
        next(0)
        queue.progress(20) {
            entered.countDown()
            if (unblock.await(5, TimeUnit.SECONDS)) events.add("posted")
        }
        val worker = Thread { next(750) }
        worker.start()
        try {
            assertTrue(entered.await(3, TimeUnit.SECONDS))
            queue.progress(20) { events.add("obsolete") }
            queue.stop(20) { events.add("remove 20") }
            queue.start(21) {}
            queue.progress(21) { events.add("posted 21") }
            assertTrue(worker.isAlive)
        } finally {
            unblock.countDown()
            worker.join(3000)
        }
        assertFalse(worker.isAlive)
        next(0)
        next(0)
        next(750)
        assertEquals(listOf("posted", "remove 20", "posted 21"), events)
        assertTrue(tasks.isEmpty())
    }

    @Test
    fun failureStillSchedulesOnlyTheLatestPendingProgress() {
        queue.start(30) {}
        next(0)
        queue.progress(30) {
            queue.progress(30) { events.add("skipped") }
            queue.progress(30) { events.add("latest") }
            throw IllegalStateException("simulated notify failure")
        }
        assertTrue(runCatching { next(750) }.exceptionOrNull() is IllegalStateException)
        next(750)
        queue.stop(30) { events.add("completed") }
        next(0)
        assertEquals(listOf("latest", "completed"), events)
        assertTrue(tasks.isEmpty())
    }
}
