package com.mobiinfer.demo

import java.util.concurrent.CountDownLatch
import java.util.concurrent.CyclicBarrier
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MoePressureConcurrencyTest {
    private fun <T> race(action: (Int) -> T): List<T> {
        val workers = 8
        val start = CyclicBarrier(workers)
        val executor = Executors.newFixedThreadPool(workers)
        try {
            val futures = (0 until workers).map { worker ->
                executor.submit<T> {
                    start.await(5, TimeUnit.SECONDS)
                    action(worker)
                }
            }
            return futures.map { it.get(10, TimeUnit.SECONDS) }
        } finally {
            executor.shutdownNow()
            assertTrue(executor.awaitTermination(5, TimeUnit.SECONDS))
        }
    }

    @Test
    fun offerPausedAcrossHandoffCannotOverwriteCurrentRequest() {
        // Pause after the sender reads its epoch. Force the newer critical event
        // to reach the queue before the older background callback resumes.
        val clockEntered = CountDownLatch(1)
        val resume = CountDownLatch(1)
        val q = MoePressureQueue {
            if (clockEntered.count > 0) {
                clockEntered.countDown()
                assertTrue(resume.await(5, TimeUnit.SECONDS))
            }
            1L
        }
        val sender = Executors.newSingleThreadExecutor()
        try {
            q.beginEpoch()
            val paused = sender.submit { q.offer(MoePressureReason.UI_HIDDEN) }
            assertTrue(clockEntered.await(5, TimeUnit.SECONDS))
            val current = q.beginEpoch()
            val urgent = q.offer(MoePressureReason.RUNNING_CRITICAL)
            resume.countDown()
            paused.get(5, TimeUnit.SECONDS)
            assertEquals(urgent, q.takeIfCurrent(current))
            assertEquals(1L, q.snapshot().staleDropped)
            assertNull(q.peekPending())
        } finally {
            resume.countDown()
            sender.shutdownNow()
        }
    }

    @Test
    fun concurrentOffersRetainTheUrgentRequestAndCountEveryEvent() {
        val q = MoePressureQueue { 1_000L }
        val epoch = q.beginEpoch()
        race { worker ->
            val reason = if (worker == 0) MoePressureReason.ON_LOW_MEMORY else MoePressureReason.RUNNING_LOW
            repeat(50) { q.offer(reason) }
        }
        val request = q.takeIfCurrent(epoch)
        assertNotNull(request)
        assertEquals(MoePressureReason.ON_LOW_MEMORY, request!!.reason)
        assertEquals(400, request.requestCount)
        assertEquals(400L, q.snapshot().offered)
        assertEquals(399L, q.snapshot().merged)
        assertNull(q.takeIfCurrent(epoch))
    }

    @Test
    fun competingConsumersTakeTheRequestExactlyOnce() {
        val q = MoePressureQueue { 1_000L }
        val epoch = q.beginEpoch()
        val offered = q.offer(MoePressureReason.RUNNING_CRITICAL)
        val taken = race { q.takeIfCurrent(epoch) }.filterNotNull()
        assertEquals(listOf(offered), taken)
        assertEquals(1L, q.snapshot().consumed)
        assertNull(q.peekPending())
    }
}
