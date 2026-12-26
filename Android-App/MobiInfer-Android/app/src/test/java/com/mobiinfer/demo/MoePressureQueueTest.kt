package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * P3 A1 deterministic tests for the bounded/merged pressure-request slot and the
 * explicit trim-level mapping. No Android runtime or native library is needed:
 * the queue is pure Kotlin with an injected clock.
 */
class MoePressureQueueTest {

    private var now = 1_000L
    private fun queue() = MoePressureQueue { now }

    @Test
    fun offerMergesIntoMostUrgentRequest() {
        val q = queue()
        val first = q.offer(MoePressureReason.RUNNING_LOW)
        now += 25
        val merged = q.offer(MoePressureReason.RUNNING_CRITICAL)

        assertEquals(3, merged.priority)
        assertEquals(MoePressureReason.RUNNING_CRITICAL, merged.reason)
        assertEquals(2, merged.requestCount)
        // The pending slot keeps the newer, more urgent request.
        assertEquals(MoePressureReason.RUNNING_CRITICAL, q.snapshot().pending?.reason)
        assertEquals(2L, q.snapshot().offered)
        assertEquals(1L, q.snapshot().merged)
        assertTrue(first.priority < merged.priority)
    }

    @Test
    fun offerKeepsSingleBoundedSlotUnderBurst() {
        val q = queue()
        var last: MoePressureRequest? = null
        repeat(100) {
            now += 1
            last = q.offer(if (it % 2 == 0) MoePressureReason.RUNNING_LOW else MoePressureReason.RUNNING_CRITICAL)
        }
        val snapshot = q.snapshot()
        assertNotNull(snapshot.pending)
        assertEquals(100L, snapshot.offered)
        assertEquals(99L, snapshot.merged)
        assertEquals(MoePressureReason.RUNNING_CRITICAL, snapshot.pending?.reason)
        assertEquals(100, snapshot.pending?.requestCount)
        assertEquals(last?.id, snapshot.pending?.id)
    }

    @Test
    fun beginEpochDropsQueuedRequestsAndInvalidatesOldOnes() {
        val q = queue()
        q.offer(MoePressureReason.RUNNING_CRITICAL)
        assertEquals(0L, q.currentEpoch)

        val epoch = q.beginEpoch()
        assertEquals(1L, epoch)
        assertNull(q.snapshot().pending)
        assertEquals(1L, q.snapshot().clearedDuringLifecycle)

        // A consumer from the previous epoch cannot take the new owner’s event.
        q.offer(MoePressureReason.RUNNING_LOW)
        assertNull(q.takeIfCurrent(epoch - 1))
        assertEquals(1L, q.snapshot().staleDropped)
        assertEquals(MoePressureReason.RUNNING_LOW, q.takeIfCurrent(epoch)?.reason)
    }

    @Test
    fun staleRetryCannotDisplaceNewOwnersCriticalRequest() {
        val q = queue()
        val first = q.beginEpoch()
        q.offer(MoePressureReason.RUNNING_LOW)
        val retry = q.takeIfCurrent(first)!!
        val second = q.beginEpoch()
        val urgent = q.offer(MoePressureReason.ON_LOW_MEMORY)
        q.requeue(retry)
        assertEquals(urgent, q.takeIfCurrent(second))
        assertEquals(1L, q.snapshot().staleDropped)
        assertEquals(0L, q.snapshot().requeued)
    }

    @Test
    fun takeIsSingleConsumerAndEpochScoped() {
        val q = queue()
        val epoch = q.beginEpoch()
        q.offer(MoePressureReason.RUNNING_LOW)

        val taken = q.takeIfCurrent(epoch)
        assertNotNull(taken)
        assertEquals(MoePressureReason.RUNNING_LOW, taken?.reason)
        assertNull(q.takeIfCurrent(epoch)) // already consumed, no duplicate execution
        assertEquals(1L, q.snapshot().consumed)
    }

    @Test
    fun requeuePreservesPendingEventForNextSafePoint() {
        val q = queue()
        val epoch = q.beginEpoch()
        q.offer(MoePressureReason.RUNNING_CRITICAL)
        val request = q.takeIfCurrent(epoch)!!

        q.requeue(request)

        val pending = q.snapshot().pending
        assertNotNull(pending)
        assertEquals(request.id, pending?.id)
        assertEquals(request.epoch, pending?.epoch)
        assertEquals(request.reason, pending?.reason)
        assertEquals(1, pending?.attempts)
        assertEquals(1L, q.snapshot().requeued)
    }

    @Test
    fun requeueMergesWithMoreUrgentNewerRequest() {
        val q = queue()
        val epoch = q.beginEpoch()
        q.offer(MoePressureReason.RUNNING_LOW)
        val old = q.takeIfCurrent(epoch)!!

        q.offer(MoePressureReason.RUNNING_CRITICAL)
        q.requeue(old)

        val pending = q.snapshot().pending
        assertEquals(MoePressureReason.RUNNING_CRITICAL, pending?.reason)
        assertEquals(3, pending?.priority)
        // The retry of the older request is folded into the urgent one.
        assertEquals(2, pending?.requestCount)
    }

    @Test
    fun requeueClearsWhenPendingAlreadyConsumedByAnotherPath() {
        val q = queue()
        val epoch = q.beginEpoch()
        q.offer(MoePressureReason.RUNNING_LOW)
        val first = q.takeIfCurrent(epoch)!!
        q.offer(MoePressureReason.RUNNING_LOW)
        q.takeIfCurrent(epoch)
        q.requeue(first)
        assertNotNull(q.snapshot().pending)
    }

    @Test
    fun trimLevelMappingIsExplicitAndSkipsNonActionableLevels() {
        // ComponentCallbacks2 numeric values, hard-coded so this test never
        // depends on the Android stub jar: RUNNING_CRITICAL=15, RUNNING_LOW=10,
        // UI_HIDDEN=20, RUNNING_MODERATE=5, BACKGROUND=40, COMPLETE=80.
        assertEquals(MoePressureReason.RUNNING_CRITICAL, reasonForTrimLevel(15))
        assertEquals(MoePressureReason.RUNNING_LOW, reasonForTrimLevel(10))
        assertEquals(MoePressureReason.UI_HIDDEN, reasonForTrimLevel(20))
        assertNull(reasonForTrimLevel(5))
        assertNull(reasonForTrimLevel(40))
        assertNull(reasonForTrimLevel(80))

        // UI_HIDDEN means "not visible", not "memory emergency": no budget action.
        assertFalse(MoePressureReason.UI_HIDDEN.actionable)
        assertEquals(1, MoePressureReason.UI_HIDDEN.priority)
        assertTrue(MoePressureReason.RUNNING_LOW.actionable)
        assertTrue(MoePressureReason.RUNNING_CRITICAL.priority > MoePressureReason.RUNNING_LOW.priority)
    }
}
