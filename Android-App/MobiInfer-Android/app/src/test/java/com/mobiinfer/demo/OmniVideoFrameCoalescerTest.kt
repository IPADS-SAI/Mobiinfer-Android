package com.mobiinfer.demo

import java.util.concurrent.Callable
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Test

class OmniVideoFrameCoalescerTest {
    private fun frame(at: Long, generation: Long = 0) =
        OmniVideoFrameCoalescer.Frame(OmniDuplexImage.Encoded(byteArrayOf(at.toByte())), generation, at)

    @Test
    fun idleAdmitsImmediatelyAndBusyWaitsForListen() {
        val policy = OmniVideoFrameCoalescer()
        val idle = frame(10)
        val busy = frame(20)

        assertSame(idle, policy.offer(idle, 10, isSpeakingOrDecoding = false))
        assertNull(policy.offer(busy, 20, isSpeakingOrDecoding = true))
        assertNull(policy.drain(21, isSpeakingOrDecoding = true))
        assertSame(busy, policy.drain(22, isSpeakingOrDecoding = false))
        assertNull(policy.drain(23, isSpeakingOrDecoding = false))
        assertEquals(OmniVideoFrameCoalescer.Snapshot(2, 0, 1, 0, 0), policy.snapshot())
    }

    @Test
    fun latestCaptureWinsEvenWhenAnOlderCaptureCompletesLate() {
        val policy = OmniVideoFrameCoalescer()
        val latest = frame(30)

        assertNull(policy.offer(frame(10), 10, isSpeakingOrDecoding = true))
        assertNull(policy.offer(latest, 30, isSpeakingOrDecoding = true))
        assertNull(policy.offer(frame(20), 31, isSpeakingOrDecoding = true))
        assertSame(latest, policy.drain(32, isSpeakingOrDecoding = false))
        assertNull(policy.offer(frame(25), 33, isSpeakingOrDecoding = false))
        assertNull(policy.drain(34, isSpeakingOrDecoding = false))
        assertEquals(OmniVideoFrameCoalescer.Snapshot(1, 1, 2, 2, 0), policy.snapshot())
    }

    @Test
    fun capacityLimitDefersEvenForcedOrOverdueFramesUntilLatestCanDrain() {
        val policy = OmniVideoFrameCoalescer(maxDeferralMs = 100)
        val latest = frame(300)
        assertNull(policy.offer(frame(0), 0, true, forced = true, hasCapacity = false))
        assertNull(policy.offer(frame(150), 150, true, hasCapacity = false))
        assertNull(policy.offer(latest, 300, false, hasCapacity = false))
        assertSame(latest, policy.drain(301, false))
        assertNull(policy.drain(302, false))
        assertEquals(OmniVideoFrameCoalescer.Snapshot(1, 2, 3, 0, 0), policy.snapshot())
    }

    @Test
    fun forcedCaptureBypassesBusyAndSupersedesOlderBackgroundFrame() {
        val policy = OmniVideoFrameCoalescer()
        val explicit = frame(20)

        assertNull(policy.offer(frame(10), 10, isSpeakingOrDecoding = true))
        assertSame(explicit, policy.offer(explicit, 20, isSpeakingOrDecoding = true, forced = true))
        assertNull(policy.drain(21, isSpeakingOrDecoding = false))
        assertEquals(OmniVideoFrameCoalescer.Snapshot(1, 1, 1, 0, 1), policy.snapshot())
    }

    @Test
    fun routineTicksDeferWhileRefreshAndSpeechOnsetCanBypassBusy() {
        val policy = OmniVideoFrameCoalescer()
        val routine = frame(10)
        val onset = frame(20)
        val refresh = frame(30)

        assertNull(policy.offer(routine, 10, true, OmniVoiceSession.forceVideoCapture(explicitRefresh = false)))
        assertSame(onset, policy.offer(onset, 20, true, OmniVoiceSession.forceVideoCapture(false, speechOnset = true)))
        assertSame(refresh, policy.offer(refresh, 30, true, OmniVoiceSession.forceVideoCapture(explicitRefresh = true)))
        assertNull(policy.drain(31, false))
        assertEquals(2L, policy.snapshot().forcedImmediate)
    }

    @Test
    fun olderExplicitCaptureDoesNotClearNewerDeferredFrame() {
        val policy = OmniVideoFrameCoalescer()
        val deferred = frame(20)
        val explicit = frame(10)

        assertNull(policy.offer(deferred, 20, isSpeakingOrDecoding = true))
        assertSame(explicit, policy.offer(explicit, 25, isSpeakingOrDecoding = true, forced = true))
        assertSame(deferred, policy.drain(26, isSpeakingOrDecoding = false))
        assertEquals(OmniVideoFrameCoalescer.Snapshot(2, 0, 1, 0, 1), policy.snapshot())
    }

    @Test
    fun freshnessLimitIsInclusiveAndExpiredFramesNeverAdmit() {
        val policy = OmniVideoFrameCoalescer(maxAgeMs = 100)
        val freshAtBoundary = frame(10)

        assertNull(policy.offer(freshAtBoundary, 10, isSpeakingOrDecoding = true))
        assertSame(freshAtBoundary, policy.drain(110, isSpeakingOrDecoding = false))
        assertNull(policy.offer(frame(120), 120, isSpeakingOrDecoding = true))
        assertNull(policy.drain(221, isSpeakingOrDecoding = false))
        assertNull(policy.offer(frame(130), 231, isSpeakingOrDecoding = true, forced = true))
        assertEquals(OmniVideoFrameCoalescer.Snapshot(1, 0, 2, 2, 0), policy.snapshot())
    }

    @Test
    fun continuousReplacementDoesNotResetDeferralDeadline() {
        val policy = OmniVideoFrameCoalescer(maxAgeMs = 100, maxDeferralMs = 200)
        val timedOut = frame(210)

        assertNull(policy.offer(frame(10), 10, isSpeakingOrDecoding = true))
        assertNull(policy.offer(frame(105), 105, isSpeakingOrDecoding = true))
        assertNull(policy.offer(frame(209), 209, isSpeakingOrDecoding = true))
        assertSame(timedOut, policy.offer(timedOut, 210, isSpeakingOrDecoding = true))
        assertNull(policy.offer(frame(211), 211, isSpeakingOrDecoding = true))
        assertEquals(OmniVideoFrameCoalescer.Snapshot(1, 2, 4, 1, 1), policy.snapshot())
    }

    @Test
    fun deadlineRequiresFreshArrivalAndNeverPromotesAnExpiredPendingFrame() {
        val policy = OmniVideoFrameCoalescer(maxAgeMs = 100, maxDeferralMs = 200)

        assertNull(policy.offer(frame(10), 10, isSpeakingOrDecoding = true))
        assertNull(policy.drain(211, isSpeakingOrDecoding = true))
        assertNull(policy.offer(frame(11), 211, isSpeakingOrDecoding = true))
        assertNull(policy.drain(212, isSpeakingOrDecoding = false))
        assertEquals(OmniVideoFrameCoalescer.Snapshot(0, 0, 1, 2, 0), policy.snapshot())
    }

    @Test
    fun generationBumpInvalidatesSlotAndRejectsLateAndFutureCaptures() {
        val policy = OmniVideoFrameCoalescer(maxDeferralMs = 100)
        val newCamera = frame(110, generation = 2)

        assertNull(policy.offer(frame(10), 10, isSpeakingOrDecoding = true))
        policy.advanceGeneration(2)
        policy.advanceGeneration(1)
        assertNull(policy.drain(109, isSpeakingOrDecoding = false))
        assertNull(policy.offer(frame(110), 110, isSpeakingOrDecoding = false, forced = true))
        assertNull(policy.offer(frame(110, generation = 3), 110, isSpeakingOrDecoding = false))
        assertNull(policy.offer(newCamera, 110, isSpeakingOrDecoding = true))
        assertSame(newCamera, policy.drain(111, isSpeakingOrDecoding = false))
        assertEquals(OmniVideoFrameCoalescer.Snapshot(1, 0, 2, 3, 0), policy.snapshot())
    }

    @Test
    fun callCameraFlipAndDisableInvalidatePendingFrames() {
        val call = OmniVoiceSession.DuplexCall(enableVision = true)
        val beforeFlip = frame(10)
        assertNull(call.videoFrames.offer(beforeFlip, 10, isSpeakingOrDecoding = true))
        val generation = call.bumpCameraGeneration()
        assertNull(call.videoFrames.drain(11, isSpeakingOrDecoding = false))
        assertNull(call.videoFrames.offer(beforeFlip, 12, isSpeakingOrDecoding = false))
        assertNull(call.videoFrames.offer(frame(13, generation), 13, isSpeakingOrDecoding = true))

        call.setCameraEnabled(false)
        assertNull(call.videoFrames.drain(14, isSpeakingOrDecoding = false))
        assertEquals(3L, call.videoFrames.snapshot().staleDropped)
    }

    @Test
    fun bargeInDrainsOnceInterruptedDecodeHasRetired() {
        val policy = OmniVideoFrameCoalescer()
        val pending = frame(10)

        assertNull(policy.offer(pending, 10, isSpeakingOrDecoding = true))
        // Barge-in silences playback before the interrupted native unit returns.
        assertNull(policy.drain(11, isSpeakingOrDecoding = true))
        assertSame(pending, policy.drain(12, isSpeakingOrDecoding = false))
        assertNull(policy.drain(13, isSpeakingOrDecoding = false))
        assertEquals(0L, policy.snapshot().forcedImmediate)
    }

    @Test
    fun concurrentOffersAndDrainsNeverAdmitTheSameFrameTwice() {
        val policy = OmniVideoFrameCoalescer()
        val pool = Executors.newFixedThreadPool(8)
        val start = CountDownLatch(1)
        try {
            val jobs = (0 until 8).map { worker ->
                pool.submit(Callable {
                    check(start.await(5, TimeUnit.SECONDS))
                    val admitted = mutableListOf<OmniVideoFrameCoalescer.Frame>()
                    repeat(200) { step ->
                        if (worker < 6) {
                            // Equal capture times keep this test independent of thread scheduling.
                            val payload = byteArrayOf(worker.toByte(), step.toByte())
                            val frame = OmniVideoFrameCoalescer.Frame(OmniDuplexImage.Encoded(payload), 0, 100)
                            policy.offer(frame, 100, isSpeakingOrDecoding = step % 3 != 0)?.let(admitted::add)
                        } else {
                            policy.drain(100, isSpeakingOrDecoding = step % 2 == 0)?.let(admitted::add)
                        }
                    }
                    admitted
                })
            }
            start.countDown()
            val admitted = jobs.flatMap { it.get(10, TimeUnit.SECONDS) }.toMutableList()
            policy.drain(100, isSpeakingOrDecoding = false)?.let(admitted::add)

            val counts = policy.snapshot()
            assertEquals(admitted.size, admitted.toSet().size)
            assertEquals(admitted.size.toLong(), counts.admitted)
            assertEquals(1_200L, counts.admitted + counts.coalescedReplaced)
            assertEquals(6 * 133L, counts.deferredUntilIdle)
            assertEquals(0L, counts.staleDropped)
            assertEquals(0L, counts.forcedImmediate)
        } finally {
            pool.shutdownNow()
        }
    }
}
