package com.mobiinfer.demo

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OmniPendingSpeechTest {
    @Test
    fun partialCaptureSurvivesPoolReuseAndIsDeliveredOnlyOnce() {
        val speech = OmniPendingSpeech(capacity = 4)
        val capture = floatArrayOf(0.5f, -0.25f, 0.75f, 1f)
        speech.offer(capture, 3, capturedAtMs = 100L, micGen = 7L)
        capture.fill(0f)

        for (busy in 3 downTo 2) {
            assertFalse(speech.trySubmit(200L, 7L, false, busy) { _, _ -> error("Queue full") })
            assertTrue(speech.pending)
        }
        var sent = 0
        assertTrue(speech.trySubmit(300L, 7L, false, 1) { pcm, count ->
            assertEquals(3, count)
            assertArrayEquals(floatArrayOf(0.5f, -0.25f, 0.75f), pcm.copyOf(count), 0f)
            sent++
            true
        })
        assertEquals(1, sent)
        assertFalse(speech.pending)
        assertFalse(speech.trySubmit(400L, 7L, false, 0) { _, _ -> error("Duplicate submission") })
    }

    @Test
    fun newerCaptureReplacesSamplesLengthAndDeadline() {
        val speech = OmniPendingSpeech(capacity = 4, maxAgeMs = 100L)
        speech.offer(floatArrayOf(1f, 1f, 1f, 1f), 4, capturedAtMs = 100L, micGen = 3L)
        speech.offer(floatArrayOf(0.25f, 0.5f), 2, capturedAtMs = 190L, micGen = 3L)

        assertTrue(speech.trySubmit(290L, 3L, false, 0) { pcm, count ->
            assertEquals(2, count)
            assertArrayEquals(floatArrayOf(0.25f, 0.5f), pcm.copyOf(count), 0f)
            true
        })
        assertFalse(speech.pending)
    }

    @Test
    fun rejectedSubmissionRetriesAfterAnotherFrameCompletes() {
        val speech = OmniPendingSpeech(capacity = 2)
        speech.offer(floatArrayOf(0.25f, -0.5f), 2, capturedAtMs = 100L, micGen = 7L)
        val attempts = mutableListOf<List<Float>>()
        val submit = { pcm: FloatArray, count: Int ->
            attempts.add(pcm.take(count))
            attempts.size == 2
        }
        assertFalse(speech.trySubmit(200L, 7L, false, 1, submit))
        assertTrue(speech.pending)
        assertTrue(speech.trySubmit(300L, 7L, false, 0, submit))
        assertFalse(speech.pending)
        assertEquals(List(2) { listOf(0.25f, -0.5f) }, attempts)
    }

    @Test
    fun rejectionOnAnIdleEngineDoesNotRetryForever() {
        val speech = OmniPendingSpeech(capacity = 1)
        speech.offer(floatArrayOf(1f), 1, capturedAtMs = 100L, micGen = 7L)
        var attempts = 0
        assertFalse(speech.trySubmit(200L, 7L, false, 0) { _, _ ->
            attempts++
            false
        })
        assertEquals(1, attempts)
        assertFalse(speech.pending)
        assertFalse(speech.trySubmit(300L, 7L, false, 0) { _, _ -> error("Retry on idle engine") })
    }

    @Test
    fun expiryClockRollbackMuteAndGenerationChangeDiscardEvenWhileBusy() {
        fun checkDiscard(nowMs: Long, micGen: Long = 7L, muted: Boolean = false) {
            for (inFlight in 0..2) {
                val speech = OmniPendingSpeech(capacity = 1)
                speech.offer(floatArrayOf(1f), 1, capturedAtMs = 100L, micGen = 7L)
                assertFalse(speech.trySubmit(nowMs, micGen, muted, inFlight) { _, _ -> error("Stale audio") })
                assertFalse(speech.pending)
                assertFalse(speech.trySubmit(200L, 7L, false, 0) { _, _ -> error("Resurrected audio") })
            }
        }
        checkDiscard(nowMs = 1_601L)
        checkDiscard(nowMs = 99L)
        checkDiscard(nowMs = 150L, muted = true)
        checkDiscard(nowMs = 150L, micGen = 8L)
    }

    @Test
    fun clearingOnInterruptionAllowsFreshSpeechWithTheSameMicGeneration() {
        val speech = OmniPendingSpeech(capacity = 1)
        speech.offer(floatArrayOf(1f), 1, capturedAtMs = 100L, micGen = 7L)
        speech.clear()
        assertFalse(speech.pending)
        assertFalse(speech.trySubmit(200L, 7L, false, 0) { _, _ -> error("Pre-interruption audio") })
        speech.offer(floatArrayOf(-1f), 1, capturedAtMs = 300L, micGen = 7L)
        assertTrue(speech.trySubmit(400L, 7L, false, 0) { pcm, count ->
            assertEquals(1, count)
            assertEquals(-1f, pcm[0], 0f)
            true
        })
    }
}
