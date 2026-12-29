package com.mobiinfer.demo

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class OmniDuplexPlaybackTranscriptTest {
    @Test
    fun playbackCopiesInputAndReservesRoomForFinalMarker() {
        val queue = OmniVoiceSession.PlaybackQueue(capacity = 1)
        val generation = queue.current()
        val samples = floatArrayOf(0.25f, 0.5f)
        assertTrue(queue.offer(generation, samples, 24_000, isFinal = false))
        samples.fill(0f)
        assertFalse(queue.offer(generation, samples, 24_000, isFinal = false))
        assertTrue(queue.offer(generation, samples, 24_000, isFinal = true))

        val pcm = checkNotNull(queue.poll(generation))
        assertArrayEquals(floatArrayOf(0.25f, 0.5f), pcm.samples, 0f)
        assertFalse(pcm.isFinal)
        val final = checkNotNull(queue.poll(generation))
        assertTrue(final.isFinal)
        assertTrue(final.samples.isEmpty())
        assertNull(queue.poll(generation))
    }

    @Test
    fun bargeInInvalidatesQueuedPacketsAndLateCallbacksFromTheOldGeneration() {
        val queue = OmniVoiceSession.PlaybackQueue(capacity = 1)
        val old = queue.current()
        assertTrue(queue.offer(old, floatArrayOf(1f), 24_000, isFinal = false))
        queue.discard()

        val current = queue.current()
        assertEquals(old.id + 1, current.id)
        assertNull(queue.poll(old))
        assertFalse(queue.offer(old, floatArrayOf(2f), 24_000, isFinal = true))
        assertTrue(queue.offer(current, floatArrayOf(3f), 24_000, isFinal = true))
        assertArrayEquals(floatArrayOf(3f), checkNotNull(queue.poll(current)).samples, 0f)
    }

    @Test
    fun interruptedTurnCommitsOnceAndTheNextTurnKeepsItsOwnLabel() {
        val transcript = OmniVoiceSession.DuplexTranscript()
        val turnId = transcript.turnId
        transcript.video = true
        transcript.promptLabel = "Copy visible text"
        transcript.requestId = 7L
        val interrupted = checkNotNull(transcript.finish(turnId, "  The label reads… ", interrupted = true))
        assertEquals(turnId, interrupted.id)
        assertEquals("The label reads…", interrupted.reply)
        assertEquals("Copy visible text", interrupted.promptLabel)
        assertEquals(7L, interrupted.requestId)
        assertTrue(interrupted.video)
        assertTrue(interrupted.interrupted)
        assertNull(transcript.finish(turnId, "Duplicate end callback", interrupted = false))

        transcript.video = false
        val voiceTurn = checkNotNull(transcript.finish(transcript.turnId, "Ready.", interrupted = false))
        assertEquals(turnId + 1, voiceTurn.id)
        assertEquals("", voiceTurn.promptLabel)
        assertFalse(voiceTurn.video)
    }

    @Test
    fun visionRestartContinuesTheCallTranscriptNumbering() {
        val voice = OmniVoiceSession.DuplexTranscript()
        val voiceTurn = checkNotNull(voice.finish(voice.turnId, "Voice reply", interrupted = true))
        val video = OmniVoiceSession.DuplexTranscript(firstTurnId = voice.turnId).apply { this.video = true }

        assertNull(video.finish(voiceTurn.id, "Stale voice turn", interrupted = false))
        val videoTurn = checkNotNull(video.finish(video.turnId, "Video reply", interrupted = false))
        assertEquals(voiceTurn.id + 1L, videoTurn.id)
        assertTrue(videoTurn.video)
    }

    @Test
    fun emptyListenTicksDoNotCreateTurnsButLabeledQuickActionsAreKept() {
        val transcript = OmniVoiceSession.DuplexTranscript()
        val id = transcript.turnId
        assertNull(transcript.finish(id, "  ", interrupted = false))
        assertEquals(id, transcript.turnId)

        transcript.promptLabel = "Save a note"
        val tools = setOf("save_chat_note")
        val committed = checkNotNull(transcript.finish(id, "", interrupted = false, dispatchedTools = tools))
        assertEquals(id, committed.id)
        assertEquals("Save a note", committed.promptLabel)
        assertEquals(tools, committed.dispatchedTools)
        assertNull(transcript.finish(id, "", interrupted = true, dispatchedTools = tools))
    }
}
