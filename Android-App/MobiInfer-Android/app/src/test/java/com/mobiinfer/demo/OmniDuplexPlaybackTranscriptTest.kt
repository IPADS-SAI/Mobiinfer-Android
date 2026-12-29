package com.mobiinfer.demo

import com.mobiinfer.demo.OmniVoiceSession.PlaybackBuffer
import com.mobiinfer.demo.OmniVoiceSession.PlaybackBuffer.Action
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
    fun emptyFinalMarkerStartsAndDrainsShortBufferedAudio() {
        val queue = OmniVoiceSession.PlaybackQueue(capacity = 1)
        val generation = queue.current()
        val buffer = PlaybackBuffer()
        assertEquals(Action.WAIT, buffer.onPacket(480, isFinal = false, packetWritten = true))
        assertEquals(Action.WAIT, buffer.onIdle(480))

        assertTrue(queue.offer(generation, floatArrayOf(), 24_000, isFinal = true))
        val marker = checkNotNull(queue.poll(generation))
        assertTrue(marker.samples.isEmpty())
        assertEquals(Action.PLAY, buffer.onPacket(480, marker.isFinal, packetWritten = true))
        assertTrue(buffer.draining)
        assertEquals(Action.WAIT, buffer.onIdle(1))
        assertEquals(Action.FINISH, buffer.onIdle(0))
        assertFalse(buffer.playing)
        assertFalse(buffer.draining)
        assertEquals(Action.FINISH, buffer.onPacket(0, marker.isFinal, packetWritten = true))
    }

    @Test
    fun starvationPausesWithFramesRemainingAndResumesAfterRefill() {
        val buffer = PlaybackBuffer()
        assertEquals(Action.WAIT, buffer.onPacket(5_759, isFinal = false, packetWritten = true))
        assertEquals(Action.PLAY, buffer.onPacket(5_760, isFinal = false, packetWritten = true))
        assertEquals(Action.WAIT, buffer.onIdle(1_201))
        assertEquals(Action.PAUSE, buffer.onIdle(1_200))
        assertFalse(buffer.playing)
        assertEquals(Action.WAIT, buffer.onIdle(1_200))

        // The 1,200 queued frames survive the pause and count toward the restart threshold.
        assertEquals(Action.WAIT, buffer.onPacket(1_200 + 4_559, isFinal = false, packetWritten = true))
        assertEquals(Action.PLAY, buffer.onPacket(1_200 + 4_560, isFinal = false, packetWritten = true))
        assertEquals(Action.PAUSE, buffer.onIdle(1_200))
        assertEquals(Action.PLAY, buffer.onPacket(1_200, isFinal = true, packetWritten = true))
        assertEquals(Action.WAIT, buffer.onIdle(1_200))
        assertEquals(Action.FINISH, buffer.onIdle(0))
    }

    @Test
    fun bargeInInvalidatesQueuedPacketsAndLateCallbacksFromTheOldGeneration() {
        val queue = OmniVoiceSession.PlaybackQueue(capacity = 2)
        val buffer = PlaybackBuffer()
        val old = queue.current()
        assertTrue(queue.offer(old, floatArrayOf(1f), 24_000, isFinal = false))
        assertTrue(queue.offer(old, floatArrayOf(), 24_000, isFinal = true))
        assertEquals(Action.PLAY, buffer.onPacket(5_760, isFinal = false, packetWritten = true))
        queue.discard(firstNativeGeneration = 8)
        buffer.reset()

        val current = queue.current()
        assertEquals(old.id + 1, current.id)
        assertNull(queue.poll(old))
        assertFalse(queue.offer(old, floatArrayOf(), 24_000, isFinal = true))
        assertFalse(queue.offer(current, floatArrayOf(), 24_000, isFinal = true, nativeGeneration = 7))
        assertFalse(queue.offer(current, floatArrayOf(1f), 24_000, isFinal = false, nativeGeneration = 7))
        assertTrue(queue.offer(current, floatArrayOf(3f), 24_000, isFinal = false, nativeGeneration = 8))
        val next = checkNotNull(queue.poll(current))
        assertArrayEquals(floatArrayOf(3f), next.samples, 0f)
        assertEquals(Action.WAIT, buffer.onPacket(next.samples.size.toLong(), next.isFinal, packetWritten = true))
        assertNull(queue.poll(current))
    }

    @Test
    fun shortLegacyFinalPadsToTrackThresholdAndDrains() {
        val buffer = PlaybackBuffer()
        val pending = 480L
        val threshold = 12_000
        assertEquals(Action.WAIT, buffer.onPacket(pending, isFinal = false, packetWritten = true))
        assertEquals(threshold - pending.toInt(), buffer.finalPaddingFrames(pending, threshold))
        assertEquals(0, buffer.finalPaddingFrames(0, threshold))
        assertEquals(0, buffer.finalPaddingFrames(threshold.toLong(), threshold))
        assertEquals(Action.PLAY, buffer.onPacket(threshold.toLong(), isFinal = true, packetWritten = true))
        assertEquals(Action.WAIT, buffer.onIdle(480))
        assertEquals(Action.FINISH, buffer.onIdle(0))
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
