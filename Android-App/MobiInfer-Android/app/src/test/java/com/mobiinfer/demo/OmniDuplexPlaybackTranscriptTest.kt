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
    fun playbackQueueTracksQueuedFramesAndFinalMarkerAcrossMultipleTurns() {
        val queue = OmniVoiceSession.PlaybackQueue(capacity = 4)
        val gen = queue.current()
        assertEquals(0L, queue.queuedFrames(gen))
        assertFalse(queue.hasFinal(gen))

        // Turn 1: two PCM chunks + empty final marker.
        assertTrue(queue.offer(gen, FloatArray(9_360), 24_000, isFinal = false))
        assertEquals(9_360L, queue.queuedFrames(gen))
        assertFalse(queue.hasFinal(gen))

        assertTrue(queue.offer(gen, FloatArray(12_480), 24_000, isFinal = false))
        assertEquals(21_840L, queue.queuedFrames(gen))
        assertTrue(queue.offer(gen, FloatArray(0), 24_000, isFinal = true))
        assertTrue(queue.hasFinal(gen))

        checkNotNull(queue.poll(gen))
        assertEquals(12_480L, queue.queuedFrames(gen))
        assertTrue(queue.hasFinal(gen))
        checkNotNull(queue.poll(gen))
        assertEquals(0L, queue.queuedFrames(gen))
        assertTrue(queue.hasFinal(gen))
        val turn1Final = checkNotNull(queue.poll(gen))
        assertTrue(turn1Final.isFinal)
        // Draining Turn 1 on the SAME Generation must clear hasFinal()!
        assertFalse(queue.hasFinal(gen))

        // Turn 2 on the SAME Generation (normal drained turn without discard()):
        // must still enforce 1,050 ms prefill and 1,200 ms post-pause rebuffer hysteresis!
        val buffer = PlaybackBuffer()
        assertTrue(queue.offer(gen, FloatArray(20_160), 24_000, isFinal = false))
        val turn2Chunk1 = checkNotNull(queue.poll(gen))
        assertFalse(turn2Chunk1.isFinal)
        assertFalse(queue.hasFinal(gen))
        assertEquals(
            Action.WAIT,
            buffer.onPacket(
                bufferedFrames = turn2Chunk1.samples.size.toLong() + queue.queuedFrames(gen),
                isFinal = turn2Chunk1.isFinal || queue.hasFinal(gen),
                packetWritten = false,
            ),
        )
        assertTrue(queue.offer(gen, FloatArray(24_000), 24_000, isFinal = false))
        assertEquals(
            Action.PLAY,
            buffer.onPacket(
                bufferedFrames = turn2Chunk1.samples.size.toLong() + queue.queuedFrames(gen),
                isFinal = turn2Chunk1.isFinal || queue.hasFinal(gen),
                packetWritten = false,
            ),
        )
        assertEquals(Action.PAUSE, buffer.onIdle(OmniVoiceSession.PLAYBACK_PAUSE_CUSHION_FRAMES.toLong()))
        assertTrue(buffer.rebuffering)
        assertEquals(
            Action.WAIT,
            buffer.onPacket(
                bufferedFrames = OmniVoiceSession.PLAYBACK_PREFILL_FRAMES,
                isFinal = queue.hasFinal(gen),
                packetWritten = false,
            ),
        )
        assertEquals(
            Action.PLAY,
            buffer.onPacket(
                bufferedFrames = OmniVoiceSession.PLAYBACK_REBUFFER_FRAMES,
                isFinal = queue.hasFinal(gen),
                packetWritten = false,
            ),
        )

        queue.discard()
        assertEquals(0L, queue.queuedFrames(gen))
        assertFalse(queue.hasFinal(gen))
        assertEquals(0L, queue.queuedFrames(queue.current()))
        assertFalse(queue.hasFinal(queue.current()))
    }

    @Test
    fun finalPacketSkipsAudioTrackStopWhenFollowUpAudioIsAlreadyQueued() {
        val queue = OmniVoiceSession.PlaybackQueue(capacity = 4)
        val gen = queue.current()
        val buffer = PlaybackBuffer()

        // Turn A final chunk + Turn B follow-up chunk already queued on the same generation.
        assertTrue(queue.offer(gen, FloatArray(12_000), 24_000, isFinal = true))
        assertTrue(queue.offer(gen, FloatArray(12_000), 24_000, isFinal = true))

        val first = checkNotNull(queue.poll(gen))
        assertTrue(first.isFinal)
        val followUpFrames = queue.queuedFrames(gen)
        assertEquals(12_000L, followUpFrames)
        assertFalse(OmniVoiceSession.shouldStopTrackOnFinalPacket(first.isFinal, followUpFrames))
        assertEquals(
            Action.PLAY,
            buffer.onPacket(
                bufferedFrames = followUpFrames,
                isFinal = first.isFinal || queue.hasFinal(gen),
                packetWritten = OmniVoiceSession.shouldStopTrackOnFinalPacket(first.isFinal, followUpFrames),
            ),
        )
        assertTrue(buffer.playing)
        assertFalse(buffer.draining)

        // Once the follow-up final packet is polled and queue is empty, AudioTrack stops and drains cleanly.
        val second = checkNotNull(queue.poll(gen))
        assertTrue(second.isFinal)
        assertEquals(0L, queue.queuedFrames(gen))
        assertTrue(OmniVoiceSession.shouldStopTrackOnFinalPacket(second.isFinal, queue.queuedFrames(gen)))
        assertEquals(
            Action.WAIT,
            buffer.onPacket(
                bufferedFrames = 4_800L,
                isFinal = second.isFinal,
                packetWritten = true,
            ),
        )
        assertTrue(buffer.draining)
    }

    @Test
    fun playbackContinuityStatsTracksPausesAndResetsCleanly() {
        val stats = OmniVoiceSession.PlaybackContinuityStats()
        stats.onPlay(1_000L)
        assertEquals(1_000L, stats.playStartedMs)
        assertEquals(0, stats.pauseCount)
        assertEquals(0L, stats.totalPauseMs)
        assertEquals(0L, stats.maxPauseMs)

        stats.onPause(1_500L)
        stats.onPlay(1_720L)
        stats.onPause(2_700L)
        stats.onPlay(3_050L)
        assertEquals(2, stats.pauseCount)
        assertEquals(570L, stats.totalPauseMs)
        assertEquals(350L, stats.maxPauseMs)

        stats.reset()
        assertEquals(0, stats.pauseCount)
        assertEquals(0L, stats.totalPauseMs)
        assertEquals(0L, stats.maxPauseMs)
        assertEquals(0L, stats.playStartedMs)
    }

    @Test
    fun starvationPausesWithFramesRemainingAndResumesAfterRebufferHysteresis() {
        val buffer = PlaybackBuffer()
        val prefill = OmniVoiceSession.PLAYBACK_PREFILL_FRAMES
        val rebuffer = OmniVoiceSession.PLAYBACK_REBUFFER_FRAMES
        val cushion = OmniVoiceSession.PLAYBACK_PAUSE_CUSHION_FRAMES.toLong()
        assertTrue(prefill == 25_200L)
        assertTrue(rebuffer == 28_800L)
        assertTrue(rebuffer > prefill)

        // Initial start requires 1,050 ms prefill so a single 840 ms Chunk 1 waits for Chunk 2.
        assertEquals(Action.WAIT, buffer.onPacket(20_160L, isFinal = false, packetWritten = false))
        assertEquals(Action.WAIT, buffer.onPacket(prefill - 1L, isFinal = false, packetWritten = true))
        assertEquals(Action.PLAY, buffer.onPacket(prefill, isFinal = false, packetWritten = true))
        assertFalse(buffer.rebuffering)
        assertEquals(Action.WAIT, buffer.onIdle(cushion + 1L))
        assertEquals(Action.PAUSE, buffer.onIdle(cushion))
        assertFalse(buffer.playing)
        assertTrue(buffer.rebuffering)
        assertEquals(Action.WAIT, buffer.onIdle(cushion))

        // After a starvation pause, hysteresis raises the restart threshold to 1,200 ms
        // (surviving cushion frames still count toward the restart threshold).
        assertEquals(Action.WAIT, buffer.onPacket(prefill, isFinal = false, packetWritten = true))
        assertEquals(Action.WAIT, buffer.onPacket(rebuffer - 1L, isFinal = false, packetWritten = true))
        assertEquals(Action.PLAY, buffer.onPacket(rebuffer, isFinal = false, packetWritten = true))
        assertFalse(buffer.rebuffering)
        assertEquals(Action.PAUSE, buffer.onIdle(cushion))
        assertTrue(buffer.rebuffering)

        // Final marker starts playback immediately even below the rebuffer threshold.
        assertEquals(Action.PLAY, buffer.onPacket(cushion, isFinal = true, packetWritten = true))
        assertFalse(buffer.rebuffering)
        assertEquals(Action.WAIT, buffer.onIdle(cushion))
        assertEquals(Action.FINISH, buffer.onIdle(0))

        // Next turn resets back to the initial 1,050 ms prefill threshold.
        assertEquals(prefill, buffer.startThresholdFrames)
        assertEquals(Action.PLAY, buffer.onPacket(prefill, isFinal = false, packetWritten = true))
    }

    @Test
    fun bargeInInvalidatesQueuedPacketsAndLateCallbacksFromTheOldGeneration() {
        val queue = OmniVoiceSession.PlaybackQueue(capacity = 2)
        val buffer = PlaybackBuffer()
        val old = queue.current()
        assertTrue(queue.offer(old, floatArrayOf(1f), 24_000, isFinal = false))
        assertTrue(queue.offer(old, floatArrayOf(), 24_000, isFinal = true))
        assertEquals(Action.PLAY, buffer.onPacket(OmniVoiceSession.PLAYBACK_PREFILL_FRAMES, isFinal = false, packetWritten = true))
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
