package com.mobiinfer.demo

import com.mobiinfer.demo.OmniVoiceSession.PlaybackBuffer
import com.mobiinfer.demo.OmniVoiceSession.PlaybackBuffer.Action
import kotlin.math.PI
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Full-duplex barge-in & interruption regression suite covering:
 * 1. All 3 barge-in sensitivity levels (HIGH / BALANCED / LOW) — monotonic threshold ordering,
 *    AEC echo bleed rejection, and prompt genuine speech triggering.
 * 2. Barge-in generation increment, 100% stale-generation audio chunk & final marker drop,
 *    immediate AudioTrack/playback flush invocation, and clean next-turn recovery from chunk 0.
 */
class OmniDuplexBargeInRegressionTest {

    @Test
    fun sensitivityPreferenceMappingRoundTripsAndDefaultsToBalanced() {
        assertEquals(DuplexBargeInSensitivity.HIGH, DuplexBargeInSensitivity.fromPrefValue("high"))
        assertEquals(DuplexBargeInSensitivity.HIGH, DuplexBargeInSensitivity.fromPrefValue(" HIGH "))
        assertEquals(DuplexBargeInSensitivity.BALANCED, DuplexBargeInSensitivity.fromPrefValue("balanced"))
        assertEquals(DuplexBargeInSensitivity.LOW, DuplexBargeInSensitivity.fromPrefValue("low"))
        assertEquals(DuplexBargeInSensitivity.LOW, DuplexBargeInSensitivity.fromPrefValue(" LoW "))
        assertEquals(DuplexBargeInSensitivity.BALANCED, DuplexBargeInSensitivity.fromPrefValue(null))
        assertEquals(DuplexBargeInSensitivity.BALANCED, DuplexBargeInSensitivity.fromPrefValue(""))
        assertEquals(DuplexBargeInSensitivity.BALANCED, DuplexBargeInSensitivity.fromPrefValue("invalid"))
    }

    @Test
    fun sensitivityThresholdsAndOnsetFramesAreStrictlyMonotonicAcrossAecAndPlaybackLevels() {
        val playbackLevels = listOf(0.0f, 0.3f, 0.6f, 1.0f)
        for (aecEnabled in listOf(true, false)) {
            for (level in playbackLevels) {
                val highMin = findMinimumTriggerRms(
                    aecEnabled = aecEnabled,
                    playbackLevel = level,
                    sensitivity = DuplexBargeInSensitivity.HIGH,
                )
                val balancedMin = findMinimumTriggerRms(
                    aecEnabled = aecEnabled,
                    playbackLevel = level,
                    sensitivity = DuplexBargeInSensitivity.BALANCED,
                )
                val lowMin = findMinimumTriggerRms(
                    aecEnabled = aecEnabled,
                    playbackLevel = level,
                    sensitivity = DuplexBargeInSensitivity.LOW,
                )

                assertTrue(
                    "Expected HIGH ($highMin) < BALANCED ($balancedMin) for aec=$aecEnabled level=$level",
                    highMin < balancedMin,
                )
                assertTrue(
                    "Expected BALANCED ($balancedMin) < LOW ($lowMin) for aec=$aecEnabled level=$level",
                    balancedMin < lowMin,
                )

                // Check onset on clear speech above every RMS floor.
                val highOnset = measureOnsetFrames(
                    rms = 0.12,
                    aecEnabled = aecEnabled,
                    playbackLevel = level,
                    sensitivity = DuplexBargeInSensitivity.HIGH,
                )
                val balancedOnset = measureOnsetFrames(
                    rms = 0.12,
                    aecEnabled = aecEnabled,
                    playbackLevel = level,
                    sensitivity = DuplexBargeInSensitivity.BALANCED,
                )
                val lowOnset = measureOnsetFrames(
                    rms = 0.12,
                    aecEnabled = aecEnabled,
                    playbackLevel = level,
                    sensitivity = DuplexBargeInSensitivity.LOW,
                )

                val expected = if (aecEnabled) listOf(3, 5, 7) else listOf(4, 6, 8)
                assertEquals(expected, listOf(highOnset, balancedOnset, lowOnset))
            }
        }
    }

    @Test
    fun aecEchoBleedBelowThresholdNeverFalseTriggersWhileGenuineUserSpeechTriggersPromptly() {
        data class Case(
            val sensitivity: DuplexBargeInSensitivity,
            val echoBleedRms: Double,
            val genuineSpeechRms: Double,
            val expectedOnsetFrames: Int,
        )

        val cases = listOf(
            Case(DuplexBargeInSensitivity.HIGH, echoBleedRms = 0.011, genuineSpeechRms = 0.016, expectedOnsetFrames = 3),
            Case(DuplexBargeInSensitivity.BALANCED, echoBleedRms = 0.016, genuineSpeechRms = 0.024, expectedOnsetFrames = 5),
            Case(DuplexBargeInSensitivity.LOW, echoBleedRms = 0.024, genuineSpeechRms = 0.034, expectedOnsetFrames = 7),
        )

        for (c in cases) {
            val vad = OmniAudioVad()
            // 20 consecutive frames (400 ms) of AEC echo bleed must NEVER trigger false barge-in.
            val echo = voice(20, c.echoBleedRms)
            repeat(20) { frame ->
                val active = vad.processFrame(
                    echo,
                    offset = frame * FRAME_SIZE,
                    playing = true,
                    playbackLevel = 0.5f,
                    aecEnabled = true,
                    sensitivity = c.sensitivity,
                )
                assertFalse("False positive on ${c.sensitivity} frame=$frame", active)
                assertFalse("False bargeIn pulse on ${c.sensitivity} frame=$frame", vad.bargeIn)
            }

            // Genuine user speech above threshold triggers bargeIn at exact expectedOnsetFrames and pulses once.
            val speech = voice(8, c.genuineSpeechRms)
            var pulseCount = 0
            var triggerFrame = -1
            repeat(8) { frame ->
                vad.processFrame(
                    speech,
                    offset = frame * FRAME_SIZE,
                    playing = true,
                    playbackLevel = 0.5f,
                    aecEnabled = true,
                    sensitivity = c.sensitivity,
                )
                if (vad.bargeIn) {
                    pulseCount++
                    if (triggerFrame == -1) triggerFrame = frame + 1
                }
            }
            assertEquals("Pulse count for ${c.sensitivity}", 1, pulseCount)
            assertEquals("Onset frame count for ${c.sensitivity}", c.expectedOnsetFrames, triggerFrame)
        }
    }

    @Test
    fun balancedPlaybackIgnoresShortBurstsEvenWhenTheyContainVoicing() {
        for (aecEnabled in listOf(true, false)) {
            for (burstFrames in 2..3) {
                // A cough-like voiced burst can pass the spectral gate but is too short.
                val burst = voice(burstFrames, 0.15).copyOf(12 * FRAME_SIZE)
                assertFalse(triggersBargeIn(OmniAudioVad(), burst, aecEnabled, sensitivity = DuplexBargeInSensitivity.BALANCED))
            }
        }
    }

    @Test
    fun balancedPlaybackRejectsSustainedAperiodicRustleAndAcceptsVoicedSpeech() {
        val broadband = noise(21, 0.16)
        // Smooth white noise to put its ZCR and difference energy in the speech band.
        val rustle = ShortArray(20 * FRAME_SIZE) { sample ->
            var sum = 0
            for (tap in 0 until 8) sum += broadband[sample + tap]
            (sum / 4).toShort()
        }
        val idleVad = OmniAudioVad()
        assertTrue(OmniAudioVad.hasAudibleSpeech(rustle))
        assertFalse(idleVad.processFrame(rustle))
        assertTrue(idleVad.processFrame(rustle, FRAME_SIZE))

        for (aecEnabled in listOf(true, false)) {
            val vad = OmniAudioVad()
            repeat(20) { frame ->
                assertFalse(vad.processFrame(rustle, frame * FRAME_SIZE, playing = true, aecEnabled = aecEnabled))
                assertTrue(vad.frameRms > 0.07)
                assertFalse(vad.bargeIn)
            }
            assertEquals(
                if (aecEnabled) 5 else 6,
                measureOnsetFrames(0.10, aecEnabled, 0.5f, DuplexBargeInSensitivity.BALANCED),
            )
        }
    }

    @Test
    fun noisyRoomSnrGateMaintainsMonotonicOrderingAcrossSensitivities() {
        val roomNoise = noise(150, 0.015, seed = 42)
        val highVad = OmniAudioVad()
        val balancedVad = OmniAudioVad()
        val lowVad = OmniAudioVad()
        repeat(150) { frame ->
            assertFalse(highVad.processFrame(roomNoise, frame * FRAME_SIZE))
            assertFalse(balancedVad.processFrame(roomNoise, frame * FRAME_SIZE))
            assertFalse(lowVad.processFrame(roomNoise, frame * FRAME_SIZE))
        }

        // With roomFloor ~ 0.015 and AEC playbackLevel = 0f:
        //   HIGH     SNR gate ~ 0.015 * 2.8 * 0.88 = 0.0370
        //   BALANCED SNR gate ~ 0.015 * 2.8        = 0.0420
        //   LOW      SNR gate ~ 0.015 * 2.8 * 1.15 = 0.0483
        val softVoice = tone(9, 0.039, 240)
        assertTrue(triggersBargeIn(highVad, softVoice, aecEnabled = true, sensitivity = DuplexBargeInSensitivity.HIGH))
        assertFalse(triggersBargeIn(balancedVad, softVoice, aecEnabled = true, sensitivity = DuplexBargeInSensitivity.BALANCED))
        assertFalse(triggersBargeIn(lowVad, softVoice, aecEnabled = true, sensitivity = DuplexBargeInSensitivity.LOW))

        val midVoice = tone(9, 0.045, 240)
        assertTrue(triggersBargeIn(balancedVad, midVoice, aecEnabled = true, sensitivity = DuplexBargeInSensitivity.BALANCED))
        assertFalse(triggersBargeIn(lowVad, midVoice, aecEnabled = true, sensitivity = DuplexBargeInSensitivity.LOW))

        val strongVoice = tone(9, 0.054, 240)
        assertTrue(triggersBargeIn(lowVad, strongVoice, aecEnabled = true, sensitivity = DuplexBargeInSensitivity.LOW))
    }

    @Test
    fun bargeInIncrementsGenerationDropsAllStaleAudioInvokesFlushAndRecoversCleanlyOnNextTurn() {
        val queue = OmniVoiceSession.PlaybackQueue(capacity = 8)
        val buffer = PlaybackBuffer()
        val continuity = OmniVoiceSession.PlaybackContinuityStats()
        val transcript = OmniVoiceSession.DuplexTranscript()
        val vad = OmniAudioVad()

        var flushCallbackCount = 0
        val flushedGenerations = mutableListOf<Long>()
        var nativeGenerationCounter = 10L

        // Turn 1: AI starts speaking on gen0 (nativeGen = 10).
        val gen0 = queue.current()
        val turn0Id = transcript.turnId
        assertTrue(queue.offer(gen0, FloatArray(20_160) { 0.2f }, 24_000, isFinal = false, nativeGeneration = 10L))
        assertTrue(queue.offer(gen0, FloatArray(24_000) { 0.25f }, 24_000, isFinal = false, nativeGeneration = 10L))
        assertTrue(queue.offer(gen0, FloatArray(12_000) { 0.15f }, 24_000, isFinal = true, nativeGeneration = 10L))

        val t1Chunk0 = checkNotNull(queue.poll(gen0))
        val t1Buffered = t1Chunk0.samples.size.toLong() + queue.queuedFrames(gen0)
        assertEquals(
            Action.PLAY,
            buffer.onPacket(t1Buffered, isFinal = queue.hasFinal(gen0), packetWritten = false),
        )
        continuity.onPlay(1_000L)
        assertTrue(buffer.playing)

        // User barges in mid-turn via AEC-enabled VAD.
        val userSpeech = voice(5, 0.030)
        var detectedBargeIn = false
        var previousSpeech = false
        repeat(5) { frame ->
            val speech = vad.processFrame(
                userSpeech,
                offset = frame * FRAME_SIZE,
                playing = buffer.playing,
                playbackLevel = 0.6f,
                aecEnabled = true,
                sensitivity = DuplexBargeInSensitivity.BALANCED,
            )
            val decision = OmniVoiceSession.evaluateCaptureSpeechFrame(
                vadBargeIn = vad.bargeIn,
                frameHasSpeech = speech,
                prevFrameHasSpeech = previousSpeech,
                modelSpeakingTurnActive = true,
                bargeInPendingCommit = false,
                quietSpeechFrames = OmniVoiceSession.SPEECH_ONSET_QUIET_FRAMES,
                cameraEnabled = true,
            )
            previousSpeech = speech
            assertEquals(frame == 4, decision.triggerBargeIn)
            if (decision.triggerBargeIn) {
                detectedBargeIn = true
                assertFalse(decision.triggerSpeechOnsetCamera)
                assertEquals(9_600, decision.bargeInFastFlushSamples)
            }
        }
        assertTrue("Expected VAD + session decision to trigger barge-in", detectedBargeIn)

        // Execute interruptTurn flush sequence (mirrors VoicePlayback.interruptTurn + finishTurn("discarded")).
        val nextNativeGen = ++nativeGenerationCounter
        queue.discard(firstNativeGeneration = nextNativeGen)
        buffer.reset()
        continuity.reset()
        flushCallbackCount++
        flushedGenerations.add(gen0.id)

        val interruptedCommit = checkNotNull(transcript.finish(turn0Id, "正在回答中…", interrupted = true))
        assertTrue(interruptedCommit.interrupted)
        assertNull(transcript.finish(turn0Id, "重复尾包", interrupted = false))

        assertEquals(1, flushCallbackCount)
        assertEquals(listOf(gen0.id), flushedGenerations)

        val gen1 = queue.current()
        assertEquals(gen0.id + 1L, gen1.id)
        assertEquals(nextNativeGen, gen1.firstNativeGeneration)
        assertFalse(buffer.playing)
        assertFalse(buffer.draining)
        assertFalse(buffer.rebuffering)

        // Flood stale audio chunks & stale final markers from interrupted Turn 1: 100% must be dropped!
        assertNull(queue.poll(gen0))
        assertEquals(0L, queue.queuedFrames(gen0))
        assertFalse(queue.hasFinal(gen0))

        for (staleNative in 0L..10L) {
            assertFalse(queue.offer(gen0, FloatArray(24_000) { 0.9f }, 24_000, isFinal = false, nativeGeneration = staleNative))
            assertFalse(queue.offer(gen0, FloatArray(0), 24_000, isFinal = true, nativeGeneration = staleNative))
            assertFalse(queue.offer(gen1, FloatArray(24_000) { 0.9f }, 24_000, isFinal = false, nativeGeneration = staleNative))
            assertFalse(queue.offer(gen1, FloatArray(0), 24_000, isFinal = true, nativeGeneration = staleNative))
        }
        assertNull(queue.poll(gen1))
        assertEquals(0L, queue.queuedFrames(gen1))
        assertFalse(queue.hasFinal(gen1))

        // Turn 2 (gen1, nativeGen = 11) plays cleanly from chunk 0 with fresh prefill threshold (no stuck state!).
        val chunk0Pcm = FloatArray(20_160) { 0.33f }
        val chunk1Pcm = FloatArray(24_000) { 0.44f }
        assertTrue(queue.offer(gen1, chunk0Pcm, 24_000, isFinal = false, nativeGeneration = nextNativeGen))
        val p0 = checkNotNull(queue.poll(gen1))
        assertFalse(p0.isFinal)
        assertArrayEquals(chunk0Pcm, p0.samples, 0f)
        assertEquals(
            Action.WAIT,
            buffer.onPacket(p0.samples.size.toLong(), isFinal = false, packetWritten = true),
        )
        assertFalse(buffer.playing)

        assertTrue(queue.offer(gen1, chunk1Pcm, 24_000, isFinal = false, nativeGeneration = nextNativeGen))
        val p1 = checkNotNull(queue.poll(gen1))
        assertEquals(
            Action.PLAY,
            buffer.onPacket(p0.samples.size.toLong() + p1.samples.size.toLong(), isFinal = false, packetWritten = true),
        )
        assertTrue(buffer.playing)

        // Final marker drains Turn 2 cleanly.
        assertTrue(queue.offer(gen1, FloatArray(0), 24_000, isFinal = true, nativeGeneration = nextNativeGen))
        val pFinal = checkNotNull(queue.poll(gen1))
        assertTrue(pFinal.isFinal)
        assertEquals(Action.WAIT, buffer.onPacket(4_800L, isFinal = true, packetWritten = true))
        assertTrue(buffer.draining)
        assertEquals(Action.FINISH, buffer.onIdle(0L))
        assertFalse(buffer.playing)
        assertFalse(buffer.draining)
        assertFalse(buffer.rebuffering)

        val turn2Commit = checkNotNull(transcript.finish(transcript.turnId, "好的，马上处理。", interrupted = false))
        assertEquals(turn0Id + 1L, turn2Commit.id)
        assertFalse(turn2Commit.interrupted)
    }

    @Test
    fun rapidBackToBackBargeInAcrossTwentyTurnsNeverLeaksStaleAudioOrSticksState() {
        val queue = OmniVoiceSession.PlaybackQueue(capacity = 4)
        val buffer = PlaybackBuffer()
        var flushes = 0
        var nativeGen = 1L

        for (turn in 0 until 20) {
            val gen = queue.current()
            val markerSample = (turn + 1).toFloat() * 0.01f

            // Queue chunks for this turn.
            assertTrue(queue.offer(gen, FloatArray(20_160) { markerSample }, 24_000, isFinal = false, nativeGeneration = nativeGen))
            assertTrue(queue.offer(gen, FloatArray(24_000) { markerSample }, 24_000, isFinal = false, nativeGeneration = nativeGen))

            val first = checkNotNull(queue.poll(gen))
            assertEquals(markerSample, first.samples[0], 0f)

            // Exercise barge-in across all 4 playback phases: prefill, active play, rebuffering, draining.
            when (turn % 4) {
                0 -> {
                    assertEquals(Action.WAIT, buffer.onPacket(20_160L, isFinal = false, packetWritten = true))
                }
                1 -> {
                    assertEquals(Action.PLAY, buffer.onPacket(44_160L, isFinal = false, packetWritten = true))
                    assertTrue(buffer.playing)
                }
                2 -> {
                    assertEquals(Action.PLAY, buffer.onPacket(44_160L, isFinal = false, packetWritten = true))
                    assertEquals(Action.PAUSE, buffer.onIdle(OmniVoiceSession.PLAYBACK_PAUSE_CUSHION_FRAMES.toLong()))
                    assertTrue(buffer.rebuffering)
                }
                3 -> {
                    assertTrue(queue.offer(gen, FloatArray(0), 24_000, isFinal = true, nativeGeneration = nativeGen))
                    assertEquals(Action.PLAY, buffer.onPacket(44_160L, isFinal = true, packetWritten = true))
                    assertTrue(buffer.draining)
                }
            }

            // Barge-in interrupt + immediate flush.
            val staleNative = nativeGen
            nativeGen++
            queue.discard(firstNativeGeneration = nativeGen)
            buffer.reset()
            flushes++

            val nextGen = queue.current()
            assertEquals(gen.id + 1L, nextGen.id)
            assertFalse(buffer.playing)
            assertFalse(buffer.draining)
            assertFalse(buffer.rebuffering)
            assertEquals(OmniVoiceSession.PLAYBACK_PREFILL_FRAMES, buffer.startThresholdFrames)

            // Late callbacks from interrupted turn MUST be dropped.
            assertFalse(queue.offer(gen, FloatArray(4_800) { -1f }, 24_000, isFinal = false, nativeGeneration = staleNative))
            assertFalse(queue.offer(nextGen, FloatArray(4_800) { -1f }, 24_000, isFinal = true, nativeGeneration = staleNative))
            assertNull(queue.poll(gen))
            assertNull(queue.poll(nextGen))
        }

        assertEquals(20, flushes)

        // Final post-stress turn plays and drains end-to-end without any residual state corruption.
        val finalGen = queue.current()
        assertTrue(queue.offer(finalGen, FloatArray(26_000) { 0.5f }, 24_000, isFinal = true, nativeGeneration = nativeGen))
        val pkt = checkNotNull(queue.poll(finalGen))
        assertTrue(pkt.isFinal)
        assertEquals(Action.PLAY, buffer.onPacket(pkt.samples.size.toLong(), isFinal = true, packetWritten = true))
        assertEquals(Action.FINISH, buffer.onIdle(0L))
        assertFalse(buffer.playing)
        assertFalse(buffer.draining)
    }

    @Test
    fun builtInSpeakerSettleRejectsEchoWhileSteadyStateAllowsArmsLengthBalancedBargeIn() {
        // Phase 1: During initial HAL AEC settle window (< SPEAKER_AEC_SETTLE_MS), built-in
        // speaker uses conservative non-AEC + 0.85f floor to reject strong opening-syllable echo.
        val settleElapsedMs = 200L
        val settleLevel = OmniVoiceSession.resolveEffectivePlaybackLevel(
            playbackLevel = 0.20f,
            builtInSpeaker = true,
            playbackElapsedMs = settleElapsedMs,
        )
        val settleAec = OmniVoiceSession.resolveEffectivePlaybackVadAecEnabled(
            useMediaAudio = false,
            aecAttached = true,
            builtInSpeaker = true,
            communicationSpeakerActive = true,
            playbackElapsedMs = settleElapsedMs,
        )
        assertEquals(OmniVoiceSession.SPEAKER_INITIAL_LEVEL_FLOOR, settleLevel, 1e-6f)
        assertFalse(settleAec)
        val settleVad = OmniAudioVad()
        val openingEcho = voice(10, 0.042)
        repeat(10) { frame ->
            val active = settleVad.processFrame(
                openingEcho,
                offset = frame * FRAME_SIZE,
                playing = true,
                playbackLevel = settleLevel,
                aecEnabled = settleAec,
                sensitivity = DuplexBargeInSensitivity.BALANCED,
            )
            assertFalse("Opening speaker echo false-triggered on frame=$frame", active)
            assertFalse(settleVad.bargeIn)
        }

        // Phase 2: In steady-state playback (>= SPEAKER_AEC_SETTLE_MS) with aligned speakerphone
        // communication route, hardened post-#972 AEC=true rejects residual self-echo while
        // preserving legitimate arm's-length user barge-in (0.028–0.035 RMS) on BALANCED.
        val steadyElapsedMs = OmniVoiceSession.SPEAKER_AEC_SETTLE_MS + 350L
        val steadyAec = OmniVoiceSession.resolveEffectivePlaybackVadAecEnabled(
            useMediaAudio = false,
            aecAttached = true,
            builtInSpeaker = true,
            communicationSpeakerActive = true,
            playbackElapsedMs = steadyElapsedMs,
        )
        assertTrue(steadyAec)

        for ((rawLevel, echoRms, userRms) in listOf(
            Triple(0.85f, 0.022, 0.030),
            Triple(1.00f, 0.024, 0.032),
        )) {
            val effectiveLevel = OmniVoiceSession.resolveEffectivePlaybackLevel(
                playbackLevel = rawLevel,
                builtInSpeaker = true,
                playbackElapsedMs = steadyElapsedMs,
            )
            assertEquals(rawLevel, effectiveLevel, 1e-6f)

            val steadyVad = OmniAudioVad()
            val residualEcho = voice(20, echoRms)
            repeat(20) { frame ->
                val active = steadyVad.processFrame(
                    residualEcho,
                    offset = frame * FRAME_SIZE,
                    playing = true,
                    playbackLevel = effectiveLevel,
                    aecEnabled = steadyAec,
                    sensitivity = DuplexBargeInSensitivity.BALANCED,
                )
                assertFalse("Residual echo false-triggered at level=$rawLevel frame=$frame", active)
                assertFalse(steadyVad.bargeIn)
            }

            val armsLengthUserSpeech = voice(8, userRms)
            var triggerFrame = -1
            var pulseCount = 0
            repeat(8) { frame ->
                steadyVad.processFrame(
                    armsLengthUserSpeech,
                    offset = frame * FRAME_SIZE,
                    playing = true,
                    playbackLevel = effectiveLevel,
                    aecEnabled = steadyAec,
                    sensitivity = DuplexBargeInSensitivity.BALANCED,
                )
                if (steadyVad.bargeIn) {
                    pulseCount++
                    if (triggerFrame == -1) triggerFrame = frame + 1
                }
            }
            assertEquals("Expected single barge-in pulse at level=$rawLevel", 1, pulseCount)
            assertEquals("Expected 100ms (5-frame) AEC onset at level=$rawLevel", 5, triggerFrame)
        }

        // Phase 3: If communication speakerphone route failed/is unaligned, steady-state stays
        // conservative (aecEnabled=false) and rejects higher unaligned echo bleed.
        val unalignedAec = OmniVoiceSession.resolveEffectivePlaybackVadAecEnabled(
            useMediaAudio = false,
            aecAttached = true,
            builtInSpeaker = true,
            communicationSpeakerActive = false,
            playbackElapsedMs = steadyElapsedMs,
        )
        assertFalse(unalignedAec)
        val unalignedVad = OmniAudioVad()
        val unalignedEcho = voice(12, 0.042)
        repeat(12) { frame ->
            assertFalse(
                unalignedVad.processFrame(
                    unalignedEcho,
                    offset = frame * FRAME_SIZE,
                    playing = true,
                    playbackLevel = 0.85f,
                    aecEnabled = unalignedAec,
                    sensitivity = DuplexBargeInSensitivity.BALANCED,
                ),
            )
            assertFalse(unalignedVad.bargeIn)
        }
    }

    private fun findMinimumTriggerRms(
        aecEnabled: Boolean,
        playbackLevel: Float,
        sensitivity: DuplexBargeInSensitivity,
    ): Double {
        var rms = 0.0020
        while (rms <= 0.1200) {
            val vad = OmniAudioVad()
            if (triggersBargeIn(vad, voice(8, rms), aecEnabled, playbackLevel, sensitivity)) {
                return rms
            }
            rms += 0.0005
        }
        error("Speech never triggered barge-in up to 0.12 RMS for aec=$aecEnabled level=$playbackLevel sens=$sensitivity")
    }

    private fun measureOnsetFrames(
        rms: Double,
        aecEnabled: Boolean,
        playbackLevel: Float,
        sensitivity: DuplexBargeInSensitivity,
    ): Int {
        val vad = OmniAudioVad()
        val speech = voice(8, rms)
        repeat(8) { frame ->
            vad.processFrame(
                speech,
                offset = frame * FRAME_SIZE,
                playing = true,
                playbackLevel = playbackLevel,
                aecEnabled = aecEnabled,
                sensitivity = sensitivity,
            )
            if (vad.bargeIn) return frame + 1
        }
        error("Speech at rms=$rms did not trigger barge-in")
    }

    private fun triggersBargeIn(
        vad: OmniAudioVad,
        pcm: ShortArray,
        aecEnabled: Boolean,
        playbackLevel: Float = 0f,
        sensitivity: DuplexBargeInSensitivity,
    ): Boolean {
        val frames = pcm.size / FRAME_SIZE
        repeat(frames) { frame ->
            vad.processFrame(
                pcm,
                offset = frame * FRAME_SIZE,
                playing = true,
                playbackLevel = playbackLevel,
                aecEnabled = aecEnabled,
                sensitivity = sensitivity,
            )
            if (vad.bargeIn) return true
        }
        return false
    }

    private fun tone(frames: Int, rms: Double, hz: Int): ShortArray =
        ShortArray(frames * FRAME_SIZE) { pcm16(rms * sqrt(2.0) * sin(2 * PI * hz * it / 16_000)) }

    private fun voice(frames: Int, rms: Double): ShortArray = ShortArray(frames * FRAME_SIZE) { sample ->
        val t = sample / 16_000.0
        val envelope = 1 + 0.12 * sin(2 * PI * 5 * t)
        val harmonics = 0.7 * sin(2 * PI * 160 * t) +
            0.48 * sin(2 * PI * 480 * t) + 0.32 * sin(2 * PI * 1120 * t)
        pcm16(rms * sqrt(2.0 / (0.7 * 0.7 + 0.48 * 0.48 + 0.32 * 0.32)) * envelope * harmonics)
    }

    private fun noise(frames: Int, rms: Double, seed: Int = 11): ShortArray {
        val random = Random(seed)
        return ShortArray(frames * FRAME_SIZE) { pcm16(rms * sqrt(3.0) * (2 * random.nextDouble() - 1)) }
    }

    private fun pcm16(sample: Double): Short = (sample * 32768).roundToInt().coerceIn(-32_768, 32_767).toShort()

    private companion object {
        const val FRAME_SIZE = OmniAudioVad.FRAME_SAMPLES
    }
}
