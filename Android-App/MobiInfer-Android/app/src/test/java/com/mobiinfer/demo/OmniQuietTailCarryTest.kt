package com.mobiinfer.demo

import kotlin.math.PI
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OmniQuietTailCarryTest {
    private val rate = 16_000
    private val tail = OmniVoiceSession.DuplexQuietTail(rate)
    private val vad = OmniAudioVad()

    private fun frames(durationMs: Int, speech: Boolean = false) {
        repeat(durationMs / 20) { tail.onFrame(speech, rate / 50, voiceOnly = false, vad = vad) }
    }

    private fun ready(unitMs: Int): Boolean = tail.isReady(unitMs * rate / 1_000)

    private val silence = FloatArray(OmniAudioVad.FRAME_SAMPLES)
    private val clear = tone(0.04f)
    private val soft = tone(0.005f)

    private fun tone(peak: Float) = FloatArray(OmniAudioVad.FRAME_SAMPLES) {
        peak * sin(2 * PI * 200 * it / rate).toFloat()
    }

    private fun flushMs(input: List<FloatArray>, blockedFrame: Int = -1): Int {
        vad.reset()
        tail.reset()
        for (index in 0 until 100) {
            val pcm = input.getOrElse(index) { silence }
            tail.onFrame(vad.processFrame(pcm), pcm.size, voiceOnly = index != blockedFrame, vad = vad)
            val samples = (index % 50 + 1) * pcm.size
            if (tail.isReady(samples)) return (index + 1) * 20
            if (samples == rate) tail.onUnitFlushed(quietTailReady = false)
        }
        error("No quiet-tail flush")
    }

    @Test
    fun cleanVoiceSavesOneStepAfterVadHangoverAtEveryAlignment() {
        for (frames in 2..6) {
            val speech = List(frames) { clear }
            val expected = (frames * 20 + 80 + 260 + 99) / 100 * 100
            assertEquals(expected, flushMs(speech))
            assertEquals(expected + 100, flushMs(speech, blockedFrame = 1))
        }
    }

    @Test
    fun softSpeechNoisyTailAndUnconfirmedNewSyllableKeepFullTail() {
        val hiss = FloatArray(silence.size) { if (it % 2 == 0) 0.006f else -0.006f }
        val phrase = listOf(clear, clear) + List(6) { silence }
        assertEquals(500, flushMs(listOf(soft, soft)))
        assertEquals(500, flushMs(phrase + hiss))
        assertEquals(500, flushMs(phrase + soft))
        assertEquals(700, flushMs(phrase + listOf(soft, soft)))
    }

    @Test
    fun loudHangoverCannotQualifySoftSpeechAndHighNoiseFloorKeepsFullTail() {
        val hiss = FloatArray(silence.size) { if (it % 2 == 0) 0.012f else -0.012f }
        assertEquals(500, flushMs(listOf(soft, soft, hiss)))
        assertEquals(900, flushMs(List(20) { hiss } + listOf(clear, clear)))
    }

    @Test
    fun playbackOrVisionVetoSurvivesBothOnsetAndTailAcrossUnitCap() {
        val splitOnset = List(49) { silence } + listOf(clear, clear)
        assertEquals(1_400, flushMs(splitOnset))
        assertEquals(1_500, flushMs(splitOnset, blockedFrame = 49))

        val splitTail = List(35) { silence } + listOf(clear, clear)
        assertEquals(1_100, flushMs(splitTail))
        for (blocked in listOf(36, 48, 54)) {
            assertEquals(1_200, flushMs(splitTail, blockedFrame = blocked))
        }
    }

    @Test
    fun speechThenQuietFlushesAtTheAlignedBoundary() {
        frames(220, speech = true)
        frames(340)
        assertFalse(ready(560))
        frames(20)
        assertFalse(ready(580))
        frames(20)
        assertTrue(ready(600))
        assertTrue(tail.unitSawSpeech)
    }

    @Test
    fun deliberateQuietFlushDoesNotRearmOnSilence() {
        frames(600, speech = true)
        frames(400)
        assertTrue(ready(1_000))
        tail.onUnitFlushed(quietTailReady = true)

        frames(400)
        assertFalse(ready(400))
        assertFalse(tail.unitSawSpeech)
    }

    @Test
    fun splitQuietTailFlushesTheNextUnitAt100Ms() {
        frames(700, speech = true)
        frames(300)
        assertFalse(ready(1_000))
        tail.onUnitFlushed(quietTailReady = false)

        assertFalse(tail.unitSawSpeech)
        frames(60)
        assertFalse(ready(60))
        frames(40)
        assertTrue(ready(100))
        assertFalse(tail.unitSawSpeech)
    }

    @Test
    fun resumedSpeechResetsCarriedQuietTime() {
        frames(700, speech = true)
        frames(300)
        tail.onUnitFlushed(quietTailReady = false)

        frames(20, speech = true)
        frames(80)
        assertFalse(ready(100))
        frames(300)
        assertTrue(ready(400))
    }

    @Test
    fun muteOrInterruptResetDisarmsTheCarriedTail() {
        frames(700, speech = true)
        frames(300)
        tail.onUnitFlushed(quietTailReady = false)

        tail.reset()
        frames(400)
        assertFalse(ready(400))
        assertFalse(tail.unitSawSpeech)
        frames(20, speech = true)
        frames(380)
        assertTrue(ready(800))
    }

    @Test
    fun idleSilenceAndContinuousSpeechDoNotEndAnUtterance() {
        frames(1_000)
        assertFalse(ready(1_000))
        tail.onUnitFlushed(quietTailReady = false)

        frames(1_000, speech = true)
        assertFalse(ready(1_000))
        tail.onUnitFlushed(quietTailReady = false)
        frames(1_000, speech = true)
        assertFalse(ready(1_000))
    }
}
