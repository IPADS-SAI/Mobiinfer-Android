package com.mobiinfer.demo

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OmniQuietTailCarryTest {
    private val rate = 16_000
    private val tail = OmniVoiceSession.DuplexQuietTail(rate)

    private fun frames(durationMs: Int, speech: Boolean = false) {
        repeat(durationMs / 20) { tail.onFrame(speech, rate / 50) }
    }

    private fun ready(unitMs: Int): Boolean = tail.isReady(unitMs * rate / 1_000)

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
