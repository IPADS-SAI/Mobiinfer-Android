package com.mobiinfer.demo

import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OmniVoiceSessionTest {
    @Test
    fun heldAudioRejectsSilenceAndQuietRoomNoise() {
        assertFalse(OmniVoiceSession.hasAudibleSpeech(FloatArray(28_800)))
        val quietRoom = FloatArray(28_800) { if (it % 2 == 0) 0.002f else -0.002f }
        assertFalse(OmniVoiceSession.hasAudibleSpeech(quietRoom))
    }

    @Test
    fun heldAudioAcceptsSustainedSpeechAndBriefSpeechPeaks() {
        val sustainedSpeech = FloatArray(4_000) { (0.005 * sin(it * Math.PI / 40)).toFloat() }
        assertTrue(OmniVoiceSession.hasAudibleSpeech(sustainedSpeech))

        val briefSpeech = FloatArray(28_800)
        for (i in 3_200 until 3_840) briefSpeech[i] = (0.010 * sin(i * Math.PI / 40)).toFloat()
        assertTrue(OmniVoiceSession.hasAudibleSpeech(briefSpeech))
    }

    @Test
    fun heldTranscriptRemovesBlankAndControlTags() {
        assertEquals("", OmniVoiceSession.sanitizeHeldTranscript(" \n\t"))
        assertEquals("", OmniVoiceSession.sanitizeHeldTranscript("<|listen|> <user_audio_slot>"))
        assertEquals("Could you help me?", OmniVoiceSession.sanitizeHeldTranscript(
            "<|speak|>Could you help me?<|im_end|>",
        ))
    }

    @Test
    fun heldTranscriptPreservesWordsEvenIfTheReplyRepeatsThem() {
        val spokenWords = "Of course! I'd be happy to help."
        assertEquals(spokenWords, OmniVoiceSession.sanitizeHeldTranscript(spokenWords))
    }
}
