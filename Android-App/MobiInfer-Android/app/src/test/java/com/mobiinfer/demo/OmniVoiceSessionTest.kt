package com.mobiinfer.demo

import com.sun.management.ThreadMXBean
import java.lang.management.ManagementFactory
import kotlin.math.sin
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test

class OmniVoiceSessionTest {
    @Test
    fun queuedTrailingSilenceSurvivesBackpressureAndJniRejection() {
        val trailing = OmniVoiceSession.DuplexTrailingSilence()
        trailing.onSpeech()
        trailing.onQuiet(5_760)
        trailing.trySubmit(2) { error("Native queue is full") }
        trailing.trySubmit(1) { false }
        assertEquals(2, trailing.remaining)
        trailing.onQuiet(16_000)
        val accepted = mutableListOf<Int>()
        trailing.trySubmit(1, accepted::add)
        assertEquals(1, trailing.remaining)
        trailing.trySubmit(1, accepted::add)
        trailing.trySubmit(0) { error("All trailing cues were accepted") }
        assertEquals(listOf(5_760, 16_000), accepted)
        assertEquals(0, trailing.remaining)
    }

    @Test
    fun hardwareDrainAdvancesFromPreStopHeadThroughFinalSamples() {
        val start = 1_000_000_000L
        val drain = OmniVoiceSession.PlaybackDrain(4_800L, 7_200L, start, 24_000)
        assertEquals(4_800L, drain.head(start))
        assertEquals(6_000L, drain.head(start + 50_000_000L))
        assertEquals(7_199L, drain.head(drain.endNs - 1L))
        assertEquals(7_200L, drain.head(drain.endNs))
        assertEquals(7_200L, drain.head(drain.endNs + 500_000_000L))
    }

    @Test
    fun captureChunksKeepPrerollAndSplitFramesExactlyAcrossReusedSlots() {
        val pool = OmniVoiceSession.CaptureUnitPool(queueCapacity = 1, unitSamples = 8)
        val ring = OmniVoiceSession.AudioPreRollRing(capacitySamples = 3)
        val frame = floatArrayOf(1f, 2f, 3f, 4f)
        val first = pool.acquire()
        ring.write(frame)
        first.sampleCount = ring.drainInto(first.samples)
        assertEquals(3, first.sampleCount)
        assertEquals(4, first.appendFrame(floatArrayOf(5f, 6f, 7f, 8f)))
        val lastFrame = floatArrayOf(9f, 10f, 11f, 12f)
        val consumed = first.appendFrame(lastFrame)
        assertEquals(1, consumed)
        assertEquals(8, first.sampleCount)

        val next = pool.acquire()
        assertEquals(3, next.appendFrame(lastFrame, start = consumed))
        assertEquals(3, next.sampleCount)
        assertArrayEquals(floatArrayOf(10f, 11f, 12f), next.samples.copyOf(next.sampleCount), 0f)
        assertArrayEquals(floatArrayOf(2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f), first.samples, 0f)
        pool.recycle(first)
        val reused = pool.acquire()
        assertSame(first, reused)
        assertSame(first.samples, reused.samples)
        assertEquals(0, reused.sampleCount)
        assertEquals(4, reused.appendFrame(frame))
        assertArrayEquals(frame, reused.samples.copyOf(reused.sampleCount), 0f)
    }

    @Test
    fun captureChunkAndPrerollOperationsAllocateNothingAfterSetup() {
        val bean = ManagementFactory.getThreadMXBean()
        assumeTrue(bean is ThreadMXBean && bean.isThreadAllocatedMemorySupported)
        bean as ThreadMXBean
        bean.isThreadAllocatedMemoryEnabled = true

        val pool = OmniVoiceSession.CaptureUnitPool(queueCapacity = 4, unitSamples = 16_000)
        val ring = OmniVoiceSession.AudioPreRollRing()
        val frame = FloatArray(OmniAudioVad.FRAME_SAMPLES)
        fun assembleChunks(): Int {
            var sampleCount = 0
            repeat(1000) {
                val unit = pool.acquire()
                unit.sampleCount = ring.drainInto(unit.samples)
                while (unit.sampleCount < unit.samples.size) unit.appendFrame(frame)
                sampleCount += unit.sampleCount
                ring.write(unit.samples, unit.sampleCount)
                pool.recycle(unit)
            }
            return sampleCount
        }
        repeat(12) { assembleChunks() }
        val before = bean.currentThreadAllocatedBytes
        val samples = assembleChunks()
        val allocated = bean.currentThreadAllocatedBytes - before
        assertEquals(16_000_000, samples)
        assertEquals(0L, allocated)
    }

    @Test
    fun playbackConfigurationTriesLowLatencyOnApi26AndRetriesWithDefaultsOnRejection() {
        val attempts = mutableListOf<Boolean>()
        val rejected = mutableListOf<RuntimeException>()
        val failure = IllegalArgumentException("unsupported configuration")
        fun open(sdk: Int, rejectLowLatency: Boolean) =
            OmniVoiceSession.buildPlaybackWithFallback(sdk, onRejection = { rejected.add(it) }) { lowLatency ->
                attempts.add(lowLatency)
                if (lowLatency && rejectLowLatency) throw failure
                lowLatency
            }

        assertFalse(open(25, rejectLowLatency = true))
        assertEquals(listOf(false), attempts)
        assertTrue(rejected.isEmpty())
        attempts.clear()

        assertTrue(open(26, rejectLowLatency = false))
        assertEquals(listOf(true), attempts)
        assertTrue(rejected.isEmpty())
        attempts.clear()

        assertFalse(open(26, rejectLowLatency = true))
        assertEquals(listOf(true, false), attempts)
        assertEquals(listOf(failure), rejected)
    }

    private fun duplexVisionModel() =
        requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-iq3-nl-g16", RuntimeBackend.NPU_HEXAGON))

    @Test
    fun enablesVisionOnTheSameActiveVoiceCall() = runBlocking {
        val call = OmniVoiceSession.DuplexCall(enableVision = false, firstTurnId = 12)
        call.setMicMuted(true)
        val path = "MiniCPM-o-5-vision-Q8_0-pad4320.gguf"
        val tried = mutableListOf<String>()
        call.visionEnabler = {
            tried.add(it)
            assertTrue(call.active.get())
            assertFalse(call.cameraEnabled.get())
            true
        }

        assertTrue(call.enableVision(path, duplexVisionModel()))
        assertEquals(listOf(path), tried)
        assertTrue(call.fastUpgradedVision)
        assertTrue(call.active.get())
        assertTrue(call.micMuted.get())
        assertEquals(12L, call.firstTurnId)
        assertFalse(call.cameraEnabled.get())
        call.setCameraEnabled(true)
        call.requestVisionRefresh()
        assertTrue(call.visionRefreshRequested.get())
    }

    @Test
    fun rejectedVisionUpgradePreservesVoiceAndCanBeRetried() = runBlocking {
        val call = OmniVoiceSession.DuplexCall(enableVision = false)
        call.visionEnabler = { false }
        assertFalse(call.enableVision("bad.gguf", duplexVisionModel()))
        assertTrue(call.active.get())
        assertFalse(call.cameraEnabled.get())
        assertFalse(call.fastUpgradedVision)

        call.visionEnabler = { true }
        assertTrue(call.enableVision("valid.gguf", duplexVisionModel()))
    }

    @Test
    fun lateVisionCompletionDoesNotEnableAStoppedCall() = runBlocking {
        val call = OmniVoiceSession.DuplexCall(enableVision = false)
        call.visionEnabler = {
            call.active.set(false)
            true
        }
        assertFalse(call.enableVision("MiniCPM-o-5-vision-Q8_0-pad4320.gguf", duplexVisionModel()))
        assertFalse(call.cameraEnabled.get())
        assertFalse(call.fastUpgradedVision)
    }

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
