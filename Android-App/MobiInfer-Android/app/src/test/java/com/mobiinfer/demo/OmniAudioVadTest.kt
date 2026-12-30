package com.mobiinfer.demo

import com.sun.management.ThreadMXBean
import java.lang.management.ManagementFactory
import kotlin.math.PI
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test

class OmniAudioVadTest {
    @Test
    fun silenceAndDcOffsetStayClosed() {
        val vad = OmniAudioVad()
        assertClosed(vad, ShortArray(100 * frameSize))
        assertClosed(vad, ShortArray(100 * frameSize) { 8_000 })
        assertEquals(0.0, vad.frameRms, 0.0)
        assertEquals(0.0005, vad.noiseFloorRms, 0.00003)
    }

    @Test
    fun whiteNoiseStaysClosedFromHissToLoudRoomNoise() {
        for (dbfs in listOf(-66, -55, -42, -30, -18, -6)) {
            val rms = 10.0.pow(dbfs / 20.0)
            val vad = OmniAudioVad()
            assertClosed(vad, noise(300, rms, seed = dbfs), "white noise at ${dbfs} dBFS")
            assertEquals(rms.coerceAtLeast(0.0005), vad.noiseFloorRms, maxOf(0.00003, rms * 0.08))
        }
    }

    @Test
    fun mainsHumAndLowFrequencyFanNoiseStayClosed() {
        for (hz in listOf(50, 60)) {
            val hum = tone(100, 0.10, hz)
            assertClosed(OmniAudioVad(), hum, "${hz} Hz hum")
            val fan = mix(hum, tone(100, 0.015, 30), noise(100, 0.001, seed = hz))
            assertClosed(OmniAudioVad(), fan, "${hz} Hz fan")
        }
    }

    @Test
    fun singleClickAndTapAcrossFrameBoundaryStayClosed() {
        val click = ShortArray(4 * frameSize)
        click[frameSize] = Short.MAX_VALUE
        click[frameSize - 1] = Short.MIN_VALUE
        val vad = OmniAudioVad()
        assertClosed(vad, click)
        assertTrue(vad.noiseFloorRms <= 0.001)
        val softSpeech = tone(2, 0.004, 200)
        assertFalse(vad.processFrame(softSpeech))
        assertTrue(vad.processFrame(softSpeech, frameSize))

        val tap = ShortArray(4 * frameSize)
        for (i in -64 until 64) {
            tap[frameSize + i] = pcm16(0.7 * sin(2 * PI * i / 30))
        }
        assertClosed(OmniAudioVad(), tap)
    }

    @Test
    fun softVoicedOnsetNeedsTwoConsecutiveFrames() {
        val vad = OmniAudioVad()
        val softSpeech = tone(2, 0.004, 200)
        val silence = ShortArray(frameSize)
        assertFalse(vad.processFrame(softSpeech))
        assertFalse(vad.processFrame(silence))
        assertFalse(vad.processFrame(softSpeech))
        assertTrue(vad.processFrame(softSpeech, frameSize))
        assertFalse(vad.bargeIn)
    }

    @Test
    fun noiseFloorAdaptsUpAndDownAndFreezesForSpeechAndHangover() {
        val vad = OmniAudioVad()
        val ambient = noise(150, 0.006)
        assertFalse(vad.processFrame(ambient))
        assertTrue(vad.noiseFloorRms in 0.0011..0.0013)
        assertClosed(vad, ambient)
        val roomFloor = vad.noiseFloorRms
        assertEquals(0.006, roomFloor, 0.0004)

        val speech = voice(12, 0.036)
        assertFalse(vad.processFrame(speech))
        for (frame in 1 until 12) assertTrue(vad.processFrame(speech, frame * frameSize))
        assertEquals(roomFloor, vad.noiseFloorRms, 0.0)

        val silence = ShortArray(frameSize)
        repeat(4) {
            assertTrue(vad.processFrame(silence))
            assertEquals(roomFloor, vad.noiseFloorRms, 0.0)
        }
        assertFalse(vad.processFrame(silence))
        assertEquals(roomFloor + 0.015 * (0.0005 - roomFloor), vad.noiseFloorRms, 1e-12)
        assertClosed(vad, ShortArray(200 * frameSize))
        assertEquals(0.0005, vad.noiseFloorRms, 0.0003)
    }

    @Test
    fun noisyRoomAcceptsVoiceAboveItsLearnedFloor() {
        val vad = OmniAudioVad()
        assertClosed(vad, noise(150, 0.012))
        val marginalVoice = mix(noise(4, 0.012, seed = 9), voice(4, 0.013))
        assertClosed(vad, marginalVoice)
        val closeVoice = mix(noise(4, 0.012, seed = 8), voice(4, 0.038))
        assertFalse(vad.processFrame(closeVoice))
        assertTrue(vad.processFrame(closeVoice, frameSize))
    }

    @Test
    fun playbackRejectsEchoThatWouldQualifyAtIdleAndFreezesAmbient() {
        val vad = OmniAudioVad()
        assertClosed(vad, noise(150, 0.005))
        val roomFloor = vad.noiseFloorRms
        val echo = voice(10, 0.023)
        assertTrue(OmniAudioVad.hasAudibleSpeech(echo))
        repeat(10) {
            assertFalse(vad.processFrame(echo, it * frameSize, playing = true, playbackLevel = 0.8f))
            assertFalse(vad.bargeIn)
        }
        val loudNoise = noise(2, 0.1)
        assertFalse(vad.processFrame(loudNoise, playing = true))
        assertEquals(roomFloor, vad.noiseFloorRms, 0.0)
    }

    @Test
    fun playbackSnrGateRejectsMarginalSpeechEvenWithLowSpeakerLevel() {
        val idle = OmniAudioVad()
        val playback = OmniAudioVad()
        val room = noise(150, 0.016)
        assertClosed(idle, room)
        assertClosed(playback, room)
        val marginal = mix(voice(4, 0.035), noise(4, 0.016))
        assertFalse(idle.processFrame(marginal))
        assertTrue(idle.processFrame(marginal, frameSize))
        repeat(4) {
            assertFalse(playback.processFrame(marginal, it * frameSize, playing = true))
            assertFalse(playback.bargeIn)
        }
    }

    @Test
    fun playbackUsesFreshDebounceAndPulsesOncePerSpeechBurst() {
        val vad = OmniAudioVad()
        val closeSpeech = voice(6, 0.08)
        assertFalse(vad.processFrame(closeSpeech))
        repeat(6) { frame ->
            assertEquals(frame >= 2, vad.processFrame(closeSpeech, frame * frameSize, playing = true))
            assertEquals(frame == 2, vad.bargeIn)
        }

        val quiet = ShortArray(frameSize)
        repeat(4) {
            assertTrue(vad.processFrame(quiet, playing = true))
            assertFalse(vad.bargeIn)
        }
        assertFalse(vad.processFrame(quiet, playing = true))
        repeat(3) { frame ->
            assertEquals(frame == 2, vad.processFrame(closeSpeech, frame * frameSize, playing = true))
            assertEquals(frame == 2, vad.bargeIn)
        }
        assertFalse(vad.processFrame(quiet))
        assertFalse(vad.bargeIn)
    }

    @Test
    fun speechDetectionIsUnder150MsAcrossFrameAlignmentAndRoomConditions() {
        for (playing in listOf(false, true)) {
            for (roomRms in listOf(0.0, 0.014)) {
                for (onset in listOf(0, 1, frameSize / 2, frameSize - 1)) {
                    val vad = OmniAudioVad()
                    assertClosed(vad, noise(150, roomRms))
                    val speechRms = when {
                        playing -> 0.080
                        roomRms > 0 -> 0.045
                        else -> 0.0045
                    }
                    val speech = voice(6, speechRms)
                    val delayedSpeech = ShortArray(speech.size) { if (it < onset) 0 else speech[it - onset] }
                    val echo = if (playing) voice(6, 0.008) else ShortArray(speech.size)
                    val pcm = mix(delayedSpeech, noise(6, roomRms, seed = 10), echo)
                    var detectionMs = -1.0
                    for (frame in 0 until 6) {
                        if (vad.processFrame(pcm, frame * frameSize, playing, 0.9f)) {
                            detectionMs = ((frame + 1) * frameSize - onset) / 16.0
                            assertEquals(playing, vad.bargeIn)
                            break
                        }
                    }
                    val maxLatencyMs = if (playing) 80.0 else 60.0
                    assertTrue(
                        "playing=$playing, room=$roomRms, onset=$onset: $detectionMs ms",
                        detectionMs > 0 && detectionMs <= maxLatencyMs,
                    )
                }
            }
        }
    }

    @Test
    fun heldSpeechGateRejectsSilenceHissTapAndIncompleteFrames() {
        assertFalse(OmniAudioVad.hasAudibleSpeech(shortArrayOf()))
        assertFalse(OmniAudioVad.hasAudibleSpeech(ShortArray(60 * frameSize)))
        assertFalse(OmniAudioVad.hasAudibleSpeech(noise(60, 0.001)))
        assertFalse(OmniAudioVad.hasAudibleSpeech(noise(60, 0.04)))
        val tap = ShortArray(20 * frameSize)
        tap[4 * frameSize - 1] = Short.MIN_VALUE
        tap[4 * frameSize] = Short.MAX_VALUE
        assertFalse(OmniAudioVad.hasAudibleSpeech(tap))
        assertFalse(OmniAudioVad.hasAudibleSpeech(voice(2, 0.10).copyOf(2 * frameSize - 1)))
    }

    @Test
    fun heldSpeechGateAcceptsSoftAndNoisySpeechInEitherSampleFormat() {
        val quiet = ShortArray(30 * frameSize)
        val soft = quiet + tone(2, 0.004, 180) + quiet
        val noisy = noise(30, 0.010) + mix(voice(4, 0.038), noise(4, 0.010)) + noise(3, 0.010)
        val immediate = voice(3, 0.005)
        val withDcOffset = mix(soft, ShortArray(soft.size) { 4_000 })
        for (pcm in listOf(soft, noisy, immediate, withDcOffset)) {
            assertTrue(OmniAudioVad.hasAudibleSpeech(pcm))
            assertTrue(OmniAudioVad.hasAudibleSpeech(toFloat(pcm)))
        }
        assertFalse(OmniAudioVad.hasAudibleSpeech(FloatArray(5000) { Float.NaN }))
    }

    @Test
    fun normalizedPcm16PreservesExactDcCorrectedRmsAndVadState() {
        val pcm = ShortArray(frameSize * 5)
        // Cover both PCM endpoints, DC-only input, and a biased speech waveform.
        pcm.fill(4_000, frameSize, frameSize * 2)
        pcm[frameSize * 2] = Short.MIN_VALUE
        pcm[frameSize * 2 + 1] = Short.MAX_VALUE
        val speech = voice(2, 0.08)
        for (i in speech.indices) pcm[frameSize * 3 + i] = (speech[i] + 4_000).toShort()
        val normalized = toFloat(pcm)
        assertEquals(-1f, normalized[frameSize * 2], 0f)
        assertEquals(1f - 1f / 32768f, normalized[frameSize * 2 + 1], 0f)

        val shortVad = OmniAudioVad()
        val floatVad = OmniAudioVad()
        for (offset in pcm.indices step frameSize) {
            val frame = normalized.sliceArray(offset until offset + frameSize)
            val mean = frame.sumOf(Float::toDouble) / frameSize
            val first = (0 until frameSize / 2).sumOf { (frame[it] - mean).let { x -> x * x } }
            val second = (frameSize / 2 until frameSize).sumOf { (frame[it] - mean).let { x -> x * x } }
            val expected = sqrt((first + second) / frameSize)
            assertEquals(shortVad.processFrame(pcm, offset), floatVad.processFrame(normalized, offset))
            assertEquals(expected, shortVad.frameRms, 0.0)
            assertEquals(shortVad.frameRms.toRawBits(), floatVad.frameRms.toRawBits())
            assertEquals(shortVad.noiseFloorRms.toRawBits(), floatVad.noiseFloorRms.toRawBits())
            assertEquals(shortVad.bargeIn, floatVad.bargeIn)
        }
    }

    @Test
    fun resetClearsBargeInHangoverAndPriorRoomFloor() {
        val vad = OmniAudioVad()
        assertClosed(vad, noise(100, 0.02))
        val speech = voice(1, 0.10)
        repeat(3) { vad.processFrame(speech, playing = true) }
        assertTrue(vad.bargeIn)
        vad.reset()
        assertFalse(vad.bargeIn)
        assertEquals(0.0, vad.frameRms, 0.0)
        assertEquals(0.001, vad.noiseFloorRms, 0.0)
        assertFalse(vad.processFrame(speech))
        assertTrue(vad.processFrame(speech))
    }

    @Test
    fun longRunKeepsFloorAndActivityStable() {
        val vad = OmniAudioVad()
        val ambient = noise(16, 0.008)
        val speech = voice(1, 0.06)
        repeat(200) {
            repeat(16) { frame -> assertFalse(vad.processFrame(ambient, frame * frameSize)) }
            assertFalse(vad.processFrame(speech))
            assertTrue(vad.processFrame(speech))
            repeat(4) { frame -> assertTrue(vad.processFrame(ambient, frame * frameSize)) }
        }
        assertEquals(0.008, vad.noiseFloorRms, 0.0005)
    }

    @Test
    fun frameAnalysisAllocatesZeroBytesAfterWarmup() {
        val bean = ManagementFactory.getThreadMXBean()
        assumeTrue(bean is ThreadMXBean && bean.isThreadAllocatedMemorySupported)
        bean as ThreadMXBean
        bean.isThreadAllocatedMemoryEnabled = true

        val vad = OmniAudioVad()
        val speech = voice(1, 0.08)
        val speechFloat = toFloat(speech)
        val ambient = noise(1, 0.008)
        val ambientFloat = toFloat(ambient)
        fun processBlock(): Int {
            var detections = 0
            repeat(10_000) { frame ->
                val playing = frame % 64 < 32
                val voiced = frame % 16 < 8
                if (vad.processFrame(if (voiced) speech else ambient, playing = playing, playbackLevel = 0.8f)) detections++
                if (vad.processFrame(if (voiced) speechFloat else ambientFloat, playing = playing, playbackLevel = 0.8f)) detections++
            }
            return detections
        }

        repeat(6) { processBlock() }
        val before = bean.currentThreadAllocatedBytes
        val active = processBlock()
        val allocated = bean.currentThreadAllocatedBytes - before
        assertTrue(active > 0)
        assertEquals(0L, allocated)
    }

    @Test
    fun aecPlaybackAllowsNormalSpeechBargeIn40MsWhileRejectingResidualEcho() {
        val aecVad = OmniAudioVad()
        val normalAecSpeech = voice(4, 0.011)
        // Normal AEC-processed speech (0.008..0.015) triggers bargeIn in 2 frames (40 ms).
        assertFalse(aecVad.processFrame(normalAecSpeech, 0, playing = true, playbackLevel = 0.5f, aecEnabled = true))
        assertFalse(aecVad.bargeIn)
        assertTrue(aecVad.processFrame(normalAecSpeech, frameSize, playing = true, playbackLevel = 0.5f, aecEnabled = true))
        assertTrue(aecVad.bargeIn)

        // Residual echo (~0.003) stays rejected even with AEC enabled.
        val echoVad = OmniAudioVad()
        val residualEcho = voice(6, 0.003)
        repeat(6) { frame ->
            assertFalse(echoVad.processFrame(residualEcho, frame * frameSize, playing = true, playbackLevel = 0.5f, aecEnabled = true))
            assertFalse(echoVad.bargeIn)
        }

        // Without AEC (default aecEnabled = false), conservative guard still rejects 0.011..0.015 speech during playback.
        val noAecVad = OmniAudioVad()
        val louderSpeech = voice(6, 0.015)
        repeat(6) { frame ->
            assertFalse(noAecVad.processFrame(louderSpeech, frame * frameSize, playing = true, playbackLevel = 0.5f, aecEnabled = false))
            assertFalse(noAecVad.bargeIn)
        }
    }

    private fun assertClosed(vad: OmniAudioVad, pcm: ShortArray, label: String = "ambient") {
        repeat(pcm.size / frameSize) { frame ->
            assertFalse("$label, frame $frame", vad.processFrame(pcm, frame * frameSize))
            assertFalse(vad.bargeIn)
        }
    }

    private fun tone(frames: Int, rms: Double, hz: Int): ShortArray =
        ShortArray(frames * frameSize) { pcm16(rms * sqrt(2.0) * sin(2 * PI * hz * it / 16_000)) }

    private fun voice(frames: Int, rms: Double): ShortArray = ShortArray(frames * frameSize) { sample ->
        val t = sample / 16_000.0
        val envelope = 1 + 0.12 * sin(2 * PI * 5 * t)
        val harmonics = 0.7 * sin(2 * PI * 180 * t) +
            0.48 * sin(2 * PI * 540 * t) + 0.32 * sin(2 * PI * 1260 * t)
        pcm16(rms * sqrt(2.0 / (0.7 * 0.7 + 0.48 * 0.48 + 0.32 * 0.32)) * envelope * harmonics)
    }

    private fun noise(frames: Int, rms: Double, seed: Int = 11): ShortArray {
        val random = Random(seed)
        return ShortArray(frames * frameSize) { pcm16(rms * sqrt(3.0) * (2 * random.nextDouble() - 1)) }
    }

    private fun mix(vararg signals: ShortArray): ShortArray = ShortArray(signals[0].size) { sample ->
        signals.sumOf { it[sample].toInt() }.coerceIn(-32_768, 32_767).toShort()
    }

    private fun toFloat(pcm: ShortArray): FloatArray = FloatArray(pcm.size) { pcm[it] / 32768f }

    private fun pcm16(sample: Double): Short = (sample * 32768).roundToInt().coerceIn(-32_768, 32_767).toShort()

    private companion object {
        const val frameSize = OmniAudioVad.FRAME_SAMPLES
    }
}
