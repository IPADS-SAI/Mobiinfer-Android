package com.mobiinfer.demo

import kotlin.math.abs
import kotlin.math.sqrt

/** User-adjustable barge-in VAD sensitivity applied during AI playback in duplex calls. */
enum class DuplexBargeInSensitivity(val prefValue: String) {
    HIGH("high"),
    BALANCED("balanced"),
    LOW("low");

    companion object {
        fun fromPrefValue(raw: String?): DuplexBargeInSensitivity = when (raw?.trim()?.lowercase()) {
            HIGH.prefValue -> HIGH
            LOW.prefValue -> LOW
            else -> BALANCED
        }
    }
}

/** Stateful VAD for mono 16 kHz audio. Keep one instance on the capture thread. */
internal class OmniAudioVad {
    var noiseFloorRms = INITIAL_NOISE_RMS
        private set
    var frameRms = 0.0
        private set

    /** One-frame pulse when speech starts under the playback guard. */
    var bargeIn = false
        private set

    private val centeredBuf = DoubleArray(FRAME_SAMPLES)
    private var playbackActive = false
    private var candidateFrames = 0
    private var hangoverFrames = 0

    // Only confirmed voice at least 12 dB above the floor qualifies for an earlier flush.
    // processFrame() also reports hangover, which is not new evidence of speech.
    val confidentVoice: Boolean
        get() = !playbackActive && candidateFrames == IDLE_ONSET_FRAMES &&
            frameRms >= 4 * maxOf(MIN_SPEECH_RMS, noiseFloorRms)

    // A possible first syllable has not passed onset debounce yet. Keep the full tail for it.
    val quietFrame: Boolean
        get() = candidateFrames == 0 && maxOf(frameRms, noiseFloorRms) < MAX_QUIET_RMS

    fun reset() {
        noiseFloorRms = INITIAL_NOISE_RMS
        frameRms = 0.0
        bargeIn = false
        playbackActive = false
        candidateFrames = 0
        hangoverFrames = 0
    }

    /** Returns speech activity, including hangover, for one complete PCM16 frame. */
    fun processFrame(
        pcm: ShortArray,
        offset: Int = 0,
        playing: Boolean = false,
        playbackLevel: Float = 0f,
        aecEnabled: Boolean = false,
        sensitivity: DuplexBargeInSensitivity = DuplexBargeInSensitivity.BALANCED,
    ): Boolean {
        require(offset >= 0 && offset <= pcm.size - FRAME_SAMPLES)
        return analyze(playing, playbackLevel, aecEnabled, sensitivity) { pcm[offset + it] / 32768.0 }
    }

    /** AudioRecord's normalized float path uses the same detector without a conversion buffer. */
    fun processFrame(
        pcm: FloatArray,
        offset: Int = 0,
        playing: Boolean = false,
        playbackLevel: Float = 0f,
        aecEnabled: Boolean = false,
        sensitivity: DuplexBargeInSensitivity = DuplexBargeInSensitivity.BALANCED,
    ): Boolean {
        require(offset >= 0 && offset <= pcm.size - FRAME_SAMPLES)
        return analyze(playing, playbackLevel, aecEnabled, sensitivity) {
            val sample = pcm[offset + it]
            if (sample.isFinite()) sample.coerceIn(-1f, 1f).toDouble() else 0.0
        }
    }

    // Inline the sample reader so both representations share the DSP with no per-frame allocations.
    private inline fun analyze(
        playing: Boolean,
        playbackLevel: Float,
        aecEnabled: Boolean,
        sensitivity: DuplexBargeInSensitivity,
        sampleAt: (Int) -> Double,
    ): Boolean {
        bargeIn = false
        if (playing != playbackActive) {
            // Idle candidates and hangover cannot satisfy the stricter playback guard, or vice versa.
            candidateFrames = 0
            hangoverFrames = 0
            playbackActive = playing
        }

        var sum = 0.0
        for (i in 0 until FRAME_SAMPLES) sum += sampleAt(i)
        val mean = sum / FRAME_SAMPLES
        var firstHalfPower = 0.0
        var secondHalfPower = 0.0
        var differencePower = 0.0
        var peak = 0.0
        var crossings = 0
        var previous = 0.0
        var previousSign = 0
        for (i in 0 until FRAME_SAMPLES) {
            val sample = sampleAt(i) - mean
            if (playing) centeredBuf[i] = sample
            val power = sample * sample
            if (i < FRAME_SAMPLES / 2) firstHalfPower += power else secondHalfPower += power
            peak = maxOf(peak, abs(sample))
            if (i > 0) {
                val difference = sample - previous
                differencePower += difference * difference
            }
            previous = sample
            if (sample != 0.0) {
                val sign = if (sample > 0.0) 1 else -1
                if (previousSign != 0 && sign != previousSign) crossings++
                previousSign = sign
            }
        }

        val power = firstHalfPower + secondHalfPower
        frameRms = sqrt(power / FRAME_SAMPLES)
        val level = if (playbackLevel.isFinite()) playbackLevel.coerceIn(0f, 1f) else 0f
        val absoluteFloor = if (playing) {
            val baseFloor = if (aecEnabled) {
                PLAYBACK_AEC_MIN_RMS + PLAYBACK_AEC_LEVEL_GAIN * level
            } else {
                PLAYBACK_MIN_RMS + PLAYBACK_LEVEL_GAIN * level
            }
            when (sensitivity) {
                DuplexBargeInSensitivity.HIGH ->
                    maxOf(PLAYBACK_HIGH_MIN_RMS_FLOOR, baseFloor * PLAYBACK_HIGH_RMS_SCALE)
                DuplexBargeInSensitivity.BALANCED -> baseFloor
                DuplexBargeInSensitivity.LOW -> baseFloor * PLAYBACK_LOW_RMS_SCALE
            }
        } else {
            MIN_SPEECH_RMS
        }
        val snrRatio = if (playing) {
            val baseSnr = if (aecEnabled) PLAYBACK_AEC_SNR_RATIO else PLAYBACK_SNR_RATIO
            when (sensitivity) {
                DuplexBargeInSensitivity.HIGH -> baseSnr * PLAYBACK_HIGH_SNR_SCALE
                DuplexBargeInSensitivity.BALANCED -> baseSnr
                DuplexBargeInSensitivity.LOW -> baseSnr * PLAYBACK_LOW_SNR_SCALE
            }
        } else {
            IDLE_SNR_RATIO
        }
        val zcr = crossings.toDouble() / (FRAME_SAMPLES - 1)
        val distributedEnergy = peak <= frameRms * MAX_CREST_FACTOR &&
            minOf(firstHalfPower, secondHalfPower) >= power * MIN_HALF_POWER_SHARE
        val minVoicingRatio = when (sensitivity) {
            DuplexBargeInSensitivity.HIGH -> 0.34
            DuplexBargeInSensitivity.BALANCED -> 0.42
            DuplexBargeInSensitivity.LOW -> 0.50
        }
        val candidate = distributedEnergy && frameRms >= maxOf(absoluteFloor, noiseFloorRms * snrRatio) &&
            zcr >= MIN_ZCR && zcr <= MAX_ZCR &&
            differencePower >= power * MIN_DIFFERENCE_POWER_RATIO &&
            differencePower <= power * MAX_DIFFERENCE_POWER_RATIO &&
            (!playing || voicingRatio() >= minVoicingRatio)

        val requiredFrames = if (playing) {
            when (sensitivity) {
                DuplexBargeInSensitivity.HIGH ->
                    if (aecEnabled) PLAYBACK_HIGH_AEC_ONSET_FRAMES else PLAYBACK_HIGH_ONSET_FRAMES
                DuplexBargeInSensitivity.BALANCED ->
                    if (aecEnabled) PLAYBACK_AEC_ONSET_FRAMES else PLAYBACK_ONSET_FRAMES
                DuplexBargeInSensitivity.LOW ->
                    if (aecEnabled) PLAYBACK_LOW_AEC_ONSET_FRAMES else PLAYBACK_LOW_ONSET_FRAMES
            }
        } else {
            IDLE_ONSET_FRAMES
        }
        if (candidate) {
            if (candidateFrames < requiredFrames) candidateFrames++
            if (candidateFrames >= requiredFrames) {
                candidateFrames = requiredFrames
                bargeIn = playing && hangoverFrames == 0
                hangoverFrames = HANGOVER_FRAMES
                return true
            }
        } else {
            candidateFrames = 0
        }

        if (hangoverFrames > 0) {
            hangoverFrames--
            return true
        }
        // An isolated impulse must not raise the gate for the soft syllable after it.
        if (!candidate && !playing && distributedEnergy) {
            val target = maxOf(frameRms, MIN_NOISE_RMS)
            val alpha = if (target > noiseFloorRms) NOISE_RISE_ALPHA else NOISE_FALL_ALPHA
            noiseFloorRms += alpha * (target - noiseFloorRms)
        }
        return false
    }

    /** Peak normalized correlation at pitch periods of roughly 85–400 Hz. */
    private fun voicingRatio(): Double {
        var peak = 0.0
        var lag = 40
        while (lag <= 188) {
            var cross = 0.0
            var leadingPower = 0.0
            var delayedPower = 0.0
            for (i in lag until FRAME_SAMPLES) {
                val leading = centeredBuf[i]
                val delayed = centeredBuf[i - lag]
                cross += leading * delayed
                leadingPower += leading * leading
                delayedPower += delayed * delayed
            }
            val combinedPower = leadingPower * delayedPower
            if (cross > 0.0 && combinedPower > 0.0) {
                peak = maxOf(peak, cross / sqrt(combinedPower))
            }
            lag += 2
        }
        return peak
    }

    companion object {
        const val FRAME_SAMPLES = 320 // 20 ms at 16 kHz

        private const val INITIAL_NOISE_RMS = 0.001
        private const val MIN_NOISE_RMS = 0.0005
        private const val NOISE_RISE_ALPHA = 0.035
        private const val NOISE_FALL_ALPHA = 0.015
        private const val MIN_SPEECH_RMS = 0.0025
        private const val MAX_QUIET_RMS = 0.005
        private const val IDLE_SNR_RATIO = 2.0
        private const val PLAYBACK_SNR_RATIO = 3.2
        private const val PLAYBACK_MIN_RMS = 0.018
        private const val PLAYBACK_LEVEL_GAIN = 0.036
        private const val PLAYBACK_AEC_SNR_RATIO = 2.8
        private const val PLAYBACK_AEC_MIN_RMS = 0.010
        private const val PLAYBACK_AEC_LEVEL_GAIN = 0.018
        private const val PLAYBACK_HIGH_RMS_SCALE = 0.70
        private const val PLAYBACK_HIGH_SNR_SCALE = 0.88
        private const val PLAYBACK_HIGH_MIN_RMS_FLOOR = 0.0035
        private const val PLAYBACK_HIGH_AEC_ONSET_FRAMES = 3
        private const val PLAYBACK_HIGH_ONSET_FRAMES = 4
        private const val PLAYBACK_LOW_RMS_SCALE = 1.45
        private const val PLAYBACK_LOW_SNR_SCALE = 1.15
        private const val PLAYBACK_LOW_AEC_ONSET_FRAMES = 7
        private const val PLAYBACK_LOW_ONSET_FRAMES = 8
        private const val MIN_ZCR = 0.009
        private const val MAX_ZCR = 0.32
        // Normalized first-difference energy rejects mains hum and high-frequency hiss.
        private const val MIN_DIFFERENCE_POWER_RATIO = 0.0016
        private const val MAX_DIFFERENCE_POWER_RATIO = 0.5625
        private const val MAX_CREST_FACTOR = 9.0
        private const val MIN_HALF_POWER_SHARE = 0.08
        private const val IDLE_ONSET_FRAMES = 2
        private const val PLAYBACK_ONSET_FRAMES = 6
        private const val PLAYBACK_AEC_ONSET_FRAMES = 5
        private const val HANGOVER_FRAMES = 4

        fun hasAudibleSpeech(pcm: ShortArray): Boolean {
            val vad = OmniAudioVad()
            return scan(pcm.size) { vad.processFrame(pcm, offset = it) }
        }

        fun hasAudibleSpeech(pcm: FloatArray): Boolean {
            val vad = OmniAudioVad()
            return scan(pcm.size) { vad.processFrame(pcm, offset = it) }
        }

        private inline fun scan(sampleCount: Int, process: (Int) -> Boolean): Boolean {
            var offset = 0
            while (offset <= sampleCount - FRAME_SAMPLES) {
                if (process(offset)) return true
                offset += FRAME_SAMPLES
            }
            return false
        }
    }
}
