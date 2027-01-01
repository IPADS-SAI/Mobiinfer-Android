package com.mobiinfer.demo

import java.io.File
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.roundToInt

data class CapturedUtterance(
    val turnId: Int,
    val wavFile: File,
    val durationMs: Long,
    val startedAtMs: Long,
)

/**
 * Owns one call's already-voiced, 16 kHz mono PCM and temporary WAVs. Use one recorder
 * at a time per app cache directory. Initialization reclaims files after process death.
 * Stop PCM delivery before clearing the recorder, and finish reading a WAV before
 * discarding it or clearing the call. Capacity eviction can also invalidate older files.
 */
class DuplexUtteranceRecorder(
    cacheDir: File,
    private val clockMs: () -> Long = System::currentTimeMillis,
) {
    private class ActiveTurn(val id: Int, val startedAtMs: Long) {
        val samples = FloatArray(MAX_SAMPLES)
        var size = 0
        var voicedSamples = 0
    }

    private val wavDir = File(cacheDir, "duplex-utterances")
    private val retained = LinkedHashMap<Int, CapturedUtterance>()
    private var active: ActiveTurn? = null
    private var latestTurnId: Int? = null
    private var incompleteWav: CapturedUtterance? = null

    init {
        if (wavDir.canonicalFile != File(cacheDir.canonicalFile, wavDir.name)) {
            throw IOException("Invalid duplex utterance cache")
        }
        if (!wavDir.mkdirs() && !wavDir.isDirectory) {
            throw IOException("Cannot create duplex utterance cache")
        }
        val staleFiles = wavDir.listFiles() ?: throw IOException("Cannot read duplex utterance cache")
        for (file in staleFiles) {
            if (file.name.startsWith(WAV_PREFIX) && file.name.endsWith(".wav") && !unlink(file)) {
                throw IOException("Cannot clean duplex utterance cache")
            }
        }
    }

    /** Turn IDs increase within a call. Frames that arrive after finalization are ignored. */
    @Synchronized
    fun appendPcm(turnId: Int, pcm16k: FloatArray, durationMs: Long, sampleCount: Int = pcm16k.size) {
        require(sampleCount in 0..pcm16k.size)
        if (sampleCount == 0 || durationMs <= 0L) return

        val previous = active
        val turn = if (previous?.id == turnId) {
            previous
        } else {
            if (latestTurnId?.let { turnId <= it } == true) return
            // Transcript publication can lag the next microphone unit after barge-in.
            // Seal the previous turn before replacing it, subject to the retention limits.
            previous?.let { finishTurn(it.id) }
            ActiveTurn(turnId, clockMs()).also {
                active = it
                latestTurnId = turnId
            }
        }

        val accepted = minOf(sampleCount, MAX_SAMPLES - turn.size)
        if (accepted == 0) return
        pcm16k.copyInto(turn.samples, destinationOffset = turn.size, endIndex = accepted)
        turn.size += accepted
        val reportedVoicedSamples = durationMs.coerceAtMost(MAX_DURATION_MS.toLong()) * SAMPLES_PER_MS
        turn.voicedSamples += minOf(accepted.toLong(), reportedVoicedSamples).toInt()
    }

    @Synchronized
    fun currentDurationMs(turnId: Int): Long {
        retained[turnId]?.let { return it.durationMs }
        val turn = active?.takeIf { it.id == turnId } ?: return 0L
        return if (turn.voicedSamples >= MIN_VOICED_MS * SAMPLES_PER_MS) {
            turn.size.toLong() / SAMPLES_PER_MS
        } else {
            0L
        }
    }

    /** Serializes the current turn and returns its handle, or null on short capture or I/O failure. */
    @Synchronized
    fun finishTurn(turnId: Int): CapturedUtterance? {
        retained[turnId]?.let { return it }
        val turn = active?.takeIf { it.id == turnId } ?: return null
        active = null
        if (turn.voicedSamples < MIN_VOICED_MS * SAMPLES_PER_MS) return null
        if (!cleanIncompleteWav()) return null
        if (retained.size == MAX_RETAINED_TURNS && !deleteRetained(retained.keys.first())) return null

        return try {
            wavDir.mkdirs()
            val file = File.createTempFile("$WAV_PREFIX$turnId-", ".wav", wavDir)
            val capture = CapturedUtterance(turnId, file, turn.size.toLong() / SAMPLES_PER_MS, turn.startedAtMs)
            incompleteWav = capture
            writeWav(file, turn)
            retained[turnId] = capture
            incompleteWav = null
            capture
        } catch (_: IOException) {
            null
        } catch (_: SecurityException) {
            null
        } finally {
            cleanIncompleteWav()
        }
    }

    @Synchronized
    fun discardTurn(turnId: Int) {
        if (active?.id == turnId) active = null
        deleteRetained(turnId)
        if (incompleteWav?.turnId == turnId) cleanIncompleteWav()
    }

    @Synchronized
    fun clearAll() {
        active = null
        cleanIncompleteWav()
        for (turnId in retained.keys.toList()) deleteRetained(turnId)
    }

    private fun deleteRetained(turnId: Int): Boolean {
        val capture = retained[turnId] ?: return true
        if (!unlink(capture.wavFile)) return false
        retained.remove(turnId)
        return true
    }

    private fun cleanIncompleteWav(): Boolean {
        val capture = incompleteWav ?: return true
        if (!unlink(capture.wavFile)) return false
        incompleteWav = null
        return true
    }

    private fun unlink(file: File): Boolean =
        runCatching { file.delete() || !file.exists() }.getOrDefault(false)

    private fun writeWav(file: File, turn: ActiveTurn) {
        val dataBytes = turn.size * BYTES_PER_SAMPLE
        val header = ByteBuffer.allocate(WAV_HEADER_BYTES).order(ByteOrder.LITTLE_ENDIAN)
            .put("RIFF".toByteArray(Charsets.US_ASCII)).putInt(WAV_HEADER_BYTES - 8 + dataBytes)
            .put("WAVEfmt ".toByteArray(Charsets.US_ASCII)).putInt(16)
            .putShort(1).putShort(1).putInt(SAMPLE_RATE).putInt(SAMPLE_RATE * BYTES_PER_SAMPLE)
            .putShort(BYTES_PER_SAMPLE.toShort()).putShort(16)
            .put("data".toByteArray(Charsets.US_ASCII)).putInt(dataBytes)
        file.outputStream().buffered().use { output ->
            output.write(header.array())
            for (index in 0 until turn.size) {
                val sample = turn.samples[index]
                val clamped = if (sample.isNaN()) 0f else sample.coerceIn(-1f, 1f)
                val scale = if (clamped < 0f) 32768 else 32767
                val pcm16 = (clamped * scale).roundToInt()
                output.write(pcm16 and 0xff)
                output.write((pcm16 shr 8) and 0xff)
            }
        }
    }

    companion object {
        private const val SAMPLE_RATE = 16_000
        private const val SAMPLES_PER_MS = SAMPLE_RATE / 1_000
        private const val BYTES_PER_SAMPLE = 2
        private const val WAV_HEADER_BYTES = 44
        private const val WAV_PREFIX = "utterance-"
        private const val MIN_VOICED_MS = 250
        private const val MAX_DURATION_MS = 20_000
        private const val MAX_SAMPLES = MAX_DURATION_MS * SAMPLES_PER_MS
        private const val MAX_RETAINED_TURNS = 24
    }
}
