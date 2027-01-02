package com.mobiinfer.demo

import android.content.Context
import android.media.AudioFormat
import android.media.AudioTrack
import android.media.PlaybackParams
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.DataInputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean

internal class VoxCpmStreamingSpeaker(
    private val context: Context,
    private val isChatGenerating: () -> Boolean,
) : ChatReadAloudSpeaker {
    private val focus = ChatSpeechAudioFocus(context)
    private val readAloudActive = AtomicBoolean(false)

    override suspend fun speak(
        sentences: List<String>,
        speechRate: Float,
        onStarted: () -> Unit,
        onFinished: () -> Unit,
        onError: (String) -> Unit,
    ) {
        focus.play({ onError(context.getString(R.string.read_aloud_playback_error)) }) {
            neuralPlayback.withLock {
                val model = withContext(Dispatchers.IO) { installedModel(context) }
                    ?: throw VoxCpmUnavailable(VoxCpmFallback.NOT_INSTALLED)
                if (isChatGenerating() || EngineCapabilityArbitrator.snapshotActiveStacks().llmBusy) {
                    throw VoxCpmUnavailable(VoxCpmFallback.BUSY)
                }
                val engine = TtsEngine.getInstance(context)
                readAloudActive.set(true)
                val cancelHook = currentCoroutineContext()[Job]?.invokeOnCompletion { cause ->
                    if (cause != null) engine.cancel()
                }
                try {
                    val loaded = try {
                        engine.loadReadAloudModel(model)
                    } catch (e: CancellationException) {
                        throw e
                    } catch (_: Exception) {
                        false
                    }
                    if (!loaded) throw VoxCpmUnavailable(VoxCpmFallback.UNAVAILABLE)
                    var started = false
                    withContext(Dispatchers.IO) {
                        streamReadAloudSentences(
                            cacheDirectory = File(context.cacheDir, "read_aloud"),
                            sentences = sentences,
                            synthesize = { sentence, wav ->
                                check(engine.generate(
                                    text = sentence,
                                    outputPath = wav.path,
                                    expectedModelId = model.id,
                                )) { "VoxCPM synthesis failed" }
                            },
                            play = { wav ->
                                playWav(wav, speechRate) {
                                    if (!started) {
                                        started = true
                                        withContext(Dispatchers.Main.immediate) { onStarted() }
                                    }
                                }
                            },
                        )
                    }
                    onFinished()
                } finally {
                    cancelHook?.dispose()
                    readAloudActive.set(false)
                    engine.unloadReadAloudModel(model.id)
                }
            }
        }
    }

    private suspend fun playWav(file: File, rate: Float, onPlaying: suspend () -> Unit) {
        // TtsEngine's native writer emits a 44-byte PCM16 mono header.
        val wav = DataInputStream(file.inputStream().buffered()).use { input ->
            val header = ByteBuffer.wrap(ByteArray(44).also(input::readFully)).order(ByteOrder.LITTLE_ENDIAN)
            check(header.capacity() == 44 && header.getInt(0) == 0x46464952 &&
                header.getInt(8) == 0x45564157 && header.getShort(20).toInt() == 1 &&
                header.getShort(22).toInt() == 1 && header.getShort(34).toInt() == 16 &&
                header.getInt(36) == 0x61746164) { "Invalid VoxCPM WAV format" }
            val bytes = header.getInt(40)
            check(bytes in 2..(64 * 1024 * 1024) && bytes % 2 == 0 && file.length() == 44L + bytes)
            val samples = ShortArray(bytes / 2)
            val pcm = ByteArray(bytes).also(input::readFully)
            ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(samples)
            Pcm(samples, header.getInt(24))
        }
        val track = AudioTrack.Builder()
            .setAudioAttributes(ChatSpeechAudioFocus.attributes)
            .setAudioFormat(
                AudioFormat.Builder()
                    .setSampleRate(wav.sampleRate)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build(),
            )
            .setTransferMode(AudioTrack.MODE_STATIC)
            .setBufferSizeInBytes(wav.samples.size * 2)
            .build()
        try {
            check(track.state == AudioTrack.STATE_INITIALIZED) { "AudioTrack initialization failed" }
            check(track.write(wav.samples, 0, wav.samples.size) == wav.samples.size)
            track.playbackParams = PlaybackParams().allowDefaults().setSpeed(rate)
            currentCoroutineContext().ensureActive()
            track.play()
            onPlaying()
            awaitStaticAudioTrackDrain(
                totalFrames = wav.samples.size.toLong(),
                sampleRate = wav.sampleRate,
                playbackRate = rate,
                readHeadPosition = { track.playbackHeadPosition },
            )
        } finally {
            runCatchingNonCancellation {
                if (track.state == AudioTrack.STATE_INITIALIZED) {
                    track.pause()
                    track.flush()
                }
            }
            track.release()
        }
    }

    override fun stop() {
        focus.stop()
        if (readAloudActive.get()) {
            TtsEngine.getInstanceOrNull()?.cancel()
        }
    }

    override fun release() = stop()

    private data class Pcm(val samples: ShortArray, val sampleRate: Int)

    companion object {
        private val neuralPlayback = Mutex()

        /** The chat selection stays on the LLM. Check both the catalog and imported TTS pairs. */
        fun installedModel(context: Context): ModelInfo? =
            (ModelInfo.AVAILABLE_MODELS.asSequence() + ScannedModelRegistry.models().asSequence())
                .filter { it.isTts }
                .sortedByDescending { ScannedModelRegistry.voxCpmVersion(it.ggufFileName) }
                .firstOrNull { ModelStorage.modelsExist(context, it) }
    }
}

/**
 * Waits for a [AudioTrack.MODE_STATIC] playback to drain with unsigned 32-bit head masking.
 * Qualcomm Audio HALs with [PlaybackParams.setSpeed] can stall a few frames short of [totalFrames];
 * once [expectedDuration] has elapsed and the head stops advancing (or the bounded overrun budget
 * expires), drain completes cleanly instead of throwing a false playback error.
 */
internal suspend fun awaitStaticAudioTrackDrain(
    totalFrames: Long,
    sampleRate: Int,
    playbackRate: Float,
    readHeadPosition: () -> Int,
    nowMs: () -> Long = { System.nanoTime() / 1_000_000L },
    sleepMs: suspend (Long) -> Unit = { delay(it) },
    pollIntervalMs: Long = 10L,
    stagnationGraceMs: Long = 150L,
    maxOverrunMs: Long = 3_000L,
) {
    if (totalFrames <= 0L) return
    val safeRate = playbackRate.coerceAtLeast(0.1f)
    val expectedDurationMs = (totalFrames * 1000.0 / sampleRate.coerceAtLeast(1) / safeRate).toLong()
    val startMs = nowMs()
    val maxEndMs = startMs + expectedDurationMs + maxOverrunMs
    var lastHead = readHeadPosition().toLong() and 0xFFFF_FFFFL
    var lastAdvanceMs = startMs
    while (lastHead < totalFrames) {
        currentCoroutineContext().ensureActive()
        val now = nowMs()
        val elapsedMs = now - startMs
        if (now - maxEndMs >= 0L) break
        if (elapsedMs >= expectedDurationMs && now - lastAdvanceMs >= stagnationGraceMs) break
        sleepMs(pollIntervalMs)
        val head = readHeadPosition().toLong() and 0xFFFF_FFFFL
        if (head > lastHead) {
            lastHead = head
            lastAdvanceMs = nowMs()
        }
    }
}
