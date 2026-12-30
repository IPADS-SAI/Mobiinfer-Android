package com.mobiinfer.demo

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Opt-in real-device test. Supply an app-readable Omni bundle directory as omniModelDir
 * and a 16 kHz mono little-endian PCM16 speech fixture as omniSpeechPcm.
 */
@RunWith(AndroidJUnit4::class)
class OmniVoiceDeviceTest {
    @Test
    fun transcribesSpeechAndSynthesizesReply() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue(args.getString("omniVoiceTest") == "true")
        val app = InstrumentationRegistry.getInstrumentation().targetContext
        LlamaEngine.getInstance(app)
        runBlocking { withTimeout(60_000) { LlamaEngine.awaitBackendProbed() } }
        assertTrue("Hexagon backend is unavailable", LlamaEngine.getActiveBackend().isHexagonNpu)
        val modelId = args.getString("omniModelId") ?: "minicpm-o-5_5-q3k"
        val model = checkNotNull(ModelInfo.findModelFor(modelId, RuntimeBackend.NPU_HEXAGON)) {
            "Unknown Hexagon Omni model $modelId"
        }
        check(model.isOmni)
        val modelDir = File(requireNotNull(args.getString("omniModelDir")))
        check(ModelStorage.modelsExistInDir(modelDir, model)) { "Incomplete Omni bundle in $modelDir" }
        val recording = readPcm16(File(requireNotNull(args.getString("omniSpeechPcm"))))
        val expected = normalize(args.getString("omniExpectedText") ?: "查北京天气")
        require(expected.isNotEmpty())

        fun initialize(engine: OmniEngine, useTts: Boolean) {
            assertTrue("Omni JNI initialization failed", engine.init(
                modelDir = modelDir.absolutePath,
                llmPath = File(modelDir, model.ggufFileName).absolutePath,
                audioPath = File(modelDir, checkNotNull(model.audioFileName)).absolutePath,
                ttsPath = if (useTts) File(modelDir, checkNotNull(model.ttsFileName)).absolutePath else "",
                expertsDir = File(modelDir, checkNotNull(model.expertsDirectory)).absolutePath,
                useTts = useTts,
                duplexMode = false,
                nCtx = 2048,
                cacheDir = app.cacheDir,
            ))
        }

        OmniEngine().use { engine ->
            initialize(engine, useTts = false)
            assertTrue(engine.initSystemPrompt(systemPrompt =
                "Transcribe the user's audio verbatim in its original language. Output only the transcription."
            ))
            assertTrue(engine.prefillUnit(audioPcm16k = recording, isEnd = true))
            val transcription = engine.decodeUnit(maxTokens = 160, speak = false)
            assertTrue("ASR native decode failed", transcription.ok)
            assertTrue("Unexpected transcript: ${transcription.text}", normalize(transcription.text).contains(expected))
            assertEquals(0, transcription.audioSampleCount)
            Log.i(TAG, "ASR text: ${transcription.text}")
        }

        OmniEngine().use { engine ->
            initialize(engine, useTts = true)
            val finished = CountDownLatch(1)
            val sampleCount = AtomicInteger()
            val audibleSamples = AtomicInteger()
            val invalidChunk = AtomicReference<String>()
            val audio = AudioChunkListener { samples, rate, isFinal, _ ->
                if (rate != OmniEngine.OUTPUT_SAMPLE_RATE || samples.any { !it.isFinite() }) {
                    invalidChunk.compareAndSet(null, "Invalid PCM chunk at ${rate} Hz")
                }
                sampleCount.addAndGet(samples.size)
                audibleSamples.addAndGet(samples.count { abs(it) > 0.0001f })
                if (isFinal) finished.countDown()
            }
            assertTrue(engine.initSystemPrompt(systemPrompt =
                "Answer the user's spoken request concisely in the language they speak."
            ))
            assertTrue(engine.prefillUnit(audioPcm16k = recording, isEnd = true))
            val reply = engine.decodeUnit(maxTokens = 32, listener = audio, speak = true)
            assertTrue("Voice reply native decode failed", reply.ok)
            assertFalse("Reply text is blank", reply.text.isBlank())
            assertTrue("Timed out waiting for final reply PCM", finished.await(180, TimeUnit.SECONDS))
            assertNull(invalidChunk.get())
            assertTrue("Empty reply audio", sampleCount.get() >= OmniEngine.OUTPUT_SAMPLE_RATE / 10)
            assertTrue("Reply PCM was silent", audibleSamples.get() >= 100)
            Log.i(TAG, "Reply text: ${reply.text}; PCM samples: ${sampleCount.get()}; audible: ${audibleSamples.get()}")
        }
    }

    private fun normalize(text: String): String = text.filter(Char::isLetterOrDigit)

    private fun readPcm16(file: File): FloatArray {
        val sampleRate = OmniEngine.INPUT_SAMPLE_RATE
        val byteCount = file.length()
        require(byteCount in (sampleRate / 2).toLong()..(sampleRate * 30L) && byteCount % 2L == 0L) {
            "Expected 0.25–15 seconds of 16 kHz mono PCM16 in $file"
        }
        val bytes = file.readBytes()
        val pcm = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        return FloatArray(pcm.remaining()) { pcm.get() / 32768f }
    }

    companion object {
        private const val TAG = "OmniVoiceDeviceTest"
    }
}
