package com.mobiinfer.demo

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class DuplexUtteranceRecapTest {
    @get:Rule
    val temp = TemporaryFolder()

    @Test
    fun summaryUsesNativeCountersAndAudioUnderrunsAcrossEngineRestarts() {
        val snapshots = listOf(
            """{"prefill_tokens":150,"prefill_ms":500,"decode_tokens":30,"decode_ms":1000,
               "dspark_accepted":8,"dspark_drafted":10,"tts_compute_ms":200,"tts_audio_ms":1000,
               "t2w_compute_ms":300,"t2w_audio_ms":1000}""" to 2,
            """{"prefill_tokens":50,"prefill_ms":500,"decode_tokens":10,"decode_ms":1000,
               "dspark_accepted":2,"dspark_drafted":10}""" to 1,
        )
        val summary = DuplexCallPerfSummary.fromSnapshots(12_500, snapshots)
        val card = DuplexCallRecapFormatter().formatCallSummary(DuplexCallMode.VOICE, 0, perf = summary)
        assertEquals(
            """
            Voice call · 13s · 0 turns
            20.0 tok/s · Prefill 200.0 · 3 underruns
            """.trimIndent(),
            card,
        )
        assertTrue(card.lines().size <= 2)
    }

    @Test
    fun writesStandardMonoWavAndCopiesAndClampsSamples() {
        var now = 1_234L
        val recorder = DuplexUtteranceRecorder(temp.root) { now }
        val pcm = floatArrayOf(-2f, -1f, -0.5f, 0f, 0.5f, 1f, 2f, Float.NaN)
            .copyOf(2_000)
        recorder.appendPcm(7, pcm, 125)
        pcm.fill(1f)
        now = 2_345
        recorder.appendPcm(7, FloatArray(2_000) { 0.25f }, 125)

        val capture = requireNotNull(recorder.finishTurn(7))
        assertEquals(7, capture.turnId)
        assertEquals(250L, capture.durationMs)
        assertEquals(1_234L, capture.startedAtMs)
        assertEquals(capture, recorder.finishTurn(7))

        val bytes = capture.wavFile.readBytes()
        val wav = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals(44 + 8_000, bytes.size)
        assertEquals("RIFF", String(bytes, 0, 4, Charsets.US_ASCII))
        assertEquals(bytes.size - 8, wav.getInt(4))
        assertEquals("WAVEfmt ", String(bytes, 8, 8, Charsets.US_ASCII))
        assertEquals(16, wav.getInt(16))
        assertEquals(1, wav.getShort(20).toInt())
        assertEquals(1, wav.getShort(22).toInt())
        assertEquals(16_000, wav.getInt(24))
        assertEquals(32_000, wav.getInt(28))
        assertEquals(2, wav.getShort(32).toInt())
        assertEquals(16, wav.getShort(34).toInt())
        assertEquals("data", String(bytes, 36, 4, Charsets.US_ASCII))
        assertEquals(8_000, wav.getInt(40))
        assertArrayEquals(
            intArrayOf(-32768, -32768, -16384, 0, 16384, 32767, 32767, 0),
            IntArray(8) { wav.getShort(44 + 2 * it).toInt() },
        )
        assertEquals(0, wav.getShort(44 + 2 * 1_999).toInt())
        assertEquals(8_192, wav.getShort(44 + 2 * 2_000).toInt())
    }

    @Test
    fun capsPcmAcrossFramesAndRejectsInsufficientVoicedDuration() {
        val recorder = DuplexUtteranceRecorder(temp.root)
        recorder.appendPcm(1, FloatArray(3_999), Long.MAX_VALUE)
        assertNull(recorder.finishTurn(1))
        recorder.appendPcm(2, FloatArray(4_000), 249)
        assertNull(recorder.finishTurn(2))

        recorder.appendPcm(3, FloatArray(319_999), 19_999)
        recorder.appendPcm(3, FloatArray(16) { -1f }, 1)
        recorder.appendPcm(3, FloatArray(16) { 1f }, 1)
        val capture = requireNotNull(recorder.finishTurn(3))
        assertEquals(20_000L, capture.durationMs)
        val bytes = capture.wavFile.readBytes()
        assertEquals(44 + 640_000, bytes.size)
        assertEquals(-32768, ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            .getShort(bytes.size - 2).toInt())
    }

    @Test
    fun nextSpeechUnitPreservesTheTurnAwaitingPublication() {
        val recorder = DuplexUtteranceRecorder(temp.root)
        val transcript = OmniVoiceSession.DuplexTranscript()
        recorder.appendPcm(1, FloatArray(16_000) { 0.25f }, 1_000)

        // Barge-in advances the transcript before launching asynchronous publication.
        val interrupted = requireNotNull(transcript.finish(1, "First reply", interrupted = true))
        // The producer may append the next unit before that publisher calls finishTurn.
        recorder.appendPcm(transcript.turnId.toInt(), FloatArray(8_000) { -0.5f }, 500)

        assertEquals(1_000L, recorder.currentDurationMs(interrupted.id.toInt()))
        val first = requireNotNull(recorder.finishTurn(interrupted.id.toInt()))
        val second = requireNotNull(recorder.finishTurn(transcript.turnId.toInt()))
        assertEquals(1_000L, first.durationMs)
        assertEquals(500L, second.durationMs)
        assertEquals(first, recorder.finishTurn(1))
        for ((capture, expected) in listOf(first to 8_192, second to -16_384)) {
            val wav = ByteBuffer.wrap(capture.wavFile.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
            assertEquals(capture.durationMs * 16L * 2L, wav.getInt(40).toLong())
            wav.position(44)
            while (wav.hasRemaining()) assertEquals(expected, wav.short.toInt())
        }
        recorder.clearAll()
    }

    @Test
    fun delayedPublicationKeepsRetentionBoundAndIgnoresLateOldFrames() {
        val recorder = DuplexUtteranceRecorder(temp.root)
        // Each newer turn seals its predecessor even when no publisher has run yet.
        for (id in 1..27) recorder.appendPcm(id, FloatArray(4_000), 250)
        assertNull(recorder.finishTurn(1))
        assertNull(recorder.finishTurn(2))
        val third = requireNotNull(recorder.finishTurn(3))
        recorder.appendPcm(3, FloatArray(4_000), 250)
        assertEquals(third, recorder.finishTurn(3))
        assertEquals(250L, third.durationMs)
        assertEquals(24, third.wavFile.parentFile?.listFiles()?.size)
        recorder.finishTurn(27)
        assertFalse(third.wavFile.exists())
        recorder.clearAll()
        assertTrue(requireNotNull(third.wavFile.parentFile?.listFiles()).isEmpty())
    }

    @Test
    fun evictsOldestFilesAndDeletesDiscardedAndClearedTurns() {
        val recorder = DuplexUtteranceRecorder(temp.root)
        val captures = (1..26).map { captureTurn(recorder, it) }
        val wavDir = requireNotNull(captures.last().wavFile.parentFile)
        assertFalse(captures[0].wavFile.exists())
        assertFalse(captures[1].wavFile.exists())
        assertTrue(captures.drop(2).all { it.wavFile.isFile })
        assertEquals(24, wavDir.listFiles()?.size)

        recorder.appendPcm(1, FloatArray(4_000), 250)
        assertNull(recorder.finishTurn(1))
        recorder.discardTurn(5)
        assertFalse(captures[4].wavFile.exists())
        assertNull(recorder.finishTurn(5))
        recorder.appendPcm(27, FloatArray(4_000), 250)
        recorder.discardTurn(27)
        recorder.appendPcm(27, FloatArray(4_000), 250)
        assertNull(recorder.finishTurn(27))

        recorder.appendPcm(28, FloatArray(4_000), 250)
        recorder.clearAll()
        recorder.clearAll()
        assertNull(recorder.finishTurn(28))
        assertTrue(requireNotNull(wavDir.listFiles()).isEmpty())
    }

    @Test
    fun failedEvictionKeepsTheFileLimitAndClearRetriesCleanup() {
        val recorder = DuplexUtteranceRecorder(temp.root)
        val captures = (1..24).map { captureTurn(recorder, it) }
        val oldest = captures.first().wavFile
        assertTrue(oldest.delete())
        assertTrue(oldest.mkdir())
        val blocker = File(oldest, "blocker").apply { writeText("test") }

        recorder.appendPcm(25, FloatArray(4_000), 250)
        assertNull(recorder.finishTurn(25))
        assertEquals(24, oldest.parentFile?.listFiles()?.size)

        recorder.clearAll()
        assertTrue(oldest.exists())
        assertTrue(blocker.delete())
        recorder.clearAll()
        assertFalse(oldest.exists())
        assertTrue(captures.none { it.wavFile.exists() })
    }

    @Test
    fun reclaimsPartialWavsLeftAfterProcessDeath() {
        val wavDir = temp.newFolder("duplex-utterances")
        val partial = File(wavDir, "utterance-1-stale.wav").apply { writeText("RIFF") }
        val unrelated = File(temp.root, "other.wav").apply { writeText("other") }

        val recorder = DuplexUtteranceRecorder(temp.root)
        assertFalse(partial.exists())
        assertTrue(unrelated.exists())
        assertTrue(captureTurn(recorder, 1).wavFile.isFile)
    }

    @Test
    fun patchesCommittedPlaceholderAndPreservesVerbatimInputAcrossDuplicateTurns() {
        val placeholder = DuplexRecapTurn(8, null, 3_200, "Partial answer", listOf("Search"), true)
        val action = DuplexRecapTurn(9, "  Take a photo  ", 0, "Done", emptyList(), false)
        val formatter = DuplexCallRecapFormatter(listOf(placeholder, action))
        assertEquals("Spoken turn (3.2s)", formatter.formatUserText(placeholder))
        val localized = DuplexCallRecapFormatter(strings = DuplexRecapStrings(spokenTurn = "语音发言 (%.1fs)"))
        assertEquals("语音发言 (3.2s)", localized.formatUserText(placeholder))
        assertEquals("  Take a photo  ", formatter.formatUserText(action))
        assertNull(formatter.formatUserText(placeholder.copy(userSpeechDurationMs = 0L)))
        assertNull(formatter.patchTurnUserText(8, "   "))
        assertNull(formatter.patchTurnUserText(99, "Unknown turn"))
        assertNull(formatter.patchTurnUserText(9, "Replace quick action"))

        val patched = requireNotNull(formatter.patchTurnUserText(8, "  What is this?  "))
        assertEquals("  What is this?  ", formatter.formatUserText(patched))
        assertEquals(placeholder.copy(userText = "  What is this?  "), patched)
        assertNull(formatter.patchTurnUserText(8, "Second callback"))
        formatter.recordTurn(placeholder.copy(aiText = "", toolSummaries = listOf(" Search ", "Look up"),
            interrupted = false))
        assertEquals(
            listOf(patched.copy(toolSummaries = listOf("Search", "Look up")), action),
            formatter.timelineTurns(),
        )
    }

    @Test
    fun summaryStaysCompactTwoLinesWhileSessionPreservesFullToolsAndTurns() {
        val first = DuplexRecapTurn(1, null, 400, "Partial answer", listOf("Search", ""), true)
        val second = DuplexRecapTurn(2, "Take a photo", 0, "Done", listOf(" Search ", "Camera"), false)
        val formatter = DuplexCallRecapFormatter(listOf(first, first, second))

        val compactNoPerf = formatter.formatCallSummary(
            DuplexCallMode.VIDEO,
            42_600,
            listOf("Discussed the route", "", " Discussed the route "),
        )
        assertEquals("Video call · 43s · 2 turns", compactNoPerf)
        assertEquals(1, compactNoPerf.lines().size)

        val compactWithPerf = formatter.formatCallSummary(
            DuplexCallMode.VIDEO,
            94_700,
            perf = DuplexCallPerfSummary(
                durationMs = 94_700,
                prefillTps = 60.1,
                decodeTps = 12.0,
                dsparkAcceptRate = 0.5,
                ttsRtf = 0.2,
                t2wRtf = 0.3,
                audioUnderruns = 0,
            ),
        )
        assertEquals(
            "Video call · 95s · 2 turns\n12.0 tok/s · Prefill 60.1 · 0 underruns",
            compactWithPerf,
        )
        assertEquals(2, compactWithPerf.lines().size)

        // Structured session still retains all turns and deduplicated tool summaries for Markdown export.
        val session = formatter.buildSession(DuplexCallMode.VIDEO, 42_600, 1_000L)
        assertEquals(2, session.turns.size)
        assertEquals(listOf("Search"), session.turns[0].toolSummaries)
        assertEquals(listOf("Search", "Camera"), session.turns[1].toolSummaries)

        assertEquals(
            "Voice call · 0s · 0 turns",
            DuplexCallRecapFormatter().formatCallSummary(DuplexCallMode.VOICE, 0),
        )
    }

    private fun captureTurn(recorder: DuplexUtteranceRecorder, turnId: Int): CapturedUtterance {
        recorder.appendPcm(turnId, FloatArray(4_000), 250)
        return requireNotNull(recorder.finishTurn(turnId))
    }
}
