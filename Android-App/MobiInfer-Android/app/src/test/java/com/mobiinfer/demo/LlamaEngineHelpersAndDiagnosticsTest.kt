package com.mobiinfer.demo

import com.mobiinfer.demo.diagnostics.ExecutionPath
import com.mobiinfer.demo.diagnostics.LifecycleDelta
import com.mobiinfer.demo.diagnostics.RequestOutcome
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class LlamaEngineHelpersAndDiagnosticsTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun parseNativeStatsSanitizesInvalidAndShortArrays() {
        val empty = LlamaPerformanceStatsParser.parseNativeStats(null, doubleArrayOf(10.0, 20.0))
        assertEquals(LlamaEngine.NativePerformanceStats(0.0, 0, 0.0, 0), empty)

        val sanitized = LlamaPerformanceStatsParser.parseNativeStats(
            serverMetrics = null,
            nativeValues = doubleArrayOf(Double.NaN, -5.0, 250.5, 42.0),
        )
        assertEquals(0.0, sanitized.prefillMs, 1e-6)
        assertEquals(0, sanitized.prefillTokens)
        assertEquals(250.5, sanitized.decodeMs, 1e-6)
        assertEquals(42, sanitized.decodeTokens)
    }

    @Test
    fun parsePerformanceRatesAndVisionEncodingMsPreferServerMetrics() {
        val server = ServerFirstChatBridge.TurnPerformanceMetrics(
            prefillMs = 100.0,
            prefillTokens = 50,
            decodeMs = 500.0,
            decodeTokens = 25,
            visionEncodeMs = 123.4,
            promptTokensTotal = 60,
            cachedTokens = 10,
            truncationReason = TruncationReason.OUTPUT_TOKEN_LIMIT,
            contextLimit = 4096,
        )
        val rates = LlamaPerformanceStatsParser.parsePerformanceRates(server, doubleArrayOf(1.0, 1.0, 1.0, 1.0))
        assertEquals(500.0, rates.first!!, 1e-6)
        assertEquals(50.0, rates.second!!, 1e-6)
        assertEquals(123L, LlamaPerformanceStatsParser.parseVisionEncodingMs(server, doubleArrayOf(0.0, 0.0, 0.0, 0.0, 999.0)))

        val nativeRates = LlamaPerformanceStatsParser.parsePerformanceRates(null, doubleArrayOf(200.0, 100.0, 0.0, 10.0))
        assertEquals(500.0, nativeRates.first!!, 1e-6)
        assertNull(nativeRates.second)
        assertEquals(77L, LlamaPerformanceStatsParser.parseVisionEncodingMs(null, doubleArrayOf(0.0, 0.0, 0.0, 0.0, 77.9)))
        assertNull(LlamaPerformanceStatsParser.parseVisionEncodingMs(null, doubleArrayOf(0.0, 0.0, 0.0, 0.0, -1.0)))
    }

    @Test
    fun buildTruncationInfoHandlesServerAndNativePaths() {
        val none = LlamaPerformanceStatsParser.buildTruncationInfo(
            serverMetrics = null,
            wasNativeTruncated = false,
            nativeStats = doubleArrayOf(10.0, 100.0, 20.0, 50.0),
            loadedContextSize = 4096,
        )
        assertEquals(TruncationReason.NONE, none.reason)

        val nativeHit = LlamaPerformanceStatsParser.buildTruncationInfo(
            serverMetrics = null,
            wasNativeTruncated = true,
            nativeStats = doubleArrayOf(10.0, 3000.0, 20.0, 1096.0),
            loadedContextSize = 4096,
        )
        assertEquals(TruncationReason.CONTEXT_LIMIT, nativeHit.reason)
        assertEquals(4096, nativeHit.usedTokens)
        assertEquals(4096, nativeHit.contextLimit)

        val serverHit = LlamaPerformanceStatsParser.buildTruncationInfo(
            serverMetrics = ServerFirstChatBridge.TurnPerformanceMetrics(
                prefillMs = 10.0,
                prefillTokens = 20,
                decodeMs = 30.0,
                decodeTokens = 40,
                visionEncodeMs = null,
                promptTokensTotal = 100,
                cachedTokens = 80,
                truncationReason = TruncationReason.OUTPUT_TOKEN_LIMIT,
                totalContextTokens = 140,
                contextLimit = 0,
            ),
            wasNativeTruncated = false,
            nativeStats = null,
            loadedContextSize = 8192,
        )
        assertEquals(TruncationReason.OUTPUT_TOKEN_LIMIT, serverHit.reason)
        assertEquals(140, serverHit.usedTokens)
        assertEquals(8192, serverHit.contextLimit)
    }

    @Test
    fun parseKvSnapshotStatsClampsBoundsAndFallsBackToDefaults() {
        val defaults = LlamaPerformanceStatsParser.parseKvSnapshotStats(null)
        assertEquals(0L, defaults.totalBytes)
        assertEquals(ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_BYTES, defaults.maxBytes)
        assertEquals(0, defaults.entryCount)
        assertEquals(ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_ENTRIES, defaults.maxEntries)

        val clamped = LlamaPerformanceStatsParser.parseKvSnapshotStats(longArrayOf(-10L, 0L, -3L, 0L))
        assertEquals(0L, clamped.totalBytes)
        assertEquals(1L, clamped.maxBytes)
        assertEquals(0, clamped.entryCount)
        assertEquals(1, clamped.maxEntries)
    }

    @Test
    fun videoVersionAndBackendDescriptionFormatting() {
        assertTrue(LlamaPerformanceStatsParser.isVideoUnderstandingVersion(46))
        assertTrue(LlamaPerformanceStatsParser.isVideoUnderstandingVersion(460))
        assertTrue(LlamaPerformanceStatsParser.isVideoUnderstandingVersion(461))
        assertTrue(LlamaPerformanceStatsParser.isVideoUnderstandingVersion(55))
        assertFalse(LlamaPerformanceStatsParser.isVideoUnderstandingVersion(5))
        assertFalse(LlamaPerformanceStatsParser.isVideoUnderstandingVersion(0))

        assertEquals(
            "Vulkan GPU",
            LlamaPerformanceStatsParser.formatBackendDescription("Vulkan GPU", false, "HTP fallback"),
        )
        assertEquals(
            "HTP fallback (Vulkan GPU)",
            LlamaPerformanceStatsParser.formatBackendDescription("Vulkan GPU", true, "HTP fallback"),
        )
        assertEquals(
            "HTP fallback",
            LlamaPerformanceStatsParser.formatBackendDescription("   ", true, "HTP fallback"),
        )
    }

    @Test
    fun hasBenchmarkRuntimeJsonDetectsOverrideKeysSafely() {
        val dir = tempFolder.newFolder("model")
        val modelFile = File(dir, "model.gguf").apply { writeText("stub") }
        assertFalse(LlamaPerformanceStatsParser.hasBenchmarkRuntimeJson(modelFile.absolutePath))

        val rtFile = File(dir, "runtime.json")
        rtFile.writeText("""{"unrelated": 1}""")
        assertFalse(LlamaPerformanceStatsParser.hasBenchmarkRuntimeJson(modelFile.absolutePath))

        rtFile.writeText("""{"max_tokens": 128}""")
        assertTrue(LlamaPerformanceStatsParser.hasBenchmarkRuntimeJson(modelFile.absolutePath))
    }

    @Test
    fun requestDiagnosticsStoreBoundsRingBufferAndComputesTimings() {
        val sinkLines = mutableListOf<String>()
        val store = LlamaRequestDiagnosticsStore(
            maxLines = 4,
            sink = { _, _, reqLine, snapLine ->
                sinkLines += reqLine
                sinkLines += snapLine
            },
        )
        assertEquals(1L, store.nextSequence())
        assertEquals(2L, store.nextSequence())

        repeat(3) { i ->
            store.recordTurn(
                requestSeq = (i + 1).toLong(),
                path = ExecutionPath.SERVER_FIRST,
                outcome = RequestOutcome.OK,
                modelId = "m1",
                backend = "HEXAGON_NPU",
                reqStartNs = 1_000_000_000L,
                firstTokenNs = 1_150_000_000L,
                nowNs = 1_500_000_000L,
                contextLimit = 4096,
                kvSnapshotEnabledFallback = true,
                lifecycle = LifecycleDelta(),
            )
        }

        val last = store.lastDiagnostics()
        assertNotNull(last)
        assertEquals(3L, last!!.requestSeq)
        assertEquals(150.0, last.ttftMs, 1e-3)
        assertEquals(500.0, last.totalMs, 1e-3)
        assertEquals(4, store.recentSnapshot().size)
        assertEquals(6, sinkLines.size)
    }

    @Test
    fun clearKvSnapshotsFallbackDeletesOnlySnapshotArtifacts() {
        val filesDir = tempFolder.newFolder("files")
        val cacheDir = tempFolder.newFolder("cache")
        val snapDir = File(filesDir, "kv_snapshots").apply { mkdirs() }
        val sysDir = File(cacheDir, "kvsnap").apply { mkdirs() }

        val idx = File(snapDir, "index.bin").apply { writeText("1") }
        val data = File(snapDir, "slot0.bin").apply { writeText("2") }
        val tmp1 = File(snapDir, "part.tmp").apply { writeText("3") }
        val keep1 = File(snapDir, "readme.txt").apply { writeText("keep") }

        val kv = File(sysDir, "sys.kvsnap").apply { writeText("4") }
        val dft = File(sysDir, "sys.kvsnap.dft").apply { writeText("5") }
        val meta = File(sysDir, "sys.meta").apply { writeText("6") }
        val tmp2 = File(sysDir, "sys.tmp.1").apply { writeText("7") }
        val keep2 = File(sysDir, "notes.log").apply { writeText("keep") }

        assertTrue(LlamaEngineRuntimeHelpers.clearKvSnapshotsFallback(filesDir, cacheDir))
        assertFalse(idx.exists())
        assertFalse(data.exists())
        assertFalse(tmp1.exists())
        assertTrue(keep1.exists())
        assertFalse(kv.exists())
        assertFalse(dft.exists())
        assertFalse(meta.exists())
        assertFalse(tmp2.exists())
        assertTrue(keep2.exists())
    }

    @Test
    fun historyRestorePayloadAndSystemTurnPrepend() {
        val turns = listOf(
            ChatHistoryTurn("user", "hi", listOf("content://ok1", "content://missing", "content://ok2")),
            ChatHistoryTurn("assistant", "hello"),
        )
        val withSys = LlamaEngineRuntimeHelpers.prependSystemPromptTurnIfNeeded(turns, "You are helpful.")
        assertEquals(3, withSys.size)
        assertEquals("system", withSys.first().role)
        assertEquals("You are helpful.", withSys.first().text)

        // Does not duplicate when a system turn is already present or prompt is blank.
        assertEquals(3, LlamaEngineRuntimeHelpers.prependSystemPromptTurnIfNeeded(withSys, "Again").size)
        assertEquals(2, LlamaEngineRuntimeHelpers.prependSystemPromptTurnIfNeeded(turns, "   ").size)

        val missing = mutableListOf<String>()
        val payload = LlamaEngineRuntimeHelpers.prepareHistoryRestorePayload(
            turns = turns,
            readUriBytes = { uri ->
                when (uri) {
                    "content://ok1" -> byteArrayOf(1, 2)
                    "content://ok2" -> byteArrayOf(3)
                    else -> null
                }
            },
            onMissingUri = { missing += it },
        )
        assertArrayEquals(arrayOf("user", "assistant"), payload.roles)
        assertArrayEquals(arrayOf("hi", "hello"), payload.texts)
        assertArrayEquals(intArrayOf(2, 0), payload.imageCounts)
        assertEquals(2, payload.images.size)
        assertEquals(listOf("content://missing"), missing)
        assertEquals(2, payload.bridgeRestore[0].second.size)
        assertEquals(0, payload.bridgeRestore[1].second.size)

        assertEquals("", LlamaEngineRuntimeHelpers.formatNativeErrorSuffix("   "))
        assertEquals(": out of vmem", LlamaEngineRuntimeHelpers.formatNativeErrorSuffix(" out of vmem "))
    }

    @Test
    fun withNativeTimeoutReturnsUnwrapsAndSignalsTimeout() {
        var timedOut = false
        val ok = LlamaEngineRuntimeHelpers.withNativeTimeout(
            what = "fast-op",
            timeoutSeconds = 2L,
            onTimedOut = { timedOut = true },
        ) { 42 }
        assertEquals(42, ok)
        assertFalse(timedOut)

        val unwrapped = try {
            LlamaEngineRuntimeHelpers.withNativeTimeout(
                what = "throw-op",
                timeoutSeconds = 2L,
                onTimedOut = { timedOut = true },
            ) { throw IllegalArgumentException("bad arg") }
            null
        } catch (e: IllegalArgumentException) {
            e
        }
        assertNotNull(unwrapped)
        assertEquals("bad arg", unwrapped!!.message)
        assertFalse(timedOut)

        val timeoutErr = try {
            LlamaEngineRuntimeHelpers.withNativeTimeout(
                what = "stuck-op",
                timeoutSeconds = 1L,
                onTimedOut = { timedOut = true },
            ) {
                Thread.sleep(5_000L)
                1
            }
            null
        } catch (e: LlamaEngineRuntimeHelpers.NativeCallTimeoutException) {
            e
        }
        assertNotNull(timeoutErr)
        assertTrue(timedOut)
        assertTrue(timeoutErr!!.message!!.contains("stuck-op timed out after 1s"))
    }
}
