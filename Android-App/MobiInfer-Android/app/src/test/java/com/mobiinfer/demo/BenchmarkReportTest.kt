package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class BenchmarkReportTest {

    @Test
    fun computesPrefillDecodeRatesAndTotalTokensAccurately() {
        val report = BenchmarkReport.fromStats(
            modelName = "Qwen3.5-35B-A3B",
            modelId = "qwen35-35b-a3b",
            backendLabel = "Hexagon NPU (HTP v81)",
            deviceLabel = "Phone X (Android 16 / SDK 36)",
            contextSizeTokens = 8192,
            memoryBudgetMb = 10200,
            nativePrefillMs = 500.0,
            nativePrefillTokens = 250,
            nativeDecodeMs = 2000.0,
            nativeDecodeTokens = 64,
            emittedChunks = 64,
            ttftMs = 520L,
            totalMs = 2520L,
        )

        assertEquals(500.0, report.prefillTokensPerSec!!, 1e-6)
        assertEquals(32.0, report.decodeTokensPerSec!!, 1e-6)
        assertEquals(314, report.totalTokens)
        assertEquals(520L, report.ttftMs)
        assertEquals(2520L, report.totalMs)
    }

    @Test
    fun handlesZeroNegativeAndNonFiniteTimingsSafely() {
        assertNull(BenchmarkReport.computeTokensPerSecond(0, 100.0))
        assertNull(BenchmarkReport.computeTokensPerSecond(-5, 100.0))
        assertNull(BenchmarkReport.computeTokensPerSecond(64, 0.0))
        assertNull(BenchmarkReport.computeTokensPerSecond(64, -10.0))
        assertNull(BenchmarkReport.computeTokensPerSecond(64, Double.NaN))
        assertNull(BenchmarkReport.computeTokensPerSecond(64, Double.POSITIVE_INFINITY))
        assertEquals("N/A", BenchmarkReport.formatRate(null))
        assertEquals("N/A", BenchmarkReport.formatRate(Double.NaN))
        assertEquals("N/A", BenchmarkReport.formatRate(0.0))

        val zeroReport = BenchmarkReport.fromStats(
            modelName = "",
            modelId = "test-model",
            backendLabel = "",
            deviceLabel = "",
            contextSizeTokens = -1,
            memoryBudgetMb = 0,
            nativePrefillMs = Double.NaN,
            nativePrefillTokens = -10,
            nativeDecodeMs = Double.POSITIVE_INFINITY,
            nativeDecodeTokens = 0,
            emittedChunks = 0,
            ttftMs = -5L,
            totalMs = 0L,
        )
        assertEquals("test-model", zeroReport.modelName)
        assertEquals("Unknown", zeroReport.backendLabel)
        assertEquals("Android", zeroReport.deviceLabel)
        assertNull(zeroReport.memoryBudgetMb)
        assertNull(zeroReport.prefillTokensPerSec)
        assertNull(zeroReport.decodeTokensPerSec)
        assertEquals(0, zeroReport.totalTokens)
    }

    @Test
    fun fallsBackToWallClockDecodeWhenNativeDecodeCountersAreZero() {
        val report = BenchmarkReport.fromStats(
            modelName = "Test Model",
            modelId = "test-model",
            backendLabel = "CPU",
            deviceLabel = "Test Device",
            contextSizeTokens = 4096,
            memoryBudgetMb = null,
            nativePrefillMs = 0.0,
            nativePrefillTokens = 200,
            nativeDecodeMs = 0.0,
            nativeDecodeTokens = 0,
            emittedChunks = 50,
            ttftMs = 1000L,
            totalMs = 3500L,
        )

        // Prefill fallback: 200 tok / 1000 ms = 200 tok/s
        assertEquals(200.0, report.prefillTokensPerSec!!, 1e-6)
        // Decode fallback: 50 chunks / (3500 - 1000 = 2500 ms) = 20 tok/s
        assertEquals(20.0, report.decodeTokensPerSec!!, 1e-6)
        assertEquals(250, report.totalTokens)
    }

    @Test
    fun formatsMarkdownDisplayAndLogLineWithEscapingAndRedaction() {
        val report = BenchmarkReport.fromStats(
            modelName = "Model | Pro",
            modelId = "model-pro",
            backendLabel = "Hexagon NPU Authorization: Bearer secret-value-99",
            deviceLabel = "Demo Phone",
            contextSizeTokens = 16384,
            memoryBudgetMb = 8000,
            nativePrefillMs = 400.0,
            nativePrefillTokens = 200,
            nativeDecodeMs = 1000.0,
            nativeDecodeTokens = 40,
            emittedChunks = 40,
            ttftMs = 410L,
            totalMs = 1410L,
        )

        val md = report.toMarkdownReport()
        assertTrue(md.contains("### MobiInfer On-Device Benchmark"))
        assertTrue(md.contains("Model \\| Pro (`model-pro`)"))
        assertTrue(md.contains("`n_ctx=16384`"))
        assertTrue(md.contains("| Requested memory budget | 8000 MB |"))
        assertTrue(md.contains("| Startup memory budget | N/A |"))
        assertFalse(md.contains("`budget="))
        assertTrue(md.contains("**500.0 tok/s** (200 tok)"))
        assertTrue(md.contains("**410 ms**"))
        assertTrue(md.contains("**40.0 tok/s** (40 tok)"))
        assertTrue(md.contains("| Total Tokens | 240 |"))
        assertTrue(md.contains("| Wall Time | 1.41 s |"))
        assertFalse(md.contains("secret-value-99"))
        assertTrue(md.contains("Bearer [REDACTED]"))

        val labels = BenchmarkReport.DisplayLabels(
            model = "Model",
            backend = "Backend",
            device = "Device",
            config = "Config",
            prefill = "Prefill",
            ttft = "TTFT",
            decode = "Decode",
            tokens = "Tokens",
            totalTime = "Wall Time",
            unavailable = "Unknown",
            requestedBudget = "Request",
            startupBudget = "Startup",
        )
        val display = report.toDisplayText(labels)
        assertTrue(display.contains("Request: 8000 MB"))
        assertTrue(display.contains("Startup: Unknown"))
        val capped = report.copy(memoryBudgetMb = 13700, startupBudgetMb = 8400, peakRamMb = 6144)
        assertTrue(capped.toDisplayText(labels).contains("Request: 13700 MB\nStartup: 8400 MB"))
        assertTrue(capped.toDisplayText(labels).contains("Peak RAM: 6144 MiB"))
        assertTrue(capped.toMarkdownReport().contains("| Startup memory budget | 8400 MB |"))
        val dense = capped.copy(memoryBudgetMb = null)
        assertFalse(dense.toDisplayText(labels).contains("Request:"))
        assertFalse(dense.toDisplayText(labels).contains("Startup:"))
        assertFalse(dense.toMarkdownReport().contains("memory budget"))
        assertTrue(display.contains("Prefill: 500.0 tok/s"))
        assertTrue(display.contains("TTFT: 410 ms"))
        assertTrue(display.contains("Decode: 40.0 tok/s"))
        assertTrue(display.contains("Tokens: 240 (prompt 200 + gen 40)"))

        val logLine = report.toLogLine()
        assertTrue(logLine.contains("model=model-pro"))
        assertTrue(logLine.contains("pf=500.0 tok/s"))
        assertTrue(logLine.contains("dec=40.0 tok/s"))
    }

    @Test
    fun benchmarkPromptIsDeterministicAndSubstantial() {
        val words = BenchmarkRunner.BENCHMARK_PROMPT.split(Regex("\\s+")).filter { it.isNotBlank() }
        assertTrue("Prompt should be ~150+ words (~200+ tokens)", words.size in 140..260)
        assertEquals(64, BenchmarkRunner.TARGET_DECODE_TOKENS)
    }

    @Test
    fun parsesPeakRamAndThermalDiagnosticsIntoMarkdownReport() {
        val procStatus = """
            Name:   mobiinfer
            VmPeak:  12345678 kB
            VmHWM:    6291456 kB
            VmRSS:    5242880 kB
        """.trimIndent()
        assertEquals(6144, BenchmarkReport.parseProcStatusPeakRssMb(procStatus))

        val rssOnlyStatus = "VmRSS:\t2048000 kB\n"
        assertEquals(2000, BenchmarkReport.parseProcStatusPeakRssMb(rssOnlyStatus))
        assertNull(BenchmarkReport.parseProcStatusPeakRssMb(""))

        assertEquals("Normal", BenchmarkReport.formatThermalStatusCode(0))
        assertEquals("Moderate", BenchmarkReport.formatThermalStatusCode(2))
        assertEquals("Shutdown", BenchmarkReport.formatThermalStatusCode(6))
        assertNull(BenchmarkReport.formatThermalStatusCode(-1))
        assertEquals("Normal", BenchmarkReport.formatThermalSummary("Normal", "Normal"))
        assertEquals("Normal -> Moderate", BenchmarkReport.formatThermalSummary("Normal", "Moderate"))

        val report = BenchmarkReport.fromStats(
            modelName = "Qwen4-35B-A3B",
            modelId = "qwen4-35b-a3b",
            backendLabel = "Hexagon NPU",
            deviceLabel = "Phone",
            contextSizeTokens = 8192,
            memoryBudgetMb = 10200,
            nativePrefillMs = 400.0,
            nativePrefillTokens = 220,
            nativeDecodeMs = 1500.0,
            nativeDecodeTokens = 64,
            emittedChunks = 64,
            ttftMs = 420L,
            totalMs = 1920L,
            peakRamMb = 6144,
            thermalBefore = "Normal",
            thermalAfter = "Light",
            speculativeLabel = "DFlash2",
        )
        val md = report.toMarkdownReport()
        assertTrue(md.contains("`spec=DFlash2`"))
        assertTrue(md.contains("| Peak RAM | 6144 MiB |"))
        assertTrue(md.contains("| Thermal | Normal -> Light |"))
        assertTrue(report.toLogLine().contains("peak_ram=6144MiB"))
        assertTrue(report.toLogLine().contains("thermal=Normal -> Light"))
    }

    private class FakeEngine(
        override var isModelLoaded: Boolean = true,
        private val mode: String = "ok",
    ) : BenchmarkRunner.BenchmarkEngine {
        override var loadedModel: LlamaEngine.LoadedModelDiagnostics? = LlamaEngine.LoadedModelDiagnostics(
            model = ModelInfo.AVAILABLE_MODELS.first { it.expertsDirectory != null },
            backendLabel = "HTP",
            contextSizeTokens = 8192,
            requestedBudgetMb = 13700,
            statsJson = """{"startup_budget_mb":8400,"active_draft_family":"draft-dflash"}""",
        )
        val thinkingHistory = mutableListOf<Boolean>()
        var clearCount = 0
        var resetStatsCount = 0
        var chatSetupMarkedCount = 0

        override suspend fun clearContext() {
            clearCount++
        }

        override suspend fun setEnableThinkingTransient(enable: Boolean) {
            thinkingHistory += enable
        }

        override suspend fun resetPerformanceStats() {
            resetStatsCount++
        }

        override fun sendUserPrompt(message: String, predictLength: Int): Flow<String> = flow {
            emit("tok1 ")
            if (mode == "cancel") throw CancellationException("User cancelled")
            if (mode == "fail") throw IllegalStateException("Decode failed")
            emit("tok2")
        }

        override suspend fun readPerformanceStatsSnapshot(): LlamaEngine.NativePerformanceStats =
            LlamaEngine.NativePerformanceStats(300.0, 220, 1200.0, 64)

        override fun markSettingsChatSetupPending() {
            chatSetupMarkedCount++
        }
    }

    @Test
    fun runnerRestoresThinkingClearsContextAndSurvivesCancelOrFailure() = runBlocking {
        // 1) Normal run with savedThinking = true
        val okEngine = FakeEngine(isModelLoaded = true, mode = "ok")
        var clockNs = 1_000_000_000L
        var thermCall = 0
        val okMeta = BenchmarkRunner.RunMetadata(
            deviceLabel = "TestDevice",
            savedThinking = true,
            readPeakRamMb = { 5500 },
            readThermalStatus = { if (thermCall++ == 0) "Normal" else "Light" },
            nanoTime = { clockNs += 250_000_000L; clockNs },
        )
        val okReport = BenchmarkRunner.runWithEngine(okEngine, okMeta)
        assertEquals(listOf(false, true), okEngine.thinkingHistory)
        assertEquals(2, okEngine.clearCount)
        assertEquals(1, okEngine.resetStatsCount)
        assertTrue(okEngine.chatSetupMarkedCount >= 2)
        val loadedModel = checkNotNull(okEngine.loadedModel).model
        assertEquals(loadedModel.id, okReport.modelId)
        assertEquals(loadedModel.displayName, okReport.modelName)
        assertEquals("HTP", okReport.backendLabel)
        assertEquals(8192, okReport.contextSizeTokens)
        assertEquals("DFlash2", okReport.speculativeLabel)
        assertEquals(13700, okReport.memoryBudgetMb)
        assertEquals(8400, okReport.startupBudgetMb)
        assertEquals(5500, okReport.peakRamMb)
        assertEquals("Normal -> Light", okReport.thermalSummary)

        // 2) Mid-decode cancellation still restores thinking and clears temporary KV state
        val cancelEngine = FakeEngine(isModelLoaded = true, mode = "cancel")
        var caughtCancel = false
        try {
            BenchmarkRunner.runWithEngine(cancelEngine, okMeta)
        } catch (_: CancellationException) {
            caughtCancel = true
        }
        assertTrue("CancellationException must propagate", caughtCancel)
        assertEquals(listOf(false, true), cancelEngine.thinkingHistory)
        assertEquals(2, cancelEngine.clearCount)

        // 3) Mid-decode failure still restores thinking and clears temporary KV state
        val failEngine = FakeEngine(isModelLoaded = true, mode = "fail")
        var caughtFail = false
        try {
            BenchmarkRunner.runWithEngine(failEngine, okMeta)
        } catch (_: IllegalStateException) {
            caughtFail = true
        }
        assertTrue("Failure exception must propagate", caughtFail)
        assertEquals(listOf(false, true), failEngine.thinkingHistory)
        assertEquals(2, failEngine.clearCount)

        // 4) Unloaded model rejects cleanly without mutating engine state
        val unloadedEngine = FakeEngine(isModelLoaded = false)
        var caughtUnloaded = false
        try {
            BenchmarkRunner.runWithEngine(unloadedEngine, okMeta)
        } catch (_: IllegalStateException) {
            caughtUnloaded = true
        }
        assertTrue(caughtUnloaded)
        assertTrue(unloadedEngine.thinkingHistory.isEmpty())
        assertEquals(0, unloadedEngine.clearCount)
    }

    @Test
    fun noStartupEstimateForMissingOrInvalidNativeStats() {
        for (raw in listOf(null, "{}", "malformed", """{"budget_mb":13700}""",
                """{"startup_budget_mb":0}""", """{"startup_budget_mb":-1}""",
                """{"startup_budget_mb":12.5}""", """{"startup_budget_mb":999999999999}""")) {
            assertNull(MemoryPressureController.parseStartupBudgetMb(raw))
        }
        assertEquals(10800, MemoryPressureController.parseStartupBudgetMb("""{"startup_budget_mb": 10800}"""))
    }

    @Test
    fun rejectsMixedLoadsAndDoesNotReuseThePreviousStartupBudget() = runBlocking {
        val metadata = BenchmarkRunner.RunMetadata("Phone", savedThinking = true)
        val engine = FakeEngine()
        val original = checkNotNull(engine.loadedModel)
        val reloaded = LlamaEngine.LoadedModelDiagnostics(original.model, "HTP", 4096, 10800, null)
        for (replacement in listOf(null, reloaded)) {
            engine.loadedModel = original
            try {
                BenchmarkRunner.runWithEngine(engine, metadata) { progress ->
                    if (progress is BenchmarkRunner.Progress.Decoding) engine.loadedModel = replacement
                }
                throw AssertionError("A report must describe one uninterrupted load")
            } catch (_: CancellationException) {
                // The original model was unloaded or replaced, even if its ID is unchanged.
            }
        }
        assertEquals(2, engine.clearCount) // Only the initial clear, never the replacement.
        val report = BenchmarkRunner.runWithEngine(engine, metadata)
        assertEquals(10800, report.memoryBudgetMb)
        assertNull(report.startupBudgetMb)
        assertNull(report.speculativeLabel)
        engine.loadedModel = LlamaEngine.LoadedModelDiagnostics(
            ModelInfo.AVAILABLE_MODELS.first { it.expertsDirectory == null },
            "CPU", 4096, null, """{"startup_budget_mb":8400}""",
        )
        val dense = BenchmarkRunner.runWithEngine(engine, metadata)
        assertNull(dense.memoryBudgetMb)
        assertNull(dense.startupBudgetMb)
    }

    @Test
    fun onlyAnAttachedDraftCanEnableTheReportLabel() {
        fun label(stats: String?) = BenchmarkRunner.resolveSpeculativeLabel(
            MemoryPressureController.parseActiveDraftFamily(stats)
        )
        for (raw in listOf(null, "{}", "malformed", """{"active_draft_family":""}""",
                """{"active_draft_family":null}""", """{"active_draft_family":"none"}""")) {
            assertEquals(null, label(raw))
        }
        assertEquals("DSpark", label("""{"active_draft_family":"draft-dspark"}"""))
        assertEquals("DFlash2", label("""{"ready":true,"active_draft_family": "draft-dflash"}"""))
        assertEquals("MTP", label("""{"active_draft_family":"draft-mtp"}"""))
        assertEquals("DSpine2", label("""{"active_draft_family":"draft-dspine"}"""))
        assertEquals("DFlashSpine", label("""{"active_draft_family":"draft-dflashspine"}"""))
        assertEquals("EAGLE3", label("""{"active_draft_family":"draft-eagle3"}"""))
        assertEquals("Draft", label("""{"active_draft_family":"draft-simple"}"""))
    }
}
