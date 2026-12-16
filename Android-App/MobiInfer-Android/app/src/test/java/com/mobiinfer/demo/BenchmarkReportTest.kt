package com.mobiinfer.demo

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
        assertTrue(md.contains("`n_ctx=16384`, `budget=8000 MB`"))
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
            unavailable = "N/A",
        )
        val display = report.toDisplayText(labels)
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
}
