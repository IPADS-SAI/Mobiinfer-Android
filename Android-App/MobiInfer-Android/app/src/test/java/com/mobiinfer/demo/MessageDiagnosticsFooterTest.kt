package com.mobiinfer.demo

import com.mobiinfer.demo.diagnostics.ExecutionPath
import com.mobiinfer.demo.diagnostics.LifecycleDelta
import com.mobiinfer.demo.diagnostics.MessageDiagnosticsSnapshot
import com.mobiinfer.demo.diagnostics.RequestDiagnosticsFormatter
import com.mobiinfer.demo.diagnostics.RequestOutcome
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class MessageDiagnosticsFooterTest {

    private fun mainDir(): File {
        val candidates = listOf(File("src/main"), File("app/src/main"))
        return candidates.firstOrNull { File(it, "res/layout/item_ai_message.xml").isFile }
            ?: error("Unable to locate app/src/main from ${File(".").absolutePath}")
    }

    @Test
    fun formatAiMetricsLayout_rendersPlainTwoLineMetricsInEnAndZhWithoutChevron() {
        val metrics = InferenceMetrics(
            imageProcessingMs = null,
            prefillTokensPerSecond = 652.7,
            decodeTokensPerSecond = 43.4,
            totalMs = 16900L,
            prefillTokens = 2062,
            decodeTokens = 600,
            contextUsedTokens = 2662,
            contextLimitTokens = 4096,
            contextFoldSavedTokens = 2748,
        )
        val snapshot = MessageDiagnosticsSnapshot(
            ramDeltaMb = 7987, // 7.8 GB
            sysMemAvailableMb = 5530,
            peakVmHwmMb = 1638,
            kvUsedTokens = 2662, // 2.7K / 4K (65%)
            kvCapacityTokens = 4096,
            requestedContextSize = 4096,
            effectiveContextSize = 4096,
            prefillTokens = 2062,
            decodeTokens = 600,
        )

        val renderedEn = ChatAdapter.formatAiMetricsLayout(
            isGenerating = false,
            metrics = metrics,
            diagnostics = snapshot,
        )
        assertEquals(
            "Prefill 652.7 tok/s · Decode 43.4 tok/s · Total 16.9s\nPeak RAM 7.8 GB · Context 2.7K / 4K (65%)",
            renderedEn.metricsText,
        )
        assertFalse("Must not render expand chevron", renderedEn.metricsText!!.contains("▾"))
        assertFalse("Must not render collapse chevron", renderedEn.metricsText!!.contains("▴"))
        assertFalse("Must not prefix Peak RAM with +", renderedEn.metricsText!!.contains("+7.8"))
        assertEquals(
            "✦ Context auto-compacted (~2748 tokens saved)",
            renderedEn.compactionBadgeText,
        )

        val zhLabels = ChatAdapter.Companion.AiMetricsLabels(
            formatTotal = { dur -> "总耗时 $dur" },
            formatCompactionSaved = { saved -> "✦ 已自动压缩上下文（省 ~$saved tokens）" },
            summaryLabels = MessageDiagnosticsSnapshot.SummaryLabels(
                formatRamDelta = { size -> "峰值内存 $size" },
                formatRssFallback = { size -> "峰值内存 $size" },
                formatContext = { used, cap, pct -> "上下文 $used / $cap ($pct%)" },
            ),
        )
        val renderedZh = ChatAdapter.formatAiMetricsLayout(
            isGenerating = false,
            metrics = metrics,
            diagnostics = snapshot,
            labels = zhLabels,
        )
        assertEquals(
            "Prefill 652.7 tok/s · Decode 43.4 tok/s · 总耗时 16.9s\n峰值内存 7.8 GB · 上下文 2.7K / 4K (65%)",
            renderedZh.metricsText,
        )
        assertEquals(
            "✦ 已自动压缩上下文（省 ~2748 tokens）",
            renderedZh.compactionBadgeText,
        )
    }

    @Test
    fun formatAiMetricsLayout_legacyPersistedMessageFallbackIsConcise() {
        val legacyWithContext = InferenceMetrics(
            imageProcessingMs = null,
            prefillTokensPerSecond = 652.7,
            decodeTokensPerSecond = 43.4,
            totalMs = 16900L,
            prefillTokens = 2062,
            decodeTokens = 600,
            contextUsedTokens = 2662,
            contextLimitTokens = 4096,
            contextFoldSavedTokens = 1234,
        )
        val renderedWithContext = ChatAdapter.formatAiMetricsLayout(
            isGenerating = false,
            metrics = legacyWithContext,
            diagnostics = null,
        )
        assertEquals(
            "Prefill 652.7 tok/s · Decode 43.4 tok/s · Total 16.9s\nContext 2.7K / 4K (65%)",
            renderedWithContext.metricsText,
        )
        assertEquals(
            "✦ Context auto-compacted (~1234 tokens saved)",
            renderedWithContext.compactionBadgeText,
        )

        // Legacy persisted message without context limit falls back cleanly to token counts.
        val legacyTokensOnly = InferenceMetrics(
            imageProcessingMs = 1200L,
            prefillTokensPerSecond = 500.0,
            decodeTokensPerSecond = 40.0,
            totalMs = 8500L,
            prefillTokens = 1200,
            decodeTokens = 150,
            contextUsedTokens = null,
            contextLimitTokens = null,
            contextFoldSavedTokens = null,
        )
        val renderedTokensOnly = ChatAdapter.formatAiMetricsLayout(
            isGenerating = false,
            metrics = legacyTokensOnly,
            diagnostics = null,
        )
        assertEquals(
            "Image processing 1.2s · Prefill 500.0 tok/s · Decode 40.0 tok/s · Total 8.5s\nPrefill: 1200 tokens · Decode: 150 tokens",
            renderedTokensOnly.metricsText,
        )
        assertNull(renderedTokensOnly.compactionBadgeText)
    }

    @Test
    fun formatAiMetricsLayout_hidesAllMetricsWhileGenerating() {
        val metrics = InferenceMetrics(
            imageProcessingMs = null,
            prefillTokensPerSecond = 600.0,
            decodeTokensPerSecond = 45.0,
            totalMs = 5000L,
            contextFoldSavedTokens = 500,
        )
        val snapshot = MessageDiagnosticsSnapshot(ramDeltaMb = 4096, kvUsedTokens = 512, kvCapacityTokens = 4096)
        val rendered = ChatAdapter.formatAiMetricsLayout(
            isGenerating = true,
            metrics = metrics,
            diagnostics = snapshot,
        )
        assertNull(rendered.metricsText)
        assertNull(rendered.compactionBadgeText)
    }

    @Test
    fun expandableDrawerViewsAndSettingsToggleAreCompletelyRemoved() {
        val dir = mainDir()
        val modelManagerLayout = File(dir, "res/layout/activity_model_manager.xml").readText()
        assertFalse(modelManagerLayout.contains("switch_message_diagnostics_footer"))
        assertFalse(modelManagerLayout.contains("card_message_diagnostics_footer"))
        assertFalse(modelManagerLayout.contains("div_message_diagnostics_footer"))
        assertFalse(modelManagerLayout.contains("message_diagnostics_footer_"))

        val modelManagerActivity = File(dir, "java/com/mobiinfer/demo/ModelManagerActivity.kt").readText()
        assertFalse(modelManagerActivity.contains("switch_message_diagnostics_footer"))
        assertFalse(modelManagerActivity.contains("setupMessageDiagnosticsFooter"))
        assertFalse(modelManagerActivity.contains("isMessageDiagnosticsFooterEnabled"))
        assertFalse(modelManagerActivity.contains("setMessageDiagnosticsFooterEnabled"))

        val modelPrefsStore = File(dir, "java/com/mobiinfer/demo/ModelPrefsStore.kt").readText()
        assertFalse(modelPrefsStore.contains("KEY_MESSAGE_DIAGNOSTICS_FOOTER_ENABLED"))
        assertFalse(modelPrefsStore.contains("isMessageDiagnosticsFooterEnabled"))
        assertFalse(modelPrefsStore.contains("setMessageDiagnosticsFooterEnabled"))

        val mainActivity = File(dir, "java/com/mobiinfer/demo/MainActivity.kt").readText()
        assertFalse(mainActivity.contains("setShowMessageDiagnostics"))
        assertFalse(mainActivity.contains("isMessageDiagnosticsFooterEnabled"))

        val aiMessageLayout = File(dir, "res/layout/item_ai_message.xml").readText()
        for (removedId in listOf(
            "layout_diagnostics_footer",
            "tv_diagnostics_summary",
            "btn_diagnostics_summary",
            "tv_diagnostics_chevron",
            "layout_diagnostics_details",
            "tv_diagnostics_details",
            "btn_copy_diagnostics",
        )) {
            assertFalse("item_ai_message.xml must not contain $removedId", aiMessageLayout.contains(removedId))
        }
        val metricsIdx = aiMessageLayout.indexOf("android:id=\"@+id/tv_ai_metrics\"")
        val badgeIdx = aiMessageLayout.indexOf("android:id=\"@+id/tv_ai_compaction_badge\"")
        val actionsIdx = aiMessageLayout.indexOf("android:id=\"@+id/layout_ai_actions\"")
        assertTrue("tv_ai_metrics must precede tv_ai_compaction_badge", metricsIdx in 0 until badgeIdx)
        assertTrue("tv_ai_compaction_badge must precede layout_ai_actions", badgeIdx in 0 until actionsIdx)
    }

    @Test
    fun localizedStringsMatchPlainPeakRamAndContextFormatAcrossAllFourLocales() {
        val resDir = File(mainDir(), "res")
        val expectedByBucket = mapOf(
            "values" to ("Peak RAM %1\$s" to "Context %1\$s / %2\$s (%3\$d%%)"),
            "values-zh" to ("峰值内存 %1\$s" to "上下文 %1\$s / %2\$s (%3\$d%%)"),
            "values-b+zh+Hant" to ("峰值記憶體 %1\$s" to "上下文 %1\$s / %2\$s (%3\$d%%)"),
            "values-de" to ("Spitzen-RAM %1\$s" to "Kontext %1\$s / %2\$s (%3\$d%%)"),
        )
        for ((bucket, expected) in expectedByBucket) {
            val xml = File(resDir, "$bucket/strings.xml").readText()
            val (ramFmt, ctxFmt) = expected
            assertTrue("$bucket ram_delta", xml.contains("<string name=\"diag_footer_ram_delta\">$ramFmt</string>"))
            assertTrue("$bucket rss_fallback", xml.contains("<string name=\"diag_footer_rss_fallback\">$ramFmt</string>"))
            assertTrue("$bucket context", xml.contains("<string name=\"diag_footer_context\">$ctxFmt</string>"))
            for (removedKey in listOf("copy_diagnostics", "diagnostics_copied", "diagnostics_copy_failed", "diag_footer_avail")) {
                assertFalse("$bucket must not retain unused $removedKey", xml.contains("name=\"$removedKey\""))
            }
        }
    }

    @Test
    fun parseProcMemAvailableMb_handlesTypicalAndEdgeInputs() {
        val sample = """
            MemTotal:       15884288 kB
            MemFree:          420100 kB
            MemAvailable:    5662310 kB
            Buffers:           12340 kB
        """.trimIndent()
        assertEquals(5529, MessageDiagnosticsSnapshot.parseProcMemAvailableMb(sample))
        assertEquals(1, MessageDiagnosticsSnapshot.parseProcMemAvailableMb("MemAvailable: 512 kB\n"))
        assertNull(MessageDiagnosticsSnapshot.parseProcMemAvailableMb(""))
        assertNull(MessageDiagnosticsSnapshot.parseProcMemAvailableMb("MemTotal: 16000000 kB\n"))
        assertNull(MessageDiagnosticsSnapshot.parseProcMemAvailableMb("MemAvailable: 0 kB\n"))
        assertNull(MessageDiagnosticsSnapshot.parseProcMemAvailableMb("MemAvailable: invalid kB\n"))
    }

    @Test
    fun computeRamDeltaMb_capturesNpuDeltaAndHandlesMissingBaseline() {
        assertEquals(7987, MessageDiagnosticsSnapshot.computeRamDeltaMb(13517, 5530))
        assertEquals(0, MessageDiagnosticsSnapshot.computeRamDeltaMb(5000, 6200))
        assertNull(MessageDiagnosticsSnapshot.computeRamDeltaMb(null, 5530))
        assertNull(MessageDiagnosticsSnapshot.computeRamDeltaMb(13517, null))
        assertNull(MessageDiagnosticsSnapshot.computeRamDeltaMb(0, 5530))
        assertNull(MessageDiagnosticsSnapshot.computeRamDeltaMb(13517, -1))
    }

    @Test
    fun formatCollapsedSummary_showsPlainPeakRamCompactTokensAndClampedNCtx() {
        val full = MessageDiagnosticsSnapshot(
            ramDeltaMb = 7987, // 7.8 GB
            sysMemAvailableMb = 5530, // 5.4 GB
            peakVmHwmMb = 1638, // 1.6 GB
            kvUsedTokens = 6400,
            kvCapacityTokens = 32768,
            requestedContextSize = 32768,
            effectiveContextSize = 32768,
        )
        assertEquals(
            "Peak RAM 7.8 GB · Context 6.4K / 32K (20%)",
            MessageDiagnosticsSnapshot.formatCollapsedSummary(full),
        )

        val clamped = full.copy(requestedContextSize = 65536, effectiveContextSize = 32768)
        assertEquals(
            "Peak RAM 7.8 GB · Context 6.4K / 32K (20%) · n_ctx 32,768 (req 65,536)",
            MessageDiagnosticsSnapshot.formatCollapsedSummary(clamped),
        )

        val empty = MessageDiagnosticsSnapshot()
        assertEquals("", MessageDiagnosticsSnapshot.formatCollapsedSummary(empty))
    }

    @Test
    fun formatCollapsedSummary_fallsBackToPeakVmHwmWhenRamDeltaMissingOrZero() {
        val noBaseline = MessageDiagnosticsSnapshot(
            ramDeltaMb = null,
            sysMemAvailableMb = 5530,
            peakVmHwmMb = 1638,
            kvUsedTokens = 512,
            kvCapacityTokens = 4096,
            requestedContextSize = 4096,
            effectiveContextSize = 4096,
        )
        val summaryNoBaseline = MessageDiagnosticsSnapshot.formatCollapsedSummary(noBaseline)
        assertEquals("Peak RAM 1.6 GB · Context 512 / 4K (13%)", summaryNoBaseline)
        assertFalse("Must never show +0.0 GB", summaryNoBaseline.contains("+0"))

        val zeroDelta = noBaseline.copy(ramDeltaMb = 0)
        val summaryZeroDelta = MessageDiagnosticsSnapshot.formatCollapsedSummary(zeroDelta)
        assertEquals("Peak RAM 1.6 GB · Context 512 / 4K (13%)", summaryZeroDelta)
        assertFalse("Must never show +0.0 GB", summaryZeroDelta.contains("+0"))
    }

    @Test
    fun compactTokensAndPercentClamping_handleBoundaryValues() {
        assertEquals("0", MessageDiagnosticsSnapshot.formatCompactTokens(0))
        assertEquals("512", MessageDiagnosticsSnapshot.formatCompactTokens(512))
        assertEquals("1K", MessageDiagnosticsSnapshot.formatCompactTokens(1000))
        assertEquals("1K", MessageDiagnosticsSnapshot.formatCompactTokens(1024))
        assertEquals("6.4K", MessageDiagnosticsSnapshot.formatCompactTokens(6400))
        assertEquals("16K", MessageDiagnosticsSnapshot.formatCompactTokens(16384))
        assertEquals("32K", MessageDiagnosticsSnapshot.formatCompactTokens(32768))
        assertEquals("128K", MessageDiagnosticsSnapshot.formatCompactTokens(131072))
        assertEquals("1M", MessageDiagnosticsSnapshot.formatCompactTokens(1048576))

        assertEquals(0, MessageDiagnosticsSnapshot.computeContextUsagePercent(100, 0))
        assertEquals(0, MessageDiagnosticsSnapshot.computeContextUsagePercent(-5, 4096))
        assertEquals(20, MessageDiagnosticsSnapshot.computeContextUsagePercent(6400, 32768))
        assertEquals(100, MessageDiagnosticsSnapshot.computeContextUsagePercent(40000, 32768))
    }

    @Test
    fun fromTurn_fallsBackWhenServerDiagnosticsOmitKvFieldsAndPreservesDetails() {
        val rawJson = """
            {
              "prompt_tokens_total": 1200,
              "cached_tokens": 800,
              "eval_tokens": 400,
              "predicted_tokens": 150,
              "prefill_ms": 320.5,
              "ttft_ms": 345.0,
              "decode_ms": 2100.0,
              "kv_used_tokens": 0,
              "kv_capacity_tokens": 0,
              "kv_offload_mode": "streaming",
              "kv_type_k": "q8_0",
              "kv_type_v": "q8_0",
              "pressure_tier": 2
            }
        """.trimIndent()
        val parsed = RequestDiagnosticsFormatter.parseNativeDiagnosticsJson(rawJson)!!
        assertEquals("q8_0", parsed.kvTypeK)
        assertEquals("q8_0", parsed.kvTypeV)
        assertEquals(2, parsed.pressureTier)

        val assembled = RequestDiagnosticsFormatter.assemble(
            requestSeq = 7L,
            path = ExecutionPath.SERVER_FIRST,
            outcome = RequestOutcome.OK,
            modelId = "qwen4-35b-a3b",
            backend = "HTP-v85",
            serverDiag = parsed,
            contextLimit = 0,
            lifecycle = LifecycleDelta(pressureEvicted = true),
        )
        // Simulate omitted kv fields in assembled diagnostics
        val diagWithoutKv = assembled.copy(kvUsedTokens = 0, kvCapacityTokens = 0)

        val snapshot = MessageDiagnosticsSnapshot.fromTurn(
            requestDiag = diagWithoutKv,
            metrics = InferenceMetrics(
                imageProcessingMs = null,
                prefillTokensPerSecond = 1248.0,
                decodeTokensPerSecond = 71.4,
                totalMs = 2445L,
                prefillTokens = 1200,
                decodeTokens = 150,
            ),
            truncation = ContextTruncationInfo(TruncationReason.NONE),
            preLoadMemAvailableMb = 12000,
            postTurnMemAvailableMb = 4800,
            peakVmHwmMb = 1800,
            requestedContextSize = 65536,
            effectiveContextSize = 32768,
            kvPagedActive = true,
            pressureTierFallback = 1,
            modelIdFallback = "fallback-model",
            backendFallback = "fallback-backend",
        )

        assertEquals(7200, snapshot.ramDeltaMb)
        assertEquals(4800, snapshot.sysMemAvailableMb)
        assertEquals(1800, snapshot.peakVmHwmMb)
        assertEquals(1350, snapshot.kvUsedTokens) // fallback: 1200 + 150
        assertEquals(32768, snapshot.kvCapacityTokens) // fallback: effectiveContextSize
        assertEquals(65536, snapshot.requestedContextSize)
        assertEquals(32768, snapshot.effectiveContextSize)
        assertEquals("streaming", snapshot.kvOffloadMode)
        assertTrue(snapshot.kvPagedActive)
        assertEquals("q8_0", snapshot.kvTypeK)
        assertEquals("q8_0", snapshot.kvTypeV)
        assertEquals(800, snapshot.cachedTokens)
        assertEquals(1200, snapshot.prefillTokens)
        assertEquals(150, snapshot.decodeTokens)
        assertTrue(snapshot.pressureEvicted)
        assertEquals(2, snapshot.pressureTier)
        assertEquals(
            "Peak RAM 7.0 GB · Context 1.4K / 32K (4%) · n_ctx 32,768 (req 65,536)",
            MessageDiagnosticsSnapshot.formatCollapsedSummary(snapshot),
        )
    }
}
