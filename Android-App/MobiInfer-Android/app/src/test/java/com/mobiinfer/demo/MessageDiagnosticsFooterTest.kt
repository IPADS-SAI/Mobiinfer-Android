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
    fun formatAiMetricsLayout_replacesVerboseLine2WithAlwaysOnDiagnosticsFooter() {
        val metrics = InferenceMetrics(
            imageProcessingMs = null,
            prefillTokensPerSecond = 652.7,
            decodeTokensPerSecond = 43.4,
            totalMs = 16900L,
            prefillTokens = 2100,
            decodeTokens = 600,
            contextUsedTokens = 2700,
            contextLimitTokens = 4096,
            contextFoldSavedTokens = 2748,
        )
        val snapshot = MessageDiagnosticsSnapshot(
            ramDeltaMb = 7987, // 7.8 GB
            sysMemAvailableMb = 5530,
            peakVmHwmMb = 1638,
            kvUsedTokens = 2700,
            kvCapacityTokens = 4096,
            requestedContextSize = 4096,
            effectiveContextSize = 4096,
            prefillTokens = 2100,
            decodeTokens = 600,
        )

        val rendered = ChatAdapter.formatAiMetricsLayout(
            isGenerating = false,
            metrics = metrics,
            diagnostics = snapshot,
        )

        // Line 1 stays strictly speed + total time, with zero duplicate Context or verbose token wrap.
        assertEquals("Prefill 652.7 tok/s · Decode 43.4 tok/s · Total 16.9s", rendered.metricsText)
        assertFalse("Must not wrap onto a redundant Line 2", rendered.metricsText!!.contains("\n"))
        assertFalse("Must not duplicate Context in tv_ai_metrics", rendered.metricsText!!.contains("Context"))
        assertFalse("Must not duplicate verbose Prefill tokens in Line 1", rendered.metricsText!!.contains("tokens"))
        assertTrue("Always-on expandable diagnostics Line 2 must be shown", rendered.showDiagnosticsFooter)
        assertEquals(
            "✦ Context auto-compacted (~2748 tokens saved)",
            rendered.compactionBadgeText,
        )

        // Collapsed Line 2 summary in EN and ZH.
        assertEquals(
            "RAM +7.8 GB · Context 2.7K / 4K (66%) ▾",
            MessageDiagnosticsSnapshot.formatCollapsedSummary(snapshot, expanded = false),
        )
        val zhLabels = MessageDiagnosticsSnapshot.SummaryLabels(
            formatRamDelta = { size -> "内存 +$size" },
            formatContext = { used, cap, pct -> "上下文 $used / $cap ($pct%)" },
        )
        assertEquals(
            "内存 +7.8 GB · 上下文 2.7K / 4K (66%) ▾",
            MessageDiagnosticsSnapshot.formatCollapsedSummary(snapshot, labels = zhLabels, expanded = false),
        )
    }

    @Test
    fun formatAiMetricsLayout_legacyPersistedMessageFallbackAvoidsBlankChipAndDuplicateLines() {
        val legacyWithContext = InferenceMetrics(
            imageProcessingMs = null,
            prefillTokensPerSecond = 652.7,
            decodeTokensPerSecond = 43.4,
            totalMs = 16900L,
            prefillTokens = 2100,
            decodeTokens = 600,
            contextUsedTokens = 2700,
            contextLimitTokens = 4096,
            contextFoldSavedTokens = 1234,
        )
        val renderedWithContext = ChatAdapter.formatAiMetricsLayout(
            isGenerating = false,
            metrics = legacyWithContext,
            diagnostics = null,
        )
        assertEquals(
            "Prefill 652.7 tok/s · Decode 43.4 tok/s · Total 16.9s\nContext 2.7K / 4K (66%)",
            renderedWithContext.metricsText,
        )
        assertFalse("Must not show blank diagnostics chip when diagnostics == null", renderedWithContext.showDiagnosticsFooter)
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
        assertFalse(renderedTokensOnly.showDiagnosticsFooter)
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
        assertFalse(rendered.showDiagnosticsFooter)
        assertNull(rendered.compactionBadgeText)
    }

    @Test
    fun settingsToggleIsCompletelyRemovedAndCompactionBadgeFollowsLine2() {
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
        val metricsIdx = aiMessageLayout.indexOf("android:id=\"@+id/tv_ai_metrics\"")
        val diagIdx = aiMessageLayout.indexOf("android:id=\"@+id/layout_diagnostics_footer\"")
        val badgeIdx = aiMessageLayout.indexOf("android:id=\"@+id/tv_ai_compaction_badge\"")
        val actionsIdx = aiMessageLayout.indexOf("android:id=\"@+id/layout_ai_actions\"")
        assertTrue("tv_ai_metrics must precede layout_diagnostics_footer", metricsIdx in 0 until diagIdx)
        assertTrue("tv_ai_compaction_badge must follow layout_diagnostics_footer", diagIdx in 0 until badgeIdx)
        assertTrue("tv_ai_compaction_badge must precede layout_ai_actions", badgeIdx in 0 until actionsIdx)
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
    fun formatCollapsedSummary_showsNpuRamDeltaCompactTokensAndClampedNCtx() {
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
            "RAM +7.8 GB · Context 6.4K / 32K (20%) ▾",
            MessageDiagnosticsSnapshot.formatCollapsedSummary(full, expanded = false),
        )
        assertEquals(
            "RAM +7.8 GB · Context 6.4K / 32K (20%) ▴",
            MessageDiagnosticsSnapshot.formatCollapsedSummary(full, expanded = true),
        )

        val clamped = full.copy(requestedContextSize = 65536, effectiveContextSize = 32768)
        assertEquals(
            "RAM +7.8 GB · Context 6.4K / 32K (20%) · n_ctx 32,768 (req 65,536) ▾",
            MessageDiagnosticsSnapshot.formatCollapsedSummary(clamped),
        )
    }

    @Test
    fun formatCollapsedSummary_fallsBackToRssWhenRamDeltaMissingOrZero() {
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
        assertEquals("RSS 1.6 GB · Context 512 / 4K (13%) ▾", summaryNoBaseline)
        assertFalse("Must never show +0.0 GB", summaryNoBaseline.contains("+0"))

        val zeroDelta = noBaseline.copy(ramDeltaMb = 0)
        val summaryZeroDelta = MessageDiagnosticsSnapshot.formatCollapsedSummary(zeroDelta)
        assertEquals("RSS 1.6 GB · Context 512 / 4K (13%) ▾", summaryZeroDelta)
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

        val expanded = MessageDiagnosticsSnapshot.formatExpandedDetails(snapshot)
        assertTrue(expanded.contains("RAM ΔAvail (NPU+RSS): +7.0 GB (7200 MB)"))
        assertTrue(expanded.contains("Peak VmHWM RSS: 1.8 GB (1800 MB)"))
        assertTrue(expanded.contains("Sys MemAvailable: 4.7 GB (4800 MB)"))
        assertTrue(expanded.contains("KV Used / Cap: 1,350 / 32,768 (4%)"))
        assertTrue(expanded.contains("n_ctx: 32,768 (requested 65,536)"))
        assertTrue(expanded.contains("KV Mode: streaming · paged=yes · type=q8_0"))
        assertTrue(expanded.contains("Tokens: prefill=1,200 · decode=150 · cached=800 · ttft=345ms"))
        assertTrue(expanded.contains("Truncation / Overflow: none / none"))
        assertTrue(expanded.contains("Pressure: evicted=yes · tier=2"))
        assertTrue(expanded.contains("Runtime: server_first · HTP-v85 · qwen4-35b-a3b"))

        val clipboard = MessageDiagnosticsSnapshot.formatClipboardDiagnostics(snapshot)
        assertTrue(clipboard.startsWith("[message-diagnostics]\n"))
        assertTrue(clipboard.contains("[request] seq=7 "))
        assertTrue(clipboard.contains("path=server_first"))
    }

    @Test
    fun pruneExpandedDiagnosticsIds_dropsStaleIdsOnNewChatAndConversationSwitch() {
        val diagA = MessageDiagnosticsSnapshot(ramDeltaMb = 4096, kvUsedTokens = 512, kvCapacityTokens = 4096)
        val diagB = MessageDiagnosticsSnapshot(ramDeltaMb = 5120, kvUsedTokens = 1024, kvCapacityTokens = 8192)
        val msgA = ChatMessage.AiMessage(id = 2L, text = "hello", diagnostics = diagA)
        val msgFollowUp = ChatMessage.AiMessage(id = 4L, text = "world", isGenerating = true, diagnostics = null)

        // Same chat follow-up keeps existing expanded turn ID intact.
        val expanded = hashSetOf(2L)
        ChatAdapter.pruneExpandedDiagnosticsIds(expanded, listOf(msgA), listOf(msgA, msgFollowUp))
        assertEquals(setOf(2L), expanded)

        // New Chat clears to WelcomeCard -> prunes stale ID so next chat's id=2L starts collapsed.
        ChatAdapter.pruneExpandedDiagnosticsIds(
            expanded,
            listOf(msgA, msgFollowUp),
            listOf(ChatMessage.WelcomeCard()),
        )
        assertTrue(expanded.isEmpty())

        // Direct switch to restored conversation where id=2L has diagnostics=null -> prunes stale ID.
        expanded.add(2L)
        val restored = ChatMessage.AiMessage(id = 2L, text = "restored", diagnostics = null)
        ChatAdapter.pruneExpandedDiagnosticsIds(expanded, listOf(msgA), listOf(restored))
        assertTrue(expanded.isEmpty())

        // Direct switch replacing id=2L with a different diagnostics snapshot -> prunes stale ID.
        expanded.add(2L)
        val swapped = ChatMessage.AiMessage(id = 2L, text = "other chat", diagnostics = diagB)
        ChatAdapter.pruneExpandedDiagnosticsIds(expanded, listOf(msgA), listOf(swapped))
        assertTrue(expanded.isEmpty())
    }
}
