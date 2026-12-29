package com.mobiinfer.demo

import android.content.SharedPreferences
import com.mobiinfer.demo.tools.AgentToolsProtocol
import com.mobiinfer.demo.tools.ToolExecutionResult
import com.mobiinfer.demo.tools.UntrustedContentEnvelope
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import javax.xml.parsers.DocumentBuilderFactory

class ManualContextCompactionTest {

    private fun buildVerboseTurns(count: Int, startIndex: Int = 1): List<ChatHistoryTurn> {
        val turns = ArrayList<ChatHistoryTurn>(count * 2)
        for (i in startIndex until (startIndex + count)) {
            turns.add(
                ChatHistoryTurn(
                    role = "user",
                    text = "Turn $i: inspect src/module_$i.kt latency ${180 + i * 25}ms and memory budget ${3600 + i * 100}MB. " +
                        "Provide detailed engineering analysis covering KV paging, prefill scheduling, and cache reuse. ".repeat(4),
                )
            )
            turns.add(
                ChatHistoryTurn(
                    role = "assistant",
                    text = "Turn $i answer: reviewed src/module_$i.kt and verified ${180 + i * 25}ms latency target. " +
                        "Conclusion: deterministic folding lowers prefill cost by ${22 + i}% while retaining exact file paths and metrics. ".repeat(5),
                )
            )
        }
        return turns
    }

    private fun buildOversizedWebSearchFollowUp(
        topic: String,
        nonce: String,
        itemCount: Int,
        source: String = "web_search:exa",
    ): String {
        val body = buildString {
            for (i in 1..itemCount) {
                if (i > 1) append("\n\n")
                append("$i. 📰 $topic 深度报道与端侧推理进展第${i}条 — Technical Update $i\n")
                append("URL: https://news.example.org/$topic/report-$i\n")
                append(
                    "Snippet: 第${i}条详细摘要报道了移动端大模型推理优化、上下文自动压缩、分页 KV 缓存与量化部署方案。" +
                        "Measured throughput reached ${110 + i * 9} tok/s with memory footprint ${480 + i * 24} MiB " +
                        "across Snapdragon devices under strict 4K and 8K context window budgets during multi-turn tool sessions."
                )
            }
        }
        val wrapped = UntrustedContentEnvelope.wrap(
            source = source,
            rawContent = body,
            maxChars = 24_000,
            nonce = nonce,
        )
        return AgentToolsProtocol.formatToolResultsPrompt(
            results = listOf(
                ToolExecutionResult(
                    callId = "call_$topic",
                    toolName = "web_search",
                    content = wrapped,
                    isError = false,
                    taintsTurn = true,
                ),
            ),
            forceFinalSynthesis = false,
        )
    }

    private fun buildOversizedDualToolFollowUp(
        searchNonce: String,
        fetchNonce: String,
    ): String {
        val searchBody = buildString {
            for (i in 1..24) {
                if (i > 1) append("\n\n")
                append("$i. 8K Context Compaction Benchmark Entry $i\n")
                append("URL: https://research.example.org/compaction/item-$i\n")
                append(
                    "Snippet: Comprehensive evaluation of landmark compaction and tool response trimming at 8K n_ctx. " +
                        "第${i}组评测数据显示上下文命中率提升至 ${75 + (i % 20)}%，首字延迟下降 ${18 + i}ms，且无上下文溢出报错。"
                )
            }
        }
        val fetchBody = buildString {
            appendLine("Mobile Speculative & Context Compaction Design Notes")
            appendLine("Source: https://research.example.org/compaction/full-paper")
            appendLine()
            for (p in 1..70) {
                appendLine(
                    "Section $p: Detailed walkthrough of hybrid GDN + M-RoPE KV prefix reuse, " +
                        "chunked tool payload trimming, untrusted envelope preservation, and bounded follow-up synthesis " +
                        "for on-device 8K context windows across multilingual Chinese and English workloads."
                )
            }
        }
        val searchWrapped = UntrustedContentEnvelope.wrap(
            source = "web_search:exa",
            rawContent = searchBody,
            maxChars = 16_000,
            nonce = searchNonce,
        )
        val fetchWrapped = UntrustedContentEnvelope.wrap(
            source = "web_fetch:research.example.org",
            rawContent = fetchBody,
            maxChars = 16_000,
            nonce = fetchNonce,
        )
        return AgentToolsProtocol.formatToolResultsPrompt(
            results = listOf(
                ToolExecutionResult(
                    callId = "call_search_8k",
                    toolName = "web_search",
                    content = searchWrapped,
                    isError = false,
                    taintsTurn = true,
                ),
                ToolExecutionResult(
                    callId = "call_fetch_8k",
                    toolName = "fetch_url",
                    content = fetchWrapped,
                    isError = false,
                    taintsTurn = true,
                ),
            ),
            forceFinalSynthesis = false,
        )
    }

    private fun assertStrictAlternationAfterSystem(messages: List<LocalServerChatClient.ChatMessage>) {
        val afterSystem = if (messages.firstOrNull() is LocalServerChatClient.ChatMessage.System) {
            messages.drop(1)
        } else {
            messages
        }
        assertTrue("Expected at least one non-system message", afterSystem.isNotEmpty())
        for (idx in afterSystem.indices) {
            val expectedRole = if (idx % 2 == 0) "user" else "assistant"
            assertEquals("Role alternation mismatch at index $idx", expectedRole, afterSystem[idx].role)
        }
    }

    private fun assertNoUnpairedSurrogates(text: String) {
        for (i in text.indices) {
            if (Character.isHighSurrogate(text[i])) {
                assertTrue(
                    "Unpaired high surrogate at index $i",
                    i + 1 < text.length && Character.isLowSurrogate(text[i + 1]),
                )
            }
        }
    }

    @Test
    fun manualCompactGuardsRejectBusyNoModelTooShortAndAlreadyCompact() {
        val longTurns = buildVerboseTurns(4)

        // Busy generation takes precedence over all other guards.
        assertEquals(
            ContextCompactionCoordinator.ManualCompactPlan.Blocked(
                ContextCompactionCoordinator.ManualCompactBlockReason.BUSY,
            ),
            ContextCompactionCoordinator.planManualCompaction(
                isBusy = true,
                isChatModelReady = false,
                rawTurns = emptyList(),
                systemPrompt = "Sys",
                contextSize = 4096,
            ),
        )

        // No model loaded (or image mode) blocks compaction cleanly.
        assertEquals(
            ContextCompactionCoordinator.ManualCompactPlan.Blocked(
                ContextCompactionCoordinator.ManualCompactBlockReason.NO_MODEL_LOADED,
            ),
            ContextCompactionCoordinator.planManualCompaction(
                isBusy = false,
                isChatModelReady = false,
                rawTurns = longTurns,
                systemPrompt = "Sys",
                contextSize = 4096,
            ),
        )

        // Empty history and 1-turn history are rejected as TOO_SHORT.
        assertEquals(
            ContextCompactionCoordinator.ManualCompactPlan.Blocked(
                ContextCompactionCoordinator.ManualCompactBlockReason.TOO_SHORT,
            ),
            ContextCompactionCoordinator.planManualCompaction(
                isBusy = false,
                isChatModelReady = true,
                rawTurns = emptyList(),
                systemPrompt = "Sys",
                contextSize = 4096,
            ),
        )
        assertEquals(
            ContextCompactionCoordinator.ManualCompactPlan.Blocked(
                ContextCompactionCoordinator.ManualCompactBlockReason.TOO_SHORT,
            ),
            ContextCompactionCoordinator.planManualCompaction(
                isBusy = false,
                isChatModelReady = true,
                rawTurns = buildVerboseTurns(1),
                systemPrompt = "Sys",
                contextSize = 4096,
            ),
        )

        // Excluded-from-history messages (cancelled/failed turns) do not count toward turn minimum.
        val uiWithExcluded = listOf(
            ChatMessage.WelcomeCard(isTextOnly = true),
            ChatMessage.UserMessage(id = 1, text = "Hello"),
            ChatMessage.AiMessage(id = 2, text = "Hi!"),
            ChatMessage.UserMessage(id = 3, text = "Cancelled turn", excludeFromHistory = true),
            ChatMessage.AiMessage(id = 4, text = ""),
        )
        assertEquals(
            ContextCompactionCoordinator.ManualCompactPlan.Blocked(
                ContextCompactionCoordinator.ManualCompactBlockReason.TOO_SHORT,
            ),
            ContextCompactionCoordinator.planManualCompaction(
                isBusy = false,
                isChatModelReady = true,
                rawTurns = ConversationStore.toHistoryTurns(uiWithExcluded),
                systemPrompt = "Sys",
                contextSize = 4096,
            ),
        )

        // 2 tiny turns where summary+ack would not save tokens -> monotonicity returns ALREADY_COMPACT.
        val tinyTurns = listOf(
            ChatHistoryTurn("user", "Hi"),
            ChatHistoryTurn("assistant", "Hello!"),
            ChatHistoryTurn("user", "2+2?"),
            ChatHistoryTurn("assistant", "4."),
        )
        assertEquals(
            ContextCompactionCoordinator.ManualCompactPlan.Blocked(
                ContextCompactionCoordinator.ManualCompactBlockReason.ALREADY_COMPACT,
            ),
            ContextCompactionCoordinator.planManualCompaction(
                isBusy = false,
                isChatModelReady = true,
                rawTurns = tinyTurns,
                systemPrompt = "Sys",
                contextSize = 4096,
            ),
        )

        // Every block reason maps to a distinct string resource.
        val toastResources = ContextCompactionCoordinator.ManualCompactBlockReason.entries
            .map { ContextCompactionCoordinator.blockReasonToastRes(it) }
        assertEquals(toastResources.size, toastResources.toSet().size)
        assertTrue(toastResources.all { it != 0 })
    }

    @Test
    fun manualCompactFormatsSavedTokensConcisely() {
        assertEquals("1", ContextCompactionCoordinator.formatSavedTokens(0))
        assertEquals("1", ContextCompactionCoordinator.formatSavedTokens(-50))
        assertEquals("420", ContextCompactionCoordinator.formatSavedTokens(420))
        assertEquals("999", ContextCompactionCoordinator.formatSavedTokens(999))
        assertEquals("1.0K", ContextCompactionCoordinator.formatSavedTokens(1000))
        assertEquals("1.4K", ContextCompactionCoordinator.formatSavedTokens(1420))
        assertEquals("2.6K", ContextCompactionCoordinator.formatSavedTokens(2560))
        assertEquals("12.3K", ContextCompactionCoordinator.formatSavedTokens(12_340))
    }

    @Test
    fun manualCompactSucceedsRepeatedCompactIsIdempotentAndIncrementalCompactsAccurately() {
        val tracker = ContextCompactionCoordinator.SessionCompactionTracker()
        val initialTurns = buildVerboseTurns(5, startIndex = 1)

        // 1st manual compact folds all 5 turns and saves substantial tokens.
        val firstPlan = ContextCompactionCoordinator.planManualCompaction(
            isBusy = false,
            isChatModelReady = true,
            rawTurns = initialTurns,
            systemPrompt = "You are a concise engineering assistant.",
            contextSize = 4096,
        )
        assertTrue("Expected Ready plan on first compact, got $firstPlan", firstPlan is ContextCompactionCoordinator.ManualCompactPlan.Ready)
        val firstReady = firstPlan as ContextCompactionCoordinator.ManualCompactPlan.Ready
        assertTrue(firstReady.stats.didFold)
        assertEquals(5, firstReady.stats.foldedTurns)
        assertTrue("Expected positive token savings, got ${firstReady.stats.savedEstTokens}", firstReady.stats.savedEstTokens > 400)
        assertEquals(initialTurns.size, firstReady.coveredRawTurnCount)
        assertEquals(2, firstReady.compactedTurns.size)
        assertEquals("user", firstReady.compactedTurns[0].role)
        assertTrue(firstReady.compactedTurns[0].text.startsWith(ContextFolder.SUMMARY_HEADER))
        assertEquals("assistant", firstReady.compactedTurns[1].role)
        assertEquals(ContextFolder.SUMMARY_ACK, firstReady.compactedTurns[1].text)

        tracker.record(
            conversationId = "conv-1",
            loadToken = 7L,
            compactedTurns = firstReady.compactedTurns,
            coveredRawTurnCount = firstReady.coveredRawTurnCount,
        )

        // 2nd immediate compact on the same conversation state MUST be an idempotent no-op.
        val snap1 = tracker.snapshotFor("conv-1", 7L)
        assertNotNull(snap1)
        val repeatPlan = ContextCompactionCoordinator.planManualCompaction(
            isBusy = false,
            isChatModelReady = true,
            rawTurns = initialTurns,
            systemPrompt = "You are a concise engineering assistant.",
            contextSize = 4096,
            existingCompactedTurns = snap1?.compactedTurns,
            existingCoveredRawTurnCount = snap1?.coveredRawTurnCount ?: 0,
        )
        assertEquals(
            ContextCompactionCoordinator.ManualCompactPlan.Blocked(
                ContextCompactionCoordinator.ManualCompactBlockReason.ALREADY_COMPACT,
            ),
            repeatPlan,
        )

        // Switching conversation ID or loadToken invalidates the tracked snapshot cleanly.
        assertNull(tracker.snapshotFor("conv-2", 7L))
        assertNull(tracker.snapshotFor("conv-1", 8L))

        // After 2 more verbose turns are added, 3rd compact folds [Summary1, Ack] + new turns incrementally.
        val extendedTurns = initialTurns + buildVerboseTurns(2, startIndex = 6)
        val thirdPlan = ContextCompactionCoordinator.planManualCompaction(
            isBusy = false,
            isChatModelReady = true,
            rawTurns = extendedTurns,
            systemPrompt = "You are a concise engineering assistant.",
            contextSize = 4096,
            existingCompactedTurns = snap1?.compactedTurns,
            existingCoveredRawTurnCount = snap1?.coveredRawTurnCount ?: 0,
        )
        assertTrue("Expected Ready plan after adding new turns, got $thirdPlan", thirdPlan is ContextCompactionCoordinator.ManualCompactPlan.Ready)
        val thirdReady = thirdPlan as ContextCompactionCoordinator.ManualCompactPlan.Ready
        assertTrue(thirdReady.stats.savedEstTokens > 0)
        assertTrue(
            "Incremental savings (${thirdReady.stats.savedEstTokens}) should be smaller than re-folding all 5 original turns (${firstReady.stats.savedEstTokens})",
            thirdReady.stats.savedEstTokens < firstReady.stats.savedEstTokens,
        )
        assertEquals(extendedTurns.size, thirdReady.coveredRawTurnCount)

        tracker.record(
            conversationId = "conv-1",
            loadToken = 7L,
            compactedTurns = thirdReady.compactedTurns,
            coveredRawTurnCount = thirdReady.coveredRawTurnCount,
        )
        val snap2 = tracker.snapshotFor("conv-1", 7L)
        val fourthPlan = ContextCompactionCoordinator.planManualCompaction(
            isBusy = false,
            isChatModelReady = true,
            rawTurns = extendedTurns,
            systemPrompt = "You are a concise engineering assistant.",
            contextSize = 4096,
            existingCompactedTurns = snap2?.compactedTurns,
            existingCoveredRawTurnCount = snap2?.coveredRawTurnCount ?: 0,
        )
        assertEquals(
            ContextCompactionCoordinator.ManualCompactPlan.Blocked(
                ContextCompactionCoordinator.ManualCompactBlockReason.ALREADY_COMPACT,
            ),
            fourthPlan,
        )

        tracker.reset()
        assertNull(tracker.snapshotFor("conv-1", 7L))
    }

    @Test
    fun manualCompactPreservesMultimodalTurnsHonorsDisabledAutoPolicyAndBridgesFollowUp() {
        val imageUri = "content://com.mobiinfer.demo.fileprovider/chat_images/sample.jpg"
        val turns = buildList {
            addAll(buildVerboseTurns(2, startIndex = 1))
            add(ChatHistoryTurn("user", "Inspect this hardware architecture photo", listOf(imageUri)))
            add(ChatHistoryTurn("assistant", "The photo shows the Snapdragon NPU memory hierarchy."))
            addAll(buildVerboseTurns(2, startIndex = 3))
        }

        // Manual compact still works even if automatic folding policy is DISABLED.
        val plan = ContextCompactionCoordinator.planManualCompaction(
            isBusy = false,
            isChatModelReady = true,
            rawTurns = turns,
            systemPrompt = "Vision engineering assistant.",
            contextSize = 4096,
            policy = ContextCompressionPolicy.DISABLED,
        )
        assertTrue(plan is ContextCompactionCoordinator.ManualCompactPlan.Ready)
        val ready = plan as ContextCompactionCoordinator.ManualCompactPlan.Ready
        assertEquals(1, ready.stats.preservedMultimodalTurns)
        assertTrue(
            "Multimodal image turn URI must be preserved verbatim",
            ready.compactedTurns.any { it.role == "user" && it.imageUris == listOf(imageUri) },
        )

        // Feed compacted turns through ServerFirstChatBridge.restoreTurns (exact path used by resetAndRestoreConversation)
        // and verify a subsequent follow-up turn builds cleanly with strict role alternation.
        val bridge = ServerFirstChatBridge()
        val restorePayload = buildList {
            add(ChatHistoryTurn("system", "Vision engineering assistant.") to emptyList<ByteArray>())
            for (t in ready.compactedTurns) {
                val imgs = if (t.imageUris.isNotEmpty()) listOf(byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte())) else emptyList()
                add(t to imgs)
            }
        }
        bridge.restoreTurns(restorePayload)
        val (followUpReq, followUpUser) = bridge.buildTurnRequest(
            modelId = "qwen4-q2k",
            userText = "Based on the earlier modules and the diagram, what should we optimize next?",
            maxTokens = 512,
            enableThinking = false,
            temperature = 0.0f,
            contextSize = 4096,
            foldingPolicy = ContextCompressionPolicy.DEFAULT,
        )
        assertEquals(LocalServerChatClient.ChatMessage.System("Vision engineering assistant."), followUpReq.messages.first())
        assertTrue((followUpReq.messages[1] as LocalServerChatClient.ChatMessage.User).text.startsWith(ContextFolder.SUMMARY_HEADER))
        assertEquals(ContextFolder.SUMMARY_ACK, (followUpReq.messages[2] as LocalServerChatClient.ChatMessage.Assistant).content)
        assertEquals(followUpUser, followUpReq.messages.last())
        assertStrictAlternationAfterSystem(followUpReq.messages)
        assertTrue(
            "Follow-up after manual compaction must stay well under 4K n_ctx",
            ContextFolder.estimateMessagesTokens(followUpReq.messages) < 2048,
        )
    }

    @Test
    fun multiTurn4kWebSearchOversizedToolResponseLandmarkCompactionAndFollowUpContinuation() {
        val systemPrompt = "你是端侧智能助手，可调用 web_search 查询实时信息。"
        val toolSchemasJson = AgentToolsProtocol.composeToolSchemasJson(
            imageToolEnabled = false,
            webFetchEnabled = true,
            webSearchEnabled = true,
        )
        val bridge = ServerFirstChatBridge()
        bridge.setSystemPrompt(systemPrompt)
        bridge.setToolSchemas(toolSchemasJson)

        // Turns 1..3: multi-turn technical discussion.
        for (i in 1..3) {
            val (req, u) = bridge.buildTurnRequest(
                modelId = "qwen4-q2k",
                userText = "第${i}轮：分析 module_$i.kt 在 4K 上下文窗口下的预填充耗时 ${150 + i * 30}ms 与内存占用策略。".repeat(3),
                maxTokens = 512,
                enableThinking = false,
                temperature = 0.0f,
                contextSize = 4096,
                foldingPolicy = ContextCompressionPolicy.DEFAULT,
            )
            assertTrue(bridge.lastFoldStats.foldedEstTokens <= (4096 * 0.80).toInt())
            assertStrictAlternationAfterSystem(req.messages)
            bridge.commitTurn(
                u,
                "第${i}轮回复：已检查 module_$i.kt，建议结合分页 KV 与确定性上下文折疊控制 4K 预算。".repeat(4),
            )
        }

        // Turn 4: user asks for web search -> model emits <tool_call> -> oversized Chinese+English <tool_response> (>9K chars).
        val (_, searchUser) = bridge.buildTurnRequest(
            modelId = "qwen4-q2k",
            userText = "请联网搜索今日端侧大模型推理新闻并总结要点",
            maxTokens = 512,
            enableThinking = false,
            temperature = 0.0f,
            contextSize = 4096,
            foldingPolicy = ContextCompressionPolicy.DEFAULT,
        )
        bridge.commitTurn(
            searchUser,
            "<tool_call>{\"name\":\"web_search\",\"arguments\":{\"query\":\"端侧大模型推理新闻\"}}</tool_call>",
        )

        val nonce1 = "11223344556677889900aabbccddeeff"
        val oversizedToolPrompt1 = buildOversizedWebSearchFollowUp(
            topic = "mobile-llm-news",
            nonce = nonce1,
            itemCount = 34,
        )
        assertTrue("Expected > 8500 chars oversized tool response", oversizedToolPrompt1.length > 8_500)

        val (toolReq1, toolMsg1) = bridge.buildTurnRequest(
            modelId = "qwen4-q2k",
            userText = oversizedToolPrompt1,
            maxTokens = 512,
            enableThinking = false,
            temperature = 0.0f,
            contextSize = 4096,
            foldingPolicy = ContextCompressionPolicy.DEFAULT,
        )
        assertTrue("Expected compaction/trimming on 4K oversized tool response", bridge.lastFoldStats.didFold)
        assertTrue(
            "4K tool follow-up prompt (${bridge.lastFoldStats.foldedEstTokens}) must stay <= 80% of 4096",
            bridge.lastFoldStats.foldedEstTokens <= (4096 * 0.80).toInt(),
        )
        assertStrictAlternationAfterSystem(toolReq1.messages)
        val trimmedToolText1 = (toolReq1.messages.last() as LocalServerChatClient.ChatMessage.User).text
        assertTrue(trimmedToolText1.contains("<tool_response name=\"web_search\" status=\"ok\">"))
        assertTrue(trimmedToolText1.contains("<untrusted_data source=\"web_search:exa\" nonce=\"$nonce1\">"))
        assertTrue(trimmedToolText1.contains("</untrusted_data>"))
        assertTrue(trimmedToolText1.contains("</tool_response>"))
        assertNoUnpairedSurrogates(trimmedToolText1)

        // Commit non-empty follow-up assistant continuation and verify clean finalization state.
        val followUpAnswer1 = "根据搜索结果，今日端侧大模型推理取得 3 项关键进展：1) 吞吐提升；2) 4K/8K 上下文压缩稳定；3) 低内存部署优化。"
        bridge.commitTurn(toolMsg1, followUpAnswer1)
        val finalization1 = ChatPromptExecutionCoordinator.resolveFollowUpFinalization(
            existingStatus = null,
            finalTruncationStatus = null,
            followUpErrorStatus = null,
            followUpError = null,
            finalVisibleText = followUpAnswer1,
        )
        assertNull(finalization1.status)
        assertFalse(finalization1.excludeUserFromHistory)

        // Turns 5..7: continue conversation until Landmark compaction freezes a checkpoint.
        var landmarkObserved = bridge.activeCompactionCheckpoint() != null
        for (i in 5..8) {
            val (req, u) = bridge.buildTurnRequest(
                modelId = "qwen4-q2k",
                userText = "第${i}轮追问：结合前面的新闻与 module_$i.kt 数据，进一步对比量化精度与内存带宽 ${220 + i * 15}ms。".repeat(5),
                maxTokens = 512,
                enableThinking = false,
                temperature = 0.0f,
                contextSize = 4096,
                foldingPolicy = ContextCompressionPolicy.DEFAULT,
            )
            assertTrue(
                "Turn $i at 4K (${bridge.lastFoldStats.foldedEstTokens}) must never overflow 80% safe cap",
                bridge.lastFoldStats.foldedEstTokens <= (4096 * 0.80).toInt(),
            )
            assertStrictAlternationAfterSystem(req.messages)
            if (bridge.lastFoldStats.landmarkCreated) landmarkObserved = true
            bridge.commitTurn(
                u,
                "第${i}轮详细解答：基于上下文记录，推荐在 4K 模式下启用自动上下文折疊并保持低内存预算。".repeat(5),
            )
        }
        assertTrue("Expected Landmark compaction checkpoint to be created during 4K multi-turn session", landmarkObserved)
        assertNotNull(bridge.activeCompactionCheckpoint())

        // Turn 9: short follow-up after Landmark compaction reuses frozen checkpoint cleanly.
        val (reuseReq, reuseUser) = bridge.buildTurnRequest(
            modelId = "qwen4-q2k",
            userText = "请用一句话总结上面的核心结论。",
            maxTokens = 256,
            enableThinking = false,
            temperature = 0.0f,
            contextSize = 4096,
            foldingPolicy = ContextCompressionPolicy.DEFAULT,
        )
        assertTrue(bridge.lastFoldStats.reusedCheckpoint || bridge.lastFoldStats.landmarkCreated)
        assertTrue(bridge.lastFoldStats.foldedEstTokens <= (4096 * 0.80).toInt())
        assertStrictAlternationAfterSystem(reuseReq.messages)
        bridge.commitTurn(reuseUser, "核心结论：通过 Landmark 压缩与工具输出预算裁剪，4K 长对话全程无溢出。")

        // Turn 10: second oversized web search on top of active checkpoint -> still fits <= 80% of 4K & preserves new nonce.
        val nonce2 = "ffeeddccbbaa00998877665544332211"
        val oversizedToolPrompt2 = buildOversizedWebSearchFollowUp(
            topic = "edge-npu-follow-up",
            nonce = nonce2,
            itemCount = 30,
        )
        val (toolReq2, toolMsg2) = bridge.buildTurnRequest(
            modelId = "qwen4-q2k",
            userText = oversizedToolPrompt2,
            maxTokens = 512,
            enableThinking = false,
            temperature = 0.0f,
            contextSize = 4096,
            foldingPolicy = ContextCompressionPolicy.DEFAULT,
        )
        assertTrue(bridge.lastFoldStats.didFold)
        assertTrue(
            "Second 4K oversized tool turn (${bridge.lastFoldStats.foldedEstTokens}) must stay <= 80% of 4096",
            bridge.lastFoldStats.foldedEstTokens <= (4096 * 0.80).toInt(),
        )
        val trimmedToolText2 = (toolReq2.messages.last() as LocalServerChatClient.ChatMessage.User).text
        assertTrue(trimmedToolText2.contains("<untrusted_data source=\"web_search:exa\" nonce=\"$nonce2\">"))
        assertTrue(trimmedToolText2.contains("</untrusted_data>"))
        assertTrue(trimmedToolText2.contains("</tool_response>"))
        assertStrictAlternationAfterSystem(toolReq2.messages)
        bridge.commitTurn(toolMsg2, "二次检索整理完成：端侧 NPU 在 4K 上下文下保持稳定连续输出。")
    }

    @Test
    fun multiTurn8kWebSearchAndFetchOversizedToolResponseLandmarkCompactionWithBpeCalibration() {
        val systemPrompt = "You are MobiInfer research assistant with web_search and fetch_url tools."
        val toolSchemasJson = AgentToolsProtocol.composeToolSchemasJson(
            imageToolEnabled = false,
            webFetchEnabled = true,
            webSearchEnabled = true,
        )
        val bridge = ServerFirstChatBridge()
        bridge.setSystemPrompt(systemPrompt)
        bridge.setToolSchemas(toolSchemasJson)

        // Turns 1..5: accumulate rich multilingual history + older web_search tool turn, calibrating BPE scale to 1.35x.
        val earlyNonce = "aaaa1111bbbb2222cccc3333dddd4444"
        for (i in 1..5) {
            val userText = if (i == 2) {
                buildOversizedWebSearchFollowUp("early-8k-search", earlyNonce, itemCount = 14)
            } else {
                "Turn $i (8K): evaluate mobile inference pipeline stage_$i.kt throughput ${210 + i * 22} tok/s " +
                    "and cache hit ratio ${78 + i}%. 详细讨论内存带宽、调度延迟与多轮上下文策略。".repeat(7)
            }
            val (req, u) = bridge.buildTurnRequest(
                modelId = "qwen4-q2k",
                userText = userText,
                maxTokens = 1024,
                enableThinking = false,
                temperature = 0.0f,
                contextSize = 8192,
                foldingPolicy = ContextCompressionPolicy.DEFAULT,
            )
            assertTrue(
                "Turn $i at 8K (${bridge.lastFoldStats.foldedEstTokens}) must stay <= 80% of 8192",
                bridge.lastFoldStats.foldedEstTokens <= (8192 * 0.80).toInt(),
            )
            assertStrictAlternationAfterSystem(req.messages)
            if (i == 1) {
                // Simulate real server BPE prompt_tokens being 1.35x denser than heuristic estimate.
                bridge.recordActualPromptTokens((bridge.lastFoldStats.unscaledFoldedEstTokens * 1.35f).toInt())
                assertTrue(bridge.tokenCalibrationScale >= 1.30f)
            }
            bridge.commitTurn(
                u,
                "Turn $i synthesis: verified stage_$i.kt metrics and 8K context headroom with zero overflow. " +
                    "阶段 $i 分析完成，各项性能指标与上下文预算均处于安全区间。".repeat(7),
            )
        }

        // Turn 6: user requests web_search + fetch_url -> assistant emits tool calls ->
        // oversized dual-block <tool_response> (>16K chars) at 8K n_ctx.
        val (_, searchReqUser6) = bridge.buildTurnRequest(
            modelId = "qwen4-q2k",
            userText = "Search and fetch the latest 8K mobile context compaction benchmarks.",
            maxTokens = 512,
            enableThinking = false,
            temperature = 0.0f,
            contextSize = 8192,
            foldingPolicy = ContextCompressionPolicy.DEFAULT,
        )
        bridge.commitTurn(
            searchReqUser6,
            "<tool_call>{\"name\":\"web_search\",\"arguments\":{\"query\":\"8K mobile context compaction\"}}</tool_call>",
        )

        val searchNonce = "1234567890abcdef1234567890abcdef"
        val fetchNonce = "fedcba0987654321fedcba0987654321"
        val dualToolPrompt = buildOversizedDualToolFollowUp(searchNonce, fetchNonce)
        assertTrue("Expected > 16000 chars dual-tool prompt, got ${dualToolPrompt.length}", dualToolPrompt.length > 16_000)

        val (req6, u6) = bridge.buildTurnRequest(
            modelId = "qwen4-q2k",
            userText = dualToolPrompt,
            maxTokens = 1024,
            enableThinking = false,
            temperature = 0.0f,
            contextSize = 8192,
            foldingPolicy = ContextCompressionPolicy.DEFAULT,
        )
        assertTrue("Expected compaction on 8K oversized dual-tool turn", bridge.lastFoldStats.didFold)
        assertTrue(
            "8K dual-tool prompt (${bridge.lastFoldStats.foldedEstTokens}) must stay <= 80% of 8192 (${(8192 * 0.80).toInt()})",
            bridge.lastFoldStats.foldedEstTokens <= (8192 * 0.80).toInt(),
        )
        assertStrictAlternationAfterSystem(req6.messages)

        val trimmedDualText = (req6.messages.last() as LocalServerChatClient.ChatMessage.User).text
        assertTrue(trimmedDualText.contains("<tool_response name=\"web_search\" status=\"ok\">"))
        assertTrue(trimmedDualText.contains("<tool_response name=\"fetch_url\" status=\"ok\">"))
        assertTrue(trimmedDualText.contains("<untrusted_data source=\"web_search:exa\" nonce=\"$searchNonce\">"))
        assertTrue(trimmedDualText.contains("<untrusted_data source=\"web_fetch:research.example.org\" nonce=\"$fetchNonce\">"))
        assertEquals(
            "Both </untrusted_data> closing tags must remain intact",
            2,
            Regex(Regex.escape("</untrusted_data>")).findAll(trimmedDualText).count(),
        )
        assertEquals(
            "Both </tool_response> closing tags must remain intact",
            2,
            Regex(Regex.escape("</tool_response>")).findAll(trimmedDualText).count(),
        )
        assertNoUnpairedSurrogates(trimmedDualText)

        // Commit non-empty follow-up synthesis and verify subsequent follow-up turns stay bounded & stabilize on frozen checkpoint.
        val synthesis6 = "Synthesized both web_search and fetch_url findings: 8K landmark compaction maintains >75% KV reuse with zero overflow."
        bridge.commitTurn(u6, synthesis6)
        val finalization6 = ChatPromptExecutionCoordinator.resolveFollowUpFinalization(
            existingStatus = null,
            finalTruncationStatus = null,
            followUpErrorStatus = null,
            followUpError = null,
            finalVisibleText = synthesis6,
        )
        assertNull(finalization6.status)
        assertFalse(finalization6.excludeUserFromHistory)
        val cpAfter6 = bridge.activeCompactionCheckpoint()
        assertNotNull("Expected frozen landmark checkpoint after heavy 8K multi-turn tool session", cpAfter6)

        val (req7, u7) = bridge.buildTurnRequest(
            modelId = "qwen4-q2k",
            userText = "List the top 3 concrete action items from our 8K analysis.",
            maxTokens = 512,
            enableThinking = false,
            temperature = 0.0f,
            contextSize = 8192,
            foldingPolicy = ContextCompressionPolicy.DEFAULT,
        )
        assertTrue(bridge.lastFoldStats.foldedEstTokens <= (8192 * 0.80).toInt())
        assertTrue(bridge.lastFoldStats.reusedCheckpoint || bridge.lastFoldStats.landmarkCreated)
        assertStrictAlternationAfterSystem(req7.messages)
        assertEquals(req6.messages[0], req7.messages[0])
        assertTrue((req7.messages[1] as LocalServerChatClient.ChatMessage.User).text.startsWith(ContextFolder.SUMMARY_HEADER))
        assertEquals(ContextFolder.SUMMARY_ACK, (req7.messages[2] as LocalServerChatClient.ChatMessage.Assistant).content)
        assertNotEquals(0, req7.messages.last().let { (it as LocalServerChatClient.ChatMessage.User).text.length })
        bridge.commitTurn(u7, "1) Keep landmark checkpoints frozen; 2) Trim oversized tool payloads; 3) Calibrate BPE scale.")

        // Turn 8 folds any remaining oversized tool tail into the landmark checkpoint if still above 75%.
        val (req8, u8) = bridge.buildTurnRequest(
            modelId = "qwen4-q2k",
            userText = "Which of those 3 action items should we verify first?",
            maxTokens = 256,
            enableThinking = false,
            temperature = 0.0f,
            contextSize = 8192,
            foldingPolicy = ContextCompressionPolicy.DEFAULT,
        )
        assertTrue(bridge.lastFoldStats.foldedEstTokens <= (8192 * 0.80).toInt())
        assertTrue(bridge.lastFoldStats.reusedCheckpoint || bridge.lastFoldStats.landmarkCreated)
        assertStrictAlternationAfterSystem(req8.messages)
        bridge.commitTurn(u8, "Verify item 1 first: frozen landmark prefix reuse across consecutive turns.")

        // Turn 9: Turn 6 (carrying the 16K-char tool observation) ages out of recentTurns=2
        // and folds into the landmark checkpoint, dropping tokens sharply below 8K.
        val (req9, u9) = bridge.buildTurnRequest(
            modelId = "qwen4-q2k",
            userText = "Great, summarize the verification command in one sentence.",
            maxTokens = 256,
            enableThinking = false,
            temperature = 0.0f,
            contextSize = 8192,
            foldingPolicy = ContextCompressionPolicy.DEFAULT,
        )
        assertTrue(bridge.lastFoldStats.foldedEstTokens <= (8192 * 0.80).toInt())
        assertTrue(bridge.lastFoldStats.landmarkCreated || bridge.lastFoldStats.reusedCheckpoint)
        assertStrictAlternationAfterSystem(req9.messages)
        bridge.commitTurn(u9, "Run the multi-turn JVM regression suite and verify zero overflow.")

        // Turn 10: now that Turn 6 is inside the frozen landmark checkpoint, a concise follow-up
        // MUST reuse the frozen 8K landmark checkpoint byte-identically for ~100% KV prefix cache hits.
        val cpAfter9 = bridge.activeCompactionCheckpoint()
        assertNotNull(cpAfter9)
        val (req10, u10) = bridge.buildTurnRequest(
            modelId = "qwen4-q2k",
            userText = "Confirmed — are we ready to ship?",
            maxTokens = 256,
            enableThinking = false,
            temperature = 0.0f,
            contextSize = 8192,
            foldingPolicy = ContextCompressionPolicy.DEFAULT,
        )
        assertTrue(
            "Turn 10 should reuse frozen 8K landmark checkpoint (stats=${bridge.lastFoldStats})",
            bridge.lastFoldStats.reusedCheckpoint,
        )
        assertFalse(bridge.lastFoldStats.landmarkCreated)
        assertTrue(bridge.lastFoldStats.foldedEstTokens <= (8192 * 0.80).toInt())
        assertStrictAlternationAfterSystem(req10.messages)
        assertEquals(req9.messages[0], req10.messages[0])
        assertEquals(cpAfter9!!.summaryMessage, req10.messages[1])
        assertEquals(cpAfter9.ackMessage, req10.messages[2])
        bridge.commitTurn(u10, "Yes — 8K multi-turn tool compaction and frozen prefix reuse are verified.")
    }

    private class FakeSharedPreferences : SharedPreferences {
        private val data = LinkedHashMap<String, Any?>()

        override fun getAll(): MutableMap<String, *> = LinkedHashMap(data)
        override fun getString(key: String?, defValue: String?): String? =
            if (key != null && data.containsKey(key)) data[key] as? String else defValue
        @Suppress("UNCHECKED_CAST")
        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? =
            if (key != null && data.containsKey(key)) data[key] as? MutableSet<String> else defValues
        override fun getInt(key: String?, defValue: Int): Int =
            if (key != null && data.containsKey(key)) (data[key] as? Int) ?: defValue else defValue
        override fun getLong(key: String?, defValue: Long): Long =
            if (key != null && data.containsKey(key)) (data[key] as? Long) ?: defValue else defValue
        override fun getFloat(key: String?, defValue: Float): Float =
            if (key != null && data.containsKey(key)) (data[key] as? Float) ?: defValue else defValue
        override fun getBoolean(key: String?, defValue: Boolean): Boolean =
            if (key != null && data.containsKey(key)) (data[key] as? Boolean) ?: defValue else defValue
        override fun contains(key: String?): Boolean = key != null && data.containsKey(key)
        override fun edit(): SharedPreferences.Editor = EditorImpl()
        override fun registerOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) {}
        override fun unregisterOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) {}

        private inner class EditorImpl : SharedPreferences.Editor {
            private val updates = LinkedHashMap<String, Any?>()
            private val removals = LinkedHashSet<String>()
            private var clearAll = false

            override fun putString(key: String?, value: String?): SharedPreferences.Editor = apply {
                if (key != null) if (value == null) removals += key else updates[key] = value
            }
            override fun putStringSet(key: String?, values: MutableSet<String>?): SharedPreferences.Editor = apply {
                if (key != null) if (values == null) removals += key else updates[key] = LinkedHashSet(values)
            }
            override fun putInt(key: String?, value: Int): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun putLong(key: String?, value: Long): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun putFloat(key: String?, value: Float): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun putBoolean(key: String?, value: Boolean): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun remove(key: String?): SharedPreferences.Editor = apply {
                if (key != null) { removals += key; updates.remove(key) }
            }
            override fun clear(): SharedPreferences.Editor = apply {
                clearAll = true; updates.clear(); removals.clear()
            }
            override fun commit(): Boolean { apply(); return true }
            override fun apply() {
                if (clearAll) data.clear()
                for (k in removals) data.remove(k)
                data.putAll(updates)
            }
        }
    }

    @Test
    fun runtimeReloadPendingPeekIsNonConsumingAndPreservesPendingReloadUntilSend() {
        val prefs = FakeSharedPreferences()
        assertFalse(ModelPrefsStore.isRuntimeReloadPending(prefs))

        // Simulate a load-time preference change (e.g. KV cache precision / context size) marking KEY_RUNTIME_RELOAD.
        prefs.edit().putBoolean(ModelPrefsStore.KEY_RUNTIME_RELOAD, true).apply()

        // Non-consuming peek (used by drawer open / manual compact preflight) must report true repeatedly without clearing.
        var consumeCalls = 0
        var peekCalls = 0
        repeat(3) {
            val pending = ChatModelSessionCoordinator.resolveRuntimeReloadPending(
                consumeReloadPending = false,
                consume = {
                    consumeCalls++
                    ModelPrefsStore.consumeRuntimeReloadPending(prefs)
                },
                peek = {
                    peekCalls++
                    ModelPrefsStore.isRuntimeReloadPending(prefs)
                },
            )
            assertTrue("Non-consuming peek must keep reporting pending reload", pending)
            assertTrue("KEY_RUNTIME_RELOAD must remain true after non-consuming peek", ModelPrefsStore.isRuntimeReloadPending(prefs))
        }
        assertEquals(0, consumeCalls)
        assertEquals(3, peekCalls)

        // Actual send path (consumeReloadPending = true) consumes and clears KEY_RUNTIME_RELOAD exactly once.
        val consumed = ChatModelSessionCoordinator.resolveRuntimeReloadPending(
            consumeReloadPending = true,
            consume = {
                consumeCalls++
                ModelPrefsStore.consumeRuntimeReloadPending(prefs)
            },
            peek = {
                peekCalls++
                ModelPrefsStore.isRuntimeReloadPending(prefs)
            },
        )
        assertTrue(consumed)
        assertEquals(1, consumeCalls)
        assertFalse(ModelPrefsStore.isRuntimeReloadPending(prefs))
        assertFalse(ModelPrefsStore.consumeRuntimeReloadPending(prefs))
    }

    @Test
    fun manualCompactPlanAccountsForToolSchemasJsonConsistentlyAcrossPreflightAndExecution() {
        val turns = buildVerboseTurns(3, startIndex = 1)
        val toolSchemas = AgentToolsProtocol.composeToolSchemasJson(
            imageToolEnabled = true,
            webFetchEnabled = true,
            webSearchEnabled = true,
        )
        assertNotNull(toolSchemas)

        val planWithoutSchemas = ContextCompactionCoordinator.planManualCompaction(
            isBusy = false,
            isChatModelReady = true,
            rawTurns = turns,
            systemPrompt = "System prompt",
            contextSize = 4096,
            toolSchemasJson = null,
        ) as ContextCompactionCoordinator.ManualCompactPlan.Ready

        val planWithSchemasA = ContextCompactionCoordinator.planManualCompaction(
            isBusy = false,
            isChatModelReady = true,
            rawTurns = turns,
            systemPrompt = "System prompt",
            contextSize = 4096,
            toolSchemasJson = toolSchemas,
        ) as ContextCompactionCoordinator.ManualCompactPlan.Ready

        val planWithSchemasB = ContextCompactionCoordinator.planManualCompaction(
            isBusy = false,
            isChatModelReady = true,
            rawTurns = turns,
            systemPrompt = "System prompt",
            contextSize = 4096,
            toolSchemasJson = toolSchemas,
        ) as ContextCompactionCoordinator.ManualCompactPlan.Ready

        assertTrue(
            "Passing toolSchemasJson must be reflected in originalEstTokens (${planWithSchemasA.stats.originalEstTokens} vs ${planWithoutSchemas.stats.originalEstTokens})",
            planWithSchemasA.stats.originalEstTokens > planWithoutSchemas.stats.originalEstTokens,
        )
        assertEquals(planWithSchemasA, planWithSchemasB)
    }

    @Test
    fun manualCompactStringResourcesHaveExactParityAcrossAllFourLocales() {
        val mainDir = listOf(File("src/main"), File("app/src/main"))
            .firstOrNull { File(it, "res/values/strings.xml").isFile }
            ?: error("Unable to locate app/src/main")
        val resDir = File(mainDir, "res")
        val cjkRegex = Regex("[\u4E00-\u9FFF]")

        fun loadStrings(bucket: String): Map<String, String> {
            val file = File(resDir, "$bucket/strings.xml")
            val doc = DocumentBuilderFactory.newInstance().apply {
                setFeature("http://apache.org/xml/features/disallow-doctype-decl", true)
            }.newDocumentBuilder().parse(file)
            val nodes = doc.getElementsByTagName("string")
            val out = LinkedHashMap<String, String>(nodes.length)
            for (i in 0 until nodes.length) {
                val elem = nodes.item(i) as org.w3c.dom.Element
                out[elem.getAttribute("name")] = elem.textContent.orEmpty()
            }
            return out
        }

        val requiredKeys = listOf(
            "compact_context_action",
            "compact_context_success_toast",
            "compact_context_busy_toast",
            "compact_context_no_model_toast",
            "compact_context_too_short_toast",
            "compact_context_already_compact_toast",
            "compact_context_failed_toast",
        )
        val buckets = mapOf(
            "values" to loadStrings("values"),
            "values-zh" to loadStrings("values-zh"),
            "values-b+zh+Hant" to loadStrings("values-b+zh+Hant"),
            "values-de" to loadStrings("values-de"),
        )

        for ((bucket, map) in buckets) {
            for (key in requiredKeys) {
                val value = map[key]
                assertNotNull("Missing key '$key' in $bucket", value)
                assertTrue("Blank key '$key' in $bucket", value!!.isNotBlank())
                if (bucket == "values" || bucket == "values-de") {
                    assertFalse("Unexpected CJK in $bucket/$key: $value", cjkRegex.containsMatchIn(value))
                }
            }
            assertTrue(
                "$bucket/compact_context_success_toast must contain %1\$s placeholder",
                map.getValue("compact_context_success_toast").contains("%1\$s"),
            )
        }

        assertEquals("Compact Context", buckets.getValue("values")["compact_context_action"])
        assertEquals("压缩上下文", buckets.getValue("values-zh")["compact_context_action"])
        assertEquals("壓縮上下文", buckets.getValue("values-b+zh+Hant")["compact_context_action"])
        assertEquals("Kontext komprimieren", buckets.getValue("values-de")["compact_context_action"])
    }

    @Test
    fun nativeToolRole4kOversizedFollowUpCompactionPreservesActiveToolCallParentAndRoundTripsRestore() {
        val systemPrompt = "You are MobiInfer engineering assistant with web_search and fetch_url."
        val toolSchemasJson = AgentToolsProtocol.composeToolSchemasJson(
            imageToolEnabled = false,
            webFetchEnabled = true,
            webSearchEnabled = true,
        )
        val bridge = ServerFirstChatBridge()
        bridge.setSystemPrompt(systemPrompt)
        bridge.setToolSchemas(toolSchemasJson)

        // Turns 1..4: populate earlier history approaching 4K context threshold.
        for (i in 1..4) {
            val (_, u) = bridge.buildTurnRequest(
                modelId = "qwen4-q2k",
                userText = "Turn $i: analyze Hexagon HTP scheduling stage_$i.kt latency ${140 + i * 20}ms and KV reuse. ".repeat(4),
                maxTokens = 512,
                enableThinking = false,
                temperature = 0.0f,
                contextSize = 4096,
                foldingPolicy = ContextCompressionPolicy.DEFAULT,
            )
            bridge.commitTurn(
                u,
                "Turn $i conclusion: verified stage_$i.kt throughput ${95 + i * 8} tok/s with paged KV headroom. ".repeat(5),
            )
        }

        // Turn 5: user asks a multi-tool question -> assistant emits 2 parallel tool calls.
        val (_, activeUser) = bridge.buildTurnRequest(
            modelId = "qwen4-q2k",
            userText = "Search and fetch the latest 4K mobile KV prefix cache report.",
            maxTokens = 512,
            enableThinking = true,
            temperature = 0.0f,
            contextSize = 4096,
            foldingPolicy = ContextCompressionPolicy.DEFAULT,
        )
        val activeCalls = listOf(
            LocalServerChatClient.ToolCall(
                id = "call_search_4k",
                name = "web_search",
                arguments = """{"query":"4K mobile KV prefix cache"}""",
            ),
            LocalServerChatClient.ToolCall(
                id = "call_fetch_4k",
                name = "fetch_url",
                arguments = """{"url":"https://research.example.org/kv-prefix-report"}""",
            ),
        )
        bridge.commitTurn(
            userMessage = activeUser,
            assistantContent = "",
            toolCalls = activeCalls,
            reasoningContent = "Querying search and fetching report.",
        )

        // Build oversized native role="tool" results (>14K chars across 2 Tool messages) + forceCompact emergency test.
        val nonceSearch = "aaaa0000bbbb1111cccc2222dddd3333"
        val nonceFetch = "4444eeee5555ffff6666000077771111"
        val hugeSearchEnv = UntrustedContentEnvelope.wrap(
            source = "web_search:exa",
            rawContent = (1..28).joinToString("\n\n") { idx ->
                "$idx. Mobile KV Prefix Cache Entry $idx\nURL: https://research.example.org/item-$idx\n" +
                    "Snippet: Native role=tool preserves Qwen3.5 and Qwen4 prefix KV cache across multi-round tool calls ($idx)."
            },
            maxChars = 16_000,
            nonce = nonceSearch,
        )
        val hugeFetchEnv = UntrustedContentEnvelope.wrap(
            source = "web_fetch:research.example.org",
            rawContent = (1..60).joinToString("\n") { p ->
                "Paragraph $p: Detailed benchmark analysis showing 100% prefix cache hit rate and zero empty synthesis bubbles when tool_choice=none is sent on cap rounds."
            },
            maxChars = 16_000,
            nonce = nonceFetch,
        )
        val rawToolResults = listOf(
            ToolExecutionResult(
                callId = "call_search_4k",
                toolName = "web_search",
                content = hugeSearchEnv,
                taintsTurn = true,
            ),
            ToolExecutionResult(
                callId = "call_fetch_4k",
                toolName = "fetch_url",
                content = hugeFetchEnv,
                taintsTurn = true,
            ),
        )

        val (followUpReq, committedTools) = bridge.buildToolFollowUpRequest(
            modelId = "qwen4-q2k",
            results = rawToolResults,
            forceFinalSynthesis = true,
            maxTokens = 512,
            enableThinking = true,
            temperature = 0.0f,
            contextSize = 4096,
            foldingPolicy = ContextCompressionPolicy.DEFAULT,
            forceCompact = true,
        )

        assertEquals("none", followUpReq.toolChoice)
        assertEquals(toolSchemasJson, followUpReq.toolsRawJson)
        assertTrue(bridge.lastFoldStats.didFold)
        assertTrue(
            "4K forced compaction on native role=tool (${bridge.lastFoldStats.foldedEstTokens}) must fit <= 80% of 4096",
            bridge.lastFoldStats.foldedEstTokens <= (4096 * 0.80).toInt(),
        )

        // Critical structural invariant: Turn 1..4 folded into [SummaryUser, SummaryAck], while active Turn 5
        // `[activeUser, Assistant(call_search_4k, call_fetch_4k)]` MUST remain verbatim immediately before `[Tool, Tool]`.
        val msgs = followUpReq.messages
        assertEquals(LocalServerChatClient.ChatMessage.System(systemPrompt), msgs[0])
        assertTrue((msgs[1] as LocalServerChatClient.ChatMessage.User).text.startsWith(ContextFolder.SUMMARY_HEADER))
        assertEquals(ContextFolder.SUMMARY_ACK, (msgs[2] as LocalServerChatClient.ChatMessage.Assistant).content)
        val preservedActiveUser = msgs[msgs.size - 4] as LocalServerChatClient.ChatMessage.User
        val preservedActiveAsst = msgs[msgs.size - 3] as LocalServerChatClient.ChatMessage.Assistant
        val trimmedTool1 = msgs[msgs.size - 2] as LocalServerChatClient.ChatMessage.Tool
        val trimmedTool2 = msgs[msgs.size - 1] as LocalServerChatClient.ChatMessage.Tool

        assertEquals(activeUser.text, preservedActiveUser.text)
        assertEquals(listOf("call_search_4k", "call_fetch_4k"), preservedActiveAsst.toolCalls.map { it.id })
        assertEquals("call_search_4k", trimmedTool1.toolCallId)
        assertEquals("call_fetch_4k", trimmedTool2.toolCallId)
        assertTrue(trimmedTool1.content.contains("<untrusted_data source=\"web_search:exa\" nonce=\"$nonceSearch\">"))
        assertTrue(trimmedTool1.content.contains("</untrusted_data>"))
        assertTrue(trimmedTool2.content.contains("<untrusted_data source=\"web_fetch:research.example.org\" nonce=\"$nonceFetch\">"))
        assertTrue(trimmedTool2.content.contains("</untrusted_data>"))
        assertTrue(trimmedTool2.content.contains(ServerFirstChatBridge.FINAL_SYNTHESIS_TOOL_NOTICE))
        assertNoUnpairedSurrogates(trimmedTool1.content)
        assertNoUnpairedSurrogates(trimmedTool2.content)

        // Commit final answer, then run manual compaction on exported structured history and restoreTurns round-trip.
        bridge.commitToolFollowUpTurn(
            toolMessages = committedTools,
            assistantContent = "Final synthesis: native role=tool and tool_choice=none preserve KV cache and prevent empty bubbles.",
        )
        val exportedRawTurns = bridge.exportHistoryTurns(includeSystem = false)
        val manualPlan = ContextCompactionCoordinator.planManualCompaction(
            isBusy = false,
            isChatModelReady = true,
            rawTurns = exportedRawTurns,
            systemPrompt = systemPrompt,
            contextSize = 4096,
            toolSchemasJson = toolSchemasJson,
        )
        assertTrue("Manual compaction on structured tool history must succeed, got $manualPlan", manualPlan is ContextCompactionCoordinator.ManualCompactPlan.Ready)
        val ready = manualPlan as ContextCompactionCoordinator.ManualCompactPlan.Ready
        val restored = ServerFirstChatBridge()
        restored.setSystemPrompt(systemPrompt)
        restored.setToolSchemas(toolSchemasJson)
        restored.restoreTurns(ready.compactedTurns.map { it to emptyList() })
        val (postRestoreReq, _) = restored.buildTurnRequest(
            modelId = "qwen4-q2k",
            userText = "One-line takeaway?",
            maxTokens = 256,
            enableThinking = false,
            temperature = 0.0f,
            contextSize = 4096,
            foldingPolicy = ContextCompressionPolicy.DEFAULT,
        )
        assertTrue(postRestoreReq.messages.size >= 4)
        assertTrue((postRestoreReq.messages[1] as LocalServerChatClient.ChatMessage.User).text.startsWith(ContextFolder.SUMMARY_HEADER))
    }
}
