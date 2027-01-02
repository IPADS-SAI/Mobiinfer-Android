package com.mobiinfer.demo

import com.mobiinfer.demo.imagegen.ImageTool
import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.IOException
import java.net.InetSocketAddress
import java.nio.charset.StandardCharsets
import java.util.concurrent.Executors

class ServerFirstChatBridgeTest {

    @Test
    fun prefillAllocationDetailsRequireTheTypedFailureAndValidCounts() {
        val body = """{"code":503,"type":"moe_prefill_allocation_error","layer":0,"group":1,"required_slots":108}"""
        fun parse(raw: String, status: Int = 503) = ServerFirstChatBridge.parsePrefillAllocationError(
            LocalServerChatClient.LocalServerHttpException(status, raw),
        )
        val expected = ServerFirstChatBridge.Companion.PrefillAllocationError(0, 1, 108)
        assertEquals(expected, parse(body))
        val memory = body.dropLast(1) + ""","available_mib":1043,"reserve_mib":1024,"chunk_mib":56}"""
        assertEquals(expected.copy(availableMiB = 1043, reserveMiB = 1024, chunkMiB = 56), parse(memory))
        assertEquals(expected, parse("""{"error":$body}"""))
        assertNull(parse(body, 500))
        assertNull(parse(body.replace("moe_prefill_allocation_error", "unavailable_error")))
        assertNull(parse(body.replace("108", "0")))
        assertNull(parse(body.replace("108", "99999999999")))
        assertNull(parse("bad json"))
    }

    @Test
    fun prefillSafetyFloorCanRetryButBackendAllocationFailuresCannot() {
        val allocation = """{"code":503,"type":"moe_prefill_allocation_error","layer":0,"group":0,"required_slots":159}"""
        val floor = allocation.dropLast(1) + ""","available_mib":1051,"reserve_mib":1024,"chunk_mib":44}"""
        fun recoverable(body: String, code: Int = 503) = ServerFirstChatBridge.isRecoverableClientError(
            LocalServerChatClient.LocalServerHttpException(code, body),
        )

        // The error can arrive in the HTTP response body or in an SSE error event.
        assertTrue(recoverable("""{"error":$floor}"""))
        assertTrue(recoverable(floor))
        assertTrue(recoverable(floor.replace("1051", "895")))
        assertFalse(recoverable(floor.replace("1051", "1068")))
        assertFalse(recoverable(floor.replace("159", "0")))
        assertFalse(recoverable(floor.replace("reserve_mib", "other")))
        assertFalse(recoverable(floor.replace("moe_prefill_allocation_error", "unavailable_error")))
        assertFalse(recoverable(floor, 500))
        assertFalse(recoverable(allocation))
        assertFalse(recoverable("not JSON"))
    }

    @Test
    fun shouldUseServerFirstEnforcesAllRoutingAndFallbackGuards() {
        // Happy path: NPU MoE, silent/exposed loopback bound, token present, text-only.
        assertTrue(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = true,
                isHexagonNpuMoe = true,
                loopbackPort = 8080,
                internalToken = "tok-01",
                hasBenchmarkRuntimeOverride = false,
                hasPendingOrHistoryImages = false,
                visionLoadedOnServer = false,
            )
        )

        // Post-vision reload image turn also uses Server-First cleanly.
        assertTrue(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = true,
                isHexagonNpuMoe = true,
                loopbackPort = 43210,
                internalToken = "tok-01",
                hasBenchmarkRuntimeOverride = false,
                hasPendingOrHistoryImages = true,
                visionLoadedOnServer = true,
            )
        )

        // Reversible flag OFF -> falls back to JNI.
        assertFalse(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = false,
                isHexagonNpuMoe = true,
                loopbackPort = 8080,
                internalToken = "tok-01",
                hasBenchmarkRuntimeOverride = false,
                hasPendingOrHistoryImages = false,
                visionLoadedOnServer = false,
            )
        )

        // Non-NPU / non-MoE (Vulkan GPU / ARM CPU) -> falls back to JNI.
        assertFalse(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = true,
                isHexagonNpuMoe = false,
                loopbackPort = 8080,
                internalToken = "tok-01",
                hasBenchmarkRuntimeOverride = false,
                hasPendingOrHistoryImages = false,
                visionLoadedOnServer = false,
            )
        )

        // Loopback not bound or missing internal token -> falls back to JNI.
        assertFalse(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = true,
                isHexagonNpuMoe = true,
                loopbackPort = 0,
                internalToken = "tok-01",
                hasBenchmarkRuntimeOverride = false,
                hasPendingOrHistoryImages = false,
                visionLoadedOnServer = false,
            )
        )
        assertFalse(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = true,
                isHexagonNpuMoe = true,
                loopbackPort = 8080,
                internalToken = "  ",
                hasBenchmarkRuntimeOverride = false,
                hasPendingOrHistoryImages = false,
                visionLoadedOnServer = false,
            )
        )

        // Benchmark runtime.json present -> falls back to JNI so benchmark_prompt_files/benchmark.jsonl work identically.
        assertFalse(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = true,
                isHexagonNpuMoe = true,
                loopbackPort = 8080,
                internalToken = "tok-01",
                hasBenchmarkRuntimeOverride = true,
                hasPendingOrHistoryImages = false,
                visionLoadedOnServer = false,
            )
        )

        // Issue #377: First image turn with deferred mmproj registered on server stays on Server-First
        // so the server's in-place lazy mmproj loader handles it without an 8 GB DMA-BUF reload storm.
        assertTrue(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = true,
                isHexagonNpuMoe = true,
                loopbackPort = 8080,
                internalToken = "tok-01",
                hasBenchmarkRuntimeOverride = false,
                hasPendingOrHistoryImages = true,
                visionLoadedOnServer = false,
                hasDeferredVisionOnServer = true,
            )
        )

        // First image turn with NO deferred mmproj registered and vision not loaded -> preserves JNI fallback.
        assertFalse(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = true,
                isHexagonNpuMoe = true,
                loopbackPort = 8080,
                internalToken = "tok-01",
                hasBenchmarkRuntimeOverride = false,
                hasPendingOrHistoryImages = true,
                visionLoadedOnServer = false,
                hasDeferredVisionOnServer = false,
            )
        )
        // Default parameter preserves legacy fallback when hasDeferredVisionOnServer is omitted.
        assertFalse(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = true,
                isHexagonNpuMoe = true,
                loopbackPort = 8080,
                internalToken = "tok-01",
                hasBenchmarkRuntimeOverride = false,
                hasPendingOrHistoryImages = true,
                visionLoadedOnServer = false,
            )
        )

        // Pending native video prefill must route through native JNI even when
        // Server-First, visionLoadedOnServer, and hasDeferredVisionOnServer are enabled,
        // so prefilled video frames are never silently dropped.
        assertFalse(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = true,
                isHexagonNpuMoe = true,
                loopbackPort = 8080,
                internalToken = "tok-01",
                hasBenchmarkRuntimeOverride = false,
                hasPendingOrHistoryImages = false,
                visionLoadedOnServer = true,
                hasDeferredVisionOnServer = true,
                hasPendingVideoPrefill = true,
            )
        )
        assertTrue(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = true,
                isHexagonNpuMoe = true,
                loopbackPort = 8080,
                internalToken = "tok-01",
                hasBenchmarkRuntimeOverride = false,
                hasPendingOrHistoryImages = false,
                visionLoadedOnServer = true,
                hasDeferredVisionOnServer = true,
                hasPendingVideoPrefill = false,
            )
        )
    }

    @Test
    fun denseServerFirstOptInGateDefaultsToDirectJniAndRespectsFallbackGuards() {
        // Default: denseServerFirstEnabled is strictly false.
        assertFalse(LlamaEngine.denseServerFirstEnabled)

        // Dense model with denseServerFirstEnabled=false stays on Direct JNI even if
        // native mounted an embedded server (e.g. via debug property).
        assertFalse(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = true,
                isHexagonNpuMoe = false,
                loopbackPort = 8080,
                internalToken = "tok-dense",
                hasBenchmarkRuntimeOverride = false,
                hasPendingOrHistoryImages = false,
                visionLoadedOnServer = false,
                denseServerFirstEnabled = false,
                isDenseUsingEmbeddedServer = true,
            )
        )

        // Debug-property opt-in path (debug.mobiinfer.dense_server_first=1): C++ mounts
        // MoeRuntime (isDenseUsingEmbeddedServer=true) even when Kotlin's default flag is
        // false; LlamaEngine forwards denseServerFirstEnabled = flag || isDenseUsingEmbeddedServer
        // so in-app chat routes through Server-First while serverFirstChatEnabled stays the kill-switch.
        val propOptInEnabled = LlamaEngine.denseServerFirstEnabled || true
        assertTrue(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = true,
                isHexagonNpuMoe = false,
                loopbackPort = 43210,
                internalToken = "tok-dense",
                hasBenchmarkRuntimeOverride = false,
                hasPendingOrHistoryImages = false,
                visionLoadedOnServer = false,
                denseServerFirstEnabled = propOptInEnabled,
                isDenseUsingEmbeddedServer = true,
            )
        )

        // Flag ON without embedded server mounted -> still falls back to Direct JNI.
        assertFalse(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = true,
                isHexagonNpuMoe = false,
                loopbackPort = 8080,
                internalToken = "tok-dense",
                hasBenchmarkRuntimeOverride = false,
                hasPendingOrHistoryImages = false,
                visionLoadedOnServer = false,
                denseServerFirstEnabled = true,
                isDenseUsingEmbeddedServer = false,
            )
        )

        // Flag ON + embedded server mounted -> routes Dense chat through Server-First.
        assertTrue(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = true,
                isHexagonNpuMoe = false,
                loopbackPort = 43210,
                internalToken = "tok-dense",
                hasBenchmarkRuntimeOverride = false,
                hasPendingOrHistoryImages = false,
                visionLoadedOnServer = false,
                denseServerFirstEnabled = true,
                isDenseUsingEmbeddedServer = true,
            )
        )

        // Dense Server-First with deferred mmproj supports image turns cleanly.
        assertTrue(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = true,
                isHexagonNpuMoe = false,
                loopbackPort = 43210,
                internalToken = "tok-dense",
                hasBenchmarkRuntimeOverride = false,
                hasPendingOrHistoryImages = true,
                visionLoadedOnServer = false,
                hasDeferredVisionOnServer = true,
                denseServerFirstEnabled = true,
                isDenseUsingEmbeddedServer = true,
            )
        )

        // Dense Server-First still honors global kill-switch, video prefill, and benchmark fallback.
        assertFalse(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = false,
                isHexagonNpuMoe = false,
                loopbackPort = 43210,
                internalToken = "tok-dense",
                hasBenchmarkRuntimeOverride = false,
                hasPendingOrHistoryImages = false,
                visionLoadedOnServer = false,
                denseServerFirstEnabled = true,
                isDenseUsingEmbeddedServer = true,
            )
        )
        assertFalse(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = true,
                isHexagonNpuMoe = false,
                loopbackPort = 43210,
                internalToken = "tok-dense",
                hasBenchmarkRuntimeOverride = false,
                hasPendingOrHistoryImages = false,
                visionLoadedOnServer = true,
                hasDeferredVisionOnServer = true,
                hasPendingVideoPrefill = true,
                denseServerFirstEnabled = true,
                isDenseUsingEmbeddedServer = true,
            )
        )
        assertFalse(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = true,
                isHexagonNpuMoe = false,
                loopbackPort = 43210,
                internalToken = "tok-dense",
                hasBenchmarkRuntimeOverride = true,
                hasPendingOrHistoryImages = false,
                visionLoadedOnServer = false,
                denseServerFirstEnabled = true,
                isDenseUsingEmbeddedServer = true,
            )
        )
    }

    @Test
    fun samplingOptionsMatchCppSingleSourceDefaultsAcrossTemperatureGrid() {
        // Greedy temperatures (0.0, negative, -0.0, sub-0.05 snapping to 0.0) -> exact greedy tuple.
        for (raw in listOf(0.0f, -0.0f, -0.5f, 0.04f)) {
            val opts = ServerFirstChatBridge.buildSamplingOptions(raw)
            assertEquals("temp=$raw", 0.0f, opts.temperature!!, 1e-6f)
            assertEquals("temp=$raw topK", ServerFirstChatBridge.SAMPLING_GREEDY_TOP_K, opts.topK)
            assertEquals("temp=$raw topP", ServerFirstChatBridge.SAMPLING_GREEDY_TOP_P, opts.topP!!, 1e-6f)
            assertEquals(
                "temp=$raw repeatPenalty",
                ServerFirstChatBridge.SAMPLING_GREEDY_REPEAT_PENALTY,
                opts.repeatPenalty!!,
                1e-6f,
            )
            assertEquals("temp=$raw seed", ServerFirstChatBridge.SAMPLING_DEFAULT_SEED, opts.seed)
        }

        // Non-finite temperatures fall back to default 0.6 interactive tuple.
        for (raw in listOf(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
            val opts = ServerFirstChatBridge.buildSamplingOptions(raw)
            assertEquals("temp=$raw", SamplingTemperature.DEFAULT, opts.temperature!!, 1e-6f)
            assertEquals("temp=$raw topK", ServerFirstChatBridge.SAMPLING_INTERACTIVE_TOP_K, opts.topK)
            assertEquals("temp=$raw topP", ServerFirstChatBridge.SAMPLING_INTERACTIVE_TOP_P, opts.topP!!, 1e-6f)
            assertEquals(
                "temp=$raw repeatPenalty",
                ServerFirstChatBridge.SAMPLING_INTERACTIVE_REPEAT_PENALTY,
                opts.repeatPenalty!!,
                1e-6f,
            )
            assertEquals("temp=$raw seed", ServerFirstChatBridge.SAMPLING_DEFAULT_SEED, opts.seed)
        }

        // Interactive temperatures snap onto the 0.1 grid clamped to [0.1, 1.5].
        val expectedGrid = listOf(
            0.06f to 0.1f,
            0.64f to 0.6f,
            0.66f to 0.7f,
            1.5f to 1.5f,
            2.4f to 1.5f,
        )
        for ((raw, expectedTemp) in expectedGrid) {
            val opts = ServerFirstChatBridge.buildSamplingOptions(raw)
            assertEquals("temp=$raw", expectedTemp, opts.temperature!!, 1e-6f)
            assertEquals(40, opts.topK)
            assertEquals(0.95f, opts.topP!!, 1e-6f)
            assertEquals(1.1f, opts.repeatPenalty!!, 1e-6f)
            assertEquals(42L, opts.seed)
        }
    }

    @Test
    fun ordinaryChatOmitsSystemAndFixesSeed() {
        val bridge = ServerFirstChatBridge()
        bridge.setSystemPrompt("")
        val (request, _) = bridge.buildTurnRequest("qwen4-35b-a3b-q2k", "Hello", 256, false, 0.6f)
        val payload = LocalServerChatClient.serializeChatRequest(request)
        assertTrue(request.messages.single() is LocalServerChatClient.ChatMessage.User)
        assertTrue(payload.contains("\"seed\":42"))
        assertFalse(payload.contains("\"role\":\"system\""))
    }

    @Test
    fun multiTurnSerializationPreservesByteIdenticalKvPrefixAndSamplingOptions() {
        val bridge = ServerFirstChatBridge()
        bridge.setSystemPrompt("You are MobiInfer, a helpful assistant.")

        val (req1, user1) = bridge.buildTurnRequest(
            modelId = "qwen4-35b-a3b-q2k",
            userText = "Hello",
            maxTokens = 256,
            enableThinking = false,
            temperature = 0.0f,
        )
        val json1 = LocalServerChatClient.serializeChatRequest(req1)

        // Greedy sampling at 0.0 matches moe_config.h exact greedy parameters.
        assertEquals(0.0f, req1.sampling.temperature!!, 1e-6f)
        assertEquals(1, req1.sampling.topK)
        assertEquals(1.0f, req1.sampling.topP!!, 1e-6f)
        assertEquals(1.0f, req1.sampling.repeatPenalty!!, 1e-6f)
        assertEquals(42L, req1.sampling.seed)

        bridge.commitTurn(user1, "<think>\nshort thought\n</think>\nHi there!")

        val (req2, user2) = bridge.buildTurnRequest(
            modelId = "qwen4-35b-a3b-q2k",
            userText = "Write a haiku.",
            maxTokens = 256,
            enableThinking = true,
            temperature = 0.6f,
        )
        val json2 = LocalServerChatClient.serializeChatRequest(req2)

        // Interactive sampling at 0.6 matches NEON 248K fast sampler parameters.
        assertEquals(0.6f, req2.sampling.temperature!!, 1e-6f)
        assertEquals(40, req2.sampling.topK)
        assertEquals(0.95f, req2.sampling.topP!!, 1e-6f)
        assertEquals(1.1f, req2.sampling.repeatPenalty!!, 1e-6f)
        assertEquals(42L, req2.sampling.seed)
        assertEquals(true, req2.enableThinking)

        // Turn 2's messages[] prefix must be byte-identical to Turn 1's messages[].
        val prefix1 = json1.substringAfter("\"messages\":[").substringBefore("],\"max_tokens\"")
        val prefix2 = json2.substringAfter("\"messages\":[").substringBefore("],\"max_tokens\"")
        assertTrue("Turn 2 must preserve byte-identical Turn 1 message prefix", prefix2.startsWith(prefix1))

        val committedAssistant = req2.messages[2] as LocalServerChatClient.ChatMessage.Assistant
        assertEquals("Hi there!", committedAssistant.content)
        assertEquals("short thought", committedAssistant.reasoningContent)
        assertTrue(prefix2.contains("""{"role":"assistant","content":"Hi there!","reasoning_content":"short thought"}"""))

        // Cancelled turn with zero tokens must NOT pollute alternating history.
        bridge.commitTurn(user2, "")
        val (req3, _) = bridge.buildTurnRequest(
            modelId = "qwen4-35b-a3b-q2k",
            userText = "Retry haiku.",
            maxTokens = 256,
            enableThinking = false,
            temperature = 0.6f,
        )
        assertEquals(4, req3.messages.size) // system, user1, assistant1, user3
    }

    @Test
    fun thinkingOnlyStreamCommitsOnCancellationAndOutputLimit() {
        for (completed in listOf(false, true)) {
            val bridge = ServerFirstChatBridge()
            val user = LocalServerChatClient.ChatMessage.User("Question")
            val formatter = ServerFirstChatBridge.StreamChunkFormatter()
            formatter.onReasoningDelta("  partial")
            formatter.onReasoningDelta(" reasoning  ")
            if (completed) assertEquals("\n</think>\n", formatter.onCompleted(emptyList()))
            assertEquals("  partial reasoning  ", formatter.accumulatedReasoning())

            bridge.commitTurn(user, formatter.accumulatedContent(), reasoningContent = formatter.accumulatedReasoning())
            val assistant = LocalServerChatClient.ChatMessage.Assistant(content = "", reasoningContent = "partial reasoning")
            val (next, _) = bridge.buildTurnRequest("test", "Follow-up", 64, true, 0.6f)
            assertEquals(listOf(user, assistant, LocalServerChatClient.ChatMessage.User("Follow-up")), next.messages)
            assertTrue(bridge.hasCommittedTurns())

            val abandoned = LocalServerChatClient.ChatMessage.User("Cancelled before output")
            bridge.commitTurn(abandoned, "", reasoningContent = "")
            assertEquals(listOf(user, assistant), bridge.snapshotMessages())
        }
    }

    @Test
    fun restoreAndNativeSyncPreserveThinkingWithAndWithoutAnAnswer() {
        val turns = listOf(
            ChatHistoryTurn("user", "Question"),
            ChatHistoryTurn("assistant", "<think>  plan  </think>\r\n\n  answer"),
            ChatHistoryTurn("user", "Follow-up"),
            ChatHistoryTurn("assistant", "<think>  partial reasoning  "),
        )
        val bridge = ServerFirstChatBridge()
        bridge.restoreTurns(turns.map { it to emptyList() })

        val messages = bridge.snapshotMessages()
        assertEquals(
            LocalServerChatClient.ChatMessage.Assistant(content = "  answer", reasoningContent = "plan"),
            messages[1],
        )
        assertEquals(
            LocalServerChatClient.ChatMessage.Assistant(content = "", reasoningContent = "partial reasoning"),
            messages[3],
        )
        val synced = bridge.snapshotTextTurnsForNativeSync()
        assertEquals(
            listOf(
                "user" to "Question",
                "assistant" to "<think>plan</think>\n  answer",
                "user" to "Follow-up",
                "assistant" to "<think>partial reasoning</think>",
            ),
            synced,
        )
        val exported = bridge.exportHistoryTurns()
        val payload = LlamaEngineRuntimeHelpers.prepareHistoryRestorePayload(exported, readUriBytes = { null })
        assertEquals(synced, payload.roles.zip(payload.texts))
        bridge.restoreTurns(payload.bridgeRestore)
        assertEquals(messages, bridge.snapshotMessages())
    }

    @Test
    fun commitTurnPrefersStreamReasoningAndFallsBackToEmbeddedThinking() {
        val bridge = ServerFirstChatBridge()
        val user = LocalServerChatClient.ChatMessage.User("Question")
        val call = LocalServerChatClient.ToolCall(id = "call_1", name = "lookup", arguments = "{}")
        bridge.commitTurn(user, "<think>embedded</think>", listOf(call), reasoningContent = "  streamed  ")
        assertEquals(
            LocalServerChatClient.ChatMessage.Assistant(toolCalls = listOf(call), reasoningContent = "streamed"),
            bridge.snapshotMessages().last(),
        )
        bridge.commitTurn(user, "<think>  unfinished  ", reasoningContent = " ")
        assertEquals(
            LocalServerChatClient.ChatMessage.Assistant(content = "", reasoningContent = "unfinished"),
            bridge.snapshotMessages().last(),
        )
    }

    @Test
    fun imageDataUriEncodingAndBase64SupportJpegPngWebpAndGif() {
        val pngBytes = byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x01)
        val jpegBytes = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE0.toByte())
        val webpBytes = "RIFF\u0000\u0000\u0000\u0000WEBP".toByteArray(StandardCharsets.ISO_8859_1)
        val gifBytes = "GIF89a".toByteArray(StandardCharsets.US_ASCII)

        assertEquals("image/png", ServerFirstChatBridge.detectImageMimeType(pngBytes))
        assertEquals("image/jpeg", ServerFirstChatBridge.detectImageMimeType(jpegBytes))
        assertEquals("image/webp", ServerFirstChatBridge.detectImageMimeType(webpBytes))
        assertEquals("image/gif", ServerFirstChatBridge.detectImageMimeType(gifBytes))

        // Verify RFC-4648 base64 vectors directly.
        assertEquals("", ServerFirstChatBridge.encodeBase64(byteArrayOf()))
        assertEquals("Zg==", ServerFirstChatBridge.encodeBase64("f".toByteArray()))
        assertEquals("Zm8=", ServerFirstChatBridge.encodeBase64("fo".toByteArray()))
        assertEquals("Zm9v", ServerFirstChatBridge.encodeBase64("foo".toByteArray()))
        assertEquals("Zm9vYmFy", ServerFirstChatBridge.encodeBase64("foobar".toByteArray()))

        val bridge = ServerFirstChatBridge()
        val uri = bridge.addPendingImage(pngBytes)
        assertTrue(uri.startsWith("data:image/png;base64,"))
        assertTrue(bridge.hasPendingImages())
        val (req, userMsg) = bridge.buildTurnRequest("qwen4", "What is this?", 128, false, 0.6f)
        assertFalse(bridge.hasPendingImages())
        assertEquals(listOf(uri), userMsg.imageDataUris)
        val serialized = LocalServerChatClient.serializeChatRequest(req)
        assertTrue(serialized.contains("\"type\":\"image_url\""))
        assertTrue(serialized.contains(uri))
    }

    @Test
    fun streamChunkFormatterHandlesThinkingToolCallsAndImageToolRoundTrip() {
        val formatter = ServerFirstChatBridge.StreamChunkFormatter()
        assertEquals("<think>\nstep 1", formatter.onReasoningDelta("step 1"))
        assertEquals(" step 2", formatter.onReasoningDelta(" step 2"))
        assertEquals("step 1 step 2", formatter.accumulatedReasoning())
        assertEquals("\n</think>\nSure!", formatter.onContentDelta("Sure!"))
        assertEquals(" Drawing now.", formatter.onContentDelta(" Drawing now."))

        val tc = LocalServerChatClient.ToolCall(
            id = "call_1",
            name = ImageTool.NAME,
            arguments = """{"prompt":"golden sunset over alpine lake"}""",
        )
        val tail = formatter.onCompleted(listOf(tc))
        val full = "<think>\nstep 1 step 2\n</think>\nSure! Drawing now.$tail"
        val parsed = ImageTool.parse(full)
        assertNotNull("ImageTool must parse formatted tool_call tag", parsed)
        assertEquals("golden sunset over alpine lake", parsed!!.prompt)
        assertEquals("<think>\nstep 1 step 2\n</think>\nSure! Drawing now.", ImageTool.strip(full))

        // Verify recordImageToolTurn emits structured assistant tool_calls + tool result when schemas active.
        val bridge = ServerFirstChatBridge()
        bridge.setToolSchemas("""[{"type":"function","function":{"name":"generate_image","parameters":{"type":"object"}}}]""")
        bridge.recordImageToolTurn("golden sunset over alpine lake", "img_001.png")
        val (nextReq, _) = bridge.buildTurnRequest("qwen4", "(continue)", 160, false, 0.6f)
        assertEquals(3, nextReq.messages.size)
        val asst = nextReq.messages[0] as LocalServerChatClient.ChatMessage.Assistant
        val tool = nextReq.messages[1] as LocalServerChatClient.ChatMessage.Tool
        assertEquals(1, asst.toolCalls.size)
        assertEquals(ImageTool.NAME, asst.toolCalls[0].name)
        assertEquals(asst.toolCalls[0].id, tool.toolCallId)
        assertTrue(tool.content.contains("img_001.png"))
    }

    @Test
    fun toPerformanceMetricsMapsRatesVisionAndTruncationAccurately() {
        val completed = LocalServerChatClient.StreamEvent.Completed(
            finishReason = "length",
            timings = LocalServerChatClient.ServerTimings(
                cacheN = 2048,
                promptN = 512,
                promptMs = 250.0,
                predictedN = 64,
                predictedMs = 2000.0,
                visionEncodeMs = 185.0,
            ),
        )
        val metrics = ServerFirstChatBridge.toPerformanceMetrics(completed)
        assertEquals(512, metrics.prefillTokens)
        assertEquals(2048, metrics.cachedTokens)
        assertEquals(2560, metrics.promptTokensTotal)
        assertEquals(2048.0, metrics.prefillRate!!, 1e-3)
        assertEquals(64, metrics.decodeTokens)
        assertEquals(32.0, metrics.decodeRate!!, 1e-3)
        assertEquals(185.0, metrics.visionEncodeMs!!, 1e-3)
        assertTrue(metrics.truncated)
    }

    @Test
    fun endToEndLoopbackServerStreamingWithBridgeCommitsCleanHistory() {
        val executor = Executors.newCachedThreadPool { r ->
            Thread(r, "test-bridge-e2e").apply { isDaemon = true }
        }
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.executor = executor
        server.createContext("/v1/chat/completions") { exchange ->
            exchange.requestBody.readBytes()
            exchange.responseHeaders.add("Content-Type", "text/event-stream; charset=utf-8")
            exchange.sendResponseHeaders(200, 0)
            exchange.responseBody.use { out ->
                val sse = buildString {
                    append("data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":null}}],\"prompt_progress\":{\"total\":100,\"cache\":20,\"processed\":100,\"time_ms\":30}}\n\n")
                    append("data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"reasoning_content\":\"plan\"}}]}\n\n")
                    append("data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"content\":\"Answer 42\"}}]}\n\n")
                    append("data: {\"choices\":[{\"finish_reason\":\"stop\",\"index\":0,\"delta\":{}}]}\n\n")
                    append("data: {\"choices\":[],\"timings\":{\"prompt_n\":80,\"prompt_ms\":40.0,\"predicted_n\":10,\"predicted_ms\":250.0}}\n\n")
                    append("data: [DONE]\n\n")
                }
                out.write(sse.toByteArray(StandardCharsets.UTF_8))
                out.flush()
            }
        }
        server.start()
        try {
            runBlocking {
                val bridge = ServerFirstChatBridge()
                bridge.setSystemPrompt("Be concise.")
                val (req, userMsg) = bridge.buildTurnRequest("qwen4-35b-a3b-q2k", "What is 6*7?", 64, true, 0.6f)
                val formatter = ServerFirstChatBridge.StreamChunkFormatter()
                val emitted = StringBuilder()
                var progressTotal = 0
                val completed = LocalServerChatClient.streamChatCompletion(
                    port = server.address.port,
                    internalToken = "e2e-internal-token",
                    request = req,
                ) { ev ->
                    when (ev) {
                        is LocalServerChatClient.StreamEvent.PrefillProgress -> progressTotal = ev.total
                        is LocalServerChatClient.StreamEvent.ReasoningDelta -> emitted.append(formatter.onReasoningDelta(ev.text))
                        is LocalServerChatClient.StreamEvent.ContentDelta -> emitted.append(formatter.onContentDelta(ev.text))
                        is LocalServerChatClient.StreamEvent.ToolCallDelta -> {}
                        is LocalServerChatClient.StreamEvent.Completed -> emitted.append(formatter.onCompleted(ev.toolCalls))
                    }
                }
                bridge.commitTurn(
                    userMsg,
                    formatter.accumulatedContent(),
                    completed.toolCalls,
                    formatter.accumulatedReasoning(),
                )
                assertEquals(
                    LocalServerChatClient.ChatMessage.Assistant(content = "Answer 42", reasoningContent = "plan"),
                    bridge.snapshotMessages().last(),
                )
                assertEquals(100, progressTotal)
                assertEquals("<think>\nplan\n</think>\nAnswer 42", emitted.toString())
                val metrics = ServerFirstChatBridge.toPerformanceMetrics(completed)
                assertFalse(metrics.truncated)
                assertEquals(40.0, metrics.decodeRate!!, 1e-3)
                assertTrue(bridge.hasCommittedTurns())
            }
        } finally {
            server.stop(0)
            executor.shutdownNow()
        }
    }

    @Test
    fun hasBenchmarkRuntimeOverrideKeysDetectsSamplingAndBenchmarkFields() {
        assertTrue(ServerFirstChatBridge.hasBenchmarkRuntimeOverrideKeys("""{"temp": 0.0}"""))
        assertTrue(ServerFirstChatBridge.hasBenchmarkRuntimeOverrideKeys("""{"temperature": 0.0, "seed": 42}"""))
        assertTrue(ServerFirstChatBridge.hasBenchmarkRuntimeOverrideKeys("""{"seed": 123}"""))
        assertTrue(ServerFirstChatBridge.hasBenchmarkRuntimeOverrideKeys("""{"max_tokens": 128}"""))
        assertTrue(ServerFirstChatBridge.hasBenchmarkRuntimeOverrideKeys("""{"benchmark_prompt_file": "p.txt"}"""))
        assertTrue(ServerFirstChatBridge.hasBenchmarkRuntimeOverrideKeys("""{"benchmark_prompt_files": ["p1.txt"]}"""))

        assertFalse(ServerFirstChatBridge.hasBenchmarkRuntimeOverrideKeys("{}"))
        assertFalse(ServerFirstChatBridge.hasBenchmarkRuntimeOverrideKeys("""{"dspark": true, "label": "dev"}"""))
        assertFalse(ServerFirstChatBridge.hasBenchmarkRuntimeOverrideKeys(""))
        assertFalse(ServerFirstChatBridge.hasBenchmarkRuntimeOverrideKeys("{invalid json"))
    }

    @Test
    fun recordImageToolTurnDeduplicatesPendingToolCallAndSupportsManualMode() {
        // 1. Native tool-schema continuation: reuse pending assistant toolCall.id without duplicating Assistant.
        val nativeToolBridge = ServerFirstChatBridge()
        nativeToolBridge.setToolSchemas("""[{"type":"function","function":{"name":"generate_image","parameters":{"type":"object"}}}]""")
        val (_, user1) = nativeToolBridge.buildTurnRequest("qwen4", "Draw a cat", 256, false, 0.6f)
        nativeToolBridge.commitTurn(
            userMessage = user1,
            assistantContent = "",
            toolCalls = listOf(
                LocalServerChatClient.ToolCall(
                    id = "call_server_99",
                    name = ImageTool.NAME,
                    arguments = """{"prompt":"fluffy orange cat"}""",
                )
            ),
        )
        nativeToolBridge.recordImageToolTurn("fluffy orange cat", "cat_01.png")
        val (contReq, _) = nativeToolBridge.buildTurnRequest("qwen4", "(continue)", 160, false, 0.6f)
        // Expected exact sequence: [User, Assistant(call_server_99), Tool(call_server_99), User("(continue)")]
        assertEquals(4, contReq.messages.size)
        val asst = contReq.messages[1] as LocalServerChatClient.ChatMessage.Assistant
        val tool = contReq.messages[2] as LocalServerChatClient.ChatMessage.Tool
        assertEquals(1, asst.toolCalls.size)
        assertEquals("call_server_99", asst.toolCalls[0].id)
        assertEquals("call_server_99", tool.toolCallId)
        assertTrue(tool.content.contains("cat_01.png"))

        // 2. Non-tool-schema text <tool_call> continuation: replaces trailing assistant message instead of duplicating.
        val textToolBridge = ServerFirstChatBridge()
        val (_, user2) = textToolBridge.buildTurnRequest("qwen4", "Draw a dog", 256, false, 0.6f)
        textToolBridge.commitTurn(
            userMessage = user2,
            assistantContent = """<tool_call>{"name":"generate_image","arguments":{"prompt":"happy dog"}}</tool_call>""",
        )
        textToolBridge.recordImageToolTurn("happy dog", "dog_01.png")
        val (textContReq, _) = textToolBridge.buildTurnRequest("qwen4", "(continue)", 160, false, 0.6f)
        assertEquals(3, textContReq.messages.size) // [User, Assistant(result), User("(continue)")]
        val replacedAsst = textContReq.messages[1] as LocalServerChatClient.ChatMessage.Assistant
        assertTrue(replacedAsst.content.orEmpty().contains("dog_01.png"))

        // 3. Manual /image command (no prior assistant tool call): appends both Assistant + Tool cleanly.
        val manualBridge = ServerFirstChatBridge()
        manualBridge.setToolSchemas("""[{"type":"function","function":{"name":"generate_image","parameters":{"type":"object"}}}]""")
        manualBridge.recordImageToolTurn("starry night", "night.png")
        val (manualNext, _) = manualBridge.buildTurnRequest("qwen4", "What did you draw?", 160, false, 0.6f)
        assertEquals(3, manualNext.messages.size) // [Assistant(call_img_1), Tool(call_img_1), User]
        val mAsst = manualNext.messages[0] as LocalServerChatClient.ChatMessage.Assistant
        val mTool = manualNext.messages[1] as LocalServerChatClient.ChatMessage.Tool
        assertEquals(mAsst.toolCalls[0].id, mTool.toolCallId)
    }

    @Test
    fun isRecoverableClientErrorDistinguishes4xxFrom5xxAndTransportFailures() {
        assertTrue(
            ServerFirstChatBridge.isRecoverableClientError(
                LocalServerChatClient.LocalServerHttpException(400, "exceed_context_size_error")
            )
        )
        assertTrue(
            ServerFirstChatBridge.isRecoverableClientError(
                LocalServerChatClient.LocalServerHttpException(401, "Unauthorized")
            )
        )
        assertFalse(
            ServerFirstChatBridge.isRecoverableClientError(
                LocalServerChatClient.LocalServerHttpException(500, "worker crash")
            )
        )
        assertFalse(
            ServerFirstChatBridge.isRecoverableClientError(
                LocalServerChatClient.LocalServerHttpException(503, "")
            )
        )
        assertFalse(ServerFirstChatBridge.isRecoverableClientError(IOException("broken pipe")))
    }

    @Test
    fun resolveChatMaxTokensPreservesExplicitOverridesAndScalesWithContext() {
        // Explicit callers (benchmarks, title generation) keep their exact cap.
        assertEquals(128, ServerFirstChatBridge.resolveChatMaxTokens(1_048_576, explicitPredictLength = 128))
        assertEquals(160, ServerFirstChatBridge.resolveChatMaxTokens(4_096, explicitPredictLength = 160))
        assertEquals(512, ServerFirstChatBridge.resolveChatMaxTokens(131_072, explicitPredictLength = 512))

        // Interactive chat turns can fill the full active context window (no half-context cap).
        assertEquals(256, ServerFirstChatBridge.resolveChatMaxTokens(128))
        assertEquals(256, ServerFirstChatBridge.resolveChatMaxTokens(256))
        assertEquals(1_024, ServerFirstChatBridge.resolveChatMaxTokens(1_024))
        assertEquals(2_048, ServerFirstChatBridge.resolveChatMaxTokens(2_048))
        assertEquals(4_096, ServerFirstChatBridge.resolveChatMaxTokens(4_096))
        assertEquals(8_192, ServerFirstChatBridge.resolveChatMaxTokens(8_192))
        assertEquals(16_384, ServerFirstChatBridge.resolveChatMaxTokens(16_384))
        assertEquals(32_768, ServerFirstChatBridge.resolveChatMaxTokens(32_768))
        assertEquals(131_072, ServerFirstChatBridge.resolveChatMaxTokens(131_072))
        assertEquals(1_048_576, ServerFirstChatBridge.resolveChatMaxTokens(1_048_576))
        assertEquals(1_048_576, ServerFirstChatBridge.resolveChatMaxTokens(1_048_576, explicitPredictLength = -1))
        assertEquals(LlamaEngine.DEFAULT_PREDICT_LENGTH, ServerFirstChatBridge.resolveChatMaxTokens(0))
    }

    @Test
    fun toPerformanceMetricsDistinguishesOutputTokenLimitFromContextLimit() {
        // 1. Normal EOS stop -> NONE.
        val stopped = LocalServerChatClient.StreamEvent.Completed(
            finishReason = "stop",
            timings = LocalServerChatClient.ServerTimings(promptN = 128, promptMs = 50.0, predictedN = 256, predictedMs = 4000.0),
            usage = LocalServerChatClient.ServerUsage(promptTokens = 128, completionTokens = 256, totalTokens = 384),
        )
        val stoppedMetrics = ServerFirstChatBridge.toPerformanceMetrics(stopped, requestedMaxTokens = 16_384, contextLimit = 1_048_576)
        assertEquals(TruncationReason.NONE, stoppedMetrics.truncationReason)
        assertFalse(stoppedMetrics.truncated)
        assertFalse(stoppedMetrics.contextTruncated)

        // 2. Hit per-turn max_tokens (1024/1024) on 1M context -> OUTPUT_TOKEN_LIMIT, NOT CONTEXT_LIMIT!
        val outputCap1024 = LocalServerChatClient.StreamEvent.Completed(
            finishReason = "length",
            timings = LocalServerChatClient.ServerTimings(promptN = 80, promptMs = 30.0, predictedN = 1024, predictedMs = 25_000.0),
            usage = LocalServerChatClient.ServerUsage(promptTokens = 80, completionTokens = 1024, totalTokens = 1104),
        )
        val outputCapMetrics = ServerFirstChatBridge.toPerformanceMetrics(
            outputCap1024,
            requestedMaxTokens = 1024,
            contextLimit = 1_048_576,
        )
        assertEquals(TruncationReason.OUTPUT_TOKEN_LIMIT, outputCapMetrics.truncationReason)
        assertTrue(outputCapMetrics.truncated)
        assertFalse(outputCapMetrics.contextTruncated)

        // 3. Hit scaled 16384 per-turn cap on 1M context -> OUTPUT_TOKEN_LIMIT.
        val outputCap16k = LocalServerChatClient.StreamEvent.Completed(
            finishReason = "length",
            timings = LocalServerChatClient.ServerTimings(promptN = 500, promptMs = 100.0, predictedN = 16_384, predictedMs = 400_000.0),
            usage = LocalServerChatClient.ServerUsage(promptTokens = 500, completionTokens = 16_384, totalTokens = 16_884),
        )
        val outputCap16kMetrics = ServerFirstChatBridge.toPerformanceMetrics(
            outputCap16k,
            requestedMaxTokens = 16_384,
            contextLimit = 1_048_576,
        )
        assertEquals(TruncationReason.OUTPUT_TOKEN_LIMIT, outputCap16kMetrics.truncationReason)
        assertFalse(outputCap16kMetrics.contextTruncated)

        // 4. Multi-turn cached prompt filling context window (usage.totalTokens >= ctx - 32) -> CONTEXT_LIMIT.
        val trueCtxHit = LocalServerChatClient.StreamEvent.Completed(
            finishReason = "length",
            timings = LocalServerChatClient.ServerTimings(promptN = 40, promptMs = 20.0, predictedN = 250, predictedMs = 6000.0),
            usage = LocalServerChatClient.ServerUsage(promptTokens = 3820, completionTokens = 250, totalTokens = 4070),
        )
        val trueCtxMetrics = ServerFirstChatBridge.toPerformanceMetrics(
            trueCtxHit,
            requestedMaxTokens = 2048,
            contextLimit = 4096,
        )
        assertEquals(TruncationReason.CONTEXT_LIMIT, trueCtxMetrics.truncationReason)
        assertTrue(trueCtxMetrics.truncated)
        assertTrue(trueCtxMetrics.contextTruncated)
        assertEquals(4070, trueCtxMetrics.totalContextTokens)
        assertEquals(4096, trueCtxMetrics.contextLimit)

        // 5. finish_reason="length" stopping well below requestedMaxTokens -> conservative CONTEXT_LIMIT fallback.
        val earlyCtxStop = LocalServerChatClient.StreamEvent.Completed(
            finishReason = "length",
            timings = LocalServerChatClient.ServerTimings(promptN = 100, promptMs = 40.0, predictedN = 200, predictedMs = 5000.0),
        )
        val earlyCtxMetrics = ServerFirstChatBridge.toPerformanceMetrics(
            earlyCtxStop,
            requestedMaxTokens = 16_384,
            contextLimit = 131_072,
        )
        assertEquals(TruncationReason.CONTEXT_LIMIT, earlyCtxMetrics.truncationReason)
        assertTrue(earlyCtxMetrics.contextTruncated)
    }

    @Test
    fun needsContextSizeReloadDetectsDivergentLoadedContext() {
        assertFalse(ServerFirstChatBridge.needsContextSizeReload(false, 4096, 1_048_576))
        assertFalse(ServerFirstChatBridge.needsContextSizeReload(true, null, 1_048_576))
        assertFalse(ServerFirstChatBridge.needsContextSizeReload(true, 0, 1_048_576))
        assertFalse(ServerFirstChatBridge.needsContextSizeReload(true, 1_048_576, 1_048_576))
        assertTrue(ServerFirstChatBridge.needsContextSizeReload(true, 4096, 1_048_576))
        assertTrue(ServerFirstChatBridge.needsContextSizeReload(true, 131_072, 16_384))

        // Native clamped 128K -> 32K on low_vmem (or runtime.json override): must NOT infinite-reload
        // while desired stays at 128K or is explicitly lowered to 32K, and MUST reload if changed to 16K.
        assertFalse(
            ServerFirstChatBridge.needsContextSizeReload(
                isModelReady = true,
                loadedContextSize = 32_768,
                desiredContextSize = 131_072,
                loadedRequestedContextSize = 131_072,
            )
        )
        assertFalse(
            ServerFirstChatBridge.needsContextSizeReload(
                isModelReady = true,
                loadedContextSize = 32_768,
                desiredContextSize = 32_768,
                loadedRequestedContextSize = 131_072,
            )
        )
        assertTrue(
            ServerFirstChatBridge.needsContextSizeReload(
                isModelReady = true,
                loadedContextSize = 32_768,
                desiredContextSize = 16_384,
                loadedRequestedContextSize = 131_072,
            )
        )
        assertFalse(
            ServerFirstChatBridge.needsRuntimeConfigReload(
                isModelReady = true,
                loadedContextSize = 32_768,
                desiredContextSize = 131_072,
                loadedElasticResize = true,
                desiredElasticResize = true,
                loadedMemoryBudgetMb = 10_200,
                desiredMemoryBudgetMb = 10_200,
                loadedRequestedContextSize = 131_072,
            )
        )
    }

    @Test
    fun needsRuntimeConfigReloadDetectsElasticAndBudgetDivergence() {
        // Model not ready or unloaded metadata -> false.
        assertFalse(
            ServerFirstChatBridge.needsRuntimeConfigReload(
                isModelReady = false,
                loadedContextSize = 4096,
                desiredContextSize = 8192,
                loadedElasticResize = true,
                desiredElasticResize = false,
                loadedMemoryBudgetMb = 12400,
                desiredMemoryBudgetMb = 8000,
            )
        )
        assertFalse(
            ServerFirstChatBridge.needsRuntimeConfigReload(
                isModelReady = true,
                loadedContextSize = null,
                desiredContextSize = 4096,
                loadedElasticResize = null,
                desiredElasticResize = true,
                loadedMemoryBudgetMb = null,
                desiredMemoryBudgetMb = 12400,
            )
        )
        // Exact match -> no reload.
        assertFalse(
            ServerFirstChatBridge.needsRuntimeConfigReload(
                isModelReady = true,
                loadedContextSize = 4096,
                desiredContextSize = 4096,
                loadedElasticResize = true,
                desiredElasticResize = true,
                loadedMemoryBudgetMb = 12400,
                desiredMemoryBudgetMb = 12400,
            )
        )
        // Toggling elastic resize triggers reload even if budget happened to match (e.g. 12 GB device).
        assertTrue(
            ServerFirstChatBridge.needsRuntimeConfigReload(
                isModelReady = true,
                loadedContextSize = 4096,
                desiredContextSize = 4096,
                loadedElasticResize = true,
                desiredElasticResize = false,
                loadedMemoryBudgetMb = 8900,
                desiredMemoryBudgetMb = 8900,
            )
        )
        // Changing static memory budget triggers reload.
        assertTrue(
            ServerFirstChatBridge.needsRuntimeConfigReload(
                isModelReady = true,
                loadedContextSize = 4096,
                desiredContextSize = 4096,
                loadedElasticResize = false,
                desiredElasticResize = false,
                loadedMemoryBudgetMb = 10200,
                desiredMemoryBudgetMb = 6000,
            )
        )
    }

    @Test
    fun contextOverflowErrorClassificationAndDetailExtraction() {
        // 1. Pre-prefill HTTP 400 exceed_context_size_error with structured n_prompt_tokens / n_ctx.
        val body400 = """{"error":{"code":400,"message":"request (22410 tokens) exceeds the available context size (16384 tokens), try increasing it","type":"exceed_context_size_error","n_prompt_tokens":22410,"n_ctx":16384}}"""
        val ex400 = LocalServerChatClient.LocalServerHttpException(400, body400)
        assertTrue(ServerFirstChatBridge.isContextOverflowError(ex400))
        assertTrue(ServerFirstChatBridge.isRecoverableClientError(ex400))
        val details400 = ServerFirstChatBridge.parseContextOverflowDetails(ex400)
        assertEquals(22_410, details400?.promptTokens)
        assertEquals(16_384, details400?.contextLimit)

        // 2. Mid-stream context exhaustion even if an older server reports status 500 must still
        //    be classified as recoverable so LlamaEngine stays ModelReady (never wedges subsequent sends).
        val body500Ctx = """{"error":{"code":500,"message":"Context size has been exceeded.","type":"server_error"}}"""
        val ex500Ctx = LocalServerChatClient.LocalServerHttpException(500, body500Ctx)
        assertTrue(ServerFirstChatBridge.isContextOverflowError(ex500Ctx))
        assertTrue(ServerFirstChatBridge.isRecoverableClientError(ex500Ctx))

        // 3. Unrelated 500 server error (including one incidentally mentioning "context size")
        //    must NOT be misclassified as a recoverable context overflow.
        val ex500Other = LocalServerChatClient.LocalServerHttpException(500, "internal worker crash")
        assertFalse(ServerFirstChatBridge.isContextOverflowError(ex500Other))
        assertFalse(ServerFirstChatBridge.isRecoverableClientError(ex500Other))

        val ex500InitCtx = LocalServerChatClient.LocalServerHttpException(500, "failed to initialize context size")
        assertFalse(ServerFirstChatBridge.isContextOverflowError(ex500InitCtx))
        assertFalse(ServerFirstChatBridge.isRecoverableClientError(ex500InitCtx))
    }

    @Test
    fun failedOverflowTurnDoesNotCorruptBridgeHistoryAndContinueSucceeds() {
        val bridge = ServerFirstChatBridge()
        bridge.setSystemPrompt("You are helpful.")

        // Turn 1 succeeds and commits.
        val (_, u1) = bridge.buildTurnRequest(
            modelId = "qwen4-35b-a3b-q2k",
            userText = "Describe this screenshot.",
            maxTokens = 16_384,
            enableThinking = true,
            temperature = 0.6f,
        )
        bridge.commitTurn(u1, "<think>looking</think>It shows a menu.")

        // Turn 2 builds a huge prompt that fails with context overflow (never committed).
        val (hugeReq, _) = bridge.buildTurnRequest(
            modelId = "qwen4-35b-a3b-q2k",
            userText = "A".repeat(90_000) + " 总结",
            maxTokens = 16_384,
            enableThinking = true,
            temperature = 0.6f,
        )
        assertEquals(4, hugeReq.messages.size) // [system, u1, a1, huge]

        // Turn 3 ("继续") immediately after failed Turn 2 must NOT contain the failed huge message.
        val (contReq, u3) = bridge.buildTurnRequest(
            modelId = "qwen4-35b-a3b-q2k",
            userText = "继续",
            maxTokens = 16_384,
            enableThinking = true,
            temperature = 0.6f,
        )
        assertEquals(4, contReq.messages.size) // [system, u1, a1, "继续"]
        val lastUser = contReq.messages.last() as LocalServerChatClient.ChatMessage.User
        assertEquals("继续", lastUser.text)
        bridge.commitTurn(u3, "Sure, continuing.")
        assertTrue(bridge.hasCommittedTurns())
    }

    @Test
    fun conversationStoreToHistoryTurnsSkipsExcludedFailedOverflowTurn() {
        // Covers both zero-token overflow rejection AND mid-stream overflow with non-empty
        // partial AiMessage text: neither the excluded UserMessage nor its paired partial
        // AiMessage may leak into toHistoryTurns() or create consecutive assistant turns.
        val msgs = listOf(
            ChatMessage.UserMessage(id = 1L, text = "Hello"),
            ChatMessage.AiMessage(id = 2L, text = "Hi there"),
            ChatMessage.UserMessage(id = 3L, text = "Huge overflow document", excludeFromHistory = true),
            ChatMessage.AiMessage(id = 4L, text = "", status = "Context limit exceeded"),
            ChatMessage.UserMessage(id = 5L, text = "Mid-stream overflow prompt", excludeFromHistory = true),
            ChatMessage.AiMessage(id = 6L, text = "Partial stale reply before overflow", status = "Context limit exceeded"),
            ChatMessage.UserMessage(id = 7L, text = "继续"),
            ChatMessage.AiMessage(id = 8L, text = "Continuing cleanly."),
        )
        val turns = ConversationStore.toHistoryTurns(msgs)
        assertEquals(4, turns.size)
        assertEquals("user", turns[0].role)
        assertEquals("Hello", turns[0].text)
        assertEquals("assistant", turns[1].role)
        assertEquals("Hi there", turns[1].text)
        assertEquals("user", turns[2].role)
        assertEquals("继续", turns[2].text)
        assertEquals("assistant", turns[3].role)
        assertEquals("Continuing cleanly.", turns[3].text)
    }

    @Test
    fun streamChunkFormatterEmitsStructuredToolCallsEvenWhenProseMentionsToolCallTag() {
        val formatter = ServerFirstChatBridge.StreamChunkFormatter()
        formatter.onContentDelta("Note: do not print literal <tool_call> prose; calling search now.")
        val tc = LocalServerChatClient.ToolCall(
            id = "call_ws_1",
            name = "web_search",
            arguments = """{"query":"kotlin 2.1"}""",
        )
        val tail = formatter.onCompleted(listOf(tc))
        assertTrue("Structured tool call must NOT be suppressed by literal prose mention", tail.contains("\"web_search\""))

        // Conversely, when rawContent ALREADY contains a valid parsed <tool_call>, do NOT duplicate it.
        val dedupFormatter = ServerFirstChatBridge.StreamChunkFormatter()
        dedupFormatter.onContentDelta("""<tool_call>{"name":"web_search","arguments":{"query":"kotlin 2.1"}}</tool_call>""")
        val dedupTail = dedupFormatter.onCompleted(listOf(tc))
        assertEquals("", dedupTail)
    }

    @Test
    fun multiRoundNativeToolFollowUpPreservesByteIdenticalKvPrefixAndPropagatesToolChoiceNone() {
        val toolSchemas = com.mobiinfer.demo.tools.AgentToolsProtocol.composeToolSchemasJson(
            imageToolEnabled = false,
            webFetchEnabled = true,
            webSearchEnabled = true,
        )
        val bridge = ServerFirstChatBridge()
        bridge.setSystemPrompt("You are MobiInfer with web tools.")
        bridge.setToolSchemas(toolSchemas)

        // Round 0: initial user turn -> model emits reasoning + native tool_calls.
        val (req0, user0) = bridge.buildTurnRequest(
            modelId = "qwen4-35b-a3b-q2k",
            userText = "Find the latest Kotlin release notes and summarize them.",
            maxTokens = 512,
            enableThinking = true,
            temperature = 0.0f,
        )
        val json0 = LocalServerChatClient.serializeChatRequest(req0)
        assertNull(req0.toolChoice)

        val formatter0 = ServerFirstChatBridge.StreamChunkFormatter()
        val streamed0 = buildString {
            append(formatter0.onReasoningDelta("I should search for Kotlin release notes first."))
            val serverTc0 = LocalServerChatClient.ToolCall(
                id = "chatcmpl-tool-01",
                name = "web_search",
                arguments = """{"query":"Kotlin latest release notes"}""",
            )
            append(formatter0.onCompleted(listOf(serverTc0)))
            bridge.commitTurn(
                userMessage = user0,
                assistantContent = formatter0.accumulatedContent(),
                toolCalls = listOf(serverTc0),
                reasoningContent = formatter0.accumulatedReasoning(),
            )
        }

        // Verify formatted <tool_call> tag preserves the server call id end-to-end through AgentToolsProtocol.
        val parsedCalls0 = com.mobiinfer.demo.tools.AgentToolsProtocol.parseAgentToolCalls(streamed0, roundIndex = 0)
        assertEquals(1, parsedCalls0.size)
        assertEquals("chatcmpl-tool-01", parsedCalls0[0].callId)
        assertEquals("web_search", parsedCalls0[0].toolName)

        // Round 1: structured role="tool" follow-up (not yet capped -> toolChoice == null).
        val searchEnvelope = com.mobiinfer.demo.tools.UntrustedContentEnvelope.wrap(
            source = "web_search:exa",
            rawContent = "1. Kotlin Release Notes\nURL: https://kotlinlang.org/docs/releases.html\nSnippet: New compiler improvements.",
            nonce = "11112222333344445555666677778888",
        )
        val (req1, toolMsgs1) = bridge.buildToolFollowUpRequest(
            modelId = "qwen4-35b-a3b-q2k",
            results = listOf(
                com.mobiinfer.demo.tools.ToolExecutionResult(
                    callId = parsedCalls0[0].callId,
                    toolName = "web_search",
                    content = searchEnvelope,
                    isError = false,
                    taintsTurn = true,
                )
            ),
            forceFinalSynthesis = false,
            maxTokens = 512,
            enableThinking = true,
            temperature = 0.0f,
        )
        assertNull(req1.toolChoice)
        assertEquals(toolSchemas, req1.toolsRawJson)
        assertEquals(4, req1.messages.size) // [System, User, Assistant(tool_calls), Tool]
        val req1Tool = req1.messages[3] as LocalServerChatClient.ChatMessage.Tool
        assertEquals("tool", req1Tool.role)
        assertEquals("chatcmpl-tool-01", req1Tool.toolCallId)
        assertEquals("web_search", req1Tool.name)
        assertEquals(searchEnvelope, req1Tool.content)
        assertFalse("Native role=tool content must not double-wrap <tool_response>", req1Tool.content.contains("<tool_response"))

        val json1 = LocalServerChatClient.serializeChatRequest(req1)
        val prefix0 = json0.substringAfter("\"messages\":[").substringBefore("],\"max_tokens\"")
        val prefix1 = json1.substringAfter("\"messages\":[").substringBefore("],\"max_tokens\"")
        assertTrue("Round 1 must preserve byte-identical Round 0 messages prefix", prefix1.startsWith(prefix0))

        // Model chains a second tool call (fetch_url) in Round 1.
        val serverTc1 = LocalServerChatClient.ToolCall(
            id = "chatcmpl-tool-02",
            name = "fetch_url",
            arguments = """{"url":"https://kotlinlang.org/docs/releases.html"}""",
        )
        bridge.commitToolFollowUpTurn(
            toolMessages = toolMsgs1,
            assistantContent = "",
            toolCalls = listOf(serverTc1),
            reasoningContent = "Now fetch the release page.",
        )

        // Round 2: max rounds reached -> forceFinalSynthesis = true -> toolChoice = "none" while tools stay intact!
        val fetchEnvelope = com.mobiinfer.demo.tools.UntrustedContentEnvelope.wrap(
            source = "web_fetch:kotlinlang.org",
            rawContent = "Kotlin 2.1 introduces faster K2 compilation and multiplatform tooling.",
            nonce = "88887777666655554444333322221111",
        )
        val (req2, toolMsgs2) = bridge.buildToolFollowUpRequest(
            modelId = "qwen4-35b-a3b-q2k",
            results = listOf(
                com.mobiinfer.demo.tools.ToolExecutionResult(
                    callId = "fallback_id_reconciled_by_bridge",
                    toolName = "fetch_url",
                    content = fetchEnvelope,
                    isError = false,
                    taintsTurn = true,
                )
            ),
            forceFinalSynthesis = true,
            maxTokens = 512,
            enableThinking = true,
            temperature = 0.0f,
        )
        assertEquals("none", req2.toolChoice)
        assertEquals(toolSchemas, req2.toolsRawJson)
        assertEquals(6, req2.messages.size) // [System, User, Asst1, Tool1, Asst2, Tool2]
        val req2Tool = req2.messages[5] as LocalServerChatClient.ChatMessage.Tool
        assertEquals("chatcmpl-tool-02", req2Tool.toolCallId)
        assertTrue(req2Tool.content.startsWith(fetchEnvelope))
        assertTrue(req2Tool.content.contains(ServerFirstChatBridge.FINAL_SYNTHESIS_TOOL_NOTICE))

        val json2 = LocalServerChatClient.serializeChatRequest(req2)
        val prefix2 = json2.substringAfter("\"messages\":[").substringBefore("],\"max_tokens\"")
        assertTrue(
            "Round 2 messages[] must start with byte-identical Round 1 messages[] (zero prior-turn rewrite)",
            prefix2.startsWith(prefix1),
        )
        assertTrue(json2.contains("\"tool_choice\":\"none\""))
        assertTrue(json2.contains("\"tools\":$toolSchemas"))

        // Commit final synthesized answer and verify subsequent User Turn 2 preserves the entire multi-tool prefix.
        bridge.commitToolFollowUpTurn(
            toolMessages = toolMsgs2,
            assistantContent = "<think>\nsynthesizing\n</think>\nKotlin 2.1 delivers faster K2 compilation.",
        )
        val (nextUserReq, _) = bridge.buildTurnRequest(
            modelId = "qwen4-35b-a3b-q2k",
            userText = "Thanks! Any breaking changes?",
            maxTokens = 512,
            enableThinking = true,
            temperature = 0.0f,
        )
        assertNull("Normal user turn after forceFinalSynthesis must reset toolChoice to null", nextUserReq.toolChoice)
        val nextUserJson = LocalServerChatClient.serializeChatRequest(nextUserReq)
        val nextUserPrefix = nextUserJson.substringAfter("\"messages\":[").substringBefore("],\"max_tokens\"")
        assertTrue(
            "Subsequent user turn must preserve byte-identical multi-tool history prefix",
            nextUserPrefix.startsWith(prefix2),
        )
    }

    @Test
    fun rejectedToolSynthesisKeepsCompletedResultsAndDropsIncompleteNativeBatch() {
        val bridge = ServerFirstChatBridge()
        val (_, firstUser) = bridge.buildTurnRequest("qwen4", "Search A", 256, false, 0.0f)
        val call = LocalServerChatClient.ToolCall("call_a", "web_search", """{"query":"A"}""")
        bridge.commitTurn(firstUser, "", toolCalls = listOf(call))

        val observation = LocalServerChatClient.ChatMessage.Tool("call_a", "Result A", "web_search")
        bridge.recoverToolFollowUp(listOf(observation), "")
        val (next, _) = bridge.buildTurnRequest("qwen4", "What did it find?", 256, false, 0.0f)
        assertEquals(observation, next.messages.filterIsInstance<LocalServerChatClient.ChatMessage.Tool>().single())

        val incomplete = ServerFirstChatBridge()
        val (_, pendingUser) = incomplete.buildTurnRequest("qwen4", "Search A", 256, false, 0.0f)
        incomplete.commitTurn(pendingUser, "", toolCalls = listOf(call))
        val (retry, _) = incomplete.buildTurnRequest("qwen4", "Try again", 256, false, 0.0f)
        assertTrue(retry.messages.filterIsInstance<LocalServerChatClient.ChatMessage.Assistant>().all { it.toolCalls.isEmpty() })
    }

    @Test
    fun exportAndRestoreTurnsRoundTripsMultiToolHistoryAndLegacyNativeSyncSafely() {
        val toolSchemas = com.mobiinfer.demo.tools.AgentToolsProtocol.composeToolSchemasJson(
            imageToolEnabled = false,
            webFetchEnabled = true,
            webSearchEnabled = true,
        )
        val bridge = ServerFirstChatBridge()
        bridge.setSystemPrompt("System instructions")
        bridge.setToolSchemas(toolSchemas)

        val (_, u1) = bridge.buildTurnRequest("qwen4", "Search A and B", 256, false, 0.0f)
        val parallelCalls = listOf(
            LocalServerChatClient.ToolCall(id = "call_a", name = "web_search", arguments = """{"query":"A"}"""),
            LocalServerChatClient.ToolCall(id = "call_b", name = "web_search", arguments = """{"query":"B"}"""),
        )
        bridge.commitTurn(u1, "", toolCalls = parallelCalls, reasoningContent = "Search both topics")

        val (_, toolMsgs) = bridge.buildToolFollowUpRequest(
            modelId = "qwen4",
            results = listOf(
                com.mobiinfer.demo.tools.ToolExecutionResult("call_b", "web_search", "<untrusted_data source=\"web_search:exa\" nonce=\"77776666555544443333222211110000\">Result B</untrusted_data>"),
                com.mobiinfer.demo.tools.ToolExecutionResult("call_a", "web_search", "<untrusted_data source=\"web_search:exa\" nonce=\"00001111222233334444555566667777\">Result A</untrusted_data>"),
            ),
            forceFinalSynthesis = false,
            maxTokens = 256,
            enableThinking = false,
            temperature = 0.0f,
        )
        bridge.commitToolFollowUpTurn(toolMsgs, "Combined A and B summary.")

        // 1. Export -> prepareHistoryRestorePayload -> restoreTurns into a fresh bridge.
        val exported = bridge.exportHistoryTurns(includeSystem = true)
        assertEquals(listOf("system", "user", "assistant", "tool", "tool", "assistant"), exported.map { it.role })

        val payload = LlamaEngineRuntimeHelpers.prepareHistoryRestorePayload(
            turns = exported,
            readUriBytes = { null },
        )
        // Native JNI roles map "tool" -> "user" with <tool_response> so DenseSession::generic_restore stays compatible.
        assertEquals(listOf("system", "user", "assistant", "user", "user", "assistant"), payload.roles.toList())
        assertTrue(payload.texts[3].startsWith("<tool_response"))
        assertTrue(payload.texts[4].startsWith("<tool_response"))

        val restoredBridge = ServerFirstChatBridge()
        restoredBridge.setToolSchemas(toolSchemas)
        restoredBridge.restoreTurns(payload.bridgeRestore)
        assertEquals("System instructions", restoredBridge.getSystemPrompt())

        val restoredMsgs = restoredBridge.snapshotMessages()
        assertEquals(5, restoredMsgs.size)
        assertTrue(restoredMsgs[0] is LocalServerChatClient.ChatMessage.User)
        val restoredAsstCalls = (restoredMsgs[1] as LocalServerChatClient.ChatMessage.Assistant).toolCalls
        assertEquals(listOf("call_a", "call_b"), restoredAsstCalls.map { it.id })
        assertEquals("Search both topics", (restoredMsgs[1] as LocalServerChatClient.ChatMessage.Assistant).reasoningContent)
        val restoredToolA = restoredMsgs[3] as LocalServerChatClient.ChatMessage.Tool
        val restoredToolB = restoredMsgs[2] as LocalServerChatClient.ChatMessage.Tool
        assertEquals("call_a", restoredToolA.toolCallId)
        assertEquals("web_search", restoredToolA.name)
        assertEquals("call_b", restoredToolB.toolCallId)
        assertEquals("web_search", restoredToolB.name)
        assertEquals("Combined A and B summary.", (restoredMsgs[4] as LocalServerChatClient.ChatMessage.Assistant).content)

        // 2. snapshotTextTurnsForNativeSync merges consecutive Tool messages into one alternating "user" turn.
        val nativeSyncTurns = restoredBridge.snapshotTextTurnsForNativeSync()
        assertEquals(listOf("system", "user", "assistant", "user", "assistant"), nativeSyncTurns.map { it.first })
        assertTrue(nativeSyncTurns[2].second.startsWith("<think>Search both topics</think>\n<tool_call>"))
        assertTrue(nativeSyncTurns[3].second.contains("Result A"))
        assertTrue(nativeSyncTurns[3].second.contains("Result B"))
    }

    @Test
    fun loopbackSseEndToEndMultiRoundNativeToolFollowUpAndForcedFinalSynthesis() {
        val capturedBodies = java.util.Collections.synchronizedList(ArrayList<String>())
        val executor = Executors.newCachedThreadPool { r ->
            Thread(r, "test-bridge-tool-e2e").apply { isDaemon = true }
        }
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.executor = executor
        server.createContext("/v1/chat/completions") { exchange ->
            val reqText = exchange.requestBody.readBytes().toString(StandardCharsets.UTF_8)
            capturedBodies.add(reqText)
            val turnIdx = capturedBodies.size
            exchange.responseHeaders.add("Content-Type", "text/event-stream; charset=utf-8")
            exchange.sendResponseHeaders(200, 0)
            exchange.responseBody.use { out ->
                val sse = when (turnIdx) {
                    1 -> buildString {
                        append("data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"reasoning_content\":\"Need web search.\"}}]}\n\n")
                        append("data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_live_1\",\"type\":\"function\",\"function\":{\"name\":\"web_search\",\"arguments\":\"{\\\"query\\\":\\\"qwen4\\\"}\"}}]}}]}\n\n")
                        append("data: {\"choices\":[{\"finish_reason\":\"tool_calls\",\"index\":0,\"delta\":{}}]}\n\n")
                        append("data: [DONE]\n\n")
                    }
                    else -> buildString {
                        append("data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"reasoning_content\":\"Synthesizing final reply.\"}}]}\n\n")
                        append("data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"content\":\"Qwen4 uses native tool role.\"}}]}\n\n")
                        append("data: {\"choices\":[{\"finish_reason\":\"stop\",\"index\":0,\"delta\":{}}]}\n\n")
                        append("data: [DONE]\n\n")
                    }
                }
                out.write(sse.toByteArray(StandardCharsets.UTF_8))
                out.flush()
            }
        }
        server.start()
        try {
            runBlocking {
                val schemas = com.mobiinfer.demo.tools.AgentToolsProtocol.composeToolSchemasJson(
                    imageToolEnabled = false,
                    webFetchEnabled = false,
                    webSearchEnabled = true,
                )
                val bridge = ServerFirstChatBridge()
                bridge.setSystemPrompt("Be accurate.")
                bridge.setToolSchemas(schemas)

                // Round 0 over loopback SSE -> returns tool_calls.
                val (req0, user0) = bridge.buildTurnRequest("qwen4-35b-a3b-q2k", "How does Qwen4 format tool replies?", 256, true, 0.0f)
                val fmt0 = ServerFirstChatBridge.StreamChunkFormatter()
                val raw0 = StringBuilder()
                val done0 = LocalServerChatClient.streamChatCompletion(server.address.port, "tok-tool-e2e", req0) { ev ->
                    when (ev) {
                        is LocalServerChatClient.StreamEvent.ReasoningDelta -> raw0.append(fmt0.onReasoningDelta(ev.text))
                        is LocalServerChatClient.StreamEvent.ContentDelta -> raw0.append(fmt0.onContentDelta(ev.text))
                        is LocalServerChatClient.StreamEvent.Completed -> raw0.append(fmt0.onCompleted(ev.toolCalls))
                        else -> Unit
                    }
                }
                val comp0 = ReplyCompletion().apply { record(done0, fmt0) }
                assertFalse("Tool-call round must not mark reply complete", comp0.confirmed)
                bridge.commitTurn(user0, fmt0.accumulatedContent(), done0.toolCalls, fmt0.accumulatedReasoning())

                val parsedCalls = com.mobiinfer.demo.tools.AgentToolsProtocol.parseAgentToolCalls(raw0.toString(), roundIndex = 0)
                assertEquals(1, parsedCalls.size)
                assertEquals("call_live_1", parsedCalls[0].callId)

                // Round 1 over loopback SSE with native role="tool" + forceFinalSynthesis=true -> tool_choice="none".
                val toolPayload = com.mobiinfer.demo.tools.UntrustedContentEnvelope.wrap(
                    source = "web_search:exa",
                    rawContent = "1. Qwen4 Template\nURL: https://example.org/qwen4\nSnippet: Uses <|im_start|>tool.",
                    nonce = "abcdef0123456789abcdef0123456789",
                )
                val (req1, toolMsgs1) = bridge.buildToolFollowUpRequest(
                    modelId = "qwen4-35b-a3b-q2k",
                    results = listOf(
                        com.mobiinfer.demo.tools.ToolExecutionResult(
                            callId = parsedCalls[0].callId,
                            toolName = "web_search",
                            content = toolPayload,
                            taintsTurn = true,
                        )
                    ),
                    forceFinalSynthesis = true,
                    maxTokens = 256,
                    enableThinking = true,
                    temperature = 0.0f,
                )
                val fmt1 = ServerFirstChatBridge.StreamChunkFormatter()
                val raw1 = StringBuilder()
                val done1 = LocalServerChatClient.streamChatCompletion(server.address.port, "tok-tool-e2e", req1) { ev ->
                    when (ev) {
                        is LocalServerChatClient.StreamEvent.ReasoningDelta -> raw1.append(fmt1.onReasoningDelta(ev.text))
                        is LocalServerChatClient.StreamEvent.ContentDelta -> raw1.append(fmt1.onContentDelta(ev.text))
                        is LocalServerChatClient.StreamEvent.Completed -> raw1.append(fmt1.onCompleted(ev.toolCalls))
                        else -> Unit
                    }
                }
                val comp1 = ReplyCompletion().apply { record(done1, fmt1) }
                assertTrue("Final stop round without unresolved tool calls must confirm ReplyCompletion", comp1.confirmed)
                bridge.commitToolFollowUpTurn(toolMsgs1, fmt1.accumulatedContent(), done1.toolCalls, fmt1.accumulatedReasoning())

                assertEquals(2, capturedBodies.size)
                val wire1 = LocalServerChatClient.MinimalJson.parse(capturedBodies[1]) as Map<*, *>
                assertEquals("none", wire1["tool_choice"])
                assertNotNull(wire1["tools"])
                val wireMsgs = wire1["messages"] as List<*>
                assertEquals(4, wireMsgs.size)
                val wireAsst = wireMsgs[2] as Map<*, *>
                assertEquals("Need web search.", wireAsst["reasoning_content"])
                val wireTool = wireMsgs[3] as Map<*, *>
                assertEquals("tool", wireTool["role"])
                assertEquals("call_live_1", wireTool["tool_call_id"])
                assertEquals("web_search", wireTool["name"])
            }
        } finally {
            server.stop(0)
            executor.shutdownNow()
        }
    }
}
