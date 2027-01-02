package com.mobiinfer.demo

import com.mobiinfer.demo.imagegen.ImageTool
import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.async
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.BufferedReader
import java.io.IOException
import java.io.StringReader
import java.net.InetSocketAddress
import java.nio.charset.StandardCharsets
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import kotlin.coroutines.CoroutineContext

class LocalServerChatClientTest {

    private fun withLoopbackServer(
        configure: (HttpServer) -> Unit,
        block: suspend CoroutineScope.(port: Int) -> Unit,
    ) {
        val executor = Executors.newCachedThreadPool { r ->
            Thread(r, "test-loopback-http").apply { isDaemon = true }
        }
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.executor = executor
        configure(server)
        server.start()
        try {
            runBlocking {
                block(server.address.port)
            }
        } finally {
            server.stop(0)
            executor.shutdownNow()
        }
    }

    @Test
    fun largeMultimodalRequestMatchesOriginalJsonOverLoopback() {
        // Reuse inputs so a 40 MiB wire body fits even in a 64 MiB test JVM.
        val imageBlock = "A+/B".repeat(2048)
        val uri = "data:image/jpeg;base64," + imageBlock.repeat(256)
        val textBlock = "z".repeat(8192)
        val text = "报告\n\"🧪\\" + textBlock.repeat(128)
        val turn = LocalServerChatClient.ChatMessage.User(text, listOf(uri, uri))
        val request = LocalServerChatClient.ChatCompletionRequest(
            model = "m",
            messages = List(8) { turn },
            includeUsage = false,
            mobiProgress = false,
        )
        val result = AtomicReference<Throwable?>()
        withLoopbackServer(
            configure = { server ->
                server.createContext("/v1/chat/completions") { exchange ->
                    try {
                        assertNull(exchange.requestHeaders.getFirst("Transfer-Encoding"))
                        val length = exchange.requestHeaders.getFirst("Content-Length").toInt()
                        var received = 0
                        exchange.requestBody.use { input ->
                            fun expect(value: String) {
                                val bytes = value.toByteArray()
                                assertArrayEquals(bytes, input.readNBytes(bytes.size))
                                received += bytes.size
                            }
                            expect("""{"model":"m","stream":true,"messages":[""")
                            repeat(8) { i ->
                                if (i != 0) expect(",")
                                expect("""{"role":"user","content":[""")
                                repeat(2) {
                                    expect("""{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,""")
                                    repeat(256) { expect(imageBlock) }
                                    expect(""""}},""")
                                }
                                expect("""{"type":"text","text":"报告\n\"🧪\\""")
                                repeat(128) { expect(textBlock) }
                                expect(""""}]}""")
                            }
                            expect("]}")
                            assertEquals(-1, input.read())
                        }
                        assertEquals(length, received)
                    } catch (failure: Throwable) {
                        result.set(failure)
                    }
                    val response = "data: [DONE]\n\n".toByteArray()
                    exchange.sendResponseHeaders(200, response.size.toLong())
                    exchange.responseBody.use { it.write(response) }
                }
            }
        ) { port ->
            val events = mutableListOf<LocalServerChatClient.StreamEvent>()
            val completed = LocalServerChatClient.streamChatCompletion(port, "token", request) { events.add(it) }
            result.get()?.let { throw it }
            assertEquals(completed, events.single())
        }
    }

    @Test
    fun disconnectedUploadDoesNotReplayOrDeliverStaleEvents() {
        val attempts = AtomicInteger()
        val prompt = LocalServerChatClient.ChatMessage.User("x".repeat(1024 * 1024))
        val request = LocalServerChatClient.ChatCompletionRequest("m", List(8) { prompt })
        withLoopbackServer(
            configure = { server ->
                server.createContext("/v1/chat/completions") { exchange ->
                    if (attempts.incrementAndGet() == 1) {
                        exchange.requestBody.readNBytes(64)
                        exchange.close()
                    } else {
                        exchange.requestBody.use { it.readBytes() }
                        val response = "data: [DONE]\n\n".toByteArray()
                        exchange.sendResponseHeaders(200, response.size.toLong())
                        exchange.responseBody.use { it.write(response) }
                    }
                }
            }
        ) { port ->
            try {
                LocalServerChatClient.streamChatCompletion(port, "token", request) { fail("Unexpected $it") }
                fail("Expected a failed POST")
            } catch (e: IOException) {
                assertFalse(e is LocalServerChatClient.LocalServerHttpException)
            }
            assertEquals(1, attempts.get())
            val events = mutableListOf<LocalServerChatClient.StreamEvent>()
            val retry = request.copy(messages = emptyList())
            val completed = LocalServerChatClient.streamChatCompletion(port, "token", retry) { events.add(it) }
            assertEquals(completed, events.single())
            assertEquals(2, attempts.get())
        }
    }

    @Test
    fun buildLoopbackUrlStrictlyEnforcesLoopbackHostAndValidPort() {
        val valid = LocalServerChatClient.buildLoopbackUrl("127.0.0.1", 8080, "/v1/chat/completions")
        assertEquals("http://127.0.0.1:8080/v1/chat/completions", valid.toString())

        val rejectedHosts = listOf(
            "0.0.0.0",
            "localhost",
            "203.0.113.10",
            "example.com",
            "[::1]",
            "127.0.0.1@example.com",
            "",
        )
        for (badHost in rejectedHosts) {
            try {
                LocalServerChatClient.buildLoopbackUrl(badHost, 8080, "/v1/status")
                fail("Expected IllegalArgumentException for non-loopback host '$badHost'")
            } catch (_: IllegalArgumentException) {
                // expected fail-closed rejection
            }
        }

        for (badPort in listOf(0, 80, 1023, 65536, -1)) {
            try {
                LocalServerChatClient.buildLoopbackUrl("127.0.0.1", badPort, "/v1/status")
                fail("Expected IllegalArgumentException for port $badPort")
            } catch (_: IllegalArgumentException) {
                // expected
            }
        }
    }

    @Test
    fun serializeChatRequestIsDeterministicAcrossTurnsAndSupportsMultimodalToolsAndSampling() {
        val toolSchema = """[{"type":"function","function":{"name":"generate_image","parameters":{"type":"object","properties":{"prompt":{"type":"string"}}}}}]"""
        val turn1Messages = listOf(
            LocalServerChatClient.ChatMessage.System("You are concise."),
            LocalServerChatClient.ChatMessage.User(
                text = "Describe this picture",
                imageDataUris = listOf("data:image/jpeg;base64,/9j/4AAQSkZJRg=="),
            ),
        )
        val req1 = LocalServerChatClient.ChatCompletionRequest(
            model = "qwen4-35b-a3b-q2k",
            messages = turn1Messages,
            maxTokens = 512,
            enableThinking = true,
            toolsRawJson = toolSchema,
            sampling = LocalServerChatClient.SamplingOptions(
                temperature = 0.0f,
                topK = 1,
                topP = 1.0f,
                repeatPenalty = 1.0f,
                seed = 42L,
            ),
        )
        val json1a = LocalServerChatClient.serializeChatRequest(req1)
        val json1b = LocalServerChatClient.serializeChatRequest(req1)
        assertEquals("Serialization must be 100% deterministic", json1a, json1b)

        // Verify Turn 2 preserves the exact Turn 1 prefix inside messages[] for KV reuse.
        val req2 = req1.copy(
            messages = turn1Messages + listOf(
                LocalServerChatClient.ChatMessage.Assistant(
                    content = null,
                    toolCalls = listOf(
                        LocalServerChatClient.ToolCall(
                            id = "call_0",
                            name = "generate_image",
                            arguments = """{"prompt":"sunset"}""",
                        )
                    ),
                ),
                LocalServerChatClient.ChatMessage.Tool(
                    toolCallId = "call_0",
                    name = "generate_image",
                    content = """{"status":"ok"}""",
                ),
                LocalServerChatClient.ChatMessage.User("Now summarize in one sentence."),
            ),
            sampling = LocalServerChatClient.SamplingOptions(
                temperature = 0.6f,
                topK = 40,
                topP = 0.95f,
                repeatPenalty = 1.1f,
            ),
        )
        val json2 = LocalServerChatClient.serializeChatRequest(req2)

        val msgPrefix1 = json1a.substringAfter("\"messages\":[").substringBefore("],\"max_tokens\"")
        val msgPrefix2 = json2.substringAfter("\"messages\":[").substringBefore("],\"max_tokens\"")
        assertTrue("Turn 2 messages must start with byte-identical Turn 1 prefix", msgPrefix2.startsWith(msgPrefix1))

        // Verify parsed structure for both greedy (0.0) and interactive (0.6).
        val parsed1 = LocalServerChatClient.MinimalJson.parse(json1a) as Map<*, *>
        assertEquals(true, parsed1["stream"])
        assertEquals(true, parsed1["mobi_progress"])
        assertEquals(0.0, (parsed1["temperature"] as Number).toDouble(), 1e-6)
        assertEquals(1L, parsed1["top_k"])
        assertEquals(42L, parsed1["seed"])
        val kwargs1 = parsed1["chat_template_kwargs"] as Map<*, *>
        assertEquals(true, kwargs1["enable_thinking"])
        val msgs1 = parsed1["messages"] as List<*>
        val user1 = msgs1[1] as Map<*, *>
        val parts1 = user1["content"] as List<*>
        assertEquals("image_url", (parts1[0] as Map<*, *>)["type"])
        assertEquals("text", (parts1[1] as Map<*, *>)["type"])

        val parsed2 = LocalServerChatClient.MinimalJson.parse(json2) as Map<*, *>
        assertEquals(0.6, (parsed2["temperature"] as Number).toDouble(), 1e-6)
        assertEquals(40L, parsed2["top_k"])
        assertEquals(0.95, (parsed2["top_p"] as Number).toDouble(), 1e-6)
        assertEquals(1.1, (parsed2["repeat_penalty"] as Number).toDouble(), 1e-6)
        assertNull(parsed2["seed"])
    }

    @Test
    fun lateReasoningNeverBecomesShareableEvenAfterAnExplicitStop() = runBlocking {
        suspend fun reply(vararg deltas: String, finish: String = "stop"): ChatMessage.AiMessage {
            val wire = deltas.joinToString("") { "data: {\"choices\":[{\"delta\":{$it}}]}\n\n" } +
                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"$finish\"}]}\n\ndata: [DONE]\n\n"
            val formatter = ServerFirstChatBridge.StreamChunkFormatter()
            val text = StringBuilder()
            val event = LocalServerChatClient.parseSseStream(wire.reader().buffered()) { part ->
                when (part) {
                    is LocalServerChatClient.StreamEvent.ReasoningDelta -> text.append(formatter.onReasoningDelta(part.text))
                    is LocalServerChatClient.StreamEvent.ContentDelta -> text.append(formatter.onContentDelta(part.text))
                    is LocalServerChatClient.StreamEvent.Completed -> text.append(formatter.onCompleted(part.toolCalls))
                    else -> Unit
                }
            }
            val completion = ReplyCompletion().apply { record(event, formatter) }
            return ChatMessage.AiMessage(1, text.toString(), replyComplete = completion.confirmed)
        }

        val early = """"reasoning_content":"first""""
        val commentary = """"content":"commentary""""
        val late = """"reasoning_content":"private-late""""
        val answer = """"content":"answer""""
        // GPT-OSS can alternate analysis, commentary, analysis and final.
        val mixed = reply(early, commentary, late, answer)
        assertEquals("<think>\nfirst\n</think>\ncommentaryprivate-lateanswer", mixed.text)
        assertNull(ReplyMarkdown.extract(mixed))
        assertFalse(ConversationStore.messagesJson(listOf(mixed)).getJSONObject(0).has("replyComplete"))
        assertNull(ReplyMarkdown.extract(reply(commentary, late, answer)))
        assertNull(ReplyMarkdown.extract(reply(early, commentary, "$late,$answer")))
        // Within one delta the parser delivers reasoning before content.
        assertEquals("answer", ReplyMarkdown.extract(reply("$early,$answer")))
        assertEquals("answer", ReplyMarkdown.extract(reply("$answer,$early")))
        assertEquals("answer", ReplyMarkdown.extract(reply(early, late, answer)))
        val tool = """"tool_calls":[{"index":0,"function":{"name":"fn","arguments":"{}"}}]"""
        assertNull(ReplyMarkdown.extract(reply(early, tool, finish = "tool_calls")))
        assertEquals("answer", ReplyMarkdown.extract(reply(early, answer)))
    }

    @Test
    fun onlyAnExplicitStopWithoutUnresolvedCallsCompletesTheCurrentReply() {
        // The legacy JNI done flag lacks a stop reason.
        assertFalse(ReplyCompletion().confirmed)
        for (outcome in listOf("eof", "done", "length", "unknown", "tool_calls", "stop-with-call", "stop")) {
            val body = buildString {
                append("data: " + """{"choices":[{"delta":{"content":"reply"}}]}""" + "\n\n")
                if (outcome == "stop-with-call") {
                    append("data: " + """{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"fn","arguments":"{}"}}]}}]}""" + "\n\n")
                }
                if (outcome != "eof" && outcome != "done") {
                    val reason = if (outcome == "stop-with-call") "stop" else outcome
                    append("data: " + """{"choices":[{"delta":{},"finish_reason":"$reason"}]}""" + "\n\n")
                }
                if (outcome != "eof") append("data: [DONE]\n\n")
            }
            withLoopbackServer(
                configure = { server ->
                    server.createContext("/v1/chat/completions") { exchange ->
                        exchange.requestBody.use { it.readBytes() }
                        exchange.responseHeaders.add("Content-Type", "text/event-stream")
                        exchange.sendResponseHeaders(200, 0)
                        exchange.responseBody.use { it.write(body.toByteArray()) }
                    }
                },
            ) { port ->
                val visible = StringBuilder()
                val formatter = ServerFirstChatBridge.StreamChunkFormatter()
                val event = LocalServerChatClient.streamChatCompletion(
                    port = port,
                    internalToken = "test-loopback",
                    request = LocalServerChatClient.ChatCompletionRequest(
                        model = "test",
                        messages = listOf(LocalServerChatClient.ChatMessage.User("test")),
                        sampling = LocalServerChatClient.SamplingOptions(temperature = 0.6f),
                    ),
                ) { if (it is LocalServerChatClient.StreamEvent.ContentDelta) visible.append(formatter.onContentDelta(it.text)) }
                assertEquals("reply", visible.toString())
                if (outcome == "eof" || outcome == "done") {
                    assertNull(event.finishReason)
                    assertEquals(TruncationReason.NONE, ServerFirstChatBridge.toPerformanceMetrics(event).truncationReason)
                }
                val completion = ReplyCompletion().apply { record(event, formatter) }
                val row = ChatMessage.AiMessage(1, visible.toString(), replyComplete = completion.confirmed)
                assertEquals(outcome, if (outcome == "stop") "reply" else null, ReplyMarkdown.extract(row))
                assertFalse(ReplyCompletion().confirmed)
            }
        }
    }

    @Test
    fun streamChatCompletionSendsAuthHeadersAndParsesProgressReasoningContentToolCallsUtf8AndTimings() {
        val capturedAuth = AtomicReference<String?>()
        val capturedClient = AtomicReference<String?>()
        val capturedBody = AtomicReference<String?>()
        val token = "loopback-internal-session-token-9f8e7d"

        withLoopbackServer(
            configure = { server ->
                server.createContext("/v1/chat/completions") { exchange ->
                    capturedAuth.set(exchange.requestHeaders.getFirst("Authorization"))
                    capturedClient.set(exchange.requestHeaders.getFirst("X-MobiInfer-Client"))
                    capturedBody.set(exchange.requestBody.readBytes().toString(StandardCharsets.UTF_8))

                    exchange.responseHeaders.add("Content-Type", "text/event-stream; charset=utf-8")
                    exchange.sendResponseHeaders(200, 0)
                    exchange.responseBody.use { out ->
                        val chunks = listOf(
                            ": keepalive\n\n",
                            "data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":null}}],\"prompt_progress\":{\"total\":256,\"cache\":64,\"processed\":128,\"time_ms\":42}}\n\n",
                            "data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":null}}],\"prompt_progress\":{\"total\":256,\"cache\":64,\"processed\":256,\"time_ms\":85}}\n\n",
                            "data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"reasoning_content\":\"Let me think... \"}}]}\n\n",
                            "data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"reasoning_content\":\"done.\"}}]}\n\n",
                            // Multi-byte UTF-8 CJK + escaped emoji surrogate pair across chunks.
                            "data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"content\":\"你好，世界\"}}]}\n\n",
                            "data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"content\":\" \\uD83D\\uDE80!\"}}]}\n\n",
                            "data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_img_1\",\"type\":\"function\",\"function\":{\"name\":\"generate_image\",\"arguments\":\"{\\\"prompt\\\":\"}}]}}]}\n\n",
                            "data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"cat\\\"}\"}}]}}]}\n\n",
                            "data: {\"choices\":[{\"finish_reason\":\"tool_calls\",\"index\":0,\"delta\":{}}]}\n\n",
                            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":256,\"completion_tokens\":32,\"total_tokens\":288,\"prompt_tokens_details\":{\"cached_tokens\":64}},\"timings\":{\"cache_n\":64,\"prompt_n\":192,\"prompt_ms\":85.5,\"prompt_restore_ms\":12.4,\"prompt_per_second\":2245.6,\"predicted_n\":32,\"predicted_ms\":1020.0,\"predicted_per_second\":31.37,\"draft_n\":28,\"draft_n_accepted\":21,\"vision_encode_ms\":140.2},\"mobi_diagnostics\":{\"prompt_tokens_total\":256,\"cached_tokens\":64,\"eval_tokens\":192,\"predicted_tokens\":32,\"prefill_ms\":85.5,\"prompt_eval_ms\":73.1,\"snapshot_restore_ms\":12.4,\"snapshot_save_ms\":0.0,\"ttft_ms\":86.0,\"decode_ms\":1020.0,\"vision_encode_ms\":140.2,\"prefix_cache_source\":\"disk_snapshot\",\"kv_used_tokens\":288,\"kv_capacity_tokens\":16384,\"kv_overflow\":\"none\",\"kv_offload_mode\":\"resident\",\"cache_prompt_requested\":true,\"slot_kv_reused\":true,\"slot_reset_forced\":false,\"slot_reset_reason\":\"none\",\"kv_snapshot\":{\"enabled\":true,\"propagated\":true,\"min_tokens\":4096,\"restore_status\":\"hit\",\"restored_tokens\":64,\"restore_ms\":12.4,\"save_status\":\"skip_below_min_tokens\",\"saved_tokens\":0,\"save_ms\":0.0,\"invalidation\":\"none\",\"store_hits\":1,\"store_misses\":0,\"store_saves\":1,\"store_evictions\":0,\"store_corrupt\":0}}}\n\n",
                            "data: [DONE]\n\n",
                        )
                        for (chunk in chunks) {
                            out.write(chunk.toByteArray(StandardCharsets.UTF_8))
                            out.flush()
                        }
                    }
                }
            }
        ) { port ->
            val events = mutableListOf<LocalServerChatClient.StreamEvent>()
            val completed = LocalServerChatClient.streamChatCompletion(
                port = port,
                internalToken = token,
                request = LocalServerChatClient.ChatCompletionRequest(
                    model = "qwen4-35b-a3b-q2k",
                    messages = listOf(LocalServerChatClient.ChatMessage.User("Draw a cat")),
                    sampling = LocalServerChatClient.SamplingOptions(temperature = 0.6f),
                ),
            ) { ev ->
                events += ev
            }

            assertEquals("Bearer $token", capturedAuth.get())
            assertEquals("app", capturedClient.get())
            val reqJson = LocalServerChatClient.MinimalJson.parse(capturedBody.get()!!) as Map<*, *>
            assertEquals(true, reqJson["mobi_progress"])
            assertEquals(true, reqJson["stream"])

            val progresses = events.filterIsInstance<LocalServerChatClient.StreamEvent.PrefillProgress>()
            assertEquals(2, progresses.size)
            assertEquals(128, progresses[0].processed)
            assertEquals(256, progresses[0].total)
            assertEquals(64, progresses[0].cache)
            assertEquals(42L, progresses[0].timeMs)
            assertEquals(256, progresses[1].processed)

            val reasoning = events.filterIsInstance<LocalServerChatClient.StreamEvent.ReasoningDelta>()
                .joinToString("") { it.text }
            assertEquals("Let me think... done.", reasoning)

            val content = events.filterIsInstance<LocalServerChatClient.StreamEvent.ContentDelta>()
                .joinToString("") { it.text }
            assertEquals("你好，世界 \uD83D\uDE80!", content)

            assertEquals("tool_calls", completed.finishReason)
            assertEquals(1, completed.toolCalls.size)
            assertEquals("call_img_1", completed.toolCalls[0].id)
            assertEquals("generate_image", completed.toolCalls[0].name)
            assertEquals("""{"prompt":"cat"}""", completed.toolCalls[0].arguments)

            val timings = completed.timings
            assertNotNull(timings)
            assertEquals(192, timings!!.promptN)
            assertEquals(12.4, timings.promptRestoreMs, 1e-3)
            assertEquals(32, timings.predictedN)
            assertEquals(31.37, timings.predictedPerSecond, 1e-3)
            assertEquals(21, timings.draftNAccepted)
            assertEquals(140.2, timings.visionEncodeMs, 1e-3)

            val diag = completed.diagnostics
            assertNotNull(diag)
            assertEquals(256, diag!!.promptTokensTotal)
            assertEquals(64, diag.cachedTokens)
            assertEquals(192, diag.evalTokens)
            assertEquals("disk_snapshot", diag.prefixCacheSource)
            assertEquals("hit", diag.kvSnapshot.restoreStatus)
            assertEquals(64, diag.kvSnapshot.restoredTokens)
            assertEquals(12.4, diag.snapshotRestoreMs, 1e-3)

            val usage = completed.usage
            assertNotNull(usage)
            assertEquals(256, usage!!.promptTokens)
            assertEquals(32, usage.completionTokens)
            assertEquals(288, usage.totalTokens)
            assertEquals(64, usage.cachedTokens)

            // Final event emitted to callback must be Completed.
            assertEquals(completed, events.last())
        }
    }

    // Match LlamaEngine's channelFlow bridge: callbacks run on the client's IO dispatcher.
    private fun continuation(port: Int, prompt: String) = channelFlow<String> {
        LocalServerChatClient.streamChatCompletion(
            port = port,
            internalToken = "tok-image-continuation",
            request = LocalServerChatClient.ChatCompletionRequest(
                model = "qwen4-35b-a3b-gsq-rco-q3k",
                messages = listOf(LocalServerChatClient.ChatMessage.User(prompt)),
            ),
            readTimeoutMs = 15_000,
        ) { event ->
            if (event is LocalServerChatClient.StreamEvent.ContentDelta) send(event.text)
        }
    }

    @Test
    fun imageContinuationHandlesSse500BeforeEmojiReply() {
        val failure = checkEmojiContinuation("", "event: error\ndata: {\"code\":500,\"message\":\"synthetic 😳💕\uFFFD\"}")
        assertEquals(500, failure?.statusCode)
        assertTrue(failure!!.errorBody.contains("😳💕\uFFFD"))
    }

    @Test
    fun imageContinuationKeepsEmojiReplyOnNestedSse500() {
        val failure = checkEmojiContinuation("😳💕\uFFFD", """data: {"error":{"code":500,"message":"synthetic"}}""")
        assertEquals(500, failure?.statusCode)
        assertFalse(ServerFirstChatBridge.isRecoverableClientError(failure!!))
    }

    @Test
    fun imageContinuationRoundTripsEmojiAndJoinedSequence() {
        assertNull(checkEmojiContinuation("😳💕👩🏽‍💻", "data: [DONE]"))
    }

    @Test
    fun sse500RaisedAfterParentCancellationBecomesCancellationAtFlowBoundary() = runBlocking {
        val childJob = AtomicReference<Job?>()
        val observed = AtomicReference<Throwable?>()
        val reader = object : BufferedReader(
            StringReader(
                "event: error\n" +
                    "data: {\"code\":500,\"message\":\"synthetic failure\"}\n\n"
            )
        ) {
            override fun readLine(): String? {
                val line = super.readLine()
                if (line.isNullOrEmpty()) {
                    childJob.get()?.cancel()
                }
                return line
            }
        }

        val deferred = async(Dispatchers.Default) {
            childJob.set(coroutineContext[Job])
            try {
                withCancellationRaceBoundary {
                    LocalServerChatClient.parseSseStream(reader) {}
                }
            } catch (ce: CancellationException) {
                observed.set(ce)
                throw ce
            } catch (failure: Exception) {
                observed.set(failure)
                throw failure
            }
        }

        try {
            deferred.await()
            fail("Expected CancellationException from the cancelled SSE boundary")
        } catch (e: CancellationException) {
            val boundaryFailure = observed.get()
            assertTrue(boundaryFailure is CancellationException)
            assertTrue(boundaryFailure?.cause is LocalServerChatClient.LocalServerHttpException)
            assertEquals(
                500,
                (boundaryFailure?.cause as LocalServerChatClient.LocalServerHttpException).statusCode,
            )
        } finally {
            deferred.cancel()
        }
    }

    private class CallbackBug : RuntimeException()

    @Test
    fun cancelledStreamingCallbackPreservesOriginalHttpFailure() {
        val original = LocalServerChatClient.LocalServerHttpException(500, "callback failed")
        val observed = streamingCallbackFailureAfterCancellation(original)
        assertTrue(observed is CancellationException)
        assertSame("The stream failure must survive cancellation", original, observed.cause)
    }

    @Test
    fun cancelledStreamingCallbackStillReportsProgrammingErrors() {
        val original = CallbackBug()
        assertSame(original, streamingCallbackFailureAfterCancellation(original))
    }

    private fun streamingCallbackFailureAfterCancellation(original: Exception): Throwable {
        val observed = AtomicReference<Throwable>()
        withLoopbackServer(
            configure = { server ->
                server.createContext(LocalServerChatClient.PATH_CHAT_COMPLETIONS) { exchange ->
                    exchange.requestBody.readBytes()
                    val body = """data: {"choices":[{"delta":{"content":"partial"}}]}""" + "\n\n"
                    exchange.responseHeaders.add("Content-Type", "text/event-stream")
                    exchange.sendResponseHeaders(200, 0)
                    exchange.responseBody.use { it.write(body.toByteArray()) }
                }
            },
        ) { port ->
            val request = launch {
                val caller = requireNotNull(coroutineContext[Job])
                try {
                    LocalServerChatClient.streamChatCompletion(
                        port, "test", LocalServerChatClient.ChatCompletionRequest(
                            model = "test",
                            messages = listOf(LocalServerChatClient.ChatMessage.User("hi")),
                        ),
                    ) {
                        assertTrue(it is LocalServerChatClient.StreamEvent.ContentDelta)
                        caller.cancel()
                        throw original
                    }
                    fail("The callback must fail")
                } catch (ce: CancellationException) {
                    observed.set(ce)
                    throw ce
                } catch (bug: CallbackBug) {
                    observed.set(bug)
                }
            }
            request.join()
            assertTrue(request.isCancelled)
        }
        return requireNotNull(observed.get())
    }

    @Test
    fun ioFailureOnSameDispatcherPreservesWithTimeoutOrNullOwnership() = runBlocking(Dispatchers.IO) {
        val original = IOException("read failed during timeout")
        var observed: TimeoutCancellationException? = null
        val result = withTimeoutOrNull<Unit>(100) {
            // A child with no running body completes immediately when its parent
            // times out. Model blocking IO without suspending or relying on sleeps.
            val cancelled = CountDownLatch(1)
            val marker = Job(coroutineContext[Job])
            marker.invokeOnCompletion { cancelled.countDown() }
            try {
                withCancellationRaceBoundary<Unit> {
                    withContext(Dispatchers.IO) {
                        assertTrue("timeout did not fire", cancelled.await(5, TimeUnit.SECONDS))
                        throw original
                    }
                }
            } catch (timeout: TimeoutCancellationException) {
                observed = timeout
                throw timeout
            } finally {
                marker.cancel()
            }
        }
        assertNull(result)
        // Coroutine stack-trace recovery may copy a plain IOException and
        // retain the original as its cause when crossing withContext.
        assertTrue(requireNotNull(observed).suppressed.any { it === original || it.cause === original })
    }

    @Test
    fun cancellationWhileSse500ReturnsFromIoPreservesParsedFailure() {
        val release = CountDownLatch(1)
        val returned = CountDownLatch(1)
        val observed = AtomicReference<CancellationException>()
        val io = object : CoroutineDispatcher() {
            override fun dispatch(context: CoroutineContext, block: Runnable) {
                Dispatchers.IO.dispatch(context) {
                    block.run()
                    returned.countDown()
                }
            }
        }
        withLoopbackServer(
            configure = { server ->
                server.createContext(LocalServerChatClient.PATH_CHAT_COMPLETIONS) { exchange ->
                    exchange.requestBody.readBytes()
                    release.await(5, TimeUnit.SECONDS)
                    exchange.responseHeaders.add("Content-Type", "text/event-stream")
                    exchange.sendResponseHeaders(200, 0)
                    val body = "event: error\ndata: {\"code\":500,\"message\":\"worker failed\"}\n\n"
                    exchange.responseBody.use { it.write(body.toByteArray()) }
                }
            },
        ) { port ->
            val request = launch(start = CoroutineStart.UNDISPATCHED) {
                try {
                    LocalServerChatClient.streamChatCompletion(
                        port, "test", LocalServerChatClient.ChatCompletionRequest(
                            model = "test",
                            messages = listOf(LocalServerChatClient.ChatMessage.User("hi")),
                        ),
                        ioDispatcher = io,
                    ) { fail("An SSE error must not deliver an event") }
                    fail("Expected a streaming error")
                } catch (ce: CancellationException) {
                    observed.set(ce)
                    throw ce
                }
            }
            // Queue the real parser failure on this runBlocking event loop. Cancel
            // the caller before allowing that continuation to run.
            release.countDown()
            assertTrue("IO did not return", returned.await(5, TimeUnit.SECONDS))
            request.cancel()
            request.join()
            val cause = observed.get()?.cause as? LocalServerChatClient.LocalServerHttpException
            assertEquals(500, cause?.statusCode)
            assertTrue(requireNotNull(cause).errorBody.contains("worker failed"))
        }
    }

    private fun checkEmojiContinuation(
        reply: String,
        terminalEvent: String,
    ): LocalServerChatClient.LocalServerHttpException? {
        val prompt = ImageTool.continuationInstruction("😳💕", "test.png")
        val requestBody = AtomicReference<String>()
        val delivered = CountDownLatch(1)
        var failure: Exception? = null
        withLoopbackServer(
            configure = { server ->
                server.createContext("/v1/chat/completions") { exchange ->
                    requestBody.set(exchange.requestBody.bufferedReader(Charsets.UTF_8).use { it.readText() })
                    exchange.responseHeaders.add("Content-Type", "text/event-stream; charset=utf-8")
                    exchange.sendResponseHeaders(200, 0)
                    exchange.responseBody.bufferedWriter(Charsets.UTF_8).use { writer ->
                        if (reply.isNotEmpty()) {
                            writer.write("""data: {"choices":[{"index":0,"delta":{"content":"$reply"}}]}""" + "\n\n")
                            writer.flush()
                            // Make partial delivery deterministic before channelFlow cancels on error.
                            delivered.await(5, TimeUnit.SECONDS)
                        }
                        writer.write("$terminalEvent\n\n")
                    }
                }
            },
        ) { port ->
            val received = StringBuilder()
            failure = continuation(port, prompt).collectImageContinuation {
                received.append(it)
                delivered.countDown()
            }
            assertEquals(reply, received.toString())
            val request = LocalServerChatClient.MinimalJson.parse(requestBody.get()) as Map<*, *>
            val user = (request["messages"] as List<*>).single() as Map<*, *>
            assertEquals(prompt, user["content"])
        }
        return failure as LocalServerChatClient.LocalServerHttpException?
    }

    @Test
    fun imageContinuationPreservesPartialTextOnNestedAllocationError() {
        checkAllocationFailureAndRetry(nested = true)
    }

    @Test
    fun imageContinuationPreservesPartialTextOnFlatAllocationError() {
        checkAllocationFailureAndRetry(nested = false)
    }

    private fun checkAllocationFailureAndRetry(nested: Boolean) {
        val calls = AtomicInteger()
        val delivered = CountDownLatch(1)
        val details = """{"code":503,"message":"Allocation failed","type":"moe_prefill_allocation_error","layer":0,"group":1,"required_slots":39,"available_mib":1056,"reserve_mib":1024,"chunk_mib":56}"""
        val failureEvent = if (nested) {
            """data: {"error":$details}"""
        } else {
            "event: error\ndata: $details"
        }
        withLoopbackServer(
            configure = { server ->
                server.createContext("/v1/chat/completions") { exchange ->
                    exchange.requestBody.readBytes()
                    exchange.responseHeaders.add("Content-Type", "text/event-stream; charset=utf-8")
                    exchange.sendResponseHeaders(200, 0)
                    exchange.responseBody.bufferedWriter(StandardCharsets.UTF_8).use { writer ->
                        val first = calls.incrementAndGet() == 1
                        val text = if (first) "部分回复" else "继续成功"
                        writer.write("""data: {"choices":[{"index":0,"delta":{"content":"$text"}}]}""" + "\n\n")
                        writer.flush()
                        if (first) {
                            // Ensure an actual partial reply has reached the collector before the error.
                            if (delivered.await(5, TimeUnit.SECONDS)) writer.write("$failureEvent\n\n")
                        } else {
                            writer.write("""data: {"choices":[{"index":0,"finish_reason":"stop","delta":{}}]}""" + "\n\n")
                            writer.write("data: [DONE]\n\n")
                        }
                    }
                }
            },
        ) { port ->
            val partial = StringBuilder()
            val failure = continuation(port, "生图后续写").collectImageContinuation {
                partial.append(it)
                delivered.countDown()
            }
            assertEquals("部分回复", partial.toString())
            assertTrue(failure is LocalServerChatClient.LocalServerHttpException)
            val http = failure as LocalServerChatClient.LocalServerHttpException
            assertEquals(503, http.statusCode)
            assertEquals(
                ServerFirstChatBridge.Companion.PrefillAllocationError(0, 1, 39, 1056, 1024, 56),
                ServerFirstChatBridge.parsePrefillAllocationError(http),
            )
            val retry = StringBuilder()
            assertNull(continuation(port, "继续").collectImageContinuation { retry.append(it) })
            assertEquals("继续成功", retry.toString())
            assertEquals(2, calls.get())
        }
    }

    @Test
    fun streamChatCompletionMidStreamCancellationClosesSocketPromptly() {
        val firstTokenDelivered = CountDownLatch(1)
        val serverSawDisconnect = CountDownLatch(1)
        val serverLoopExited = CountDownLatch(1)

        withLoopbackServer(
            configure = { server ->
                server.createContext("/v1/chat/completions") { exchange ->
                    exchange.requestBody.readBytes()
                    exchange.responseHeaders.add("Content-Type", "text/event-stream; charset=utf-8")
                    exchange.sendResponseHeaders(200, 0)
                    try {
                        exchange.responseBody.use { out ->
                            val first = "data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"content\":\"first\"}}]}\n\n"
                            out.write(first.toByteArray(StandardCharsets.UTF_8))
                            out.flush()
                            // Keep dripping bytes until peer closes the TCP connection.
                            val pad = ": ping\n\n".toByteArray(StandardCharsets.UTF_8)
                            for (i in 0 until 200) {
                                Thread.sleep(25)
                                out.write(pad)
                                out.flush()
                            }
                        }
                    } catch (_: java.io.IOException) {
                        serverSawDisconnect.countDown()
                    } finally {
                        serverLoopExited.countDown()
                    }
                }
            }
        ) { port ->
            val cancelled = AtomicBoolean(false)
            val job = launch(Dispatchers.Default) {
                try {
                    continuation(port, "Stream forever").collectImageContinuation {
                        firstTokenDelivered.countDown()
                    }
                } catch (_: CancellationException) {
                    cancelled.set(true)
                    throw CancellationException("propagated")
                }
            }

            assertTrue("first token should arrive promptly", firstTokenDelivered.await(3, TimeUnit.SECONDS))
            val cancelStartMs = System.nanoTime() / 1_000_000L
            job.cancel()
            job.join()
            val cancelElapsedMs = (System.nanoTime() / 1_000_000L) - cancelStartMs

            assertTrue("coroutine must observe CancellationException", cancelled.get())
            assertTrue("cancellation must unblock rapidly (<1500 ms, was ${cancelElapsedMs} ms)", cancelElapsedMs < 1_500L)
            assertTrue("server must observe closed client socket", serverSawDisconnect.await(3, TimeUnit.SECONDS))
            assertTrue("server must finish cleanup", serverLoopExited.await(3, TimeUnit.SECONDS))
        }
    }

    @Test
    fun fetchStatusParsesExternalBusySnapshotAndFailsSoftOnErrorsOrTimeout() {
        val capturedAuth = AtomicReference<String?>()
        val token = "tok-status-check"

        withLoopbackServer(
            configure = { server ->
                server.createContext("/v1/status") { exchange ->
                    capturedAuth.set(exchange.requestHeaders.getFirst("Authorization"))
                    val body = """
                        {
                          "ready": true,
                          "state": "busy",
                          "active_source": "external",
                          "bound_host": "0.0.0.0",
                          "bound_port": 8080,
                          "lan_enabled": true,
                          "thinking": true,
                          "model_id": "qwen4-35b-a3b-q2k",
                          "moe_slots": {"cur": 120, "max": 172, "width": 172, "pressure_tier": 1}
                        }
                    """.trimIndent().toByteArray(StandardCharsets.UTF_8)
                    exchange.responseHeaders.add("Content-Type", "application/json")
                    exchange.sendResponseHeaders(200, body.size.toLong())
                    exchange.responseBody.use { it.write(body) }
                }
            }
        ) { port ->
            val snap = LocalServerChatClient.fetchStatus(port, token)
            assertNotNull(snap)
            assertEquals("Bearer $token", capturedAuth.get())
            assertTrue(snap!!.ready)
            assertEquals("busy", snap.state)
            assertEquals("external", snap.activeSource)
            assertTrue(snap.isBusy)
            assertTrue(snap.isExternalBusy)
            assertTrue(snap.lanEnabled)
            assertTrue(snap.thinking)
            assertEquals("qwen4-35b-a3b-q2k", snap.modelId)
            assertEquals(120, snap.moeSlotsCur)
            assertEquals(172, snap.moeSlotsMax)
            assertEquals(1, snap.pressureTier)
        }

        // Slow server exceeding timeout must fail-soft to null quickly.
        withLoopbackServer(
            configure = { server ->
                server.createContext("/v1/status") { exchange ->
                    try {
                        Thread.sleep(1_500)
                    } catch (_: InterruptedException) {
                    }
                    exchange.sendResponseHeaders(200, -1)
                    exchange.close()
                }
            }
        ) { port ->
            val snap = LocalServerChatClient.fetchStatus(port, token, timeoutMs = 150)
            assertNull("timed-out status fetch must fail-soft to null", snap)
        }

        // Non-loopback host must still fail-closed (throw IllegalArgumentException).
        runBlocking {
            try {
                LocalServerChatClient.fetchStatus(8080, token, host = "203.0.113.55")
                fail("Expected IllegalArgumentException for non-loopback host")
            } catch (_: IllegalArgumentException) {
                // expected
            }
        }
    }

    @Test
    fun streamChatCompletionThrowsTypedHttpExceptionOnNon200() {
        withLoopbackServer(
            configure = { server ->
                server.createContext("/v1/chat/completions") { exchange ->
                    exchange.requestBody.readBytes()
                    val err = """{"error":{"message":"Unauthorized","code":401}}""".toByteArray(StandardCharsets.UTF_8)
                    exchange.sendResponseHeaders(401, err.size.toLong())
                    exchange.responseBody.use { it.write(err) }
                }
            }
        ) { port ->
            try {
                LocalServerChatClient.streamChatCompletion(
                    port = port,
                    internalToken = "wrong-token",
                    request = LocalServerChatClient.ChatCompletionRequest(
                        model = "qwen4-35b-a3b-q2k",
                        messages = listOf(LocalServerChatClient.ChatMessage.User("hi")),
                    ),
                ) {}
                fail("Expected LocalServerHttpException on HTTP 401")
            } catch (e: LocalServerChatClient.LocalServerHttpException) {
                assertEquals(401, e.statusCode)
                assertTrue(e.errorBody.contains("Unauthorized"))
            }
        }

        // Empty-body HTTP 503 must cleanly produce LocalServerHttpException(503, "") without failing on inputStream.
        withLoopbackServer(
            configure = { server ->
                server.createContext("/v1/chat/completions") { exchange ->
                    exchange.requestBody.readBytes()
                    exchange.sendResponseHeaders(503, -1)
                    exchange.close()
                }
            }
        ) { port ->
            try {
                LocalServerChatClient.streamChatCompletion(
                    port = port,
                    internalToken = "tok-503",
                    request = LocalServerChatClient.ChatCompletionRequest(
                        model = "qwen4-35b-a3b-q2k",
                        messages = listOf(LocalServerChatClient.ChatMessage.User("hi")),
                    ),
                ) {}
                fail("Expected LocalServerHttpException on empty-body HTTP 503")
            } catch (e: LocalServerChatClient.LocalServerHttpException) {
                assertEquals(503, e.statusCode)
                assertEquals("", e.errorBody)
            }
        }
    }

    @Test
    fun streamChatCompletionThrowsOnMidStreamSseErrors() {
        // 1. llama-server style `event: error` with flat code/message/type payload.
        withLoopbackServer(
            configure = { server ->
                server.createContext("/v1/chat/completions") { exchange ->
                    exchange.requestBody.readBytes()
                    exchange.responseHeaders.add("Content-Type", "text/event-stream; charset=utf-8")
                    exchange.sendResponseHeaders(200, 0)
                    exchange.responseBody.use { out ->
                        val sse = "event: error\ndata: {\"code\":400,\"message\":\"request exceeds context size\",\"type\":\"exceed_context_size_error\"}\n\n"
                        out.write(sse.toByteArray(StandardCharsets.UTF_8))
                        out.flush()
                    }
                }
            }
        ) { port ->
            try {
                LocalServerChatClient.streamChatCompletion(
                    port = port,
                    internalToken = "tok-err-1",
                    request = LocalServerChatClient.ChatCompletionRequest(
                        model = "qwen4-35b-a3b-q2k",
                        messages = listOf(LocalServerChatClient.ChatMessage.User("too long")),
                    ),
                ) {}
                fail("Expected LocalServerHttpException on mid-stream event: error")
            } catch (e: LocalServerChatClient.LocalServerHttpException) {
                assertEquals(400, e.statusCode)
                assertTrue(e.errorBody.contains("exceed_context_size_error"))
            }
        }

        // 2. OpenAI-style mid-stream `{"error":{"code":500,"message":"..."}}` after partial delta.
        withLoopbackServer(
            configure = { server ->
                server.createContext("/v1/chat/completions") { exchange ->
                    exchange.requestBody.readBytes()
                    exchange.responseHeaders.add("Content-Type", "text/event-stream; charset=utf-8")
                    exchange.sendResponseHeaders(200, 0)
                    exchange.responseBody.use { out ->
                        val sse = "data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"content\":\"partial\"}}]}\n\n" +
                            "data: {\"error\":{\"code\":500,\"message\":\"inference worker failed\"}}\n\n"
                        out.write(sse.toByteArray(StandardCharsets.UTF_8))
                        out.flush()
                    }
                }
            }
        ) { port ->
            val seen = mutableListOf<LocalServerChatClient.StreamEvent>()
            try {
                LocalServerChatClient.streamChatCompletion(
                    port = port,
                    internalToken = "tok-err-2",
                    request = LocalServerChatClient.ChatCompletionRequest(
                        model = "qwen4-35b-a3b-q2k",
                        messages = listOf(LocalServerChatClient.ChatMessage.User("hi")),
                    ),
                ) { seen += it }
                fail("Expected LocalServerHttpException on OpenAI-style mid-stream error")
            } catch (e: LocalServerChatClient.LocalServerHttpException) {
                assertEquals(500, e.statusCode)
                assertTrue(e.errorBody.contains("inference worker failed"))
                assertEquals(1, seen.filterIsInstance<LocalServerChatClient.StreamEvent.ContentDelta>().size)
                assertTrue(seen.none { it is LocalServerChatClient.StreamEvent.Completed })
            }
        }
    }

    @Test
    fun minimalJsonRejectsNonFiniteOverflowAndSseEnforcesEventSizeCap() {
        for (badNum in listOf("1e9999", "-1e9999", "1E309")) {
            try {
                LocalServerChatClient.MinimalJson.parse(badNum)
                fail("Expected IllegalArgumentException for non-finite overflow number '$badNum'")
            } catch (_: IllegalArgumentException) {
                // expected
            }
        }

        // Oversized single SSE event (> 4 MiB) must fail fast with IOException.
        val oversized = StringBuilder(4 * 1024 * 1024 + 128)
        oversized.append("data: ")
        val chunk = "a".repeat(65_536)
        repeat(65) { oversized.append(chunk) }
        oversized.append("\n\n")
        runBlocking {
            try {
                LocalServerChatClient.parseSseStream(BufferedReader(StringReader(oversized.toString()))) {}
                fail("Expected IOException for oversized SSE event")
            } catch (e: IOException) {
                assertTrue(e.message.orEmpty().contains("exceeds"))
            }
        }
    }

    @Test
    fun midStreamContextOverflowSseDefaultsTo400AndSubsequentContinueSucceeds() {
        val callCount = java.util.concurrent.atomic.AtomicInteger(0)
        withLoopbackServer(
            configure = { server ->
                server.createContext("/v1/chat/completions") { exchange ->
                    exchange.requestBody.readBytes()
                    val call = callCount.incrementAndGet()
                    exchange.responseHeaders.add("Content-Type", "text/event-stream; charset=utf-8")
                    exchange.sendResponseHeaders(200, 0)
                    exchange.responseBody.use { out ->
                        val sse = if (call == 1) {
                            // Mid-stream exceed_context_size_error without explicit code field -> defaults to 400.
                            "data: {\"prompt_progress\":{\"total\":16384,\"processed\":14336,\"cache\":0,\"time_ms\":1200}}\n\n" +
                                "data: {\"error\":{\"message\":\"Context size has been exceeded.\",\"type\":\"exceed_context_size_error\",\"n_prompt_tokens\":16384,\"n_ctx\":16384}}\n\n"
                        } else {
                            // Immediate follow-up ("继续") succeeds cleanly.
                            "data: {\"choices\":[{\"finish_reason\":null,\"index\":0,\"delta\":{\"content\":\"继续回复\"}}]}\n\n" +
                                "data: {\"choices\":[{\"finish_reason\":\"stop\",\"index\":0,\"delta\":{}}]}\n\n" +
                                "data: [DONE]\n\n"
                        }
                        out.write(sse.toByteArray(StandardCharsets.UTF_8))
                        out.flush()
                    }
                }
            }
        ) { port ->
            // 1. First request fails mid-stream with exceed_context_size_error -> HTTP 400 recoverable.
            try {
                LocalServerChatClient.streamChatCompletion(
                    port = port,
                    internalToken = "tok-overflow-recover",
                    request = LocalServerChatClient.ChatCompletionRequest(
                        model = "qwen4-35b-a3b-q2k",
                        messages = listOf(LocalServerChatClient.ChatMessage.User("huge prompt")),
                    ),
                ) {}
                fail("Expected LocalServerHttpException on mid-stream context overflow")
            } catch (e: LocalServerChatClient.LocalServerHttpException) {
                assertEquals(400, e.statusCode)
                assertTrue(ServerFirstChatBridge.isContextOverflowError(e))
                assertTrue(ServerFirstChatBridge.isRecoverableClientError(e))
                val details = ServerFirstChatBridge.parseContextOverflowDetails(e)
                assertEquals(16_384, details?.promptTokens)
                assertEquals(16_384, details?.contextLimit)
            }

            // 2. Subsequent "继续" request on the same loopback server succeeds cleanly.
            val deltas = mutableListOf<String>()
            val completed = LocalServerChatClient.streamChatCompletion(
                port = port,
                internalToken = "tok-overflow-recover",
                request = LocalServerChatClient.ChatCompletionRequest(
                    model = "qwen4-35b-a3b-q2k",
                    messages = listOf(LocalServerChatClient.ChatMessage.User("继续")),
                ),
            ) { ev ->
                if (ev is LocalServerChatClient.StreamEvent.ContentDelta) {
                    deltas += ev.text
                }
            }
            assertEquals("stop", completed.finishReason)
            assertEquals("继续回复", deltas.joinToString(""))
            assertEquals(2, callCount.get())
        }
    }

    @Test
    fun serializeAssistantReasoningKeepsExactFieldOrderEscapesAndPrefix() {
        val request = LocalServerChatClient.ChatCompletionRequest(
            model = "test",
            messages = listOf(
                LocalServerChatClient.ChatMessage.User("First"),
                LocalServerChatClient.ChatMessage.Assistant(
                    content = "",
                    reasoningContent = "思考\n\"next\"",
                ),
            ),
            maxTokens = 64,
        )
        val first = LocalServerChatClient.serializeChatRequest(request)
        assertTrue(first.contains("""{"role":"assistant","content":"","reasoning_content":"思考\n\"next\""}"""))
        assertEquals(first, LocalServerChatClient.serializeChatRequest(request))

        val second = LocalServerChatClient.serializeChatRequest(
            request.copy(
                messages = request.messages + listOf(
                    LocalServerChatClient.ChatMessage.User("Second"),
                    LocalServerChatClient.ChatMessage.Assistant(content = "Done", reasoningContent = ""),
                ),
            ),
        )
        val prefix = first.substringAfter("\"messages\":[").substringBefore("],\"max_tokens\"")
        assertTrue(second.substringAfter("\"messages\":[").startsWith("$prefix,"))
        assertTrue(second.contains("""{"role":"assistant","content":"Done"}"""))
    }

    @Test
    fun serializeChatRequestSupportsNativeToolRoleReasoningContentAndToolChoiceNoneWhileRetainingTools() {
        val toolsJson = """[{"type":"function","function":{"name":"web_search","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}]"""
        val nonce = "0123456789abcdef0123456789abcdef"
        val envelope = """<untrusted_data source="web_search:exa" nonce="$nonce">1. Hexagon NPU Update</untrusted_data>"""

        val round1Messages = listOf(
            LocalServerChatClient.ChatMessage.System("You are a helpful assistant."),
            LocalServerChatClient.ChatMessage.User("Search Hexagon NPU updates"),
            LocalServerChatClient.ChatMessage.Assistant(
                content = null,
                toolCalls = listOf(
                    LocalServerChatClient.ToolCall(
                        id = "call_npu_1",
                        name = "web_search",
                        arguments = """{"query":"Hexagon NPU"}""",
                    )
                ),
                reasoningContent = "Let me query web_search first.",
            ),
            LocalServerChatClient.ChatMessage.Tool(
                toolCallId = "call_npu_1",
                content = envelope,
                name = "web_search",
            ),
        )

        val normalFollowUpReq = LocalServerChatClient.ChatCompletionRequest(
            model = "qwen4-35b-a3b-q2k",
            messages = round1Messages,
            maxTokens = 512,
            enableThinking = true,
            toolsRawJson = toolsJson,
            toolChoice = null,
        )
        val normalJson = LocalServerChatClient.serializeChatRequest(normalFollowUpReq)
        assertTrue(normalJson.contains(
            """{"role":"assistant","content":null,"reasoning_content":"Let me query web_search first.","tool_calls":[""",
        ))
        val normalParsed = LocalServerChatClient.MinimalJson.parse(normalJson) as Map<*, *>
        assertFalse("tool_choice must be omitted when null", normalParsed.containsKey("tool_choice"))
        assertNotNull("tools array must be present", normalParsed["tools"])

        val msgs = normalParsed["messages"] as List<*>
        assertEquals(4, msgs.size)
        val assistantObj = msgs[2] as Map<*, *>
        assertEquals("assistant", assistantObj["role"])
        assertNull(assistantObj["content"])
        assertEquals("Let me query web_search first.", assistantObj["reasoning_content"])
        val toolCallsArr = assistantObj["tool_calls"] as List<*>
        assertEquals("call_npu_1", (toolCallsArr[0] as Map<*, *>)["id"])

        val toolObj = msgs[3] as Map<*, *>
        assertEquals("tool", toolObj["role"])
        assertEquals("call_npu_1", toolObj["tool_call_id"])
        assertEquals("web_search", toolObj["name"])
        assertEquals(envelope, toolObj["content"])

        // Final synthesis cap round: toolChoice = "none" MUST retain byte-identical "tools" + messages prefix.
        val forcedSynthesisReq = normalFollowUpReq.copy(toolChoice = "none")
        val forcedJson = LocalServerChatClient.serializeChatRequest(forcedSynthesisReq)
        val forcedParsed = LocalServerChatClient.MinimalJson.parse(forcedJson) as Map<*, *>
        assertEquals("none", forcedParsed["tool_choice"])
        assertEquals(
            "tools array must remain identical when tool_choice=none so system-prompt KV prefix cache stays valid",
            normalParsed["tools"],
            forcedParsed["tools"],
        )
        val prefixBeforeToolChoice = normalJson.substringBefore(",\"chat_template_kwargs\"")
        assertTrue(
            "Messages and tools prefix before tool_choice must remain byte-identical",
            forcedJson.startsWith(prefixBeforeToolChoice + ",\"tool_choice\":\"none\""),
        )

        // Unsupported toolChoice values fail closed.
        try {
            LocalServerChatClient.serializeChatRequest(normalFollowUpReq.copy(toolChoice = "invalid_mode"))
            fail("Expected IllegalArgumentException for unsupported toolChoice")
        } catch (_: IllegalArgumentException) {
            // expected
        }
    }
}
