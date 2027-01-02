package com.mobiinfer.demo

import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.OutputStream
import java.net.SocketTimeoutException

class LocalServerChatClientJsonEscapingTest {

    @Test
    fun serializeChatRequestEscapesControlsAndRoundTripsAllRuns() {
        val tricky = "quote:\" slash:\\ backspace:\b formfeed:\u000C newline:\n cr:\r tab:\t " +
            "nul:\u0000 ctrl:\u0001 us:\u001F emoji:\uD83E\uDDEA cjk:中文 " +
            "plain tail run with no escapes"
        val request = LocalServerChatClient.ChatCompletionRequest(
            model = "m",
            messages = listOf(
                LocalServerChatClient.ChatMessage.System(tricky),
                LocalServerChatClient.ChatMessage.User(tricky),
                LocalServerChatClient.ChatMessage.Assistant(content = tricky),
                LocalServerChatClient.ChatMessage.Tool(
                    toolCallId = "call_1",
                    content = tricky,
                    name = "tool_name",
                ),
            ),
        )

        val json = LocalServerChatClient.serializeChatRequest(request)
        assertTrue(json.contains("\\\""))
        assertTrue(json.contains("\\\\"))
        assertTrue(json.contains("\\b"))
        assertTrue(json.contains("\\f"))
        assertTrue(json.contains("\\n"))
        assertTrue(json.contains("\\r"))
        assertTrue(json.contains("\\t"))
        assertTrue(json.contains("\\u0000"))
        assertTrue(json.contains("\\u0001"))
        assertTrue(json.contains("\\u001f"))

        val parsed = LocalServerChatClient.MinimalJson.parse(json) as Map<*, *>
        val messages = parsed["messages"] as List<*>
        assertEquals(4, messages.size)
        assertEquals(tricky, (messages[0] as Map<*, *>)["content"])
        assertEquals(tricky, (messages[1] as Map<*, *>)["content"])
        assertEquals(tricky, (messages[2] as Map<*, *>)["content"])
        assertEquals(tricky, (messages[3] as Map<*, *>)["content"])
        assertEquals("call_1", (messages[3] as Map<*, *>)["tool_call_id"])
    }

    @Test
    fun cleanImageDataUriIsCopiedVerbatimAsTheContentUrl() {
        val uri = "data:image/jpeg;base64," + "A".repeat(4096) + "/+=="
        val request = LocalServerChatClient.ChatCompletionRequest(
            model = "m",
            messages = listOf(
                LocalServerChatClient.ChatMessage.User(
                    text = "look at this image",
                    imageDataUris = listOf(uri),
                )
            ),
        )
        val json = LocalServerChatClient.serializeChatRequest(request)
        val parsed = LocalServerChatClient.MinimalJson.parse(json) as Map<*, *>
        val messages = parsed["messages"] as List<*>
        val content = (messages.single() as Map<*, *>)["content"] as List<*>
        val firstPart = content[0] as Map<*, *>
        val imageUrl = firstPart["image_url"] as Map<*, *>
        assertEquals(uri, imageUrl["url"])
        assertTrue(json.contains(uri))
    }

    @Test
    fun streamedUtf8MatchesFixturesAcrossBufferAndEscapeBoundaries() = runBlocking {
        val empty = LocalServerChatClient.ChatCompletionRequest("模型", emptyList())
        val prefix = """{"model":"模型","stream":true,"mobi_progress":true,"stream_options":{"include_usage":true},"messages":["""
        val user = """{"role":"user","content":""""
        val padding = "x".repeat(8191 - prefix.length - user.length)
        val mixed = empty.copy(
            messages = listOf(
                LocalServerChatClient.ChatMessage.User(padding + "🧪\n\u0001\"\\"),
                LocalServerChatClient.ChatMessage.User(""),
                LocalServerChatClient.ChatMessage.Assistant(),
            ),
            toolsRawJson = " [ ] ",
            toolChoice = "none",
            sampling = LocalServerChatClient.SamplingOptions(
                temperature = Float.NaN, topP = Float.POSITIVE_INFINITY, repeatPenalty = Float.NEGATIVE_INFINITY,
            ),
        )
        val expected = prefix + user + padding + """🧪\n\u0001\"\\"},""" +
            """{"role":"user","content":""},{"role":"assistant","content":null}],"tools":[ ],"tool_choice":"none"}"""
        for ((request, json) in listOf(empty to "$prefix]}", mixed to expected)) {
            val output = ByteArrayOutputStream()
            val bytes = json.toByteArray()
            LocalServerChatClient.writeChatRequest(request) { length ->
                assertEquals(bytes.size, length)
                output
            }
            assertArrayEquals(bytes, output.toByteArray())
        }
    }

    @Test
    fun preflightEnforcesServerLimitInBytesBeforeOpeningStream() = runBlocking {
        val limit = 100 * 1024 * 1024
        val empty = LocalServerChatClient.ChatMessage.User("")
        val template = LocalServerChatClient.ChatCompletionRequest("m", List(100) { empty })
        val overhead = LocalServerChatClient.serializeChatRequest(template).length
        val full = empty.copy(text = "a".repeat(1024 * 1024))
        val last = "b".repeat(1024 * 1024 - overhead - 2)
        fun request(tail: String) = template.copy(messages = List(99) { full } + empty.copy(text = last + tail))

        var written = 0
        LocalServerChatClient.writeChatRequest(request("é")) { length ->
            assertEquals(limit, length)
            object : OutputStream() {
                override fun write(b: Int) { written++ }
                override fun write(bytes: ByteArray, off: Int, len: Int) {
                    assertTrue(len in 1..8192)
                    written += len
                }
            }
        }
        assertEquals(limit, written)
        try {
            LocalServerChatClient.writeChatRequest(request("中")) { error("Oversize request opened a stream") }
            fail("Expected 413 for one extra UTF-8 byte")
        } catch (e: LocalServerChatClient.LocalServerHttpException) {
            assertEquals(413, e.statusCode)
            assertTrue(ServerFirstChatBridge.isRecoverableClientError(e))
        }
        for (invalid in listOf(template.copy(toolsRawJson = "{}"), template.copy(toolChoice = "bad"))) {
            try {
                LocalServerChatClient.writeChatRequest(invalid) { error("Invalid request opened a stream") }
                fail("Invalid tools or choice accepted")
            } catch (_: IllegalArgumentException) {
                // Rejected before any headers or body bytes were sent.
            }
        }
    }

    @Test
    fun cancellationStopsUploadAfterFirstBuffer() = runBlocking {
        val request = LocalServerChatClient.ChatCompletionRequest(
            "m", listOf(LocalServerChatClient.ChatMessage.User("x".repeat(65536))),
        )
        var writes = 0
        var closes = 0
        val upload = launch {
            val job = coroutineContext[Job]!!
            LocalServerChatClient.writeChatRequest(request) {
                object : ByteArrayOutputStream() {
                    override fun write(bytes: ByteArray, off: Int, len: Int) {
                        super.write(bytes, off, len)
                        writes++
                        job.cancel()
                    }

                    override fun close() { closes++ }
                }
            }
            fail("Cancelled upload returned success")
        }
        upload.join()
        assertTrue(upload.isCancelled)
        assertEquals(1, writes)
        assertEquals(1, closes)
    }

    @Test
    fun uploadFailureClosesOnceWithoutReplayingAndAllowsCleanRetry() = runBlocking {
        val request = LocalServerChatClient.ChatCompletionRequest(
            "m", listOf(LocalServerChatClient.ChatMessage.User("x".repeat(65536))),
        )
        val failure = IOException("open")
        try {
            LocalServerChatClient.writeChatRequest(request) { throw failure }
            fail("Open failure swallowed")
        } catch (e: IOException) {
            assertSame(failure, e)
        }
        for (cause in listOf(IOException("write"), SocketTimeoutException(), IllegalStateException("unexpected"))) {
            var writes = 0
            var closes = 0
            val output = object : ByteArrayOutputStream() {
                override fun write(bytes: ByteArray, off: Int, len: Int) {
                    if (++writes == 2) throw cause
                    super.write(bytes, off, len)
                }

                override fun close() {
                    closes++
                    throw IOException("close")
                }
            }
            try {
                LocalServerChatClient.writeChatRequest(request) { output }
                fail("Write failure swallowed")
            } catch (e: Exception) {
                assertSame(cause, e)
                assertEquals("close", e.suppressed.single().message)
            }
            assertTrue(output.size() in 1..8192)
            assertEquals(2, writes)
            assertEquals(1, closes)
        }
        val retry = ByteArrayOutputStream()
        LocalServerChatClient.writeChatRequest(request) { retry }
        assertArrayEquals(LocalServerChatClient.serializeChatRequest(request).toByteArray(), retry.toByteArray())
    }
}
