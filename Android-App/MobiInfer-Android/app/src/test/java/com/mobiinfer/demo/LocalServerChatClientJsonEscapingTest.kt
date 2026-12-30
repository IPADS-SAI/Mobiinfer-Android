package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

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
}
