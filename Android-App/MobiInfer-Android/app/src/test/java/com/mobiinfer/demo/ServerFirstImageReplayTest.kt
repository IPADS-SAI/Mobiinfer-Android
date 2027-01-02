package com.mobiinfer.demo

import com.mobiinfer.demo.imagegen.ImageTool
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

/**
 * A reopened conversation that contains a drawn picture is replayed with the
 * `\u0001image-gen:v1:{json}\u0001` bridge record. The dense JNI path turns it
 * into a generate_image call + tool result; the Server-First bridge must do the
 * same instead of sending the control-character record to the server as plain
 * assistant text.
 */
class ServerFirstImageReplayTest {
    @get:Rule val folder = TemporaryFolder()

    private fun savedImageConversation(): List<ChatMessage> = listOf(
        ChatMessage.UserMessage(id = 1, text = "draw a red flower"),
        ChatMessage.ImageResult(
            id = 2, prompt = "a red flower",
            pngPath = folder.newFile("flower.png").absolutePath,
            paramsText = null, requestedByModel = true,
        ),
        ChatMessage.AiMessage(id = 3, text = "Here is your flower.", replyComplete = true),
        ChatMessage.UserMessage(id = 4, text = "make it blue"),
    )

    private fun assertNoRawRecord(messages: List<LocalServerChatClient.ChatMessage>) {
        for (m in messages) {
            val text = when (m) {
                is LocalServerChatClient.ChatMessage.Assistant -> m.content.orEmpty()
                is LocalServerChatClient.ChatMessage.User -> m.text
                is LocalServerChatClient.ChatMessage.Tool -> m.content
                is LocalServerChatClient.ChatMessage.System -> m.content
            }
            assertFalse("raw bridge record leaked to server: $text", text.contains('\u0001'))
            assertFalse("raw bridge record leaked to server: $text", text.contains("image-gen:v1"))
        }
    }

    @Test fun restoredImageTurnBecomesToolCallOnServerFirstBridge() {
        val turns = ConversationStore.toHistoryTurns(savedImageConversation())
        val bridge = ServerFirstChatBridge()
        bridge.restoreTurns(turns.map { it to emptyList() })
        val history = bridge.snapshotMessages()

        assertNoRawRecord(history)
        val call = history.filterIsInstance<LocalServerChatClient.ChatMessage.Assistant>()
            .flatMap { it.toolCalls }.single()
        assertEquals(ImageTool.NAME, call.name)
        assertTrue(call.arguments.contains("a red flower"))
        val tool = history.filterIsInstance<LocalServerChatClient.ChatMessage.Tool>().single()
        assertEquals(call.id, tool.toolCallId)
        val last = history.last() as LocalServerChatClient.ChatMessage.User
        assertEquals("make it blue", last.text)
        val answer = history[history.size - 2] as LocalServerChatClient.ChatMessage.Assistant
        assertEquals("Here is your flower.", answer.content)
    }

    @Test fun eagerReplayConversionAlsoDropsRawRecord() {
        val turns = ConversationStore.toHistoryTurns(savedImageConversation())
        assertNoRawRecord(ServerFirstChatBridge.restoreMessagesFromHistoryTurns(turns))
    }
}
