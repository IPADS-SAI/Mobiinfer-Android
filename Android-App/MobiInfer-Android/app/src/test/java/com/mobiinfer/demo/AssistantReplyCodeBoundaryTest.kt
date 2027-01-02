package com.mobiinfer.demo

import com.mobiinfer.demo.tools.AgentToolsProtocol
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

/** Literal tags in indented code are answer text, even with thinking disabled. */
class AssistantReplyCodeBoundaryTest {
    @get:Rule val temp = TemporaryFolder()

    private val literalAnswer = "Opening tag example:\n\n    <think>\n\nThis is literal code."

    private fun roundTrip(raw: String): List<ChatMessage> {
        val rows = listOf(
            ChatMessage.UserMessage(1, "Show the opening tag as indented code."),
            ChatMessage.AiMessage(2, raw, replyComplete = true),
        )
        val file = temp.newFile()
        file.writeText(ConversationStore.messagesJson(rows).toString())
        return requireNotNull(ConversationStore.readMessages(file))
    }

    @Test fun indentedCodeRemainsVisibleWithThinkingOff() {
        val bridge = ServerFirstChatBridge()
        val (request, _) = bridge.buildTurnRequest("qwen4", "Show an indented code example.", 128, false, 0.6f)
        assertEquals(false, request.enableThinking)
        val formatter = ServerFirstChatBridge.StreamChunkFormatter()
        val raw = formatter.onContentDelta(literalAnswer) + formatter.onCompleted(emptyList())
        assertEquals(literalAnswer, AgentToolsProtocol.stripToolCalls(raw))
        // This answer also supplies ChatAdapter's one-tap Copy action.
        assertEquals(AssistantReply(null, literalAnswer), AssistantReply.parse(raw))
        assertEquals(literalAnswer, MarkdownEscape.normalizeResponseText(AssistantReply.parse(raw).answer))
    }

    @Test fun indentedCodeIsNotRemovedFromNextTurnRequest() {
        val bridge = ServerFirstChatBridge()
        bridge.commitTurn(LocalServerChatClient.ChatMessage.User("Show an indented code example."), literalAnswer)
        val (request, _) = bridge.buildTurnRequest("qwen4", "Repeat the example.", 128, false, 0.6f)
        val json = JSONObject(LocalServerChatClient.serializeChatRequest(request))
        assertEquals(literalAnswer, json.getJSONArray("messages").getJSONObject(1).getString("content"))
    }

    @Test fun savedConversationKeepsCodeWhenReopenedAndContinued() {
        val rows = roundTrip(literalAnswer)
        val saved = rows.last() as ChatMessage.AiMessage
        assertEquals(literalAnswer, saved.text)
        assertEquals(AssistantReply(null, literalAnswer), AssistantReply.parse(saved.text))
        val restored = ServerFirstChatBridge()
        restored.restoreTurns(ConversationStore.toHistoryTurns(rows).map { it to emptyList<ByteArray>() })
        val (request, _) = restored.buildTurnRequest("qwen4", "Continue.", 128, false, 0.6f)
        assertEquals(literalAnswer, (request.messages[1] as LocalServerChatClient.ChatMessage.Assistant).content)
    }

    @Test fun conversationExportKeepsIndentedCodeInTheAnswer() {
        assertEquals(null to literalAnswer, ConversationMarkdownExporter.splitThinkingBlock(literalAnswer))
        val result = ConversationMarkdownExporter.export(
            ConversationMarkdownExporter.fromChatMessages(roundTrip(literalAnswer)), "Qwen", "2027-01-01",
        )!!
        assertTrue(result.markdown.contains(literalAnswer))
        assertFalse(result.markdown.contains("<summary>Thinking</summary>"))
    }

    @Test fun spacesTabsAndEmbeddedTagsInIndentedCodeRemainLiteral() {
        for (indent in listOf("    ", "        ", "\t", " \t", "  \t")) {
            for (code in listOf("<think>", "print('<think>')", "<think>example</think>")) {
                val raw = "Example:\n\n$indent$code\n\nEnd."
                assertEquals(raw, AssistantReply(null, raw), AssistantReply.parse(raw))
            }
        }
        val crlf = literalAnswer.replace("\n", "\r\n")
        assertEquals(AssistantReply(null, crlf), AssistantReply.parse(crlf))
    }

    @Test fun streamingKeepsLiteralPartialTagsInsideIndentedCode() {
        val prefix = "Example:\n\n    "
        for (n in 1.."<think>".length) {
            val raw = prefix + "<think>".take(n)
            assertEquals(raw, AssistantReply(null, raw), AssistantReply.parse(raw, isGenerating = true))
        }
    }

    @Test fun streamingPartialTagBoundaries() {
        // Literal after inline code, a fence, or a tab that reaches column 4.
        for (prefix in listOf("Use `x` like\n", "```\n", "~~~\n", "   \t")) {
            for (n in 1 until "<think>".length) {
                val raw = prefix + "<think>".take(n)
                assertEquals(raw, AssistantReply(null, raw), AssistantReply.parse(raw, isGenerating = true))
            }
        }
        // Up to three spaces is not code: a partial opening tag is still held back.
        for (spaces in 0..3) {
            val raw = "Example:\n\n" + " ".repeat(spaces) + "<thi"
            assertFalse(raw, AssistantReply.parse(raw, isGenerating = true).answer.contains("<thi"))
        }
    }

    @Test fun stoppingAnIndentedCodeAnswerDoesNotExcludeItsUserTurn() {
        val raw = "    <think>\n    example text"
        assertEquals(AssistantReply(null, raw), AssistantReply.parse(raw))
        assertFalse(ChatPromptExecutionCoordinator.shouldExcludeUserOnCancel(raw))
    }

    @Test fun realReasoningIsParsedEvenIfTheThinkingPreferenceWasOff() {
        for (thinking in listOf(false, true)) {
            val bridge = ServerFirstChatBridge()
            val (request, user) = bridge.buildTurnRequest("qwen4", "Hello", 128, thinking, 0.6f)
            assertEquals(thinking, request.enableThinking)
            val raw = "<think>analysis fixture</think>\nFinal answer."
            assertEquals(AssistantReply("analysis fixture", "Final answer."), AssistantReply.parse(raw))
            bridge.commitTurn(user, raw)
            val reply = bridge.snapshotMessages().last() as LocalServerChatClient.ChatMessage.Assistant
            // Whether history keeps reasoning_content is the bridge's policy
            // (dev 197b27d5 preserves it); this test only pins that the parsed
            // reasoning never leaks into the replayed answer text.
            assertEquals("Final answer.", reply.content)
        }
    }

    @Test fun emptyAndInterruptedRealReasoningKeepExistingBehavior() {
        assertEquals(AssistantReply(null, "Final answer."), AssistantReply.parse("<think></think>\nFinal answer."))
        assertEquals(AssistantReply(null, ""), AssistantReply.parse("<thi", true))
        val raw = "<think>analysis with `code`\n</thi"
        assertEquals(AssistantReply("analysis with `code`", "", true), AssistantReply.parse(raw, true))
        assertEquals(AssistantReply("analysis with `code`", ""), AssistantReply.parse(raw))
        assertTrue(ChatPromptExecutionCoordinator.shouldExcludeUserOnCancel(raw))
        val formatter = ServerFirstChatBridge.StreamChunkFormatter()
        val display = formatter.onReasoningDelta("analysis fixture") + formatter.onCompleted(emptyList())
        assertEquals(AssistantReply("analysis fixture", ""), AssistantReply.parse(display))
        val completion = ReplyCompletion()
        completion.record(LocalServerChatClient.StreamEvent.Completed(finishReason = "length"), formatter)
        assertFalse(completion.confirmed)
        val bridge = ServerFirstChatBridge()
        bridge.commitTurn(LocalServerChatClient.ChatMessage.User("Hello"), formatter.accumulatedContent())
        assertFalse(bridge.hasCommittedTurns())
        // A new generation gets a fresh formatter, including after cancellation.
        val retry = ServerFirstChatBridge.StreamChunkFormatter()
        assertEquals(AssistantReply(null, "Final answer."), AssistantReply.parse(retry.onContentDelta("Final answer.")))
    }
}
