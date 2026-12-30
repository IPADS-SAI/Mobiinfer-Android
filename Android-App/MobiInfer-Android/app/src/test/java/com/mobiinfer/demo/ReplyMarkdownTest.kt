package com.mobiinfer.demo

import org.json.JSONArray
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ReplyMarkdownTest {
    @get:Rule val temp = TemporaryFolder()
    private val answer = ChatMessage.AiMessage(
        id = 7, text = "<think>PRIVATE-REASONING</think>\n# Hello\n\n**final**", replyComplete = true,
        toolSummary = "PRIVATE-TOOL", toolDetails = "PRIVATE-PARAMETERS",
        metrics = InferenceMetrics(123, 44.0, 6.0, 4567),
    )

    private fun roundTrip(rows: List<ChatMessage>): List<ChatMessage> {
        val file = temp.newFile()
        file.writeText(ConversationStore.messagesJson(rows).toString())
        return requireNotNull(ConversationStore.readMessages(file) { null })
    }

    @Test fun onlyTheChosenAnswerMatchesOneTapCopyAndNoOtherConversationFields() {
        val rows = listOf(
            ChatMessage.UserMessage(1, "PRIVATE-FIRST"),
            ChatMessage.AiMessage(2, "PRIVATE-HISTORY", replyComplete = true),
            ChatMessage.UserMessage(6, "PRIVATE-QUESTION", documentName = "PRIVATE-DOCUMENT"),
            answer,
            ChatMessage.UserMessage(8, "PRIVATE-NEXT"),
        )
        val normalized = MarkdownEscape.normalizeResponseText(AssistantReply.parse(answer.text).answer)
        val export = requireNotNull(ReplyMarkdown.extract(answer, normalized))
        val markdown = ReplyFileTarget(answer, "chat", 9, export).snapshot("chat", 9, rows)
        assertEquals("# Hello\n\n**final**", markdown)
        assertEquals(normalized, markdown)
        assertFalse(export.contains("PRIVATE"))
        val staged = ReplyFileExport.stage(temp.root, export)
        assertFalse(staged.name.contains("PRIVATE"))
        assertArrayEquals(export.toByteArray(), staged.readBytes())
    }

    @Test fun boundMarkdownRequiresACompletedNonemptyAnswer() {
        val markdown = "# Ready\n\n- first"
        val row = answer.copy(text = "<think>private</think>\n# Ready\n\n- first")
        assertEquals(markdown, ReplyMarkdown.extract(row, markdown))
        assertNull(ReplyMarkdown.extract(row.copy(isGenerating = true), markdown))
        assertNull(ReplyMarkdown.extract(row.copy(text = "<think>private</think>"), ""))
        assertNull(ReplyMarkdown.extract(row, " \n"))
    }

    @Test fun aCompletionSignalSurvivesDiskButInterruptionAndLegacyRowsStayIneligible() {
        val rows = listOf(
            answer,
            answer.copy(id = 8, isGenerating = true),
            answer.copy(id = 9, waitingForImage = true),
            answer.copy(id = 10, status = "Stopped"),
            answer.copy(id = 11, status = "Error"),
            answer.copy(id = 12, replyComplete = false), // output limit with metrics but no status
            answer.copy(id = 13, isLoadingPlaceholder = true),
        )
        val reopened = roundTrip(rows).filterIsInstance<ChatMessage.AiMessage>()
        assertEquals(6, reopened.size)
        assertEquals("# Hello\n\n**final**", ReplyMarkdown.extract(reopened.first()))
        for (row in reopened.drop(1)) {
            assertFalse(row.replyComplete)
            assertFalse(row.isGenerating)
            assertNull(ReplyMarkdown.extract(row))
        }
        val json = JSONArray(ConversationStore.messagesJson(listOf(answer)).toString())
        val file = temp.newFile()
        for (bad in listOf(null, "true", 1, false)) {
            json.getJSONObject(0).put("replyComplete", bad)
            file.writeText(json.toString())
            val old = ConversationStore.readMessages(file) { null }!!.single() as ChatMessage.AiMessage
            assertFalse(old.replyComplete)
            assertEquals(answer.text, old.text)
            assertEquals(answer.metrics, old.metrics)
            assertNull(ReplyMarkdown.extract(roundTrip(listOf(old)).single() as ChatMessage.AiMessage))
        }
    }

    @Test fun identicalIdsAndTextDoNotAuthorizeAnOldMenuInAnotherConversation() {
        val old = ReplyFileTarget(answer, "A", 1, requireNotNull(ReplyMarkdown.extract(answer)))
        val rebound = answer.copy()
        assertNull(old.snapshot("B", 1, listOf(answer)))
        assertNull(old.snapshot("A", 3, listOf(answer)))
        assertNull(old.snapshot("A", 1, listOf(rebound)))
        assertNull(old.snapshot("A", 1, emptyList()))
        assertFalse(ChatAdapter.DiffCallback().areContentsTheSame(answer, rebound))
        assertFalse(ChatAdapter.DiffCallback().areContentsTheSame(answer.copy(replyComplete = false), answer))
        assertNotNull(ReplyFileTarget(rebound, "B", 2, requireNotNull(ReplyMarkdown.extract(rebound))).snapshot("B", 2, listOf(rebound)))
    }

    @Test fun normalizedMarkdownPreservesLiteralCodeTagsTablesUnicodeAndDuplicateAnswers() {
        val cases = listOf(
            "4\n</think>\n\n4" to "4",
            "秘密\n</think>\n\n结果" to "结果",
            "<think>hidden</think>\nA\\n\\n## B" to "A\n\n## B",
            "简体中文 繁體中文 schön ✨😀" to "简体中文 繁體中文 schön ✨😀",
            "| A | B |\r\n|---|---|\r\n|1|2|" to "| A | B |\r\n|---|---|\r\n|1|2|",
        )
        for ((raw, expected) in cases) {
            assertEquals(expected, ReplyMarkdown.extract(answer.copy(text = raw)))
        }
        for (literal in listOf(
            "```xml\n<think>example</think>\n<tool_response>sample</tool_response>\n```",
            "~~~~html\n<tool_call>\n```\n</tool_call>\n~~~~",
            "Write `<think>`, ``<tool_call>`` or `<tool_response>`.",
            "```json\n{\n  \"name\":\"generate_image\",\n  \"arguments\":{}\n}\n```",
            "```json\n{\"name\":\"fn\",\"arguments\":{}}\n```",
        )) {
            assertEquals(literal, ReplyMarkdown.extract(answer.copy(text = literal)))
        }
    }

    @Test fun incompleteThoughtsAndResidualToolMessagesCannotBecomeSharedFiles() {
        for (text in listOf(
            "<think>one<think>two</think>still hidden",
            "before\n```xml\n<tool_response>private</tool_response>",
            "前言\\n\\n# 内容<think>未闭合",
            "{\n  \"name\":\"generate_image\",\n  \"arguments\":{\"prompt\":\"private\"}\n}",
            "", "  ", "<think>secret</think>", "secret\n</think>\n", "prefix<think>secret",
            "<think>one</think>ok<think>two</think>", "text <tool_call>", "text <function name=\"secret\">",
            "<tool_response name=\"x\">data</tool_response>", "text <|tool_call_start|>foo",
            "Use `literal` followed by <think>secret</think>", "x `<tool_response>secret",
            "{\"name\":\"private\",\"arguments\":{}}",
        )) assertNull(text, ReplyMarkdown.extract(answer.copy(text = text)))
    }
}
