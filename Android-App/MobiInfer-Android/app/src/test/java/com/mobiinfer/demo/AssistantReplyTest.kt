package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Test

class AssistantReplyTest {
    @Test
    fun qwenClosingLineWithoutOpeningTagDoesNotDuplicateTheAnswer() {
        // Captured on Qwen3-30B-A3B after a 3,627-token prompt.
        val raw = "4\n</think>\n\n4"
        assertEquals(AssistantReply(null, "4"), AssistantReply.parse(raw))
        assertEquals(null to "4", ConversationMarkdownExporter.splitThinkingBlock(raw))
        assertEquals("4", ServerFirstChatBridge.stripThinkBlock(raw))
    }

    @Test
    fun closingLineKeepsDistinctReasoningSeparateAndSurvivesAnInterruptedAnswer() {
        val raw = "计算一下\r\n</think>\r\n\r\n42"
        assertEquals(AssistantReply("计算一下", "42"), AssistantReply.parse(raw))
        assertEquals("42", ServerFirstChatBridge.stripThinkBlock(raw))
        assertEquals(AssistantReply(null, "42"), AssistantReply.parse("</think>\n\n42"))
        assertEquals(AssistantReply(null, "42"), AssistantReply.parse("42\n</think>"))
        assertEquals(AssistantReply(null, "42"), AssistantReply.parse("42\n</thi", isGenerating = true))
    }

    @Test
    fun literalExamplesRemainIntact() {
        for (raw in listOf(
            "Here is a literal </think> tag.",
            "Use `</think>` here.",
            "```xml\n</think>\n```\n\nexample",
            "~~~\n</think>\n~~~",
            "example\n\n    </think>\n\nmore",
            "Example\n```xml\n<think>\ntext\n</think>\n```",
        )) {
            assertEquals(AssistantReply(null, raw), AssistantReply.parse(raw))
            assertEquals(raw, ServerFirstChatBridge.stripThinkBlock(raw))
        }
    }

    @Test
    fun thinkingStreamsBeforeAnswerAndHidesSplitTags() {
        assertEquals(AssistantReply(null, ""), AssistantReply.parse("<thi", isGenerating = true))
        assertEquals(
            AssistantReply("整理数据", "", isThinking = true),
            AssistantReply.parse("<think>整理数据</thi", isGenerating = true),
        )
        assertEquals(
            AssistantReply("整理数据", "第一行"),
            AssistantReply.parse("<think>整理数据</think>\n第一行", isGenerating = true),
        )
    }

    @Test
    fun stoppedThinkingKeepsItsContentAndAnEmptyStopHasNoThoughtBlock() {
        assertEquals(AssistantReply("整理数据", ""), AssistantReply.parse("<think>整理数据</th"))
        assertEquals(AssistantReply(null, ""), AssistantReply.parse("<think>\n"))
    }
}
