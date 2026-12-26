package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Test

class AssistantReplyTest {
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
