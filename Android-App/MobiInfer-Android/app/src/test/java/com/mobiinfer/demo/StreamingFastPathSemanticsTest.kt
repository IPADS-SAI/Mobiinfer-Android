package com.mobiinfer.demo

import com.mobiinfer.demo.tools.AgentToolsProtocol
import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * Boundary cases for the markup-free fast paths in the streaming helpers.
 * Marker-bearing text must continue through the original parsers unchanged.
 */
class StreamingFastPathSemanticsTest {

    @Test
    fun assistantReplyPlainFastPathMatchesBothGenerationStates() {
        val plain = "Plain \"quoted\" prose with `inline code`, a list:\n- one\n- two\n" +
            "```kotlin\nval x = 1\n```\nNo angle brackets here."
        for (isGenerating in listOf(false, true)) {
            assertEquals(AssistantReply(null, plain), AssistantReply.parse(plain, isGenerating))
        }
    }

    @Test
    fun assistantReplyAngleWithoutThinkMarkerStillUsesTheFallbackPathUnchanged() {
        for (text in listOf("1 < 2", "a <not-a-tag> b")) {
            for (isGenerating in listOf(false, true)) {
                assertEquals(AssistantReply(null, text), AssistantReply.parse(text, isGenerating))
            }
        }
        assertEquals(
            AssistantReply("reasoning", "answer"),
            AssistantReply.parse("<think>reasoning</think>\nanswer"),
        )
    }

    @Test
    fun stripToolCallsPlainAndSingleMarkerClassInputsAreUntouched() {
        val plain = "Plain \"quoted\" text with `code`, | a pipe and {a brace} but no tool markers"
        assertEquals(plain, AgentToolsProtocol.stripToolCalls(plain))

        val angleOnly = "1 < 2 and an <unknown> tag"
        assertEquals(angleOnly, AgentToolsProtocol.stripToolCalls(angleOnly))

        val braceOnly = "{\"value\":1} and another {brace"
        assertEquals(braceOnly, AgentToolsProtocol.stripToolCalls(braceOnly))
    }

    @Test
    fun stripToolCallsStillRemovesAnActualMarker() {
        val call = """<tool_call>{"id":"call_42","name":"web_search","arguments":"{\"query\":\"hello world\",\"max_results\":2}"}</tool_call>"""
        assertEquals("Checking the web...", AgentToolsProtocol.stripToolCalls("Checking the web...\n$call"))
    }
}
