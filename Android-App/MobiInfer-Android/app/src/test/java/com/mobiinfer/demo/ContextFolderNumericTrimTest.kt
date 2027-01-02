package com.mobiinfer.demo

import org.junit.Assert.assertTrue
import org.junit.Test

class ContextFolderNumericTrimTest {

    private fun numericTable(rows: Int): String = buildString {
        for (i in 0 until rows) {
            append(String.format(java.util.Locale.US, "%06d,%08.2f,%07d\n", i, i * 13.37, i * 7919))
        }
    }

    @Test
    fun numericToolResultIsTrimmedToItsBudgetNotCollapsed() {
        val tool = LocalServerChatClient.ChatMessage.Tool(
            toolCallId = "call_1",
            content = numericTable(400),
            name = "web_fetch",
        )
        val budget = 1200
        val before = ContextFolder.estimateMessageTokens(tool)
        val trimmed = ContextFolder.trimCurrentToolMessagesToBudget(listOf(tool), budget).single()
        val after = ContextFolder.estimateMessageTokens(trimmed)
        println("numeric tool trim: before=$before budget=$budget after=$after")
        assertTrue("must fit budget: $after", after <= budget)
        assertTrue("numeric tool result collapsed to $after tokens for a $budget-token budget", after >= budget / 2)
    }

    @Test
    fun foldKeepsUsefulShareOfParallelNumericToolResultsOn8kContext() {
        // Three parallel (MAX_TOOL_CALLS_PER_ROUND) MCP / web tool calls, each returning the default 8000-char cap of numeric data.
        val calls = (1..3).map { LocalServerChatClient.ToolCall("call_$it", "quotes", "{\"symbol\":\"S$it\"}") }
        val history = listOf(
            LocalServerChatClient.ChatMessage.User("Compare the daily closing prices of these three stocks."),
            LocalServerChatClient.ChatMessage.Assistant(content = null, toolCalls = calls),
        )
        val tools = calls.map { LocalServerChatClient.ChatMessage.Tool(it.id, numericTable(333), "quotes") }
        val result = ContextFolder.fold(
            systemPrompt = "You are a helpful assistant.",
            history = history,
            currentMessages = tools,
            contextSize = 8192,
        )
        val sent = result.messages.takeLast(3).map { it as LocalServerChatClient.ChatMessage.Tool }
        val before = tools.sumOf { ContextFolder.estimateMessageTokens(it) }
        val after = sent.sumOf { ContextFolder.estimateMessageTokens(it) }
        println("fold 8K x3: chars=${tools[0].content.length} before=$before after=$after total=${result.stats.foldedEstTokens}")
        assertTrue("prompt must fit", result.stats.foldedEstTokens <= 8192)
        assertTrue("current tool results collapsed to $after tokens in an 8K context", after >= 2000)
    }

    @Test
    fun emergencyRetryKeepsUsefulShareOfNumericToolResultOn4kContext() {
        val call = LocalServerChatClient.ToolCall("call_1", "quotes", "{\"symbol\":\"S1\"}")
        val history = listOf(
            LocalServerChatClient.ChatMessage.User("What was the highest close this year?"),
            LocalServerChatClient.ChatMessage.Assistant(content = null, toolCalls = listOf(call)),
        )
        val tool = LocalServerChatClient.ChatMessage.Tool(call.id, numericTable(333), "quotes")
        val result = ContextFolder.fold(
            systemPrompt = "You are a helpful assistant.",
            history = history,
            currentMessages = listOf(tool),
            contextSize = 4096,
            forceCompact = true,
        )
        val sent = result.messages.last() as LocalServerChatClient.ChatMessage.Tool
        val after = ContextFolder.estimateMessageTokens(sent)
        println("force 4K: before=${ContextFolder.estimateMessageTokens(tool)} after=$after total=${result.stats.foldedEstTokens}")
        assertTrue("prompt must fit", result.stats.foldedEstTokens <= 4096)
        assertTrue("emergency retry collapsed current tool result to $after tokens", after >= 900)
    }
}
