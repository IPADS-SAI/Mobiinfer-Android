package com.mobiinfer.demo.tools

import com.mobiinfer.demo.LocalServerChatClient
import com.mobiinfer.demo.imagegen.ImageTool
import com.mobiinfer.demo.imagegen.SystemPrompts
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AgentToolsSchemaBudgetTest {
    @Test
    fun mcpOffPreservesImageAndNoToolPayloads() {
        val disabled = select(emptyList(), contextLength = 1024, builtIns = false)
        assertNull(disabled.json)
        assertEquals(0, disabled.includedMcpTools)
        assertEquals(0, disabled.omittedMcpTools)
        assertEquals(0, disabled.estimatedSchemaTokens)

        assertEquals(
            SystemPrompts.toolSchemasJson(true),
            AgentToolsProtocol.composeToolSchemasJson(true, false, false, contextLength = 1024),
        )
    }

    @Test
    fun smallCatalogRetainsAllDescriptionsAndParameterSchemas() {
        val tools = (1..5).map { tool(it) }
        val selection = select(tools, contextLength = 8192)

        assertEquals(5, selection.includedMcpTools)
        assertEquals(0, selection.omittedMcpTools)
        val mcpFunctions = functions(selection).drop(2)
        assertEquals(tools.map { it.namespacedName }, mcpFunctions.map { it["name"] })
        for ((tool, function) in tools.zip(mcpFunctions)) {
            assertEquals(tool.description, function["description"])
            assertEquals(LocalServerChatClient.MinimalJson.parse(tool.inputSchemaJson), function["parameters"])
        }
    }

    @Test
    fun largeCatalogIsBoundedAndPrioritizesBuiltInsInStableOrder() {
        val tools = largeCatalog()
        val unbounded = tools.joinToString(",", "[", "]", transform = AgentToolsProtocol::mcpToolSchemaJson)
        assertTrue(estimate(unbounded) >= 28_689)

        val selection = select(tools, contextLength = 32768)
        assertEquals(4096, selection.budgetTokens)
        assertTrue(selection.includedMcpTools > 0)
        assertTrue(selection.omittedMcpTools > 0)
        assertEquals(152, selection.includedMcpTools + selection.omittedMcpTools)
        assertTrue(selection.estimatedSchemaTokens <= selection.budgetTokens)
        assertEquals(estimate(requireNotNull(selection.json)), selection.estimatedSchemaTokens)
        assertEquals(selection, select(tools.reversed(), contextLength = 32768))

        val functions = functions(selection)
        val expectedMcpNames = tools.sortedBy { it.namespacedName }.take(selection.includedMcpTools)
            .map { it.namespacedName }
        assertEquals(
            listOf(ImageTool.NAME, WebFetchTool.TOOL_NAME) + expectedMcpNames,
            functions.map { it["name"] },
        )
    }

    @Test
    fun budgetScalesWithContextAndUsesBoundedFallback() {
        val tools = largeCatalog()
        val at4k = select(tools, contextLength = 4096)
        val at8k = select(tools, contextLength = 8192)
        assertEquals(1024, at4k.budgetTokens)
        assertEquals(2048, at8k.budgetTokens)
        assertTrue(at4k.estimatedSchemaTokens <= at4k.budgetTokens)
        assertTrue(at8k.estimatedSchemaTokens <= at8k.budgetTokens)
        assertTrue(at4k.includedMcpTools < at8k.includedMcpTools)
        assertEquals(at4k, select(tools, contextLength = 0))
        assertEquals(at4k, select(tools, contextLength = -1))

        val tiny = select(tools, contextLength = 3)
        assertEquals(0, tiny.budgetTokens)
        assertEquals(0, tiny.includedMcpTools)
        assertEquals(152, tiny.omittedMcpTools)
        assertEquals(emptyList<Map<*, *>>(), functions(tiny))
    }

    @Test
    fun oversizedSchemaIsSkippedAndDescriptionIsTrimmedWithoutSplittingUnicode() {
        val oversized = tool(1, description = "Search", queryHelp = "检索条件".repeat(400))
        val description = "a".repeat(239)
        val compact = tool(2, description = description + "😀 and more")
        val selection = select(listOf(oversized, compact), contextLength = 4096)

        assertEquals(1, selection.includedMcpTools)
        assertEquals(1, selection.omittedMcpTools)
        val function = functions(selection).last()
        assertEquals(compact.namespacedName, function["name"])
        assertEquals(description, function["description"])
        assertEquals(LocalServerChatClient.MinimalJson.parse(compact.inputSchemaJson), function["parameters"])
    }

    private fun select(
        tools: List<McpProtocol.McpToolDescriptor>,
        contextLength: Int,
        builtIns: Boolean = true,
    ): AgentToolsProtocol.ToolSchemaSelection = AgentToolsProtocol.selectToolSchemas(
        imageToolEnabled = builtIns,
        webFetchEnabled = builtIns,
        webSearchEnabled = false,
        mcpTools = tools,
        linuxShellEnabled = false,
        peerAgentEnabled = false,
        contextLength = contextLength,
    )

    private fun functions(selection: AgentToolsProtocol.ToolSchemaSelection): List<Map<*, *>> =
        (LocalServerChatClient.MinimalJson.parse(requireNotNull(selection.json)) as List<*>).map {
            (it as Map<*, *>)["function"] as Map<*, *>
        }

    private fun estimate(json: String): Int = (json.toByteArray(Charsets.UTF_8).size + 2) / 3

    private fun largeCatalog(): List<McpProtocol.McpToolDescriptor> = (1..152).map {
        tool(it, description = "搜索文档与匹配的记录。".repeat(4), queryHelp = "请提供用于检索文档的关键词。".repeat(10))
    }

    private fun tool(
        id: Int,
        description: String = "Look up a document by keyword.",
        queryHelp: String = "Keyword to look up.",
    ): McpProtocol.McpToolDescriptor {
        val name = "search_${id.toString().padStart(3, '0')}"
        return McpProtocol.McpToolDescriptor(
            serverSlug = "docs",
            rawName = name,
            namespacedName = "mcp__docs__$name",
            description = description,
            inputSchemaJson = """{"type":"object","properties":{"query":{"type":"string","description":"$queryHelp"}},"required":["query"],"additionalProperties":false}""",
            annotations = null,
            risk = McpToolClassifier.ToolRisk.READ_ONLY,
        )
    }
}
