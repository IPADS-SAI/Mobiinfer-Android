package com.mobiinfer.demo

import com.mobiinfer.demo.math.MarkdownMathExtractor
import com.mobiinfer.demo.math.MarkdownMathPlugin
import org.commonmark.ext.gfm.tables.TablesExtension
import org.commonmark.node.AbstractVisitor
import org.commonmark.node.Code
import org.commonmark.node.FencedCodeBlock
import org.commonmark.node.IndentedCodeBlock
import org.commonmark.parser.Parser
import org.junit.Assert.*
import org.junit.Test

class MarkdownMathStreamingTest {
    private val plainParser = Parser.builder().build()
    private val tableParser = Parser.builder().extensions(listOf(TablesExtension.create())).build()
    private val corpus = listOf(
        "- ```python\n\n  value = \"${'$'}x${'$'}\"\n  ```\n\n${'$'}y${'$'}",
        "> ~~~\n> ${'$'}${'$'}x${'$'}${'$'}\n> ~~~\n\n\\(y\\)",
        "Example:\n\n    \\[x\\]\n\n\\[y\\]",
        "Use ``literal ` ${'$'}x${'$'} `` then ${'$'}y${'$'}.",
        "| A | B |\n|---|---|\n| ``${'$'}x${'$'}`` | ${'$'}y${'$'} |\nTail.",
        // Cancellation before the closing fence keeps the code literal too.
        "1. Example:\n\n    ~~~\n    ${'$'}x${'$'}",
    )

    private fun codeLiterals(text: String, tables: Boolean): List<String> {
        val result = mutableListOf<String>()
        (if (tables) tableParser else plainParser).parse(text).accept(object : AbstractVisitor() {
            override fun visit(code: Code) { result.add(code.literal) }
            override fun visit(code: FencedCodeBlock) { result.add(code.literal) }
            override fun visit(code: IndentedCodeBlock) { result.add(code.literal) }
        })
        return result
    }

    @Test fun everyPartialReplyPreservesRecognizedCode() {
        for (raw in corpus) for (end in 1..raw.length) {
            val partial = raw.substring(0, end)
            val answer = MarkdownEscape.normalizeResponseText(AssistantReply.parse(partial, true).answer)
            val plan = StreamingTableMarkdown.plan(answer, true)
            val extracted = MarkdownMathExtractor.extract(plan.committedText)
            assertEquals(partial, codeLiterals(plan.committedText, plan.useTablePlugin),
                codeLiterals(extracted.markdown, plan.useTablePlugin))
        }
    }

    @Test fun streamedAndCancelledRepliesConvergeToFreshFinalPreprocessing() {
        for (raw in corpus) {
            val plugin = MarkdownMathPlugin.create()
            var cachedText: String? = null
            var cachedTables = false
            var rendered = ""
            var tail: String? = null
            // Match the ChatAdapter committed-text/table-mode cache, including finalization.
            fun update(text: String, generating: Boolean) {
                val answer = MarkdownEscape.normalizeResponseText(AssistantReply.parse(text, generating).answer)
                val plan = StreamingTableMarkdown.plan(answer, generating)
                if (cachedText != plan.committedText || cachedTables != plan.useTablePlugin) {
                    rendered = plugin.processMarkdown(plan.committedText)
                    cachedText = plan.committedText
                    cachedTables = plan.useTablePlugin
                }
                tail = plan.pendingTailText
            }
            for (end in 1..raw.length) update(raw.substring(0, end), true)
            update(raw, false)
            val answer = MarkdownEscape.normalizeResponseText(AssistantReply.parse(raw, false).answer)
            val expected = MarkdownMathExtractor.extract(answer)
            assertEquals(raw, MarkdownMathPlugin.create().processMarkdown(answer), rendered)
            assertEquals(raw, expected.markdown, rendered)
            assertEquals(raw, codeLiterals(answer, true), codeLiterals(rendered, true))
            assertEquals(raw, if (raw == corpus.last()) emptyList<String>() else listOf("y"),
                expected.segments.map { it.latex })
            assertNull(raw, tail)
        }
    }
}
