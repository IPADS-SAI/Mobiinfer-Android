package com.mobiinfer.demo

import com.mobiinfer.demo.math.MarkdownMathExtractor
import org.commonmark.node.AbstractVisitor
import org.commonmark.node.Code
import org.commonmark.node.FencedCodeBlock
import org.commonmark.node.IndentedCodeBlock
import org.commonmark.parser.Parser
import org.junit.Assert.*
import org.junit.Test

class MarkdownMathCodeRegressionTest {
    private val literalMath = listOf("${'$'}x${'$'}", "${'$'}${'$'}x^2${'$'}${'$'}", "\\(a+b\\)", "\\[c=d\\]")

    private fun assertCodePreserved(raw: String) {
        val extracted = MarkdownMathExtractor.extract(raw)
        assertEquals(raw, extracted.markdown)
        assertTrue(extracted.segments.isEmpty())
    }

    @Test fun nestedTildeFencesPreserveAllMathDelimiters() {
        for (formula in literalMath) {
            assertCodePreserved("1. Example:\n\n    ~~~python\n    formula = \"$formula\"\n    ~~~")
        }
    }

    @Test fun nestedBacktickFencesRemainLiteralWhenInterrupted() {
        for (formula in literalMath) {
            assertCodePreserved("1. Example:\n\n    ```python\n    formula = \"$formula\"")
        }
    }

    @Test fun blankLinesInNestedBacktickFencesDoNotEndCodeProtection() {
        for (formula in literalMath) {
            assertCodePreserved("1. Example:\n\n    ```python\n\n    formula = \"$formula\"\n    ```")
        }
    }

    @Test fun indentedAndTabIndentedCodeRemainLiteral() {
        for (indent in listOf("    ", "\t", " \t")) {
            for (formula in literalMath) assertCodePreserved("Example:\n\n${indent}formula = \"$formula\"")
        }
    }

    @Test fun quotedFencesAndQuotedIndentedCodeRemainLiteral() {
        for (formula in literalMath) {
            assertCodePreserved("> ~~~python\n> formula = \"$formula\"\n> ~~~")
            assertCodePreserved("> Example:\n>\n>     formula = \"$formula\"")
        }
    }

    @Test fun preservesCrlfUnicodeAndMathAfterNestedCode() {
        val raw = "1. 示例：😀\r\n\r\n    ~~~python\r\n    formula = \"${'$'}x${'$'}\"\r\n    ~~~\r\n\r\n结果：${'$'}y^2${'$'}。"
        val extracted = MarkdownMathExtractor.extract(raw)
        assertEquals(listOf("y^2"), extracted.segments.map { it.latex })
        val code = mutableListOf<String>()
        Parser.builder().build().parse(extracted.markdown).accept(object : AbstractVisitor() {
            override fun visit(node: FencedCodeBlock) { code.add(node.literal) }
        })
        assertEquals(listOf("formula = \"${'$'}x${'$'}\"\n"), code)
    }

    @Test fun legitimateMathInListContinuationStillRenders() {
        val raw = "1. Formula:\n\n    ${'$'}x^2${'$'}\n\n    More text."
        assertEquals(listOf("x^2"), MarkdownMathExtractor.extract(raw).segments.map { it.latex })
    }

    @Test fun sourceMarkersAndEscapedBackticksDoNotCollideWithProtection() {
        val raw = "\uE000MBM:code:9\uE001\n\n    formula = \"${'$'}x${'$'}\"\n\nOutside ${'$'}y${'$'} and \\`literal\\`."
        val extracted = MarkdownMathExtractor.extract(raw)
        assertEquals(listOf("y"), extracted.segments.map { it.latex })
        assertTrue(extracted.markdown.contains("\uE000MBM:code:9\uE001"))
        assertTrue(extracted.markdown.contains("formula = \"${'$'}x${'$'}\""))
    }

    @Test fun anOpenerOutsideCodeCannotConsumeADelimiterInsideCode() {
        for (raw in listOf(
            "The cost is $5; use `x${'$'}y`.",
            "An unmatched ${'$'}${'$'} before `x${'$'}${'$'}y`.",
            "An unmatched \\( before `x\\)y`.",
            "An unmatched \\[ before `x\\]y`.",
        )) assertCodePreserved(raw)
    }

    @Test fun embeddedListFenceDoesNotHideMathAfterItsClosingFence() {
        val raw = "- ```python\n\n  formula = \"${'$'}x${'$'}\"\n  ```\n\n${'$'}y${'$'}"
        val result = MarkdownMathExtractor.extract(raw)
        assertEquals(listOf("y"), result.segments.map { it.latex })
        assertTrue(result.markdown.contains("formula = \"${'$'}x${'$'}\""))
    }

    @Test fun codeLiteralsMatchCommonMarkAcrossContainerAndDelimiterCombinations() {
        val parser = Parser.builder().build()
        fun codeLiterals(raw: String): List<String> {
            val literals = mutableListOf<String>()
            parser.parse(raw).accept(object : AbstractVisitor() {
                override fun visit(code: Code) { literals.add(code.literal) }
                override fun visit(code: FencedCodeBlock) { literals.add(code.literal) }
                override fun visit(code: IndentedCodeBlock) { literals.add(code.literal) }
            })
            return literals
        }
        val contexts: List<(String) -> String> = listOf(
            { code -> "~~~python\n$code\n~~~" },
            { code -> "```python\n$code\n```" },
            { code -> "1. Example:\n\n    ~~~python\n${code.prependIndent("    ")}\n    ~~~" },
            { code -> "1. Example:\n\n    ```python\n${code.prependIndent("    ")}\n    ```" },
            { code -> "- ~~~python\n${code.prependIndent("  ")}\n  ~~~" },
            { code -> "- ```python\n${code.prependIndent("  ")}\n  ```" },
            { code -> "> ~~~python\n${code.prependIndent("> ")}\n> ~~~" },
            { code -> "Example:\n\n${code.prependIndent("    ")}" },
        )
        var checked = 0
        for (context in contexts) for (formula in literalMath) for (blank in listOf("", "\n")) {
            val raw = context("${blank}formula = \"$formula\"\n# 😀") + "\n\nOutside ${'$'}y${'$'}."
            val before = codeLiterals(raw)
            assertFalse(before.isEmpty())
            val extracted = MarkdownMathExtractor.extract(raw)
            assertEquals(raw, before, codeLiterals(extracted.markdown))
            assertEquals(listOf("y"), extracted.segments.map { it.latex })
            checked++
        }
        assertEquals(64, checked)
    }

    @Test fun veryLongSingleCodeLineKeepsEveryLiteralAndTheFollowingEquation() {
        val line = ("${'$'}x${'$'}" + "a".repeat(100)).repeat(1000)
        val raw = "1. Example:\n\n    ~~~\n    $line\n    ~~~\n\n${'$'}y${'$'}"
        val result = MarkdownMathExtractor.extract(raw)
        assertEquals("Only the equation outside code should be extracted", 1, result.segments.size)
        assertEquals("y", result.segments.single().latex)
        assertTrue(result.markdown.contains(line))
    }

    @Test fun multiBacktickSpansKeepLiteralMathAndSingleBackticks() {
        for (ticks in listOf("``", "```", "````")) for (formula in literalMath) {
            val code = "$ticks before ` $formula ` after $ticks"
            val raw = "Use $code, then ${'$'}y${'$'}."
            val result = MarkdownMathExtractor.extract(raw)
            assertEquals(listOf("y"), result.segments.map { it.latex })
            assertTrue(result.markdown.contains(code))
        }
        // A backtick escaped in prose is not the start of a code span.
        val raw = "Escaped \\` then ${'$'}x${'$'}, followed by `code`."
        assertEquals(listOf("x"), MarkdownMathExtractor.extract(raw).segments.map { it.latex })
    }

    @Test fun allRealMathDelimitersStillRenderAlongsideCode() {
        val prefix = "> 1. Example:\n>\n>        literal ${'$'}code${'$'}\n\n"
        for ((index, formula) in literalMath.withIndex()) {
            val result = MarkdownMathExtractor.extract(prefix + formula)
            assertTrue(result.markdown.startsWith(prefix))
            assertEquals(formula, result.segments.single().rawSource)
            assertEquals(index == 1 || index == 3, result.segments.single().isDisplay)
        }
    }

    @Test fun fenceInfoAndMultilineCodeSpansKeepMathLiteral() {
        for (formula in literalMath) {
            assertCodePreserved("~~~ $formula\nbody\n~~~")
            assertCodePreserved("Use ``first\n$formula ` last``.")
        }
        // Blank lines end paragraphs; unmatched ticks must not hide later math.
        val raw = "Use ``first\n\n${'$'}x${'$'}\n\nlast``."
        assertEquals(listOf("x"), MarkdownMathExtractor.extract(raw).segments.map { it.latex })
    }

}
