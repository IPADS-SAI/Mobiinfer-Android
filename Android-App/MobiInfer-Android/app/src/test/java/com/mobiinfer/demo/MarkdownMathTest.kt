package com.mobiinfer.demo

import com.mobiinfer.demo.math.LatexMathParser
import com.mobiinfer.demo.math.LatexMathParser.AccentKind
import com.mobiinfer.demo.math.LatexMathParser.FontStyle
import com.mobiinfer.demo.math.LatexMathParser.MathNode
import com.mobiinfer.demo.math.LatexMathSpan
import com.mobiinfer.demo.math.MarkdownMathExtractor
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MarkdownMathTest {

    // -------------------------------------------------------------------------
    // MarkdownMathExtractor tests
    // -------------------------------------------------------------------------

    @Test
    fun extractsInlineAndDisplayDelimitersAcrossChineseAndEnglishText() {
        val d = "$"
        val md = """
            设${d}x > 0${d}，则由\(E = mc^2\)可得：
            ${d}${d}
            \int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}
            ${d}${d}
            等价形式为 \[a^2 + b^2 = c^2\]。
        """.trimIndent()

        val extracted = MarkdownMathExtractor.extract(md)
        assertTrue(extracted.hasMath)
        assertEquals(4, extracted.segments.size)

        assertEquals("x > 0", extracted.segments[0].latex)
        assertEquals("\$x > 0\$", extracted.segments[0].rawSource)
        assertFalse(extracted.segments[0].isDisplay)

        assertEquals("E = mc^2", extracted.segments[1].latex)
        assertFalse(extracted.segments[1].isDisplay)

        assertEquals("""\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}""", extracted.segments[2].latex)
        assertTrue(extracted.segments[2].isDisplay)
        assertTrue(extracted.segments[2].standaloneParagraph)

        assertEquals("a^2 + b^2 = c^2", extracted.segments[3].latex)
        assertTrue(extracted.segments[3].isDisplay)
        assertTrue(extracted.segments[3].standaloneParagraph)
    }

    @Test
    fun preservesCurrencyAmountsWithoutFalsePositiveMath() {
        val cases = listOf(
            "The coffee costs $5 and the sandwich costs $10.",
            "苹果$5，香蕉$10，总共$15。",
            "Budget is between $100 and $200 USD.",
            "Escaped \\\$x + y\\\$ should stay literal.",
            "Price: $ 50 to $ 60.",
            "First line costs $5.\nSecond line costs $10.",
        )
        for (text in cases) {
            val res = MarkdownMathExtractor.extract(text)
            assertFalse("Should not extract currency as math: $text", res.hasMath)
            assertEquals(text, res.markdown)
        }
    }

    @Test
    fun skipsFencedCodeBlocksAndInlineCodeSpans() {
        val md = """
            Inline code `${'$'}x + y${'$'}` and double-tick ``${'$'}${'$'}a^2${'$'}${'$'}`` stay raw.

            ```python
            price = "${'$'}x + y${'$'}"
            formula = r"\[a + b\]"
            ```

            ~~~bash
            echo "${'$'}${'$'}not_math${'$'}${'$'}"
            ~~~

            Real formula: ${'$'}\alpha + \beta${'$'}.
        """.trimIndent()

        val extracted = MarkdownMathExtractor.extract(md)
        assertEquals(1, extracted.segments.size)
        assertEquals("""\alpha + \beta""", extracted.segments[0].latex)
        assertTrue(extracted.markdown.contains("`\$x + y\$`"))
        assertTrue(extracted.markdown.contains("""formula = r"\[a + b\]""""))
        assertTrue(extracted.markdown.contains("echo \"\$\$not_math\$\$\""))
    }

    @Test
    fun keepsTableBlockquoteAndListContainersIntact() {
        val md = """
            | Name | Formula |
            | --- | --- |
            | Quadratic | ${'$'}${'$'}x = \frac{-b \pm \sqrt{b^2-4ac}}{2a}${'$'}${'$'} |

            > ${'$'}${'$'}E = mc^2${'$'}${'$'}
            - ${'$'}${'$'}a^2 + b^2 = c^2${'$'}${'$'}
        """.trimIndent()

        val extracted = MarkdownMathExtractor.extract(md)
        assertEquals(3, extracted.segments.size)
        for (seg in extracted.segments) {
            assertTrue(seg.isDisplay)
            assertFalse("Container math must not inject paragraph break", seg.standaloneParagraph)
        }
        // Table pipe structure must remain on a single line.
        val tableLine = extracted.markdown.lines().first { it.startsWith("| Quadratic") }
        assertTrue(tableLine.endsWith("|"))
    }

    @Test
    fun ignoresUnclosedDelimitersAndAvoidsSentinelCollision() {
        val unclosed = "Partial stream: \$x + 1 and \$\$\\frac{1}{2 and \\[a+b"
        val res1 = MarkdownMathExtractor.extract(unclosed)
        assertFalse(res1.hasMath)
        assertEquals(unclosed, res1.markdown)

        val adversarial = "\uE000MBM:0\uE001 and \$x^2\$"
        val res2 = MarkdownMathExtractor.extract(adversarial)
        assertEquals(1, res2.segments.size)
        assertTrue(res2.markdown.contains("\uE000MBM:0\uE001"))
        assertFalse(res2.tokenPrefix == "\uE000MBM:")
    }

    // -------------------------------------------------------------------------
    // LatexMathParser tests
    // -------------------------------------------------------------------------

    @Test
    fun parsesQuadraticFormulaWithFracSqrtScriptsAndSymbols() {
        val ast = LatexMathParser.parse("""x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}""")
        assertTrue(ast is MathNode.Row)
        val children = (ast as MathNode.Row).children
        assertEquals(3, children.size)
        assertEquals(MathNode.Symbol("x", FontStyle.ITALIC), children[0])
        assertEquals(MathNode.Symbol("=", FontStyle.RELATION), children[1])
        assertTrue(children[2] is MathNode.Frac)
        val frac = children[2] as MathNode.Frac
        assertTrue(frac.hasRule)
        assertTrue(containsNode<MathNode.Sqrt>(frac.numerator))
        assertTrue(containsNode<MathNode.Script>(frac.numerator))
    }

    @Test
    fun parsesBigOperatorsLimitsPrimesAndBinom() {
        val sumAst = LatexMathParser.parse("""\sum_{i=1}^{n} x_i' + \binom{n}{k}""")
        assertTrue(containsNode<MathNode.Script>(sumAst))
        val firstScript = findFirst<MathNode.Script>(sumAst)
        assertNotNull(firstScript)
        assertTrue(firstScript!!.limitsAboveBelow)
        assertNotNull(firstScript.sub)
        assertNotNull(firstScript.sup)

        // Binomial renders as delimited rule-less fraction.
        val delim = findFirst<MathNode.Delimited>(sumAst)
        assertNotNull(delim)
        assertEquals("(", delim!!.left)
        assertEquals(")", delim.right)
        assertTrue(delim.content is MathNode.Frac && !(delim.content as MathNode.Frac).hasRule)
    }

    @Test
    fun parsesMatricesCasesAlignedAndTopLevelLineBreaks() {
        val mat = LatexMathParser.parse("""\begin{pmatrix} a & b \\ c & d \end{pmatrix}""")
        assertTrue(mat is MathNode.Matrix)
        val m = mat as MathNode.Matrix
        assertEquals("(", m.leftDelim)
        assertEquals(")", m.rightDelim)
        assertEquals(2, m.rows.size)
        assertEquals(2, m.rows[0].size)

        val cases = LatexMathParser.parse("""\begin{cases} x & \text{if } x \ge 0 \\ -x & \text{otherwise} \end{cases}""")
        assertTrue(cases is MathNode.Matrix)
        assertEquals("{", (cases as MathNode.Matrix).leftDelim)
        assertEquals("", cases.rightDelim)
        assertEquals(2, cases.rows.size)

        val multiLine = LatexMathParser.parse("""a + b = c \\ d + e = f""")
        assertTrue(multiLine is MathNode.Matrix)
        assertEquals(2, (multiLine as MathNode.Matrix).rows.size)
    }

    @Test
    fun parsesAccentsBlackboardBoldNegationsAndStripsColorCommands() {
        val ast = LatexMathParser.parse("""\vec{v} \in \mathbb{R}^n, \hat{x} \not\in \mathcal{L}, \textcolor{red}{\boxed{42}}""")
        assertTrue(containsNode<MathNode.Accent>(ast))
        val accents = collectNodes<MathNode.Accent>(ast).map { it.kind }
        assertTrue(AccentKind.VEC in accents)
        assertTrue(AccentKind.HAT in accents)
        assertTrue(AccentKind.BOXED in accents)

        val symbols = collectNodes<MathNode.Symbol>(ast).map { it.text }
        assertTrue("ℝ" in symbols)
        assertTrue("∉" in symbols)
        assertTrue("ℒ" in symbols)
        assertFalse("red" in symbols)
    }

    @Test
    fun handlesMalformedAndDeeplyNestedLatexSafely() {
        val deep = "{".repeat(128) + "\\frac{1}{2}" + "}".repeat(128)
        val huge = "\\alpha + ".repeat(3000) + "1"
        val broken = listOf(
            "",
            "\\frac{1}",
            "\\sqrt[",
            "\\left( x + 1",
            "\\begin{pmatrix} a & b",
            "\\unknowncmd{x}",
            "x_^",
            deep,
            huge,
        )
        for (input in broken) {
            val parsed = LatexMathParser.parse(input)
            assertNotNull(parsed)
        }
    }

    @Test
    fun mathSpanFitScaleClampsWideEquationsCleanly() {
        assertEquals(1f, LatexMathSpan.computeFitScale(boxWidth = 300f, maxWidthPx = 600), 1e-4f)
        assertEquals(0.75f, LatexMathSpan.computeFitScale(boxWidth = 800f, maxWidthPx = 600), 1e-4f)
        assertEquals(0.55f, LatexMathSpan.computeFitScale(boxWidth = 3000f, maxWidthPx = 600), 1e-4f)
        assertEquals(1f, LatexMathSpan.computeFitScale(boxWidth = 800f, maxWidthPx = 0), 1e-4f)
    }

    private inline fun <reified T : MathNode> containsNode(root: MathNode): Boolean =
        findFirst<T>(root) != null

    private inline fun <reified T : MathNode> findFirst(root: MathNode): T? =
        collectNodes<T>(root).firstOrNull()

    private inline fun <reified T : MathNode> collectNodes(root: MathNode): List<T> =
        flattenNodes(root).filterIsInstance<T>()

    private fun flattenNodes(root: MathNode): List<MathNode> {
        val acc = ArrayList<MathNode>()
        fun walk(n: MathNode?) {
            if (n == null) return
            acc.add(n)
            when (n) {
                is MathNode.Row -> n.children.forEach(::walk)
                is MathNode.Script -> { walk(n.base); walk(n.sub); walk(n.sup) }
                is MathNode.Frac -> { walk(n.numerator); walk(n.denominator) }
                is MathNode.Sqrt -> { walk(n.index); walk(n.radicand) }
                is MathNode.Delimited -> walk(n.content)
                is MathNode.Accent -> walk(n.content)
                is MathNode.Stack -> { walk(n.base); walk(n.over); walk(n.under) }
                is MathNode.Styled -> walk(n.content)
                is MathNode.Matrix -> n.rows.forEach { row -> row.forEach(::walk) }
                is MathNode.Symbol, is MathNode.Space -> Unit
            }
        }
        walk(root)
        return acc
    }
}
