package com.mobiinfer.demo

import com.mobiinfer.demo.math.MarkdownMathExtractor
import org.junit.Assert.*
import org.junit.Test

class MarkdownMathBarsNotTableTest {
    private val d = "$"

    @Test
    fun absoluteValuePipesInsideDisplayMathAreNotATableRow() {
        val md = "Solve the inequality:\n\n$d$d|x - 2| < 3$d$d\n\nSo -1 < x < 5."
        val seg = MarkdownMathExtractor.extract(md).segments.single()
        assertFalse("pipes inside the formula are not table cells", seg.inTable)
        assertTrue("display formula on its own line must be standalone/centered", seg.standaloneParagraph)
    }

    @Test
    fun bayesConditionalBarsInInlineMathAreNotATableRow() {
        val md = "By Bayes, ${d}P(A|B) = \\frac{P(B|A)P(A)}{P(B)}${d} holds."
        val seg = MarkdownMathExtractor.extract(md).segments.single()
        assertFalse(seg.inTable)
    }

    @Test
    fun leftRightBarsInBracketDisplayAreStandalone() {
        val md = "\\[\\left|\\vec{a}\\right| = \\sqrt{3^2+4^2} = 5\\]"
        val seg = MarkdownMathExtractor.extract(md).segments.single()
        assertFalse(seg.inTable)
        assertTrue(seg.standaloneParagraph)
    }

    @Test
    fun realTableRowWithAbsoluteValueIsStillATableRow() {
        val md = "| f | value |\n| --- | --- |\n| abs | $d|x|$d |"
        val seg = MarkdownMathExtractor.extract(md).segments.single()
        assertTrue(seg.inTable)
        val md2 = "f | value\n--- | ---\nabs | $d|x|$d | ok"
        assertTrue(MarkdownMathExtractor.extract(md2).segments.single().inTable)
    }

    @Test
    fun tableRowWithoutOuterPipesWhoseOtherPipeIsInsideMathIsStillATableRow() {
        val display = "f | value\n--- | ---\nabs | $d$d|x|$d$d"
        val seg = MarkdownMathExtractor.extract(display).segments.single()
        assertTrue(seg.inTable)
        assertFalse("a table cell must not be split into its own paragraph", seg.standaloneParagraph)

        val inline = "f | value\n--- | ---\nsign | x\nabs | $d|x|$d"
        assertTrue(MarkdownMathExtractor.extract(inline).segments.single().inTable)
    }
}
