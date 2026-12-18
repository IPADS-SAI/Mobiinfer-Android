package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class StreamingTableMarkdownTest {

    @Test
    fun plainTextWhileStreamingStaysOnStreamingRenderer() {
        val text = "Hello world!\nHere is a list:\n- item 1\n- item 2"
        val plan = StreamingTableMarkdown.plan(text, isGenerating = true)
        assertFalse(plan.useTablePlugin)
        assertEquals(text, plan.renderText)
    }

    @Test
    fun incompleteHeaderOrDelimiterWaitsForNewlineBeforeEnablingTables() {
        val headerOnly = "| 日期 | 时间 | 商户 |\n"
        val p1 = StreamingTableMarkdown.plan(headerOnly, isGenerating = true)
        assertFalse(p1.useTablePlugin)
        assertEquals(headerOnly, p1.renderText)

        val partialDelim = "| 日期 | 时间 | 商户 |\n|---|---|---"
        val p2 = StreamingTableMarkdown.plan(partialDelim, isGenerating = true)
        assertFalse(p2.useTablePlugin)
        assertEquals(partialDelim, p2.renderText)
    }

    @Test
    fun committedHeaderAndDelimiterEnablesTablesImmediatelyOnNewline() {
        val committedHeader = "| 日期 | 时间 | 商户 |\n|---|---|---|\n"
        val plan = StreamingTableMarkdown.plan(committedHeader, isGenerating = true)
        assertTrue(plan.useTablePlugin)
        assertEquals(committedHeader, plan.renderText)
    }

    @Test
    fun midRowPartialTextIsHeldAtLastNewlineAndSnapsInOnNewline() {
        val committed = "| 日期 | 时间 | 商户 |\n|---|---|---|\n| 05-09 | 12:10 | 咖啡 |\n"
        val midRow = committed + "| 05-10 | 08:25 | 星巴"

        val held = StreamingTableMarkdown.plan(midRow, isGenerating = true)
        assertTrue(held.useTablePlugin)
        assertEquals(committed, held.renderText)

        val completedRow = committed + "| 05-10 | 08:25 | 星巴克 |\n"
        val rendered = StreamingTableMarkdown.plan(completedRow, isGenerating = true)
        assertTrue(rendered.useTablePlugin)
        assertEquals(completedRow, rendered.renderText)
    }

    @Test
    fun trailingProseAfterClosedTableStreamsLiveWhileKeepingTableRendered() {
        val text = "| 项目 | 金额 |\n|---|---:|\n| 午餐 | 35 |\n\n共 1 笔消费，合计 35"
        val plan = StreamingTableMarkdown.plan(text, isGenerating = true)
        assertTrue(plan.useTablePlugin)
        assertEquals(text, plan.renderText)
    }

    @Test
    fun pipesInsideFencedCodeBlocksAreNotTreatedAsTables() {
        val backtickCode = "```markdown\n| A | B |\n|---|---|\n| 1 | 2 |\n```\nDone"
        val p1 = StreamingTableMarkdown.plan(backtickCode, isGenerating = true)
        assertFalse(p1.useTablePlugin)
        assertEquals(backtickCode, p1.renderText)

        val tildeCode = "~~~txt\n| A | B |\n|---|---|\n| 1 | 2\n"
        val p2 = StreamingTableMarkdown.plan(tildeCode, isGenerating = true)
        assertFalse(p2.useTablePlugin)
        assertEquals(tildeCode, p2.renderText)
    }

    @Test
    fun finishedOrCancelledGenerationAlwaysRendersFullTextWithTables() {
        val cancelledMidRow = "| 日期 | 商户 |\n|---|---|\n| 05-10 | 星巴"
        val plan = StreamingTableMarkdown.plan(cancelledMidRow, isGenerating = false)
        assertTrue(plan.useTablePlugin)
        assertEquals(cancelledMidRow, plan.renderText)

        val plainFinished = "Just plain prose"
        val plainPlan = StreamingTableMarkdown.plan(plainFinished, isGenerating = false)
        assertTrue(plainPlan.useTablePlugin)
        assertEquals(plainFinished, plainPlan.renderText)
    }

    @Test
    fun multipleTablesInOneMessageHoldSecondTableMidRowAndPartialDelimiter() {
        val table1 = "| A | B |\n|---|---|\n| 1 | 2 |\n\nSummary.\n\n"
        val table2Header = "| X | Y |\n"

        // Second table delimiter mid-stream: hold at last newline so it doesn't flash 1-col table.
        val pDelim = StreamingTableMarkdown.plan(table1 + table2Header + "|---|--", isGenerating = true)
        assertTrue(pDelim.useTablePlugin)
        assertEquals(table1 + table2Header, pDelim.renderText)

        // Second table committed header + partial row: hold at last newline, keeping table 1 + table 2 header.
        val table2Committed = table1 + table2Header + "|---|---|\n"
        val pMidRow = StreamingTableMarkdown.plan(table2Committed + "| foo | ba", isGenerating = true)
        assertTrue(pMidRow.useTablePlugin)
        assertEquals(table2Committed, pMidRow.renderText)

        // Second table row committed by newline: renders full message.
        val table2RowDone = table2Committed + "| foo | bar |\n"
        val pRowDone = StreamingTableMarkdown.plan(table2RowDone, isGenerating = true)
        assertTrue(pRowDone.useTablePlugin)
        assertEquals(table2RowDone, pRowDone.renderText)
    }

    @Test
    fun handlesNonLeadingPipesEscapedPipesCrlfAndColumnMismatch() {
        // Non-leading-pipe GFM table with CRLF
        val crlfTable = "Col1 | Col2\r\n:--- | ---: \r\nval1 | val2\r\nval3"
        val pCrlf = StreamingTableMarkdown.plan(crlfTable, isGenerating = true)
        assertTrue(pCrlf.useTablePlugin)
        assertEquals("Col1 | Col2\r\n:--- | ---: \r\nval1 | val2\r\n", pCrlf.renderText)

        // Escaped pipe inside header cell must still match 2-column delimiter
        val escapedHeader = "| A \\| B | C |\n|---|---|\n| 1 | 2 |\n"
        val pEsc = StreamingTableMarkdown.plan(escapedHeader, isGenerating = true)
        assertTrue(pEsc.useTablePlugin)
        assertEquals(escapedHeader, pEsc.renderText)

        // Column count mismatch is NOT a valid GFM table
        val mismatch = "| A | B | C |\n|---|---|\n| 1 | 2 |\n"
        val pMis = StreamingTableMarkdown.plan(mismatch, isGenerating = true)
        assertFalse(pMis.useTablePlugin)
        assertEquals(mismatch, pMis.renderText)
    }
}
