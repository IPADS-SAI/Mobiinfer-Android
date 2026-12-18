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
    fun midRowPartialTextStreamsLiveBelowCommittedTableAndSnapsInOnNewline() {
        val committed = "| 日期 | 时间 | 商户 |\n|---|---|---|\n| 05-09 | 12:10 | 咖啡 |\n"
        val pending = "| 05-10 | 08:25 | 星巴"
        val midRow = committed + pending

        val preview = StreamingTableMarkdown.plan(midRow, isGenerating = true)
        assertTrue(preview.useTablePlugin)
        assertEquals("$committed\n${StreamingTableMarkdown.PENDING_LINE_GUARD}$pending", preview.renderText)
        assertTrue(preview.renderText.contains(pending))

        val completedRow = committed + "| 05-10 | 08:25 | 星巴克 |\n"
        val rendered = StreamingTableMarkdown.plan(completedRow, isGenerating = true)
        assertTrue(rendered.useTablePlugin)
        assertEquals(completedRow, rendered.renderText)
        assertFalse(rendered.renderText.contains(StreamingTableMarkdown.PENDING_LINE_GUARD))
    }

    @Test
    fun trailingWhitespaceAfterCommittedTableDoesNotAppendGuard() {
        val committed = "| 日期 | 商户 |\n|---|---|\n| 05-09 | 咖啡 |\n"
        val trailingSpaces = committed + "   "
        val planSpaces = StreamingTableMarkdown.plan(trailingSpaces, isGenerating = true)
        assertTrue(planSpaces.useTablePlugin)
        assertEquals(trailingSpaces, planSpaces.renderText)
        assertFalse(planSpaces.renderText.contains(StreamingTableMarkdown.PENDING_LINE_GUARD))

        val trailingCr = committed + "\r"
        val planCr = StreamingTableMarkdown.plan(trailingCr, isGenerating = true)
        assertTrue(planCr.useTablePlugin)
        assertEquals(trailingCr, planCr.renderText)
        assertFalse(planCr.renderText.contains(StreamingTableMarkdown.PENDING_LINE_GUARD))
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
        assertFalse(plan.renderText.contains(StreamingTableMarkdown.PENDING_LINE_GUARD))

        val plainFinished = "Just plain prose"
        val plainPlan = StreamingTableMarkdown.plan(plainFinished, isGenerating = false)
        assertTrue(plainPlan.useTablePlugin)
        assertEquals(plainFinished, plainPlan.renderText)
        assertFalse(plainPlan.renderText.contains(StreamingTableMarkdown.PENDING_LINE_GUARD))
    }

    @Test
    fun multipleTablesInOneMessagePreviewSecondTablePartialDelimiterAndMidRow() {
        val table1 = "| A | B |\n|---|---|\n| 1 | 2 |\n\nSummary.\n\n"
        val table2Header = "| X | Y |\n"

        // Second table delimiter mid-stream: render live below header with guard so it never flashes a broken table.
        val partialDelim = "|---|--"
        val pDelim = StreamingTableMarkdown.plan(table1 + table2Header + partialDelim, isGenerating = true)
        assertTrue(pDelim.useTablePlugin)
        assertEquals(
            "$table1$table2Header\n${StreamingTableMarkdown.PENDING_LINE_GUARD}$partialDelim",
            pDelim.renderText,
        )

        // Non-leading-pipe partial delimiter (e.g. `---` / `--- | ---`) must also be guarded against <hr> / Setext H2.
        val nonPipeHeader = "X | Y\n"
        val pThematic = StreamingTableMarkdown.plan(table1 + nonPipeHeader + "--- | ---", isGenerating = true)
        assertTrue(pThematic.useTablePlugin)
        assertEquals(
            "$table1$nonPipeHeader\n${StreamingTableMarkdown.PENDING_LINE_GUARD}--- | ---",
            pThematic.renderText,
        )

        val pDashesOnly = StreamingTableMarkdown.plan(table1 + nonPipeHeader + "---", isGenerating = true)
        assertTrue(pDashesOnly.useTablePlugin)
        assertEquals(
            "$table1$nonPipeHeader\n${StreamingTableMarkdown.PENDING_LINE_GUARD}---",
            pDashesOnly.renderText,
        )

        // Second table committed header + partial row: keep table 1 + table 2 header and preview pending row live.
        val table2Committed = table1 + table2Header + "|---|---|\n"
        val pendingRow = "| foo | ba"
        val pMidRow = StreamingTableMarkdown.plan(table2Committed + pendingRow, isGenerating = true)
        assertTrue(pMidRow.useTablePlugin)
        assertEquals(
            "$table2Committed\n${StreamingTableMarkdown.PENDING_LINE_GUARD}$pendingRow",
            pMidRow.renderText,
        )

        // Second table row committed by newline: guard disappears and row snaps into rendered table.
        val table2RowDone = table2Committed + "| foo | bar |\n"
        val pRowDone = StreamingTableMarkdown.plan(table2RowDone, isGenerating = true)
        assertTrue(pRowDone.useTablePlugin)
        assertEquals(table2RowDone, pRowDone.renderText)
        assertFalse(pRowDone.renderText.contains(StreamingTableMarkdown.PENDING_LINE_GUARD))
    }

    @Test
    fun handlesNonLeadingPipesEscapedPipesCrlfAndColumnMismatch() {
        // Non-leading-pipe GFM table with CRLF detaches trailing pending row cleanly
        val crlfCommitted = "Col1 | Col2\r\n:--- | ---: \r\nval1 | val2\r\n"
        val crlfTable = crlfCommitted + "val3"
        val pCrlf = StreamingTableMarkdown.plan(crlfTable, isGenerating = true)
        assertTrue(pCrlf.useTablePlugin)
        assertEquals(
            "$crlfCommitted\n${StreamingTableMarkdown.PENDING_LINE_GUARD}val3",
            pCrlf.renderText,
        )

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
