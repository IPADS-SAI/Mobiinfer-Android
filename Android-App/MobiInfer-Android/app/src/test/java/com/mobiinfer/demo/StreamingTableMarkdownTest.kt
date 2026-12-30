package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class StreamingTableMarkdownTest {

    @Test
    fun plainTextWhileStreamingStaysOnStreamingRendererWithoutPendingTail() {
        val text = "Hello world!\nHere is a list:\n- item 1\n- item 2"
        val plan = StreamingTableMarkdown.plan(text, isGenerating = true)
        assertFalse(plan.useTablePlugin)
        assertEquals(text, plan.committedText)
        assertNull(plan.pendingTailText)
    }

    @Test
    fun incompleteHeaderOrDelimiterWaitsForNewlineBeforeEnablingTables() {
        val headerOnly = "| 日期 | 时间 | 商户 |\n"
        val p1 = StreamingTableMarkdown.plan(headerOnly, isGenerating = true)
        assertFalse(p1.useTablePlugin)
        assertEquals(headerOnly, p1.committedText)
        assertNull(p1.pendingTailText)

        val partialDelim = "| 日期 | 时间 | 商户 |\n|---|---|---"
        val p2 = StreamingTableMarkdown.plan(partialDelim, isGenerating = true)
        assertFalse(p2.useTablePlugin)
        assertEquals(partialDelim, p2.committedText)
        assertNull(p2.pendingTailText)
    }

    @Test
    fun committedHeaderAndDelimiterEnablesTablesImmediatelyOnNewline() {
        val committedHeader = "| 日期 | 时间 | 商户 |\n|---|---|---|\n"
        val plan = StreamingTableMarkdown.plan(committedHeader, isGenerating = true)
        assertTrue(plan.useTablePlugin)
        assertEquals("| 日期 | 时间 | 商户 |\n|---|---|---|", plan.committedText)
        assertNull(plan.pendingTailText)
    }

    @Test
    fun midRowTokensKeepCommittedTextStrictlyInvariantAndStreamInPendingTail() {
        val committedRaw = "| 日期 | 时间 | 商户 |\n|---|---|---|\n| 05-09 | 12:10 | 咖啡 |\n"
        val expectedCommitted = "| 日期 | 时间 | 商户 |\n|---|---|---|\n| 05-09 | 12:10 | 咖啡 |"

        val step1 = StreamingTableMarkdown.plan(committedRaw + "| 05-10", isGenerating = true)
        val step2 = StreamingTableMarkdown.plan(committedRaw + "| 05-10 | 08:25", isGenerating = true)
        val step3 = StreamingTableMarkdown.plan(committedRaw + "| 05-10 | 08:25 | 星巴", isGenerating = true)

        assertTrue(step1.useTablePlugin)
        assertTrue(step2.useTablePlugin)
        assertTrue(step3.useTablePlugin)

        // committedText must stay byte-for-byte identical across mid-row tokens so
        // Markwon's TablePlugin is never re-invoked until `\n`.
        assertEquals(expectedCommitted, step1.committedText)
        assertEquals(expectedCommitted, step2.committedText)
        assertEquals(expectedCommitted, step3.committedText)

        assertEquals("| 05-10", step1.pendingTailText)
        assertEquals("| 05-10 | 08:25", step2.pendingTailText)
        assertEquals("| 05-10 | 08:25 | 星巴", step3.pendingTailText)

        // Newline commits the row into committedText and clears pendingTailText.
        val completed = StreamingTableMarkdown.plan(committedRaw + "| 05-10 | 08:25 | 星巴克 |\n", isGenerating = true)
        assertTrue(completed.useTablePlugin)
        assertEquals("$expectedCommitted\n| 05-10 | 08:25 | 星巴克 |", completed.committedText)
        assertNull(completed.pendingTailText)
    }

    @Test
    fun trailingWhitespaceAfterCommittedTableLeavesPendingTailNull() {
        val committed = "| 日期 | 商户 |\n|---|---|\n| 05-09 | 咖啡 |\n"
        val expectedCommitted = "| 日期 | 商户 |\n|---|---|\n| 05-09 | 咖啡 |"

        val planSpaces = StreamingTableMarkdown.plan(committed + "   ", isGenerating = true)
        assertTrue(planSpaces.useTablePlugin)
        assertEquals(expectedCommitted, planSpaces.committedText)
        assertNull(planSpaces.pendingTailText)

        val planCr = StreamingTableMarkdown.plan(committed + "\r", isGenerating = true)
        assertTrue(planCr.useTablePlugin)
        assertEquals(expectedCommitted, planCr.committedText)
        assertNull(planCr.pendingTailText)
    }

    @Test
    fun proseBelowCompletedTableAlsoKeepsCommittedTableInvariantMidLine() {
        val tablePrefix = "| 项目 | 金额 |\n|---|---:|\n| 午餐 | 35 |\n\n"
        val expectedCommitted = "| 项目 | 金额 |\n|---|---:|\n| 午餐 | 35 |"

        val p1 = StreamingTableMarkdown.plan(tablePrefix + "共 1 笔", isGenerating = true)
        val p2 = StreamingTableMarkdown.plan(tablePrefix + "共 1 笔消费，合计 35", isGenerating = true)

        assertTrue(p1.useTablePlugin)
        assertTrue(p2.useTablePlugin)
        assertEquals(expectedCommitted, p1.committedText)
        assertEquals(expectedCommitted, p2.committedText)
        assertEquals("共 1 笔", p1.pendingTailText)
        assertEquals("共 1 笔消费，合计 35", p2.pendingTailText)

        val pDone = StreamingTableMarkdown.plan(tablePrefix + "共 1 笔消费，合计 35 元。\n", isGenerating = true)
        assertTrue(pDone.useTablePlugin)
        assertEquals("$tablePrefix" + "共 1 笔消费，合计 35 元。", pDone.committedText)
        assertNull(pDone.pendingTailText)
    }

    @Test
    fun pipesInsideFencedCodeBlocksAreNotTreatedAsTables() {
        val backtickCode = "```markdown\n| A | B |\n|---|---|\n| 1 | 2 |\n```\nDone"
        val p1 = StreamingTableMarkdown.plan(backtickCode, isGenerating = true)
        assertFalse(p1.useTablePlugin)
        assertEquals(backtickCode, p1.committedText)
        assertNull(p1.pendingTailText)

        val tildeCode = "~~~txt\n| A | B |\n|---|---|\n| 1 | 2\n"
        val p2 = StreamingTableMarkdown.plan(tildeCode, isGenerating = true)
        assertFalse(p2.useTablePlugin)
        assertEquals(tildeCode, p2.committedText)
        assertNull(p2.pendingTailText)
    }

    @Test
    fun finishedOrCancelledGenerationAlwaysRendersFullTextWithNullPendingTail() {
        val cancelledMidRow = "| 日期 | 商户 |\n|---|---|\n| 05-10 | 星巴"
        val plan = StreamingTableMarkdown.plan(cancelledMidRow, isGenerating = false)
        assertTrue(plan.useTablePlugin)
        assertEquals(cancelledMidRow, plan.committedText)
        assertNull(plan.pendingTailText)

        val plainFinished = "Just plain prose"
        val plainPlan = StreamingTableMarkdown.plan(plainFinished, isGenerating = false)
        assertTrue(plainPlan.useTablePlugin)
        assertEquals(plainFinished, plainPlan.committedText)
        assertNull(plainPlan.pendingTailText)
    }

    @Test
    fun multipleTablesInOneMessageStreamSecondTableDelimiterAndRowsInPendingTail() {
        val table1 = "| A | B |\n|---|---|\n| 1 | 2 |\n\nSummary.\n\n"
        val table2Header = "| X | Y |\n"

        // Second table partial delimiter streams in pendingTailText without touching committedText.
        val pDelim = StreamingTableMarkdown.plan(table1 + table2Header + "|---|--", isGenerating = true)
        assertTrue(pDelim.useTablePlugin)
        assertEquals((table1 + table2Header).trimEnd('\r', '\n'), pDelim.committedText)
        assertEquals("|---|--", pDelim.pendingTailText)

        // Non-leading-pipe partial delimiter (e.g. `---` / `--- | ---`) stays in plain pendingTailText.
        val nonPipeHeader = "X | Y\n"
        val pThematic = StreamingTableMarkdown.plan(table1 + nonPipeHeader + "--- | ---", isGenerating = true)
        assertTrue(pThematic.useTablePlugin)
        assertEquals((table1 + nonPipeHeader).trimEnd('\r', '\n'), pThematic.committedText)
        assertEquals("--- | ---", pThematic.pendingTailText)

        // Second table committed header + partial row: committedText stays invariant while pending row streams.
        val table2Committed = table1 + table2Header + "|---|---|\n"
        val pMidRow = StreamingTableMarkdown.plan(table2Committed + "| foo | ba", isGenerating = true)
        assertTrue(pMidRow.useTablePlugin)
        assertEquals(table2Committed.trimEnd('\r', '\n'), pMidRow.committedText)
        assertEquals("| foo | ba", pMidRow.pendingTailText)

        // Second table row committed by newline: snaps into committedText and clears pendingTailText.
        val table2RowDone = table2Committed + "| foo | bar |\n"
        val pRowDone = StreamingTableMarkdown.plan(table2RowDone, isGenerating = true)
        assertTrue(pRowDone.useTablePlugin)
        assertEquals(table2RowDone.trimEnd('\r', '\n'), pRowDone.committedText)
        assertNull(pRowDone.pendingTailText)
    }

    @Test
    fun handlesNonLeadingPipesEscapedPipesCrlfAndColumnMismatch() {
        // Non-leading-pipe GFM table with CRLF splits cleanly into committed + pendingTailText
        val crlfCommitted = "Col1 | Col2\r\n:--- | ---: \r\nval1 | val2\r\n"
        val pCrlf = StreamingTableMarkdown.plan(crlfCommitted + "val3", isGenerating = true)
        assertTrue(pCrlf.useTablePlugin)
        assertEquals("Col1 | Col2\r\n:--- | ---: \r\nval1 | val2", pCrlf.committedText)
        assertEquals("val3", pCrlf.pendingTailText)

        // Escaped pipe inside header cell must still match 2-column delimiter
        val escapedHeader = "| A \\| B | C |\n|---|---|\n| 1 | 2 |\n"
        val pEsc = StreamingTableMarkdown.plan(escapedHeader, isGenerating = true)
        assertTrue(pEsc.useTablePlugin)
        assertEquals("| A \\| B | C |\n|---|---|\n| 1 | 2 |", pEsc.committedText)
        assertNull(pEsc.pendingTailText)

        // Column count mismatch is NOT a valid GFM table
        val mismatch = "| A | B | C |\n|---|---|\n| 1 | 2 |\n"
        val pMis = StreamingTableMarkdown.plan(mismatch, isGenerating = true)
        assertFalse(pMis.useTablePlugin)
        assertEquals(mismatch, pMis.committedText)
        assertNull(pMis.pendingTailText)
    }

    @Test
    fun pipeLessTextWithFencesAndQuotesKeepsFullStreamingPlan() {
        val text = buildString {
            append("Intro <tag> and \"quoted\" prose\n```kotlin\nval x = 1\n```\n")
            repeat(40) { append("- plain bullet with no table syntax\n") }
        }
        assertFalse('|' in text)
        val plan = StreamingTableMarkdown.plan(text, isGenerating = true)
        assertFalse(plan.useTablePlugin)
        assertEquals(text, plan.committedText)
        assertNull(plan.pendingTailText)
    }
}
