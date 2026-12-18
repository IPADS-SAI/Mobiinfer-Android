package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class StreamingBottomAnchorTest {

    @Test
    fun computeBottomAnchorOffsetAlignsBothTallAndShortItemsToBottom() {
        // Tall AI bubble (> available height): negative offset aligns tail to bottom edge.
        assertEquals(
            -1160,
            StreamingBottomAnchor.computeBottomAnchorOffset(
                recyclerHeight = 2000,
                paddingTop = 20,
                paddingBottom = 140,
                lastItemHeight = 3000,
            )
        )

        // Shorter AI bubble (< available height, e.g. multi-turn history or 1-frame collapsed table):
        // positive offset MUST NOT be clamped to 0, otherwise LinearLayoutManager snaps the bubble
        // to the top of the viewport instead of keeping it anchored above the input bar.
        assertEquals(
            640,
            StreamingBottomAnchor.computeBottomAnchorOffset(
                recyclerHeight = 2000,
                paddingTop = 20,
                paddingBottom = 140,
                lastItemHeight = 1200,
            )
        )

        // Exact fit: offset is 0.
        assertEquals(
            0,
            StreamingBottomAnchor.computeBottomAnchorOffset(
                recyclerHeight = 2000,
                paddingTop = 20,
                paddingBottom = 140,
                lastItemHeight = 1840,
            )
        )

        // Unmeasured viewport or item: return null so caller falls back to scrollToPosition.
        assertNull(StreamingBottomAnchor.computeBottomAnchorOffset(0, 0, 0, 500))
        assertNull(StreamingBottomAnchor.computeBottomAnchorOffset(160, 20, 140, 500))
        assertNull(StreamingBottomAnchor.computeBottomAnchorOffset(2000, 20, 140, 0))
        assertNull(StreamingBottomAnchor.computeBottomAnchorOffset(2000, 20, 140, -10))
    }

    @Test
    fun settleAnchorRepinsAcrossTableRowsSchedulerCollapseAndExpansionThenStops() {
        val anchor = StreamingBottomAnchor(settleWindowMs = 600L)
        val token = anchor.beginPendingCommit(shouldFollow = true)
        assertTrue(token > StreamingBottomAnchor.NO_TOKEN)
        assertFalse(anchor.isArmed)

        // Async submitList commits at t = 1000ms.
        assertTrue(anchor.onCommit(token = token, nowMs = 1000L, autoFollow = true))
        assertTrue(anchor.isArmed)

        // Frame 1: TableRowSpan temporarily collapses item height to 600px.
        assertEquals(
            StreamingBottomAnchor.LayoutAction.PIN_BOTTOM,
            anchor.onLayoutChanged(
                nowMs = 1016L,
                autoFollow = true,
                itemCount = 6,
                lastItemHeight = 600,
                recyclerHeight = 2000,
                paddingTop = 20,
                paddingBottom = 140,
                canScrollDown = false,
            )
        )

        // Layout after Frame 1 pin settles with unchanged geometry -> no redundant scroll.
        assertEquals(
            StreamingBottomAnchor.LayoutAction.NONE,
            anchor.onLayoutChanged(
                nowMs = 1024L,
                autoFollow = true,
                itemCount = 6,
                lastItemHeight = 600,
                recyclerHeight = 2000,
                paddingTop = 20,
                paddingBottom = 140,
                canScrollDown = false,
            )
        )

        // Frame 2: TableRowsScheduler finishes measuring full table + metrics (600 -> 1560px).
        assertEquals(
            StreamingBottomAnchor.LayoutAction.PIN_BOTTOM,
            anchor.onLayoutChanged(
                nowMs = 1048L,
                autoFollow = true,
                itemCount = 6,
                lastItemHeight = 1560,
                recyclerHeight = 2000,
                paddingTop = 20,
                paddingBottom = 140,
                canScrollDown = true,
            )
        )

        // Layout after Frame 2 pin settles at bottom -> no further scrolling.
        assertEquals(
            StreamingBottomAnchor.LayoutAction.NONE,
            anchor.onLayoutChanged(
                nowMs = 1064L,
                autoFollow = true,
                itemCount = 6,
                lastItemHeight = 1560,
                recyclerHeight = 2000,
                paddingTop = 20,
                paddingBottom = 140,
                canScrollDown = false,
            )
        )

        // Input bar paddingBottom settles after enableInput(true) -> re-pin once.
        assertEquals(
            StreamingBottomAnchor.LayoutAction.PIN_BOTTOM,
            anchor.onLayoutChanged(
                nowMs = 1080L,
                autoFollow = true,
                itemCount = 6,
                lastItemHeight = 1560,
                recyclerHeight = 2000,
                paddingTop = 20,
                paddingBottom = 156,
                canScrollDown = true,
            )
        )

        // Top inset/paddingTop change (e.g. AppBar/status inset settle) -> re-pin once.
        assertEquals(
            StreamingBottomAnchor.LayoutAction.PIN_BOTTOM,
            anchor.onLayoutChanged(
                nowMs = 1096L,
                autoFollow = true,
                itemCount = 6,
                lastItemHeight = 1560,
                recyclerHeight = 2000,
                paddingTop = 36,
                paddingBottom = 156,
                canScrollDown = false,
            )
        )

        // Scheduled timeout disarms cleanly at window end.
        assertTrue(anchor.onTimeout(token))
        assertFalse(anchor.isArmed)
        assertFalse(anchor.onTimeout(token))
    }

    @Test
    fun userDragBeforeOrDuringCommitCancelsSettleAnchorImmediately() {
        val anchor = StreamingBottomAnchor(settleWindowMs = 600L)

        // Case 1: User already scrolled up before stream finished.
        val noToken = anchor.beginPendingCommit(shouldFollow = false)
        assertEquals(StreamingBottomAnchor.NO_TOKEN, noToken)
        assertFalse(anchor.onCommit(noToken, nowMs = 100L, autoFollow = true))
        assertFalse(anchor.isArmed)

        // Case 2: User drags between submitList() call and async DiffUtil commit callback.
        val pendingToken = anchor.beginPendingCommit(shouldFollow = true)
        anchor.cancel()
        assertFalse(anchor.onCommit(pendingToken, nowMs = 200L, autoFollow = true))
        assertFalse(anchor.isArmed)

        // Case 3: User drags mid-settle window -> cancel() immediately stops repinning.
        val activeToken = anchor.beginPendingCommit(shouldFollow = true)
        assertTrue(anchor.onCommit(activeToken, nowMs = 300L, autoFollow = true))
        anchor.cancel()
        assertFalse(anchor.isArmed)
        assertEquals(
            StreamingBottomAnchor.LayoutAction.NONE,
            anchor.onLayoutChanged(
                nowMs = 320L,
                autoFollow = true,
                itemCount = 4,
                lastItemHeight = 1400,
                recyclerHeight = 2000,
                paddingTop = 20,
                paddingBottom = 140,
                canScrollDown = true,
            )
        )
        assertFalse(anchor.onTimeout(activeToken))

        // Case 4: autoFollow flips false on layout check -> returns DISARM.
        val activeToken2 = anchor.beginPendingCommit(shouldFollow = true)
        assertTrue(anchor.onCommit(activeToken2, nowMs = 400L, autoFollow = true))
        assertEquals(
            StreamingBottomAnchor.LayoutAction.DISARM,
            anchor.onLayoutChanged(
                nowMs = 420L,
                autoFollow = false,
                itemCount = 4,
                lastItemHeight = 1400,
                recyclerHeight = 2000,
                paddingTop = 20,
                paddingBottom = 140,
                canScrollDown = true,
            )
        )
        assertFalse(anchor.isArmed)
    }

    @Test
    fun settleWindowExpiresCleanlyAndEnforcesPinCapAndTokenIsolation() {
        val anchor = StreamingBottomAnchor(settleWindowMs = 500L, maxPinsPerWindow = 2)

        // Window expiry on layout pass disarms cleanly.
        val token1 = anchor.beginPendingCommit(shouldFollow = true)
        assertTrue(anchor.onCommit(token1, nowMs = 1000L, autoFollow = true))
        assertEquals(
            StreamingBottomAnchor.LayoutAction.DISARM,
            anchor.onLayoutChanged(
                nowMs = 1500L,
                autoFollow = true,
                itemCount = 3,
                lastItemHeight = 800,
                recyclerHeight = 2000,
                paddingTop = 20,
                paddingBottom = 140,
                canScrollDown = true,
            )
        )
        assertFalse(anchor.isArmed)

        // Pin cap prevents runaway loops even if canScrollDown stays true.
        val token2 = anchor.beginPendingCommit(shouldFollow = true)
        assertTrue(anchor.onCommit(token2, nowMs = 2000L, autoFollow = true))
        assertEquals(
            StreamingBottomAnchor.LayoutAction.PIN_BOTTOM,
            anchor.onLayoutChanged(2010L, true, 3, 800, 2000, 20, 140, canScrollDown = true)
        )
        assertEquals(
            StreamingBottomAnchor.LayoutAction.PIN_BOTTOM,
            anchor.onLayoutChanged(2020L, true, 3, 800, 2000, 20, 140, canScrollDown = true)
        )
        assertEquals(
            StreamingBottomAnchor.LayoutAction.DISARM,
            anchor.onLayoutChanged(2030L, true, 3, 800, 2000, 20, 140, canScrollDown = true)
        )
        assertFalse(anchor.isArmed)

        // Stale timeout from token1/token2 must NOT disarm a newly armed token3.
        val token3 = anchor.beginPendingCommit(shouldFollow = true)
        assertTrue(anchor.onCommit(token3, nowMs = 3000L, autoFollow = true))
        assertFalse(anchor.onTimeout(token1))
        assertFalse(anchor.onTimeout(token2))
        assertTrue(anchor.isArmed)
        assertTrue(anchor.onTimeout(token3))
        assertFalse(anchor.isArmed)

        // Empty list during settle disarms cleanly.
        val token4 = anchor.beginPendingCommit(shouldFollow = true)
        assertTrue(anchor.onCommit(token4, nowMs = 4000L, autoFollow = true))
        assertEquals(
            StreamingBottomAnchor.LayoutAction.DISARM,
            anchor.onLayoutChanged(4010L, true, 0, 0, 2000, 20, 140, canScrollDown = false)
        )
        assertFalse(anchor.isArmed)
    }
}
