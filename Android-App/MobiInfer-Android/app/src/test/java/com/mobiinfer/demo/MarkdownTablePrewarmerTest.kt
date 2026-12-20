package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MarkdownTablePrewarmerTest {

    @Test
    fun resolveTargetWidthPxPrefersContentWidthAndRejectsUnmeasuredOrNarrowViews() {
        // Steady-state streaming: layoutWidth == contentWidth.
        assertEquals(
            936,
            MarkdownTablePrewarmer.resolveTargetWidthPx(
                layoutWidth = 936,
                viewWidth = 960,
                totalPaddingLeft = 12,
                totalPaddingRight = 12,
            )
        )

        // Rotation / window resize: fresh contentWidth beats stale layoutWidth.
        assertEquals(
            1800,
            MarkdownTablePrewarmer.resolveTargetWidthPx(
                layoutWidth = 936,
                viewWidth = 1824,
                totalPaddingLeft = 12,
                totalPaddingRight = 12,
            )
        )

        // First text on a laid-out view before layout exists: uses contentWidth.
        assertEquals(
            912,
            MarkdownTablePrewarmer.resolveTargetWidthPx(
                layoutWidth = 0,
                viewWidth = 936,
                totalPaddingLeft = 12,
                totalPaddingRight = 12,
            )
        )

        // Fallback to layoutWidth if viewWidth is unset (e.g. detached / synthetic measurement).
        assertEquals(
            800,
            MarkdownTablePrewarmer.resolveTargetWidthPx(
                layoutWidth = 800,
                viewWidth = 0,
                totalPaddingLeft = 0,
                totalPaddingRight = 0,
            )
        )

        // Unmeasured (first bind) or ultra-narrow (< MIN_PREWARM_WIDTH_PX) returns null.
        assertNull(MarkdownTablePrewarmer.resolveTargetWidthPx(0, 0, 0, 0))
        assertNull(MarkdownTablePrewarmer.resolveTargetWidthPx(0, 80, 12, 12))
        assertNull(MarkdownTablePrewarmer.resolveTargetWidthPx(32, 48, 8, 8))
        assertEquals(
            MarkdownTablePrewarmer.MIN_PREWARM_WIDTH_PX,
            MarkdownTablePrewarmer.resolveTargetWidthPx(
                layoutWidth = 0,
                viewWidth = MarkdownTablePrewarmer.MIN_PREWARM_WIDTH_PX + 24,
                totalPaddingLeft = 12,
                totalPaddingRight = 12,
            )
        )
    }

    @Test
    fun shouldPrewarmSpanValidatesBounds() {
        assertTrue(MarkdownTablePrewarmer.shouldPrewarmSpan(0, 10, 10))
        assertTrue(MarkdownTablePrewarmer.shouldPrewarmSpan(4, 4, 10))
        assertFalse(MarkdownTablePrewarmer.shouldPrewarmSpan(-1, 5, 10))
        assertFalse(MarkdownTablePrewarmer.shouldPrewarmSpan(6, 5, 10))
        assertFalse(MarkdownTablePrewarmer.shouldPrewarmSpan(0, 11, 10))
        assertFalse(MarkdownTablePrewarmer.shouldPrewarmSpan(0, 0, -1))
    }
}
