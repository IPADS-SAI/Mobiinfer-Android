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

    @Test
    fun applyMetricSpansPropagatesPaintAndSkipsTargetAndReplacementSpans() {
        data class FakePaint(var textSize: Float, var fakeBold: Boolean = false)
        data class FakeSpan(
            val name: String,
            val replacement: Boolean = false,
            val mutate: (FakePaint) -> Unit,
        )

        val targetRowSpan = FakeSpan("tableRow", replacement = true) { it.textSize = -1f }
        val siblingReplacement = FakeSpan("inlineMath", replacement = true) { it.textSize = -2f }
        val relativeSize = FakeSpan("relativeSize") { it.textSize *= 0.84f }
        val boldStyle = FakeSpan("bold") { it.fakeBold = true }

        // Default guard rejects identity match and allows non-ReplacementSpan objects.
        assertFalse(MarkdownTablePrewarmer.shouldApplyMetricSpan(targetRowSpan, targetRowSpan))
        assertTrue(MarkdownTablePrewarmer.shouldApplyMetricSpan(relativeSize, targetRowSpan))

        val paint = FakePaint(textSize = 100f)
        val applied = mutableListOf<String>()
        MarkdownTablePrewarmer.applyMetricSpansToPaint(
            spans = arrayOf(targetRowSpan, relativeSize, siblingReplacement, boldStyle),
            targetSpan = targetRowSpan,
            paint = paint,
            isAllowed = { span, target ->
                MarkdownTablePrewarmer.shouldApplyMetricSpan(span, target) && !span.replacement
            },
        ) { span, p ->
            applied.add(span.name)
            span.mutate(p)
        }

        assertEquals(listOf("relativeSize", "bold"), applied)
        assertEquals(84f, paint.textSize, 0.001f)
        assertTrue(paint.fakeBold)

        // Null or empty span arrays leave paint untouched.
        val unchanged = FakePaint(textSize = 50f)
        MarkdownTablePrewarmer.applyMetricSpansToPaint<FakeSpan, FakePaint>(
            spans = null,
            targetSpan = targetRowSpan,
            paint = unchanged,
        ) { _, p -> p.textSize = 0f }
        assertEquals(50f, unchanged.textSize, 0.001f)
    }
}
