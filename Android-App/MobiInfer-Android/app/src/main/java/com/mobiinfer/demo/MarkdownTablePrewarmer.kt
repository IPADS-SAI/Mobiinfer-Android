package com.mobiinfer.demo

import android.graphics.Picture
import android.text.Spanned
import android.text.TextPaint
import android.text.style.MetricAffectingSpan
import android.text.style.ReplacementSpan
import android.view.View
import android.widget.TextView
import com.mobiinfer.demo.math.LatexMathSpan
import com.mobiinfer.demo.math.MarkdownMathPlugin
import io.noties.markwon.Markwon
import io.noties.markwon.ext.tables.TableRowSpan

/**
 * Synchronously pre-warms Markwon `TableRowSpan` cell layouts before
 * `Markwon.setParsedMarkdown` attaches the `Spanned` to a `TextView`.
 *
 * Why this is necessary:
 * Markwon 4.6.2's `TableRowSpan` constructs with `layouts = []` and `width = 0`
 * and computes cell `StaticLayout`s lazily on the first `draw()`. A newly
 * formatted reply initially measures each table row as a single line, then
 * expands when `TableRowsScheduler` re-measures, which shifts the chat viewport.
 *
 * Pre-warming each `TableRowSpan` against a zero-bitmap `Picture` recording
 * canvas at the `TextView`'s exact content width populates `span.width` and
 * `span.layouts` while `span.invalidator` is still `null` (zero invalidation
 * side effects, zero bitmap allocation, zero `TextPaint` mutation). Frame 0
 * `TextView.onMeasure()` then reads the exact multi-line height synchronously
 * and Frame 0 `onDraw()` skips `TableRowsScheduler` relayout completely.
 */
object MarkdownTablePrewarmer {
    internal const val MIN_PREWARM_WIDTH_PX = 64

    /**
     * Resolves the target layout width in pixels matching `SpanUtils.width()`
     * on the next measure/draw pass of a `TextView`, or `null` when the view
     * has not been laid out yet or is narrower than [MIN_PREWARM_WIDTH_PX].
     *
     * Prefers the view's current content width (`viewWidth - totalPaddingLeft -
     * totalPaddingRight`) so orientation/window resizes pick up the new width
     * immediately, falling back to `layoutWidth` when `viewWidth` is unset.
     */
    internal fun resolveTargetWidthPx(
        layoutWidth: Int,
        viewWidth: Int,
        totalPaddingLeft: Int,
        totalPaddingRight: Int,
    ): Int? {
        val contentWidth = viewWidth - totalPaddingLeft - totalPaddingRight
        if (contentWidth >= MIN_PREWARM_WIDTH_PX) {
            return contentWidth
        }
        if (layoutWidth >= MIN_PREWARM_WIDTH_PX) {
            return layoutWidth
        }
        return null
    }

    /** Returns true when `[start, end]` is a valid span range within `[0, textLength]`. */
    internal fun shouldPrewarmSpan(start: Int, end: Int, textLength: Int): Boolean =
        textLength >= 0 && start >= 0 && end >= start && end <= textLength

    /**
     * Returns true when [metricSpan] should propagate its paint metrics onto the
     * pre-warm [TextPaint] for [targetSpan]. Excludes [targetSpan] itself and any
     * [ReplacementSpan] (such as sibling table rows or inline math/image spans).
     */
    internal fun shouldApplyMetricSpan(metricSpan: Any, targetSpan: Any): Boolean =
        metricSpan !== targetSpan && metricSpan !is ReplacementSpan

    internal fun <T : Any, P> applyMetricSpansToPaint(
        spans: Array<out T>?,
        targetSpan: Any,
        paint: P,
        isAllowed: (T, Any) -> Boolean = { metricSpan, target ->
            shouldApplyMetricSpan(metricSpan, target)
        },
        updateDrawState: (T, P) -> Unit,
    ) {
        if (spans.isNullOrEmpty()) return
        for (metricSpan in spans) {
            if (isAllowed(metricSpan, targetSpan)) {
                updateDrawState(metricSpan, paint)
            }
        }
    }

    /**
     * Renders [markdown] into [textView], pre-warming any `TableRowSpan`s
     * synchronously so multi-line table rows report
     * their exact height on the very first measure pass.
     */
    fun setMarkdownWithPrewarmedTables(
        markwon: Markwon,
        textView: TextView,
        markdown: String,
    ) {
        val maxMathWidth = resolveMathMaxWidthPx(textView)
        val spanned = MarkdownMathPlugin.withRenderMaxWidth(maxMathWidth) {
            markwon.toMarkdown(markdown)
        }
        configureMathSpanMaxWidths(spanned, maxMathWidth)
        prewarmTableRowSpans(spanned, textView)
        markwon.setParsedMarkdown(textView, spanned)
    }

    internal fun resolveMathMaxWidthPx(
        layoutWidth: Int,
        viewWidth: Int,
        parentWidth: Int,
        displayWidthPx: Int,
        totalPaddingLeft: Int,
        totalPaddingRight: Int,
    ): Int {
        val direct = resolveTargetWidthPx(
            layoutWidth = layoutWidth,
            viewWidth = viewWidth,
            totalPaddingLeft = totalPaddingLeft,
            totalPaddingRight = totalPaddingRight,
        )
        val baseWidth = when {
            direct != null -> direct
            parentWidth - totalPaddingLeft - totalPaddingRight >= MIN_PREWARM_WIDTH_PX ->
                parentWidth - totalPaddingLeft - totalPaddingRight
            displayWidthPx > 0 ->
                (displayWidthPx * 0.80f).toInt() - totalPaddingLeft - totalPaddingRight
            else -> return 0
        }
        return (baseWidth * 0.96f).toInt().coerceAtLeast(MIN_PREWARM_WIDTH_PX)
    }

    private fun resolveMathMaxWidthPx(textView: TextView): Int =
        resolveMathMaxWidthPx(
            layoutWidth = textView.layout?.width ?: 0,
            viewWidth = textView.width,
            parentWidth = (textView.parent as? View)?.width ?: 0,
            displayWidthPx = textView.resources?.displayMetrics?.widthPixels ?: 0,
            totalPaddingLeft = textView.totalPaddingLeft,
            totalPaddingRight = textView.totalPaddingRight,
        )

    /**
     * Bounds [LatexMathSpan] layout width to the [TextView]'s content width so wide
     * display equations scale down cleanly instead of clipping off the right edge.
     */
    internal fun configureMathSpanMaxWidths(spanned: Spanned, maxMathWidth: Int) {
        if (maxMathWidth <= 0) return
        val spans = spanned.getSpans(0, spanned.length, LatexMathSpan::class.java)
        if (spans.isNullOrEmpty()) return
        for (span in spans) {
            span.setMaxWidthPx(maxMathWidth)
        }
    }

    /**
     * Populates `TableRowSpan.width` and `TableRowSpan.layouts` on [spanned]
     * using a throwaway zero-bitmap `Picture` recording canvas before
     * `setParsedMarkdown` registers `TableRowsScheduler` invalidators.
     */
    fun prewarmTableRowSpans(spanned: Spanned, textView: TextView) {
        val spans = spanned.getSpans(0, spanned.length, TableRowSpan::class.java)
        if (spans.isNullOrEmpty()) return

        val targetWidth = resolveTargetWidthPx(
            layoutWidth = textView.layout?.width ?: 0,
            viewWidth = textView.width,
            totalPaddingLeft = textView.totalPaddingLeft,
            totalPaddingRight = textView.totalPaddingRight,
        ) ?: return

        val picture = Picture()
        val canvas = picture.beginRecording(targetWidth, 1)
        try {
            val basePaint = textView.paint
            val spanPaint = TextPaint(basePaint)
            val length = spanned.length
            for (span in spans) {
                val start = spanned.getSpanStart(span)
                val end = spanned.getSpanEnd(span)
                if (!shouldPrewarmSpan(start, end, length)) continue
                spanPaint.set(basePaint)
                applyMetricSpansToPaint(
                    spans = spanned.getSpans(start, end, MetricAffectingSpan::class.java),
                    targetSpan = span,
                    paint = spanPaint,
                ) { metricSpan, paint ->
                    metricSpan.updateDrawState(paint)
                }
                try {
                    span.draw(canvas, spanned, start, end, 0f, 0, 0, 0, spanPaint)
                } catch (_: IllegalArgumentException) {
                    // Pathological high-column-count table whose cell width minus
                    // 2 * tableCellPadding is <= 0: skip prewarm and let Markwon
                    // handle fallback safely.
                }
            }
        } finally {
            picture.endRecording()
        }
    }
}
