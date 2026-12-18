package com.mobiinfer.demo

import android.graphics.Picture
import android.text.Spanned
import android.widget.TextView
import io.noties.markwon.Markwon
import io.noties.markwon.ext.tables.TableRowSpan

/**
 * Synchronously pre-warms Markwon `TableRowSpan` cell layouts before
 * `Markwon.setParsedMarkdown` attaches the `Spanned` to a `TextView`.
 *
 * Why this is necessary:
 * Markwon 4.6.2's `TableRowSpan` constructs with `layouts = []` and `width = 0`
 * and computes cell `StaticLayout`s lazily on the first `draw()`. During
 * streaming Markdown tables, every newline re-parses the table into fresh
 * `TableRowSpan` instances whose initial `getSize()` collapses to single-line
 * height (`width = 0`, no `FontMetricsInt`), snapping the `RecyclerView` upward
 * until `TableRowsScheduler` re-measures 1-2 frames later and snaps it back down.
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
     * Renders [markdown] into [textView], pre-warming any `TableRowSpan`s
     * synchronously when [prewarmTables] is true so multi-line table rows report
     * their exact height on the very first measure pass.
     */
    fun setMarkdownWithPrewarmedTables(
        markwon: Markwon,
        textView: TextView,
        markdown: String,
        prewarmTables: Boolean,
    ) {
        if (!prewarmTables) {
            markwon.setMarkdown(textView, markdown)
            return
        }
        val spanned = markwon.toMarkdown(markdown)
        prewarmTableRowSpans(spanned, textView)
        markwon.setParsedMarkdown(textView, spanned)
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
            val paint = textView.paint
            val length = spanned.length
            for (span in spans) {
                val start = spanned.getSpanStart(span)
                val end = spanned.getSpanEnd(span)
                if (!shouldPrewarmSpan(start, end, length)) continue
                try {
                    span.draw(canvas, spanned, start, end, 0f, 0, 0, 0, paint)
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
