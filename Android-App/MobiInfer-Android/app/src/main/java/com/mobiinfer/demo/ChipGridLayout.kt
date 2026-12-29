package com.mobiinfer.demo

import android.content.Context
import android.util.AttributeSet
import android.view.View
import android.view.ViewGroup
import kotlin.math.floor

/**
 * Responsive virtual grid for precision chips.
 *
 * Column count is derived from the actual measured card content width; the
 * virtual columns always span the full width edge-to-edge. Short labels take
 * two base tracks (93.33dp at 296dp content width), long labels take three
 * base tracks (144dp at 296dp content width), and every chip snaps back onto
 * the same track lines when the width changes.
 */
class ChipGridLayout @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : ViewGroup(context, attrs) {

    class LayoutParams : ViewGroup.LayoutParams(WRAP_CONTENT, WRAP_CONTENT) {
        var naturalWidthPx: Int = 0
    }

    private val density = resources.displayMetrics.density
    private val gapPx = 8f * density
    private val rowHeightPx = 40f * density
    private val minShortPx = 88f * density
    private val placements = HashMap<View, FloatArray>()

    override fun generateDefaultLayoutParams(): ViewGroup.LayoutParams = LayoutParams()

    override fun checkLayoutParams(p: ViewGroup.LayoutParams?): Boolean = p is LayoutParams

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val width = MeasureSpec.getSize(widthMeasureSpec)
        if (width <= 0 || childCount == 0) {
            setMeasuredDimension(width.coerceAtLeast(0), 0)
            return
        }
        val columns = maxOf(1, floor((width + gapPx) / (minShortPx + gapPx)).toInt())
        val tracks = columns * 2
        val trackW = (width - (tracks - 1) * gapPx) / tracks
        val shortW = 2 * trackW + gapPx

        var col = 0
        var row = 0f
        placements.clear()
        for (i in 0 until childCount) {
            val child = getChildAt(i)
            if (child.visibility == GONE) continue
            val lp = child.layoutParams as? LayoutParams ?: LayoutParams().also { child.layoutParams = it }
            val span = if (tracks >= 3 && lp.naturalWidthPx > shortW + 0.5f) 3 else 2
            if (col + span > tracks) {
                col = 0
                row += rowHeightPx
            }
            val childW = (span * trackW + (span - 1) * gapPx).toInt().coerceAtLeast(0)
            child.measure(
                MeasureSpec.makeMeasureSpec(childW, MeasureSpec.EXACTLY),
                MeasureSpec.makeMeasureSpec(rowHeightPx.toInt(), MeasureSpec.EXACTLY),
            )
            placements[child] = floatArrayOf(col * (trackW + gapPx), row)
            col += span
        }
        val tall = if (placements.isEmpty()) 0 else row + rowHeightPx
        setMeasuredDimension(width, tall.toInt().coerceAtLeast(0))
    }

    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        for (i in 0 until childCount) {
            val child = getChildAt(i)
            if (child.visibility == GONE) continue
            val pos = placements[child] ?: continue
            val x = pos[0].toInt()
            val y = pos[1].toInt()
            child.layout(x, y, x + child.measuredWidth, y + child.measuredHeight)
        }
    }
}