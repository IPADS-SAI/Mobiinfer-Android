package com.mobiinfer.demo

import android.animation.ValueAnimator
import android.content.Context
import android.util.AttributeSet
import android.view.View
import android.view.ViewGroup
import android.view.animation.DecelerateInterpolator
import android.widget.FrameLayout

/**
 * Right-aligned wrapping row for model card actions. Children are measured at
 * their natural/fixed widths and flow onto another line when the available
 * width is too narrow for long localized labels.
 */
class ActionFlowLayout @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : ViewGroup(context, attrs) {

    private class Row(val items: List<View>, val width: Int, val height: Int)

    private val density = resources.displayMetrics.density
    private val horizontalGap = kotlin.math.round(16f * density).toInt()
    private val verticalGap = kotlin.math.round(8f * density).toInt()
    private val rows = ArrayList<Row>()
    private var desiredHeight = -1
    private var presentedHeight = -1
    private var heightAnimator: ValueAnimator? = null

    override fun generateDefaultLayoutParams(): ViewGroup.LayoutParams =
        FrameLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT)

    override fun generateLayoutParams(attrs: AttributeSet?): ViewGroup.LayoutParams =
        FrameLayout.LayoutParams(context, attrs)

    override fun checkLayoutParams(p: ViewGroup.LayoutParams?): Boolean = p is FrameLayout.LayoutParams

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        rows.clear()
        val widthMode = MeasureSpec.getMode(widthMeasureSpec)
        val widthSize = MeasureSpec.getSize(widthMeasureSpec)
        val maxWidth = if (widthMode == MeasureSpec.UNSPECIFIED) {
            Int.MAX_VALUE
        } else {
            (widthSize - paddingLeft - paddingRight).coerceAtLeast(0)
        }

        var rowItems = ArrayList<View>()
        var rowWidth = 0
        var rowHeight = 0
        var totalHeight = 0
        var maxRowWidth = 0
        var y = 0

        fun finishRow() {
            if (rowItems.isEmpty()) return
            rows.add(Row(rowItems, rowWidth, rowHeight))
            maxRowWidth = maxOf(maxRowWidth, rowWidth)
            totalHeight += rowHeight
            if (rows.size > 1) totalHeight += verticalGap
            y += rowHeight + verticalGap
            rowItems = ArrayList()
            rowWidth = 0
            rowHeight = 0
        }

        for (i in 0 until childCount) {
            val child = getChildAt(i)
            if (child.visibility == View.GONE) continue
            val lp = child.layoutParams
            val childWidthSpec = getChildMeasureSpec(
                MeasureSpec.makeMeasureSpec(maxWidth.coerceAtLeast(0), MeasureSpec.AT_MOST),
                0,
                lp?.width ?: ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            val childHeightSpec = getChildMeasureSpec(
                MeasureSpec.makeMeasureSpec(0, MeasureSpec.UNSPECIFIED),
                0,
                lp?.height ?: ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            child.measure(childWidthSpec, childHeightSpec)
            val cw = child.measuredWidth
            val ch = child.measuredHeight
            if (rowItems.isNotEmpty() && rowWidth + horizontalGap + cw > maxWidth) {
                finishRow()
            }
            if (rowItems.isNotEmpty()) rowWidth += horizontalGap
            rowItems.add(child)
            rowWidth += cw
            rowHeight = maxOf(rowHeight, ch)
        }
        finishRow()

        val desiredWidth = maxRowWidth + paddingLeft + paddingRight
        val measuredWidth = when (widthMode) {
            MeasureSpec.EXACTLY -> widthSize
            MeasureSpec.AT_MOST -> minOf(widthSize, desiredWidth)
            else -> desiredWidth
        }
        val targetHeight = totalHeight + paddingTop + paddingBottom
        if (desiredHeight != targetHeight) {
            desiredHeight = targetHeight
            if (presentedHeight >= 0 && isLaidOut && width > 0) {
                startHeightAnimation(targetHeight)
            } else {
                presentedHeight = targetHeight
            }
        }
        val measuredHeight = if (presentedHeight >= 0) presentedHeight else targetHeight
        setMeasuredDimension(measuredWidth, resolveSize(measuredHeight, heightMeasureSpec))
    }

    private fun startHeightAnimation(target: Int) {
        heightAnimator?.cancel()
        val start = presentedHeight.coerceAtLeast(0)
        if (start == target) {
            presentedHeight = target
            return
        }
        val animator = ValueAnimator.ofInt(start, target)
        animator.duration = 180L
        animator.interpolator = DecelerateInterpolator()
        animator.addUpdateListener { value ->
            presentedHeight = value.animatedValue as Int
            requestLayout()
        }
        animator.addListener(object : android.animation.AnimatorListenerAdapter() {
            override fun onAnimationEnd(animation: android.animation.Animator) {
                if (heightAnimator === animation) {
                    heightAnimator = null
                    if (presentedHeight != desiredHeight) {
                        presentedHeight = desiredHeight
                        requestLayout()
                    }
                }
            }
        })
        heightAnimator = animator
        animator.start()
    }

    override fun onDetachedFromWindow() {
        super.onDetachedFromWindow()
        heightAnimator?.cancel()
        heightAnimator = null
        if (desiredHeight >= 0) presentedHeight = desiredHeight
    }

    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        val availableWidth = width - paddingLeft - paddingRight
        var y = paddingTop
        for (row in rows) {
            val startX = paddingLeft + (availableWidth - row.width).coerceAtLeast(0)
            var x = startX
            for (child in row.items) {
                val top = y + (row.height - child.measuredHeight) / 2
                child.layout(x, top, x + child.measuredWidth, top + child.measuredHeight)
                x += child.measuredWidth + horizontalGap
            }
            y += row.height + verticalGap
        }
    }
}
