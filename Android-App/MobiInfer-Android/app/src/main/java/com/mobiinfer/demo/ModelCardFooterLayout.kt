package com.mobiinfer.demo

import android.content.Context
import android.util.AttributeSet
import android.view.View
import android.view.ViewGroup
import android.widget.TextView

/**
 * Two-row card footer with reserved slots and responsive action wrapping.
 *
 * Row 1 (32dp): status text (up to two lines) + fixed 64dp model-size slot.
 * Row 2 (min 32dp): uncensored switch on the left, action pills on the
 * right. Actions wrap onto a second line only when the locale or state needs
 * more width; [ActionFlowLayout] animates that height change.
 */
class ModelCardFooterLayout @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : ViewGroup(context, attrs) {

    private val density = resources.displayMetrics.density
    private val infoHeight = dp(32f)
    private val minActionRowHeight = dp(32f)
    private val uncHeight = dp(28f)
    private val gap = dp(12f)

    private var statusRow: View? = null
    private var uncSlot: View? = null
    private var actions: View? = null
    private var stateText: TextView? = null
    private var actionAreaWidth = 0
    private var row2Height = 0

    override fun onFinishInflate() {
        super.onFinishInflate()
        statusRow = findViewById(R.id.row_model_status)
        uncSlot = findViewById(R.id.container_model_uncensored_slot)
        actions = findViewById(R.id.row_model_bottom_actions)
        stateText = findViewById(R.id.tv_model_state)
    }

    private fun dp(value: Float): Int = kotlin.math.round(value * density).toInt()

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val width = MeasureSpec.getSize(widthMeasureSpec)
        val status = statusRow
        val unc = uncSlot
        val acts = actions
        val uncVisible = unc != null && unc.visibility != GONE
        stateText?.maxLines = 2

        status?.measure(
            MeasureSpec.makeMeasureSpec(width, MeasureSpec.EXACTLY),
            MeasureSpec.makeMeasureSpec(infoHeight, MeasureSpec.EXACTLY),
        )
        var uncWidth = 0
        if (uncVisible) {
            unc?.measure(
                MeasureSpec.makeMeasureSpec(width, MeasureSpec.AT_MOST),
                MeasureSpec.makeMeasureSpec(uncHeight, MeasureSpec.EXACTLY),
            )
            uncWidth = unc?.measuredWidth ?: 0
        }
        val available = (width - if (uncVisible) uncWidth + gap else 0).coerceAtLeast(0)
        actionAreaWidth = available
        acts?.measure(
            MeasureSpec.makeMeasureSpec(available, MeasureSpec.EXACTLY),
            MeasureSpec.makeMeasureSpec(0, MeasureSpec.UNSPECIFIED),
        )
        row2Height = maxOf(minActionRowHeight, uncHeight, acts?.measuredHeight ?: 0)
        setMeasuredDimension(width, infoHeight + row2Height)
    }

    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        val width = r - l
        val status = statusRow
        val unc = uncSlot
        val acts = actions
        val uncVisible = unc != null && unc.visibility != GONE
        status?.layout(0, 0, width, infoHeight)
        val row2Top = infoHeight
        val flowHeight = acts?.measuredHeight ?: 0
        if (uncVisible) {
            val uncW = unc?.measuredWidth ?: 0
            val uncTop = if (flowHeight > minActionRowHeight) {
                row2Top + row2Height - minActionRowHeight + (minActionRowHeight - uncHeight) / 2
            } else {
                row2Top + (row2Height - uncHeight) / 2
            }
            unc?.layout(0, uncTop, uncW, uncTop + uncHeight)
        }
        val actionsLeft = width - actionAreaWidth
        val actionsTop = row2Top + (row2Height - flowHeight).coerceAtLeast(0) / 2
        acts?.layout(actionsLeft, actionsTop, actionsLeft + actionAreaWidth, actionsTop + flowHeight)
    }
}
