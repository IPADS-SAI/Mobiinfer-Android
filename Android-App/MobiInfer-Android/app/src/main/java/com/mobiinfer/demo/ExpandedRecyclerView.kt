package com.mobiinfer.demo

import android.content.Context
import android.util.AttributeSet
import androidx.recyclerview.widget.RecyclerView

/**
 * Non-scrolling [RecyclerView] that measures all of its items to full height
 * when hosted inside an outer [android.widget.ScrollView].
 *
 * A standard `wrap_content` [RecyclerView] inside a [android.widget.ScrollView]
 * receives an `UNSPECIFIED` height spec carrying the viewport size and stops
 * measuring after one screenful of rows, clipping later items off-screen.
 */
class ExpandedRecyclerView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : RecyclerView(context, attrs, defStyleAttr) {

    override fun onMeasure(widthSpec: Int, heightSpec: Int) {
        val expandedHeightSpec = MeasureSpec.makeMeasureSpec(Int.MAX_VALUE shr 2, MeasureSpec.AT_MOST)
        super.onMeasure(widthSpec, expandedHeightSpec)
    }
}
