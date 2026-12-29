package com.mobiinfer.demo

import android.content.Context
import android.graphics.Typeface
import android.text.TextUtils
import android.util.AttributeSet
import android.util.TypedValue
import android.view.Gravity
import android.widget.Button
import androidx.appcompat.widget.AppCompatTextView

/**
 * Compact pill action used in the model card footer. The view keeps a 48dp
 * touch height while its background draws a 32dp-high pill, matching the
 * precision chips visually.
 */
class ModelActionButton @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0,
) : AppCompatTextView(context, attrs, defStyleAttr) {

    init {
        gravity = Gravity.CENTER
        includeFontPadding = false
        maxLines = 1
        isSingleLine = true
        ellipsize = TextUtils.TruncateAt.END
        setPadding(0, 0, 0, 0)
        setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f)
        letterSpacing = 0f
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        minWidth = 0
        minHeight = 0
        isClickable = true
        isFocusable = true
    }

    override fun getAccessibilityClassName(): CharSequence = Button::class.java.name
}