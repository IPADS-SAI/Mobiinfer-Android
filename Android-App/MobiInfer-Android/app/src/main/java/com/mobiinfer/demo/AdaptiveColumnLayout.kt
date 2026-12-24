package com.mobiinfer.demo

import android.app.Activity
import android.content.Context
import android.content.pm.ActivityInfo
import android.content.res.Configuration
import android.util.AttributeSet
import android.widget.LinearLayout
import kotlin.math.roundToInt

/** Keep the manifest's portrait policy on phones, including during split-screen resize. */
internal fun Activity.updateWindowOrientation(config: Configuration) {
    val canRotate = config.smallestScreenWidthDp >= 600 ||
        packageManager.hasSystemFeature("android.hardware.sensor.hinge_angle")
    val desired = if (canRotate) {
        ActivityInfo.SCREEN_ORIENTATION_UNSPECIFIED
    } else {
        ActivityInfo.SCREEN_ORIENTATION_PORTRAIT
    }
    if (requestedOrientation != desired) requestedOrientation = desired
}

/**
 * Center a column inside the space left by the parent's system-bar and IME insets.
 * Measure again on every resize, including when a folded window becomes narrow.
 * Child padding, the conversation drawer and the full-window loading overlay stay intact.
 */
class AdaptiveColumnLayout(context: Context, attrs: AttributeSet?) : LinearLayout(context, attrs) {
    var maxWidthDp = 0
        set(value) {
            field = value
            requestLayout()
        }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        requestLayout()
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val width = MeasureSpec.getSize(widthMeasureSpec)
        val maxWidth = (maxWidthDp * resources.displayMetrics.density).roundToInt()
        val gutter = if (maxWidth > 0 && MeasureSpec.getMode(widthMeasureSpec) == MeasureSpec.EXACTLY) {
            ((width - maxWidth) / 2).coerceAtLeast(0)
        } else 0
        if (paddingLeft != gutter || paddingRight != gutter) {
            setPadding(gutter, paddingTop, gutter, paddingBottom)
        }
        super.onMeasure(widthMeasureSpec, heightMeasureSpec)
    }
}
