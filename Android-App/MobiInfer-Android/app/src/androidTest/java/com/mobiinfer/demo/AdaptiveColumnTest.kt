package com.mobiinfer.demo

import android.content.ComponentName
import android.content.pm.ActivityInfo
import android.view.ContextThemeWrapper
import android.view.LayoutInflater
import android.view.View
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.mobiinfer.demo.ui.home.HomeContentMaxWidth
import kotlin.math.roundToInt
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class AdaptiveColumnTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()

    @Test
    fun phoneOrientationRemainsPortrait() {
        val context = instrumentation.targetContext
        for (activity in listOf(MainActivity::class.java, ModelManagerActivity::class.java,
                                TtsActivity::class.java, ImageViewerActivity::class.java)) {
            val info = context.packageManager.getActivityInfo(ComponentName(context, activity), 0)
            assertEquals(activity.name, ActivityInfo.SCREEN_ORIENTATION_PORTRAIT, info.screenOrientation)
        }
    }

    @Test
    fun resizeResetsSettingsColumnAndKeepsHomeMaxWidth() {
        instrumentation.runOnMainSync {
            val context = ContextThemeWrapper(instrumentation.targetContext, R.style.Theme_MiniCPMVdemo)
            val inflater = LayoutInflater.from(context)
            val settings = inflater.inflate(R.layout.activity_model_manager, null)
            val manager = settings.findViewById<AdaptiveColumnLayout>(R.id.model_manager_column)
            manager.maxWidthDp = 720
            val density = context.resources.displayMetrics.density
            fun px(dp: Int) = (dp * density).roundToInt()
            fun exact(value: Int) = View.MeasureSpec.makeMeasureSpec(value, View.MeasureSpec.EXACTLY)
            for ((w, h) in listOf(360 to 800, 960 to 680, 760 to 520, 320 to 480, 412 to 820)) {
                val width = px(w)
                settings.measure(exact(width), exact(px(h)))
                settings.layout(0, 0, width, px(h))
                val expected = ((width - px(720)) / 2).coerceAtLeast(0)
                assertEquals(expected, manager.paddingLeft)
                assertEquals(expected, manager.paddingRight)
                assertEquals(width, settings.width)
            }
            // The Compose home column keeps the legacy 640dp max width.
            assertEquals(640f, HomeContentMaxWidth.value, 0f)
        }
    }
}
