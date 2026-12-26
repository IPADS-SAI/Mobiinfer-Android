package com.mobiinfer.demo

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.view.View
import androidx.test.core.app.ActivityScenario
import androidx.test.core.app.ApplicationProvider
import com.google.android.material.slider.Slider
import org.junit.Assert.assertEquals
import org.junit.Test

class ImageSliderPreferencesTest {
    @Test
    fun oldDimensionsRenderAfterRecreation() {
        val prefs = ApplicationProvider.getApplicationContext<Context>()
            .getSharedPreferences(ModelPrefsStore.PREFS_NAME, Context.MODE_PRIVATE)
        val width = ModelPrefsStore.KEY_IMAGE_WIDTH
        val height = ModelPrefsStore.KEY_IMAGE_HEIGHT
        val original = prefs.all
        try {
            prefs.edit().putInt(width, 513).putInt(height, 767).apply()
            checkAfterRecreation(R.id.slider_image_width to 512f, R.id.slider_image_height to 768f)
        } finally {
            prefs.edit().apply {
                for (key in listOf(width, height)) {
                    if (key in original) putInt(key, original[key] as Int) else remove(key)
                }
            }.apply()
        }
    }

    @Test
    fun legacyCfgRendersAfterRecreation() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val prefs = context.getSharedPreferences(ModelPrefsStore.PREFS_NAME, Context.MODE_PRIVATE)
        val model = LlamaEngine.getSelectedModel(context)
        val key = if (model.defaultCfg == null) ModelPrefsStore.KEY_IMAGE_CFG
                  else "${ModelPrefsStore.KEY_IMAGE_CFG}.${model.id}"
        val custom = "$key.custom"
        val original = prefs.all
        try {
            prefs.edit().putFloat(key, 12f).apply {
                if (model.defaultCfg != null) putBoolean(custom, true)
            }.apply()
            checkAfterRecreation(R.id.slider_image_cfg to 10f)
        } finally {
            prefs.edit().apply {
                if (key in original) putFloat(key, original[key] as Float) else remove(key)
                if (model.defaultCfg != null) {
                    if (custom in original) putBoolean(custom, original[custom] as Boolean) else remove(custom)
                }
            }.apply()
        }
    }

    private fun checkAfterRecreation(vararg expected: Pair<Int, Float>) {
        ActivityScenario.launch(ModelManagerActivity::class.java).use { scenario ->
            repeat(2) { pass ->
                if (pass == 1) scenario.recreate()
                scenario.onActivity { activity ->
                    val bitmap = Bitmap.createBitmap(800, 144, Bitmap.Config.ARGB_8888)
                    try {
                        for ((id, value) in expected) {
                            val slider = activity.findViewById<Slider>(id)
                            // Material validates the range and step on draw. This section
                            // may be collapsed when the selected model is text-only.
                            slider.measure(
                                View.MeasureSpec.makeMeasureSpec(bitmap.width, View.MeasureSpec.EXACTLY),
                                View.MeasureSpec.makeMeasureSpec(bitmap.height, View.MeasureSpec.EXACTLY),
                            )
                            slider.layout(0, 0, bitmap.width, bitmap.height)
                            slider.draw(Canvas(bitmap))
                            assertEquals(value, slider.value, 0.001f)
                        }
                    } finally {
                        bitmap.recycle()
                    }
                }
            }
        }
    }
}
