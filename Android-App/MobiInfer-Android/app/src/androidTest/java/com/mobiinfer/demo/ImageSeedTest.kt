package com.mobiinfer.demo

import android.content.Context
import android.widget.EditText
import android.view.View
import androidx.test.core.app.ActivityScenario
import androidx.test.core.app.ApplicationProvider
import org.junit.Assert.assertEquals
import org.junit.Test

class ImageSeedTest {
    @Test
    fun fullSeedSurvivesEditingAndReuse() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        val original = LlamaEngine.getImageGenSeed(context)
        val previous = LlamaEngine.getLastImageSeed(context)
        try {
            LlamaEngine.setLastImageSeed(context, 3987654321L)
            ActivityScenario.launch(ModelManagerActivity::class.java).use { scenario ->
                scenario.onActivity { activity ->
                    val field = activity.findViewById<EditText>(R.id.et_image_seed)
                    field.setText("123456789")
                    assertEquals(123456789L, LlamaEngine.getImageGenSeed(context))
                    field.setText("4294967295")
                    for (invalid in listOf("4294967296", "12345678901")) {
                        field.text.replace(0, field.length(), invalid)
                        assertEquals("4294967295", field.text.toString())
                        assertEquals(4294967295L, LlamaEngine.getImageGenSeed(context))
                    }
                    field.text.clear()
                    assertEquals(-1L, LlamaEngine.getImageGenSeed(context))
                    val last = activity.findViewById<View>(R.id.btn_image_seed_last)
                    assertEquals(View.VISIBLE, last.visibility)
                    last.performClick()
                    assertEquals("3987654321", field.text.toString())
                    assertEquals(3987654321L, LlamaEngine.getImageGenSeed(context))
                }
                scenario.recreate()
                scenario.onActivity {
                    assertEquals("3987654321", it.findViewById<EditText>(R.id.et_image_seed).text.toString())
                }
            }
        } finally {
            LlamaEngine.setImageGenSeed(context, original)
            LlamaEngine.setLastImageSeed(context, previous)
        }
    }
}
