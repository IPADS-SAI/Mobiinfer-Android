package com.mobiinfer.demo

import android.view.ContextThemeWrapper
import android.view.LayoutInflater
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.google.android.material.slider.Slider
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class TtsControlsTest {
    @Test
    fun everySelectableTimestepCountIsPositive() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        instrumentation.runOnMainSync {
            val context = ContextThemeWrapper(instrumentation.targetContext, R.style.Theme_MiniCPMVdemo)
            val controls = LayoutInflater.from(context).inflate(R.layout.activity_tts, null)
            val steps = controls.findViewById<Slider>(R.id.slider_timesteps)
            assertTrue(steps.valueFrom.toInt() >= 1)
            assertEquals(1f, steps.stepSize, 0f)
            assertTrue(steps.value in steps.valueFrom..steps.valueTo)
        }
    }
}
