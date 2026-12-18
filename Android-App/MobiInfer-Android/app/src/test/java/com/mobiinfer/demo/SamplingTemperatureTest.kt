package com.mobiinfer.demo

import android.content.SharedPreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SamplingTemperatureTest {

    private class FakePrefs : SharedPreferences {
        val data = LinkedHashMap<String, Any?>()

        override fun getAll(): MutableMap<String, *> = LinkedHashMap(data)
        override fun getString(key: String?, defValue: String?): String? =
            if (key != null && data.containsKey(key)) data[key] as? String else defValue
        @Suppress("UNCHECKED_CAST")
        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? =
            if (key != null && data.containsKey(key)) data[key] as? MutableSet<String> else defValues
        override fun getInt(key: String?, defValue: Int): Int =
            if (key != null && data.containsKey(key)) (data[key] as? Int) ?: defValue else defValue
        override fun getLong(key: String?, defValue: Long): Long =
            if (key != null && data.containsKey(key)) (data[key] as? Long) ?: defValue else defValue
        override fun getFloat(key: String?, defValue: Float): Float {
            if (key == null || !data.containsKey(key)) return defValue
            return data[key] as Float
        }
        override fun getBoolean(key: String?, defValue: Boolean): Boolean =
            if (key != null && data.containsKey(key)) (data[key] as? Boolean) ?: defValue else defValue
        override fun contains(key: String?): Boolean = key != null && data.containsKey(key)
        override fun edit(): SharedPreferences.Editor = EditorImpl()
        override fun registerOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) {}
        override fun unregisterOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) {}

        private inner class EditorImpl : SharedPreferences.Editor {
            private val updates = LinkedHashMap<String, Any?>()
            private val removals = LinkedHashSet<String>()
            private var clearAll = false

            override fun putString(key: String?, value: String?) = apply {
                if (key != null) {
                    if (value == null) removals += key else updates[key] = value
                }
            }
            override fun putStringSet(key: String?, values: MutableSet<String>?) = apply {
                if (key != null) {
                    if (values == null) removals += key else updates[key] = LinkedHashSet(values)
                }
            }
            override fun putInt(key: String?, value: Int) = apply { if (key != null) updates[key] = value }
            override fun putLong(key: String?, value: Long) = apply { if (key != null) updates[key] = value }
            override fun putFloat(key: String?, value: Float) = apply { if (key != null) updates[key] = value }
            override fun putBoolean(key: String?, value: Boolean) = apply { if (key != null) updates[key] = value }
            override fun remove(key: String?) = apply { if (key != null) removals += key }
            override fun clear() = apply { clearAll = true }
            override fun commit(): Boolean {
                apply()
                return true
            }
            override fun apply() {
                if (clearAll) data.clear()
                removals.forEach { data.remove(it) }
                data.putAll(updates)
            }
        }
    }

    @Test
    fun sanitizeClampsSnapsAndRecoversNonFiniteValues() {
        assertEquals(0.6f, SamplingTemperature.DEFAULT, 1e-6f)
        assertEquals(0.0f, SamplingTemperature.MIN, 1e-6f)
        assertEquals(1.5f, SamplingTemperature.MAX, 1e-6f)
        assertEquals(0.1f, SamplingTemperature.STEP, 1e-6f)

        // Non-finite values always fall back to default 0.6.
        assertEquals(0.6f, SamplingTemperature.sanitize(Float.NaN), 1e-6f)
        assertEquals(0.6f, SamplingTemperature.sanitize(Float.POSITIVE_INFINITY), 1e-6f)
        assertEquals(0.6f, SamplingTemperature.sanitize(Float.NEGATIVE_INFINITY), 1e-6f)

        // Range clamping and -0.0f normalization.
        assertEquals(0.0f, SamplingTemperature.sanitize(-1.0f), 1e-6f)
        assertEquals(0.0f, SamplingTemperature.sanitize(-0.0f), 1e-6f)
        assertEquals(0, java.lang.Float.floatToRawIntBits(SamplingTemperature.sanitize(-0.0f)))
        assertEquals(1.5f, SamplingTemperature.sanitize(2.7f), 1e-6f)

        // Exact 0.1 grid snapping.
        assertEquals(0.3f, SamplingTemperature.sanitize(0.34f), 1e-6f)
        assertEquals(0.4f, SamplingTemperature.sanitize(0.36f), 1e-6f)
        assertEquals(0.6f, SamplingTemperature.sanitize(0.60000002f), 1e-6f)
        assertEquals(1.2f, SamplingTemperature.sanitize(1.19f), 1e-6f)
    }

    @Test
    fun classifyCoversAllSliderSteps() {
        assertEquals(SamplingTemperature.Tier.GREEDY, SamplingTemperature.classify(0.0f))
        for (tenths in 1..5) {
            assertEquals(
                "tenths=$tenths should be FOCUSED",
                SamplingTemperature.Tier.FOCUSED,
                SamplingTemperature.classify(tenths / 10f)
            )
        }
        assertEquals(SamplingTemperature.Tier.BALANCED, SamplingTemperature.classify(0.6f))
        assertTrue(SamplingTemperature.isDefault(0.6f))
        assertFalse(SamplingTemperature.isDefault(0.0f))
        assertFalse(SamplingTemperature.isDefault(0.7f))
        for (tenths in 7..15) {
            assertEquals(
                "tenths=$tenths should be CREATIVE",
                SamplingTemperature.Tier.CREATIVE,
                SamplingTemperature.classify(tenths / 10f)
            )
        }
    }

    @Test
    fun formatLabelProducesExpectedBilingualStrings() {
        assertEquals(
            "0.0 · 贪心确定",
            SamplingTemperature.formatLabel(0.0f, "贪心确定", "偏严谨", "推荐均衡", "更有创意")
        )
        assertEquals(
            "0.3 · 偏严谨",
            SamplingTemperature.formatLabel(0.3f, "贪心确定", "偏严谨", "推荐均衡", "更有创意")
        )
        assertEquals(
            "0.6 · 推荐均衡",
            SamplingTemperature.formatLabel(0.6f, "贪心确定", "偏严谨", "推荐均衡", "更有创意")
        )
        assertEquals(
            "1.0 · 更有创意",
            SamplingTemperature.formatLabel(1.0f, "贪心确定", "偏严谨", "推荐均衡", "更有创意")
        )
        assertEquals(
            "0.6 · Balanced (Default)",
            SamplingTemperature.formatLabel(Float.NaN, "Greedy", "Focused", "Balanced (Default)", "Creative")
        )
        assertEquals(
            "0.0 · Greedy",
            SamplingTemperature.formatLabel(-0.2f, "Greedy", "Focused", "Balanced (Default)", "Creative")
        )
    }

    @Test
    fun prefsStorePersistsWithoutTriggeringModelReloadAndRecoversBadValues() {
        val prefs = FakePrefs()

        // Default is 0.6 when unset.
        assertEquals(0.6f, ModelPrefsStore.getSamplingTemperature(prefs), 1e-6f)

        // Setting temperature persists clamped/snapped value and never marks KEY_RUNTIME_RELOAD.
        val saved0 = ModelPrefsStore.setSamplingTemperature(prefs, 0.0f)
        assertEquals(0.0f, saved0, 1e-6f)
        assertEquals(0.0f, ModelPrefsStore.getSamplingTemperature(prefs), 1e-6f)
        assertFalse(
            "temperature change must not require model reload",
            ModelPrefsStore.consumeRuntimeReloadPending(prefs)
        )

        val savedHigh = ModelPrefsStore.setSamplingTemperature(prefs, 2.5f)
        assertEquals(1.5f, savedHigh, 1e-6f)
        assertEquals(1.5f, ModelPrefsStore.getSamplingTemperature(prefs), 1e-6f)
        assertFalse(ModelPrefsStore.consumeRuntimeReloadPending(prefs))

        // Corrupt stored values (NaN / wrong type) safely recover to default 0.6.
        prefs.data[ModelPrefsStore.KEY_SAMPLING_TEMPERATURE] = Float.NaN
        assertEquals(0.6f, ModelPrefsStore.getSamplingTemperature(prefs), 1e-6f)
        prefs.data[ModelPrefsStore.KEY_SAMPLING_TEMPERATURE] = "corrupt_string"
        assertEquals(0.6f, ModelPrefsStore.getSamplingTemperature(prefs), 1e-6f)
    }
}
