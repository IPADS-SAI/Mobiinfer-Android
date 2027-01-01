package com.mobiinfer.demo

import android.content.SharedPreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class HyperOsVisionPolicyTest {

    private class FakeSharedPreferences : SharedPreferences {
        val data = LinkedHashMap<String, Any?>()

        override fun getAll(): MutableMap<String, *> = LinkedHashMap(data)
        override fun getString(key: String?, defValue: String?): String? =
            if (key != null && data.containsKey(key)) data[key] as? String else defValue
        @Suppress("UNCHECKED_CAST")
        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? =
            if (key != null && data.containsKey(key)) data[key] as? MutableSet<String> else defValues
        override fun getInt(key: String?, defValue: Int): Int {
            if (key == null || !data.containsKey(key)) return defValue
            return data[key] as? Int ?: throw ClassCastException("Not an Int: $key")
        }
        override fun getLong(key: String?, defValue: Long): Long =
            if (key != null && data.containsKey(key)) (data[key] as? Long) ?: defValue else defValue
        override fun getFloat(key: String?, defValue: Float): Float =
            if (key != null && data.containsKey(key)) (data[key] as? Float) ?: defValue else defValue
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

            override fun putString(key: String?, value: String?): SharedPreferences.Editor = apply {
                if (key != null) {
                    if (value == null) removals += key else updates[key] = value
                }
            }
            override fun putStringSet(key: String?, values: MutableSet<String>?): SharedPreferences.Editor = apply {
                if (key != null) {
                    if (values == null) removals += key else updates[key] = LinkedHashSet(values)
                }
            }
            override fun putInt(key: String?, value: Int): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun putLong(key: String?, value: Long): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun putFloat(key: String?, value: Float): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun putBoolean(key: String?, value: Boolean): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun remove(key: String?): SharedPreferences.Editor = apply {
                if (key != null) {
                    removals += key
                    updates.remove(key)
                }
            }
            override fun clear(): SharedPreferences.Editor = apply {
                clearAll = true
                updates.clear()
                removals.clear()
            }
            override fun commit(): Boolean {
                apply()
                return true
            }
            override fun apply() {
                if (clearAll) data.clear()
                for (k in removals) data.remove(k)
                data.putAll(updates)
            }
        }
    }

    @Test
    fun hyperOsDefaultsToFastResolutionAndTwoSlicesWhileNonHyperOsUnchanged() {
        val emptyPrefs = FakeSharedPreferences()

        assertEquals(
            VisionResolutionPreset.FAST,
            LlamaEngine.getVisionResolutionPreset(emptyPrefs, hyperOsDmaBufCapped = true),
        )
        assertEquals(
            2,
            LlamaEngine.getImageMaxSliceNums(emptyPrefs, hyperOsDmaBufCapped = true),
        )

        // Non-HyperOS devices keep 100% original defaults untouched.
        assertEquals(
            VisionResolutionPreset.HIGH_RES,
            LlamaEngine.getVisionResolutionPreset(emptyPrefs, hyperOsDmaBufCapped = false),
        )
        assertEquals(
            ModelPrefsStore.DEFAULT_IMAGE_SLICE,
            LlamaEngine.getImageMaxSliceNums(emptyPrefs, hyperOsDmaBufCapped = false),
        )
    }

    @Test
    fun hyperOsHonorsExplicitUserOverridesAndRecoversSafelyFromCorruptPrefs() {
        val prefs = FakeSharedPreferences()

        // Explicit user selections win over HyperOS conservative defaults.
        ModelPrefsStore.setVisionResolutionPreset(prefs, VisionResolutionPreset.BALANCED)
        ModelPrefsStore.setImageMaxSliceNumsPref(prefs, 5)
        assertEquals(
            VisionResolutionPreset.BALANCED,
            LlamaEngine.getVisionResolutionPreset(prefs, hyperOsDmaBufCapped = true),
        )
        assertEquals(5, LlamaEngine.getImageMaxSliceNums(prefs, hyperOsDmaBufCapped = true))

        ModelPrefsStore.setVisionResolutionPreset(prefs, VisionResolutionPreset.HIGH_RES)
        assertEquals(
            VisionResolutionPreset.HIGH_RES,
            LlamaEngine.getVisionResolutionPreset(prefs, hyperOsDmaBufCapped = true),
        )

        // Out-of-bounds stored slices are clamped cleanly.
        prefs.data[ModelPrefsStore.KEY_IMAGE_MAX_SLICE] = 0
        assertEquals(1, LlamaEngine.getImageMaxSliceNums(prefs, hyperOsDmaBufCapped = true))
        prefs.data[ModelPrefsStore.KEY_IMAGE_MAX_SLICE] = 99
        assertEquals(9, LlamaEngine.getImageMaxSliceNums(prefs, hyperOsDmaBufCapped = true))

        // Corrupted type or unknown token value falls back to device-appropriate default.
        prefs.data[ModelPrefsStore.KEY_VISION_RESOLUTION_MAX_TOKENS] = "bad-type"
        prefs.data[ModelPrefsStore.KEY_IMAGE_MAX_SLICE] = "bad-slice"
        assertEquals(
            VisionResolutionPreset.FAST,
            LlamaEngine.getVisionResolutionPreset(prefs, hyperOsDmaBufCapped = true),
        )
        assertEquals(2, LlamaEngine.getImageMaxSliceNums(prefs, hyperOsDmaBufCapped = true))
        assertEquals(
            VisionResolutionPreset.HIGH_RES,
            LlamaEngine.getVisionResolutionPreset(prefs, hyperOsDmaBufCapped = false),
        )
        assertEquals(
            ModelPrefsStore.DEFAULT_IMAGE_SLICE,
            LlamaEngine.getImageMaxSliceNums(prefs, hyperOsDmaBufCapped = false),
        )

        prefs.data[ModelPrefsStore.KEY_VISION_RESOLUTION_MAX_TOKENS] = 4096
        assertEquals(
            VisionResolutionPreset.FAST,
            LlamaEngine.getVisionResolutionPreset(prefs, hyperOsDmaBufCapped = true),
        )
        assertEquals(
            VisionResolutionPreset.HIGH_RES,
            LlamaEngine.getVisionResolutionPreset(prefs, hyperOsDmaBufCapped = false),
        )
    }

    @Test
    fun hyperOsDefaultPresetCapsVisionTokensAcrossMoeAndDenseModels() {
        val hyperOsDefault = VisionResolutionPreset.defaultPreset(hyperOsDmaBufCapped = true)
        val nonHyperOsDefault = VisionResolutionPreset.defaultPreset(hyperOsDmaBufCapped = false)
        assertEquals(VisionResolutionPreset.FAST, hyperOsDefault)
        assertEquals(VisionResolutionPreset.HIGH_RES, nonHyperOsDefault)

        val qwen4 = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-iq2-nl-g16", RuntimeBackend.NPU_HEXAGON))
        val qwen35 = requireNotNull(ModelInfo.findModelFor("qwen35-35b-a3b-q2k", RuntimeBackend.NPU_HEXAGON))
        val qwen3vl = requireNotNull(ModelInfo.findModelFor("qwen3-vl-4b-instruct", RuntimeBackend.NPU_HEXAGON))

        assertEquals(64 to 256, VisionResolutionPreset.resolveTokenLimits(qwen4, hyperOsDefault, lowVmem = false))
        assertEquals(64 to 256, VisionResolutionPreset.resolveTokenLimits(qwen35, hyperOsDefault, lowVmem = false))
        assertEquals(64 to 256, VisionResolutionPreset.resolveTokenLimits(qwen3vl, hyperOsDefault, lowVmem = false))

        assertEquals(64 to 1024, VisionResolutionPreset.resolveTokenLimits(qwen4, nonHyperOsDefault, lowVmem = false))
        assertEquals(1024 to 1024, VisionResolutionPreset.resolveTokenLimits(qwen35, nonHyperOsDefault, lowVmem = false))
        assertEquals(-1 to -1, VisionResolutionPreset.resolveTokenLimits(qwen3vl, nonHyperOsDefault, lowVmem = false))
    }

    @Test
    fun visionHtpDefaultDisabledOnHyperOsAndLowVmemUnlessExplicitlyOverridden() {
        // Non-HyperOS normal Hexagon (v79/v81/v85): HTP vision stays enabled.
        assertTrue(
            VisionResolutionPreset.resolveDefaultVisionHtpEnabled(
                isHexagonBackend = true,
                lowVmem = false,
                hyperOsDmaBufCapped = false,
            )
        )
        // HyperOS normal Hexagon (e.g. Xiaomi 18 v85): defaults to CPU vision (false).
        assertFalse(
            VisionResolutionPreset.resolveDefaultVisionHtpEnabled(
                isHexagonBackend = true,
                lowVmem = false,
                hyperOsDmaBufCapped = true,
            )
        )
        // Low-VMEM Hexagon (v73/v75): stays disabled regardless of HyperOS.
        assertFalse(
            VisionResolutionPreset.resolveDefaultVisionHtpEnabled(
                isHexagonBackend = true,
                lowVmem = true,
                hyperOsDmaBufCapped = false,
            )
        )
        // Explicit override wins on Hexagon.
        assertTrue(
            VisionResolutionPreset.resolveDefaultVisionHtpEnabled(
                isHexagonBackend = true,
                lowVmem = false,
                hyperOsDmaBufCapped = true,
                explicitOverride = true,
            )
        )
        assertFalse(
            VisionResolutionPreset.resolveDefaultVisionHtpEnabled(
                isHexagonBackend = true,
                lowVmem = false,
                hyperOsDmaBufCapped = false,
                explicitOverride = false,
            )
        )
        // Non-Hexagon backends never enable Hexagon HTP vision.
        assertFalse(
            VisionResolutionPreset.resolveDefaultVisionHtpEnabled(
                isHexagonBackend = false,
                lowVmem = false,
                hyperOsDmaBufCapped = false,
                explicitOverride = true,
            )
        )
    }

    @Test
    fun syncHyperOsDmaBufCapEnvExportsOnlyOnHyperOsWithoutClobberingExistingEnv() {
        val env = LinkedHashMap<String, String>()
        val setIfAbsent: (String, String) -> Unit = { name, value ->
            env.putIfAbsent(name, value)
        }

        // Non-HyperOS is a strict no-op.
        assertFalse(LlamaEngine.syncHyperOsDmaBufCapEnv(hyperOsDmaBufCapped = false, setEnvIfAbsent = setIfAbsent))
        assertTrue(env.isEmpty())

        // HyperOS exports MOBI_HYPEROS_DMABUF_CAP=1 when unset.
        assertTrue(LlamaEngine.syncHyperOsDmaBufCapEnv(hyperOsDmaBufCapped = true, setEnvIfAbsent = setIfAbsent))
        assertEquals("1", env[VisionResolutionPreset.HYPEROS_DMABUF_CAP_ENV])

        // Existing explicit override (e.g. "0") is preserved.
        env[VisionResolutionPreset.HYPEROS_DMABUF_CAP_ENV] = "0"
        assertTrue(LlamaEngine.syncHyperOsDmaBufCapEnv(hyperOsDmaBufCapped = true, setEnvIfAbsent = setIfAbsent))
        assertEquals("0", env[VisionResolutionPreset.HYPEROS_DMABUF_CAP_ENV])

        // Setter errors fail soft without crashing engine initialization.
        assertFalse(
            LlamaEngine.syncHyperOsDmaBufCapEnv(hyperOsDmaBufCapped = true) { _, _ ->
                throw SecurityException("simulated setenv failure")
            }
        )
    }

    @Test
    fun xiaomiDeviceDetectionMatchesHyperOsCapBrandsOnly() {
        assertTrue(ModelPrefsStore.isXiaomiDevice(manufacturer = "Xiaomi", brand = "Xiaomi"))
        assertTrue(ModelPrefsStore.isXiaomiDevice(manufacturer = "Xiaomi", brand = "Redmi"))
        assertTrue(ModelPrefsStore.isXiaomiDevice(manufacturer = "Xiaomi", brand = "POCO"))
        assertTrue(ModelPrefsStore.isXiaomiDevice(manufacturer = "BlackShark", brand = "blackshark"))

        assertFalse(ModelPrefsStore.isXiaomiDevice(manufacturer = "vivo", brand = "vivo"))
        assertFalse(ModelPrefsStore.isXiaomiDevice(manufacturer = "OnePlus", brand = "OnePlus"))
        assertFalse(ModelPrefsStore.isXiaomiDevice(manufacturer = "nubia", brand = "nubia"))
        assertFalse(ModelPrefsStore.isXiaomiDevice(manufacturer = "samsung", brand = "samsung"))
        assertFalse(ModelPrefsStore.isXiaomiDevice(manufacturer = "Google", brand = "google"))
    }
}
