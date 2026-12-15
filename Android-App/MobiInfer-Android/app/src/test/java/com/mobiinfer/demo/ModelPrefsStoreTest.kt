package com.mobiinfer.demo

import android.content.SharedPreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.lang.reflect.Modifier

class ModelPrefsStoreTest {

    private class FakeSharedPreferences : SharedPreferences {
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
    fun legacySharedPreferenceKeyNamesRemainUnchanged() {
        assertEquals("model_prefs", ModelPrefsStore.PREFS_NAME)
        assertEquals("minicpm47_memory_budget_v3_mb", ModelPrefsStore.KEY_MEMORY_BUDGET_MB)
        assertEquals("minicpm47_memory_budget_v2_mb", ModelPrefsStore.KEY_MEMORY_BUDGET_V2_MB)
        assertEquals("minicpm47_memory_budget_reload_pending", ModelPrefsStore.KEY_RUNTIME_RELOAD)
        assertEquals("context_size_tokens", ModelPrefsStore.KEY_CONTEXT_SIZE)
        assertEquals("moe_elastic_resize_enabled", ModelPrefsStore.KEY_ELASTIC_RESIZE)
        assertEquals("htp_dma_pacing_foreground_enabled", ModelPrefsStore.KEY_DMA_PACING)
        assertEquals("selected_model_id", ModelPrefsStore.KEY_SELECTED_MODEL)
        assertEquals("default_model_applied_id", ModelPrefsStore.KEY_DEFAULT_MODEL_APPLIED)
        assertEquals("model_switched", ModelPrefsStore.KEY_MODEL_SWITCHED)
        assertEquals("enable_thinking", ModelPrefsStore.KEY_ENABLE_THINKING)
        assertEquals("image_max_slice_nums", ModelPrefsStore.KEY_IMAGE_MAX_SLICE)
        assertEquals("image_scale_factor", ModelPrefsStore.KEY_IMAGE_SCALE_FACTOR)
        assertEquals("image_extra_owner", ModelPrefsStore.KEY_SHARED_EXTRA)
    }

    @Test
    fun freshSm8850UsesElasticProfileOnlyAt16GbAndAbove() {
        val gib = 1024L * 1024 * 1024
        for (ram in listOf(14 * gib, 15596872L * 1024, 24 * gib)) {
            val prefs = FakeSharedPreferences()
            ModelPrefsStore.seedDeviceDefaults(prefs, "SM8850", ram)
            assertEquals(11200, ModelPrefsStore.getMemoryBudgetMb(prefs, 12800))
            assertTrue(ModelPrefsStore.isElasticResizeEnabled(prefs))
            assertEquals(4096, ModelPrefsStore.getContextSize(prefs, 16384))
        }
        for ((soc, ram) in listOf("SM8850" to 12 * gib, "SM8750" to 16 * gib, "" to 24 * gib)) {
            val prefs = FakeSharedPreferences()
            ModelPrefsStore.seedDeviceDefaults(prefs, soc, ram)
            assertTrue(prefs.data.isEmpty())
        }
    }

    @Test
    fun deviceDefaultsNeverOverwriteExistingPreferences() {
        val prefs = FakeSharedPreferences()
        prefs.data[ModelPrefsStore.KEY_MEMORY_BUDGET_V2_MB] = 8200
        ModelPrefsStore.seedDeviceDefaults(prefs, "SM8850", 16L shl 30)
        assertEquals(8200, ModelPrefsStore.getMemoryBudgetMb(prefs, 12800))
        assertFalse(ModelPrefsStore.isElasticResizeEnabled(prefs))
        ModelPrefsStore.setElasticResizeEnabled(prefs, false)
        ModelPrefsStore.seedDeviceDefaults(prefs, "SM8850", 16L shl 30)
        assertFalse(ModelPrefsStore.isElasticResizeEnabled(prefs))
    }

    @Test
    fun memoryBudgetMigratesFromV2AndMarksReloadPendingOnce() {
        val prefs = FakeSharedPreferences()
        prefs.data[ModelPrefsStore.KEY_MEMORY_BUDGET_V2_MB] = 7400

        val migrated = ModelPrefsStore.getMemoryBudgetMb(prefs, maxMb = 12800)
        assertEquals(7400, migrated)
        assertEquals(7400, prefs.data[ModelPrefsStore.KEY_MEMORY_BUDGET_MB])
        assertTrue(ModelPrefsStore.consumeRuntimeReloadPending(prefs))
        assertFalse(ModelPrefsStore.consumeRuntimeReloadPending(prefs))

        // Writing the same value should not re-trigger reload pending.
        ModelPrefsStore.setMemoryBudgetMb(prefs, maxMb = 12800, value = 7400)
        assertFalse(ModelPrefsStore.consumeRuntimeReloadPending(prefs))

        // Changing the value sets reload pending.
        ModelPrefsStore.setMemoryBudgetMb(prefs, maxMb = 12800, value = 9000)
        assertEquals(9000, ModelPrefsStore.getMemoryBudgetMb(prefs, maxMb = 12800))
        assertTrue(ModelPrefsStore.consumeRuntimeReloadPending(prefs))
    }

    @Test
    fun contextSizeElasticResizeAndDmaPacingRoundTrip() {
        val prefs = FakeSharedPreferences()
        assertEquals(ModelPrefsStore.DEFAULT_CONTEXT_SIZE, ModelPrefsStore.getContextSize(prefs, 32768))
        assertFalse(ModelPrefsStore.isElasticResizeEnabled(prefs))
        assertFalse(ModelPrefsStore.isForegroundDmaPacingEnabled(prefs))

        ModelPrefsStore.setContextSize(prefs, 32768, 16384)
        assertEquals(16384, ModelPrefsStore.getContextSize(prefs, 32768))
        assertTrue(ModelPrefsStore.consumeRuntimeReloadPending(prefs))

        ModelPrefsStore.setElasticResizeEnabled(prefs, true)
        assertTrue(ModelPrefsStore.isElasticResizeEnabled(prefs))
        assertTrue(ModelPrefsStore.consumeRuntimeReloadPending(prefs))

        ModelPrefsStore.setForegroundDmaPacingEnabled(prefs, true)
        assertTrue(ModelPrefsStore.isForegroundDmaPacingEnabled(prefs))
        // DMA pacing is live-updated without requiring a model reload.
        assertFalse(ModelPrefsStore.consumeRuntimeReloadPending(prefs))
    }

    @Test
    fun imageGenPrefsClampAndPersistTimingAndModelOverrides() {
        val prefs = FakeSharedPreferences()
        ModelPrefsStore.setImageGenWidth(prefs, 4096)
        assertEquals(ModelPrefsStore.MAX_IMAGE_GEN_SIDE, ModelPrefsStore.getImageGenWidth(prefs))
        ModelPrefsStore.setImageGenHeight(prefs, 64)
        assertEquals(ModelPrefsStore.MIN_IMAGE_GEN_SIDE, ModelPrefsStore.getImageGenHeight(prefs))

        ModelPrefsStore.setImageGenSeed(prefs, -5L)
        assertEquals(ModelPrefsStore.RANDOM_IMAGE_SEED, ModelPrefsStore.getImageGenSeed(prefs))
        ModelPrefsStore.setImageGenSeed(prefs, 0x1_0000_0042L)
        assertEquals(0x42L, ModelPrefsStore.getImageGenSeed(prefs))

        val timing = LlamaEngine.Companion.ImageTiming(
            encodeMs = 120L,
            perStepMs = 450L,
            decodeMs = 300L,
            steps = 8,
            width = 512,
            height = 512,
            cfg = 3.0f,
            promptChars = 48,
            modelId = "moss-test"
        )
        ModelPrefsStore.setImageTiming(prefs, timing)
        assertEquals(timing, ModelPrefsStore.getImageTiming(prefs))

        ModelPrefsStore.setImageScaleFactorPref(prefs, 0.74f)
        val model = ModelInfo.AVAILABLE_MODELS.first()
        assertEquals(0.7f, ModelPrefsStore.getImageScaleFactor(prefs, model), 0.001f)

        ModelPrefsStore.setEnableThinkingPref(prefs, true)
        assertTrue(ModelPrefsStore.getEnableThinking(prefs))
    }

    @Test
    fun localApiPortValidationAndPersistence() {
        val prefs = FakeSharedPreferences()
        assertEquals(ModelPrefsStore.DEFAULT_LOCAL_API_PORT, ModelPrefsStore.getLocalApiPort(prefs))

        assertTrue(ModelPrefsStore.isValidLocalApiPort(1024))
        assertTrue(ModelPrefsStore.isValidLocalApiPort(8080))
        assertTrue(ModelPrefsStore.isValidLocalApiPort(65535))
        assertFalse(ModelPrefsStore.isValidLocalApiPort(0))
        assertFalse(ModelPrefsStore.isValidLocalApiPort(80))
        assertFalse(ModelPrefsStore.isValidLocalApiPort(1023))
        assertFalse(ModelPrefsStore.isValidLocalApiPort(65536))
        assertFalse(ModelPrefsStore.isValidLocalApiPort(-1))

        assertEquals(8080, ModelPrefsStore.parseValidLocalApiPort(""))
        assertEquals(8080, ModelPrefsStore.parseValidLocalApiPort("   "))
        assertEquals(18080, ModelPrefsStore.parseValidLocalApiPort(" 18080 "))
        assertEquals(null as Int?, ModelPrefsStore.parseValidLocalApiPort("80"))
        assertEquals(null as Int?, ModelPrefsStore.parseValidLocalApiPort("70000"))
        assertEquals(null as Int?, ModelPrefsStore.parseValidLocalApiPort("abc"))

        assertFalse(ModelPrefsStore.setLocalApiPort(prefs, 80))
        assertEquals(ModelPrefsStore.DEFAULT_LOCAL_API_PORT, ModelPrefsStore.getLocalApiPort(prefs))

        assertTrue(ModelPrefsStore.setLocalApiPort(prefs, 18080))
        assertEquals(18080, ModelPrefsStore.getLocalApiPort(prefs))

        prefs.edit().putInt(ModelPrefsStore.KEY_LOCAL_API_PORT, 443).apply()
        assertEquals(ModelPrefsStore.DEFAULT_LOCAL_API_PORT, ModelPrefsStore.getLocalApiPort(prefs))
    }

    @Test
    fun allLlamaEngineJniNativeMethodsAndCallbacksPreserveExactSignatures() {
        val expectedNativeMethods = mapOf(
            "init" to listOf(String::class.java, Boolean::class.javaPrimitiveType),
            "nativeGetActiveBackend" to emptyList(),
            "nativeGetBackendDescription" to emptyList(),
            "setDmaPaceModeNative" to listOf(Int::class.javaPrimitiveType),
            "getDmaPaceModeNative" to emptyList(),
            "load" to listOf(String::class.java, String::class.java, Int::class.javaPrimitiveType, Int::class.javaPrimitiveType),
            "setImageTokenLimitsNative" to listOf(Int::class.javaPrimitiveType, Int::class.javaPrimitiveType),
            "setElasticResizeEnabledNative" to listOf(Boolean::class.javaPrimitiveType),
            "loadMmproj" to listOf(String::class.java, Int::class.javaPrimitiveType),
            "setImageMaxSliceNumsNative" to listOf(Int::class.javaPrimitiveType),
            "setMinicpmvVersionNative" to listOf(Int::class.javaPrimitiveType),
            "setEnableThinkingNative" to listOf(Boolean::class.javaPrimitiveType),
            "getMinicpmvVersionNative" to emptyList(),
            "prepare" to emptyList(),
            "lastErrorNative" to emptyList(),
            "systemInfo" to emptyList(),
            "chatTemplateNative" to emptyList(),
            "setToolSchemasNative" to listOf(String::class.java),
            "recordImageToolTurnNative" to listOf(String::class.java, String::class.java),
            "processSystemPromptKeepStateNative" to listOf(String::class.java),
            "processSystemPrompt" to listOf(String::class.java),
            "processUserPrompt" to listOf(String::class.java, Int::class.javaPrimitiveType),
            "generateNextToken" to emptyList(),
            "prefillImage" to listOf(ByteArray::class.java, Int::class.javaPrimitiveType),
            "restoreHistory" to listOf(Array<String>::class.java, Array<String>::class.java, IntArray::class.java, Array<ByteArray>::class.java),
            "resetPerformanceStatsNative" to emptyList(),
            "startLocalApiNative" to listOf(Int::class.javaPrimitiveType, String::class.java),
            "localApiPortNative" to emptyList(),
            "stopLocalApiNative" to emptyList(),
            "readPerformanceStatsNative" to emptyList(),
            "wasContextTruncatedNative" to emptyList(),
            "fullReset" to emptyList(),
            "nativeCancelGeneration" to emptyList(),
            "unload" to emptyList(),
            "shutdown" to emptyList(),
            "nativePressureStep" to listOf(Int::class.javaPrimitiveType, Int::class.javaPrimitiveType, Int::class.javaPrimitiveType, Int::class.javaPrimitiveType, Long::class.javaPrimitiveType),
            "nativePressureNotify" to listOf(Long::class.javaPrimitiveType),
            "nativeSetElasticCoResident" to listOf(Boolean::class.javaPrimitiveType),
            "nativePressureHandledAtMs" to emptyList(),
            "nativePressureCancel" to emptyList(),
            "nativeMoeStats" to emptyList(),
            "nativeSetCacheDir" to listOf(String::class.java),
            "consumeHtpLoadRejection" to emptyList(),
        )

        for ((name, params) in expectedNativeMethods) {
            val method = LlamaEngine::class.java.getDeclaredMethod(name, *params.toTypedArray())
            assertTrue("$name must remain native", Modifier.isNative(method.modifiers))
        }

        val callback = LlamaEngine::class.java.getDeclaredMethod(
            "onPrefillProgressFromNative",
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            Long::class.javaPrimitiveType,
        )
        assertEquals(Void.TYPE, callback.returnType)
    }
}
