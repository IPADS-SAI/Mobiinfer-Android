package com.mobiinfer.demo

import android.content.SharedPreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.lang.reflect.Modifier
import java.math.BigDecimal
import java.math.MathContext
import kotlin.math.abs
import kotlin.math.roundToLong

class ModelPrefsStoreTest {

    @Test
    fun storageConfirmationPersistsAndResetKeepsDeduplicatedHistory() {
        val prefs = FakeSharedPreferences()
        val legacy = File("/legacy/models")
        val custom = File("/storage/custom")
        val external = File("/storage/external")
        assertFalse(ModelPrefsStore.isModelStorageConfirmed(prefs))
        assertEquals(listOf(legacy), ModelPrefsStore.modelStorageRoots(prefs, legacy))

        assertTrue(ModelPrefsStore.confirmModelStorage(prefs, custom, legacy))
        assertTrue(ModelPrefsStore.isModelStorageConfirmed(prefs))
        assertEquals(listOf(custom, legacy), ModelPrefsStore.modelStorageRoots(prefs, legacy))
        assertTrue(ModelPrefsStore.confirmModelStorage(prefs, external, legacy))
        assertEquals(listOf(external, legacy, custom), ModelPrefsStore.modelStorageRoots(prefs, legacy))
        assertTrue(ModelPrefsStore.confirmModelStorage(prefs, custom, legacy))
        assertTrue(ModelPrefsStore.confirmModelStorage(prefs, legacy, legacy))
        assertEquals(listOf(legacy, custom, external), ModelPrefsStore.modelStorageRoots(prefs, legacy))
        assertTrue(ModelPrefsStore.isModelStorageConfirmed(prefs))
    }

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
    fun readAloudPreferencesDefaultPersistAndClamp() {
        val prefs = FakeSharedPreferences()
        assertEquals(ChatReadAloudEngine.SYSTEM, ModelPrefsStore.getReadAloudEngine(prefs))
        assertFalse(ModelPrefsStore.getReadAloudAutoSpeak(prefs))
        assertEquals(1f, ModelPrefsStore.getReadAloudSpeechRate(prefs))
        ModelPrefsStore.setReadAloudEngine(prefs, ChatReadAloudEngine.VOXCPM)
        ModelPrefsStore.setReadAloudAutoSpeak(prefs, true)
        ModelPrefsStore.setReadAloudSpeechRate(prefs, 1.25f)
        assertEquals("voxcpm", prefs.data[ModelPrefsStore.KEY_READ_ALOUD_ENGINE])
        assertEquals(ChatReadAloudEngine.VOXCPM, ModelPrefsStore.getReadAloudEngine(prefs))
        assertTrue(ModelPrefsStore.getReadAloudAutoSpeak(prefs))
        assertEquals(1.25f, ModelPrefsStore.getReadAloudSpeechRate(prefs))
        ModelPrefsStore.setReadAloudSpeechRate(prefs, -1f)
        assertEquals(0.6f, prefs.data[ModelPrefsStore.KEY_READ_ALOUD_SPEECH_RATE])
        prefs.data[ModelPrefsStore.KEY_READ_ALOUD_SPEECH_RATE] = 3f
        assertEquals(2f, ModelPrefsStore.getReadAloudSpeechRate(prefs))
        prefs.data[ModelPrefsStore.KEY_READ_ALOUD_SPEECH_RATE] = Float.NaN
        assertEquals(1f, ModelPrefsStore.getReadAloudSpeechRate(prefs))
        prefs.data[ModelPrefsStore.KEY_READ_ALOUD_ENGINE] = "unknown"
        assertEquals(ChatReadAloudEngine.SYSTEM, ModelPrefsStore.getReadAloudEngine(prefs))
    }

    @Test
    fun nonPositiveLegacyValuesMigrateToDefaultsAndPositiveChoicesSurvive() {
        for (legacy in listOf(0, -1)) {
            val prefs = FakeSharedPreferences()
            prefs.data[ModelPrefsStore.KEY_MEMORY_BUDGET_MB] = legacy
            prefs.data[ModelPrefsStore.KEY_CONTEXT_SIZE] = legacy
            assertEquals(10200, ModelPrefsStore.getMemoryBudgetMb(prefs, 12800))
            assertEquals(16384, ModelPrefsStore.getContextSize(prefs, 32768))
            assertEquals(10200, prefs.getInt(ModelPrefsStore.KEY_MEMORY_BUDGET_MB, -1))
            assertEquals(16384, prefs.getInt(ModelPrefsStore.KEY_CONTEXT_SIZE, -1))
            assertTrue(ModelPrefsStore.consumeRuntimeReloadPending(prefs))
            assertEquals(10200, ModelPrefsStore.getMemoryBudgetMb(prefs, 12800))
            assertEquals(16384, ModelPrefsStore.getContextSize(prefs, 32768))
            assertFalse(ModelPrefsStore.consumeRuntimeReloadPending(prefs))

            prefs.data[ModelPrefsStore.KEY_MEMORY_BUDGET_MB] = 8600
            prefs.data[ModelPrefsStore.KEY_CONTEXT_SIZE] = 8192
            assertEquals(8600, ModelPrefsStore.getMemoryBudgetMb(prefs, 12800))
            assertEquals(8192, ModelPrefsStore.getContextSize(prefs, 32768))
            assertFalse(ModelPrefsStore.consumeRuntimeReloadPending(prefs))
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
        assertEquals("xiaomi_elastic_default_v1_migrated", ModelPrefsStore.KEY_XIAOMI_ELASTIC_DEFAULT_MIGRATED)
        assertEquals("xiaomi_npu_mmap_notice_v2_shown", ModelPrefsStore.KEY_XIAOMI_NPU_MMAP_NOTICE_SHOWN)
        assertEquals("non_npu_compat_notice_shown", ModelPrefsStore.KEY_NON_NPU_NOTICE_SHOWN)
        assertEquals("legacy_snapdragon_compat_notice_shown", ModelPrefsStore.KEY_LEGACY_SNAPDRAGON_NOTICE_SHOWN)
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
            assertEquals(16384, ModelPrefsStore.getContextSize(prefs, 16384))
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
        assertTrue(ModelPrefsStore.isElasticResizeEnabled(prefs))
        ModelPrefsStore.setElasticResizeEnabled(prefs, false)
        ModelPrefsStore.seedDeviceDefaults(prefs, "SM8850", 16L shl 30)
        assertFalse(ModelPrefsStore.isElasticResizeEnabled(prefs))
    }

    @Test
    fun unsetElasticResizeUsesFixedWindowOnSm8750() {
        for (soc in listOf("SM8750", "SM8750-AB", "SM8750-AC", "SM8750P", "qti sm8750-ab")) {
            val prefs = FakeSharedPreferences()
            assertFalse(soc, ModelPrefsStore.isElasticResizeEnabled(prefs, "OnePlus", "OnePlus", socModel = soc))
            assertFalse(prefs.contains(ModelPrefsStore.KEY_ELASTIC_RESIZE))
        }
    }

    @Test
    fun elasticResizeUsesExplicitPreferenceOnSm8750() {
        val prefs = FakeSharedPreferences()
        ModelPrefsStore.setElasticResizeEnabled(prefs, true, "OnePlus", "OnePlus", "SM8750")
        assertTrue(ModelPrefsStore.isElasticResizeEnabled(prefs, "OnePlus", "OnePlus", socModel = "SM8750"))
        assertTrue(ModelPrefsStore.consumeRuntimeReloadPending(prefs))

        ModelPrefsStore.setElasticResizeEnabled(prefs, false, "OnePlus", "OnePlus", "SM8750")
        assertFalse(ModelPrefsStore.isElasticResizeEnabled(prefs, "OnePlus", "OnePlus", socModel = "SM8750"))
        assertFalse(ModelPrefsStore.isElasticResizeEnabled(prefs, "OnePlus", "OnePlus", socModel = "SM8850"))
        assertTrue(ModelPrefsStore.consumeRuntimeReloadPending(prefs))
    }

    @Test
    fun unsetElasticResizeKeepsOtherSocAndXiaomiDefaults() {
        for (soc in listOf("SM8850", "SM8975", "SM87500")) {
            val prefs = FakeSharedPreferences()
            assertTrue(soc, ModelPrefsStore.isElasticResizeEnabled(prefs, "OnePlus", "OnePlus", socModel = soc))
            assertFalse(soc, ModelPrefsStore.isElasticResizeEnabled(prefs, "Xiaomi", "Redmi", socModel = soc))
        }
    }

    @Test
    fun xiaomiFamilyDevicesDefaultElasticResizeOffAndMigrateOnce() {
        for ((mfr, brand) in listOf(
            "Xiaomi" to "Xiaomi",
            "Xiaomi" to "Redmi",
            "Xiaomi" to "POCO",
            "blackshark" to "BlackShark",
            "  XIAOMI " to "redmi",
        )) {
            assertTrue("Expected Xiaomi match for $mfr/$brand", ModelPrefsStore.isXiaomiDevice(mfr, brand))
            assertFalse(ModelPrefsStore.defaultElasticResizeEnabled(mfr, brand))
            val fresh = FakeSharedPreferences()
            assertFalse(ModelPrefsStore.isElasticResizeEnabled(fresh, mfr, brand))
        }

        for ((mfr, brand) in listOf(
            "OnePlus" to "OnePlus",
            "vivo" to "vivo",
            "nubia" to "nubia",
            "samsung" to "samsung",
            "OPPO" to "OPPO",
            "Google" to "google",
            "" to "",
        )) {
            assertFalse("Unexpected Xiaomi match for $mfr/$brand", ModelPrefsStore.isXiaomiDevice(mfr, brand))
            assertTrue(ModelPrefsStore.defaultElasticResizeEnabled(mfr, brand))
        }

        // Fresh Xiaomi SM8850 16GB still gets the 11200 MB budget, with elastic disabled.
        val xiaomiFresh = FakeSharedPreferences()
        ModelPrefsStore.seedDeviceDefaults(xiaomiFresh, "SM8850", 16L shl 30, "Xiaomi", "Xiaomi")
        assertEquals(11200, ModelPrefsStore.getMemoryBudgetMb(xiaomiFresh, 12800))
        assertFalse(ModelPrefsStore.isElasticResizeEnabled(xiaomiFresh, "Xiaomi", "Xiaomi"))
        assertEquals(11200, ModelPrefsStore.getEffectiveMemoryBudgetMb(xiaomiFresh, 12800, "Xiaomi", "Xiaomi"))

        // Fresh Xiaomi non-SM8850 without stored key uses manual budget and does not mark reload on false.
        val xiaomiNoKey = FakeSharedPreferences()
        assertFalse(ModelPrefsStore.isElasticResizeEnabled(xiaomiNoKey, "Xiaomi", "POCO"))
        assertEquals(10200, ModelPrefsStore.getEffectiveMemoryBudgetMb(xiaomiNoKey, 12800, "Xiaomi", "POCO"))
        ModelPrefsStore.consumeRuntimeReloadPending(xiaomiNoKey)
        ModelPrefsStore.setElasticResizeEnabled(xiaomiNoKey, false, "Xiaomi", "POCO")
        assertFalse(ModelPrefsStore.consumeRuntimeReloadPending(xiaomiNoKey))

        // Existing Xiaomi user upgrading from a release with elastic=true is migrated off once.
        val xiaomiUpgrade = FakeSharedPreferences()
        xiaomiUpgrade.data[ModelPrefsStore.KEY_ELASTIC_RESIZE] = true
        ModelPrefsStore.migrateXiaomiElasticDefaultIfNeeded(xiaomiUpgrade, "Xiaomi", "Redmi")
        assertFalse(ModelPrefsStore.isElasticResizeEnabled(xiaomiUpgrade, "Xiaomi", "Redmi"))
        assertEquals(true, xiaomiUpgrade.data[ModelPrefsStore.KEY_XIAOMI_ELASTIC_DEFAULT_MIGRATED])

        // Manual opt-in after migration is preserved across subsequent launches and switches to elastic ceiling.
        ModelPrefsStore.setElasticResizeEnabled(xiaomiUpgrade, true, "Xiaomi", "Redmi")
        assertTrue(ModelPrefsStore.consumeRuntimeReloadPending(xiaomiUpgrade))
        ModelPrefsStore.migrateXiaomiElasticDefaultIfNeeded(xiaomiUpgrade, "Xiaomi", "Redmi")
        assertTrue(ModelPrefsStore.isElasticResizeEnabled(xiaomiUpgrade, "Xiaomi", "Redmi"))
        assertEquals(12800, ModelPrefsStore.getEffectiveMemoryBudgetMb(xiaomiUpgrade, 12800, "Xiaomi", "Redmi"))

        // Non-Xiaomi devices are untouched by the migration helper.
        val nonXiaomi = FakeSharedPreferences()
        nonXiaomi.data[ModelPrefsStore.KEY_ELASTIC_RESIZE] = true
        ModelPrefsStore.migrateXiaomiElasticDefaultIfNeeded(nonXiaomi, "OnePlus", "OnePlus")
        assertTrue(ModelPrefsStore.isElasticResizeEnabled(nonXiaomi, "OnePlus", "OnePlus"))
        assertFalse(nonXiaomi.data.containsKey(ModelPrefsStore.KEY_XIAOMI_ELASTIC_DEFAULT_MIGRATED))
    }

    @Test
    fun sm8750DisablesPersistedElasticResizeOnceAndPreservesLaterOptIn() {
        val prefs = FakeSharedPreferences()
        prefs.data[ModelPrefsStore.KEY_ELASTIC_RESIZE] = true

        ModelPrefsStore.migrateSm8750ElasticDefaultIfNeeded(prefs, HexagonArch.V79)
        assertEquals(false, prefs.data[ModelPrefsStore.KEY_ELASTIC_RESIZE])
        assertEquals(true, prefs.data[ModelPrefsStore.KEY_SM8750_ELASTIC_DEFAULT_MIGRATED])

        ModelPrefsStore.setElasticResizeEnabled(prefs, true, "OnePlus", "OnePlus", socModel = "SM8750")
        ModelPrefsStore.migrateSm8750ElasticDefaultIfNeeded(prefs, HexagonArch.V79)
        assertEquals(true, prefs.data[ModelPrefsStore.KEY_ELASTIC_RESIZE])
    }

    @Test
    fun sm8750MigrationLeavesOtherAndUnknownArchitecturesUntouched() {
        val prefs = FakeSharedPreferences()
        prefs.data[ModelPrefsStore.KEY_ELASTIC_RESIZE] = true
        for (arch in listOf(HexagonArch.V75, HexagonArch.V81, null)) {
            ModelPrefsStore.migrateSm8750ElasticDefaultIfNeeded(prefs, arch)
            assertEquals(true, prefs.data[ModelPrefsStore.KEY_ELASTIC_RESIZE])
            assertFalse(prefs.contains(ModelPrefsStore.KEY_SM8750_ELASTIC_DEFAULT_MIGRATED))
        }
        ModelPrefsStore.migrateSm8750ElasticDefaultIfNeeded(prefs, HexagonArch.V79)
        assertEquals(false, prefs.data[ModelPrefsStore.KEY_ELASTIC_RESIZE])
    }

    @Test
    fun xiaomiFirstLaunchNpuMmapNoticeShowsOnceOnlyOnXiaomiFamily() {
        val xiaomi = FakeSharedPreferences()
        assertTrue(ModelPrefsStore.shouldShowXiaomiNpuMmapNotice(xiaomi, "Xiaomi", "Xiaomi"))
        assertTrue(ModelPrefsStore.shouldShowXiaomiNpuMmapNotice(xiaomi, "Xiaomi", "Redmi"))
        assertTrue(ModelPrefsStore.shouldShowXiaomiNpuMmapNotice(xiaomi, "Xiaomi", "POCO"))
        assertTrue(ModelPrefsStore.shouldShowXiaomiNpuMmapNotice(xiaomi, "blackshark", "BlackShark"))

        ModelPrefsStore.markXiaomiNpuMmapNoticeShown(xiaomi)
        assertFalse(ModelPrefsStore.shouldShowXiaomiNpuMmapNotice(xiaomi, "Xiaomi", "Xiaomi"))
        assertFalse(ModelPrefsStore.shouldShowXiaomiNpuMmapNotice(xiaomi, "Xiaomi", "Redmi"))

        val nonXiaomi = FakeSharedPreferences()
        assertFalse(ModelPrefsStore.shouldShowXiaomiNpuMmapNotice(nonXiaomi, "OnePlus", "OnePlus"))
        assertFalse(ModelPrefsStore.shouldShowXiaomiNpuMmapNotice(nonXiaomi, "vivo", "vivo"))
        assertFalse(ModelPrefsStore.shouldShowXiaomiNpuMmapNotice(nonXiaomi, "nubia", "nubia"))
        assertFalse(ModelPrefsStore.shouldShowXiaomiNpuMmapNotice(nonXiaomi, "", ""))
    }

    @Test
    fun nonNpuDeviceNoticeShowsOnceAfterProbeOnlyOnNonLegacyNonNpuDevices() {
        val fresh = FakeSharedPreferences()
        // Never prompt before backend probe finishes or when Hexagon NPU is active.
        assertFalse(
            ModelPrefsStore.shouldShowNonNpuDeviceNotice(
                fresh,
                backendProbed = false,
                activeBackend = RuntimeBackend.GPU_VULKAN,
                socModel = "MT6991",
            )
        )
        assertFalse(
            ModelPrefsStore.shouldShowNonNpuDeviceNotice(
                fresh,
                backendProbed = true,
                activeBackend = RuntimeBackend.NPU_HEXAGON,
                socModel = "SM8850",
            )
        )
        // Legacy Snapdragon 8 Gen 1-3 already gets its own dedicated notice.
        assertFalse(
            ModelPrefsStore.shouldShowNonNpuDeviceNotice(
                fresh,
                backendProbed = true,
                activeBackend = RuntimeBackend.GPU_VULKAN,
                socModel = "SM8650",
            )
        )
        // A failed NPU measurement neither presents nor consumes the device notice.
        assertFalse(
            ModelPrefsStore.shouldShowNonNpuDeviceNotice(
                fresh, backendProbed = true, activeBackend = RuntimeBackend.GPU_VULKAN,
                socModel = "SM8750", temporaryFallback = true,
            )
        )
        // Non-Snapdragon (Dimensity/Exynos/Tensor/etc.) on GPU or CPU shows once.
        assertTrue(
            ModelPrefsStore.shouldShowNonNpuDeviceNotice(
                fresh,
                backendProbed = true,
                activeBackend = RuntimeBackend.GPU_VULKAN,
                socModel = "MT6991",
            )
        )
        assertTrue(
            ModelPrefsStore.shouldShowNonNpuDeviceNotice(
                fresh,
                backendProbed = true,
                activeBackend = RuntimeBackend.CPU,
                socModel = "Exynos 2400",
            )
        )
        ModelPrefsStore.markNonNpuDeviceNoticeShown(fresh)
        assertFalse(
            ModelPrefsStore.shouldShowNonNpuDeviceNotice(
                fresh,
                backendProbed = true,
                activeBackend = RuntimeBackend.GPU_VULKAN,
                socModel = "MT6991",
            )
        )
    }

    @Test
    fun legacySnapdragonNoticeDetectsGen1ToGen3OnlyAndShowsOnce() {
        val expected = listOf(
            "SM8450" to ModelPrefsStore.LegacySnapdragonChip.SD_8_GEN_1,
            "sm8450-ab" to ModelPrefsStore.LegacySnapdragonChip.SD_8_GEN_1,
            "SM8475" to ModelPrefsStore.LegacySnapdragonChip.SD_8_PLUS_GEN_1,
            "SM8475P" to ModelPrefsStore.LegacySnapdragonChip.SD_8_PLUS_GEN_1,
            "SM8550" to ModelPrefsStore.LegacySnapdragonChip.SD_8_GEN_2,
            "QTI SM8550-AC" to ModelPrefsStore.LegacySnapdragonChip.SD_8_GEN_2,
            "SM8635" to ModelPrefsStore.LegacySnapdragonChip.SD_8S_GEN_3,
            "SM8650" to ModelPrefsStore.LegacySnapdragonChip.SD_8_GEN_3,
            "SM8650-QRD" to ModelPrefsStore.LegacySnapdragonChip.SD_8_GEN_3,
        )
        for ((soc, chip) in expected) {
            assertEquals("Expected $chip for $soc", chip, ModelPrefsStore.detectLegacySnapdragonChip(soc))
            val fresh = FakeSharedPreferences()
            assertTrue("Should show notice on $soc", ModelPrefsStore.shouldShowLegacySnapdragonNotice(fresh, soc))
            ModelPrefsStore.markLegacySnapdragonNoticeShown(fresh)
            assertFalse("Should not reshow after ack on $soc", ModelPrefsStore.shouldShowLegacySnapdragonNotice(fresh, soc))
        }

        for (soc in listOf(
            "SM8750",
            "SM8750-AB",
            "SM8850",
            "SM8975",
            "SM85500",
            "XSM8650",
            "MT6991",
            "Exynos 2400",
            "Tensor G4",
            "",
            "   ",
        )) {
            assertEquals("Unexpected legacy match for $soc", null, ModelPrefsStore.detectLegacySnapdragonChip(soc))
            val fresh = FakeSharedPreferences()
            assertFalse("Should not show notice on $soc", ModelPrefsStore.shouldShowLegacySnapdragonNotice(fresh, soc))
        }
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

    private fun assertMaterialSliderInvariants(spec: ModelPrefsStore.MemoryBudgetSliderSpec) {
        assertTrue(
            "valueFrom(${spec.valueFromGb}) must be strictly smaller than valueTo(${spec.valueToGb})",
            spec.valueFromGb < spec.valueToGb
        )
        assertTrue("stepSize(${spec.stepSizeGb}) must be positive", spec.stepSizeGb > 0f)
        assertTrue(
            "value(${spec.valueGb}) must be in [${spec.valueFromGb}, ${spec.valueToGb}]",
            spec.valueGb >= spec.valueFromGb && spec.valueGb <= spec.valueToGb
        )
        // Mirror Material BaseSlider.valueLandsOnTick() BigDecimal arithmetic verbatim.
        val fromBd = BigDecimal(java.lang.Float.toString(spec.valueFromGb))
        val toBd = BigDecimal(java.lang.Float.toString(spec.valueToGb))
        val stepBd = BigDecimal(java.lang.Float.toString(spec.stepSizeGb))
        val valBd = BigDecimal(java.lang.Float.toString(spec.valueGb))

        val rangeSteps = toBd.subtract(fromBd, MathContext.DECIMAL64)
            .divide(stepBd, MathContext.DECIMAL64)
            .toDouble()
        assertTrue(
            "range (${spec.valueToGb} - ${spec.valueFromGb}) must be a multiple of stepSize(${spec.stepSizeGb}), got $rangeSteps",
            abs(rangeSteps.roundToLong() - rangeSteps) < 0.0001
        )

        val valueSteps = valBd.subtract(fromBd, MathContext.DECIMAL64)
            .divide(stepBd, MathContext.DECIMAL64)
            .toDouble()
        assertTrue(
            "value(${spec.valueGb}) must land on stepSize(${spec.stepSizeGb}) tick from ${spec.valueFromGb}, got $valueSteps",
            abs(valueSteps.roundToLong() - valueSteps) < 0.0001
        )
    }

    @Test
    fun memoryBudgetFloorMatchesLowRamSlimmingAndCovers4To16GbDevices() {
        assertEquals(3800, ModelPrefsStore.MIN_MEMORY_BUDGET_MB)
        assertEquals(3800, LlamaEngine.MIN_MEMORY_BUDGET_MB)
        assertEquals(10200, ModelPrefsStore.DEFAULT_MEMORY_BUDGET_MB)

        val gib = 1024L * 1024L * 1024L
        // 0 / 4 GB / 6 GB devices clamp to the 3800 MB floor.
        assertEquals(3800, ModelPrefsStore.computeMaxMemoryBudgetMb(0L))
        assertEquals(3800, ModelPrefsStore.computeMaxMemoryBudgetMb(-1L))
        assertEquals(3800, ModelPrefsStore.computeMaxMemoryBudgetMb(4_000_000_000L))
        assertEquals(3800, ModelPrefsStore.computeMaxMemoryBudgetMb(4L * gib))
        assertEquals(3800, ModelPrefsStore.computeMaxMemoryBudgetMb(6_000_000_000L))
        assertEquals(3800, ModelPrefsStore.computeMaxMemoryBudgetMb(6L * gib))

        // 8 GB phones (real-world ~7.5 GiB kernel totalMem and full 8 GiB) unlock 3.8..4.9/5.5 GB.
        assertEquals(4900, ModelPrefsStore.computeMaxMemoryBudgetMb(8_000_000_000L))
        assertEquals(4900, ModelPrefsStore.computeMaxMemoryBudgetMb(8_053_063_680L))
        assertEquals(5500, ModelPrefsStore.computeMaxMemoryBudgetMb(8L * gib))

        // 12 GB & 16 GB phones keep high ceilings and preserve the 10.2 GB default on 16 GB.
        assertEquals(8900, ModelPrefsStore.computeMaxMemoryBudgetMb(12_000_000_000L))
        assertEquals(9800, ModelPrefsStore.computeMaxMemoryBudgetMb(12L * gib))
        assertEquals(12800, ModelPrefsStore.computeMaxMemoryBudgetMb(16_000_000_000L))
        assertEquals(13700, ModelPrefsStore.computeMaxMemoryBudgetMb(16L * gib))

        // Fresh-install defaults across RAM tiers.
        val prefs6g = FakeSharedPreferences()
        assertEquals(3800, ModelPrefsStore.getMemoryBudgetMb(prefs6g, maxMb = 3800))

        val prefs8g = FakeSharedPreferences()
        assertEquals(4900, ModelPrefsStore.getMemoryBudgetMb(prefs8g, maxMb = 4900))
        ModelPrefsStore.setMemoryBudgetMb(prefs8g, maxMb = 4900, value = 4000)
        assertEquals(4000, ModelPrefsStore.getMemoryBudgetMb(prefs8g, maxMb = 4900))
        ModelPrefsStore.setMemoryBudgetMb(prefs8g, maxMb = 4900, value = 3800)
        assertEquals(3800, ModelPrefsStore.getMemoryBudgetMb(prefs8g, maxMb = 4900))

        val prefs12g = FakeSharedPreferences()
        assertEquals(8900, ModelPrefsStore.getMemoryBudgetMb(prefs12g, maxMb = 8900))

        val prefs16g = FakeSharedPreferences()
        assertEquals(10200, ModelPrefsStore.getMemoryBudgetMb(prefs16g, maxMb = 12800))
        ModelPrefsStore.setMemoryBudgetMb(prefs16g, maxMb = 12800, value = 4000)
        assertEquals(4000, ModelPrefsStore.getMemoryBudgetMb(prefs16g, maxMb = 12800))
    }

    @Test
    fun memoryBudgetRejectsInvalidValuesAndSelfHealsLegacyOrUnalignedPrefs() {
        val prefs = FakeSharedPreferences()
        for (bad in listOf(3700, 3850, 5000)) {
            try {
                ModelPrefsStore.setMemoryBudgetMb(prefs, maxMb = 4900, value = bad)
                fail("Expected IllegalArgumentException for budget=$bad")
            } catch (_: IllegalArgumentException) {
                // expected
            }
        }

        // Legacy 5200 MB value stored on a 6 GB or 8 GB phone clamps down cleanly.
        val legacy8g = FakeSharedPreferences()
        legacy8g.data[ModelPrefsStore.KEY_MEMORY_BUDGET_MB] = 5200
        assertEquals(4900, ModelPrefsStore.getMemoryBudgetMb(legacy8g, maxMb = 4900))
        assertTrue(ModelPrefsStore.consumeRuntimeReloadPending(legacy8g))

        val legacy6g = FakeSharedPreferences()
        legacy6g.data[ModelPrefsStore.KEY_MEMORY_BUDGET_MB] = 5200
        assertEquals(3800, ModelPrefsStore.getMemoryBudgetMb(legacy6g, maxMb = 3800))
        assertTrue(ModelPrefsStore.consumeRuntimeReloadPending(legacy6g))

        // Unaligned stored value or sub-floor maxMb never throws and aligns to step.
        val unaligned = FakeSharedPreferences()
        unaligned.data[ModelPrefsStore.KEY_MEMORY_BUDGET_MB] = 4050
        assertEquals(4100, ModelPrefsStore.getMemoryBudgetMb(unaligned, maxMb = 12800))
        assertEquals(3800, ModelPrefsStore.getMemoryBudgetMb(FakeSharedPreferences(), maxMb = 3000))
    }

    @Test
    fun memoryBudgetSliderSpecSatisfiesMaterialSliderInvariantsAcrossAllRamTiers() {
        // 4 GB / 6 GB phones (maxMb <= MIN): slider is disabled with safe valueFrom < valueTo.
        for (lowMax in listOf(0, 3000, 3800, 3850)) {
            val spec = ModelPrefsStore.computeMemoryBudgetSliderSpec(lowMax, currentBudgetMb = 5200)
            assertMaterialSliderInvariants(spec)
            assertFalse("Expected disabled slider for maxMb=$lowMax", spec.enabled)
            assertEquals(3.8f, spec.valueFromGb, 0.0001f)
            assertEquals(3.9f, spec.valueToGb, 0.0001f)
            assertEquals(3.8f, spec.valueGb, 0.0001f)
            assertEquals(3800, spec.displayBudgetMb)
            assertEquals(3800, spec.maxBudgetMb)
        }

        // 8 GB / 12 GB / 16 GB / 24 GB phones: slider is enabled and passes all tick checks.
        val gib = 1024L * 1024L * 1024L
        val ramSamples = listOf(
            4L * gib,
            6L * gib,
            8_000_000_000L,
            8_053_063_680L,
            8L * gib,
            12_000_000_000L,
            12L * gib,
            16_000_000_000L,
            16L * gib,
            24L * gib,
        )
        for (ram in ramSamples) {
            val maxMb = ModelPrefsStore.computeMaxMemoryBudgetMb(ram)
            for (budget in listOf(3500, 3800, 4000, 4050, 4900, 5200, 6000, 10200, maxMb, maxMb + 500)) {
                val spec = ModelPrefsStore.computeMemoryBudgetSliderSpec(maxMb, budget)
                assertMaterialSliderInvariants(spec)
                assertEquals(maxMb > ModelPrefsStore.MIN_MEMORY_BUDGET_MB, spec.enabled)
                assertEquals(maxMb, spec.maxBudgetMb)
            }
        }

        // Exhaustive sweep of 100 MB ceilings from 3.8 GB to 24.0 GB.
        for (ceiling in 3800..24000 step 100) {
            val specMin = ModelPrefsStore.computeMemoryBudgetSliderSpec(ceiling, 3800)
            val specMax = ModelPrefsStore.computeMemoryBudgetSliderSpec(ceiling, ceiling)
            assertMaterialSliderInvariants(specMin)
            assertMaterialSliderInvariants(specMax)
        }
    }

    @Test
    fun contextSizeElasticResizeAndDmaPacingRoundTrip() {
        val prefs = FakeSharedPreferences()
        assertEquals(16384, ModelPrefsStore.getContextSize(prefs, 32768))
        assertEquals(4096, ModelPrefsStore.getContextSize(prefs, 4096))
        assertTrue(ModelPrefsStore.isElasticResizeEnabled(prefs))
        assertFalse(ModelPrefsStore.isForegroundDmaPacingEnabled(prefs))

        ModelPrefsStore.setContextSize(prefs, 32768, 4096)
        assertEquals(4096, ModelPrefsStore.getContextSize(prefs, 32768))
        assertTrue(ModelPrefsStore.consumeRuntimeReloadPending(prefs))

        // 1M streaming context round-trip and clean downsizing clamp when switching to 128K model
        ModelPrefsStore.setContextSize(prefs, ModelPrefsStore.MAX_STREAMING_CONTEXT_SIZE, 1_048_576)
        assertEquals(1_048_576, ModelPrefsStore.getContextSize(prefs, ModelPrefsStore.MAX_STREAMING_CONTEXT_SIZE))
        assertTrue(ModelPrefsStore.consumeRuntimeReloadPending(prefs))
        assertEquals(131_072, ModelPrefsStore.getContextSize(prefs, ModelPrefsStore.MAX_ULTRA_LONG_CONTEXT_SIZE))

        ModelPrefsStore.setElasticResizeEnabled(prefs, false)
        assertFalse(ModelPrefsStore.isElasticResizeEnabled(prefs))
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
    fun qwen3UsesTheManualBudgetWithoutChangingElasticPreferenceForOtherModels() {
        val prefs = FakeSharedPreferences()
        val fixed = ModelInfo.AVAILABLE_MODELS.single { it.id == "qwen3-30b-a3b" }
        val elastic = ModelInfo.AVAILABLE_MODELS.single { it.id == "qwen4-35b-a3b-iq2-nl-g16" }
        ModelPrefsStore.setElasticResizeEnabled(prefs, true)
        ModelPrefsStore.setMemoryBudgetMb(prefs, maxMb = 12600, value = 7800)

        assertFalse(ModelPrefsStore.isElasticResizeEnabled(prefs, model = fixed))
        assertEquals(7800, ModelPrefsStore.getEffectiveMemoryBudgetMb(prefs, 12600, model = fixed))
        assertTrue(ModelPrefsStore.isElasticResizeEnabled(prefs))
        assertTrue(ModelPrefsStore.isElasticResizeEnabled(prefs, model = elastic))
        assertEquals(12600, ModelPrefsStore.getEffectiveMemoryBudgetMb(prefs, 12600, model = elastic))

        ModelPrefsStore.setElasticResizeEnabled(prefs, false)
        assertEquals(7800, ModelPrefsStore.getEffectiveMemoryBudgetMb(prefs, 12600, model = elastic))
        assertEquals(7800, ModelPrefsStore.getEffectiveMemoryBudgetMb(prefs, 12600, model = fixed))
    }

    @Test
    fun effectiveMemoryBudgetUsesAutoElasticCeilingWhenEnabledAndPreservesManualCap() {
        // Auto-elastic ceiling matches computeMaxMemoryBudgetMb across RAM tiers.
        val gib = 1024L * 1024L * 1024L
        assertEquals(3800, ModelPrefsStore.computeAutoElasticBudgetMb(6L * gib))
        assertEquals(4900, ModelPrefsStore.computeAutoElasticBudgetMb(8_000_000_000L))
        assertEquals(8900, ModelPrefsStore.computeAutoElasticBudgetMb(12_000_000_000L))
        assertEquals(12400, ModelPrefsStore.computeAutoElasticBudgetMb(15_600_000_000L))
        assertEquals(18800, ModelPrefsStore.computeAutoElasticBudgetMb(23_600_000_000L))

        val prefs = FakeSharedPreferences()
        // Default elastic=true: ignores DEFAULT_MEMORY_BUDGET_MB (10200) and uses full device ceiling (12400).
        assertTrue(ModelPrefsStore.isElasticResizeEnabled(prefs))
        assertEquals(12400, ModelPrefsStore.getEffectiveMemoryBudgetMb(prefs, maxMb = 12400))
        // Does not silently persist or mutate KEY_MEMORY_BUDGET_MB while elastic is enabled.
        assertFalse(prefs.contains(ModelPrefsStore.KEY_MEMORY_BUDGET_MB))

        // Even with a lower stored manual cap (e.g. 6000 MB), elastic=true still unlocks the full ceiling.
        ModelPrefsStore.setMemoryBudgetMb(prefs, maxMb = 12400, value = 6000)
        assertTrue(ModelPrefsStore.consumeRuntimeReloadPending(prefs))
        assertEquals(12400, ModelPrefsStore.getEffectiveMemoryBudgetMb(prefs, maxMb = 12400))
        assertEquals(12400, ModelPrefsStore.getEffectiveMemoryBudgetMb(prefs, maxMb = 12450))

        // Toggling elastic OFF marks reload pending and immediately falls back to the preserved manual cap.
        ModelPrefsStore.setElasticResizeEnabled(prefs, false)
        assertTrue(ModelPrefsStore.consumeRuntimeReloadPending(prefs))
        assertEquals(6000, ModelPrefsStore.getEffectiveMemoryBudgetMb(prefs, maxMb = 12400))
        assertEquals(6000, ModelPrefsStore.getMemoryBudgetMb(prefs, maxMb = 12400))

        // Toggling elastic back ON marks reload pending again without clobbering the saved manual cap.
        ModelPrefsStore.setElasticResizeEnabled(prefs, true)
        assertTrue(ModelPrefsStore.consumeRuntimeReloadPending(prefs))
        assertEquals(12400, ModelPrefsStore.getEffectiveMemoryBudgetMb(prefs, maxMb = 12400))
        assertEquals(6000, ModelPrefsStore.getMemoryBudgetMb(prefs, maxMb = 12400))
    }

    @Test
    fun imageDimensionsAlignToTheSliderOnReadAndWrite() {
        val prefs = FakeSharedPreferences()
        for ((raw, expected) in listOf(
            Int.MIN_VALUE to 256, 256 to 256, 287 to 256, 288 to 320, 513 to 512,
            767 to 768, 1024 to 1024, Int.MAX_VALUE to 1024,
        )) {
            prefs.edit().putInt(ModelPrefsStore.KEY_IMAGE_WIDTH, raw)
                .putInt(ModelPrefsStore.KEY_IMAGE_HEIGHT, raw).apply()
            assertEquals(expected, ModelPrefsStore.getImageGenWidth(prefs))
            assertEquals(expected, ModelPrefsStore.getImageGenHeight(prefs))
            ModelPrefsStore.setImageGenWidth(prefs, raw)
            ModelPrefsStore.setImageGenHeight(prefs, raw)
            assertEquals(expected, prefs.getInt(ModelPrefsStore.KEY_IMAGE_WIDTH, -1))
            assertEquals(expected, prefs.getInt(ModelPrefsStore.KEY_IMAGE_HEIGHT, -1))
        }
    }

    @Test
    fun imageCfgUsesTheSliderGridAndKeepsModelOverridesSeparate() {
        val prefs = FakeSharedPreferences()
        val global = ModelInfo.AVAILABLE_MODELS.first { it.defaultCfg == null }
        val model = ModelInfo.AVAILABLE_MODELS.first { it.isImage && it.defaultCfg == 4f }
        prefs.edit().putFloat(ModelPrefsStore.KEY_IMAGE_CFG, 12f).apply()
        assertEquals(10f, ModelPrefsStore.getImageGenCfg(prefs, global), 0f)
        assertEquals(4f, ModelPrefsStore.getImageGenCfg(prefs, model), 0f)
        ModelPrefsStore.setImageGenCfg(prefs, model, 4.26f)
        assertEquals(4.3f, ModelPrefsStore.getImageGenCfg(prefs, model), 0f)
        prefs.edit().putFloat("${ModelPrefsStore.KEY_IMAGE_CFG}.${model.id}", 8.34f).apply()
        assertEquals(8.3f, ModelPrefsStore.getImageGenCfg(prefs, model), 0f)
        ModelPrefsStore.setImageGenCfg(prefs, model, 15f)
        assertEquals(10f, prefs.getFloat("${ModelPrefsStore.KEY_IMAGE_CFG}.${model.id}", -1f), 0f)
        ModelPrefsStore.setImageGenCfg(prefs, global, -1f)
        assertEquals(1f, ModelPrefsStore.getImageGenCfg(prefs, global), 0f)
        ModelPrefsStore.resetImageGenSteps(prefs, model)
        assertEquals(4f, ModelPrefsStore.getImageGenCfg(prefs, model), 0f)
    }

    @Test
    fun nonFiniteImageCfgFallsBackOnReadAndCannotOverwriteAValidSetting() {
        val prefs = FakeSharedPreferences()
        val global = ModelInfo.AVAILABLE_MODELS.first { it.defaultCfg == null }
        val model = ModelInfo.AVAILABLE_MODELS.first { it.isImage && it.defaultCfg == 4f }
        ModelPrefsStore.setImageGenCfg(prefs, model, 2.5f)
        for (bad in listOf(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY)) {
            ModelPrefsStore.setImageGenCfg(prefs, model, bad)
            assertEquals(2.5f, ModelPrefsStore.getImageGenCfg(prefs, model), 0f)
            prefs.edit().putFloat(ModelPrefsStore.KEY_IMAGE_CFG, bad)
                .putFloat("${ModelPrefsStore.KEY_IMAGE_CFG}.${model.id}", bad).apply()
            assertEquals(1f, ModelPrefsStore.getImageGenCfg(prefs, global), 0f)
            assertEquals(4f, ModelPrefsStore.getImageGenCfg(prefs, model), 0f)
            ModelPrefsStore.setImageGenCfg(prefs, model, 2.5f)
        }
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
    fun imageTimingIsIsolatedByModelAndPreservesTheLegacyMeasurement() {
        val prefs = FakeSharedPreferences()
        val q4 = LlamaEngine.Companion.ImageTiming(3_500, 480, 350, 8, 256, 256, 1f, 13, "sd-moss-image-q4")
        val fp16 = q4.copy(perStepMs = 1_800, steps = 4, modelId = "sd-moss-image-fp16")
        val turbo = q4.copy(encodeMs = 2_500, perStepMs = 900, decodeMs = 400, modelId = "sd-krea2-turbo-q4")
        prefs.edit()
            .putLong(ModelPrefsStore.KEY_IMAGE_ENCODE_MS, q4.encodeMs)
            .putLong(ModelPrefsStore.KEY_IMAGE_PER_STEP_MS, q4.perStepMs)
            .putLong(ModelPrefsStore.KEY_IMAGE_DECODE_MS, q4.decodeMs)
            .putInt(ModelPrefsStore.KEY_IMAGE_TIMING_STEPS, q4.steps)
            .putInt(ModelPrefsStore.KEY_IMAGE_TIMING_WIDTH, q4.width)
            .putInt(ModelPrefsStore.KEY_IMAGE_TIMING_HEIGHT, q4.height)
            .putFloat(ModelPrefsStore.KEY_IMAGE_TIMING_CFG, q4.cfg)
            .putInt(ModelPrefsStore.KEY_IMAGE_TIMING_PROMPT_CHARS, q4.promptChars)
            .putString(ModelPrefsStore.KEY_IMAGE_TIMING_MODEL, q4.modelId)
            .apply()

        assertEquals(q4, ModelPrefsStore.getImageTiming(prefs, q4.modelId))
        assertEquals(0L, ModelPrefsStore.getImageTiming(prefs, fp16.modelId).perStepMs)
        ModelPrefsStore.setImageTiming(prefs, fp16)
        ModelPrefsStore.setImageTiming(prefs, turbo)
        assertEquals(q4, ModelPrefsStore.getImageTiming(prefs, q4.modelId))
        assertEquals(fp16, ModelPrefsStore.getImageTiming(prefs, fp16.modelId))
        assertEquals(turbo, ModelPrefsStore.getImageTiming(prefs, turbo.modelId))
        assertEquals(turbo, ModelPrefsStore.getImageTiming(prefs))

        val updated = q4.copy(width = 1024, height = 1024, perStepMs = 5_600)
        ModelPrefsStore.setImageTiming(prefs, updated)
        ModelPrefsStore.setImageTiming(prefs, updated.copy(decodeMs = 0))
        assertEquals(updated, ModelPrefsStore.getImageTiming(prefs))
        assertEquals(updated, ModelPrefsStore.getImageTiming(prefs, q4.modelId))
        assertEquals(fp16, ModelPrefsStore.getImageTiming(prefs, fp16.modelId))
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
    fun localApiLanAccessDefaultsFalsePersistsAndMapsBindHost() {
        val prefs = FakeSharedPreferences()
        assertEquals("local_api_lan_enabled", ModelPrefsStore.KEY_LOCAL_API_LAN_ENABLED)
        assertEquals("127.0.0.1", ModelPrefsStore.LOCAL_API_BIND_LOOPBACK)
        assertEquals("0.0.0.0", ModelPrefsStore.LOCAL_API_BIND_LAN)

        assertFalse(ModelPrefsStore.isLocalApiLanEnabled(prefs))
        assertEquals("127.0.0.1", ModelPrefsStore.localApiBindHost(false))
        assertEquals("0.0.0.0", ModelPrefsStore.localApiBindHost(true))

        ModelPrefsStore.setLocalApiLanEnabled(prefs, true)
        assertTrue(ModelPrefsStore.isLocalApiLanEnabled(prefs))
        assertFalse(
            "Toggling Local API LAN access must not force a model reload",
            ModelPrefsStore.consumeRuntimeReloadPending(prefs)
        )

        ModelPrefsStore.setLocalApiLanEnabled(prefs, false)
        assertFalse(ModelPrefsStore.isLocalApiLanEnabled(prefs))
    }

    @Test
    fun allLlamaEngineJniNativeMethodsAndCallbacksPreserveExactSignatures() {
        val expectedNativeMethods = mapOf(
            "init" to listOf(String::class.java, Boolean::class.javaPrimitiveType, String::class.java),
            "nativeGetActiveBackend" to emptyList(),
            "nativeGetBackendDescription" to emptyList(),
            "nativeIsLowVmem" to emptyList(),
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
            "prefillImageRgb" to listOf(ByteArray::class.java, Int::class.javaPrimitiveType, Int::class.javaPrimitiveType),
            "restoreHistory" to listOf(Array<String>::class.java, Array<String>::class.java, IntArray::class.java, Array<ByteArray>::class.java),
            "resetPerformanceStatsNative" to emptyList(),
            "startLocalApiNative" to listOf(Int::class.javaPrimitiveType, String::class.java),
            "startLocalApiWithHostNative" to listOf(String::class.java, Int::class.javaPrimitiveType, String::class.java),
            "localApiPortNative" to emptyList(),
            "localApiBindHostNative" to emptyList(),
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
            "nativeConfigureKvSnapshots" to listOf(String::class.java, Boolean::class.javaPrimitiveType, Long::class.javaPrimitiveType),
            "nativeGetKvSnapshotStats" to emptyList(),
            "nativeClearKvSnapshots" to emptyList(),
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

    @Test
    fun kvSnapshotPreferenceDefaultsTruePersistsLiveAndFormatsBytesCleanly() {
        val prefs = FakeSharedPreferences()
        assertEquals("kv_snapshot_enabled", ModelPrefsStore.KEY_KV_SNAPSHOT_ENABLED)
        assertEquals(2560L * 1024L * 1024L, ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_BYTES)
        assertEquals(8, ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_ENTRIES)

        assertTrue(ModelPrefsStore.isKvSnapshotEnabled(prefs))
        ModelPrefsStore.setKvSnapshotEnabled(prefs, false)
        assertFalse(ModelPrefsStore.isKvSnapshotEnabled(prefs))
        assertFalse(
            "Toggling KV snapshot applies live and must not force a model reload",
            ModelPrefsStore.consumeRuntimeReloadPending(prefs)
        )
        ModelPrefsStore.setKvSnapshotEnabled(prefs, true)
        assertTrue(ModelPrefsStore.isKvSnapshotEnabled(prefs))

        assertEquals("0 MB", ModelPrefsStore.formatKvSnapshotBytes(0L))
        assertEquals("0 MB", ModelPrefsStore.formatKvSnapshotBytes(-10L))
        assertEquals("<1 MB", ModelPrefsStore.formatKvSnapshotBytes(512_000L))
        assertEquals("128 MB", ModelPrefsStore.formatKvSnapshotBytes(128L * 1024L * 1024L))
        assertEquals("2.5 GB", ModelPrefsStore.formatKvSnapshotBytes(ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_BYTES))
    }

    @Test
    fun kvSnapshotClearDecisionReadsFreshStatsInsteadOfStaleZero() {
        val empty = ModelPrefsStore.KvSnapshotStats(
            totalBytes = 0L,
            maxBytes = ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_BYTES,
            entryCount = 0,
            maxEntries = ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_ENTRIES,
        )
        assertFalse(empty.hasCachedSnapshots)
        val negative = empty.copy(totalBytes = -1L, entryCount = -2)
        assertFalse(negative.hasCachedSnapshots)

        // Simulates Local API writing a 228 MiB snapshot while Settings stays open:
        // tapping Clear must read fresh stats and prompt to clear instead of showing an empty toast.
        val populated = ModelPrefsStore.KvSnapshotStats(
            totalBytes = 238_610_800L,
            maxBytes = ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_BYTES,
            entryCount = 1,
            maxEntries = ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_ENTRIES,
        )
        assertTrue(populated.hasCachedSnapshots)
        assertTrue(empty.copy(totalBytes = 1024L).hasCachedSnapshots)
        assertTrue(empty.copy(entryCount = 1).hasCachedSnapshots)

        val (freshPopulated, shouldPromptPopulated) =
            ModelManagerActivity.resolveFreshKvSnapshotClearDecision { populated }
        assertEquals(populated, freshPopulated)
        assertTrue(shouldPromptPopulated)

        val (freshEmpty, shouldPromptEmpty) =
            ModelManagerActivity.resolveFreshKvSnapshotClearDecision { empty }
        assertEquals(empty, freshEmpty)
        assertFalse(shouldPromptEmpty)
    }

    @Test
    fun residualAdapterPrefKeysArePerFamilyWithLegacyQwen4Compatibility() {
        assertEquals(
            "qwen4_residual_adapter_enabled",
            ModelPrefsStore.residualAdapterPrefKey(ResidualAdapterManager.QWEN4)
        )
        assertEquals(
            "residual_adapter_enabled_minicpm5",
            ModelPrefsStore.residualAdapterPrefKey(ResidualAdapterManager.MINICPM5)
        )
        assertEquals(
            "residual_adapter_enabled_minicpm-v-4_7",
            ModelPrefsStore.residualAdapterPrefKey(ResidualAdapterManager.MINICPM_V47)
        )
        assertEquals(
            "residual_adapter_enabled_qwen35",
            ModelPrefsStore.residualAdapterPrefKey(ResidualAdapterManager.QWEN35)
        )
        assertEquals(
            null,
            ModelPrefsStore.residualAdapterPrefKeyForModel("sage-a1.5")
        )

        val prefs = FakeSharedPreferences()
        // Pre-existing Qwen4 upgrade state migrates seamlessly without affecting other families.
        prefs.data[ModelPrefsStore.KEY_RESIDUAL_ADAPTER_ENABLED] = true
        assertTrue(ModelPrefsStore.isResidualAdapterEnabled(prefs, "qwen4-35b-a3b-q2k"))
        assertFalse(ModelPrefsStore.isResidualAdapterEnabled(prefs, "minicpm5-15b-a2.5b-q3k-compact"))
        assertFalse(ModelPrefsStore.isResidualAdapterEnabled(prefs, "minicpm-v-4_7"))
        assertFalse(ModelPrefsStore.isResidualAdapterEnabled(prefs, "qwen35-35b-a3b-q2k"))

        ModelPrefsStore.setResidualAdapterEnabled(prefs, "minicpm-v-4_7", true)
        assertEquals(true, prefs.data["residual_adapter_enabled_minicpm-v-4_7"])
        assertTrue(ModelPrefsStore.isResidualAdapterEnabled(prefs, "q2k-full"))
        assertFalse(ModelPrefsStore.isResidualAdapterEnabled(prefs, "minicpm5-15b-a2.5b-q40"))
    }

    @Test
    fun imageApiPortDefaultsValidationAndCollisionGuard() {
        assertEquals("image_api_port", ModelPrefsStore.KEY_IMAGE_API_PORT)
        assertEquals("image_api_lan_enabled", ModelPrefsStore.KEY_IMAGE_API_LAN_ENABLED)
        assertEquals(8081, ModelPrefsStore.DEFAULT_IMAGE_API_PORT)

        val prefs = FakeSharedPreferences()
        // Defaults to 8081 (LLM defaults to 8080) and loopback-only (LAN disabled).
        assertEquals(8081, ModelPrefsStore.getImageApiPort(prefs))
        assertFalse(ModelPrefsStore.isImageApiLanEnabled(prefs))

        // Valid custom port persists cleanly.
        assertTrue(ModelPrefsStore.setImageApiPort(prefs, 9091))
        assertEquals(9091, ModelPrefsStore.getImageApiPort(prefs))

        // Out-of-range ports rejected without overwriting stored port.
        assertFalse(ModelPrefsStore.setImageApiPort(prefs, 80))
        assertFalse(ModelPrefsStore.setImageApiPort(prefs, 1023))
        assertFalse(ModelPrefsStore.setImageApiPort(prefs, 65536))
        assertEquals(9091, ModelPrefsStore.getImageApiPort(prefs))

        // Collision with configured LLM API port (8080) or active LLM port rejected.
        assertFalse(ModelPrefsStore.setImageApiPort(prefs, 8080))
        assertFalse(ModelPrefsStore.setImageApiPort(prefs, 9092, activeLlmPort = 9092))
        assertEquals(9091, ModelPrefsStore.getImageApiPort(prefs))

        // If LLM port is moved to 8081, unset Image API port avoids colliding automatically.
        val collidingPrefs = FakeSharedPreferences()
        assertTrue(ModelPrefsStore.setLocalApiPort(collidingPrefs, 8081))
        assertEquals(8082, ModelPrefsStore.getImageApiPort(collidingPrefs))

        // validateImageApiPort reports exact validation outcomes.
        val blankOk = ModelPrefsStore.validateImageApiPort("", llmApiPort = 8080)
        assertEquals(8081, blankOk.port)
        assertEquals(ModelPrefsStore.ImageApiPortValidation.VALID, blankOk.status)

        val blankCollision = ModelPrefsStore.validateImageApiPort("   ", llmApiPort = 8081)
        assertEquals(null, blankCollision.port)
        assertEquals(ModelPrefsStore.ImageApiPortValidation.COLLIDES_WITH_LLM, blankCollision.status)

        val explicitCollision = ModelPrefsStore.validateImageApiPort("8080", llmApiPort = 8080)
        assertEquals(null, explicitCollision.port)
        assertEquals(ModelPrefsStore.ImageApiPortValidation.COLLIDES_WITH_LLM, explicitCollision.status)

        val badRange = ModelPrefsStore.validateImageApiPort("70000", llmApiPort = 8080)
        assertEquals(null, badRange.port)
        assertEquals(ModelPrefsStore.ImageApiPortValidation.INVALID_RANGE, badRange.status)

        val nonNumeric = ModelPrefsStore.validateImageApiPort("abc", llmApiPort = 8080)
        assertEquals(null, nonNumeric.port)
        assertEquals(ModelPrefsStore.ImageApiPortValidation.INVALID_RANGE, nonNumeric.status)

        // LAN toggle persists independently from LLM LAN toggle.
        ModelPrefsStore.setImageApiLanEnabled(prefs, true)
        assertTrue(ModelPrefsStore.isImageApiLanEnabled(prefs))
        assertFalse(ModelPrefsStore.isLocalApiLanEnabled(prefs))

        // Bidirectional LLM -> Image port collision guard.
        assertEquals(8081, ModelPrefsStore.llmPortConflictsWithImageApi(8081, configuredImagePort = 8081, runningImagePort = 0))
        assertEquals(9095, ModelPrefsStore.llmPortConflictsWithImageApi(9095, configuredImagePort = 8081, runningImagePort = 9095))
        assertEquals(null, ModelPrefsStore.llmPortConflictsWithImageApi(8080, configuredImagePort = 8081, runningImagePort = 9095))
    }

    @Test
    fun visionResolutionPresetDefaultsHighResPersistsLiveAndFallsBackSafely() {
        val prefs = FakeSharedPreferences()
        assertEquals("vision_resolution_max_tokens", ModelPrefsStore.KEY_VISION_RESOLUTION_MAX_TOKENS)
        assertEquals(1024, ModelPrefsStore.DEFAULT_VISION_RESOLUTION_MAX_TOKENS)

        // Fresh install defaults to High-Res (1024) so existing accuracy/grounding never regresses.
        assertEquals(VisionResolutionPreset.HIGH_RES, ModelPrefsStore.getVisionResolutionPreset(prefs))

        // Switching across presets persists exact maxTokens and never flags runtime model reload.
        assertEquals(
            VisionResolutionPreset.BALANCED,
            ModelPrefsStore.setVisionResolutionPreset(prefs, VisionResolutionPreset.BALANCED)
        )
        assertEquals(512, prefs.getInt(ModelPrefsStore.KEY_VISION_RESOLUTION_MAX_TOKENS, -1))
        assertEquals(VisionResolutionPreset.BALANCED, ModelPrefsStore.getVisionResolutionPreset(prefs))
        assertFalse(
            "Vision resolution updates live and must not mark runtime reload",
            ModelPrefsStore.consumeRuntimeReloadPending(prefs)
        )

        assertEquals(
            VisionResolutionPreset.FAST,
            ModelPrefsStore.setVisionResolutionPreset(prefs, VisionResolutionPreset.FAST)
        )
        assertEquals(256, prefs.getInt(ModelPrefsStore.KEY_VISION_RESOLUTION_MAX_TOKENS, -1))
        assertEquals(VisionResolutionPreset.FAST, ModelPrefsStore.getVisionResolutionPreset(prefs))

        // Unknown / corrupted stored values fall back cleanly to default HIGH_RES (1024).
        prefs.edit().putInt(ModelPrefsStore.KEY_VISION_RESOLUTION_MAX_TOKENS, 999).apply()
        assertEquals(VisionResolutionPreset.HIGH_RES, ModelPrefsStore.getVisionResolutionPreset(prefs))

        prefs.edit().putString(ModelPrefsStore.KEY_VISION_RESOLUTION_MAX_TOKENS, "corrupt").apply()
        assertEquals(VisionResolutionPreset.HIGH_RES, ModelPrefsStore.getVisionResolutionPreset(prefs))
    }

    @Test
    fun temporaryImageBackendLossLeavesToolPreferenceIntact() {
        val prefs = FakeSharedPreferences()
        assertFalse(ModelPrefsStore.imageToolRequested(prefs))
        ModelPrefsStore.setImageToolEnabled(prefs, true)
        assertFalse(ModelPrefsStore.isImageToolEnabled(prefs, RuntimeBackend.GPU_VULKAN))
        assertFalse(ModelPrefsStore.isImageToolEnabled(prefs, RuntimeBackend.CPU))
        assertTrue(ModelPrefsStore.imageToolRequested(prefs))
        assertTrue(ModelPrefsStore.isImageToolEnabled(prefs, RuntimeBackend.NPU_HEXAGON))
    }

    @Test
    fun duplexMediaAudioDefaultsOffAndPersistsWithoutTriggeringReload() {
        val prefs = FakeSharedPreferences()
        assertEquals("omni_duplex_media_audio", ModelPrefsStore.KEY_OMNI_DUPLEX_MEDIA_AUDIO)
        assertFalse(ModelPrefsStore.getDuplexMediaAudioEnabled(prefs))

        ModelPrefsStore.setDuplexMediaAudioEnabled(prefs, true)
        assertTrue(ModelPrefsStore.getDuplexMediaAudioEnabled(prefs))
        assertFalse(ModelPrefsStore.consumeRuntimeReloadPending(prefs))

        ModelPrefsStore.setDuplexMediaAudioEnabled(prefs, false)
        assertFalse(ModelPrefsStore.getDuplexMediaAudioEnabled(prefs))
        assertFalse(ModelPrefsStore.consumeRuntimeReloadPending(prefs))
    }

    @Test
    fun duplexBargeInSensitivityDefaultsBalancedPersistsRoundTripAndFallsBackSafely() {
        val prefs = FakeSharedPreferences()
        assertEquals("omni_duplex_barge_in_sensitivity", ModelPrefsStore.KEY_OMNI_DUPLEX_BARGE_IN_SENSITIVITY)
        assertEquals(DuplexBargeInSensitivity.BALANCED, ModelPrefsStore.getDuplexBargeInSensitivity(prefs))

        for (level in DuplexBargeInSensitivity.values()) {
            ModelPrefsStore.setDuplexBargeInSensitivity(prefs, level)
            assertEquals(level.prefValue, prefs.getString(ModelPrefsStore.KEY_OMNI_DUPLEX_BARGE_IN_SENSITIVITY, null))
            assertEquals(level, ModelPrefsStore.getDuplexBargeInSensitivity(prefs))
            assertFalse(ModelPrefsStore.consumeRuntimeReloadPending(prefs))
        }

        // Unknown / corrupted stored strings fall back cleanly to BALANCED.
        prefs.edit().putString(ModelPrefsStore.KEY_OMNI_DUPLEX_BARGE_IN_SENSITIVITY, "unknown").apply()
        assertEquals(DuplexBargeInSensitivity.BALANCED, ModelPrefsStore.getDuplexBargeInSensitivity(prefs))
        assertEquals(DuplexBargeInSensitivity.HIGH, DuplexBargeInSensitivity.fromPrefValue("  HIGH "))
        assertEquals(DuplexBargeInSensitivity.LOW, DuplexBargeInSensitivity.fromPrefValue("Low"))
        assertEquals(DuplexBargeInSensitivity.BALANCED, DuplexBargeInSensitivity.fromPrefValue(null))
    }

    @Test
    fun contextSliderIsDisabledWithValidBoundsWhenOnlyMinimumFits() {
        for (maxContext in listOf(512, 1024, 2047)) {
            val spec = ModelPrefsStore.computeContextSliderSpec(maxContext, desiredContext = 4096)
            assertFalse(spec.enabled)
            assertTrue(spec.valueFrom < spec.valueTo)
            assertEquals(1024f, spec.valueFrom, 0f)
            assertEquals(2048f, spec.valueTo, 0f)
            assertEquals(1024f, spec.stepSize, 0f)
            assertEquals(1024f, spec.value, 0f)
        }
    }

    @Test
    fun contextSliderClampsAndSnapsToSupportedSteps() {
        for (maxContext in listOf(2048, 4096, 8192, 8703)) {
            val alignedMax = (maxContext / 1024 * 1024).toFloat()
            val high = ModelPrefsStore.computeContextSliderSpec(maxContext, desiredContext = 16384)
            assertTrue(high.enabled)
            assertEquals(alignedMax, high.valueTo, 0f)
            assertEquals(alignedMax, high.value, 0f)
            val low = ModelPrefsStore.computeContextSliderSpec(maxContext, desiredContext = 512)
            assertEquals(1024f, low.value, 0f)
            val belowMidpoint = ModelPrefsStore.computeContextSliderSpec(maxContext, desiredContext = 1535)
            val atMidpoint = ModelPrefsStore.computeContextSliderSpec(maxContext, desiredContext = 1536)
            assertEquals(1024f, belowMidpoint.value, 0f)
            assertEquals(2048f, atMidpoint.value, 0f)
        }
    }
}
