package com.mobiinfer.demo

import android.content.SharedPreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class HexagonArchTest {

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
                if (key != null) removals += key
            }
            override fun clear(): SharedPreferences.Editor = apply {
                clearAll = true
            }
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
    fun fromArchVersionMapsSupportedVersionsOnly() {
        assertEquals(HexagonArch.V73, HexagonArch.fromArchVersion(73))
        assertEquals(HexagonArch.V75, HexagonArch.fromArchVersion(75))
        assertEquals(HexagonArch.V79, HexagonArch.fromArchVersion(79))
        assertEquals(HexagonArch.V81, HexagonArch.fromArchVersion(81))
        assertEquals(HexagonArch.V85, HexagonArch.fromArchVersion(85))
        assertNull(HexagonArch.fromArchVersion(0))
        assertNull(HexagonArch.fromArchVersion(-1))
        assertNull(HexagonArch.fromArchVersion(70))
        assertNull(HexagonArch.fromArchVersion(99))
    }

    @Test
    fun fromSocModelResolvesAllVariantsAndRejectsFalseMatches() {
        assertEquals(HexagonArch.V85, HexagonArch.fromSocModel("SM8975"))
        assertEquals(HexagonArch.V85, HexagonArch.fromSocModel("SM8975P"))
        assertEquals(HexagonArch.V81, HexagonArch.fromSocModel("SM8850"))
        assertEquals(HexagonArch.V81, HexagonArch.fromSocModel("SM8850P"))
        assertEquals(HexagonArch.V81, HexagonArch.fromSocModel("SM8850-AB"))
        assertEquals(HexagonArch.V81, HexagonArch.fromSocModel("SM8850-AC"))
        assertEquals(HexagonArch.V81, HexagonArch.fromSocModel("sm8850p"))
        assertEquals(HexagonArch.V81, HexagonArch.fromSocModel("QTI SM8850-AC"))
        assertEquals(HexagonArch.V79, HexagonArch.fromSocModel("SM8750"))
        assertEquals(HexagonArch.V79, HexagonArch.fromSocModel("SM8750-AB"))
        assertEquals(HexagonArch.V75, HexagonArch.fromSocModel("SM8650"))
        assertEquals(HexagonArch.V75, HexagonArch.fromSocModel("SM8650-AB"))
        // Mid-range Qualcomm "s" / 7-series / 6-series SoCs use Hexagon v73 (not v75).
        assertEquals(HexagonArch.V73, HexagonArch.fromSocModel("SM8735"))
        assertEquals(HexagonArch.V73, HexagonArch.fromSocModel("SM8735P"))
        assertEquals(HexagonArch.V73, HexagonArch.fromSocModel("QTI SM8735P"))
        assertEquals(HexagonArch.V73, HexagonArch.fromSocModel("SM8635"))
        assertEquals(HexagonArch.V73, HexagonArch.fromSocModel("SM7675"))
        assertEquals(HexagonArch.V73, HexagonArch.fromSocModel("SM7550"))
        assertEquals(HexagonArch.V73, HexagonArch.fromSocModel("SM7750"))
        assertEquals(HexagonArch.V73, HexagonArch.fromSocModel("SM7635"))
        assertEquals(HexagonArch.V73, HexagonArch.fromSocModel("SM6650"))
        assertEquals(HexagonArch.V73, HexagonArch.fromSocModel("SM8550"))
        assertEquals(HexagonArch.V73, HexagonArch.fromSocModel("SM8550-AC"))
        assertNull(HexagonArch.fromSocModel("SM8475"))
        assertNull(HexagonArch.fromSocModel("SM8450"))
        assertNull(HexagonArch.fromSocModel("SM8350"))
        assertEquals(HexagonArch.V81, HexagonArch.fromSocModel("SM8845"))
        assertEquals(68, HexagonArch.knownUnsupportedSocArch("SM8350P"))
        assertEquals(69, HexagonArch.knownUnsupportedSocArch("SM8450-AC"))
        assertEquals("SM8475", HexagonArch.matchBaseSocToken("SM8475P"))
        assertEquals("Snapdragon 8+ Gen 1", HexagonArch.displayName("SM8475"))
        assertEquals("Snapdragon 8 Gen 1", HexagonArch.displayName("SM8450"))

        for (nonMatch in listOf("", "   ", "SM85500", "SM88500", "XSM8650", "MT6991", "Exynos 2400", "Tensor G4")) {
            assertNull("Unexpected arch match for '$nonMatch'", HexagonArch.fromSocModel(nonMatch))
        }
    }

    @Test
    fun fromBackendDescriptionParsesHardwareProbedArchAndTakesPriority() {
        assertEquals(HexagonArch.V81, HexagonArch.fromBackendDescription("HTP0 (v81)"))
        assertEquals(HexagonArch.V81, HexagonArch.fromBackendDescription("Hexagon NPU (v81)"))
        assertEquals(HexagonArch.V85, HexagonArch.fromBackendDescription("Hexagon NPU (v85)"))
        assertEquals(HexagonArch.V79, HexagonArch.fromBackendDescription("v79"))
        assertEquals(HexagonArch.V75, HexagonArch.fromBackendDescription("Hexagon NPU (HTP0 V75)"))
        assertEquals(HexagonArch.V73, HexagonArch.fromBackendDescription("HTP0 (v73)"))

        for (nonHtp in listOf("", "Vulkan GPU (Adreno 830)", "CPU (ARM KleidiAI)", "v810", "rev81")) {
            assertNull("Unexpected backend match for '$nonHtp'", HexagonArch.fromBackendDescription(nonHtp))
        }

        // Hardware-probed backend description overrides unknown or conflicting SoC string.
        assertEquals(HexagonArch.V81, HexagonArch.resolve("HTP0 (v81)", "UNKNOWN_SOC"))
        assertEquals(HexagonArch.V79, HexagonArch.resolve("Hexagon NPU (v79)", "SM8850"))
        // Falls back cleanly to SoC string before native backend probing completes.
        assertEquals(HexagonArch.V81, HexagonArch.resolve("", "SM8850P"))
        assertEquals(HexagonArch.V79, HexagonArch.resolve("Vulkan GPU (Adreno)", "SM8750-AB"))
    }

    @Test
    fun backendVersionMustComeFromHexagonAndCannotPromoteAnUnsupportedProbe() {
        for (desc in listOf("Vulkan GPU (driver v69)", "CPU (v81)", "driver v73")) {
            assertNull(desc, HexagonArch.fromBackendDescription(desc))
            assertEquals(desc, HexagonArch.V79, HexagonArch.resolve(desc, "SM8750"))
        }
        for (version in listOf(66, 68, 69, 72, 87)) {
            val desc = "Hexagon NPU (v$version)"
            assertNull(desc, HexagonArch.resolve(desc, "SM8550"))
            assertNull(desc, ImageEngine.resolveHexagonArch("SM8550", backendDescription = desc).first)
        }
        assertEquals(HexagonArch.V81, HexagonArch.resolve("HTP0 (v0)", "SM8845"))
        assertEquals(HexagonArch.V75, HexagonArch.fromBackendDescription("  HTP0 (V75)  "))
    }

    @Test
    fun missingSocFallsBackToPropertyAndKeepsLegacyCompatibilityNotices() {
        for (buildValue in listOf(null, "", "  ", "unknown", " UNKNOWN ")) {
            val soc = ModelPrefsStore.resolveSocModel(buildValue) { "  qti sm8475-AB " }
            assertEquals("qti sm8475-AB", soc)
            assertEquals(ModelPrefsStore.LegacySnapdragonChip.SD_8_PLUS_GEN_1, ModelPrefsStore.detectLegacySnapdragonChip(soc))
            assertNull(HexagonArch.fromSocModel(soc))
            assertEquals(69, HexagonArch.knownUnsupportedSocArch(soc))
        }
        val soc = ModelPrefsStore.resolveSocModel("  sm8845P ") { error("unexpected fallback") }
        assertEquals(HexagonArch.V81, HexagonArch.fromSocModel(soc))
        assertEquals("", ModelPrefsStore.resolveSocModel(null) { null })
    }

    @Test
    fun displayNameFormatsBaseCodesCleanlyAndPreservesVariantSuffixInParentheses() {
        // Exact base SoC codes -> clean marketing name
        assertEquals("Snapdragon 8 Elite Gen 5", HexagonArch.displayName("SM8850"))
        assertEquals("Snapdragon 8 Elite Gen 5", HexagonArch.displayName("sm8850"))
        assertEquals("Snapdragon 8 Elite Gen 5", HexagonArch.displayName("QTI SM8850"))
        assertEquals("Snapdragon 8 Elite", HexagonArch.displayName("SM8750"))
        assertEquals("Snapdragon 8 Gen 3", HexagonArch.displayName("SM8650"))
        assertEquals("Snapdragon 8s Gen 3", HexagonArch.displayName("SM8635"))
        assertEquals("Snapdragon 8 Gen 2", HexagonArch.displayName("SM8550"))
        assertEquals("Snapdragon 8+ Gen 1", HexagonArch.displayName("SM8475"))
        assertEquals("Snapdragon 8 Gen 1", HexagonArch.displayName("SM8450"))

        // Suffixed variants -> preserve suffixed SoC code in parentheses
        assertEquals("Snapdragon 8 Elite Gen 5 (SM8850-AC)", HexagonArch.displayName("SM8850-AC"))
        assertEquals("Snapdragon 8 Elite Gen 5 (SM8850P)", HexagonArch.displayName("SM8850P"))
        assertEquals("Snapdragon 8 Elite (SM8750-AB)", HexagonArch.displayName("SM8750-AB"))
        assertEquals("Snapdragon 8 Gen 3 (SM8650-AC)", HexagonArch.displayName("SM8650-AC"))
        assertEquals("Snapdragon 8 Gen 2 (SM8550-AC)", HexagonArch.displayName("SM8550-AC"))
        assertEquals("Snapdragon 8 Elite Gen 5 (SM8850-AC)", HexagonArch.displayName("QTI SM8850-AC"))

        // Raw-display / unknown SoCs preserve trimmed raw input
        assertEquals("SM8975", HexagonArch.displayName("SM8975"))
        assertEquals("SM8975P", HexagonArch.displayName("SM8975P"))
        assertEquals("Exynos 2400", HexagonArch.displayName("Exynos 2400"))
        assertEquals("", HexagonArch.displayName("   "))
    }

    @Test
    fun modelPrefsStoreSeedsV81DefaultsForSm8850VariantsAndProbedV81() {
        val ram16g = 16L * 1024 * 1024 * 1024
        for (soc in listOf("SM8850", "SM8850P", "SM8850-AC")) {
            val prefs = FakeSharedPreferences()
            ModelPrefsStore.seedDeviceDefaults(prefs, soc, ram16g, manufacturer = "OnePlus", brand = "OnePlus")
            assertEquals("Expected 11200 budget for $soc", 11200, ModelPrefsStore.getMemoryBudgetMb(prefs, 12800))
            assertTrue("Expected elastic resize default on $soc", ModelPrefsStore.isElasticResizeEnabled(prefs, "OnePlus", "OnePlus"))
        }

        // Probed v81 backend description seeds defaults even for an unrecognized SoC string.
        val probedPrefs = FakeSharedPreferences()
        ModelPrefsStore.seedDeviceDefaults(
            prefs = probedPrefs,
            soc = "UNKNOWN_V81",
            totalBytes = ram16g,
            manufacturer = "OnePlus",
            brand = "OnePlus",
            backendDescription = "Hexagon NPU (v81)",
        )
        assertEquals(11200, ModelPrefsStore.getMemoryBudgetMb(probedPrefs, 12800))

        // Non-v81 architectures do not get seeded.
        for (soc in listOf("SM8750-AB", "SM8975P", "SM8650")) {
            val prefs = FakeSharedPreferences()
            ModelPrefsStore.seedDeviceDefaults(prefs, soc, ram16g, manufacturer = "OnePlus", brand = "OnePlus")
            assertTrue("Expected empty prefs for $soc", prefs.data.isEmpty())
        }
    }

    @Test
    fun imageEngineResolvesSkelForSuffixedSocsAndProbedBackend() {
        assertEquals("v81", ImageEngine.resolveHexagonArch("SM8850P").first)
        assertEquals("v81", ImageEngine.resolveHexagonArch("SM8850-AC").first)
        assertEquals("v79", ImageEngine.resolveHexagonArch("SM8750-AB").first)
        assertEquals("v85", ImageEngine.resolveHexagonArch("SM8975P").first)
        assertEquals("v81", ImageEngine.resolveHexagonArch("UNKNOWN_SOC", backendDescription = "HTP0 (v81)").first)
    }

    @Test
    fun chatAdapterChipsetLabelFormatsVariantsAndHandlesNonQualcommDevices() {
        assertEquals("Snapdragon 8 Elite Gen 5", resolveChipsetLabel("SM8850"))
        assertEquals("Snapdragon 8 Elite Gen 5 (SM8850P)", resolveChipsetLabel("SM8850P"))
        assertEquals("Snapdragon 8 Elite Gen 5 (SM8850-AC)", resolveChipsetLabel("SM8850-AC"))
        assertEquals("Snapdragon 8 Elite (SM8750-AB)", resolveChipsetLabel("SM8750-AB"))
        assertEquals("SM8975P", resolveChipsetLabel("SM8975P"))
        assertEquals("UNKNOWN_QCOM", resolveChipsetLabel("UNKNOWN_QCOM", backendDescription = "Hexagon NPU (v81)"))
        assertEquals("Hexagon v81", resolveChipsetLabel("", backendDescription = "Hexagon NPU (v81)"))
        assertEquals("MT6991", resolveChipsetLabel("MT6991", isMediaTek = true))
        assertEquals("MediaTek", resolveChipsetLabel("", isMediaTek = true))
        assertNull(resolveChipsetLabel("Exynos 2400"))
        assertNull(resolveChipsetLabel(""))
    }

    @Test
    fun kotlinAndCppSocTablesMatchSiliconGroundTruthAndVerifiedAllowlist() {
        val candidates = listOf(
            File("src/main/cpp/hexagon_arch.h"),
            File("app/src/main/cpp/hexagon_arch.h"),
        )
        val headerFile = candidates.firstOrNull { it.isFile }
            ?: error("Unable to locate app/src/main/cpp/hexagon_arch.h")
        val headerText = headerFile.readText()

        // Explicit Qualcomm silicon ground truth (guards against both Kotlin and C++
        // agreeing on a wrong generation, e.g. both previously mislabeling SM8635 as V75).
        val expectedSiliconArch = linkedMapOf(
            "SM8975" to HexagonArch.V85,
            "SM8850" to HexagonArch.V81,
            "SM8845" to HexagonArch.V81,
            "SM8750" to HexagonArch.V79,
            "SM8650" to HexagonArch.V75,
            "SM8550" to HexagonArch.V73,
            "SM8735" to HexagonArch.V73,
            "SM8635" to HexagonArch.V73,
            "SM7675" to HexagonArch.V73,
            "SM7550" to HexagonArch.V73,
            "SM7750" to HexagonArch.V73,
            "SM7635" to HexagonArch.V73,
            "SM6650" to HexagonArch.V73,
        )
        val expectedVerified = setOf("SM8975", "SM8850", "SM8845", "SM8750", "SM8650", "SM8550")

        // Parse C++ hexagon_htp_arch_from_soc(...) block into token -> HexagonArch.
        val archFnStart = headerText.indexOf("hexagon_htp_arch_from_soc(")
        val verifiedFnStart = headerText.indexOf("hexagon_is_verified_npu_soc(")
        assertTrue("Missing hexagon_htp_arch_from_soc in hexagon_arch.h", archFnStart >= 0)
        assertTrue("Missing hexagon_is_verified_npu_soc in hexagon_arch.h", verifiedFnStart > archFnStart)

        val archFnBody = headerText.substring(archFnStart, verifiedFnStart)
        val branchRegex = Regex(
            """if\s*\(([^)]*(?:\([^)]*\)[^)]*)*)\)\s*\{\s*return\s+HexagonHtpArch::(V[0-9]+);""",
            setOf(RegexOption.DOT_MATCHES_ALL),
        )
        val tokenRegex = Regex("""contains_soc_token\(soc_model,\s*"([A-Z0-9]+)"\)""")
        val cppArchMap = LinkedHashMap<String, HexagonArch>()
        for (branch in branchRegex.findAll(archFnBody)) {
            val arch = HexagonArch.valueOf(branch.groupValues[2])
            for (tok in tokenRegex.findAll(branch.groupValues[1])) {
                cppArchMap[tok.groupValues[1]] = arch
            }
        }
        assertEquals("C++ hexagon_htp_arch_from_soc must match silicon ground truth", expectedSiliconArch, cppArchMap)

        // Parse C++ hexagon_is_verified_npu_soc(...) allowlist tokens.
        val verifiedFnEnd = headerText.indexOf("\n}", verifiedFnStart)
        assertTrue(verifiedFnEnd > verifiedFnStart)
        val verifiedFnBody = headerText.substring(verifiedFnStart, verifiedFnEnd)
        val cppVerified = tokenRegex.findAll(verifiedFnBody).mapTo(LinkedHashSet()) { it.groupValues[1] }
        assertEquals("C++ hexagon_is_verified_npu_soc must match verified flagship allowlist", expectedVerified, cppVerified)

        // Verify Kotlin HexagonArch agrees with BOTH C++ and silicon ground truth,
        // and keeps Layer 1 (arch recognition) decoupled from Layer 3 (verified allowlist).
        for ((soc, arch) in expectedSiliconArch) {
            assertEquals("Kotlin fromSocModel mismatch for $soc", arch, HexagonArch.fromSocModel(soc))
            assertEquals("Kotlin fromSocModel variant mismatch for ${soc}P", arch, HexagonArch.fromSocModel("${soc}P"))
            assertEquals(
                "Kotlin isVerifiedNpuSoc mismatch for $soc",
                soc in expectedVerified,
                HexagonArch.isVerifiedNpuSoc(soc),
            )
        }
        // Negative boundary tokens must stay unverified and unmapped in Kotlin.
        for (negative in listOf("", "   ", "SM9999", "SM8450", "SM8475", "SM8350")) {
            assertNull("Expected null arch for '$negative'", HexagonArch.fromSocModel(negative))
            assertFalse("Expected unverified for '$negative'", HexagonArch.isVerifiedNpuSoc(negative))
        }
    }
}
