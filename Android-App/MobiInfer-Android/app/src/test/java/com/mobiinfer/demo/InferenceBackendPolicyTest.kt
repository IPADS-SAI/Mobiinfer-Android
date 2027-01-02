package com.mobiinfer.demo

import android.content.SharedPreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import javax.xml.parsers.DocumentBuilderFactory

class InferenceBackendPolicyTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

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

    private fun readyHex(arch: Int = 79): BackendCapability = BackendCapability(
        status = CapabilityStatus.READY,
        rawArch = arch,
        selectedSkel = arch,
        nHvx = 6,
        nHmx = 1,
        smokeOps = listOf("ADD_F32_64x64"),
    )

    private val readyVk = BackendCapability(
        status = CapabilityStatus.READY,
        apiVersion = 0x00403000L,
        smokeOps = listOf("RMS_NORM_F32_64", "MUL_MAT_VEC_Q4_K_256"),
    )

    private val absentVk = BackendCapability(
        status = CapabilityStatus.NOT_PRESENT,
        reasonCode = "vulkan_not_present",
    )

    private fun makeProfile(
        socModel: String,
        hex: BackendCapability = readyHex(79),
        vk: BackendCapability = readyVk,
    ): DeviceCapabilityProfile = DeviceCapabilityProfile(
        cacheFingerprint = "fp-$socModel",
        sdkInt = 35,
        abi = "arm64-v8a",
        socModel = socModel,
        ramBytes = 16_000_000_000L,
        shippedSkels = listOf(73, 75, 79, 81, 85),
    ).withBackends(
        mapOf(
            ProbeBackend.HEXAGON to hex,
            ProbeBackend.VULKAN to vk,
        )
    )

    @Test
    fun verifiedAllowlistRecognizesFlagshipsOnlyAndExcludesMidRangeV73UnlistedAndBlankSocs() {
        val verifiedSocs = listOf(
            "SM8975", "SM8975P", "SM8850", "SM8850-AC", "SM8845",
            "SM8750", "SM8750-AB", "SM8650", "SM8550",
        )
        for (soc in verifiedSocs) {
            assertTrue("Expected $soc to be verified", HexagonArch.isVerifiedNpuSoc(soc))
        }
        val midRangeV73Socs = listOf(
            "SM8735", "SM8735P", "QTI SM8735",
            "SM8635", "SM7675", "SM7550", "SM7750", "SM7635", "SM6650",
        )
        for (soc in midRangeV73Socs) {
            assertEquals("Layer 1 must recognize $soc as V73", HexagonArch.V73, HexagonArch.fromSocModel(soc))
            assertFalse("Layer 3 must keep mid-range v73 $soc unverified", HexagonArch.isVerifiedNpuSoc(soc))
        }
        val unverifiedOrUnsupported = listOf(
            "SM9999", "QTI SM7999-AB", "SM8450", "SM8475", "SM8350",
            "MT6991", "Exynos 2400", "Tensor G4", "", "   ",
        )
        for (soc in unverifiedOrUnsupported) {
            assertFalse("Expected $soc not to be verified", HexagonArch.isVerifiedNpuSoc(soc))
        }
    }

    @Test
    fun unverifiedSm8735WithHtpV75OrV79DefaultsToVulkanUnderAutoAndNeverShowsNpuSupportedBanner() {
        for (htpArch in listOf(75, 79)) {
            val sm8735 = makeProfile(socModel = "SM8735", hex = readyHex(htpArch), vk = readyVk)
            assertTrue("SM8735 v$htpArch must be flagged unverified NPU hardware",
                InferenceBackendPolicy.hasUnverifiedNpuHardware(sm8735))
            assertEquals(
                RuntimeBackend.GPU_VULKAN,
                InferenceBackendPolicy.resolveEffectiveBackend(InferenceBackendPreference.AUTO, sm8735),
            )
            assertEquals(
                "vulkan",
                InferenceBackendPolicy.resolveNativeBackendPrefToken(InferenceBackendPreference.AUTO, "SM8735"),
            )
            assertFalse(
                "Auto Vulkan on unverified SM8735 is intentional, not a temporary HTP failure",
                CapabilityProbePolicy.temporaryFallback(sm8735, RuntimeBackend.GPU_VULKAN, InferenceBackendPreference.AUTO),
            )
            assertFalse(
                "Auto on SM8735 should not force in-process HTP fallback",
                CapabilityProbePolicy.shouldAttemptInProcessHtpFallback(
                    profile = sm8735.withBackends(
                        mapOf(
                            ProbeBackend.HEXAGON to BackendCapability(status = CapabilityStatus.FAILED, reasonCode = "probe_timeout"),
                            ProbeBackend.VULKAN to readyVk,
                        )
                    ),
                    initAllowHtp = true,
                    mediaTek = false,
                    preference = InferenceBackendPreference.AUTO,
                    socModel = "SM8735",
                ),
            )

            // Banner surfaces unverified-NPU notice (never "✓ NPU supported") and retains chip label.
            val banner = InferenceBackendPolicy.resolveChipsetBanner(
                probing = false,
                htpProbeCrashed = false,
                htpRejected = false,
                activeBackend = RuntimeBackend.GPU_VULKAN,
                preference = InferenceBackendPreference.AUTO,
                unverifiedNpuHardware = true,
                willRetryHtpOnRestart = false,
            )
            assertEquals(R.string.home_chipset_unverified_npu_vulkan, banner.statusRes)
            assertNotEquals(R.string.home_chipset_htp, banner.statusRes)
            assertTrue(banner.standardTone)

            assertEquals(
                "SM8735",
                resolveChipsetLabel(
                    soc = "SM8735",
                    backendDescription = "Vulkan GPU (Adreno 825)",
                    isMediaTek = false,
                    hasProbedHtpHardware = true,
                ),
            )

            // Capability card also marks unverifiedNpuHardware = true and does not ask to restart for HTP.
            val rt = RuntimeCapabilities(
                profile = sm8735,
                enabledMask = CapabilityProbePolicy.VULKAN,
                activeBackend = RuntimeBackend.GPU_VULKAN,
                temporaryFallback = false,
                retryHtpOnRestart = false,
                imageSkels = emptySet(),
                hyperOsDmaBufCapped = false,
            )
            val card = CapabilityCardBinder.buildCardModel(
                probed = true,
                runtime = rt,
                quarantine = RuntimeBackendQuarantine(),
            )
            assertTrue(card.unverifiedNpuHardware)
            assertFalse(CapabilityCardBinder.needsRestartToApply(rt, sm8735, InferenceBackendPreference.AUTO))
        }
    }

    @Test
    fun unverifiedSm8735WithoutVulkanFallsBackToCpuNotUnverifiedNpuUnderAuto() {
        val sm8735NoVk = makeProfile(socModel = "SM8735", hex = readyHex(79), vk = absentVk)
        assertEquals(
            RuntimeBackend.CPU,
            InferenceBackendPolicy.resolveEffectiveBackend(InferenceBackendPreference.AUTO, sm8735NoVk),
        )
    }

    @Test
    fun unverifiedSm8735AllowsManualNpuOverrideInSettingsWithoutMisleadingSupportedBadge() {
        val sm8735 = makeProfile(socModel = "SM8735", hex = readyHex(79), vk = readyVk)
        assertTrue(InferenceBackendPolicy.canSelectNpu(sm8735))
        assertTrue(InferenceBackendPolicy.canSelectVulkan(sm8735))
        assertEquals(
            RuntimeBackend.NPU_HEXAGON,
            InferenceBackendPolicy.resolveEffectiveBackend(InferenceBackendPreference.NPU, sm8735),
        )
        assertEquals(
            "npu",
            InferenceBackendPolicy.resolveNativeBackendPrefToken(InferenceBackendPreference.NPU, "SM8735"),
        )

        val banner = InferenceBackendPolicy.resolveChipsetBanner(
            probing = false,
            htpProbeCrashed = false,
            htpRejected = false,
            activeBackend = RuntimeBackend.NPU_HEXAGON,
            preference = InferenceBackendPreference.NPU,
            unverifiedNpuHardware = true,
            willRetryHtpOnRestart = false,
        )
        assertEquals(R.string.home_chipset_unverified_npu_manual, banner.statusRes)
        assertNotEquals(R.string.home_chipset_htp, banner.statusRes)
        assertTrue(banner.standardTone)
    }

    @Test
    fun verifiedSm8750AndSm8850SelectNpuUnderAutoAndVulkanUnderManualVulkan() {
        for ((soc, arch) in listOf("SM8750" to 79, "SM8850" to 81)) {
            val prof = makeProfile(socModel = soc, hex = readyHex(arch), vk = readyVk)
            assertFalse(InferenceBackendPolicy.hasUnverifiedNpuHardware(prof))
            assertTrue(InferenceBackendPolicy.canSelectNpu(prof))
            assertTrue(InferenceBackendPolicy.canSelectVulkan(prof))

            // AUTO -> NPU_HEXAGON with "✓ NPU supported" banner
            assertEquals(
                RuntimeBackend.NPU_HEXAGON,
                InferenceBackendPolicy.resolveEffectiveBackend(InferenceBackendPreference.AUTO, prof),
            )
            assertEquals(
                "",
                InferenceBackendPolicy.resolveNativeBackendPrefToken(InferenceBackendPreference.AUTO, soc),
            )
            val autoBanner = InferenceBackendPolicy.resolveChipsetBanner(
                probing = false,
                htpProbeCrashed = false,
                htpRejected = false,
                activeBackend = RuntimeBackend.NPU_HEXAGON,
                preference = InferenceBackendPreference.AUTO,
                unverifiedNpuHardware = false,
                willRetryHtpOnRestart = false,
            )
            assertEquals(R.string.home_chipset_htp, autoBanner.statusRes)
            assertFalse(autoBanner.standardTone)

            // Manual VULKAN -> GPU_VULKAN cleanly with zero temporaryFallback / non-NPU notice
            assertEquals(
                RuntimeBackend.GPU_VULKAN,
                InferenceBackendPolicy.resolveEffectiveBackend(InferenceBackendPreference.VULKAN, prof),
            )
            assertEquals(
                "vulkan",
                InferenceBackendPolicy.resolveNativeBackendPrefToken(InferenceBackendPreference.VULKAN, soc),
            )
            assertFalse(
                CapabilityProbePolicy.temporaryFallback(prof, RuntimeBackend.GPU_VULKAN, InferenceBackendPreference.VULKAN),
            )
            val vkBanner = InferenceBackendPolicy.resolveChipsetBanner(
                probing = false,
                htpProbeCrashed = false,
                htpRejected = false,
                activeBackend = RuntimeBackend.GPU_VULKAN,
                preference = InferenceBackendPreference.VULKAN,
                unverifiedNpuHardware = false,
                willRetryHtpOnRestart = false,
            )
            assertEquals(R.string.home_chipset_vulkan_manual, vkBanner.statusRes)
            assertTrue(vkBanner.standardTone)

            val prefs = FakeSharedPreferences()
            ModelPrefsStore.setInferenceBackendPreference(prefs, InferenceBackendPreference.VULKAN)
            assertFalse(
                "Manual Vulkan on verified $soc must not show non-NPU device warning",
                ModelPrefsStore.shouldShowNonNpuDeviceNotice(
                    preferences = prefs,
                    backendProbed = true,
                    activeBackend = RuntimeBackend.GPU_VULKAN,
                    socModel = soc,
                ),
            )
        }
    }

    @Test
    fun developerForceBackendPropTakesPrecedenceOverUserPreference() {
        val sm8750 = makeProfile(socModel = "SM8750", hex = readyHex(79), vk = readyVk)
        val sm8735 = makeProfile(socModel = "SM8735", hex = readyHex(79), vk = readyVk)

        assertEquals(
            RuntimeBackend.CPU,
            InferenceBackendPolicy.resolveEffectiveBackend(
                InferenceBackendPreference.NPU, sm8750, forceBackendProp = "cpu",
            ),
        )
        assertEquals(
            RuntimeBackend.GPU_VULKAN,
            InferenceBackendPolicy.resolveEffectiveBackend(
                InferenceBackendPreference.NPU, sm8750, forceBackendProp = "vulkan",
            ),
        )
        assertEquals(
            RuntimeBackend.NPU_HEXAGON,
            InferenceBackendPolicy.resolveEffectiveBackend(
                InferenceBackendPreference.VULKAN, sm8735, forceBackendProp = "npu",
            ),
        )
    }

    @Test
    fun permanentlyUnsupportedHtpDevicesCannotSelectNpu() {
        val mt = makeProfile(
            socModel = "MT6991",
            hex = BackendCapability(status = CapabilityStatus.NOT_PRESENT, reasonCode = "hexagon_policy_disabled"),
            vk = readyVk,
        )
        assertFalse(InferenceBackendPolicy.canSelectNpu(mt))
        assertTrue(InferenceBackendPolicy.canSelectVulkan(mt))
        assertEquals(
            RuntimeBackend.GPU_VULKAN,
            InferenceBackendPolicy.resolveEffectiveBackend(InferenceBackendPreference.NPU, mt),
        )

        val legacy = makeProfile(
            socModel = "SM8450",
            hex = BackendCapability(
                status = CapabilityStatus.UNSUPPORTED,
                rawArch = 69,
                reasonCode = "raw_arch_below_supported_floor",
            ),
            vk = readyVk,
        )
        assertFalse(InferenceBackendPolicy.canSelectNpu(legacy))
        assertEquals(
            RuntimeBackend.GPU_VULKAN,
            InferenceBackendPolicy.resolveEffectiveBackend(InferenceBackendPreference.NPU, legacy),
        )
    }

    @Test
    fun modelPrefsStorePersistsInferenceBackendPreferenceAndSyncsPrefFile() {
        val prefs = FakeSharedPreferences()
        assertEquals(InferenceBackendPreference.AUTO, ModelPrefsStore.getInferenceBackendPreference(prefs))
        assertFalse(ModelPrefsStore.consumeRuntimeReloadPending(prefs))

        ModelPrefsStore.setInferenceBackendPreference(prefs, InferenceBackendPreference.VULKAN)
        assertEquals(InferenceBackendPreference.VULKAN, ModelPrefsStore.getInferenceBackendPreference(prefs))
        assertTrue(ModelPrefsStore.consumeRuntimeReloadPending(prefs))
        assertFalse(ModelPrefsStore.consumeRuntimeReloadPending(prefs))

        // Re-selecting the same preference does not mark runtime reload.
        ModelPrefsStore.setInferenceBackendPreference(prefs, InferenceBackendPreference.VULKAN)
        assertFalse(ModelPrefsStore.consumeRuntimeReloadPending(prefs))

        // Pref file sync: writes "vulkan" / "npu" and deletes on verified AUTO.
        val cacheDir = tempFolder.newFolder("cache")
        val prefFile = File(cacheDir, ModelPrefsStore.INFERENCE_BACKEND_PREF_FILE)

        ModelPrefsStore.syncInferenceBackendPrefFile(cacheDir, InferenceBackendPreference.VULKAN, "SM8750")
        assertTrue(prefFile.isFile)
        assertEquals("vulkan", prefFile.readText())

        ModelPrefsStore.syncInferenceBackendPrefFile(cacheDir, InferenceBackendPreference.AUTO, "SM8750")
        assertFalse("Verified SoC AUTO should delete pref file", prefFile.exists())

        ModelPrefsStore.syncInferenceBackendPrefFile(cacheDir, InferenceBackendPreference.AUTO, "SM8735")
        assertTrue("Unverified SoC AUTO should write vulkan pref file", prefFile.isFile)
        assertEquals("vulkan", prefFile.readText())

        ModelPrefsStore.syncInferenceBackendPrefFile(cacheDir, InferenceBackendPreference.NPU, "SM8735")
        assertEquals("npu", prefFile.readText())
    }

    @Test
    fun fourLocaleStringsContainExactRequiredCopyAndFullKeyParity() {
        val candidates = listOf(File("src/main/res"), File("app/src/main/res"))
        val resDir = candidates.firstOrNull { File(it, "values/strings.xml").isFile }
            ?: error("Unable to locate res/values/strings.xml")

        fun loadStrings(bucket: String): Map<String, String> {
            val doc = DocumentBuilderFactory.newInstance().newDocumentBuilder()
                .parse(File(resDir, "$bucket/strings.xml"))
            val nodes = doc.getElementsByTagName("string")
            val map = LinkedHashMap<String, String>()
            for (i in 0 until nodes.length) {
                val el = nodes.item(i) as org.w3c.dom.Element
                map[el.getAttribute("name")] = el.textContent ?: ""
            }
            return map
        }

        val requiredKeys = setOf(
            "home_chipset_unverified_npu_vulkan",
            "home_chipset_unverified_npu_manual",
            "home_chipset_vulkan_manual",
            "inference_backend_title",
            "inference_backend_description",
            "inference_backend_option_auto",
            "inference_backend_option_npu",
            "inference_backend_option_vulkan",
            "inference_backend_status_active",
            "inference_backend_status_switching",
            "inference_backend_switched_toast",
            "inference_backend_restart_required_toast",
            "inference_backend_npu_unavailable",
            "inference_backend_vulkan_unavailable",
            "inference_backend_busy_toast",
        )

        val en = loadStrings("values")
        val zh = loadStrings("values-zh")
        val zhHant = loadStrings("values-b+zh+Hant")
        val de = loadStrings("values-de")

        for ((bucket, map) in listOf("values" to en, "values-zh" to zh, "values-b+zh+Hant" to zhHant, "values-de" to de)) {
            for (key in requiredKeys) {
                assertTrue("Missing $key in $bucket", map.containsKey(key))
                assertTrue("Blank $key in $bucket", map.getValue(key).isNotBlank())
            }
        }

        // Exact required copy for unverified NPU banner and Settings label across all 4 locales.
        assertEquals(
            "NPU hardware detected (not yet verified), defaulting to Vulkan",
            en["home_chipset_unverified_npu_vulkan"],
        )
        assertEquals(
            "检测到 NPU 硬件（暂未适配），已默认使用 Vulkan",
            zh["home_chipset_unverified_npu_vulkan"],
        )
        assertEquals(
            "偵測到 NPU 硬體（暫未適配），已預設使用 Vulkan",
            zhHant["home_chipset_unverified_npu_vulkan"],
        )
        assertEquals(
            "NPU-Hardware erkannt (noch nicht verifiziert), Vulkan als Standard",
            de["home_chipset_unverified_npu_vulkan"],
        )

        assertEquals("Inference Backend", en["inference_backend_title"])
        assertEquals("推理后端", zh["inference_backend_title"])
        assertEquals("推論後端", zhHant["inference_backend_title"])
        assertEquals("Inferenz-Backend", de["inference_backend_title"])

        assertEquals("自动（推荐）", zh["inference_backend_option_auto"])
        assertEquals("自動（推薦）", zhHant["inference_backend_option_auto"])
    }

    @Test
    fun classifyReprobeResultRespectsUserBackendPreferenceForRestartPrompt() {
        // Verified SM8750 with manual VULKAN active: fresh HTP READY must NOT prompt for restart.
        val sm8750 = makeProfile(socModel = "SM8750", hex = readyHex(79), vk = readyVk)
        val sm8750VulkanRuntime = RuntimeCapabilities(
            profile = sm8750,
            enabledMask = CapabilityProbePolicy.VULKAN,
            activeBackend = RuntimeBackend.GPU_VULKAN,
            temporaryFallback = false,
            retryHtpOnRestart = false,
            imageSkels = emptySet(),
            hyperOsDmaBufCapped = false,
        )
        val sm8750Result = CapabilityCardBinder.classifyReprobeResult(
            baseRuntime = sm8750VulkanRuntime,
            freshProfile = sm8750,
            allowedMask = CapabilityProbePolicy.ALL,
            preference = InferenceBackendPreference.VULKAN,
        )
        assertTrue(sm8750Result is CapabilityCardBinder.ReprobeState.Succeeded)
        assertFalse(
            "Manual VULKAN on verified SM8750 should not require restart when HTP is READY",
            (sm8750Result as CapabilityCardBinder.ReprobeState.Succeeded).restartRequired,
        )

        // Unverified SM8735 with manual NPU preference: recovering HTP while currently on Vulkan
        // MUST require restart to register HTP in-process.
        val sm8735 = makeProfile(socModel = "SM8735", hex = readyHex(79), vk = readyVk)
        val sm8735VulkanRuntime = RuntimeCapabilities(
            profile = sm8735.withBackends(
                mapOf(
                    ProbeBackend.HEXAGON to BackendCapability(status = CapabilityStatus.FAILED, reasonCode = "probe_timeout"),
                    ProbeBackend.VULKAN to readyVk,
                )
            ),
            enabledMask = CapabilityProbePolicy.VULKAN,
            activeBackend = RuntimeBackend.GPU_VULKAN,
            temporaryFallback = true,
            retryHtpOnRestart = true,
            imageSkels = emptySet(),
            hyperOsDmaBufCapped = false,
        )
        val sm8735ManualNpuResult = CapabilityCardBinder.classifyReprobeResult(
            baseRuntime = sm8735VulkanRuntime,
            freshProfile = sm8735,
            allowedMask = CapabilityProbePolicy.ALL,
            preference = InferenceBackendPreference.NPU,
        )
        assertTrue(sm8735ManualNpuResult is CapabilityCardBinder.ReprobeState.Succeeded)
        assertTrue(
            "Manual NPU on unverified SM8735 must prompt restart when HTP recovers from non-NPU runtime",
            (sm8735ManualNpuResult as CapabilityCardBinder.ReprobeState.Succeeded).restartRequired,
        )

        // Same SM8735 under AUTO should NOT require restart (AUTO defaults to Vulkan).
        val sm8735AutoResult = CapabilityCardBinder.classifyReprobeResult(
            baseRuntime = sm8735VulkanRuntime,
            freshProfile = sm8735,
            allowedMask = CapabilityProbePolicy.ALL,
            preference = InferenceBackendPreference.AUTO,
        )
        assertTrue(sm8735AutoResult is CapabilityCardBinder.ReprobeState.Succeeded)
        assertFalse(
            "AUTO on unverified SM8735 defaults to Vulkan and must not require restart for HTP",
            (sm8735AutoResult as CapabilityCardBinder.ReprobeState.Succeeded).restartRequired,
        )
    }

    @Test
    fun threeLayerGatingFailsClosedForBlankUnlistedMidRangeV73AndFailedVerifiedSocs() {
        // Negative group 1: Empty / blank SoC identifiers MUST fail closed under AUTO
        // (never auto-select NPU, never write empty native pref, never show "✓ NPU supported").
        for (blankSoc in listOf("", "   ")) {
            val blankWithVk = makeProfile(socModel = blankSoc, hex = readyHex(73), vk = readyVk)
            assertFalse("Blank SoC must not be verified", HexagonArch.isVerifiedNpuSoc(blankSoc))
            assertTrue(
                "Blank SoC with READY HTP must be flagged unverified NPU hardware",
                InferenceBackendPolicy.hasUnverifiedNpuHardware(blankWithVk, blankSoc),
            )
            assertEquals(
                RuntimeBackend.GPU_VULKAN,
                InferenceBackendPolicy.resolveEffectiveBackend(InferenceBackendPreference.AUTO, blankWithVk, blankSoc),
            )
            assertEquals(
                "vulkan",
                InferenceBackendPolicy.resolveNativeBackendPrefToken(InferenceBackendPreference.AUTO, blankSoc),
            )
            assertFalse(
                "Blank SoC under AUTO must not attempt in-process HTP fallback",
                CapabilityProbePolicy.shouldAttemptInProcessHtpFallback(
                    profile = blankWithVk.withBackends(
                        mapOf(
                            ProbeBackend.HEXAGON to BackendCapability(status = CapabilityStatus.FAILED, reasonCode = "probe_timeout"),
                            ProbeBackend.VULKAN to readyVk,
                        ),
                    ),
                    initAllowHtp = true,
                    mediaTek = false,
                    preference = InferenceBackendPreference.AUTO,
                    socModel = blankSoc,
                ),
            )
            val blankNoVk = makeProfile(socModel = blankSoc, hex = readyHex(73), vk = absentVk)
            assertEquals(
                RuntimeBackend.CPU,
                InferenceBackendPolicy.resolveEffectiveBackend(InferenceBackendPreference.AUTO, blankNoVk, blankSoc),
            )
            // Manual NPU opt-in remains possible when HTP is READY, but banner still warns unverified.
            assertEquals(
                RuntimeBackend.NPU_HEXAGON,
                InferenceBackendPolicy.resolveEffectiveBackend(InferenceBackendPreference.NPU, blankWithVk, blankSoc),
            )
            val manualBanner = InferenceBackendPolicy.resolveChipsetBanner(
                probing = false,
                htpProbeCrashed = false,
                htpRejected = false,
                activeBackend = RuntimeBackend.NPU_HEXAGON,
                preference = InferenceBackendPreference.NPU,
                unverifiedNpuHardware = true,
                willRetryHtpOnRestart = false,
            )
            assertNotEquals(R.string.home_chipset_htp, manualBanner.statusRes)
            // When HTP is NOT_PRESENT on a blank SoC, do not falsely claim unverified NPU hardware.
            val blankNoHtp = makeProfile(
                socModel = blankSoc,
                hex = BackendCapability(status = CapabilityStatus.NOT_PRESENT, reasonCode = "fastrpc_library_missing"),
                vk = readyVk,
            )
            assertFalse(InferenceBackendPolicy.hasUnverifiedNpuHardware(blankNoHtp, blankSoc))
        }

        // Negative group 2: Unlisted SoC (Layer 1 unknown, Layer 2 HTP READY) fails closed to Vulkan/CPU.
        val unlisted = makeProfile(socModel = "SM9999", hex = readyHex(73), vk = readyVk)
        assertEquals(null, HexagonArch.fromSocModel("SM9999"))
        assertFalse(HexagonArch.isVerifiedNpuSoc("SM9999"))
        assertTrue(InferenceBackendPolicy.hasUnverifiedNpuHardware(unlisted))
        assertEquals(
            RuntimeBackend.GPU_VULKAN,
            InferenceBackendPolicy.resolveEffectiveBackend(InferenceBackendPreference.AUTO, unlisted),
        )
        assertEquals(
            "vulkan",
            InferenceBackendPolicy.resolveNativeBackendPrefToken(InferenceBackendPreference.AUTO, "SM9999"),
        )
        val unlistedNoVk = makeProfile(socModel = "SM9999", hex = readyHex(73), vk = absentVk)
        assertEquals(
            RuntimeBackend.CPU,
            InferenceBackendPolicy.resolveEffectiveBackend(InferenceBackendPreference.AUTO, unlistedNoVk),
        )

        // Negative group 3a: Listed silicon arch (v73) that is NOT on the verified allowlist
        // (SM8635 / SM7675 / SM7550 / SM8735P / SM7750 / SM7635 / SM6650) defaults safely
        // to Vulkan under AUTO, blocks ImageGen policy, and never shows "✓ NPU supported".
        for (soc in listOf("SM8635", "SM7675", "SM7550", "SM8735P", "SM7750", "SM7635", "SM6650")) {
            val prof = makeProfile(socModel = soc, hex = readyHex(73), vk = readyVk)
            assertEquals(HexagonArch.V73, HexagonArch.fromSocModel(soc))
            assertTrue("$soc must be flagged unverified NPU hardware", InferenceBackendPolicy.hasUnverifiedNpuHardware(prof))
            assertEquals(
                RuntimeBackend.GPU_VULKAN,
                InferenceBackendPolicy.resolveEffectiveBackend(InferenceBackendPreference.AUTO, prof),
            )
            assertEquals(
                "vulkan",
                InferenceBackendPolicy.resolveNativeBackendPrefToken(InferenceBackendPreference.AUTO, soc),
            )
            val rt = RuntimeCapabilities(
                profile = prof,
                enabledMask = CapabilityProbePolicy.VULKAN,
                activeBackend = RuntimeBackend.GPU_VULKAN,
                temporaryFallback = false,
                retryHtpOnRestart = false,
                imageSkels = setOf(73),
                hyperOsDmaBufCapped = false,
            )
            assertEquals(null, rt.imagePolicy(lowMemory = false))
            val banner = InferenceBackendPolicy.resolveChipsetBanner(
                probing = false,
                htpProbeCrashed = false,
                htpRejected = false,
                activeBackend = RuntimeBackend.GPU_VULKAN,
                preference = InferenceBackendPreference.AUTO,
                unverifiedNpuHardware = true,
                willRetryHtpOnRestart = false,
            )
            assertEquals(R.string.home_chipset_unverified_npu_vulkan, banner.statusRes)
            assertNotEquals(R.string.home_chipset_htp, banner.statusRes)
        }

        // Negative group 3b: Listed verified SoC (SM8550) whose Layer 2 probe failed or
        // whose Layer 3 image pipeline lacks a matching skel/is quarantined degrades cleanly.
        val failedHtp = makeProfile(
            socModel = "SM8550",
            hex = BackendCapability(
                status = CapabilityStatus.FAILED,
                rawArch = 73,
                selectedSkel = 73,
                failedOps = listOf("ADD_F32_64x64"),
                reasonCode = "ADD_F32_64x64_failed",
            ),
            vk = readyVk,
        )
        assertTrue(HexagonArch.isVerifiedNpuSoc("SM8550"))
        assertEquals(
            RuntimeBackend.GPU_VULKAN,
            InferenceBackendPolicy.resolveEffectiveBackend(InferenceBackendPreference.AUTO, failedHtp),
        )
        val sm8550Ready = makeProfile(socModel = "SM8550", hex = readyHex(73), vk = readyVk)
        val sm8550NoImageSkel = RuntimeCapabilities(
            profile = sm8550Ready,
            enabledMask = CapabilityProbePolicy.ALL,
            activeBackend = RuntimeBackend.NPU_HEXAGON,
            temporaryFallback = false,
            retryHtpOnRestart = false,
            imageSkels = setOf(79, 81),
            hyperOsDmaBufCapped = false,
        )
        assertEquals(null, sm8550NoImageSkel.imagePolicy(lowMemory = false))
    }
}
