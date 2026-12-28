package com.mobiinfer.demo.capability

import com.mobiinfer.demo.CpuFeatures
import com.mobiinfer.demo.RamTier
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class CompatibilityEvaluatorTest {

    // -----------------------------------------------------------------------
    // Standard 5-category declarative model specifications
    // -----------------------------------------------------------------------

    private val llmSpec = ModelCapabilitySpec(
        category = ModelCategory.LLM,
        preferredBackends = listOf(CapabilityBackend.HEXAGON, CapabilityBackend.VULKAN),
        fallbackBackends = listOf(CapabilityBackend.CPU),
        minHexagonArch = HexagonCapabilities.MIN_SUPPORTED_ARCH,
        requiredVulkanSmokeOps = setOf(
            CapabilitySmokeOps.VULKAN_RMS_NORM_F32_64,
            CapabilitySmokeOps.VULKAN_MUL_MAT_VEC_Q4_K_256,
        ),
        minRamTier = RamTier.RAM_LE_6G,
        recommendedRamTier = RamTier.RAM_8G,
        minSdkInt = ModelCapabilitySpec.DEFAULT_MIN_SDK_INT,
        hyperOsDmabufSensitive = false,
        allowCpuFallback = true,
        maxContextTokens = 131_072,
        quantization = "Q4_K_M",
    )

    private val moeSpec = ModelCapabilitySpec(
        category = ModelCategory.MOE,
        preferredBackends = listOf(CapabilityBackend.HEXAGON),
        fallbackBackends = listOf(CapabilityBackend.VULKAN, CapabilityBackend.CPU),
        minHexagonArch = HexagonCapabilities.MIN_SUPPORTED_ARCH,
        recommendedHexagonArch = 79,
        requiredHexagonCapabilitiesMask = HexagonCapabilities.MOE_MAP_SLOTS or HexagonCapabilities.ROWNORM,
        requiredVulkanSmokeOps = setOf(
            CapabilitySmokeOps.VULKAN_RMS_NORM_F32_64,
            CapabilitySmokeOps.VULKAN_MUL_MAT_VEC_Q4_K_256,
        ),
        minRamTier = RamTier.RAM_12G,
        recommendedRamTier = RamTier.RAM_16G,
        minVmemTier = CapabilityVmemTier.CONSTRAINED,
        recommendedVmemTier = CapabilityVmemTier.STANDARD,
        minSdkInt = ModelCapabilitySpec.DEFAULT_MIN_SDK_INT,
        hyperOsDmabufSensitive = true,
        allowCpuFallback = true,
        maxContextTokens = 262_144,
        quantization = "Q4_K_M",
    )

    private val vlmSpec = ModelCapabilitySpec(
        category = ModelCategory.VLM,
        preferredBackends = listOf(CapabilityBackend.HEXAGON, CapabilityBackend.VULKAN),
        fallbackBackends = listOf(CapabilityBackend.CPU),
        minHexagonArch = HexagonCapabilities.MIN_SUPPORTED_ARCH,
        requiredVulkanSmokeOps = setOf(
            CapabilitySmokeOps.VULKAN_RMS_NORM_F32_64,
            CapabilitySmokeOps.VULKAN_MUL_MAT_VEC_Q4_K_256,
        ),
        minRamTier = RamTier.RAM_8G,
        recommendedRamTier = RamTier.RAM_12G,
        minSdkInt = ModelCapabilitySpec.DEFAULT_MIN_SDK_INT,
        hyperOsDmabufSensitive = false,
        allowCpuFallback = true,
        maxContextTokens = 65_536,
        quantization = "Q4_K_M",
    )

    private val imageGenSpec = ModelCapabilitySpec(
        category = ModelCategory.IMAGE_GEN,
        preferredBackends = listOf(CapabilityBackend.HEXAGON),
        fallbackBackends = emptyList(),
        minHexagonArch = HexagonCapabilities.MIN_SUPPORTED_ARCH,
        recommendedHexagonArch = 79,
        requiredHexagonCapabilitiesMask = HexagonCapabilities.ROWNORM,
        minRamTier = RamTier.RAM_12G,
        recommendedRamTier = RamTier.RAM_16G,
        minVmemTier = CapabilityVmemTier.CONSTRAINED,
        recommendedVmemTier = CapabilityVmemTier.STANDARD,
        minSdkInt = ModelCapabilitySpec.IMAGE_GEN_MIN_SDK_INT,
        requiredCpuIsaFeatures = CpuFeatures.REQUIRED_IMAGEGEN_CPU_FEATURES.toSet(),
        hyperOsDmabufSensitive = true,
        allowCpuFallback = false,
    )

    private val ttsSpec = ModelCapabilitySpec(
        category = ModelCategory.TTS,
        preferredBackends = listOf(CapabilityBackend.CPU),
        fallbackBackends = emptyList(),
        minRamTier = RamTier.RAM_LE_6G,
        recommendedRamTier = RamTier.RAM_8G,
        minSdkInt = ModelCapabilitySpec.DEFAULT_MIN_SDK_INT,
        hyperOsDmabufSensitive = false,
        allowCpuFallback = true,
    )

    private val allFiveCategorySpecs: List<ModelCapabilitySpec> = listOf(
        llmSpec,
        moeSpec,
        vlmSpec,
        imageGenSpec,
        ttsSpec,
    )

    // -----------------------------------------------------------------------
    // 12-device offline fixture matrix (13 states covering v87 pre/post probe)
    // -----------------------------------------------------------------------

    private val armv82Isa: Set<String> = CpuFeatures.REQUIRED_IMAGEGEN_CPU_FEATURES.toSet()
    private val armv86Isa: Set<String> = armv82Isa + setOf("i8mm", "bf16")
    private val shippedFiveGenSkels: List<Int> = listOf(73, 75, 79, 81, 85)

    private fun readyVulkan() = BackendProbeSnapshot(
        status = BackendProbeStatus.READY,
        smokeOps = setOf(
            CapabilitySmokeOps.VULKAN_RMS_NORM_F32_64,
            CapabilitySmokeOps.VULKAN_MUL_MAT_VEC_Q4_K_256,
        ),
        apiVersion = 1,
        extensionCount = 160,
    )

    private fun readyHexagon(
        rawArch: Int,
        selectedSkel: Int = rawArch,
        vmemTier: CapabilityVmemTier = CapabilityVmemTier.UNKNOWN,
        dma64: Boolean = selectedSkel >= 81,
    ) = BackendProbeSnapshot(
        status = BackendProbeStatus.READY,
        smokeOps = setOf(CapabilitySmokeOps.HEXAGON_ADD_F32_64X64),
        rawArch = rawArch,
        selectedSkel = selectedSkel,
        nHvx = 6,
        nHmx = 1,
        vtcmBytes = 8L * 1024L * 1024L,
        capabilitiesMask = HexagonCapabilities.ALL_CURRENT,
        vmemTier = vmemTier,
        dma64Supported = dma64,
    )

    private fun fixtureSm8350V68_8G() = DeviceCapabilitySnapshot(
        source = "PROBED",
        status = BackendProbeStatus.READY,
        sdkInt = 33,
        abi = "arm64-v8a",
        socModel = "SM8350",
        ramBytes = 8_000_000_000L,
        shippedSkels = shippedFiveGenSkels,
        backends = mapOf(
            CapabilityBackend.HEXAGON to BackendProbeSnapshot(
                status = BackendProbeStatus.UNSUPPORTED,
                reasonCode = "raw_arch_below_supported_floor",
                rawArch = 68,
                selectedSkel = 0,
            ),
            CapabilityBackend.VULKAN to readyVulkan(),
        ),
        cpuIsaFeatures = armv82Isa,
    )

    private fun fixtureSm8475V69_12G() = DeviceCapabilitySnapshot(
        source = "PROBED",
        status = BackendProbeStatus.READY,
        sdkInt = 35,
        abi = "arm64-v8a",
        socModel = "SM8475",
        ramBytes = 12_000_000_000L,
        shippedSkels = shippedFiveGenSkels,
        backends = mapOf(
            CapabilityBackend.HEXAGON to BackendProbeSnapshot(
                status = BackendProbeStatus.UNSUPPORTED,
                reasonCode = "raw_arch_below_supported_floor",
                rawArch = 69,
                selectedSkel = 0,
            ),
            CapabilityBackend.VULKAN to readyVulkan(),
        ),
        cpuIsaFeatures = armv86Isa,
    )

    private fun fixtureSm8550V73_8G() = DeviceCapabilitySnapshot(
        source = "PROBED",
        status = BackendProbeStatus.READY,
        sdkInt = 34,
        abi = "arm64-v8a",
        socModel = "SM8550",
        ramBytes = 8_000_000_000L,
        shippedSkels = shippedFiveGenSkels,
        backends = mapOf(
            CapabilityBackend.HEXAGON to readyHexagon(rawArch = 73, vmemTier = CapabilityVmemTier.CONSTRAINED),
            CapabilityBackend.VULKAN to readyVulkan(),
        ),
        cpuIsaFeatures = armv86Isa,
    )

    private fun fixtureSm8650V75_12G() = DeviceCapabilitySnapshot(
        source = "PROBED",
        status = BackendProbeStatus.READY,
        sdkInt = 35,
        abi = "arm64-v8a",
        socModel = "SM8650",
        ramBytes = 12_000_000_000L,
        shippedSkels = shippedFiveGenSkels,
        backends = mapOf(
            CapabilityBackend.HEXAGON to readyHexagon(rawArch = 75, vmemTier = CapabilityVmemTier.CONSTRAINED),
            CapabilityBackend.VULKAN to readyVulkan(),
        ),
        cpuIsaFeatures = armv86Isa,
    )

    private fun fixtureSm8650V75_24G() = DeviceCapabilitySnapshot(
        source = "PROBED",
        status = BackendProbeStatus.READY,
        sdkInt = 35,
        abi = "arm64-v8a",
        socModel = "SM8650",
        ramBytes = 24_000_000_000L,
        shippedSkels = shippedFiveGenSkels,
        backends = mapOf(
            CapabilityBackend.HEXAGON to readyHexagon(rawArch = 75, vmemTier = CapabilityVmemTier.STANDARD),
            CapabilityBackend.VULKAN to readyVulkan(),
        ),
        cpuIsaFeatures = armv86Isa,
    )

    private fun fixtureSm8750V79_16G_HyperOs() = DeviceCapabilitySnapshot(
        source = "PROBED",
        status = BackendProbeStatus.READY,
        sdkInt = 36,
        abi = "arm64-v8a",
        socModel = "SM8750",
        ramBytes = 16_000_000_000L,
        shippedSkels = shippedFiveGenSkels,
        backends = mapOf(
            CapabilityBackend.HEXAGON to readyHexagon(rawArch = 79, vmemTier = CapabilityVmemTier.STANDARD, dma64 = false),
            CapabilityBackend.VULKAN to readyVulkan(),
        ),
        cpuIsaFeatures = armv86Isa,
        osFlavor = "HYPEROS",
        oemQuirks = setOf(OemQuirk.HYPEROS_DMABUF_1536M_CAP),
        dmabufHardCapMib = 1536,
    )

    private fun fixtureSm8845V81_12G() = DeviceCapabilitySnapshot(
        source = "PROBED",
        status = BackendProbeStatus.READY,
        sdkInt = 36,
        abi = "arm64-v8a",
        socModel = "SM8845",
        ramBytes = 12_000_000_000L,
        shippedSkels = shippedFiveGenSkels,
        backends = mapOf(
            CapabilityBackend.HEXAGON to readyHexagon(rawArch = 81, vmemTier = CapabilityVmemTier.STANDARD),
            CapabilityBackend.VULKAN to readyVulkan(),
        ),
        cpuIsaFeatures = armv86Isa,
    )

    private fun fixtureSm8850V81_16G() = DeviceCapabilitySnapshot(
        source = "PROBED",
        status = BackendProbeStatus.READY,
        sdkInt = 36,
        abi = "arm64-v8a",
        socModel = "SM8850",
        ramBytes = 14_500_000_000L,
        shippedSkels = shippedFiveGenSkels,
        backends = mapOf(
            CapabilityBackend.HEXAGON to readyHexagon(rawArch = 81, vmemTier = CapabilityVmemTier.HIGH),
            CapabilityBackend.VULKAN to readyVulkan(),
        ),
        cpuIsaFeatures = armv86Isa,
    )

    private fun fixtureSm8975V85_24G() = DeviceCapabilitySnapshot(
        source = "PROBED",
        status = BackendProbeStatus.READY,
        sdkInt = 36,
        abi = "arm64-v8a",
        socModel = "SM8975",
        ramBytes = 24_000_000_000L,
        shippedSkels = shippedFiveGenSkels,
        backends = mapOf(
            CapabilityBackend.HEXAGON to readyHexagon(rawArch = 85, vmemTier = CapabilityVmemTier.HIGH),
            CapabilityBackend.VULKAN to readyVulkan(),
        ),
        cpuIsaFeatures = armv86Isa,
    )

    private fun fixtureUnknownQualcommV87BeforeProbe() = DeviceCapabilitySnapshot(
        source = "STATIC",
        status = BackendProbeStatus.PENDING,
        sdkInt = 37,
        abi = "arm64-v8a",
        socModel = "SM9050",
        ramBytes = 16_000_000_000L,
        shippedSkels = shippedFiveGenSkels,
        backends = mapOf(
            CapabilityBackend.HEXAGON to BackendProbeSnapshot(
                status = BackendProbeStatus.PENDING,
                rawArch = 87,
                selectedSkel = 0,
            ),
            CapabilityBackend.VULKAN to readyVulkan(),
        ),
        cpuIsaFeatures = armv86Isa,
    )

    private fun fixtureUnknownQualcommV87AfterProbe() = DeviceCapabilitySnapshot(
        source = "PROBED",
        status = BackendProbeStatus.READY,
        sdkInt = 37,
        abi = "arm64-v8a",
        socModel = "SM9050",
        ramBytes = 16_000_000_000L,
        shippedSkels = shippedFiveGenSkels,
        backends = mapOf(
            CapabilityBackend.HEXAGON to readyHexagon(
                rawArch = 87,
                selectedSkel = 85,
                vmemTier = CapabilityVmemTier.HIGH,
                dma64 = true,
            ),
            CapabilityBackend.VULKAN to readyVulkan(),
        ),
        cpuIsaFeatures = armv86Isa,
    )

    private fun fixtureDimensity9400() = DeviceCapabilitySnapshot(
        source = "PROBED",
        status = BackendProbeStatus.READY,
        sdkInt = 35,
        abi = "arm64-v8a",
        socModel = "MT6991",
        ramBytes = 12_000_000_000L,
        shippedSkels = shippedFiveGenSkels,
        backends = mapOf(
            CapabilityBackend.HEXAGON to BackendProbeSnapshot(
                status = BackendProbeStatus.NOT_PRESENT,
                reasonCode = "NON_QUALCOMM_SOC",
            ),
            CapabilityBackend.VULKAN to readyVulkan(),
        ),
        cpuIsaFeatures = armv86Isa,
    )

    private fun fixtureKirin9020FailedVulkanSmoke() = DeviceCapabilitySnapshot(
        source = "PROBED",
        status = BackendProbeStatus.FAILED,
        sdkInt = 34,
        abi = "arm64-v8a",
        socModel = "Kirin9020",
        ramBytes = 12_000_000_000L,
        shippedSkels = shippedFiveGenSkels,
        backends = mapOf(
            CapabilityBackend.HEXAGON to BackendProbeSnapshot(
                status = BackendProbeStatus.NOT_PRESENT,
                reasonCode = "NON_QUALCOMM_SOC",
            ),
            CapabilityBackend.VULKAN to BackendProbeSnapshot(
                status = BackendProbeStatus.FAILED,
                reasonCode = "vulkan_smoke_failed",
                failedOps = setOf(
                    CapabilitySmokeOps.VULKAN_RMS_NORM_F32_64,
                    CapabilitySmokeOps.VULKAN_MUL_MAT_VEC_Q4_K_256,
                ),
            ),
        ),
        cpuIsaFeatures = armv82Isa,
    )

    private fun fixtureLegacyArmv80Android9() = DeviceCapabilitySnapshot(
        source = "PROBED",
        status = BackendProbeStatus.NOT_PRESENT,
        sdkInt = 28,
        abi = "arm64-v8a",
        socModel = "MSM8998",
        ramBytes = 6_000_000_000L,
        shippedSkels = shippedFiveGenSkels,
        backends = mapOf(
            CapabilityBackend.HEXAGON to BackendProbeSnapshot(status = BackendProbeStatus.NOT_PRESENT),
            CapabilityBackend.VULKAN to BackendProbeSnapshot(status = BackendProbeStatus.NOT_PRESENT),
        ),
        cpuIsaFeatures = emptySet(),
    )

    private fun assertVerdictInvariants(verdict: CompatibilityVerdict) {
        when (verdict.status) {
            CompatibilityStatus.UNAVAILABLE -> {
                assertTrue("UNAVAILABLE must be hardBlocked", verdict.hardBlocked)
                assertFalse("UNAVAILABLE must not allow override", verdict.overrideAllowed)
                assertNull("UNAVAILABLE must not select a backend", verdict.selectedBackend)
                assertTrue("UNAVAILABLE must carry reason codes", verdict.reasonCodes.isNotEmpty())
            }

            CompatibilityStatus.PENDING -> {
                assertFalse("PENDING must not be hardBlocked", verdict.hardBlocked)
                assertFalse("PENDING must not allow override", verdict.overrideAllowed)
                assertNull("PENDING must not select a backend", verdict.selectedBackend)
                assertTrue("PENDING must carry reason codes", verdict.reasonCodes.isNotEmpty())
            }

            CompatibilityStatus.RECOMMENDED -> {
                assertFalse("RECOMMENDED must not be hardBlocked", verdict.hardBlocked)
                assertFalse("RECOMMENDED does not require override", verdict.overrideAllowed)
                assertNotNull("RECOMMENDED must select a backend", verdict.selectedBackend)
            }

            CompatibilityStatus.SUPPORTED_LIMITED,
            CompatibilityStatus.NOT_RECOMMENDED,
            -> {
                assertFalse("${verdict.status} must not be hardBlocked", verdict.hardBlocked)
                assertTrue("${verdict.status} must allow override", verdict.overrideAllowed)
                assertNotNull("${verdict.status} must select a backend", verdict.selectedBackend)
                assertTrue("${verdict.status} must carry reason codes", verdict.reasonCodes.isNotEmpty())
            }
        }
        assertEquals(
            "Reason codes must be deduplicated",
            verdict.reasonCodes.distinct(),
            verdict.reasonCodes,
        )
    }

    // -----------------------------------------------------------------------
    // Full 12-device (13-fixture) x 5-category matrix verification
    // -----------------------------------------------------------------------

    @Test
    fun fullDeviceFixtureMatrixAcrossAllFiveModelCategories() {
        data class Expectation(
            val category: ModelCategory,
            val status: CompatibilityStatus,
            val backend: CapabilityBackend?,
            val requiredReasons: Set<CompatibilityReasonCode> = emptySet(),
        )

        val matrix: List<Pair<DeviceCapabilitySnapshot, List<Expectation>>> = listOf(
            fixtureSm8350V68_8G() to listOf(
                Expectation(ModelCategory.LLM, CompatibilityStatus.RECOMMENDED, CapabilityBackend.VULKAN),
                Expectation(
                    ModelCategory.MOE,
                    CompatibilityStatus.NOT_RECOMMENDED,
                    CapabilityBackend.VULKAN,
                    setOf(
                        CompatibilityReasonCode.HEXAGON_ARCH_BELOW_SUPPORTED_FLOOR,
                        CompatibilityReasonCode.USING_FALLBACK_BACKEND,
                        CompatibilityReasonCode.RAM_TIER_BELOW_MIN,
                    ),
                ),
                Expectation(
                    ModelCategory.VLM,
                    CompatibilityStatus.SUPPORTED_LIMITED,
                    CapabilityBackend.VULKAN,
                    setOf(CompatibilityReasonCode.RAM_TIER_BELOW_RECOMMENDED),
                ),
                Expectation(
                    ModelCategory.IMAGE_GEN,
                    CompatibilityStatus.UNAVAILABLE,
                    null,
                    setOf(
                        CompatibilityReasonCode.HEXAGON_ARCH_BELOW_SUPPORTED_FLOOR,
                        CompatibilityReasonCode.CPU_FALLBACK_DISALLOWED,
                    ),
                ),
                Expectation(ModelCategory.TTS, CompatibilityStatus.RECOMMENDED, CapabilityBackend.CPU),
            ),
            fixtureSm8475V69_12G() to listOf(
                Expectation(ModelCategory.LLM, CompatibilityStatus.RECOMMENDED, CapabilityBackend.VULKAN),
                Expectation(
                    ModelCategory.MOE,
                    CompatibilityStatus.SUPPORTED_LIMITED,
                    CapabilityBackend.VULKAN,
                    setOf(
                        CompatibilityReasonCode.HEXAGON_ARCH_BELOW_SUPPORTED_FLOOR,
                        CompatibilityReasonCode.USING_FALLBACK_BACKEND,
                        CompatibilityReasonCode.RAM_TIER_BELOW_RECOMMENDED,
                    ),
                ),
                Expectation(ModelCategory.VLM, CompatibilityStatus.RECOMMENDED, CapabilityBackend.VULKAN),
                Expectation(
                    ModelCategory.IMAGE_GEN,
                    CompatibilityStatus.UNAVAILABLE,
                    null,
                    setOf(
                        CompatibilityReasonCode.HEXAGON_ARCH_BELOW_SUPPORTED_FLOOR,
                        CompatibilityReasonCode.CPU_FALLBACK_DISALLOWED,
                    ),
                ),
                Expectation(ModelCategory.TTS, CompatibilityStatus.RECOMMENDED, CapabilityBackend.CPU),
            ),
            fixtureSm8550V73_8G() to listOf(
                Expectation(ModelCategory.LLM, CompatibilityStatus.RECOMMENDED, CapabilityBackend.HEXAGON),
                Expectation(
                    ModelCategory.MOE,
                    CompatibilityStatus.NOT_RECOMMENDED,
                    CapabilityBackend.HEXAGON,
                    setOf(
                        CompatibilityReasonCode.HEXAGON_ARCH_BELOW_RECOMMENDED,
                        CompatibilityReasonCode.HEXAGON_VMEM_CONSTRAINED,
                        CompatibilityReasonCode.RAM_TIER_BELOW_MIN,
                    ),
                ),
                Expectation(
                    ModelCategory.VLM,
                    CompatibilityStatus.SUPPORTED_LIMITED,
                    CapabilityBackend.HEXAGON,
                    setOf(CompatibilityReasonCode.RAM_TIER_BELOW_RECOMMENDED),
                ),
                Expectation(
                    ModelCategory.IMAGE_GEN,
                    CompatibilityStatus.NOT_RECOMMENDED,
                    CapabilityBackend.HEXAGON,
                    setOf(
                        CompatibilityReasonCode.HEXAGON_ARCH_BELOW_RECOMMENDED,
                        CompatibilityReasonCode.HEXAGON_VMEM_CONSTRAINED,
                        CompatibilityReasonCode.RAM_TIER_BELOW_MIN,
                    ),
                ),
                Expectation(ModelCategory.TTS, CompatibilityStatus.RECOMMENDED, CapabilityBackend.CPU),
            ),
            fixtureSm8650V75_12G() to listOf(
                Expectation(ModelCategory.LLM, CompatibilityStatus.RECOMMENDED, CapabilityBackend.HEXAGON),
                Expectation(
                    ModelCategory.MOE,
                    CompatibilityStatus.SUPPORTED_LIMITED,
                    CapabilityBackend.HEXAGON,
                    setOf(
                        CompatibilityReasonCode.HEXAGON_ARCH_BELOW_RECOMMENDED,
                        CompatibilityReasonCode.HEXAGON_VMEM_CONSTRAINED,
                        CompatibilityReasonCode.RAM_TIER_BELOW_RECOMMENDED,
                    ),
                ),
                Expectation(ModelCategory.VLM, CompatibilityStatus.RECOMMENDED, CapabilityBackend.HEXAGON),
                Expectation(
                    ModelCategory.IMAGE_GEN,
                    CompatibilityStatus.SUPPORTED_LIMITED,
                    CapabilityBackend.HEXAGON,
                    setOf(
                        CompatibilityReasonCode.HEXAGON_ARCH_BELOW_RECOMMENDED,
                        CompatibilityReasonCode.HEXAGON_VMEM_CONSTRAINED,
                        CompatibilityReasonCode.RAM_TIER_BELOW_RECOMMENDED,
                    ),
                ),
                Expectation(ModelCategory.TTS, CompatibilityStatus.RECOMMENDED, CapabilityBackend.CPU),
            ),
            fixtureSm8650V75_24G() to listOf(
                Expectation(ModelCategory.LLM, CompatibilityStatus.RECOMMENDED, CapabilityBackend.HEXAGON),
                Expectation(
                    ModelCategory.MOE,
                    CompatibilityStatus.SUPPORTED_LIMITED,
                    CapabilityBackend.HEXAGON,
                    setOf(CompatibilityReasonCode.HEXAGON_ARCH_BELOW_RECOMMENDED),
                ),
                Expectation(ModelCategory.VLM, CompatibilityStatus.RECOMMENDED, CapabilityBackend.HEXAGON),
                Expectation(
                    ModelCategory.IMAGE_GEN,
                    CompatibilityStatus.SUPPORTED_LIMITED,
                    CapabilityBackend.HEXAGON,
                    setOf(CompatibilityReasonCode.HEXAGON_ARCH_BELOW_RECOMMENDED),
                ),
                Expectation(ModelCategory.TTS, CompatibilityStatus.RECOMMENDED, CapabilityBackend.CPU),
            ),
            fixtureSm8750V79_16G_HyperOs() to listOf(
                Expectation(ModelCategory.LLM, CompatibilityStatus.RECOMMENDED, CapabilityBackend.HEXAGON),
                Expectation(
                    ModelCategory.MOE,
                    CompatibilityStatus.NOT_RECOMMENDED,
                    CapabilityBackend.HEXAGON,
                    setOf(CompatibilityReasonCode.HYPEROS_DMABUF_RISK),
                ),
                Expectation(ModelCategory.VLM, CompatibilityStatus.RECOMMENDED, CapabilityBackend.HEXAGON),
                Expectation(
                    ModelCategory.IMAGE_GEN,
                    CompatibilityStatus.NOT_RECOMMENDED,
                    CapabilityBackend.HEXAGON,
                    setOf(CompatibilityReasonCode.HYPEROS_DMABUF_RISK),
                ),
                Expectation(ModelCategory.TTS, CompatibilityStatus.RECOMMENDED, CapabilityBackend.CPU),
            ),
            fixtureSm8845V81_12G() to listOf(
                Expectation(ModelCategory.LLM, CompatibilityStatus.RECOMMENDED, CapabilityBackend.HEXAGON),
                Expectation(
                    ModelCategory.MOE,
                    CompatibilityStatus.SUPPORTED_LIMITED,
                    CapabilityBackend.HEXAGON,
                    setOf(CompatibilityReasonCode.RAM_TIER_BELOW_RECOMMENDED),
                ),
                Expectation(ModelCategory.VLM, CompatibilityStatus.RECOMMENDED, CapabilityBackend.HEXAGON),
                Expectation(
                    ModelCategory.IMAGE_GEN,
                    CompatibilityStatus.SUPPORTED_LIMITED,
                    CapabilityBackend.HEXAGON,
                    setOf(CompatibilityReasonCode.RAM_TIER_BELOW_RECOMMENDED),
                ),
                Expectation(ModelCategory.TTS, CompatibilityStatus.RECOMMENDED, CapabilityBackend.CPU),
            ),
            fixtureSm8850V81_16G() to listOf(
                Expectation(ModelCategory.LLM, CompatibilityStatus.RECOMMENDED, CapabilityBackend.HEXAGON),
                Expectation(ModelCategory.MOE, CompatibilityStatus.RECOMMENDED, CapabilityBackend.HEXAGON),
                Expectation(ModelCategory.VLM, CompatibilityStatus.RECOMMENDED, CapabilityBackend.HEXAGON),
                Expectation(ModelCategory.IMAGE_GEN, CompatibilityStatus.RECOMMENDED, CapabilityBackend.HEXAGON),
                Expectation(ModelCategory.TTS, CompatibilityStatus.RECOMMENDED, CapabilityBackend.CPU),
            ),
            fixtureSm8975V85_24G() to listOf(
                Expectation(ModelCategory.LLM, CompatibilityStatus.RECOMMENDED, CapabilityBackend.HEXAGON),
                Expectation(ModelCategory.MOE, CompatibilityStatus.RECOMMENDED, CapabilityBackend.HEXAGON),
                Expectation(ModelCategory.VLM, CompatibilityStatus.RECOMMENDED, CapabilityBackend.HEXAGON),
                Expectation(ModelCategory.IMAGE_GEN, CompatibilityStatus.RECOMMENDED, CapabilityBackend.HEXAGON),
                Expectation(ModelCategory.TTS, CompatibilityStatus.RECOMMENDED, CapabilityBackend.CPU),
            ),
            fixtureUnknownQualcommV87BeforeProbe() to listOf(
                Expectation(
                    ModelCategory.LLM,
                    CompatibilityStatus.PENDING,
                    null,
                    setOf(CompatibilityReasonCode.HEXAGON_UNKNOWN_GEN_PROBE_PENDING),
                ),
                Expectation(
                    ModelCategory.MOE,
                    CompatibilityStatus.PENDING,
                    null,
                    setOf(CompatibilityReasonCode.HEXAGON_UNKNOWN_GEN_PROBE_PENDING),
                ),
                Expectation(
                    ModelCategory.VLM,
                    CompatibilityStatus.PENDING,
                    null,
                    setOf(CompatibilityReasonCode.HEXAGON_UNKNOWN_GEN_PROBE_PENDING),
                ),
                Expectation(
                    ModelCategory.IMAGE_GEN,
                    CompatibilityStatus.PENDING,
                    null,
                    setOf(CompatibilityReasonCode.HEXAGON_UNKNOWN_GEN_PROBE_PENDING),
                ),
                Expectation(ModelCategory.TTS, CompatibilityStatus.RECOMMENDED, CapabilityBackend.CPU),
            ),
            fixtureUnknownQualcommV87AfterProbe() to listOf(
                Expectation(
                    ModelCategory.LLM,
                    CompatibilityStatus.RECOMMENDED,
                    CapabilityBackend.HEXAGON,
                    setOf(CompatibilityReasonCode.HEXAGON_DOWNWARD_COMPAT_SKEL),
                ),
                Expectation(
                    ModelCategory.MOE,
                    CompatibilityStatus.RECOMMENDED,
                    CapabilityBackend.HEXAGON,
                    setOf(CompatibilityReasonCode.HEXAGON_DOWNWARD_COMPAT_SKEL),
                ),
                Expectation(
                    ModelCategory.VLM,
                    CompatibilityStatus.RECOMMENDED,
                    CapabilityBackend.HEXAGON,
                    setOf(CompatibilityReasonCode.HEXAGON_DOWNWARD_COMPAT_SKEL),
                ),
                Expectation(
                    ModelCategory.IMAGE_GEN,
                    CompatibilityStatus.RECOMMENDED,
                    CapabilityBackend.HEXAGON,
                    setOf(CompatibilityReasonCode.HEXAGON_DOWNWARD_COMPAT_SKEL),
                ),
                Expectation(ModelCategory.TTS, CompatibilityStatus.RECOMMENDED, CapabilityBackend.CPU),
            ),
            fixtureDimensity9400() to listOf(
                Expectation(ModelCategory.LLM, CompatibilityStatus.RECOMMENDED, CapabilityBackend.VULKAN),
                Expectation(
                    ModelCategory.MOE,
                    CompatibilityStatus.SUPPORTED_LIMITED,
                    CapabilityBackend.VULKAN,
                    setOf(
                        CompatibilityReasonCode.HEXAGON_NOT_PRESENT,
                        CompatibilityReasonCode.USING_FALLBACK_BACKEND,
                        CompatibilityReasonCode.RAM_TIER_BELOW_RECOMMENDED,
                    ),
                ),
                Expectation(ModelCategory.VLM, CompatibilityStatus.RECOMMENDED, CapabilityBackend.VULKAN),
                Expectation(
                    ModelCategory.IMAGE_GEN,
                    CompatibilityStatus.UNAVAILABLE,
                    null,
                    setOf(
                        CompatibilityReasonCode.HEXAGON_NOT_PRESENT,
                        CompatibilityReasonCode.CPU_FALLBACK_DISALLOWED,
                    ),
                ),
                Expectation(ModelCategory.TTS, CompatibilityStatus.RECOMMENDED, CapabilityBackend.CPU),
            ),
            fixtureKirin9020FailedVulkanSmoke() to listOf(
                Expectation(
                    ModelCategory.LLM,
                    CompatibilityStatus.SUPPORTED_LIMITED,
                    CapabilityBackend.CPU,
                    setOf(
                        CompatibilityReasonCode.HEXAGON_NOT_PRESENT,
                        CompatibilityReasonCode.VULKAN_PROBE_FAILED,
                        CompatibilityReasonCode.VULKAN_REQUIRED_SMOKE_OP_FAILED,
                        CompatibilityReasonCode.USING_FALLBACK_BACKEND,
                    ),
                ),
                Expectation(
                    ModelCategory.MOE,
                    CompatibilityStatus.SUPPORTED_LIMITED,
                    CapabilityBackend.CPU,
                    setOf(
                        CompatibilityReasonCode.HEXAGON_NOT_PRESENT,
                        CompatibilityReasonCode.VULKAN_PROBE_FAILED,
                        CompatibilityReasonCode.USING_FALLBACK_BACKEND,
                        CompatibilityReasonCode.RAM_TIER_BELOW_RECOMMENDED,
                    ),
                ),
                Expectation(
                    ModelCategory.VLM,
                    CompatibilityStatus.SUPPORTED_LIMITED,
                    CapabilityBackend.CPU,
                    setOf(
                        CompatibilityReasonCode.HEXAGON_NOT_PRESENT,
                        CompatibilityReasonCode.VULKAN_PROBE_FAILED,
                        CompatibilityReasonCode.USING_FALLBACK_BACKEND,
                    ),
                ),
                Expectation(
                    ModelCategory.IMAGE_GEN,
                    CompatibilityStatus.UNAVAILABLE,
                    null,
                    setOf(
                        CompatibilityReasonCode.HEXAGON_NOT_PRESENT,
                        CompatibilityReasonCode.CPU_FALLBACK_DISALLOWED,
                    ),
                ),
                Expectation(ModelCategory.TTS, CompatibilityStatus.RECOMMENDED, CapabilityBackend.CPU),
            ),
            fixtureLegacyArmv80Android9() to listOf(
                Expectation(
                    ModelCategory.LLM,
                    CompatibilityStatus.SUPPORTED_LIMITED,
                    CapabilityBackend.CPU,
                    setOf(
                        CompatibilityReasonCode.USING_FALLBACK_BACKEND,
                        CompatibilityReasonCode.RAM_TIER_BELOW_RECOMMENDED,
                    ),
                ),
                Expectation(
                    ModelCategory.MOE,
                    CompatibilityStatus.NOT_RECOMMENDED,
                    CapabilityBackend.CPU,
                    setOf(
                        CompatibilityReasonCode.USING_FALLBACK_BACKEND,
                        CompatibilityReasonCode.RAM_TIER_BELOW_MIN,
                    ),
                ),
                Expectation(
                    ModelCategory.VLM,
                    CompatibilityStatus.NOT_RECOMMENDED,
                    CapabilityBackend.CPU,
                    setOf(
                        CompatibilityReasonCode.USING_FALLBACK_BACKEND,
                        CompatibilityReasonCode.RAM_TIER_BELOW_MIN,
                    ),
                ),
                Expectation(
                    ModelCategory.IMAGE_GEN,
                    CompatibilityStatus.UNAVAILABLE,
                    null,
                    setOf(CompatibilityReasonCode.SDK_VERSION_TOO_LOW),
                ),
                Expectation(
                    ModelCategory.TTS,
                    CompatibilityStatus.SUPPORTED_LIMITED,
                    CapabilityBackend.CPU,
                    setOf(CompatibilityReasonCode.RAM_TIER_BELOW_RECOMMENDED),
                ),
            ),
        )

        assertEquals(14, matrix.size) // 12 devices (v75 split 12G/24G + v87 pre/post probe)

        val specByCategory = allFiveCategorySpecs.associateBy { it.category }
        matrix.forEach { (device, expectations) ->
            assertEquals("Each fixture must assert all 5 model categories", 5, expectations.size)
            expectations.forEach { expected ->
                val spec = specByCategory.getValue(expected.category)
                val verdict = CompatibilityEvaluator.evaluate(device, spec)
                val label = "${device.socModel}(ram=${device.ramTier},sdk=${device.sdkInt}) x ${expected.category}"
                assertVerdictInvariants(verdict)
                assertEquals("$label status mismatch: $verdict", expected.status, verdict.status)
                assertEquals("$label backend mismatch: $verdict", expected.backend, verdict.selectedBackend)
                expected.requiredReasons.forEach { reason ->
                    assertTrue("$label expected reason $reason in ${verdict.reasonCodes}", reason in verdict.reasonCodes)
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Single-op Vulkan failure isolation (must not kill unrelated Vulkan models)
    // -----------------------------------------------------------------------

    @Test
    fun singleVulkanOpFailureOnlyRejectsModelsRequiringThatOp() {
        val partialVulkanDevice = fixtureDimensity9400().copy(
            backends = mapOf(
                CapabilityBackend.HEXAGON to BackendProbeSnapshot(status = BackendProbeStatus.NOT_PRESENT),
                CapabilityBackend.VULKAN to BackendProbeSnapshot(
                    status = BackendProbeStatus.READY,
                    smokeOps = setOf(CapabilitySmokeOps.VULKAN_RMS_NORM_F32_64),
                    apiVersion = 1,
                    failedOps = setOf(CapabilitySmokeOps.VULKAN_MUL_MAT_VEC_Q4_K_256),
                ),
            ),
        )

        val f16LlmSpec = llmSpec.copy(
            requiredVulkanSmokeOps = setOf(CapabilitySmokeOps.VULKAN_RMS_NORM_F32_64),
            quantization = "F16",
        )
        val q4kGpuOnlySpec = llmSpec.copy(
            preferredBackends = listOf(CapabilityBackend.VULKAN),
            fallbackBackends = emptyList(),
            allowCpuFallback = false,
            requiredVulkanSmokeOps = setOf(
                CapabilitySmokeOps.VULKAN_RMS_NORM_F32_64,
                CapabilitySmokeOps.VULKAN_MUL_MAT_VEC_Q4_K_256,
            ),
        )

        // F16 model only needs RMS_NORM -> stays RECOMMENDED on Vulkan.
        val f16Verdict = CompatibilityEvaluator.evaluate(partialVulkanDevice, f16LlmSpec)
        assertVerdictInvariants(f16Verdict)
        assertEquals(CompatibilityStatus.RECOMMENDED, f16Verdict.status)
        assertEquals(CapabilityBackend.VULKAN, f16Verdict.selectedBackend)

        // Q4_K model with CPU fallback drops Vulkan and lands on CPU.
        val q4kFallbackVerdict = CompatibilityEvaluator.evaluate(partialVulkanDevice, llmSpec)
        assertVerdictInvariants(q4kFallbackVerdict)
        assertEquals(CompatibilityStatus.SUPPORTED_LIMITED, q4kFallbackVerdict.status)
        assertEquals(CapabilityBackend.CPU, q4kFallbackVerdict.selectedBackend)
        assertTrue(CompatibilityReasonCode.VULKAN_REQUIRED_SMOKE_OP_FAILED in q4kFallbackVerdict.reasonCodes)

        // Q4_K model without CPU fallback is hard-blocked UNAVAILABLE.
        val q4kBlockedVerdict = CompatibilityEvaluator.evaluate(partialVulkanDevice, q4kGpuOnlySpec)
        assertVerdictInvariants(q4kBlockedVerdict)
        assertEquals(CompatibilityStatus.UNAVAILABLE, q4kBlockedVerdict.status)
        assertTrue(CompatibilityReasonCode.VULKAN_REQUIRED_SMOKE_OP_FAILED in q4kBlockedVerdict.reasonCodes)
        assertTrue(CompatibilityReasonCode.CPU_FALLBACK_DISALLOWED in q4kBlockedVerdict.reasonCodes)
    }

    // -----------------------------------------------------------------------
    // Unknown Qualcomm v87 & anti-upward-clamp safety invariants
    // -----------------------------------------------------------------------

    @Test
    fun unknownQualcommV87RequiresBothSelectedSkelAndSmokeSuccess() {
        val handshakeWithoutSmoke = fixtureUnknownQualcommV87AfterProbe().copy(
            backends = mapOf(
                CapabilityBackend.HEXAGON to BackendProbeSnapshot(
                    status = BackendProbeStatus.READY,
                    rawArch = 87,
                    selectedSkel = 85,
                    smokeOps = emptySet(),
                    capabilitiesMask = HexagonCapabilities.ALL_CURRENT,
                ),
                CapabilityBackend.VULKAN to readyVulkan(),
            ),
        )
        val verdictNoSmoke = CompatibilityEvaluator.evaluate(handshakeWithoutSmoke, imageGenSpec)
        assertVerdictInvariants(verdictNoSmoke)
        assertEquals(CompatibilityStatus.PENDING, verdictNoSmoke.status)
        assertTrue(CompatibilityReasonCode.HEXAGON_UNKNOWN_GEN_PROBE_PENDING in verdictNoSmoke.reasonCodes)

        val handshakeZeroSkel = fixtureUnknownQualcommV87AfterProbe().copy(
            backends = mapOf(
                CapabilityBackend.HEXAGON to BackendProbeSnapshot(
                    status = BackendProbeStatus.READY,
                    rawArch = 87,
                    selectedSkel = 0,
                    smokeOps = setOf(CapabilitySmokeOps.HEXAGON_ADD_F32_64X64),
                    capabilitiesMask = HexagonCapabilities.ALL_CURRENT,
                ),
            ),
        )
        val verdictZeroSkel = CompatibilityEvaluator.evaluate(handshakeZeroSkel, imageGenSpec)
        assertVerdictInvariants(verdictZeroSkel)
        assertEquals(CompatibilityStatus.PENDING, verdictZeroSkel.status)
        assertTrue(CompatibilityReasonCode.HEXAGON_UNKNOWN_GEN_PROBE_PENDING in verdictZeroSkel.reasonCodes)
    }

    @Test
    fun corruptedUpwardClampBelowV73OrAboveRawArchIsAlwaysHardRejected() {
        val spoofedV69AsV73 = fixtureSm8475V69_12G().copy(
            backends = mapOf(
                CapabilityBackend.HEXAGON to BackendProbeSnapshot(
                    status = BackendProbeStatus.READY,
                    rawArch = 69,
                    selectedSkel = 73,
                    smokeOps = setOf(CapabilitySmokeOps.HEXAGON_ADD_F32_64X64),
                    capabilitiesMask = HexagonCapabilities.ALL_CURRENT,
                ),
            ),
        )
        val v69Verdict = CompatibilityEvaluator.evaluate(spoofedV69AsV73, imageGenSpec)
        assertVerdictInvariants(v69Verdict)
        assertEquals(CompatibilityStatus.UNAVAILABLE, v69Verdict.status)
        assertTrue(CompatibilityReasonCode.HEXAGON_ARCH_BELOW_SUPPORTED_FLOOR in v69Verdict.reasonCodes)

        val spoofedV75AsV79 = fixtureSm8650V75_12G().copy(
            backends = mapOf(
                CapabilityBackend.HEXAGON to BackendProbeSnapshot(
                    status = BackendProbeStatus.READY,
                    rawArch = 75,
                    selectedSkel = 79,
                    smokeOps = setOf(CapabilitySmokeOps.HEXAGON_ADD_F32_64X64),
                    capabilitiesMask = HexagonCapabilities.ALL_CURRENT,
                ),
            ),
        )
        val v75Verdict = CompatibilityEvaluator.evaluate(spoofedV75AsV79, imageGenSpec)
        assertVerdictInvariants(v75Verdict)
        assertEquals(CompatibilityStatus.UNAVAILABLE, v75Verdict.status)
        assertTrue(CompatibilityReasonCode.HEXAGON_SKEL_UNAVAILABLE in v75Verdict.reasonCodes)

        val negativeRawArch = fixtureSm8850V81_16G().copy(
            backends = mapOf(
                CapabilityBackend.HEXAGON to BackendProbeSnapshot(
                    status = BackendProbeStatus.READY,
                    rawArch = -1,
                    selectedSkel = 81,
                    smokeOps = setOf(CapabilitySmokeOps.HEXAGON_ADD_F32_64X64),
                    capabilitiesMask = HexagonCapabilities.ALL_CURRENT,
                ),
            ),
        )
        val negVerdict = CompatibilityEvaluator.evaluate(negativeRawArch, imageGenSpec)
        assertVerdictInvariants(negVerdict)
        assertEquals(CompatibilityStatus.UNAVAILABLE, negVerdict.status)
        assertTrue(CompatibilityReasonCode.HEXAGON_ARCH_BELOW_SUPPORTED_FLOOR in negVerdict.reasonCodes)
    }

    @Test
    fun legacyArmv80BlocksCpuImageGenEvenWhenSdkIsSatisfied() {
        val armv80Android10 = fixtureLegacyArmv80Android9().copy(sdkInt = 29)
        val cpuCapableImageGen = imageGenSpec.copy(
            fallbackBackends = listOf(CapabilityBackend.CPU),
            allowCpuFallback = true,
        )
        val verdict = CompatibilityEvaluator.evaluate(armv80Android10, cpuCapableImageGen)
        assertVerdictInvariants(verdict)
        assertEquals(CompatibilityStatus.UNAVAILABLE, verdict.status)
        assertTrue(CompatibilityReasonCode.CPU_ISA_FEATURES_MISSING in verdict.reasonCodes)

        val unknownCpuIsaAndroid10 = armv80Android10.copy(cpuIsaFeatures = null)
        val unknownVerdict = CompatibilityEvaluator.evaluate(unknownCpuIsaAndroid10, cpuCapableImageGen)
        assertVerdictInvariants(unknownVerdict)
        assertEquals(CompatibilityStatus.PENDING, unknownVerdict.status)
        assertTrue(CompatibilityReasonCode.CPU_ISA_UNKNOWN in unknownVerdict.reasonCodes)
    }

    @Test
    fun hardPlatformGatesUnsupportedAbiAndMissingHexagonCapabilityAndVmem() {
        val x86Device = fixtureSm8850V81_16G().copy(abi = "x86_64")
        val abiVerdict = CompatibilityEvaluator.evaluate(x86Device, llmSpec)
        assertVerdictInvariants(abiVerdict)
        assertEquals(CompatibilityStatus.UNAVAILABLE, abiVerdict.status)
        assertTrue(CompatibilityReasonCode.UNSUPPORTED_ABI in abiVerdict.reasonCodes)

        val missingCapsDevice = fixtureSm8850V81_16G().copy(
            backends = mapOf(
                CapabilityBackend.HEXAGON to readyHexagon(rawArch = 81).copy(
                    capabilitiesMask = HexagonCapabilities.ROWNORM, // missing MOE_MAP_SLOTS
                ),
            ),
        )
        val npuOnlyMoe = moeSpec.copy(fallbackBackends = emptyList(), allowCpuFallback = false)
        val capVerdict = CompatibilityEvaluator.evaluate(missingCapsDevice, npuOnlyMoe)
        assertVerdictInvariants(capVerdict)
        assertEquals(CompatibilityStatus.UNAVAILABLE, capVerdict.status)
        assertTrue(CompatibilityReasonCode.HEXAGON_CAPABILITY_MISSING in capVerdict.reasonCodes)

        val highVmemOnlySpec = imageGenSpec.copy(minVmemTier = CapabilityVmemTier.HIGH)
        val v75Verdict = CompatibilityEvaluator.evaluate(fixtureSm8650V75_12G(), highVmemOnlySpec)
        assertVerdictInvariants(v75Verdict)
        assertEquals(CompatibilityStatus.UNAVAILABLE, v75Verdict.status)
        assertTrue(CompatibilityReasonCode.HEXAGON_VMEM_BELOW_MIN in v75Verdict.reasonCodes)
    }

    @Test
    fun liveEvaluationContextAppliesEphemeralRamThermalAndQuarantineWithoutMutation() {
        val flagship = fixtureSm8850V81_16G()
        val ramAwareMoe = moeSpec.copy(minAvailableRamBytes = 6L * 1024L * 1024L * 1024L)

        val healthy = CompatibilityEvaluator.evaluate(flagship, ramAwareMoe, LiveEvaluationContext.NONE)
        assertEquals(CompatibilityStatus.RECOMMENDED, healthy.status)
        assertEquals(CapabilityBackend.HEXAGON, healthy.selectedBackend)

        // Low live available RAM triggers soft NOT_RECOMMENDED with overrideAllowed=true.
        val lowLiveRam = CompatibilityEvaluator.evaluate(
            flagship,
            ramAwareMoe,
            LiveEvaluationContext(availableRamBytes = 3L * 1024L * 1024L * 1024L),
        )
        assertVerdictInvariants(lowLiveRam)
        assertEquals(CompatibilityStatus.NOT_RECOMMENDED, lowLiveRam.status)
        assertTrue(CompatibilityReasonCode.LIVE_AVAILABLE_RAM_LOW in lowLiveRam.reasonCodes)

        // Session quarantine on Hexagon falls back cleanly to Vulkan without mutating profile.
        val quarantined = CompatibilityEvaluator.evaluate(
            flagship,
            ramAwareMoe,
            LiveEvaluationContext(
                quarantinedBackends = setOf(CapabilityBackend.HEXAGON),
                thermalThrottled = true,
            ),
        )
        assertVerdictInvariants(quarantined)
        assertEquals(CompatibilityStatus.SUPPORTED_LIMITED, quarantined.status)
        assertEquals(CapabilityBackend.VULKAN, quarantined.selectedBackend)
        assertTrue(CompatibilityReasonCode.PREFERRED_BACKEND_QUARANTINED in quarantined.reasonCodes)
        assertTrue(CompatibilityReasonCode.USING_FALLBACK_BACKEND in quarantined.reasonCodes)
        assertTrue(CompatibilityReasonCode.THERMAL_THROTTLED in quarantined.reasonCodes)

        // Determinism check: original profile remains untouched.
        assertEquals(healthy, CompatibilityEvaluator.evaluate(flagship, ramAwareMoe, LiveEvaluationContext.NONE))
    }

    // -----------------------------------------------------------------------
    // LocalGgufCapabilityHints merge rules & forward compatibility
    // -----------------------------------------------------------------------

    @Test
    fun mergeCatalogAndLocalGgufSpecEnforcesPrecedenceAndSafetyTightening() {
        val merged = mergeCatalogAndLocalGgufSpec(
            catalog = llmSpec.copy(
                minRamTier = RamTier.RAM_8G,
                recommendedRamTier = RamTier.RAM_8G,
                maxContextTokens = 131_072,
                quantization = "Q4_K_M",
                architectureFamily = "llama",
                unknownFields = mapOf("catalog_only" to "v1", "shared_key" to "catalog"),
            ),
            localHints = LocalGgufCapabilityHints(
                fileSizeBytes = 16_000_000_000L,
                quantization = "Q8_0",
                isMoe = true,
                maxContextTokens = 32_768,
                architectureFamily = "qwen3moe",
                unknownFields = mapOf("shared_key" to "local", "future_gguf_kv" to "enabled"),
            ),
        )

        // Category upgrades LLM -> MOE; RAM tightens from 16 GB MoE file size; context takes min.
        assertEquals(ModelCategory.MOE, merged.category)
        assertEquals(RamTier.RAM_12G, merged.minRamTier)
        assertEquals(RamTier.RAM_16G, merged.recommendedRamTier)
        assertTrue(merged.hyperOsDmabufSensitive)
        assertEquals(32_768, merged.maxContextTokens)
        assertEquals("Q8_0", merged.quantization)
        assertEquals("qwen3moe", merged.architectureFamily)
        assertEquals(16_000_000_000L, merged.modelSizeBytes)

        // Switching quantization to Q8_0 drops Q4_K smoke requirement while keeping RMS_NORM.
        assertTrue(CapabilitySmokeOps.VULKAN_RMS_NORM_F32_64 in merged.requiredVulkanSmokeOps)
        assertFalse(CapabilitySmokeOps.VULKAN_MUL_MAT_VEC_Q4_K_256 in merged.requiredVulkanSmokeOps)

        // Unknown fields merge with local precedence and preserve catalog-only keys.
        assertEquals("v1", merged.unknownFields["catalog_only"])
        assertEquals("local", merged.unknownFields["shared_key"])
        assertEquals("enabled", merged.unknownFields["future_gguf_kv"])
    }

    @Test
    fun mergeLocalOnlyGgufSynthesizesSafeDefaultsWithoutCatalog() {
        val standardLocal = mergeCatalogAndLocalGgufSpec(
            catalog = null,
            localHints = LocalGgufCapabilityHints(
                fileSizeBytes = 4_500_000_000L,
                quantization = "Q4_K_M",
                isMoe = false,
                maxContextTokens = 65_536,
                architectureFamily = "future_arch_v9",
                unknownFields = mapOf("custom.kv" to "42"),
            ),
        )
        assertEquals(ModelCategory.LLM, standardLocal.category)
        assertEquals(listOf(CapabilityBackend.VULKAN), standardLocal.preferredBackends)
        assertEquals(listOf(CapabilityBackend.CPU), standardLocal.fallbackBackends)
        assertTrue(standardLocal.allowCpuFallback)
        assertEquals(RamTier.RAM_8G, standardLocal.minRamTier)
        assertEquals(RamTier.RAM_12G, standardLocal.recommendedRamTier)
        assertEquals(
            setOf(
                CapabilitySmokeOps.VULKAN_RMS_NORM_F32_64,
                CapabilitySmokeOps.VULKAN_MUL_MAT_VEC_Q4_K_256,
            ),
            standardLocal.requiredVulkanSmokeOps,
        )
        assertEquals("future_arch_v9", standardLocal.architectureFamily)

        // Evaluates cleanly on Dimensity 9400 as RECOMMENDED on Vulkan.
        val dimensityVerdict = CompatibilityEvaluator.evaluate(fixtureDimensity9400(), standardLocal)
        assertVerdictInvariants(dimensityVerdict)
        assertEquals(CompatibilityStatus.RECOMMENDED, dimensityVerdict.status)
        assertEquals(CapabilityBackend.VULKAN, dimensityVerdict.selectedBackend)

        // Hexagon-tiled local weights disallow CPU fallback and require Hexagon >= v73.
        val tiledLocal = mergeCatalogAndLocalGgufSpec(
            catalog = null,
            localHints = LocalGgufCapabilityHints(
                fileSizeBytes = 16_000_000_000L,
                isMoe = true,
                hasHexagonTiledWeights = true,
            ),
        )
        assertEquals(ModelCategory.MOE, tiledLocal.category)
        assertEquals(listOf(CapabilityBackend.HEXAGON), tiledLocal.preferredBackends)
        assertFalse(tiledLocal.allowCpuFallback)
        val tiledOnDimensity = CompatibilityEvaluator.evaluate(fixtureDimensity9400(), tiledLocal)
        assertEquals(CompatibilityStatus.UNAVAILABLE, tiledOnDimensity.status)
        assertTrue(CompatibilityReasonCode.CPU_FALLBACK_DISALLOWED in tiledOnDimensity.reasonCodes)

        // Local VLM with vision projector does not clobber catalog VLM/IMAGE_GEN/TTS categories.
        val localVlm = mergeCatalogAndLocalGgufSpec(
            catalog = null,
            localHints = LocalGgufCapabilityHints(hasVisionProjector = true, fileSizeBytes = 5_000_000_000L),
        )
        assertEquals(ModelCategory.VLM, localVlm.category)
        val mergedImageGen = mergeCatalogAndLocalGgufSpec(
            catalog = imageGenSpec,
            localHints = LocalGgufCapabilityHints(isMoe = true, fileSizeBytes = 6_000_000_000L),
        )
        assertEquals(ModelCategory.IMAGE_GEN, mergedImageGen.category)
    }

    @Test
    fun forwardCompatibilityPreservesUnknownEnumsWireKeysAndOverflowSafeSizes() {
        assertEquals(ModelCategory.UNKNOWN, ModelCategory.fromWire("FUTURE_WORLD_MODEL"))
        assertEquals(CapabilityBackend.UNKNOWN, CapabilityBackend.fromWire("OPENCL_NEXT"))
        assertEquals(BackendProbeStatus.UNKNOWN, BackendProbeStatus.fromWire("WARMING_UP"))
        assertEquals(CapabilityVmemTier.UNKNOWN, CapabilityVmemTier.fromWire("ULTRA_HIGH_V9"))
        assertEquals(OemQuirk.UNKNOWN, OemQuirk.fromWire("FUTURE_OEM_QUOTA"))

        val parsed = DeviceCapabilitySnapshot.fromWireMap(
            mapOf(
                "schema_version" to 2,
                "source" to "PROBED",
                "status" to "READY",
                "sdk_int" to 36,
                "abi" to "arm64-v8a",
                "soc_model" to "SM8850",
                "ram_bytes" to 16_000_000_000L,
                "shipped_skels" to listOf(73, 75, 79, 81, 85),
                "oem_quirks" to listOf("HYPEROS_DMABUF_1536M_CAP", "NEW_OEM_FLAG"),
                "future_field" to "keep_me",
                "backends" to mapOf(
                    "HEXAGON" to mapOf(
                        "status" to "READY",
                        "raw_arch" to 81,
                        "selected_skel" to 81,
                        "n_hvx" to 6,
                        "capabilities_mask" to HexagonCapabilities.ALL_CURRENT,
                        "smoke_ops" to listOf(CapabilitySmokeOps.HEXAGON_ADD_F32_64X64),
                    ),
                    "FUTURE_NPU" to mapOf("status" to "READY"),
                ),
            ),
        )
        assertEquals(2, parsed.schemaVersion)
        assertEquals(RamTier.RAM_16G, parsed.ramTier)
        assertTrue(parsed.isHyperOsDmabufRiskDevice)
        assertEquals("keep_me", parsed.unknownFields["future_field"])
        assertEquals(1, parsed.backends.size)
        assertEquals(BackendProbeStatus.READY, parsed.backends[CapabilityBackend.HEXAGON]?.status)

        // Unknown backend in spec falls through cleanly to known fallback without crashing.
        val futureBackendSpec = llmSpec.copy(
            preferredBackends = listOf(CapabilityBackend.UNKNOWN, CapabilityBackend.HEXAGON),
        )
        val verdict = CompatibilityEvaluator.evaluate(parsed, futureBackendSpec)
        assertVerdictInvariants(verdict)
        assertEquals(CompatibilityStatus.RECOMMENDED, verdict.status)
        assertEquals(CapabilityBackend.HEXAGON, verdict.selectedBackend)

        // Overflow-safe extreme file size saturates cleanly to RAM_24G_PLUS.
        val hugeSpec = mergeCatalogAndLocalGgufSpec(
            catalog = null,
            localHints = LocalGgufCapabilityHints(
                fileSizeBytes = Long.MAX_VALUE,
                quantization = "IQ1_FUTURE",
                maxContextTokens = -1,
            ),
        )
        assertEquals(RamTier.RAM_24G_PLUS, hugeSpec.minRamTier)
        assertNull(hugeSpec.maxContextTokens)
        assertEquals("IQ1_FUTURE", hugeSpec.quantization)
    }

    @Test
    fun pendingTier1ProbesAndUnknownRamAndBoundaryInputsStayConservative() {
        // Known Qualcomm with incomplete Tier 1 probe stays PENDING (never falsely falls back to CPU).
        val unprobedSnapdragon = fixtureSm8850V81_16G().copy(
            source = "STATIC",
            status = BackendProbeStatus.UNKNOWN,
            backends = emptyMap(),
        )
        val pendingVerdict = CompatibilityEvaluator.evaluate(unprobedSnapdragon, llmSpec)
        assertVerdictInvariants(pendingVerdict)
        assertEquals(CompatibilityStatus.PENDING, pendingVerdict.status)
        assertTrue(CompatibilityReasonCode.BACKEND_PROBE_PENDING in pendingVerdict.reasonCodes)

        // Vulkan READY without running a required smoke op stays PENDING rather than false-green.
        val unverifiedOpDevice = fixtureDimensity9400().copy(
            backends = mapOf(
                CapabilityBackend.HEXAGON to BackendProbeSnapshot(status = BackendProbeStatus.NOT_PRESENT),
                CapabilityBackend.VULKAN to BackendProbeSnapshot(
                    status = BackendProbeStatus.READY,
                    smokeOps = setOf(CapabilitySmokeOps.VULKAN_RMS_NORM_F32_64),
                    failedOps = emptySet(),
                ),
            ),
        )
        val unverifiedVerdict = CompatibilityEvaluator.evaluate(unverifiedOpDevice, llmSpec)
        assertVerdictInvariants(unverifiedVerdict)
        assertEquals(CompatibilityStatus.PENDING, unverifiedVerdict.status)
        assertTrue(CompatibilityReasonCode.VULKAN_SMOKE_OP_UNVERIFIED in unverifiedVerdict.reasonCodes)

        // Unknown / negative RAM bytes produce soft warnings (never silently treated as < 6 GB hard block).
        val unknownRamDevice = fixtureSm8850V81_16G().copy(ramBytes = -1L)
        assertEquals(RamTier.UNKNOWN, unknownRamDevice.ramTier)
        val unknownRamLlm = CompatibilityEvaluator.evaluate(unknownRamDevice, llmSpec)
        assertVerdictInvariants(unknownRamLlm)
        assertEquals(CompatibilityStatus.SUPPORTED_LIMITED, unknownRamLlm.status)
        assertTrue(CompatibilityReasonCode.RAM_TIER_UNKNOWN in unknownRamLlm.reasonCodes)

        val unknownRamMoe = CompatibilityEvaluator.evaluate(unknownRamDevice, moeSpec)
        assertVerdictInvariants(unknownRamMoe)
        assertEquals(CompatibilityStatus.NOT_RECOMMENDED, unknownRamMoe.status)
        assertTrue(CompatibilityReasonCode.RAM_TIER_UNKNOWN in unknownRamMoe.reasonCodes)

        // Empty candidate list returns UNAVAILABLE with NO_CANDIDATE_BACKEND.
        val emptyBackendsSpec = llmSpec.copy(
            preferredBackends = emptyList(),
            fallbackBackends = emptyList(),
            allowCpuFallback = false,
        )
        val emptyVerdict = CompatibilityEvaluator.evaluate(fixtureSm8850V81_16G(), emptyBackendsSpec)
        assertVerdictInvariants(emptyVerdict)
        assertEquals(CompatibilityStatus.UNAVAILABLE, emptyVerdict.status)
        assertTrue(CompatibilityReasonCode.NO_CANDIDATE_BACKEND in emptyVerdict.reasonCodes)

        // Safe context caps derive from RamTier.longContextCapForMb bounded by spec.maxContextTokens.
        val ctx8g = CompatibilityEvaluator.evaluate(fixtureSm8550V73_8G(), llmSpec).safeMaxContextTokens
        val ctx16g = CompatibilityEvaluator.evaluate(fixtureSm8850V81_16G(), moeSpec).safeMaxContextTokens
        val ctxImg = CompatibilityEvaluator.evaluate(fixtureSm8850V81_16G(), imageGenSpec).safeMaxContextTokens
        assertEquals(32_768, ctx8g)
        assertEquals(262_144, ctx16g)
        assertNull(ctxImg)
    }

    // -----------------------------------------------------------------------
    // Built-in source static guards for capability/ package
    // -----------------------------------------------------------------------

    @Test
    fun capabilityPackageHasZeroModelIdPrefixBranchingAndZeroDuplicateRamThresholds() {
        val mainDir = listOf(
            File("src/main/java/com/mobiinfer/demo/capability"),
            File("app/src/main/java/com/mobiinfer/demo/capability"),
            File("Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/capability"),
        ).firstOrNull { it.isDirectory }
            ?: error("Unable to locate capability/ source directory from ${File(".").absolutePath}")

        val ktFiles = mainDir.listFiles { f -> f.isFile && f.extension == "kt" }?.sortedBy { it.name }.orEmpty()
        assertTrue("Expected capability Kotlin source files in ${mainDir.absolutePath}", ktFiles.size >= 3)

        val forbiddenModelIdPatterns = listOf(
            Regex("""\b(?:model\.)?id\s*\.\s*(?:startsWith|contains|equals|matches)\s*\("""),
            Regex("""\.(?:startsWith|contains)\s*\(\s*"(?:qwen|moss|sd-|stable-diffusion|minicpm|deepseek|voxcpm|wan|krea)""", RegexOption.IGNORE_CASE),
        )
        val forbiddenRamThresholdPatterns = listOf(
            Regex("""\b(?:7_000_000_000|9_000_000_000|11_000_000_000|14_000_000_000|20_000_000_000)L?\b"""),
            Regex("""\b(?:6_500_000_000|9_500_000_000|13_000_000_000|18_500_000_000)L?\b"""),
            Regex("""\b14e9\b""", RegexOption.IGNORE_CASE),
            Regex("""\b(?:14L?|13\.0|18\.5|6\.5|9\.5)\s*\*\s*(?:1024|kGiB|GIB)""", RegexOption.IGNORE_CASE),
        )
        val forbiddenAndroidImports = Regex("""^\s*import\s+android\.""", RegexOption.MULTILINE)

        ktFiles.forEach { file ->
            val rawText = file.readText(Charsets.UTF_8)
            val codeOnly = stripComments(rawText)

            forbiddenModelIdPatterns.forEach { pattern ->
                assertFalse(
                    "${file.name} must not branch on model ID prefixes/substrings (matched ${pattern.pattern})",
                    pattern.containsMatchIn(codeOnly),
                )
            }
            forbiddenRamThresholdPatterns.forEach { pattern ->
                assertFalse(
                    "${file.name} must not duplicate RAM tier thresholds (matched ${pattern.pattern}); use RamTier",
                    pattern.containsMatchIn(codeOnly),
                )
            }
            assertFalse(
                "${file.name} must remain pure Kotlin without android.* imports",
                forbiddenAndroidImports.containsMatchIn(codeOnly),
            )
        }
    }

    private fun stripComments(source: String): String =
        source
            .replace(Regex("/\\*.*?\\*/", setOf(RegexOption.DOT_MATCHES_ALL)), "")
            .replace(Regex("//.*"), "")
}
