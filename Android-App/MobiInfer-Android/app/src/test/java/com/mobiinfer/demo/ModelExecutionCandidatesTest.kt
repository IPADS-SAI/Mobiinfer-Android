package com.mobiinfer.demo

import com.mobiinfer.demo.capability.CapabilityBackend
import com.mobiinfer.demo.capability.CompatibilityReasonCode
import com.mobiinfer.demo.capability.CompatibilityStatus
import com.mobiinfer.demo.model.StandardGgufPackage
import com.mobiinfer.demo.model.definitions.PORTABLE_DEFAULT_ID
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Test

class ModelExecutionCandidatesTest {
    private val quarantine = RuntimeBackendQuarantine()
    private val qwen = requireNotNull(ModelInfo.findModelFor(PORTABLE_DEFAULT_ID, RuntimeBackend.GPU_VULKAN))
    private val tiled = ModelInfo.ALL_KNOWN_MODELS.first { it.standardVariant != null }
    private val device = DeviceCapabilityProfile(
        cacheFingerprint = "test", sdkInt = 35, abi = "arm64-v8a", socModel = "", ramBytes = 16_000_000_000L,
        shippedSkels = listOf(79),
    ).withBackends(mapOf(
        ProbeBackend.HEXAGON to BackendCapability(
            status = CapabilityStatus.READY, rawArch = 79, selectedSkel = 79, nHvx = 2,
            smokeOps = listOf("ADD_F32_64x64"),
        ),
        ProbeBackend.VULKAN to BackendCapability(
            status = CapabilityStatus.READY, apiVersion = 1,
            smokeOps = listOf("RMS_NORM_F32_64", "MUL_MAT_VEC_Q4_K_256"),
        ),
    ))
    private val gpu = RuntimeCapabilities(
        device, CapabilityProbePolicy.ALL, RuntimeBackend.GPU_VULKAN, false, false, setOf(79), false,
    )
    private val npu = gpu.copy(activeBackend = RuntimeBackend.NPU_HEXAGON)

    private fun admitted(model: ModelInfo, runtime: RuntimeCapabilities) =
        ModelExecutionCandidates.evaluate(model, runtime, true, 35, "arm64-v8a", quarantine)
            .mapNotNull { it.selectedBackend }

    private fun choose(model: ModelInfo, runtime: RuntimeCapabilities, probed: Boolean = true) =
        ModelExecutionCandidates.choose(model, runtime, probed, 35, "arm64-v8a", quarantine)

    private fun plan(model: ModelInfo, runtime: RuntimeCapabilities) =
        ModelExecutionCandidates.plan(model, runtime, true, 35, "arm64-v8a", quarantine)

    @Test fun oneQwen3Vl4bPackageHasMultipleExecutionTargetsInStableOrder() {
        assertEquals("qwen3-vl-4b-instruct", qwen.id)
        val cpu = qwen.resolvedForBackend(RuntimeBackend.CPU)
        assertSame(cpu.weights, qwen.weights)
        assertTrue(RuntimeModelCompatibility.sameWeights(cpu, qwen))
        assertEquals(listOf(CapabilityBackend.VULKAN, CapabilityBackend.CPU), admitted(qwen, gpu))
        assertEquals(CapabilityBackend.VULKAN, choose(cpu, gpu).selectedBackend)
        assertEquals(listOf(CapabilityBackend.HEXAGON, CapabilityBackend.VULKAN, CapabilityBackend.CPU),
            admitted(qwen, npu))
        assertEquals(listOf(CapabilityBackend.CPU), admitted(qwen, gpu.copy(activeBackend = RuntimeBackend.CPU)))
    }

    @Test fun sameGgufRetriesOnlyAdmittedBackendWithoutChangingTheNextLoad() = runBlocking {
        val original = plan(qwen, gpu)
        val attempted = mutableListOf<Int>()
        val selected = ModelLoadFallback.run(
            plan = original,
            release = {
                assertEquals(listOf(1), attempted)
                true
            },
            stillAdmitted = { it in plan(qwen, gpu).admitted },
            onRetry = { _, _ -> },
        ) {
            attempted += original.nativeLoadCode(backend)
            assertSame(qwen.weights, qwen.variant.byBackend[backend])
            if (backend == RuntimeBackend.GPU_VULKAN) {
                loadedOn = backend
                throw NativeLoadException(AppError.LoadStage.PREPARE, 1, "VK_ERROR_OUT_OF_DEVICE_MEMORY")
            }
        }
        assertEquals(listOf(1, 0), attempted)
        assertEquals(RuntimeBackend.CPU, selected)
        assertEquals(CapabilityBackend.VULKAN, plan(qwen, gpu).verdict.selectedBackend)
        val shardsOnly = plan(tiled, npu)
        assertEquals(listOf(RuntimeBackend.NPU_HEXAGON), shardsOnly.admitted)
        assertTrue(runCatching { shardsOnly.nativeLoadCode(RuntimeBackend.CPU) }.isFailure)
    }

    @Test fun disabledFailedAndQuarantinedBackendsAreNeverProposed() {
        val disabled = gpu.copy(enabledMask = CapabilityProbePolicy.HTP)
        val failed = gpu.withLatestProfile(device.withBackends(mapOf(
            ProbeBackend.VULKAN to BackendCapability(status = CapabilityStatus.FAILED),
        )))
        for (runtime in listOf(disabled, failed)) {
            assertEquals(listOf(CapabilityBackend.CPU), admitted(qwen, runtime))
            assertEquals(CapabilityBackend.CPU, choose(qwen, runtime).selectedBackend)
        }
        quarantine.quarantine(RuntimeBackendQuarantine.Backend.HEXAGON, "test")
        assertEquals(CapabilityBackend.VULKAN, choose(qwen, npu).selectedBackend)
        quarantine.quarantine(RuntimeBackendQuarantine.Backend.VULKAN, "test")
        val fallback = choose(qwen, npu)
        assertEquals(CapabilityBackend.CPU, fallback.selectedBackend)
        assertTrue(CompatibilityReasonCode.PREFERRED_BACKEND_QUARANTINED in fallback.reasonCodes)
        assertTrue(CompatibilityReasonCode.USING_FALLBACK_BACKEND in fallback.reasonCodes)
        assertEquals(RuntimeBackend.NPU_HEXAGON, npu.activeBackend)
    }

    @Test fun hexagonLoadCanOnlyFallBackToAnAdmittedVulkanTargetFromTheSamePlan() {
        val normal = plan(qwen, npu)
        assertEquals(2, normal.nativeLoadCode(RuntimeBackend.NPU_HEXAGON))
        val masked = npu.copy(enabledMask = CapabilityProbePolicy.HTP)
        assertEquals(3, plan(qwen, masked).nativeLoadCode(RuntimeBackend.NPU_HEXAGON))
        val revoked = npu.withLatestProfile(device.withBackends(device.backends + (
            ProbeBackend.VULKAN to BackendCapability(status = CapabilityStatus.FAILED)
        )))
        assertEquals(3, plan(qwen, revoked).nativeLoadCode(RuntimeBackend.NPU_HEXAGON))
        quarantine.quarantine(RuntimeBackendQuarantine.Backend.VULKAN, "test")
        val isolated = plan(qwen, npu)
        assertEquals(CapabilityBackend.HEXAGON, isolated.verdict.selectedBackend)
        assertEquals(3, isolated.nativeLoadCode(RuntimeBackend.NPU_HEXAGON))
        assertEquals(0, plan(qwen, gpu).nativeLoadCode(RuntimeBackend.CPU))
        quarantine.clearAll()
        assertEquals(1, plan(qwen, gpu).nativeLoadCode(RuntimeBackend.GPU_VULKAN))
        assertEquals(2, plan(qwen, npu).nativeLoadCode(RuntimeBackend.NPU_HEXAGON))
    }

    @Test fun duplexModelsKeepAllOmniResourcesAndRequireHexagonEvenOnDualBackendDevices() {
        val omni = ModelInfo.ALL_KNOWN_MODELS.filter { it.supportsDuplex }
        assertTrue(omni.isNotEmpty())
        for (model in omni) {
            assertTrue(model.isOmni)
            assertNotNull(model.audioFileName)
            assertNotNull(model.ttsFileName)
            assertNotNull(model.mmprojFileName)
            assertNotNull(model.projectorFileName)
            assertNotNull(model.token2wavDir)
            assertEquals(listOf(CapabilityBackend.HEXAGON), admitted(model, npu))
            assertEquals(3, plan(model, npu).nativeLoadCode(RuntimeBackend.NPU_HEXAGON))
            assertTrue(admitted(model, gpu).isEmpty())
            assertTrue(admitted(model, gpu.copy(activeBackend = RuntimeBackend.CPU)).isEmpty())
        }
    }

    @Test fun localImportsKeepTheirActivationButOnlyAllowDeclaredAndAdmittedNativeFallbacks() {
        val local = localModelInfo(
            "local-qwen", "Local model", "local.gguf", "local.gguf", 2_497_281_664L, quant = "Q4_K_M",
        )
        assertEquals(listOf(CapabilityBackend.HEXAGON), admitted(local, npu))
        assertEquals(2, plan(local, npu).nativeLoadCode(RuntimeBackend.NPU_HEXAGON))
        val restricted = (local.weights as StandardGgufPackage).copy(
            backends = setOf(RuntimeBackend.NPU_HEXAGON, RuntimeBackend.CPU),
        )
        val withoutGpu = local.copy(variant = local.variant.copy(packages = listOf(restricted)))
        assertEquals(3, plan(withoutGpu, npu).nativeLoadCode(RuntimeBackend.NPU_HEXAGON))
        quarantine.quarantine(RuntimeBackendQuarantine.Backend.VULKAN, "test")
        assertEquals(3, plan(local, npu).nativeLoadCode(RuntimeBackend.NPU_HEXAGON))
        quarantine.quarantine(RuntimeBackendQuarantine.Backend.HEXAGON, "test")
        assertNull(choose(local, npu).selectedBackend)
    }

    @Test fun aTiledBundleAndItsStandardSiblingNeverShareAnExecutionPlan() {
        val standard = tiled.resolvedForBackend(RuntimeBackend.GPU_VULKAN)
        val both = npu.withInstalledWeights { true }
        assertEquals(listOf(CapabilityBackend.HEXAGON), admitted(tiled, both))
        assertTrue(CompatibilityReasonCode.WEIGHT_VARIANT_MISMATCH in choose(standard, both).reasonCodes)
        assertTrue(admitted(tiled, gpu).isEmpty())
        val standardOnly = npu.withInstalledWeights { it.expertsDirectory == null }
        assertEquals(listOf(CapabilityBackend.VULKAN, CapabilityBackend.CPU), admitted(standard, standardOnly))
        assertTrue(admitted(tiled, standardOnly).isEmpty())
        quarantine.quarantine(RuntimeBackendQuarantine.Backend.HEXAGON, "test")
        assertTrue(admitted(tiled, both).isEmpty())
    }

    @Test fun startupAndGlobalAdmissionGatesApplyToAllCandidates() {
        assertEquals(CompatibilityStatus.PENDING, choose(qwen, gpu, probed = false).status)
        val unsupported = gpu.copy(profile = device.copy(abi = "armeabi-v7a"))
        assertTrue(admitted(qwen, unsupported).isEmpty())
        assertTrue(choose(qwen, unsupported).hardBlocked)
        val local = qwen.copy(localRelativePath = "local.gguf")
        assertEquals(listOf(CapabilityBackend.VULKAN), admitted(local, gpu))
    }
}
