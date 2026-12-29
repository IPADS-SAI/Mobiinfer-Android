package com.mobiinfer.demo.capability

import com.mobiinfer.demo.BackendCapability
import com.mobiinfer.demo.CapabilityProbePolicy
import com.mobiinfer.demo.CapabilityStatus
import com.mobiinfer.demo.DeviceCapabilityProfile
import com.mobiinfer.demo.ProbeBackend
import com.mobiinfer.demo.VmemTier
import org.junit.Assert.*
import org.junit.Test

/** Keep model eligibility aligned with the registry and the ImageGen VMEM budget. */
class CapabilityProbeCompatibilityTest {
    private val htp = CapabilityBackend.HEXAGON
    private val gpu = CapabilityBackend.VULKAN
    private val htpOnly = ModelCapabilitySpec(
        category = ModelCategory.LLM, preferredBackends = listOf(htp), allowCpuFallback = false,
    )
    private val gpuOnly = htpOnly.copy(
        preferredBackends = listOf(gpu),
        requiredVulkanSmokeOps = setOf("RMS_NORM_F32_64", "MUL_MAT_VEC_Q4_K_256"),
    )
    private val both = gpuOnly.copy(preferredBackends = listOf(htp), fallbackBackends = listOf(gpu))
    private val hexReady = BackendProbeSnapshot(
        status = BackendProbeStatus.READY, rawArch = 79, selectedSkel = 79,
        nHvx = 2, smokeOps = setOf("ADD_F32_64x64"),
    )
    private val gpuReady = BackendProbeSnapshot(
        status = BackendProbeStatus.READY, apiVersion = 1, smokeOps = gpuOnly.requiredVulkanSmokeOps,
    )

    private fun snapshot(
        hex: BackendProbeSnapshot = hexReady,
        vk: BackendProbeSnapshot = gpuReady,
        gb: Long = 16,
    ) = DeviceCapabilitySnapshot(
        schemaVersion = DeviceCapabilityProfile.SCHEMA_VERSION, source = "PROBED",
        status = BackendProbeStatus.READY, sdkInt = 35, abi = "arm64-v8a",
        ramBytes = gb * 1_000_000_000L, shippedSkels = listOf(73, 75, 79, 81, 85),
        backends = mapOf(htp to hex, gpu to vk),
    )

    private fun registry(profile: DeviceCapabilitySnapshot) = DeviceCapabilityProfile(
        source = profile.source, status = CapabilityStatus.valueOf(profile.status.name),
        cacheFingerprint = "this-device", sdkInt = profile.sdkInt, abi = profile.abi, socModel = "",
        ramBytes = profile.ramBytes, shippedSkels = profile.shippedSkels,
        backends = profile.backends.map { (backend, probe) ->
            ProbeBackend.valueOf(backend.name) to BackendCapability(
                status = CapabilityStatus.valueOf(probe.status.name), reasonCode = probe.reasonCode,
                smokeOps = probe.smokeOps.toList(), failedOps = probe.failedOps.toList(),
                rawArch = probe.rawArch, selectedSkel = probe.selectedSkel,
                nHvx = probe.nHvx, apiVersion = probe.apiVersion,
            )
        }.toMap(),
    )

    @Test fun malformedHtpResultsCannotEnableTiledWeights() {
        val scenarios = listOf(
            snapshot(), snapshot(hexReady.copy(rawArch = 0)),
            snapshot(hexReady.copy(rawArch = 87, selectedSkel = 86)),
            snapshot(hexReady.copy(nHvx = 0)), snapshot(hexReady.copy(smokeOps = setOf("OTHER"))),
            snapshot(hexReady.copy(reasonCode = "bad")), snapshot().copy(source = "STATIC"),
            snapshot(hexReady.copy(status = BackendProbeStatus.FAILED, reasonCode = "probe_exception")),
            snapshot().copy(shippedSkels = listOf(73, 75)),
        )
        for ((index, device) in scenarios.withIndex()) {
            val allowed = CapabilityProbePolicy.ready(registry(device), ProbeBackend.HEXAGON)
            val verdict = CompatibilityEvaluator.evaluate(device, htpOnly)
            assertEquals(device.toString(), index == 0, allowed)
            assertEquals(device.toString(), allowed, verdict.selectedBackend == htp)
        }
    }

    @Test fun vulkanNeedsAnApiAndBothRequestedSmokeOps() {
        for (vk in listOf(gpuReady, gpuReady.copy(apiVersion = 0), gpuReady.copy(smokeOps = emptySet()))) {
            val device = snapshot(vk = vk)
            val allowed = CapabilityProbePolicy.ready(registry(device), ProbeBackend.VULKAN)
            assertEquals(vk == gpuReady, allowed)
            assertEquals(allowed, CompatibilityEvaluator.evaluate(device, gpuOnly).selectedBackend == gpu)
        }
    }

    @Test fun aPendingOrFailedProbeDoesNotDisableAnIndependentlyVerifiedBackend() {
        for (status in listOf(BackendProbeStatus.PENDING, BackendProbeStatus.FAILED)) {
            val device = snapshot(BackendProbeSnapshot(status = status, reasonCode = "timeout"))
            assertEquals(CapabilityProbePolicy.VULKAN, CapabilityProbePolicy.readyMask(registry(device)))
            assertEquals(gpu, CompatibilityEvaluator.evaluate(device, both).selectedBackend)
            assertFalse(CapabilityProbePolicy.unsupportedHtp(registry(device)))
            val verdict = CompatibilityEvaluator.evaluate(device, htpOnly)
            assertNull(verdict.selectedBackend)
            assertFalse(verdict.overrideAllowed)
            assertEquals(CompatibilityStatus.PENDING, verdict.status)
        }
    }

    @Test fun sessionQuarantineDoesNotPermanentlyDisableHardware() {
        val isolated = LiveEvaluationContext(quarantinedBackends = setOf(htp))
        val verdict = CompatibilityEvaluator.evaluate(snapshot(), htpOnly, isolated)
        assertNull(verdict.selectedBackend)
        assertFalse(verdict.overrideAllowed)
        assertEquals(CompatibilityStatus.PENDING, verdict.status)
        assertEquals(htp, CompatibilityEvaluator.evaluate(snapshot(), htpOnly).selectedBackend)
    }

    @Test fun highHintsCannotRaiseSharedVmemLimitsOrEnableUnsupportedHardware() {
        for ((arch, gb) in listOf(79 to 8L, 79 to 6L, 75 to 16L, 81 to 16L)) {
            val device = snapshot(hexReady.copy(rawArch = arch, selectedSkel = arch), gb = gb)
            val shared = VmemTier.resolve(arch, device.ramTier)
            assertEquals(shared.name, device.effectiveVmemTier().name)
            assertEquals(shared.name, device.copy(vmemTier = CapabilityVmemTier.HIGH).effectiveVmemTier().name)
        }
        val old = snapshot(hexReady.copy(
            rawArch = 69, selectedSkel = 0, status = BackendProbeStatus.UNSUPPORTED,
            reasonCode = "raw_arch_below_supported_floor",
        )).copy(vmemTier = CapabilityVmemTier.HIGH)
        assertTrue(CapabilityProbePolicy.unsupportedHtp(registry(old)))
        assertTrue(CompatibilityEvaluator.evaluate(old, htpOnly).hardBlocked)
        assertEquals(CapabilityVmemTier.NONE, old.effectiveVmemTier())
    }

    @Test fun missingFastRpcAndMediaTekPolicyDisablementAreHardUnsupported() {
        for (reason in listOf("fastrpc_library_missing", "hexagon_policy_disabled")) {
            val device = snapshot(
                BackendProbeSnapshot(
                    status = BackendProbeStatus.NOT_PRESENT,
                    reasonCode = reason,
                    rawArch = 0,
                ),
            )
            assertTrue(reason, CapabilityProbePolicy.unsupportedHtp(registry(device)))
            val verdict = CompatibilityEvaluator.evaluate(device, htpOnly)
            assertEquals(reason, CompatibilityStatus.UNAVAILABLE, verdict.status)
            assertTrue(reason, verdict.hardBlocked)
            assertEquals(gpu, CompatibilityEvaluator.evaluate(device, both).selectedBackend)
        }
    }
}
