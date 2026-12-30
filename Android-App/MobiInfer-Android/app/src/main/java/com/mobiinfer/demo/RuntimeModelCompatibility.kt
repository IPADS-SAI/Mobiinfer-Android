package com.mobiinfer.demo

import com.mobiinfer.demo.capability.BackendProbeSnapshot
import com.mobiinfer.demo.capability.BackendProbeStatus
import com.mobiinfer.demo.capability.CapabilityBackend
import com.mobiinfer.demo.capability.CapabilityVmemTier
import com.mobiinfer.demo.capability.CompatibilityEvaluator
import com.mobiinfer.demo.capability.CompatibilityReasonCode
import com.mobiinfer.demo.capability.CompatibilityStatus
import com.mobiinfer.demo.capability.CompatibilityVerdict
import com.mobiinfer.demo.capability.DeviceCapabilitySnapshot
import com.mobiinfer.demo.capability.LocalGgufCapabilityHints
import com.mobiinfer.demo.capability.ModelCapabilitySpec
import com.mobiinfer.demo.capability.ModelCategory
import com.mobiinfer.demo.capability.OemQuirk
import com.mobiinfer.demo.capability.mergeCatalogAndLocalGgufSpec

internal enum class DuplexCapability {
    CHECKING, UNSUPPORTED, CROWN_WARNING, ELIGIBLE;

    companion object {
        fun resolve(probed: Boolean, runtime: RuntimeCapabilities?): DuplexCapability {
            if (!probed) return CHECKING
            if (runtime?.admitted(ProbeBackend.HEXAGON) != true) return UNSUPPORTED
            val device = checkNotNull(runtime.profile)
            // Use the hardware revision. A device can load a skel from an older HTP generation.
            val arch = device.backends.getValue(ProbeBackend.HEXAGON).rawArch
            return if (arch < HexagonArch.V79.version || RamTier.fromBytes(device.ramBytes) < RamTier.RAM_12G) {
                CROWN_WARNING
            } else {
                ELIGIBLE
            }
        }
    }
}

/**
 * Evaluate the actual weight variant on the backend accepted by this process.
 * The evaluator does not register a second backend or replace the user's model.
 */
internal object RuntimeModelCompatibility {
    /** A catalog id can refer to both a tiled bundle and a standard GGUF. */
    fun sameWeights(first: ModelInfo, second: ModelInfo): Boolean =
        first.id == second.id && first.effectiveDirName == second.effectiveDirName &&
            first.ggufFileName == second.ggufFileName && first.expertsDirectory == second.expertsDirectory &&
            first.localRelativePath == second.localRelativePath && first.localSourcePath == second.localSourcePath &&
            first.localBundleDir == second.localBundleDir && first.localFiles == second.localFiles

    /** A stale card or dialog must not operate on a sibling package with the same catalog id. */
    fun transferTarget(model: ModelInfo, backend: RuntimeBackend, includeRetired: Boolean = false): ModelInfo? =
        ModelInfo.findModelFor(model.id, backend, includeRetired)?.takeIf { sameWeights(it, model) }

    /** A completed transfer belongs to one physical variant. Never switch to the default model here. */
    fun resumeModel(
        selected: ModelInfo,
        backend: RuntimeBackend,
        modelId: String?,
        downloaded: ModelInfo?,
    ): ModelInfo? {
        if (modelId == null) return selected.takeIf { downloaded == null }
        if (selected.id != modelId) return null
        val resolved = transferTarget(selected, backend) ?: return null
        if (downloaded != null && !sameWeights(downloaded, resolved)) return null
        return resolved
    }

    fun evaluate(
        model: ModelInfo,
        runtime: RuntimeCapabilities?,
        probed: Boolean,
        sdkInt: Int,
        abi: String,
        quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
    ): CompatibilityVerdict {
        if (!model.isTts && !probed) return pending(CompatibilityReasonCode.BACKEND_PROBE_PENDING)
        if (!model.isTts && runtime == null) return pending(CompatibilityReasonCode.BACKEND_TEMPORARILY_UNAVAILABLE)
        val backend = when {
            model.isTts -> RuntimeBackend.CPU
            model.isLocal -> checkNotNull(runtime).activeBackend
            else -> checkNotNull(runtime).backendFor(model.id, quarantine)
        }
        val device = runtime?.profile
        val duplexWithoutHexagon = model.supportsDuplex && !backend.isHexagonNpu
        if (duplexWithoutHexagon || !model.isSupportedOn(backend)) {
            if (runtime?.temporaryFallback == true) {
                return if (runtime.retryHtpOnRestart) pending(CompatibilityReasonCode.BACKEND_TEMPORARILY_UNAVAILABLE)
                else blocked(CompatibilityReasonCode.BACKEND_DISABLED)
            }
            val reason = if (duplexWithoutHexagon) CompatibilityReasonCode.DUPLEX_REQUIRES_HEXAGON
                else CompatibilityReasonCode.UNSUPPORTED_BACKEND
            return blocked(reason)
        }
        // Compare with the authoritative binding even for a previously selected copy.
        if (model.standardVariant != null) {
            val expected = ModelInfo.findModelFor(model.id, backend, includeRetired = true)
            if (expected == null || !sameWeights(expected, model)) {
                return blocked(CompatibilityReasonCode.WEIGHT_VARIANT_MISMATCH)
            }
        }
        if (!backend.isHexagonNpu && model.expertsDirectory != null) {
            return blocked(CompatibilityReasonCode.WEIGHT_VARIANT_MISMATCH)
        }
        val probe = when (backend) {
            RuntimeBackend.NPU_HEXAGON -> ProbeBackend.HEXAGON
            RuntimeBackend.GPU_VULKAN -> ProbeBackend.VULKAN
            RuntimeBackend.CPU -> null
        }
        val admitted = if (probe != null) {
            // Apply the existing admission checks to this load only. Other consumers
            // (in particular ImageGen) keep the process's probed primary backend.
            val targetRuntime = if (runtime?.activeBackend == backend) runtime else runtime?.copy(activeBackend = backend)
            if (targetRuntime == null || !targetRuntime.admitted(probe)) {
                return pending(CompatibilityReasonCode.BACKEND_TEMPORARILY_UNAVAILABLE)
            }
            val isolated = when (probe) {
                ProbeBackend.HEXAGON -> RuntimeBackendQuarantine.Backend.HEXAGON
                ProbeBackend.VULKAN -> RuntimeBackendQuarantine.Backend.VULKAN
            }
            if (quarantine.isQuarantined(isolated) || model.isImage &&
                quarantine.isQuarantined(RuntimeBackendQuarantine.Backend.IMAGE_HEXAGON)
            ) return pending(CompatibilityReasonCode.BACKEND_QUARANTINED)
            device?.backends?.get(probe)
        } else null

        val target = CapabilityBackend.fromWire(backend.name)
        val snapshot = DeviceCapabilitySnapshot(
            schemaVersion = device?.schemaVersion ?: DeviceCapabilityProfile.SCHEMA_VERSION,
            source = device?.source ?: "STATIC",
            status = BackendProbeStatus.fromWire(device?.status?.name),
            sdkInt = device?.sdkInt ?: sdkInt,
            abi = device?.abi ?: abi,
            socModel = device?.socModel.orEmpty(),
            ramBytes = device?.ramBytes ?: 0L,
            shippedSkels = device?.shippedSkels.orEmpty(),
            backends = if (admitted != null) mapOf(target to admitted.asSnapshot()) else emptyMap(),
            oemQuirks = if (runtime?.hyperOsDmaBufCapped == true) setOf(OemQuirk.HYPEROS_DMABUF_1536M_CAP) else emptySet(),
        )
        val spec = model.specFor(target)
        val effective = if (model.isLocal) {
            // Use the scan snapshot, without reopening GGUFs on the UI thread.
            // Memory estimates are advisory and cannot change the active registry.
            mergeCatalogAndLocalGgufSpec(spec, LocalGgufCapabilityHints(
                fileSizeBytes = model.ggufBytes,
                quantization = model.quant,
                architectureFamily = model.architecture,
                isMoe = model.expertsDirectory != null,
                hasVisionProjector = model.mmprojFileName != null,
                hasHexagonTiledWeights = model.expertsDirectory != null,
            ))
        } else spec
        val result = CompatibilityEvaluator.evaluate(snapshot, effective)
        if (model.isImage && result.selectedBackend != null) {
            // ImageGen's separate binary must accept this exact profile too.
            if (admitted?.selectedSkel !in checkNotNull(runtime).imageSkels) {
                return blocked(CompatibilityReasonCode.IMAGE_SKEL_MISSING)
            }
            if (runtime.imagePolicy(lowMemory = false, quarantine = quarantine) == null) {
                return blocked(CompatibilityReasonCode.UNSUPPORTED_BACKEND)
            }
        }
        if (result.selectedBackend == CapabilityBackend.HEXAGON && model.supportsDuplex &&
            ModelStorage.supportsSharedOmniSidecars(model) && model.hasRemoteSources &&
            DuplexCapability.resolve(probed, runtime) == DuplexCapability.CROWN_WARNING
        ) {
            return result.copy(
                status = CompatibilityStatus.NOT_RECOMMENDED,
                overrideAllowed = true,
                reasonCodes = listOf(CompatibilityReasonCode.DUPLEX_CROWN_REQUIREMENTS) + result.reasonCodes,
            )
        }
        return result
    }

    private fun ModelInfo.specFor(target: CapabilityBackend): ModelCapabilitySpec = ModelCapabilitySpec(
        category = when {
            isImage -> ModelCategory.IMAGE_GEN
            isTts -> ModelCategory.TTS
            expertsDirectory != null -> ModelCategory.MOE
            mmprojFileName != null -> ModelCategory.VLM
            else -> ModelCategory.LLM
        },
        preferredBackends = listOf(target),
        allowCpuFallback = false,
        minSdkInt = if (isImage) ModelCapabilitySpec.IMAGE_GEN_MIN_SDK_INT else ModelCapabilitySpec.DEFAULT_MIN_SDK_INT,
        minVmemTier = if (isImage) CapabilityVmemTier.CONSTRAINED else CapabilityVmemTier.NONE,
        recommendedVmemTier = if (isImage) CapabilityVmemTier.STANDARD else CapabilityVmemTier.NONE,
        recommendedRamTier = RamTier.RAM_LE_6G,
        maxContextTokens = if (isImage || isTts) null else maxContextSize,
        modelSizeBytes = ggufBytes,
        quantization = weights.quant,
    )

    private fun BackendCapability.asSnapshot() = BackendProbeSnapshot(
        status = BackendProbeStatus.fromWire(status.name),
        reasonCode = reasonCode,
        smokeOps = smokeOps.toSet(),
        failedOps = failedOps.toSet(),
        rawArch = rawArch,
        selectedSkel = selectedSkel,
        nHvx = nHvx,
        nHmx = nHmx,
        vtcmBytes = vtcmBytes,
        capabilitiesMask = capabilitiesMask,
        apiVersion = apiVersion,
    )

    private fun pending(code: CompatibilityReasonCode) =
        CompatibilityVerdict(CompatibilityStatus.PENDING, hardBlocked = false, overrideAllowed = false, reasonCodes = listOf(code))

    private fun blocked(code: CompatibilityReasonCode) =
        CompatibilityVerdict(CompatibilityStatus.UNAVAILABLE, hardBlocked = true, overrideAllowed = false, reasonCodes = listOf(code))
}
