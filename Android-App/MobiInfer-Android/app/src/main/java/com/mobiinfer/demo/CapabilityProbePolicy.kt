package com.mobiinfer.demo

/** Apply each result independently. A successful sibling never enables an untested backend. */
internal object CapabilityProbePolicy {
    const val HTP = 1
    const val VULKAN = 2
    const val ALL = HTP or VULKAN

    fun enabled(mask: Int, backend: ProbeBackend): Boolean =
        mask and backend.mask != 0

    fun ready(profile: DeviceCapabilityProfile?, backend: ProbeBackend): Boolean {
        if (profile == null || profile.source != "PROBED" || profile.status != CapabilityStatus.READY ||
            profile.schemaVersion != DeviceCapabilityProfile.SCHEMA_VERSION ||
            profile.cacheFingerprint.isBlank()
        ) return false
        val result = profile.backends[backend] ?: return false
        if (result.status != CapabilityStatus.READY || result.failedOps.isNotEmpty() ||
            result.reasonCode.isNotEmpty()
        ) return false
        return when (backend) {
            ProbeBackend.HEXAGON -> readyHtp(
                result.rawArch, result.selectedSkel, profile.shippedSkels, result.nHvx, result.smokeOps,
            )
            ProbeBackend.VULKAN -> result.apiVersion > 0 &&
                "RMS_NORM_F32_64" in result.smokeOps && "MUL_MAT_VEC_Q4_K_256" in result.smokeOps
        }
    }

    // Also used when evaluating an individual model from the same probe.
    fun readyHtp(
        rawArch: Int,
        selectedSkel: Int,
        shippedSkels: Collection<Int>,
        nHvx: Int,
        smokeOps: Collection<String>,
    ): Boolean = rawArch >= VmemTier.MIN_SUPPORTED_HEXAGON_ARCH && selectedSkel <= rawArch && selectedSkel in shippedSkels &&
        HexagonArch.entries.any { it.version == selectedSkel } && nHvx > 0 && "ADD_F32_64x64" in smokeOps

    fun allowHtp(profile: DeviceCapabilityProfile?, fallback: Boolean = true): Boolean =
        fallback && ready(profile, ProbeBackend.HEXAGON)

    fun disableVulkan(profile: DeviceCapabilityProfile?): Boolean = !ready(profile, ProbeBackend.VULKAN)

    fun readyMask(profile: DeviceCapabilityProfile?): Int =
        (if (allowHtp(profile)) HTP else 0) or (if (disableVulkan(profile)) 0 else VULKAN)

    fun isMediaTekSoc(socModel: String): Boolean {
        val normalized = socModel.trim()
        return normalized.startsWith("MT", ignoreCase = true) && normalized.getOrNull(2)?.isDigit() == true
    }

    // Permanent non-HTP evidence: legacy Snapdragon below the v73 floor,
    // non-Qualcomm devices missing libcdsprpc.so, or MediaTek hardware-policy
    // disablement. Transient FastRPC failures, interrupted probes, or runtime
    // force-backend overrides remain temporary fallbacks so HTP can recover.
    fun unsupportedHtp(profile: DeviceCapabilityProfile?): Boolean {
        val result = profile?.backends?.get(ProbeBackend.HEXAGON) ?: return false
        return when (result.reasonCode) {
            "raw_arch_below_supported_floor" ->
                result.status == CapabilityStatus.UNSUPPORTED &&
                    result.rawArch in 1 until VmemTier.MIN_SUPPORTED_HEXAGON_ARCH
            "fastrpc_library_missing" ->
                (result.status == CapabilityStatus.NOT_PRESENT ||
                    result.status == CapabilityStatus.UNSUPPORTED) &&
                    result.rawArch == 0
            "hexagon_policy_disabled" ->
                result.rawArch == 0 && (
                    result.status == CapabilityStatus.NOT_PRESENT ||
                        result.status == CapabilityStatus.UNSUPPORTED ||
                        (result.status == CapabilityStatus.UNKNOWN && isMediaTekSoc(profile.socModel))
                    )
            else -> false
        }
    }

    fun orphanCleanupBackend(
        probed: Boolean,
        temporaryFallback: Boolean,
        active: RuntimeBackend,
    ): RuntimeBackend? = active.takeIf { probed && !temporaryFallback }

    fun temporaryFallback(
        profile: DeviceCapabilityProfile?,
        active: RuntimeBackend,
        preference: InferenceBackendPreference = InferenceBackendPreference.AUTO,
        socModel: String = profile?.socModel.orEmpty(),
        forceBackendProp: String = "",
    ): Boolean {
        if (active.isHexagonNpu) return false
        if (unsupportedHtp(profile)) return false
        val force = InferenceBackendPolicy.normalizeForceBackendProp(forceBackendProp)
        if (force == "vulkan" || force == "gpu" || force == "cpu") return false
        if (preference == InferenceBackendPreference.VULKAN) return false
        val effectiveSoc = socModel.ifBlank { profile?.socModel.orEmpty() }
        if (preference == InferenceBackendPreference.AUTO &&
            InferenceBackendPolicy.hasUnverifiedNpuHardware(profile, effectiveSoc)
        ) {
            return false
        }
        return true
    }

    /**
     * True when the isolated `:probe_htp` service failed transiently (e.g., OEM
     * background-process restriction, binder death, or timeout on a non-excluded
     * Qualcomm SoC) and the main process should still attempt its crash-guarded
     * `init(..., allowHtp = true)` path instead of hiding all NPU models.
     */
    fun shouldAttemptInProcessHtpFallback(
        profile: DeviceCapabilityProfile?,
        initAllowHtp: Boolean,
        mediaTek: Boolean,
        preference: InferenceBackendPreference = InferenceBackendPreference.AUTO,
        socModel: String = profile?.socModel.orEmpty(),
    ): Boolean {
        if (!initAllowHtp || mediaTek) return false
        if (preference == InferenceBackendPreference.VULKAN) return false
        if (ready(profile, ProbeBackend.HEXAGON)) return false
        if (unsupportedHtp(profile)) return false
        val hex = profile?.backends?.get(ProbeBackend.HEXAGON)
        if (hex?.reasonCode == "hexagon_policy_disabled" || hex?.reasonCode == "no_compatible_skel") {
            return false
        }
        val effectiveSoc = socModel.ifBlank { profile?.socModel.orEmpty() }
        if (effectiveSoc.isNotEmpty() && HexagonArch.knownUnsupportedSocArch(effectiveSoc) != null) {
            return false
        }
        if (preference == InferenceBackendPreference.AUTO &&
            effectiveSoc.isNotEmpty() &&
            !HexagonArch.isVerifiedNpuSoc(effectiveSoc)
        ) {
            return false
        }
        return true
    }

    /**
     * When `:probe_htp` failed transiently but the crash-guarded main-process
     * `init()` succeeded on `NPU_HEXAGON`, promote the in-memory profile's
     * HEXAGON entry to READY using the live probed backend description so
     * `RuntimeCapabilities.admitted(HEXAGON)`, `imagePolicy()`,
     * `DuplexCapability`, and `ModelManagerActivity` stay consistent.
     */
    fun reconcileInProcessHtpProfile(
        profile: DeviceCapabilityProfile?,
        probedBackend: RuntimeBackend,
        probedDesc: String,
        fallbackTier0: () -> DeviceCapabilityProfile,
    ): DeviceCapabilityProfile? {
        if (!probedBackend.isHexagonNpu) return profile
        if (ready(profile, ProbeBackend.HEXAGON)) return profile
        val base = profile ?: fallbackTier0()
        val arch = HexagonArch.archVersionFromBackendDescription(probedDesc)
            ?.takeIf { it >= VmemTier.MIN_SUPPORTED_HEXAGON_ARCH && it <= VmemTier.MAX_SUPPORTED_HEXAGON_ARCH }
            ?: base.shippedSkels.maxOrNull()?.takeIf { it >= VmemTier.MIN_SUPPORTED_HEXAGON_ARCH }
            ?: return profile
        val selected = if (arch in base.shippedSkels) {
            arch
        } else {
            base.shippedSkels.filter { it <= arch }.maxOrNull() ?: return profile
        }
        val existing = base.backends[ProbeBackend.HEXAGON]
        val promoted = BackendCapability(
            status = CapabilityStatus.READY,
            reasonCode = "",
            smokeOps = listOf("ADD_F32_64x64"),
            failedOps = emptyList(),
            rawArch = maxOf(existing?.rawArch ?: 0, arch),
            selectedSkel = selected,
            nHvx = maxOf(existing?.nHvx ?: 0, 4),
            nHmx = existing?.nHmx ?: 0,
            vtcmBytes = existing?.vtcmBytes ?: 0L,
            capabilitiesMask = existing?.capabilitiesMask ?: 0L,
        )
        return base.copy(
            source = "PROBED",
            status = CapabilityStatus.READY,
            reasonCode = "",
        ).withBackends(base.backends + (ProbeBackend.HEXAGON to promoted))
    }
}
