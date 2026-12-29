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

    fun temporaryFallback(profile: DeviceCapabilityProfile?, active: RuntimeBackend): Boolean =
        !active.isHexagonNpu && !unsupportedHtp(profile)
}
