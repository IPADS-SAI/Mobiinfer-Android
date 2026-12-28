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

    // A missing driver, failed handshake, interrupted probe or user override
    // is not proof of permanently incompatible hardware.
    fun unsupportedHtp(profile: DeviceCapabilityProfile?): Boolean {
        val result = profile?.backends?.get(ProbeBackend.HEXAGON) ?: return false
        return result.status == CapabilityStatus.UNSUPPORTED &&
            result.reasonCode == "raw_arch_below_supported_floor" && result.rawArch in 1..72
    }

    fun orphanCleanupBackend(
        probed: Boolean,
        temporaryFallback: Boolean,
        active: RuntimeBackend,
    ): RuntimeBackend? = active.takeIf { probed && !temporaryFallback }

    fun temporaryFallback(profile: DeviceCapabilityProfile?, active: RuntimeBackend): Boolean =
        !active.isHexagonNpu && !unsupportedHtp(profile)
}
