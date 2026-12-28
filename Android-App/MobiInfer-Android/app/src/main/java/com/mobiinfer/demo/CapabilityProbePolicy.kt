package com.mobiinfer.demo

/** Conservative runtime consumption of an isolated probe result. */
internal object CapabilityProbePolicy {
    private const val VULKAN_DISABLED_PREFIX = "mobiinfer:disable-vulkan:"

    private fun explicitlyUnavailable(capability: BackendCapability?): Boolean =
        capability?.status in setOf(
            CapabilityStatus.FAILED,
            CapabilityStatus.NOT_PRESENT,
            CapabilityStatus.UNSUPPORTED,
        )

    fun allowHtp(profile: DeviceCapabilityProfile?, fallback: Boolean = true): Boolean {
        val capability = profile?.backends?.get(ProbeBackend.HEXAGON)
        return if (explicitlyUnavailable(capability)) false else fallback
    }

    fun disableVulkan(profile: DeviceCapabilityProfile?): Boolean =
        explicitlyUnavailable(profile?.backends?.get(ProbeBackend.VULKAN))

    /** Keeps the existing JNI method signature while carrying the backend policy to init(). */
    fun encodeProbePath(path: String, disableVulkan: Boolean): String =
        if (disableVulkan) VULKAN_DISABLED_PREFIX + path else path
}
