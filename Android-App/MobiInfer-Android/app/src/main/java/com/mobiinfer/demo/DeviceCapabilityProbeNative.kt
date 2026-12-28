package com.mobiinfer.demo

/** JNI entry point used only by the isolated :probe service. */
object DeviceCapabilityProbeNative {
    @JvmStatic
    external fun probeJson(tier0Json: String, backend: String): String
}
