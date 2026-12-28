package com.mobiinfer.demo

object DeviceCapabilityProbeNative {
    /** The baseline CPU library can read the policy without initializing the ggml registry. */
    fun restrictBackends(requested: Int): Int {
        System.loadLibrary("mobi_cpu_probe")
        val allowed = nativeRestrictBackends(requested)
        check(allowed >= 0) { "Could not disable an unavailable backend" }
        return allowed
    }

    @JvmStatic
    private external fun nativeRestrictBackends(requested: Int): Int

    /** Loaded only inside the dedicated backend service. */
    @JvmStatic
    external fun probeJson(tier0Json: String, backend: String, nativeLibDir: String): String
}
