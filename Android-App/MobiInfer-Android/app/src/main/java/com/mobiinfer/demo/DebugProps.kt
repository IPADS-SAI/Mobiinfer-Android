package com.mobiinfer.demo

import android.util.Log

/**
 * Reads `debug.mobiinfer.*` system properties (adb shell setprop) and maps
 * them onto ggml-hexagon environment variables so HTP kernels can be toggled
 * on a release build without a rebuild.
 */
object DebugProps {
    private const val TAG = "DebugProps"

    private val ENV_PROPS = listOf(
        "debug.mobiinfer.nhmx" to "GGML_HEXAGON_NHMX",
        "debug.mobiinfer.mm_select" to "GGML_HEXAGON_MM_SELECT",
        "debug.mobiinfer.fa_select" to "GGML_HEXAGON_FA_SELECT",
        "debug.mobiinfer.fa_debug" to "GGML_HEXAGON_FA_DEBUG",
        "debug.mobiinfer.conv2d" to "GGML_HEXAGON_CONV2D",
        "debug.mobiinfer.no_conv2d" to "GGML_HEXAGON_NO_CONV2D",
        "debug.mobiinfer.w8a8" to "GGML_HEXAGON_W8A8",
        "debug.mobiinfer.hmx_i8only" to "GGML_HEXAGON_HMX_I8ONLY",
    )

    fun getprop(name: String): String? {
        return try {
            val process = ProcessBuilder("getprop", name).redirectErrorStream(true).start()
            val out = process.inputStream.bufferedReader().use { it.readText() }.trim()
            process.waitFor()
            out.ifEmpty { null }
        } catch (t: Throwable) {
            Log.w(TAG, "getprop $name failed: $t")
            null
        }
    }

    fun applyEnvOverrides(setenv: (String, String) -> Unit) {
        for ((prop, env) in ENV_PROPS) {
            val value = getprop(prop) ?: continue
            setenv(env, value)
            Log.i(TAG, "override $env=$value (from $prop)")
        }
    }

    fun backendOverride(fallback: String): String {
        val override = getprop("debug.mobiinfer.backend")
        if (override != null) {
            Log.i(TAG, "backend override $override (was $fallback)")
            return override
        }
        return fallback
    }
}