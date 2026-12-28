package com.mobiinfer.demo

import android.util.Log
import java.io.File
import java.util.Locale

object CpuFeatures {
    private const val TAG = "CpuFeatures"

    /**
     * ARM64 `/proc/cpuinfo` feature tokens required by the compiled
     * `armv8.2-a+dotprod+fp16` ImageGen `ggml-cpu` backend (NDK clang enables
     * `crc32`, `atomics` (LSE), `asimdrdm`, `asimddp`, `fphp`, and `asimdhp`).
     */
    internal val REQUIRED_IMAGEGEN_CPU_FEATURES: List<String> = listOf(
        "crc32",
        "atomics",
        "asimdrdm",
        "asimddp",
        "fphp",
        "asimdhp",
    )

    @Volatile
    private var detectedFeatures: Set<String>? = null

    private val features: Set<String>
        get() = detectedFeatures ?: synchronized(this) {
            detectedFeatures ?: readFeatures().also { detectedFeatures = it }
        }

    val hasCrc32: Boolean get() = "crc32" in features
    val hasAtomics: Boolean get() = "atomics" in features
    val hasAsimdRdm: Boolean get() = "asimdrdm" in features
    val hasI8mm: Boolean get() = "i8mm" in features
    val hasBf16: Boolean get() = "bf16" in features
    val hasSve2: Boolean get() = "sve2" in features
    val hasDotprod: Boolean get() = "asimddp" in features
    val hasFphp: Boolean get() = "fphp" in features
    val hasAsimdHp: Boolean get() = "asimdhp" in features
    val hasFp16: Boolean get() = hasFphp && hasAsimdHp

    @Volatile
    private var ggmlCpuPreloaded = false
    private val ggmlCpuPreloadLock = Any()

    /**
     * Returns the best available ggml-cpu library name for the current CPU.
     * The returned string can be passed to [System.load] after prepending
     * the native library directory and "lib" prefix.
     */
    fun bestGgmlCpuVariant(): String? {
        if (hasI8mm && hasBf16) return "v86"
        return null
    }

    /**
     * Thread-safely preloads the best optimised `libggml-cpu-<variant>.so` once
     * per process BEFORE any caller invokes `System.loadLibrary("mobiinfer")`.
     * Because both `libggml-cpu-v86.so` and baseline `libggml-cpu.so` share
     * SONAME `libggml-cpu.so`, preloading the optimised variant first ensures
     * Android's dynamic linker satisfies `libmobiinfer.so`'s `DT_NEEDED` with
     * the `i8mm+bf16` build regardless of whether [LlamaEngine] or [TtsEngine]
     * initializes first.
     */
    fun preloadBestGgmlCpu(): String? = synchronized(ggmlCpuPreloadLock) {
        val variant = bestGgmlCpuVariant() ?: return null
        if (ggmlCpuPreloaded) return variant
        val loaded = preloadGgmlCpuVariant(
            variant = variant,
            loadLibrary = { libName -> System.loadLibrary(libName) },
            onInfo = { msg -> Log.i(TAG, msg) },
            onWarn = { msg, err -> Log.w(TAG, msg, err) },
        )
        if (loaded != null) {
            ggmlCpuPreloaded = true
        }
        loaded
    }

    internal fun preloadGgmlCpuVariant(
        variant: String?,
        loadLibrary: (String) -> Unit,
        onInfo: (String) -> Unit = {},
        onWarn: (String, Throwable) -> Unit = { _, _ -> },
    ): String? {
        if (variant == null) return null
        return try {
            onInfo("Pre-loading optimised ggml-cpu ($variant)")
            loadLibrary("ggml-cpu-$variant")
            onInfo("Optimised ggml-cpu ($variant) loaded successfully")
            variant
        } catch (e: UnsatisfiedLinkError) {
            onWarn("Optimised ggml-cpu-$variant not available, using baseline", e)
            null
        }
    }

    /**
     * Returns the required ImageGen ARM64 CPU features missing from [featureSet].
     */
    internal fun missingImageGenCpuFeatures(featureSet: Set<String> = features): List<String> =
        REQUIRED_IMAGEGEN_CPU_FEATURES.filter { it !in featureSet }

    /**
     * True when [featureSet] explicitly advertises every ARM64 feature needed
     * by ImageGen's `armv8.2-a+dotprod+fp16` CPU backend.
     */
    fun supportsImageGenCpu(featureSet: Set<String> = features): Boolean =
        missingImageGenCpuFeatures(featureSet).isEmpty()

    /** Decodes Linux/Android arm64 AT_HWCAP and AT_HWCAP2 bits for JVM and host fixtures. */
    internal fun featuresFromHwcap(hwcap: Long, hwcap2: Long): Set<String> = buildSet {
        if ((hwcap and (1L shl 7)) != 0L) add("crc32")
        if ((hwcap and (1L shl 8)) != 0L) add("atomics")
        if ((hwcap and (1L shl 9)) != 0L) add("fphp")
        if ((hwcap and (1L shl 10)) != 0L) add("asimdhp")
        if ((hwcap and (1L shl 12)) != 0L) add("asimdrdm")
        if ((hwcap and (1L shl 20)) != 0L) add("asimddp")
        if ((hwcap and (1L shl 22)) != 0L) add("sve")
        if ((hwcap2 and (1L shl 1)) != 0L) add("sve2")
        if ((hwcap2 and (1L shl 13)) != 0L) add("i8mm")
        if ((hwcap2 and (1L shl 14)) != 0L) add("bf16")
    }

    internal fun featuresFromNativeMask(mask: Long): Set<String> = buildSet {
        if ((mask and (1L shl 0)) != 0L) add("crc32")
        if ((mask and (1L shl 1)) != 0L) add("atomics")
        if ((mask and (1L shl 2)) != 0L) add("fphp")
        if ((mask and (1L shl 3)) != 0L) add("asimdhp")
        if ((mask and (1L shl 4)) != 0L) add("asimdrdm")
        if ((mask and (1L shl 5)) != 0L) add("asimddp")
        if ((mask and (1L shl 6)) != 0L) add("i8mm")
        if ((mask and (1L shl 7)) != 0L) add("bf16")
        if ((mask and (1L shl 8)) != 0L) add("sve")
        if ((mask and (1L shl 9)) != 0L) add("sve2")
    }

    /** Refreshes the pre-dlopen /proc fallback after libmobiinfer is loaded. */
    fun refreshNativeArm64Features() {
        val native = runCatching { nativeArm64FeatureMask() }.getOrNull() ?: return
        if (native >= 0L) {
            detectedFeatures = featuresFromNativeMask(native)
        }
    }

    /**
     * Pre-`dlopen` capability gate for [ImageEngine].
     *
     * - Returns `null` when [featureSet] satisfies all required features.
     * - Returns `null` when [featureSet] is empty (e.g. `/proc/cpuinfo` hidden
     *   by SELinux or running on a non-ARM host), deferring to the authoritative
     *   native `getauxval(AT_HWCAP)` check in `libimagegen.so`.
     * - Otherwise returns a diagnostic listing the missing CPU features.
     */
    fun imageGenCpuUnsupportedReason(featureSet: Set<String> = features): String? {
        if (featureSet.isEmpty()) return null
        val missing = missingImageGenCpuFeatures(featureSet)
        if (missing.isEmpty()) return null
        return "ImageGen CPU backend requires armv8.2-a+dotprod+fp16; missing CPU features: ${missing.joinToString(", ")}"
    }

    fun summary(): String = buildString {
        append("CPU features: ${features.joinToString()}\n")
        append("dotprod=$hasDotprod fp16=$hasFp16 (fphp=$hasFphp asimdhp=$hasAsimdHp) i8mm=$hasI8mm bf16=$hasBf16 sve2=$hasSve2\n")
        append("Selected ggml-cpu variant: ${bestGgmlCpuVariant() ?: "baseline"}")
    }

    internal fun parseFeatures(cpuInfo: String): Set<String> {
        val perCore = cpuInfo.lineSequence()
            .filter { it.startsWith("Features") }
            .mapNotNull { line ->
                line.substringAfter(":", "")
                    .trim()
                    .takeIf { it.isNotEmpty() }
                    ?.split(Regex("\\s+"))
                    ?.mapTo(LinkedHashSet()) { it.lowercase(Locale.ROOT) }
            }
            .toList()
        if (perCore.isEmpty()) return emptySet()
        // Intersect across all reported cores so heterogeneous CPUs require
        // every core to support an extension before claiming availability.
        return perCore.drop(1).fold(perCore.first().toMutableSet()) { acc, next ->
            acc.retainAll(next)
            acc
        }
    }

    private fun readFeatures(): Set<String> = try {
        runCatching { nativeArm64FeatureMask() }
            .getOrNull()
            ?.takeIf { it >= 0L }
            ?.let { return featuresFromNativeMask(it) }
        val parsed = parseFeatures(File("/proc/cpuinfo").readText())
        if (parsed.isEmpty()) {
            Log.w(TAG, "No Features line in /proc/cpuinfo")
        }
        parsed
    } catch (e: Exception) {
        Log.e(TAG, "Failed to read /proc/cpuinfo", e)
        emptySet()
    }

    @JvmStatic
    private external fun nativeArm64FeatureMask(): Long
}
