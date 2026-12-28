package com.mobiinfer.demo

import android.util.Log
import java.io.File
import java.io.IOException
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

    // null means both probes failed. A successful kernel probe can report zero extensions.
    private val detectedFeatures: Set<String>? by lazy {
        readFeatures(
            loadLibrary = { System.loadLibrary(it) },
            nativeMask = { nativeArm64FeatureMask() },
            cpuInfo = { File("/proc/cpuinfo").readText() },
        ).also { if (it == null) Log.w(TAG, "ARM64 CPU features unavailable") }
    }

    private val features: Set<String> get() = detectedFeatures.orEmpty()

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
    @JvmOverloads
    fun bestGgmlCpuVariant(featureSet: Set<String> = features): String? =
        if ("i8mm" in featureSet && "bf16" in featureSet) "v86" else null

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

    /** Matches arm64_cpu_features_to_mask in common/arm64_cpu_features.h. */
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

    /**
     * Pre-`dlopen` capability gate for [ImageEngine].
     * Defer to libimagegen's native check only when the feature set is unknown.
     */
    fun imageGenCpuUnsupportedReason(featureSet: Set<String>? = detectedFeatures): String? {
        if (featureSet == null) return null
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

    internal fun readFeatures(
        loadLibrary: (String) -> Unit,
        nativeMask: () -> Long,
        cpuInfo: () -> String,
    ): Set<String>? {
        // libmobiinfer depends on ggml-cpu, so its first load would already select a variant.
        val mask = try {
            loadLibrary("mobi_cpu_probe")
            nativeMask()
        } catch (_: UnsatisfiedLinkError) {
            -1L
        } catch (_: SecurityException) {
            -1L
        }
        if (mask >= 0L) return featuresFromNativeMask(mask)
        return try {
            parseFeatures(cpuInfo()).takeIf { it.isNotEmpty() }
        } catch (_: IOException) {
            null
        } catch (_: SecurityException) {
            null
        }
    }

    @JvmStatic
    private external fun nativeArm64FeatureMask(): Long
}
