package com.mobiinfer.demo

import android.app.ActivityManager
import android.content.Context
import java.io.File
import kotlinx.coroutines.withTimeoutOrNull

internal enum class ImageActivation {
    CHECKING, UNAVAILABLE, READY;

    companion object {
        fun resolve(probed: Boolean, runtime: RuntimeCapabilities?): ImageActivation = when {
            !probed -> CHECKING
            runtime?.imagePolicy(lowMemory = false) == null -> UNAVAILABLE
            else -> READY
        }
    }
}

/** One publication after the main registry has accepted or rejected the isolated results. */
internal data class RuntimeCapabilities(
    val profile: DeviceCapabilityProfile?,
    val enabledMask: Int,
    val activeBackend: RuntimeBackend,
    val temporaryFallback: Boolean,
    val retryHtpOnRestart: Boolean,
    val imageSkels: Set<Int>,
    val hyperOsDmaBufCapped: Boolean,
) {
    fun admitted(backend: ProbeBackend): Boolean =
        CapabilityProbePolicy.enabled(enabledMask, backend) && CapabilityProbePolicy.ready(profile, backend) &&
            when (backend) {
                ProbeBackend.HEXAGON -> activeBackend.isHexagonNpu
                ProbeBackend.VULKAN -> activeBackend == RuntimeBackend.GPU_VULKAN
            }

    /** ImageGen ships its own ggml and skels. Neither SoC text nor a chat skel can stand in for them. */
    fun imagePolicy(
        lowMemory: Boolean,
        quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
    ): ImageRuntimePolicy? {
        val device = profile ?: return null
        if (!admitted(ProbeBackend.HEXAGON) || device.sdkInt < 29 || device.abi != "arm64-v8a" ||
            HexagonArch.knownUnsupportedSocArch(device.socModel) != null
        ) return null
        val probe = device.backends.getValue(ProbeBackend.HEXAGON)
        val arch = probe.selectedSkel
        if (probe.rawArch > VmemTier.MAX_SUPPORTED_HEXAGON_ARCH || arch !in imageSkels) return null
        val ram = RamTier.fromBytes(device.ramBytes)
        var flags = quarantine.toImageGenCapabilityFlags()
        if (hyperOsDmaBufCapped) flags = flags or VmemTier.FLAG_HYPEROS_DMABUF_CAP
        if (lowMemory) flags = flags or VmemTier.FLAG_LOW_MEMORY_PRESSURE
        // The isolated smoke exercises HTP0. HTP1 is neither required nor certified here.
        val tier = VmemTier.resolve(
            arch, ram, hyperOsDmaBufCapped,
            hexagonQuarantined = (flags and VmemTier.FLAG_HEXAGON_QUARANTINED) != 0,
            lowMemoryPressure = lowMemory,
        )
        return if (tier == VmemTier.NONE) null else ImageRuntimePolicy(arch, probe.status, ram, tier, flags)
    }

    companion object {
        // A cold local-API request may be the first engine user. Complete the
        // same startup gate before a download, a stack eviction, or dlopen.
        suspend fun awaitImagePolicy(context: Context): ImageRuntimePolicy? = runCatchingNonCancellation {
            if (!LlamaEngine.isBackendProbed()) {
                LlamaEngine.getInstance(context)
                withTimeoutOrNull(30_000L) { LlamaEngine.awaitBackendProbed() } ?: return null
            }
            LlamaEngine.runtimeCapabilities?.imagePolicy(lowMemory = false)
        }.getOrNull()

        fun imageSkels(nativeLibraryDir: File): Set<Int> = runCatchingNonCancellation {
            HexagonArch.entries.mapNotNullTo(linkedSetOf()) { arch ->
                val file = File(nativeLibraryDir, "libggml-htp-img-" + arch.skelTag + ".so")
                arch.version.takeIf { file.isFile && file.length() > 0 }
            }
        }.getOrDefault(emptySet())

        fun lowMemory(context: Context): Boolean = runCatchingNonCancellation {
            val info = ActivityManager.MemoryInfo()
            context.getSystemService(ActivityManager::class.java)?.getMemoryInfo(info)
            info.lowMemory
        }.getOrDefault(false)
    }
}

internal data class ImageRuntimePolicy(
    val arch: Int,
    val status: CapabilityStatus,
    val ramTier: RamTier,
    val vmemTier: VmemTier,
    val flags: Int,
)
