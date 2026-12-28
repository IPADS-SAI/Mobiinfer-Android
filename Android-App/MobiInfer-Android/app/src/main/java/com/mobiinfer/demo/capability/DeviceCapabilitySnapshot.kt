package com.mobiinfer.demo.capability

import com.mobiinfer.demo.RamTier
import java.util.Locale

/**
 * Execution backends evaluated by [CompatibilityEvaluator].
 *
 * Wire tokens align with the Tier 1 probe schema (`HEXAGON`, `VULKAN`) while
 * adding `CPU` and a forward-compatible [UNKNOWN] fallback for unrecognized
 * future wire strings.
 */
enum class CapabilityBackend {
    HEXAGON,
    VULKAN,
    CPU,
    UNKNOWN;

    companion object {
        fun fromWire(value: String?): CapabilityBackend = when (value?.trim()?.uppercase(Locale.ROOT)) {
            "HEXAGON", "NPU_HEXAGON" -> HEXAGON
            "VULKAN", "GPU_VULKAN" -> VULKAN
            "CPU" -> CPU
            else -> UNKNOWN
        }
    }
}

/**
 * Per-backend capability probe status.
 *
 * Wire names match the Tier 1 probe contract (`UNKNOWN`, `READY`,
 * `NOT_PRESENT`, `UNSUPPORTED`, `FAILED`, `PENDING`) with forward-compatible
 * fallback to [UNKNOWN].
 */
enum class BackendProbeStatus {
    UNKNOWN,
    READY,
    NOT_PRESENT,
    UNSUPPORTED,
    FAILED,
    PENDING;

    companion object {
        fun fromWire(value: String?): BackendProbeStatus {
            val normalized = value?.trim()?.uppercase(Locale.ROOT) ?: return UNKNOWN
            return entries.firstOrNull { it.name == normalized } ?: UNKNOWN
        }
    }
}

/**
 * Explicit Hexagon virtual-memory (VMEM) tiers replacing binary low-VMEM checks.
 */
enum class CapabilityVmemTier(private val rank: Int) {
    UNKNOWN(-1),
    NONE(0),
    CONSTRAINED(1),
    STANDARD(2),
    HIGH(3);

    fun isAtLeast(required: CapabilityVmemTier): Boolean {
        if (required == UNKNOWN || required == NONE) return true
        if (this == UNKNOWN) return false
        return this.rank >= required.rank
    }

    companion object {
        fun fromWire(value: String?): CapabilityVmemTier {
            val normalized = value?.trim()?.uppercase(Locale.ROOT) ?: return UNKNOWN
            return entries.firstOrNull { it.name == normalized } ?: UNKNOWN
        }
    }
}

/**
 * Explicit OEM platform quirks relevant to model compatibility evaluation.
 */
enum class OemQuirk {
    HYPEROS_DMABUF_1536M_CAP,
    UNKNOWN;

    companion object {
        fun fromWire(value: String?): OemQuirk {
            val normalized = value?.trim()?.uppercase(Locale.ROOT) ?: return UNKNOWN
            return entries.firstOrNull { it.name == normalized } ?: UNKNOWN
        }
    }
}

/**
 * Standard operator names emitted by isolated Tier 1 backend smoke probes.
 */
object CapabilitySmokeOps {
    const val HEXAGON_ADD_F32_64X64 = "ADD_F32_64x64"
    const val VULKAN_RMS_NORM_F32_64 = "RMS_NORM_F32_64"
    const val VULKAN_MUL_MAT_VEC_Q4_K_256 = "MUL_MAT_VEC_Q4_K_256"
}

/**
 * Hexagon HTP capability bitmask and architecture bounds matching
 * `ggml/src/ggml-hexagon/htp-caps.h` and `ggml-hexagon-skel.h`.
 */
object HexagonCapabilities {
    const val Q3K_COMPACT: Long = 1L shl 0
    const val ROWNORM: Long = 1L shl 1
    const val Q4_DSP_BOUNDARY: Long = 1L shl 2
    const val Q4_BOUNDARY_STEPS: Long = 1L shl 3
    const val MOE_MAP_SLOTS: Long = 1L shl 4
    const val RESIDUAL_PROJ: Long = 1L shl 5

    const val ALL_CURRENT: Long =
        Q3K_COMPACT or ROWNORM or Q4_DSP_BOUNDARY or Q4_BOUNDARY_STEPS or MOE_MAP_SLOTS or RESIDUAL_PROJ

    const val MIN_SUPPORTED_ARCH: Int = 73
    const val MAX_KNOWN_SHIPPED_ARCH: Int = 85
}

/**
 * Probed capability record for a single hardware backend.
 *
 * Field names and semantics align directly with the Tier 1 probe JSON schema so
 * probe profiles can be adapted losslessly with zero Android framework coupling.
 */
data class BackendProbeSnapshot(
    val status: BackendProbeStatus = BackendProbeStatus.UNKNOWN,
    val reasonCode: String = "",
    val smokeOps: Set<String> = emptySet(),
    val failedOps: Set<String> = emptySet(),
    val rawArch: Int = 0,
    val selectedSkel: Int = 0,
    val nHvx: Int = 0,
    val nHmx: Int = 0,
    val vtcmBytes: Long = 0L,
    val capabilitiesMask: Long = 0L,
    val apiVersion: Long = 0L,
    val driverVersion: Long = 0L,
    val vendorId: Int = 0,
    val deviceId: Int = 0,
    val driverId: Int = 0,
    val extensionCount: Int = 0,
    val vmemTier: CapabilityVmemTier = CapabilityVmemTier.UNKNOWN,
    val dma64Supported: Boolean = false,
) {
    fun hasPassedSmokeOp(op: String): Boolean = op in smokeOps

    fun hasFailedSmokeOp(op: String): Boolean = op in failedOps

    companion object {
        fun fromWireMap(raw: Map<String, Any?>?): BackendProbeSnapshot {
            if (raw == null) return BackendProbeSnapshot()
            return BackendProbeSnapshot(
                status = BackendProbeStatus.fromWire(raw["status"] as? String),
                reasonCode = (raw["reason_code"] as? String).orEmpty(),
                smokeOps = wireStringSet(raw["smoke_ops"]),
                failedOps = wireStringSet(raw["failed_ops"]),
                rawArch = wireInt(raw["raw_arch"]),
                selectedSkel = wireInt(raw["selected_skel"]),
                nHvx = wireInt(raw["n_hvx"]),
                nHmx = wireInt(raw["n_hmx"]),
                vtcmBytes = wireLong(raw["vtcm_bytes"]),
                capabilitiesMask = wireLong(raw["capabilities_mask"]),
                apiVersion = wireLong(raw["api_version"]),
                driverVersion = wireLong(raw["driver_version"]),
                vendorId = wireInt(raw["vendor_id"]),
                deviceId = wireInt(raw["device_id"]),
                driverId = wireInt(raw["driver_id"]),
                extensionCount = wireInt(raw["extension_count"]),
                vmemTier = CapabilityVmemTier.fromWire(raw["vmem_tier"] as? String),
                dma64Supported = raw["dma64_supported"] as? Boolean ?: false,
            )
        }
    }
}

/**
 * Pure Kotlin device capability snapshot consumed by [CompatibilityEvaluator].
 *
 * Delegates all RAM-tier classification exclusively to [RamTier.fromBytes] so
 * no memory thresholds are duplicated outside `RamTier.kt` / `common/ram_tier.h`.
 * Dynamic runtime telemetry (available RAM, thermal status, session quarantine)
 * is deliberately excluded here and supplied via [LiveEvaluationContext].
 */
data class DeviceCapabilitySnapshot(
    val schemaVersion: Int = SCHEMA_VERSION,
    val source: String = "STATIC",
    val status: BackendProbeStatus = BackendProbeStatus.UNKNOWN,
    val sdkInt: Int,
    val abi: String,
    val socModel: String = "",
    val ramBytes: Long,
    val shippedSkels: List<Int> = emptyList(),
    val backends: Map<CapabilityBackend, BackendProbeSnapshot> = emptyMap(),
    /**
     * Lowercase ARM64 CPU ISA feature tokens (matching `CpuFeatures`).
     * `null` means CPU feature probing did not succeed (unknown state);
     * an empty set means probing succeeded and reported zero optional extensions
     * (e.g., baseline ARMv8.0).
     */
    val cpuIsaFeatures: Set<String>? = null,
    val osFlavor: String = "",
    val oemQuirks: Set<OemQuirk> = emptySet(),
    val dmabufHardCapMib: Int? = null,
    val vmemTier: CapabilityVmemTier = CapabilityVmemTier.UNKNOWN,
    val unknownFields: Map<String, String> = emptyMap(),
) {
    val ramTier: RamTier
        get() = RamTier.fromBytes(ramBytes)

    val isHyperOsDmabufRiskDevice: Boolean
        get() = OemQuirk.HYPEROS_DMABUF_1536M_CAP in oemQuirks ||
            osFlavor.equals("HYPEROS", ignoreCase = true) ||
            (dmabufHardCapMib != null && dmabufHardCapMib in 1..HYPEROS_DMABUF_RISK_CEILING_MIB)

    /**
     * Resolves the effective Hexagon VMEM tier without ever promoting an
     * unsupported architecture upward.
     */
    fun effectiveVmemTier(): CapabilityVmemTier {
        if (vmemTier != CapabilityVmemTier.UNKNOWN) return vmemTier
        val hexagon = backends[CapabilityBackend.HEXAGON] ?: return CapabilityVmemTier.UNKNOWN
        if (hexagon.vmemTier != CapabilityVmemTier.UNKNOWN) return hexagon.vmemTier
        if (hexagon.rawArch < 0 || hexagon.rawArch in 1 until HexagonCapabilities.MIN_SUPPORTED_ARCH) {
            return CapabilityVmemTier.NONE
        }
        return when (hexagon.status) {
            BackendProbeStatus.NOT_PRESENT,
            BackendProbeStatus.UNSUPPORTED,
            BackendProbeStatus.FAILED,
            -> CapabilityVmemTier.NONE

            BackendProbeStatus.READY -> {
                if (hexagon.selectedSkel < HexagonCapabilities.MIN_SUPPORTED_ARCH) {
                    CapabilityVmemTier.NONE
                } else if (hexagon.rawArch > 0 && hexagon.selectedSkel > hexagon.rawArch) {
                    CapabilityVmemTier.NONE
                } else {
                    val effectiveArch = if (hexagon.rawArch > 0) {
                        minOf(hexagon.rawArch, hexagon.selectedSkel)
                    } else {
                        hexagon.selectedSkel
                    }
                    when {
                        effectiveArch >= 81 && ramTier >= RamTier.RAM_16G -> CapabilityVmemTier.HIGH
                        effectiveArch >= 79 -> CapabilityVmemTier.STANDARD
                        else -> CapabilityVmemTier.CONSTRAINED
                    }
                }
            }

            BackendProbeStatus.UNKNOWN,
            BackendProbeStatus.PENDING,
            -> CapabilityVmemTier.UNKNOWN
        }
    }

    companion object {
        const val SCHEMA_VERSION: Int = 1
        private const val HYPEROS_DMABUF_RISK_CEILING_MIB: Int = 2048

        private val KNOWN_WIRE_KEYS: Set<String> = setOf(
            "schema_version",
            "source",
            "status",
            "sdk_int",
            "abi",
            "soc_model",
            "ram_bytes",
            "shipped_skels",
            "backends",
            "cpu_isa_features",
            "os_flavor",
            "oem_quirks",
            "dmabuf_hard_cap_mib",
            "vmem_tier",
            "cache_fingerprint",
            "reason_code",
            "probe_duration_ms",
        )

        /**
         * Parses a wire-format map matching the Tier 1 `tier1.json` schema.
         * Unknown enum strings fall back to `UNKNOWN` and unrecognized top-level
         * keys are retained in [unknownFields] for forward compatibility.
         */
        @Suppress("UNCHECKED_CAST")
        fun fromWireMap(raw: Map<String, Any?>): DeviceCapabilitySnapshot {
            val backends = LinkedHashMap<CapabilityBackend, BackendProbeSnapshot>()
            val rawBackends = raw["backends"] as? Map<*, *>
            rawBackends?.forEach { (key, value) ->
                val backend = CapabilityBackend.fromWire(key as? String)
                if (backend != CapabilityBackend.UNKNOWN) {
                    backends[backend] = BackendProbeSnapshot.fromWireMap(value as? Map<String, Any?>)
                }
            }

            val cpuFeatures: Set<String>? = when {
                !raw.containsKey("cpu_isa_features") || raw["cpu_isa_features"] == null -> null
                else -> wireStringSet(raw["cpu_isa_features"])
                    .mapTo(LinkedHashSet()) { it.lowercase(Locale.ROOT) }
            }

            val quirks = wireStringSet(raw["oem_quirks"])
                .mapTo(LinkedHashSet()) { OemQuirk.fromWire(it) }

            val unknown = LinkedHashMap<String, String>()
            raw.forEach { (key, value) ->
                if (key !in KNOWN_WIRE_KEYS && value != null) {
                    unknown[key] = value.toString()
                }
            }

            val dmabufCap = (raw["dmabuf_hard_cap_mib"] as? Number)?.toInt()

            return DeviceCapabilitySnapshot(
                schemaVersion = wireInt(raw["schema_version"], default = 0),
                source = (raw["source"] as? String).orEmpty().ifEmpty { "STATIC" },
                status = BackendProbeStatus.fromWire(raw["status"] as? String),
                sdkInt = wireInt(raw["sdk_int"]),
                abi = (raw["abi"] as? String).orEmpty(),
                socModel = (raw["soc_model"] as? String).orEmpty(),
                ramBytes = wireLong(raw["ram_bytes"]),
                shippedSkels = wireIntList(raw["shipped_skels"]).filter { it > 0 },
                backends = backends,
                cpuIsaFeatures = cpuFeatures,
                osFlavor = (raw["os_flavor"] as? String).orEmpty(),
                oemQuirks = quirks,
                dmabufHardCapMib = dmabufCap,
                vmemTier = CapabilityVmemTier.fromWire(raw["vmem_tier"] as? String),
                unknownFields = unknown,
            )
        }
    }
}

/**
 * Ephemeral live evaluation inputs that must never be persisted into the
 * static capability cache.
 */
data class LiveEvaluationContext(
    val availableRamBytes: Long? = null,
    val thermalThrottled: Boolean = false,
    val quarantinedBackends: Set<CapabilityBackend> = emptySet(),
    val userPreferredBackend: CapabilityBackend? = null,
) {
    companion object {
        val NONE: LiveEvaluationContext = LiveEvaluationContext()
    }
}

private fun wireInt(value: Any?, default: Int = 0): Int = when (value) {
    is Number -> value.toInt()
    is String -> value.trim().toIntOrNull() ?: default
    else -> default
}

private fun wireLong(value: Any?, default: Long = 0L): Long = when (value) {
    is Number -> value.toLong()
    is String -> value.trim().toLongOrNull() ?: default
    else -> default
}

private fun wireIntList(value: Any?): List<Int> {
    val items = value as? Iterable<*> ?: return emptyList()
    return items.mapNotNull { item ->
        when (item) {
            is Number -> item.toInt()
            is String -> item.trim().toIntOrNull()
            else -> null
        }
    }.distinct().sorted()
}

private fun wireStringSet(value: Any?): Set<String> {
    val items = value as? Iterable<*> ?: return emptySet()
    val result = LinkedHashSet<String>()
    items.forEach { item ->
        val text = (item as? String)?.trim()
        if (!text.isNullOrEmpty()) {
            result.add(text)
        }
    }
    return result
}
