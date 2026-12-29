package com.mobiinfer.demo

import java.util.Locale

/**
 * Explicit 4-tier Hexagon VMEM budget classification shared across runtime
 * consumers (LLM/MoE, ImageGen C ABI, and diagnostic snapshots).
 *
 * Wire invariant: [nativeCode] MUST match `enum imagegen_vmem_tier` in
 * `tools/imagegen/imagegen.h` 1-to-1 (`NONE=0`, `CONSTRAINED=1`, `STANDARD=2`,
 * `HIGH=3`).
 *
 * Policy invariant: never duplicates RAM byte thresholds — all physical RAM
 * classification delegates to [RamTier].
 */
enum class VmemTier(val nativeCode: Int) {
    NONE(0),
    CONSTRAINED(1),
    STANDARD(2),
    HIGH(3);

    data class SessionPolicy(
        val vmemTier: VmemTier,
        val recommendedHtpSessions: Int,
        val forceVaeTiling: Boolean,
        val recommendedTileSize: Int,
        val hyperOsDmaBufCapped: Boolean,
        val lowMemoryClamped: Boolean,
    )

    companion object {
        const val POLICY_VERSION = 1
        const val MIN_SUPPORTED_HEXAGON_ARCH = 73
        const val MAX_SUPPORTED_HEXAGON_ARCH = 1000

        // Bitflags aligned 1-to-1 with IMAGEGEN_CAP_FLAG_* in tools/imagegen/imagegen.h.
        const val FLAG_NONE = 0
        const val FLAG_HYPEROS_DMABUF_CAP = 1 shl 0
        const val FLAG_DUAL_HTP_SUPPORTED = 1 shl 1
        const val FLAG_HEXAGON_QUARANTINED = 1 shl 2
        const val FLAG_VULKAN_QUARANTINED = 1 shl 3
        const val FLAG_LOW_MEMORY_PRESSURE = 1 shl 4

        fun fromNativeCode(code: Int): VmemTier =
            entries.firstOrNull { it.nativeCode == code } ?: NONE

        fun fromWire(value: String?): VmemTier {
            val cleaned = value?.trim()?.uppercase(Locale.US).orEmpty()
            if (cleaned.isEmpty()) return NONE
            entries.firstOrNull { it.name == cleaned }?.let { return it }
            cleaned.toIntOrNull()?.let { numeric ->
                return fromNativeCode(numeric)
            }
            return NONE
        }

        /**
         * Derives the explicit VMEM tier from the hardware Hexagon architecture
         * version and unified [RamTier], mirroring `imagegen_policy::derive_vmem_tier`
         * in `tools/imagegen/image_policy.h`.
         *
         * Never clamps unsupported architectures (`< 73`, including `v68`/`v69`)
         * upward to `v73`.
         */
        fun resolve(
            hexagonArchVersion: Int,
            ramTier: RamTier,
            hyperOsDmaBufCapped: Boolean = false,
            hexagonQuarantined: Boolean = false,
            lowMemoryPressure: Boolean = false,
        ): VmemTier {
            if (hexagonQuarantined) return NONE
            if (hexagonArchVersion < MIN_SUPPORTED_HEXAGON_ARCH ||
                hexagonArchVersion > MAX_SUPPORTED_HEXAGON_ARCH
            ) {
                return NONE
            }
            if (ramTier == RamTier.RAM_LE_6G) return NONE

            var tier = when {
                ramTier == RamTier.UNKNOWN || ramTier == RamTier.RAM_8G -> CONSTRAINED
                hexagonArchVersion >= 81 -> when (ramTier) {
                    RamTier.RAM_16G, RamTier.RAM_24G_PLUS -> HIGH
                    else -> STANDARD
                }
                hexagonArchVersion >= 79 -> STANDARD
                hexagonArchVersion >= 75 -> when (ramTier) {
                    RamTier.RAM_16G, RamTier.RAM_24G_PLUS -> STANDARD
                    else -> CONSTRAINED
                }
                else -> CONSTRAINED
            }

            if (hyperOsDmaBufCapped && tier.nativeCode > CONSTRAINED.nativeCode) {
                tier = CONSTRAINED
            }
            if (lowMemoryPressure) {
                tier = when (tier) {
                    HIGH -> STANDARD
                    STANDARD -> CONSTRAINED
                    CONSTRAINED -> CONSTRAINED
                    NONE -> NONE
                }
            }
            return tier
        }

        fun resolve(
            hexagonArch: HexagonArch?,
            ramTier: RamTier,
            hyperOsDmaBufCapped: Boolean = false,
            hexagonQuarantined: Boolean = false,
            lowMemoryPressure: Boolean = false,
        ): VmemTier = resolve(
            hexagonArchVersion = hexagonArch?.version ?: 0,
            ramTier = ramTier,
            hyperOsDmaBufCapped = hyperOsDmaBufCapped,
            hexagonQuarantined = hexagonQuarantined,
            lowMemoryPressure = lowMemoryPressure,
        )

        fun resolveFromRamBytes(
            hexagonArchVersion: Int,
            totalRamBytes: Long,
            hyperOsDmaBufCapped: Boolean = false,
            hexagonQuarantined: Boolean = false,
            lowMemoryPressure: Boolean = false,
        ): VmemTier = resolve(
            hexagonArchVersion = hexagonArchVersion,
            ramTier = RamTier.fromBytes(totalRamBytes),
            hyperOsDmaBufCapped = hyperOsDmaBufCapped,
            hexagonQuarantined = hexagonQuarantined,
            lowMemoryPressure = lowMemoryPressure,
        )

        fun resolveFromDecimalMb(
            hexagonArchVersion: Int,
            totalRamMb: Long,
            hyperOsDmaBufCapped: Boolean = false,
            hexagonQuarantined: Boolean = false,
            lowMemoryPressure: Boolean = false,
        ): VmemTier = resolve(
            hexagonArchVersion = hexagonArchVersion,
            ramTier = RamTier.fromDecimalMb(totalRamMb),
            hyperOsDmaBufCapped = hyperOsDmaBufCapped,
            hexagonQuarantined = hexagonQuarantined,
            lowMemoryPressure = lowMemoryPressure,
        )

        /**
         * Derives the full Hexagon VMEM & session policy matching C++
         * `imagegen_policy::resolve_capability_policy_v1`.
         */
        fun resolveSessionPolicy(
            hexagonArchVersion: Int,
            ramTier: RamTier,
            dualHtpSupported: Boolean = false,
            hyperOsDmaBufCapped: Boolean = false,
            hexagonQuarantined: Boolean = false,
            lowMemoryPressure: Boolean = false,
        ): SessionPolicy {
            val tier = resolve(
                hexagonArchVersion = hexagonArchVersion,
                ramTier = ramTier,
                hyperOsDmaBufCapped = hyperOsDmaBufCapped,
                hexagonQuarantined = hexagonQuarantined,
                lowMemoryPressure = lowMemoryPressure,
            )
            if (tier == NONE) {
                return SessionPolicy(
                    vmemTier = NONE,
                    recommendedHtpSessions = 0,
                    forceVaeTiling = true,
                    recommendedTileSize = 256,
                    hyperOsDmaBufCapped = false,
                    lowMemoryClamped = false,
                )
            }
            val canDual = dualHtpSupported &&
                !hyperOsDmaBufCapped &&
                !lowMemoryPressure &&
                tier.nativeCode >= STANDARD.nativeCode &&
                (ramTier == RamTier.UNKNOWN || ramTier.ordinal >= RamTier.RAM_12G.ordinal)
            val sessions = if (canDual) 2 else 1
            val forceTiling = tier != HIGH || hyperOsDmaBufCapped || lowMemoryPressure
            val tileSize = when {
                !forceTiling -> 0
                tier == STANDARD && !hyperOsDmaBufCapped && hexagonArchVersion >= 81 -> 576
                tier == STANDARD && !hyperOsDmaBufCapped -> 384
                else -> 256
            }
            return SessionPolicy(
                vmemTier = tier,
                recommendedHtpSessions = sessions,
                forceVaeTiling = forceTiling,
                recommendedTileSize = tileSize,
                hyperOsDmaBufCapped = hyperOsDmaBufCapped,
                lowMemoryClamped = lowMemoryPressure,
            )
        }
    }
}
