package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class VmemTierTest {

    @Test
    fun nativeCodesAndWireValuesStayAlignedWithCppImageGenHeader() {
        assertEquals(0, VmemTier.NONE.nativeCode)
        assertEquals(1, VmemTier.CONSTRAINED.nativeCode)
        assertEquals(2, VmemTier.STANDARD.nativeCode)
        assertEquals(3, VmemTier.HIGH.nativeCode)

        assertEquals(VmemTier.NONE, VmemTier.fromNativeCode(0))
        assertEquals(VmemTier.CONSTRAINED, VmemTier.fromNativeCode(1))
        assertEquals(VmemTier.STANDARD, VmemTier.fromNativeCode(2))
        assertEquals(VmemTier.HIGH, VmemTier.fromNativeCode(3))
        assertEquals(VmemTier.NONE, VmemTier.fromNativeCode(-1))
        assertEquals(VmemTier.NONE, VmemTier.fromNativeCode(99))

        assertEquals(VmemTier.STANDARD, VmemTier.fromWire("standard"))
        assertEquals(VmemTier.HIGH, VmemTier.fromWire(" HIGH "))
        assertEquals(VmemTier.CONSTRAINED, VmemTier.fromWire("1"))
        assertEquals(VmemTier.NONE, VmemTier.fromWire("FUTURE_TIER_9"))
        assertEquals(VmemTier.NONE, VmemTier.fromWire(null))

        // Cross-language contract guard: parse tools/imagegen/imagegen.h directly and
        // assert every C enum value and capability flag bit matches VmemTier.kt 1:1.
        val header = locateRepoFile("tools/imagegen/imagegen.h")
        assertTrue("Expected tools/imagegen/imagegen.h to exist", header.isFile)
        val text = header.readText(Charsets.UTF_8)
        assertTrue(text.contains("IMAGEGEN_VMEM_TIER_NONE        = ${VmemTier.NONE.nativeCode}"))
        assertTrue(text.contains("IMAGEGEN_VMEM_TIER_CONSTRAINED = ${VmemTier.CONSTRAINED.nativeCode}"))
        assertTrue(text.contains("IMAGEGEN_VMEM_TIER_STANDARD    = ${VmemTier.STANDARD.nativeCode}"))
        assertTrue(text.contains("IMAGEGEN_VMEM_TIER_HIGH        = ${VmemTier.HIGH.nativeCode}"))
        assertTrue(text.contains("IMAGEGEN_CAP_FLAG_HYPEROS_DMABUF_CAP  = 1u << 0"))
        assertTrue(text.contains("IMAGEGEN_CAP_FLAG_DUAL_HTP_SUPPORTED  = 1u << 1"))
        assertTrue(text.contains("IMAGEGEN_CAP_FLAG_HEXAGON_QUARANTINED = 1u << 2"))
        assertTrue(text.contains("IMAGEGEN_CAP_FLAG_VULKAN_QUARANTINED  = 1u << 3"))
        assertTrue(text.contains("IMAGEGEN_CAP_FLAG_LOW_MEMORY_PRESSURE = 1u << 4"))

        // Single-source-of-truth guard: VmemTier.kt must delegate to RamTier, never duplicate RAM byte constants.
        val vmemSource = locateRepoFile(
            "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/VmemTier.kt"
        ).readText(Charsets.UTF_8)
        assertFalse(vmemSource.contains("14_000_000_000"))
        assertFalse(vmemSource.contains("11_000_000_000"))
        assertFalse(vmemSource.contains("20_000_000_000"))
        assertFalse(vmemSource.contains("7_000_000_000"))
    }

    @Test
    fun rejectsUnsupportedLowArchesAndDelegatesRamThresholdsToRamTier() {
        // v68 / v69 / v72 / 0 / negative / implausible arch must ALWAYS resolve to NONE (zero upward clamp).
        for (arch in listOf(-1, 0, 68, 69, 72, 1001)) {
            assertEquals(
                "arch=$arch must resolve to NONE",
                VmemTier.NONE,
                VmemTier.resolve(arch, RamTier.RAM_24G_PLUS),
            )
        }

        // <= 6 GB RAM always resolves to NONE even on v81/v85.
        assertEquals(VmemTier.NONE, VmemTier.resolveFromDecimalMb(81, 6_000L))
        assertEquals(VmemTier.NONE, VmemTier.resolve(85, RamTier.RAM_LE_6G))

        // v73 stays CONSTRAINED regardless of host RAM (>= 8 GB).
        assertEquals(VmemTier.CONSTRAINED, VmemTier.resolve(73, RamTier.RAM_8G))
        assertEquals(VmemTier.CONSTRAINED, VmemTier.resolve(73, RamTier.RAM_24G_PLUS))

        // v75 differentiates <=12G (CONSTRAINED) vs >=16G (STANDARD).
        assertEquals(VmemTier.CONSTRAINED, VmemTier.resolve(75, RamTier.RAM_8G))
        assertEquals(VmemTier.CONSTRAINED, VmemTier.resolve(75, RamTier.RAM_12G))
        assertEquals(VmemTier.STANDARD, VmemTier.resolve(75, RamTier.RAM_16G))
        assertEquals(VmemTier.STANDARD, VmemTier.resolve(75, RamTier.RAM_24G_PLUS))

        // v79 differentiates 8G (CONSTRAINED) vs >=12G (STANDARD).
        assertEquals(VmemTier.CONSTRAINED, VmemTier.resolve(79, RamTier.RAM_8G))
        assertEquals(VmemTier.STANDARD, VmemTier.resolve(79, RamTier.RAM_12G))
        assertEquals(VmemTier.STANDARD, VmemTier.resolve(79, RamTier.RAM_16G))

        // v81 / v85 / future v87 differentiate 8G (CONSTRAINED) / 12G (STANDARD) / 16G+ (HIGH).
        for (arch in listOf(81, 85, 87)) {
            assertEquals(VmemTier.CONSTRAINED, VmemTier.resolve(arch, RamTier.RAM_8G))
            assertEquals(VmemTier.STANDARD, VmemTier.resolve(arch, RamTier.RAM_12G))
            assertEquals(VmemTier.HIGH, VmemTier.resolve(arch, RamTier.RAM_16G))
            assertEquals(VmemTier.HIGH, VmemTier.resolve(arch, RamTier.RAM_24G_PLUS))
        }

        // Byte-based overload delegates directly to RamTier.fromBytes.
        assertEquals(VmemTier.HIGH, VmemTier.resolveFromRamBytes(81, 16_000_000_000L))
        assertEquals(VmemTier.STANDARD, VmemTier.resolveFromRamBytes(81, 12_000_000_000L))
        assertEquals(VmemTier.CONSTRAINED, VmemTier.resolve(HexagonArch.V73, RamTier.RAM_12G))
        assertEquals(VmemTier.NONE, VmemTier.resolve(null as HexagonArch?, RamTier.RAM_16G))
    }

    @Test
    fun enforcesHyperOsDmaBufCapLowMemoryStepDownAndSessionPolicy() {
        // HyperOS DMA-BUF cap clamps HIGH/STANDARD down to CONSTRAINED and suppresses dual HTP.
        val hyperOsPolicy = VmemTier.resolveSessionPolicy(
            hexagonArchVersion = 81,
            ramTier = RamTier.RAM_16G,
            dualHtpSupported = true,
            hyperOsDmaBufCapped = true,
        )
        assertEquals(VmemTier.CONSTRAINED, hyperOsPolicy.vmemTier)
        assertEquals(1, hyperOsPolicy.recommendedHtpSessions)
        assertTrue(hyperOsPolicy.forceVaeTiling)
        assertEquals(256, hyperOsPolicy.recommendedTileSize)
        assertTrue(hyperOsPolicy.hyperOsDmaBufCapped)

        // Uncapped v81 16 GB + dual HTP unlocks HIGH tier, untiled VAE, and 2 sessions.
        val highPolicy = VmemTier.resolveSessionPolicy(
            hexagonArchVersion = 81,
            ramTier = RamTier.RAM_16G,
            dualHtpSupported = true,
        )
        assertEquals(VmemTier.HIGH, highPolicy.vmemTier)
        assertEquals(2, highPolicy.recommendedHtpSessions)
        assertFalse(highPolicy.forceVaeTiling)
        assertEquals(0, highPolicy.recommendedTileSize)

        // Low-memory pressure steps HIGH -> STANDARD, disables dual HTP, and enables tiling.
        val lowMemPolicy = VmemTier.resolveSessionPolicy(
            hexagonArchVersion = 81,
            ramTier = RamTier.RAM_16G,
            dualHtpSupported = true,
            lowMemoryPressure = true,
        )
        assertEquals(VmemTier.STANDARD, lowMemPolicy.vmemTier)
        assertEquals(1, lowMemPolicy.recommendedHtpSessions)
        assertTrue(lowMemPolicy.forceVaeTiling)
        assertEquals(576, lowMemPolicy.recommendedTileSize)
        assertTrue(lowMemPolicy.lowMemoryClamped)

        // Quarantined Hexagon yields NONE and 0 sessions.
        val quarantined = VmemTier.resolveSessionPolicy(
            hexagonArchVersion = 81,
            ramTier = RamTier.RAM_24G_PLUS,
            hexagonQuarantined = true,
        )
        assertEquals(VmemTier.NONE, quarantined.vmemTier)
        assertEquals(0, quarantined.recommendedHtpSessions)
    }

    private fun locateRepoFile(relativePath: String): File {
        var dir: File? = File(System.getProperty("user.dir") ?: ".").canonicalFile
        while (dir != null) {
            val candidate = File(dir, relativePath)
            if (candidate.exists()) return candidate
            dir = dir.parentFile
        }
        error("Could not locate $relativePath from ${System.getProperty("user.dir")}")
    }
}
