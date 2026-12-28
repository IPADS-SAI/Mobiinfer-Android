package com.mobiinfer.demo

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CpuFeaturesTest {

    private val snapdragonV82CpuInfo = """
        processor	: 0
        BogoMIPS	: 38.40
        Features	: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp
        CPU implementer	: 0x51

        processor	: 1
        Features	: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp
    """.trimIndent()

    private val legacyArmv80CpuInfo = """
        processor	: 0
        Features	: fp asimd evtstrm aes pmull sha1 sha2 crc32
    """.trimIndent()

    @Test
    fun supportedArmv82DotprodFp16PassesImageGenGate() {
        val features = CpuFeatures.parseFeatures(snapdragonV82CpuInfo)
        assertTrue(CpuFeatures.supportsImageGenCpu(features))
        assertEquals(emptyList<String>(), CpuFeatures.missingImageGenCpuFeatures(features))
        assertNull(CpuFeatures.imageGenCpuUnsupportedReason(features))
    }

    @Test
    fun legacyArmv80CpuRejectedWithMissingFeatureDiagnostics() {
        val features = CpuFeatures.parseFeatures(legacyArmv80CpuInfo)
        assertFalse(CpuFeatures.supportsImageGenCpu(features))
        assertEquals(
            listOf("atomics", "asimdrdm", "asimddp", "fphp", "asimdhp"),
            CpuFeatures.missingImageGenCpuFeatures(features),
        )
        val reason = requireNotNull(CpuFeatures.imageGenCpuUnsupportedReason(features))
        assertTrue(reason.contains("armv8.2-a+dotprod+fp16"))
        assertTrue(reason.contains("asimddp"))
        assertTrue(reason.contains("fphp"))
        assertTrue(reason.contains("asimdhp"))
    }

    @Test
    fun armv80HwcapBitsRejectMissingDotprodFp16I8mmAndBf16() {
        val features = CpuFeatures.featuresFromHwcap(1L shl 7, 0L)
        assertFalse(CpuFeatures.supportsImageGenCpu(features))
        assertTrue(CpuFeatures.missingImageGenCpuFeatures(features).contains("asimddp"))
        assertTrue(CpuFeatures.missingImageGenCpuFeatures(features).contains("fphp"))
        assertTrue(CpuFeatures.missingImageGenCpuFeatures(features).contains("asimdhp"))
        assertFalse("ARMv8.0 HWCAP must not invent I8MM", "i8mm" in features)
        assertFalse("ARMv8.0 HWCAP must not invent BF16", "bf16" in features)
    }

    @Test
    fun fullHwcapFeatureSetMapsToImageGenRequirements() {
        val hwcap = (1L shl 7) or (1L shl 8) or (1L shl 9) or
            (1L shl 10) or (1L shl 12) or (1L shl 20)
        val hwcap2 = (1L shl 13) or (1L shl 14)
        val features = CpuFeatures.featuresFromHwcap(hwcap, hwcap2)
        assertTrue(CpuFeatures.supportsImageGenCpu(features))
        assertEquals(emptyList<String>(), CpuFeatures.missingImageGenCpuFeatures(features))
    }

    @Test
    fun missingSingleRequiredFeatureRejectedIndependently() {
        val full = CpuFeatures.REQUIRED_IMAGEGEN_CPU_FEATURES.toSet()
        for (omitted in CpuFeatures.REQUIRED_IMAGEGEN_CPU_FEATURES) {
            val partial = full - omitted
            assertFalse("Should reject when '$omitted' is missing", CpuFeatures.supportsImageGenCpu(partial))
            assertEquals(listOf(omitted), CpuFeatures.missingImageGenCpuFeatures(partial))
            val reason = CpuFeatures.imageGenCpuUnsupportedReason(partial)
            assertNotNull("Expected unsupported diagnostic when '$omitted' is missing", reason)
            assertTrue("Diagnostic '$reason' should mention '$omitted'", reason!!.contains(omitted))
        }
    }

    @Test
    fun emptyOrNonArmCpuInfoDefersPreDlopenGateToNativeHwcapCheck() {
        val x86CpuInfo = """
            processor	: 0
            flags		: fpu vme de pse tsc msr pae mce cx8
        """.trimIndent()
        val parsed = CpuFeatures.parseFeatures(x86CpuInfo)
        assertTrue(parsed.isEmpty())
        assertFalse(CpuFeatures.supportsImageGenCpu(parsed))
        // Pre-dlopen check defers to authoritative native getauxval(AT_HWCAP) when /proc/cpuinfo has no Features.
        assertNull(CpuFeatures.imageGenCpuUnsupportedReason(parsed))
        assertTrue(CpuFeatures.parseFeatures("Features\t:   \n").isEmpty())
    }

    @Test
    fun heterogeneousCoreFeaturesUseIntersection() {
        val asymmetricCpuInfo = """
            processor	: 0
            Features	: crc32 atomics asimdrdm asimddp fphp asimdhp
            processor	: 1
            Features	: crc32 atomics asimdrdm fphp asimdhp
        """.trimIndent()
        val features = CpuFeatures.parseFeatures(asymmetricCpuInfo)
        assertFalse(CpuFeatures.supportsImageGenCpu(features))
        assertEquals(listOf("asimddp"), CpuFeatures.missingImageGenCpuFeatures(features))
        val reason = requireNotNull(CpuFeatures.imageGenCpuUnsupportedReason(features))
        assertTrue(reason.contains("asimddp"))
    }

    @Test
    fun buildGradleImageGenCpuArchMatchesKotlinGateContract() {
        val gradleFile = listOf(File("build.gradle.kts"), File("app/build.gradle.kts"))
            .firstOrNull { it.isFile }
            ?: error("Unable to locate app/build.gradle.kts from ${File(".").absolutePath}")
        val match = Regex("""val\s+imageGenCpuArmArch\s*=\s*"([^"]+)"""")
            .find(gradleFile.readText())
        assertNotNull("Missing imageGenCpuArmArch in ${gradleFile.path}", match)
        assertEquals(
            "Update CpuFeatures.REQUIRED_IMAGEGEN_CPU_FEATURES when changing imageGenCpuArmArch",
            "armv8.2-a+dotprod+fp16",
            match!!.groupValues[1],
        )
    }

    @Test
    fun preloadGgmlCpuVariantLoadsOptimisedOrFallsBackCleanly() {
        val loadedLibs = mutableListOf<String>()
        val ok = CpuFeatures.preloadGgmlCpuVariant("v86", loadLibrary = { loadedLibs += it })
        assertEquals("v86", ok)
        assertEquals(listOf("ggml-cpu-v86"), loadedLibs)

        loadedLibs.clear()
        val none = CpuFeatures.preloadGgmlCpuVariant(null, loadLibrary = { loadedLibs += it })
        assertNull(none)
        assertTrue(loadedLibs.isEmpty())

        var warned = false
        val missing = CpuFeatures.preloadGgmlCpuVariant(
            variant = "v86",
            loadLibrary = { throw UnsatisfiedLinkError("missing libggml-cpu-v86.so") },
            onWarn = { _, _ -> warned = true },
        )
        assertNull(missing)
        assertTrue(warned)
    }

    @Test
    fun ttsEnginePreloadsGgmlCpuBeforeLoadingMobiinfer() {
        val ttsFile = listOf(
            File("src/main/java/com/mobiinfer/demo/TtsEngine.kt"),
            File("app/src/main/java/com/mobiinfer/demo/TtsEngine.kt"),
        ).firstOrNull { it.isFile }
            ?: error("Unable to locate TtsEngine.kt from ${File(".").absolutePath}")
        val src = ttsFile.readText()
        val preloadIdx = src.indexOf("CpuFeatures.preloadBestGgmlCpu()")
        val loadIdx = src.indexOf("""System.loadLibrary("mobiinfer")""")
        assertTrue("TtsEngine must call CpuFeatures.preloadBestGgmlCpu()", preloadIdx >= 0)
        assertTrue("TtsEngine must load mobiinfer", loadIdx >= 0)
        assertTrue(
            "TtsEngine must preload ggml-cpu BEFORE System.loadLibrary(\"mobiinfer\")",
            preloadIdx < loadIdx,
        )
    }
}
