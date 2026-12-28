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
    fun armv80NativeMaskRejectsMissingDotprodFp16I8mmAndBf16() {
        val features = CpuFeatures.featuresFromNativeMask(1L)
        assertEquals(setOf("crc32"), features)
        assertFalse(CpuFeatures.supportsImageGenCpu(features))
        assertTrue(CpuFeatures.missingImageGenCpuFeatures(features).contains("asimddp"))
        assertTrue(CpuFeatures.missingImageGenCpuFeatures(features).contains("fphp"))
        assertTrue(CpuFeatures.missingImageGenCpuFeatures(features).contains("asimdhp"))
        assertFalse("ARMv8.0 HWCAP must not invent I8MM", "i8mm" in features)
        assertFalse("ARMv8.0 HWCAP must not invent BF16", "bf16" in features)
    }

    @Test
    fun fullNativeMaskMapsToImageGenRequirements() {
        val features = CpuFeatures.featuresFromNativeMask(0xffL)
        assertTrue(CpuFeatures.supportsImageGenCpu(features))
        assertEquals(emptyList<String>(), CpuFeatures.missingImageGenCpuFeatures(features))
    }

    @Test
    fun standaloneProbeSelectsV86BeforeGgmlLoadsWithoutReadingProc() {
        val calls = mutableListOf<String>()
        val features = requireNotNull(CpuFeatures.readFeatures(
            loadLibrary = { calls += it },
            nativeMask = { calls += "getauxval"; 0xc0L },
            cpuInfo = { error("successful native probe must skip cpuinfo") },
        ))
        assertEquals(setOf("i8mm", "bf16"), features)
        CpuFeatures.preloadGgmlCpuVariant(CpuFeatures.bestGgmlCpuVariant(features), { calls += it })
        assertEquals(listOf("mobi_cpu_probe", "getauxval", "ggml-cpu-v86"), calls)
    }

    @Test
    fun missingProbeLibraryFallsBackToCpuInfo() {
        val features = CpuFeatures.readFeatures(
            loadLibrary = { throw UnsatisfiedLinkError("missing probe") },
            nativeMask = { error("must not call unloaded native code") },
            cpuInfo = { snapdragonV82CpuInfo },
        )
        assertEquals(CpuFeatures.parseFeatures(snapdragonV82CpuInfo), features)
        assertNull(CpuFeatures.bestGgmlCpuVariant(requireNotNull(features)))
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
        val unavailable = CpuFeatures.readFeatures({}, { -1L }, { x86CpuInfo })
        assertNull(unavailable)
        assertNull(CpuFeatures.imageGenCpuUnsupportedReason(unavailable))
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
    fun engineEntrypointsPreloadGgmlCpuBeforeLoadingMobiinfer() {
        val engines = listOf(
            "LlamaEngine" to """System.loadLibrary("mobiinfer")""",
            "TtsEngine" to """System.loadLibrary("mobiinfer")""",
            "ImageEngine" to "nativeInitEx(",
        )
        for ((engine, load) in engines) {
            val path = "src/main/java/com/mobiinfer/demo/$engine.kt"
            val src = listOf(File(path), File("app/$path")).first { it.isFile }.readText()
            val preloadIdx = src.indexOf("CpuFeatures.preloadBestGgmlCpu()")
            val loadIdx = src.lastIndexOf(load)
            assertTrue("$engine must preload ggml-cpu before $load", preloadIdx in 0 until loadIdx)
        }
    }
}
