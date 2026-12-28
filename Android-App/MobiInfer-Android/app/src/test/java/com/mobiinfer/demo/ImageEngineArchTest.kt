package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ImageEngineArchTest {

    private val defaultSkels = setOf("v79", "v81", "v85")

    @Test
    fun knownSocsResolveToMatchingShippedSkel() {
        assertEquals("v85", ImageEngine.resolveHexagonArch("SM8975", defaultSkels).first)
        assertEquals("v81", ImageEngine.resolveHexagonArch("SM8850", defaultSkels).first)
        assertEquals("v81", ImageEngine.resolveHexagonArch("SM8845", defaultSkels).first)
        assertEquals("v79", ImageEngine.resolveHexagonArch("SM8750", defaultSkels).first)
    }

    @Test
    fun sm8975FallsBackDownwardWhenV85NotShipped() {
        val (arch, reason) = ImageEngine.resolveHexagonArch("SM8975", setOf("v79", "v81"))
        assertEquals("v81", arch)
        assertTrue(reason.contains("v85") && reason.contains("v81"))
    }

    @Test
    fun unrecognisedSocDefersToDspAutoDetect() {
        val (arch, reason) = ImageEngine.resolveHexagonArch("SM9999", defaultSkels)
        assertNull(arch)
        assertTrue(reason.contains("SM9999"))
        assertTrue(reason.contains("auto-detect"))
    }

    @Test
    fun olderSocWithoutCompatibleSkelDoesNotForceNewerIsa() {
        val (arch, _) = ImageEngine.resolveHexagonArch("SM8650", defaultSkels)
        assertNull(arch)
        // If v75 skel IS present, it is selected directly.
        assertEquals("v75", ImageEngine.resolveHexagonArch("SM8650", defaultSkels + "v75").first)
    }

    @Test
    fun defaultShippedSkelsIncludeLegacyV73AndV75() {
        assertEquals("v73", ImageEngine.resolveHexagonArch("SM8550").first)
        assertEquals("v75", ImageEngine.resolveHexagonArch("SM8650").first)
    }

    @Test
    fun socMatchingUsesTokenBoundaries() {
        // Variant suffixes are accepted, but longer numeric tokens must not false-match.
        assertEquals("v79", ImageEngine.resolveHexagonArch("SM8750-AB", defaultSkels).first)
        assertEquals("v73", ImageEngine.resolveHexagonArch("SM8550P").first)
        assertNull(ImageEngine.resolveHexagonArch("SM86500").first)
        assertNull(ImageEngine.resolveHexagonArch("XSM8750", defaultSkels).first)
    }

    @Test
    fun legacyHexagonAndApi28AreRejectedBeforeNativeLoad() {
        assertTrue(requireNotNull(imageNativeUnsupportedDeviceReason(28, "SM8550")).contains("API 29"))
        assertTrue(requireNotNull(imageNativeUnsupportedDeviceReason(35, "SM8350")).contains("v68"))
        assertTrue(requireNotNull(imageNativeUnsupportedDeviceReason(35, "SM8450")).contains("v69"))
        assertTrue(requireNotNull(imageNativeUnsupportedDeviceReason(35, "SM8550", "HTP0 (v69)")).contains("v69"))
        assertNull(imageNativeUnsupportedDeviceReason(35, "SM8845", "HTP0 (v81)"))
    }

    @Test
    fun nonQualcommDeviceMayUseCpuFallback() {
        assertNull(imageNativeUnsupportedDeviceReason(35, "MT6991"))
    }

    @Test
    fun defaultBackendMatchesAllHtp0Contract() {
        assertEquals("diffusion=HTP0,te=HTP0,vae=HTP0", ImageEngine.DEFAULT_BACKEND)
        assertEquals(ImageEngine.DEFAULT_BACKEND, ImageModelSession("m", "/m").backend)
    }
}
