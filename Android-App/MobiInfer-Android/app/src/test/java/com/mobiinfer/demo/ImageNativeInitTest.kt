package com.mobiinfer.demo

import java.util.concurrent.CancellationException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

class ImageNativeInitTest {
    @Test fun unsupportedDeviceFailsBeforeDlopen() {
        val events = mutableListOf<String>()
        val result = imageNativeInitWithDeviceGate(
            sdkInt = 28,
            socModel = "SM8450",
            backendDescription = "",
            unavailable = { error("unused") },
            preLoadCpuUnsupportedReason = { events += "cpu"; null },
            loadLibrary = { events += "dlopen" },
            nativeCpuUnsupportedReason = { events += "native"; null },
            configureRuntime = { events += "configure" },
        )
        assertTrue(result is ImageState.Error)
        assertTrue(requireNotNull((result as ImageState.Error).exception.message).contains("API 29"))
        assertTrue(events.isEmpty())
    }

    @Test fun legacyHexagonFailsBeforeCpuProbeOrDlopenEvenWithConflictingReports() {
        for ((soc, description, expected) in listOf(
            Triple("SM8350", "", 68),
            Triple("QTI sm8450-ab", "HTP0 (v73)", 69),
            Triple("SM8475P", "CPU", 69),
            Triple("SM8845", "Hexagon NPU (v66)", 66),
            Triple("SM8550", "HTP0 (v69)", 69),
        )) {
            val result = imageNativeInitWithDeviceGate(
                sdkInt = 29,
                socModel = soc,
                backendDescription = description,
                unavailable = { error("unused") },
                preLoadCpuUnsupportedReason = { error("unexpected CPU probe") },
                loadLibrary = { error("unexpected dlopen") },
                nativeCpuUnsupportedReason = { error("unexpected native probe") },
                configureRuntime = { error("unexpected runtime setup") },
            )
            val failure = (result as ImageState.Error).exception
            assertTrue(failure is UnsupportedOperationException)
            assertTrue("$soc / $description", failure.message.orEmpty().contains("v$expected"))
        }
    }

    @Test fun api29WithNonHexagonBackendStillChecksCpuBeforeLoadingImageGen() {
        val events = mutableListOf<String>()
        val result = imageNativeInitWithDeviceGate(
            sdkInt = 29,
            socModel = "MT6991",
            backendDescription = "Vulkan GPU (driver v69)",
            unavailable = { error("unused") },
            preLoadCpuUnsupportedReason = { events += "cpu"; null },
            loadLibrary = { events += "dlopen" },
            nativeCpuUnsupportedReason = { events += "native"; null },
            configureRuntime = { events += "configure" },
        )
        assertEquals(ImageState.Initialized, result)
        assertEquals(listOf("cpu", "dlopen", "native", "configure"), events)
    }

    @Test fun missingLibraryAndJniSymbolsAreRecoverable() {
        for (diagnostic in listOf("dlopen failed: libimagegen.so not found", "No implementation found for nativeSetenv")) {
            val cause = UnsatisfiedLinkError(diagnostic)
            val failure = requireNotNull(imageNativeInitError({ "Install the full build" }) { throw cause })
            assertEquals("Install the full build", failure.exception.message)
            assertSame(cause, failure.exception.cause)
        }
    }

    @Test fun loadedLibraryNeedsNoFallback() {
        assertNull(imageNativeInitError({ error("unused") }) {})
    }

    @Test fun ordinaryExceptionsKeepTheirDetails() {
        val cause = IllegalStateException("setup failed")
        assertSame(cause, imageNativeInitError({ "unused" }) { throw cause }?.exception)
    }

    @Test(expected = CancellationException::class)
    fun cancellationPropagates() {
        imageNativeInitError({ "unused" }) { throw CancellationException() }
    }

    @Test(expected = OutOfMemoryError::class)
    fun fatalVmErrorsPropagate() {
        imageNativeInitError({ "unused" }) { throw OutOfMemoryError() }
    }

    @Test fun supportedCpuPassesBothGatesAndConfiguresRuntime() {
        val events = mutableListOf<String>()
        val supportedFeatures = setOf("crc32", "atomics", "asimdrdm", "asimddp", "fphp", "asimdhp")
        val result = imageNativeInitWithCpuGate(
            unavailable = { error("unused") },
            preLoadCpuUnsupportedReason = {
                events += "pre-check"
                CpuFeatures.imageGenCpuUnsupportedReason(supportedFeatures)
            },
            loadLibrary = { events += "dlopen" },
            nativeCpuUnsupportedReason = {
                events += "native-hwcap-check"
                null
            },
            configureRuntime = { events += "configure" },
        )
        assertSame(ImageState.Initialized, result)
        assertEquals(listOf("pre-check", "dlopen", "native-hwcap-check", "configure"), events)
    }

    @Test fun unsupportedCpuFailsBeforeDlopenWithoutTouchingNativeCode() {
        var dlopenCalled = false
        var nativeCheckCalled = false
        var configureCalled = false
        val legacyArmv80Features = setOf("fp", "asimd", "evtstrm", "aes", "pmull", "sha1", "sha2", "crc32")

        val failure = requireNotNull(
            imageNativeInitWithCpuGate(
                unavailable = { error("unused") },
                preLoadCpuUnsupportedReason = { CpuFeatures.imageGenCpuUnsupportedReason(legacyArmv80Features) },
                loadLibrary = { dlopenCalled = true },
                nativeCpuUnsupportedReason = {
                    nativeCheckCalled = true
                    null
                },
                configureRuntime = { configureCalled = true },
            ) as? ImageState.Error,
        )

        assertTrue(failure.exception is UnsupportedOperationException)
        val msg = requireNotNull(failure.exception.message)
        assertTrue("Expected missing dotprod in '$msg'", msg.contains("asimddp"))
        assertTrue("Expected missing fphp in '$msg'", msg.contains("fphp"))
        assertTrue("Expected missing asimdhp in '$msg'", msg.contains("asimdhp"))
        assertFalse("dlopen must not run on unsupported CPU", dlopenCalled)
        assertFalse("native check must not run when pre-check fails", nativeCheckCalled)
        assertFalse("runtime configure must not run on unsupported CPU", configureCalled)
    }

    @Test fun successfulZeroMaskRejectsImageGenBeforeDlopen() {
        val features = CpuFeatures.readFeatures({}, { 0L }, { error("zero is a successful probe") })
        assertEquals(emptySet<String>(), features)
        val failure = imageNativeInitWithCpuGate(
            unavailable = { error("unused") },
            preLoadCpuUnsupportedReason = { CpuFeatures.imageGenCpuUnsupportedReason(features) },
            loadLibrary = { error("unsupported CPU must fail before loading ImageGen") },
            nativeCpuUnsupportedReason = { error("unused") },
            configureRuntime = { error("unused") },
        ) as ImageState.Error
        assertTrue(failure.exception is UnsupportedOperationException)
        assertTrue(failure.exception.message.orEmpty().contains("asimddp"))
    }

    @Test fun restrictedCpuInfoFallsThroughToAuthoritativeNativeHwcapGate() {
        var dlopenCalled = false
        var configureCalled = false
        val nativeReason = "ImageGen CPU backend compiled for 'armv8.2-a+dotprod+fp16' requires unsupported ARM64 CPU features: asimddp (dotprod)"

        val failure = requireNotNull(
            imageNativeInitWithCpuGate(
                unavailable = { error("unused") },
                preLoadCpuUnsupportedReason = {
                    val unknown = CpuFeatures.readFeatures({}, { -1L }, { throw SecurityException() })
                    CpuFeatures.imageGenCpuUnsupportedReason(unknown)
                },
                loadLibrary = { dlopenCalled = true },
                nativeCpuUnsupportedReason = { nativeReason },
                configureRuntime = { configureCalled = true },
            ) as? ImageState.Error,
        )

        assertTrue("dlopen should load baseline libimagegen.so to query kernel AT_HWCAP", dlopenCalled)
        assertFalse("runtime configure must not run when kernel AT_HWCAP gate rejects CPU", configureCalled)
        assertTrue(failure.exception is UnsupportedOperationException)
        assertEquals(nativeReason, failure.exception.message)
    }
}
