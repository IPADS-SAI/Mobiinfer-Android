package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class RuntimeCapabilitiesTest {
    @get:Rule val folder = TemporaryFolder()

    companion object {
        private val htp = BackendCapability(
            status = CapabilityStatus.READY, smokeOps = listOf("ADD_F32_64x64"), rawArch = 81,
            selectedSkel = 81, nHvx = 4, nHmx = 1,
        )
        private val vk = BackendCapability(
            status = CapabilityStatus.READY, apiVersion = 1L,
            smokeOps = listOf("RMS_NORM_F32_64", "MUL_MAT_VEC_Q4_K_256"),
        )

        internal fun readyRuntime(hex: BackendCapability = htp, vulkan: BackendCapability = vk): RuntimeCapabilities {
            val device = DeviceCapabilityProfile(
                cacheFingerprint = "private-fingerprint", sdkInt = 35, abi = "arm64-v8a",
                socModel = "SM8850", ramBytes = 16_000_000_000L, shippedSkels = listOf(75, 79, 81),
            ).withBackends(mapOf(ProbeBackend.HEXAGON to hex, ProbeBackend.VULKAN to vulkan))
            return RuntimeCapabilities(
                device, CapabilityProbePolicy.readyMask(device), RuntimeBackend.NPU_HEXAGON,
                temporaryFallback = false, retryHtpOnRestart = false, imageSkels = setOf(81),
                hyperOsDmaBufCapped = false,
            )
        }
    }

    @Test
    fun onlyAnActualMatchingImageSkelCanEnableImageGen() {
        val dir = folder.root
        File(dir, "libggml-htp-v81.so").writeText("chat")
        File(dir, "libggml-htp-img-v81.so").createNewFile()
        File(dir, "libggml-htp-img-v85.so").mkdir()
        File(dir, "libggml-htp-img-v86.so").writeText("unknown")
        assertTrue(RuntimeCapabilities.imageSkels(dir).isEmpty())
        val runtime = readyRuntime()
        assertNull(runtime.copy(imageSkels = emptySet()).imagePolicy(false))
        assertNull(runtime.copy(imageSkels = setOf(85)).imagePolicy(false))
        File(dir, "libggml-htp-img-v81.so").writeText("image")
        val detected = RuntimeCapabilities.imageSkels(dir)
        assertEquals(setOf(81), detected)
        val result = requireNotNull(runtime.copy(imageSkels = detected).imagePolicy(false))
        assertEquals(81, result.arch)
        assertEquals(VmemTier.HIGH, result.vmemTier)
        assertEquals(0, result.flags and VmemTier.FLAG_DUAL_HTP_SUPPORTED)
        assertEquals(VmemTier.HIGH, readyRuntime(htp.copy(rawArch = 87)).imagePolicy(false)?.vmemTier)
        assertNull(readyRuntime(htp.copy(rawArch = 1001)).imagePolicy(false))
    }

    @Test
    fun aReadySiblingOrAnArchitectureHintCannotOverrideTheRealHandshakeAndRegistry() {
        val runtime = readyRuntime()
        val device = requireNotNull(runtime.profile)
        for (broken in listOf(
            htp.copy(rawArch = 0), htp.copy(rawArch = 69), htp.copy(nHvx = 0),
            htp.copy(smokeOps = listOf("unrelated")), htp.copy(failedOps = listOf("failure")),
            htp.copy(status = CapabilityStatus.PENDING), htp.copy(status = CapabilityStatus.UNKNOWN),
            htp.copy(status = CapabilityStatus.FAILED), htp.copy(selectedSkel = 85),
        )) {
            val fallback = readyRuntime(broken).copy(
                activeBackend = RuntimeBackend.GPU_VULKAN, temporaryFallback = true, retryHtpOnRestart = true,
            )
            assertTrue(fallback.admitted(ProbeBackend.VULKAN))
            assertNull(fallback.imagePolicy(false))
            assertNull(readyRuntime(broken).copy(enabledMask = CapabilityProbePolicy.ALL).imagePolicy(false))
        }
        for (invalid in listOf(
            device.copy(abi = "x86_64"), device.copy(sdkInt = 28), device.copy(socModel = "SM8475"),
            device.copy(cacheFingerprint = ""), device.copy(schemaVersion = 1), device.copy(source = "STATIC"),
            device.copy(shippedSkels = emptyList()), device.copy(ramBytes = 6_999_999_999L), null,
        )) assertNull(runtime.copy(profile = invalid).imagePolicy(false))
        assertNull(runtime.copy(enabledMask = CapabilityProbePolicy.VULKAN).imagePolicy(false))
        assertNull(runtime.copy(activeBackend = RuntimeBackend.CPU).imagePolicy(false))
        assertNull(runtime.copy(activeBackend = RuntimeBackend.GPU_VULKAN).imagePolicy(false))
        assertEquals(VmemTier.HIGH, readyRuntime(vulkan = vk.copy(status = CapabilityStatus.FAILED))
            .imagePolicy(false)?.vmemTier)
    }

    @Test
    fun imageFailureDoesNotDisableInferenceOrSurviveTheSession() {
        val runtime = readyRuntime()
        val q = RuntimeBackendQuarantine()
        for (reason in listOf("new_sd_ctx failed", "cancelled", "model file missing", "image_htp_init_failed /path")) {
            q.recordImageInitFailure(reason)
        }
        assertTrue(q.isEmpty())
        q.recordImageInitFailure(RuntimeBackendQuarantine.ReasonCodes.IMAGE_HTP_INIT_FAILED)
        assertNull(runtime.imagePolicy(false, q))
        assertTrue(runtime.admitted(ProbeBackend.HEXAGON))
        assertFalse(q.isQuarantined(RuntimeBackendQuarantine.Backend.HEXAGON))
        assertFalse(q.isQuarantined(RuntimeBackendQuarantine.Backend.VULKAN))
        assertEquals(VmemTier.HIGH, runtime.imagePolicy(false, RuntimeBackendQuarantine())?.vmemTier)
        assertTrue(q.clear(RuntimeBackendQuarantine.Backend.IMAGE_HEXAGON))
        assertEquals(VmemTier.HIGH, runtime.imagePolicy(false, q)?.vmemTier)
    }

    @Test
    fun sendingWaitsForARealDecisionAndLeavesManualModelManagementIndependent() {
        val runtime = readyRuntime()
        assertEquals(ImageActivation.CHECKING, ImageActivation.resolve(false, null))
        assertEquals(ImageActivation.CHECKING, ImageActivation.resolve(false, runtime))
        assertEquals(ImageActivation.UNAVAILABLE, ImageActivation.resolve(true, null))
        val missing = runtime.copy(imageSkels = emptySet())
        assertEquals(ImageActivation.UNAVAILABLE, ImageActivation.resolve(true, missing))
        val model = ModelInfo.AVAILABLE_MODELS.single { it.id == ModelInfo.DEFAULT_IMAGE_MODEL_ID }
        assertTrue(model.isSupportedOn(missing.activeBackend))
        assertEquals(ImageActivation.READY, ImageActivation.resolve(true, runtime))
    }

    @Test
    fun rejectedHandoffClosesOnlyTheStillPendingAssistantAndRetainsItsText() {
        for (waiting in listOf(true, false)) {
            val user = ChatMessage.UserMessage(1, "draw")
            val pending = ChatMessage.AiMessage(2, "caption", isGenerating = true, waitingForImage = waiting)
            val messages = mutableListOf<ChatMessage>(user, pending)
            assertNull(closePendingImageReply(messages, 1, "wrong"))
            assertNull(closePendingImageReply(messages, 3, "missing"))
            val reply = requireNotNull(closePendingImageReply(messages, 2, "unavailable"))
            assertEquals(pending.copy(isGenerating = false, waitingForImage = false, status = "unavailable"), reply)
            assertNull(closePendingImageReply(messages, 2, "late"))
            assertEquals(listOf(user, reply), messages)
        }
    }

    @Test
    fun toolFailureFinishesBlankReplyAndPreservesTheNativeImageError() {
        val failedImage = ChatMessage.ImageResult(
            id = 1, prompt = "a whale", pngPath = null, paramsText = null,
            isGenerating = false, error = "native failure",
        )
        val pending = ChatMessage.AiMessage(2, "", isGenerating = true, waitingForImage = true)
        val messages = mutableListOf<ChatMessage>(failedImage, pending)
        val reply = closePendingImageReply(messages, 2, "draw failed", 1)
        assertEquals(ChatMessage.AiMessage(2, "", status = "draw failed"), reply)
        assertEquals(listOf(failedImage, reply), messages)
    }

    @Test
    fun cancelledToolClosesThePendingImageAndAssistantTogether() {
        val pendingImage = ChatMessage.ImageResult(
            id = 1, prompt = "a whale", pngPath = null, paramsText = null, isGenerating = true,
        )
        val pending = ChatMessage.AiMessage(2, "", isGenerating = true, waitingForImage = true)
        val messages = mutableListOf<ChatMessage>(pendingImage, pending)
        assertNull(closePendingImageReply(messages, 3, "cancelled", 1))
        assertEquals(pendingImage, messages[0])
        closePendingImageReply(messages, 2, "cancelled", 1)
        assertEquals(pendingImage.copy(isGenerating = false, error = "cancelled"), messages[0])
        assertEquals(ChatMessage.AiMessage(2, "", status = "cancelled"), messages[1])
    }

    @Test
    fun imagePressureAndOemCapsApplyOnlyToImageMemory() {
        val runtime = readyRuntime()
        val reduced = requireNotNull(runtime.imagePolicy(true))
        assertEquals(VmemTier.STANDARD, reduced.vmemTier)
        assertEquals(VmemTier.FLAG_LOW_MEMORY_PRESSURE, reduced.flags)
        val capped = requireNotNull(runtime.copy(hyperOsDmaBufCapped = true).imagePolicy(false))
        assertEquals(VmemTier.CONSTRAINED, capped.vmemTier)
        assertEquals(VmemTier.FLAG_HYPEROS_DMABUF_CAP, capped.flags)
        assertEquals(VmemTier.HIGH, runtime.imagePolicy(false)?.vmemTier)
    }
}
