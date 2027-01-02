package com.mobiinfer.demo

import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ImageResultReseedTest {
    private val npu = RuntimeBackend.NPU_HEXAGON
    private val directModel = ModelInfo.AVAILABLE_MODELS.first { it.id == "sd-moss-image-q4" }
    private val otherModel = ModelInfo.AVAILABLE_MODELS.first { it.id == "sd-moss-image-fp16" }
    private val chatModel = ModelInfo.AVAILABLE_MODELS.first { it.id == "qwen3-vl-4b-instruct" }

    private fun request(prompt: String, model: ModelInfo) =
        ImageRequest(prompt, 512, 768, 4, 1.2f, "low quality", -1, model)

    private val direct = request("flower", directModel).imageResult(20, requestedByModel = false)
        .copy(pngPath = "test.png", seedUsed = 0)
    private val target = ImageReseedTarget(direct, "chat", 12)

    @Test fun onlyCurrentDirectImageWithItsOwnCheckpointCanBeRedrawn() {
        val rows = listOf(direct)
        assertTrue(target.matches("chat", 12, rows, directModel, npu, ImageActivation.READY))
        assertFalse(target.matches("chat", 12, rows, otherModel, npu, ImageActivation.READY))
        assertFalse(target.matches("chat", 12, rows, chatModel, npu, ImageActivation.READY))
        assertFalse(target.matches("chat", 12, rows, directModel, RuntimeBackend.CPU, ImageActivation.READY))
        assertFalse(target.matches("chat", 12, rows, directModel, RuntimeBackend.GPU_VULKAN, ImageActivation.READY))
        assertFalse(target.matches("other", 12, rows, directModel, npu, ImageActivation.READY))
        assertFalse(target.matches("chat", 13, rows, directModel, npu, ImageActivation.READY))
        assertFalse(target.matches("chat", 12, listOf(direct.copy()), directModel, npu, ImageActivation.READY))
        assertFalse(target.matches("chat", 12, emptyList(), directModel, npu, ImageActivation.READY))
    }

    @Test fun imageIsolationDuringRedrawPreparationDoesNotConsumeASeed() = runBlocking {
        var state = ImageActivation.CHECKING
        var reads = 0
        fun current() = directModel.takeIf { target.matches("chat", 12, listOf(direct), it, npu, state) }
        assertNull(current())
        state = ImageActivation.READY
        assertEquals(directModel, current())
        val request = target.prepare(
            activeModel = { current() },
            resourcesReady = { _, _ ->
                reads++
                state = ImageActivation.UNAVAILABLE
                true
            },
            currentSettings = { _, _ -> error("isolation must stop the redraw before creating a request") },
        )
        assertNull(request)
        assertNull(current())
        assertEquals(1, reads)
    }

    @Test fun toolsLegacyDamagedAndUnfinishedRowsCannotRequestANewSeed() {
        for (row in listOf(
            direct.copy(requestedByModel = true), direct.copy(requestedByModel = null),
            direct.copy(seedUsed = null), direct.copy(seedUsed = -1), direct.copy(imageModelId = null),
            direct.copy(pngPath = null), direct.copy(pngPath = "  "),
            direct.copy(error = "failed"), direct.copy(isGenerating = true),
            direct.copy(prompt = " "),
        )) {
            assertFalse(ImageReseedTarget(row, "chat", 12).matches("chat", 12, listOf(row), directModel, npu, ImageActivation.READY))
        }
        val impostor = direct.copy(imageModelId = chatModel.id)
        assertFalse(ImageReseedTarget(impostor, "chat", 12).matches("chat", 12, listOf(impostor), chatModel, npu, ImageActivation.READY))
    }

    @Test fun delayedChecksCannotReseedAfterSwitchOrWhileBusy() = runBlocking {
        var active: ModelInfo? = directModel
        var reads = 0
        suspend fun attempt(ready: suspend () -> Boolean) = target.prepare(
            activeModel = { active },
            resourcesReady = { _, _ -> ready() },
            currentSettings = { prompt, model ->
                reads++
                request(prompt, model)
            },
        )
        assertNull(attempt { false }) // missing PNG, checkpoint, or active API request
        assertNull(attempt {
            active = otherModel
            true
        })
        active = directModel
        assertNull(attempt {
            active = null
            true
        })
        assertNull(attempt { error("Busy or stale rows cannot start work") })
        assertEquals(0, reads)
        active = directModel
        val redraw = requireNotNull(attempt { true })
        assertEquals(1, reads)
        assertEquals(direct.prompt, redraw.prompt)
        assertEquals(directModel, redraw.model)
        assertNotEquals(direct.seedUsed, redraw.seed)
        assertEquals(0L, direct.seedUsed)
    }

    @Test fun switchingDuringPreparationClosesOnlyThePendingRedraw() {
        val pending = direct.copy(id = 21, pngPath = null, seedUsed = null, isGenerating = true)
        val messages = mutableListOf<ChatMessage>(direct, pending)
        assertTrue(failPendingImage(messages, pending.id, "cancelled"))
        assertEquals(direct, messages.first())
        val cancelled = messages.last() as ChatMessage.ImageResult
        assertFalse(cancelled.isGenerating)
        assertEquals("cancelled", cancelled.error)
        assertEquals(1, ConversationStore.messagesJson(messages).length())
        assertFalse(failPendingImage(messages, direct.id, "late"))
        assertFalse(failPendingImage(messages, 99, "stale"))
        assertFalse(failPendingImage(messages, pending.id, "again"))
        assertEquals(direct, messages.first())
        assertEquals(cancelled, messages.last())
    }

    @Test fun stoppedToolPreparationReportsCancelledEvenWithStalePreparationError() {
        assertEquals(
            "cancelled",
            resolveToolPreparationFailureReason(
                jobActive = false,
                lastPreparationError = "stale error",
                cancelledMessage = "cancelled",
                genericFailureMessage = "failed",
            ),
        )
        assertEquals(
            "cancelled",
            resolveToolPreparationFailureReason(
                jobActive = false,
                lastPreparationError = null,
                cancelledMessage = "cancelled",
                genericFailureMessage = "failed",
            ),
        )
        assertEquals(
            "out of memory",
            resolveToolPreparationFailureReason(
                jobActive = true,
                lastPreparationError = "out of memory",
                cancelledMessage = "cancelled",
                genericFailureMessage = "failed",
            ),
        )
        assertEquals(
            "failed",
            resolveToolPreparationFailureReason(
                jobActive = true,
                lastPreparationError = null,
                cancelledMessage = "cancelled",
                genericFailureMessage = "failed",
            ),
        )
    }

    @Test fun stoppingModelRequestedToolDrawClosesImageAndWaitingAssistantReply() {
        val pendingImage = direct.copy(
            id = 30,
            pngPath = null,
            seedUsed = null,
            isGenerating = true,
            requestedByModel = true,
        )
        val waitingReply = ChatMessage.AiMessage(
            id = 31,
            text = "",
            isGenerating = true,
            waitingForImage = true,
        )
        val messages = mutableListOf<ChatMessage>(pendingImage, waitingReply)

        assertTrue(failPendingImage(messages, pendingImage.id, "cancelled"))
        val closedReply = requireNotNull(closePendingImageReply(messages, waitingReply.id, "cancelled"))

        val failedImage = messages[0] as ChatMessage.ImageResult
        assertFalse(failedImage.isGenerating)
        assertEquals("cancelled", failedImage.error)
        assertFalse(closedReply.isGenerating)
        assertFalse(closedReply.waitingForImage)
        assertEquals("cancelled", closedReply.status)
        assertEquals(closedReply, messages[1])

        // Repeated stop / post-cancel cleanup must be an idempotent no-op.
        assertFalse(failPendingImage(messages, pendingImage.id, "again"))
        assertNull(closePendingImageReply(messages, waitingReply.id, "again"))
    }
}
