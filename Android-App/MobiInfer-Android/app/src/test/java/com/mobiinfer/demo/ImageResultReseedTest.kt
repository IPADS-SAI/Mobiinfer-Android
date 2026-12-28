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
        assertTrue(target.matches("chat", 12, rows, directModel, npu))
        assertFalse(target.matches("chat", 12, rows, otherModel, npu))
        assertFalse(target.matches("chat", 12, rows, chatModel, npu))
        assertFalse(target.matches("chat", 12, rows, directModel, RuntimeBackend.CPU))
        assertFalse(target.matches("chat", 12, rows, directModel, RuntimeBackend.GPU_VULKAN))
        assertFalse(target.matches("other", 12, rows, directModel, npu))
        assertFalse(target.matches("chat", 13, rows, directModel, npu))
        assertFalse(target.matches("chat", 12, listOf(direct.copy()), directModel, npu))
        assertFalse(target.matches("chat", 12, emptyList(), directModel, npu))
    }

    @Test fun toolsLegacyDamagedAndUnfinishedRowsCannotRequestANewSeed() {
        for (row in listOf(
            direct.copy(requestedByModel = true), direct.copy(requestedByModel = null),
            direct.copy(seedUsed = null), direct.copy(seedUsed = -1), direct.copy(imageModelId = null),
            direct.copy(pngPath = null), direct.copy(pngPath = "  "),
            direct.copy(error = "failed"), direct.copy(isGenerating = true),
            direct.copy(prompt = " "),
        )) {
            assertFalse(ImageReseedTarget(row, "chat", 12).matches("chat", 12, listOf(row), directModel, npu))
        }
        val impostor = direct.copy(imageModelId = chatModel.id)
        assertFalse(ImageReseedTarget(impostor, "chat", 12).matches("chat", 12, listOf(impostor), chatModel, npu))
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
}
