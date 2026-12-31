package com.mobiinfer.demo

import com.mobiinfer.demo.model.definitions.PORTABLE_DEFAULT_ID
import com.mobiinfer.demo.model.definitions.QWEN4_DEFAULT_ID
import org.json.JSONArray
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ChatReplyBackendTest {
    @get:Rule val temp = TemporaryFolder()

    private val gpu = RuntimeBackend.GPU_VULKAN
    private val cpu = RuntimeBackend.CPU
    private val selected = requireNotNull(ModelInfo.findModelFor(PORTABLE_DEFAULT_ID, gpu))

    private fun reopen(json: JSONArray): List<ChatMessage.AiMessage> {
        val file = temp.newFile()
        file.writeText(json.toString())
        return requireNotNull(ConversationStore.readMessages(file)).filterIsInstance<ChatMessage.AiMessage>()
    }

    @Test fun automaticAndNativeFallbackKeepTheSameWeightsAndDoNotRelabelTheSelection() {
        for (id in listOf(PORTABLE_DEFAULT_ID, QWEN4_DEFAULT_ID)) {
            val original = requireNotNull(ModelInfo.findModelFor(id, gpu))
            val loaded = requireNotNull(original.forLoadedBackendDisplay(cpu))
            assertSame(original.weights, loaded.weights)
            assertTrue(RuntimeModelCompatibility.sameWeights(original, loaded))
            assertTrue(loaded.displayName.endsWith(", CPU)"))
            assertTrue(original.displayName.endsWith(", GPU)"))
            assertSame(original, original.forLoadedBackendDisplay(gpu))
        }
        val tiled = requireNotNull(ModelInfo.findModelFor(QWEN4_DEFAULT_ID, RuntimeBackend.NPU_HEXAGON))
        assertNull(tiled.forLoadedBackendDisplay(cpu))
    }

    @Test fun reopenedRepliesKeepTheirOwnBackendAcrossSubsequentLoadsAndStreamingCheckpoints() {
        val loaded = requireNotNull(selected.forLoadedBackendDisplay(cpu))
        val first = ChatMessage.AiMessage(
            id = 1, text = "first", replyComplete = true, modelName = loaded.displayName, backend = loaded.backend,
        )
        val second = ChatMessage.AiMessage(
            id = 2, text = "second", isGenerating = true, modelName = selected.displayName, backend = selected.backend,
        )
        val reopened = reopen(ConversationStore.messagesJson(listOf(first, second)))
        assertEquals(listOf(cpu, gpu), reopened.map { it.backend })
        assertEquals(listOf(loaded.displayName, selected.displayName), reopened.map { it.modelName })
        assertEquals(listOf("first", "second"), reopened.map { it.text })
        assertFalse(ChatAdapter.DiffCallback().areContentsTheSame(second, second.copy(modelName = loaded.displayName, backend = cpu)))
    }

    @Test fun oldOrInvalidMetadataDoesNotImplyACpuFallback() {
        val legacy = ChatMessage.AiMessage(id = 1, text = "saved")
        val json = ConversationStore.messagesJson(listOf(legacy, legacy.copy(id = 2)))
        assertFalse(json.getJSONObject(0).has("backend"))
        assertFalse(json.getJSONObject(0).has("modelName"))
        json.getJSONObject(1).put("backend", "unrecognized").put("modelName", 3)
        val rows = reopen(json)
        assertEquals(2, rows.size)
        for (row in rows) {
            assertNull(row.backend)
            assertNull(row.modelName)
            assertEquals("saved", row.text)
        }
    }
}
