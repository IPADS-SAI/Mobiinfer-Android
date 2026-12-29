package com.mobiinfer.demo

import com.mobiinfer.demo.imagegen.ImagePromptMarker
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class ImageResultPersistenceTest {
    @get:Rule val folder = TemporaryFolder()

    private fun result(tool: Boolean, seed: Long) = ChatMessage.ImageResult(
        id = 7, prompt = "a red flower", pngPath = folder.newFile("drawing.png").absolutePath,
        paramsText = "localized display text", elapsedMs = 15,
        requestedByModel = tool, seedUsed = seed, imageModelName = "Drawing model", imageModelId = "sd-moss-image-q4",
    )

    @Test fun toolImageKeepsSourceModelAndActualZeroSeedOnReopen() {
        val image = result(tool = true, seed = 0)
        val encoded = ConversationStore.imageResultJson(image)
        val reopened = ConversationStore.imageResultFromJson(JSONObject(encoded.toString()))
        assertEquals(image, reopened)
    }

    @Test fun directImageWritesExplicitFalseAndTheActualSeed() {
        val image = result(tool = false, seed = 1234)
        val encoded = ConversationStore.imageResultJson(image)
        assertEquals(false, encoded.opt("requestedByModel"))
        assertEquals(image, ConversationStore.imageResultFromJson(JSONObject(encoded.toString())))
    }

    @Test fun legacyRowsRemainUnknownAfterAnotherSave() {
        val image = ConversationStore.imageResultFromJson(JSONObject("""{"type":"image","id":4,"prompt":"old"}"""))!!
        assertNull(image.requestedByModel)
        assertFalse(ConversationStore.imageResultJson(image).has("requestedByModel"))
    }

    @Test fun detachedImageKeepsMetadataWithoutDuplicatingOrRevivingADeletedChat() {
        val image = result(tool = true, seed = 48)
        val directory = folder.newFolder("saved")
        val file = File(directory, "messages.json")
        file.writeText("""[{"id":7,"type":"user","text":"please draw"}]""")
        repeat(2) { ConversationStore.appendDetachedImageResult(folder.root, "saved", image) }
        val saved = JSONArray(file.readText())
        assertEquals(2, saved.length())
        val reopened = ConversationStore.imageResultFromJson(saved.getJSONObject(1))
        assertEquals(image.copy(id = 8), reopened)
        assertTrue(ConversationStore.deleteDirectory(folder.root, "saved"))
        ConversationStore.appendDetachedImageResult(folder.root, "saved", image)
        assertFalse(directory.exists())
    }

    @Test fun adapterRebindsWhenOnlyTheOriginOfAResultChanges() {
        val image = result(tool = false, seed = 77)
        assertFalse(ChatAdapter.DiffCallback().areContentsTheSame(image, image.copy(requestedByModel = true)))
    }

    private fun saveRows(rows: List<ChatMessage>): File =
        File(folder.newFolder("chat"), "messages.json").apply {
            writeText(ConversationStore.messagesJson(rows).toString())
        }

    private fun reopen(file: File): List<ChatMessage> =
        requireNotNull(ConversationStore.readMessages(file) { error("Unexpected media URI") })

    @Test fun detachedToolImageAndAssistantTextReplayInForegroundOrder() {
        val tool = result(tool = true, seed = 33)
        val user = ChatMessage.UserMessage(1, "draw a flower")
        val answer = ChatMessage.AiMessage(2, "Here is the result.")
        val saved = saveRows(listOf(user, answer))
        ConversationStore.appendDetachedImageResult(folder.root, "chat", tool, beforeAiId = answer.id)
        val expected = ConversationStore.toHistoryTurns(listOf(user, tool, answer))
        assertEquals(2, expected.size)
        assertEquals(ImagePromptMarker.toolRecord(tool.prompt) + answer.text, expected.last().text)
        assertEquals(expected, ConversationStore.toHistoryTurns(reopen(saved)))
    }

    @Test fun directTurnDoesNotSuppressAToolRecordInTheNextTurn() {
        val direct = result(tool = false, seed = 0)
        val tool = direct.copy(
            id = 9, prompt = "draw a second picture", requestedByModel = true,
            pngPath = folder.newFile("second.png").absolutePath,
        )
        val answer = ChatMessage.AiMessage(10, "Done.")
        val saved = saveRows(listOf(
            ChatMessage.UserMessage(1, direct.prompt, isImagePrompt = true), direct,
            ChatMessage.UserMessage(8, "now try another"), tool, answer,
        ))
        val turns = ConversationStore.toHistoryTurns(reopen(saved))
        assertEquals(listOf("user", "assistant", "user", "assistant"), turns.map { it.role })
        assertEquals(ImagePromptMarker.toolRecord(direct.prompt), turns[1].text)
        assertEquals(ImagePromptMarker.toolRecord(tool.prompt) + answer.text, turns.last().text)
    }

    @Test fun malformedMetadataIsLocalToOneImageAndNeverBecomesAnExplicitDirectDraw() {
        val image = result(tool = false, seed = 0)
        val user = ChatMessage.UserMessage(1, "question")
        val answer = ChatMessage.AiMessage(8, "answer")
        val saved = saveRows(listOf(user, image, answer))
        for (bad in listOf(JSONObject.NULL, "false", 0, JSONArray())) {
            val rows = ConversationStore.messagesJson(listOf(user, image, answer))
            rows.getJSONObject(1).apply {
                put("requestedByModel", bad)
                put("seedUsed", "0")
                put("elapsedMs", -1)
                put("imageModelId", true)
                put("imageModelName", JSONObject.NULL)
            }
            saved.writeText(rows.toString())
            val loaded = reopen(saved)
            assertEquals(user, loaded.first())
            assertEquals(answer, loaded.last())
            val row = loaded[1] as ChatMessage.ImageResult
            assertNull(row.requestedByModel)
            assertNull(row.seedUsed)
            assertNull(row.elapsedMs)
            assertNull(row.imageModelId)
            assertNull(row.imageModelName)
            saved.writeText(ConversationStore.messagesJson(loaded).toString())
            assertEquals(loaded, reopen(saved))
        }
    }

    @Test fun backgroundAndForegroundUseTheActualModelAndNeverStoreThePreview() {
        val image = result(tool = false, seed = 0)
        val user = ChatMessage.UserMessage(1, "draw")
        val file = saveRows(listOf(user))
        for (tool in listOf(false, true)) {
            val modelId = if (tool) "sd-moss-image-fp16" else "sd-moss-image-q4"
            val model = ModelInfo.AVAILABLE_MODELS.first { it.id == modelId }
            val request = ImageRequest(image.prompt, 512, 512, 8, 1f, "", -1L, model)
            val row = request.imageResult(2, tool)
            assertEquals(tool, row.requestedByModel)
            assertEquals(model.id, row.imageModelId)
            assertEquals(model.displayName, row.imageModelName)
            val running = row.copy(isGenerating = true, progress = 0.7f, stage = "working")
            val snapshot = ConversationStore.messagesJson(listOf(user, running))
            assertEquals(1, snapshot.length())
            file.writeText(snapshot.toString())
            val completed = row.copy(pngPath = image.pngPath, seedUsed = 4_294_967_295L)
            ConversationStore.appendDetachedImageResult(folder.root, "chat", completed)
            assertEquals(listOf(user, completed), reopen(file))
            file.writeText(ConversationStore.messagesJson(reopen(file)).toString())
            ConversationStore.appendDetachedImageResult(folder.root, "chat", completed)
            assertEquals(listOf(user, completed), reopen(file))
        }
    }

    @Test fun missingImageDoesNotHideTheSurroundingConversation() {
        val image = result(tool = false, seed = 0)
        val user = ChatMessage.UserMessage(1, "draw")
        val answer = ChatMessage.AiMessage(8, "answer")
        val saved = saveRows(listOf(user, image, answer))
        assertTrue(File(requireNotNull(image.pngPath)).delete())
        assertEquals(listOf(user, answer), reopen(saved))
    }

    @Test fun distinctToolImagesArePreservedAndAnUnknownAnchorNeverReordersHistory() {
        val first = result(tool = true, seed = 12)
        val second = first.copy(id = 8, pngPath = folder.newFile("other.png").absolutePath)
        val user = ChatMessage.UserMessage(1, "draw twice")
        val answer = ChatMessage.AiMessage(2, "both pictures")
        val saved = saveRows(listOf(user, answer))
        for (image in listOf(first, second)) {
            ConversationStore.appendDetachedImageResult(folder.root, "chat", image, beforeAiId = answer.id)
        }
        assertEquals(listOf(user, first, second, answer), reopen(saved))
        val turns = ConversationStore.toHistoryTurns(reopen(saved))
        assertEquals(3, turns.size)
        assertEquals(ImagePromptMarker.toolRecord(first.prompt), turns[1].text)
        assertEquals(ImagePromptMarker.toolRecord(second.prompt) + answer.text, turns[2].text)
        saved.writeText(ConversationStore.messagesJson(listOf(user, answer)).toString())
        ConversationStore.appendDetachedImageResult(folder.root, "chat", first, beforeAiId = user.id)
        assertEquals(listOf(user, answer, first), reopen(saved))
    }

    @Test fun redrawingAnOlderPictureDoesNotReplayAToolCallAfterAnUnrelatedAnswer() {
        val first = result(tool = false, seed = 0)
        val user = ChatMessage.UserMessage(1, first.prompt, isImagePrompt = true)
        val question = ChatMessage.UserMessage(8, "what is the time?")
        val answer = ChatMessage.AiMessage(9, "It is ten.")
        val drawnAgain = first.copy(id = 10, seedUsed = 84, pngPath = folder.newFile("redraw.png").absolutePath)
        val original = listOf(user, first, question, answer)
        val saved = saveRows(original + drawnAgain)
        val reopened = reopen(saved)
        assertEquals(original + drawnAgain, reopened)
        assertEquals(ConversationStore.toHistoryTurns(original), ConversationStore.toHistoryTurns(reopened))
    }

    @Test fun partialLegacyMetadataDoesNotGuessARecoverableCheckpoint() {
        val row = result(tool = false, seed = 0)
        val encoded = ConversationStore.imageResultJson(row).apply {
            remove("imageModelId")
            remove("seedUsed")
        }
        for (source in listOf(null, true, false)) {
            encoded.put("requestedByModel", source ?: JSONObject.NULL)
            val restored = requireNotNull(ConversationStore.imageResultFromJson(JSONObject(encoded.toString())))
            assertEquals(source, restored.requestedByModel)
            assertEquals(row.imageModelName, restored.imageModelName)
            assertNull(restored.imageModelId)
            assertNull(restored.seedUsed)
            val secondSave = ConversationStore.imageResultJson(restored)
            assertEquals(source, secondSave.opt("requestedByModel"))
            assertFalse(secondSave.has("imageModelId"))
            assertFalse(secondSave.has("seedUsed"))
        }
    }
}
