package com.mobiinfer.demo

import com.mobiinfer.demo.ui.home.HomeChatListState
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class HomeChatListStateTest {
    private val state = HomeChatListState(isMainThread = { true })

    @Test
    fun reboundStatusReplacesLivePrefill() {
        val reply = ChatMessage.AiMessage(1L, "", isGenerating = true)
        state.submitList(listOf(reply))
        state.setActiveAiMessage(reply.id)
        state.updatePrefillStatus(reply.id, "Prefilling")
        assertTrue(state.livePrefillActive)
        assertEquals("Prefilling", state.livePrefillValue)

        val updated = reply.copy(status = "Reloading model…")
        state.submitList(listOf(updated))
        assertFalse(state.livePrefillActive)
        assertNull(state.livePrefillValue)
        assertEquals("Reloading model…", (state.currentList.single() as ChatMessage.AiMessage).status)
    }

    @Test
    fun imageProgressStaysIndeterminateUntilDeterminateAndDoesNotRegress() {
        val image = ChatMessage.ImageResult(1L, "Draw", null, null, isGenerating = true)
        state.submitList(listOf(image))
        state.updateImageItem(image)
        state.updateImageItem(image.copy(stage = "Working"))
        assertEquals(-1f, state.displayImageItem(image).progress, 0f)

        state.updateImageItem(image.copy(progress = 0.4f))
        assertEquals(0.4f, state.displayImageItem(image).progress, 0f)
        state.updateImageItem(image)
        assertEquals(0.4f, state.displayImageItem(image).progress, 0f)
    }

    @Test
    fun streamingVisibilityPausesAndFlushesPrefillAndSpeakingState() {
        val reply = ChatMessage.AiMessage(7L, "", isGenerating = true)
        state.submitList(listOf(reply))
        state.setActiveAiMessage(reply.id)
        state.setStreamingVisible(false)
        state.updatePrefillStatus(reply.id, "Background prefill")
        assertFalse(state.livePrefillActive)

        state.setStreamingVisible(true)
        assertTrue(state.livePrefillActive)
        assertEquals("Background prefill", state.livePrefillValue)

        assertNull(state.speakingMessageId)
        state.setSpeakingMessage(reply.id)
        assertEquals(reply.id, state.speakingMessageId)
        state.setSpeakingMessage(null)
        assertNull(state.speakingMessageId)
    }
}
