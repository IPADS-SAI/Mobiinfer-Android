package com.mobiinfer.demo

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ChatDownloadPromptDiffTest {
    @Test
    fun identicalReplacementNeedsFreshButtonHandlers() {
        val diff = ChatAdapter.DiffCallback()
        val original = ChatMessage.ModelDownloadPrompt(id = 5L, modelName = "Model")
        val replacement = original.copy()

        assertTrue(diff.areContentsTheSame(original, original))
        assertFalse(diff.areContentsTheSame(original, replacement))
        assertFalse(diff.areContentsTheSame(original, original.copy(downloading = true)))
    }
}
