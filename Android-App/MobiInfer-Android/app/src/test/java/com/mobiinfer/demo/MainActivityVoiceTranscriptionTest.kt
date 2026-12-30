package com.mobiinfer.demo

import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test

class MainActivityVoiceTranscriptionTest {
    private val model = ModelInfo.AVAILABLE_MODELS.first { it.supportsDuplex }
    private val transcript = VoiceTranscriptionQueue.Entry("你好", "conversation", model)

    @Test
    fun deliversOnceAfterPauseAndEngineReload() {
        val queue = VoiceTranscriptionQueue()
        queue.add(transcript)

        assertNull(queue.take(false, true, LlamaState.ModelReady, "conversation") { it == model })
        assertNull(queue.take(true, false, LlamaState.ModelReady, "conversation") { it == model })
        assertNull(queue.take(true, true, LlamaState.Generating, "conversation") { it == model })
        assertNull(queue.take(true, true, LlamaState.UnloadingModel, "conversation") { it == model })
        assertNull(queue.take(true, true, LlamaState.LoadingModel, "conversation") { it == model })

        // The ordinary chat send path can load weights from Initialized.
        assertSame(transcript, queue.take(true, true, LlamaState.Initialized, "conversation") { it == model })
        assertTrue(queue.isEmpty)
        assertNull(queue.take(true, true, LlamaState.ModelReady, "conversation") { it == model })
    }

    @Test
    fun staleConversationOrModelDoesNotReceiveTheTranscript() {
        val queue = VoiceTranscriptionQueue()
        queue.add(transcript)
        queue.add(transcript.copy(conversationId = "current"))

        assertNull(queue.take(true, true, LlamaState.ModelReady, "current") { false })
        assertTrue(queue.isEmpty)
    }
}
