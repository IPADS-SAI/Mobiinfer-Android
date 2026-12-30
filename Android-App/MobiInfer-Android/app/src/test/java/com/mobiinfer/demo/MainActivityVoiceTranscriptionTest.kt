package com.mobiinfer.demo

import java.io.File
import org.junit.Assert.assertFalse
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
        val delivery = checkNotNull(queue.take(true, true, LlamaState.Initialized, "conversation") { it == model })
        assertSame(transcript, delivery.entry)
        assertTrue(delivery.matchesOriginalTarget)
        assertTrue(queue.isEmpty)
        assertNull(queue.take(true, true, LlamaState.ModelReady, "conversation") { it == model })
    }

    @Test
    fun changedConversationOrWeightsKeepsTranscriptsForManualReviewInOrder() {
        val queue = VoiceTranscriptionQueue()
        val transcriptFromOtherWeights = transcript.copy(text = "second transcript", conversationId = "current")
        queue.add(transcript)
        queue.add(transcriptFromOtherWeights)

        val changedConversation = checkNotNull(queue.take(true, true, LlamaState.ModelReady, "current") { true })
        assertSame(transcript, changedConversation.entry)
        assertFalse(changedConversation.matchesOriginalTarget)

        val changedWeights = checkNotNull(queue.take(true, true, LlamaState.ModelReady, "current") { false })
        assertSame(transcriptFromOtherWeights, changedWeights.entry)
        assertFalse(changedWeights.matchesOriginalTarget)
        assertTrue(queue.isEmpty)
    }

    @Test
    fun failedReloadUsesVisibleComposerDraftRestoration() {
        val pkg = "src/main/java/com/mobiinfer/demo"
        val sourceDir = listOf(File(pkg), File("app/$pkg")).first { it.isDirectory }
        val coordinator = File(sourceDir, "ChatModelSessionCoordinator.kt").readText()
        val activity = File(sourceDir, "MainActivity.kt").readText()
        val restorePendingDraft = coordinator.substringAfter("fun restorePendingDraft(")
            .substringBefore("fun detachInlineSend(")
        val restoreComposerDraft = activity.substringAfter("private fun restoreComposerDraft(")
            .substringBefore("private fun deliverPendingVoiceTranscription(")

        assertTrue(restorePendingDraft.contains("pendingPrompt?.let(onRestoreDraftText)"))
        assertTrue(activity.contains("onRestoreDraftText = ::restoreComposerDraft"))
        assertTrue(restoreComposerDraft.indexOf("useVoiceInput = false") in
            0 until restoreComposerDraft.indexOf("homeUi.setInputText(text)"))
        assertTrue(restoreComposerDraft.contains("refreshSendButtonState()"))
    }
}
