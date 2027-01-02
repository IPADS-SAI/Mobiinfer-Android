package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ContextCheckpointWorkTest {
    private class ObservedHistory(
        private val rows: List<LocalServerChatClient.ChatMessage>,
        private val covered: Int,
    ) : AbstractList<LocalServerChatClient.ChatMessage>() {
        var coveredReads = 0
            private set
        override val size: Int get() = rows.size
        override fun get(index: Int): LocalServerChatClient.ChatMessage {
            if (index < covered) coveredReads++
            return rows[index]
        }
    }

    @Test
    fun reusedLandmarkDoesNotReadTheReplacedTranscriptPrefix() {
        val history = (1..20).flatMap { turn ->
            listOf(
                LocalServerChatClient.ChatMessage.User("Question $turn. " + "details ".repeat(120)),
                LocalServerChatClient.ChatMessage.Assistant("Answer $turn. " + "explanation ".repeat(120)),
            )
        }
        val first = ContextFolder.fold(
            systemPrompt = "Keep the conversation's decisions.",
            history = history,
            currentUserMessage = LocalServerChatClient.ChatMessage.User("Continue."),
            contextSize = ModelPrefsStore.DEFAULT_CONTEXT_SIZE,
        )
        assertTrue("Fixture must create a real landmark using the default policy", first.stats.landmarkCreated)
        val checkpoint = requireNotNull(first.checkpoint)
        val observed = ObservedHistory(history, checkpoint.coveredHistoryCount)
        val next = LocalServerChatClient.ChatMessage.User("What happens next?")
        val reused = ContextFolder.fold(
            systemPrompt = "Keep the conversation's decisions.",
            history = observed,
            currentUserMessage = next,
            contextSize = ModelPrefsStore.DEFAULT_CONTEXT_SIZE,
            existingCheckpoint = checkpoint,
        )
        assertTrue(reused.stats.reusedCheckpoint)
        assertFalse(reused.stats.landmarkCreated)
        assertEquals(first.messages.dropLast(1) + next, reused.messages)
        assertEquals(checkpoint, reused.checkpoint)
        assertEquals(ContextFolder.estimateMessagesTokens(reused.messages), reused.stats.foldedEstTokens)
        assertEquals("The landmark already replaces these messages; scanning them wastes work on every send",
            0, observed.coveredReads)
    }

    @Test
    fun disabledFoldingStillReplaysTheWholeTranscriptDespiteAnExistingLandmark() {
        val history = listOf(
            LocalServerChatClient.ChatMessage.User("Keep this original question."),
            LocalServerChatClient.ChatMessage.Assistant("Keep this original answer."),
        )
        val checkpoint = ContextFolder.CompactionCheckpoint(
            coveredHistoryCount = history.size,
            summaryMessage = LocalServerChatClient.ChatMessage.User("Old summary"),
            ackMessage = LocalServerChatClient.ChatMessage.Assistant("Noted"),
        )
        val current = LocalServerChatClient.ChatMessage.User("Continue.")
        val result = ContextFolder.fold("system", history, current, 4096,
            policy = ContextCompressionPolicy.DISABLED, existingCheckpoint = checkpoint)
        assertEquals(listOf(LocalServerChatClient.ChatMessage.System("system")) + history + current, result.messages)
        assertEquals(null, result.checkpoint)
    }
}
