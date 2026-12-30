package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class OmniCallHistoryTest {
    @Test
    fun hangupSavesLatestNonBlankReplyOnceAndReplacesWelcomeCard() {
        val history = DuplexTranscriptHistory()
        val transcript = OmniVoiceSession.DuplexTranscript().apply {
            promptLabel = "Read the screen"
            video = true
        }
        val messages = mutableListOf<ChatMessage>(ChatMessage.WelcomeCard())
        var nextId = 1L

        fun commitTurn(turn: OmniVoiceSession.DuplexTranscriptTurn) {
            if (history.markCommitted(turn.id)) {
                messages.appendCallTurnMessages(turn.promptLabel, turn.reply, null) { nextId++ }
            }
        }

        history.updatePartial(transcript.snapshot("The label", interrupted = true))
        history.updatePartial(transcript.snapshot(" The label reads ", interrupted = true))
        history.updatePartial(transcript.snapshot(" ", interrupted = true))
        commitTurn(checkNotNull(history.pendingReply))
        assertNull(history.pendingReply)

        val completed = checkNotNull(transcript.finish(transcript.turnId, "The label reads Open.", interrupted = false))
        commitTurn(completed)
        history.updatePartial(completed)
        assertNull(history.pendingReply)
        assertEquals(
            listOf(
                ChatMessage.UserMessage(id = 1, text = "Read the screen"),
                ChatMessage.AiMessage(id = 2, text = "The label reads", replyComplete = true),
            ),
            messages,
        )
    }

    @Test
    fun completedTurnClearsOnlyItsOwnPendingReply() {
        val history = DuplexTranscriptHistory()
        val transcript = OmniVoiceSession.DuplexTranscript()
        val first = checkNotNull(transcript.finish(transcript.turnId, "First reply", interrupted = false))
        val next = transcript.snapshot("Second reply", interrupted = true)
        history.updatePartial(next)
        history.markCommitted(first.id)
        assertEquals(next, history.pendingReply)
        history.markCommitted(next.id)
        assertNull(history.pendingReply)
    }
}
