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

    @Test
    fun replaceCallTurnTranscript_updatesExactTurnAndRecapAcrossMultipleCalls() {
        val messages = mutableListOf<ChatMessage>()
        var nextId = 1L

        val call1Turn1 = messages.appendCallTurnMessages(
            transcript = "[Live Video Call] · Turn 1",
            reply = "好的，手电筒已打开。",
            callRecap = null,
        ) { nextId++ }
        val call1RecapSession = MeetingMinutesExporter.Session(
            mode = MeetingMinutesExporter.CallMode.VIDEO,
            durationMillis = 12_000L,
            timestampMillis = 1_000L,
            turns = listOf(MeetingMinutesExporter.Turn("Spoken turn (2.0s)", "好的，手电筒已打开。")),
        )
        val call1RecapIds = messages.appendCallTurnMessages(
            transcript = "",
            reply = "Video call · Duration: 12.0s · Turns: 1",
            callRecap = call1RecapSession,
        ) { nextId++ }

        val call2Turn1 = messages.appendCallTurnMessages(
            transcript = "[Live Video Call] · Turn 1",
            reply = "这份文档讲的是系统架构。",
            callRecap = null,
        ) { nextId++ }

        val updatedRecap = call1RecapSession.copy(
            turns = listOf(MeetingMinutesExporter.Turn("帮我打开手电筒", "好的，手电筒已打开。")),
        )
        val changed1 = messages.replaceCallTurnTranscript(
            userMessageId = call1Turn1.userMessageId,
            placeholderText = "[Live Video Call] · Turn 1",
            transcript = "帮我打开手电筒",
            recapMessageId = call1RecapIds.aiMessageId,
            updatedRecap = updatedRecap,
        )
        assertEquals(true, changed1)
        assertEquals("帮我打开手电筒", (messages[0] as ChatMessage.UserMessage).text)
        assertEquals("帮我打开手电筒", (messages[2] as ChatMessage.AiMessage).callRecap?.turns?.single()?.userText)
        assertEquals("[Live Video Call] · Turn 1", (messages[3] as ChatMessage.UserMessage).text)

        val changed2 = messages.replaceCallTurnTranscript(
            userMessageId = call2Turn1.userMessageId,
            placeholderText = "[Live Video Call] · Turn 1",
            transcript = "这份文档写了什么",
        )
        assertEquals(true, changed2)
        assertEquals("这份文档写了什么", (messages[3] as ChatMessage.UserMessage).text)
    }

    @Test
    fun resolveRefreshedAutoTitle_replacesCallPlaceholderAutoTitleWithoutTouchingCustom() {
        val placeholder = "[Live Video Call] · Turn 1"
        val messages = listOf<ChatMessage>(
            ChatMessage.UserMessage(id = 1L, text = "帮我看看这份合同的主要条款"),
            ChatMessage.AiMessage(id = 2L, text = "好的，我来看一下。", replyComplete = true),
        )
        val autoMeta = ConversationMeta(
            id = "c1",
            title = ConversationStore.formatAutoTitle(placeholder),
            createdAt = 1L,
            updatedAt = 1L,
            titleSource = ConversationTitleSource.AUTO,
        )
        assertEquals(
            "帮我看看这份合同的主要条款",
            ConversationStore.resolveRefreshedAutoTitle(autoMeta, messages, placeholder),
        )

        val customMeta = autoMeta.copy(titleSource = ConversationTitleSource.CUSTOM)
        assertNull(ConversationStore.resolveRefreshedAutoTitle(customMeta, messages, placeholder))

        val earlierTurnMeta = autoMeta.copy(title = "之前的文字提问")
        assertNull(ConversationStore.resolveRefreshedAutoTitle(earlierTurnMeta, messages, placeholder))
    }
}
