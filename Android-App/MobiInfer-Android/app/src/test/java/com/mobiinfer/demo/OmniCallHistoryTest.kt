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
    fun resolveDuplexTurnChatBubble_omitsUserBubbleForNonSpeechTurnsAndUsesPlaceholderForSpoken() {
        val placeholder = "语音转写中…"

        // Tool-response follow-up (userSpeechDurationMs == 0): AI bubble only, no fake purple user bubble.
        val toolFollowUp = OmniVoiceSession.DuplexTranscriptTurn(
            id = 3L,
            reply = "手电筒已经为你打开了。",
            promptLabel = "",
            video = true,
            interrupted = false,
            dispatchedTools = emptySet(),
            requestId = 0L,
            userSpeechDurationMs = 0L,
        )
        val followUpBubble = resolveDuplexTurnChatBubble(toolFollowUp, placeholder)
        assertEquals("", followUpBubble.userText)
        assertEquals(false, followUpBubble.expectBackfill)

        val messages = mutableListOf<ChatMessage>()
        var nextId = 1L
        val followUpIds = messages.appendCallTurnMessages(followUpBubble.userText, toolFollowUp.reply, null) { nextId++ }
        assertNull(followUpIds.userMessageId)
        assertEquals(1, messages.size)
        assertEquals(ChatMessage.AiMessage(id = 1L, text = "手电筒已经为你打开了。", replyComplete = true), messages[0])

        // Tool activity record passes empty transcript: AI line only, no fake user bubble.
        val toolIds = messages.appendCallTurnMessages("", "Flashlight on", null) { nextId++ }
        assertNull(toolIds.userMessageId)
        assertEquals(2, messages.size)
        assertEquals(ChatMessage.AiMessage(id = 2L, text = "Flashlight on", replyComplete = true), messages[1])

        // Real spoken turn (userSpeechDurationMs > 0): friendly transcribing placeholder + backfill tracked.
        val spokenTurn = toolFollowUp.copy(id = 4L, reply = "我看到一份文档。", userSpeechDurationMs = 2_000L)
        val spokenBubble = resolveDuplexTurnChatBubble(spokenTurn, placeholder)
        assertEquals(placeholder, spokenBubble.userText)
        assertEquals(true, spokenBubble.expectBackfill)

        // Explicit quick prompt / link keeps user text without backfill.
        val explicitTurn = toolFollowUp.copy(id = 5L, explicitUserText = "https://example.com")
        assertEquals(DuplexTurnChatBubble("https://example.com", expectBackfill = false),
            resolveDuplexTurnChatBubble(explicitTurn, placeholder))
        val chipTurn = toolFollowUp.copy(id = 6L, promptLabel = "Save note")
        assertEquals(DuplexTurnChatBubble("Save note", expectBackfill = false),
            resolveDuplexTurnChatBubble(chipTurn, placeholder))
    }

    @Test
    fun resolveRefreshedAutoTitle_keepsFirstTurnTitleUnderNewestFirstBackfill() {
        val placeholder = "语音转写中…"
        val messages = mutableListOf<ChatMessage>()
        var nextId = 1L
        val turn1 = messages.appendCallTurnMessages(placeholder, "我看到你的电脑屏幕。", null) { nextId++ }
        val turn2 = messages.appendCallTurnMessages(placeholder, "好的，已打开手电筒。", null) { nextId++ }

        val autoMeta = ConversationMeta(
            id = "c1",
            title = ConversationStore.formatAutoTitle(placeholder),
            createdAt = 1L,
            updatedAt = 1L,
            titleSource = ConversationTitleSource.AUTO,
        )

        // Newest turn (Turn 2) finishes transcribing first: must NOT hijack auto-title.
        messages.replaceCallTurnTranscript(turn2.userMessageId, placeholder, "你能帮我打开手电筒吗？")
        assertNull(ConversationStore.resolveRefreshedAutoTitle(autoMeta, messages, placeholder))

        // Earliest turn (Turn 1) finishes transcribing last: auto-title refreshes to Turn 1's real speech!
        messages.replaceCallTurnTranscript(turn1.userMessageId, placeholder, "你现在看到了什么")
        assertEquals(
            "你现在看到了什么",
            ConversationStore.resolveRefreshedAutoTitle(autoMeta, messages, placeholder),
        )

        // Custom user title is never overwritten.
        val customMeta = autoMeta.copy(titleSource = ConversationTitleSource.CUSTOM)
        assertNull(ConversationStore.resolveRefreshedAutoTitle(customMeta, messages, placeholder))

        // Earlier real text prompt title is never overwritten.
        val earlierTurnMeta = autoMeta.copy(title = "之前的文字提问")
        assertNull(ConversationStore.resolveRefreshedAutoTitle(earlierTurnMeta, messages, placeholder))
    }
}
