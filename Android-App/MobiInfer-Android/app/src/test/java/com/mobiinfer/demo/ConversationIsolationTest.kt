package com.mobiinfer.demo

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ConversationIsolationTest {

    @Test
    fun shouldResetContextBeforeFirstTurn_forcesResetWhenPreviousHistoryOrPendingRestoreRemains() {
        // Even when system prompt matches identically, stale committed turns from a prior
        // conversation MUST trigger a full reset before the first turn of a new chat.
        assertTrue(
            ChatPromptExecutionCoordinator.shouldResetContextBeforeFirstTurn(
                isFirstUserTurn = true,
                resetStatsForTextOnlyTurn = true,
                appliedSystemPrompt = "same-prompt",
                expectedSystemPrompt = "same-prompt",
                hasCommittedTurns = true,
                pendingRestore = false,
            )
        )

        // Deferred reset (e.g. DualStackBusyException or mid-generation New Chat) MUST also reset.
        assertTrue(
            ChatPromptExecutionCoordinator.shouldResetContextBeforeFirstTurn(
                isFirstUserTurn = true,
                resetStatsForTextOnlyTurn = true,
                appliedSystemPrompt = "same-prompt",
                expectedSystemPrompt = "same-prompt",
                hasCommittedTurns = false,
                pendingRestore = true,
            )
        )

        // Stale system prompt on a clean first text turn triggers reset.
        assertTrue(
            ChatPromptExecutionCoordinator.shouldResetContextBeforeFirstTurn(
                isFirstUserTurn = true,
                resetStatsForTextOnlyTurn = true,
                appliedSystemPrompt = "old-prompt",
                expectedSystemPrompt = "new-prompt",
                hasCommittedTurns = false,
                pendingRestore = false,
            )
        )

        // Clean first turn with matching prompt, zero prior turns, and no pending restore: no reset needed.
        assertFalse(
            ChatPromptExecutionCoordinator.shouldResetContextBeforeFirstTurn(
                isFirstUserTurn = true,
                resetStatsForTextOnlyTurn = true,
                appliedSystemPrompt = "same-prompt",
                expectedSystemPrompt = "same-prompt",
                hasCommittedTurns = false,
                pendingRestore = false,
            )
        )

        // Subsequent turns in the same conversation MUST NOT reset committed turns.
        assertFalse(
            ChatPromptExecutionCoordinator.shouldResetContextBeforeFirstTurn(
                isFirstUserTurn = false,
                resetStatsForTextOnlyTurn = true,
                appliedSystemPrompt = "same-prompt",
                expectedSystemPrompt = "same-prompt",
                hasCommittedTurns = true,
                pendingRestore = false,
            )
        )
    }

    @Test
    fun serverFirstChatBridge_tracksCommittedTurnsAcrossCommitResetAndRestore() {
        val bridge = ServerFirstChatBridge()
        assertFalse(bridge.hasCommittedTurns())

        val (_, userMsg) = bridge.buildTurnRequest(
            modelId = "qwen4",
            userText = "previous topic",
            maxTokens = 64,
            enableThinking = false,
            temperature = 0.0f,
        )
        assertFalse(bridge.hasCommittedTurns())

        bridge.commitTurn(userMsg, "previous answer")
        assertTrue(bridge.hasCommittedTurns())

        bridge.reset(clearSystemPrompt = true, clearToolSchemas = true)
        assertFalse(bridge.hasCommittedTurns())

        bridge.restoreTurns(
            listOf(
                ChatHistoryTurn("user", "restored prompt") to emptyList(),
                ChatHistoryTurn("assistant", "restored reply") to emptyList(),
            )
        )
        assertTrue(bridge.hasCommittedTurns())

        bridge.restoreTurns(emptyList())
        assertFalse(bridge.hasCommittedTurns())
    }
}
