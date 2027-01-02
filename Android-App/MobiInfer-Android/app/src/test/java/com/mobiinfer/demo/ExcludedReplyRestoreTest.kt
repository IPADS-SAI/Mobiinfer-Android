package com.mobiinfer.demo

import com.mobiinfer.demo.diagnostics.ExecutionPath
import com.mobiinfer.demo.diagnostics.RequestOutcome
import com.mobiinfer.demo.tools.AgentToolsProtocol
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.ArrayDeque
import kotlin.coroutines.CoroutineContext

class ExcludedReplyRestoreTest {
    private fun exclude(
        h: CancelledHistoryHarness,
        messages: MutableList<ChatMessage>,
        pending: PendingRestoreState,
        userId: Long = 3L,
    ) {
        ChatPromptExecutionCoordinator.excludeReplyUserFromHistory(
            messages, userId, { h.coordinator.needsDenseHistoryRestore }, { pending.markPending() },
        )
    }

    private fun messages(withHistory: Boolean): MutableList<ChatMessage> = mutableListOf<ChatMessage>().apply {
        if (withHistory) {
            add(ChatMessage.UserMessage(id = 1L, text = "Retained question"))
            add(ChatMessage.AiMessage(id = 2L, text = "Retained answer", replyComplete = true))
        }
        add(ChatMessage.UserMessage(id = 3L, text = "Discarded prompt"))
        add(ChatMessage.AiMessage(id = 4L, text = "", status = "Stopped"))
    }

    private fun seedRetainedHistory(h: CancelledHistoryHarness) {
        h.bridge.restoreTurns(ConversationStore.toHistoryTurns(messages(true).take(2)).map { it to emptyList() })
    }

    private fun assertNextTurnReplays(h: CancelledHistoryHarness, visible: String) {
        assertTrue(ChatPromptExecutionCoordinator.shouldExcludeUserOnCancel(visible))
        val rows = messages(true)
        rows[3] = ChatMessage.AiMessage(id = 4L, text = visible, status = "Stopped")
        val pending = PendingRestoreState()
        exclude(h, rows, pending)
        val turns = ConversationStore.toHistoryTurns(rows)
        assertEquals(listOf("Retained question", "Retained answer"), turns.map { it.text })
        val plan = ChatPromptExecutionCoordinator.planPreTurnContextSync(
            pendingRestore = pending.isPending,
            priorTurns = turns,
            isFirstUserTurn = false,
            resetStatsForTextOnlyTurn = true,
            appliedSystemPrompt = "System",
            expectedSystemPrompt = "System",
            hasCommittedTurns = h.bridge.hasCommittedTurns(),
        )
        assertEquals(ChatPromptExecutionCoordinator.PreTurnContextSyncAction.RESTORE_HISTORY, plan.action)
        assertEquals(turns, plan.turnsToRestore)
        assertTrue(plan.failClosedOnError)
    }

    @Test fun cancelAtEmitBeforeUiDeliveryReplaysRetainedHistory() = runBlocking {
        val h = CancelledHistoryHarness(reply = "Undelivered answer")
        seedRetainedHistory(h)
        var emitCalls = 0
        h.cancelTurn {
            emitCalls++
            throw CancellationException("Stop before updating the bubble")
        }
        assertEquals(1, emitCalls)
        assertTrue(h.nativeSynced)
        assertNextTurnReplays(h, visible = "")
    }

    private class QueuedDispatcher : CoroutineDispatcher() {
        private val queue = ArrayDeque<Runnable>()
        override fun dispatch(context: CoroutineContext, block: Runnable) { queue.add(block) }
        fun runAll() { while (queue.isNotEmpty()) queue.removeFirst().run() }
    }

    @Test fun flowOnTokenDroppedByStopReplaysEvenIfProducerAlreadyCompleted() = runBlocking {
        for (cancelAfterReply in listOf(true, false)) {
            val h = CancelledHistoryHarness(reply = "Buffered answer", cancelAfterReply = cancelAfterReply)
            seedRetainedHistory(h)
            val nativeDispatcher = QueuedDispatcher()
            var visible = ""
            val collector = launch(start = CoroutineStart.UNDISPATCHED) {
                flow { h.coordinator.streamTurn(this, "Discarded prompt", 64, ReplyCompletion()) }
                    .flowOn(nativeDispatcher)
                    .collect { visible += it }
            }
            // The producer runs while the UI continuation stays queued in runBlocking.
            nativeDispatcher.runAll()
            assertEquals("", visible)
            assertEquals(1, h.promptCalls)
            assertEquals(
                if (cancelAfterReply) RequestOutcome.CANCELLED else RequestOutcome.OK,
                h.diagnostics.lastDiagnostics()?.outcome,
            )
            collector.cancel()
            nativeDispatcher.runAll()
            collector.join()
            assertEquals("", visible)
            assertNextTurnReplays(h, visible)
        }
    }

    @Test fun toolOnlyOutputHiddenByUiReplaysRetainedHistory() = runBlocking {
        val raw = "<tool_call>{\"name\":\"web_search\",\"arguments\":{\"query\":\"example\"}}</tool_call>"
        val h = CancelledHistoryHarness(reply = raw)
        seedRetainedHistory(h)
        var visible = ""
        h.cancelTurn { visible = AgentToolsProtocol.stripToolCalls(it) }
        assertEquals("", visible)
        assertTrue(h.nativeSynced)
        assertNextTurnReplays(h, visible)
    }

    @Test fun denseStopSchedulesRetainedHistoryReplayOrFirstTurnReset() = runBlocking {
        for (withHistory in listOf(false, true)) {
            val h = CancelledHistoryHarness()
            val rows = messages(withHistory)
            val pending = PendingRestoreState()
            if (withHistory) seedRetainedHistory(h)
            h.cancelTurn()
            exclude(h, rows, pending)
            assertTrue(pending.isPending)
            assertTrue((rows.first { it.id == 3L } as ChatMessage.UserMessage).excludeFromHistory)

            val turns = ConversationStore.toHistoryTurns(rows)
            assertEquals(if (withHistory) listOf("Retained question", "Retained answer") else emptyList(), turns.map { it.text })
            val plan = ChatPromptExecutionCoordinator.planPreTurnContextSync(
                pendingRestore = pending.isPending,
                priorTurns = turns,
                isFirstUserTurn = !withHistory,
                resetStatsForTextOnlyTurn = true,
                appliedSystemPrompt = "System",
                expectedSystemPrompt = "System",
                hasCommittedTurns = withHistory,
            )
            assertEquals(
                if (withHistory) ChatPromptExecutionCoordinator.PreTurnContextSyncAction.RESTORE_HISTORY
                else ChatPromptExecutionCoordinator.PreTurnContextSyncAction.RESET_EMPTY_CONTEXT,
                plan.action,
            )
            assertTrue(plan.failClosedOnError)
            val generation = pending.generation
            var resets = 0
            var restored: List<ChatHistoryTurn>? = null
            ChatPromptExecutionCoordinator.executePreTurnContextSync(
                plan,
                resetAndRestore = { restored = it },
                resetEmptyContext = { resets++ },
                onSuccess = { pending.clearIfGenerationMatches(generation) },
            )
            assertFalse(pending.isPending)
            if (withHistory) assertEquals(turns, restored) else assertEquals(1, resets)
        }
    }

    @Test fun serverFirstExclusionDoesNotScheduleReplayOrLoseCalibration() = runBlocking {
        for (moe in listOf(false, true)) {
            val h = CancelledHistoryHarness(moe = moe, denseEmbedded = !moe, serverFirst = true)
            val rows = messages(true)
            val pending = PendingRestoreState()
            h.bridge.restoreTurns(ConversationStore.toHistoryTurns(rows.take(2)).map { it to emptyList() })
            h.bridge.buildTurnRequest("test-model", "Calibration detail ".repeat(100), 64, false, 0f)
            h.bridge.recordActualPromptTokens(1000)
            val scale = h.bridge.tokenCalibrationScale
            assertTrue(scale != 1.0f)
            val history = h.bridge.snapshotTextTurnsForNativeSync()

            h.cancelTurn()
            assertEquals(ExecutionPath.SERVER_FIRST, h.diagnostics.lastDiagnostics()?.path)
            // SSE deliberately leaves the JNI mirror unsynced; that alone must not cause replay.
            assertFalse(h.nativeSynced)
            exclude(h, rows, pending)
            assertTrue((rows[2] as ChatMessage.UserMessage).excludeFromHistory)
            assertFalse(pending.isPending)
            assertEquals(0L, pending.generation)
            assertEquals(scale, h.bridge.tokenCalibrationScale)
            assertEquals(history, h.bridge.snapshotTextTurnsForNativeSync())
        }
    }

    @Test fun embeddedJniExclusionDoesNotScheduleReplay() = runBlocking {
        for (h in listOf(
            CancelledHistoryHarness(moe = true),
            CancelledHistoryHarness(denseEmbedded = true),
        )) {
            h.cancelTurn()
            val pending = PendingRestoreState()
            h.nativeSynced = false
            exclude(h, messages(true), pending)
            assertFalse(pending.isPending)
        }
    }

    @Test fun unsubmittedDenseExclusionConservativelyReplaysRetainedHistory() = runBlocking {
        val h = CancelledHistoryHarness(cancelBeforePrompt = true)
        seedRetainedHistory(h)
        h.cancelTurn()
        assertEquals(0, h.promptCalls)
        assertNextTurnReplays(h, visible = "")
    }

    @Test fun visiblePartialAnswerKeepsHistoryWithoutReplay() = runBlocking {
        val h = CancelledHistoryHarness(reply = "Visible partial answer")
        seedRetainedHistory(h)
        var visible = ""
        h.cancelTurn { visible += it }
        val rows = messages(true)
        rows[3] = ChatMessage.AiMessage(id = 4L, text = visible, status = "Stopped")
        val pending = PendingRestoreState()
        if (ChatPromptExecutionCoordinator.shouldExcludeUserOnCancel(visible)) exclude(h, rows, pending)
        assertFalse(pending.isPending)
        assertEquals(
            listOf("Retained question", "Retained answer", "Discarded prompt", "Visible partial answer"),
            ConversationStore.toHistoryTurns(rows).map { it.text },
        )
        val plan = ChatPromptExecutionCoordinator.planPreTurnContextSync(
            pending.isPending, ConversationStore.toHistoryTurns(rows), false, true, "System", "System", true,
        )
        assertEquals(ChatPromptExecutionCoordinator.PreTurnContextSyncAction.NONE, plan.action)
    }

    @Test fun missingUserRowDoesNotInvalidateRestoreGeneration() = runBlocking {
        val h = CancelledHistoryHarness()
        h.cancelTurn()
        val pending = PendingRestoreState()
        exclude(h, messages(true), pending, userId = 99L)
        assertEquals(0L, pending.generation)
        assertFalse(pending.isPending)
    }
}
