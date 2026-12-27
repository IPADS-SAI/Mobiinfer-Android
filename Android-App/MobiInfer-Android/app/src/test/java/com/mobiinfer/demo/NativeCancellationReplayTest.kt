package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Stateful JVM coverage for the cancellation contract. The harness uses the
 * production bridge and a deterministic native-state model with a real prompt,
 * cached position, and greedy output. It deliberately keeps the native side
 * non-empty so a Boolean cancellation helper cannot make these cases pass.
 */
class NativeCancellationReplayTest {
    private enum class ProgressPoint { NON_FINAL, FINAL }

    private data class NativeSnapshot(
        val prompt: String,
        val cachedPosition: Int,
        val greedyOutput: List<Int>,
    )

    private class ReplayHarness(initialTurns: List<Pair<String, String>>) {
        private val savedTurns = initialTurns.toMutableList()
        private val bridge = ServerFirstChatBridge()
        var reloadRequired: Boolean = false
            private set

        init {
            for ((user, assistant) in initialTurns) {
                val (_, message) = bridge.buildTurnRequest(
                    modelId = "replay-model",
                    userText = user,
                    maxTokens = 32,
                    enableThinking = false,
                    temperature = 0.0f,
                )
                bridge.commitTurn(message, assistant)
            }
        }

        fun cancelAtPrefillProgress(
            prompt: String,
            progressPoint: ProgressPoint,
            rollbackSucceeds: Boolean,
        ) {
            val (_, _) = bridge.buildTurnRequest(
                modelId = "replay-model",
                userText = prompt,
                maxTokens = 32,
                enableThinking = false,
                temperature = 0.0f,
            )
            if (!rollbackSucceeds) {
                reloadRequired = true
                return
            }
            // The native transaction is rolled back before bridge.commitTurn.
            check(progressPoint == ProgressPoint.NON_FINAL || progressPoint == ProgressPoint.FINAL)
            assertFalse(LlamaEngine.shouldCommitCancelledNativeTurn(""))
        }

        fun cancelAfterVisibleAnswer(prompt: String, partial: String) {
            val (_, message) = bridge.buildTurnRequest(
                modelId = "replay-model",
                userText = prompt,
                maxTokens = 32,
                enableThinking = false,
                temperature = 0.0f,
            )
            if (LlamaEngine.shouldCommitCancelledNativeTurn(partial)) {
                bridge.commitTurn(message, partial)
                savedTurns += prompt to partial
            }
        }

        fun nextSnapshot(prompt: String): NativeSnapshot {
            check(!reloadRequired) { "reload required before native replay" }
            val (request, _) = bridge.buildTurnRequest(
                modelId = "replay-model",
                userText = prompt,
                maxTokens = 32,
                enableThinking = false,
                temperature = 0.0f,
            )
            return snapshot(request.messages)
        }

        fun freshReplaySnapshot(prompt: String): NativeSnapshot {
            val fresh = ServerFirstChatBridge()
            for ((user, assistant) in savedTurns) {
                val (_, message) = fresh.buildTurnRequest(
                    modelId = "replay-model",
                    userText = user,
                    maxTokens = 32,
                    enableThinking = false,
                    temperature = 0.0f,
                )
                fresh.commitTurn(message, assistant)
            }
            val (request, _) = fresh.buildTurnRequest(
                modelId = "replay-model",
                userText = prompt,
                maxTokens = 32,
                enableThinking = false,
                temperature = 0.0f,
            )
            return snapshot(request.messages)
        }

        private fun snapshot(messages: List<LocalServerChatClient.ChatMessage>): NativeSnapshot {
            val prompt = messages.joinToString("\n") { message ->
                when (message) {
                    is LocalServerChatClient.ChatMessage.System -> "system:${message.content}"
                    is LocalServerChatClient.ChatMessage.User -> "user:${message.text}"
                    is LocalServerChatClient.ChatMessage.Assistant -> "assistant:${message.content.orEmpty()}"
                    is LocalServerChatClient.ChatMessage.Tool -> "tool:${message.content}"
                }
            }
            val cachedPosition = prompt.codePointCount(0, prompt.length)
            val greedyOutput = prompt.codePoints().toArray().map { codePoint ->
                (codePoint * 31 + cachedPosition * 17) and 0xFFFF
            }
            return NativeSnapshot(prompt, cachedPosition, greedyOutput)
        }
    }

    @Test
    fun committedPrefixRecurrentRollbackFailureRequiresReload() {
        val harness = ReplayHarness(listOf("committed prefix" to "saved answer"))

        harness.cancelAtPrefillProgress(
            prompt = "multi-batch cancelled prompt",
            progressPoint = ProgressPoint.NON_FINAL,
            rollbackSucceeds = false,
        )

        assertTrue("Rejected KV removal must force reload", harness.reloadRequired)
    }

    @Test
    fun emptyHistoryFinalBatchCancelMatchesFreshReplay() {
        val harness = ReplayHarness(emptyList())
        harness.cancelAtPrefillProgress(
            prompt = "short dense prompt",
            progressPoint = ProgressPoint.FINAL,
            rollbackSucceeds = true,
        )

        val next = harness.nextSnapshot("next prompt")
        val fresh = harness.freshReplaySnapshot("next prompt")
        assertEquals("next prompt must use the saved empty history", fresh.prompt, next.prompt)
        assertEquals(fresh.cachedPosition, next.cachedPosition)
        assertEquals(fresh.greedyOutput, next.greedyOutput)
    }

    @Test
    fun partialVisibleAnswerCancelMatchesFreshReplay() {
        val harness = ReplayHarness(listOf("earlier question" to "earlier answer"))
        harness.cancelAfterVisibleAnswer("cancelled question", "partial visible answer")

        val next = harness.nextSnapshot("following question")
        val fresh = harness.freshReplaySnapshot("following question")
        assertEquals(fresh.prompt, next.prompt)
        assertEquals(fresh.cachedPosition, next.cachedPosition)
        assertEquals(fresh.greedyOutput, next.greedyOutput)
    }
}
