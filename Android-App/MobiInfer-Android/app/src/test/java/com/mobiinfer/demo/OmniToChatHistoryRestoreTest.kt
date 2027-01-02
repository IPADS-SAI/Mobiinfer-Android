package com.mobiinfer.demo

import com.mobiinfer.demo.diagnostics.SessionLifecycleTracker
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.async
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * End-to-end JVM regression tests for transitioning from Omni voice / full-duplex
 * turns back to interactive text/image/video chat without history amnesia,
 * async disk-write races, or unallocated draft conversation IDs.
 *
 * Exercises real production implementations:
 * - [ConversationReplay] (`snapshotHistoryTurns`, `restoreFromMemory`, `markRestored`, `ensureConversationId`)
 * - [PendingRestoreState] (`markPending`, `capture`, `beginInFlightRestore`, `clearIfGenerationMatches`, `clearUnconditionally`)
 * - [ChatPromptExecutionCoordinator.planPreTurnContextSync] / [ChatPromptExecutionCoordinator.executePreTurnContextSync]
 * - [ContextCompactionCoordinator.planManualCompaction]
 * - [OmniVoiceSheetController.dispatchSessionExit] + [ImageAttachmentComposerState.resolveSendAction]
 * - [LlamaSessionCoordinator] (`resetAndRestoreConversationOnDispatcher`, `resetContextWithSystemPromptOnDispatcher`, `restoreConversationOnDispatcher`)
 * - [ServerFirstChatBridge] + [LocalServerChatClient.serializeChatRequest]
 * - [DualStackArbitrator.LeaseEngine]
 */
class OmniToChatHistoryRestoreTest {

    private val systemPrompt = "You are MiniCPM-o 5.5."
    private val voiceQuestion = "你能看到我的屏幕吗"
    private val voiceAnswer = "不能，我无法看到你的屏幕。"
    private val followUpQuestion = "为什么？"

    private data class NativeRestoreCall(
        val roles: List<String>,
        val texts: List<String>,
        val imageCounts: List<Int>,
        val imageCountTotal: Int,
    )

    @OptIn(ExperimentalCoroutinesApi::class)
    private inner class SessionHarness(
        initialState: LlamaState = LlamaState.ModelReady,
    ) {
        val bridge = ServerFirstChatBridge()
        val pendingNativeImages = mutableListOf<ByteArray>()
        val lifecycleTracker = SessionLifecycleTracker()
        val nativeDispatcher = Dispatchers.Unconfined
        var state: LlamaState = initialState
        var readyForSystemPrompt: Boolean = false
        var appliedSystemPrompt: String? = systemPrompt
        var pendingNativeVideoPrefill: Boolean = false
        var lastServerTurnMetrics: ServerFirstChatBridge.TurnPerformanceMetrics? = null
        var nativeHistorySyncedWithBridge: Boolean = false
        var fullResetCount: Int = 0
        var processSystemPromptCount: Int = 0
        var restoreHistoryReturnCode: Int = 0
        var restoreHistoryThrows: Exception? = null
        var fullResetThrows: Exception? = null
        val nativeRestores = mutableListOf<NativeRestoreCall>()

        val coordinator = LlamaSessionCoordinator(
            context = null,
            llamaDispatcher = nativeDispatcher,
            serverFirstBridge = bridge,
            pendingNativeImages = pendingNativeImages,
            lifecycleTracker = lifecycleTracker,
            isNativeLoaded = { true },
            isReady = { state is LlamaState.ModelReady },
            currentState = { state },
            setState = { state = it },
            isReadyForSystemPrompt = { readyForSystemPrompt },
            setReadyForSystemPrompt = { readyForSystemPrompt = it },
            setAppliedSystemPrompt = { appliedSystemPrompt = it },
            setPendingNativeVideoPrefill = { pendingNativeVideoPrefill = it },
            setLastServerTurnMetrics = { lastServerTurnMetrics = it },
            setNativeHistorySyncedWithBridge = { nativeHistorySyncedWithBridge = it },
            readUriBytes = { uri -> if (uri == "content://photo/1") byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0x01) else null },
            nativeConfigureKvSnapshots = { _, _, _ -> },
            nativeGetKvSnapshotStats = { LongArray(0) },
            nativeClearKvSnapshots = { true },
            chatTemplateNative = { "{{ tools }}" },
            setToolSchemasNative = {},
            processSystemPromptNative = {
                processSystemPromptCount++
                0
            },
            processSystemPromptKeepStateNative = { 0 },
            fullResetNative = {
                fullResetThrows?.let { throw it }
                fullResetCount++
            },
            restoreHistoryNative = { roles, texts, counts, images ->
                restoreHistoryThrows?.let { throw it }
                nativeRestores.add(
                    NativeRestoreCall(
                        roles = roles.toList(),
                        texts = texts.toList(),
                        imageCounts = counts.toList(),
                        imageCountTotal = images.size,
                    )
                )
                restoreHistoryReturnCode
            },
            nativeErrorSuffix = { "" },
            consumePendingPressure = {},
            logInfo = {},
            logWarn = { _, _ -> },
            logError = { _, _ -> },
        )

        fun buildSerializedMessages(userText: String): List<Map<String, Any?>> {
            val (request, _) = bridge.buildTurnRequest(
                modelId = "minicpm-o-5.5-35b-a3b-hq4",
                userText = userText,
                maxTokens = 256,
                enableThinking = false,
                temperature = 0.0f,
            )
            val body = LocalServerChatClient.serializeChatRequest(request)
            @Suppress("UNCHECKED_CAST")
            return (LocalServerChatClient.MinimalJson.parse(body) as Map<String, Any?>)["messages"]
                as List<Map<String, Any?>>
        }
    }

    @Test
    fun residentModelAfterOmniVoiceTurnReplaysHistoryBeforeStreamChatPrompt() = runBlocking {
        // Simulate MiniCPM-o 5.5 resident after withBorrowedResidentLlm:
        // nativeHistorySyncedWithBridge = false, bridge has no voice turns, pendingRestore = true.
        val harness = SessionHarness()
        harness.nativeHistorySyncedWithBridge = false
        harness.bridge.setSystemPrompt(systemPrompt)
        assertFalse(harness.bridge.hasCommittedTurns())

        var convId: String? = "conv-omni-1"
        var loadToken = 1L
        val messages = mutableListOf<ChatMessage>(
            ChatMessage.WelcomeCard(isOmniDuplex = true),
            ChatMessage.UserMessage(id = 1L, text = voiceQuestion),
            ChatMessage.AiMessage(id = 2L, text = voiceAnswer, replyComplete = true),
        )
        var pendingRestore = true
        var diskReads = 0
        val replay = ConversationReplay(
            currentConversationId = { convId },
            currentConversationLoadToken = { loadToken },
            messages = messages,
            hiddenHistory = { emptyList() },
            load = { _, _ ->
                diskReads++
                null
            },
        )

        // sendPrompt() appends outgoing user bubble + placeholder AI bubble before context sync.
        val userMsgId = 3L
        val aiMsgId = 4L
        messages.add(ChatMessage.UserMessage(id = userMsgId, text = followUpQuestion))
        messages.add(ChatMessage.AiMessage(id = aiMsgId, text = "", isGenerating = true))

        // Baseline behavior proof: legacy shouldResetContextBeforeFirstTurn returns false because
        // voice turn makes isFirstUserTurn == false, which previously skipped restore completely.
        assertFalse(
            ChatPromptExecutionCoordinator.shouldResetContextBeforeFirstTurn(
                isFirstUserTurn = replay.isFirstUserTurn(pendingRestore),
                resetStatsForTextOnlyTurn = true,
                appliedSystemPrompt = harness.appliedSystemPrompt,
                expectedSystemPrompt = systemPrompt,
                hasCommittedTurns = harness.bridge.hasCommittedTurns(),
                pendingRestore = pendingRestore,
            )
        )

        val target = checkNotNull(replay.capture())
        val priorTurns = replay.snapshotHistoryTurns(setOf(userMsgId, aiMsgId))
        val plan = ChatPromptExecutionCoordinator.planPreTurnContextSync(
            pendingRestore = pendingRestore,
            priorTurns = priorTurns,
            isFirstUserTurn = replay.isFirstUserTurn(pendingRestore),
            resetStatsForTextOnlyTurn = true,
            appliedSystemPrompt = harness.appliedSystemPrompt,
            expectedSystemPrompt = systemPrompt,
            hasCommittedTurns = harness.bridge.hasCommittedTurns(),
        )
        assertEquals(ChatPromptExecutionCoordinator.PreTurnContextSyncAction.RESTORE_HISTORY, plan.action)
        assertTrue(plan.failClosedOnError)
        assertEquals(listOf("user", "assistant"), plan.turnsToRestore.map { it.role })
        assertEquals(listOf(voiceQuestion, voiceAnswer), plan.turnsToRestore.map { it.text })

        ChatPromptExecutionCoordinator.executePreTurnContextSync(
            plan = plan,
            resetAndRestore = { turns ->
                harness.coordinator.resetAndRestoreConversationOnDispatcher(
                    turns = turns,
                    systemPrompt = systemPrompt,
                    toolEnabled = false,
                    toolSchemasOverride = null,
                )
            },
            resetEmptyContext = { throw AssertionError("Must restore history, not reset to empty") },
            onSuccess = { restoredTurns ->
                replay.markRestored(target, restoredTurns)
                pendingRestore = false
            },
        )

        assertFalse("pendingRestore must clear after successful replay", pendingRestore)
        assertEquals("in-memory snapshot must never wait on disk read", 0, diskReads)
        assertTrue("native history sync flag must be restored to true", harness.nativeHistorySyncedWithBridge)
        assertEquals(LlamaState.ModelReady, harness.state)
        assertEquals(1, harness.fullResetCount)
        assertEquals(1, harness.nativeRestores.size)
        assertEquals(
            listOf("system", "user", "assistant"),
            harness.nativeRestores.single().roles,
        )
        assertEquals(
            listOf(systemPrompt, voiceQuestion, voiceAnswer),
            harness.nativeRestores.single().texts,
        )

        // Verify the exact Server-First HTTP payload sent for the follow-up "为什么？".
        val sent = harness.buildSerializedMessages(followUpQuestion)
        assertEquals(listOf("system", "user", "assistant", "user"), sent.map { it["role"] })
        assertEquals(
            listOf(systemPrompt, voiceQuestion, voiceAnswer, followUpQuestion),
            sent.map { it["content"] },
        )
    }

    @Test
    fun failedHistoryReplayFailsClosedPreservesPendingRestoreAndAllowsCleanRetry() = runBlocking {
        val failureCases: List<Pair<String, (SessionHarness) -> Unit>> = listOf(
            "dual_stack_busy" to { h ->
                h.fullResetThrows = DualStackBusyException(
                    DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE,
                    "image active",
                )
            },
            "native_restore_nonzero" to { h -> h.restoreHistoryReturnCode = -1 },
            "native_timeout" to { h ->
                h.restoreHistoryThrows = LlamaEngineRuntimeHelpers.NativeCallTimeoutException(
                    "restoreHistory timed out",
                    RuntimeException("timeout"),
                )
            },
            "unknown_exception" to { h -> h.restoreHistoryThrows = RuntimeException("unexpected crash") },
            "cancellation" to { h -> h.restoreHistoryThrows = CancellationException("cancelled mid-restore") },
        )

        for ((label, injectFault) in failureCases) {
            val harness = SessionHarness()
            val messages = mutableListOf<ChatMessage>(
                ChatMessage.UserMessage(id = 1L, text = voiceQuestion),
                ChatMessage.AiMessage(id = 2L, text = voiceAnswer, replyComplete = true),
            )
            val pendingRestoreState = PendingRestoreState().apply { markPending() }
            val replay = ConversationReplay(
                currentConversationId = { "conv-$label" },
                currentConversationLoadToken = { 1L },
                messages = messages,
                hiddenHistory = { emptyList() },
                load = { _, _ -> null },
            )

            // Attempt 1: send "为什么？" while fault is active.
            val attempt1UserId = 3L
            val attempt1AiId = 4L
            messages.add(ChatMessage.UserMessage(id = attempt1UserId, text = followUpQuestion))
            messages.add(ChatMessage.AiMessage(id = attempt1AiId, text = "", isGenerating = true))
            injectFault(harness)

            var streamCalls = 0
            val target1 = checkNotNull(replay.capture())
            val (pending1, capturedGen1) = pendingRestoreState.capture()
            val plan1 = ChatPromptExecutionCoordinator.planPreTurnContextSync(
                pendingRestore = pending1,
                priorTurns = replay.snapshotHistoryTurns(setOf(attempt1UserId, attempt1AiId)),
                isFirstUserTurn = replay.isFirstUserTurn(pending1),
                resetStatsForTextOnlyTurn = true,
                appliedSystemPrompt = harness.appliedSystemPrompt,
                expectedSystemPrompt = systemPrompt,
                hasCommittedTurns = harness.bridge.hasCommittedTurns(),
            )
            var caught: Exception? = null
            try {
                ChatPromptExecutionCoordinator.executePreTurnContextSync(
                    plan = plan1,
                    resetAndRestore = { turns ->
                        harness.coordinator.resetAndRestoreConversationOnDispatcher(
                            turns = turns,
                            systemPrompt = systemPrompt,
                            toolEnabled = false,
                            toolSchemasOverride = null,
                        )
                    },
                    resetEmptyContext = { throw AssertionError("Unexpected empty reset for $label") },
                    onSuccess = {
                        replay.markRestored(target1, it)
                        pendingRestoreState.clearIfGenerationMatches(capturedGen1)
                    },
                )
                streamCalls++
            } catch (e: CancellationException) {
                caught = e
                val exclude = ChatPromptExecutionCoordinator.shouldExcludeUserOnCancel("")
                assertTrue("cancelled pre-turn restore ($label) must exclude unsent user bubble", exclude)
                val idx = messages.indexOfFirst { it.id == attempt1UserId }
                messages[idx] = (messages[idx] as ChatMessage.UserMessage).copy(excludeFromHistory = true)
                val aiIdx = messages.indexOfFirst { it.id == attempt1AiId }
                messages[aiIdx] = (messages[aiIdx] as ChatMessage.AiMessage).copy(isGenerating = false, status = "cancelled")
            } catch (e: Exception) {
                caught = e
                // Mirrors sendPrompt()'s catch/finally exclusion on empty response.
                val exclude = ChatPromptExecutionCoordinator.shouldExcludeUserOnError(responseEmpty = true, error = e)
                assertTrue("failed pre-turn restore ($label) must exclude unsent user bubble", exclude)
                val idx = messages.indexOfFirst { it.id == attempt1UserId }
                messages[idx] = (messages[idx] as ChatMessage.UserMessage).copy(excludeFromHistory = true)
                val aiIdx = messages.indexOfFirst { it.id == attempt1AiId }
                messages[aiIdx] = (messages[aiIdx] as ChatMessage.AiMessage).copy(isGenerating = false, status = e.message)
            }

            assertNotNull("Expected failure for $label", caught)
            if (label == "cancellation") {
                assertTrue("CancellationException must propagate unswallowed", caught is CancellationException)
            }
            assertEquals("Must NEVER call streamChatPrompt when restore fails ($label)", 0, streamCalls)
            assertTrue("pendingRestore must stay true after failed restore ($label)", pendingRestoreState.isPending)
            assertFalse("Bridge must not hold stale turns after failed restore ($label)", harness.bridge.hasCommittedTurns())

            // Attempt 2: fault clears (and engine is ready again after recovery/reload) -> retry succeeds
            // cleanly without duplicating attempt 1's failed "为什么？" bubble.
            harness.fullResetThrows = null
            harness.restoreHistoryThrows = null
            harness.restoreHistoryReturnCode = 0
            harness.state = LlamaState.ModelReady

            val attempt2UserId = 5L
            val attempt2AiId = 6L
            messages.add(ChatMessage.UserMessage(id = attempt2UserId, text = followUpQuestion))
            messages.add(ChatMessage.AiMessage(id = attempt2AiId, text = "", isGenerating = true))

            val target2 = checkNotNull(replay.capture())
            val (pending2, capturedGen2) = pendingRestoreState.capture()
            val prior2 = replay.snapshotHistoryTurns(setOf(attempt2UserId, attempt2AiId))
            assertEquals(
                "Retry ($label) must replay only the voice turn, excluding attempt 1's failed bubble",
                listOf(voiceQuestion, voiceAnswer),
                prior2.map { it.text },
            )
            val plan2 = ChatPromptExecutionCoordinator.planPreTurnContextSync(
                pendingRestore = pending2,
                priorTurns = prior2,
                isFirstUserTurn = replay.isFirstUserTurn(pending2),
                resetStatsForTextOnlyTurn = true,
                appliedSystemPrompt = harness.appliedSystemPrompt,
                expectedSystemPrompt = systemPrompt,
                hasCommittedTurns = harness.bridge.hasCommittedTurns(),
            )
            ChatPromptExecutionCoordinator.executePreTurnContextSync(
                plan = plan2,
                resetAndRestore = { turns ->
                    harness.coordinator.resetAndRestoreConversationOnDispatcher(
                        turns = turns,
                        systemPrompt = systemPrompt,
                        toolEnabled = false,
                        toolSchemasOverride = null,
                    )
                },
                resetEmptyContext = { throw AssertionError("Unexpected empty reset on retry for $label") },
                onSuccess = {
                    replay.markRestored(target2, it)
                    pendingRestoreState.clearIfGenerationMatches(capturedGen2)
                },
            )
            streamCalls++

            assertFalse("pendingRestore must clear after retry succeeds ($label)", pendingRestoreState.isPending)
            assertEquals(1, streamCalls)
            val sent = harness.buildSerializedMessages(followUpQuestion)
            assertEquals(
                listOf(systemPrompt, voiceQuestion, voiceAnswer, followUpQuestion),
                sent.map { it["content"] },
            )
        }
    }

    @Test
    fun loadModelThenSendReplaysInMemoryVoiceTurnWithoutDiskWriteRaceAndPreservesHiddenHistory() = runBlocking {
        // Hidden turns from a prior lazy model switch + newly appended voice turn in memory,
        // while disk still has only a stale/empty snapshot because ConversationStore.writeScope
        // has not flushed yet (or failed).
        val hidden = listOf<ChatMessage>(
            ChatMessage.UserMessage(id = 1L, text = "Earlier text turn"),
            ChatMessage.AiMessage(id = 2L, text = "Earlier text answer", replyComplete = true),
        )
        val visible = mutableListOf<ChatMessage>(
            ChatMessage.WelcomeCard(isOmniDuplex = true),
            ChatMessage.UserMessage(id = 3L, text = voiceQuestion),
            ChatMessage.AiMessage(id = 4L, text = voiceAnswer, replyComplete = true),
        )
        var diskLoadInvocations = 0
        val replay = ConversationReplay(
            currentConversationId = { "conv-race-free" },
            currentConversationLoadToken = { 7L },
            messages = visible,
            hiddenHistory = { hidden },
            load = { _, _ ->
                diskLoadInvocations++
                // Simulate stale disk missing the voice turn (or null on failed save).
                hidden
            },
        )

        // Verify any previously cached DisplayLoad is released by restoreFromMemory() (no heap pin).
        val staleLoaded = ConversationStore.DisplayLoad(
            hidden.toMutableList(),
            ConversationStore.FileVersion(1, 2, 3, 4, 5, 6, 7),
        )
        replay.rememberLoaded(staleLoaded)
        assertTrue(replay.hasCachedDisplaySourceForTest())

        // Capture before loadModelThenSend adds the pending prompt & loading placeholder.
        val target = checkNotNull(replay.capture())
        val pendingTextId = 5L
        val loadingPlaceholderId = 6L
        visible.add(ChatMessage.UserMessage(id = pendingTextId, text = followUpQuestion, excludeFromHistory = true))
        visible.add(ChatMessage.AiMessage(id = loadingPlaceholderId, text = "", isGenerating = true, isLoadingPlaceholder = true))

        val harness = SessionHarness()
        harness.bridge.setSystemPrompt(systemPrompt)

        // Matches ChatModelSessionCoordinator.restoreConversationHistory() using restoreFromMemory.
        replay.restoreFromMemory(target, excludeMessageIds = setOf(pendingTextId)) { turns ->
            harness.coordinator.restoreConversationOnDispatcher(turns)
        }

        assertFalse("restoreFromMemory must release any cached DisplayLoad reference", replay.hasCachedDisplaySourceForTest())
        assertEquals("restoreFromMemory must not read stale disk state", 0, diskLoadInvocations)
        assertFalse(
            "Restored hiddenHistory must prevent subsequent sendPrompt from treating turn as first user turn",
            replay.isFirstUserTurn(pendingRestore = false),
        )
        val sent = harness.buildSerializedMessages(followUpQuestion)
        assertEquals(
            listOf("system", "user", "assistant", "user", "assistant", "user"),
            sent.map { it["role"] },
        )
        assertEquals(
            listOf(
                systemPrompt,
                "Earlier text turn",
                "Earlier text answer",
                voiceQuestion,
                voiceAnswer,
                followUpQuestion,
            ),
            sent.map { it["content"] },
        )
    }

    @Test
    fun restoreFromMemoryAbortsCleanlyWhenConversationSwitchesMidReplay() = runBlocking {
        var convId = "conv-A"
        var loadToken = 1L
        val visible = mutableListOf<ChatMessage>()
        val hidden = listOf<ChatMessage>(ChatMessage.UserMessage(id = 10L, text = "hidden"))
        val replay = ConversationReplay(
            currentConversationId = { convId },
            currentConversationLoadToken = { loadToken },
            messages = visible,
            hiddenHistory = { hidden },
            load = { _, _ -> null },
        )
        for (reopenSameId in listOf(false, true)) {
            convId = "conv-A"
            loadToken = 1L
            visible.clear()
            visible.add(ChatMessage.WelcomeCard())
            visible.add(ChatMessage.UserMessage(id = 1L, text = voiceQuestion))
            visible.add(ChatMessage.AiMessage(id = 2L, text = voiceAnswer, replyComplete = true))
            val target = checkNotNull(replay.capture())
            val entered = CompletableDeferred<Unit>()
            val resume = CompletableDeferred<Unit>()
            val job = async {
                replay.restoreFromMemory(target) {
                    entered.complete(Unit)
                    resume.await()
                }
            }
            withTimeout(5_000) { entered.await() }
            // Simulate openConversation(): switch ID or bump loadToken AND replace visible rows
            // with a fresh outgoing first turn so isFirstUserTurn(false) strictly tests whether
            // restoredHiddenHistory leaked onto the new target.
            if (reopenSameId) loadToken++ else convId = "conv-B"
            visible.clear()
            visible.add(ChatMessage.WelcomeCard())
            visible.add(ChatMessage.UserMessage(id = 99L, text = "first turn in switched chat"))
            resume.complete(Unit)
            var cancelled = false
            try {
                job.await()
            } catch (_: CancellationException) {
                cancelled = true
            }
            assertTrue("Switch during restoreFromMemory must cancel cleanly", cancelled)
            assertTrue(
                "Switched/reopened chat must NOT inherit restoredHiddenHistory from aborted replay",
                replay.isFirstUserTurn(pendingRestore = false),
            )
        }
    }

    @Test
    fun imageAndVideoPrefillAfterVoiceTurnPreserveVoiceHistoryAndExcludePendingMediaBubble() = runBlocking {
        val harness = SessionHarness()
        val hidden = listOf<ChatMessage>(
            ChatMessage.UserMessage(id = 1L, text = "Hidden pre-switch prompt"),
            ChatMessage.AiMessage(id = 2L, text = "Hidden pre-switch reply", replyComplete = true),
        )
        val visible = mutableListOf<ChatMessage>(
            ChatMessage.WelcomeCard(),
            ChatMessage.UserMessage(id = 3L, text = voiceQuestion),
            ChatMessage.AiMessage(id = 4L, text = voiceAnswer, replyComplete = true),
        )
        var pendingRestore = true
        val replay = ConversationReplay(
            currentConversationId = { "conv-img-after-voice" },
            currentConversationLoadToken = { 1L },
            messages = visible,
            hiddenHistory = { hidden },
            load = { _, _ -> null },
        )

        // Case 1: Image prefill adds pending image UserMessage (excludeFromHistory = true),
        // calls prepareFirstTurnContextBeforeImagePrefill(imageMsgId), prefills image, then sendPrompt().
        val imageMsgId = 5L
        val imagePrompt = "看看这张图里有什么"
        visible.add(
            ChatMessage.UserMessage(
                id = imageMsgId,
                text = imagePrompt,
                imageUri = "content://photo/1",
                isPrefilling = true,
                excludeFromHistory = true,
            )
        )
        val target = checkNotNull(replay.capture())
        val prefillPlan = ChatPromptExecutionCoordinator.planPreTurnContextSync(
            pendingRestore = pendingRestore,
            priorTurns = replay.snapshotHistoryTurns(setOf(imageMsgId)),
            isFirstUserTurn = replay.isFirstUserTurn(pendingRestore),
            resetStatsForTextOnlyTurn = true,
            appliedSystemPrompt = harness.appliedSystemPrompt,
            expectedSystemPrompt = systemPrompt,
            hasCommittedTurns = harness.bridge.hasCommittedTurns(),
        )
        assertEquals(ChatPromptExecutionCoordinator.PreTurnContextSyncAction.RESTORE_HISTORY, prefillPlan.action)
        ChatPromptExecutionCoordinator.executePreTurnContextSync(
            plan = prefillPlan,
            resetAndRestore = { turns ->
                harness.coordinator.resetAndRestoreConversationOnDispatcher(
                    turns = turns,
                    systemPrompt = systemPrompt,
                    toolEnabled = false,
                    toolSchemasOverride = null,
                )
            },
            resetEmptyContext = { throw AssertionError("Must restore voice + hidden turns, not clear them") },
            onSuccess = { restoredTurns ->
                replay.markRestored(target, restoredTurns)
                pendingRestore = false
            },
        )
        assertFalse(pendingRestore)

        // Simulate engine.prefillImage() attaching pending image, followed by sendPrompt(userMessageAlreadyAdded=true).
        harness.bridge.addPendingImage(byteArrayOf(1, 2, 3, 4))
        visible[visible.lastIndex] = (visible.last() as ChatMessage.UserMessage).copy(
            isPrefilling = false,
            excludeFromHistory = false,
        )
        val postPrefillSendPlan = ChatPromptExecutionCoordinator.planPreTurnContextSync(
            pendingRestore = pendingRestore,
            priorTurns = emptyList(),
            isFirstUserTurn = replay.isFirstUserTurn(pendingRestore),
            resetStatsForTextOnlyTurn = false,
            appliedSystemPrompt = harness.appliedSystemPrompt,
            expectedSystemPrompt = systemPrompt,
            hasCommittedTurns = harness.bridge.hasCommittedTurns(),
        )
        assertEquals(
            "sendPrompt after image prefill must NOT reset restored voice history or drop prefilled image",
            ChatPromptExecutionCoordinator.PreTurnContextSyncAction.NONE,
            postPrefillSendPlan.action,
        )
        val sent = harness.buildSerializedMessages(imagePrompt)
        assertEquals(
            listOf("system", "user", "assistant", "user", "assistant", "user"),
            sent.map { it["role"] },
        )
        assertEquals(voiceQuestion, sent[3]["content"])
        assertEquals(voiceAnswer, sent[4]["content"])
        assertTrue(sent.last()["content"].toString().contains("image_url"))
        assertTrue(sent.last()["content"].toString().contains(imagePrompt))

        // Gallery video is not yet accepted until frames finish encoding. Its source URI is
        // never passed to image replay, including after a successful prefill.
        pendingRestore = true
        val videoMsgId = 6L
        visible.add(
            ChatMessage.UserMessage(
                id = videoMsgId,
                text = "",
                isVideo = true,
                imageUri = "content://video/1",
                isPrefilling = true,
                excludeFromHistory = true,
            )
        )
        val videoPriorTurns = replay.snapshotHistoryTurns(setOf(videoMsgId))
        assertFalse(
            "In-flight video bubble must be excluded from priorTurns during prefill restore",
            videoPriorTurns.any { "content://video/1" in it.imageUris },
        )
        assertTrue(videoPriorTurns.any { it.text == voiceQuestion })
        assertTrue(videoPriorTurns.any { it.text == voiceAnswer })
        visible[visible.lastIndex] = (visible.last() as ChatMessage.UserMessage).copy(
            isPrefilling = false,
            excludeFromHistory = false,
        )
        assertEquals(videoPriorTurns, replay.snapshotHistoryTurns())
    }

    @Test
    fun assistantOnlyVoiceGreetingFollowedByImagePrefillIsNotWipedBySendPrompt() = runBlocking {
        // Edge case: Omni turn with blank user transcript leaves only an assistant bubble in messages.
        val harness = SessionHarness()
        val visible = mutableListOf<ChatMessage>(
            ChatMessage.AiMessage(id = 1L, text = "你好，有什么可以帮你的？", replyComplete = true),
            ChatMessage.UserMessage(id = 2L, text = "看看这张图", isPrefilling = true, excludeFromHistory = true),
        )
        var pendingRestore = true
        val replay = ConversationReplay(
            currentConversationId = { "conv-asst-only" },
            currentConversationLoadToken = { 1L },
            messages = visible,
            hiddenHistory = { emptyList() },
            load = { _, _ -> null },
        )
        val target = checkNotNull(replay.capture())
        val prefillPlan = ChatPromptExecutionCoordinator.planPreTurnContextSync(
            pendingRestore = pendingRestore,
            priorTurns = replay.snapshotHistoryTurns(setOf(2L)),
            isFirstUserTurn = replay.isFirstUserTurn(pendingRestore),
            resetStatsForTextOnlyTurn = true,
            appliedSystemPrompt = harness.appliedSystemPrompt,
            expectedSystemPrompt = systemPrompt,
            hasCommittedTurns = harness.bridge.hasCommittedTurns(),
        )
        assertEquals(ChatPromptExecutionCoordinator.PreTurnContextSyncAction.RESTORE_HISTORY, prefillPlan.action)
        ChatPromptExecutionCoordinator.executePreTurnContextSync(
            plan = prefillPlan,
            resetAndRestore = { turns ->
                harness.coordinator.resetAndRestoreConversationOnDispatcher(
                    turns = turns,
                    systemPrompt = systemPrompt,
                    toolEnabled = false,
                    toolSchemasOverride = null,
                )
            },
            resetEmptyContext = { throw AssertionError("Must restore assistant greeting") },
            onSuccess = { restored ->
                replay.markRestored(target, restored)
                pendingRestore = false
            },
        )
        harness.bridge.addPendingImage(byteArrayOf(7, 8, 9))
        visible[1] = (visible[1] as ChatMessage.UserMessage).copy(isPrefilling = false, excludeFromHistory = false)

        // isFirstUserTurn(false) MUST recognize the prior assistant history turn so sendPrompt()
        // does not wipe the restored assistant turn and prefilled image.
        assertFalse(replay.isFirstUserTurn(pendingRestore = false))
        val sendPlan = ChatPromptExecutionCoordinator.planPreTurnContextSync(
            pendingRestore = false,
            priorTurns = emptyList(),
            isFirstUserTurn = replay.isFirstUserTurn(pendingRestore = false),
            resetStatsForTextOnlyTurn = false,
            appliedSystemPrompt = harness.appliedSystemPrompt,
            expectedSystemPrompt = systemPrompt,
            hasCommittedTurns = harness.bridge.hasCommittedTurns(),
        )
        assertEquals(ChatPromptExecutionCoordinator.PreTurnContextSyncAction.NONE, sendPlan.action)
        val sent = harness.buildSerializedMessages("看看这张图")
        assertEquals(listOf("system", "assistant", "user"), sent.map { it["role"] })
        assertEquals("你好，有什么可以帮你的？", sent[1]["content"])
        assertTrue(sent[2]["content"].toString().contains("image_url"))
    }

    @Test
    fun nullOrInvalidConversationIdOnFirstVoiceTurnAllocatesDraftIdAndRestoresCleanly() = runBlocking {
        var currentConversationId: String? = null
        val messages = mutableListOf<ChatMessage>()
        val replay = ConversationReplay(
            currentConversationId = { currentConversationId },
            currentConversationLoadToken = { 1L },
            messages = messages,
            hiddenHistory = { emptyList() },
            load = { _, _ -> null },
        )

        // Before allocation, capture() is null (mirroring the unguarded startHoldToTalk/showOmniVoice/appendCallMessages bug).
        assertNull(replay.capture())

        // Invalid / traversal IDs are rejected and replaced with a fresh draft UUID.
        val sanitizedFromTraversal = ConversationReplay.ensureConversationId("../bad")
        assertTrue(ConversationStore.isValidConversationId(sanitizedFromTraversal))
        assertNotEquals("../bad", sanitizedFromTraversal)

        // Allocating for null assigns a valid draft ID and keeps it stable on subsequent calls.
        val allocated = ConversationReplay.ensureConversationId(currentConversationId)
            .also { currentConversationId = it }
        assertTrue(ConversationStore.isValidConversationId(allocated))
        assertEquals(allocated, ConversationReplay.ensureConversationId(currentConversationId))

        // Append voice turn into the newly allocated draft conversation and replay.
        messages.add(ChatMessage.UserMessage(id = 1L, text = voiceQuestion))
        messages.add(ChatMessage.AiMessage(id = 2L, text = voiceAnswer, replyComplete = true))
        val target = replay.capture()
        assertNotNull("capture() must succeed once draft ID is allocated", target)
        assertEquals(allocated, target!!.id)
        assertTrue(target.expectsHistory)

        val harness = SessionHarness()
        harness.bridge.setSystemPrompt(systemPrompt)
        replay.restoreFromMemory(target) { turns ->
            harness.coordinator.resetAndRestoreConversationOnDispatcher(
                turns = turns,
                systemPrompt = systemPrompt,
                toolEnabled = false,
                toolSchemasOverride = null,
            )
        }
        val sent = harness.buildSerializedMessages(followUpQuestion)
        assertEquals(
            listOf(systemPrompt, voiceQuestion, voiceAnswer, followUpQuestion),
            sent.map { it["content"] },
        )
    }

    @Test
    fun freshTextOnlyConversationIsolationAndSoftPromptRefreshRemainUnregressed() = runBlocking {
        // Case 1: Fresh chat with pendingRestore = true and only excluded/recap/welcome rows
        // MUST reset empty context (discarding stale prior chat turns) and clear pendingRestore.
        val harness = SessionHarness()
        harness.bridge.restoreTurns(
            listOf(
                ChatHistoryTurn("system", systemPrompt) to emptyList(),
                ChatHistoryTurn("user", "stale previous chat") to emptyList(),
                ChatHistoryTurn("assistant", "stale previous answer") to emptyList(),
            )
        )
        assertTrue(harness.bridge.hasCommittedTurns())

        val recapSession = MeetingMinutesExporter.Session(
            mode = MeetingMinutesExporter.CallMode.VOICE,
            durationMillis = 1_000L,
            timestampMillis = 1000L,
            turns = emptyList(),
        )
        val messages = mutableListOf<ChatMessage>(
            ChatMessage.WelcomeCard(),
            ChatMessage.UserMessage(id = 1L, text = "cancelled", excludeFromHistory = true),
            ChatMessage.AiMessage(id = 2L, text = "partial"),
            ChatMessage.AiMessage(id = 3L, text = "Call summary", callRecap = recapSession),
            ChatMessage.UserMessage(id = 4L, text = "Fresh question"),
            ChatMessage.AiMessage(id = 5L, text = "", isGenerating = true),
        )
        var pendingRestore = true
        val replay = ConversationReplay(
            currentConversationId = { "conv-fresh-isolated" },
            currentConversationLoadToken = { 1L },
            messages = messages,
            hiddenHistory = { emptyList() },
            load = { _, _ -> null },
        )
        val priorTurns = replay.snapshotHistoryTurns(setOf(4L, 5L))
        assertTrue("Excluded turns and call recaps must yield empty history", priorTurns.isEmpty())
        assertTrue(replay.isFirstUserTurn(pendingRestore = false))

        val plan = ChatPromptExecutionCoordinator.planPreTurnContextSync(
            pendingRestore = pendingRestore,
            priorTurns = priorTurns,
            isFirstUserTurn = replay.isFirstUserTurn(pendingRestore),
            resetStatsForTextOnlyTurn = true,
            appliedSystemPrompt = systemPrompt,
            expectedSystemPrompt = systemPrompt,
            hasCommittedTurns = harness.bridge.hasCommittedTurns(),
        )
        assertEquals(ChatPromptExecutionCoordinator.PreTurnContextSyncAction.RESET_EMPTY_CONTEXT, plan.action)
        assertTrue(plan.failClosedOnError)

        ChatPromptExecutionCoordinator.executePreTurnContextSync(
            plan = plan,
            resetAndRestore = { throw AssertionError("Empty priorTurns must reset, not restore") },
            resetEmptyContext = {
                harness.coordinator.resetContextWithSystemPromptOnDispatcher(
                    prompt = systemPrompt,
                    toolEnabled = false,
                    toolSchemasOverride = null,
                )
            },
            onSuccess = { pendingRestore = false },
        )
        assertFalse(pendingRestore)
        assertFalse("Stale prior chat turns must be wiped", harness.bridge.hasCommittedTurns())
        val sent = harness.buildSerializedMessages("Fresh question")
        assertEquals(listOf("system", "user"), sent.map { it["role"] })
        assertEquals(listOf(systemPrompt, "Fresh question"), sent.map { it["content"] })

        // Case 2: Soft system-prompt refresh (no prior turns, no pendingRestore) degrades cleanly on error.
        val softPlan = ChatPromptExecutionCoordinator.planPreTurnContextSync(
            pendingRestore = false,
            priorTurns = emptyList(),
            isFirstUserTurn = true,
            resetStatsForTextOnlyTurn = true,
            appliedSystemPrompt = "old-prompt",
            expectedSystemPrompt = "new-prompt",
            hasCommittedTurns = false,
        )
        assertEquals(ChatPromptExecutionCoordinator.PreTurnContextSyncAction.REFRESH_SYSTEM_PROMPT, softPlan.action)
        assertFalse(softPlan.failClosedOnError)
        var softWarningCaught = false
        ChatPromptExecutionCoordinator.executePreTurnContextSync(
            plan = softPlan,
            resetAndRestore = { throw AssertionError("Unexpected restore") },
            resetEmptyContext = { throw RuntimeException("soft refresh failed") },
            onSuccess = { throw AssertionError("onSuccess must not run when soft refresh fails") },
            onSoftPromptRefreshFailure = { softWarningCaught = true },
        )
        assertTrue(softWarningCaught)

        // Case 3: Reset with null systemPrompt clears stale bridge systemPrompt and fails closed on restore error.
        val nullSysHarness = SessionHarness()
        nullSysHarness.bridge.setSystemPrompt("stale-system")
        nullSysHarness.bridge.addPendingImage(byteArrayOf(1, 2, 3))
        nullSysHarness.restoreHistoryReturnCode = 2
        var failed = false
        try {
            nullSysHarness.coordinator.resetAndRestoreConversationOnDispatcher(
                turns = listOf(ChatHistoryTurn("user", "hi")),
                systemPrompt = null,
                toolEnabled = false,
                toolSchemasOverride = null,
            )
        } catch (_: IllegalStateException) {
            failed = true
        }
        assertTrue(failed)
        assertNull(nullSysHarness.bridge.getSystemPrompt())
        assertFalse(nullSysHarness.bridge.hasPendingImages())
        assertTrue(nullSysHarness.state is LlamaState.Error)
    }

    @Test
    fun exclusiveOmniLeaseBlocksConcurrentRestoreUntilSessionEndsThenRestoresCleanly() = runBlocking {
        // Mirrors OmniVoiceSession.withBorrowedOrExclusiveLlm holding DualStackArbitrator
        // exclusive LLM lease while ModelReady fires: concurrent restore fails closed with
        // DualStackBusyException, then succeeds immediately once the Omni lease releases.
        val leaseEngine = DualStackArbitrator.LeaseEngine()
        var restoreBlockedWhileOmniActive = false
        var restoreSucceededAfterOmniExit = false

        leaseEngine.withLlmLease(
            isTargetLlmMoe = true,
            memAvailableBytes = { 0L },
            isExternalImageBusy = { false },
            isImageLoaded = { false },
            releaseIdleImage = {},
            drainImageTeardown = {},
            exclusive = true,
        ) {
            try {
                leaseEngine.withLlmLease(
                    isTargetLlmMoe = true,
                    memAvailableBytes = { 0L },
                    isExternalImageBusy = { false },
                    isImageLoaded = { false },
                    releaseIdleImage = {},
                    drainImageTeardown = {},
                ) {}
            } catch (e: DualStackBusyException) {
                restoreBlockedWhileOmniActive =
                    e.reason == DualStackBusyException.Reason.LLM_GENERATION_ACTIVE
            }
        }
        assertTrue(restoreBlockedWhileOmniActive)

        leaseEngine.withLlmLease(
            isTargetLlmMoe = true,
            memAvailableBytes = { 0L },
            isExternalImageBusy = { false },
            isImageLoaded = { false },
            releaseIdleImage = {},
            drainImageTeardown = {},
        ) {
            restoreSucceededAfterOmniExit = true
        }
        assertTrue(restoreSucceededAfterOmniExit)
    }

    @Test
    fun resetAndRestoreOnNonReadyEngineFailsClosedWithoutMutatingBridgeOrNative() = runBlocking {
        for (badState in listOf(
            LlamaState.Uninitialized,
            LlamaState.Initialized,
            LlamaState.Generating,
            LlamaState.Error(RuntimeException("prior error")),
        )) {
            val harness = SessionHarness(initialState = badState)
            harness.bridge.setSystemPrompt(systemPrompt)
            var rejected = false
            try {
                harness.coordinator.resetAndRestoreConversationOnDispatcher(
                    turns = listOf(
                        ChatHistoryTurn("user", voiceQuestion),
                        ChatHistoryTurn("assistant", voiceAnswer),
                    ),
                    systemPrompt = systemPrompt,
                    toolEnabled = false,
                    toolSchemasOverride = null,
                )
            } catch (_: IllegalStateException) {
                rejected = true
            }
            assertTrue("Non-ready state ${badState.javaClass.simpleName} must reject restore", rejected)
            assertEquals(0, harness.fullResetCount)
            assertEquals(0, harness.nativeRestores.size)
            assertFalse(harness.bridge.hasCommittedTurns())
        }
    }

    @Test
    fun manualCompactionWhilePendingRestoreWithHiddenHistoryMarksRestoredAndPreservesNextTurn() = runBlocking {
        // Conversation carries hiddenHistory (lazy model switch -> visible has only WelcomeCard)
        // while pendingRestore == true. Manual context compaction runs resetAndRestoreConversation
        // and invokes onCompactionRestored(replayTarget, compactedTurns, capturedGen), which MUST
        // call historyReplay.markRestored() so the next sendPrompt() sees isFirstUserTurn(false) == false
        // and does NOT wipe the freshly compacted context with RESET_EMPTY_CONTEXT.
        val harness = SessionHarness()
        val hidden = listOf<ChatMessage>(
            ChatMessage.UserMessage(id = 1L, text = "Explain memory allocation details " + "x".repeat(400)),
            ChatMessage.AiMessage(id = 2L, text = "Detailed memory analysis " + "y".repeat(400), replyComplete = true),
            ChatMessage.UserMessage(id = 3L, text = "Explain KV cache paging details " + "z".repeat(400)),
            ChatMessage.AiMessage(id = 4L, text = "Detailed KV paging analysis " + "w".repeat(400), replyComplete = true),
            ChatMessage.UserMessage(id = 5L, text = "Explain Omni duplex borrow lifecycle " + "a".repeat(400)),
            ChatMessage.AiMessage(id = 6L, text = "Detailed Omni borrow lifecycle " + "b".repeat(400), replyComplete = true),
            ChatMessage.UserMessage(id = 7L, text = voiceQuestion),
            ChatMessage.AiMessage(id = 8L, text = voiceAnswer, replyComplete = true),
        )
        val visible = mutableListOf<ChatMessage>(ChatMessage.WelcomeCard(isOmniDuplex = true))
        val pendingRestoreState = PendingRestoreState().apply { markPending() }
        val replay = ConversationReplay(
            currentConversationId = { "conv-compact-hidden" },
            currentConversationLoadToken = { 1L },
            messages = visible,
            hiddenHistory = { hidden },
            load = { _, _ -> null },
        )

        val rawTurns = ConversationStore.toHistoryTurns(hidden + visible)
        val compactPlan = ContextCompactionCoordinator.planManualCompaction(
            isBusy = false,
            isChatModelReady = true,
            rawTurns = rawTurns,
            systemPrompt = systemPrompt,
            contextSize = 1024,
        )
        assertTrue("Expected manual compaction to be Ready", compactPlan is ContextCompactionCoordinator.ManualCompactPlan.Ready)
        val readyPlan = compactPlan as ContextCompactionCoordinator.ManualCompactPlan.Ready

        val replayTarget = checkNotNull(replay.capture())
        val capturedGen = pendingRestoreState.generation
        harness.coordinator.resetAndRestoreConversationOnDispatcher(
            turns = readyPlan.compactedTurns,
            systemPrompt = systemPrompt,
            toolEnabled = false,
            toolSchemasOverride = null,
        )
        // Exact production callback wired in MainActivity.contextCompactionCoordinatorDelegate:
        replay.markRestored(replayTarget, readyPlan.compactedTurns)
        assertTrue(pendingRestoreState.clearIfGenerationMatches(capturedGen))
        assertFalse(pendingRestoreState.isPending)
        assertTrue(harness.bridge.hasCommittedTurns())

        // Next text turn arrives on the visible list that previously had only WelcomeCard.
        visible.add(ChatMessage.UserMessage(id = 9L, text = followUpQuestion))
        visible.add(ChatMessage.AiMessage(id = 10L, text = "", isGenerating = true))
        assertFalse(
            "Restored hiddenHistory after compaction must make isFirstUserTurn(false) == false",
            replay.isFirstUserTurn(pendingRestore = pendingRestoreState.isPending),
        )
        val nextPlan = ChatPromptExecutionCoordinator.planPreTurnContextSync(
            pendingRestore = pendingRestoreState.isPending,
            priorTurns = emptyList(),
            isFirstUserTurn = replay.isFirstUserTurn(pendingRestoreState.isPending),
            resetStatsForTextOnlyTurn = true,
            appliedSystemPrompt = harness.appliedSystemPrompt,
            expectedSystemPrompt = systemPrompt,
            hasCommittedTurns = harness.bridge.hasCommittedTurns(),
        )
        assertEquals(
            "Next turn after compaction must NOT reset compacted history",
            ChatPromptExecutionCoordinator.PreTurnContextSyncAction.NONE,
            nextPlan.action,
        )
        val sent = harness.buildSerializedMessages(followUpQuestion)
        assertTrue("Compacted context turns must remain in ServerFirstChatBridge", sent.size > 2)
        assertEquals(followUpQuestion, sent.last()["content"])
    }

    @Test
    fun pendingRestoreSerializesOverlappingClearsAndReplayAttempts() {
        val pending = PendingRestoreState()
        val clearGeneration = pending.markPending()
        val voiceGeneration = pending.markPending()
        val inFlight = checkNotNull(pending.beginInFlightRestore())
        assertEquals(voiceGeneration, inFlight)
        assertNull(pending.beginInFlightRestore())
        assertFalse(pending.clearIfGenerationMatches(clearGeneration))
        assertFalse(pending.markPendingIfGenerationMatches(clearGeneration))

        val updatedGeneration = pending.markPending()
        assertNull(pending.beginInFlightRestore())
        assertFalse(pending.clearIfGenerationMatches(inFlight))
        pending.endInFlightRestore(inFlight)
        assertEquals(updatedGeneration, pending.beginInFlightRestore())

        pending.clearUnconditionally()
        val freshGeneration = pending.markPending()
        assertNull(pending.beginInFlightRestore())
        assertFalse(pending.clearIfGenerationMatches(updatedGeneration))
        pending.endInFlightRestore(updatedGeneration)
        assertEquals(freshGeneration, pending.beginInFlightRestore())
        assertTrue(pending.clearIfGenerationMatches(freshGeneration))
        pending.endInFlightRestore(freshGeneration)
        assertFalse(pending.isPending)
        assertNull(pending.beginInFlightRestore())
    }

    @Test
    fun postCallBackfillInvalidatesCompletedAndInFlightReplay() = runBlocking {
        for (restoreAlreadyCompleted in listOf(true, false)) {
            val placeholder = "Transcribing…"
            val hidden = mutableListOf<ChatMessage>(
                ChatMessage.UserMessage(id = 1L, text = placeholder),
                ChatMessage.AiMessage(id = 2L, text = voiceAnswer, replyComplete = true),
            )
            val visible = mutableListOf<ChatMessage>(
                ChatMessage.UserMessage(id = 3L, text = placeholder),
                ChatMessage.AiMessage(id = 4L, text = "Latest answer", replyComplete = true),
            )
            val pending = PendingRestoreState().apply { markPending() }
            val replay = ConversationReplay(
                currentConversationId = { "conv-backfill" },
                currentConversationLoadToken = { 1L },
                messages = visible,
                hiddenHistory = { hidden },
                load = { _, _ -> error("Replay must use the in-memory transcript") },
            )
            val target = checkNotNull(replay.capture())
            val harness = SessionHarness()
            val backgroundGeneration = checkNotNull(pending.beginInFlightRestore())
            val restoreStarted = CompletableDeferred<Unit>()
            val continueRestore = CompletableDeferred<Unit>()
            val restore = async {
                replay.restoreFromMemory(target) { turns ->
                    harness.coordinator.resetAndRestoreConversationOnDispatcher(turns, systemPrompt, false, null)
                    restoreStarted.complete(Unit)
                    if (!restoreAlreadyCompleted) continueRestore.await()
                }
                pending.clearIfGenerationMatches(backgroundGeneration)
                pending.endInFlightRestore(backgroundGeneration)
            }
            restoreStarted.await()
            if (restoreAlreadyCompleted) restore.await()

            // The placeholder label is shared by both turns. Only the tracked ID can be patched.
            assertFalse(hidden.replaceCallTurnTranscript(3L, placeholder, voiceQuestion))
            assertTrue(visible.replaceCallTurnTranscript(3L, placeholder, voiceQuestion))
            val backfillGeneration = pending.markPending()
            if (!restoreAlreadyCompleted) {
                assertNull(pending.beginInFlightRestore())
                continueRestore.complete(Unit)
                restore.await()
            }
            assertTrue(pending.isPending)

            val outgoingId = 5L
            visible.add(ChatMessage.UserMessage(id = outgoingId, text = followUpQuestion))
            val turns = replay.snapshotHistoryTurns(setOf(outgoingId))
            harness.coordinator.resetAndRestoreConversationOnDispatcher(turns, systemPrompt, false, null)
            assertTrue(pending.clearIfGenerationMatches(backfillGeneration))
            assertNull(pending.beginInFlightRestore())
            assertEquals(
                listOf(systemPrompt, placeholder, voiceAnswer, voiceQuestion, "Latest answer", followUpQuestion),
                harness.buildSerializedMessages(followUpQuestion).map { it["content"] },
            )
            assertEquals(2, harness.nativeRestores.size)
        }
    }

    @Test
    fun failedOrCancelledAsrPublishesFallbackAndPreservesPendingReplay() = runBlocking {
        val wav = kotlin.io.path.createTempFile("omni-backfill-", ".wav").toFile()
        try {
            val failures = listOf(IllegalStateException("ASR failure"), CancellationException("ASR cancelled"))
            for (asrFailure in failures) {
                val placeholder = "Transcribing…"
                val visible = mutableListOf<ChatMessage>(ChatMessage.UserMessage(id = 1L, text = placeholder))
                val pending = PendingRestoreState().apply { markPending() }
                val backgroundGeneration = checkNotNull(pending.beginInFlightRestore())
                val discarded = mutableListOf<Int>()
                val failure = runCatching {
                    OmniVoiceSession.runUtteranceBackfill(
                        pendingBackfill = listOf(1L to CapturedUtterance(1, wav, 1_500L, 0L)),
                        isCancelled = { false },
                        canTranscribe = { true },
                        transcribe = { throw asrFailure },
                        discard = { discarded.add(it) },
                        onTranscribed = { _, _ -> error("Failed ASR cannot publish a transcript") },
                        onFallback = { id, _ ->
                            if (visible.replaceCallTurnTranscript(id, placeholder, "Voice turn")) pending.markPending()
                        },
                    )
                }.exceptionOrNull()
                if (asrFailure is CancellationException) assertEquals(asrFailure, failure)
                else assertNull(failure)
                assertEquals(listOf(1), discarded)
                assertFalse(pending.clearIfGenerationMatches(backgroundGeneration))
                pending.endInFlightRestore(backgroundGeneration)
                val retryGeneration = checkNotNull(pending.beginInFlightRestore())
                assertEquals(listOf("Voice turn"), ConversationStore.toHistoryTurns(visible).map { it.text })
                assertTrue(pending.clearIfGenerationMatches(retryGeneration))
                pending.endInFlightRestore(retryGeneration)
                assertFalse(pending.isPending)
            }
        } finally {
            wav.delete()
        }
    }

    @Test
    fun eagerReplayCompactsOversizedHistoryAndRejectsAnOversizedSystemPrompt() {
        val older = (1..12).flatMap { index ->
            listOf(
                ChatHistoryTurn("user", "Older question $index. " + "detail ".repeat(170)),
                ChatHistoryTurn("assistant", "Older answer $index. " + "detail ".repeat(170)),
            )
        }
        val recent = listOf(ChatHistoryTurn("user", voiceQuestion), ChatHistoryTurn("assistant", voiceAnswer))
        val full = listOf(ChatHistoryTurn("system", systemPrompt)) + older + recent
        val fitted = ContextCompactionCoordinator.fitHistoryForEagerReplay(full, 4096, null)
        assertTrue(fitted.size < full.size)
        assertEquals(full.first(), fitted.first())
        assertEquals(recent.map { it.text }, fitted.takeLast(2).map { it.text })
        val oversized = listOf(ChatHistoryTurn("system", "long system instruction ".repeat(1000)))
        val failure = runCatching {
            ContextCompactionCoordinator.fitHistoryForEagerReplay(oversized, 1024, null)
        }.exceptionOrNull()
        assertTrue(failure is IllegalStateException)
    }

    @Test
    fun omniVoiceSheetPendingTranscriptionAutoSendsBeforeIdleRestoreRuns() = runBlocking {
        // Within OmniVoiceSheetController, user first did a spoken reply (setting pendingRestore = true),
        // then switched to Transcribe mode and closed the sheet with a non-null transcription.
        // dispatchSessionExit() MUST refresh UI state and deliver onTranscription BEFORE onSessionIdle()
        // can start contextRefreshJob and mark isBusy() == true.
        val pendingRestoreState = PendingRestoreState().apply { markPending() }
        val events = mutableListOf<String>()
        var contextRefreshActive = false
        var generationActive = false
        var composerText = ""

        // Case 1: Blank composer -> auto-send succeeds without hitting SendBlockReason.BUSY.
        OmniVoiceSheetController.dispatchSessionExit(
            pendingTranscription = followUpQuestion,
            isStillActive = { false },
            onSessionStateChanged = { events.add("refresh_ui") },
            onTranscription = { transcript ->
                events.add("on_transcription:$transcript")
                composerText = transcript
                val action = ImageAttachmentComposerState.resolveSendAction(
                    rawInput = composerText,
                    stage = ImageAttachmentStage.Empty,
                    hasAttachedDocument = false,
                    isImageMode = false,
                    visionAvailable = true,
                    isBusy = contextRefreshActive || generationActive,
                    isDocumentExtracting = false,
                    defaultImagePrompt = "describe",
                    defaultDocumentPrompt = "summarize",
                )
                assertTrue(
                    "Auto-send transcription must not be blocked as BUSY, got $action",
                    action is ComposerSendAction.SendTextOrDocument,
                )
                generationActive = true
                events.add("send_prompt_started")
            },
            onSessionIdle = {
                events.add("on_session_idle")
                if (pendingRestoreState.isPending && !generationActive) {
                    contextRefreshActive = true
                    events.add("eager_restore_started")
                }
            },
        )
        assertEquals(
            listOf("refresh_ui", "on_transcription:$followUpQuestion", "send_prompt_started", "on_session_idle"),
            events,
        )
        assertFalse("Eager background restore must not fight active auto-send", contextRefreshActive)

        // Case 2: Existing non-blank draft -> transcription inserts without sending,
        // then onSessionIdle() triggers background restore cleanly while idle.
        events.clear()
        generationActive = false
        contextRefreshActive = false
        composerText = "Existing draft "
        OmniVoiceSheetController.dispatchSessionExit(
            pendingTranscription = followUpQuestion,
            isStillActive = { false },
            onSessionStateChanged = { events.add("refresh_ui") },
            onTranscription = { transcript ->
                events.add("on_transcription_insert:$transcript")
                composerText += transcript
            },
            onSessionIdle = {
                events.add("on_session_idle")
                if (pendingRestoreState.isPending && !generationActive) {
                    contextRefreshActive = true
                    events.add("eager_restore_started")
                }
            },
        )
        assertEquals("Existing draft $followUpQuestion", composerText)
        assertEquals(
            listOf(
                "refresh_ui",
                "on_transcription_insert:$followUpQuestion",
                "on_session_idle",
                "eager_restore_started",
            ),
            events,
        )
        assertTrue(contextRefreshActive)
    }
}
