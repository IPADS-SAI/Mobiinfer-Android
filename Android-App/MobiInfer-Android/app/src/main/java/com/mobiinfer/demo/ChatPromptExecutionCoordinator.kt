package com.mobiinfer.demo

import android.content.Context.INPUT_METHOD_SERVICE
import android.util.Log
import android.view.inputmethod.InputMethodManager
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.google.android.material.textfield.TextInputEditText
import com.mobiinfer.demo.diagnostics.MessageDiagnosticsSnapshot
import com.mobiinfer.demo.imagegen.ImageTool
import com.mobiinfer.demo.tools.AgentToolsCoordinator
import com.mobiinfer.demo.tools.AgentToolsEngine
import com.mobiinfer.demo.tools.AgentToolsProtocol
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicReference

/**
 * Coordinates interactive prompt submission, token streaming, prefill status
 * updates, bounded agent-tool follow-up rounds, image-tool handoff, and active
 * assistant-bubble mutations for [MainActivity].
 *
 * Scoped strictly to [activity]'s `lifecycleScope`.
 */
internal class ChatPromptExecutionCoordinator(
    private val activity: AppCompatActivity,
    private val etInput: TextInputEditText,
    private val messages: MutableList<ChatMessage>,
    private val chatAdapter: ChatAdapter,
    private val scrollAnchorController: ChatScrollAnchorController,
    private val conversationDrawerController: ConversationDrawerAndPersistenceController,
    private val documentAttachmentCoordinator: DocumentAttachmentCoordinator,
    private val agentToolsCoordinator: AgentToolsCoordinator,
    private val imageToolCoordinatorProvider: () -> ImageToolCoordinator,
    private val chatMediaCoordinatorIfReady: () -> ChatMediaCoordinator?,
    private val isEngineInitialized: () -> Boolean,
    private val engineProvider: () -> LlamaEngine,
    private val nextMessageId: () -> Long,
    private val contextRefreshJobProvider: () -> Job?,
    private val capturePendingRestore: () -> Pair<Boolean, Long>,
    private val onClearPendingRestoreIfGenerationMatches: (Long) -> Boolean,
    private val onMarkPendingRestore: () -> Unit,
    private val isImageMode: () -> Boolean,
    private val isH3VideoMode: () -> Boolean,
    private val isOmniDuplexMode: () -> Boolean = { false },
    private val isBusy: () -> Boolean,
    private val onEnableInput: (Boolean) -> Unit,
    private val onRefreshSendButtonState: () -> Unit,
    private val onCollapseAppBar: () -> Unit,
    private val onPersistConversation: () -> Unit,
    private val onPersistDuringStreaming: () -> Unit,
    private val onRefreshConversationList: () -> Unit,
    private val onEnsureLiveEngineInstance: () -> Boolean,
    private val onModelNotReadyReset: () -> Unit,
    private val expectedChatSystemPrompt: () -> String,
    private val chatSystemPrompt: () -> String,
    private val onFormatStreamError: (Throwable) -> String,
) {
    var generationJob: Job? = null
    var activeReplyMessageId: Long? = null
        private set
    private var activeReplyUserMessageId: Long? = null

    val isGenerating: Boolean
        get() = generationJob?.isActive == true

    internal enum class PreTurnContextSyncAction {
        NONE,
        RESTORE_HISTORY,
        RESET_EMPTY_CONTEXT,
        REFRESH_SYSTEM_PROMPT,
    }

    internal data class PreTurnContextSyncPlan(
        val action: PreTurnContextSyncAction,
        val turnsToRestore: List<ChatHistoryTurn> = emptyList(),
        val failClosedOnError: Boolean = false,
    )

    companion object {
        private const val TAG = "MainActivity"

        internal fun mergeAppendedAiText(currentText: String, extra: String): String =
            if (currentText.isBlank()) extra else currentText.trimEnd() + "\n\n" + extra

        internal fun shouldExcludeUserOnCancel(visibleReplyText: String): Boolean =
            AssistantReply.parse(visibleReplyText).answer.isBlank()

        internal fun shouldExcludeUserOnError(responseEmpty: Boolean, error: Throwable): Boolean =
            responseEmpty || ServerFirstChatBridge.isContextOverflowError(error)

        internal fun excludeReplyUserFromHistory(
            messages: MutableList<ChatMessage>,
            userMessageId: Long?,
            needsDenseHistoryRestore: () -> Boolean,
            onMarkPendingRestore: () -> Unit,
        ) {
            val index = messages.indexOfFirst { it.id == userMessageId }
            val user = messages.getOrNull(index) as? ChatMessage.UserMessage ?: return
            messages[index] = user.copy(excludeFromHistory = true)
            if (needsDenseHistoryRestore()) onMarkPendingRestore()
        }

        internal data class FollowUpFinalization(
            val status: String?,
            val excludeUserFromHistory: Boolean,
        )

        /**
         * Resolves the final bubble status and history-exclusion flag after an
         * agent-tool follow-up loop completes or fails. Any follow-up error
         * status takes precedence over earlier truncation notices so a failed
         * follow-up round never leaves an empty assistant bubble with `status = null`.
         */
        internal fun resolveFollowUpFinalization(
            existingStatus: String?,
            finalTruncationStatus: String?,
            followUpErrorStatus: String?,
            followUpError: Throwable?,
            finalVisibleText: String,
        ): FollowUpFinalization {
            val effectiveStatus = followUpErrorStatus?.takeIf { it.isNotBlank() }
                ?: finalTruncationStatus?.takeIf { it.isNotBlank() }
                ?: existingStatus
            val excludeUser = if (followUpError != null) {
                shouldExcludeUserOnError(
                    responseEmpty = AssistantReply.parse(finalVisibleText).answer.isBlank(),
                    error = followUpError,
                )
            } else {
                false
            }
            return FollowUpFinalization(
                status = effectiveStatus,
                excludeUserFromHistory = excludeUser,
            )
        }

        /**
         * Determines whether the engine must restore prior conversation history,
         * reset an empty/fresh chat context, or refresh a stale system prompt
         * before sending the current turn (text or media prefill).
         *
         * When [pendingRestore] is `true`, non-empty [priorTurns] ALWAYS trigger
         * a fail-closed [PreTurnContextSyncAction.RESTORE_HISTORY] even when
         * [isFirstUserTurn] is `false` (for example, switching from an Omni
         * voice/duplex turn back to text chat while the LLM remains resident).
         */
        internal fun planPreTurnContextSync(
            pendingRestore: Boolean,
            priorTurns: List<ChatHistoryTurn>,
            isFirstUserTurn: Boolean,
            resetStatsForTextOnlyTurn: Boolean,
            appliedSystemPrompt: String?,
            expectedSystemPrompt: String,
            hasCommittedTurns: Boolean,
        ): PreTurnContextSyncPlan {
            if (pendingRestore) {
                return if (priorTurns.isNotEmpty()) {
                    PreTurnContextSyncPlan(
                        action = PreTurnContextSyncAction.RESTORE_HISTORY,
                        turnsToRestore = priorTurns,
                        failClosedOnError = true,
                    )
                } else {
                    PreTurnContextSyncPlan(
                        action = PreTurnContextSyncAction.RESET_EMPTY_CONTEXT,
                        failClosedOnError = true,
                    )
                }
            }
            if (shouldResetContextBeforeFirstTurn(
                    isFirstUserTurn = isFirstUserTurn,
                    resetStatsForTextOnlyTurn = resetStatsForTextOnlyTurn,
                    appliedSystemPrompt = appliedSystemPrompt,
                    expectedSystemPrompt = expectedSystemPrompt,
                    hasCommittedTurns = hasCommittedTurns,
                    pendingRestore = false,
                )
            ) {
                return PreTurnContextSyncPlan(
                    action = if (hasCommittedTurns) {
                        PreTurnContextSyncAction.RESET_EMPTY_CONTEXT
                    } else {
                        PreTurnContextSyncAction.REFRESH_SYSTEM_PROMPT
                    },
                    failClosedOnError = hasCommittedTurns,
                )
            }
            return PreTurnContextSyncPlan(action = PreTurnContextSyncAction.NONE)
        }

        /**
         * Executes a [PreTurnContextSyncPlan] with fail-closed semantics for
         * history restores and isolation resets: [onSuccess] is invoked strictly
         * after the native/bridge context sync succeeds, so any error preserves
         * `pendingRestore` and prevents the caller from sending an amnesic turn.
         */
        internal suspend fun executePreTurnContextSync(
            plan: PreTurnContextSyncPlan,
            resetAndRestore: suspend (List<ChatHistoryTurn>) -> Unit,
            resetEmptyContext: suspend () -> Unit,
            onSuccess: suspend (List<ChatHistoryTurn>) -> Unit,
            onSoftPromptRefreshFailure: (Exception) -> Unit = {},
        ) {
            when (plan.action) {
                PreTurnContextSyncAction.NONE -> return
                PreTurnContextSyncAction.RESTORE_HISTORY -> {
                    resetAndRestore(plan.turnsToRestore)
                    onSuccess(plan.turnsToRestore)
                }
                PreTurnContextSyncAction.RESET_EMPTY_CONTEXT,
                PreTurnContextSyncAction.REFRESH_SYSTEM_PROMPT -> {
                    try {
                        resetEmptyContext()
                        onSuccess(emptyList())
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Exception) {
                        if (plan.failClosedOnError) {
                            throw e
                        }
                        onSoftPromptRefreshFailure(e)
                    }
                }
            }
        }

        /**
         * Determines whether the engine must perform a full conversation reset before
         * sending the first turn of a new chat. Covers both stale system prompts and
         * any deferred/skipped previous-conversation reset (`hasCommittedTurns` or
         * `pendingRestore`) so prior conversation turns can never bleed into a fresh chat.
         */
        internal fun shouldResetContextBeforeFirstTurn(
            isFirstUserTurn: Boolean,
            resetStatsForTextOnlyTurn: Boolean,
            appliedSystemPrompt: String?,
            expectedSystemPrompt: String,
            hasCommittedTurns: Boolean,
            pendingRestore: Boolean,
        ): Boolean {
            if (!isFirstUserTurn) return false
            if (hasCommittedTurns || pendingRestore) return true
            return resetStatsForTextOnlyTurn && appliedSystemPrompt != expectedSystemPrompt
        }
    }

    fun submitMessages(scrollToEnd: Boolean) {
        chatAdapter.submitList(messages.toList()) {
            if (scrollToEnd) scrollAnchorController.followStreamingIfAtBottom()
        }
    }

    fun setAiText(id: Long, text: String, isGenerating: Boolean = true, replyComplete: Boolean = false) {
        val index = messages.indexOfFirst { it.id == id }
        val current = messages.getOrNull(index) as? ChatMessage.AiMessage ?: return
        messages[index] = current.copy(text = text, isGenerating = isGenerating, replyComplete = replyComplete)
        chatAdapter.updateStreamingText(id, text)
        if (isGenerating) {
            scrollAnchorController.followStreamingIfAtBottom()
        } else {
            chatAdapter.clearActiveAiMessage()
            scrollAnchorController.submitCompletedStreamList(messages.toList())
        }
    }

    fun finishActiveReply(
        id: Long,
        text: String,
        status: String?,
        metrics: InferenceMetrics? = null,
        diagnostics: MessageDiagnosticsSnapshot? = null,
        excludeUserFromHistory: Boolean = false,
        submit: Boolean = true,
        replyComplete: Boolean = false,
    ) {
        if (activeReplyMessageId != id) return
        if (excludeUserFromHistory) {
            excludeReplyUserFromHistory(
                messages = messages,
                userMessageId = activeReplyUserMessageId,
                needsDenseHistoryRestore = { isEngineInitialized() && engineProvider().needsDenseHistoryRestore },
                onMarkPendingRestore = onMarkPendingRestore,
            )
        }
        activeReplyMessageId = null
        activeReplyUserMessageId = null
        chatAdapter.clearActiveAiMessage()
        val index = messages.indexOfFirst { it.id == id }
        val current = messages.getOrNull(index) as? ChatMessage.AiMessage ?: return
        messages[index] = current.copy(
            text = text,
            isGenerating = false,
            metrics = metrics,
            status = status,
            diagnostics = diagnostics,
            replyComplete = replyComplete,
        )
        if (submit && !activity.isDestroyed && !activity.isFinishing) {
            scrollAnchorController.submitCompletedStreamList(messages.toList())
        }
    }

    fun appendAiText(id: Long, extra: String, isGenerating: Boolean = false) {
        val index = messages.indexOfFirst { it.id == id }
        if (index < 0) return
        val current = messages[index] as? ChatMessage.AiMessage ?: return
        val text = mergeAppendedAiText(current.text, extra)
        messages[index] = current.copy(text = text, isGenerating = isGenerating, replyComplete = false)
        chatAdapter.updateStreamingText(id, text)
        if (!isGenerating) {
            chatAdapter.clearActiveAiMessage()
            scrollAnchorController.submitCompletedStreamList(messages.toList())
        }
    }

    fun updateAiStatus(id: Long, status: String?) {
        val index = messages.indexOfFirst { it.id == id }
        if (index < 0) return
        val current = messages[index] as? ChatMessage.AiMessage ?: return
        if (current.status == status) return
        messages[index] = current.copy(status = status)
        chatAdapter.submitList(messages.toList()) {
            if (status != null) scrollAnchorController.followStreamingIfAtBottom()
        }
    }

    fun updateAiToolActivity(id: Long, summary: String?, details: String?) {
        val index = messages.indexOfFirst { it.id == id }
        if (index < 0) return
        val current = messages[index] as? ChatMessage.AiMessage ?: return
        if (current.toolSummary == summary && current.toolDetails == details) return
        messages[index] = current.copy(toolSummary = summary, toolDetails = details)
        chatAdapter.submitList(messages.toList()) {
            if (summary != null) scrollAnchorController.followStreamingIfAtBottom()
        }
    }

    fun removeMessage(id: Long) {
        val index = messages.indexOfFirst { it.id == id }
        if (index >= 0) {
            messages.removeAt(index)
            chatAdapter.submitList(messages.toList())
        }
    }

    fun refreshWelcomeCard(isTextOnly: Boolean) {
        val welcomeIndex = messages.indexOfFirst { it is ChatMessage.WelcomeCard }
        if (welcomeIndex >= 0) {
            messages[welcomeIndex] = ChatMessage.WelcomeCard(
                isTextOnly = isTextOnly,
                isImageMode = isImageMode(),
                isH3Video = isH3VideoMode(),
                isOmniDuplex = isOmniDuplexMode(),
            )
            chatAdapter.submitList(messages.toList())
        }
    }

    fun requestGenerationStop(job: Job? = generationJob) {
        if (job == null) return
        if (job.isActive && isEngineInitialized()) {
            engineProvider().cancelGeneration()
        }
        job.cancel()
    }

    /** Finalizes the last displayed text before detaching from this conversation. */
    fun cancelActiveGeneration() {
        val job = generationJob
        generationJob = null
        requestGenerationStop(job)
        val id = activeReplyMessageId ?: return
        val reply = messages.firstOrNull { it.id == id } as? ChatMessage.AiMessage
        val text = reply?.text.orEmpty()
        finishActiveReply(
            id = id,
            text = text,
            status = activity.getString(R.string.reply_stopped),
            excludeUserFromHistory = shouldExcludeUserOnCancel(text),
            submit = false,
        )
    }

    fun sendPrompt(
        userMsg: String,
        userMessageAlreadyAdded: Boolean = false,
        attachedDoc: DocumentTextExtractor.ExtractedDocument? = null,
        promptOverride: String? = null,
    ) {
        scrollAnchorController.resetForNewOutgoingTurn()
        etInput.clearFocus()
        (activity.getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager)
            .hideSoftInputFromWindow(etInput.windowToken, 0)

        etInput.text = null
        onEnableInput(false)
        onCollapseAppBar()

        val userMsgId: Long? = if (!userMessageAlreadyAdded) {
            val msgId = nextMessageId()
            val userMessage = ChatMessage.UserMessage(
                id = msgId,
                text = userMsg,
                imageBitmap = null,
                imageInfo = null,
                documentName = attachedDoc?.fileName,
                documentMeta = attachedDoc?.let { documentAttachmentCoordinator.formatDocumentMeta(it) },
                promptText = promptOverride,
                excludeFromHistory = true,
            )
            messages.add(userMessage)
            chatAdapter.submitList(messages.toList()) {
                scrollAnchorController.scrollToBottom()
            }
            msgId
        } else {
            (messages.lastOrNull { it is ChatMessage.UserMessage } as? ChatMessage.UserMessage)?.id
        }
        onPersistConversation()

        val mediaCoordinator = chatMediaCoordinatorIfReady()
        val wasImagePrefilled = mediaCoordinator != null && mediaCoordinator.isImagePrefilled
        val imageProcessingMs = if (wasImagePrefilled) mediaCoordinator?.pendingImageProcessingMs else null
        val resetStatsForTextOnlyTurn = !wasImagePrefilled
        mediaCoordinator?.clearPrefillState()

        val aiMsgId = nextMessageId()
        messages.add(ChatMessage.AiMessage(id = aiMsgId, text = "", isGenerating = true))
        activeReplyMessageId = aiMsgId
        activeReplyUserMessageId = userMsgId
        chatAdapter.setActiveAiMessage(aiMsgId)
        chatAdapter.submitList(messages.toList()) { scrollAnchorController.scrollToBottom() }
        conversationDrawerController.resetStreamingPersistThrottle()

        val pendingRefresh = contextRefreshJobProvider()
        val appCtx = activity.applicationContext
        val job = activity.lifecycleScope.launch(start = CoroutineStart.LAZY) {
            val selfJob = coroutineContext[Job]
            val engine = engineProvider()
            val response = StringBuilder()
            var metrics: InferenceMetrics? = null
            var diagnostics: MessageDiagnosticsSnapshot? = null
            var status: String? = null
            var excludeUserFromHistory = false
            var imageCall: ImageTool.Call? = null
            var replyComplete = false
            try {
                pendingRefresh?.join()
                if (engine.isReady) {
                    val replay = conversationDrawerController.historyReplay
                    val (pendingRestoreBeforeTurn, capturedRestoreGen) = capturePendingRestore()
                    check(!wasImagePrefilled || !pendingRestoreBeforeTurn) {
                        "Conversation context changed after media prefill. Attach the media again."
                    }
                    val replayTarget = replay.capture()
                    val excludeIds = buildSet {
                        userMsgId?.let(::add)
                        add(aiMsgId)
                    }
                    val priorTurns = if (pendingRestoreBeforeTurn) {
                        replay.snapshotHistoryTurns(excludeIds)
                    } else {
                        emptyList()
                    }
                    val syncPlan = planPreTurnContextSync(
                        pendingRestore = pendingRestoreBeforeTurn,
                        priorTurns = priorTurns,
                        isFirstUserTurn = replay.isFirstUserTurn(pendingRestoreBeforeTurn),
                        resetStatsForTextOnlyTurn = resetStatsForTextOnlyTurn,
                        appliedSystemPrompt = engine.appliedSystemPrompt,
                        expectedSystemPrompt = expectedChatSystemPrompt(),
                        hasCommittedTurns = engine.hasCommittedConversationTurns,
                    )
                    executePreTurnContextSync(
                        plan = syncPlan,
                        resetAndRestore = { turns ->
                            val toolEnabled = LlamaEngine.isImageToolEnabled(appCtx)
                            if (agentToolsCoordinator.isAnyToolEnabled()) {
                                agentToolsCoordinator.syncAndDiscoverEnabledMcpServers()
                            }
                            val toolSchemas = agentToolsCoordinator.composeToolSchemasJson(toolEnabled)
                            engine.resetAndRestoreConversation(
                                turns = turns,
                                systemPrompt = chatSystemPrompt(),
                                toolEnabled = toolEnabled,
                                toolSchemasOverride = toolSchemas,
                            )
                        },
                        resetEmptyContext = {
                            val toolEnabled = LlamaEngine.isImageToolEnabled(appCtx)
                            if (agentToolsCoordinator.isAnyToolEnabled()) {
                                agentToolsCoordinator.syncAndDiscoverEnabledMcpServers()
                            }
                            val toolSchemas = agentToolsCoordinator.composeToolSchemasJson(toolEnabled)
                            engine.resetContextWithSystemPrompt(chatSystemPrompt(), toolEnabled, toolSchemas)
                        },
                        onSuccess = { restoredTurns ->
                            withContext(Dispatchers.Main) {
                                coroutineContext.ensureActive()
                                if (replayTarget != null && !replay.isCurrent(replayTarget)) {
                                    throw CancellationException("Conversation changed")
                                }
                                check(onClearPendingRestoreIfGenerationMatches(capturedRestoreGen)) {
                                    "Conversation history changed during text context sync"
                                }
                                replay.markRestored(replayTarget, restoredTurns)
                            }
                        },
                        onSoftPromptRefreshFailure = { e ->
                            Log.w(TAG, "Failed to refresh system prompt before first turn", e)
                        },
                    )
                }
                if (!engine.isReady) {
                    Log.w(TAG, "Aborting sendPrompt: engine is no longer ready (${engine.state.value})")
                    removeMessage(aiMsgId)
                    onEnsureLiveEngineInstance()
                    onModelNotReadyReset()
                    return@launch
                }

                if (!userMessageAlreadyAdded) {
                    val index = messages.indexOfFirst { it.id == userMsgId }
                    val user = messages.getOrNull(index) as? ChatMessage.UserMessage
                    if (user != null) messages[index] = user.copy(excludeFromHistory = false)
                }
                val inferenceStartNs = System.nanoTime()
                if (resetStatsForTextOnlyTurn) engine.resetPerformanceStats()
                engine.clearContextFoldStats()
                val completion = ReplyCompletion()
                val turnObserver = startTurnFoldAndPrefillObserver(this, engine, aiMsgId)
                val appliedFoldStats: ContextFolder.FoldStats?
                try {
                    engine.streamChatPrompt(promptOverride ?: userMsg, completion = completion).collect { token ->
                        turnObserver.onFirstToken()
                        response.append(token)
                        val visible = AgentToolsProtocol.stripToolCalls(response.toString())
                        setAiText(aiMsgId, visible)
                        onPersistDuringStreaming()
                    }
                } finally {
                    appliedFoldStats = turnObserver.finishAndCaptureFoldStats()
                }

                val (prefillRate, decodeRate) = engine.readPerformanceRates()
                val statsSnapshot = engine.readPerformanceStatsSnapshot()
                val visionEncodingMs = if (imageProcessingMs != null) engine.readVisionEncodingMs() else null
                val inferenceMs = (System.nanoTime() - inferenceStartNs) / 1_000_000
                val savedFoldTokens = appliedFoldStats?.takeIf { it.didFold }?.savedEstTokens?.takeIf { it > 0 }
                metrics = InferenceMetrics(
                    imageProcessingMs = visionEncodingMs ?: imageProcessingMs,
                    prefillTokensPerSecond = prefillRate,
                    decodeTokensPerSecond = decodeRate,
                    totalMs = inferenceMs + (imageProcessingMs ?: 0),
                    prefillTokens = statsSnapshot.prefillTokens.takeIf { it > 0 },
                    decodeTokens = statsSnapshot.decodeTokens.takeIf { it > 0 },
                    contextUsedTokens = statsSnapshot.contextUsedTokens.takeIf { it > 0 },
                    contextLimitTokens = statsSnapshot.contextLimitTokens.takeIf { it > 0 },
                    contextFoldSavedTokens = savedFoldTokens,
                )
                val truncation = engine.lastGenerationTruncationInfo()
                diagnostics = captureMessageDiagnostics(engine, metrics, truncation)
                val (truncationStatus, truncationNotice) =
                    ChatStreamErrorFormatter.formatTruncationNotices(activity, truncation)
                status = truncationStatus
                truncationNotice?.let { Toast.makeText(activity, it, Toast.LENGTH_LONG).show() }

                if (LlamaEngine.isImageToolEnabled(appCtx)) {
                    imageCall = ImageTool.parse(response.toString())
                }
                DebugLogBridge.dump(
                    "image-tool",
                    "call=${imageCall?.prompt ?: "none"}\n--- model output ---\n$response",
                )
                var finalAnswerComplete = completion.confirmed
                if (imageCall == null && agentToolsCoordinator.isAnyToolEnabled() &&
                    AgentToolsProtocol.parseAgentToolCalls(response.toString()).isNotEmpty()
                ) {
                    val followUpResult = runAgentToolsFollowUpLoop(aiMsgId, userMsg, response.toString())
                    val (finalPrefillRate, finalDecodeRate) = engine.readPerformanceRates()
                    val finalStats = engine.readPerformanceStatsSnapshot()
                    val combinedFoldSaved = (savedFoldTokens ?: 0) + followUpResult.foldSavedTokens
                    val finalFoldSaved = combinedFoldSaved.takeIf { it > 0 }
                    val finalInferenceMs = (System.nanoTime() - inferenceStartNs) / 1_000_000
                    metrics = InferenceMetrics(
                        imageProcessingMs = visionEncodingMs ?: imageProcessingMs,
                        prefillTokensPerSecond = finalPrefillRate ?: prefillRate,
                        decodeTokensPerSecond = finalDecodeRate ?: decodeRate,
                        totalMs = finalInferenceMs + (imageProcessingMs ?: 0),
                        prefillTokens = finalStats.prefillTokens.takeIf { it > 0 } ?: statsSnapshot.prefillTokens.takeIf { it > 0 },
                        decodeTokens = finalStats.decodeTokens.takeIf { it > 0 } ?: statsSnapshot.decodeTokens.takeIf { it > 0 },
                        contextUsedTokens = finalStats.contextUsedTokens.takeIf { it > 0 } ?: statsSnapshot.contextUsedTokens.takeIf { it > 0 },
                        contextLimitTokens = finalStats.contextLimitTokens.takeIf { it > 0 } ?: statsSnapshot.contextLimitTokens.takeIf { it > 0 },
                        contextFoldSavedTokens = finalFoldSaved,
                    )
                    val finalTruncation = engine.lastGenerationTruncationInfo()
                    diagnostics = captureMessageDiagnostics(engine, metrics, finalTruncation)
                    val (finalTruncationStatus, finalTruncationNotice) =
                        ChatStreamErrorFormatter.formatTruncationNotices(activity, finalTruncation)
                    if (followUpResult.error == null &&
                        finalTruncationNotice != null &&
                        finalTruncationNotice != truncationNotice
                    ) {
                        Toast.makeText(activity, finalTruncationNotice, Toast.LENGTH_LONG).show()
                    }
                    val finalization = resolveFollowUpFinalization(
                        existingStatus = status,
                        finalTruncationStatus = finalTruncationStatus,
                        followUpErrorStatus = followUpResult.errorStatus,
                        followUpError = followUpResult.error,
                        finalVisibleText = followUpResult.finalVisibleText,
                    )
                    status = finalization.status
                    excludeUserFromHistory = finalization.excludeUserFromHistory
                    finalAnswerComplete = followUpResult.completed && finalTruncation.reason == TruncationReason.NONE
                }
                replyComplete = imageCall == null && finalAnswerComplete && status == null &&
                    truncation.reason == TruncationReason.NONE && selfJob?.isActive == true
            } catch (e: CancellationException) {
                status = activity.getString(R.string.reply_stopped)
                val visible = (messages.firstOrNull { it.id == aiMsgId } as? ChatMessage.AiMessage)?.text.orEmpty()
                excludeUserFromHistory = shouldExcludeUserOnCancel(visible)
                throw e
            } catch (e: Exception) {
                status = onFormatStreamError(e)
                excludeUserFromHistory = shouldExcludeUserOnError(response.isEmpty(), e)
                if (generationJob === selfJob) {
                    Toast.makeText(activity, status, Toast.LENGTH_LONG).show()
                }
            } finally {
                engine.clearContextFoldStats()
                if (generationJob === selfJob && imageCall == null) {
                    generationJob = null
                    val visible = (messages.firstOrNull { it.id == aiMsgId } as? ChatMessage.AiMessage)?.text.orEmpty()
                    finishActiveReply(
                        id = aiMsgId,
                        text = visible,
                        status = status,
                        metrics = metrics,
                        diagnostics = diagnostics,
                        excludeUserFromHistory = excludeUserFromHistory,
                        replyComplete = replyComplete,
                    )
                    onPersistConversation()
                    if (!activity.isDestroyed && !activity.isFinishing) {
                        onRefreshConversationList()
                        if (!isBusy()) onEnableInput(true) else onRefreshSendButtonState()
                    }
                }
            }

            imageCall?.let { call ->
                if (generationJob !== selfJob) return@launch
                activeReplyMessageId = null
                activeReplyUserMessageId = null
                generationJob = null
                imageToolCoordinatorProvider().launchToolFlow(aiMsgId, call)
            }
        }
        generationJob = job
        job.start()
    }

    private data class FollowUpLoopResult(
        val errorStatus: String? = null,
        val error: Throwable? = null,
        val foldSavedTokens: Int = 0,
        val finalVisibleText: String = "",
        val completed: Boolean = false,
    )

    private class TurnFoldAndPrefillObserver(
        private val engine: LlamaEngine,
        private val foldStatusJob: Job,
        private val prefillStatusJob: Job,
        private val readAppliedFoldStats: () -> ContextFolder.FoldStats?,
    ) {
        fun onFirstToken() {
            prefillStatusJob.cancel()
            foldStatusJob.cancel()
        }

        fun finishAndCaptureFoldStats(): ContextFolder.FoldStats? {
            prefillStatusJob.cancel()
            foldStatusJob.cancel()
            val latest = engine.contextFoldStats.value?.takeIf { !it.inProgress && it.didFold }
            val captured = latest ?: readAppliedFoldStats()
            engine.clearContextFoldStats()
            return captured
        }
    }

    private fun formatPrefillProgressLabel(progress: PrefillProgress?): String? =
        progress?.formatLabel(
            formatWithRate = { evaluated, total, rate ->
                activity.getString(R.string.prefill_progress_with_rate, evaluated, total, rate)
            },
            formatWithoutRate = { evaluated, total ->
                activity.getString(R.string.prefill_progress_no_rate, evaluated, total)
            },
        )

    private fun startTurnFoldAndPrefillObserver(
        scope: CoroutineScope,
        engine: LlamaEngine,
        aiMsgId: Long,
    ): TurnFoldAndPrefillObserver {
        val appliedFoldStats = AtomicReference<ContextFolder.FoldStats?>(null)
        var compactBannerHoldUntilNs = 0L
        var sawInProgressCompaction = false
        val foldStatusJob = scope.launch(Dispatchers.Main) {
            engine.contextFoldStats.collect { fold ->
                if (fold == null) {
                    appliedFoldStats.set(null)
                    val wasInProgress = sawInProgressCompaction
                    sawInProgressCompaction = false
                    compactBannerHoldUntilNs = 0L
                    if (wasInProgress) {
                        chatAdapter.updatePrefillStatus(
                            aiMsgId,
                            formatPrefillProgressLabel(engine.prefillProgress.value),
                        )
                    }
                } else if (fold.inProgress) {
                    sawInProgressCompaction = true
                    compactBannerHoldUntilNs = Long.MAX_VALUE
                    chatAdapter.updatePrefillStatus(
                        aiMsgId,
                        activity.getString(R.string.context_folding_in_progress),
                    )
                } else if (fold.didFold) {
                    appliedFoldStats.set(fold)
                    compactBannerHoldUntilNs = System.nanoTime() + 700_000_000L
                    if (sawInProgressCompaction) {
                        chatAdapter.updatePrefillStatus(
                            aiMsgId,
                            activity.getString(
                                R.string.context_folding_done_prefilling,
                                fold.savedEstTokens.coerceAtLeast(1),
                            ),
                        )
                    } else {
                        chatAdapter.updatePrefillStatus(
                            aiMsgId,
                            activity.getString(R.string.context_folding_in_progress),
                        )
                    }
                    kotlinx.coroutines.delay(700L)
                    val currentProgress = engine.prefillProgress.value
                    if (currentProgress != null) {
                        chatAdapter.updatePrefillStatus(
                            aiMsgId,
                            formatPrefillProgressLabel(currentProgress),
                        )
                    } else if (!sawInProgressCompaction) {
                        chatAdapter.updatePrefillStatus(
                            aiMsgId,
                            activity.getString(
                                R.string.context_folding_done_prefilling,
                                fold.savedEstTokens.coerceAtLeast(1),
                            ),
                        )
                    }
                }
            }
        }
        val prefillStatusJob = scope.launch(Dispatchers.Main) {
            engine.prefillProgress.collect { progress ->
                if (System.nanoTime() < compactBannerHoldUntilNs) {
                    return@collect
                }
                chatAdapter.updatePrefillStatus(aiMsgId, formatPrefillProgressLabel(progress))
            }
        }
        return TurnFoldAndPrefillObserver(
            engine = engine,
            foldStatusJob = foldStatusJob,
            prefillStatusJob = prefillStatusJob,
            readAppliedFoldStats = { appliedFoldStats.get() },
        )
    }

    private suspend fun runAgentToolsFollowUpLoop(
        aiMsgId: Long,
        rawUserMessage: String,
        initialModelOutput: String,
    ): FollowUpLoopResult {
        val engine = engineProvider()
        var followUpError: Throwable? = null
        var followUpErrorStatus: String? = null
        var followUpFoldSavedTokens = 0
        var finalRoundComplete = false
        var lastRoundVisibleText = AgentToolsProtocol.stripToolCalls(initialModelOutput)

        withContext(Dispatchers.Main) {
            onEnableInput(false)
            if (lastRoundVisibleText.isEmpty()) {
                chatAdapter.clearActiveAiMessage()
            }
            chatAdapter.setActiveAiMessage(aiMsgId)
            val idx = messages.indexOfFirst { it.id == aiMsgId }
            if (idx >= 0) {
                val cur = messages[idx] as? ChatMessage.AiMessage
                if (cur != null) {
                    messages[idx] = cur.copy(
                        text = lastRoundVisibleText,
                        isGenerating = true,
                    )
                    chatAdapter.submitList(messages.toList()) { scrollAnchorController.followStreamingIfAtBottom() }
                }
            }
        }

        val outcome = agentToolsCoordinator.runStructuredToolLoop(
            rawUserMessage = rawUserMessage,
            initialModelOutput = initialModelOutput,
            onStatusUpdate = { statusLabel ->
                withContext(Dispatchers.Main) {
                    updateAiStatus(aiMsgId, statusLabel)
                }
            },
            onTraceUpdated = { summary, details ->
                withContext(Dispatchers.Main) {
                    updateAiToolActivity(aiMsgId, summary, details)
                }
            },
            runFollowUpModelTurn = { followUpRequest ->
                withContext(Dispatchers.Main) {
                    updateAiStatus(aiMsgId, null)
                    chatAdapter.updatePrefillStatus(aiMsgId, null)
                }
                if (!engine.isReady) {
                    val notReadyErr = IllegalStateException("Model engine is not ready")
                    followUpError = notReadyErr
                    followUpErrorStatus = onFormatStreamError(notReadyErr)
                    null
                } else {
                    val roundRaw = StringBuilder()
                    val completion = ReplyCompletion()
                    var roundError: Throwable? = null
                    engine.clearContextFoldStats()
                    coroutineScope {
                        val roundObserver = startTurnFoldAndPrefillObserver(this, engine, aiMsgId)
                        try {
                            val roundFlow = if (engine.isServerFirstActive()) {
                                engine.streamToolFollowUp(
                                    results = followUpRequest.results,
                                    forceFinalSynthesis = followUpRequest.forceFinalSynthesis,
                                    legacyFallbackPrompt = followUpRequest.legacyFollowUpPrompt,
                                    completion = completion,
                                )
                            } else {
                                engine.streamChatPrompt(
                                    followUpRequest.legacyFollowUpPrompt,
                                    completion = completion,
                                )
                            }
                            roundFlow
                                .catch { err ->
                                    if (err is CancellationException) throw err
                                    roundError = err
                                    followUpError = err
                                    val formatted = onFormatStreamError(err)
                                    followUpErrorStatus = formatted
                                    withContext(Dispatchers.Main) {
                                        Toast.makeText(
                                            activity,
                                            formatted,
                                            Toast.LENGTH_LONG,
                                        ).show()
                                    }
                                }
                                .collect { token ->
                                    roundObserver.onFirstToken()
                                    roundRaw.append(token)
                                    val visible = AgentToolsProtocol.stripToolCalls(roundRaw.toString())
                                    lastRoundVisibleText = visible
                                    withContext(Dispatchers.Main) {
                                        val idx = messages.indexOfFirst { it.id == aiMsgId }
                                        if (idx >= 0) {
                                            val cur = messages[idx] as? ChatMessage.AiMessage
                                            if (cur != null) {
                                                messages[idx] = cur.copy(text = visible, isGenerating = true)
                                            }
                                        }
                                        chatAdapter.updateStreamingText(aiMsgId, visible)
                                        scrollAnchorController.followStreamingIfAtBottom()
                                    }
                                    onPersistDuringStreaming()
                                }
                        } finally {
                            val roundFold = roundObserver.finishAndCaptureFoldStats()
                            val saved = roundFold?.takeIf { it.didFold }?.savedEstTokens ?: 0
                            if (saved > 0) {
                                followUpFoldSavedTokens += saved
                            }
                        }
                    }
                    finalRoundComplete = roundError == null && completion.confirmed
                    if (roundError != null) null else roundRaw.toString()
                }
            },
        )
        val finalVisible = if (followUpError == null && outcome is AgentToolsEngine.LoopOutcome.Completed) {
            AgentToolsProtocol.stripToolCalls(outcome.finalRawOutput).also { visible ->
                setAiText(aiMsgId, visible)
            }
        } else {
            lastRoundVisibleText
        }
        return FollowUpLoopResult(
            errorStatus = followUpErrorStatus,
            error = followUpError,
            foldSavedTokens = followUpFoldSavedTokens,
            finalVisibleText = finalVisible,
            completed = finalRoundComplete && followUpError == null && outcome is AgentToolsEngine.LoopOutcome.Completed &&
                !outcome.stoppedByCap && outcome.roundsExecuted > 0,
        )
    }

    private suspend fun captureMessageDiagnostics(
        engine: LlamaEngine,
        metrics: InferenceMetrics?,
        truncation: ContextTruncationInfo?,
    ): MessageDiagnosticsSnapshot = withContext(Dispatchers.IO) {
        val postMemAvailMb = MessageDiagnosticsSnapshot.readProcMemAvailableMb()
        val peakVmHwmMb = BenchmarkReport.readPeakRamMb()
        MessageDiagnosticsSnapshot.fromTurn(
            requestDiag = engine.lastRequestDiagnostics(),
            metrics = metrics,
            truncation = truncation,
            preLoadMemAvailableMb = engine.getPreLoadMemAvailableMb(),
            postTurnMemAvailableMb = postMemAvailMb,
            peakVmHwmMb = peakVmHwmMb,
            requestedContextSize = engine.getLoadedRequestedContextSize() ?: 0,
            effectiveContextSize = engine.currentLoadedContextSize,
            kvPagedActive = engine.isLoadedKvPaged(),
            pressureTierFallback = engine.getLastPressureTier(),
            modelIdFallback = engine.getLoadedModelId()
                ?: LlamaEngine.getSelectedModel(activity.applicationContext).id,
            backendFallback = engine.getLoadedBackendLabel(),
        )
    }
}
