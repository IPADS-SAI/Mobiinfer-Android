package com.mobiinfer.demo

import android.content.Context.INPUT_METHOD_SERVICE
import android.util.Log
import android.view.inputmethod.InputMethodManager
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.google.android.material.textfield.TextInputEditText
import com.mobiinfer.demo.imagegen.ImageTool
import com.mobiinfer.demo.tools.AgentToolsCoordinator
import com.mobiinfer.demo.tools.AgentToolsEngine
import com.mobiinfer.demo.tools.AgentToolsProtocol
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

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
    private val isImageMode: () -> Boolean,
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

    companion object {
        private const val TAG = "MainActivity"

        internal fun mergeAppendedAiText(currentText: String, extra: String): String =
            if (currentText.isBlank()) extra else currentText.trimEnd() + "\n\n" + extra

        internal fun shouldExcludeUserOnCancel(visibleReplyText: String): Boolean =
            AssistantReply.parse(visibleReplyText).answer.isBlank()

        internal fun shouldExcludeUserOnError(visibleReplyText: String, error: Throwable): Boolean =
            ServerFirstChatBridge.shouldExcludeUserFromFailedTurn(visibleReplyText, error)

        internal fun shouldExcludeUserOnError(responseEmpty: Boolean, error: Throwable): Boolean =
            responseEmpty || ServerFirstChatBridge.isContextOverflowError(error)
    }

    fun submitMessages(scrollToEnd: Boolean) {
        chatAdapter.submitList(messages.toList()) {
            if (scrollToEnd) scrollAnchorController.followStreamingIfAtBottom()
        }
    }

    fun setAiText(id: Long, text: String, isGenerating: Boolean = true) {
        val index = messages.indexOfFirst { it.id == id }
        val current = messages.getOrNull(index) as? ChatMessage.AiMessage ?: return
        messages[index] = current.copy(text = text, isGenerating = isGenerating)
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
        excludeUserFromHistory: Boolean = false,
        submit: Boolean = true,
    ) {
        if (activeReplyMessageId != id) return
        if (excludeUserFromHistory) {
            val index = messages.indexOfFirst { it.id == activeReplyUserMessageId }
            val user = messages.getOrNull(index) as? ChatMessage.UserMessage
            if (user != null) messages[index] = user.copy(excludeFromHistory = true)
        }
        activeReplyMessageId = null
        activeReplyUserMessageId = null
        chatAdapter.clearActiveAiMessage()
        val index = messages.indexOfFirst { it.id == id }
        val current = messages.getOrNull(index) as? ChatMessage.AiMessage ?: return
        messages[index] = current.copy(text = text, isGenerating = false, metrics = metrics, status = status)
        if (submit && !activity.isDestroyed && !activity.isFinishing) {
            scrollAnchorController.submitCompletedStreamList(messages.toList())
        }
    }

    fun appendAiText(id: Long, extra: String, isGenerating: Boolean = false) {
        val index = messages.indexOfFirst { it.id == id }
        if (index < 0) return
        val current = messages[index] as? ChatMessage.AiMessage ?: return
        val text = mergeAppendedAiText(current.text, extra)
        messages[index] = current.copy(text = text, isGenerating = isGenerating)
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

        val isFirstUserTurn = messages.count { it is ChatMessage.UserMessage } <= 1
        val pendingRefresh = contextRefreshJobProvider()
        val appCtx = activity.applicationContext
        val job = activity.lifecycleScope.launch(start = CoroutineStart.LAZY) {
            val selfJob = coroutineContext[Job]
            val engine = engineProvider()
            val response = StringBuilder()
            var metrics: InferenceMetrics? = null
            var status: String? = null
            var excludeUserFromHistory = false
            var imageCall: ImageTool.Call? = null
            try {
                pendingRefresh?.join()
                if (resetStatsForTextOnlyTurn && isFirstUserTurn && engine.isReady) {
                    val expected = expectedChatSystemPrompt()
                    if (engine.appliedSystemPrompt != expected) {
                        try {
                            val toolEnabled = LlamaEngine.isImageToolEnabled(appCtx)
                            val allowExternalAgentTools = engine.supportsStructuredAgentToolFollowUp()
                            if (allowExternalAgentTools && agentToolsCoordinator.isAnyToolEnabled()) {
                                agentToolsCoordinator.syncAndDiscoverEnabledMcpServers()
                            }
                            val toolSchemas = agentToolsCoordinator.composeToolSchemasJson(
                                toolEnabled,
                                allowExternalAgentTools,
                            )
                            engine.resetContextWithSystemPrompt(chatSystemPrompt(), toolEnabled, toolSchemas)
                        } catch (e: CancellationException) {
                            throw e
                        } catch (e: Exception) {
                            Log.w(TAG, "Failed to refresh stale system prompt before send", e)
                        }
                    }
                }
                if (!engine.isReady) {
                    Log.w(TAG, "Aborting sendPrompt: engine is no longer ready (${engine.state.value})")
                    removeMessage(aiMsgId)
                    onEnsureLiveEngineInstance()
                    onModelNotReadyReset()
                    return@launch
                }

                val inferenceStartNs = System.nanoTime()
                if (resetStatsForTextOnlyTurn) engine.resetPerformanceStats()
                val prefillStatusJob = launch {
                    engine.prefillProgress.collect { progress ->
                        val label = progress?.formatLabel(
                            formatWithRate = { evaluated, total, rate ->
                                activity.getString(R.string.prefill_progress_with_rate, evaluated, total, rate)
                            },
                            formatWithoutRate = { evaluated, total ->
                                activity.getString(R.string.prefill_progress_no_rate, evaluated, total)
                            },
                        )
                        chatAdapter.updatePrefillStatus(aiMsgId, label)
                    }
                }
                try {
                    engine.sendUserPrompt(promptOverride ?: userMsg).collect { token ->
                        prefillStatusJob.cancel()
                        response.append(token)
                        val visible = AgentToolsProtocol.stripToolCalls(response.toString())
                        setAiText(aiMsgId, visible)
                        onPersistDuringStreaming()
                    }
                } finally {
                    prefillStatusJob.cancel()
                }

                val (prefillRate, decodeRate) = engine.readPerformanceRates()
                val visionEncodingMs = if (imageProcessingMs != null) engine.readVisionEncodingMs() else null
                val inferenceMs = (System.nanoTime() - inferenceStartNs) / 1_000_000
                metrics = InferenceMetrics(
                    imageProcessingMs = visionEncodingMs ?: imageProcessingMs,
                    prefillTokensPerSecond = prefillRate,
                    decodeTokensPerSecond = decodeRate,
                    totalMs = inferenceMs + (imageProcessingMs ?: 0),
                )
                val truncation = engine.lastGenerationTruncationInfo()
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
                if (imageCall == null && agentToolsCoordinator.isAnyToolEnabled() &&
                    AgentToolsProtocol.parseAgentToolCalls(response.toString()).isNotEmpty()
                ) {
                    runAgentToolsFollowUpLoop(aiMsgId, userMsg, response.toString())
                }
            } catch (e: CancellationException) {
                status = activity.getString(R.string.reply_stopped)
                val visible = (messages.firstOrNull { it.id == aiMsgId } as? ChatMessage.AiMessage)?.text.orEmpty()
                excludeUserFromHistory = shouldExcludeUserOnCancel(visible)
                throw e
            } catch (e: Exception) {
                status = onFormatStreamError(e)
                val visible = (messages.firstOrNull { it.id == aiMsgId } as? ChatMessage.AiMessage)?.text.orEmpty()
                excludeUserFromHistory = shouldExcludeUserOnError(visible, e)
                if (generationJob === selfJob) {
                    Toast.makeText(activity, status, Toast.LENGTH_LONG).show()
                }
            } finally {
                if (generationJob === selfJob && imageCall == null) {
                    generationJob = null
                    val visible = (messages.firstOrNull { it.id == aiMsgId } as? ChatMessage.AiMessage)?.text.orEmpty()
                    finishActiveReply(
                        aiMsgId,
                        visible,
                        status,
                        metrics,
                        excludeUserFromHistory,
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

    private suspend fun runAgentToolsFollowUpLoop(
        aiMsgId: Long,
        rawUserMessage: String,
        initialModelOutput: String,
    ) {
        val engine = engineProvider()
        withContext(Dispatchers.Main) {
            onEnableInput(false)
            chatAdapter.setActiveAiMessage(aiMsgId)
            val idx = messages.indexOfFirst { it.id == aiMsgId }
            if (idx >= 0) {
                val cur = messages[idx] as? ChatMessage.AiMessage
                if (cur != null) {
                    messages[idx] = cur.copy(
                        text = AgentToolsProtocol.stripToolCalls(initialModelOutput),
                        isGenerating = true,
                    )
                    chatAdapter.submitList(messages.toList()) { scrollAnchorController.followStreamingIfAtBottom() }
                }
            }
        }

        if (!engine.supportsStructuredAgentToolFollowUp()) {
            throw UnsupportedOperationException(
                "Agent tool follow-up requires Server-First. The active JNI backend cannot render role:tool or enforce tool_choice:none."
            )
        }
        val toolTurnGeneration = engine.currentHistoryGeneration()
        var finalAssistantText: String? = null
        try {
            val outcome = agentToolsCoordinator.runToolLoop(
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
                runFollowUpTurn = { followUp ->
                    withContext(Dispatchers.Main) {
                        updateAiStatus(aiMsgId, null)
                    }
                    if (!engine.isReady) {
                        null
                    } else {
                        val toolEntries = followUp.results.mapIndexed { idx, result ->
                            ServerFirstChatBridge.ToolResultEntry(
                                callId = result.callId,
                                toolName = result.toolName,
                                argumentsJson = followUp.requests.getOrNull(idx)?.argumentsJson ?: "{}",
                                content = result.content,
                                isError = result.isError,
                            )
                        }
                        val roundRaw = StringBuilder()
                        var followUpError: Throwable? = null
                        engine.sendToolResultTurn(
                            toolResults = toolEntries,
                            forceFinalSynthesis = followUp.forceFinalSynthesis,
                        )
                            .catch { err ->
                                if (err is CancellationException) throw err
                                followUpError = err
                                withContext(Dispatchers.Main) {
                                    Toast.makeText(
                                        activity,
                                        onFormatStreamError(err),
                                        Toast.LENGTH_LONG,
                                    ).show()
                                }
                            }
                            .collect { token ->
                                roundRaw.append(token)
                                val visible = AgentToolsProtocol.stripToolCalls(roundRaw.toString())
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
                        if (followUpError != null) null else roundRaw.toString()
                    }
                },
            )
            finalAssistantText = when (outcome) {
                is AgentToolsEngine.LoopOutcome.Completed ->
                    AgentToolsProtocol.stripToolCalls(outcome.finalRawOutput)
                is AgentToolsEngine.LoopOutcome.NoToolCalls ->
                    AgentToolsProtocol.stripToolCalls(outcome.finalRawOutput)
                else -> null
            }
            finalAssistantText?.let { setAiText(aiMsgId, it) }
        } finally {
            withContext(kotlinx.coroutines.NonCancellable) {
                runCatchingNonCancellation {
                    engine.finalizeToolLoopTurn(
                        finalAssistantText = finalAssistantText,
                        expectedGeneration = toolTurnGeneration,
                    )
                }.onFailure { err ->
                    Log.w(TAG, "Failed to reconcile engine history after tool loop", err)
                }
            }
        }
    }
}
