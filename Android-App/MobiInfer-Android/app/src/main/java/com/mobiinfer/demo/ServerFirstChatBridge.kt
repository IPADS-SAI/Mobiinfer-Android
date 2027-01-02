package com.mobiinfer.demo

import com.mobiinfer.demo.diagnostics.ServerRequestDiagnostics
import com.mobiinfer.demo.imagegen.ImagePromptMarker
import com.mobiinfer.demo.imagegen.ImageTool
import com.mobiinfer.demo.tools.AgentToolsProtocol
import com.mobiinfer.demo.tools.ToolExecutionResult

/**
 * Reason the last completed generation stopped before emitting an EOS token.
 */
enum class TruncationReason {
    NONE,
    CONTEXT_LIMIT,
    OUTPUT_TOKEN_LIMIT,
}

/**
 * Truncation outcome along with the active effective context window and token usage
 * when available, so the UI can surface the real active `n_ctx` in truncation toasts.
 */
data class ContextTruncationInfo(
    val reason: TruncationReason,
    val usedTokens: Int = 0,
    val contextLimit: Int = 0,
)

/**
 * Pure, JVM-testable bridge that maps MobiInfer-Android's in-app chat lifecycle
 * onto [LocalServerChatClient] (Issue #292 Phase 1b).
 *
 * Responsibilities:
 * - Maintains deterministic multi-turn `messages[]` history so `server_context`
 *   gets byte-identical prompt prefixes and full KV cache reuse across turns.
 * - Encodes single-image attachments to RFC-4648 base64 `data:image/...;base64,...`
 *   URIs without depending on API-26+ `java.util.Base64` or Android `Base64`.
 * - Maps [SamplingTemperature] live preferences (`0.0` exact greedy vs `> 0.0`
 *   NEON 248K fast interactive sampler) into [LocalServerChatClient.SamplingOptions].
 * - Formats streaming `ReasoningDelta` / `ContentDelta` / `ToolCall` events into
 *   the exact `<think>...</think>` and `<tool_call>...</tool_call>` protocol
 *   expected by `MainActivity` and [ImageTool].
 */
internal class ServerFirstChatBridge {

    private var systemPrompt: String? = null
    private var toolSchemasJson: String? = null
    private val history: MutableList<LocalServerChatClient.ChatMessage> = mutableListOf()
    @Volatile
    private var committedTurnsPresent: Boolean = false
    @Volatile
    var lastFoldStats: ContextFolder.FoldStats = ContextFolder.FoldStats.NO_OP
        private set
    private var activeCheckpoint: ContextFolder.CompactionCheckpoint? = null
    private var pendingCheckpoint: ContextFolder.CompactionCheckpoint? = null
    @Volatile
    var tokenCalibrationScale: Float = 1.0f
        private set
    private var tokenCalibrationSamples: Int = 0
    private var lastBuiltUnscaledEstTokens: Int = 0
    private val pendingImageDataUris: MutableList<String> = mutableListOf()
    private var nextToolCallSeq: Int = 1

    fun setSystemPrompt(prompt: String?) {
        systemPrompt = prompt?.takeIf { it.isNotBlank() }
    }

    fun getSystemPrompt(): String? = systemPrompt

    fun setToolSchemas(schemasJson: String?) {
        toolSchemasJson = schemasJson?.trim()?.takeIf { it.isNotEmpty() }
    }

    fun getToolSchemas(): String? = toolSchemasJson

    fun addPendingImage(bytes: ByteArray): String {
        val uri = encodeImageDataUri(bytes)
        pendingImageDataUris.add(uri)
        return uri
    }

    fun hasPendingImages(): Boolean = pendingImageDataUris.isNotEmpty()

    fun pendingImageCount(): Int = pendingImageDataUris.size

    fun clearPendingImages() {
        pendingImageDataUris.clear()
    }

    fun hasCommittedTurns(): Boolean = committedTurnsPresent

    fun hasAnyImagesInConversation(): Boolean =
        pendingImageDataUris.isNotEmpty() ||
            history.any { it is LocalServerChatClient.ChatMessage.User && it.imageDataUris.isNotEmpty() }

    fun reset(clearSystemPrompt: Boolean = true, clearToolSchemas: Boolean = false) {
        if (clearSystemPrompt) systemPrompt = null
        if (clearToolSchemas) toolSchemasJson = null
        history.clear()
        committedTurnsPresent = false
        lastFoldStats = ContextFolder.FoldStats.NO_OP
        activeCheckpoint = null
        pendingCheckpoint = null
        tokenCalibrationScale = 1.0f
        tokenCalibrationSamples = 0
        lastBuiltUnscaledEstTokens = 0
        pendingImageDataUris.clear()
    }

    /**
     * Restores a saved conversation into the bridge's deterministic message list.
     * Assistant thinking is split into content and reasoning, as in `MoeRuntime::restore()`.
     * The chat template decides how to render historical and interleaved tool-call thinking.
     */
    fun restoreTurns(turns: List<Pair<ChatHistoryTurn, List<ByteArray>>>) {
        history.clear()
        committedTurnsPresent = false
        lastFoldStats = ContextFolder.FoldStats.NO_OP
        activeCheckpoint = null
        pendingCheckpoint = null
        tokenCalibrationScale = 1.0f
        tokenCalibrationSamples = 0
        lastBuiltUnscaledEstTokens = 0
        pendingImageDataUris.clear()
        for (turn in turns) {
            if (turn.first.role == "system") {
                setSystemPrompt(turn.first.text)
            }
        }
        val restored = restoreMessagesFromTurnPairs(
            turns = turns,
            nextFallbackCallId = { "call_restored_${nextToolCallSeq++}" },
        )
        history.addAll(restored)
        committedTurnsPresent = history.isNotEmpty()
    }

    /**
     * Snapshots the bridge's committed non-system message list (defensive copy).
     */
    internal fun snapshotMessages(): List<LocalServerChatClient.ChatMessage> = history.toList()

    /**
     * Exports the bridge's current conversation state into [ChatHistoryTurn]
     * records (preserving `role = "tool"` turns and structured assistant tool-call
     * tags) suitable for lossless round-tripping through [restoreTurns].
     */
    internal fun exportHistoryTurns(includeSystem: Boolean = true): List<ChatHistoryTurn> {
        val out = ArrayList<ChatHistoryTurn>(history.size + 1)
        if (includeSystem) {
            systemPrompt?.let { out.add(ChatHistoryTurn(role = "system", text = it)) }
        }
        out.addAll(messagesToHistoryTurns(history))
        return out
    }

    /**
     * Records a completed `generate_image` tool turn as structured OpenAI assistant
     * `tool_calls` + `tool` messages when tool schemas are active, or as plain
     * assistant text when running without structured tools.
     */
    fun recordImageToolTurn(prompt: String, fileName: String) {
        val resultText = ImageTool.formatImageReply(prompt, fileName)
        val last = history.lastOrNull()
        if (toolSchemasJson != null) {
            val pendingCall = (last as? LocalServerChatClient.ChatMessage.Assistant)
                ?.toolCalls
                ?.lastOrNull { it.name.equals(ImageTool.NAME, ignoreCase = true) }
            if (pendingCall != null) {
                history.add(
                    LocalServerChatClient.ChatMessage.Tool(
                        toolCallId = pendingCall.id,
                        name = ImageTool.NAME,
                        content = resultText,
                    )
                )
            } else {
                val callId = "call_img_${nextToolCallSeq++}"
                val argsJson = buildPromptArgumentsJson(prompt)
                history.add(
                    LocalServerChatClient.ChatMessage.Assistant(
                        content = null,
                        toolCalls = listOf(
                            LocalServerChatClient.ToolCall(
                                id = callId,
                                name = ImageTool.NAME,
                                arguments = argsJson,
                            )
                        ),
                    )
                )
                history.add(
                    LocalServerChatClient.ChatMessage.Tool(
                        toolCallId = callId,
                        name = ImageTool.NAME,
                        content = resultText,
                    )
                )
            }
        } else {
            val lastAsst = last as? LocalServerChatClient.ChatMessage.Assistant
            if (lastAsst != null && lastAsst.content?.contains(ImageTool.OPEN) == true) {
                history[history.lastIndex] = LocalServerChatClient.ChatMessage.Assistant(content = resultText)
            } else {
                history.add(LocalServerChatClient.ChatMessage.Assistant(content = resultText))
            }
        }
        committedTurnsPresent = history.isNotEmpty()
    }

    /**
     * Snapshots committed text turns (system + history) for syncing back into
     * native `restoreHistory` if a turn falls back to JNI (e.g., first deferred
     * vision reload mid-conversation).
     */
    fun snapshotTextTurnsForNativeSync(): List<Pair<String, String>> {
        val out = ArrayList<Pair<String, String>>(history.size + 1)
        systemPrompt?.let { out.add("system" to it) }
        for (msg in history) {
            when (msg) {
                is LocalServerChatClient.ChatMessage.System -> out.add("system" to msg.content)
                is LocalServerChatClient.ChatMessage.User -> out.add("user" to msg.text)
                is LocalServerChatClient.ChatMessage.Assistant -> {
                    val text = formatAssistantTurnText(msg)
                    if (text.isNotEmpty() || !msg.reasoningContent.isNullOrEmpty()) {
                        out.add("assistant" to formatAssistantTextForNativeRestore(text, msg.reasoningContent))
                    }
                }
                is LocalServerChatClient.ChatMessage.Tool -> {
                    if (msg.content.isNotEmpty()) {
                        val wrapped = wrapToolContentForLegacyUserTurn(msg.name, msg.content)
                        val prev = out.lastOrNull()
                        if (prev != null && prev.first == "user") {
                            out[out.lastIndex] = "user" to "${prev.second}\n$wrapped"
                        } else {
                            out.add("user" to wrapped)
                        }
                    }
                }
            }
        }
        return out
    }

    internal fun activeCompactionCheckpoint(): ContextFolder.CompactionCheckpoint? = activeCheckpoint

    /**
     * Updates the per-conversation BPE token scale calibration factor from real
     * server-reported `prompt_tokens` vs the unscaled heuristic estimate of the
     * prompt that was just sent. Smoothly adapts to Chinese/code/JSON tokenizer
     * density so compaction triggers accurately without blind over/under-shooting.
     */
    fun recordActualPromptTokens(actualPromptTokens: Int) {
        val unscaledEst = lastBuiltUnscaledEstTokens
        if (actualPromptTokens < 128 || unscaledEst < 128) return
        val observed = (actualPromptTokens.toFloat() / unscaledEst.toFloat()).coerceIn(0.75f, 1.85f)
        tokenCalibrationScale = if (tokenCalibrationSamples == 0) {
            observed
        } else {
            (tokenCalibrationScale * 0.4f + observed * 0.6f).coerceIn(0.75f, 1.85f)
        }
        tokenCalibrationSamples++
    }

    /**
     * Pre-flights whether the next turn will trigger a brand-new Stage-2 landmark
     * compaction (without mutating [history] or pending images), allowing the caller
     * to run an asynchronous local-LLM abstractive summary strictly when needed.
     */
    fun planLandmarkCompaction(
        userText: String,
        contextSize: Int,
        foldingPolicy: ContextCompressionPolicy = ContextCompressionPolicy.DEFAULT,
        forceCompact: Boolean = false,
    ): ContextFolder.LandmarkPlan {
        if (!foldingPolicy.enabled || history.isEmpty() || contextSize <= 0) {
            return ContextFolder.LandmarkPlan(needsLandmarkCompaction = false)
        }
        val previewUser = LocalServerChatClient.ChatMessage.User(
            text = userText,
            imageDataUris = pendingImageDataUris.toList(),
        )
        return ContextFolder.planLandmarkCompaction(
            systemPrompt = systemPrompt,
            history = history,
            currentUserMessage = previewUser,
            contextSize = contextSize,
            policy = foldingPolicy,
            toolSchemasJson = toolSchemasJson,
            existingCheckpoint = activeCheckpoint,
            tokenScaleFactor = tokenCalibrationScale,
            forceCompact = forceCompact,
        )
    }

    /**
     * Pre-flights whether a structured `role = "tool"` follow-up round will
     * trigger a brand-new Stage-2 landmark compaction without mutating [history].
     */
    fun planToolFollowUpLandmarkCompaction(
        toolMessages: List<LocalServerChatClient.ChatMessage.Tool>,
        contextSize: Int,
        foldingPolicy: ContextCompressionPolicy = ContextCompressionPolicy.DEFAULT,
        forceCompact: Boolean = false,
    ): ContextFolder.LandmarkPlan {
        if (!foldingPolicy.enabled || history.isEmpty() || contextSize <= 0 || toolMessages.isEmpty()) {
            return ContextFolder.LandmarkPlan(needsLandmarkCompaction = false)
        }
        return ContextFolder.planLandmarkCompaction(
            systemPrompt = systemPrompt,
            history = history,
            currentMessages = toolMessages,
            contextSize = contextSize,
            policy = foldingPolicy,
            toolSchemasJson = toolSchemasJson,
            existingCheckpoint = activeCheckpoint,
            tokenScaleFactor = tokenCalibrationScale,
            forceCompact = forceCompact,
        )
    }

    /**
     * Maps executed tool results onto structured OpenAI `role = "tool"` messages,
     * pairing `tool_call_id` deterministically against pending `tool_calls` on the
     * trailing [LocalServerChatClient.ChatMessage.Assistant] in [history].
     */
    fun resolveToolFollowUpMessages(
        results: List<ToolExecutionResult>,
        forceFinalSynthesis: Boolean = false,
    ): List<LocalServerChatClient.ChatMessage.Tool> {
        require(results.isNotEmpty()) { "Tool follow-up results must not be empty" }
        val pendingCalls = (history.lastOrNull() as? LocalServerChatClient.ChatMessage.Assistant)
            ?.toolCalls
            .orEmpty()
        val usedCallIds = HashSet<String>(pendingCalls.size * 2)

        return results.mapIndexed { idx, result ->
            val explicitId = result.callId.trim()
            val resolvedId = when {
                explicitId.isNotEmpty() && pendingCalls.any { it.id == explicitId } && usedCallIds.add(explicitId) ->
                    explicitId
                idx < pendingCalls.size &&
                    pendingCalls[idx].name.equals(result.toolName, ignoreCase = true) &&
                    usedCallIds.add(pendingCalls[idx].id) ->
                    pendingCalls[idx].id
                else -> {
                    val byName = pendingCalls.firstOrNull {
                        it.name.equals(result.toolName, ignoreCase = true) && it.id !in usedCallIds
                    }
                    if (byName != null) {
                        usedCallIds.add(byName.id)
                        byName.id
                    } else if (explicitId.isNotEmpty()) {
                        usedCallIds.add(explicitId)
                        explicitId
                    } else {
                        "call_tool_${nextToolCallSeq++}"
                    }
                }
            }
            val isLast = idx == results.lastIndex
            val content = formatStructuredToolResultContent(
                result = result,
                appendFinalSynthesisNotice = forceFinalSynthesis && isLast,
            )
            LocalServerChatClient.ChatMessage.Tool(
                toolCallId = resolvedId,
                content = content,
                name = result.toolName.trim().takeIf { it.isNotEmpty() },
            )
        }
    }

    /**
     * Builds the deterministic [LocalServerChatClient.ChatCompletionRequest] for a
     * structured native `role = "tool"` follow-up round without mutating [history]
     * until [commitToolFollowUpTurn] is called.
     *
     * When [forceFinalSynthesis] is `true`, sets `toolChoice = "none"` while keeping
     * `toolsRawJson` unchanged so the system-prompt `<tools>` KV prefix cache stays
     * 100% valid while `llama-server` disables lazy GBNF tool grammar and tool parsing.
     */
    fun buildToolFollowUpRequest(
        modelId: String,
        results: List<ToolExecutionResult>,
        forceFinalSynthesis: Boolean = false,
        maxTokens: Int,
        enableThinking: Boolean,
        temperature: Float,
        contextSize: Int = 0,
        foldingPolicy: ContextCompressionPolicy = ContextCompressionPolicy.DISABLED,
        turnSummarizer: ContextFolder.TurnSummarizer? = null,
        forceCompact: Boolean = false,
        existingToolMessages: List<LocalServerChatClient.ChatMessage.Tool>? = null,
    ): Pair<LocalServerChatClient.ChatCompletionRequest, List<LocalServerChatClient.ChatMessage.Tool>> {
        val toolMessages = existingToolMessages ?: resolveToolFollowUpMessages(
            results = results,
            forceFinalSynthesis = forceFinalSynthesis,
        )
        require(toolMessages.isNotEmpty()) { "Tool follow-up messages must not be empty" }

        val allMessages: List<LocalServerChatClient.ChatMessage> = if (foldingPolicy.enabled) {
            val foldResult = ContextFolder.fold(
                systemPrompt = systemPrompt,
                history = history,
                currentMessages = toolMessages,
                contextSize = contextSize,
                policy = foldingPolicy,
                summarizer = turnSummarizer,
                toolSchemasJson = toolSchemasJson,
                existingCheckpoint = activeCheckpoint,
                tokenScaleFactor = tokenCalibrationScale,
                forceCompact = forceCompact,
            )
            lastFoldStats = foldResult.stats
            pendingCheckpoint = foldResult.checkpoint
            lastBuiltUnscaledEstTokens = foldResult.stats.unscaledFoldedEstTokens
            foldResult.messages
        } else {
            lastFoldStats = ContextFolder.FoldStats.NO_OP
            pendingCheckpoint = null
            val raw = ArrayList<LocalServerChatClient.ChatMessage>(history.size + toolMessages.size + 1).apply {
                systemPrompt?.let { add(LocalServerChatClient.ChatMessage.System(it)) }
                addAll(history)
                addAll(toolMessages)
            }
            val toolOverhead = if (toolSchemasJson.isNullOrBlank()) {
                0
            } else {
                ContextFolder.estimateMessageTokens(LocalServerChatClient.ChatMessage.System(toolSchemasJson!!)) + 24
            }
            lastBuiltUnscaledEstTokens = ContextFolder.estimateMessagesTokens(raw) + toolOverhead
            raw
        }

        val effectiveToolChoice = if (forceFinalSynthesis && !toolSchemasJson.isNullOrBlank()) {
            TOOL_CHOICE_NONE
        } else {
            null
        }
        val request = LocalServerChatClient.ChatCompletionRequest(
            model = modelId,
            messages = allMessages,
            maxTokens = maxTokens.takeIf { it > 0 },
            enableThinking = enableThinking,
            toolsRawJson = toolSchemasJson,
            toolChoice = effectiveToolChoice,
            sampling = buildSamplingOptions(temperature),
            includeUsage = true,
            mobiProgress = true,
        )
        return request to toolMessages
    }

    /**
     * Builds the deterministic [LocalServerChatClient.ChatCompletionRequest] for the
     * next user turn without mutating [history] until [commitTurn] is called.
     *
     * When [foldingPolicy] is enabled, applies [ContextFolder.fold] non-destructively
     * with frozen landmark checkpoints (preserving KV prefix cache across turns) and
     * real server token calibration while keeping the verbatim transcript in [history].
     */
    fun buildTurnRequest(
        modelId: String,
        userText: String,
        maxTokens: Int,
        enableThinking: Boolean,
        temperature: Float,
        consumePendingImages: Boolean = true,
        contextSize: Int = 0,
        foldingPolicy: ContextCompressionPolicy = ContextCompressionPolicy.DISABLED,
        turnSummarizer: ContextFolder.TurnSummarizer? = null,
        forceCompact: Boolean = false,
        existingUserMessage: LocalServerChatClient.ChatMessage.User? = null,
    ): Pair<LocalServerChatClient.ChatCompletionRequest, LocalServerChatClient.ChatMessage.User> {
        val userMessage = existingUserMessage ?: run {
            // A tool round can be cancelled before the follow-up stream starts.
            // A new user turn must never inherit its unanswered native call.
            if ((history.lastOrNull() as? LocalServerChatClient.ChatMessage.Assistant)?.toolCalls?.isNotEmpty() == true) {
                recoverToolFollowUp(emptyList(), "")
            }
            val images = if (consumePendingImages) {
                val copy = pendingImageDataUris.toList()
                pendingImageDataUris.clear()
                copy
            } else {
                pendingImageDataUris.toList()
            }
            LocalServerChatClient.ChatMessage.User(
                text = userText,
                imageDataUris = images,
            )
        }
        val allMessages: List<LocalServerChatClient.ChatMessage> = if (foldingPolicy.enabled) {
            val foldResult = ContextFolder.fold(
                systemPrompt = systemPrompt,
                history = history,
                currentUserMessage = userMessage,
                contextSize = contextSize,
                policy = foldingPolicy,
                summarizer = turnSummarizer,
                toolSchemasJson = toolSchemasJson,
                existingCheckpoint = activeCheckpoint,
                tokenScaleFactor = tokenCalibrationScale,
                forceCompact = forceCompact,
            )
            lastFoldStats = foldResult.stats
            pendingCheckpoint = foldResult.checkpoint
            lastBuiltUnscaledEstTokens = foldResult.stats.unscaledFoldedEstTokens
            foldResult.messages
        } else {
            lastFoldStats = ContextFolder.FoldStats.NO_OP
            pendingCheckpoint = null
            val raw = ArrayList<LocalServerChatClient.ChatMessage>(history.size + 2).apply {
                systemPrompt?.let { add(LocalServerChatClient.ChatMessage.System(it)) }
                addAll(history)
                add(userMessage)
            }
            val toolOverhead = if (toolSchemasJson.isNullOrBlank()) {
                0
            } else {
                ContextFolder.estimateMessageTokens(LocalServerChatClient.ChatMessage.System(toolSchemasJson!!)) + 24
            }
            lastBuiltUnscaledEstTokens = ContextFolder.estimateMessagesTokens(raw) + toolOverhead
            raw
        }

        val request = LocalServerChatClient.ChatCompletionRequest(
            model = modelId,
            messages = allMessages,
            maxTokens = maxTokens.takeIf { it > 0 },
            enableThinking = enableThinking,
            toolsRawJson = toolSchemasJson,
            sampling = buildSamplingOptions(temperature),
            includeUsage = true,
            mobiProgress = true,
        )
        return request to userMessage
    }

    /**
     * Commits a finished (or partially-streamed) turn into [history].
     * A turn is committed once it has answer text, reasoning, or tool calls. A
     * cancellation before any output leaves the history unchanged.
     */
    fun commitTurn(
        userMessage: LocalServerChatClient.ChatMessage.User,
        assistantContent: String,
        toolCalls: List<LocalServerChatClient.ToolCall> = emptyList(),
        reasoningContent: String? = null,
    ) {
        val (embeddedReasoning, cleanContent) = splitThinkBlock(assistantContent)
        val reasoning = reasoningContent?.trim().takeUnless { it.isNullOrEmpty() } ?: embeddedReasoning
        if (cleanContent.isEmpty() && toolCalls.isEmpty() && reasoning.isEmpty()) {
            pendingCheckpoint = null
            return
        }
        val candidateCheckpoint = pendingCheckpoint
        if (candidateCheckpoint != null && candidateCheckpoint.coveredHistoryCount in 1..history.size) {
            activeCheckpoint = candidateCheckpoint
        }
        pendingCheckpoint = null
        history.add(userMessage)
        history.add(
            LocalServerChatClient.ChatMessage.Assistant(
                content = cleanContent.ifEmpty { if (toolCalls.isEmpty()) "" else null },
                toolCalls = toolCalls,
                reasoningContent = reasoning.takeIf { it.isNotEmpty() },
            )
        )
        committedTurnsPresent = true
    }

    /**
     * Commits executed `role = "tool"` follow-up messages and the resulting
     * assistant turn (either another `tool_calls` step or the final synthesized
     * answer) into [history] without rewriting any earlier committed message.
     */
    fun commitToolFollowUpTurn(
        toolMessages: List<LocalServerChatClient.ChatMessage.Tool>,
        assistantContent: String,
        toolCalls: List<LocalServerChatClient.ToolCall> = emptyList(),
        reasoningContent: String? = null,
    ) {
        val cleanContent = stripThinkBlock(assistantContent)
        if (toolMessages.isEmpty() && cleanContent.isEmpty() && toolCalls.isEmpty()) {
            pendingCheckpoint = null
            return
        }
        val candidateCheckpoint = pendingCheckpoint
        if (candidateCheckpoint != null && candidateCheckpoint.coveredHistoryCount in 1..history.size) {
            activeCheckpoint = candidateCheckpoint
        }
        pendingCheckpoint = null
        history.addAll(toolMessages)
        if (cleanContent.isNotEmpty() || toolCalls.isNotEmpty()) {
            val preservedReasoning = if (toolCalls.isNotEmpty()) {
                reasoningContent?.trim()?.takeIf { it.isNotEmpty() }
                    ?: extractThinkBlock(assistantContent)
            } else {
                null
            }
            history.add(
                LocalServerChatClient.ChatMessage.Assistant(
                    content = cleanContent.ifEmpty { if (toolCalls.isEmpty()) "" else null },
                    toolCalls = toolCalls,
                    reasoningContent = preservedReasoning,
                )
            )
        }
        committedTurnsPresent = history.isNotEmpty()
    }

    /** Keep completed tool observations even when the server rejects synthesis. */
    internal fun recoverToolFollowUp(
        toolMessages: List<LocalServerChatClient.ChatMessage.Tool>,
        assistantContent: String,
    ) {
        pendingCheckpoint = null
        val parent = history.lastOrNull() as? LocalServerChatClient.ChatMessage.Assistant ?: return
        if (parent.toolCalls.isEmpty()) return
        val expected = parent.toolCalls.map { it.id }.toSet()
        if (toolMessages.size == expected.size && toolMessages.map { it.toolCallId }.toSet() == expected) {
            commitToolFollowUpTurn(toolMessages, assistantContent)
            return
        }
        // An incomplete result batch cannot be sent back as native history.
        history.removeAt(history.lastIndex)
        if (!parent.content.isNullOrBlank()) {
            history.add(parent.copy(toolCalls = emptyList(), reasoningContent = null))
        }
        committedTurnsPresent = history.isNotEmpty()
    }

    /**
     * Stateful per-turn chunk formatter translating SSE deltas into the exact
     * `<think>\n...\n</think>\n` stream format produced by `MoeRuntime::next()`.
     */
    class StreamChunkFormatter {
        private var reasoningStarted = false
        private var reasoningClosed = false
        private val rawReasoning = StringBuilder()
        private val rawContent = StringBuilder()
        internal var hasReasoningAfterContent = false
            private set

        fun onReasoningDelta(delta: String): String {
            if (delta.isEmpty()) return ""
            // Some templates alternate analysis and visible commentary. Preserve
            // display behavior, but a single thinking block cannot separate them.
            if (rawContent.isNotEmpty()) hasReasoningAfterContent = true
            rawReasoning.append(delta)
            val out = if (!reasoningStarted) {
                reasoningStarted = true
                "<think>\n$delta"
            } else {
                delta
            }
            return out
        }

        fun onContentDelta(delta: String): String {
            if (delta.isEmpty()) return ""
            rawContent.append(delta)
            return if (reasoningStarted && !reasoningClosed) {
                reasoningClosed = true
                "\n</think>\n$delta"
            } else {
                delta
            }
        }

        fun onCompleted(toolCalls: List<LocalServerChatClient.ToolCall>): String {
            val sb = StringBuilder()
            if (reasoningStarted && !reasoningClosed) {
                reasoningClosed = true
                sb.append("\n</think>\n")
            }
            if (toolCalls.isNotEmpty()) {
                val contentStr = rawContent.toString()
                val hasValidParsedToolCall = ImageTool.parse(contentStr) != null ||
                    AgentToolsProtocol.parseAgentToolCalls(contentStr).isNotEmpty()
                if (!hasValidParsedToolCall) {
                    for (tc in toolCalls) {
                        if (sb.isNotEmpty() && sb.last() != '\n') sb.append('\n')
                        sb.append(formatToolCallTag(tc))
                    }
                }
            }
            return sb.toString()
        }

        fun accumulatedContent(): String = rawContent.toString()

        fun accumulatedReasoning(): String = rawReasoning.toString()
    }

    data class TurnPerformanceMetrics(
        val prefillMs: Double,
        val prefillTokens: Int,
        val decodeMs: Double,
        val decodeTokens: Int,
        val visionEncodeMs: Double?,
        val truncationReason: TruncationReason = TruncationReason.NONE,
        val totalContextTokens: Int = 0,
        val contextLimit: Int = 0,
        val cachedTokens: Int = 0,
        val promptTokensTotal: Int = prefillTokens + cachedTokens,
        val diagnostics: ServerRequestDiagnostics? = null,
    ) {
        val truncated: Boolean
            get() = truncationReason != TruncationReason.NONE

        val contextTruncated: Boolean
            get() = truncationReason == TruncationReason.CONTEXT_LIMIT

        val prefillRate: Double?
            get() = if (prefillMs > 0.0 && prefillTokens > 0) prefillTokens * 1000.0 / prefillMs else null

        val decodeRate: Double?
            get() = if (decodeMs > 0.0 && decodeTokens > 0) decodeTokens * 1000.0 / decodeMs else null
    }

    companion object {
        private const val BASE64_ALPHABET =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
        const val TOOL_CHOICE_NONE: String = "none"
        internal const val FINAL_SYNTHESIS_TOOL_NOTICE: String =
            "Tool limit reached. Do not call any more tools. Provide your final answer to the user now based on the tool responses above."
        internal const val CONTEXT_LIMIT_HEADROOM_TOKENS = 32
        internal const val MIN_AUTO_CHAT_MAX_TOKENS = 512
        internal const val MAX_AUTO_CHAT_MAX_TOKENS = 16_384
        private const val MIN_EFFECTIVE_CONTEXT_CAP = 256

        // Single-source sampling defaults mirrored from
        // `Android-App/.../cpp/moe_config.h:resolve_effective_sampling()` and verified
        // in CI by `scripts/ci/check-static-guards.py` (`sampling_defaults_parity`).
        // `min_p` is intentionally left unset on both sides so Server-First HTTP, MoE
        // JNI, and Dense JNI all inherit `common_params_sampling::min_p` (`0.05f` in
        // `common/common.h`, bypassed on greedy `temp == 0.0f`).
        internal const val SAMPLING_GREEDY_TOP_K = 1
        internal const val SAMPLING_GREEDY_TOP_P = 1.0f
        internal const val SAMPLING_GREEDY_REPEAT_PENALTY = 1.0f
        internal const val SAMPLING_INTERACTIVE_TOP_K = 40
        internal const val SAMPLING_INTERACTIVE_TOP_P = 0.95f
        internal const val SAMPLING_INTERACTIVE_REPEAT_PENALTY = 1.1f
        internal const val SAMPLING_DEFAULT_SEED = 42L

        /**
         * Resolves the per-turn output token budget for a chat request.
         *
         * Callers with an explicit cap (e.g., benchmarks or title generation) keep
         * their exact budget. Interactive chat turns allow generating up to the full
         * active [contextSize] so long answers can utilize the entire remaining
         * context window instead of being artificially clipped at half of `n_ctx`.
         */
        fun resolveChatMaxTokens(
            contextSize: Int,
            explicitPredictLength: Int? = null,
        ): Int {
            if (explicitPredictLength != null && explicitPredictLength > 0) {
                return explicitPredictLength
            }
            if (contextSize <= 0) {
                return LlamaEngine.DEFAULT_PREDICT_LENGTH
            }
            return contextSize.coerceAtLeast(MIN_EFFECTIVE_CONTEXT_CAP)
        }

        /**
         * Belt-and-suspenders guard: returns true when a loaded model's context size
         * diverges from the user's current context-size preference and must reload.
         *
         * When native clamped or overrode the requested context (so [loadedContextSize]
         * differs from [loadedRequestedContextSize]), matching either the effective
         * loaded `n_ctx` OR the original requested preference avoids infinite reload loops.
         */
        @JvmOverloads
        fun needsContextSizeReload(
            isModelReady: Boolean,
            loadedContextSize: Int?,
            desiredContextSize: Int,
            loadedRequestedContextSize: Int? = null,
        ): Boolean {
            if (!isModelReady) return false
            val effectiveLoaded = loadedContextSize?.takeIf { it > 0 } ?: return false
            if (effectiveLoaded == desiredContextSize) return false
            val requestedLoaded = loadedRequestedContextSize?.takeIf { it > 0 }
            if (requestedLoaded != null && requestedLoaded == desiredContextSize) return false
            return true
        }

        /**
         * Belt-and-suspenders check ensuring any change in load-time runtime settings
         * (context length, elastic expert resize mode, or effective memory budget)
         * triggers a clean model reload even if `KEY_RUNTIME_RELOAD` was already consumed.
         */
        @JvmOverloads
        fun needsRuntimeConfigReload(
            isModelReady: Boolean,
            loadedContextSize: Int?,
            desiredContextSize: Int,
            loadedElasticResize: Boolean?,
            desiredElasticResize: Boolean,
            loadedMemoryBudgetMb: Int?,
            desiredMemoryBudgetMb: Int,
            loadedRequestedContextSize: Int? = null,
        ): Boolean {
            if (!isModelReady) return false
            if (needsContextSizeReload(true, loadedContextSize, desiredContextSize, loadedRequestedContextSize)) return true
            if (loadedElasticResize != null && loadedElasticResize != desiredElasticResize) return true
            if (loadedMemoryBudgetMb != null && loadedMemoryBudgetMb > 0 &&
                loadedMemoryBudgetMb != desiredMemoryBudgetMb
            ) return true
            return false
        }

        /**
         * Distinguishes true context-window exhaustion from hitting the per-turn
         * `max_tokens` output cap when the server returns `finish_reason = "length"`.
         */
        fun classifyTruncationReason(
            finishReason: String?,
            prefillTokens: Int,
            decodeTokens: Int,
            usageTotalTokens: Int = 0,
            requestedMaxTokens: Int? = null,
            contextLimit: Int = 0,
        ): TruncationReason {
            if (finishReason != "length") return TruncationReason.NONE
            val totalTokens = maxOf(usageTotalTokens, prefillTokens + decodeTokens)
            if (contextLimit > 0 && totalTokens >= (contextLimit - CONTEXT_LIMIT_HEADROOM_TOKENS).coerceAtLeast(1)) {
                return TruncationReason.CONTEXT_LIMIT
            }
            if (requestedMaxTokens != null && requestedMaxTokens > 0 && decodeTokens >= requestedMaxTokens) {
                return TruncationReason.OUTPUT_TOKEN_LIMIT
            }
            return TruncationReason.CONTEXT_LIMIT
        }

        /**
         * Returns true when a model directory's `runtime.json` specifies benchmark or
         * explicit sampling overrides (`benchmark_prompt_file(s)`, `max_tokens`, `temp`,
         * `temperature`, or `seed`) so the turn routes through native `MoeRuntime::submit()`
         * where `runtime.json` overrides and `benchmark.jsonl` recording are enforced.
         */
        fun hasBenchmarkRuntimeOverrideKeys(jsonText: String): Boolean {
            if (jsonText.isBlank()) return false
            val parsed = try {
                LocalServerChatClient.MinimalJson.parse(jsonText)
            } catch (_: IllegalArgumentException) {
                return false
            }
            val map = parsed as? Map<*, *> ?: return false
            return map.containsKey("benchmark_prompt_file") ||
                map.containsKey("benchmark_prompt_files") ||
                map.containsKey("max_tokens") ||
                map.containsKey("temp") ||
                map.containsKey("temperature") ||
                map.containsKey("seed")
        }

        data class ContextOverflowDetails(
            val promptTokens: Int = 0,
            val contextLimit: Int = 0,
        )

        data class PrefillAllocationError(
            val layer: Int, val group: Int, val requiredSlots: Int,
            val availableMiB: Int? = null, val reserveMiB: Int? = null, val chunkMiB: Int? = null,
        )

        // Before streaming the server wraps errors in {"error": ...}. Once
        // headers are sent an SSE error event can also carry a bare object.
        fun parsePrefillAllocationError(error: Throwable): PrefillAllocationError? {
            if (error !is LocalServerChatClient.LocalServerHttpException || error.statusCode != 503) return null
            val root = try {
                LocalServerChatClient.MinimalJson.parse(error.errorBody) as? Map<*, *>
            } catch (_: IllegalArgumentException) {
                null
            } ?: return null
            val details = (root["error"] as? Map<*, *>) ?: root
            if (details["type"] != "moe_prefill_allocation_error") return null
            fun number(key: String) = (details[key] as? Number)?.toString()?.toIntOrNull()
            return PrefillAllocationError(
                layer = number("layer")?.takeIf { it >= 0 } ?: return null,
                group = number("group")?.takeIf { it >= 0 } ?: return null,
                requiredSlots = number("required_slots")?.takeIf { it > 0 } ?: return null,
                availableMiB = number("available_mib")?.takeIf { it >= 0 },
                reserveMiB = number("reserve_mib")?.takeIf { it > 0 },
                chunkMiB = number("chunk_mib")?.takeIf { it > 0 },
            )
        }

        private val EXCEED_TOKENS_REGEX = Regex(
            pattern = """(?:request|input)\s*\((\d+)\s*tokens?\)\s*(?:exceeds|is\s+larger\s+than)[^()]*\((\d+)\s*tokens?\)""",
            option = RegexOption.IGNORE_CASE,
        )

        /**
         * Returns `true` when [error] represents a context-window overflow from the
         * embedded server (pre-prefill `400 exceed_context_size_error` or mid-stream
         * KV exhaustion `"Context size has been exceeded."`).
         */
        fun isContextOverflowError(error: Throwable): Boolean {
            val body = (error as? LocalServerChatClient.LocalServerHttpException)?.errorBody.orEmpty()
            val msg = error.message.orEmpty()
            val combined = if (body.isNotEmpty() && !msg.contains(body)) "$msg $body" else msg
            if (combined.isBlank()) return false
            return combined.contains("exceed_context_size_error", ignoreCase = true) ||
                combined.contains("context size has been exceeded", ignoreCase = true) ||
                combined.contains("exceeds the available context size", ignoreCase = true) ||
                combined.contains("larger than the max context size", ignoreCase = true) ||
                combined.contains("context capacity", ignoreCase = true) ||
                combined.contains("context size limit", ignoreCase = true) ||
                (combined.contains("context size", ignoreCase = true) &&
                    (combined.contains("exceed", ignoreCase = true) ||
                        combined.contains("overflow", ignoreCase = true) ||
                        combined.contains("larger", ignoreCase = true)))
        }

        /**
         * Extracts `n_prompt_tokens` and `n_ctx` from a server context-overflow error
         * payload when present, or `null` if [error] is not a context-overflow error.
         */
        fun parseContextOverflowDetails(error: Throwable): ContextOverflowDetails? {
            if (!isContextOverflowError(error)) return null
            val body = (error as? LocalServerChatClient.LocalServerHttpException)?.errorBody.orEmpty()
            if (body.isNotBlank()) {
                val parsed = try {
                    LocalServerChatClient.MinimalJson.parse(body) as? Map<*, *>
                } catch (_: IllegalArgumentException) {
                    null
                }
                val errMap = (parsed?.get("error") as? Map<*, *>) ?: parsed
                if (errMap != null) {
                    val promptTok = (errMap["n_prompt_tokens"] as? Number)?.toInt() ?: 0
                    val ctxLim = (errMap["n_ctx"] as? Number)?.toInt() ?: 0
                    if (promptTok > 0 || ctxLim > 0) {
                        return ContextOverflowDetails(
                            promptTokens = promptTok.coerceAtLeast(0),
                            contextLimit = ctxLim.coerceAtLeast(0),
                        )
                    }
                }
            }
            val match = EXCEED_TOKENS_REGEX.find(body.ifBlank { error.message.orEmpty() })
            if (match != null) {
                val promptTok = match.groupValues[1].toIntOrNull() ?: 0
                val ctxLim = match.groupValues[2].toIntOrNull() ?: 0
                if (promptTok > 0 || ctxLim > 0) {
                    return ContextOverflowDetails(promptTokens = promptTok, contextLimit = ctxLim)
                }
            }
            return ContextOverflowDetails()
        }

        /**
         * Context limits, HTTP 4xx and the prefill memory guard reject one request.
         * A failed backend allocation can also produce a 503, so require the
         * guard's memory details before keeping the loaded model available.
         */
        fun isRecoverableClientError(error: Throwable): Boolean {
            if (error is LocalServerChatClient.LocalServerHttpException && error.statusCode in 400..499) return true
            val failure = parsePrefillAllocationError(error)
            if (failure != null && failure.availableMiB != null && failure.reserveMiB != null && failure.chunkMiB != null) {
                return failure.availableMiB.toLong() < failure.reserveMiB.toLong() + failure.chunkMiB
            }
            return isContextOverflowError(error)
        }

        /**
         * Pure routing predicate determining whether the current turn should execute
         * through [LocalServerChatClient] or fall back to the legacy JNI path.
         *
         * Explicit fallback boundaries (pinned by `ServerFirstChatBridgeTest`):
         * - [flagEnabled]: reversible rollback kill-switch (`LlamaEngine.serverFirstChatEnabled`).
         * - [isHexagonNpuMoe] / ([denseServerFirstEnabled] && [isDenseUsingEmbeddedServer]):
         *   Hexagon NPU MoE bundles always qualify; Dense models route through
         *   Server-First ONLY when explicitly opted-in (via `LlamaEngine.denseServerFirstEnabled`
         *   or `debug.mobiinfer.dense_server_first=1`, default `false`, `#292` PR-C) AND
         *   backed by the embedded `MoeRuntime` server.
         * - [loopbackPort] / [internalToken]: fail-closed loopback listener & bearer auth.
         * - [hasBenchmarkRuntimeOverride]: genuinely requires native `MoeRuntime::submit()`
         *   today so `runtime.json` (`benchmark_prompt_file(s)`, `max_tokens`, `temp`,
         *   `temperature`, `seed`) and `<model_dir>/benchmark.jsonl` recording stay intact.
         * - [hasPendingVideoPrefill]: `LlamaEngine.prefillVideoFrames()` feeds up to 64
         *   frames sequentially through native `mtmd` under a temporary slice=1 cap rather
         *   than embedding 64 base64 PNGs in one HTTP JSON body; routing through native
         *   prevents silently dropping prefilled video frames.
         * - [hasPendingOrHistoryImages]: when [hasDeferredVisionOnServer] is true
         *   (Issue #377), the embedded server already has `server_deferred_mmproj_config`
         *   registered so the first image turn triggers in-place lazy mmproj loading on
         *   `127.0.0.1` instead of forcing a full JNI teardown/reload storm; otherwise
         *   it falls back to JNI until [visionLoadedOnServer] is true.
         */
        @JvmOverloads
        fun shouldUseServerFirst(
            flagEnabled: Boolean,
            isHexagonNpuMoe: Boolean,
            loopbackPort: Int,
            internalToken: String,
            hasBenchmarkRuntimeOverride: Boolean,
            hasPendingOrHistoryImages: Boolean,
            visionLoadedOnServer: Boolean,
            hasDeferredVisionOnServer: Boolean = false,
            hasPendingVideoPrefill: Boolean = false,
            denseServerFirstEnabled: Boolean = false,
            isDenseUsingEmbeddedServer: Boolean = false,
        ): Boolean {
            if (!flagEnabled) return false
            val denseEligible = denseServerFirstEnabled && isDenseUsingEmbeddedServer
            if (!isHexagonNpuMoe && !denseEligible) return false
            if (loopbackPort !in LocalServerChatClient.MIN_PORT..LocalServerChatClient.MAX_PORT) return false
            if (internalToken.isBlank()) return false
            if (hasBenchmarkRuntimeOverride) return false
            if (hasPendingVideoPrefill) return false
            if (hasPendingOrHistoryImages && !visionLoadedOnServer && !hasDeferredVisionOnServer) return false
            return true
        }

        /**
         * Maps the user's live [SamplingTemperature] into OpenAI sampling fields
         * aligned with `moe_config.h:resolve_effective_sampling()`.
         *
         * Note: interactive turns intentionally keep [SAMPLING_DEFAULT_SEED] (`42L`,
         * PR #410) for reproducible in-app chat demos, while `moe_config.h` uses
         * `kSamplingRandomSeed` (`LLAMA_DEFAULT_SEED`) unless `runtime.json` sets `"seed"`.
         */
        fun buildSamplingOptions(temperature: Float): LocalServerChatClient.SamplingOptions {
            val sanitized = SamplingTemperature.sanitize(temperature)
            return if (sanitized <= 0.0f) {
                LocalServerChatClient.SamplingOptions(
                    temperature = SamplingTemperature.MIN,
                    topK = SAMPLING_GREEDY_TOP_K,
                    topP = SAMPLING_GREEDY_TOP_P,
                    repeatPenalty = SAMPLING_GREEDY_REPEAT_PENALTY,
                    seed = SAMPLING_DEFAULT_SEED,
                )
            } else {
                LocalServerChatClient.SamplingOptions(
                    temperature = sanitized,
                    topK = SAMPLING_INTERACTIVE_TOP_K,
                    topP = SAMPLING_INTERACTIVE_TOP_P,
                    repeatPenalty = SAMPLING_INTERACTIVE_REPEAT_PENALTY,
                    seed = SAMPLING_DEFAULT_SEED,
                )
            }
        }

        /**
         * Formats a structured OpenAI [LocalServerChatClient.ToolCall] into the
         * `<tool_call>{"name":...,"arguments":...}</tool_call>` tag consumed by
         * [ImageTool] and [AgentToolsProtocol]. Preserves `id` when non-blank so
         * follow-up `role = "tool"` turns carry the exact `tool_call_id`.
         */
        fun formatToolCallTag(tc: LocalServerChatClient.ToolCall): String {
            val trimmedArgs = tc.arguments.trim()
            val argsFragment = if (trimmedArgs.startsWith("{") && trimmedArgs.endsWith("}")) {
                trimmedArgs
            } else {
                LocalApiSnippetBuilder.jsonString(trimmedArgs)
            }
            val cleanId = tc.id.trim()
            val idFragment = if (cleanId.isNotEmpty()) {
                ",\"id\":${LocalApiSnippetBuilder.jsonString(cleanId)}"
            } else {
                ""
            }
            return "${ImageTool.OPEN}{\"name\":${LocalApiSnippetBuilder.jsonString(tc.name)}$idFragment,\"arguments\":$argsFragment}${ImageTool.CLOSE}"
        }

        /**
         * Formats a [ToolExecutionResult] payload for a structured `role = "tool"`
         * message without wrapping an outer `<tool_response>` XML tag (since native
         * templates such as `Qwen3.5` and `Qwen4` emit their own `<tool_response>`
         * or `<|im_start|>tool` framing), while preserving `<untrusted_data>`
         * security envelopes verbatim.
         */
        fun formatStructuredToolResultContent(
            result: ToolExecutionResult,
            appendFinalSynthesisNotice: Boolean = false,
        ): String {
            val raw = result.content
            val base = if (
                result.isError &&
                raw.trimStart().startsWith("<untrusted_data", ignoreCase = true) &&
                !raw.contains("exit_code=", ignoreCase = true)
            ) {
                "status=error\n$raw"
            } else {
                raw
            }
            return if (appendFinalSynthesisNotice) {
                "$base\n\n$FINAL_SYNTHESIS_TOOL_NOTICE"
            } else {
                base
            }
        }

        internal fun formatAssistantTurnText(msg: LocalServerChatClient.ChatMessage.Assistant): String {
            val content = msg.content.orEmpty()
            if (msg.toolCalls.isEmpty()) return content
            val callTags = msg.toolCalls.joinToString("\n") { formatToolCallTag(it) }
            return if (content.isNotBlank()) "$content\n$callTags" else callTags
        }

        internal fun formatAssistantTextForNativeRestore(content: String, reasoning: String?): String {
            if (reasoning.isNullOrEmpty()) return content
            val thinkBlock = "<think>$reasoning</think>"
            return if (content.isEmpty()) thinkBlock else "$thinkBlock\n$content"
        }

        internal fun wrapToolContentForLegacyUserTurn(toolName: String?, content: String): String {
            val trimmed = content.trimStart()
            if (trimmed.startsWith(AgentToolsProtocol.TOOL_RESPONSE_OPEN, ignoreCase = true)) {
                return content
            }
            val safeName = sanitizeToolAttr(toolName ?: "tool")
            return "<tool_response name=\"$safeName\" status=\"ok\">\n$content\n${AgentToolsProtocol.TOOL_RESPONSE_CLOSE}"
        }

        internal fun messagesToHistoryTurns(
            messages: List<LocalServerChatClient.ChatMessage>,
        ): List<ChatHistoryTurn> {
            val out = ArrayList<ChatHistoryTurn>(messages.size)
            for (msg in messages) {
                when (msg) {
                    is LocalServerChatClient.ChatMessage.User -> out.add(
                        ChatHistoryTurn(
                            role = "user",
                            text = msg.text,
                            imageUris = msg.imageDataUris,
                        )
                    )
                    is LocalServerChatClient.ChatMessage.Assistant -> {
                        val formatted = formatAssistantTurnText(msg)
                        if (formatted.isNotEmpty() || !msg.reasoningContent.isNullOrEmpty()) {
                            out.add(ChatHistoryTurn(
                                role = "assistant",
                                text = formatted,
                                reasoningContent = msg.reasoningContent,
                                structuredToolCalls = msg.toolCalls,
                            ))
                        }
                    }
                    is LocalServerChatClient.ChatMessage.Tool -> {
                        out.add(ChatHistoryTurn(
                            role = "tool",
                            text = msg.content,
                            toolCallId = msg.toolCallId,
                            toolName = msg.name,
                        ))
                    }
                    is LocalServerChatClient.ChatMessage.System -> Unit
                }
            }
            return out
        }

        internal fun restoreMessagesFromHistoryTurns(
            turns: List<ChatHistoryTurn>,
        ): List<LocalServerChatClient.ChatMessage> {
            var seq = 1
            return restoreMessagesFromTurnPairs(
                turns = turns.map { it to emptyList() },
                preserveRawImageUris = true,
                nextFallbackCallId = { "call_restored_${seq++}" },
            )
        }

        private fun restoreMessagesFromTurnPairs(
            turns: List<Pair<ChatHistoryTurn, List<ByteArray>>>,
            preserveRawImageUris: Boolean = false,
            nextFallbackCallId: () -> String,
        ): List<LocalServerChatClient.ChatMessage> {
            val out = ArrayList<LocalServerChatClient.ChatMessage>(turns.size)
            var pendingAssistantCalls: List<LocalServerChatClient.ToolCall> = emptyList()
            val restoredCallIds = HashSet<String>()

            for (idx in turns.indices) {
                val (turn, images) = turns[idx]
                when (turn.role) {
                    "system" -> Unit
                    "user" -> {
                        pendingAssistantCalls = emptyList()
                        restoredCallIds.clear()
                        val uris = if (preserveRawImageUris) {
                            turn.imageUris
                        } else {
                            images.map { encodeImageDataUri(it) }
                        }
                        out.add(LocalServerChatClient.ChatMessage.User(turn.text, uris))
                    }
                    "assistant" -> {
                        val imageRecord = ImagePromptMarker.parseToolRecord(turn.text)
                        if (imageRecord != null) {
                            val (prompt, result, rest) = imageRecord
                            val call = LocalServerChatClient.ToolCall(
                                id = nextFallbackCallId(),
                                name = ImageTool.NAME,
                                arguments = buildPromptArgumentsJson(prompt),
                            )
                            out.add(LocalServerChatClient.ChatMessage.Assistant(content = null, toolCalls = listOf(call)))
                            out.add(LocalServerChatClient.ChatMessage.Tool(toolCallId = call.id, content = result, name = ImageTool.NAME))
                            pendingAssistantCalls = emptyList()
                            restoredCallIds.clear()
                            if (rest.isBlank()) continue
                        }
                        val assistantText = imageRecord?.third ?: turn.text
                        val (embeddedReasoning, clean) = splitThinkBlock(assistantText)
                        val reasoning = turn.reasoningContent?.trim()?.takeIf { it.isNotEmpty() }
                            ?: embeddedReasoning.takeIf { it.isNotEmpty() }
                        val followedByTool = (idx + 1 < turns.size) && turns[idx + 1].first.role == "tool"
                        val recoveredCalls = if (followedByTool) {
                            turn.structuredToolCalls ?: parseStructuredToolCallsForRestore(clean, nextFallbackCallId)
                        } else {
                            emptyList()
                        }
                        if (recoveredCalls.isNotEmpty()) {
                            val strippedContent = AgentToolsProtocol.stripToolCalls(clean).trim()
                            pendingAssistantCalls = recoveredCalls
                            restoredCallIds.clear()
                            out.add(
                                LocalServerChatClient.ChatMessage.Assistant(
                                    content = strippedContent.ifEmpty { null },
                                    toolCalls = recoveredCalls,
                                    reasoningContent = reasoning,
                                )
                            )
                        } else {
                            pendingAssistantCalls = emptyList()
                            restoredCallIds.clear()
                            out.add(LocalServerChatClient.ChatMessage.Assistant(content = clean, reasoningContent = reasoning))
                        }
                    }
                    "tool" -> {
                        val pairedCall = if (turn.toolCallId == null) {
                            pendingAssistantCalls.firstOrNull { it.id !in restoredCallIds }
                        } else {
                            pendingAssistantCalls.firstOrNull { it.id == turn.toolCallId }
                        }
                        if (pairedCall == null || !restoredCallIds.add(pairedCall.id)) continue
                        out.add(
                            LocalServerChatClient.ChatMessage.Tool(
                                toolCallId = pairedCall.id,
                                content = turn.text,
                                name = turn.toolName ?: pairedCall.name,
                            )
                        )
                    }
                }
            }
            return out
        }

        private fun parseStructuredToolCallsForRestore(
            cleanAssistantText: String,
            nextFallbackCallId: () -> String,
        ): List<LocalServerChatClient.ToolCall> {
            val agentCalls = AgentToolsProtocol.parseAgentToolCalls(cleanAssistantText)
            if (agentCalls.isNotEmpty()) {
                return agentCalls.map { parsed ->
                    LocalServerChatClient.ToolCall(
                        id = parsed.callId.ifBlank { nextFallbackCallId() },
                        name = parsed.toolName,
                        arguments = parsed.argumentsJson,
                    )
                }
            }
            val imageCall = ImageTool.parse(cleanAssistantText)
            if (imageCall != null) {
                return listOf(
                    LocalServerChatClient.ToolCall(
                        id = nextFallbackCallId(),
                        name = ImageTool.NAME,
                        arguments = buildPromptArgumentsJson(imageCall.prompt),
                    )
                )
            }
            return emptyList()
        }

        private fun extractThinkBlock(raw: String): String? =
            AssistantReply.parse(raw).thinking?.trim()?.takeIf { it.isNotEmpty() }

        private fun sanitizeToolAttr(raw: String): String {
            val sb = StringBuilder(raw.length)
            for (ch in raw) {
                if (ch in 'a'..'z' || ch in 'A'..'Z' || ch in '0'..'9' || ch == '_' || ch == '-' || ch == '.') {
                    sb.append(ch)
                }
            }
            return sb.toString().ifEmpty { "tool" }
        }

        fun toPerformanceMetrics(
            completed: LocalServerChatClient.StreamEvent.Completed,
            requestedMaxTokens: Int? = null,
            contextLimit: Int = 0,
        ): TurnPerformanceMetrics {
            val timings = completed.timings
            val cachedTokens = timings?.cacheN?.takeIf { it >= 0 }
                ?: completed.usage?.cachedTokens?.coerceAtLeast(0)
                ?: completed.diagnostics?.cachedTokens?.coerceAtLeast(0)
                ?: 0
            val prefillTokens = timings?.promptN?.takeIf { it > 0 }
                ?: completed.diagnostics?.evalTokens?.takeIf { it > 0 }
                ?: completed.usage?.promptTokens?.let { (it - cachedTokens).coerceAtLeast(0) }
                ?: 0
            val promptTokensTotal = maxOf(
                completed.usage?.promptTokens?.coerceAtLeast(0) ?: 0,
                completed.diagnostics?.promptTokensTotal?.coerceAtLeast(0) ?: 0,
                cachedTokens + prefillTokens,
            )
            val decodeTokens = timings?.predictedN?.takeIf { it > 0 }
                ?: completed.usage?.completionTokens ?: 0
            val prefillMs = timings?.promptMs?.takeIf { it.isFinite() && it >= 0.0 } ?: 0.0
            val decodeMs = timings?.predictedMs?.takeIf { it.isFinite() && it >= 0.0 } ?: 0.0
            val visionMs = timings?.visionEncodeMs?.takeIf { it.isFinite() && it > 0.0 }
            val usageTotalTokens = completed.usage?.totalTokens ?: 0
            val totalContextTokens = maxOf(usageTotalTokens, promptTokensTotal + decodeTokens)
            val truncationReason = classifyTruncationReason(
                finishReason = completed.finishReason,
                prefillTokens = prefillTokens,
                decodeTokens = decodeTokens,
                usageTotalTokens = usageTotalTokens,
                requestedMaxTokens = requestedMaxTokens,
                contextLimit = contextLimit,
            )
            return TurnPerformanceMetrics(
                prefillMs = prefillMs,
                prefillTokens = prefillTokens,
                decodeMs = decodeMs,
                decodeTokens = decodeTokens,
                visionEncodeMs = visionMs,
                truncationReason = truncationReason,
                totalContextTokens = totalContextTokens,
                contextLimit = contextLimit,
                cachedTokens = cachedTokens,
                promptTokensTotal = promptTokensTotal,
                diagnostics = completed.diagnostics,
            )
        }

        fun splitThinkBlock(raw: String): Pair<String, String> {
            val reply = AssistantReply.parse(raw)
            return reply.thinking.orEmpty() to reply.answer
        }

        fun stripThinkBlock(raw: String): String = splitThinkBlock(raw).second

        fun detectImageMimeType(bytes: ByteArray): String {
            if (bytes.size >= 8 &&
                bytes[0] == 0x89.toByte() &&
                bytes[1] == 0x50.toByte() &&
                bytes[2] == 0x4E.toByte() &&
                bytes[3] == 0x47.toByte()
            ) {
                return "image/png"
            }
            if (bytes.size >= 12 &&
                bytes[0] == 0x52.toByte() &&
                bytes[1] == 0x49.toByte() &&
                bytes[2] == 0x46.toByte() &&
                bytes[3] == 0x46.toByte() &&
                bytes[8] == 0x57.toByte() &&
                bytes[9] == 0x45.toByte() &&
                bytes[10] == 0x42.toByte() &&
                bytes[11] == 0x50.toByte()
            ) {
                return "image/webp"
            }
            if (bytes.size >= 6 &&
                bytes[0] == 0x47.toByte() &&
                bytes[1] == 0x49.toByte() &&
                bytes[2] == 0x46.toByte()
            ) {
                return "image/gif"
            }
            return "image/jpeg"
        }

        fun encodeImageDataUri(bytes: ByteArray): String =
            "data:${detectImageMimeType(bytes)};base64,${encodeBase64(bytes)}"

        /** Pure RFC-4648 base64 encoder safe on minSdk 24 and pure JVM tests. */
        internal fun encodeBase64(bytes: ByteArray): String {
            if (bytes.isEmpty()) return ""
            val out = StringBuilder(((bytes.size + 2) / 3) * 4)
            var i = 0
            while (i < bytes.size) {
                val b0 = bytes[i].toInt() and 0xFF
                val hasB1 = i + 1 < bytes.size
                val hasB2 = i + 2 < bytes.size
                val b1 = if (hasB1) bytes[i + 1].toInt() and 0xFF else 0
                val b2 = if (hasB2) bytes[i + 2].toInt() and 0xFF else 0
                val triple = (b0 shl 16) or (b1 shl 8) or b2
                out.append(BASE64_ALPHABET[(triple ushr 18) and 0x3F])
                out.append(BASE64_ALPHABET[(triple ushr 12) and 0x3F])
                out.append(if (hasB1) BASE64_ALPHABET[(triple ushr 6) and 0x3F] else '=')
                out.append(if (hasB2) BASE64_ALPHABET[triple and 0x3F] else '=')
                i += 3
            }
            return out.toString()
        }

        private fun buildPromptArgumentsJson(prompt: String): String =
            "{\"prompt\":${LocalApiSnippetBuilder.jsonString(prompt)}}"
    }
}
