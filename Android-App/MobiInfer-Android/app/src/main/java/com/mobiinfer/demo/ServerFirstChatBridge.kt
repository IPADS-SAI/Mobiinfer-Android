package com.mobiinfer.demo

import com.mobiinfer.demo.diagnostics.ServerRequestDiagnostics
import com.mobiinfer.demo.imagegen.ImageTool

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
    private val pendingImageDataUris: MutableList<String> = mutableListOf()
    private var nextToolCallSeq: Int = 1
    private var activeToolTurnStartIndex: Int? = null
    @Volatile
    private var historyGeneration: Long = 0L

    fun currentHistoryGeneration(): Long = historyGeneration

    /**
     * Pure JVM-testable state machine coordinating bridge-to-native history sync
     * across Server-First, Legacy MoE JNI, and Dense JNI paths.
     *
     * Invariants:
     * - In-progress Legacy JNI tool rounds keep [nativeInSyncWithBridge] = `true`
     *   so multi-round tool loops never call `MoeRuntime::restore()` mid-loop
     *   (which would wipe KV cache and replay incomplete `role:"tool"` turns).
     * - Once a tool loop finishes and collapses in [ServerFirstChatBridge],
     *   [onToolLoopFinalized] raises [pendingToolLoopReconcile] so the next user
     *   turn on EITHER embedded-server JNI OR Dense JNI (`usesEmbeddedServer == false`)
     *   restores the clean collapsed history (or clears native state on rollback),
     *   purging transient `<tool_response>` / `<untrusted_data>` payloads.
     */
    internal class NativeHistorySyncState {
        @Volatile
        var nativeInSyncWithBridge: Boolean = true
            private set

        @Volatile
        var pendingToolLoopReconcile: Boolean = false
            private set

        fun markClean() {
            nativeInSyncWithBridge = true
            pendingToolLoopReconcile = false
        }

        fun onServerFirstTurnCommitted() {
            nativeInSyncWithBridge = false
        }

        fun onLegacyJniTurnCommitted() {
            nativeInSyncWithBridge = true
        }

        fun onToolLoopFinalized(reconciled: Boolean) {
            if (!reconciled) return
            nativeInSyncWithBridge = false
            pendingToolLoopReconcile = true
        }

        fun needsSyncBeforeJniUserTurn(
            usesEmbeddedServer: Boolean,
            hasCommittedTurns: Boolean,
        ): Boolean {
            if (pendingToolLoopReconcile) return true
            return usesEmbeddedServer && !nativeInSyncWithBridge && hasCommittedTurns
        }

        fun needsSyncBeforeJniToolTurn(
            usesEmbeddedServer: Boolean,
            hasCommittedTurns: Boolean,
        ): Boolean {
            return usesEmbeddedServer && !nativeInSyncWithBridge && hasCommittedTurns
        }

        fun needsSyncBeforeVideoPrefill(
            usesEmbeddedServer: Boolean,
            hasCommittedTurns: Boolean,
        ): Boolean {
            if (pendingToolLoopReconcile) return true
            return usesEmbeddedServer && !nativeInSyncWithBridge && hasCommittedTurns
        }

        fun onNativeSyncSucceeded() {
            nativeInSyncWithBridge = true
            pendingToolLoopReconcile = false
        }
    }

    /**
     * Thread-safe transient thinking-mode override shared by both Server-First
     * HTTP requests and native JNI calls (e.g., [BenchmarkRunner] disabling
     * thinking temporarily without mutating persisted SharedPreferences).
     */
    internal class ThinkingModeState {
        @Volatile
        private var transientOverride: Boolean? = null

        fun effective(persistedThinking: Boolean): Boolean =
            transientOverride ?: persistedThinking

        fun setTransient(enable: Boolean): Boolean {
            transientOverride = enable
            return enable
        }

        fun clearTransient(persistedThinking: Boolean): Boolean {
            transientOverride = null
            return persistedThinking
        }

        fun onPersistedChanged(enable: Boolean): Boolean {
            transientOverride = null
            return enable
        }

        fun resetTransient() {
            transientOverride = null
        }

        fun hasTransientOverride(): Boolean = transientOverride != null
    }

    /** Single tool result fed back into [buildToolResultTurnRequest]. */
    data class ToolResultEntry(
        val callId: String,
        val toolName: String,
        val argumentsJson: String = "{}",
        val content: String,
        val isError: Boolean = false,
    )

    /** Prepared tool-result follow-up request and messages for [commitToolResultTurn]. */
    data class PreparedToolResultTurn(
        val request: LocalServerChatClient.ChatCompletionRequest,
        val normalizedPrecedingAssistant: LocalServerChatClient.ChatMessage.Assistant?,
        val toolMessages: List<LocalServerChatClient.ChatMessage.Tool>,
        val forceFinalSynthesis: Boolean,
    )

    /** Multimodal history snapshot structured for native `restoreHistory(...)`. */
    class NativeHistorySyncSnapshot(
        val roles: Array<String>,
        val texts: Array<String>,
        val imageCounts: IntArray,
        val images: Array<ByteArray>,
        val skippedImageCount: Int = 0,
    )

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

    fun hasCommittedTurns(): Boolean = history.isNotEmpty()

    fun hasAnyImagesInConversation(): Boolean =
        pendingImageDataUris.isNotEmpty() ||
            history.any { it is LocalServerChatClient.ChatMessage.User && it.imageDataUris.isNotEmpty() }

    fun reset(clearSystemPrompt: Boolean = true, clearToolSchemas: Boolean = false) {
        if (clearSystemPrompt) systemPrompt = null
        if (clearToolSchemas) toolSchemasJson = null
        history.clear()
        pendingImageDataUris.clear()
        activeToolTurnStartIndex = null
        historyGeneration++
    }

    internal fun historySnapshot(): List<LocalServerChatClient.ChatMessage> = history.toList()

    /**
     * Restores a saved conversation into the bridge's deterministic message list.
     * Assistant `<think>...</think>` blocks are stripped to match `MoeRuntime::restore()`.
     */
    fun restoreTurns(turns: List<Pair<ChatHistoryTurn, List<ByteArray>>>) {
        history.clear()
        pendingImageDataUris.clear()
        activeToolTurnStartIndex = null
        historyGeneration++
        for ((turn, images) in turns) {
            when (turn.role) {
                "system" -> setSystemPrompt(turn.text)
                "user" -> {
                    val uris = images.map { encodeImageDataUri(it) }
                    history.add(LocalServerChatClient.ChatMessage.User(turn.text, uris))
                }
                "assistant" -> {
                    val clean = stripThinkBlock(turn.text)
                    history.add(LocalServerChatClient.ChatMessage.Assistant(content = clean))
                }
            }
        }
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
    }

    /**
     * Snapshots committed turns (system + history, INCLUDING decoded image payloads
     * and exact per-turn image counts) for syncing back into native `restoreHistory`
     * when a turn falls back to JNI or enters native video prefill.
     *
     * Memory & exception safety:
     * - Enforces both a per-image cap ([maxImageBytes]) and a cumulative cap
     *   ([maxTotalImageBytes]) before allocating decoded byte arrays, prioritizing
     *   the most recent images if a long history exceeds the cumulative budget.
     * - Corrupt/oversized/OOM images are isolated and skipped while keeping
     *   `imageCounts.sum() == images.size` strictly invariant.
     */
    fun snapshotTurnsForNativeSync(
        maxImageBytes: Int = DEFAULT_MAX_NATIVE_SYNC_IMAGE_BYTES,
        maxTotalImageBytes: Long = DEFAULT_MAX_NATIVE_SYNC_TOTAL_IMAGE_BYTES,
    ): NativeHistorySyncSnapshot {
        data class RawSyncTurn(
            val role: String,
            val text: String,
            val imageDataUris: List<String> = emptyList(),
        )

        val rawTurns = ArrayList<RawSyncTurn>(history.size + 1)
        systemPrompt?.let { rawTurns.add(RawSyncTurn("system", it)) }
        for (msg in history) {
            when (msg) {
                is LocalServerChatClient.ChatMessage.System ->
                    rawTurns.add(RawSyncTurn("system", msg.content))
                is LocalServerChatClient.ChatMessage.User ->
                    rawTurns.add(RawSyncTurn("user", msg.text, msg.imageDataUris))
                is LocalServerChatClient.ChatMessage.Assistant -> {
                    val parts = ArrayList<String>(1 + msg.toolCalls.size)
                    msg.content?.takeIf { it.isNotEmpty() }?.let { parts.add(it) }
                    for (tc in msg.toolCalls) {
                        parts.add(formatToolCallTag(tc))
                    }
                    val text = parts.joinToString("\n")
                    if (text.isNotEmpty()) {
                        rawTurns.add(RawSyncTurn("assistant", text))
                    }
                }
                is LocalServerChatClient.ChatMessage.Tool -> {
                    if (msg.content.isNotEmpty()) {
                        rawTurns.add(RawSyncTurn("tool", msg.content))
                    }
                }
            }
        }

        if (rawTurns.isEmpty()) {
            return NativeHistorySyncSnapshot(
                roles = emptyArray(),
                texts = emptyArray(),
                imageCounts = IntArray(0),
                images = emptyArray(),
                skippedImageCount = 0,
            )
        }

        // Pass 1 (zero allocation): select images fitting within per-image and
        // cumulative budgets, prioritizing the newest turns/images first.
        val effectivePerImageCap = maxImageBytes.coerceAtLeast(0)
        var remainingTotalBudget = maxTotalImageBytes.coerceAtLeast(0L)
        val selectedKeys = HashSet<Long>()
        var skippedImages = 0
        for (turnIdx in rawTurns.lastIndex downTo 0) {
            val uris = rawTurns[turnIdx].imageDataUris
            for (imgIdx in uris.lastIndex downTo 0) {
                val estBytes = estimateImageDataUriDecodedBytes(uris[imgIdx])
                if (estBytes == null ||
                    estBytes <= 0 ||
                    estBytes > effectivePerImageCap ||
                    estBytes.toLong() > remainingTotalBudget
                ) {
                    skippedImages++
                } else {
                    selectedKeys.add(packTurnImageKey(turnIdx, imgIdx))
                    remainingTotalBudget -= estBytes.toLong()
                }
            }
        }

        // Pass 2 (chronological order): materialize selected images with strict
        // OOM and malformed-payload isolation.
        val roles = Array(rawTurns.size) { "" }
        val texts = Array(rawTurns.size) { "" }
        val counts = IntArray(rawTurns.size)
        val images = ArrayList<ByteArray>(selectedKeys.size)
        var oomReached = false
        for (turnIdx in rawTurns.indices) {
            val turn = rawTurns[turnIdx]
            roles[turnIdx] = turn.role
            texts[turnIdx] = turn.text
            var attached = 0
            for (imgIdx in turn.imageDataUris.indices) {
                if (!selectedKeys.contains(packTurnImageKey(turnIdx, imgIdx))) {
                    continue
                }
                if (oomReached) {
                    skippedImages++
                    continue
                }
                val decoded = try {
                    decodeImageDataUri(turn.imageDataUris[imgIdx], maxBytes = effectivePerImageCap)
                } catch (_: OutOfMemoryError) {
                    oomReached = true
                    null
                } catch (_: IllegalArgumentException) {
                    null
                }
                if (decoded != null) {
                    images.add(decoded)
                    attached++
                } else {
                    skippedImages++
                }
            }
            counts[turnIdx] = attached
        }

        return NativeHistorySyncSnapshot(
            roles = roles,
            texts = texts,
            imageCounts = counts,
            images = images.toTypedArray(),
            skippedImageCount = skippedImages,
        )
    }

    /**
     * Snapshots committed text turns (system + history) for callers that only
     * inspect roles and texts. Native fallback sync should prefer
     * [snapshotTurnsForNativeSync] so visual history is preserved.
     */
    fun snapshotTextTurnsForNativeSync(): List<Pair<String, String>> {
        val snap = snapshotTurnsForNativeSync(maxImageBytes = 0, maxTotalImageBytes = 0L)
        return List(snap.roles.size) { idx -> snap.roles[idx] to snap.texts[idx] }
    }

    /**
     * Builds the deterministic [LocalServerChatClient.ChatCompletionRequest] for the
     * next user turn without mutating [history] until [commitTurn] is called.
     */
    fun buildTurnRequest(
        modelId: String,
        userText: String,
        maxTokens: Int,
        enableThinking: Boolean,
        temperature: Float,
        consumePendingImages: Boolean = true,
    ): Pair<LocalServerChatClient.ChatCompletionRequest, LocalServerChatClient.ChatMessage.User> {
        // Guard against an unfinalized tool loop leaking intermediate tool traces
        // into the next user turn's history.
        if (activeToolTurnStartIndex != null) {
            val lastAssistantText = (history.lastOrNull() as? LocalServerChatClient.ChatMessage.Assistant)?.content
            finalizeToolLoopTurn(lastAssistantText)
        }
        val images = if (consumePendingImages) {
            val copy = pendingImageDataUris.toList()
            pendingImageDataUris.clear()
            copy
        } else {
            pendingImageDataUris.toList()
        }
        val userMessage = LocalServerChatClient.ChatMessage.User(
            text = userText,
            imageDataUris = images,
        )
        val allMessages = ArrayList<LocalServerChatClient.ChatMessage>(history.size + 2)
        systemPrompt?.let { allMessages.add(LocalServerChatClient.ChatMessage.System(it)) }
        allMessages.addAll(history)
        allMessages.add(userMessage)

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
     * Builds a structured OpenAI follow-up request injecting tool execution results
     * strictly as `role: "tool"` messages (NEVER `role: "user"`), and setting
     * `tool_choice: "none"` whenever [forceFinalSynthesis] is `true`.
     *
     * Does not mutate [history] until [commitToolResultTurn] is called.
     */
    fun buildToolResultTurnRequest(
        modelId: String,
        toolResults: List<ToolResultEntry>,
        maxTokens: Int,
        enableThinking: Boolean,
        temperature: Float,
        forceFinalSynthesis: Boolean,
    ): PreparedToolResultTurn {
        require(toolResults.isNotEmpty()) { "Tool results must not be empty" }

        val lastAssistant = history.lastOrNull() as? LocalServerChatClient.ChatMessage.Assistant
        val normalizedPrecedingAssistant: LocalServerChatClient.ChatMessage.Assistant?
        val resolvedIds = ArrayList<String>(toolResults.size)

        if (lastAssistant != null && lastAssistant.toolCalls.isNotEmpty()) {
            // Preserve the exact existing Assistant(tool_calls) message in history for
            // 100% KV prefix reuse, matching each result 1-to-1 to its tool_call_id.
            val usedIndices = BooleanArray(lastAssistant.toolCalls.size)
            for (entry in toolResults) {
                var matchedIdx = lastAssistant.toolCalls.indexOfFirst { tc ->
                    tc.id == entry.callId
                }.takeIf { it >= 0 && !usedIndices[it] } ?: -1
                if (matchedIdx < 0) {
                    matchedIdx = lastAssistant.toolCalls.indices.firstOrNull { i ->
                        !usedIndices[i] && lastAssistant.toolCalls[i].name.equals(entry.toolName, ignoreCase = true)
                    } ?: -1
                }
                if (matchedIdx >= 0) {
                    usedIndices[matchedIdx] = true
                    resolvedIds.add(lastAssistant.toolCalls[matchedIdx].id)
                } else {
                    resolvedIds.add(entry.callId.ifBlank { "call_tool_${nextToolCallSeq++}" })
                }
            }
            normalizedPrecedingAssistant = null
        } else {
            // Model emitted inline `<tool_call>` markup in text rather than structured
            // `delta.tool_calls`; normalize the preceding assistant turn to OpenAI
            // `tool_calls` shape so every `role: "tool"` message has a matching call ID.
            val synthesizedCalls = ArrayList<LocalServerChatClient.ToolCall>(toolResults.size)
            for (entry in toolResults) {
                val callId = entry.callId.ifBlank { "call_tool_${nextToolCallSeq++}" }
                resolvedIds.add(callId)
                synthesizedCalls.add(
                    LocalServerChatClient.ToolCall(
                        id = callId,
                        name = entry.toolName,
                        arguments = entry.argumentsJson.ifBlank { "{}" },
                    )
                )
            }
            val visiblePrefix = lastAssistant?.content
                ?.let { ImageTool.strip(it) }
                ?.takeIf { it.isNotBlank() }
            normalizedPrecedingAssistant = LocalServerChatClient.ChatMessage.Assistant(
                content = visiblePrefix,
                toolCalls = synthesizedCalls,
            )
        }

        val toolMessages = toolResults.mapIndexed { idx, entry ->
            val isLast = idx == toolResults.lastIndex
            LocalServerChatClient.ChatMessage.Tool(
                toolCallId = resolvedIds[idx],
                name = entry.toolName,
                content = formatToolRoleContent(entry, appendForceFinalNotice = forceFinalSynthesis && isLast),
            )
        }

        val allMessages = ArrayList<LocalServerChatClient.ChatMessage>(history.size + toolMessages.size + 2)
        systemPrompt?.let { allMessages.add(LocalServerChatClient.ChatMessage.System(it)) }
        if (normalizedPrecedingAssistant != null && lastAssistant != null) {
            for (i in 0 until history.lastIndex) {
                allMessages.add(history[i])
            }
            allMessages.add(normalizedPrecedingAssistant)
        } else {
            allMessages.addAll(history)
            if (normalizedPrecedingAssistant != null) {
                allMessages.add(normalizedPrecedingAssistant)
            }
        }
        allMessages.addAll(toolMessages)

        val request = LocalServerChatClient.ChatCompletionRequest(
            model = modelId,
            messages = allMessages,
            maxTokens = maxTokens.takeIf { it > 0 },
            enableThinking = enableThinking,
            toolsRawJson = toolSchemasJson,
            toolChoice = if (forceFinalSynthesis) LocalServerChatClient.TOOL_CHOICE_NONE else null,
            sampling = buildSamplingOptions(temperature),
            includeUsage = true,
            mobiProgress = true,
        )
        return PreparedToolResultTurn(
            request = request,
            normalizedPrecedingAssistant = normalizedPrecedingAssistant,
            toolMessages = toolMessages,
            forceFinalSynthesis = forceFinalSynthesis,
        )
    }

    /**
     * Commits one completed (or partially-streamed) tool-result round into the
     * active tool exchange in [history]. Intermediate tool messages remain in
     * [history] while the multi-round loop continues for KV prefix reuse, and are
     * collapsed cleanly to `(User, Final Assistant)` by [finalizeToolLoopTurn].
     */
    fun commitToolResultTurn(
        prepared: PreparedToolResultTurn,
        assistantContent: String,
        toolCalls: List<LocalServerChatClient.ToolCall> = emptyList(),
    ) {
        if (activeToolTurnStartIndex == null) {
            val initiatingUserIdx = history.indexOfLast { it is LocalServerChatClient.ChatMessage.User }
            activeToolTurnStartIndex = if (initiatingUserIdx >= 0) initiatingUserIdx else 0
        }
        if (prepared.normalizedPrecedingAssistant != null) {
            if (history.lastOrNull() is LocalServerChatClient.ChatMessage.Assistant) {
                history[history.lastIndex] = prepared.normalizedPrecedingAssistant
            } else {
                history.add(prepared.normalizedPrecedingAssistant)
            }
        }
        history.addAll(prepared.toolMessages)
        val cleanContent = stripThinkBlock(assistantContent)
        if (cleanContent.isNotEmpty() || toolCalls.isNotEmpty()) {
            history.add(
                LocalServerChatClient.ChatMessage.Assistant(
                    content = cleanContent.ifEmpty { if (toolCalls.isEmpty()) "" else null },
                    toolCalls = toolCalls,
                )
            )
        }
    }

    /**
     * Reconciles in-memory [history] with [ConversationStore] once an agent tool
     * loop completes, hits a cap, fails, or is cancelled: replaces all transient
     * intermediate `Assistant(tool_calls)` / `Tool` turns since the initiating
     * user prompt with a single cleaned `Assistant` reply (or removes the
     * orphaned user turn if no visible non-thinking reply was produced).
     *
     * When [expectedGeneration] is provided and no longer matches
     * [currentHistoryGeneration] (e.g. the user switched chats or started a new
     * turn before this `finally` ran), returns `false` without mutating [history].
     *
     * @return `true` if an active/pending tool turn was reconciled, `false` on no-op.
     */
    fun finalizeToolLoopTurn(
        finalAssistantText: String?,
        expectedGeneration: Long? = null,
    ): Boolean {
        if (expectedGeneration != null && expectedGeneration != historyGeneration) {
            return false
        }
        val explicitStart = activeToolTurnStartIndex
        val userIdx = if (explicitStart != null) {
            explicitStart
        } else {
            val lastAsst = history.lastOrNull() as? LocalServerChatClient.ChatMessage.Assistant
            val hasPendingToolCall = lastAsst != null && (
                lastAsst.toolCalls.isNotEmpty() ||
                    lastAsst.content?.contains(ImageTool.OPEN) == true
                )
            if (!hasPendingToolCall) {
                return false
            }
            history.indexOfLast { it is LocalServerChatClient.ChatMessage.User }
        }
        activeToolTurnStartIndex = null
        if (userIdx !in history.indices) return false
        if (history[userIdx] !is LocalServerChatClient.ChatMessage.User) return false

        val cleanFinal = finalAssistantText
            ?.let { ImageTool.strip(stripThinkBlock(it)) }
            ?.trim()
            .orEmpty()

        while (history.size > userIdx + 1) {
            history.removeAt(history.lastIndex)
        }
        if (cleanFinal.isNotEmpty()) {
            history.add(LocalServerChatClient.ChatMessage.Assistant(content = cleanFinal))
        } else {
            history.removeAt(userIdx)
        }
        return true
    }

    /**
     * Commits a finished (or partially-streamed) turn into [history].
     * If [assistantContent] is blank and [toolCalls] is empty (e.g. cancelled before
     * any token arrived), neither the user nor assistant message is committed so
     * message roles remain strictly alternating.
     */
    fun commitTurn(
        userMessage: LocalServerChatClient.ChatMessage.User,
        assistantContent: String,
        toolCalls: List<LocalServerChatClient.ToolCall> = emptyList(),
    ) {
        val cleanContent = stripThinkBlock(assistantContent)
        if (cleanContent.isEmpty() && toolCalls.isEmpty()) {
            return
        }
        history.add(userMessage)
        history.add(
            LocalServerChatClient.ChatMessage.Assistant(
                content = cleanContent.ifEmpty { if (toolCalls.isEmpty()) "" else null },
                toolCalls = toolCalls,
            )
        )
        historyGeneration++
    }

    /**
     * Stateful per-turn chunk formatter translating SSE deltas into the exact
     * `<think>\n...\n</think>\n` stream format produced by `MoeRuntime::next()`.
     */
    class StreamChunkFormatter {
        private var reasoningStarted = false
        private var reasoningClosed = false
        private val rawContent = StringBuilder()

        fun onReasoningDelta(delta: String): String {
            if (delta.isEmpty()) return ""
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
            if (toolCalls.isNotEmpty() && !rawContent.contains(ImageTool.OPEN)) {
                for (tc in toolCalls) {
                    if (sb.isNotEmpty() && sb.last() != '\n') sb.append('\n')
                    sb.append(formatToolCallTag(tc))
                }
            }
            return sb.toString()
        }

        fun accumulatedContent(): String = rawContent.toString()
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
        private val BASE64_DECODE_TABLE = IntArray(128) { -1 }.apply {
            for (i in BASE64_ALPHABET.indices) {
                this[BASE64_ALPHABET[i].code] = i
            }
        }
        internal const val DEFAULT_MAX_NATIVE_SYNC_IMAGE_BYTES = LlamaEngine.MAX_URI_READ_BYTES
        internal const val DEFAULT_MAX_NATIVE_SYNC_TOTAL_IMAGE_BYTES = 64L * 1024L * 1024L
        internal const val FORCE_FINAL_SYNTHESIS_TOOL_NOTICE =
            "[Tool limit reached. Do not call any more tools. Provide your final answer now based on the tool results above.]"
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
         * Failed turns are persisted only when they contain a visible answer and
         * did not fail because the context window was exhausted. The visible
         * bubble is authoritative because the raw response may contain a tool
         * call or hidden thinking that the UI and bridge already removed.
         */
        fun shouldExcludeUserFromFailedTurn(visibleReply: String, error: Throwable): Boolean =
            AssistantReply.parse(visibleReply).answer.isBlank() || isContextOverflowError(error)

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
         * `<tool_call>{"name":...,"arguments":...,"id":...}</tool_call>` tag
         * consumed by [ImageTool] and [com.mobiinfer.demo.tools.AgentToolsProtocol].
         */
        fun formatToolCallTag(tc: LocalServerChatClient.ToolCall): String {
            val trimmedArgs = tc.arguments.trim()
            val argsFragment = if (trimmedArgs.startsWith("{") && trimmedArgs.endsWith("}")) {
                trimmedArgs
            } else {
                LocalApiSnippetBuilder.jsonString(trimmedArgs)
            }
            val idSuffix = if (tc.id.isNotBlank()) {
                ",\"id\":${LocalApiSnippetBuilder.jsonString(tc.id)}"
            } else {
                ""
            }
            return "${ImageTool.OPEN}{\"name\":${LocalApiSnippetBuilder.jsonString(tc.name)},\"arguments\":$argsFragment$idSuffix}${ImageTool.CLOSE}"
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

        fun stripThinkBlock(raw: String): String = AssistantReply.parse(raw).answer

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

        /**
         * Extracts the raw base64 payload from a `data:image/...;base64,...`
         * RFC-2397 data URI, or returns `null` if [uri] is not a valid
         * base64-encoded image data URI.
         */
        private fun extractImageDataUriBase64(uri: String): String? {
            if (!uri.startsWith("data:image/", ignoreCase = true)) return null
            val markerIdx = uri.indexOf(";base64,", startIndex = "data:image/".length, ignoreCase = true)
            if (markerIdx < 0) return null
            val payloadStart = markerIdx + ";base64,".length
            if (payloadStart >= uri.length) return null
            return uri.substring(payloadStart)
        }

        /**
         * Validates RFC-4648 base64 syntax and computes the exact decoded byte
         * size of a `data:image/...;base64,...` URI without allocating any byte
         * array. Returns `null` if malformed so invalid URIs never deduct budget
         * from earlier valid images during Pass 1 selection.
         */
        internal fun estimateImageDataUriDecodedBytes(uri: String): Int? {
            val b64 = extractImageDataUriBase64(uri) ?: return null
            val len = b64.length
            if (len < 4 || (len and 3) != 0) return null
            val pad1 = b64[len - 1] == '='
            val pad2 = b64[len - 2] == '='
            if (pad2 && !pad1) return null
            val padding = if (pad2) 2 else if (pad1) 1 else 0
            val decodedLong = (len.toLong() / 4L) * 3L - padding
            if (decodedLong <= 0L || decodedLong > Int.MAX_VALUE.toLong()) return null

            val dataEnd = len - padding
            for (i in 0 until dataEnd) {
                val code = b64[i].code
                if (code >= 128 || BASE64_DECODE_TABLE[code] < 0) return null
            }
            return decodedLong.toInt()
        }

        /**
         * Decodes a `data:image/...;base64,...` URI back into raw image bytes while
         * strictly enforcing [maxBytes] BEFORE allocation. Returns `null` on malformed
         * or oversized input without throwing.
         */
        fun decodeImageDataUri(
            uri: String,
            maxBytes: Int = DEFAULT_MAX_NATIVE_SYNC_IMAGE_BYTES,
        ): ByteArray? {
            val b64 = extractImageDataUriBase64(uri) ?: return null
            return decodeBase64(b64, maxBytes = maxBytes)
        }

        /**
         * Pure RFC-4648 base64 decoder safe on minSdk 24 and pure JVM tests.
         * Checks decoded size against [maxBytes] before allocation and returns
         * `null` on malformed input or invalid padding.
         */
        internal fun decodeBase64(
            b64: String,
            maxBytes: Int = DEFAULT_MAX_NATIVE_SYNC_IMAGE_BYTES,
        ): ByteArray? {
            if (b64.isEmpty()) return ByteArray(0)
            val len = b64.length
            if ((len and 3) != 0 || maxBytes < 0) return null
            val pad1 = b64[len - 1] == '='
            val pad2 = b64[len - 2] == '='
            if (pad2 && !pad1) return null
            val padding = if (pad2) 2 else if (pad1) 1 else 0
            val decodedLong = (len.toLong() / 4L) * 3L - padding
            if (decodedLong < 0L || decodedLong > maxBytes.toLong()) return null

            val out = ByteArray(decodedLong.toInt())
            var inPos = 0
            var outPos = 0
            while (inPos < len) {
                val c0 = b64[inPos].code
                val c1 = b64[inPos + 1].code
                val c2 = b64[inPos + 2].code
                val c3 = b64[inPos + 3].code
                val isLastQuartet = inPos + 4 == len
                if (c0 >= 128 || c1 >= 128 || c2 >= 128 || c3 >= 128) return null
                val v0 = BASE64_DECODE_TABLE[c0]
                val v1 = BASE64_DECODE_TABLE[c1]
                if (v0 < 0 || v1 < 0) return null

                val c2IsPad = c2 == '='.code
                val c3IsPad = c3 == '='.code
                if ((c2IsPad || c3IsPad) && !isLastQuartet) return null
                if (c2IsPad && !c3IsPad) return null

                val v2 = if (c2IsPad) 0 else BASE64_DECODE_TABLE[c2]
                val v3 = if (c3IsPad) 0 else BASE64_DECODE_TABLE[c3]
                if ((!c2IsPad && v2 < 0) || (!c3IsPad && v3 < 0)) return null

                val triple = (v0 shl 18) or (v1 shl 12) or (v2 shl 6) or v3
                out[outPos++] = ((triple ushr 16) and 0xFF).toByte()
                if (!c2IsPad) {
                    out[outPos++] = ((triple ushr 8) and 0xFF).toByte()
                }
                if (!c3IsPad) {
                    out[outPos++] = (triple and 0xFF).toByte()
                }
                inPos += 4
            }
            return out
        }

        private fun packTurnImageKey(turnIdx: Int, imgIdx: Int): Long =
            (turnIdx.toLong() shl 32) or (imgIdx.toLong() and 0xFFFF_FFFFL)

        private fun formatToolRoleContent(
            entry: ToolResultEntry,
            appendForceFinalNotice: Boolean,
        ): String {
            val base = entry.content.ifBlank {
                if (entry.isError) "Tool '${entry.toolName}' failed during execution." else ""
            }
            if (!appendForceFinalNotice) return base
            return if (base.isEmpty()) {
                FORCE_FINAL_SYNTHESIS_TOOL_NOTICE
            } else {
                "$base\n\n$FORCE_FINAL_SYNTHESIS_TOOL_NOTICE"
            }
        }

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
