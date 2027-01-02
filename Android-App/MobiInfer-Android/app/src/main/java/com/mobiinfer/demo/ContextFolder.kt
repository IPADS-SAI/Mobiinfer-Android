package com.mobiinfer.demo

import com.mobiinfer.demo.tools.AgentToolsProtocol
import com.mobiinfer.demo.tools.UntrustedContentEnvelope

/**
 * Deterministic, zero-extra-model-load, two-stage context folder for multi-turn
 * mobile chat and agentic web-search / tool sessions.
 *
 * Designed specifically for hybrid GDN + M-RoPE architectures (such as Qwen3.5
 * and Qwen4) where `llama.cpp` KV context-shift is unavailable and unbounded
 * multi-turn / tool-output histories cause severe Prefill TTFT blowup and
 * `n_ctx` overflow:
 *
 * - **Stage 1 (Tool / Web-Search Observation Folding)**: Compacts older tool
 *   and web-search observations outside the most recent
 *   [ContextCompressionPolicy.recentToolTurns] tool messages into deterministic
 *   structured digests (preserving titles, URLs, key facts, and any existing
 *   `<untrusted_data source="..." nonce="...">` security envelope verbatim so
 *   prompt-injection isolation and KV prefix stability remain intact).
 * - **Stage 2 (Long-History Turn Folding)**: When estimated prompt tokens still
 *   exceed `contextSize * foldTriggerRatio`, preserves (a) the system prompt
 *   verbatim, (b) the most recent [ContextCompressionPolicy.recentTurns]
 *   complete turns verbatim, (c) any multimodal image turns (when
 *   [ContextCompressionPolicy.preserveMultimodalTurns] is true), and (d) the
 *   current user query verbatim, while folding older middle turns into a
 *   compact `[Earlier Conversation Summary]` user/assistant anchor pair.
 *
 * Security & KV-cache invariants:
 * - Never injects user or tool text into `role = "system"` (zero privilege
 *   escalation; original system prompt remains byte-identical for prefix KV
 *   caching).
 * - Preserves strict `user` / `assistant` role alternation by pairing the
 *   `[Earlier Conversation Summary]` user message with a fixed assistant
 *   acknowledgment.
 * - Neutralizes embedded chat-template / tool / envelope control tokens inside
 *   folded summaries and tool digests.
 * - Strictly monotonic: never replaces a message or history when the folded
 *   form would be larger than the original.
 * - Zero Android UI dependencies so every code path is 100% JVM unit-testable.
 */
object ContextFolder {

    const val SUMMARY_HEADER: String = "[Earlier Conversation Summary]"
    internal const val SUMMARY_ACK: String =
        "Understood. I have noted the earlier conversation summary."

    private const val MESSAGE_FRAMING_EST_TOKENS: Int = 6
    private const val IMAGE_PLACEHOLDER_EST_TOKENS: Int = 256
    private const val MIN_SUMMARY_CHAR_FLOOR: Int = 420
    private const val MAX_SEARCH_ITEMS_IN_DIGEST: Int = 5
    private const val MAX_URLS_IN_DIGEST: Int = 3
    private const val MAX_ARTIFACTS_PER_TURN: Int = 3
    private const val CURRENT_TOOL_TRUNCATION_MARKER: String = "\n… [truncated to fit context]"
    private const val MIN_CURRENT_TOOL_INNER_TOKENS: Int = 24
    private const val MIN_CURRENT_TOOL_BUDGET_TOKENS: Int = 96
    private const val HARD_SAFE_BUDGET_RATIO: Double = 0.80
    private const val FORCE_SAFE_BUDGET_RATIO: Double = 0.60
    private const val CURRENT_TOOL_OVERSIZED_RATIO: Double = 0.50
    private const val CURRENT_TOOL_MIN_SHARE_RATIO: Double = 0.35
    private const val CURRENT_TOOL_PRETRIM_SHARE_RATIO: Double = 0.40
    private const val CURRENT_TOOL_FORCE_SHARE_RATIO: Double = 0.45

    private val TOOL_RESPONSE_TAG_OPEN = AgentToolsProtocol.TOOL_RESPONSE_OPEN
    private val TOOL_RESPONSE_TAG_CLOSE = AgentToolsProtocol.TOOL_RESPONSE_CLOSE
    private val UNTRUSTED_OPEN_PREFIX = "<untrusted_data"
    private val UNTRUSTED_CLOSE_TAG = "</untrusted_data>"

    private val URL_REGEX = Regex("""https?://[^\s<>"'`)\]]+""", RegexOption.IGNORE_CASE)
    private val FILE_PATH_REGEX = Regex(
        """(?<![\w/])(?:[\w.-]+/){0,5}[\w.-]+\.(?:kt|java|cpp|cc|c|h|hpp|py|js|ts|tsx|json|xml|yaml|yml|md|txt|sh|gradle|kts|pdf|docx|csv|sql|toml|cfg|ini|log|so|gguf)\b""",
        RegexOption.IGNORE_CASE,
    )
    // Numeric unit suffixes including CJK measure/currency units via Unicode escapes
    // (\u5143=yuan, \u4E07=10k, \u4EBF=100M, \u4E2A/\u6761/\u6B21/\u500D=counters,
    // \u5929=day, \u5C0F\u65F6=hour, \u5206\u949F=minute) to satisfy i18n source guardrails.
    private val NUMBER_TOKEN_REGEX = Regex(
        """(?<![\w.])\d+(?:[.,]\d+)?(?:\s*(?:%|ms|s|us|ns|KB|MB|GB|TB|KiB|MiB|GiB|K|M|B|t/s|tok/s|Hz|MHz|GHz|px|dp|sp|°C|USD|CNY|\u5143|\u4E07|\u4EBF|\u4E2A|\u6761|\u6B21|\u500D|\u5929|\u5C0F\u65F6|\u5206\u949F))?(?![\w.])""",
        RegexOption.IGNORE_CASE,
    )
    // Bilingual conclusion cue words (ZH via Unicode escapes: conclusion, summary, suggestion, therefore, key).
    private val ZH_CONCLUSION_CUES: List<String> = listOf(
        "\u7ED3\u8BBA", // conclusion
        "\u603B\u7ED3", // summary
        "\u5EFA\u8BAE", // suggestion
        "\u56E0\u6B64", // therefore
        "\u5173\u952E", // key
    )
    private val CODE_SYMBOL_REGEX = Regex(
        """\b(?:fun|class|object|interface|struct|enum|def|function|const|val|var|type|fn|public|private|static)\s+([A-Za-z_][A-Za-z0-9_]{1,48})""",
    )
    private val SEARCH_ITEM_HEADER_REGEX = Regex("""^\s*(\d+)\.\s+(.+)$""")
    private val DOCUMENT_NAME_ATTR_REGEX = Regex("""<document\b[^>]*\bname="([^"]{1,120})"""")
    private val ATTR_REGEX = Regex("""(\w+)\s*=\s*"([^"]*)"""")

    /**
     * Logical conversation turn grouping a user prompt with its assistant
     * reply (and any interleaved tool-call / tool-response messages).
     */
    data class ConversationTurn(
        val messages: List<LocalServerChatClient.ChatMessage>,
    ) {
        val hasImages: Boolean
            get() = messages.any {
                it is LocalServerChatClient.ChatMessage.User && it.imageDataUris.isNotEmpty()
            }
    }

    /**
     * Optional hook for LLM-assisted or custom abstractive summarization of
     * folded older turns. Returning `null` or blank falls back cleanly to the
     * built-in deterministic extractive summarizer.
     */
    fun interface TurnSummarizer {
        fun summarize(foldedTurns: List<ConversationTurn>, maxChars: Int): String?
    }

    /**
     * Frozen landmark compaction checkpoint covering `history[0 until coveredHistoryCount]`.
     *
     * Kept byte-identical across subsequent turns so `llama-server` hits ~100% KV
     * prefix cache until the post-checkpoint tail grows back above the compaction
     * trigger threshold, at which point the checkpoint and aged tail are folded
     * together into a new landmark checkpoint.
     */
    data class CompactionCheckpoint(
        val coveredHistoryCount: Int,
        val summaryMessage: LocalServerChatClient.ChatMessage.User,
        val ackMessage: LocalServerChatClient.ChatMessage.Assistant,
        val preservedMultimodalMessages: List<LocalServerChatClient.ChatMessage> = emptyList(),
        val foldedTurnsTotal: Int = 0,
        val usedAbstractiveSummary: Boolean = false,
    )

    /**
     * Pre-flight plan emitted by [planLandmarkCompaction] so callers can run an
     * asynchronous local-LLM summarizer strictly before [fold] when (and only
     * when) a new landmark checkpoint is needed.
     */
    data class LandmarkPlan(
        val needsLandmarkCompaction: Boolean,
        val turnsToSummarize: List<ConversationTurn> = emptyList(),
        val maxSummaryChars: Int = 0,
        val estimatedPromptTokens: Int = 0,
        val triggerTokens: Int = 0,
    )

    /**
     * Telemetry emitted for every [fold] invocation so callers and diagnostics
     * can observe trigger status, folded turns/tools, and estimated token
     * savings without extra native calls.
     */
    data class FoldStats(
        val didFold: Boolean = false,
        val foldedToolMessages: Int = 0,
        val foldedTurns: Int = 0,
        val preservedRecentTurns: Int = 0,
        val preservedMultimodalTurns: Int = 0,
        val originalEstTokens: Int = 0,
        val foldedEstTokens: Int = 0,
        val summaryUsedAbstractiveHook: Boolean = false,
        val contextSize: Int = 0,
        val triggerTokens: Int = 0,
        val inProgress: Boolean = false,
        val reusedCheckpoint: Boolean = false,
        val landmarkCreated: Boolean = false,
        val unscaledFoldedEstTokens: Int = foldedEstTokens,
    ) {
        val savedEstTokens: Int
            get() = (originalEstTokens - foldedEstTokens).coerceAtLeast(0)

        companion object {
            val NO_OP: FoldStats = FoldStats()
        }
    }

    data class FoldResult(
        val messages: List<LocalServerChatClient.ChatMessage>,
        val stats: FoldStats,
        val checkpoint: CompactionCheckpoint? = null,
    )

    private fun clampTokenScale(scale: Float): Float =
        if (scale.isFinite()) scale.coerceIn(0.75f, 1.85f) else 1.0f

    private fun scaleTokens(rawTokens: Int, scale: Float): Int {
        if (rawTokens <= 0) return 0
        val clamped = clampTokenScale(scale)
        return if (clamped == 1.0f) rawTokens else kotlin.math.ceil(rawTokens.toDouble() * clamped.toDouble()).toInt()
    }

    private fun maxUnscaledTokensForScaledBudget(scaledBudget: Int, scale: Float): Int {
        if (scaledBudget <= 0) return 0
        val clamped = clampTokenScale(scale)
        return if (clamped == 1.0f) {
            scaledBudget
        } else {
            kotlin.math.floor(scaledBudget.toDouble() / clamped.toDouble()).toInt().coerceAtLeast(1)
        }
    }

    private fun computeHardSafeBudgetTokens(contextSize: Int, targetBudgetTokens: Int): Int =
        (contextSize.toDouble() * HARD_SAFE_BUDGET_RATIO).toInt().coerceAtLeast(targetBudgetTokens)

    private fun computeForceSafeBudgetTokens(contextSize: Int, hardSafeBudgetTokens: Int): Int =
        minOf(
            hardSafeBudgetTokens,
            (contextSize.toDouble() * FORCE_SAFE_BUDGET_RATIO).toInt().coerceAtLeast(1),
        )

    private fun isCurrentToolFollowUpBatch(messages: List<LocalServerChatClient.ChatMessage>): Boolean {
        if (messages.isEmpty()) return false
        val singleUser = messages.singleOrNull() as? LocalServerChatClient.ChatMessage.User
        if (singleUser != null) return isCurrentToolResponsePrompt(singleUser)
        return messages.all { it is LocalServerChatClient.ChatMessage.Tool }
    }

    private fun countTrimmedCurrentToolMessages(
        original: List<LocalServerChatClient.ChatMessage>,
        trimmed: List<LocalServerChatClient.ChatMessage>,
    ): Int {
        if (original === trimmed) return 0
        var count = 0
        for (i in original.indices) {
            if (i < trimmed.size && original[i] != trimmed[i]) {
                count++
            }
        }
        return count.coerceAtLeast(1)
    }

    private fun preTrimCurrentToolMessagesIfNeeded(
        currentMessages: List<LocalServerChatClient.ChatMessage>,
        stage1EstTokens: Int,
        contextSize: Int,
        triggerTokens: Int,
        hardSafeBudgetTokens: Int,
        forceSafeBudgetTokens: Int,
        tokenScaleFactor: Float,
        forceCompact: Boolean,
    ): List<LocalServerChatClient.ChatMessage> {
        if (contextSize <= 0 || !isCurrentToolFollowUpBatch(currentMessages)) {
            return currentMessages
        }
        val preTrimTrigger = if (triggerTokens > 0) minOf(triggerTokens, hardSafeBudgetTokens) else hardSafeBudgetTokens
        if (!forceCompact && (preTrimTrigger <= 0 || stage1EstTokens <= preTrimTrigger)) {
            return currentMessages
        }
        val currentToolScaled = scaleTokens(estimateMessagesTokens(currentMessages), tokenScaleFactor)
        val oversizedThreshold = (contextSize.toDouble() * CURRENT_TOOL_OVERSIZED_RATIO).toInt()
        if (!forceCompact && currentToolScaled <= oversizedThreshold) {
            return currentMessages
        }
        val otherTokens = (stage1EstTokens - currentToolScaled).coerceAtLeast(0)
        val minToolShare = (contextSize.toDouble() * CURRENT_TOOL_MIN_SHARE_RATIO)
            .toInt()
            .coerceAtLeast(MIN_CURRENT_TOOL_BUDGET_TOKENS)
        val budgetScaled = if (forceCompact) {
            val forceShareCap = (contextSize.toDouble() * CURRENT_TOOL_FORCE_SHARE_RATIO)
                .toInt()
                .coerceAtLeast(MIN_CURRENT_TOOL_BUDGET_TOKENS)
            val fitUnderForce = forceSafeBudgetTokens - otherTokens
            if (fitUnderForce >= minToolShare) {
                minOf(fitUnderForce, forceShareCap)
            } else {
                minOf(
                    forceShareCap,
                    (contextSize.toDouble() * CURRENT_TOOL_PRETRIM_SHARE_RATIO)
                        .toInt()
                        .coerceAtLeast(MIN_CURRENT_TOOL_BUDGET_TOKENS),
                )
            }
        } else {
            val fitUnderTrigger = preTrimTrigger - otherTokens
            if (fitUnderTrigger >= minToolShare) {
                fitUnderTrigger
            } else {
                (contextSize.toDouble() * CURRENT_TOOL_PRETRIM_SHARE_RATIO)
                    .toInt()
                    .coerceAtLeast(minToolShare)
            }
        }
        return trimCurrentToolMessagesToBudget(currentMessages, budgetScaled, tokenScaleFactor)
    }

    private fun estimateToolOverheadTokens(toolSchemasJson: String?): Int =
        if (toolSchemasJson.isNullOrBlank()) {
            0
        } else {
            estimateMessageTokens(LocalServerChatClient.ChatMessage.System(toolSchemasJson)) + 24
        }

    private fun assembleWithCheckpoint(
        cleanSystem: String?,
        checkpoint: CompactionCheckpoint,
        tailMessages: List<LocalServerChatClient.ChatMessage>,
        currentMessages: List<LocalServerChatClient.ChatMessage>,
    ): List<LocalServerChatClient.ChatMessage> {
        val out = ArrayList<LocalServerChatClient.ChatMessage>(
            3 + checkpoint.preservedMultimodalMessages.size + tailMessages.size + currentMessages.size,
        )
        if (cleanSystem != null) out.add(LocalServerChatClient.ChatMessage.System(cleanSystem))
        out.add(checkpoint.summaryMessage)
        out.add(checkpoint.ackMessage)
        out.addAll(checkpoint.preservedMultimodalMessages)
        out.addAll(tailMessages)
        out.addAll(currentMessages)
        return out
    }

    /**
     * Checks in `< 1 ms` whether this turn will trigger a brand-new Stage-2
     * landmark compaction (as opposed to no-op, frozen checkpoint reuse, or
     * Stage-1 micro-compact only), returning the exact turns and character cap
     * needed for an optional asynchronous abstractive summarizer.
     */
    fun planLandmarkCompaction(
        systemPrompt: String?,
        history: List<LocalServerChatClient.ChatMessage>,
        currentUserMessage: LocalServerChatClient.ChatMessage.User,
        contextSize: Int,
        policy: ContextCompressionPolicy = ContextCompressionPolicy.DEFAULT,
        toolSchemasJson: String? = null,
        existingCheckpoint: CompactionCheckpoint? = null,
        tokenScaleFactor: Float = 1.0f,
        forceCompact: Boolean = false,
    ): LandmarkPlan = planLandmarkCompaction(
        systemPrompt = systemPrompt,
        history = history,
        currentMessages = listOf(currentUserMessage),
        contextSize = contextSize,
        policy = policy,
        toolSchemasJson = toolSchemasJson,
        existingCheckpoint = existingCheckpoint,
        tokenScaleFactor = tokenScaleFactor,
        forceCompact = forceCompact,
    )

    fun planLandmarkCompaction(
        systemPrompt: String?,
        history: List<LocalServerChatClient.ChatMessage>,
        currentMessages: List<LocalServerChatClient.ChatMessage>,
        contextSize: Int,
        policy: ContextCompressionPolicy = ContextCompressionPolicy.DEFAULT,
        toolSchemasJson: String? = null,
        existingCheckpoint: CompactionCheckpoint? = null,
        tokenScaleFactor: Float = 1.0f,
        forceCompact: Boolean = false,
    ): LandmarkPlan {
        if (!policy.enabled || history.isEmpty() || contextSize <= 0) {
            return LandmarkPlan(needsLandmarkCompaction = false)
        }
        val cleanSystem = systemPrompt?.takeIf { it.isNotBlank() }
        val toolOverheadTokens = estimateToolOverheadTokens(toolSchemasJson)
        val triggerTokens = policy.foldTriggerTokens(contextSize)
        val validCheckpoint = existingCheckpoint?.takeIf { it.coveredHistoryCount in 1..history.size }

        val activeHistory = if (validCheckpoint != null) {
            history.subList(validCheckpoint.coveredHistoryCount, history.size)
        } else {
            history
        }
        val stage1 = foldOlderToolObservations(activeHistory, policy)
        val stage1Messages = if (validCheckpoint != null) {
            assembleWithCheckpoint(cleanSystem, validCheckpoint, stage1.messages, currentMessages)
        } else {
            assembleMessages(cleanSystem, stage1.messages, currentMessages)
        }
        val stage1EstTokens = scaleTokens(estimateMessagesTokens(stage1Messages) + toolOverheadTokens, tokenScaleFactor)

        val targetBudgetTokens = policy.targetBudgetTokens(contextSize)
        val hardSafeBudgetTokens = computeHardSafeBudgetTokens(contextSize, targetBudgetTokens)
        val forceSafeBudgetTokens = computeForceSafeBudgetTokens(contextSize, hardSafeBudgetTokens)
        val effectiveSafeBudgetTokens = if (forceCompact) forceSafeBudgetTokens else hardSafeBudgetTokens

        // Mirror fold()'s smart ordering: when an oversized current tool response
        // alone drives the overflow on a short conversation, budget-trimming it first
        // avoids running LocalLlmContextSummarizer and evicting slot 0's KV cache.
        val effectiveCurrentMessages = preTrimCurrentToolMessagesIfNeeded(
            currentMessages = currentMessages,
            stage1EstTokens = stage1EstTokens,
            contextSize = contextSize,
            triggerTokens = triggerTokens,
            hardSafeBudgetTokens = hardSafeBudgetTokens,
            forceSafeBudgetTokens = forceSafeBudgetTokens,
            tokenScaleFactor = tokenScaleFactor,
            forceCompact = forceCompact,
        )
        val effectiveStage1Messages = if (effectiveCurrentMessages === currentMessages) {
            stage1Messages
        } else if (validCheckpoint != null) {
            assembleWithCheckpoint(cleanSystem, validCheckpoint, stage1.messages, effectiveCurrentMessages)
        } else {
            assembleMessages(cleanSystem, stage1.messages, effectiveCurrentMessages)
        }
        val effectiveStage1EstTokens = if (effectiveCurrentMessages === currentMessages) {
            stage1EstTokens
        } else {
            scaleTokens(estimateMessagesTokens(effectiveStage1Messages) + toolOverheadTokens, tokenScaleFactor)
        }

        if (!forceCompact &&
            (triggerTokens <= 0 || effectiveStage1EstTokens <= triggerTokens) &&
            effectiveStage1EstTokens <= hardSafeBudgetTokens
        ) {
            return LandmarkPlan(
                needsLandmarkCompaction = false,
                estimatedPromptTokens = effectiveStage1EstTokens,
                triggerTokens = triggerTokens,
            )
        }

        val ackTokens = scaleTokens(
            estimateMessageTokens(LocalServerChatClient.ChatMessage.Assistant(SUMMARY_ACK)),
            tokenScaleFactor,
        )

        val aggressiveStage1 = if (policy.recentToolTurns > 0) {
            foldOlderToolObservations(activeHistory, policy.copy(recentToolTurns = 0))
        } else {
            stage1
        }
        val turns = groupIntoTurns(aggressiveStage1.messages)
        // When appending native role="tool" follow-ups to an in-progress turn, always keep at
        // least the active trailing turn (`[User, Assistant(tool_calls), ...]`) intact so the
        // current `Tool` messages remain paired with their originating `Assistant(tool_calls)`.
        val minKeepRecent = if (
            currentMessages.firstOrNull() is LocalServerChatClient.ChatMessage.Tool &&
            turns.isNotEmpty()
        ) {
            1
        } else {
            0
        }
        val startRecent = if (forceCompact) minKeepRecent else policy.recentTurns.coerceIn(minKeepRecent, turns.size)
        var chosenTurns: List<ConversationTurn> = emptyList()
        var chosenCharCap = minOf(MIN_SUMMARY_CHAR_FLOOR, policy.maxSummaryChars)

        for (keepRecent in startRecent downTo minKeepRecent) {
            val olderCount = (turns.size - keepRecent).coerceAtLeast(0)
            if (olderCount <= 0) continue
            val olderTurns = turns.subList(0, olderCount)
            val recentTurns = turns.subList(olderCount, turns.size)

            val foldable = ArrayList<ConversationTurn>(olderTurns.size + 1)
            val preservedMm = ArrayList<LocalServerChatClient.ChatMessage>()
            if (validCheckpoint != null) {
                foldable.add(ConversationTurn(listOf(validCheckpoint.summaryMessage, validCheckpoint.ackMessage)))
                preservedMm.addAll(validCheckpoint.preservedMultimodalMessages)
            }
            for (t in olderTurns) {
                if (policy.preserveMultimodalTurns && t.hasImages) {
                    preservedMm.addAll(t.messages)
                } else {
                    foldable.add(t)
                }
            }
            if (foldable.isEmpty()) continue

            val fixedMsgs = ArrayList<LocalServerChatClient.ChatMessage>(
                1 + preservedMm.size + recentTurns.sumOf { it.messages.size } + effectiveCurrentMessages.size,
            ).apply {
                if (cleanSystem != null) add(LocalServerChatClient.ChatMessage.System(cleanSystem))
                addAll(preservedMm)
                for (t in recentTurns) addAll(t.messages)
                addAll(effectiveCurrentMessages)
            }
            val fixedEst = scaleTokens(estimateMessagesTokens(fixedMsgs) + toolOverheadTokens, tokenScaleFactor)
            val remainingSummaryTokens = (targetBudgetTokens - fixedEst - ackTokens - MESSAGE_FRAMING_EST_TOKENS)
                .coerceAtLeast(120)
            val charCap = (remainingSummaryTokens * 2.2).toInt()
                .coerceIn(minOf(MIN_SUMMARY_CHAR_FLOOR, policy.maxSummaryChars), policy.maxSummaryChars)

            chosenTurns = foldable
            chosenCharCap = charCap
            val approxSummaryTokens = scaleTokens((charCap / 2) + MESSAGE_FRAMING_EST_TOKENS, tokenScaleFactor)
            val approxTotal = fixedEst + ackTokens + approxSummaryTokens
            if (approxTotal <= effectiveSafeBudgetTokens) {
                break
            }
        }

        return LandmarkPlan(
            needsLandmarkCompaction = chosenTurns.isNotEmpty(),
            turnsToSummarize = chosenTurns,
            maxSummaryChars = chosenCharCap,
            estimatedPromptTokens = effectiveStage1EstTokens,
            triggerTokens = triggerTokens,
        )
    }

    /**
     * Applies the two-stage folding pipeline to `[systemPrompt?, ...history, currentUserMessage]`.
     *
     * When [existingCheckpoint] is provided and valid for [history], keeps the frozen
     * checkpoint prefix byte-identical so `llama-server` reuses its KV prefix cache
     * across turns until the post-checkpoint tail exceeds `contextSize * foldTriggerRatio`
     * (or [forceCompact] is true).
     *
     * Never mutates [history]; returns a fresh message list ready for
     * [LocalServerChatClient.ChatCompletionRequest].
     */
    fun fold(
        systemPrompt: String?,
        history: List<LocalServerChatClient.ChatMessage>,
        currentUserMessage: LocalServerChatClient.ChatMessage.User,
        contextSize: Int,
        policy: ContextCompressionPolicy = ContextCompressionPolicy.DEFAULT,
        summarizer: TurnSummarizer? = null,
        toolSchemasJson: String? = null,
        existingCheckpoint: CompactionCheckpoint? = null,
        tokenScaleFactor: Float = 1.0f,
        forceCompact: Boolean = false,
    ): FoldResult = fold(
        systemPrompt = systemPrompt,
        history = history,
        currentMessages = listOf(currentUserMessage),
        contextSize = contextSize,
        policy = policy,
        summarizer = summarizer,
        toolSchemasJson = toolSchemasJson,
        existingCheckpoint = existingCheckpoint,
        tokenScaleFactor = tokenScaleFactor,
        forceCompact = forceCompact,
    )

    fun fold(
        systemPrompt: String?,
        history: List<LocalServerChatClient.ChatMessage>,
        currentMessages: List<LocalServerChatClient.ChatMessage>,
        contextSize: Int,
        policy: ContextCompressionPolicy = ContextCompressionPolicy.DEFAULT,
        summarizer: TurnSummarizer? = null,
        toolSchemasJson: String? = null,
        existingCheckpoint: CompactionCheckpoint? = null,
        tokenScaleFactor: Float = 1.0f,
        forceCompact: Boolean = false,
    ): FoldResult {
        val cleanSystem = systemPrompt?.takeIf { it.isNotBlank() }
        val toolOverheadTokens = estimateToolOverheadTokens(toolSchemasJson)
        val validCheckpoint = existingCheckpoint?.takeIf {
            policy.enabled && it.coveredHistoryCount in 1..history.size
        }
        val baseOffset = validCheckpoint?.coveredHistoryCount ?: 0
        val activeHistory = if (validCheckpoint != null) {
            history.subList(baseOffset, history.size)
        } else {
            history
        }
        // A frozen checkpoint already replaces the covered transcript. Estimate
        // only the prompt we can send, without rescanning that growing prefix.
        val rawMessages = if (validCheckpoint != null) {
            assembleWithCheckpoint(cleanSystem, validCheckpoint, activeHistory, currentMessages)
        } else {
            assembleMessages(cleanSystem, history, currentMessages)
        }
        val rawUnscaledTokens = estimateMessagesTokens(rawMessages) + toolOverheadTokens
        val originalEstTokens = scaleTokens(rawUnscaledTokens, tokenScaleFactor)
        val triggerTokens = policy.foldTriggerTokens(contextSize)

        if (!policy.enabled) {
            return FoldResult(
                messages = rawMessages,
                stats = FoldStats(
                    didFold = false,
                    originalEstTokens = originalEstTokens,
                    foldedEstTokens = originalEstTokens,
                    contextSize = contextSize,
                    triggerTokens = triggerTokens,
                    unscaledFoldedEstTokens = rawUnscaledTokens,
                ),
                checkpoint = null,
            )
        }

        val targetBudgetTokens = policy.targetBudgetTokens(contextSize)
        // Leave >=20% headroom below n_ctx for real BPE tokenizer variance + reply tokens
        // so normal compaction stays safe, and tighten further on emergency HTTP 400 retry.
        val hardSafeBudgetTokens = if (contextSize > 0) {
            computeHardSafeBudgetTokens(contextSize, targetBudgetTokens)
        } else {
            0
        }
        val forceSafeBudgetTokens = if (contextSize > 0) {
            computeForceSafeBudgetTokens(contextSize, hardSafeBudgetTokens)
        } else {
            0
        }
        val effectiveSafeBudgetTokens = if (forceCompact) forceSafeBudgetTokens else hardSafeBudgetTokens

        if (history.isEmpty()) {
            if (contextSize > 0 && isCurrentToolFollowUpBatch(currentMessages)) {
                val emptyHistoryTrigger = if (triggerTokens > 0) {
                    minOf(triggerTokens, hardSafeBudgetTokens)
                } else {
                    hardSafeBudgetTokens
                }
                if (forceCompact || (emptyHistoryTrigger > 0 && originalEstTokens > emptyHistoryTrigger)) {
                    val currentToolScaled = scaleTokens(estimateMessagesTokens(currentMessages), tokenScaleFactor)
                    val otherTokens = (originalEstTokens - currentToolScaled).coerceAtLeast(0)
                    val targetTotal = if (forceCompact) forceSafeBudgetTokens else emptyHistoryTrigger
                    var toolBudgetScaled = (targetTotal - otherTokens).coerceAtLeast(MIN_CURRENT_TOOL_BUDGET_TOKENS)
                    if (forceCompact && originalEstTokens <= forceSafeBudgetTokens) {
                        // Even if heuristic estimate was below 60% on a blind HTTP 400 without
                        // server token telemetry, still shrink the oversized tool response so retry differs.
                        toolBudgetScaled = minOf(
                            toolBudgetScaled,
                            (currentToolScaled * 0.70).toInt().coerceAtLeast(MIN_CURRENT_TOOL_BUDGET_TOKENS),
                        )
                    }
                    val trimmedCurrent = trimCurrentToolMessagesToBudget(
                        messages = currentMessages,
                        maxScaledTokens = toolBudgetScaled,
                        tokenScaleFactor = tokenScaleFactor,
                    )
                    if (trimmedCurrent !== currentMessages) {
                        val trimmedMessages = assembleMessages(cleanSystem, emptyList(), trimmedCurrent)
                        val trimmedUnscaled = estimateMessagesTokens(trimmedMessages) + toolOverheadTokens
                        val trimmedEst = scaleTokens(trimmedUnscaled, tokenScaleFactor)
                        return FoldResult(
                            messages = trimmedMessages,
                            stats = FoldStats(
                                didFold = true,
                                foldedToolMessages = countTrimmedCurrentToolMessages(currentMessages, trimmedCurrent),
                                originalEstTokens = originalEstTokens,
                                foldedEstTokens = trimmedEst,
                                contextSize = contextSize,
                                triggerTokens = triggerTokens,
                                unscaledFoldedEstTokens = trimmedUnscaled,
                            ),
                            checkpoint = null,
                        )
                    }
                }
            }
            return FoldResult(
                messages = rawMessages,
                stats = FoldStats(
                    didFold = false,
                    originalEstTokens = originalEstTokens,
                    foldedEstTokens = originalEstTokens,
                    contextSize = contextSize,
                    triggerTokens = triggerTokens,
                    unscaledFoldedEstTokens = rawUnscaledTokens,
                ),
                checkpoint = null,
            )
        }

        // Stage 1 (Micro-Compact): Compact older tool / web-search observation messages
        // outside the most recent `policy.recentToolTurns` tool observations.
        val stage1 = foldOlderToolObservations(activeHistory, policy)
        val stage1Messages = if (validCheckpoint != null) {
            assembleWithCheckpoint(cleanSystem, validCheckpoint, stage1.messages, currentMessages)
        } else {
            assembleMessages(cleanSystem, stage1.messages, currentMessages)
        }
        val stage1UnscaledTokens = estimateMessagesTokens(stage1Messages) + toolOverheadTokens
        val stage1EstTokens = scaleTokens(stage1UnscaledTokens, tokenScaleFactor)
        val baselineOriginalEstTokens = if (validCheckpoint != null) stage1EstTokens else originalEstTokens

        val preTrimTrigger = if (contextSize > 0) {
            if (triggerTokens > 0) minOf(triggerTokens, hardSafeBudgetTokens) else hardSafeBudgetTokens
        } else {
            0
        }

        // Fast path: under threshold (and not force-compacting).
        // If we have a frozen checkpoint, keep it byte-identical for ~100% KV Prefix Cache reuse!
        if (!forceCompact && (contextSize <= 0 || preTrimTrigger <= 0 || stage1EstTokens <= preTrimTrigger)) {
            return FoldResult(
                messages = stage1Messages,
                stats = FoldStats(
                    didFold = stage1.foldedCount > 0,
                    foldedToolMessages = stage1.foldedCount,
                    originalEstTokens = baselineOriginalEstTokens,
                    foldedEstTokens = stage1EstTokens,
                    contextSize = contextSize,
                    triggerTokens = triggerTokens,
                    reusedCheckpoint = validCheckpoint != null,
                    unscaledFoldedEstTokens = stage1UnscaledTokens,
                ),
                checkpoint = validCheckpoint,
            )
        }

        // Smart ordering: when oversized current tool observation(s) account for >50% of n_ctx
        // (or on emergency forceCompact), budget-trim them before Stage-2 so short conversations
        // keep earlier turns + KV prefix cache intact when trimming the tool payload already fits.
        val effectiveCurrentMessages = preTrimCurrentToolMessagesIfNeeded(
            currentMessages = currentMessages,
            stage1EstTokens = stage1EstTokens,
            contextSize = contextSize,
            triggerTokens = triggerTokens,
            hardSafeBudgetTokens = hardSafeBudgetTokens,
            forceSafeBudgetTokens = forceSafeBudgetTokens,
            tokenScaleFactor = tokenScaleFactor,
            forceCompact = forceCompact,
        )
        val currentToolPreTrimmedCount = countTrimmedCurrentToolMessages(currentMessages, effectiveCurrentMessages)
        val currentToolPreTrimmed = currentToolPreTrimmedCount > 0
        val postPreTrimMessages = if (currentToolPreTrimmed) {
            if (validCheckpoint != null) {
                assembleWithCheckpoint(cleanSystem, validCheckpoint, stage1.messages, effectiveCurrentMessages)
            } else {
                assembleMessages(cleanSystem, stage1.messages, effectiveCurrentMessages)
            }
        } else {
            stage1Messages
        }
        val postPreTrimUnscaledTokens = if (currentToolPreTrimmed) {
            estimateMessagesTokens(postPreTrimMessages) + toolOverheadTokens
        } else {
            stage1UnscaledTokens
        }
        val postPreTrimEstTokens = if (currentToolPreTrimmed) {
            scaleTokens(postPreTrimUnscaledTokens, tokenScaleFactor)
        } else {
            stage1EstTokens
        }

        if (!forceCompact &&
            (triggerTokens <= 0 || postPreTrimEstTokens <= triggerTokens) &&
            postPreTrimEstTokens <= hardSafeBudgetTokens
        ) {
            val foldedTools = stage1.foldedCount + currentToolPreTrimmedCount
            return FoldResult(
                messages = postPreTrimMessages,
                stats = FoldStats(
                    didFold = foldedTools > 0,
                    foldedToolMessages = foldedTools,
                    originalEstTokens = baselineOriginalEstTokens,
                    foldedEstTokens = postPreTrimEstTokens,
                    contextSize = contextSize,
                    triggerTokens = triggerTokens,
                    reusedCheckpoint = validCheckpoint != null,
                    unscaledFoldedEstTokens = postPreTrimUnscaledTokens,
                ),
                checkpoint = validCheckpoint,
            )
        }

        val ackTokens = scaleTokens(
            estimateMessageTokens(LocalServerChatClient.ChatMessage.Assistant(SUMMARY_ACK)),
            tokenScaleFactor,
        )

        fun buildStage2Candidate(
            sourceHistory: List<LocalServerChatClient.ChatMessage>,
            foldedToolsCount: Int,
            requestedRecent: Int,
        ): FoldResult? {
            val turns = groupIntoTurns(sourceHistory)
            val recentCount = requestedRecent.coerceIn(0, turns.size)
            val olderCount = (turns.size - recentCount).coerceAtLeast(0)
            if (olderCount <= 0) return null

            val olderTurns = turns.subList(0, olderCount)
            val recentTurns = turns.subList(olderCount, turns.size)
            val newlyCoveredCount = olderTurns.sumOf { it.messages.size }

            val foldableTurns = ArrayList<ConversationTurn>(olderTurns.size + 1)
            val preservedMultimodalMessages = ArrayList<LocalServerChatClient.ChatMessage>()
            var preservedMultimodalTurnCount = 0
            if (validCheckpoint != null) {
                foldableTurns.add(
                    ConversationTurn(listOf(validCheckpoint.summaryMessage, validCheckpoint.ackMessage)),
                )
                preservedMultimodalMessages.addAll(validCheckpoint.preservedMultimodalMessages)
                preservedMultimodalTurnCount += groupIntoTurns(validCheckpoint.preservedMultimodalMessages).size
            }
            var newlyFoldedTurnCount = 0
            for (turn in olderTurns) {
                if (policy.preserveMultimodalTurns && turn.hasImages) {
                    preservedMultimodalMessages.addAll(turn.messages)
                    preservedMultimodalTurnCount++
                } else {
                    foldableTurns.add(turn)
                    newlyFoldedTurnCount++
                }
            }
            if (foldableTurns.isEmpty()) return null

            val fixedMessages = ArrayList<LocalServerChatClient.ChatMessage>(
                1 + preservedMultimodalMessages.size + recentTurns.sumOf { it.messages.size } + effectiveCurrentMessages.size,
            ).apply {
                if (cleanSystem != null) add(LocalServerChatClient.ChatMessage.System(cleanSystem))
                addAll(preservedMultimodalMessages)
                for (t in recentTurns) addAll(t.messages)
                addAll(effectiveCurrentMessages)
            }
            val fixedEstTokens = scaleTokens(
                estimateMessagesTokens(fixedMessages) + toolOverheadTokens,
                tokenScaleFactor,
            )
            val remainingSummaryTokens = (targetBudgetTokens - fixedEstTokens - ackTokens - MESSAGE_FRAMING_EST_TOKENS)
                .coerceAtLeast(120)
            // Conservative ~2.2 chars/token mix for bilingual ZH+EN text so summary stays inside token budget.
            val dynamicSummaryCharCap = (remainingSummaryTokens * 2.2).toInt()
                .coerceIn(minOf(MIN_SUMMARY_CHAR_FLOOR, policy.maxSummaryChars), policy.maxSummaryChars)

            val totalFoldedTurns = (validCheckpoint?.foldedTurnsTotal ?: 0) + newlyFoldedTurnCount
            val hookBody = summarizer?.summarize(foldableTurns, dynamicSummaryCharCap)?.trim()
                ?.takeIf { it.isNotEmpty() }
            val usedAbstractiveHook = hookBody != null
            val summaryText = if (hookBody != null) {
                buildHookSummaryBlock(
                    hookBody = hookBody,
                    foldedTurnCount = totalFoldedTurns.coerceAtLeast(foldableTurns.size),
                    keptRecentCount = recentCount,
                    maxChars = dynamicSummaryCharCap,
                )
            } else {
                buildDeterministicTurnSummary(
                    foldableTurns = foldableTurns,
                    keptRecentCount = recentCount,
                    maxSummaryChars = dynamicSummaryCharCap,
                    maxCharsPerTurn = policy.maxCharsPerFoldedTurn,
                )
            }

            val summaryMsg = LocalServerChatClient.ChatMessage.User(summaryText)
            val ackMsg = LocalServerChatClient.ChatMessage.Assistant(SUMMARY_ACK)
            val candidateMessages = ArrayList<LocalServerChatClient.ChatMessage>(fixedMessages.size + 2).apply {
                if (cleanSystem != null) add(LocalServerChatClient.ChatMessage.System(cleanSystem))
                add(summaryMsg)
                add(ackMsg)
                addAll(preservedMultimodalMessages)
                for (t in recentTurns) addAll(t.messages)
                addAll(effectiveCurrentMessages)
            }
            val candidateUnscaledTokens = estimateMessagesTokens(candidateMessages) + toolOverheadTokens
            val candidateEstTokens = scaleTokens(candidateUnscaledTokens, tokenScaleFactor)
            val newCheckpoint = CompactionCheckpoint(
                coveredHistoryCount = baseOffset + newlyCoveredCount,
                summaryMessage = summaryMsg,
                ackMessage = ackMsg,
                preservedMultimodalMessages = preservedMultimodalMessages.toList(),
                foldedTurnsTotal = totalFoldedTurns.coerceAtLeast(foldableTurns.size),
                usedAbstractiveSummary = usedAbstractiveHook,
            )
            return FoldResult(
                messages = candidateMessages,
                stats = FoldStats(
                    didFold = true,
                    foldedToolMessages = foldedToolsCount + currentToolPreTrimmedCount,
                    foldedTurns = totalFoldedTurns.coerceAtLeast(foldableTurns.size),
                    preservedRecentTurns = recentCount,
                    preservedMultimodalTurns = preservedMultimodalTurnCount,
                    originalEstTokens = baselineOriginalEstTokens,
                    foldedEstTokens = candidateEstTokens,
                    summaryUsedAbstractiveHook = usedAbstractiveHook,
                    contextSize = contextSize,
                    triggerTokens = triggerTokens,
                    landmarkCreated = true,
                    unscaledFoldedEstTokens = candidateUnscaledTokens,
                ),
                checkpoint = newCheckpoint,
            )
        }

        fun enforceFinalCurrentToolSafetyCap(result: FoldResult): FoldResult {
            if (contextSize <= 0 || !isCurrentToolFollowUpBatch(currentMessages)) return result
            val tailCount = currentMessages.size
            if (result.messages.size < tailCount) return result
            val currentTail = result.messages.subList(result.messages.size - tailCount, result.messages.size)
            val currentResultEst = result.stats.foldedEstTokens
            val blindForceRetry = forceCompact &&
                !currentToolPreTrimmed &&
                !result.stats.landmarkCreated &&
                currentResultEst <= effectiveSafeBudgetTokens
            val needsCap = currentResultEst > effectiveSafeBudgetTokens || blindForceRetry
            if (!needsCap) return result

            val currentTailScaled = scaleTokens(estimateMessagesTokens(currentTail), tokenScaleFactor)
            val nonCurrentTokens = (currentResultEst - currentTailScaled).coerceAtLeast(0)
            var finalToolBudgetScaled = (effectiveSafeBudgetTokens - nonCurrentTokens)
                .coerceAtLeast(MIN_CURRENT_TOOL_BUDGET_TOKENS)
            if (forceCompact && currentResultEst <= effectiveSafeBudgetTokens) {
                finalToolBudgetScaled = minOf(
                    finalToolBudgetScaled,
                    (currentTailScaled * 0.70).toInt().coerceAtLeast(MIN_CURRENT_TOOL_BUDGET_TOKENS),
                )
            }
            // Trim from the original currentMessages to avoid double truncation markers.
            val finalTrimmed = trimCurrentToolMessagesToBudget(
                messages = currentMessages,
                maxScaledTokens = finalToolBudgetScaled,
                tokenScaleFactor = tokenScaleFactor,
            )
            if (estimateMessagesTokens(finalTrimmed) >= estimateMessagesTokens(currentTail)) return result

            val updatedMessages = ArrayList<LocalServerChatClient.ChatMessage>(result.messages.size).apply {
                addAll(result.messages.subList(0, result.messages.size - tailCount))
                addAll(finalTrimmed)
            }
            val updatedUnscaled = estimateMessagesTokens(updatedMessages) + toolOverheadTokens
            val updatedEst = scaleTokens(updatedUnscaled, tokenScaleFactor)
            val newlyTrimmedCount = countTrimmedCurrentToolMessages(currentMessages, finalTrimmed)
            val deltaCount = (newlyTrimmedCount - currentToolPreTrimmedCount).coerceAtLeast(0)
            return result.copy(
                messages = updatedMessages,
                stats = result.stats.copy(
                    didFold = true,
                    foldedToolMessages = result.stats.foldedToolMessages + deltaCount,
                    originalEstTokens = baselineOriginalEstTokens,
                    foldedEstTokens = updatedEst,
                    unscaledFoldedEstTokens = updatedUnscaled,
                ),
            )
        }

        val initialTurns = groupIntoTurns(stage1.messages)
        val minKeepRecent = if (
            currentMessages.firstOrNull() is LocalServerChatClient.ChatMessage.Tool &&
            initialTurns.isNotEmpty()
        ) {
            1
        } else {
            0
        }
        val initialRecent = if (forceCompact) minKeepRecent else policy.recentTurns.coerceIn(minKeepRecent, initialTurns.size)
        var bestCandidate: FoldResult? = buildStage2Candidate(stage1.messages, stage1.foldedCount, initialRecent)

        // Progressive overflow protection: if keeping all `recentTurns` (or the last
        // verbatim tool output) still leaves the prompt above effectiveSafeBudgetTokens
        // (common on 4K context with long replies or web search results), first fold all
        // tool observations in history and then step `recentCount` down toward minKeepRecent
        // until the prompt fits safely inside `effectiveSafeBudgetTokens`.
        if (forceCompact || bestCandidate == null || bestCandidate.stats.foldedEstTokens > effectiveSafeBudgetTokens) {
            val aggressiveStage1 = if (policy.recentToolTurns > 0) {
                foldOlderToolObservations(activeHistory, policy.copy(recentToolTurns = 0))
            } else {
                stage1
            }
            val aggrTurns = groupIntoTurns(aggressiveStage1.messages)
            val aggrMinRecent = if (
                currentMessages.firstOrNull() is LocalServerChatClient.ChatMessage.Tool &&
                aggrTurns.isNotEmpty()
            ) {
                1
            } else {
                0
            }
            val maxRecent = if (forceCompact) aggrMinRecent else policy.recentTurns.coerceIn(aggrMinRecent, aggrTurns.size)
            val startRecent = if (aggressiveStage1 === stage1) (maxRecent - 1) else maxRecent
            for (keepRecent in startRecent downTo aggrMinRecent) {
                val attempt = buildStage2Candidate(
                    sourceHistory = aggressiveStage1.messages,
                    foldedToolsCount = aggressiveStage1.foldedCount,
                    requestedRecent = keepRecent,
                ) ?: continue
                if (bestCandidate == null || attempt.stats.foldedEstTokens < bestCandidate.stats.foldedEstTokens) {
                    bestCandidate = attempt
                }
                if (attempt.stats.foldedEstTokens <= effectiveSafeBudgetTokens) {
                    break
                }
            }
            // If even folding all tool observations alone (without Stage-2 turns) got us under budget
            // when no Stage-2 candidate beat it, keep the aggressive tool fold.
            if (bestCandidate == null && aggressiveStage1.foldedCount > stage1.foldedCount) {
                val aggrMsgs = if (validCheckpoint != null) {
                    assembleWithCheckpoint(cleanSystem, validCheckpoint, aggressiveStage1.messages, effectiveCurrentMessages)
                } else {
                    assembleMessages(cleanSystem, aggressiveStage1.messages, effectiveCurrentMessages)
                }
                val aggrUnscaled = estimateMessagesTokens(aggrMsgs) + toolOverheadTokens
                val aggrEst = scaleTokens(aggrUnscaled, tokenScaleFactor)
                if (aggrEst < postPreTrimEstTokens) {
                    return enforceFinalCurrentToolSafetyCap(
                        FoldResult(
                            messages = aggrMsgs,
                            stats = FoldStats(
                                didFold = true,
                                foldedToolMessages = aggressiveStage1.foldedCount + currentToolPreTrimmedCount,
                                preservedRecentTurns = aggrTurns.size,
                                originalEstTokens = baselineOriginalEstTokens,
                                foldedEstTokens = aggrEst,
                                contextSize = contextSize,
                                triggerTokens = triggerTokens,
                                reusedCheckpoint = validCheckpoint != null,
                                unscaledFoldedEstTokens = aggrUnscaled,
                            ),
                            checkpoint = validCheckpoint,
                        ),
                    )
                }
            }
        }

        // Monotonicity guard: never emit a Stage-2 fold that increases token count.
        val chosen = if (bestCandidate == null || bestCandidate.stats.foldedEstTokens >= postPreTrimEstTokens) {
            val foldedTools = stage1.foldedCount + currentToolPreTrimmedCount
            FoldResult(
                messages = postPreTrimMessages,
                stats = FoldStats(
                    didFold = foldedTools > 0,
                    foldedToolMessages = foldedTools,
                    preservedRecentTurns = initialRecent,
                    originalEstTokens = baselineOriginalEstTokens,
                    foldedEstTokens = postPreTrimEstTokens,
                    contextSize = contextSize,
                    triggerTokens = triggerTokens,
                    reusedCheckpoint = validCheckpoint != null,
                    unscaledFoldedEstTokens = postPreTrimUnscaledTokens,
                ),
                checkpoint = validCheckpoint,
            )
        } else {
            bestCandidate
        }

        return enforceFinalCurrentToolSafetyCap(chosen)
    }

    /**
     * Estimates BPE tokens for a list of chat messages using the codebase's
     * bilingual CJK + ASCII estimator plus constant framing and vision
     * placeholder costs (never scanning base64 image payloads as text).
     */
    fun estimateMessagesTokens(messages: List<LocalServerChatClient.ChatMessage>): Int {
        var total = 0
        for (msg in messages) {
            total += estimateMessageTokens(msg)
        }
        return total
    }

    fun estimateMessageTokens(msg: LocalServerChatClient.ChatMessage): Int {
        val bodyTokens = when (msg) {
            is LocalServerChatClient.ChatMessage.System ->
                DocumentTextExtractor.estimateTokens(msg.content)
            is LocalServerChatClient.ChatMessage.User ->
                DocumentTextExtractor.estimateTokens(msg.text) +
                    msg.imageDataUris.size * IMAGE_PLACEHOLDER_EST_TOKENS
            is LocalServerChatClient.ChatMessage.Assistant -> {
                val contentTokens = msg.content?.let { DocumentTextExtractor.estimateTokens(it) } ?: 0
                val reasoningTokens = msg.reasoningContent?.let { DocumentTextExtractor.estimateTokens(it) } ?: 0
                var toolCallTokens = 0
                for (tc in msg.toolCalls) {
                    toolCallTokens += DocumentTextExtractor.estimateTokens(tc.name) +
                        DocumentTextExtractor.estimateTokens(tc.arguments) + 6
                }
                contentTokens + reasoningTokens + toolCallTokens
            }
            is LocalServerChatClient.ChatMessage.Tool ->
                DocumentTextExtractor.estimateTokens(msg.content) +
                    (msg.name?.let { DocumentTextExtractor.estimateTokens(it) } ?: 0)
        }
        return bodyTokens + MESSAGE_FRAMING_EST_TOKENS
    }

    /**
     * Returns `true` when [msg] carries a tool / web-search observation
     * (either a structured OpenAI `role="tool"` message or an agent-tool
     * `<tool_response>` / `<untrusted_data>` follow-up user message).
     */
    internal fun isToolObservationMessage(msg: LocalServerChatClient.ChatMessage): Boolean = when (msg) {
        is LocalServerChatClient.ChatMessage.Tool -> true
        is LocalServerChatClient.ChatMessage.User -> isCurrentToolResponsePrompt(msg)
        else -> false
    }

    private fun isCurrentToolResponsePrompt(msg: LocalServerChatClient.ChatMessage.User): Boolean {
        if (msg.imageDataUris.isNotEmpty()) return false
        val trimmed = msg.text.trimStart()
        return trimmed.startsWith(TOOL_RESPONSE_TAG_OPEN, ignoreCase = true) ||
            trimmed.startsWith(UNTRUSTED_OPEN_PREFIX, ignoreCase = true)
    }

    private data class CurrentToolPayloadSpan(
        val innerStart: Int,
        val innerEnd: Int,
    )

    private fun findTagOpenInRange(
        text: String,
        tagPrefix: String,
        start: Int,
        end: Int,
    ): Int {
        var cursor = start
        while (cursor < end) {
            val idx = text.indexOf(tagPrefix, cursor, ignoreCase = true)
            if (idx < 0 || idx >= end) return -1
            val after = idx + tagPrefix.length
            if (after < end && (text[after] == '>' || text[after].isWhitespace())) {
                return idx
            }
            cursor = after
        }
        return -1
    }

    private fun indexOfInRange(
        text: String,
        needle: String,
        start: Int,
        end: Int,
    ): Int {
        if (start >= end || needle.isEmpty()) return -1
        val idx = text.indexOf(needle, start, ignoreCase = true)
        return if (idx in start..(end - needle.length)) idx else -1
    }

    private fun lastIndexOfInRange(
        text: String,
        needle: String,
        start: Int,
        end: Int,
    ): Int {
        val maxStart = end - needle.length
        if (start > maxStart || needle.isEmpty()) return -1
        val idx = text.lastIndexOf(needle, maxStart, ignoreCase = true)
        return if (idx >= start) idx else -1
    }

    private fun findUntrustedEnvelopeSpansInRange(
        rawText: String,
        rangeStart: Int,
        rangeEnd: Int,
    ): List<CurrentToolPayloadSpan> {
        val spans = ArrayList<CurrentToolPayloadSpan>(2)
        var cursor = rangeStart
        while (cursor < rangeEnd) {
            val envOpenStart = findTagOpenInRange(rawText, UNTRUSTED_OPEN_PREFIX, cursor, rangeEnd)
            if (envOpenStart < 0) break
            val envOpenEnd = rawText.indexOf('>', envOpenStart + UNTRUSTED_OPEN_PREFIX.length)
            if (envOpenEnd < 0 || envOpenEnd >= rangeEnd) break
            val firstClose = indexOfInRange(rawText, UNTRUSTED_CLOSE_TAG, envOpenEnd + 1, rangeEnd)
            if (firstClose < 0) {
                // Malformed/truncated envelope without closing tag: still preserve the
                // `<untrusted_data ...>` opening header and any preceding metadata prefix.
                spans.add(CurrentToolPayloadSpan(envOpenEnd + 1, rangeEnd))
                break
            }
            val nextEnvOpen = findTagOpenInRange(
                rawText,
                UNTRUSTED_OPEN_PREFIX,
                firstClose + UNTRUSTED_CLOSE_TAG.length,
                rangeEnd,
            )
            val closeCeiling = if (nextEnvOpen >= 0) nextEnvOpen else rangeEnd
            val realClose = lastIndexOfInRange(rawText, UNTRUSTED_CLOSE_TAG, envOpenEnd + 1, closeCeiling)
            if (realClose > envOpenEnd) {
                spans.add(CurrentToolPayloadSpan(envOpenEnd + 1, realClose))
                cursor = realClose + UNTRUSTED_CLOSE_TAG.length
            } else {
                spans.add(CurrentToolPayloadSpan(envOpenEnd + 1, rangeEnd))
                break
            }
        }
        return spans
    }

    private fun findCurrentToolPayloadSpans(rawText: String): List<CurrentToolPayloadSpan> {
        val trimmedLeading = rawText.trimStart()
        if (trimmedLeading.startsWith(TOOL_RESPONSE_TAG_OPEN, ignoreCase = true)) {
            val spans = ArrayList<CurrentToolPayloadSpan>(4)
            var cursor = 0
            while (cursor < rawText.length) {
                val openStart = findTagOpenInRange(rawText, TOOL_RESPONSE_TAG_OPEN, cursor, rawText.length)
                if (openStart < 0) break
                val openEnd = rawText.indexOf('>', openStart + TOOL_RESPONSE_TAG_OPEN.length)
                if (openEnd < 0) break
                val bodyStart = openEnd + 1
                val firstCloseTool = rawText.indexOf(TOOL_RESPONSE_TAG_CLOSE, bodyStart, ignoreCase = true)
                val envProbeEnd = if (firstCloseTool >= 0) firstCloseTool else rawText.length
                val firstEnvOpen = findTagOpenInRange(rawText, UNTRUSTED_OPEN_PREFIX, bodyStart, envProbeEnd)

                if (firstEnvOpen < 0) {
                    val bodyEnd = if (firstCloseTool >= 0) firstCloseTool else rawText.length
                    spans.add(CurrentToolPayloadSpan(bodyStart, bodyEnd))
                    cursor = if (firstCloseTool >= 0) firstCloseTool + TOOL_RESPONSE_TAG_CLOSE.length else rawText.length
                    continue
                }

                // Locate `<untrusted_data>` envelope(s) BEFORE closing `</tool_response>` so a
                // spoofed `</tool_response>` inside untrusted content cannot close the block early.
                var envCursor = firstEnvOpen
                var blockCloseTool = -1
                while (envCursor < rawText.length) {
                    val envOpenEnd = rawText.indexOf('>', envCursor + UNTRUSTED_OPEN_PREFIX.length)
                    if (envOpenEnd < 0) {
                        if (envCursor == firstEnvOpen) {
                            val fallbackEnd = if (firstCloseTool >= 0) firstCloseTool else rawText.length
                            spans.add(CurrentToolPayloadSpan(bodyStart, fallbackEnd))
                            blockCloseTool = firstCloseTool
                        } else {
                            spans.add(CurrentToolPayloadSpan(envCursor, rawText.length))
                            blockCloseTool = -1
                        }
                        break
                    }
                    val firstEnvClose = rawText.indexOf(UNTRUSTED_CLOSE_TAG, envOpenEnd + 1, ignoreCase = true)
                    if (firstEnvClose < 0) {
                        // Missing `</untrusted_data>`: preserve `<untrusted_data ...>` header & prefix.
                        val fallbackCloseTool = rawText.indexOf(
                            TOOL_RESPONSE_TAG_CLOSE,
                            envOpenEnd + 1,
                            ignoreCase = true,
                        )
                        val spanEnd = if (fallbackCloseTool >= 0) fallbackCloseTool else rawText.length
                        spans.add(CurrentToolPayloadSpan(envOpenEnd + 1, spanEnd))
                        blockCloseTool = fallbackCloseTool
                        break
                    }

                    val afterFirstEnvClose = firstEnvClose + UNTRUSTED_CLOSE_TAG.length
                    var candidateCloseTool = rawText.indexOf(
                        TOOL_RESPONSE_TAG_CLOSE,
                        afterFirstEnvClose,
                        ignoreCase = true,
                    )
                    // Defend against simultaneous spoofed `</untrusted_data>` + spoofed
                    // `</tool_response>` inside the same envelope by advancing past any
                    // `</tool_response>` that is followed by another `</untrusted_data>` with no
                    // intervening new `<untrusted_data>` or `<tool_response>` opening tag.
                    while (candidateCloseTool >= 0) {
                        val afterCandidate = candidateCloseTool + TOOL_RESPONSE_TAG_CLOSE.length
                        val laterEnvClose = rawText.indexOf(
                            UNTRUSTED_CLOSE_TAG,
                            afterCandidate,
                            ignoreCase = true,
                        )
                        if (laterEnvClose < 0) break
                        val interveningEnvOpen = findTagOpenInRange(
                            rawText,
                            UNTRUSTED_OPEN_PREFIX,
                            afterCandidate,
                            laterEnvClose,
                        )
                        val interveningToolOpen = findTagOpenInRange(
                            rawText,
                            TOOL_RESPONSE_TAG_OPEN,
                            afterCandidate,
                            laterEnvClose,
                        )
                        if (interveningEnvOpen >= 0 || interveningToolOpen >= 0) break
                        candidateCloseTool = rawText.indexOf(
                            TOOL_RESPONSE_TAG_CLOSE,
                            laterEnvClose + UNTRUSTED_CLOSE_TAG.length,
                            ignoreCase = true,
                        )
                    }

                    val nextEnvOpen = findTagOpenInRange(
                        rawText,
                        UNTRUSTED_OPEN_PREFIX,
                        afterFirstEnvClose,
                        if (candidateCloseTool >= 0) candidateCloseTool else rawText.length,
                    )
                    if (nextEnvOpen >= 0) {
                        // Another sequential `<untrusted_data>` envelope exists inside this same
                        // `<tool_response>` block; bound the current envelope before `nextEnvOpen`.
                        val realEnvClose = lastIndexOfInRange(
                            rawText,
                            UNTRUSTED_CLOSE_TAG,
                            envOpenEnd + 1,
                            nextEnvOpen,
                        )
                        spans.add(CurrentToolPayloadSpan(envOpenEnd + 1, realEnvClose))
                        envCursor = nextEnvOpen
                    } else {
                        val closeCeiling = if (candidateCloseTool >= 0) candidateCloseTool else rawText.length
                        val realEnvClose = lastIndexOfInRange(
                            rawText,
                            UNTRUSTED_CLOSE_TAG,
                            envOpenEnd + 1,
                            closeCeiling,
                        )
                        spans.add(CurrentToolPayloadSpan(envOpenEnd + 1, realEnvClose))
                        blockCloseTool = candidateCloseTool
                        break
                    }
                }
                cursor = if (blockCloseTool >= 0) blockCloseTool + TOOL_RESPONSE_TAG_CLOSE.length else rawText.length
            }
            if (spans.isNotEmpty()) return spans
        }
        return findUntrustedEnvelopeSpansInRange(rawText, 0, rawText.length)
    }

    private fun rebuildWithSpanReplacements(
        rawText: String,
        spans: List<CurrentToolPayloadSpan>,
        replacements: List<String>,
    ): String {
        val sb = StringBuilder(rawText.length)
        var pos = 0
        for (i in spans.indices) {
            val span = spans[i]
            val safeStart = span.innerStart.coerceIn(pos, rawText.length)
            val safeEnd = span.innerEnd.coerceIn(safeStart, rawText.length)
            sb.append(rawText, pos, safeStart)
            sb.append(replacements[i])
            pos = safeEnd
        }
        sb.append(rawText, pos, rawText.length)
        return sb.toString()
    }

    private fun allocateSpanTokenBudgets(originalTokens: List<Int>, totalBudget: Int): IntArray {
        val n = originalTokens.size
        val budgets = IntArray(n)
        if (n == 0 || totalBudget <= 0) return budgets
        if (n == 1) {
            budgets[0] = minOf(originalTokens[0], totalBudget)
            return budgets
        }
        val active = ArrayList<Int>(n)
        for (i in 0 until n) active.add(i)
        var remaining = totalBudget
        while (active.isNotEmpty() && remaining > 0) {
            val fair = (remaining / active.size).coerceAtLeast(1)
            var satisfiedAny = false
            val iter = active.iterator()
            while (iter.hasNext()) {
                val idx = iter.next()
                val need = (originalTokens[idx] - budgets[idx]).coerceAtLeast(0)
                if (need <= fair) {
                    val grant = minOf(need, remaining)
                    budgets[idx] += grant
                    remaining -= grant
                    iter.remove()
                    satisfiedAny = true
                }
            }
            if (!satisfiedAny) {
                val share = remaining / active.size
                var extra = remaining % active.size
                for (idx in active) {
                    val grant = share + if (extra > 0) {
                        extra--
                        1
                    } else {
                        0
                    }
                    budgets[idx] += minOf(grant, (originalTokens[idx] - budgets[idx]).coerceAtLeast(0))
                }
                break
            }
        }
        return budgets
    }

    private fun findCleanTrimBoundary(text: String, hardCut: Int): Int {
        val minCut = (hardCut * 0.65).toInt().coerceAtLeast(1)
        if (hardCut >= 2) {
            val itemBreak = text.lastIndexOf("\n\n", hardCut - 2)
            if (itemBreak >= minCut) return itemBreak
        }
        val lineBreak = text.lastIndexOf('\n', hardCut - 1)
        if (lineBreak >= minCut) return lineBreak
        for (i in (hardCut - 1) downTo minCut) {
            val ch = text[i]
            if (ch == '\u3002' || ch == '\uFF01' || ch == '\uFF1F' || ch == '\uFF1B') {
                return i + 1
            }
            if ((ch == '.' || ch == '!' || ch == '?') &&
                i + 1 < text.length &&
                text[i + 1].isWhitespace()
            ) {
                return i + 1
            }
        }
        val spaceIdx = text.lastIndexOf(' ', hardCut - 1)
        if (spaceIdx >= minCut) return spaceIdx
        return if (hardCut > 0 && hardCut < text.length && Character.isHighSurrogate(text[hardCut - 1])) {
            hardCut - 1
        } else {
            hardCut
        }
    }

    private fun trimPayloadToTokenBudget(inner: String, maxTokens: Int): String {
        if (inner.isEmpty()) return inner
        val currentTokens = DocumentTextExtractor.estimateTokens(inner)
        if (currentTokens <= maxTokens) return inner

        val markerTokens = DocumentTextExtractor.estimateTokens(CURRENT_TOOL_TRUNCATION_MARKER)
        val bodyBudget = (maxTokens - markerTokens).coerceAtLeast(12)

        // Use the estimator's exact weights (one token per ASCII digit) so the cut respects the budget.
        val budgetHundredths = bodyBudget.toLong() * 100
        var cost = 0L
        var hardCut = 0
        while (hardCut < inner.length) {
            val charCost = DocumentTextExtractor.tokenWeightHundredths(inner[hardCut])
            if (cost + charCost > budgetHundredths) {
                break
            }
            cost += charCost
            hardCut++
        }
        if (hardCut >= inner.length) return inner
        if (hardCut > 0 && Character.isHighSurrogate(inner[hardCut - 1])) {
            hardCut--
        }
        if (hardCut <= 0) {
            return CURRENT_TOOL_TRUNCATION_MARKER.trimStart()
        }

        val cut = findCleanTrimBoundary(inner, hardCut)
        val prefix = inner.substring(0, cut).trimEnd()
        return if (prefix.isEmpty()) {
            CURRENT_TOOL_TRUNCATION_MARKER.trimStart()
        } else {
            prefix + CURRENT_TOOL_TRUNCATION_MARKER
        }
    }

    /**
     * Budget-trims an oversized current `<tool_response>` / `<untrusted_data>` user
     * message to fit inside [maxScaledTokens] (respecting [tokenScaleFactor]) while
     * preserving outer `<tool_response>`, `<untrusted_data source="..." nonce="...">`,
     * closing tags, and trailing synthesis instructions byte-for-byte verbatim.
     */
    internal fun trimCurrentToolMessageToBudget(
        message: LocalServerChatClient.ChatMessage.User,
        maxScaledTokens: Int,
        tokenScaleFactor: Float = 1.0f,
    ): LocalServerChatClient.ChatMessage.User {
        if (!isCurrentToolResponsePrompt(message) || maxScaledTokens <= 0) return message
        val maxUnscaledTokens = maxUnscaledTokensForScaledBudget(maxScaledTokens, tokenScaleFactor)
        val origUnscaledTokens = estimateMessageTokens(message)
        if (origUnscaledTokens <= maxUnscaledTokens) return message

        val rawText = message.text
        val spans = findCurrentToolPayloadSpans(rawText)
        if (spans.isEmpty()) return message

        val originalInners = spans.map { rawText.substring(it.innerStart, it.innerEnd) }
        val originalInnerTokens = originalInners.map { DocumentTextExtractor.estimateTokens(it) }
        val skeletonText = rebuildWithSpanReplacements(rawText, spans, List(spans.size) { "" })
        val skeletonTokens = estimateMessageTokens(message.copy(text = skeletonText))

        var availableInnerTokens = (maxUnscaledTokens - skeletonTokens)
            .coerceAtLeast(MIN_CURRENT_TOOL_INNER_TOKENS * spans.size)
        var bestText: String? = null

        repeat(4) {
            val perSpanBudgets = allocateSpanTokenBudgets(originalInnerTokens, availableInnerTokens)
            val replacements = List(spans.size) { i ->
                trimPayloadToTokenBudget(originalInners[i], perSpanBudgets[i])
            }
            val candidateText = rebuildWithSpanReplacements(rawText, spans, replacements)
            val candidateTokens = estimateMessageTokens(message.copy(text = candidateText))
            if (candidateText.length < rawText.length && candidateTokens < origUnscaledTokens) {
                bestText = candidateText
            }
            if (candidateTokens <= maxUnscaledTokens) {
                return bestText?.let { message.copy(text = it) } ?: message
            }
            val overshoot = (candidateTokens - maxUnscaledTokens).coerceAtLeast(8)
            val nextBudget = (availableInnerTokens - overshoot - 4)
                .coerceAtLeast(MIN_CURRENT_TOOL_INNER_TOKENS * spans.size)
            if (nextBudget >= availableInnerTokens) {
                return bestText?.let { message.copy(text = it) } ?: message
            }
            availableInnerTokens = nextBudget
        }
        return bestText?.let { message.copy(text = it) } ?: message
    }

    internal fun trimCurrentToolMessagesToBudget(
        messages: List<LocalServerChatClient.ChatMessage>,
        maxScaledTokens: Int,
        tokenScaleFactor: Float = 1.0f,
    ): List<LocalServerChatClient.ChatMessage> {
        if (messages.isEmpty() || maxScaledTokens <= 0) return messages
        val singleUser = messages.singleOrNull() as? LocalServerChatClient.ChatMessage.User
        if (singleUser != null) {
            val trimmed = trimCurrentToolMessageToBudget(singleUser, maxScaledTokens, tokenScaleFactor)
            return if (trimmed === singleUser) messages else listOf(trimmed)
        }
        if (!messages.all { it is LocalServerChatClient.ChatMessage.Tool }) return messages

        val maxUnscaledTokens = maxUnscaledTokensForScaledBudget(maxScaledTokens, tokenScaleFactor)
        val origPerMsgTokens = messages.map { estimateMessageTokens(it) }
        val origTotalUnscaled = origPerMsgTokens.sum()
        if (origTotalUnscaled <= maxUnscaledTokens) return messages

        val perMsgBudgets = allocateSpanTokenBudgets(origPerMsgTokens, maxUnscaledTokens)
        var anyChanged = false
        val trimmedList = messages.mapIndexed { idx, rawMsg ->
            val toolMsg = rawMsg as LocalServerChatClient.ChatMessage.Tool
            val trimmed = trimSingleStructuredToolMessageToBudget(
                message = toolMsg,
                maxUnscaledTokens = perMsgBudgets[idx].coerceAtLeast(MIN_CURRENT_TOOL_INNER_TOKENS + MESSAGE_FRAMING_EST_TOKENS),
            )
            if (trimmed !== toolMsg) anyChanged = true
            trimmed
        }
        return if (anyChanged) trimmedList else messages
    }

    private fun trimSingleStructuredToolMessageToBudget(
        message: LocalServerChatClient.ChatMessage.Tool,
        maxUnscaledTokens: Int,
    ): LocalServerChatClient.ChatMessage.Tool {
        val origUnscaledTokens = estimateMessageTokens(message)
        if (origUnscaledTokens <= maxUnscaledTokens) return message

        val rawText = message.content
        val spans = findCurrentToolPayloadSpans(rawText).ifEmpty {
            val synthesisSuffixIdx = rawText.indexOf("\n\nTool limit reached.")
            val bodyEnd = if (synthesisSuffixIdx > 0) synthesisSuffixIdx else rawText.length
            if (bodyEnd > 0) listOf(CurrentToolPayloadSpan(0, bodyEnd)) else emptyList()
        }
        if (spans.isEmpty()) return message

        val originalInners = spans.map { rawText.substring(it.innerStart, it.innerEnd) }
        val originalInnerTokens = originalInners.map { DocumentTextExtractor.estimateTokens(it) }
        val skeletonText = rebuildWithSpanReplacements(rawText, spans, List(spans.size) { "" })
        val skeletonTokens = estimateMessageTokens(message.copy(content = skeletonText))

        var availableInnerTokens = (maxUnscaledTokens - skeletonTokens)
            .coerceAtLeast(MIN_CURRENT_TOOL_INNER_TOKENS * spans.size)
        var bestText: String? = null

        repeat(4) {
            val perSpanBudgets = allocateSpanTokenBudgets(originalInnerTokens, availableInnerTokens)
            val replacements = List(spans.size) { i ->
                trimPayloadToTokenBudget(originalInners[i], perSpanBudgets[i])
            }
            val candidateText = rebuildWithSpanReplacements(rawText, spans, replacements)
            val candidateTokens = estimateMessageTokens(message.copy(content = candidateText))
            if (candidateText.length < rawText.length && candidateTokens < origUnscaledTokens) {
                bestText = candidateText
            }
            if (candidateTokens <= maxUnscaledTokens) {
                return bestText?.let { message.copy(content = it) } ?: message
            }
            val overshoot = (candidateTokens - maxUnscaledTokens).coerceAtLeast(8)
            val nextBudget = (availableInnerTokens - overshoot - 4)
                .coerceAtLeast(MIN_CURRENT_TOOL_INNER_TOKENS * spans.size)
            if (nextBudget >= availableInnerTokens) {
                return bestText?.let { message.copy(content = it) } ?: message
            }
            availableInnerTokens = nextBudget
        }
        return bestText?.let { message.copy(content = it) } ?: message
    }

    private data class Stage1Output(
        val messages: List<LocalServerChatClient.ChatMessage>,
        val foldedCount: Int,
    )

    private fun foldOlderToolObservations(
        history: List<LocalServerChatClient.ChatMessage>,
        policy: ContextCompressionPolicy,
    ): Stage1Output {
        val toolIndices = ArrayList<Int>()
        for (i in history.indices) {
            if (isToolObservationMessage(history[i])) {
                toolIndices.add(i)
            }
        }
        val keepRecentTools = policy.recentToolTurns.coerceAtLeast(0)
        val foldableToolCount = (toolIndices.size - keepRecentTools).coerceAtLeast(0)
        if (foldableToolCount <= 0) {
            return Stage1Output(history, 0)
        }

        val foldableIndexSet = HashSet<Int>(foldableToolCount * 2)
        for (k in 0 until foldableToolCount) {
            foldableIndexSet.add(toolIndices[k])
        }

        val out = ArrayList<LocalServerChatClient.ChatMessage>(history.size)
        var foldedCount = 0
        for (i in history.indices) {
            val msg = history[i]
            if (i !in foldableIndexSet) {
                out.add(msg)
                continue
            }
            val foldedMsg = foldSingleToolMessage(msg, policy)
            if (foldedMsg !== msg) {
                foldedCount++
            }
            out.add(foldedMsg)
        }
        return Stage1Output(out, foldedCount)
    }

    internal fun foldSingleToolMessage(
        msg: LocalServerChatClient.ChatMessage,
        policy: ContextCompressionPolicy,
    ): LocalServerChatClient.ChatMessage {
        return when (msg) {
            is LocalServerChatClient.ChatMessage.Tool -> {
                if (msg.content.length < policy.minFoldableToolChars) return msg
                val compacted = compactPossiblyEnvelopedPayload(
                    rawPayload = msg.content,
                    toolName = msg.name ?: "tool",
                    maxChars = policy.maxFoldedToolChars,
                )
                if (compacted.length < msg.content.length) {
                    msg.copy(content = compacted)
                } else {
                    msg
                }
            }
            is LocalServerChatClient.ChatMessage.User -> {
                if (msg.imageDataUris.isNotEmpty() || msg.text.length < policy.minFoldableToolChars) {
                    return msg
                }
                val compacted = compactToolMessageText(
                    rawText = msg.text,
                    defaultToolName = "tool",
                    maxChars = policy.maxFoldedToolChars,
                )
                if (compacted.length < msg.text.length) {
                    msg.copy(text = compacted)
                } else {
                    msg
                }
            }
            else -> msg
        }
    }

    /**
     * Deterministically compacts a raw tool observation string (supporting
     * `<tool_response>` blocks, `<untrusted_data>` envelopes, numbered
     * web-search results, fetched HTML readability bodies, and JSON/plain MCP
     * tool payloads) within [maxChars] while preserving security envelopes.
     */
    internal fun compactToolMessageText(
        rawText: String,
        defaultToolName: String,
        maxChars: Int,
    ): String {
        val toolBlocks = parseToolResponseBlocks(rawText)
        if (toolBlocks.isNotEmpty()) {
            val perBlockBudget = ((maxChars - toolBlocks.size * 48) / toolBlocks.size)
                .coerceAtLeast(96)
            val sb = StringBuilder(minOf(rawText.length, maxChars + 128))
            for ((idx, block) in toolBlocks.withIndex()) {
                if (idx > 0) sb.append('\n')
                val digest = compactPossiblyEnvelopedPayload(
                    rawPayload = block.body,
                    toolName = block.name.ifBlank { defaultToolName },
                    maxChars = perBlockBudget,
                )
                sb.append("<tool_response name=\"")
                sb.append(sanitizeTagAttr(block.name.ifBlank { defaultToolName }))
                sb.append("\" status=\"")
                sb.append(sanitizeTagAttr(block.status.ifBlank { "ok" }))
                sb.appendLine("\" folded=\"true\">")
                sb.appendLine(digest)
                sb.append(TOOL_RESPONSE_TAG_CLOSE)
            }
            return sb.toString()
        }

        return compactPossiblyEnvelopedPayload(
            rawPayload = rawText,
            toolName = defaultToolName,
            maxChars = maxChars,
        )
    }

    private data class ToolResponseBlock(
        val name: String,
        val status: String,
        val body: String,
    )

    private fun parseToolResponseBlocks(rawText: String): List<ToolResponseBlock> {
        if (!rawText.contains(TOOL_RESPONSE_TAG_OPEN, ignoreCase = true)) return emptyList()
        val blocks = ArrayList<ToolResponseBlock>(4)
        var cursor = 0
        while (cursor < rawText.length) {
            val openStart = rawText.indexOf(TOOL_RESPONSE_TAG_OPEN, cursor, ignoreCase = true)
            if (openStart < 0) break
            val openEnd = rawText.indexOf('>', openStart + TOOL_RESPONSE_TAG_OPEN.length)
            if (openEnd < 0) break
            val closeStart = rawText.indexOf(TOOL_RESPONSE_TAG_CLOSE, openEnd + 1, ignoreCase = true)
            val bodyEnd = if (closeStart >= 0) closeStart else rawText.length
            val headerAttrs = parseXmlAttributes(rawText.substring(openStart, openEnd))
            val body = rawText.substring(openEnd + 1, bodyEnd).trim()
            blocks.add(
                ToolResponseBlock(
                    name = headerAttrs["name"].orEmpty(),
                    status = headerAttrs["status"].orEmpty(),
                    body = body,
                ),
            )
            cursor = if (closeStart >= 0) closeStart + TOOL_RESPONSE_TAG_CLOSE.length else rawText.length
        }
        return blocks
    }

    private data class UntrustedEnvelopeParts(
        val source: String,
        val nonce: String?,
        val innerBody: String,
    )

    private fun extractUntrustedEnvelope(raw: String): UntrustedEnvelopeParts? {
        val openStart = raw.indexOf(UNTRUSTED_OPEN_PREFIX, ignoreCase = true)
        if (openStart < 0) return null
        val openEnd = raw.indexOf('>', openStart + UNTRUSTED_OPEN_PREFIX.length)
        if (openEnd < 0) return null
        val closeStart = raw.lastIndexOf(UNTRUSTED_CLOSE_TAG, ignoreCase = true)
        val bodyEnd = if (closeStart > openEnd) closeStart else raw.length
        val attrs = parseXmlAttributes(raw.substring(openStart, openEnd))
        val source = attrs["source"].orEmpty().ifBlank { "external" }
        val nonce = attrs["nonce"]?.takeIf {
            it.length == 32 && it.all { c -> c in '0'..'9' || c in 'a'..'f' || c in 'A'..'F' }
        }
        return UntrustedEnvelopeParts(
            source = source,
            nonce = nonce,
            innerBody = raw.substring(openEnd + 1, bodyEnd).trim(),
        )
    }

    private fun compactPossiblyEnvelopedPayload(
        rawPayload: String,
        toolName: String,
        maxChars: Int,
    ): String {
        val envelope = extractUntrustedEnvelope(rawPayload)
        if (envelope != null) {
            val digest = buildToolPayloadDigest(
                toolName = toolName,
                source = envelope.source,
                body = envelope.innerBody,
                maxChars = maxChars,
            )
            val safeDigest = UntrustedContentEnvelope.sanitizePayload(digest, maxChars).text
            val safeSource = UntrustedContentEnvelope.sanitizeSource(envelope.source)
            return if (envelope.nonce != null) {
                "<untrusted_data source=\"$safeSource\" nonce=\"${envelope.nonce.lowercase()}\">$safeDigest</untrusted_data>"
            } else {
                "<untrusted_data source=\"$safeSource\">$safeDigest</untrusted_data>"
            }
        }
        val digest = buildToolPayloadDigest(
            toolName = toolName,
            source = null,
            body = rawPayload,
            maxChars = maxChars,
        )
        return UntrustedContentEnvelope.sanitizePayload(digest, maxChars).text
    }

    private fun buildToolPayloadDigest(
        toolName: String,
        source: String?,
        body: String,
        maxChars: Int,
    ): String {
        val trimmed = body.trim()
        if (trimmed.isEmpty()) return "[Folded $toolName: empty]"

        // 1. Structured WebSearchTool output (`1. Title\nURL: ...\nSnippet: ...`)
        val searchItems = parseNumberedSearchItems(trimmed)
        if (searchItems.isNotEmpty()) {
            return formatCompactSearchDigest(toolName, source, searchItems, maxChars)
        }

        // 2. JSON object / array payload (common for MCP tools)
        if ((trimmed.startsWith("{") && trimmed.endsWith("}")) ||
            (trimmed.startsWith("[") && trimmed.endsWith("]"))
        ) {
            val jsonDigest = tryFormatCompactJsonDigest(toolName, source, trimmed, maxChars)
            if (jsonDigest != null) return jsonDigest
        }

        // 3. Web fetch / readable article / plain text
        return formatCompactDocumentDigest(toolName, source, trimmed, maxChars)
    }

    private data class ParsedSearchItem(
        val index: String,
        val title: String,
        val url: String?,
        val snippet: String?,
    )

    private fun parseNumberedSearchItems(body: String): List<ParsedSearchItem> {
        val lines = body.lines()
        val items = ArrayList<ParsedSearchItem>()
        var curIndex: String? = null
        var curTitle: String? = null
        var curUrl: String? = null
        val curSnippet = StringBuilder()

        fun flush() {
            val idx = curIndex ?: return
            val title = curTitle ?: return
            if (curUrl != null || curSnippet.isNotEmpty()) {
                items.add(
                    ParsedSearchItem(
                        index = idx,
                        title = title.trim(),
                        url = curUrl?.trim(),
                        snippet = curSnippet.toString().trim().takeIf { it.isNotEmpty() },
                    ),
                )
            }
            curIndex = null
            curTitle = null
            curUrl = null
            curSnippet.setLength(0)
        }

        for (rawLine in lines) {
            val line = rawLine.trim()
            if (line.isEmpty()) continue
            val headerMatch = SEARCH_ITEM_HEADER_REGEX.matchEntire(line)
            if (headerMatch != null) {
                flush()
                curIndex = headerMatch.groupValues[1]
                curTitle = headerMatch.groupValues[2]
                continue
            }
            if (curIndex != null) {
                if (line.startsWith("URL:", ignoreCase = true) && curUrl == null) {
                    curUrl = line.substring(4).trim()
                } else if (line.startsWith("Snippet:", ignoreCase = true)) {
                    if (curSnippet.isNotEmpty()) curSnippet.append(' ')
                    curSnippet.append(line.substring(8).trim())
                } else {
                    if (curSnippet.isNotEmpty()) curSnippet.append(' ')
                    curSnippet.append(line)
                }
            }
        }
        flush()
        // Require at least one URL so ordinary numbered lists aren't misclassified as search results.
        return if (items.any { it.url != null }) items else emptyList()
    }

    private fun formatCompactSearchDigest(
        toolName: String,
        source: String?,
        items: List<ParsedSearchItem>,
        maxChars: Int,
    ): String {
        val label = source?.takeIf { it.isNotBlank() } ?: toolName
        val header = "[Folded $label: ${items.size} results]"
        val keptItems = items.take(MAX_SEARCH_ITEMS_IN_DIGEST)
        val perItemBudget = ((maxChars - header.length - 16) / keptItems.size.coerceAtLeast(1))
            .coerceAtLeast(48)
        val sb = StringBuilder(maxChars)
        sb.append(header)
        for (item in keptItems) {
            val titlePart = truncateClean(collapseWhitespace(item.title), minOf(56, perItemBudget / 2))
            val urlPart = item.url?.let { shortenUrl(it, 48) }
            val lineStart = buildString {
                append('\n').append(item.index).append(". ").append(titlePart)
                if (urlPart != null) append(" (").append(urlPart).append(')')
            }
            val remainingForSnippet = perItemBudget - lineStart.length - 4
            val fullLine = if (remainingForSnippet >= 20 && !item.snippet.isNullOrBlank()) {
                val lead = extractLeadSentence(item.snippet, remainingForSnippet)
                if (lead.isNotEmpty()) "$lineStart - $lead" else lineStart
            } else {
                lineStart
            }
            if (sb.length + fullLine.length > maxChars) break
            sb.append(fullLine)
        }
        return truncateClean(sb.toString(), maxChars)
    }

    private fun tryFormatCompactJsonDigest(
        toolName: String,
        source: String?,
        jsonText: String,
        maxChars: Int,
    ): String? {
        val parsed = try {
            LocalServerChatClient.MinimalJson.parse(jsonText)
        } catch (_: IllegalArgumentException) {
            return null
        }
        val label = source?.takeIf { it.isNotBlank() } ?: toolName
        val sb = StringBuilder(maxChars)
        when (parsed) {
            is Map<*, *> -> {
                sb.append("[Folded ").append(label).append(": JSON object, ").append(parsed.size).append(" keys]")
                val keys = parsed.keys.filterIsInstance<String>()
                var added = 0
                for (k in keys) {
                    if (added >= 8) break
                    val v = parsed[k]
                    val rendered = when (v) {
                        null -> "null"
                        is Boolean, is Number -> v.toString()
                        is String -> truncateClean(collapseWhitespace(v), 64)
                        is List<*> -> "[${v.size} items]"
                        is Map<*, *> -> "{${v.size} keys}"
                        else -> truncateClean(v.toString(), 48)
                    }
                    val piece = "\n- $k: $rendered"
                    if (sb.length + piece.length > maxChars) break
                    sb.append(piece)
                    added++
                }
            }
            is List<*> -> {
                sb.append("[Folded ").append(label).append(": JSON array, ").append(parsed.size).append(" items]")
                val sample = parsed.take(3)
                for ((i, elem) in sample.withIndex()) {
                    val rendered = when (elem) {
                        is Map<*, *> -> elem.entries.take(3).joinToString(", ") { (k, v) ->
                            "$k=${truncateClean(collapseWhitespace(v?.toString().orEmpty()), 32)}"
                        }
                        else -> truncateClean(collapseWhitespace(elem?.toString().orEmpty()), 80)
                    }
                    val piece = "\n- [$i] $rendered"
                    if (sb.length + piece.length > maxChars) break
                    sb.append(piece)
                }
            }
            else -> return null
        }
        return truncateClean(sb.toString(), maxChars)
    }

    private fun formatCompactDocumentDigest(
        toolName: String,
        source: String?,
        body: String,
        maxChars: Int,
    ): String {
        val label = source?.takeIf { it.isNotBlank() } ?: toolName
        val header = "[Folded $label (${body.length} chars)]"
        val sb = StringBuilder(maxChars)
        sb.append(header)

        // Extract first non-empty heading / title line.
        val lines = body.lines().map { it.trim() }.filter { it.isNotEmpty() }
        val firstLine = lines.firstOrNull().orEmpty()
        if (firstLine.isNotEmpty() && firstLine.length <= 140) {
            val titlePiece = "\nTitle: ${truncateClean(collapseWhitespace(firstLine), 96)}"
            if (sb.length + titlePiece.length <= maxChars) {
                sb.append(titlePiece)
            }
        }

        // Preserve distinct URLs present in the observation.
        val urls = extractDistinctUrls(body, MAX_URLS_IN_DIGEST)
        if (urls.isNotEmpty()) {
            val urlsPiece = "\nURLs: ${urls.joinToString(", ") { shortenUrl(it, 60) }}"
            if (sb.length + urlsPiece.length <= maxChars) {
                sb.append(urlsPiece)
            }
        }

        // Select high-signal sentences (lead + informative sentences carrying numbers/entities).
        val remaining = maxChars - sb.length - 2
        if (remaining >= 32) {
            val sentences = splitBilingualSentences(body)
            val chosen = selectSalientSentences(sentences, remaining, skipFirst = firstLine.length <= 140)
            if (chosen.isNotEmpty()) {
                sb.append('\n').append(chosen)
            }
        }
        return truncateClean(sb.toString(), maxChars)
    }

    /**
     * Groups flat history messages into logical multi-message turns so a user
     * prompt, its assistant `<tool_call>`, its `<tool_response>` follow-up, and
     * the final assistant answer are never split apart across a fold boundary.
     */
    internal fun groupIntoTurns(history: List<LocalServerChatClient.ChatMessage>): List<ConversationTurn> {
        if (history.isEmpty()) return emptyList()
        val turns = ArrayList<ConversationTurn>()
        var current = ArrayList<LocalServerChatClient.ChatMessage>(4)
        for (msg in history) {
            val startsNewTurn = msg is LocalServerChatClient.ChatMessage.User &&
                !isToolObservationMessage(msg) &&
                current.isNotEmpty()
            if (startsNewTurn) {
                turns.add(ConversationTurn(current))
                current = ArrayList(4)
            }
            current.add(msg)
        }
        if (current.isNotEmpty()) {
            turns.add(ConversationTurn(current))
        }
        return turns
    }

    private fun buildHookSummaryBlock(
        hookBody: String,
        foldedTurnCount: Int,
        keptRecentCount: Int,
        maxChars: Int,
    ): String {
        val header = "$SUMMARY_HEADER\n(Folded $foldedTurnCount earlier turns; last $keptRecentCount turns preserved verbatim)\n"
        val bodyBudget = (maxChars - header.length).coerceAtLeast(64)
        val safeBody = UntrustedContentEnvelope.sanitizePayload(hookBody, bodyBudget).text
        return header + safeBody
    }

    internal fun buildDeterministicTurnSummary(
        foldableTurns: List<ConversationTurn>,
        keptRecentCount: Int,
        maxSummaryChars: Int,
        maxCharsPerTurn: Int,
    ): String {
        val header = "$SUMMARY_HEADER\n(Folded ${foldableTurns.size} earlier turns; last $keptRecentCount turns preserved verbatim)"
        val bodyBudget = (maxSummaryChars - header.length - 1).coerceAtLeast(120)

        // When there are many older turns, dynamically tighten the per-turn
        // budget so recent older turns retain detail while preserving coverage.
        val fairPerTurn = (bodyBudget / foldableTurns.size.coerceAtLeast(1))
            .coerceIn(minOf(72, maxCharsPerTurn), maxCharsPerTurn)

        val formattedLines = ArrayList<String>(foldableTurns.size)
        for ((idx, turn) in foldableTurns.withIndex()) {
            val line = formatSingleTurnSummary(
                turnNumber = idx + 1,
                turn = turn,
                maxChars = fairPerTurn,
            )
            formattedLines.add(line)
        }

        // Pack lines starting from the most recent older turns if the total
        // exceeds budget, keeping chronological order and noting omitted turns.
        val keptIndices = ArrayList<Int>(formattedLines.size)
        var usedChars = 0
        val omissionNoticeReserve = 42
        for (i in formattedLines.indices.reversed()) {
            val lineLen = formattedLines[i].length + 1
            val reserve = if (i > 0) omissionNoticeReserve else 0
            if (usedChars + lineLen + reserve <= bodyBudget || keptIndices.isEmpty()) {
                keptIndices.add(i)
                usedChars += lineLen
            } else {
                break
            }
        }
        keptIndices.reverse()
        val omittedCount = foldableTurns.size - keptIndices.size

        val sb = StringBuilder(maxSummaryChars)
        sb.append(header)
        if (omittedCount > 0) {
            sb.append("\n- (... ").append(omittedCount).append(" earliest turns condensed)")
        }
        for (i in keptIndices) {
            sb.append('\n').append(formattedLines[i])
        }
        val safeText = UntrustedContentEnvelope.sanitizePayload(sb.toString(), maxSummaryChars).text
        return safeText
    }

    private fun formatSingleTurnSummary(
        turnNumber: Int,
        turn: ConversationTurn,
        maxChars: Int,
    ): String {
        val userTexts = ArrayList<String>(2)
        val assistantTexts = ArrayList<String>(2)
        val toolHints = ArrayList<String>(2)

        for (msg in turn.messages) {
            when (msg) {
                is LocalServerChatClient.ChatMessage.User -> {
                    if (isToolObservationMessage(msg)) {
                        toolHints.add(extractCompactToolReference(msg.text))
                    } else {
                        userTexts.add(msg.text)
                    }
                }
                is LocalServerChatClient.ChatMessage.Assistant -> {
                    val cleaned = msg.content?.let { AgentToolsProtocol.stripToolCalls(it) }
                        ?.trim()
                        ?.takeIf { it.isNotEmpty() }
                    if (cleaned != null) {
                        assistantTexts.add(cleaned)
                    }
                    if (msg.toolCalls.isNotEmpty()) {
                        toolHints.add("tools:${msg.toolCalls.joinToString(",") { it.name }}")
                    }
                }
                is LocalServerChatClient.ChatMessage.Tool -> {
                    toolHints.add(msg.name ?: "tool")
                }
                is LocalServerChatClient.ChatMessage.System -> Unit
            }
        }

        val combinedUser = userTexts.joinToString(" ").trim()
        val combinedAssistant = assistantTexts.joinToString("\n").trim()
        val combinedAll = "$combinedUser\n$combinedAssistant"

        val prefix = "- T$turnNumber"
        val artifacts = extractKeyArtifacts(combinedAll, toolHints)
        val artifactSuffix = if (artifacts.isNotEmpty()) " [$artifacts]" else ""
        val textBudget = (maxChars - prefix.length - artifactSuffix.length - 12).coerceAtLeast(40)
        val userBudget = (textBudget * 0.42).toInt().coerceAtLeast(20)
        val assistantBudget = (textBudget - userBudget).coerceAtLeast(20)

        val userPart = summarizeUserIntent(combinedUser, userBudget)
        val assistantPart = summarizeAssistantReply(combinedAssistant, assistantBudget)

        val line = buildString(maxChars) {
            append(prefix)
            if (userPart.isNotEmpty()) {
                append(" U: ").append(userPart)
            }
            if (assistantPart.isNotEmpty()) {
                append(" | A: ").append(assistantPart)
            }
            if (artifactSuffix.isNotEmpty()) {
                append(artifactSuffix)
            }
        }
        return truncateClean(line, maxChars)
    }

    private fun summarizeUserIntent(rawUser: String, maxChars: Int): String {
        if (rawUser.isBlank()) return ""
        val docMatch = DOCUMENT_NAME_ATTR_REGEX.find(rawUser)
        val stripped = if (docMatch != null) {
            val closeDocIdx = rawUser.indexOf("</document>", docMatch.range.last, ignoreCase = true)
            val tail = if (closeDocIdx >= 0) {
                rawUser.substring(closeDocIdx + "</document>".length).trim()
            } else {
                ""
            }
            val docLabel = "[doc:${docMatch.groupValues[1]}]"
            if (tail.isNotEmpty()) "$docLabel $tail" else docLabel
        } else {
            rawUser
        }
        val withoutCode = replaceFencedCodeBlocksWithMarkers(stripped)
        return extractLeadSentence(withoutCode, maxChars)
    }

    private fun summarizeAssistantReply(rawAssistant: String, maxChars: Int): String {
        if (rawAssistant.isBlank()) return ""
        val withoutCode = replaceFencedCodeBlocksWithMarkers(rawAssistant)
        val sentences = splitBilingualSentences(withoutCode)
        if (sentences.isEmpty()) return truncateClean(collapseWhitespace(withoutCode), maxChars)
        return selectSalientSentences(sentences, maxChars, skipFirst = false)
    }

    private fun extractKeyArtifacts(text: String, toolHints: List<String>): String {
        val parts = ArrayList<String>(4)

        val codeMarkers = extractFencedCodeSummaries(text)
        if (codeMarkers.isNotEmpty()) {
            parts.add("code:${codeMarkers.take(2).joinToString(",")}")
        }

        val files = LinkedHashSet<String>()
        for (m in FILE_PATH_REGEX.findAll(text)) {
            files.add(m.value)
            if (files.size >= MAX_ARTIFACTS_PER_TURN) break
        }
        if (files.isNotEmpty()) {
            parts.add("files:${files.joinToString(",")}")
        }

        val numbers = LinkedHashSet<String>()
        for (m in NUMBER_TOKEN_REGEX.findAll(text)) {
            val v = m.value.trim()
            // Skip trivial single-digit ordinals unless attached to a unit.
            if (v.length >= 2 || v.any { !it.isDigit() }) {
                numbers.add(v)
                if (numbers.size >= MAX_ARTIFACTS_PER_TURN) break
            }
        }
        if (numbers.isNotEmpty()) {
            parts.add("vals:${numbers.joinToString(",")}")
        }

        val distinctTools = toolHints.filter { it.isNotBlank() }.distinct().take(2)
        if (distinctTools.isNotEmpty()) {
            parts.add(distinctTools.joinToString(","))
        }

        return parts.joinToString("; ")
    }

    internal fun extractFencedCodeSummaries(text: String): List<String> {
        if (!text.contains("```")) return emptyList()
        val summaries = ArrayList<String>(2)
        var cursor = 0
        while (cursor < text.length && summaries.size < 3) {
            val open = text.indexOf("```", cursor)
            if (open < 0) break
            val headerEnd = text.indexOf('\n', open + 3).let { if (it < 0) text.length else it }
            val lang = text.substring(open + 3, headerEnd).trim().take(16).ifEmpty { "code" }
            val close = text.indexOf("```", headerEnd)
            val bodyEnd = if (close >= 0) close else text.length
            val codeBody = if (headerEnd < bodyEnd) text.substring(headerEnd, bodyEnd).trim() else ""
            val lineCount = if (codeBody.isEmpty()) 0 else codeBody.count { it == '\n' } + 1
            val symbol = CODE_SYMBOL_REGEX.find(codeBody)?.groupValues?.getOrNull(1)
            val marker = buildString {
                append(lang)
                if (symbol != null) append('(').append(symbol).append(')')
                if (lineCount > 0) append(':').append(lineCount).append('L')
            }
            summaries.add(marker)
            cursor = if (close >= 0) close + 3 else text.length
        }
        return summaries
    }

    private fun replaceFencedCodeBlocksWithMarkers(text: String): String {
        if (!text.contains("```")) return text
        val sb = StringBuilder(text.length)
        var cursor = 0
        while (cursor < text.length) {
            val open = text.indexOf("```", cursor)
            if (open < 0) {
                sb.append(text, cursor, text.length)
                break
            }
            sb.append(text, cursor, open)
            val headerEnd = text.indexOf('\n', open + 3).let { if (it < 0) text.length else it }
            val lang = text.substring(open + 3, headerEnd).trim().take(16).ifEmpty { "code" }
            val close = text.indexOf("```", headerEnd)
            val bodyEnd = if (close >= 0) close else text.length
            val codeBody = if (headerEnd < bodyEnd) text.substring(headerEnd, bodyEnd).trim() else ""
            val lineCount = if (codeBody.isEmpty()) 0 else codeBody.count { it == '\n' } + 1
            val symbol = CODE_SYMBOL_REGEX.find(codeBody)?.groupValues?.getOrNull(1)
            sb.append('[').append(lang)
            if (symbol != null) sb.append(' ').append(symbol)
            if (lineCount > 0) sb.append(", ").append(lineCount).append(" lines")
            sb.append(']')
            cursor = if (close >= 0) close + 3 else text.length
        }
        return sb.toString()
    }

    private fun extractCompactToolReference(text: String): String {
        val blocks = parseToolResponseBlocks(text)
        if (blocks.isNotEmpty()) {
            return "tool:" + blocks.map { it.name.ifBlank { "tool" } }.distinct().take(2).joinToString(",")
        }
        val env = extractUntrustedEnvelope(text)
        if (env != null) {
            return "src:${env.source.take(32)}"
        }
        return "tool"
    }

    /**
     * Splits text into clean bilingual (ZH + EN) sentences across `.`, `!`, `?`,
     * `。`, `！`, `？`, `；`, and line breaks.
     */
    internal fun splitBilingualSentences(text: String): List<String> {
        val out = ArrayList<String>()
        val cur = StringBuilder()
        var i = 0
        while (i < text.length) {
            val ch = text[i]
            if (ch == '\n' || ch == '\r') {
                val s = collapseWhitespace(cur.toString())
                if (s.isNotEmpty()) out.add(s)
                cur.setLength(0)
                i++
                continue
            }
            cur.append(ch)
            val isCjkStop = ch == '\u3002' || ch == '\uFF01' || ch == '\uFF1F' || ch == '\uFF1B'
            val isAsciiStop = (ch == '.' || ch == '!' || ch == '?') &&
                (i + 1 >= text.length || text[i + 1].isWhitespace()) &&
                // Avoid splitting decimals like "3.14" or version numbers like "v0.5.13"
                !(ch == '.' && i > 0 && text[i - 1].isDigit() && i + 1 < text.length && text[i + 1].isDigit())
            if (isCjkStop || isAsciiStop) {
                val s = collapseWhitespace(cur.toString())
                if (s.isNotEmpty()) out.add(s)
                cur.setLength(0)
            }
            i++
        }
        val tail = collapseWhitespace(cur.toString())
        if (tail.isNotEmpty()) out.add(tail)
        return out
    }

    private fun selectSalientSentences(
        sentences: List<String>,
        maxChars: Int,
        skipFirst: Boolean,
    ): String {
        val candidates = if (skipFirst && sentences.size > 1) sentences.drop(1) else sentences
        if (candidates.isEmpty()) return ""

        // Score sentences deterministically: lead sentence gets priority, then
        // sentences containing numbers, URLs, file names, or conclusion cues.
        data class ScoredSentence(val idx: Int, val text: String, val score: Int)
        val scored = candidates.mapIndexed { idx, s ->
            var score = 0
            if (idx == 0) score += 6
            if (idx == candidates.lastIndex && candidates.size > 1) score += 2
            if (NUMBER_TOKEN_REGEX.containsMatchIn(s)) score += 3
            if (FILE_PATH_REGEX.containsMatchIn(s)) score += 3
            if (URL_REGEX.containsMatchIn(s)) score += 2
            if (ZH_CONCLUSION_CUES.any { s.contains(it) } ||
                s.contains("summary", ignoreCase = true) ||
                s.contains("conclusion", ignoreCase = true) ||
                s.contains("therefore", ignoreCase = true) ||
                s.contains("fixed", ignoreCase = true) ||
                s.contains("result", ignoreCase = true)
            ) {
                score += 3
            }
            if (s.length in 16..180) score += 1
            ScoredSentence(idx, s, score)
        }

        val picked = ArrayList<ScoredSentence>()
        var remaining = maxChars
        for (item in scored.sortedWith(compareByDescending<ScoredSentence> { it.score }.thenBy { it.idx })) {
            val cost = item.text.length + if (picked.isEmpty()) 0 else 1
            if (cost <= remaining) {
                picked.add(item)
                remaining -= cost
            } else if (picked.isEmpty()) {
                picked.add(item.copy(text = truncateClean(item.text, remaining)))
                break
            }
            if (remaining < 24) break
        }
        picked.sortBy { it.idx }
        return picked.joinToString(" ") { it.text }
    }

    private fun extractLeadSentence(text: String, maxChars: Int): String {
        val sentences = splitBilingualSentences(text)
        val lead = sentences.firstOrNull() ?: collapseWhitespace(text)
        return truncateClean(lead, maxChars)
    }

    private fun extractDistinctUrls(text: String, limit: Int): List<String> {
        val out = LinkedHashSet<String>(limit)
        for (match in URL_REGEX.findAll(text)) {
            val cleaned = match.value.trimEnd('.', ',', ';', ':', '!', '?', ')', ']')
            if (cleaned.isNotEmpty()) {
                out.add(cleaned)
                if (out.size >= limit) break
            }
        }
        return out.toList()
    }

    private fun shortenUrl(url: String, maxChars: Int): String {
        val noScheme = url.removePrefix("https://").removePrefix("http://")
        return truncateClean(noScheme, maxChars)
    }

    private fun parseXmlAttributes(tagHeader: String): Map<String, String> {
        val map = LinkedHashMap<String, String>(4)
        for (m in ATTR_REGEX.findAll(tagHeader)) {
            map[m.groupValues[1].lowercase()] = m.groupValues[2]
        }
        return map
    }

    private fun sanitizeTagAttr(raw: String): String {
        val sb = StringBuilder(raw.length)
        for (ch in raw) {
            if (ch in 'a'..'z' || ch in 'A'..'Z' || ch in '0'..'9' || ch == '_' || ch == '-' || ch == '.') {
                sb.append(ch)
            }
        }
        return sb.toString().ifEmpty { "tool" }
    }

    private fun collapseWhitespace(text: String): String {
        val sb = StringBuilder(text.length)
        var prevSpace = false
        for (ch in text) {
            if (ch.isWhitespace()) {
                if (sb.isNotEmpty() && !prevSpace) {
                    sb.append(' ')
                    prevSpace = true
                }
            } else {
                sb.append(ch)
                prevSpace = false
            }
        }
        if (sb.isNotEmpty() && sb[sb.length - 1] == ' ') {
            sb.setLength(sb.length - 1)
        }
        return sb.toString()
    }

    private fun truncateClean(text: String, maxChars: Int): String {
        if (maxChars <= 0) return ""
        if (text.length <= maxChars) return text
        if (maxChars <= 3) {
            var cut = maxChars
            if (cut > 0 && cut < text.length && Character.isHighSurrogate(text[cut - 1])) {
                cut--
            }
            return text.substring(0, cut)
        }
        var cut = maxChars - 1
        if (cut > 0 && cut < text.length && Character.isHighSurrogate(text[cut - 1])) {
            cut--
        }
        return text.substring(0, cut).trimEnd() + "…"
    }

    private fun assembleMessages(
        systemPrompt: String?,
        history: List<LocalServerChatClient.ChatMessage>,
        currentMessages: List<LocalServerChatClient.ChatMessage>,
    ): List<LocalServerChatClient.ChatMessage> {
        val out = ArrayList<LocalServerChatClient.ChatMessage>(history.size + currentMessages.size + 1)
        if (systemPrompt != null) {
            out.add(LocalServerChatClient.ChatMessage.System(systemPrompt))
        }
        out.addAll(history)
        out.addAll(currentMessages)
        return out
    }
}
