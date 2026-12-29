package com.mobiinfer.demo

import android.util.Log
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.mobiinfer.demo.tools.AgentToolsCoordinator
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale

/**
 * Coordinates user-triggered manual context compaction ("Compact Context" in the
 * conversation drawer) without mutating visible chat history or persisted
 * transcripts in [ConversationStore].
 *
 * Uses [ContextFolder.fold] with `forceCompact = true` to deterministically fold
 * the active conversation turns into a compact `[Earlier Conversation Summary]`
 * anchor pair (preserving multimodal image turns verbatim), then applies the
 * compacted history to [LlamaEngine.resetAndRestoreConversation] so both
 * Server-First and legacy JNI backends immediately benefit from the smaller
 * context footprint.
 */
internal class ContextCompactionCoordinator(
    private val activity: AppCompatActivity,
    private val isBusy: () -> Boolean,
    private val isChatModelReady: () -> Boolean,
    private val isEngineReady: () -> Boolean,
    private val engineProvider: () -> LlamaEngine,
    private val agentToolsCoordinator: AgentToolsCoordinator,
    private val currentConversationId: () -> String?,
    private val currentConversationLoadToken: () -> Long,
    private val currentConversationMessages: () -> List<ChatMessage>,
    private val chatSystemPrompt: () -> String,
    private val onClearPendingRestore: () -> Unit,
    private val onEnableInput: (Boolean) -> Unit,
) {
    private var compactJob: Job? = null
    private val sessionTracker = SessionCompactionTracker()

    val isCompacting: Boolean
        get() = compactJob?.isActive == true

    fun cancel() {
        compactJob?.cancel()
        compactJob = null
    }

    fun resetSessionState() {
        sessionTracker.reset()
    }

    fun canCompactNow(): Boolean {
        if (isBusy() || isCompacting || !isChatModelReady()) return false
        val convId = currentConversationId()
        val loadToken = currentConversationLoadToken()
        val existing = sessionTracker.snapshotFor(convId, loadToken)
        val rawTurns = ConversationStore.toHistoryTurns(currentConversationMessages())
        val contextSize = resolveEffectiveContextSize()
        return planManualCompaction(
            isBusy = false,
            isChatModelReady = true,
            rawTurns = rawTurns,
            systemPrompt = chatSystemPrompt(),
            contextSize = contextSize,
            existingCompactedTurns = existing?.compactedTurns,
            existingCoveredRawTurnCount = existing?.coveredRawTurnCount ?: 0,
        ) is ManualCompactPlan.Ready
    }

    fun compactActiveConversation() {
        val busyNow = isBusy() || isCompacting
        val modelReadyNow = isChatModelReady()
        val convId = currentConversationId()
        val loadToken = currentConversationLoadToken()
        val existing = sessionTracker.snapshotFor(convId, loadToken)
        val rawTurns = if (!busyNow && modelReadyNow) {
            ConversationStore.toHistoryTurns(currentConversationMessages())
        } else {
            emptyList()
        }
        val appCtx = activity.applicationContext
        val toolEnabled = if (!busyNow && modelReadyNow) LlamaEngine.isImageToolEnabled(appCtx) else false
        val toolSchemasPreview = if (!busyNow && modelReadyNow) {
            agentToolsCoordinator.composeToolSchemasJson(toolEnabled)
        } else {
            null
        }
        val systemPrompt = if (!busyNow && modelReadyNow) chatSystemPrompt() else null
        val contextSize = if (!busyNow && modelReadyNow) resolveEffectiveContextSize() else 0

        val plan = planManualCompaction(
            isBusy = busyNow,
            isChatModelReady = modelReadyNow,
            rawTurns = rawTurns,
            systemPrompt = systemPrompt,
            contextSize = contextSize,
            toolSchemasJson = toolSchemasPreview,
            existingCompactedTurns = existing?.compactedTurns,
            existingCoveredRawTurnCount = existing?.coveredRawTurnCount ?: 0,
        )
        when (plan) {
            is ManualCompactPlan.Blocked -> {
                Toast.makeText(activity, blockReasonToastRes(plan.reason), Toast.LENGTH_SHORT).show()
                return
            }
            is ManualCompactPlan.Ready -> {
                applyCompactionPlan(
                    plan = plan,
                    conversationId = convId,
                    loadToken = loadToken,
                    systemPrompt = systemPrompt.orEmpty(),
                )
            }
        }
    }

    private fun resolveEffectiveContextSize(): Int {
        val loaded = runCatchingNonCancellation { engineProvider().currentLoadedContextSize }.getOrDefault(0)
        return loaded.takeIf { it > 0 } ?: LlamaEngine.getContextSize(activity.applicationContext)
    }

    private fun applyCompactionPlan(
        plan: ManualCompactPlan.Ready,
        conversationId: String?,
        loadToken: Long,
        systemPrompt: String,
    ) {
        val appCtx = activity.applicationContext
        val engine = engineProvider()
        onEnableInput(false)
        compactJob = activity.lifecycleScope.launch(Dispatchers.Main) {
            val selfJob = coroutineContext[Job]
            try {
                withContext(Dispatchers.IO) {
                    val toolEnabled = LlamaEngine.isImageToolEnabled(appCtx)
                    if (agentToolsCoordinator.isAnyToolEnabled()) {
                        agentToolsCoordinator.syncAndDiscoverEnabledMcpServers()
                    }
                    val toolSchemas = agentToolsCoordinator.composeToolSchemasJson(toolEnabled)
                    engine.resetAndRestoreConversation(
                        turns = plan.compactedTurns,
                        systemPrompt = systemPrompt,
                        toolEnabled = toolEnabled,
                        toolSchemasOverride = toolSchemas,
                    )
                }
                if (activity.isDestroyed || activity.isFinishing) return@launch
                if (loadToken != currentConversationLoadToken() || conversationId != currentConversationId()) {
                    return@launch
                }
                onClearPendingRestore()
                sessionTracker.record(
                    conversationId = conversationId,
                    loadToken = loadToken,
                    compactedTurns = plan.compactedTurns,
                    coveredRawTurnCount = plan.coveredRawTurnCount,
                )
                val savedLabel = formatSavedTokens(plan.stats.savedEstTokens)
                val logMsg = "manual compaction applied: foldedTurns=${plan.stats.foldedTurns}, " +
                    "estTokens=${plan.stats.originalEstTokens}->${plan.stats.foldedEstTokens}, saved=$savedLabel"
                Log.i(TAG, logMsg)
                RuntimeLogBuffer.log("context-fold", logMsg)
                CriticalLog.log("chat", logMsg)
                Toast.makeText(
                    activity,
                    activity.getString(R.string.compact_context_success_toast, savedLabel),
                    Toast.LENGTH_SHORT,
                ).show()
            } catch (e: CancellationException) {
                throw e
            } catch (e: DualStackBusyException) {
                Log.i(TAG, "Manual context compaction blocked while image stack is busy: ${e.message}")
                if (!activity.isDestroyed && !activity.isFinishing) {
                    val msg = if (ImageLocalApiController.isBusy) {
                        activity.getString(R.string.image_api_busy_interactive_conflict)
                    } else {
                        activity.getString(R.string.chat_image_busy_conflict)
                    }
                    Toast.makeText(activity, msg, Toast.LENGTH_LONG).show()
                }
            } catch (e: Exception) {
                Log.w(TAG, "Manual context compaction failed", e)
                CriticalLog.log("chat", "manual compaction failed: ${e.javaClass.simpleName}")
                if (!activity.isDestroyed && !activity.isFinishing &&
                    loadToken == currentConversationLoadToken() &&
                    conversationId == currentConversationId()
                ) {
                    Toast.makeText(activity, R.string.compact_context_failed_toast, Toast.LENGTH_SHORT).show()
                }
            } finally {
                withContext(NonCancellable + Dispatchers.Main) {
                    if (compactJob === selfJob) {
                        compactJob = null
                        if (!activity.isDestroyed && !activity.isFinishing && isEngineReady() && !isBusy()) {
                            onEnableInput(true)
                        }
                    }
                }
            }
        }
    }

    internal enum class ManualCompactBlockReason {
        BUSY,
        NO_MODEL_LOADED,
        TOO_SHORT,
        ALREADY_COMPACT,
    }

    internal sealed class ManualCompactPlan {
        data class Blocked(val reason: ManualCompactBlockReason) : ManualCompactPlan()
        data class Ready(
            val compactedTurns: List<ChatHistoryTurn>,
            val stats: ContextFolder.FoldStats,
            val coveredRawTurnCount: Int,
        ) : ManualCompactPlan()
    }

    internal data class CompactedSessionSnapshot(
        val conversationId: String?,
        val loadToken: Long,
        val compactedTurns: List<ChatHistoryTurn>,
        val coveredRawTurnCount: Int,
    )

    /**
     * Tracks the active compacted prefix for the current conversation session so
     * repeated clicks on "Compact Context" are idempotent when no new turns have
     * been added, and incremental compactions after additional turns accurately
     * measure only newly freed tokens.
     */
    internal class SessionCompactionTracker {
        private var current: CompactedSessionSnapshot? = null

        fun snapshotFor(conversationId: String?, loadToken: Long): CompactedSessionSnapshot? =
            current?.takeIf { it.conversationId == conversationId && it.loadToken == loadToken }

        fun record(
            conversationId: String?,
            loadToken: Long,
            compactedTurns: List<ChatHistoryTurn>,
            coveredRawTurnCount: Int,
        ) {
            current = CompactedSessionSnapshot(
                conversationId = conversationId,
                loadToken = loadToken,
                compactedTurns = compactedTurns.toList(),
                coveredRawTurnCount = coveredRawTurnCount,
            )
        }

        fun reset() {
            current = null
        }
    }

    companion object {
        private const val TAG = "ContextCompactCoord"
        internal const val MIN_TURNS_FOR_MANUAL_COMPACT: Int = 2
        private const val DEFAULT_FALLBACK_CONTEXT_SIZE: Int = 4096

        internal fun blockReasonToastRes(reason: ManualCompactBlockReason): Int = when (reason) {
            ManualCompactBlockReason.BUSY -> R.string.compact_context_busy_toast
            ManualCompactBlockReason.NO_MODEL_LOADED -> R.string.compact_context_no_model_toast
            ManualCompactBlockReason.TOO_SHORT -> R.string.compact_context_too_short_toast
            ManualCompactBlockReason.ALREADY_COMPACT -> R.string.compact_context_already_compact_toast
        }

        /**
         * Formats freed token counts concisely for user toasts:
         * `>= 1000` -> `1.4K`, `< 1000` -> `420`.
         */
        internal fun formatSavedTokens(savedTokens: Int): String {
            val safe = savedTokens.coerceAtLeast(1)
            return if (safe >= 1000) {
                String.format(Locale.US, "%.1fK", safe / 1000.0)
            } else {
                safe.toString()
            }
        }

        internal fun toBridgeMessages(turns: List<ChatHistoryTurn>): List<LocalServerChatClient.ChatMessage> {
            val out = ArrayList<LocalServerChatClient.ChatMessage>(turns.size)
            for (turn in turns) {
                when (turn.role) {
                    "user" -> out.add(
                        LocalServerChatClient.ChatMessage.User(
                            text = turn.text,
                            imageDataUris = turn.imageUris,
                        )
                    )
                    "assistant" -> out.add(
                        LocalServerChatClient.ChatMessage.Assistant(
                            content = ServerFirstChatBridge.stripThinkBlock(turn.text),
                        )
                    )
                }
            }
            return out
        }

        internal fun toHistoryTurns(messages: List<LocalServerChatClient.ChatMessage>): List<ChatHistoryTurn> {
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
                        val content = msg.content.orEmpty()
                        if (content.isNotEmpty()) {
                            out.add(ChatHistoryTurn(role = "assistant", text = content))
                        }
                    }
                    is LocalServerChatClient.ChatMessage.Tool -> {
                        if (msg.content.isNotEmpty()) {
                            out.add(ChatHistoryTurn(role = "user", text = msg.content))
                        }
                    }
                    is LocalServerChatClient.ChatMessage.System -> Unit
                }
            }
            return out
        }

        /**
         * Pure, deterministic planner for manual context compaction.
         *
         * Evaluates all preconditions (busy generation, model readiness, repeated
         * compact idempotency, minimum turn count) and runs [ContextFolder.fold]
         * with `forceCompact = true` so the caller gets the exact compacted turns
         * and estimated saved tokens before mutating engine state.
         */
        internal fun planManualCompaction(
            isBusy: Boolean,
            isChatModelReady: Boolean,
            rawTurns: List<ChatHistoryTurn>,
            systemPrompt: String?,
            contextSize: Int,
            toolSchemasJson: String? = null,
            existingCompactedTurns: List<ChatHistoryTurn>? = null,
            existingCoveredRawTurnCount: Int = 0,
            policy: ContextCompressionPolicy = ContextCompressionPolicy.DEFAULT,
        ): ManualCompactPlan {
            if (isBusy) return ManualCompactPlan.Blocked(ManualCompactBlockReason.BUSY)
            if (!isChatModelReady) return ManualCompactPlan.Blocked(ManualCompactBlockReason.NO_MODEL_LOADED)

            val nonSystemRawTurns = rawTurns.filter { it.role == "user" || it.role == "assistant" }
            val hasValidExisting = existingCompactedTurns != null &&
                existingCompactedTurns.isNotEmpty() &&
                existingCoveredRawTurnCount in 1..nonSystemRawTurns.size

            val effectiveTurns: List<ChatHistoryTurn> = if (hasValidExisting) {
                if (nonSystemRawTurns.size == existingCoveredRawTurnCount) {
                    return ManualCompactPlan.Blocked(ManualCompactBlockReason.ALREADY_COMPACT)
                }
                existingCompactedTurns!! + nonSystemRawTurns.subList(existingCoveredRawTurnCount, nonSystemRawTurns.size)
            } else {
                nonSystemRawTurns
            }

            val bridgeMessages = toBridgeMessages(effectiveTurns)
            val logicalTurns = ContextFolder.groupIntoTurns(bridgeMessages)
            if (!hasValidExisting && logicalTurns.size < MIN_TURNS_FOR_MANUAL_COMPACT) {
                return ManualCompactPlan.Blocked(ManualCompactBlockReason.TOO_SHORT)
            }
            if (logicalTurns.size < MIN_TURNS_FOR_MANUAL_COMPACT) {
                return ManualCompactPlan.Blocked(ManualCompactBlockReason.ALREADY_COMPACT)
            }

            val effectivePolicy = if (policy.enabled) policy else ContextCompressionPolicy.DEFAULT
            val sentinelUser = LocalServerChatClient.ChatMessage.User("")
            val foldResult = ContextFolder.fold(
                systemPrompt = systemPrompt,
                history = bridgeMessages,
                currentUserMessage = sentinelUser,
                contextSize = contextSize.takeIf { it > 0 } ?: DEFAULT_FALLBACK_CONTEXT_SIZE,
                policy = effectivePolicy,
                toolSchemasJson = toolSchemasJson,
                forceCompact = true,
            )

            if (!foldResult.stats.didFold || foldResult.stats.savedEstTokens <= 0) {
                return ManualCompactPlan.Blocked(ManualCompactBlockReason.ALREADY_COMPACT)
            }

            val strippedMessages = foldResult.messages
                .let { list ->
                    if (list.firstOrNull() is LocalServerChatClient.ChatMessage.System) list.drop(1) else list
                }
                .let { list ->
                    if (list.lastOrNull() == sentinelUser) list.dropLast(1) else list
                }
            val compactedTurns = toHistoryTurns(strippedMessages)
            if (compactedTurns.isEmpty()) {
                return ManualCompactPlan.Blocked(ManualCompactBlockReason.ALREADY_COMPACT)
            }

            return ManualCompactPlan.Ready(
                compactedTurns = compactedTurns,
                stats = foldResult.stats,
                coveredRawTurnCount = nonSystemRawTurns.size,
            )
        }
    }
}
