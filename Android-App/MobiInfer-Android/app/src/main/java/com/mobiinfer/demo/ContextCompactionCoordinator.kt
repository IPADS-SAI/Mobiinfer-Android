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
    private val expectedChatSystemPrompt: () -> String,
    private val chatSystemPrompt: () -> String,
    private val captureReplayTarget: () -> ConversationReplay.Target?,
    private val capturePendingRestoreGeneration: () -> Long,
    private val onCompactionRestored: (ConversationReplay.Target?, List<ChatHistoryTurn>, Long) -> Boolean,
    private val onEnableInput: (Boolean) -> Unit,
) {
    private var compactJob: Job? = null
    private val sessionTracker = SessionCompactionTracker()
    private val compactPreview = ManualCompactPreview(activity.lifecycleScope)

    val isCompacting: Boolean
        get() = compactJob?.isActive == true

    fun cancel(): Job? {
        val job = compactJob
        compactJob = null
        compactPreview.cancel()
        job?.cancel()
        return job
    }

    fun resetSessionState() {
        compactPreview.cancel()
        sessionTracker.reset()
    }

    /**
     * Immutable snapshot of everything [planManualCompaction] needs. Captured on
     * the caller/main thread; [toPlan] is pure and may run on a worker thread.
     */
    private data class PlanCapture(
        val isBusy: Boolean,
        val isChatModelReady: Boolean,
        val rawMessages: List<ChatMessage>,
        val systemPrompt: String?,
        val contextSize: Int,
        val toolSchemasJson: String?,
        val existingCompactedTurns: List<ChatHistoryTurn>?,
        val existingCoveredRawTurnCount: Int,
    )

    private fun captureCurrentPlan(conversationId: String?, loadToken: Long): PlanCapture {
        val busyNow = isBusy() || isCompacting
        val modelReadyNow = isChatModelReady()
        val existing = sessionTracker.snapshotFor(conversationId, loadToken)
        val rawMessages = if (!busyNow && modelReadyNow) {
            // Copy the UI list so a background computation never reads a list
            // that the main thread may append to while folding a long history.
            currentConversationMessages().toList()
        } else {
            emptyList()
        }
        val appCtx = activity.applicationContext
        val toolEnabled = if (!busyNow && modelReadyNow) LlamaEngine.isImageToolEnabled(appCtx) else false
        val toolSchemasPreview = if (!busyNow && modelReadyNow) {
            agentToolsCoordinator.composeToolSchemasJson(toolEnabled, showBudgetNotice = false)
        } else {
            null
        }
        val systemPrompt = if (!busyNow && modelReadyNow) expectedChatSystemPrompt() else null
        val contextSize = if (!busyNow && modelReadyNow) resolveEffectiveContextSize() else 0
        return PlanCapture(
            isBusy = busyNow,
            isChatModelReady = modelReadyNow,
            rawMessages = rawMessages,
            systemPrompt = systemPrompt,
            contextSize = contextSize,
            toolSchemasJson = toolSchemasPreview,
            existingCompactedTurns = existing?.compactedTurns,
            existingCoveredRawTurnCount = existing?.coveredRawTurnCount ?: 0,
        )
    }

    private fun PlanCapture.toPlan(): ManualCompactPlan = planManualCompaction(
        isBusy = isBusy,
        isChatModelReady = isChatModelReady,
        rawTurns = if (!isBusy && isChatModelReady) {
            ConversationStore.toHistoryTurns(rawMessages)
        } else {
            emptyList()
        },
        systemPrompt = systemPrompt,
        contextSize = contextSize,
        toolSchemasJson = toolSchemasJson,
        existingCompactedTurns = existingCompactedTurns,
        existingCoveredRawTurnCount = existingCoveredRawTurnCount,
    )

    private fun evaluateCurrentPlan(
        conversationId: String?,
        loadToken: Long,
    ): ManualCompactPlan = captureCurrentPlan(conversationId, loadToken).toPlan()

    fun canCompactNow(): Boolean =
        evaluateCurrentPlan(
            conversationId = currentConversationId(),
            loadToken = currentConversationLoadToken(),
        ) is ManualCompactPlan.Ready

    /**
     * Drawer-menu eligibility preview: captures on the main thread and runs the
     * exact same planner off-main. A newer preview supersedes this request and
     * stale conversation/loadToken results are dropped. The caller keeps the
     * compact button neutral while the result is pending; the authoritative
     * plan for an actual click is still computed in [compactActiveConversation].
     */
    fun requestCanCompactNow(onResult: (Boolean) -> Unit) {
        val conversationId = currentConversationId()
        val loadToken = currentConversationLoadToken()
        val capture = captureCurrentPlan(conversationId, loadToken)
        // These captured fields make planManualCompaction return Blocked
        // immediately (BUSY / NO_MODEL_LOADED / TOO_SHORT). Report the exact
        // negative synchronously so busy/short chats settle without a pending
        // interval instead of waiting for a worker round-trip.
        if (capture.isBusy || !capture.isChatModelReady || capture.rawMessages.isEmpty()) {
            compactPreview.cancel()
            onResult(false)
            return
        }
        compactPreview.request(
            compute = { capture.toPlan() is ManualCompactPlan.Ready },
            onResult = { ready ->
                if (!activity.isDestroyed && !activity.isFinishing &&
                    conversationId == currentConversationId() &&
                    loadToken == currentConversationLoadToken()
                ) {
                    onResult(ready)
                }
            },
        )
    }

    fun compactActiveConversation() {
        // A preview computed for the pre-compaction state becomes stale.
        compactPreview.cancel()
        val convId = currentConversationId()
        val loadToken = currentConversationLoadToken()
        val plan = evaluateCurrentPlan(
            conversationId = convId,
            loadToken = loadToken,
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
    ) {
        val appCtx = activity.applicationContext
        val engine = engineProvider()
        val replayTarget = captureReplayTarget()
        val capturedRestoreGen = capturePendingRestoreGeneration()
        onEnableInput(false)
        compactJob = activity.lifecycleScope.launch(Dispatchers.Main) {
            val selfJob = coroutineContext[Job]
            try {
                val prompt = chatSystemPrompt()
                withContext(Dispatchers.IO) {
                    val toolEnabled = LlamaEngine.isImageToolEnabled(appCtx)
                    if (agentToolsCoordinator.isAnyToolEnabled()) {
                        agentToolsCoordinator.syncAndDiscoverEnabledMcpServers()
                    }
                    val toolSchemas = agentToolsCoordinator.composeToolSchemasJson(toolEnabled)
                    engine.resetAndRestoreConversation(
                        turns = plan.compactedTurns,
                        systemPrompt = prompt,
                        toolEnabled = toolEnabled,
                        toolSchemasOverride = toolSchemas,
                    )
                }
                if (activity.isDestroyed || activity.isFinishing) return@launch
                if (loadToken != currentConversationLoadToken() || conversationId != currentConversationId()) {
                    return@launch
                }
                if (!onCompactionRestored(replayTarget, plan.compactedTurns, capturedRestoreGen)) return@launch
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

        internal fun toBridgeMessages(turns: List<ChatHistoryTurn>): List<LocalServerChatClient.ChatMessage> =
            ServerFirstChatBridge.restoreMessagesFromHistoryTurns(turns)

        internal fun toHistoryTurns(messages: List<LocalServerChatClient.ChatMessage>): List<ChatHistoryTurn> =
            ServerFirstChatBridge.messagesToHistoryTurns(messages)

        internal fun fitHistoryForEagerReplay(
            turns: List<ChatHistoryTurn>,
            contextSize: Int,
            toolSchemasJson: String?,
        ): List<ChatHistoryTurn> {
            if (contextSize <= 0 || turns.isEmpty()) return turns
            val systemTurns = turns.filter { it.role == "system" }
            val result = ContextFolder.fold(
                systemPrompt = systemTurns.joinToString("\n") { it.text },
                history = toBridgeMessages(turns),
                currentMessages = emptyList(),
                contextSize = contextSize,
                toolSchemasJson = toolSchemasJson,
            )
            check(result.stats.foldedEstTokens < contextSize) {
                "Conversation history exceeds the available context size for replay"
            }
            return if (result.stats.didFold) systemTurns + toHistoryTurns(result.messages) else turns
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

            val nonSystemRawTurns = rawTurns.filter {
                it.role == "user" || it.role == "assistant" || it.role == "tool"
            }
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
