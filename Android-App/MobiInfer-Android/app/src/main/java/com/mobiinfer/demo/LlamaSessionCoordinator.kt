package com.mobiinfer.demo

import android.content.Context
import android.util.Log
import com.mobiinfer.demo.diagnostics.SessionLifecycleTracker
import com.mobiinfer.demo.imagegen.SystemPrompts
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.withContext

/**
 * Coordinates conversation session state (system prompt installation, context
 * reset, conversation history restore, bridge-to-native sync, and live KV
 * snapshot controls) for [LlamaEngine].
 */
internal class LlamaSessionCoordinator(
    private val context: Context?,
    private val llamaDispatcher: CoroutineDispatcher,
    private val serverFirstBridge: ServerFirstChatBridge,
    private val pendingNativeImages: MutableList<ByteArray>,
    private val lifecycleTracker: SessionLifecycleTracker,
    private val isNativeLoaded: () -> Boolean,
    private val isReady: () -> Boolean,
    private val currentState: () -> LlamaState,
    private val setState: (LlamaState) -> Unit,
    private val isReadyForSystemPrompt: () -> Boolean,
    private val setReadyForSystemPrompt: (Boolean) -> Unit,
    private val setAppliedSystemPrompt: (String?) -> Unit,
    private val setPendingNativeVideoPrefill: (Boolean) -> Unit,
    private val setLastServerTurnMetrics: (ServerFirstChatBridge.TurnPerformanceMetrics?) -> Unit,
    private val setNativeHistorySyncedWithBridge: (Boolean) -> Unit,
    private val readUriBytes: (String) -> ByteArray?,
    private val nativeConfigureKvSnapshots: (String, Boolean, Long) -> Unit,
    private val nativeGetKvSnapshotStats: () -> LongArray,
    private val nativeClearKvSnapshots: () -> Boolean,
    private val chatTemplateNative: () -> String?,
    private val setToolSchemasNative: (String?) -> Unit,
    private val processSystemPromptNative: (String) -> Int,
    private val processSystemPromptKeepStateNative: (String) -> Int,
    private val fullResetNative: () -> Unit,
    private val restoreHistoryNative: (Array<String>, Array<String>, IntArray, Array<ByteArray>) -> Int,
    private val nativeErrorSuffix: () -> String,
    private val consumePendingPressure: suspend () -> Unit,
    private val nativeMoeStats: () -> String = { "" },
    private val setVisionLoadedOnServer: (Boolean) -> Unit = {},
    private val eagerReplayContextSize: () -> Int = { 0 },
    private val logInfo: (String) -> Unit = { Log.i(TAG, it) },
    private val logWarn: (String, Throwable?) -> Unit = { msg, err ->
        if (err != null) Log.w(TAG, msg, err) else Log.w(TAG, msg)
    },
    private val logError: (String, Throwable?) -> Unit = { msg, err ->
        if (err != null) Log.e(TAG, msg, err) else Log.e(TAG, msg)
    },
) {
    companion object {
        private const val TAG = "LlamaEngine"

        internal fun resolveToolSchemasForTemplate(
            template: String?,
            toolEnabled: Boolean,
            toolSchemasOverride: String?,
        ): String? = if (SystemPrompts.templateSupportsTools(template)) {
            toolSchemasOverride ?: SystemPrompts.toolSchemasJson(toolEnabled)
        } else {
            null
        }
    }

    fun setKvSnapshotEnabledLive(enabled: Boolean) {
        RuntimeLogBuffer.log("kv-snapshot", "Enabled=$enabled")
        val ctx = context ?: return
        if (!isNativeLoaded()) return
        try {
            nativeConfigureKvSnapshots(
                LlamaEngine.kvSnapshotDir(ctx).absolutePath,
                enabled,
                ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_BYTES,
            )
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            logWarn("Failed to update live KV snapshot toggle", e)
        }
    }

    fun readKvSnapshotStats(): ModelPrefsStore.KvSnapshotStats {
        val raw = if (isNativeLoaded()) {
            runCatchingNonCancellation { nativeGetKvSnapshotStats() }.getOrNull()
        } else {
            null
        }
        return LlamaPerformanceStatsParser.parseKvSnapshotStats(raw)
    }

    fun clearKvSnapshots(): Boolean {
        if (isNativeLoaded()) {
            val cleared = runCatchingNonCancellation { nativeClearKvSnapshots() }.getOrDefault(false)
            if (cleared) {
                RuntimeLogBuffer.log("kv-snapshot", "Cleared snapshots (native)")
                return true
            }
        }
        val ctx = context ?: return false
        val cleared = LlamaEngineRuntimeHelpers.clearKvSnapshotsFallback(ctx.filesDir, ctx.cacheDir)
        if (cleared) {
            RuntimeLogBuffer.log("kv-snapshot", "Cleared snapshots (fallback)")
        } else {
            logWarn("Failed to clear KV snapshots (fallback)", null)
        }
        return cleared
    }

    suspend fun reapplySystemPromptOnDispatcher(prompt: String) = withContext(llamaDispatcher) {
        require(prompt.isNotBlank()) { "Cannot process empty system prompt!" }
        val state = currentState()
        if (state is LlamaState.ModelReady) {
            setState(LlamaState.ProcessingSystemPrompt)
        }
        try {
            processSystemPromptKeepStateNative(prompt).let { result ->
                if (result != 0) throw RuntimeException("Failed to apply system prompt: $result${nativeErrorSuffix()}")
            }
            setAppliedSystemPrompt(prompt)
            serverFirstBridge.setSystemPrompt(prompt)
        } finally {
            if (state is LlamaState.ModelReady) setState(LlamaState.ModelReady)
        }
        logInfo("System prompt re-applied mid-conversation")
    }

    suspend fun setSystemPromptOnDispatcher(prompt: String) = withContext(llamaDispatcher) {
        check(isReadyForSystemPrompt()) { "System prompt must be set RIGHT AFTER model loaded!" }
        val state = currentState()
        check(state is LlamaState.ModelReady) {
            "Cannot process system prompt in ${state.javaClass.simpleName}!"
        }

        logInfo("Sending system prompt...")
        setReadyForSystemPrompt(false)
        setState(LlamaState.ProcessingSystemPrompt)
        if (prompt.isNotBlank()) processSystemPromptNative(prompt).let { result ->
            if (result != 0) {
                RuntimeException("Failed to process system prompt: $result${nativeErrorSuffix()}").also {
                    setState(LlamaState.Error(it))
                    throw it
                }
            }
        }
        setAppliedSystemPrompt(prompt)
        serverFirstBridge.setSystemPrompt(prompt)
        logInfo("System prompt processed! Awaiting user prompt...")
        setState(LlamaState.ModelReady)
        consumePendingPressure()
    }

    suspend fun clearContextOnDispatcher() = withContext(llamaDispatcher) {
        check(isReady()) {
            "Cannot clear context in ${currentState().javaClass.simpleName}"
        }
        try {
            fullResetNative()
            syncVisionLoadedFromNativeStats()
        } catch (e: Exception) {
            logError("fullReset failed", e)
            setState(LlamaState.Error(e))
            throw e
        }
        setAppliedSystemPrompt(null)
        lifecycleTracker.recordContextReset("clear_context")
        serverFirstBridge.reset(clearSystemPrompt = true, clearToolSchemas = false)
        pendingNativeImages.clear()
        setPendingNativeVideoPrefill(false)
        setLastServerTurnMetrics(null)
        setNativeHistorySyncedWithBridge(true)
        setReadyForSystemPrompt(true)
        logInfo("Context fully reset - context recreated, ready for new conversation")
        consumePendingPressure()
    }

    private fun syncVisionLoadedFromNativeStats() {
        val statsJson = runCatchingNonCancellation { nativeMoeStats() }.getOrNull()
        val mmprojLoaded = MemoryPressureController.parseMmprojLoadedFromStats(statsJson)
        if (mmprojLoaded != null) {
            setVisionLoadedOnServer(mmprojLoaded)
        }
    }

    private fun applySystemPromptLocked(
        prompt: String,
        toolEnabled: Boolean,
        toolSchemasOverride: String? = null,
    ) {
        fullResetNative()
        syncVisionLoadedFromNativeStats()
        lifecycleTracker.recordContextReset("reset_with_system_prompt")
        setAppliedSystemPrompt(null)
        serverFirstBridge.reset(clearSystemPrompt = true, clearToolSchemas = true)
        pendingNativeImages.clear()
        setPendingNativeVideoPrefill(false)
        setLastServerTurnMetrics(null)
        setNativeHistorySyncedWithBridge(true)
        val template = runCatchingNonCancellation {
            chatTemplateNative()?.takeIf { it.isNotBlank() }
        }.getOrNull()
        val schemasJson = resolveToolSchemasForTemplate(
            template = template,
            toolEnabled = toolEnabled,
            toolSchemasOverride = toolSchemasOverride,
        )
        serverFirstBridge.setToolSchemas(schemasJson)
        try {
            setToolSchemasNative(schemasJson)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            logWarn("setToolSchemas failed", e)
        }
        if (prompt.isNotBlank()) processSystemPromptNative(prompt).let { result ->
            if (result != 0) {
                throw RuntimeException("Failed to process system prompt: $result")
            }
        }
        setAppliedSystemPrompt(prompt)
        serverFirstBridge.setSystemPrompt(prompt)
    }

    suspend fun resetContextWithSystemPromptOnDispatcher(
        prompt: String,
        toolEnabled: Boolean,
        toolSchemasOverride: String?,
    ) = withContext(llamaDispatcher) {
        check(isReady()) {
            "Cannot reset context in ${currentState().javaClass.simpleName}"
        }
        setReadyForSystemPrompt(false)
        setState(LlamaState.ProcessingSystemPrompt)
        try {
            applySystemPromptLocked(prompt, toolEnabled, toolSchemasOverride)
            setState(LlamaState.ModelReady)
            logInfo("Context reset and system prompt applied")
        } catch (e: Exception) {
            logError("resetContextWithSystemPrompt failed", e)
            setAppliedSystemPrompt(null)
            setState(LlamaState.Error(e))
            throw e
        }
        consumePendingPressure()
    }

    suspend fun resetAndRestoreConversationOnDispatcher(
        turns: List<ChatHistoryTurn>,
        systemPrompt: String?,
        toolEnabled: Boolean,
        toolSchemasOverride: String?,
    ) = withContext(llamaDispatcher) {
        check(isReady()) {
            "Cannot restore conversation in ${currentState().javaClass.simpleName}"
        }
        setReadyForSystemPrompt(false)
        setState(LlamaState.ProcessingSystemPrompt)
        try {
            if (systemPrompt != null) {
                applySystemPromptLocked(systemPrompt, toolEnabled, toolSchemasOverride)
            } else {
                fullResetNative()
                syncVisionLoadedFromNativeStats()
                lifecycleTracker.recordContextReset("reset_and_restore")
                setAppliedSystemPrompt(null)
                serverFirstBridge.reset(clearSystemPrompt = true, clearToolSchemas = false)
                pendingNativeImages.clear()
                setPendingNativeVideoPrefill(false)
                setLastServerTurnMetrics(null)
            }
            val turnsToRestore = LlamaEngineRuntimeHelpers.prependSystemPromptTurnIfNeeded(turns, systemPrompt)
            restoreTurnsLocked(turnsToRestore)
            setState(LlamaState.ModelReady)
        } catch (e: Exception) {
            logError("resetAndRestoreConversation failed", e)
            setAppliedSystemPrompt(null)
            setState(LlamaState.Error(e))
            throw e
        }
        consumePendingPressure()
    }

    suspend fun restoreConversationOnDispatcher(turns: List<ChatHistoryTurn>) = withContext(llamaDispatcher) {
        check(isReady()) {
            "Cannot restore conversation in ${currentState().javaClass.simpleName}"
        }
        // The native restore replaces its entire message list, including the system row.
        restoreTurnsLocked(
            LlamaEngineRuntimeHelpers.prependSystemPromptTurnIfNeeded(turns, serverFirstBridge.getSystemPrompt())
        )
        consumePendingPressure()
    }

    private fun restoreTurnsLocked(turns: List<ChatHistoryTurn>) {
        val fittedTurns = ContextCompactionCoordinator.fitHistoryForEagerReplay(
            turns = turns,
            contextSize = eagerReplayContextSize(),
            toolSchemasJson = serverFirstBridge.getToolSchemas(),
        )
        val payload = LlamaEngineRuntimeHelpers.prepareHistoryRestorePayload(
            turns = fittedTurns,
            readUriBytes = readUriBytes,
            onMissingUri = { uriString ->
                logWarn("restoreConversation: image URI no longer readable, skipping: $uriString", null)
            },
        )
        val result = restoreHistoryNative(
            payload.roles,
            payload.texts,
            payload.imageCounts,
            payload.images,
        )
        if (result != 0) {
            throw IllegalStateException("Failed to restore conversation (code: $result)")
        }
        serverFirstBridge.restoreTurns(payload.bridgeRestore)
        lifecycleTracker.recordSessionRecreated("restore_conversation")
        pendingNativeImages.clear()
        setPendingNativeVideoPrefill(false)
        setLastServerTurnMetrics(null)
        setNativeHistorySyncedWithBridge(true)
        logInfo("Restored conversation: ${fittedTurns.size} turns, ${payload.images.size} images")
    }

    fun syncBridgeHistoryToNativeLocked() {
        val textTurns = serverFirstBridge.snapshotTextTurnsForNativeSync()
        if (textTurns.isEmpty()) {
            setNativeHistorySyncedWithBridge(true)
            return
        }
        val roles = Array(textTurns.size) { textTurns[it].first }
        val texts = Array(textTurns.size) { textTurns[it].second }
        val counts = IntArray(textTurns.size) { 0 }
        val rc = restoreHistoryNative(roles, texts, counts, emptyArray())
        if (rc != 0) {
            logWarn("Failed to sync bridge text history back to native (code=$rc)", null)
        } else {
            setNativeHistorySyncedWithBridge(true)
        }
    }
}
