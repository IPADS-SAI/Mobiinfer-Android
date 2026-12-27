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
    private val context: Context,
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
        if (!isNativeLoaded()) return
        try {
            nativeConfigureKvSnapshots(
                LlamaEngine.kvSnapshotDir(context).absolutePath,
                enabled,
                ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_BYTES,
            )
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            Log.w(TAG, "Failed to update live KV snapshot toggle", e)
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
        val cleared = LlamaEngineRuntimeHelpers.clearKvSnapshotsFallback(context.filesDir, context.cacheDir)
        if (cleared) {
            RuntimeLogBuffer.log("kv-snapshot", "Cleared snapshots (fallback)")
        } else {
            Log.w(TAG, "Failed to clear KV snapshots (fallback)")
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
        Log.i(TAG, "System prompt re-applied mid-conversation")
    }

    suspend fun setSystemPromptOnDispatcher(prompt: String) = withContext(llamaDispatcher) {
        check(isReadyForSystemPrompt()) { "System prompt must be set RIGHT AFTER model loaded!" }
        val state = currentState()
        check(state is LlamaState.ModelReady) {
            "Cannot process system prompt in ${state.javaClass.simpleName}!"
        }

        Log.i(TAG, "Sending system prompt...")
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
        Log.i(TAG, "System prompt processed! Awaiting user prompt...")
        setState(LlamaState.ModelReady)
        consumePendingPressure()
    }

    suspend fun clearContextOnDispatcher() = withContext(llamaDispatcher) {
        check(isReady()) {
            "Cannot clear context in ${currentState().javaClass.simpleName}"
        }
        try {
            fullResetNative()
        } catch (e: Exception) {
            Log.e(TAG, "fullReset failed", e)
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
        Log.i(TAG, "Context fully reset - context recreated, ready for new conversation")
        consumePendingPressure()
    }

    private fun applySystemPromptLocked(
        prompt: String,
        toolEnabled: Boolean,
        toolSchemasOverride: String? = null,
    ) {
        fullResetNative()
        lifecycleTracker.recordContextReset("reset_with_system_prompt")
        setAppliedSystemPrompt(null)
        serverFirstBridge.reset(clearSystemPrompt = true, clearToolSchemas = true)
        pendingNativeImages.clear()
        setPendingNativeVideoPrefill(false)
        setLastServerTurnMetrics(null)
        setNativeHistorySyncedWithBridge(true)
        val template = try {
            chatTemplateNative()?.takeIf { it.isNotBlank() }
        } catch (_: Exception) {
            null
        }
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
            Log.w(TAG, "setToolSchemas failed", e)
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
            Log.i(TAG, "Context reset and system prompt applied")
        } catch (e: Exception) {
            Log.e(TAG, "resetContextWithSystemPrompt failed", e)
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
                lifecycleTracker.recordContextReset("reset_and_restore")
                setAppliedSystemPrompt(null)
            }
            val turnsToRestore = LlamaEngineRuntimeHelpers.prependSystemPromptTurnIfNeeded(turns, systemPrompt)
            restoreTurnsLocked(turnsToRestore)
            setState(LlamaState.ModelReady)
        } catch (e: Exception) {
            Log.e(TAG, "resetAndRestoreConversation failed", e)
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
        restoreTurnsLocked(turns)
        consumePendingPressure()
    }

    private fun restoreTurnsLocked(turns: List<ChatHistoryTurn>) {
        val payload = LlamaEngineRuntimeHelpers.prepareHistoryRestorePayload(
            turns = turns,
            readUriBytes = readUriBytes,
            onMissingUri = { uriString ->
                Log.w(TAG, "restoreConversation: image URI no longer readable, skipping: $uriString")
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
        Log.i(TAG, "Restored conversation: ${turns.size} turns, ${payload.images.size} images")
    }

    fun syncBridgeHistoryToNativeLocked(forceEmptySync: Boolean = false): Boolean {
        val snapshot = serverFirstBridge.snapshotTurnsForNativeSync()
        if (snapshot.roles.isEmpty() && !forceEmptySync) {
            setNativeHistorySyncedWithBridge(true)
            return false
        }
        if (snapshot.skippedImageCount > 0) {
            Log.w(
                TAG,
                "syncBridgeHistoryToNativeLocked: skipped ${snapshot.skippedImageCount} image(s) due to decode/budget bounds",
            )
        }
        val rc = try {
            restoreHistoryNative(snapshot.roles, snapshot.texts, snapshot.imageCounts, snapshot.images)
        } catch (e: OutOfMemoryError) {
            Log.e(
                TAG,
                "syncBridgeHistoryToNativeLocked: OOM syncing ${snapshot.images.size} image(s); retrying text-only fallback",
                e,
            )
            if (snapshot.images.isNotEmpty()) {
                try {
                    restoreHistoryNative(
                        snapshot.roles,
                        snapshot.texts,
                        IntArray(snapshot.roles.size),
                        emptyArray(),
                    )
                } catch (fallbackErr: RuntimeException) {
                    Log.e(TAG, "syncBridgeHistoryToNativeLocked: text-only fallback also failed", fallbackErr)
                    -1
                } catch (fallbackOom: OutOfMemoryError) {
                    Log.e(TAG, "syncBridgeHistoryToNativeLocked: text-only fallback OOM", fallbackOom)
                    -1
                }
            } else {
                -1
            }
        } catch (e: RuntimeException) {
            Log.w(TAG, "syncBridgeHistoryToNativeLocked: restoreHistory threw", e)
            -1
        }
        if (rc != 0) {
            Log.w(
                TAG,
                "Failed to sync bridge history back to native (code=$rc, turns=${snapshot.roles.size}, images=${snapshot.images.size})",
            )
            return false
        }
        setNativeHistorySyncedWithBridge(true)
        return true
    }
}
