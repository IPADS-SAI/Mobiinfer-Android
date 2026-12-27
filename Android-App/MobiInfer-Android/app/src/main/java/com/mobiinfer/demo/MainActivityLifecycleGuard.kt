package com.mobiinfer.demo

/**
 * Pure lifecycle decision helpers for guarding shared native engine singletons
 * (`LlamaEngine` / `TtsEngine`) across Activity recreations and locale switches.
 *
 * Extracted as pure Kotlin (no Android framework dependencies) for direct JVM
 * unit testing.
 */
object MainActivityLifecycleGuard {

    /**
     * Returns `true` ONLY when the destroying Activity is the final live
     * instance (`activeInstancesAfterDecrement == 0`), is genuinely finishing
     * (user/system exit rather than a config-change recreation), is NOT
     * restarting for an in-app locale change, and does NOT have an active
     * external Local API (`:8080` / foreground service) that must keep serving
     * after the UI closes.
     *
     * On Android 13+ (API 33+), `AppCompatDelegate.setApplicationLocales()` can
     * trigger an asynchronous Activity relaunch overlapping with
     * `LocaleManager.setLanguageAndRestart()`. Requiring
     * `activeInstancesAfterDecrement == 0` guarantees an outgoing instance can
     * never destroy the shared `LlamaEngine` singleton out from under a newly
     * created replacement instance.
     */
    fun shouldDestroySharedEngineOnMainDestroy(
        activeInstancesAfterDecrement: Int,
        isFinishing: Boolean,
        isChangingConfigurations: Boolean,
        isLocaleRestart: Boolean,
        hasActiveExternalLocalApi: Boolean = false,
    ): Boolean =
        activeInstancesAfterDecrement <= 0 &&
            isFinishing &&
            !isChangingConfigurations &&
            !isLocaleRestart &&
            !hasActiveExternalLocalApi

    /**
     * Returns `true` only when BOTH the Activity's cached readiness flag AND
     * the live `LlamaEngine` instance agree that a model is loaded and ready
     * to accept a turn without reloading.
     */
    fun isLiveEngineReadyForSend(
        activityModelReady: Boolean,
        engineInitialized: Boolean,
        engineIsReady: Boolean,
        engineState: LlamaState?,
    ): Boolean =
        activityModelReady &&
            engineInitialized &&
            engineIsReady &&
            engineState is LlamaState.ModelReady

    /**
     * Returns `true` when the Activity has not yet acquired a `LlamaEngine`
     * reference or its held reference has been torn down to
     * [LlamaState.Uninitialized] and must be re-acquired via
     * `LlamaEngine.getInstance()`.
     */
    fun needsEngineReacquisition(
        engineInitialized: Boolean,
        engineState: LlamaState?,
    ): Boolean = !engineInitialized || engineState is LlamaState.Uninitialized

    /**
     * Single-source-of-truth decision for whether an incoming chat/media turn
     * can reuse the currently loaded model in `LlamaEngine` without unloading
     * and reloading.
     *
     * Requires BOTH live engine readiness AND that [engineLoadedModelId] (read
     * strictly from `LlamaEngine.loadedModelId`, never a shadow Activity field)
     * matches [selectedModelId], with no pending reload/config/prompt drift.
     */
    fun shouldReuseLoadedModel(
        activityModelReady: Boolean,
        engineInitialized: Boolean,
        engineIsReady: Boolean,
        engineState: LlamaState?,
        reacquired: Boolean,
        engineLoadedModelId: String?,
        selectedModelId: String,
        budgetReloadPending: Boolean,
        configStale: Boolean,
        promptStaleForTool: Boolean = false,
    ): Boolean =
        isLiveEngineReadyForSend(
            activityModelReady = activityModelReady,
            engineInitialized = engineInitialized,
            engineIsReady = engineIsReady,
            engineState = engineState,
        ) &&
            !reacquired &&
            engineLoadedModelId != null &&
            engineLoadedModelId == selectedModelId &&
            !budgetReloadPending &&
            !configStale &&
            !promptStaleForTool

    /**
     * Returns `true` only when the engine is ready AND its actually loaded
     * model matches [selectedModelId], so history restore or locale prompt
     * refresh never wastes work mutating a stale resident model awaiting lazy
     * unload.
     */
    fun shouldSyncLoadedModelContext(
        engineIsReady: Boolean,
        engineLoadedModelId: String?,
        selectedModelId: String,
    ): Boolean =
        engineIsReady &&
            engineLoadedModelId != null &&
            engineLoadedModelId == selectedModelId

    /**
     * Returns `true` only when observer/UI callbacks (`engine.state` collector,
     * `openConversation`, `onResume`) may initiate a background context sync
     * (`restoreCurrentConversationHistory()` / `clearEngineContext()`).
     *
     * Must return `false` while any explicit model-load/setup flow owns the
     * post-load `loadModel() -> applyChatSystemPrompt() -> restoreHistory()`
     * handshake (`isInlineModelLoad`, `isQuietReload`, `isDefaultModelLoad`,
     * or pending Settings load handoff), otherwise `resetAndRestoreConversation`
     * races ahead of `setSystemPrompt()` as soon as `loadModel()` emits
     * `LlamaState.ModelReady`, clears `_readyForSystemPrompt`, and causes
     * `IllegalStateException: System prompt must be set RIGHT AFTER model loaded!`.
     */
    fun shouldRunObserverContextSync(
        engineIsReady: Boolean,
        engineLoadedModelId: String?,
        selectedModelId: String,
        isInlineModelLoad: Boolean,
        isQuietReload: Boolean,
        isDefaultModelLoad: Boolean,
        navigatingInternalActivity: Boolean,
        settingsChatSetupPending: Boolean = false,
    ): Boolean =
        !isInlineModelLoad &&
            !isQuietReload &&
            !isDefaultModelLoad &&
            !navigatingInternalActivity &&
            !settingsChatSetupPending &&
            shouldSyncLoadedModelContext(
                engineIsReady = engineIsReady,
                engineLoadedModelId = engineLoadedModelId,
                selectedModelId = selectedModelId,
            )

    enum class PostModelSwitchAction {
        /** Different model selected (or none loaded yet): clear UI for the new selection and wait for lazy reload. */
        CLEAR_CHAT_FOR_NEW_MODEL,
        /** User switched away and back to the still-loaded model while turns remain visible: reuse UI + warm KV. */
        KEEP_RESIDENT_CHAT,
        /** User switched back to the still-loaded model after chat UI was already cleared: reset resident KV to match. */
        RESET_RESIDENT_CONTEXT,
    }

    /**
     * Determines how `MainActivity.onResume()` should reconcile chat UI and
     * resident KV context after `consumeModelSwitched()` returns `true` under
     * lazy model switching.
     */
    fun resolvePostModelSwitchAction(
        engineIsReady: Boolean,
        engineLoadedModelId: String?,
        selectedModelId: String,
        hasVisibleTurns: Boolean,
    ): PostModelSwitchAction =
        if (shouldSyncLoadedModelContext(engineIsReady, engineLoadedModelId, selectedModelId)) {
            if (hasVisibleTurns) {
                PostModelSwitchAction.KEEP_RESIDENT_CHAT
            } else {
                PostModelSwitchAction.RESET_RESIDENT_CONTEXT
            }
        } else {
            PostModelSwitchAction.CLEAR_CHAT_FOR_NEW_MODEL
        }

    /**
     * Resolves the [ModelInfo] corresponding to the actual [pathToModel] being
     * loaded by `LlamaEngine.loadModel()`, preventing a concurrent selection
     * change in SharedPreferences from stamping the wrong `loadedModelId` or
     * experts directory onto a different GGUF file.
     */
    fun resolveModelForPath(
        pathToModel: String,
        selectedModel: ModelInfo,
        candidates: List<ModelInfo>,
        modelPathFor: (ModelInfo) -> String,
    ): ModelInfo {
        val target = normalizePath(pathToModel)
        if (normalizePath(modelPathFor(selectedModel)) == target) {
            return selectedModel
        }
        return candidates.firstOrNull { normalizePath(modelPathFor(it)) == target }
            ?: selectedModel
    }

    private fun normalizePath(path: String): String =
        try {
            java.io.File(path).canonicalPath
        } catch (_: Exception) {
            java.io.File(path).absolutePath
        }
}
