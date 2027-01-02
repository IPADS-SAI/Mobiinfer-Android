package com.mobiinfer.demo

/**
 * Pure lifecycle decision helpers for guarding shared native engine singletons
 * (`LlamaEngine` / `TtsEngine`) across Activity recreations and locale switches.
 *
 * Extracted as pure Kotlin (no Android framework dependencies) for direct JVM
 * unit testing.
 */
object MainActivityLifecycleGuard {

    /** A late transfer may only resume a send or restore a draft into an empty composer. */
    fun hasNewDraft(
        text: CharSequence?,
        imageStaged: Boolean,
        documentAttached: Boolean,
        documentExtracting: Boolean,
    ): Boolean = !text.isNullOrEmpty() || imageStaged || documentAttached || documentExtracting

    /**
     * Returns `true` ONLY when the destroying Activity is the final live
     * instance (`activeInstancesAfterDecrement == 0`), is genuinely finishing
     * (user/system exit rather than a config-change recreation), and is NOT
     * restarting for an in-app locale change.
     *
     * On Android 13+ (API 33+), `AppCompatDelegate.setApplicationLocales()` can
     * trigger an asynchronous Activity relaunch overlapping with
     * `LocaleManager.setLanguageAndRestart()`. Requiring
     * `activeInstancesAfterDecrement == 0` guarantees an outgoing instance can
     * never destroy the shared `LlamaEngine` singleton out from under a newly
     * created replacement instance.
     */
    data class DestroyStopPlan(
        val stopChatGeneration: Boolean,
        val stopImageGeneration: Boolean,
    )

    /**
     * Chat generation runs on `activity.lifecycleScope` and is cancelled by
     * `super.onDestroy()`, so native chat cancellation must run unconditionally
     * on every `onDestroy()` (including non-finishing recreations) to avoid
     * racing the recreated Activity on `llamaDispatcher`.
     *
     * Image generation runs on `imageWorkScope` and survives non-finishing
     * Activity recreation, so it is stopped only when `isFinishing == true`.
     */
    fun planDestroyStops(isFinishing: Boolean): DestroyStopPlan = DestroyStopPlan(
        stopChatGeneration = true,
        stopImageGeneration = isFinishing,
    )

    fun shouldDestroySharedEngineOnMainDestroy(
        activeInstancesAfterDecrement: Int,
        isFinishing: Boolean,
        isChangingConfigurations: Boolean,
        isLocaleRestart: Boolean,
    ): Boolean =
        activeInstancesAfterDecrement <= 0 &&
            isFinishing &&
            !isChangingConfigurations &&
            !isLocaleRestart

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
        activeBackend: RuntimeBackend,
    ): ModelInfo? {
        val target = normalizePath(pathToModel) ?: return null
        val variants = sequence {
            yield(selectedModel)
            for (candidate in candidates) {
                // Identify both physical variants even after a backend change. A
                // stale catalog file must not be reclassified as a direct import.
                if (!candidate.isLocal && candidate.standardVariant != null) {
                    val standard = if (activeBackend.isHexagonNpu) RuntimeBackend.CPU else activeBackend
                    yield(candidate.resolvedForBackend(standard))
                }
                yield(candidate)
            }
        }
        val matches = variants.filter { model ->
            val path = try {
                modelPathFor(model)
            } catch (_: IllegalArgumentException) {
                // A stale local import must not prevent an unrelated model loading.
                return@filter false
            }
            normalizePath(path) == target
        }.distinctBy { Triple(it.id, it.effectiveDirName, it.ggufFileName) }.take(2).toList()
        if (matches.isNotEmpty()) return matches.singleOrNull()

        // Explicit single-file loads use the same checks and identity as a
        // read-only local import. No registry writes, copies or preference changes.
        val file = java.io.File(pathToModel)
        if (file.path != target || !file.isFile || !file.name.endsWith(".gguf", ignoreCase = true) ||
            !GgufMetadataReader.hasTensorData(file)
        ) return null
        return ScannedModelRegistry.directModel(file)
    }

    enum class BusyReason {
        NONE,
        IMAGE_API_CONFLICT,
        IMAGE_STACK,
        CONTEXT_COMPACTING,
        INLINE_MODEL_LOAD,
        IMAGE_PREFILLING,
        VIDEO_PROCESSING,
        OMNI_BACKFILL_FINISHING,
        THINKING,
    }

    enum class BackfillYieldDecision {
        /** Truly busy (active call, generation, image stack, model load, etc.) -> explainBusy(). */
        BLOCK_BUSY,
        /** Only post-call Omni backfill/teardown is running -> cancelBackfill() and chain via onReleased {}. */
        CANCEL_BACKFILL_AND_WAIT,
        /** Ready to execute immediately without waiting. */
        PROCEED_NOW,
    }

    /**
     * Returns `true` when interactive composer and call controls should appear
     * busy/dimmed. Post-call Omni ASR backfill is intentionally excluded so
     * users can immediately send messages or start new calls after hangup.
     */
    fun isComposerBusy(
        coreBusy: Boolean,
        isVideoProcessing: Boolean,
        inputEnabled: Boolean,
    ): Boolean = coreBusy || isVideoProcessing || !inputEnabled

    /**
     * Maps current busy flags to a user-facing reason without ever misreporting
     * post-call Omni ASR backfill/teardown as [BusyReason.THINKING].
     */
    fun resolveBusyReason(
        imageApiBusy: Boolean,
        imageStackBusy: Boolean,
        contextCompacting: Boolean,
        inlineModelLoading: Boolean,
        imagePrefilling: Boolean,
        videoProcessing: Boolean,
        coreBusy: Boolean,
        omniPostCallFinishing: Boolean,
    ): BusyReason = when {
        imageApiBusy -> BusyReason.IMAGE_API_CONFLICT
        imageStackBusy -> BusyReason.IMAGE_STACK
        contextCompacting -> BusyReason.CONTEXT_COMPACTING
        inlineModelLoading -> BusyReason.INLINE_MODEL_LOAD
        imagePrefilling -> BusyReason.IMAGE_PREFILLING
        videoProcessing -> BusyReason.VIDEO_PROCESSING
        !coreBusy && omniPostCallFinishing -> BusyReason.OMNI_BACKFILL_FINISHING
        coreBusy -> BusyReason.THINKING
        else -> BusyReason.NONE
    }

    /**
     * Determines whether an interactive user action should block as busy,
     * cancel background post-call ASR backfill and chain on NPU release, or
     * proceed immediately.
     */
    fun resolveBackfillYieldAction(
        coreBusy: Boolean,
        omniPostCallFinishing: Boolean,
        needsNpuRelease: Boolean = true,
    ): BackfillYieldDecision = when {
        coreBusy -> BackfillYieldDecision.BLOCK_BUSY
        omniPostCallFinishing && needsNpuRelease -> BackfillYieldDecision.CANCEL_BACKFILL_AND_WAIT
        else -> BackfillYieldDecision.PROCEED_NOW
    }

    private fun normalizePath(path: String): String? = try {
        path.takeIf { it.isNotBlank() }?.let { java.io.File(it).canonicalPath }
    } catch (_: java.io.IOException) {
        null
    } catch (_: SecurityException) {
        null
    }
}
