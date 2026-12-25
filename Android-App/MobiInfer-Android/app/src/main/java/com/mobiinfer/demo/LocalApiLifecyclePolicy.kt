package com.mobiinfer.demo

/**
 * Pure, JVM-testable lifecycle policy for the embedded Local API HTTP listener
 * and its internal Server-First loopback sibling.
 *
 * Keeps in-app Server-First streaming immune to premature listener teardown
 * when [LlamaEngine.stopLocalApi] is invoked during active generation, while
 * ensuring external/LAN exposure stops promptly and deferred downgrades are
 * always applied as soon as generation completes.
 */
internal object LocalApiLifecyclePolicy {
    fun resolveDmaPaceMode(requested: Int, userExposed: Boolean, hexagonMoe: Boolean): Int =
        if (userExposed && hexagonMoe) LlamaEngine.DMA_PACE_MODE_OFF else requested


    enum class StopAction {
        /**
         * No resident Hexagon NPU MoE model requires a silent loopback listener:
         * tear down native `api_http` and clear all Local API / loopback state.
         */
        TEARDOWN_LISTENER,

        /**
         * A Hexagon NPU MoE model is loaded and idle: downgrade immediately from
         * external/LAN exposure back to a silent fail-closed `127.0.0.1`
         * loopback listener so in-app Server-First chat keeps working.
         */
        DOWNGRADE_TO_SILENT_LOOPBACK_NOW,

        /**
         * A Hexagon NPU MoE model is loaded and actively busy (e.g., streaming
         * in-app SSE over loopback): immediately hide user-facing Local API UI,
         * stop the foreground service / LAN mDNS advertisement, keep the live
         * loopback socket & token untouched for the active turn, and defer the
         * silent-loopback rebind until the turn finishes on `llamaDispatcher`.
         */
        DEFER_SILENT_LOOPBACK_DOWNGRADE,
    }

    enum class PostGenerationAction {
        /** No deferred Local API downgrade pending, or user re-exposed the API. */
        NONE,

        /** Model returned to [LlamaState.ModelReady]: apply the deferred downgrade now. */
        APPLY_SILENT_LOOPBACK_DOWNGRADE,

        /**
         * Turn ended in a non-ready state (e.g. [LlamaState.Error]) while a
         * stop was pending: tear down any remaining native listener cleanly so
         * no external/LAN socket stays dangling.
         */
        TEARDOWN_LISTENER,
    }

    enum class RebindAction {
        ALLOW_REBIND,
        INVALID_PORT,
        NOT_READY,
        UNSUPPORTED,
    }

    /**
     * Returns `true` when a model is currently resident in memory (either idle
     * in [LlamaState.ModelReady] or executing an active turn/prefill operation).
     */
    fun isModelResident(state: LlamaState, loadedModelId: String?): Boolean {
        if (loadedModelId.isNullOrBlank()) return false
        return when (state) {
            LlamaState.ModelReady,
            LlamaState.ProcessingSystemPrompt,
            LlamaState.PrefillingImage,
            LlamaState.ProcessingUserPrompt,
            LlamaState.Generating -> true

            LlamaState.Uninitialized,
            LlamaState.Initializing,
            LlamaState.Initialized,
            LlamaState.LoadingModel,
            LlamaState.UnloadingModel,
            is LlamaState.Error -> false
        }
    }

    /**
     * Returns `true` when the resident model is in the middle of an active
     * inference/prefill state where tearing down or rebinding `api_http` would
     * abort an in-flight loopback stream or race with native execution.
     */
    fun isModelBusy(state: LlamaState): Boolean = when (state) {
        LlamaState.ProcessingSystemPrompt,
        LlamaState.PrefillingImage,
        LlamaState.ProcessingUserPrompt,
        LlamaState.Generating -> true

        LlamaState.Uninitialized,
        LlamaState.Initializing,
        LlamaState.Initialized,
        LlamaState.LoadingModel,
        LlamaState.ModelReady,
        LlamaState.UnloadingModel,
        is LlamaState.Error -> false
    }

    /**
     * Decides how [LlamaEngine.stopLocalApi] should transition the native HTTP
     * listener without killing an active in-app Server-First chat stream.
     */
    @JvmOverloads
    fun resolveStopAction(
        nativeLoaded: Boolean,
        nativeCallTimedOut: Boolean,
        state: LlamaState,
        loadedModelId: String?,
        loadedModelIsMoe: Boolean,
        isHexagonNpu: Boolean,
        denseUsingEmbeddedServer: Boolean = false,
    ): StopAction {
        if (!nativeLoaded || nativeCallTimedOut) {
            return StopAction.TEARDOWN_LISTENER
        }
        val keepSilentLoopback = isModelResident(state, loadedModelId) &&
            ((loadedModelIsMoe && isHexagonNpu) || denseUsingEmbeddedServer)
        if (!keepSilentLoopback) {
            return StopAction.TEARDOWN_LISTENER
        }
        return if (isModelBusy(state)) {
            StopAction.DEFER_SILENT_LOOPBACK_DOWNGRADE
        } else {
            StopAction.DOWNGRADE_TO_SILENT_LOOPBACK_NOW
        }
    }

    /**
     * Decides what [LlamaEngine.sendUserPrompt]'s `finally` block must do when
     * a stop request was deferred during generation.
     */
    @JvmOverloads
    fun resolvePostGenerationAction(
        pendingSilentLoopbackDowngrade: Boolean,
        localApiUserExposed: Boolean,
        nativeLoaded: Boolean,
        nativeCallTimedOut: Boolean,
        state: LlamaState,
        loadedModelId: String?,
        loadedModelIsMoe: Boolean,
        isHexagonNpu: Boolean,
        denseUsingEmbeddedServer: Boolean = false,
    ): PostGenerationAction {
        if (!pendingSilentLoopbackDowngrade || localApiUserExposed) {
            return PostGenerationAction.NONE
        }
        if (!nativeLoaded || nativeCallTimedOut) {
            return PostGenerationAction.NONE
        }
        val canKeepSilentLoopback = state is LlamaState.ModelReady &&
            !loadedModelId.isNullOrBlank() &&
            ((loadedModelIsMoe && isHexagonNpu) || denseUsingEmbeddedServer)
        return if (canKeepSilentLoopback) {
            PostGenerationAction.APPLY_SILENT_LOOPBACK_DOWNGRADE
        } else {
            PostGenerationAction.TEARDOWN_LISTENER
        }
    }

    /**
     * Guards user-triggered listener rebinds (e.g. LAN toggle or port/key swap)
     * so they never execute during active in-app generation or against an
     * unsupported/mismatched model.
     */
    @JvmOverloads
    fun resolveRebindAction(
        portValid: Boolean,
        nativeLoaded: Boolean,
        nativeCallTimedOut: Boolean,
        state: LlamaState,
        loadedModelId: String?,
        selectedModelId: String,
        isHexagonNpu: Boolean,
        denseUsingEmbeddedServer: Boolean = false,
    ): RebindAction {
        if (!portValid) return RebindAction.INVALID_PORT
        if (!nativeLoaded || nativeCallTimedOut || state !is LlamaState.ModelReady) {
            return RebindAction.NOT_READY
        }
        if (loadedModelId != selectedModelId || (!isHexagonNpu && !denseUsingEmbeddedServer)) {
            return RebindAction.UNSUPPORTED
        }
        return RebindAction.ALLOW_REBIND
    }

    /**
     * Builds the non-exposed [LlamaEngine.LocalApiRunningInfo] published when
     * hiding user-facing Local API status (immediately hides the capsule and
     * stops foreground service eligibility) while optionally retaining the
     * silent internal loopback port.
     */
    fun hiddenRunningInfo(silentLoopbackPort: Int): LlamaEngine.LocalApiRunningInfo =
        if (silentLoopbackPort > 0) {
            LlamaEngine.LocalApiRunningInfo(
                port = silentLoopbackPort,
                bindHost = ModelPrefsStore.LOCAL_API_BIND_LOOPBACK,
                lanEnabled = false,
                displayUrl = "",
                exposed = false,
                externalBusy = false,
            )
        } else {
            LlamaEngine.LocalApiRunningInfo()
        }
}
