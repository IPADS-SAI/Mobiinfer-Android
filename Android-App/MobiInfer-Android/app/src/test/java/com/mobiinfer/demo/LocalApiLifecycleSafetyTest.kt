package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Regression suite for P0-1 (stopping Local API during in-app generation must
 * never tear down the active loopback HTTP server or break Server-First chat)
 * and P1-4 (rebind gating across busy/unsupported/invalid states).
 */
class LocalApiLifecycleSafetyTest {
    @Test
    fun onlyExposedMoeServiceOverridesLifecyclePacing() {
        val policy = LocalApiLifecyclePolicy
        for (mode in 0..3) {
            assertEquals(mode, policy.resolveDmaPaceMode(mode, userExposed = false, hexagonMoe = true))
            assertEquals(0, policy.resolveDmaPaceMode(mode, userExposed = true, hexagonMoe = true))
            assertEquals(mode, policy.resolveDmaPaceMode(mode, userExposed = true, hexagonMoe = false))
        }
    }


    @Test
    fun stopDuringActiveGenerationDefersSilentLoopbackDowngradeInsteadOfTeardown() {
        val busyStates = listOf(
            LlamaState.Generating,
            LlamaState.ProcessingUserPrompt,
            LlamaState.PrefillingImage,
            LlamaState.ProcessingSystemPrompt,
        )
        for (state in busyStates) {
            assertTrue("Expected $state to count as resident", LocalApiLifecyclePolicy.isModelResident(state, "qwen4-35b-a3b-q2k"))
            assertTrue("Expected $state to count as busy", LocalApiLifecyclePolicy.isModelBusy(state))
            val action = LocalApiLifecyclePolicy.resolveStopAction(
                nativeLoaded = true,
                nativeCallTimedOut = false,
                state = state,
                loadedModelId = "qwen4-35b-a3b-q2k",
                loadedModelIsMoe = true,
                isHexagonNpu = true,
            )
            assertEquals(
                "stopLocalApi during $state must defer downgrade rather than killing active loopback SSE",
                LocalApiLifecyclePolicy.StopAction.DEFER_SILENT_LOOPBACK_DOWNGRADE,
                action,
            )
        }
    }

    @Test
    fun stopWhenIdleModelReadyDowngradesImmediatelyToSilentLoopback() {
        val action = LocalApiLifecyclePolicy.resolveStopAction(
            nativeLoaded = true,
            nativeCallTimedOut = false,
            state = LlamaState.ModelReady,
            loadedModelId = "qwen4-35b-a3b-q2k",
            loadedModelIsMoe = true,
            isHexagonNpu = true,
        )
        assertEquals(
            LocalApiLifecyclePolicy.StopAction.DOWNGRADE_TO_SILENT_LOOPBACK_NOW,
            action,
        )
    }

    @Test
    fun stopTearsDownListenerOnUnloadErrorNonMoeNonNpuOrMissingModel() {
        val nonResidentStates = listOf(
            LlamaState.Uninitialized,
            LlamaState.Initializing,
            LlamaState.Initialized,
            LlamaState.LoadingModel,
            LlamaState.UnloadingModel,
            LlamaState.Error(RuntimeException("boom")),
        )
        for (state in nonResidentStates) {
            assertFalse("Expected $state not resident", LocalApiLifecyclePolicy.isModelResident(state, "qwen4-35b-a3b-q2k"))
            assertEquals(
                "stopLocalApi in $state must tear down listener",
                LocalApiLifecyclePolicy.StopAction.TEARDOWN_LISTENER,
                LocalApiLifecyclePolicy.resolveStopAction(
                    nativeLoaded = true,
                    nativeCallTimedOut = false,
                    state = state,
                    loadedModelId = "qwen4-35b-a3b-q2k",
                    loadedModelIsMoe = true,
                    isHexagonNpu = true,
                ),
            )
        }

        // Null / blank loadedModelId -> teardown even if state looks active.
        assertEquals(
            LocalApiLifecyclePolicy.StopAction.TEARDOWN_LISTENER,
            LocalApiLifecyclePolicy.resolveStopAction(
                nativeLoaded = true,
                nativeCallTimedOut = false,
                state = LlamaState.Generating,
                loadedModelId = null,
                loadedModelIsMoe = true,
                isHexagonNpu = true,
            ),
        )
        assertEquals(
            LocalApiLifecyclePolicy.StopAction.TEARDOWN_LISTENER,
            LocalApiLifecyclePolicy.resolveStopAction(
                nativeLoaded = true,
                nativeCallTimedOut = false,
                state = LlamaState.ModelReady,
                loadedModelId = "  ",
                loadedModelIsMoe = true,
                isHexagonNpu = true,
            ),
        )

        // Non-MoE (dense Vulkan/CPU) or non-Hexagon backend -> teardown.
        assertEquals(
            LocalApiLifecyclePolicy.StopAction.TEARDOWN_LISTENER,
            LocalApiLifecyclePolicy.resolveStopAction(
                nativeLoaded = true,
                nativeCallTimedOut = false,
                state = LlamaState.Generating,
                loadedModelId = "minicpm-v-45",
                loadedModelIsMoe = false,
                isHexagonNpu = true,
            ),
        )
        assertEquals(
            LocalApiLifecyclePolicy.StopAction.TEARDOWN_LISTENER,
            LocalApiLifecyclePolicy.resolveStopAction(
                nativeLoaded = true,
                nativeCallTimedOut = false,
                state = LlamaState.Generating,
                loadedModelId = "qwen4-35b-a3b-q2k",
                loadedModelIsMoe = true,
                isHexagonNpu = false,
            ),
        )

        // Native not loaded or timed out -> teardown.
        assertEquals(
            LocalApiLifecyclePolicy.StopAction.TEARDOWN_LISTENER,
            LocalApiLifecyclePolicy.resolveStopAction(
                nativeLoaded = false,
                nativeCallTimedOut = false,
                state = LlamaState.Generating,
                loadedModelId = "qwen4-35b-a3b-q2k",
                loadedModelIsMoe = true,
                isHexagonNpu = true,
            ),
        )
        assertEquals(
            LocalApiLifecyclePolicy.StopAction.TEARDOWN_LISTENER,
            LocalApiLifecyclePolicy.resolveStopAction(
                nativeLoaded = true,
                nativeCallTimedOut = true,
                state = LlamaState.ModelReady,
                loadedModelId = "qwen4-35b-a3b-q2k",
                loadedModelIsMoe = true,
                isHexagonNpu = true,
            ),
        )
    }

    @Test
    fun postGenerationAppliesDeferredDowngradeOnReadyAndTearsDownOnError() {
        // Normal or cancelled completion transitions back to ModelReady -> apply silent downgrade.
        assertEquals(
            LocalApiLifecyclePolicy.PostGenerationAction.APPLY_SILENT_LOOPBACK_DOWNGRADE,
            LocalApiLifecyclePolicy.resolvePostGenerationAction(
                pendingSilentLoopbackDowngrade = true,
                localApiUserExposed = false,
                nativeLoaded = true,
                nativeCallTimedOut = false,
                state = LlamaState.ModelReady,
                loadedModelId = "qwen4-35b-a3b-q2k",
                loadedModelIsMoe = true,
                isHexagonNpu = true,
            ),
        )

        // Fatal generation error -> tear down any still-exposed native listener cleanly.
        assertEquals(
            LocalApiLifecyclePolicy.PostGenerationAction.TEARDOWN_LISTENER,
            LocalApiLifecyclePolicy.resolvePostGenerationAction(
                pendingSilentLoopbackDowngrade = true,
                localApiUserExposed = false,
                nativeLoaded = true,
                nativeCallTimedOut = false,
                state = LlamaState.Error(RuntimeException("transport failed")),
                loadedModelId = "qwen4-35b-a3b-q2k",
                loadedModelIsMoe = true,
                isHexagonNpu = true,
            ),
        )

        // No pending downgrade -> no-op.
        assertEquals(
            LocalApiLifecyclePolicy.PostGenerationAction.NONE,
            LocalApiLifecyclePolicy.resolvePostGenerationAction(
                pendingSilentLoopbackDowngrade = false,
                localApiUserExposed = false,
                nativeLoaded = true,
                nativeCallTimedOut = false,
                state = LlamaState.ModelReady,
                loadedModelId = "qwen4-35b-a3b-q2k",
                loadedModelIsMoe = true,
                isHexagonNpu = true,
            ),
        )

        // User re-exposed Local API before post-generation hook -> do not downgrade it!
        assertEquals(
            LocalApiLifecyclePolicy.PostGenerationAction.NONE,
            LocalApiLifecyclePolicy.resolvePostGenerationAction(
                pendingSilentLoopbackDowngrade = true,
                localApiUserExposed = true,
                nativeLoaded = true,
                nativeCallTimedOut = false,
                state = LlamaState.ModelReady,
                loadedModelId = "qwen4-35b-a3b-q2k",
                loadedModelIsMoe = true,
                isHexagonNpu = true,
            ),
        )
    }

    @Test
    fun deferredStopHidesPublicUiAndForegroundServiceWhilePreservingServerFirstChat() {
        // Simulate: LAN API running on port 8080 -> stopLocalApi() called during Generating.
        val stopAction = LocalApiLifecyclePolicy.resolveStopAction(
            nativeLoaded = true,
            nativeCallTimedOut = false,
            state = LlamaState.Generating,
            loadedModelId = "qwen4-35b-a3b-q2k",
            loadedModelIsMoe = true,
            isHexagonNpu = true,
        )
        assertEquals(LocalApiLifecyclePolicy.StopAction.DEFER_SILENT_LOOPBACK_DOWNGRADE, stopAction)

        // Public UI info immediately hides capsule and stops FGS eligibility.
        val hiddenInfo = LocalApiLifecyclePolicy.hiddenRunningInfo(silentLoopbackPort = 8080)
        assertFalse(hiddenInfo.isRunning)
        assertFalse(hiddenInfo.shouldShowCapsule)
        assertFalse(hiddenInfo.lanEnabled)
        assertFalse(LocalApiStatusCapsule.buildUiState(hiddenInfo).visible)
        assertEquals(
            LocalApiForegroundPolicy.Transition.Stop,
            LocalApiForegroundPolicy.resolveTransition(
                LocalApiForegroundPolicy.Snapshot(
                    userExposed = hiddenInfo.exposed,
                    port = hiddenInfo.port,
                    bindHost = hiddenInfo.bindHost,
                    endpoint = hiddenInfo.displayUrl,
                    modelId = "qwen4-35b-a3b-q2k",
                    modelName = "Qwen4-35B-A3B",
                )
            ),
        )

        // Zero port produces empty default running info.
        assertEquals(LlamaEngine.LocalApiRunningInfo(), LocalApiLifecyclePolicy.hiddenRunningInfo(0))

        // Because internalLoopbackPort (8080) and internalLoopbackToken are preserved
        // across the deferred downgrade, the next turn still routes via Server-First!
        assertTrue(
            ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = true,
                isHexagonNpuMoe = true,
                loopbackPort = 8080,
                internalToken = "tok-internal-1",
                hasBenchmarkRuntimeOverride = false,
                hasPendingOrHistoryImages = false,
                visionLoadedOnServer = false,
            )
        )
    }

    @Test
    fun rebindPolicyBlocksRebindDuringGenerationAndInvalidConfigurations() {
        assertEquals(
            LocalApiLifecyclePolicy.RebindAction.ALLOW_REBIND,
            LocalApiLifecyclePolicy.resolveRebindAction(
                portValid = true,
                nativeLoaded = true,
                nativeCallTimedOut = false,
                state = LlamaState.ModelReady,
                loadedModelId = "qwen4-35b-a3b-q2k",
                selectedModelId = "qwen4-35b-a3b-q2k",
                isHexagonNpu = true,
            ),
        )

        // Active generation must reject rebind so an in-app SSE turn is never severed.
        assertEquals(
            LocalApiLifecyclePolicy.RebindAction.NOT_READY,
            LocalApiLifecyclePolicy.resolveRebindAction(
                portValid = true,
                nativeLoaded = true,
                nativeCallTimedOut = false,
                state = LlamaState.Generating,
                loadedModelId = "qwen4-35b-a3b-q2k",
                selectedModelId = "qwen4-35b-a3b-q2k",
                isHexagonNpu = true,
            ),
        )

        // Invalid port takes precedence.
        assertEquals(
            LocalApiLifecyclePolicy.RebindAction.INVALID_PORT,
            LocalApiLifecyclePolicy.resolveRebindAction(
                portValid = false,
                nativeLoaded = true,
                nativeCallTimedOut = false,
                state = LlamaState.ModelReady,
                loadedModelId = "qwen4-35b-a3b-q2k",
                selectedModelId = "qwen4-35b-a3b-q2k",
                isHexagonNpu = true,
            ),
        )

        // Model switch mismatch or non-Hexagon backend returns UNSUPPORTED.
        assertEquals(
            LocalApiLifecyclePolicy.RebindAction.UNSUPPORTED,
            LocalApiLifecyclePolicy.resolveRebindAction(
                portValid = true,
                nativeLoaded = true,
                nativeCallTimedOut = false,
                state = LlamaState.ModelReady,
                loadedModelId = "qwen4-35b-a3b-q2k",
                selectedModelId = "minicpm-v-45",
                isHexagonNpu = true,
            ),
        )
        assertEquals(
            LocalApiLifecyclePolicy.RebindAction.UNSUPPORTED,
            LocalApiLifecyclePolicy.resolveRebindAction(
                portValid = true,
                nativeLoaded = true,
                nativeCallTimedOut = false,
                state = LlamaState.ModelReady,
                loadedModelId = "qwen4-35b-a3b-q2k",
                selectedModelId = "qwen4-35b-a3b-q2k",
                isHexagonNpu = false,
            ),
        )

        // Timed out or unloaded native -> NOT_READY.
        assertEquals(
            LocalApiLifecyclePolicy.RebindAction.NOT_READY,
            LocalApiLifecyclePolicy.resolveRebindAction(
                portValid = true,
                nativeLoaded = true,
                nativeCallTimedOut = true,
                state = LlamaState.ModelReady,
                loadedModelId = "qwen4-35b-a3b-q2k",
                selectedModelId = "qwen4-35b-a3b-q2k",
                isHexagonNpu = true,
            ),
        )
    }

    @Test
    fun denseModelOnEmbeddedServerPreservesLoopbackAndLocalApiLifecycleAcrossBackends() {
        // Dense model running on MoeRuntime (even on Vulkan/CPU where isHexagonNpu=false)
        // defers downgrade while streaming, downgrades when idle, and allows rebind.
        assertEquals(
            LocalApiLifecyclePolicy.StopAction.DEFER_SILENT_LOOPBACK_DOWNGRADE,
            LocalApiLifecyclePolicy.resolveStopAction(
                nativeLoaded = true,
                nativeCallTimedOut = false,
                state = LlamaState.Generating,
                loadedModelId = "qwen3-vl-4b",
                loadedModelIsMoe = false,
                isHexagonNpu = false,
                denseUsingEmbeddedServer = true,
            ),
        )
        assertEquals(
            LocalApiLifecyclePolicy.StopAction.DOWNGRADE_TO_SILENT_LOOPBACK_NOW,
            LocalApiLifecyclePolicy.resolveStopAction(
                nativeLoaded = true,
                nativeCallTimedOut = false,
                state = LlamaState.ModelReady,
                loadedModelId = "qwen3-vl-4b",
                loadedModelIsMoe = false,
                isHexagonNpu = false,
                denseUsingEmbeddedServer = true,
            ),
        )
        assertEquals(
            LocalApiLifecyclePolicy.PostGenerationAction.APPLY_SILENT_LOOPBACK_DOWNGRADE,
            LocalApiLifecyclePolicy.resolvePostGenerationAction(
                pendingSilentLoopbackDowngrade = true,
                localApiUserExposed = false,
                nativeLoaded = true,
                nativeCallTimedOut = false,
                state = LlamaState.ModelReady,
                loadedModelId = "qwen3-vl-4b",
                loadedModelIsMoe = false,
                isHexagonNpu = false,
                denseUsingEmbeddedServer = true,
            ),
        )
        assertEquals(
            LocalApiLifecyclePolicy.RebindAction.ALLOW_REBIND,
            LocalApiLifecyclePolicy.resolveRebindAction(
                portValid = true,
                nativeLoaded = true,
                nativeCallTimedOut = false,
                state = LlamaState.ModelReady,
                loadedModelId = "qwen3-vl-4b",
                selectedModelId = "qwen3-vl-4b",
                isHexagonNpu = false,
                denseUsingEmbeddedServer = true,
            ),
        )
        // Without denseUsingEmbeddedServer, non-Hexagon dense models remain UNSUPPORTED.
        assertEquals(
            LocalApiLifecyclePolicy.RebindAction.UNSUPPORTED,
            LocalApiLifecyclePolicy.resolveRebindAction(
                portValid = true,
                nativeLoaded = true,
                nativeCallTimedOut = false,
                state = LlamaState.ModelReady,
                loadedModelId = "qwen3-vl-4b",
                selectedModelId = "qwen3-vl-4b",
                isHexagonNpu = false,
                denseUsingEmbeddedServer = false,
            ),
        )
    }
}
