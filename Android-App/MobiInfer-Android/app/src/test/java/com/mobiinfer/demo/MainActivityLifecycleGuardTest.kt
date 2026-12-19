package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MainActivityLifecycleGuardTest {

    @Test
    fun shouldDestroySharedEngineOnlyOnFinalUserExit() {
        // True final exit: last instance, finishing, not config change, not locale restart.
        assertTrue(
            MainActivityLifecycleGuard.shouldDestroySharedEngineOnMainDestroy(
                activeInstancesAfterDecrement = 0,
                isFinishing = true,
                isChangingConfigurations = false,
                isLocaleRestart = false,
            )
        )

        // Overlapping locale restart where replacement Activity #B is already created (active=1).
        assertFalse(
            MainActivityLifecycleGuard.shouldDestroySharedEngineOnMainDestroy(
                activeInstancesAfterDecrement = 1,
                isFinishing = true,
                isChangingConfigurations = false,
                isLocaleRestart = false,
            )
        )

        // Configuration change recreation (rotation / multi-window / OS locale relaunch).
        assertFalse(
            MainActivityLifecycleGuard.shouldDestroySharedEngineOnMainDestroy(
                activeInstancesAfterDecrement = 0,
                isFinishing = true,
                isChangingConfigurations = true,
                isLocaleRestart = false,
            )
        )

        // Explicit in-app locale restart.
        assertFalse(
            MainActivityLifecycleGuard.shouldDestroySharedEngineOnMainDestroy(
                activeInstancesAfterDecrement = 0,
                isFinishing = true,
                isChangingConfigurations = false,
                isLocaleRestart = true,
            )
        )

        // Non-finishing background destroy (system reclamation / process recreation).
        assertFalse(
            MainActivityLifecycleGuard.shouldDestroySharedEngineOnMainDestroy(
                activeInstancesAfterDecrement = 0,
                isFinishing = false,
                isChangingConfigurations = false,
                isLocaleRestart = false,
            )
        )
    }

    @Test
    fun isLiveEngineReadyForSendRejectsStaleActivityFlagWhenEngineDestroyedOrNotReady() {
        assertTrue(
            MainActivityLifecycleGuard.isLiveEngineReadyForSend(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = true,
                engineState = LlamaState.ModelReady,
            )
        )

        // Stale isModelReady=true while engine was torn down to Uninitialized -> must NOT send directly.
        assertFalse(
            MainActivityLifecycleGuard.isLiveEngineReadyForSend(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = false,
                engineState = LlamaState.Uninitialized,
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.isLiveEngineReadyForSend(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = true,
                engineState = LlamaState.Uninitialized,
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.isLiveEngineReadyForSend(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = false,
                engineState = LlamaState.Initializing,
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.isLiveEngineReadyForSend(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = false,
                engineState = LlamaState.Initialized,
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.isLiveEngineReadyForSend(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = false,
                engineState = LlamaState.Error(RuntimeException("boom")),
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.isLiveEngineReadyForSend(
                activityModelReady = true,
                engineInitialized = false,
                engineIsReady = false,
                engineState = null,
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.isLiveEngineReadyForSend(
                activityModelReady = false,
                engineInitialized = true,
                engineIsReady = true,
                engineState = LlamaState.ModelReady,
            )
        )
    }

    @Test
    fun needsEngineReacquisitionDetectsUninitializedReference() {
        assertTrue(MainActivityLifecycleGuard.needsEngineReacquisition(false, null))
        assertTrue(MainActivityLifecycleGuard.needsEngineReacquisition(true, LlamaState.Uninitialized))
        assertFalse(MainActivityLifecycleGuard.needsEngineReacquisition(true, LlamaState.Initializing))
        assertFalse(MainActivityLifecycleGuard.needsEngineReacquisition(true, LlamaState.Initialized))
        assertFalse(MainActivityLifecycleGuard.needsEngineReacquisition(true, LlamaState.ModelReady))
        assertFalse(MainActivityLifecycleGuard.needsEngineReacquisition(true, LlamaState.Error(RuntimeException("err"))))
    }

    @Test
    fun lazyModelSwitchForcesReloadWhenLoadedModelDiffersFromSelected() {
        val loadedA = "qwen4-35b-a3b-q40"
        val selectedB = "minicpm5-15b-a2.5b-q3k-compact"

        // Model A loaded -> user selects Model B -> consumeModelSwitched runs in onResume.
        assertEquals(
            MainActivityLifecycleGuard.PostModelSwitchAction.CLEAR_CHAT_FOR_NEW_MODEL,
            MainActivityLifecycleGuard.resolvePostModelSwitchAction(
                engineIsReady = true,
                engineLoadedModelId = loadedA,
                selectedModelId = selectedB,
                hasVisibleTurns = true,
            )
        )
        // Must NOT replay history or clear KV into stale Model A while Model B is selected.
        assertFalse(
            MainActivityLifecycleGuard.shouldSyncLoadedModelContext(
                engineIsReady = true,
                engineLoadedModelId = loadedA,
                selectedModelId = selectedB,
            )
        )
        // Next turn MUST reload Model B instead of silently sending into Model A.
        assertFalse(
            MainActivityLifecycleGuard.shouldReuseLoadedModel(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = true,
                engineState = LlamaState.ModelReady,
                reacquired = false,
                engineLoadedModelId = loadedA,
                selectedModelId = selectedB,
                budgetReloadPending = false,
                configStale = false,
            )
        )
    }

    @Test
    fun activityRecreationReCollectingModelReadyStillReloadsSelectedModelB() {
        // Model A remains loaded in singleton LlamaEngine while user already selected B;
        // Activity recreates and re-collects LlamaState.ModelReady (activityModelReady flips true),
        // but engineLoadedModelId is still A from LlamaEngine.loadedModelId -> MUST still reload B.
        val loadedA = "qwen4-35b-a3b-q40"
        val selectedB = "minicpm5-15b-a2.5b-q3k-compact"

        assertFalse(
            MainActivityLifecycleGuard.shouldSyncLoadedModelContext(
                engineIsReady = true,
                engineLoadedModelId = loadedA,
                selectedModelId = selectedB,
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.shouldReuseLoadedModel(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = true,
                engineState = LlamaState.ModelReady,
                reacquired = false,
                engineLoadedModelId = loadedA,
                selectedModelId = selectedB,
                budgetReloadPending = false,
                configStale = false,
            )
        )
    }

    @Test
    fun sameLoadedModelReusesCleanlyAndHonorsInvalidationFlags() {
        val modelA = "qwen4-35b-a3b-q40"

        assertTrue(
            MainActivityLifecycleGuard.shouldReuseLoadedModel(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = true,
                engineState = LlamaState.ModelReady,
                reacquired = false,
                engineLoadedModelId = modelA,
                selectedModelId = modelA,
                budgetReloadPending = false,
                configStale = false,
                promptStaleForTool = false,
            )
        )
        // Null loadedModelId or any invalidation flag forces reload.
        assertFalse(
            MainActivityLifecycleGuard.shouldReuseLoadedModel(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = true,
                engineState = LlamaState.ModelReady,
                reacquired = false,
                engineLoadedModelId = null,
                selectedModelId = modelA,
                budgetReloadPending = false,
                configStale = false,
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.shouldReuseLoadedModel(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = true,
                engineState = LlamaState.ModelReady,
                reacquired = true,
                engineLoadedModelId = modelA,
                selectedModelId = modelA,
                budgetReloadPending = false,
                configStale = false,
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.shouldReuseLoadedModel(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = true,
                engineState = LlamaState.ModelReady,
                reacquired = false,
                engineLoadedModelId = modelA,
                selectedModelId = modelA,
                budgetReloadPending = true,
                configStale = false,
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.shouldReuseLoadedModel(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = true,
                engineState = LlamaState.ModelReady,
                reacquired = false,
                engineLoadedModelId = modelA,
                selectedModelId = modelA,
                budgetReloadPending = false,
                configStale = true,
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.shouldReuseLoadedModel(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = true,
                engineState = LlamaState.ModelReady,
                reacquired = false,
                engineLoadedModelId = modelA,
                selectedModelId = modelA,
                budgetReloadPending = false,
                configStale = false,
                promptStaleForTool = true,
            )
        )
    }

    @Test
    fun switchAwayAndBackToResidentModelReusesWithConsistentContext() {
        val modelA = "qwen4-35b-a3b-q40"

        // Case 1: Switched A -> B -> A before returning to MainActivity (turns still visible).
        assertEquals(
            MainActivityLifecycleGuard.PostModelSwitchAction.KEEP_RESIDENT_CHAT,
            MainActivityLifecycleGuard.resolvePostModelSwitchAction(
                engineIsReady = true,
                engineLoadedModelId = modelA,
                selectedModelId = modelA,
                hasVisibleTurns = true,
            )
        )
        // Case 2: Switched A -> B (returned, UI cleared) -> switched back to A (UI empty, KV stale).
        assertEquals(
            MainActivityLifecycleGuard.PostModelSwitchAction.RESET_RESIDENT_CONTEXT,
            MainActivityLifecycleGuard.resolvePostModelSwitchAction(
                engineIsReady = true,
                engineLoadedModelId = modelA,
                selectedModelId = modelA,
                hasVisibleTurns = false,
            )
        )
        // In both cases, Model A stays loaded and can be reused without unloading.
        assertTrue(
            MainActivityLifecycleGuard.shouldReuseLoadedModel(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = true,
                engineState = LlamaState.ModelReady,
                reacquired = false,
                engineLoadedModelId = modelA,
                selectedModelId = modelA,
                budgetReloadPending = false,
                configStale = false,
            )
        )
    }

    @Test
    fun resolveModelForPathMatchesActualGgufEvenIfSelectionRaced() {
        val qwen4 = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-q40", RuntimeBackend.NPU_HEXAGON))
        val minicpm5 = requireNotNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q3k-compact", RuntimeBackend.NPU_HEXAGON))
        val pathFor: (ModelInfo) -> String = { "/data/files/models/${it.id}/${it.ggufFileName}" }

        // Normal path matches selected model.
        assertEquals(
            minicpm5.id,
            MainActivityLifecycleGuard.resolveModelForPath(
                pathToModel = pathFor(minicpm5),
                selectedModel = minicpm5,
                candidates = listOf(qwen4, minicpm5),
                modelPathFor = pathFor,
            ).id
        )

        // Raced selection: caller passed Qwen4 GGUF path while prefs already switched to MiniCPM5.
        assertEquals(
            qwen4.id,
            MainActivityLifecycleGuard.resolveModelForPath(
                pathToModel = pathFor(qwen4),
                selectedModel = minicpm5,
                candidates = listOf(qwen4, minicpm5),
                modelPathFor = pathFor,
            ).id
        )

        // Unknown / sideloaded path falls back cleanly to selectedModel.
        assertEquals(
            minicpm5.id,
            MainActivityLifecycleGuard.resolveModelForPath(
                pathToModel = "/sdcard/custom/sideload.gguf",
                selectedModel = minicpm5,
                candidates = listOf(qwen4, minicpm5),
                modelPathFor = pathFor,
            ).id
        )
    }
}
