package com.mobiinfer.demo

import com.mobiinfer.demo.model.ModelSource
import com.mobiinfer.demo.model.PackageFile
import com.mobiinfer.demo.model.StandardGgufPackage
import com.mobiinfer.demo.model.singleModel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MainActivityLifecycleGuardTest {

    @Test
    fun planDestroyStopsCancelsChatUnconditionallyAndImageOnlyWhenFinishing() {
        val recreating = MainActivityLifecycleGuard.planDestroyStops(isFinishing = false)
        assertTrue(recreating.stopChatGeneration)
        assertFalse(recreating.stopImageGeneration)

        val finishing = MainActivityLifecycleGuard.planDestroyStops(isFinishing = true)
        assertTrue(finishing.stopChatGeneration)
        assertTrue(finishing.stopImageGeneration)
    }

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
        val qwen4 = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-iq4-nl", RuntimeBackend.NPU_HEXAGON))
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
                activeBackend = RuntimeBackend.NPU_HEXAGON,
            )?.id
        )

        // Raced selection: caller passed Qwen4 GGUF path while prefs already switched to MiniCPM5.
        assertEquals(
            qwen4.id,
            MainActivityLifecycleGuard.resolveModelForPath(
                pathToModel = pathFor(qwen4),
                selectedModel = minicpm5,
                candidates = listOf(qwen4, minicpm5),
                modelPathFor = pathFor,
                activeBackend = RuntimeBackend.NPU_HEXAGON,
            )?.id
        )

        // An unregistered path must never be attributed to the selected model.
        assertNull(MainActivityLifecycleGuard.resolveModelForPath(
            "/sdcard/custom/sideload.gguf", minicpm5, listOf(qwen4, minicpm5), pathFor, RuntimeBackend.NPU_HEXAGON,
        ))
    }

    @Test fun aLateDownloadCannotSubmitAnOldAttachmentOrOverwriteNewInput() {
        assertFalse(MainActivityLifecycleGuard.hasNewDraft(null, false, false, false))
        assertFalse(MainActivityLifecycleGuard.hasNewDraft("", false, false, false))
        assertTrue(MainActivityLifecycleGuard.hasNewDraft("new draft", false, false, false))
        assertTrue(MainActivityLifecycleGuard.hasNewDraft("", true, false, false))
        assertTrue(MainActivityLifecycleGuard.hasNewDraft("", false, true, false))
        assertTrue(MainActivityLifecycleGuard.hasNewDraft(null, false, false, true))
    }

    @Test fun resolveModelByDirectoryWithoutGuessingAtMissingOrAmbiguousPaths() {
        fun fixture(id: String, dir: String) = ModelInfo(
            singleModel(id, id, StandardGgufPackage(
                quant = "Q4_K_M", description = ModelDescriptionKey.LOCAL,
                gguf = PackageFile("model.gguf"), source = ModelSource(), storageDir = dir,
                backends = RuntimeBackend.entries.toSet(),
            )),
            RuntimeBackend.NPU_HEXAGON,
        )
        val first = fixture("first", "one")
        val other = fixture("other", "two")
        val imported = fixture("import", "one").copy(localRelativePath = "source.gguf", localSourcePath = "/sdcard/source.gguf")
        val stale = fixture("removed", "one")
        fun lookup(path: String, candidates: List<ModelInfo> = listOf(stale, first, other, imported)) =
            MainActivityLifecycleGuard.resolveModelForPath(path, other, candidates, { model ->
                require(model !== stale) { "Invalid local model path" }
                model.localSourcePath ?: "/models/${model.effectiveDirName}/${model.ggufFileName}"
            }, RuntimeBackend.NPU_HEXAGON)
        assertEquals(first, lookup("/models/one/./model.gguf"))
        assertEquals(other, lookup("/models/two/model.gguf"))
        assertEquals(imported, lookup("/sdcard/source.gguf"))
        assertNull(lookup("/models/three/model.gguf"))
        assertNull(lookup(""))
        assertNull(lookup("/models/two/model.gguf", listOf(fixture("ambiguous", "two"), other)))
    }

    @Test
    fun observerContextSyncSuppressedDuringActiveLoadSoImageRestoreCannotRaceSetSystemPrompt() {
        val modelId = "qwen4-35b-a3b-q40"

        // Regression test for #378:
        // Opening a saved conversation with images sets pendingRestore = true while no model
        // is loaded. When the user sends a follow-up, loadModelThenSend() sets
        // isInlineModelLoad = true, calls loadModel() (which emits LlamaState.ModelReady and
        // sets readyForSystemPrompt = true), then applyChatSystemPrompt() -> setSystemPrompt(),
        // then restoreConversation(turns_with_images).
        // If engine.state observer runs restoreCurrentConversationHistory() ->
        // resetAndRestoreConversation() on that ModelReady emission during the load, it clears
        // readyForSystemPrompt = false right before setSystemPrompt() and crashes with
        // IllegalStateException("System prompt must be set RIGHT AFTER model loaded!").
        assertFalse(
            MainActivityLifecycleGuard.shouldRunObserverContextSync(
                engineIsReady = true,
                engineLoadedModelId = modelId,
                selectedModelId = modelId,
                isInlineModelLoad = true,
                isQuietReload = false,
                isDefaultModelLoad = false,
                navigatingInternalActivity = false,
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.shouldRunObserverContextSync(
                engineIsReady = true,
                engineLoadedModelId = modelId,
                selectedModelId = modelId,
                isInlineModelLoad = false,
                isQuietReload = true,
                isDefaultModelLoad = false,
                navigatingInternalActivity = false,
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.shouldRunObserverContextSync(
                engineIsReady = true,
                engineLoadedModelId = modelId,
                selectedModelId = modelId,
                isInlineModelLoad = false,
                isQuietReload = false,
                isDefaultModelLoad = true,
                navigatingInternalActivity = false,
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.shouldRunObserverContextSync(
                engineIsReady = true,
                engineLoadedModelId = modelId,
                selectedModelId = modelId,
                isInlineModelLoad = false,
                isQuietReload = false,
                isDefaultModelLoad = false,
                navigatingInternalActivity = true,
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.shouldRunObserverContextSync(
                engineIsReady = true,
                engineLoadedModelId = modelId,
                selectedModelId = modelId,
                isInlineModelLoad = false,
                isQuietReload = false,
                isDefaultModelLoad = false,
                navigatingInternalActivity = false,
                settingsChatSetupPending = true,
            )
        )

        // End-to-end state-machine simulation for restoring a 14-turn, 1-image conversation
        // across inline load: observer MUST NOT intercept ModelReady before setSystemPrompt().
        var readyForSystemPrompt = false
        var restoredImageCount = 0
        val events = mutableListOf<String>()
        val imageTurns = List(14) { idx ->
            ChatHistoryTurn(
                role = if (idx % 2 == 0) "user" else "assistant",
                text = "turn $idx",
                imageUris = if (idx == 0) listOf("content://media/external/images/1") else emptyList(),
            )
        }

        // Step 1: Inline load starts and loadModel() emits ModelReady with readyForSystemPrompt=true.
        val isInlineModelLoad = true
        readyForSystemPrompt = true

        // Step 2: ModelReady observer fires synchronously/concurrently; guard MUST block it.
        if (MainActivityLifecycleGuard.shouldRunObserverContextSync(
                engineIsReady = true,
                engineLoadedModelId = modelId,
                selectedModelId = modelId,
                isInlineModelLoad = isInlineModelLoad,
                isQuietReload = false,
                isDefaultModelLoad = false,
                navigatingInternalActivity = false,
            )
        ) {
            // Buggy path: observer calls resetAndRestoreConversation() before setSystemPrompt().
            readyForSystemPrompt = false
            events.add("observer_reset_and_restore")
        }

        // Step 3: loadModelThenSend() calls setSystemPrompt(), checking the exact LlamaEngine invariant.
        check(readyForSystemPrompt) { "System prompt must be set RIGHT AFTER model loaded!" }
        readyForSystemPrompt = false
        events.add("set_system_prompt")

        // Step 4: loadModelThenSend() replays the 14-turn, 1-image conversation cleanly.
        restoredImageCount = imageTurns.sumOf { it.imageUris.size }
        events.add("restore_conversation:${imageTurns.size}_turns_${restoredImageCount}_images")

        assertEquals(
            listOf("set_system_prompt", "restore_conversation:14_turns_1_images"),
            events,
        )
        assertEquals(1, restoredImageCount)

        // When no load/handoff owns the engine, observer sync IS allowed (e.g., switching
        // conversations in the drawer on an already-loaded model).
        assertTrue(
            MainActivityLifecycleGuard.shouldRunObserverContextSync(
                engineIsReady = true,
                engineLoadedModelId = modelId,
                selectedModelId = modelId,
                isInlineModelLoad = false,
                isQuietReload = false,
                isDefaultModelLoad = false,
                navigatingInternalActivity = false,
                settingsChatSetupPending = false,
            )
        )
    }

    @Test
    fun postCallBackfillNeverDisablesComposerOrShowsThinkingToast() {
        // Post-call backfill alone leaves coreBusy=false -> composer & call buttons stay enabled!
        assertFalse(
            MainActivityLifecycleGuard.isComposerBusy(
                coreBusy = false,
                isVideoProcessing = false,
                inputEnabled = true,
            )
        )
        assertTrue(
            MainActivityLifecycleGuard.isComposerBusy(
                coreBusy = true,
                isVideoProcessing = false,
                inputEnabled = true,
            )
        )

        // If explainBusy is ever evaluated when only backfill is running, it MUST NOT map to THINKING.
        assertEquals(
            MainActivityLifecycleGuard.BusyReason.OMNI_BACKFILL_FINISHING,
            MainActivityLifecycleGuard.resolveBusyReason(
                imageApiBusy = false,
                imageStackBusy = false,
                contextCompacting = false,
                inlineModelLoading = false,
                imagePrefilling = false,
                videoProcessing = false,
                coreBusy = false,
                omniPostCallFinishing = true,
            )
        )
        // Genuine active generation / call still maps to THINKING.
        assertEquals(
            MainActivityLifecycleGuard.BusyReason.THINKING,
            MainActivityLifecycleGuard.resolveBusyReason(
                imageApiBusy = false,
                imageStackBusy = false,
                contextCompacting = false,
                inlineModelLoading = false,
                imagePrefilling = false,
                videoProcessing = false,
                coreBusy = true,
                omniPostCallFinishing = false,
            )
        )
        // Specific busy causes keep priority over THINKING and backfill.
        assertEquals(
            MainActivityLifecycleGuard.BusyReason.IMAGE_STACK,
            MainActivityLifecycleGuard.resolveBusyReason(
                imageApiBusy = false,
                imageStackBusy = true,
                contextCompacting = false,
                inlineModelLoading = false,
                imagePrefilling = false,
                videoProcessing = false,
                coreBusy = true,
                omniPostCallFinishing = true,
            )
        )
    }

    @Test
    fun interactiveActionDuringBackfillCancelsBackfillAndWaitsCleanly() {
        // User taps Send / Call / Minutes / Clear Chat during post-call backfill:
        // cancel backfill + wait for NPU release (never BLOCK_BUSY).
        assertEquals(
            MainActivityLifecycleGuard.BackfillYieldDecision.CANCEL_BACKFILL_AND_WAIT,
            MainActivityLifecycleGuard.resolveBackfillYieldAction(
                coreBusy = false,
                omniPostCallFinishing = true,
                needsNpuRelease = true,
            )
        )
        // Non-NPU immediate UI action can proceed right away after cancelling backfill.
        assertEquals(
            MainActivityLifecycleGuard.BackfillYieldDecision.PROCEED_NOW,
            MainActivityLifecycleGuard.resolveBackfillYieldAction(
                coreBusy = false,
                omniPostCallFinishing = true,
                needsNpuRelease = false,
            )
        )
        // True active call or generation still blocks as busy.
        assertEquals(
            MainActivityLifecycleGuard.BackfillYieldDecision.BLOCK_BUSY,
            MainActivityLifecycleGuard.resolveBackfillYieldAction(
                coreBusy = true,
                omniPostCallFinishing = false,
                needsNpuRelease = true,
            )
        )
        // Fully idle proceeds immediately.
        assertEquals(
            MainActivityLifecycleGuard.BackfillYieldDecision.PROCEED_NOW,
            MainActivityLifecycleGuard.resolveBackfillYieldAction(
                coreBusy = false,
                omniPostCallFinishing = false,
                needsNpuRelease = true,
            )
        )
    }
}
