package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ImageStackLifecycleCoordinatorTest {

    private val chatModel = ModelInfo.DEFAULT_MODEL
    private val fp16 = imageModel("sd-moss-image-fp16")
    private val q4 = imageModel(ModelInfo.DEFAULT_IMAGE_MODEL_ID)
    private val krea = imageModel("sd-krea2-turbo-q4")
    private val h3 = ModelInfo.AVAILABLE_MODELS.first { it.isH3Video }

    @Test
    fun missingWeightsWithoutPermissionAbortPreparationWithoutDownloading() = runBlocking {
        val result = ensureImageWeights(modelsExist = false, allowDownload = false) {
            error("Missing weights must never trigger an unapproved download")
        }
        assertEquals(ImageWeightsPreparation.Missing, result)
    }

    @Test
    fun approvedMissingWeightsInvokeDownloaderAndReportItsResult() = runBlocking {
        for (succeeds in listOf(true, false)) {
            var downloads = 0
            val result = ensureImageWeights(modelsExist = false, allowDownload = true) {
                downloads++
                succeeds
            }
            assertEquals(1, downloads)
            assertEquals(
                if (succeeds) ImageWeightsPreparation.Ready else ImageWeightsPreparation.DownloadFailed,
                result,
            )
        }
    }

    @Test
    fun installedWeightsSkipDownloaderRegardlessOfPermission() = runBlocking {
        for (allowDownload in listOf(false, true)) {
            val result = ensureImageWeights(modelsExist = true, allowDownload = allowDownload) {
                error("Installed weights must never trigger a download")
            }
            assertEquals(ImageWeightsPreparation.Ready, result)
        }
    }

    @Test
    fun imageToolUsesInstalledWeightsWithoutPromptingOrAuthorizingDownload() = runBlocking {
        val decision = resolveImageToolDownload(
            modelsExist = true,
            isInteractive = { true },
            downloadStatus = { error("Installed weights do not need a download status") },
            confirmDownload = { error("Installed weights do not need confirmation") },
        )
        assertEquals(ImageToolDownloadDecision.UseInstalled, decision)
        assertFalse(decision.allowDownload)
    }

    @Test
    fun imageToolRejectsMissingWeightsInBackgroundWithoutPrompting() = runBlocking {
        val decision = resolveImageToolDownload(
            modelsExist = false,
            isInteractive = { false },
            downloadStatus = { ModelDownloadController.Status.Idle },
            confirmDownload = { error("Background work must never prompt") },
        )
        assertEquals(ImageToolDownloadDecision.DownloadRequired, decision)
        assertFalse(decision.allowDownload)
    }

    @Test
    fun imageToolRequiresConsentToDownloadMissingWeights() = runBlocking {
        for (confirmed in listOf(false, true)) {
            var prompts = 0
            val decision = resolveImageToolDownload(
                modelsExist = false,
                isInteractive = { true },
                downloadStatus = { ModelDownloadController.Status.Idle },
                confirmDownload = {
                    prompts++
                    confirmed
                },
            )
            assertEquals(1, prompts)
            assertEquals(
                if (confirmed) ImageToolDownloadDecision.DownloadConfirmed else ImageToolDownloadDecision.Cancelled,
                decision,
            )
            assertEquals(confirmed, decision.allowDownload)
        }
    }

    @Test
    fun imageToolDiscardsConfirmationIfHostStopsBeingInteractive() = runBlocking {
        var interactive = true
        val decision = resolveImageToolDownload(
            modelsExist = false,
            isInteractive = { interactive },
            downloadStatus = { ModelDownloadController.Status.Idle },
            confirmDownload = {
                interactive = false
                true
            },
        )
        assertEquals(ImageToolDownloadDecision.Cancelled, decision)
        assertFalse(decision.allowDownload)
    }

    @Test
    fun imageToolLeavesRunningAndPausedDownloadsToModelManagement() = runBlocking {
        val progress = LlamaEngine.Companion.DownloadProgress("paused", 40L, 100L)
        val statuses = listOf(
            ModelDownloadController.Status.Running(q4.id, "Downloading", 0.4f) to
                ImageToolDownloadDecision.DownloadRunning,
            ModelDownloadController.Status.Paused(q4.id, progress) to ImageToolDownloadDecision.DownloadPaused,
        )
        for ((status, expected) in statuses) {
            val decision = resolveImageToolDownload(
                modelsExist = false,
                isInteractive = { true },
                downloadStatus = { status },
                confirmDownload = { error("Existing download must be managed in Model Management") },
            )
            assertEquals(expected, decision)
            assertFalse(decision.allowDownload)
        }
    }

    @Test
    fun chatDrawingReusesInstalledFp16() {
        assertEquals(fp16, resolveToolModel(chatModel, listOf(fp16)))
    }

    @Test
    fun chatDrawingPrefersInstalledDefaultOverEarlierFp16() {
        assertEquals(q4, resolveToolModel(chatModel, listOf(fp16, q4)) { it == fp16 })
    }

    @Test
    fun chatDrawingSkipsInstalledH3AndFallsBackToDefault() {
        assertEquals(q4, resolveToolModel(chatModel, listOf(h3)))
    }

    @Test
    fun chatDrawingFallsBackToDefaultWithNoInstalledModels() {
        assertEquals(q4, resolveToolModel(chatModel, emptyList()))
    }

    @Test
    fun selectedStillImageModelTakesPriorityWithoutScanningInstalledModels() {
        assertEquals(
            krea,
            ImageStackLifecycleCoordinator.resolveImageModelForTool(
                selected = krea,
                installed = { error("The selected still-image model should be used directly") },
                isCompatible = { error("Activation checks the selected model before generation") },
            ),
        )
    }

    @Test
    fun selectedH3DoesNotOverrideInstalledStillImageModel() {
        assertEquals(fp16, resolveToolModel(h3, listOf(fp16, h3)))
    }

    @Test
    fun compatibleInstalledCheckpointWinsAmongNonDefaultModels() {
        assertEquals(krea, resolveToolModel(chatModel, listOf(fp16, krea)) { it == krea })
    }

    @Test
    fun installedNonDefaultModelsUseCatalogOrderWhenCompatibilityIsEqual() {
        val installed = listOf(fp16, krea)
        assertEquals(fp16, resolveToolModel(chatModel, installed))
        assertEquals(fp16, resolveToolModel(chatModel, installed) { false })
    }

    @Test
    fun localApiUsesSelectedModelOnlyWhenInstalled() {
        assertEquals(krea, resolveApiModel(krea.id, listOf(fp16, q4, krea)))
        assertEquals(q4, resolveApiModel(krea.id, listOf(fp16, q4)))
    }

    @Test
    fun localApiSharesInstalledStillImagePreference() {
        assertEquals(fp16, resolveApiModel(chatModel.id, listOf(fp16)))
        assertEquals(krea, resolveApiModel(h3.id, listOf(fp16, krea, h3)) { it == krea })
        assertNull(resolveApiModel(h3.id, listOf(h3)))
        assertNull(resolveApiModel(chatModel.id, emptyList()))
    }

    private fun imageModel(id: String): ModelInfo = ModelInfo.AVAILABLE_MODELS.first { it.id == id }

    private fun resolveToolModel(
        selected: ModelInfo,
        installed: List<ModelInfo>,
        isCompatible: (ModelInfo) -> Boolean = { true },
    ): ModelInfo = ImageStackLifecycleCoordinator.resolveImageModelForTool(selected, { installed }, isCompatible)

    private fun resolveApiModel(
        selectedId: String,
        installed: List<ModelInfo>,
        isCompatible: (ModelInfo) -> Boolean = { true },
    ): ModelInfo? = ImageLocalApiController.resolveInstalledDefaultImageModel(selectedId, installed, isCompatible)

    @Test
    fun lateImageApiCallbacksCannotOverwriteSamePortRestartOrStop() {
        val first = ImageLocalApiController.RunningInfo(running = true, port = 8080, epoch = 1)
        val restarted = first.copy(epoch = 2)
        val info = MutableStateFlow(first)
        // Force a restart between reading the old snapshot and publishing its stats.
        info.updateForImageApiEpoch(1) {
            info.value = restarted
            it.copy(busy = true, totalErrors = 1)
        }
        info.updateForImageApiEpoch(1) { it.copy(loadedModelId = "old") }
        assertEquals(restarted, info.value)
        info.updateForImageApiEpoch(2) { it.copy(totalRequests = 2) }
        info.updateForImageApiEpoch(2) { it.copy(loadedModelId = "current") }
        assertEquals(restarted.copy(totalRequests = 2, loadedModelId = "current"), info.value)
        info.value = ImageLocalApiController.RunningInfo()
        info.updateForImageApiEpoch(2) { it.copy(busy = true) }
        assertEquals(ImageLocalApiController.RunningInfo(), info.value)
    }

    @Test
    fun imageLoadRequiresConfirmedChatReleaseUnderMemoryPressure() = runBlocking {
        class UnloadRejectedForTest : RuntimeException("unload-failed")
        val lease = DualStackArbitrator.LeaseEngine()
        val events = mutableListOf<String>()
        suspend fun prepare(
            state: LlamaState,
            id: String?,
            required: Boolean = true,
            unload: suspend () -> Unit = {},
        ) {
            try {
                lease.withImageLease(
                    evaluateAdmission = {
                        if (required) {
                            DualStackArbitrator.ImageAdmissionAction.UNLOAD_LLM_FIRST
                        } else {
                            DualStackArbitrator.ImageAdmissionAction.PROCEED
                        }
                    },
                    unloadLlm = { ChatModelRelease.confirm(unload, { state }, { id }) },
                    onLlmUnloaded = { events += "released" },
                    onBusy = { throw AssertionError("unexpected busy") },
                    onUnloadFailed = { throw UnloadRejectedForTest() },
                ) {
                    events += "load"
                }
            } catch (_: UnloadRejectedForTest) {
                // Expected when chat model release is not confirmed.
            }
        }

        prepare(LlamaState.Initialized, null) { error("native failure") }
        prepare(LlamaState.ModelReady, "chat")
        prepare(LlamaState.Initialized, "chat")
        prepare(LlamaState.UnloadingModel, null)
        prepare(LlamaState.Error(Exception("timeout")), null)
        try {
            prepare(LlamaState.Initialized, null) { throw CancellationException("cancelled") }
            error("Cancellation must propagate")
        } catch (_: CancellationException) {
            // Cancellation must not trigger either callback.
        }
        assertTrue(events.isEmpty())

        prepare(LlamaState.Initialized, null) { events += "unload" }
        assertEquals(listOf("unload", "released", "load"), events)
        events.clear()
        prepare(LlamaState.ModelReady, "chat", required = false) { events += "unexpected" }
        assertEquals(listOf("load"), events)
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, lease.activeStackFlow.value)
    }

    @Test
    fun sharedEngineMustMatchActualSessionAfterUiApiUiSwitch() {
        val ui = ImageModelSession("A", "/a")
        val api = ImageModelSession("B", "/b")
        assertTrue(ui.canReuse(ui.copy(), true, ImageState.Ready))
        assertFalse(ui.canReuse(api, true, ImageState.Ready))
        assertFalse(api.canReuse(ui, true, ImageState.Ready))
        assertFalse(ui.canReuse(null, true, ImageState.Ready))
        assertFalse(ui.canReuse(ui, false, ImageState.Ready))
        assertFalse(ui.canReuse(ui, true, ImageState.Error(Exception("failed"))))
        assertFalse(ui.canReuse(ui, true, ImageState.LoadingModel))
    }

    @Test
    fun sharedDiffusionPathAloneCannotAuthorizeReuse() {
        val requested = ImageModelSession("A", "/shared")
        for (other in listOf(
            requested.copy(modelId = "B"),
            requested.copy(llmPath = "/te"),
            requested.copy(vaePath = "/vae"),
            requested.copy(tokenizerPath = "/tokenizer"),
            requested.copy(connectorsPath = "/connectors"),
            requested.copy(moeManifestPath = "/manifest"),
            requested.copy(moeMode = ImageEngine.MOE_MODE_AUTO),
            requested.copy(moeBackend = "HTP0"),
            requested.copy(moeBudgetMb = 256),
            requested.copy(backend = "cpu"),
            requested.copy(nThreads = 4),
        )) {
            assertFalse(other.toString(), requested.canReuse(other, true, ImageState.Ready))
        }
    }

    @Test
    fun oldStopCannotTearDownForegroundServiceOfRestartedServer() {
        val lock = Any()
        var running = false
        var stops = 0
        fun finish(close: () -> Unit) = finishImageApiStop(
            lock,
            closePrevious = close,
            hasServer = {
                assertTrue(Thread.holdsLock(lock))
                running
            },
            stopForeground = {
                assertTrue(Thread.holdsLock(lock))
                stops++
            },
        )
        finish { synchronized(lock) { running = true } }
        assertEquals(0, stops)
        running = false
        finish { error("worker close failed") }
        assertEquals(1, stops)
    }

    @Test
    fun computeImageStackBytesPrefersMeasuredOnDiskSizeAndClampsFloor() {
        assertEquals(
            8_000_000_000L,
            ImageStackLifecycleCoordinator.computeImageStackBytes(
                onDiskBytes = 8_000_000_000L,
                fallbackInstalledBytes = 9_500_000_000L,
            ),
        )
        assertEquals(
            9_500_000_000L,
            ImageStackLifecycleCoordinator.computeImageStackBytes(
                onDiskBytes = 0L,
                fallbackInstalledBytes = 9_500_000_000L,
            ),
        )
        assertEquals(
            1L,
            ImageStackLifecycleCoordinator.computeImageStackBytes(
                onDiskBytes = 0L,
                fallbackInstalledBytes = 0L,
            ),
        )
        assertEquals(
            1L,
            ImageStackLifecycleCoordinator.computeImageStackBytes(
                onDiskBytes = -10L,
                fallbackInstalledBytes = -5L,
            ),
        )
    }

    @Test
    fun classifyDownloadStatusDistinguishesTerminalPausedAndProgress() {
        val pausedProgress = LlamaEngine.Companion.DownloadProgress("paused", 40L, 100L)
        assertEquals(
            ImageStackLifecycleCoordinator.DownloadOutcome.Done,
            ImageStackLifecycleCoordinator.classifyDownloadStatus(
                ModelDownloadController.Status.Completed("m1"),
            ),
        )
        assertEquals(
            ImageStackLifecycleCoordinator.DownloadOutcome.Aborted,
            ImageStackLifecycleCoordinator.classifyDownloadStatus(
                ModelDownloadController.Status.Failed("m1", "timeout"),
            ),
        )
        assertEquals(
            ImageStackLifecycleCoordinator.DownloadOutcome.Aborted,
            ImageStackLifecycleCoordinator.classifyDownloadStatus(
                ModelDownloadController.Status.Cancelled("m1"),
            ),
        )
        assertEquals(
            ImageStackLifecycleCoordinator.DownloadOutcome.Paused,
            ImageStackLifecycleCoordinator.classifyDownloadStatus(
                ModelDownloadController.Status.Paused("m1", pausedProgress),
            ),
        )
        assertEquals(
            ImageStackLifecycleCoordinator.DownloadOutcome.Progress,
            ImageStackLifecycleCoordinator.classifyDownloadStatus(
                ModelDownloadController.Status.Running("m1", "Downloading", 0.4f),
            ),
        )
        assertEquals(
            ImageStackLifecycleCoordinator.DownloadOutcome.Progress,
            ImageStackLifecycleCoordinator.classifyDownloadStatus(ModelDownloadController.Status.Idle),
        )
    }

    @Test
    fun selectDistinctSeedSkipsUsedSeedAndBoundsRetries() {
        val candidates = ArrayDeque(listOf(42L, 42L, 99L))
        val picked = ImageStackLifecycleCoordinator.selectDistinctSeed(used = 42L) {
            candidates.removeFirst()
        }
        assertEquals(99L, picked)
        assertNotEquals(42L, picked)

        var calls = 0
        val exhausted = ImageStackLifecycleCoordinator.selectDistinctSeed(used = 7L) {
            calls++
            7L
        }
        assertNotEquals(7L, exhausted)
        assertEquals("Loop must stop after initial draw + 8 retries", 9, calls)

        assertEquals(
            123L,
            ImageStackLifecycleCoordinator.selectDistinctSeed(used = null) { 123L },
        )
    }
}
