package com.mobiinfer.demo

import android.os.Debug
import android.os.SystemClock
import android.util.Log
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import com.mobiinfer.demo.imagegen.MemoryBudget
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.mapNotNull
import kotlinx.coroutines.flow.takeWhile
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

/**
 * One request to the image engine: prompt, draw parameters, seed, and checkpoint.
 */
internal data class ImageRequest(
    val prompt: String,
    val width: Int,
    val height: Int,
    val steps: Int,
    val cfg: Float,
    val negativePrompt: String,
    val seed: Long,
    val model: ModelInfo,
)

internal enum class ImageWeightsPreparation { Ready, Missing, DownloadFailed }

internal suspend fun ensureImageWeights(
    modelsExist: Boolean,
    allowDownload: Boolean,
    download: suspend () -> Boolean,
): ImageWeightsPreparation = when {
    modelsExist -> ImageWeightsPreparation.Ready
    !allowDownload -> ImageWeightsPreparation.Missing
    download() -> ImageWeightsPreparation.Ready
    else -> ImageWeightsPreparation.DownloadFailed
}

/**
 * Manages the on-device image generation stack lifecycle: model preparation,
 * inline checkpoint download, RAM-budget chat-model coexistence/unloading,
 * deferred safe release while draws are in flight, seed selection, and orphan
 * PNG cleanup.
 *
 * Extracted from [MainActivity] while preserving exact memory, lifecycle, and
 * coroutine cancellation semantics.
 */
internal class ImageStackLifecycleCoordinator(
    private val activity: AppCompatActivity,
    private val isImageJobActive: () -> Boolean,
    private val updateAiStatus: (messageId: Long, status: String?) -> Unit,
    private val showInsufficientStorageDialog: (modelName: String, decision: StoragePreflight.SpaceDecision) -> Unit,
    private val isDownloadNotificationBusy: () -> Boolean,
    private val withDownloadNotification: ((Boolean) -> Unit) -> Unit,
    private val isChatModelReady: () -> Boolean,
    private val onChatModelUnloadedForImage: () -> Unit,
    private val llamaEngineProvider: () -> LlamaEngine,
    private val confirmModelStorage: suspend () -> Boolean,
) {
    var imageEngine: ImageEngine? = null
        private set

    val isImageModelLoaded: Boolean
        get() {
            val live = imageEngine?.takeUnless { it.isDestroyed } ?: ImageEngine.getInstanceOrNull()
            return live?.isLoaded == true
        }

    val loadedImageModelId: String?
        get() {
            val live = imageEngine?.takeUnless { it.isDestroyed } ?: ImageEngine.getInstanceOrNull()
            return if (live != null && live.isLoaded) live.loadedSession?.modelId else null
        }

    var lastImageStartAt: Long = 0L
        private set
    @Volatile
    var lastImagePreparationError: String? = null
        private set

    private var pendingImageRelease: Boolean = false

    val isGenerating: Boolean
        get() = imageEngine?.isGenerating == true

    fun markDrawStarted() {
        lastImageStartAt = SystemClock.elapsedRealtime()
    }

    fun currentImageRequest(prompt: String, model: ModelInfo): ImageRequest {
        val ctx = activity.applicationContext
        return ImageRequest(
            prompt = prompt,
            model = model,
            width = LlamaEngine.getImageGenWidth(ctx),
            height = LlamaEngine.getImageGenHeight(ctx),
            steps = LlamaEngine.getImageGenSteps(ctx, model),
            cfg = LlamaEngine.getImageGenCfg(ctx, model),
            negativePrompt = LlamaEngine.getImageNegativePrompt(ctx),
            seed = LlamaEngine.getImageGenSeed(ctx),
        )
    }

    /** Uses the selected image model or an installed checkpoint before downloading. */
    suspend fun imageModelForTool(): ModelInfo = withContext(Dispatchers.IO) {
        val context = activity.applicationContext
        resolveImageModelForTool(
            selected = LlamaEngine.getSelectedModel(context),
            installed = { ImageLocalApiController.installedImageModels(context) },
            isCompatible = { it.currentCompatibility().selectedBackend != null },
        )
    }

    /**
     * Drops the image stack. Deferred while a draw or active HTP0 IMAGE lease
     * is running to avoid UAF on the active native generation thread.
     */
    fun releaseImageEngine() {
        if (isImageJobActive() ||
            imageEngine?.isGenerating == true ||
            ImageLocalApiController.isRunning ||
            ImageLocalApiController.isBusy ||
            ImageLocalApiController.isInteractiveEngineActive() ||
            DualStackArbitrator.isImageActive
        ) {
            CriticalLog.log("image", "release deferred: a draw, HTP lease, or Image API server is still running")
            pendingImageRelease = true
            return
        }
        pendingImageRelease = false
        ImageIdleReleaseController.onExplicitRelease()
        val destroyed = imageEngine?.takeUnless { it.isDestroyed } ?: ImageEngine.getInstanceOrNull()
        imageEngine = null
        if (destroyed != null) {
            DualStackArbitrator.destroyImageEngineAsync(destroyed)
        }
        ImageLocalApiController.syncLoadedModelState()
    }

    /** Runs a release that was deferred while a draw was in flight. */
    fun releaseImageEngineIfPending() {
        if (!pendingImageRelease) return
        if (isImageJobActive() ||
            imageEngine?.isGenerating == true ||
            ImageLocalApiController.isRunning ||
            ImageLocalApiController.isBusy ||
            ImageLocalApiController.isInteractiveEngineActive() ||
            DualStackArbitrator.isImageActive
        ) {
            return
        }
        CriticalLog.log("image", "running the deferred engine release")
        releaseImageEngine()
    }

    /** Releases the native image context after a tool-triggered draw before chat reload. */
    suspend fun releaseLoadedContextForToolReload(engine: ImageEngine?) {
        try {
            val released = DualStackArbitrator.releaseIdleImageEngineIfUnowned(engine)
            if (released) {
                ImageIdleReleaseController.onExplicitRelease()
            } else if (engine?.isLoaded == true && !engine.isDestroyed) {
                CriticalLog.log("image", "skipping tool-reload image release: image stack is actively owned")
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "Failed to release image context before chat reload", e)
        }
    }

    /** An existing picture must never trigger a partial checkpoint load or a download. */
    internal fun hasRedrawWeights(model: ModelInfo): Boolean {
        val ctx = activity.applicationContext
        val file = File(LlamaEngine.modelPath(ctx, model))
        return ModelStorage.isCompleteExtraFile(file, model.ggufBytes) &&
            model.extraFiles.all { ModelStorage.hasExtraFile(ctx, it, model.extraFileBytes[it]) }
    }

    sealed class PreparedExecutionResult<out T> {
        data class Executed<T>(val value: T) : PreparedExecutionResult<T>()
        object PreparationFailed : PreparedExecutionResult<Nothing>()
    }

    private class PreparationAbortedException(val userMessage: String) : RuntimeException(userMessage)

    /**
     * Ensures `libimagegen` has [imageModel] loaded (downloading it first only
     * with [allowDownload] and unloading the chat model when coexistence/MoE rules require
     * it) and runs [block] under an exclusive process-wide
     * [DualStackArbitrator] IMAGE lease so no LLM load/turn can race on HTP0
     * between model preparation and `generate()`.
     */
    suspend fun <T> withPreparedImageEngine(
        imageModel: ModelInfo,
        width: Int,
        height: Int,
        statusMessageId: Long,
        loadToken: Long,
        progressListener: ImageEngine.ProgressListener,
        isReseed: Boolean = false,
        allowDownload: Boolean = false,
        isCurrent: () -> Boolean,
        onPreparationStatus: (String) -> Unit = { updateAiStatus(statusMessageId, it) },
        block: suspend (ImageEngine) -> T,
    ): PreparedExecutionResult<T> {
        val ctx = activity.applicationContext
        if (!prepareImageWeights(imageModel, isReseed, allowDownload, isCurrent, onPreparationStatus)) {
            return PreparedExecutionResult.PreparationFailed
        }

        val engine = imageEngine?.takeUnless { it.isDestroyed } ?: ImageEngine.getInstance(ctx)
        imageEngine = engine
        // A missing optional native bundle cannot be fixed by unloading chat.
        if (!engine.awaitInitialized()) {
            lastImagePreparationError = engine.lastError ?: activity.getString(R.string.image_load_failed)
            return PreparedExecutionResult.PreparationFailed
        }
        if (!isCurrent()) return PreparedExecutionResult.PreparationFailed
        if (ImageLocalApiController.isBusy || engine.isGenerating || engine.state.value is ImageState.LoadingModel) {
            CriticalLog.log("image", "prepareImageEngine aborted: Image Local API is actively using ImageEngine")
            lastImagePreparationError = activity.getString(R.string.image_api_busy_interactive_conflict)
            return PreparedExecutionResult.PreparationFailed
        }

        val liveLlama = LlamaEngine.getInstanceOrNull()
        if (liveLlama != null) {
            // Never interrupt an active external :8080 Local API client; reject cleanly.
            if (liveLlama.hasActiveExternalLocalApiRequests()) {
                CriticalLog.log("image", "prepareImageEngine aborted: external LLM Local API is actively serving")
                lastImagePreparationError = activity.getString(R.string.image_llm_busy_conflict)
                return PreparedExecutionResult.PreparationFailed
            }
            // If an in-app chat turn was just cancelled via onCancelActiveGeneration(),
            // wait briefly for its coroutine to release the LLM lease before proceeding.
            if (DualStackArbitrator.isLlmActive || liveLlama.isActivelyBusyForImageArbitration()) {
                // An unrelated turn may have started while the image engine initialized.
                if (isReseed) {
                    lastImagePreparationError = activity.getString(R.string.image_llm_busy_conflict)
                    return PreparedExecutionResult.PreparationFailed
                }
                liveLlama.cancelGeneration()
                val drained = DualStackArbitrator.awaitLlmIdle(
                    timeoutMs = CHAT_DRAIN_TIMEOUT_MS,
                    isExternalBusy = { liveLlama.isActivelyBusyForImageArbitration() },
                )
                if (!drained) {
                    CriticalLog.log("image", "prepareImageEngine aborted: chat model did not go idle within ${CHAT_DRAIN_TIMEOUT_MS} ms")
                    lastImagePreparationError = activity.getString(R.string.image_llm_busy_conflict)
                    return PreparedExecutionResult.PreparationFailed
                }
            }
        } else if (DualStackArbitrator.isLlmActive) {
            if (isReseed) {
                lastImagePreparationError = activity.getString(R.string.image_llm_busy_conflict)
                return PreparedExecutionResult.PreparationFailed
            }
            // An asynchronous idle image teardown transition (EVICTING_IMAGE_FOR_LLM)
            // may still be completing even when no LLM instance exists; wait briefly
            // rather than immediately surfacing a misleading chat-busy error.
            val drained = DualStackArbitrator.awaitLlmIdle(timeoutMs = CHAT_DRAIN_TIMEOUT_MS)
            if (!drained) {
                CriticalLog.log("image", "prepareImageEngine aborted: stack transition did not settle within ${CHAT_DRAIN_TIMEOUT_MS} ms")
                lastImagePreparationError = activity.getString(R.string.image_llm_busy_conflict)
                return PreparedExecutionResult.PreparationFailed
            }
        }

        val session = ImageModelSession.forModel(ctx, imageModel)
        if (!isCurrent()) return PreparedExecutionResult.PreparationFailed
        return try {
            val value = DualStackArbitrator.withImageLease(
                evaluateAdmission = {
                    val llama = LlamaEngine.getInstanceOrNull()
                    if (llama != null && llama.isActivelyBusyForImageArbitration()) {
                        DualStackArbitrator.ImageAdmissionAction.REJECT_LLM_BUSY
                    } else {
                        val reusableNow = isImageModelLoaded && engine.canReuse(session)
                        val needsRelease = shouldUnloadChatModelFor(
                            imageModel = imageModel,
                            width = width,
                            height = height,
                            imageAlreadyWarm = reusableNow,
                        )
                        if (needsRelease) {
                            DualStackArbitrator.ImageAdmissionAction.UNLOAD_LLM_FIRST
                        } else {
                            DualStackArbitrator.ImageAdmissionAction.PROCEED
                        }
                    }
                },
                unloadLlm = ::unloadChatModelForImage,
                onLlmUnloaded = { if (isCurrent()) onChatModelUnloadedForImage() },
                onBusy = { reason ->
                    val resId = if (reason == DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE) {
                        R.string.image_api_busy_interactive_conflict
                    } else {
                        R.string.image_llm_busy_conflict
                    }
                    CriticalLog.log("image", "prepareImageEngine rejected ($reason)")
                    throw PreparationAbortedException(activity.getString(resId))
                },
                onUnloadFailed = {
                    throw PreparationAbortedException(activity.getString(R.string.image_chat_release_failed))
                },
            ) {
                if (!isCurrent()) throw CancellationException("Image request detached")
                val prepared = loadImageModelUnderLease(
                    engine, imageModel, session, loadToken, progressListener, isCurrent, onPreparationStatus,
                ) ?: throw PreparationAbortedException(
                    lastImagePreparationError ?: activity.getString(R.string.image_load_failed),
                )
                if (!isCurrent()) throw CancellationException("Image request detached")
                block(prepared)
            }
            PreparedExecutionResult.Executed(value)
        } catch (e: PreparationAbortedException) {
            lastImagePreparationError = e.userMessage
            PreparedExecutionResult.PreparationFailed
        }
    }

    internal fun onServerImageDrawReturned() {
        if (isChatModelReady() && LlamaEngine.getInstanceOrNull()?.isLoadedForImageArbitration() != true) {
            onChatModelUnloadedForImage()
        }
    }

    internal suspend fun prepareImageWeights(
        imageModel: ModelInfo,
        isReseed: Boolean,
        allowDownload: Boolean,
        isCurrent: () -> Boolean,
        onPreparationStatus: (String) -> Unit,
    ): Boolean {
        if (!isCurrent()) return false
        lastImagePreparationError = null
        val ctx = activity.applicationContext
        if (RuntimeCapabilities.awaitImagePolicy(ctx) == null) {
            lastImagePreparationError = activity.getString(R.string.imagegen_backend_unavailable)
            return false
        }
        if (!isCurrent()) return false

        val modelsExist = withContext(Dispatchers.IO) {
            LlamaEngine.modelsExist(ctx, imageModel) && (!isReseed || hasRedrawWeights(imageModel))
        }
        if (!isCurrent()) return false
        val weights = ensureImageWeights(modelsExist, allowDownload && !isReseed) {
            onPreparationStatus(activity.getString(R.string.tool_download_image_model, imageModel.displayName))
            downloadImageModelInline(imageModel, isCurrent, onPreparationStatus) && isCurrent() &&
                withContext(Dispatchers.IO) { LlamaEngine.modelsExist(ctx, imageModel) }
        }
        if (!isCurrent()) return false
        val weightsError = when (weights) {
            ImageWeightsPreparation.Ready -> null
            ImageWeightsPreparation.Missing -> R.string.tool_image_download_required
            ImageWeightsPreparation.DownloadFailed -> R.string.image_model_download_failed
        }
        if (weightsError != null) {
            lastImagePreparationError = activity.getString(weightsError)
            return false
        }

        return true
    }

    private suspend fun loadImageModelUnderLease(
        engine: ImageEngine,
        imageModel: ModelInfo,
        session: ImageModelSession,
        loadToken: Long,
        progressListener: ImageEngine.ProgressListener,
        isCurrent: () -> Boolean,
        onPreparationStatus: (String) -> Unit,
    ): ImageEngine? {
        val ctx = activity.applicationContext
        val inError = engine.state.value is ImageState.Error
        if (isImageModelLoaded && engine.canReuse(session)) return engine
        if (isImageModelLoaded && engine.isLoaded && loadedImageModelId == imageModel.id && inError) {
            CriticalLog.log("image", "previous draw left the context in an error state: reloading")
            progressListener.onStep(0, ImageEngine.STAGE_RELOADING, 0, 0, 0.0)
        }

        if (engine.isLoaded) {
            CriticalLog.log("image", "freeing the previous image context before a fresh load")
            engine.destroyIfLoaded()
            ImageLocalApiController.syncLoadedModelState()
        }

        CriticalLog.log(
            "image",
            "loading ${imageModel.id}: native heap ${nativeHeapMb()} MB, " +
                "free ${MemoryBudget.availableBytes(ctx) / (1024 * 1024)} MB",
        )
        if (!isCurrent()) return null
        onPreparationStatus(activity.getString(R.string.tool_load_image_model, imageModel.displayName))
        engine.setProgressListener(loadToken, progressListener)

        val loadStart = SystemClock.elapsedRealtime()
        ImageLocalApiController.beginInteractiveEngineSession()
        val ok = try {
            withContext(Dispatchers.IO) {
                engine.loadModel(session)
            }
        } finally {
            ImageLocalApiController.endInteractiveEngineSession()
            engine.setProgressListener(loadToken, null)
        }
        CriticalLog.log(
            "image",
            "load ${if (ok) "OK" else "FAILED"} in ${SystemClock.elapsedRealtime() - loadStart} ms, " +
                "native heap ${nativeHeapMb()} MB" + (engine.lastError?.let { ", error=$it" } ?: ""),
        )
        if (ok) {
            ImageLocalApiController.syncLoadedModelState()
        } else {
            Log.e(TAG, "Image model load failed: ${engine.lastError}")
            val appError = AppErrorFormatter.classifyImageGenError(engine.lastError, isInit = true)
            lastImagePreparationError = AppErrorFormatter.format(activity, appError, includeDetail = true)
        }
        return if (ok) engine else null
    }

    private suspend fun downloadImageModelInline(
        imageModel: ModelInfo,
        isCurrent: () -> Boolean,
        onPreparationStatus: (String) -> Unit,
    ): Boolean {
        fun canStartDownload(): Boolean {
            val blocked = when (ModelDownloadController.statusFor(imageModel.id)) {
                is ModelDownloadController.Status.Paused -> R.string.image_model_paused_hint
                is ModelDownloadController.Status.Running -> R.string.tool_image_download_running
                else -> return true
            }
            onPreparationStatus(activity.getString(blocked))
            return false
        }
        if (!canStartDownload()) return false
        val storageConfirmed = withContext(Dispatchers.Main.immediate) {
            isCurrent() && confirmModelStorage()
        }
        if (!storageConfirmed || !isCurrent()) return false
        val appCtx = activity.applicationContext
        val spaceDecision = withContext(Dispatchers.IO) {
            StoragePreflight.checkModelDownloadSpace(appCtx, imageModel)
        }
        if (!isCurrent()) return false
        if (!spaceDecision.hasEnoughSpace) {
            onPreparationStatus(activity.getString(R.string.storage_preflight_title))
            withContext(Dispatchers.Main) {
                showInsufficientStorageDialog(imageModel.displayName, spaceDecision)
            }
            return false
        }
        val ready = withContext(Dispatchers.Main.immediate) {
            if (!isCurrent() || activity.isFinishing || activity.isDestroyed ||
                !activity.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED) ||
                isDownloadNotificationBusy()
            ) {
                false
            } else {
                val decision = CompletableDeferred<Boolean>(activity.lifecycleScope.coroutineContext[Job])
                withDownloadNotification { decision.complete(it) }
                decision.await() && !activity.isFinishing && !activity.isDestroyed
            }
        }
        val started = withContext(Dispatchers.Main.immediate) {
            if (!ready || !isCurrent() || !canStartDownload()) {
                false
            } else {
                ModelDownloadService.start(appCtx, imageModel.id)
                true
            }
        }
        if (!started) return false
        val outcome = try {
            var terminal = DownloadOutcome.Progress
            ModelDownloadController.statuses
                .mapNotNull { statuses -> statuses[imageModel.id] }
                .distinctUntilChanged()
                .takeWhile { status ->
                    if (isCurrent() && status is ModelDownloadController.Status.Running) {
                        val pct = (status.fraction * 100f).toInt().coerceIn(0, 100)
                        onPreparationStatus(
                            "${activity.getString(R.string.tool_download_image_model_short, imageModel.displayName)} $pct%",
                        )
                    }
                    terminal = classifyDownloadStatus(status)
                    terminal == DownloadOutcome.Progress
                }
                .collect { }
            terminal
        } catch (e: CancellationException) {
            cancelImageModelDownload(imageModel)
            throw e
        }
        return outcome == DownloadOutcome.Done
    }

    private fun cancelImageModelDownload(imageModel: ModelInfo) {
        if (ModelDownloadController.isRunning(imageModel.id)) {
            ModelDownloadService.pause(activity.applicationContext, imageModel.id)
        }
    }

    private fun shouldUnloadChatModelFor(
        imageModel: ModelInfo,
        width: Int,
        height: Int,
        imageAlreadyWarm: Boolean,
    ): Boolean {
        val liveLlama = LlamaEngine.getInstanceOrNull()
        val chatResident = isChatModelReady() || (liveLlama?.isLoadedForImageArbitration() == true)
        if (!chatResident) return false
        val ctx = activity.applicationContext
        val footprint = imageStackBytes(imageModel)
        val freeBytes = MemoryBudget.availableBytes(ctx)
        val isMoe = liveLlama?.isLoadedModelHexagonMoe == true
        val loadedBackend = LlamaEngine.getLoadedBackend()
        val isImported = liveLlama?.isLoadedModelImported == true
        val llmApiExposed = liveLlama?.isLocalApiUserExposed == true
        val requiredBytes = if (imageAlreadyWarm) {
            MemoryBudget.requiredBytesForWarmImageDraw(width, height)
        } else {
            MemoryBudget.requiredBytesForImage(footprint, width, height)
        }
        val fits = MemoryBudget.fitsAlongsideLanguageModel(
            availableBytes = freeBytes,
            imageFootprintBytes = footprint,
            width = width,
            height = height,
            isLoadedLanguageModelMoe = isMoe,
            isLlmExternalApiExposed = llmApiExposed,
            imageAlreadyWarm = imageAlreadyWarm,
            loadedBackend = loadedBackend,
            isLoadedLanguageModelImported = isImported,
        )
        Log.i(
            TAG,
            "image stack need=${requiredBytes / (1024 * 1024)} MB (weights=${footprint / (1024 * 1024)} MB, " +
                "warm=$imageAlreadyWarm, moe=$isMoe, backend=$loadedBackend, imported=$isImported, llmApi=$llmApiExposed) vs free " +
                "${freeBytes / (1024 * 1024)} MB -> " + if (fits) "fits, keep chat model" else "unload chat model",
        )
        CriticalLog.log(
            "image",
            "stack decision: footprint=$footprint need=$requiredBytes free=$freeBytes " +
                "size=${width}x$height warm=$imageAlreadyWarm moe=$isMoe backend=$loadedBackend imported=$isImported llmApi=$llmApiExposed -> " +
                if (fits) "KEEP" else "UNLOAD",
        )
        return !fits
    }

    private fun imageStackBytes(imageModel: ModelInfo): Long {
        val ctx = activity.applicationContext
        val onDisk = File(LlamaEngine.modelDirFor(ctx, imageModel), imageModel.ggufFileName).length() +
            ModelStorage.sharedExtraBytes(ctx, imageModel)
        return computeImageStackBytes(onDisk, imageModel.installedBytes)
    }

    private suspend fun unloadChatModelForImage(): Boolean {
        val before = nativeHeapMb()
        Log.i(TAG, "Unloading the chat model for the image stack (native heap $before MB)")
        CriticalLog.log("image", "unload chat model: native heap before = $before MB")
        if (!ChatModelRelease.forImage(llamaEngineProvider(), cancelGenerationFirst = true)) {
            CriticalLog.log("image", "Chat model release not confirmed; skipping image load")
            return false
        }
        try {
            System.gc()
            Runtime.getRuntime().gc()
        } catch (_: Exception) {
        }
        val after = nativeHeapMb()
        Log.i(TAG, "Chat model unloaded: native heap $before -> $after MB")
        CriticalLog.log("image", "unload chat model: native heap after = $after MB")
        return true
    }

    fun pruneUnusedImages() {
        if (isImageJobActive()) return
        if (imageEngine?.isGenerating == true) return
        if (SystemClock.elapsedRealtime() - lastImageStartAt < PRUNE_GRACE_MS) return
        val appCtx = activity.applicationContext
        activity.lifecycleScope.launch(ConversationStore.ioDispatcher) {
            val referenced = ConversationStore.allImagePaths(appCtx)
            ImageOutput.pruneOrphans(appCtx, referenced, PRUNE_GRACE_MS)
        }
    }

    enum class DownloadOutcome { Progress, Done, Paused, Aborted }

    companion object {
        private const val TAG = "ImageStackLifecycle"
        internal const val PRUNE_GRACE_MS = 5 * 60_000L
        private const val CHAT_DRAIN_TIMEOUT_MS = 5_000L

        /** The installed models are supplied in catalog order. */
        internal fun resolveImageModelForTool(
            selected: ModelInfo?,
            installed: () -> List<ModelInfo>,
            isCompatible: (ModelInfo) -> Boolean,
        ): ModelInfo {
            if (selected != null && selected.isImage && !selected.isH3Video) return selected

            val stillImages = installed().filter { it.isImage && !it.isH3Video }
            return stillImages.firstOrNull { it.id == ModelInfo.DEFAULT_IMAGE_MODEL_ID }
                ?: stillImages.firstOrNull(isCompatible)
                ?: stillImages.firstOrNull()
                ?: ModelInfo.AVAILABLE_MODELS.first { it.id == ModelInfo.DEFAULT_IMAGE_MODEL_ID }
        }

        internal fun nativeHeapMb(): Long = Debug.getNativeHeapAllocatedSize() / (1024 * 1024)

        internal fun computeImageStackBytes(onDiskBytes: Long, fallbackInstalledBytes: Long): Long {
            val total = if (onDiskBytes > 0L) onDiskBytes else fallbackInstalledBytes
            return total.coerceAtLeast(1L)
        }

        internal fun classifyDownloadStatus(status: ModelDownloadController.Status): DownloadOutcome = when (status) {
            is ModelDownloadController.Status.Completed -> DownloadOutcome.Done
            is ModelDownloadController.Status.Failed,
            is ModelDownloadController.Status.Cancelled -> DownloadOutcome.Aborted
            is ModelDownloadController.Status.Paused -> DownloadOutcome.Paused
            else -> DownloadOutcome.Progress
        }



        internal fun newSeedDistinctFrom(used: Long?): Long =
            selectDistinctSeed(used) { System.nanoTime() and 0x7fffffffL }

        internal fun selectDistinctSeed(used: Long?, nextCandidate: () -> Long): Long {
            var seed = nextCandidate()
            var guard = 0
            while (seed == used && guard++ < 8) {
                seed = nextCandidate()
            }
            // The clock can return the same value throughout the retry loop.
            return if (seed == used) (seed + 1L) and 0x7fffffffL else seed
        }
    }
}
