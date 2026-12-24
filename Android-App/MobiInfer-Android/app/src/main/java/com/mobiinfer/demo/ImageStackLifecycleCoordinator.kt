package com.mobiinfer.demo

import android.os.Debug
import android.os.SystemClock
import android.util.Log
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.mobiinfer.demo.imagegen.MemoryBudget
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.filter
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
    private val currentGenerationToken: () -> Long,
    private val createLoadProgressUi: (statusMessageId: Long) -> ImageProgressUi,
    private val updateAiStatus: (messageId: Long, status: String?) -> Unit,
    private val showInsufficientStorageDialog: (modelName: String, decision: StoragePreflight.SpaceDecision) -> Unit,
    private val isDownloadNotificationBusy: () -> Boolean,
    private val withDownloadNotification: ((Boolean) -> Unit) -> Unit,
    private val isChatModelReady: () -> Boolean,
    private val onChatModelUnloadedForImage: () -> Unit,
    private val llamaEngineProvider: () -> LlamaEngine,
) {
    var imageEngine: ImageEngine? = null
        private set
    var isImageModelLoaded: Boolean = false
        private set
    var loadedImageModelId: String? = null
        private set
    var loadedImageSessionKey: String? = null
        private set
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
            steps = LlamaEngine.getImageGenSteps(ctx),
            cfg = LlamaEngine.getImageGenCfg(ctx),
            negativePrompt = LlamaEngine.getImageNegativePrompt(ctx),
            seed = LlamaEngine.getImageGenSeed(ctx),
        )
    }

    /** Image checkpoint the tool uses: the selected one if image, else the default Q4 model. */
    fun imageModelForTool(): ModelInfo {
        val selected = LlamaEngine.getSelectedModel(activity.applicationContext)
        if (selected.isImage) return selected
        return ModelInfo.AVAILABLE_MODELS.firstOrNull { it.id == ModelInfo.DEFAULT_IMAGE_MODEL_ID }
            ?: ModelInfo.AVAILABLE_MODELS.first { it.isImage }
    }

    /**
     * Drops the image stack. Deferred while a draw is running to avoid UAF
     * on the active native generation thread.
     */
    fun releaseImageEngine() {
        if (isImageJobActive() || imageEngine?.isGenerating == true || ImageLocalApiController.isRunning) {
            CriticalLog.log("image", "release deferred: a draw or Image API server is still running")
            pendingImageRelease = true
            return
        }
        pendingImageRelease = false
        val destroyed = imageEngine
        imageEngine = null
        isImageModelLoaded = false
        loadedImageModelId = null
        destroyed?.destroy()
    }

    /** Runs a release that was deferred while a draw was in flight. */
    fun releaseImageEngineIfPending() {
        if (!pendingImageRelease) return
        if (isImageJobActive() || imageEngine?.isGenerating == true) return
        CriticalLog.log("image", "running the deferred engine release")
        releaseImageEngine()
    }

    /** Releases the native image context after a tool-triggered draw before chat reload. */
    suspend fun releaseLoadedContextForToolReload(engine: ImageEngine?) {
        try {
            withContext(NonCancellable) { engine?.destroyIfLoaded() }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "Failed to release image context before chat reload", e)
        }
        isImageModelLoaded = false
        loadedImageModelId = null
    }

    /**
     * Ensures `libimagegen` has [imageModel] loaded (downloading it first if
     * missing, and unloading the chat model if RAM headroom requires it).
     */
    suspend fun prepareImageEngine(
        imageModel: ModelInfo,
        statusMessageId: Long,
    ): ImageEngine? {
        lastImagePreparationError = null
        val ctx = activity.applicationContext

        if (!LlamaEngine.modelsExist(ctx, imageModel)) {
            updateAiStatus(
                statusMessageId,
                activity.getString(R.string.tool_download_image_model, imageModel.displayName),
            )
            if (!downloadImageModelInline(imageModel, statusMessageId)) {
                lastImagePreparationError = activity.getString(R.string.image_model_download_failed)
                return null
            }
            if (!LlamaEngine.modelsExist(ctx, imageModel)) {
                lastImagePreparationError = activity.getString(R.string.image_model_download_failed)
                return null
            }
        }

        val engine = (imageEngine ?: ImageEngine.getInstance(ctx)).let {
            if (it.isDestroyed) ImageEngine.getInstance(ctx).also { fresh -> imageEngine = fresh } else it
        }
        imageEngine = engine
        // A missing optional native bundle cannot be fixed by unloading chat.
        if (!engine.awaitInitialized()) {
            lastImagePreparationError = engine.lastError ?: activity.getString(R.string.image_load_failed)
            return null
        }
        if (ImageLocalApiController.isBusy || engine.isGenerating || engine.state.value is ImageState.LoadingModel) {
            CriticalLog.log("image", "prepareImageEngine aborted: Image Local API is actively using ImageEngine")
            lastImagePreparationError = activity.getString(R.string.image_api_busy_interactive_conflict)
            return null
        }
        val inError = engine.state.value is ImageState.Error
        val connectorsPath = ModelStorage.imageConnectorsPath(ctx, imageModel)
        val moeManifestPath = ModelStorage.imageMoeManifestPath(ctx, imageModel)
        val moeMode = 0 // remains off by default until a validated LLaDA-Image pack is selected
        val moeBackend = "cpu"
        val backend = "diffusion=HTP0,te=HTP0,vae=HTP0"
        val requestedSessionKey = "${imageModel.id}|mode=$moeMode|backend=$backend|moe=$moeBackend|manifest=${moeManifestPath.orEmpty()}"
        val reusable = isEngineContextReusable(
            isLoadedFlag = isImageModelLoaded,
            loadedModelId = loadedImageSessionKey ?: loadedImageModelId,
            requestedModelId = requestedSessionKey,
            engineIsLoaded = engine.isLoaded,
            isInErrorState = inError,
        )
        if (reusable) return engine
        if (isImageModelLoaded && engine.isLoaded && loadedImageModelId == imageModel.id && inError) {
            CriticalLog.log("image", "previous draw left the context in an error state: reloading")
        }

        if (engine.isLoaded) {
            CriticalLog.log("image", "freeing the previous image context before a fresh load")
            engine.destroyIfLoaded()
        }
        isImageModelLoaded = false
        loadedImageModelId = null
        loadedImageSessionKey = null

        val canLoad = prepareChatForImage(
            needsRelease = shouldUnloadChatModelFor(imageModel),
            release = ::unloadChatModelForImage,
            onReleased = onChatModelUnloadedForImage,
        )
        if (!canLoad) {
            lastImagePreparationError = activity.getString(R.string.image_chat_release_failed)
            return null
        }

        CriticalLog.log(
            "image",
            "loading ${imageModel.id}: native heap ${nativeHeapMb()} MB, " +
                "free ${MemoryBudget.availableBytes(ctx) / (1024 * 1024)} MB",
        )
        val loadToken = currentGenerationToken()
        val loadUi = createLoadProgressUi(statusMessageId).also { it.onStart() }
        engine.setProgressListener(loadToken, loadUi)

        val loadStart = SystemClock.elapsedRealtime()
        ImageLocalApiController.beginInteractiveEngineSession()
        val ok = try {
            withContext(Dispatchers.IO) {
                engine.loadModel(
                    diffusionModelPath = LlamaEngine.modelPath(ctx, imageModel),
                    llmPath = LlamaEngine.imageTextEncoderPath(ctx, imageModel),
                    vaePath = LlamaEngine.imageVaePath(ctx, imageModel),
                    tokenizerPath = LlamaEngine.imageTokenizerPath(ctx, imageModel),
                    nThreads = 0,
                    backend = backend,
                    connectorsPath = connectorsPath,
                    moeManifestPath = moeManifestPath,
                    moeMode = moeMode,
                    moeBackend = moeBackend,
                )
            }
        } finally {
            ImageLocalApiController.endInteractiveEngineSession()
            engine.setProgressListener(loadToken, null)
            loadUi.stop()
        }
        CriticalLog.log(
            "image",
            "load ${if (ok) "OK" else "FAILED"} in ${SystemClock.elapsedRealtime() - loadStart} ms, " +
                "native heap ${nativeHeapMb()} MB" + (engine.lastError?.let { ", error=$it" } ?: ""),
        )
        if (ok) {
            isImageModelLoaded = true
            loadedImageModelId = imageModel.id
            loadedImageSessionKey = requestedSessionKey
        } else {
            Log.e(TAG, "Image model load failed: ${engine.lastError}")
            val appError = AppErrorFormatter.classifyImageGenError(engine.lastError, isInit = true)
            lastImagePreparationError = AppErrorFormatter.format(activity, appError, includeDetail = true)
        }
        return if (ok) engine else null
    }

    private suspend fun downloadImageModelInline(imageModel: ModelInfo, statusMessageId: Long): Boolean {
        if (ModelDownloadController.isRunning) {
            updateAiStatus(statusMessageId, activity.getString(R.string.toast_downloading))
            return false
        }
        val paused = ModelDownloadController.status.value as? ModelDownloadController.Status.Paused
        if (paused?.modelId == imageModel.id) {
            updateAiStatus(statusMessageId, activity.getString(R.string.image_model_paused_hint))
            return false
        }
        val appCtx = activity.applicationContext
        val spaceDecision = withContext(Dispatchers.IO) {
            StoragePreflight.checkModelDownloadSpace(appCtx, imageModel)
        }
        if (!spaceDecision.hasEnoughSpace) {
            updateAiStatus(statusMessageId, activity.getString(R.string.storage_preflight_title))
            withContext(Dispatchers.Main) {
                showInsufficientStorageDialog(imageModel.displayName, spaceDecision)
            }
            return false
        }
        val ready = withContext(Dispatchers.Main.immediate) {
            if (activity.isFinishing || activity.isDestroyed || isDownloadNotificationBusy()) {
                false
            } else {
                val decision = CompletableDeferred<Boolean>(activity.lifecycleScope.coroutineContext[Job])
                withDownloadNotification { decision.complete(it) }
                decision.await() && !activity.isFinishing && !activity.isDestroyed
            }
        }
        if (!ready) return false
        ModelDownloadService.start(appCtx, imageModel.id)
        val outcome = try {
            var terminal = DownloadOutcome.Progress
            ModelDownloadController.status
                .filter { status -> statusModelId(status) == imageModel.id }
                .takeWhile { status ->
                    if (status is ModelDownloadController.Status.Running) {
                        val pct = (status.fraction * 100f).toInt().coerceIn(0, 100)
                        updateAiStatus(
                            statusMessageId,
                            "${activity.getString(R.string.tool_download_image_model_short, imageModel.displayName)} $pct%",
                        )
                    }
                    terminal = classifyAndAcknowledgeDownloadStatus(status)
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
        if (ModelDownloadController.runningModelId() == imageModel.id) {
            ModelDownloadService.pause(activity.applicationContext)
        }
    }

    private fun shouldUnloadChatModelFor(imageModel: ModelInfo): Boolean {
        if (!isChatModelReady()) return false
        val ctx = activity.applicationContext
        val footprint = imageStackBytes(imageModel)
        val fits = MemoryBudget.fitsAlongsideLanguageModel(ctx, footprint)
        Log.i(
            TAG,
            "image stack ${footprint / (1024 * 1024)} MB vs free " +
                "${MemoryBudget.availableBytes(ctx) / (1024 * 1024)} MB " +
                "-> " + if (fits) "fits, keep chat model" else "unload chat model",
        )
        CriticalLog.log(
            "image",
            "stack decision: footprint=$footprint free=${MemoryBudget.availableBytes(ctx)} " +
                "size=${LlamaEngine.getImageGenWidth(ctx)}x" +
                "${LlamaEngine.getImageGenHeight(ctx)} -> ${if (fits) "KEEP" else "UNLOAD"}",
        )
        return !fits
    }

    private fun imageStackBytes(imageModel: ModelInfo): Long {
        val ctx = activity.applicationContext
        val onDisk = File(LlamaEngine.modelDirFor(ctx, imageModel), imageModel.ggufFileName).length() +
            imageModel.extraFiles.sumOf { LlamaEngine.extraFilePath(ctx, it).length() }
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
        internal suspend fun prepareChatForImage(
            needsRelease: Boolean,
            release: suspend () -> Boolean,
            onReleased: () -> Unit,
        ): Boolean {
            if (!needsRelease) return true
            if (!release()) return false
            onReleased()
            return true
        }

        private const val TAG = "ImageStackLifecycle"
        internal const val PRUNE_GRACE_MS = 5 * 60_000L

        internal fun nativeHeapMb(): Long = Debug.getNativeHeapAllocatedSize() / (1024 * 1024)

        internal fun isEngineContextReusable(
            isLoadedFlag: Boolean,
            loadedModelId: String?,
            requestedModelId: String,
            engineIsLoaded: Boolean,
            isInErrorState: Boolean,
        ): Boolean = isLoadedFlag &&
            loadedModelId == requestedModelId &&
            engineIsLoaded &&
            !isInErrorState

        internal fun computeImageStackBytes(onDiskBytes: Long, fallbackInstalledBytes: Long): Long {
            val total = if (onDiskBytes > 0L) onDiskBytes else fallbackInstalledBytes
            return total.coerceAtLeast(1L)
        }

        internal fun statusModelId(status: ModelDownloadController.Status): String? = when (status) {
            is ModelDownloadController.Status.Idle -> null
            is ModelDownloadController.Status.Running -> status.modelId
            is ModelDownloadController.Status.Paused -> status.modelId
            is ModelDownloadController.Status.Completed -> status.modelId
            is ModelDownloadController.Status.Cancelled -> status.modelId
            is ModelDownloadController.Status.Failed -> status.modelId
            is ModelDownloadController.Status.Busy -> status.modelId
        }

        internal fun classifyDownloadStatus(status: ModelDownloadController.Status): DownloadOutcome = when (status) {
            is ModelDownloadController.Status.Completed -> DownloadOutcome.Done
            is ModelDownloadController.Status.Failed,
            is ModelDownloadController.Status.Cancelled -> DownloadOutcome.Aborted
            is ModelDownloadController.Status.Paused -> DownloadOutcome.Paused
            else -> DownloadOutcome.Progress
        }

        private fun classifyAndAcknowledgeDownloadStatus(status: ModelDownloadController.Status): DownloadOutcome {
            val outcome = classifyDownloadStatus(status)
            if (outcome == DownloadOutcome.Done || outcome == DownloadOutcome.Aborted) {
                ModelDownloadController.acknowledge()
            }
            return outcome
        }

        internal fun newSeedDistinctFrom(used: Long?): Long =
            selectDistinctSeed(used) { System.nanoTime() and 0x7fffffffL }

        internal fun selectDistinctSeed(used: Long?, nextCandidate: () -> Long): Long {
            var seed = nextCandidate()
            var guard = 0
            while (seed == used && guard++ < 8) {
                seed = nextCandidate()
            }
            return seed
        }
    }
}
