package com.mobiinfer.demo

import com.mobiinfer.demo.ui.home.ChatListUiPort

import android.os.SystemClock
import android.util.Log
import android.view.WindowManager
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.lifecycleScope
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.mobiinfer.demo.imagegen.ImageTool
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.job
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.atomic.AtomicLong
import kotlin.coroutines.resume

internal enum class ImageToolDownloadDecision(val allowDownload: Boolean = false) {
    UseInstalled,
    DownloadConfirmed(allowDownload = true),
    DownloadRequired,
    DownloadPaused,
    DownloadRunning,
    Cancelled,
}

internal suspend fun resolveImageToolDownload(
    modelsExist: Boolean,
    isInteractive: () -> Boolean,
    downloadStatus: () -> ModelDownloadController.Status,
    confirmDownload: suspend () -> Boolean,
): ImageToolDownloadDecision {
    if (modelsExist) return ImageToolDownloadDecision.UseInstalled
    if (!isInteractive()) return ImageToolDownloadDecision.DownloadRequired
    return when (downloadStatus()) {
        is ModelDownloadController.Status.Paused -> ImageToolDownloadDecision.DownloadPaused
        is ModelDownloadController.Status.Running -> ImageToolDownloadDecision.DownloadRunning
        else -> if (confirmDownload() && isInteractive()) {
            ImageToolDownloadDecision.DownloadConfirmed
        } else {
            ImageToolDownloadDecision.Cancelled
        }
    }
}

// sendUserPrompt returns a cold flow. Only intercept upstream failures, so
// cancellation and errors from the UI collector still propagate.
internal suspend fun Flow<String>.collectImageContinuation(onToken: suspend (String) -> Unit): Exception? {
    var failure: Exception? = null
    catch { error ->
        if (error !is Exception || error is CancellationException) throw error
        failure = error
    }.collect { onToken(it) }
    return failure
}

/** The immutable request owns the actual drawing model, even after host recreation. */
internal fun ImageRequest.imageResult(id: Long, requestedByModel: Boolean) = ChatMessage.ImageResult(
    id = id,
    prompt = prompt,
    pngPath = null,
    paramsText = null,
    imageModelId = model.id,
    imageModelName = model.displayName,
    requestedByModel = requestedByModel,
)

/** A late cancellation must not replace the original picture or a completed redraw. */
internal fun failPendingImage(messages: MutableList<ChatMessage>, id: Long, reason: String): Boolean {
    val index = messages.indexOfFirst { it.id == id }
    val pending = messages.getOrNull(index) as? ChatMessage.ImageResult ?: return false
    if (!pending.isGenerating) return false
    messages[index] = pending.copy(isGenerating = false, error = reason, previewBitmap = null)
    return true
}

/** Row IDs can be reused after loading a different conversation or recreating a host. */
internal class ImageReseedTarget(
    val item: ChatMessage.ImageResult,
    private val conversationId: String,
    private val loadToken: Long,
) {
    fun matches(
        currentId: String?,
        currentToken: Long,
        messages: List<ChatMessage>,
        selected: ModelInfo,
        backend: RuntimeBackend,
        activation: ImageActivation,
    ): Boolean =
        activation == ImageActivation.READY && currentId == conversationId && currentToken == loadToken &&
            item.requestedByModel == false && !item.isGenerating && item.error == null &&
            !item.pngPath.isNullOrBlank() && item.prompt.isNotBlank() && (item.seedUsed ?: -1) >= 0 &&
            selected.isImage && selected.isSupportedOn(backend) && selected.id == item.imageModelId &&
            messages.any { it === item }

    /** File and local API checks can suspend. Never reuse the pre-check selection. */
    suspend fun prepare(
        activeModel: () -> ModelInfo?,
        resourcesReady: suspend (String, ModelInfo) -> Boolean,
        currentSettings: (String, ModelInfo) -> ImageRequest,
    ): ImageRequest? {
        val model = activeModel() ?: return null
        if (!resourcesReady(item.pngPath ?: return null, model)) return null
        val current = activeModel()?.takeIf { it.id == model.id } ?: return null
        return currentSettings(item.prompt, current).copy(
            seed = ImageStackLifecycleCoordinator.newSeedDistinctFrom(item.seedUsed),
        )
    }
}

/**
 * Coordinates interactive text-to-image draws, reseed redraws, the language
 * model's `generate_image` tool flow, and the post-draw chat-model reload and
 * continuation stream.
 *
 * Extracted from [MainActivity] while preserving exact lifecycle, cancellation,
 * detached persistence, and UI progress semantics.
 */
internal class ImageToolCoordinator(
    private val activity: AppCompatActivity,
    private val imageStackCoordinator: ImageStackLifecycleCoordinator,
    private val messages: MutableList<ChatMessage>,
    private val chatAdapter: ChatListUiPort,
    private val nextMessageId: () -> Long,
    private val currentConversationId: () -> String?,
    private val currentConversationLoadToken: () -> Long,
    private val isEngineInitialized: () -> Boolean,
    private val engineProvider: () -> LlamaEngine,
    private val isModelReady: () -> Boolean,
    private val setModelReady: (Boolean) -> Unit,
    private val onMarkPendingRestore: () -> Unit,
    private val isInlineBusy: () -> Boolean,
    private val isReseedBusy: () -> Boolean,
    private val contextRefreshJobProvider: () -> Job?,
    private val generationJobProvider: () -> Job?,
    private val setGenerationJob: (Job?) -> Unit,
    private val onPrepareComposerForImageDraw: () -> Unit,
    private val onBeginModelFlow: (prompt: String, requestOverride: ImageRequest?) -> Unit,
    private val onCancelActiveGeneration: () -> Unit,
    private val onEnableInput: (Boolean) -> Unit,
    private val onScrollToBottom: () -> Unit,
    private val onSubmitMessages: (scrollToEnd: Boolean) -> Unit,
    private val onSetAiText: (id: Long, text: String, isGenerating: Boolean, replyComplete: Boolean) -> Unit,
    private val onAppendAiText: (id: Long, extra: String, isGenerating: Boolean) -> Unit,
    private val onUpdateAiStatus: (id: Long, status: String?) -> Unit,
    private val onPersistConversation: () -> Unit,
    private val onPersistConversationThen: (() -> Unit) -> Unit,
    private val onRefreshConversationList: () -> Unit,
    private val onApplyChatSystemPrompt: suspend () -> Unit,
    private val onRestoreHistoryForCurrentConversation: suspend () -> Unit,
    private val onFormatStreamError: (Throwable) -> String,
    private val onImageStackIdle: () -> Unit = {},
) {
    private var imageJob: Job? = null

    // Image work must not die with the Activity: leaving the screen (settings,
    // rotation fallback) used to cancel the job and report a failure even
    // though the native draw was still running. See MainActivity.onStop().
    private val imageWorkScope: CoroutineScope =
        CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    internal data class ImageWork(val conversationId: String, val loadToken: Long, val token: Long)

    private var activeWork: ImageWork? = null
    private var pendingToolReply: Pair<ImageWork, Long>? = null
    private var hostDetached = false

    internal fun startImageWork(): ImageWork? {
        val id = currentConversationId() ?: return null
        return ImageWork(id, currentConversationLoadToken(), lastImageGenerationToken.incrementAndGet())
            .also { activeWork = it }
    }

    private fun owns(work: ImageWork): Boolean =
        activeWork === work && currentConversationId() == work.conversationId &&
            currentConversationLoadToken() == work.loadToken

    private fun isHostDetached(): Boolean =
        hostDetached || activity.isFinishing || activity.isDestroyed || activity.isChangingConfigurations

    private fun canUpdateUi(work: ImageWork): Boolean = owns(work) && !isHostDetached()

    fun detachHost() {
        hostDetached = true
        cancelPendingToolReply()
    }

    // Assistant message whose status line describes the reload, if any.
    @Volatile
    private var reloadStatusMessageId: Long? = null

    // True while reloadChatModel() runs: its load must not raise the
    // full-screen overlay.
    @Volatile
    var isQuietReload: Boolean = false
        private set

    val isActive: Boolean
        get() = imageJob?.isCompleted == false

    /**
     * Stops an in-flight draw. Never call this from inside the image job: the
     * generate_image flow used to reach it through prepareImageEngine(), so a
     * tool call cancelled its own coroutine and reported a failure while the
     * untouched surface was still starting up. Clearing the active work
     * invalidates callbacks from the draw.
     */
    fun cancelImageJob() {
        val job = imageJob ?: return
        cancelPendingToolReply()
        activeWork = null
        imageJob = null
        job.cancel()
    }

    fun stopGeneration() {
        imageJob?.cancel()
    }

    fun destroyIfIdle() {
        if (!isActive) {
            imageWorkScope.cancel()
        }
    }

    internal fun launchImageJob(
        isStandaloneDraw: Boolean = false,
        draw: suspend CoroutineScope.() -> Unit,
    ): Job {
        val job = imageWorkScope.launch(start = CoroutineStart.LAZY) {
            try {
                draw()
            } finally {
                if (imageJob === coroutineContext[Job]) imageJob = null
                imageStackCoordinator.releaseImageEngineIfPending()
                ImageIdleReleaseController.onDrawFinished(armIdleTtl = isStandaloneDraw)
                onImageStackIdle()
            }
        }
        imageJob = job
        GenerationForegroundService.track(activity, GenerationForegroundServicePolicy.Task.IMAGE, job)
        job.start()
        return job
    }

    // Capture the bound row and conversation, never just the reusable numeric ID.
    fun imageReseedAction(item: ChatMessage.ImageResult): (() -> Unit)? {
        if (item.requestedByModel != false) return null
        val target = ImageReseedTarget(item, currentConversationId() ?: return null, currentConversationLoadToken())
        val model = currentReseedModel(target) ?: return null
        if (!File(item.pngPath ?: return null).isFile ||
            !File(LlamaEngine.modelPath(activity.applicationContext, model)).isFile
        ) return null
        return { reseedImageGeneration(target) }
    }

    private fun currentReseedModel(target: ImageReseedTarget): ModelInfo? {
        if (isHostDetached()) return null
        val selected = LlamaEngine.getSelectedModel(activity.applicationContext)
        return selected.takeIf {
            it.currentCompatibility().selectedBackend != null && target.matches(
                currentConversationId(), currentConversationLoadToken(), messages, it,
                LlamaEngine.getActiveBackend(), LlamaEngine.imageActivation(),
            )
        }
    }

    /** Append the same prompt with a fresh seed and the current settings of the original checkpoint. */
    private fun reseedImageGeneration(target: ImageReseedTarget) {
        activity.lifecycleScope.launch {
            val request = target.prepare(
                activeModel = {
                    if (isReseedBusy() || !activity.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) null
                    else currentReseedModel(target)
                },
                resourcesReady = { path, model ->
                    // A cached bitmap can outlive its file. No download on redraw.
                    withContext(Dispatchers.IO) {
                        ImageOutput.isReadablePng(path) &&
                            imageStackCoordinator.hasRedrawWeights(model)
                    } && LlamaEngine.getInstanceOrNull()?.isActivelyBusyForImageArbitration() != true
                },
                currentSettings = imageStackCoordinator::currentImageRequest,
            ) ?: return@launch
            beginImageGeneration(request.prompt, request)
        }
    }

    private fun isImageGenerationBusy(): Boolean =
        isActive ||
            imageStackCoordinator.isGenerating ||
            ImageLocalApiController.isBusy ||
            ImageLocalApiController.isInteractiveEngineActive() ||
            DualStackArbitrator.isImageActive

    // Check synchronously at the action boundary. A pending probe should
    // never enqueue a stale draw or clear the composer when it completes.
    fun checkImageActivation(): Boolean {
        val message = when (LlamaEngine.imageActivation()) {
            ImageActivation.READY -> return true
            ImageActivation.CHECKING -> R.string.toast_please_wait_model
            ImageActivation.UNAVAILABLE -> R.string.imagegen_backend_unavailable
        }
        if (!activity.isDestroyed && !activity.isFinishing &&
            activity.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)
        ) {
            Toast.makeText(activity, message, Toast.LENGTH_SHORT).show()
        }
        return false
    }

    fun beginImageGeneration(
        prompt: String,
        requestOverride: ImageRequest? = null,
        model: ModelInfo = requestOverride?.model ?: LlamaEngine.getSelectedModel(activity.applicationContext)
    ) {
        if (!checkImageActivation()) return
        val ctx = activity.applicationContext
        if (!model.isImage || !model.checkActivation(activity)) return
        if (requestOverride != null) {
            if (requestOverride.model.id != model.id || model.id != LlamaEngine.getSelectedModel(ctx).id) return
            if (isReseedBusy()) return
        }
        if (!LlamaEngine.modelsExist(ctx, model)) {
            // A redraw never starts a download if its checkpoint disappeared.
            if (requestOverride == null) onBeginModelFlow(prompt, null)
            return
        }
        if (isInlineBusy()) {
            Toast.makeText(activity, R.string.toast_please_wait_model, Toast.LENGTH_SHORT).show()
            return
        }
        if (isImageGenerationBusy()) {
            Toast.makeText(
                activity,
                if (ImageLocalApiController.isBusy) R.string.image_api_busy_interactive_conflict else R.string.image_generating,
                Toast.LENGTH_SHORT,
            ).show()
            return
        }

        val work = startImageWork() ?: return
        // A redraw keeps the existing prompt and any draft. Only a fresh send
        // consumes the composer and can stop a previous chat stream. Cancel on
        // the main thread before launching the draw, never inside the image job.
        if (requestOverride == null) {
            onPrepareComposerForImageDraw()
            onCancelActiveGeneration()
            val userMsgId = nextMessageId()
            messages.add(
                ChatMessage.UserMessage(
                    id = userMsgId,
                    text = prompt,
                    isImagePrompt = true
                )
            )
        }
        val request = requestOverride ?: imageStackCoordinator.currentImageRequest(prompt, model)
        val resultId = addImageResultPlaceholder(request, requestedByModel = false)
        chatAdapter.submitList(messages.toList()) { onScrollToBottom() }
        onPersistConversation()
        onEnableInput(false)

        imageStackCoordinator.markDrawStarted()
        ImageIdleReleaseController.onDrawStarted()
        val outFile = ImageOutput.newOutputFile(ctx)
        launchImageJob(isStandaloneDraw = true) draw@{
            val startNs = SystemClock.elapsedRealtime()
            val drawUi = createImageProgressUi(resultId, request) { canUpdateUi(work) }.also { it.onStart() }
            try {
                val isCurrent = {
                    canUpdateUi(work) && (requestOverride == null ||
                        (model.id == LlamaEngine.getSelectedModel(ctx).id &&
                            model.isSupportedOn(LlamaEngine.getActiveBackend())))
                }
                val serverResult = tryServerImageDraw(
                    request, outFile, requestOverride != null, allowDownload = false,
                    isCurrent = isCurrent,
                    progressUi = { drawUi },
                )
                val outcome = serverResult ?: withInteractiveImageSession {
                    imageStackCoordinator.withPreparedImageEngine(
                        imageModel = model,
                        width = request.width,
                        height = request.height,
                        statusMessageId = resultId,
                        loadToken = work.token,
                        progressListener = drawUi,
                        isReseed = requestOverride != null,
                        allowDownload = false, // Missing models go through the inline download prompt.
                        isCurrent = isCurrent,
                    ) { imageEngine ->
                        if (!canUpdateUi(work)) return@withPreparedImageEngine null

                        imageEngine.setProgressListener(work.token, drawUi)
                        CriticalLog.log("image", "generate start: native heap ${ImageStackLifecycleCoordinator.nativeHeapMb()} MB")
                        val usedSeed = withContext(NonCancellable) {
                            imageEngine.generate(
                                prompt = request.prompt,
                                negativePrompt = request.negativePrompt,
                                width = request.width,
                                height = request.height,
                                steps = request.steps,
                                cfg = request.cfg,
                                seed = request.seed,
                                outputPath = outFile.absolutePath
                            )
                        }
                        CriticalLog.log("image", "generate end: seed=$usedSeed, native heap ${ImageStackLifecycleCoordinator.nativeHeapMb()} MB")
                        if (usedSeed != null) drawUi.saveTiming(imageEngine)
                        imageEngine to usedSeed
                    }
                }
                val (imageEngine, usedSeed) = when (outcome) {
                    is ImageStackLifecycleCoordinator.PreparedExecutionResult.PreparationFailed -> {
                        failImageResult(
                            work,
                            resultId,
                            imageStackCoordinator.lastImagePreparationError ?: activity.getString(R.string.image_generate_failed),
                        )
                        return@draw
                    }
                    is ImageStackLifecycleCoordinator.PreparedExecutionResult.Executed -> {
                        outcome.value ?: return@draw
                    }
                }
                coroutineContext.ensureActive()
                if (!owns(work)) return@draw
                if (usedSeed == null) {
                    val appError = AppErrorFormatter.classifyImageGenError(imageEngine?.lastError, isInit = false)
                    failImageResult(work, resultId, AppErrorFormatter.format(activity, appError, includeDetail = true))
                    return@draw
                }

                val drawMs = SystemClock.elapsedRealtime() - startNs
                finishImageResult(
                    work, resultId, outFile.absolutePath, request, usedSeed, drawMs,
                    requestedByModel = false, isReseed = requestOverride != null,
                )
            } catch (e: CancellationException) {
                failImageResult(work, resultId, activity.getString(R.string.error_image_generation_cancelled))
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Image generation failed", e)
                if (canUpdateUi(work)) {
                    failImageResult(
                        work,
                        resultId,
                        (e as? LocalImageVideoServerClient.MediaException)?.let(::mediaErrorMessage)
                            ?: AppErrorFormatter.formatThrowable(
                                context = activity,
                                throwable = e,
                                fallbackRes = R.string.image_generate_failed,
                                includeDetail = true,
                            ),
                    )
                }
            } finally {
                drawUi.stop()
                imageStackCoordinator.imageEngine?.setProgressListener(work.token, null)
            }
        }
    }

    private suspend fun <T> withInteractiveImageSession(block: suspend () -> T): T {
        ImageLocalApiController.beginInteractiveEngineSession()
        return try {
            block()
        } finally {
            ImageLocalApiController.endInteractiveEngineSession()
        }
    }

    private suspend fun tryServerImageDraw(
        request: ImageRequest,
        outFile: File,
        isReseed: Boolean,
        allowDownload: Boolean,
        isCurrent: () -> Boolean,
        progressUi: () -> ImageProgressUi,
        onPreparationStatus: (String) -> Unit = {},
    ): ImageStackLifecycleCoordinator.PreparedExecutionResult<Pair<ImageEngine?, Long?>>? {
        val ctx = activity.applicationContext
        val enabled = ImageEngine.serverFirstImageEnabled
        val endpoint = if (enabled) ImageLocalApiController.ensureSilentLoopbackListener(ctx) else null
        if (!ServerFirstMediaBridge.shouldUseServerFirst(enabled, endpoint)) return null
        if (!imageStackCoordinator.prepareImageWeights(
                request.model, isReseed, allowDownload, isCurrent, onPreparationStatus,
            )
        ) return ImageStackLifecycleCoordinator.PreparedExecutionResult.PreparationFailed
        if (!isCurrent()) return ImageStackLifecycleCoordinator.PreparedExecutionResult.PreparationFailed

        val ui = progressUi()
        val completed = try {
            LocalImageVideoServerClient.streamImageGeneration(
                requireNotNull(endpoint),
                ImageLocalApiServer.GenerationRequest(
                    request.prompt, request.negativePrompt, request.model.id,
                    request.width, request.height, request.steps, request.cfg, request.seed,
                ),
                outFile.absolutePath,
            ) { event ->
                when (event) {
                    is LocalImageVideoServerClient.Event.Progress -> {
                        if (event.stage == ImageEngine.STAGE_ENCODING) ui.setPreparationLabel(null)
                        ui.onStep(event.samplePass, event.stage, event.step, event.steps, event.elapsedMs)
                    }
                    is LocalImageVideoServerClient.Event.Preview ->
                        ui.onPreview(event.samplePass, event.step, event.width, event.height, event.rgb)
                    else -> Unit
                }
            }
        } catch (_: LocalImageVideoServerClient.ListenerUnavailable) {
            return null
        } finally {
            imageStackCoordinator.onServerImageDrawReturned()
        }
        ui.saveTiming(completed.timings)
        return ImageStackLifecycleCoordinator.PreparedExecutionResult.Executed(
            ImageEngine.getInstanceOrNull() to completed.seed,
        )
    }

    private fun mediaErrorMessage(e: LocalImageVideoServerClient.MediaException): String =
        activity.getString(
            when (e.error.code) {
                "engine_busy" -> R.string.image_api_busy_interactive_conflict
                "llm_busy" -> R.string.image_llm_busy_conflict
                "tts_busy" -> R.string.tts_generating
                "model_load_failed" -> R.string.image_load_failed
                else -> R.string.image_generate_failed
            },
        )

    /**
     * Drives the image bubble's progress bar and replaces its picture with the
     * per-step latent preview.
     *
     * The callbacks arrive on the native generation thread. Everything UI
     * related is marshalled to the main thread; preview frames are throttled
     * and replaced in place through the adapter, because re-submitting the
     * whole list would restart the RecyclerView's animations every step.
     */
    private fun createImageProgressUi(
        resultId: Long,
        request: ImageRequest,
        isCurrent: () -> Boolean,
    ): ImageProgressUi = ImageProgressUi(
        resultId = resultId,
        spec = ImageDrawSpec(
            modelId = request.model.id,
            width = request.width,
            height = request.height,
            steps = request.steps,
            cfg = request.cfg,
            promptChars = request.prompt.length,
        ),
        context = activity.applicationContext,
        scope = activity.lifecycleScope,
        isHostActive = { isCurrent() && !activity.isChangingConfigurations },
        runOnUi = { block -> activity.runOnUiThread(block) },
        isMessageGenerating = { id ->
            (messages.firstOrNull { it.id == id } as? ChatMessage.ImageResult)?.isGenerating == true
        },
        onPreviewBitmap = { id, bitmap ->
            val index = messages.indexOfFirst { it.id == id }
            val current = messages.getOrNull(index) as? ChatMessage.ImageResult
            if (current == null || !current.isGenerating) {
                false
            } else {
                val updated = current.copy(previewBitmap = bitmap)
                messages[index] = updated
                chatAdapter.updateImageItem(updated, messages.toList())
                true
            }
        },
        onProgressLabel = { id, fraction, label ->
            val index = messages.indexOfFirst { it.id == id }
            if (index >= 0) {
                val current = messages[index] as? ChatMessage.ImageResult
                if (current != null && current.isGenerating && (current.stage != label || current.progress != fraction)) {
                    val updated = current.copy(progress = fraction, stage = label)
                    messages[index] = updated
                    chatAdapter.updateImageItem(updated, messages.toList())
                }
            }
        },
        formatLocalizedString = { resId, args ->
            if (args.isEmpty()) activity.getString(resId) else activity.getString(resId, *args)
        },
    )

    /** Switches the assistant bubble between "thinking" and "drawing". */
    fun markAssistantWaitingForImage(id: Long, waiting: Boolean) {
        val index = messages.indexOfFirst { it.id == id }
        if (index < 0) return
        val current = messages[index] as? ChatMessage.AiMessage ?: return
        if (current.waitingForImage == waiting) return
        messages[index] = current.copy(waitingForImage = waiting)
        // Every later state change reads `messages` and copies from it, so the
        // flag survives on its own; the submit only has to make it visible.
        chatAdapter.submitList(messages.toList())
    }

    /**
     * Launches the `generate_image` tool flow on [imageWorkScope] so cancelling
     * the chat stream that triggered the call does not cancel the image draw.
     */
    fun launchToolFlow(aiMsgId: Long, call: ImageTool.Call) {
        val work = startImageWork() ?: return
        if (!checkImageActivation()) {
            finishUnavailableImageReply(work, aiMsgId)
            onImageStackIdle()
            return
        }
        ImageIdleReleaseController.onDrawStarted()
        launchImageJob(isStandaloneDraw = false) {
            val pending = work to aiMsgId
            pendingToolReply = pending
            try {
                val ok = runImageGenerationForTool(work, aiMsgId, call)
                if (!ok && LlamaEngine.imageActivation() != ImageActivation.READY) {
                    finishUnavailableImageReply(work, aiMsgId)
                }
                Log.i(TAG, "Image tool finished: served=$ok")
                CriticalLog.log("image", "tool flow finished: served=$ok")
            } finally {
                if (pendingToolReply === pending) cancelPendingToolReply()
            }
        }.invokeOnCompletion { cause ->
            if (cause != null && cause !is CancellationException) {
                CriticalLog.log("image", "tool flow failed: ${cause.javaClass.simpleName}: ${cause.message}")
            }
        }
    }

    // The chat stream already handed off its reply. A rejected tool must
    // finish a still-owned row even when no image placeholder was created.
    private fun finishUnavailableImageReply(
        work: ImageWork,
        id: Long,
        message: String = activity.getString(R.string.imagegen_backend_unavailable),
    ) {
        if (!owns(work)) return
        val reply = closePendingImageReply(messages, id, message) ?: return
        if (canUpdateUi(work)) onSetAiText(id, reply.text, false, false)
        onPersistConversation()
        if (canUpdateUi(work)) onRefreshConversationList()
    }

    private fun cancelPendingToolReply() {
        val (work, id) = pendingToolReply ?: return
        pendingToolReply = null
        finishUnavailableImageReply(work, id, activity.getString(R.string.error_image_generation_cancelled))
    }

    private fun canConfirmImageDownload(work: ImageWork): Boolean =
        canUpdateUi(work) && activity.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)

    private suspend fun confirmImageDownload(work: ImageWork, model: ModelInfo): Boolean {
        val bytes = withContext(Dispatchers.IO) {
            StoragePreflight.checkModelDownloadSpace(activity.applicationContext, model).remainingDownloadBytes
        }
        return withContext(Dispatchers.Main) {
            if (!canConfirmImageDownload(work)) return@withContext false

            var dialog: AlertDialog? = null
            val observer = LifecycleEventObserver { _, event ->
                if (event == Lifecycle.Event.ON_PAUSE || event == Lifecycle.Event.ON_DESTROY) dialog?.cancel()
            }
            try {
                suspendCancellableCoroutine<Boolean> { cont ->
                    var decided = false
                    fun finish(confirmed: Boolean) {
                        if (decided) return
                        decided = true
                        if (cont.isActive) cont.resume(confirmed && canConfirmImageDownload(work))
                    }

                    val alert = MaterialAlertDialogBuilder(activity)
                        .setTitle(R.string.tool_image_download_title)
                        .setMessage(
                            activity.getString(
                                R.string.tool_image_download_message,
                                model.displayName,
                                StoragePreflight.formatStorageSize(bytes),
                                bytes,
                            )
                        )
                        .setPositiveButton(R.string.tool_image_download_confirm) { _, _ -> finish(true) }
                        .setNegativeButton(android.R.string.cancel) { _, _ -> finish(false) }
                        .setOnCancelListener { finish(false) }
                        .create()
                    dialog = alert
                    alert.setOnDismissListener { finish(false) }
                    cont.invokeOnCancellation { activity.runOnUiThread { alert.dismiss() } }
                    activity.lifecycle.addObserver(observer)
                    if (cont.isActive) {
                        try {
                            alert.show()
                        } catch (e: WindowManager.BadTokenException) {
                            Log.w(TAG, "Could not show image download confirmation", e)
                            finish(false)
                        }
                    }
                }
            } finally {
                activity.lifecycle.removeObserver(observer)
                dialog?.dismiss()
            }
        }
    }

    /**
     * Inserts the result cell and returns its id. Params stay empty until the
     * engine reports the seed it actually used.
     *
     * [beforeId] inserts the bubble ahead of that message. The tool flow uses
     * it so the picture comes first and the model's sentence lands underneath,
     * which is the order people read a generated picture in.
     */
    internal fun addImageResultPlaceholder(
        request: ImageRequest,
        requestedByModel: Boolean,
        beforeId: Long? = null,
    ): Long {
        val id = nextMessageId()
        val result = request.imageResult(id, requestedByModel).copy(
            isGenerating = true,
            progress = 0f,
            stage = activity.getString(R.string.image_stage_loading),
        )
        val at = beforeId?.let { anchor -> messages.indexOfFirst { it.id == anchor } } ?: -1
        if (at >= 0) messages.add(at, result) else messages.add(result)
        return id
    }

    /**
     * A draw may finish after the screen is gone. The message list only exists
     * in memory, so the finished bubble is appended to the saved conversation
     * directly; otherwise the picture silently disappears from the history.
     */
    private suspend fun persistDetachedImageResult(draw: CompletedDraw) {
        val appCtx = activity.applicationContext
        withContext(NonCancellable + Dispatchers.Main.immediate) {
            // A replacement Activity can already have loaded this chat. Deliver to
            // its in-memory snapshot before queuing the append, so a subsequent
            // onStop/save cannot overwrite the result with a stale snapshot.
            completedDraws.emit(draw)
            ConversationStore.writeScope.launch {
                runCatchingNonCancellation {
                    ConversationStore.appendDetachedImageResult(appCtx, draw.conversationId, draw.result, draw.beforeAiId)
                }.onFailure { Log.w(TAG, "Could not persist a detached image result", it) }
            }
        }
    }

    internal suspend fun finishImageResult(
        work: ImageWork,
        id: Long,
        pngPath: String,
        request: ImageRequest,
        seed: Long,
        elapsedMs: Long,
        requestedByModel: Boolean,
        beforeAiId: Long? = null,
        isReseed: Boolean = false,
    ) {
        if (!owns(work)) return
        val appCtx = activity.applicationContext
        LlamaEngine.setLastImageSeed(appCtx, seed)
        val index = if (isHostDetached()) -1 else messages.indexOfFirst { it.id == id }
        if (index >= 0 && messages[index] !is ChatMessage.ImageResult) return
        // Build both paths from the same request. A detached host no longer
        // has a placeholder, and preview frames must stay off disk.
        // The assistant reply can be absent after recreation. Its optional placement
        // anchor does not determine whether the model requested the picture.
        val result = request.imageResult(id, requestedByModel).copy(
            pngPath = pngPath,
            paramsText = ImageOutput.paramsText(
                appCtx, request.width, request.height, request.steps, request.cfg, seed
            ),
            seedUsed = seed,
            elapsedMs = elapsedMs,
        )
        if (index < 0) {
            persistDetachedImageResult(CompletedDraw(work.conversationId, result, beforeAiId))
            return
        }
        messages[index] = result
        onSubmitMessages(true)
        // Prune only after the save that references this PNG has landed:
        // pruning on a separate IO task could otherwise read the old
        // messages.json, treat the fresh file as unreferenced and delete it -
        // the history then loses the picture even though the bubble was shown.
        onPersistConversationThen {
            activity.runOnUiThread { onRefreshConversationList() }
            imageStackCoordinator.pruneUnusedImages()
        }
        // Tell the native side, so the next prompt sees this turn as a real
        // generate_image call + tool result (see tool_history_append_image_turn).
        // Only while a language model is resident: the history it renders is
        // discarded when that model is unloaded.
        // Redraws add a picture to the UI, not another model turn.
        if (!isReseed && canUpdateUi(work) && isModelReady()) {
            runCatchingNonCancellation {
                engineProvider().recordImageToolTurn(request.prompt, File(pngPath).name)
            }.onFailure { Log.w(TAG, "recordImageToolTurn failed", it) }
        }
    }

    internal fun failImageResult(work: ImageWork, id: Long, reason: String) {
        if (!canUpdateUi(work) || !failPendingImage(messages, id, reason)) return
        onSubmitMessages(true)
        onPersistConversation()
    }

    /**
     * Runs the image engine for a tool call the model made inside [aiMsgId].
     *
     * The turnaround is: confirm any missing checkpoint download ->
     * free the chat model when it does not fit ->
     * draw the picture as a new ImageResult -> reload the chat model and feed
     * the result back so the model can close the answer.
     */
    private suspend fun runImageGenerationForTool(
        work: ImageWork,
        aiMsgId: Long,
        call: ImageTool.Call
    ): Boolean {
        if (!canUpdateUi(work)) return false
        val ctx = activity.applicationContext
        if (!checkImageActivation()) return false
        val imageModel = imageStackCoordinator.imageModelForTool()
        if (!canUpdateUi(work)) return false
        if (!imageModel.checkActivation(activity)) {
            finishUnavailableImageReply(work, aiMsgId)
            return false
        }
        val modelsExist = withContext(Dispatchers.IO) { LlamaEngine.modelsExist(ctx, imageModel) }
        if (!canUpdateUi(work)) return false
        val downloadDecision = resolveImageToolDownload(
            modelsExist = modelsExist,
            isInteractive = { canConfirmImageDownload(work) },
            downloadStatus = { ModelDownloadController.statusFor(imageModel.id) },
            confirmDownload = { confirmImageDownload(work, imageModel) },
        )
        val rejection = when (downloadDecision) {
            ImageToolDownloadDecision.UseInstalled, ImageToolDownloadDecision.DownloadConfirmed -> null
            ImageToolDownloadDecision.DownloadRequired -> R.string.tool_image_download_required
            ImageToolDownloadDecision.DownloadPaused -> R.string.image_model_paused_hint
            ImageToolDownloadDecision.DownloadRunning -> R.string.tool_image_download_running
            ImageToolDownloadDecision.Cancelled -> R.string.error_image_generation_cancelled
        }
        if (rejection != null) {
            finishUnavailableImageReply(work, aiMsgId, activity.getString(rejection))
            return false
        }
        if (!canUpdateUi(work)) return false
        pendingToolReply = null
        val prompt = call.prompt
        markAssistantWaitingForImage(aiMsgId, true)
        // Picture first, the model's sentence under it: the bubble is inserted
        // ahead of the assistant message that asked for it.
        val request = imageStackCoordinator.currentImageRequest(prompt, imageModel)
        val resultId = addImageResultPlaceholder(request, requestedByModel = true, beforeId = aiMsgId)
        onSubmitMessages(true)

        val startNs = SystemClock.elapsedRealtime()
        imageStackCoordinator.markDrawStarted()
        val outFile = ImageOutput.newOutputFile(ctx)
        // Use the same progress state through preparation and generation.
        val drawUi = createImageProgressUi(resultId, request) { canUpdateUi(work) }.also {
            it.setPreparationLabel(activity.getString(R.string.image_stage_loading))
            it.onStart()
        }
        // The stream that produced this call still owns the llama context; it
        // has to stop before the image stack can take the NPU (and before the
        // chat model may be unloaded). Only the chat stream: cancelling the
        // image job here would cancel this very coroutine, since the tool flow
        // runs inside it.
        onCancelActiveGeneration()
        val job = currentCoroutineContext().job
        var serverFailure: String? = null
        val drawResult: Pair<ImageEngine?, Long?>? = try {
            val outcome = try {
                // Preparation and generation run detached under one continuous
                // DualStackArbitrator IMAGE lease so no LLM load/turn can race
                // onto HTP0 between preparation and draw.
                val serverResult = tryServerImageDraw(
                    request, outFile, isReseed = false, allowDownload = downloadDecision.allowDownload,
                    isCurrent = { job.isActive && canUpdateUi(work) },
                    progressUi = { drawUi },
                    onPreparationStatus = { status ->
                        drawUi.setPreparationLabel(status)
                        onUpdateAiStatus(aiMsgId, status)
                    },
                )
                serverResult ?: withInteractiveImageSession {
                    withContext(NonCancellable) {
                        imageStackCoordinator.withPreparedImageEngine(
                            imageModel = imageModel,
                            width = request.width,
                            height = request.height,
                            statusMessageId = aiMsgId,
                            loadToken = work.token,
                            progressListener = drawUi,
                            allowDownload = downloadDecision.allowDownload,
                            isCurrent = { job.isActive && canUpdateUi(work) },
                            onPreparationStatus = { status ->
                                drawUi.setPreparationLabel(status)
                                onUpdateAiStatus(aiMsgId, status)
                            },
                        ) { preparedEngine ->
                            if (!job.isActive || !canUpdateUi(work)) {
                                drawUi.stop()
                                return@withPreparedImageEngine null
                            }
                            CriticalLog.log("image", "prepare returned a loaded engine (isLoaded=${preparedEngine.isLoaded})")

                            drawUi.setPreparationLabel(null)
                            onUpdateAiStatus(aiMsgId, activity.getString(R.string.tool_generating_image, prompt))
                            // Registered inside the same try that detaches it below: if anything
                            // between here and generate() threw, the engine would keep a listener
                            // pointing at a stopped ticker.
                            preparedEngine.setProgressListener(work.token, drawUi)
                            Log.i(TAG, "Image tool: drawing ${request.width}x${request.height} steps=${request.steps} cfg=${request.cfg}")
                            CriticalLog.log("image", "tool generate start: native heap ${ImageStackLifecycleCoordinator.nativeHeapMb()} MB")
                            CriticalLog.log("image", "calling imageEngine.generate(...)")
                            // Detach the listener and stop its tick in a finally: generate() can
                            // throw, and a surviving ticker keeps repainting the bubble forever.
                            val seed = try {
                                preparedEngine.generate(
                                    prompt = request.prompt,
                                    negativePrompt = request.negativePrompt,
                                    width = request.width,
                                    height = request.height,
                                    steps = request.steps,
                                    cfg = request.cfg,
                                    seed = request.seed,
                                    outputPath = outFile.absolutePath
                                )
                            } finally {
                                preparedEngine.setProgressListener(work.token, null)
                                drawUi.stop()
                            }
                            if (seed != null) drawUi.saveTiming(preparedEngine)
                            preparedEngine to seed
                        }
                    }
                }
            } catch (e: CancellationException) {
                // Nothing to do about it here, but it must not be silent: it is
                // the difference between "the user cancelled" and "the draw
                // failed", and only the log can tell them apart.
                CriticalLog.log("image", "tool preparation cancelled: ${e.message}")
                drawUi.stop()
                val cancelled = activity.getString(R.string.error_image_generation_cancelled)
                failImageResult(work, resultId, cancelled)
                finishUnavailableImageReply(work, aiMsgId, cancelled)
                null
            } catch (e: Exception) {
                Log.e(TAG, "Image tool: preparation failed", e)
                serverFailure = (e as? LocalImageVideoServerClient.MediaException)?.let(::mediaErrorMessage)
                CriticalLog.log("image", "tool preparation failed: ${e.javaClass.simpleName}: ${e.message}")
                ImageStackLifecycleCoordinator.PreparedExecutionResult.PreparationFailed
            }
            when (outcome) {
                null -> null
                is ImageStackLifecycleCoordinator.PreparedExecutionResult.PreparationFailed -> {
                    // The ticker is already running (it was started before preparation,
                    // so the wait was visible). Nothing else will stop it on this path.
                    drawUi.stop()
                    if (canUpdateUi(work)) {
                        val reason = resolveToolPreparationFailureReason(
                            jobActive = job.isActive,
                            lastPreparationError = serverFailure ?: imageStackCoordinator.lastImagePreparationError,
                            cancelledMessage = activity.getString(R.string.error_image_generation_cancelled),
                            genericFailureMessage = activity.getString(R.string.image_generate_failed),
                        )
                        failImageResult(work, resultId, reason)
                        finishUnavailableImageReply(work, aiMsgId, reason)
                    }
                    null
                }
                is ImageStackLifecycleCoordinator.PreparedExecutionResult.Executed -> outcome.value
            }
        } finally {
            drawUi.stop()
        }
        if (!job.isActive) {
            val cancelled = activity.getString(R.string.error_image_generation_cancelled)
            failImageResult(work, resultId, cancelled)
            finishUnavailableImageReply(work, aiMsgId, cancelled)
        }
        if (drawResult == null || !job.isActive) {
            withContext(NonCancellable) {
                releaseToolImageContextIfAllowed(
                    drawResult?.first ?: imageStackCoordinator.imageEngine ?: ImageEngine.getInstanceOrNull(),
                    forceEvenIfApiRunning = false,
                )
            }
            return false
        }
        val (imageEngine, usedSeed) = drawResult
        if (!owns(work)) {
            releaseToolImageContextIfAllowed(imageEngine, forceEvenIfApiRunning = false)
            return false
        }
        val drawMs = SystemClock.elapsedRealtime() - startNs
        if (isHostDetached()) {
            if (usedSeed == null) {
                releaseToolImageContextIfAllowed(imageEngine, forceEvenIfApiRunning = false)
                return false
            }
            finishImageResult(
                work, resultId, outFile.absolutePath, request, usedSeed, drawMs,
                requestedByModel = true, beforeAiId = aiMsgId,
            )
            releaseToolImageContextIfAllowed(imageEngine, forceEvenIfApiRunning = false)
            return true
        }
        // The draw is over; from here the model is the one that will be busy.
        markAssistantWaitingForImage(aiMsgId, false)
        // Put the bubble on screen now, before the reload: the chat model may
        // have been unloaded to make room for the image stack, and reloading it
        // takes tens of seconds during which the reply used to be invisible.
        onSetAiText(aiMsgId, "", true, false)
        chatAdapter.showPendingReply(aiMsgId, waiting = false)
        CriticalLog.log("image", "tool generate end: seed=$usedSeed, native heap ${ImageStackLifecycleCoordinator.nativeHeapMb()} MB")
        if (usedSeed == null) {
            val appError = AppErrorFormatter.classifyImageGenError(imageEngine?.lastError, isInit = false)
            failImageResult(work, resultId, AppErrorFormatter.format(activity, appError, includeDetail = true))
            releaseToolImageContextIfAllowed(imageEngine, forceEvenIfApiRunning = false)
            return false
        }
        finishImageResult(
            work, resultId, outFile.absolutePath, request, usedSeed, drawMs,
            requestedByModel = true, beforeAiId = aiMsgId,
        )
        if (!canUpdateUi(work)) {
            releaseToolImageContextIfAllowed(imageEngine, forceEvenIfApiRunning = false)
            return true
        }
        // The picture is on screen; say so before the model reboot, which takes
        // a while on a 35B checkpoint and used to look like a hang.
        onUpdateAiStatus(aiMsgId, activity.getString(R.string.tool_image_done))

        // Give the model its turn back so it can answer around the picture.
        if (!isModelReady()) {
            reloadStatusMessageId = aiMsgId
            isQuietReload = true
            val reloaded = try {
                onUpdateAiStatus(aiMsgId, activity.getString(R.string.tool_reloading_model))
                // The image stack (up to 9 GB for the q4 checkpoint) is idle now
                // and the chat model needs that memory back: free it before the
                // reload, otherwise the allocator has to reclaim pages under
                // pressure and the reload crawls. The next draw reloads it, which
                // is the same cost the other direction already pays.
                releaseToolImageContextIfAllowed(imageEngine, forceEvenIfApiRunning = true)
                reloadChatModel(work)
            } catch (e: CancellationException) {
                finishUnavailableImageReply(work, aiMsgId, activity.getString(R.string.reply_stopped))
                throw e
            } finally {
                isQuietReload = false
                reloadStatusMessageId = null
            }
            if (!canUpdateUi(work)) return true
            if (!reloaded) {
                onUpdateAiStatus(aiMsgId, null)
                onAppendAiText(
                    aiMsgId,
                    activity.getString(R.string.tool_image_done_no_reply),
                    false,
                )
                return true
            }
        } else {
            // Even when a dense chat model remained resident alongside the tool
            // draw, release the idle image stack right away so the two multi-GB
            // stacks do not remain co-resident during the rest of the chat.
            releaseToolImageContextIfAllowed(imageEngine, forceEvenIfApiRunning = false)
        }
        val reply = ImageTool.formatImageReply(prompt, outFile.name)
        onAppendAiText(aiMsgId, reply, true)
        CriticalLog.log("image", "tool continuation: history has ${messages.size} messages")
        // The instruction goes in the prompt, not in the bubble: the bubble is
        // what the user reads, the prompt is what the model answers. Sending a
        // bare "(continue)" let it free-associate for eight lines about what it
        // could draw next.
        streamChatContinuation(work, aiMsgId, ImageTool.continuationInstruction(prompt, outFile.name))
        return true
    }

    private suspend fun releaseToolImageContextIfAllowed(
        engine: ImageEngine?,
        forceEvenIfApiRunning: Boolean,
    ) {
        if (engine == null) return
        if (!forceEvenIfApiRunning && ImageLocalApiController.isRunning) return
        imageStackCoordinator.releaseLoadedContextForToolReload(engine)
    }

    private fun setImageReloadStatus(text: String) {
        val id = reloadStatusMessageId ?: return
        onUpdateAiStatus(id, text)
    }

    /** Reloads the chat model after the image stack freed its memory. */
    private suspend fun reloadChatModel(work: ImageWork): Boolean {
        if (!canUpdateUi(work) || !isEngineInitialized()) return false
        val ctx = activity.applicationContext
        val model = LlamaEngine.getSelectedModel(ctx)
        if (!LlamaEngine.modelsExist(ctx, model)) return false
        return try {
            onMarkPendingRestore()
            contextRefreshJobProvider()?.join()
            if (!canUpdateUi(work)) return false
            val mmproj = LlamaEngine.resolveEffectiveMmprojPath(ctx, model)
            engineProvider().loadModel(LlamaEngine.modelPath(ctx, model), mmproj)
            if (!canUpdateUi(work)) return false
            onApplyChatSystemPrompt()
            // The lazy reload starts from an empty context: replay the
            // conversation (minus the turn being answered) so follow-ups and
            // the image acknowledgement stay in context. On a large checkpoint
            // that is a real amount of work, and the reply is blocked until it
            // ends - say so instead of spinning with no explanation.
            if (!canUpdateUi(work)) return false
            setImageReloadStatus(activity.getString(R.string.tool_restoring_context))
            onRestoreHistoryForCurrentConversation()
            if (!canUpdateUi(work)) return false
            setModelReady(true)
            true
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "Failed to reload the chat model after image generation", e)
            if (canUpdateUi(work)) {
                setModelReady(false)
            }
            false
        }
    }

    /** Streams the model's follow-up message into [aiMsgId]. */
    private fun streamChatContinuation(work: ImageWork, aiMsgId: Long, prompt: String) {
        val job = activity.lifecycleScope.launch(Dispatchers.Default, start = CoroutineStart.LAZY) {
            val selfJob = coroutineContext[Job]
            val text = StringBuilder()
            val completion = ReplyCompletion()
            var completed = false
            try {
                val failure = engineProvider().streamChatPrompt(prompt, predictLength = 160, completion = completion)
                    .collectImageContinuation { token ->
                        text.append(token)
                        withContext(Dispatchers.Main) {
                            if (canUpdateUi(work)) onSetAiText(aiMsgId, ImageTool.strip(text.toString()), true, false)
                        }
                    }
                if (failure == null) {
                    completed = completion.confirmed
                } else {
                    Log.e(TAG, "Continuation failed", failure)
                    withContext(Dispatchers.Main) {
                        if (generationJobProvider() === selfJob && canUpdateUi(work) &&
                            activity.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)
                        ) {
                            Toast.makeText(activity, onFormatStreamError(failure), Toast.LENGTH_LONG).show()
                        }
                    }
                }
            } finally {
                // Stop cancels the stream. A chat switch also replaces its owner.
                withContext(NonCancellable + Dispatchers.Main) {
                    if (generationJobProvider() !== selfJob || !canUpdateUi(work)) return@withContext
                    setGenerationJob(null)
                    onUpdateAiStatus(aiMsgId, null)
                    val answer = ImageTool.strip(text.toString())
                    val reply = answer.ifBlank { activity.getString(R.string.tool_image_done_no_reply) }
                    onSetAiText(aiMsgId, reply, false, completed && selfJob?.isActive == true && answer.isNotBlank())
                    onEnableInput(true)
                    onPersistConversation()
                    onRefreshConversationList()
                }
            }
        }
        setGenerationJob(job)
        GenerationForegroundService.track(activity, GenerationForegroundServicePolicy.Task.CHAT, job) {
            if (job.isActive) engineProvider().cancelGeneration()
            job.cancel()
        }
        job.start()
    }

    internal data class CompletedDraw(
        val conversationId: String,
        val result: ChatMessage.ImageResult,
        // Transient anchor for the assistant bubble that requested this tool draw.
        val beforeAiId: Long?,
    )

    companion object {
        private val completedDraws = MutableSharedFlow<CompletedDraw>()
        val detachedResults = completedDraws.asSharedFlow()

        private val TAG = MainActivity::class.java.simpleName
        private val lastImageGenerationToken = AtomicLong()
    }
}

internal fun resolveToolPreparationFailureReason(
    jobActive: Boolean,
    lastPreparationError: String?,
    cancelledMessage: String,
    genericFailureMessage: String,
): String =
    if (!jobActive) cancelledMessage
    else lastPreparationError ?: genericFailureMessage

internal fun closePendingImageReply(
    messages: MutableList<ChatMessage>,
    id: Long,
    status: String,
): ChatMessage.AiMessage? {
    val index = messages.indexOfFirst { it.id == id }
    val reply = messages.getOrNull(index) as? ChatMessage.AiMessage ?: return null
    if (!reply.isGenerating && !reply.waitingForImage) return null
    return reply.copy(isGenerating = false, waitingForImage = false, status = status)
        .also { messages[index] = it }
}
