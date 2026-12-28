package com.mobiinfer.demo

import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
import android.os.Environment
import android.os.SystemClock
import android.util.Log
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.mobiinfer.demo.imagegen.ImageTool
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.util.Locale
import java.util.concurrent.atomic.AtomicLong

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
    private val chatAdapter: ChatAdapter,
    private val nextMessageId: () -> Long,
    private val currentConversationId: () -> String?,
    private val currentConversationLoadToken: () -> Long,
    private val isEngineInitialized: () -> Boolean,
    private val engineProvider: () -> LlamaEngine,
    private val isModelReady: () -> Boolean,
    private val setModelReady: (Boolean) -> Unit,
    private val isPendingRestore: () -> Boolean,
    private val setPendingRestore: (Boolean) -> Unit,
    private val isInlineBusy: () -> Boolean,
    private val contextRefreshJobProvider: () -> Job?,
    private val generationJobProvider: () -> Job?,
    private val setGenerationJob: (Job?) -> Unit,
    private val onPrepareComposerForImageDraw: () -> Unit,
    private val onBeginModelFlow: (prompt: String, requestOverride: ImageRequest?) -> Unit,
    private val onCancelActiveGeneration: () -> Unit,
    private val onEnableInput: (Boolean) -> Unit,
    private val onScrollToBottom: () -> Unit,
    private val onSubmitMessages: (scrollToEnd: Boolean) -> Unit,
    private val onSetAiText: (id: Long, text: String, isGenerating: Boolean) -> Unit,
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
        get() = imageJob?.isActive == true

    /**
     * Stops an in-flight draw. Never call this from inside the image job: the
     * generate_image flow used to reach it through prepareImageEngine(), so a
     * tool call cancelled its own coroutine and reported a failure while the
     * untouched surface was still starting up. Clearing the active work
     * invalidates callbacks from the draw.
     */
    fun cancelImageJob() {
        val job = imageJob ?: return
        activeWork = null
        imageJob = null
        job.cancel()
    }

    fun destroyIfIdle() {
        if (imageJob?.isActive != true) {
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
        job.start()
        return job
    }

    /**
     * Draws the same prompt again under a new seed, as an additional picture.
     *
     * Only the seed changes: the size, step count and CFG of the row that asked
     * for it are reused, so the new picture is comparable to the one on screen.
     * The original stays where it is - this appends rather than replaces - and
     * no user message is added, because the prompt was already said once.
     */
    fun reseedImageGeneration(itemId: Long) {
        val previous = messages.firstOrNull { it.id == itemId } as? ChatMessage.ImageResult ?: return
        val ctx = activity.applicationContext
        if (isImageGenerationBusy()) {
            Toast.makeText(
                activity,
                if (ImageLocalApiController.isBusy) R.string.image_api_busy_interactive_conflict else R.string.image_generating,
                Toast.LENGTH_SHORT,
            ).show()
            return
        }
        val previousVideoModelId = previous.videoModelId
        if (previous.videoPath != null || previousVideoModelId != null) {
            val videoModel = previousVideoModelId?.let {
                ModelInfo.findModelFor(it, LlamaEngine.getActiveBackend(), includeRetired = true)
            } ?: LlamaEngine.getSelectedModel(ctx)
            if (!videoModel.isVideoModel) return
            val newSeed = ImageStackLifecycleCoordinator.newSeedDistinctFrom(previous.seedUsed)
            beginVideoGeneration(previous.prompt, videoModel, seed = newSeed, addUserMessage = false)
            return
        }
        val model = LlamaEngine.getSelectedModel(ctx)
        val fresh = imageStackCoordinator.currentImageRequest(previous.prompt, model)
        beginImageGeneration(
            previous.prompt,
            fresh.copy(seed = ImageStackLifecycleCoordinator.newSeedDistinctFrom(previous.seedUsed)),
        )
    }

    private fun isImageGenerationBusy(): Boolean =
        imageJob?.isActive == true ||
            imageStackCoordinator.isGenerating ||
            ImageLocalApiController.isBusy ||
            ImageLocalApiController.isInteractiveEngineActive() ||
            DualStackArbitrator.isImageActive

    fun beginImageGeneration(
        prompt: String,
        requestOverride: ImageRequest? = null,
        model: ModelInfo = requestOverride?.model ?: LlamaEngine.getSelectedModel(activity.applicationContext)
    ) {
        val ctx = activity.applicationContext
        if (model.isVideoModel) {
            beginVideoGeneration(
                prompt = prompt,
                model = model,
                seed = requestOverride?.seed ?: -1L,
                addUserMessage = requestOverride == null,
            )
            return
        }
        if (!LlamaEngine.modelsExist(ctx, model)) {
            onBeginModelFlow(prompt, requestOverride)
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
        onPrepareComposerForImageDraw()

        // A chat stream may still be running (the user can send while the
        // model is answering). It owns the llama context that prepareImageEngine
        // unloads when memory is tight, so it has to stop first. Called here,
        // on the main thread and before the draw is launched: calling it from
        // inside the image job would cancel the job itself.
        onCancelActiveGeneration()

        // A redraw keeps the prompt already on screen: adding it a second time
        // would read as if the user had asked twice.
        if (requestOverride == null) {
            val userMsgId = nextMessageId()
            messages.add(
                ChatMessage.UserMessage(
                    id = userMsgId,
                    text = prompt,
                    isImagePrompt = true
                )
            )
        }
        val resultId = addImageResultPlaceholder(prompt, requestedByModel = false)
        chatAdapter.submitList(messages.toList()) { onScrollToBottom() }
        onPersistConversation()
        onEnableInput(false)

        val request = requestOverride ?: imageStackCoordinator.currentImageRequest(prompt, model)
        imageStackCoordinator.markDrawStarted()
        ImageIdleReleaseController.onDrawStarted()
        val outFile = ImageOutput.newOutputFile(ctx)
        launchImageJob(isStandaloneDraw = true) draw@{
            val startNs = SystemClock.elapsedRealtime()
            // Declared outside the try so the finally stops it on every exit
            // path: generate() returning null (the ordinary native failure) and
            // cancellation both used to skip the stop.
            var drawUi: ImageProgressUi? = null
            ImageLocalApiController.beginInteractiveEngineSession()
            try {
                val outcome = imageStackCoordinator.withPreparedImageEngine(
                    imageModel = model,
                    width = request.width,
                    height = request.height,
                    statusMessageId = resultId,
                    loadToken = work.token,
                    isCurrent = { canUpdateUi(work) },
                ) { imageEngine ->
                    if (!canUpdateUi(work)) return@withPreparedImageEngine null

                    // Held so the finally can stop exactly this instance. Reading
                    // engine.progressListener there instead would stop whatever
                    // happens to be installed at that moment, which is only the same
                    // object because imageJob keeps the two draw paths exclusive.
                    drawUi = createImageProgressUi(resultId, request) { canUpdateUi(work) }.also {
                        it.expectSteps(request.steps)
                        it.onStart()
                    }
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
                    imageEngine to usedSeed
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
                if (!owns(work)) return@draw
                if (usedSeed == null) {
                    val appError = AppErrorFormatter.classifyImageGenError(imageEngine.lastError, isInit = false)
                    failImageResult(work, resultId, AppErrorFormatter.format(activity, appError, includeDetail = true))
                    return@draw
                }

                // Only the measurement is success-gated; stopping the ticker
                // happens in the finally below, because generate() returning
                // null is the ordinary native-failure path and it used to leave
                // a ticker appending to the error card.
                drawUi?.saveTiming(request.steps)
                // Stopped before finishImageResult(): that shows the picture and
                // saves the conversation, and none of that is drawing time.
                val drawMs = SystemClock.elapsedRealtime() - startNs
                finishImageResult(work, resultId, outFile.absolutePath, request, usedSeed, drawMs)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Image generation failed", e)
                if (canUpdateUi(work)) {
                    failImageResult(
                        work,
                        resultId,
                        AppErrorFormatter.formatThrowable(
                            context = activity,
                            throwable = e,
                            fallbackRes = R.string.image_generate_failed,
                            includeDetail = true,
                        ),
                    )
                }
            } finally {
                ImageLocalApiController.endInteractiveEngineSession()
                drawUi?.stop()
                imageStackCoordinator.imageEngine?.setProgressListener(work.token, null)
            }
        }
    }

    // ------------------------------------------------------------------
    // Chat-mode video generation (selected model is a Wan checkpoint)
    // ------------------------------------------------------------------

    private fun beginVideoGeneration(
        prompt: String,
        model: ModelInfo,
        seed: Long = -1L,
        addUserMessage: Boolean = true,
    ) {
        val ctx = activity.applicationContext
        if (!LlamaEngine.modelsExist(ctx, model)) {
            onBeginModelFlow(prompt, null)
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
        val spec = runCatching { ChatVideoSpecs.forModel(model) }.getOrNull() ?: return

        val work = startImageWork() ?: return
        onPrepareComposerForImageDraw()
        onCancelActiveGeneration()

        if (addUserMessage) {
            val userMsgId = nextMessageId()
            messages.add(
                ChatMessage.UserMessage(
                    id = userMsgId,
                    text = prompt,
                    isImagePrompt = true
                )
            )
        }
        val resultId = addImageResultPlaceholder(
            prompt = prompt,
            requestedByModel = false,
            imageModelName = model.displayName,
            videoModelId = model.id,
        )
        chatAdapter.submitList(messages.toList()) { onScrollToBottom() }
        onPersistConversation()
        onEnableInput(false)

        imageStackCoordinator.markDrawStarted()
        ImageIdleReleaseController.onDrawStarted()
        launchImageJob(isStandaloneDraw = true) draw@{
            val startNs = SystemClock.elapsedRealtime()
            var rawFile: File? = null
            ImageLocalApiController.beginInteractiveEngineSession()
            try {
                val outcome = imageStackCoordinator.withPreparedImageEngine(
                    imageModel = model,
                    width = spec.defaultWidth,
                    height = spec.defaultHeight,
                    statusMessageId = resultId,
                    loadToken = work.token,
                    isCurrent = { canUpdateUi(work) },
                ) { imgEngine ->
                    if (!canUpdateUi(work)) return@withPreparedImageEngine null

                    val negative = activity.getString(R.string.video_default_negative)
                    val listener = object : ImageEngine.ProgressListener {
                        override fun onStep(samplePass: Int, stage: Int, step: Int, steps: Int, elapsedMs: Double): Boolean {
                            if (!canUpdateUi(work)) return true
                            val ratio = if (steps > 0) (step.toFloat() / steps).coerceIn(0f, 1f) else 0f
                            val (fraction, label) = when (stage) {
                                ImageEngine.STAGE_LOADING -> 0.02f to activity.getString(R.string.video_stage_loading)
                                ImageEngine.STAGE_ENCODING -> if (samplePass == 0) {
                                    (0.05f + 0.12f * ratio) to activity.getString(R.string.video_stage_text)
                                } else {
                                    (0.18f + 0.07f * ratio) to activity.getString(R.string.video_stage_weights)
                                }
                                ImageEngine.STAGE_RELOADING -> 0.10f to activity.getString(R.string.video_stage_text)
                                ImageEngine.STAGE_SAMPLING -> if (steps in 1..64) {
                                    (0.25f + 0.55f * ratio) to
                                        "${activity.getString(R.string.video_stage_sampling)} ${step.coerceAtMost(steps)}/$steps"
                                } else {
                                    0.85f to activity.getString(R.string.video_stage_vae)
                                }
                                ImageEngine.STAGE_DECODING -> 0.90f to activity.getString(R.string.video_stage_vae)
                                else -> 0.25f to activity.getString(R.string.video_generating)
                            }
                            activity.runOnUiThread {
                                if (canUpdateUi(work)) updateImageResultProgress(resultId, fraction, label)
                            }
                            return true
                        }

                        override fun onPreview(samplePass: Int, step: Int, width: Int, height: Int, rgb: ByteArray) = Unit
                    }

                    CriticalLog.log(
                        "video",
                        "chat generate start: model=${model.id} prompt_len=${prompt.length} " +
                            "${spec.defaultWidth}x${spec.defaultHeight} frames=${spec.frames} fps=${spec.fps} " +
                            "steps=${spec.steps} cfg=${spec.cfg} shift=${spec.flowShift} seed=$seed"
                    )
                    imgEngine.setProgressListener(work.token, listener)
                    try {
                        val file = File(ctx.cacheDir, "${spec.filePrefix}_${work.token}_frames.rgb")
                        rawFile = file
                        val genStart = SystemClock.elapsedRealtime()
                        val result = withContext(NonCancellable) {
                            imgEngine.generateVideo(
                                prompt = prompt,
                                negativePrompt = negative,
                                width = spec.defaultWidth,
                                height = spec.defaultHeight,
                                frameCount = spec.frames,
                                fps = spec.fps,
                                steps = spec.steps,
                                cfg = spec.cfg,
                                flowShift = spec.flowShift,
                                seed = seed,
                                sampleMethod = spec.sampleMethod,
                                vaeTiling = !spec.usesTae,
                                rawPath = file.absolutePath
                            )
                        }
                        CriticalLog.log(
                            "video",
                            "chat Wan frames generated in ${SystemClock.elapsedRealtime() - genStart} ms: ${result?.width}x${result?.height} x${result?.frameCount} seed=${result?.seed}"
                        )
                        result
                    } finally {
                        imgEngine.setProgressListener(work.token, null)
                    }
                }
                val result = when (outcome) {
                    is ImageStackLifecycleCoordinator.PreparedExecutionResult.PreparationFailed -> {
                        failImageResult(
                            work,
                            resultId,
                            imageStackCoordinator.lastImagePreparationError ?: activity.getString(R.string.image_generate_failed),
                        )
                        return@draw
                    }
                    is ImageStackLifecycleCoordinator.PreparedExecutionResult.Executed -> outcome.value
                }
                if (!owns(work)) return@draw
                if (result == null) {
                    failImageResult(
                        work,
                        resultId,
                        activity.getString(R.string.video_failed, imageStackCoordinator.imageEngine?.lastError ?: "generateVideo failed"),
                    )
                    return@draw
                }
                updateImageResultProgress(resultId, 0.95f, activity.getString(R.string.video_stage_mp4))
                val movieDir = ctx.getExternalFilesDir(Environment.DIRECTORY_MOVIES) ?: ctx.filesDir
                val mp4 = File(movieDir, "${spec.filePrefix}_${System.currentTimeMillis()}.mp4")
                val encoded = withContext(Dispatchers.IO) {
                    VideoMp4Encoder.encode(
                        result.rawPath, result.width, result.height, result.frameCount, result.fps, mp4.absolutePath
                    )
                }
                val thumbPath = withContext(Dispatchers.IO) {
                    saveVideoThumbnail(ctx, mp4.absolutePath, result.rawPath, result.width, result.height)
                }
                rawFile?.delete()
                if (!owns(work)) return@draw
                if (!encoded || !mp4.isFile || mp4.length() == 0L) {
                    failImageResult(work, resultId, activity.getString(R.string.video_failed, "MP4 encode failed"))
                    return@draw
                }
                val drawMs = SystemClock.elapsedRealtime() - startNs
                finishVideoResult(work, resultId, mp4.absolutePath, thumbPath, spec, result.seed, drawMs)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Video generation failed", e)
                if (canUpdateUi(work)) {
                    failImageResult(work, resultId, activity.getString(R.string.video_failed, e.message ?: e.javaClass.simpleName))
                }
            } finally {
                rawFile?.delete()
                ImageLocalApiController.endInteractiveEngineSession()
                imageStackCoordinator.imageEngine?.setProgressListener(work.token, null)
            }
        }
    }

    private fun updateImageResultProgress(id: Long, fraction: Float, label: String) {
        val index = messages.indexOfFirst { it.id == id }
        if (index < 0) return
        val current = messages[index] as? ChatMessage.ImageResult ?: return
        if (!current.isGenerating) return
        if (current.stage == label && current.progress == fraction) return
        val updated = current.copy(progress = fraction, stage = label)
        messages[index] = updated
        chatAdapter.updateImageItem(updated, messages.toList())
    }

    private fun saveVideoThumbnail(
        ctx: android.content.Context,
        mp4Path: String,
        rawPath: String,
        width: Int,
        height: Int,
    ): String? {
        val out = ImageOutput.newOutputFile(ctx)
        try {
            val retriever = MediaMetadataRetriever()
            try {
                retriever.setDataSource(mp4Path)
                val frame = retriever.getFrameAtTime(0L) ?: retriever.frameAtTime
                if (frame != null) {
                    FileOutputStream(out).use { stream ->
                        frame.compress(Bitmap.CompressFormat.PNG, 100, stream)
                    }
                    return out.absolutePath
                }
            } finally {
                runCatching { retriever.release() }
            }
        } catch (e: Exception) {
            Log.w(TAG, "MediaMetadataRetriever thumbnail failed", e)
        }
        return try {
            val raw = File(rawPath)
            val frameBytes = width * height * 3
            if (!raw.isFile || raw.length() < frameBytes) {
                runCatching { out.delete() }
                return null
            }
            val bytes = ByteArray(frameBytes)
            raw.inputStream().use { it.read(bytes) }
            val pixels = IntArray(width * height)
            var p = 0
            for (i in pixels.indices) {
                val r = bytes[p++].toInt() and 0xFF
                val g = bytes[p++].toInt() and 0xFF
                val b = bytes[p++].toInt() and 0xFF
                pixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
            val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            bitmap.setPixels(pixels, 0, width, 0, 0, width, height)
            FileOutputStream(out).use { stream ->
                bitmap.compress(Bitmap.CompressFormat.PNG, 100, stream)
            }
            bitmap.recycle()
            out.absolutePath
        } catch (e: Exception) {
            Log.w(TAG, "Raw-frame thumbnail failed", e)
            runCatching { out.delete() }
            null
        }
    }

    private suspend fun finishVideoResult(
        work: ImageWork,
        id: Long,
        mp4Path: String,
        thumbPath: String?,
        spec: ChatVideoSpec,
        seed: Long,
        elapsedMs: Long,
    ) {
        if (!owns(work)) return
        val cfgStr = String.format(Locale.US, "%.1f", spec.cfg)
        val paramsText = activity.getString(
            R.string.video_result_params,
            spec.defaultWidth,
            spec.defaultHeight,
            spec.frames,
            spec.fps,
            spec.steps,
            cfgStr,
            seed,
        )
        val index = if (isHostDetached()) -1 else messages.indexOfFirst { it.id == id }
        val current = if (index < 0) {
            ChatMessage.ImageResult(id, "", pngPath = null, paramsText = null, requestedByModel = false)
        } else {
            messages[index] as? ChatMessage.ImageResult ?: return
        }
        val result = current.copy(
            pngPath = thumbPath,
            videoPath = mp4Path,
            paramsText = paramsText,
            isGenerating = false,
            error = null,
            seedUsed = seed,
            previewBitmap = null,
            elapsedMs = elapsedMs,
        )
        if (index < 0) {
            persistDetachedImageResult(work.conversationId, result)
            return
        }
        messages[index] = result
        onSubmitMessages(true)
        onPersistConversationThen {
            activity.runOnUiThread { onRefreshConversationList() }
            imageStackCoordinator.pruneUnusedImages()
        }
    }
    /**
     * Drives the image bubble's progress bar and replaces its picture with the
     * per-step latent preview.
     *
     * The callbacks arrive on the native generation thread. Everything UI
     * related is marshalled to the main thread; preview frames are throttled
     * and replaced in place through the adapter, because re-submitting the
     * whole list would restart the RecyclerView's animations every step.
     */
    fun createImageProgressUi(
        resultId: Long,
        request: ImageRequest? = null,
        isCurrent: () -> Boolean,
    ): ImageProgressUi = ImageProgressUi(
        resultId = resultId,
        spec = request?.let {
            ImageDrawSpec(
                modelId = it.model.id,
                width = it.width,
                height = it.height,
                steps = it.steps,
                cfg = it.cfg,
                promptChars = it.prompt.length,
            )
        },
        context = activity.applicationContext,
        scope = activity.lifecycleScope,
        isHostActive = { isCurrent() && !activity.isChangingConfigurations },
        runOnUi = { block -> activity.runOnUiThread(block) },
        imageEngineProvider = { imageStackCoordinator.imageEngine },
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
                if (current != null && current.isGenerating && current.stage != label) {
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
        ImageIdleReleaseController.onDrawStarted()
        launchImageJob(isStandaloneDraw = false) {
            val ok = runImageGenerationForTool(work, aiMsgId, call)
            Log.i(TAG, "Image tool finished: served=$ok")
            CriticalLog.log("image", "tool flow finished: served=$ok")
        }.invokeOnCompletion { cause ->
            if (cause != null && cause !is CancellationException) {
                CriticalLog.log("image", "tool flow failed: ${cause.javaClass.simpleName}: ${cause.message}")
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
        prompt: String,
        requestedByModel: Boolean,
        beforeId: Long? = null,
        imageModelName: String? = null,
        videoModelId: String? = null
    ): Long {
        val id = nextMessageId()
        val result = ChatMessage.ImageResult(
            id = id,
            prompt = prompt,
            pngPath = null,
            paramsText = null,
            isGenerating = true,
            requestedByModel = requestedByModel,
            progress = 0f,
            stage = activity.getString(R.string.image_stage_loading),
            imageModelName = imageModelName,
            videoModelId = videoModelId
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
    private suspend fun persistDetachedImageResult(conversationId: String, result: ChatMessage.ImageResult) {
        val appCtx = activity.applicationContext
        withContext(NonCancellable + Dispatchers.Main.immediate) {
            // A replacement Activity can already have loaded this chat. Deliver to
            // its in-memory snapshot before queuing the append, so a subsequent
            // onStop/save cannot overwrite the result with a stale snapshot.
            completedDraws.emit(CompletedDraw(conversationId, result))
            ConversationStore.writeScope.launch {
                runCatchingNonCancellation {
                    ConversationStore.appendDetachedImageResult(appCtx, conversationId, result)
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
        requestedByModel: Boolean = false,
    ) {
        if (!owns(work)) return
        val appCtx = activity.applicationContext
        LlamaEngine.setLastImageSeed(appCtx, seed)
        val index = if (isHostDetached()) -1 else messages.indexOfFirst { it.id == id }
        val current = if (index < 0) {
            ChatMessage.ImageResult(id, request.prompt, pngPath = null, paramsText = null, requestedByModel = requestedByModel)
        } else {
            messages[index] as? ChatMessage.ImageResult ?: return
        }
        // A pinned seed keeps producing the same picture; a random one is
        // surfaced as "last seed" so the user can pin it from the config page.
        val result = current.copy(
            pngPath = pngPath,
            paramsText = ImageOutput.paramsText(
                appCtx, request.width, request.height, request.steps, request.cfg, seed
            ),
            isGenerating = false,
            error = null,
            seedUsed = seed,
            // Dropped, not recycled: the last frame may still be the bitmap an
            // ImageView or a pending diff is showing. The reference is all this
            // needs to release - the finished picture comes from pngPath.
            previewBitmap = null,
            elapsedMs = elapsedMs
        )
        if (index < 0) {
            persistDetachedImageResult(work.conversationId, result)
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
        if (canUpdateUi(work) && isModelReady()) {
            runCatchingNonCancellation {
                engineProvider().recordImageToolTurn(request.prompt, File(pngPath).name)
            }.onFailure { Log.w(TAG, "recordImageToolTurn failed", it) }
        }
    }

    internal fun failImageResult(work: ImageWork, id: Long, reason: String) {
        if (!canUpdateUi(work)) return
        val index = messages.indexOfFirst { it.id == id }
        if (index < 0) return
        val current = messages[index] as? ChatMessage.ImageResult ?: return
        // Same as the success path: drop the transient frame reference.
        messages[index] = current.copy(isGenerating = false, error = reason, previewBitmap = null)
        onSubmitMessages(true)
        onPersistConversation()
    }

    /**
     * Runs the image engine for a tool call the model made inside [aiMsgId].
     *
     * The turnaround is: download the checkpoint if needed (progress stays on
     * the assistant bubble) -> free the chat model when it does not fit ->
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
        val imageModel = imageStackCoordinator.imageModelForTool()
        val prompt = call.prompt
        markAssistantWaitingForImage(aiMsgId, true)
        // Picture first, the model's sentence under it: the bubble is inserted
        // ahead of the assistant message that asked for it.
        val resultId = addImageResultPlaceholder(
            prompt,
            requestedByModel = true,
            beforeId = aiMsgId,
            imageModelName = imageModel.displayName
        )
        onSubmitMessages(true)

        val startNs = SystemClock.elapsedRealtime()
        val request = imageStackCoordinator.currentImageRequest(prompt, imageModel)
        imageStackCoordinator.markDrawStarted()
        val outFile = ImageOutput.newOutputFile(ctx)
        // Started before prepareImageEngine(), like the image-mode path: preparing
        // the engine unloads the chat model and loads the image stack, which takes
        // tens of seconds. Building the UI afterwards left the bubble frozen on
        // its placeholder for that whole wait, and then started the clock from
        // zero anyway - so the bar shot up and sat at its cap until the picture
        // arrived. Owning it here makes the wait part of the draw it belongs to.
        val drawUi = createImageProgressUi(resultId, request) { canUpdateUi(work) }.also {
            it.expectSteps(request.steps)
            it.onStart()
        }
        // The stream that produced this call still owns the llama context; it
        // has to stop before the image stack can take the NPU (and before the
        // chat model may be unloaded). Only the chat stream: cancelling the
        // image job here would cancel this very coroutine, since the tool flow
        // runs inside it.
        onCancelActiveGeneration()
        ImageLocalApiController.beginInteractiveEngineSession()
        var cancelledInDraw = false
        val drawResult: Pair<ImageEngine, Long?>? = try {
            val outcome = try {
                // Preparation and generation run detached under one continuous
                // DualStackArbitrator IMAGE lease so no LLM load/turn can race
                // onto HTP0 between preparation and draw.
                withContext(NonCancellable) {
                    imageStackCoordinator.withPreparedImageEngine(
                        imageModel = imageModel,
                        width = request.width,
                        height = request.height,
                        statusMessageId = aiMsgId,
                        loadToken = work.token,
                        isCurrent = { canUpdateUi(work) },
                    ) { preparedEngine ->
                        if (!canUpdateUi(work)) {
                            drawUi.stop()
                            return@withPreparedImageEngine null
                        }
                        CriticalLog.log("image", "prepare returned a loaded engine (isLoaded=${preparedEngine.isLoaded})")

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
                        preparedEngine to seed
                    }
                }
            } catch (e: CancellationException) {
                // Nothing to do about it here, but it must not be silent: it is
                // the difference between "the user cancelled" and "the draw
                // failed", and only the log can tell them apart.
                CriticalLog.log("image", "tool preparation cancelled: ${e.message}")
                drawUi.stop()
                cancelledInDraw = true
                null
            } catch (e: Exception) {
                Log.e(TAG, "Image tool: preparation failed", e)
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
                        markAssistantWaitingForImage(aiMsgId, false)
                        failImageResult(
                            work,
                            resultId,
                            imageStackCoordinator.lastImagePreparationError ?: activity.getString(R.string.image_generate_failed),
                        )
                    }
                    null
                }
                is ImageStackLifecycleCoordinator.PreparedExecutionResult.Executed -> outcome.value
            }
        } finally {
            ImageLocalApiController.endInteractiveEngineSession()
        }
        if (drawResult == null) {
            withContext(NonCancellable) {
                releaseToolImageContextIfAllowed(
                    imageStackCoordinator.imageEngine ?: ImageEngine.getInstanceOrNull(),
                    forceEvenIfApiRunning = false,
                )
            }
            if (cancelledInDraw) return false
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
            finishImageResult(work, resultId, outFile.absolutePath, request, usedSeed, drawMs, requestedByModel = true)
            releaseToolImageContextIfAllowed(imageEngine, forceEvenIfApiRunning = false)
            return true
        }
        // The draw is over; from here the model is the one that will be busy.
        markAssistantWaitingForImage(aiMsgId, false)
        // Put the bubble on screen now, before the reload: the chat model may
        // have been unloaded to make room for the image stack, and reloading it
        // takes tens of seconds during which the reply used to be invisible.
        onSetAiText(aiMsgId, "", true)
        chatAdapter.showPendingReply(aiMsgId, waiting = false)
        CriticalLog.log("image", "tool generate end: seed=$usedSeed, native heap ${ImageStackLifecycleCoordinator.nativeHeapMb()} MB")
        if (usedSeed == null) {
            val appError = AppErrorFormatter.classifyImageGenError(imageEngine.lastError, isInit = false)
            failImageResult(work, resultId, AppErrorFormatter.format(activity, appError, includeDetail = true))
            releaseToolImageContextIfAllowed(imageEngine, forceEvenIfApiRunning = false)
            return false
        }
        finishImageResult(work, resultId, outFile.absolutePath, request, usedSeed, drawMs, requestedByModel = true)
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
        val hadPendingRestore = isPendingRestore()
        return try {
            setPendingRestore(false)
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
                if (hadPendingRestore) setPendingRestore(true)
                setModelReady(false)
            }
            false
        }
    }

    /** Streams the model's follow-up message into [aiMsgId]. */
    private fun streamChatContinuation(work: ImageWork, aiMsgId: Long, prompt: String) {
        setGenerationJob(
            activity.lifecycleScope.launch(Dispatchers.Default) {
                val selfJob = coroutineContext[Job]
                val text = StringBuilder()
                try {
                    val failure = engineProvider().sendUserPrompt(prompt, predictLength = 160)
                        .collectImageContinuation { token ->
                            text.append(token)
                            withContext(Dispatchers.Main) {
                                if (canUpdateUi(work)) onSetAiText(aiMsgId, ImageTool.strip(text.toString()), true)
                            }
                        }
                    if (failure != null) {
                        Log.e(TAG, "Continuation failed", failure)
                        withContext(Dispatchers.Main) {
                            if (generationJobProvider() === selfJob && canUpdateUi(work)) {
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
                        val reply = ImageTool.strip(text.toString()).ifBlank { activity.getString(R.string.tool_image_done_no_reply) }
                        onSetAiText(aiMsgId, reply, false)
                        onEnableInput(true)
                        onPersistConversation()
                        onRefreshConversationList()
                    }
                }
            }
        )
    }

    internal data class CompletedDraw(val conversationId: String, val result: ChatMessage.ImageResult)

    companion object {
        private val completedDraws = MutableSharedFlow<CompletedDraw>()
        val detachedResults = completedDraws.asSharedFlow()

        private val TAG = MainActivity::class.java.simpleName
        private val lastImageGenerationToken = AtomicLong()
    }
}
