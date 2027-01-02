package com.mobiinfer.demo

import com.mobiinfer.demo.ui.home.ChatListUiPort

import com.mobiinfer.demo.ui.home.ChatInputPort

import android.graphics.Bitmap
import android.net.Uri
import android.util.Log
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Image + custom prompt submitted before the model finished loading;
 * preserved intact across download / inline model load.
 */
internal data class PendingImageSubmission(
    val uri: Uri,
    val prompt: String,
    val fromShare: Boolean,
    val rawUserInput: String,
    val stagedPreview: ConsumedStagedImage?,
    val attachedDoc: DocumentTextExtractor.ExtractedDocument? = null,
)

internal sealed interface ChatVideoSource {
    data class Gallery(val uri: Uri) : ChatVideoSource
    data class Camera(val frames: List<Bitmap>) : ChatVideoSource
}

/**
 * Coordinates image and video media selection, vision prefill, pending media
 * handoff across inline model download/load, and composer restoration.
 *
 * Extracted from [MainActivity] while preserving exact coroutine cancellation,
 * vision prefill timing, and UI state semantics.
 */
internal class ChatMediaCoordinator(
    private val activity: AppCompatActivity,
    private val inputPort: ChatInputPort,
    private val messages: MutableList<ChatMessage>,
    private val chatAdapter: ChatListUiPort,
    private val nextMessageId: () -> Long,
    private val engineProvider: () -> LlamaEngine,
    private val imageAttachmentCoordinatorProvider: () -> ImageAttachmentCoordinator,
    private val documentAttachmentCoordinatorProvider: () -> DocumentAttachmentCoordinator,
    private val isSelectedModelVisionAvailable: (ModelInfo) -> Boolean,
    private val canReuseLoadedChatModel: (selected: ModelInfo, includeToolPromptCheck: Boolean) -> Boolean,
    private val isInlineBusy: () -> Boolean,
    private val isGenerationActive: () -> Boolean,
    private val onClearStagedImage: () -> Unit,
    private val onTriggerVisionPrewarm: (reason: String) -> Unit,
    private val onClearPendingTextAndImageRequest: () -> Unit,
    private val onShowDownloadPrompt: (ModelInfo) -> Unit,
    private val onLoadModelThenSend: () -> Unit,
    private val onEnableInput: (Boolean) -> Unit,
    private val onRefreshSendButtonState: () -> Unit,
    private val onScrollToBottom: () -> Unit,
    private val onPersistConversation: () -> Unit,
    private val onPrepareFirstTurnContextIfNeeded: suspend (pendingUserMessageId: Long) -> Unit,
    private val onMediaPrefillInvalidated: () -> Unit,
    private val onSendPrompt: (
        userMsg: String,
        userMessageAlreadyAdded: Boolean,
        attachedDoc: DocumentTextExtractor.ExtractedDocument?,
        promptOverride: String?,
    ) -> Unit,
) {
    var isImagePrefilled: Boolean = false
    var pendingImageProcessingMs: Long? = null

    // Set only when the user launches the picker from the welcome-card image
    // suggestion so that picking an image still runs that 1-tap suggestion.
    var pendingSuggestionImagePrompt: String? = null

    // Image + custom prompt submitted before the model finished loading;
    // preserved intact across download / inline model load.
    var pendingImageSubmission: PendingImageSubmission? = null

    // Video chosen before the model was ready; processed after it loads.
    var pendingVideo: ChatVideoSource? = null

    private var imagePrefillJob: Job? = null
    private var videoPrefillJob: Job? = null
    private var prefillingMessageId: Long? = null
    private var prefillingVideoMessageId: Long? = null

    var isProcessingVideo: Boolean = false
        private set

    val isPrefillingImage: Boolean
        get() = imagePrefillJob?.isActive == true

    fun cancelActiveVideoPrefill() {
        val job = videoPrefillJob ?: return
        videoPrefillJob = null
        job.cancel()
        if (removePrefillingVideoMessage()) onMediaPrefillInvalidated()
        isProcessingVideo = false
    }

    private fun removePrefillingVideoMessage(): Boolean {
        val id = prefillingVideoMessageId ?: return false
        prefillingVideoMessageId = null
        val removed = messages.removeAll { it.id == id }
        if (removed) chatAdapter.submitList(messages.toList())
        return removed
    }

    fun cancelActiveImagePrefill() {
        imagePrefillJob?.let {
            it.cancel()
            onMediaPrefillInvalidated()
        }
        finishActiveImagePrefill(accepted = false)
    }

    private fun finishActiveImagePrefill(accepted: Boolean) {
        imagePrefillJob = null
        prefillingMessageId?.let { finishImagePrefill(it, accepted) }
        prefillingMessageId = null
    }

    fun clearPrefillState() {
        isImagePrefilled = false
        pendingImageProcessingMs = null
    }

    fun clearPendingMedia() {
        pendingImageSubmission = null
        pendingVideo = null
    }

    fun restoreAndClearPendingMedia() {
        pendingImageSubmission?.let { restorePendingImageToComposer(it) }
        pendingImageSubmission = null
        pendingVideo = null
        pendingSuggestionImagePrompt = null
    }

    fun handleSelectedMedia(uri: Uri) {
        val suggestionPrompt = pendingSuggestionImagePrompt
        pendingSuggestionImagePrompt = null
        activity.lifecycleScope.launch {
            val (mime, displayName) = withContext(Dispatchers.IO) {
                val resolvedMime = try {
                    activity.contentResolver.getType(uri).orEmpty()
                } catch (e: Exception) {
                    Log.w(TAG, "Failed to resolve media MIME type", e)
                    ""
                }
                val resolvedName = if (MediaAttachmentHelper.needsDisplayNameFallback(resolvedMime)) {
                    MediaAttachmentHelper.getFileName(activity, uri)
                } else {
                    null
                }
                resolvedMime to resolvedName
            }
            if (activity.isDestroyed || activity.isFinishing) return@launch
            val selected = LlamaEngine.getSelectedModel(activity.applicationContext)
            if (!selected.checkActivation(activity)) return@launch
            when (MediaAttachmentHelper.classifyMediaMime(mime, displayName)) {
                MediaAttachmentHelper.MediaKind.VIDEO -> selectVideo(ChatVideoSource.Gallery(uri))
                MediaAttachmentHelper.MediaKind.IMAGE -> {
                    if (!isSelectedModelVisionAvailable(selected)) {
                        Toast.makeText(
                            activity,
                            R.string.doc_image_vision_unavailable_toast,
                            Toast.LENGTH_LONG,
                        ).show()
                        return@launch
                    }
                    val pickSource = if (suggestionPrompt != null) {
                        ImagePickSource.WELCOME_SUGGESTION
                    } else {
                        ImagePickSource.COMPOSER_PICKER
                    }
                    when (ImageAttachmentComposerState.resolvePickHandling(pickSource, suggestionPrompt)) {
                        ImagePickHandling.AUTO_SEND_WITH_PROMPT -> {
                            onClearStagedImage()
                            submitImageMessage(
                                uri = uri,
                                prompt = suggestionPrompt!!,
                                fromShare = false,
                                rawUserInput = suggestionPrompt,
                                stagedPreview = null,
                                attachedDoc = null,
                            )
                        }
                        ImagePickHandling.STAGE_IN_COMPOSER -> {
                            onTriggerVisionPrewarm("image_staged")
                            imageAttachmentCoordinatorProvider().stageImage(uri, fromShare = false)
                        }
                    }
                }
                MediaAttachmentHelper.MediaKind.UNSUPPORTED -> {
                    Toast.makeText(
                        activity,
                        activity.getString(R.string.toast_unsupported_file, mime),
                        Toast.LENGTH_SHORT,
                    ).show()
                }
            }
        }
    }

    fun prefillCapturedFrames(frames: List<Bitmap>) {
        if (frames.isNotEmpty()) selectVideo(ChatVideoSource.Camera(frames))
    }

    private fun selectVideo(source: ChatVideoSource) {
        if (isProcessingVideo || isGenerationActive() || isPrefillingImage) {
            Toast.makeText(activity, R.string.toast_wait_video, Toast.LENGTH_SHORT).show()
            return
        }
        if (isInlineBusy()) {
            Toast.makeText(activity, R.string.toast_please_wait_model, Toast.LENGTH_SHORT).show()
            return
        }
        val selected = LlamaEngine.getSelectedModel(activity.applicationContext)
        if (!selected.checkActivation(activity)) return
        if (!selected.supportsVideo) {
            Toast.makeText(activity, R.string.video_understanding_unavailable, Toast.LENGTH_LONG).show()
            return
        }
        if (source is ChatVideoSource.Gallery) {
            MediaAttachmentHelper.takePersistableReadPermission(activity, source.uri)
        }
        onClearStagedImage()
        if (canReuseLoadedChatModel(selected, false)) {
            prefillVideo(source)
            return
        }
        if (selected.isLocal && !LlamaEngine.modelsExist(activity.applicationContext, selected)) {
            Toast.makeText(activity, R.string.local_import_unavailable, Toast.LENGTH_LONG).show()
            return
        }
        pendingVideo = source
        pendingImageSubmission = null
        onClearPendingTextAndImageRequest()
        if (!LlamaEngine.modelsExist(activity.applicationContext, selected)) {
            onShowDownloadPrompt(selected)
        } else {
            onLoadModelThenSend()
        }
    }

    fun restorePendingImageToComposer(submission: PendingImageSubmission) {
        if (submission.rawUserInput.isNotEmpty() && inputPort.getText().isEmpty()) {
            inputPort.setText(submission.rawUserInput)
            inputPort.moveCursorToEnd()
        }
        submission.stagedPreview?.let { preview ->
            imageAttachmentCoordinatorProvider().restoreStagedImage(preview)
        }
        submission.attachedDoc?.let { doc ->
            documentAttachmentCoordinatorProvider().restoreAttachedDocument(doc)
        }
    }

    fun submitImageMessage(
        uri: Uri,
        prompt: String,
        fromShare: Boolean,
        rawUserInput: String,
        stagedPreview: ConsumedStagedImage?,
        attachedDoc: DocumentTextExtractor.ExtractedDocument?,
    ) {
        val selected = LlamaEngine.getSelectedModel(activity.applicationContext)
        val submission = PendingImageSubmission(
            uri = uri,
            prompt = prompt,
            fromShare = fromShare,
            rawUserInput = rawUserInput,
            stagedPreview = stagedPreview,
            attachedDoc = attachedDoc,
        )
        if (!selected.checkActivation(activity)) {
            restorePendingImageToComposer(submission)
            return
        }
        if (canReuseLoadedChatModel(selected, true)) {
            if (!engineProvider().isVisionSupported) {
                restorePendingImageToComposer(submission)
                Toast.makeText(
                    activity,
                    R.string.share_image_vision_unsupported_toast,
                    Toast.LENGTH_LONG,
                ).show()
                return
            }
            val promptOverride = attachedDoc?.let {
                DocumentTextExtractor.buildPrompt(it, prompt, activity.getString(R.string.doc_default_question))
            }
            handleSelectedImage(
                uri = uri,
                prompt = prompt,
                persistUriPermission = !fromShare,
                attachedDoc = attachedDoc,
                promptOverride = promptOverride,
            )
            return
        }

        if (isInlineBusy()) {
            restorePendingImageToComposer(submission)
            Toast.makeText(activity, R.string.toast_please_wait_model, Toast.LENGTH_SHORT).show()
            return
        }
        if (isGenerationActive()) {
            restorePendingImageToComposer(submission)
            CriticalLog.log("chat", "submitImageMessage ignored: a stream is already active")
            return
        }

        if (selected.isLocal && !LlamaEngine.modelsExist(activity.applicationContext, selected)) {
            restorePendingImageToComposer(submission)
            Toast.makeText(activity, R.string.local_import_unavailable, Toast.LENGTH_LONG).show()
            return
        }
        pendingImageSubmission = submission
        onClearPendingTextAndImageRequest()
        pendingVideo = null

        if (!LlamaEngine.modelsExist(activity.applicationContext, selected)) {
            onShowDownloadPrompt(selected)
        } else {
            onLoadModelThenSend()
        }
    }

    fun addImageUserMessage(
        uri: Uri,
        image: PreparedImage,
        persistUri: Boolean = true,
        attachedDoc: DocumentTextExtractor.ExtractedDocument? = null,
        promptOverride: String? = null,
    ): Long {
        val msgId = nextMessageId()
        messages.add(
            ChatMessage.UserMessage(
                id = msgId,
                text = image.prompt,
                imageBitmap = image.bitmap,
                imageInfo = image.info,
                isPrefilling = true,
                // onStop can checkpoint the image before either model load or prefill succeeds.
                excludeFromHistory = true,
                imageUri = if (persistUri) uri.toString() else null,
                documentName = attachedDoc?.fileName,
                documentMeta = attachedDoc?.let { documentAttachmentCoordinatorProvider().formatDocumentMeta(it) },
                promptText = promptOverride,
            )
        )
        chatAdapter.submitList(messages.toList()) {
            onScrollToBottom()
        }
        return msgId
    }

    fun finishImagePrefill(msgId: Long, accepted: Boolean) {
        val index = messages.indexOfFirst { it.id == msgId }
        if (index < 0) return
        val message = messages[index] as? ChatMessage.UserMessage ?: return
        messages[index] = message.copy(isPrefilling = false, excludeFromHistory = !accepted)
        chatAdapter.submitList(messages.toList())
    }

    fun handleSelectedImage(
        uri: Uri,
        prompt: String = activity.getString(R.string.image_only_prompt),
        preparedImage: PreparedImage? = null,
        userMessageId: Long? = null,
        persistUriPermission: Boolean = true,
        attachedDoc: DocumentTextExtractor.ExtractedDocument? = null,
        promptOverride: String? = null,
    ) {
        if (persistUriPermission) {
            MediaAttachmentHelper.takePersistableReadPermission(activity, uri)
        }
        cancelActiveImagePrefill()
        onEnableInput(false)
        prefillingMessageId = userMessageId
        val job = activity.lifecycleScope.launch(Dispatchers.IO, start = CoroutineStart.LAZY) {
            val selfJob = coroutineContext[Job]
            var nativePrefillStarted = false
            try {
                val engine = engineProvider()
                val image = preparedImage ?: MediaAttachmentHelper.prepareImage(
                    context = activity,
                    uri = uri,
                    prompt = prompt,
                    preferRawRgb = engine.prefersDirectRgbImagePrefill(),
                )
                val currentMessageId = userMessageId ?: withContext(Dispatchers.Main) {
                    addImageUserMessage(
                        uri = uri,
                        image = image,
                        persistUri = persistUriPermission,
                        attachedDoc = attachedDoc,
                        promptOverride = promptOverride,
                    ).also { prefillingMessageId = it }
                }

                onPrepareFirstTurnContextIfNeeded(currentMessageId)
                engine.resetPerformanceStats()
                val prefillStartNs = System.nanoTime()
                nativePrefillStarted = true
                engine.prefillImage(
                    imageData = image.bytes,
                    rawRgbBytes = image.rawRgbBytes,
                    rawRgbWidth = image.rawRgbWidth,
                    rawRgbHeight = image.rawRgbHeight,
                )
                val processingMs = image.preparationMs + (System.nanoTime() - prefillStartNs) / 1_000_000

                withContext(Dispatchers.Main) {
                    if (imagePrefillJob !== selfJob) return@withContext
                    // sendPrompt checkpoints the accepted turn on the same UI dispatch.
                    finishActiveImagePrefill(accepted = true)
                    isImagePrefilled = true
                    pendingImageProcessingMs = processingMs
                    onSendPrompt(
                        image.prompt,
                        true,
                        attachedDoc,
                        promptOverride,
                    )
                }
            } catch (e: CancellationException) {
                withContext(NonCancellable + Dispatchers.Main) {
                    if (imagePrefillJob === selfJob) {
                        if (nativePrefillStarted) onMediaPrefillInvalidated()
                        finishActiveImagePrefill(accepted = false)
                        if (!activity.isFinishing && !activity.isDestroyed) onEnableInput(true)
                    }
                }
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Error processing image", e)
                withContext(Dispatchers.Main) {
                    if (imagePrefillJob !== selfJob) return@withContext
                    if (nativePrefillStarted) onMediaPrefillInvalidated()
                    finishActiveImagePrefill(accepted = false)
                    onEnableInput(true)
                    Toast.makeText(activity, activity.getString(R.string.toast_image_failed, e.message), Toast.LENGTH_SHORT).show()
                }
            }
        }
        imagePrefillJob = job
        GenerationForegroundService.track(activity, GenerationForegroundServicePolicy.Task.CHAT, job)
        job.start()
    }

    fun prefillVideo(source: ChatVideoSource) {
        if (isProcessingVideo) return
        val engine = engineProvider()
        if (!engine.isVideoUnderstandingSupported) {
            Toast.makeText(activity, R.string.video_understanding_unavailable, Toast.LENGTH_LONG).show()
            return
        }

        val mediaUri = (source as? ChatVideoSource.Gallery)?.uri
        isProcessingVideo = true
        onRefreshSendButtonState()
        val job = activity.lifecycleScope.launch(start = CoroutineStart.LAZY) {
            val selfJob = coroutineContext[Job]
            var nativePrefillStarted = false
            val msgId = nextMessageId()
            val startNs = System.nanoTime()
            try {
                val appCtx = activity.applicationContext
                val extracted = withContext(Dispatchers.IO) {
                    val scale = LlamaEngine.getImageScaleFactor(appCtx)
                    when (source) {
                        is ChatVideoSource.Gallery -> VideoFrameExtractor.extract(appCtx, source.uri, scale)
                        is ChatVideoSource.Camera -> VideoFrameExtractor.fromCapturedFrames(source.frames, scale)
                    }
                }
                val info = VideoFrameExtractor.formatVideoInfo(appCtx, extracted)
                val videoMessage = ChatMessage.UserMessage(
                    id = msgId,
                    text = "",
                    imageBitmap = extracted.thumbnail,
                    imageInfo = info,
                    isPrefilling = true,
                    isVideo = true,
                    imageUri = mediaUri?.toString(),
                    excludeFromHistory = true,
                )
                prefillingVideoMessageId = msgId
                messages.add(videoMessage)
                chatAdapter.submitList(messages.toList()) { onScrollToBottom() }

                onPrepareFirstTurnContextIfNeeded(msgId)
                engine.resetPerformanceStats()
                nativePrefillStarted = true
                engine.prefillVideoFrames(extracted.frames) { current, total ->
                    withContext(Dispatchers.Main) {
                        val index = messages.indexOfFirst { it.id == msgId }
                        if (videoPrefillJob === selfJob && index >= 0) {
                            messages[index] = videoMessage.copy(
                                imageInfo = activity.getString(R.string.video_processing_progress, info, current, total)
                            )
                            chatAdapter.submitList(messages.toList())
                        }
                    }
                }

                val elapsedMs = (System.nanoTime() - startNs) / 1_000_000
                isImagePrefilled = true
                pendingImageProcessingMs = elapsedMs
                val index = messages.indexOfFirst { it.id == msgId }
                if (index >= 0) {
                    messages[index] = videoMessage.copy(
                        imageInfo = activity.getString(R.string.video_preprocessing_done, info, elapsedMs / 1000.0),
                        isPrefilling = false,
                        excludeFromHistory = mediaUri == null,
                    )
                    chatAdapter.submitList(messages.toList())
                }
                prefillingVideoMessageId = null
                onPersistConversation()
            } catch (e: CancellationException) {
                if (videoPrefillJob === selfJob) {
                    if (nativePrefillStarted) onMediaPrefillInvalidated()
                    if (removePrefillingVideoMessage()) onPersistConversation()
                }
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Error processing video", e)
                if (videoPrefillJob === selfJob) {
                    if (nativePrefillStarted) onMediaPrefillInvalidated()
                    removePrefillingVideoMessage()
                    Toast.makeText(activity, activity.getString(R.string.toast_video_failed, e.message), Toast.LENGTH_LONG).show()
                }
            } finally {
                if (videoPrefillJob === selfJob) {
                    videoPrefillJob = null
                    isProcessingVideo = false
                    onRefreshSendButtonState()
                }
            }
        }
        videoPrefillJob = job
        GenerationForegroundService.track(activity, GenerationForegroundServicePolicy.Task.VIDEO, job)
        job.start()
    }

    companion object {
        private val TAG = MainActivity::class.java.simpleName
    }
}
