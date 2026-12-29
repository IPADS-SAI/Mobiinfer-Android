package com.mobiinfer.demo

import android.net.Uri
import android.util.Log
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.google.android.material.textfield.TextInputEditText
import kotlinx.coroutines.CancellationException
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

/**
 * Coordinates image and video media selection, vision prefill, pending media
 * handoff across inline model download/load, and composer restoration.
 *
 * Extracted from [MainActivity] while preserving exact coroutine cancellation,
 * vision prefill timing, and UI state semantics.
 */
internal class ChatMediaCoordinator(
    private val activity: AppCompatActivity,
    private val etInput: TextInputEditText,
    private val messages: MutableList<ChatMessage>,
    private val chatAdapter: ChatAdapter,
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
    private val onPrepareFirstTurnContextIfNeeded: suspend () -> Unit,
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
    var pendingVideoUri: Uri? = null

    private var imagePrefillJob: Job? = null
    private var prefillingMessageId: Long? = null

    var isProcessingVideo: Boolean = false
        private set

    val isPrefillingImage: Boolean
        get() = imagePrefillJob?.isActive == true

    fun cancelActiveImagePrefill() {
        imagePrefillJob?.cancel()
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
        pendingVideoUri = null
    }

    fun restoreAndClearPendingMedia() {
        pendingImageSubmission?.let { restorePendingImageToComposer(it) }
        pendingImageSubmission = null
        pendingVideoUri = null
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
                MediaAttachmentHelper.MediaKind.VIDEO -> {
                    if (!selected.supportsVideo) {
                        Toast.makeText(activity, R.string.video_only_v46, Toast.LENGTH_LONG).show()
                        return@launch
                    }
                    onClearStagedImage()
                    if (!ensureModelLoadedForVideo(uri)) return@launch
                    if (!engineProvider().isVideoUnderstandingSupported) {
                        Toast.makeText(activity, R.string.video_only_v46, Toast.LENGTH_LONG).show()
                        return@launch
                    }
                    handleSelectedVideo(uri)
                }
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

    /**
     * Video can be picked before the model is loaded, so stash it and let the
     * inline loading flow resume [handleSelectedVideo] once ready.
     */
    fun ensureModelLoadedForVideo(uri: Uri): Boolean {
        if (isInlineBusy()) {
            Toast.makeText(activity, R.string.toast_please_wait_model, Toast.LENGTH_SHORT).show()
            return false
        }
        val selected = LlamaEngine.getSelectedModel(activity.applicationContext)
        if (!selected.checkActivation(activity)) return false
        if (canReuseLoadedChatModel(selected, false)) {
            return true
        }
        if (selected.isLocal && !LlamaEngine.modelsExist(activity.applicationContext, selected)) {
            Toast.makeText(activity, R.string.local_import_unavailable, Toast.LENGTH_LONG).show()
            return false
        }
        pendingVideoUri = uri
        pendingImageSubmission = null
        onClearPendingTextAndImageRequest()
        if (!LlamaEngine.modelsExist(activity.applicationContext, selected)) {
            onShowDownloadPrompt(selected)
        } else {
            onLoadModelThenSend()
        }
        return false
    }

    fun restorePendingImageToComposer(submission: PendingImageSubmission) {
        if (submission.rawUserInput.isNotEmpty() && etInput.text.isNullOrEmpty()) {
            etInput.setText(submission.rawUserInput)
            etInput.setSelection(submission.rawUserInput.length)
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
        pendingVideoUri = null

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
        imagePrefillJob = activity.lifecycleScope.launch(Dispatchers.IO) {
            val selfJob = coroutineContext[Job]
            try {
                val engine = engineProvider()
                val image = preparedImage ?: MediaAttachmentHelper.prepareImage(
                    context = activity,
                    uri = uri,
                    prompt = prompt,
                    preferRawRgb = engine.prefersDirectRgbImagePrefill(),
                )
                if (userMessageId == null) {
                    withContext(Dispatchers.Main) {
                        prefillingMessageId = addImageUserMessage(
                            uri = uri,
                            image = image,
                            persistUri = persistUriPermission,
                            attachedDoc = attachedDoc,
                            promptOverride = promptOverride,
                        )
                    }
                }

                onPrepareFirstTurnContextIfNeeded()
                engine.resetPerformanceStats()
                val prefillStartNs = System.nanoTime()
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
                    if (imagePrefillJob === selfJob) finishActiveImagePrefill(accepted = false)
                }
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Error processing image", e)
                withContext(Dispatchers.Main) {
                    if (imagePrefillJob !== selfJob) return@withContext
                    finishActiveImagePrefill(accepted = false)
                    onEnableInput(true)
                    Toast.makeText(activity, activity.getString(R.string.toast_image_failed, e.message), Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    /**
     * Video-understanding pipeline (iOS-equivalent
     * MBHomeViewController+CaptureVideo.processVideoFrame):
     * extract up to 64 uniformly-sampled frames off the IO dispatcher,
     * append a single chat cell with the first frame as thumbnail,
     * then hand the frames to [LlamaEngine.prefillVideoFrames] which
     * loops `prefillImage(...)` under a temporary slice=1 cap.
     *
     * Gated to MiniCPM-V-4.6 because that's where iOS enables the
     * feature and where the native nCtx bump to 8192 takes effect
     * (see prepare() in llama_jni.cpp).
     */
    fun handleSelectedVideo(uri: Uri) {
        val engine = engineProvider()
        if (!engine.isVideoUnderstandingSupported) {
            Toast.makeText(
                activity,
                R.string.video_only_v46,
                Toast.LENGTH_LONG
            ).show()
            return
        }

        isProcessingVideo = true
        MediaAttachmentHelper.takePersistableReadPermission(activity, uri)
        activity.lifecycleScope.launch(Dispatchers.IO) {
            val msgId = nextMessageId()
            val startNs = System.nanoTime()
            try {
                val appCtx = activity.applicationContext
                val scaleFactor = LlamaEngine.getImageScaleFactor(appCtx)
                val extracted = VideoFrameExtractor.extract(appCtx, uri, scaleFactor)
                val info = VideoFrameExtractor.formatVideoInfo(appCtx, extracted)
                Log.i(TAG, "Video info: $info")

                withContext(Dispatchers.Main) {
                    val videoMessage = ChatMessage.UserMessage(
                        id = msgId,
                        text = "",
                        imageBitmap = extracted.thumbnail,
                        imageInfo = info,
                        isPrefilling = true,
                        isVideo = true,
                        imageUri = uri.toString()
                    )
                    messages.add(videoMessage)
                    chatAdapter.submitList(messages.toList()) {
                        onScrollToBottom()
                    }
                }

                onPrepareFirstTurnContextIfNeeded()
                engine.resetPerformanceStats()
                engine.prefillVideoFrames(extracted.frames) { current, total ->
                    withContext(Dispatchers.Main) {
                        val index = messages.indexOfFirst { it.id == msgId }
                        if (index >= 0) {
                            val cur = messages[index] as ChatMessage.UserMessage
                            messages[index] = cur.copy(
                                imageInfo = activity.getString(R.string.video_processing_progress, info, current, total)
                            )
                            chatAdapter.submitList(messages.toList())
                        }
                    }
                }

                isImagePrefilled = true

                val elapsedMs = (System.nanoTime() - startNs) / 1_000_000
                pendingImageProcessingMs = elapsedMs
                withContext(Dispatchers.Main) {
                    isProcessingVideo = false
                    val index = messages.indexOfFirst { it.id == msgId }
                    if (index >= 0) {
                        val cur = messages[index] as ChatMessage.UserMessage
                        messages[index] = cur.copy(
                            imageInfo = activity.getString(R.string.video_preprocessing_done, info, elapsedMs / 1000.0),
                            isPrefilling = false
                        )
                        chatAdapter.submitList(messages.toList())
                    }
                    onRefreshSendButtonState()
                }
                onPersistConversation()
            } catch (e: CancellationException) {
                isProcessingVideo = false
                throw e
            } catch (e: Exception) {
                pendingImageProcessingMs = null
                Log.e(TAG, "Error processing video", e)
                withContext(Dispatchers.Main) {
                    isProcessingVideo = false
                    val index = messages.indexOfFirst { it.id == msgId }
                    if (index >= 0) {
                        messages.removeAt(index)
                        chatAdapter.submitList(messages.toList())
                    }
                    onRefreshSendButtonState()
                    Toast.makeText(activity, activity.getString(R.string.toast_video_failed, e.message), Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    companion object {
        private val TAG = MainActivity::class.java.simpleName
    }
}
