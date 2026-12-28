package com.mobiinfer.demo

import android.util.Log
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Coordinates the inline model-download prompt card in the chat stream for
 * [MainActivity]: creating/updating/removing the card, storage & notification
 * preflight, and mirroring [ModelDownloadController.status] events.
 */
internal class InlineDownloadCoordinator(
    private val activity: AppCompatActivity,
    private val messages: MutableList<ChatMessage>,
    private val chatAdapter: ChatAdapter,
    private val nextMessageId: () -> Long,
    private val removeMessage: (Long) -> Unit,
    private val scrollToBottom: () -> Unit,
    private val enableInput: (Boolean) -> Unit,
    private val withDownloadNotification: ((Boolean) -> Unit) -> Unit,
    private val onRestorePendingDraft: (clearImageRequest: Boolean) -> Unit,
    private val onDownloadCompleted: (modelId: String) -> Unit,
    private val onFocusInput: () -> Unit,
) {
    private class InlineDownload(val id: Long, val modelId: String) {
        var preflightInProgress = false
    }

    private var inlineDownload: InlineDownload? = null

    var isDownloading: Boolean = false
        private set

    val hasActiveCard: Boolean
        get() = inlineDownload != null

    val activeModelId: String?
        get() = inlineDownload?.modelId

    fun showDownloadPrompt(model: ModelInfo = LlamaEngine.getSelectedModel(activity.applicationContext)) {
        removeDownloadPrompt()
        val id = nextMessageId()
        val card = InlineDownload(id, model.id)
        inlineDownload = card
        messages.add(ChatMessage.ModelDownloadPrompt(id = id, modelName = model.displayName))
        chatAdapter.submitList(messages.toList()) { scrollToBottom() }
        val appCtx = activity.applicationContext
        activity.lifecycleScope.launch {
            val snapshot = withContext(Dispatchers.IO) {
                LlamaEngine.partialDownloadProgress(appCtx, model)
            }
            if (inlineDownload !== card || isDownloading) return@launch
            val paused = (ModelDownloadController.status.value as? ModelDownloadController.Status.Paused)
                ?.takeIf { it.modelId == model.id }?.progress
            (snapshot ?: paused)?.let(::showPausedDownload)
        }
    }

    fun removeDownloadPrompt() {
        val card = inlineDownload ?: return
        inlineDownload = null
        chatAdapter.clearActiveDownload()
        removeMessage(card.id)
    }

    fun detach() {
        removeDownloadPrompt()
        isDownloading = false
    }

    fun onAction(prompt: ChatMessage.ModelDownloadPrompt, action: ChatAdapter.DownloadAction) {
        // A previous holder can still dispatch clicks while the next list is diffing.
        // Message IDs and even the selected model can match across conversations.
        if (inlineDownload?.id != prompt.id || messages.none { it === prompt }) return
        when (action) {
            ChatAdapter.DownloadAction.START -> startInlineDownload()
            ChatAdapter.DownloadAction.CANCEL -> cancelDownloadPrompt()
            ChatAdapter.DownloadAction.PAUSE -> pauseIfActive()
        }
    }

    private fun pauseIfActive() {
        if (isDownloading && inlineDownload?.modelId == ModelDownloadController.runningModelId()) {
            ModelDownloadService.pause(activity)
        }
    }

    private fun cancelDownloadPrompt() {
        if (inlineDownload == null || isDownloading) return
        removeDownloadPrompt()
        onRestorePendingDraft(true)
        enableInput(true)
        onFocusInput()
    }

    private fun startInlineDownload() {
        val card = inlineDownload ?: return
        val modelId = card.modelId
        if (ModelDownloadController.isRunning && ModelDownloadController.runningModelId() != modelId) {
            Toast.makeText(activity, R.string.toast_downloading, Toast.LENGTH_SHORT).show()
            return
        }
        if (card.preflightInProgress) return
        card.preflightInProgress = true
        fun ownsCard() = !activity.isDestroyed && !activity.isFinishing && inlineDownload === card
        val appCtx = activity.applicationContext
        activity.lifecycleScope.launch {
            try {
                LlamaEngine.awaitBackendProbed()
                if (!ownsCard()) return@launch
                val resolved = ModelInfo.findModelFor(modelId, LlamaEngine.getActiveBackend())
                if (resolved == null) {
                    if (!activity.isDestroyed && !activity.isFinishing) {
                        Toast.makeText(
                            activity,
                            R.string.model_retired_download_disabled,
                            Toast.LENGTH_SHORT
                        ).show()
                    }
                    return@launch
                }
                val spaceDecision = withContext(Dispatchers.IO) {
                    StoragePreflight.checkModelDownloadSpace(appCtx, resolved)
                }
                if (!ownsCard()) return@launch
                if (!spaceDecision.hasEnoughSpace) {
                    ChatDialogs.showInsufficientStorageDialog(activity, resolved.displayName, spaceDecision)
                    return@launch
                }
                withDownloadNotification { proceed ->
                    if (!proceed || !ownsCard()) return@withDownloadNotification
                    isDownloading = true
                    updateDownloadPrompt(
                        downloading = true,
                        fraction = 0f,
                        status = activity.getString(R.string.download_preparing),
                        paused = false
                    )
                    chatAdapter.setActiveDownload(card.id)
                    enableInput(false)
                    ModelDownloadService.start(activity, modelId)
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Download preflight failed for $modelId", e)
                if (ownsCard()) {
                    val msg = AppErrorFormatter.formatThrowable(
                        context = activity,
                        throwable = e,
                        fallbackRes = R.string.error_backend_preflight_failed,
                        includeDetail = false,
                    )
                    Toast.makeText(activity, msg, Toast.LENGTH_LONG).show()
                }
            } finally {
                card.preflightInProgress = false
            }
        }
    }

    /**
     * Mirrors the shared [ModelDownloadController] into the inline chat card.
     * Downloads started elsewhere (model manager) are ignored here because
     * [inlineDownload] is only set while a card exists.
     */
    fun observeDownloads() {
        activity.lifecycleScope.launch {
            ModelDownloadController.status.collect { status ->
                val card = inlineDownload ?: return@collect
                val modelId = card.modelId
                when (status) {
                    is ModelDownloadController.Status.Idle -> Unit
                    is ModelDownloadController.Status.Running -> {
                        if (status.modelId == modelId) {
                            if (!isDownloading) {
                                isDownloading = true
                                chatAdapter.setActiveDownload(card.id)
                            }
                            chatAdapter.updateDownloadProgress(
                                card.id,
                                status.fraction,
                                status.message
                            )
                        }
                    }
                    is ModelDownloadController.Status.Paused -> {
                        if (status.modelId == modelId) {
                            showPausedDownload(status.progress)
                            Toast.makeText(activity, R.string.download_paused, Toast.LENGTH_SHORT).show()
                        }
                    }
                    is ModelDownloadController.Status.Completed -> {
                        if (status.modelId == modelId) {
                            isDownloading = false
                            removeDownloadPrompt()
                            ModelDownloadController.acknowledge()
                            onDownloadCompleted(modelId)
                        }
                    }
                    is ModelDownloadController.Status.Failed -> {
                        if (status.modelId == modelId) {
                            isDownloading = false
                            updateDownloadPrompt(downloading = false)
                            Toast.makeText(
                                activity,
                                AppErrorFormatter.formatDownloadFailure(
                                    context = activity,
                                    error = status.error,
                                    fallbackMessage = status.message,
                                ),
                                Toast.LENGTH_LONG
                            ).show()
                            onRestorePendingDraft(false)
                            enableInput(true)
                            ModelDownloadController.acknowledge()
                        }
                    }
                    is ModelDownloadController.Status.Cancelled -> {
                        if (status.modelId == modelId) {
                            isDownloading = false
                            updateDownloadPrompt(downloading = false)
                            enableInput(true)
                            ModelDownloadController.acknowledge()
                        }
                    }
                    // Published on busyEvents only, never on status; present
                    // here so the when stays exhaustive.
                    is ModelDownloadController.Status.Busy -> Unit
                }
            }
        }
    }

    private fun showPausedDownload(progress: LlamaEngine.Companion.DownloadProgress) {
        isDownloading = false
        chatAdapter.clearActiveDownload()
        updateDownloadPrompt(
            downloading = true,
            paused = true,
            fraction = progress.fraction,
            status = progress.message
        )
    }

    private fun updateDownloadPrompt(
        downloading: Boolean,
        fraction: Float = 0f,
        status: String? = null,
        paused: Boolean = false
    ) {
        val card = inlineDownload ?: return
        val index = messages.indexOfFirst { it.id == card.id }
        if (index < 0) return
        val current = messages[index] as? ChatMessage.ModelDownloadPrompt ?: return
        messages[index] = current.copy(
            downloading = downloading,
            paused = paused,
            fraction = fraction,
            status = status
        )
        chatAdapter.submitList(messages.toList()) {
            scrollToBottom()
        }
    }

    companion object {
        private const val TAG = "InlineDownloadCoord"
    }
}
