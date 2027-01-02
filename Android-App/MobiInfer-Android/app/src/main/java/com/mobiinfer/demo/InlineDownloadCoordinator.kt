package com.mobiinfer.demo

import com.mobiinfer.demo.ui.home.ChatListUiPort

import android.util.Log
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Coordinates the inline model-download prompt card in the chat stream for
 * [MainActivity]: creating/updating/removing the card, storage & notification
 * preflight, and mirroring [ModelDownloadController.statuses] events.
 */
internal class InlineDownloadCoordinator(
    private val activity: AppCompatActivity,
    private val messages: MutableList<ChatMessage>,
    private val chatAdapter: ChatListUiPort,
    private val nextMessageId: () -> Long,
    private val removeMessage: (Long) -> Unit,
    private val scrollToBottom: () -> Unit,
    private val enableInput: (Boolean) -> Unit,
    private val withDownloadNotification: ((Boolean) -> Unit) -> Unit,
    private val onRestorePendingDraft: (clearImageRequest: Boolean) -> Unit,
    private val onDownloadCompleted: (model: ModelInfo) -> Unit,
    private val currentConversationToken: () -> Long = { 0L },
    private val onFocusInput: () -> Unit,
    private val selectedModelId: () -> String,
    private val confirmModelStorage: suspend () -> Boolean = { true },
) {
    private class InlineDownload(val id: Long, val model: ModelInfo) {
        val modelId: String get() = model.id
        var loadToken: Long = 0L
        var preflightInProgress = false
        var lastStatus: ModelDownloadController.Status? = null
    }

    private var inlineDownload: InlineDownload? = null
    private var stopDialog: AlertDialog? = null

    var isDownloading: Boolean = false
        private set

    val hasActiveCard: Boolean
        get() = inlineDownload != null

    val activeModelId: String?
        get() = inlineDownload?.modelId

    fun showDownloadPrompt(model: ModelInfo) {
        if (model.isLocal) return
        detach()
        val id = nextMessageId()
        val card = InlineDownload(id, model).apply { loadToken = currentConversationToken() }
        inlineDownload = card
        messages.add(ChatMessage.ModelDownloadPrompt(id = id, modelName = model.displayName))
        chatAdapter.submitList(messages.toList()) { scrollToBottom() }
        activity.lifecycleScope.launch {
            val snapshot = resumableProgress(card)
            if (inlineDownload !== card || card.loadToken != currentConversationToken() || isDownloading) return@launch
            when (ModelDownloadController.statusFor(model.id)) {
                is ModelDownloadController.Status.Running, is ModelDownloadController.Status.Completed -> Unit
                else -> snapshot?.let(::showPausedDownload)
            }
        }
    }

    fun removeDownloadPrompt() {
        stopDialog?.dismiss()
        stopDialog = null
        val card = inlineDownload ?: return
        inlineDownload = null
        chatAdapter.clearActiveDownload()
        removeMessage(card.id)
    }

    fun detach() {
        removeDownloadPrompt()
        isDownloading = false
    }

    fun onModelSelectionChanged(selectedModelId: String) {
        val card = inlineDownload ?: return
        if (card.modelId == selectedModelId) return
        detach()
        onRestorePendingDraft(true)
        enableInput(true)
    }

    fun onAction(prompt: ChatMessage.ModelDownloadPrompt, action: DownloadAction) {
        // A previous holder can still dispatch clicks while the next list is diffing.
        // Message IDs and even the selected model can match across conversations.
        if (inlineDownload?.id != prompt.id || inlineDownload?.loadToken != currentConversationToken() ||
            messages.none { it === prompt }
        ) return
        onModelSelectionChanged(selectedModelId())
        if (!hasActiveCard) return
        when (action) {
            DownloadAction.START -> startInlineDownload()
            DownloadAction.CANCEL -> {
                if (prompt.downloading) confirmDiscard(prompt) else cancelDownloadPrompt()
            }
            DownloadAction.PAUSE -> {
                val card = inlineDownload ?: return
                if (isDownloading && canStopRunningDownload(card.modelId)) {
                    ModelDownloadService.pause(activity, card.modelId)
                }
            }
        }
    }

    private fun confirmDiscard(prompt: ChatMessage.ModelDownloadPrompt) {
        val card = inlineDownload ?: return
        val modelId = card.modelId
        if (!prompt.paused && !canStopRunningDownload(modelId)) return
        stopDialog?.dismiss()
        stopDialog = DownloadStopDialog.confirmDiscard(
            activity,
            prompt.modelName,
            onDiscard = {
                if (inlineDownload === card && card.loadToken == currentConversationToken() &&
                    selectedModelId() == modelId &&
                    (!isDownloading || canStopRunningDownload(modelId)) &&
                    ModelDownloadService.discard(activity, modelId) && !isDownloading
                ) {
                    cancelDownloadPrompt()
                }
            },
        )
    }

    private fun canStopRunningDownload(modelId: String): Boolean =
        (ModelDownloadController.statusFor(modelId) as? ModelDownloadController.Status.Running)?.canStop == true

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
        if (card.preflightInProgress) return
        card.preflightInProgress = true
        fun ownsCard() = !activity.isDestroyed && !activity.isFinishing &&
            inlineDownload === card && card.loadToken == currentConversationToken() && selectedModelId() == modelId
        val appCtx = activity.applicationContext
        activity.lifecycleScope.launch {
            try {
                LlamaEngine.awaitBackendProbed()
                if (!ownsCard()) return@launch
                val backend = LlamaEngine.getActiveBackend()
                val resolved = ModelInfo.findModelFor(modelId, backend)
                if (resolved == null || !RuntimeModelCompatibility.sameWeights(card.model, resolved)) {
                    val reason = if (card.model.retired) R.string.model_retired_download_disabled
                        else card.model.currentCompatibility().notice() ?: R.string.model_activation_variant
                    Toast.makeText(activity, reason, Toast.LENGTH_LONG).show()
                    cancelDownloadPrompt()
                    return@launch
                }
                if (!resolved.checkActivation(activity)) {
                    cancelDownloadPrompt()
                    return@launch
                }
                if (attachToRunningDownload(card)) return@launch
                val modelExists = withContext(Dispatchers.IO) {
                    LlamaEngine.modelsExist(appCtx, resolved)
                }
                if (!ownsCard()) return@launch
                if (attachToRunningDownload(card)) return@launch
                if (modelExists) {
                    removeDownloadPrompt()
                    onDownloadCompleted(card.model)
                    return@launch
                }
                if (!confirmModelStorage() || !ownsCard()) return@launch
                val spaceDecision = withContext(Dispatchers.IO) {
                    StoragePreflight.checkModelDownloadSpace(appCtx, resolved)
                }
                if (!ownsCard()) return@launch
                if (attachToRunningDownload(card)) return@launch
                if (!spaceDecision.hasEnoughSpace) {
                    ChatDialogs.showInsufficientStorageDialog(activity, resolved.displayName, spaceDecision)
                    return@launch
                }
                withDownloadNotification { proceed ->
                    if (!proceed || !ownsCard()) return@withDownloadNotification
                    if (!resolved.checkActivation(activity)) {
                        cancelDownloadPrompt()
                        return@withDownloadNotification
                    }
                    if (attachToRunningDownload(card)) return@withDownloadNotification
                    if (ModelDownloadService.start(activity, modelId, backend)) {
                        showRunningDownload(card, 0f, activity.getString(R.string.download_preparing))
                    } else {
                        // No transfer to observe. Leave the paused card intact.
                        onRestorePendingDraft(false)
                        enableInput(true)
                    }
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

    private fun attachToRunningDownload(card: InlineDownload): Boolean {
        val status = ModelDownloadController.statusFor(card.modelId) as? ModelDownloadController.Status.Running
            ?: return false
        showRunningDownload(card, status.fraction, status.message, status.canStop)
        return true
    }

    private fun showRunningDownload(card: InlineDownload, fraction: Float, status: String?, canStop: Boolean = true) {
        card.lastStatus = null
        isDownloading = true
        chatAdapter.setActiveDownload(card.id)
        updateDownloadPrompt(downloading = true, fraction = fraction, status = status, canStop = canStop)
        enableInput(false)
    }

    /**
     * Mirrors the shared [ModelDownloadController] into the inline chat card.
     * A prompt alone does not subscribe to a transfer. The chat must start or
     * attach to the matching transfer through its download action.
     */
    fun observeDownloads() {
        activity.lifecycleScope.launch {
            ModelDownloadController.statuses.collect { statuses ->
                val card = inlineDownload ?: return@collect
                if (card.loadToken != currentConversationToken()) return@collect
                val selectedId = selectedModelId()
                if (card.modelId != selectedId) {
                    onModelSelectionChanged(selectedId)
                    return@collect
                }
                val modelId = card.modelId
                val status = statuses[modelId] ?: ModelDownloadController.Status.Idle
                val previousStatus = card.lastStatus
                if (previousStatus == status) return@collect
                card.lastStatus = status
                if (!isDownloading) {
                    if (previousStatus is ModelDownloadController.Status.Running &&
                        status is ModelDownloadController.Status.Completed
                    ) {
                        detach()
                        onRestorePendingDraft(false)
                        enableInput(true)
                    }
                    return@collect
                }
                when (status) {
                    is ModelDownloadController.Status.Idle -> Unit
                    is ModelDownloadController.Status.Running -> {
                        val wasStoppable = (previousStatus as? ModelDownloadController.Status.Running)?.canStop ?: true
                        if (status.canStop != wasStoppable) {
                            stopDialog?.dismiss()
                            updateDownloadPrompt(
                                downloading = true,
                                fraction = status.fraction,
                                status = status.message,
                                canStop = status.canStop,
                            )
                        }
                        chatAdapter.updateDownloadProgress(card.id, status.fraction, status.message)
                    }
                    is ModelDownloadController.Status.Paused -> {
                        if (status.resumeRejected) {
                            showPausedDownload(status.progress)
                            onRestorePendingDraft(false)
                            enableInput(true)
                            return@collect
                        }
                        val snapshot = resumableProgress(card)
                        if (inlineDownload !== card || card.loadToken != currentConversationToken() ||
                            ModelDownloadController.statusFor(modelId) != status
                        ) return@collect
                        if (snapshot == null) {
                            finishRunningDownload()
                        } else {
                            showPausedDownload(snapshot)
                            Toast.makeText(activity, R.string.download_paused, Toast.LENGTH_SHORT).show()
                        }
                    }
                    is ModelDownloadController.Status.Completed -> {
                        detach()
                        onDownloadCompleted(card.model)
                    }
                    is ModelDownloadController.Status.Failed -> {
                        finishRunningDownload()
                        if (!status.alreadyReported) {
                            Toast.makeText(
                                activity,
                                AppErrorFormatter.formatDownloadFailure(
                                    context = activity,
                                    error = status.error,
                                    fallbackMessage = status.message,
                                ),
                                Toast.LENGTH_LONG
                            ).show()
                        }
                        onRestorePendingDraft(false)
                    }
                    is ModelDownloadController.Status.Cancelled -> {
                        detach()
                        onRestorePendingDraft(true)
                        enableInput(true)
                    }
                }
            }
        }
    }

    private suspend fun resumableProgress(card: InlineDownload): LlamaEngine.Companion.DownloadProgress? =
        withContext(Dispatchers.IO) { LlamaEngine.partialDownloadProgress(activity.applicationContext, card.model) }

    private fun finishRunningDownload() {
        isDownloading = false
        chatAdapter.clearActiveDownload()
        updateDownloadPrompt(downloading = false)
        enableInput(true)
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
        paused: Boolean = false,
        canStop: Boolean = true,
    ) {
        val card = inlineDownload ?: return
        val index = messages.indexOfFirst { it.id == card.id }
        if (index < 0) return
        val current = messages[index] as? ChatMessage.ModelDownloadPrompt ?: return
        messages[index] = current.copy(
            downloading = downloading,
            paused = paused,
            fraction = fraction,
            status = status,
            canStop = canStop,
        )
        chatAdapter.submitList(messages.toList()) {
            scrollToBottom()
        }
    }

    companion object {
        private const val TAG = "InlineDownloadCoord"
    }
}
