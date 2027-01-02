package com.mobiinfer.demo

import android.content.Context.INPUT_METHOD_SERVICE
import android.util.Log
import android.view.View
import android.view.inputmethod.InputMethodManager
import android.widget.ListPopupWindow
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.google.android.material.textfield.TextInputEditText
import com.mobiinfer.demo.imagegen.ImageTool
import com.mobiinfer.demo.imagegen.SystemPrompts
import com.mobiinfer.demo.tools.AgentToolsCoordinator
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.math.roundToInt

/**
 * Coordinates lazy chat model loading, inline load-then-send flows, system
 * prompt building/staleness tracking, post-settings initialization, model
 * selector popup, and conversation history replay for [MainActivity].
 *
 * Scoped strictly to [activity]'s `lifecycleScope`.
 */
internal class ChatModelSessionCoordinator(
    private val activity: AppCompatActivity,
    private val historyReplay: ConversationReplay,
    private val hasNewDraft: () -> Boolean,
    private val etInput: TextInputEditText,
    private val messages: MutableList<ChatMessage>,
    private val chatAdapter: ChatAdapter,
    private val scrollAnchorController: ChatScrollAnchorController,
    private val documentAttachmentCoordinator: DocumentAttachmentCoordinator,
    private val agentToolsCoordinator: AgentToolsCoordinator,
    private val inlineDownloadCoordinatorIfReady: () -> InlineDownloadCoordinator?,
    private val chatMediaCoordinatorProvider: () -> ChatMediaCoordinator,
    private val chatMediaCoordinatorIfReady: () -> ChatMediaCoordinator?,
    private val imageToolCoordinatorProvider: () -> ImageToolCoordinator,
    private val isEngineInitialized: () -> Boolean,
    private val engineProvider: () -> LlamaEngine,
    private val isModelReady: () -> Boolean,
    private val setModelReady: (Boolean) -> Unit,
    private val pendingRestore: PendingRestoreState,
    private val awaitPostCallRelease: suspend () -> Unit,
    private val isActivityResumed: () -> Boolean,
    private val isNavigatingInternalActivity: () -> Boolean,
    private val isInlineDownloading: () -> Boolean,
    private val isQuietReloadActive: () -> Boolean,
    private val isGenerationActive: () -> Boolean,
    private val isBusy: () -> Boolean,
    private val currentConversationId: () -> String?,
    private val currentConversationLoadToken: () -> Long,
    private val contextRefreshJobProvider: () -> Job?,
    private val nextMessageId: () -> Long,
    private val onEnsureLiveEngineInstance: () -> Boolean,
    private val onClearAttachedDocument: () -> Unit,
    private val onCollapseAppBar: () -> Unit,
    private val onRestoreDraftText: (String) -> Unit,
    private val onEnableInput: (Boolean) -> Unit,
    private val onShowLoading: (Boolean) -> Unit,
    private val onToolbarModelSelected: () -> Unit,
    private val onUpdateUIForModelType: () -> Unit,
    private val onShowDownloadPrompt: (ModelInfo) -> Unit,
    private val onRemoveMessage: (Long) -> Unit,
    private val onPersistConversation: () -> Unit,
    private val onRestoreCurrentConversationHistory: () -> Boolean,
    private val onSendPrompt: (
        userMsg: String,
        userMessageAlreadyAdded: Boolean,
        attachedDoc: DocumentTextExtractor.ExtractedDocument?,
        promptOverride: String?,
    ) -> Unit,
    private val checkHexagonQuarantine: (Boolean) -> Unit = { settle ->
        HexagonQuarantineGate.requireReloadAllowed(settleQuiescentFatal = settle)
    },
) {
    var pendingPrompt: String? = null
    var pendingDocument: DocumentTextExtractor.ExtractedDocument? = null
    var pendingImageRequest: ImageRequest? = null
    var inlineSendJob: Job? = null
        private set

    @Volatile
    var isInlineModelLoad: Boolean = false

    @Volatile
    var isDefaultModelLoad: Boolean = false

    var lastSystemPromptHadImageTool: Boolean? = null
    var lastAgentToolsPromptFingerprint: String? = null

    private var hasAutoLoaded: Boolean = false
    private var activeModelSelectorPopup: ListPopupWindow? = null
    private var modelSelectorJob: Job? = null

    internal enum class ToolPromptReloadReason {
        NONE,
        IMAGE_TOOL_ONLY,
        AGENT_TOOLS,
    }

    companion object {
        private const val TAG = "MainActivity"

        @Volatile
        private var activeTemplateModelId: String? = null

        @Volatile
        private var activeTemplateKnowsTools: Boolean = false

        internal fun recordLoadedModelTemplateSupport(modelId: String?, templateKnowsTools: Boolean) {
            activeTemplateModelId = modelId
            activeTemplateKnowsTools = templateKnowsTools
        }

        internal fun currentLoadedTemplateKnowsTools(loadedModelId: String?): Boolean =
            loadedModelId == activeTemplateModelId && activeTemplateKnowsTools

        internal fun resolveRuntimeReloadPending(
            consumeReloadPending: Boolean,
            consume: () -> Boolean,
            peek: () -> Boolean,
        ): Boolean = if (consumeReloadPending) consume() else peek()

        internal fun resolveToolPromptReloadReason(
            includeToolPromptCheck: Boolean,
            appliedImageTool: Boolean?,
            currentImageTool: Boolean,
            appliedAgentFingerprint: String?,
            currentAgentFingerprint: String,
        ): ToolPromptReloadReason {
            if (!includeToolPromptCheck) return ToolPromptReloadReason.NONE
            val imageToolStale = appliedImageTool != null && appliedImageTool != currentImageTool
            val agentPromptStale = appliedAgentFingerprint != null && appliedAgentFingerprint != currentAgentFingerprint
            return when {
                agentPromptStale -> ToolPromptReloadReason.AGENT_TOOLS
                imageToolStale -> ToolPromptReloadReason.IMAGE_TOOL_ONLY
                else -> ToolPromptReloadReason.NONE
            }
        }

        internal fun isToolPromptStale(
            includeToolPromptCheck: Boolean,
            appliedImageTool: Boolean?,
            currentImageTool: Boolean,
            appliedAgentFingerprint: String?,
            currentAgentFingerprint: String,
        ): Boolean = resolveToolPromptReloadReason(
            includeToolPromptCheck = includeToolPromptCheck,
            appliedImageTool = appliedImageTool,
            currentImageTool = currentImageTool,
            appliedAgentFingerprint = appliedAgentFingerprint,
            currentAgentFingerprint = currentAgentFingerprint,
        ) != ToolPromptReloadReason.NONE
    }

    fun resetAppliedPromptFingerprints() {
        lastSystemPromptHadImageTool = null
        lastAgentToolsPromptFingerprint = null
    }

    fun clearPendingPromptAndImageRequest() {
        pendingPrompt = null
        pendingDocument = null
        pendingImageRequest = null
    }

    fun restorePendingDraft(clearImageRequest: Boolean) {
        if (hasNewDraft()) {
            // Do not mix a previous submission with new text or attachments.
            clearPendingPromptAndImageRequest()
            chatMediaCoordinatorIfReady()?.clearPendingMedia()
            return
        }
        pendingPrompt?.let(onRestoreDraftText)
        pendingPrompt = null
        pendingDocument?.let { doc ->
            documentAttachmentCoordinator.restoreAttachedDocument(doc)
        }
        pendingDocument = null
        if (clearImageRequest) {
            pendingImageRequest = null
        }
        chatMediaCoordinatorIfReady()?.restoreAndClearPendingMedia()
    }

    fun detachInlineSend() {
        val job = inlineSendJob
        val downloadCoordinator = inlineDownloadCoordinatorIfReady()
        val hasInlineCard = downloadCoordinator != null && downloadCoordinator.hasActiveCard
        if (job == null && !hasInlineCard) return
        if (job != null) {
            inlineSendJob = null
            job.cancel()
            isInlineModelLoad = false
            chatAdapter.clearActiveAiMessage()
        }
        downloadCoordinator?.detach()
        clearPendingPromptAndImageRequest()
        chatMediaCoordinatorIfReady()?.clearPendingMedia()
    }

    suspend fun applyChatSystemPrompt() {
        val appCtx = activity.applicationContext
        val engine = engineProvider()
        val toolEnabled = LlamaEngine.isImageToolEnabled(appCtx)
        if (agentToolsCoordinator.isAnyToolEnabled()) {
            agentToolsCoordinator.syncAndDiscoverEnabledMcpServers()
        }
        val template = engine.chatTemplate()
        val templateKnowsTools = SystemPrompts.templateSupportsTools(template)
        recordLoadedModelTemplateSupport(LlamaEngine.loadedModelId, templateKnowsTools)
        engine.setToolSchemas(
            if (templateKnowsTools) agentToolsCoordinator.composeToolSchemasJson(toolEnabled) else null,
        )
        DebugLogBridge.dump(
            "system-prompt",
            "templateKnowsTools=$templateKnowsTools toolEnabled=$toolEnabled " +
                "agentTools=${agentToolsCoordinator.isAnyToolEnabled()}\n--- template (head) ---\n" +
                template?.take(600)
        )
        engine.setSystemPrompt(chatSystemPrompt())
    }

    fun expectedChatSystemPrompt(): String {
        val ctx = activity.applicationContext
        val language = LocaleManager.currentLanguage(ctx)
        val activeRole = RolePresetStore.getActiveRole(ctx)
        val toolEnabled = LlamaEngine.isImageToolEnabled(ctx)
        val templateKnowsTools = currentLoadedTemplateKnowsTools(LlamaEngine.loadedModelId)
        val base = RolePresetStore.composeBaseSystemPrompt(
            roleSystemPrompt = activeRole?.systemPrompt,
            language = language,
            imageToolEnabled = toolEnabled,
            defaultWidth = LlamaEngine.getImageGenWidth(ctx),
            defaultHeight = LlamaEngine.getImageGenHeight(ctx),
            defaultSteps = LlamaEngine.getImageGenSteps(ctx),
            defaultCfg = LlamaEngine.getImageGenCfg(ctx),
            templateKnowsTools = templateKnowsTools,
        )
        return agentToolsCoordinator.composeSystemPrompt(base, language, toolEnabled)
    }

    fun chatSystemPrompt(): String {
        val ctx = activity.applicationContext
        val locale = LocaleManager.currentLanguage(ctx).tag
        val toolEnabled = LlamaEngine.isImageToolEnabled(ctx)
        val activeRole = RolePresetStore.getActiveRole(ctx)
        val roleTag = when {
            activeRole == null -> "none"
            activeRole.builtIn -> activeRole.id
            else -> "custom"
        }
        lastSystemPromptHadImageTool = toolEnabled
        lastAgentToolsPromptFingerprint = agentToolsCoordinator.promptFingerprint()
        val prompt = expectedChatSystemPrompt()
        DebugLogBridge.dump("system-prompt", prompt)
        CriticalLog.log(
            "chat",
            "system prompt built: locale=$locale role=$roleTag toolEnabled=$toolEnabled " +
                "agentTools=${agentToolsCoordinator.isAnyToolEnabled()} " +
                "hasToolSection=${prompt.contains(ImageTool.NAME)} " +
                "chars=${prompt.length}"
        )
        return prompt
    }

    fun showModelSelector(anchorView: View) {
        modelSelectorJob?.cancel()
        activeModelSelectorPopup?.dismiss()
        modelSelectorJob = activity.lifecycleScope.launch {
            try {
                LlamaEngine.awaitBackendProbed()
            } catch (error: IllegalStateException) {
                Log.w(TAG, "Using the fallback catalog for the model selector", error)
            }
            val backend = LlamaEngine.getActiveBackend()
            val resident = LlamaEngine.loadedModelInfo.takeIf { isEngineInitialized() && isModelReady() }
            val residentVision = resident != null && engineProvider().isVisionSupported
            val residentVideo = residentVision && engineProvider().isVideoUnderstandingSupported
            val context = activity.applicationContext
            val choices = withContext(Dispatchers.IO) {
                chatModelChoices(
                    // The same completeness check filters retired tiers and ranks the visible rows.
                    models = ModelInfo.availableModelsFor(backend) { true },
                    isInstalled = { LlamaEngine.modelsExist(context, it) },
                    hasDiskVision = { LlamaEngine.hasVisionSupport(context, it) },
                    residentModel = resident,
                    residentVision = residentVision,
                    residentVideo = residentVideo,
                )
            }
            if (!anchorView.isAttachedToWindow || !isActivityResumed() || activity.isFinishing) return@launch
            showModelChoices(anchorView, choices)
        }
    }

    private fun showModelChoices(anchorView: View, choices: List<ChatModelChoice>) {
        if (choices.isEmpty()) return
        val popup = ListPopupWindow(activity)
        popup.anchorView = anchorView
        val popupAdapter = ChatModelChoiceAdapter(activity, choices, LlamaEngine.getSelectedModel(activity).id)
        popup.setAdapter(popupAdapter)
        popup.isModal = true
        val density = anchorView.resources.displayMetrics.density
        val availableWidth = (anchorView.width - (24 * density).roundToInt()).coerceAtLeast(1)
        popup.width = minOf((480 * density).roundToInt(), availableWidth)
        popup.horizontalOffset = (anchorView.width - popup.width) / 2
        popup.setOnItemClickListener { _, _, position, _ ->
            popup.dismiss()
            val choice = popupAdapter.getItem(position)
            val model = choice.model
            if (!model.checkActivation(activity)) return@setOnItemClickListener
            if (model.id == LlamaEngine.getSelectedModel(activity).id) {
                LlamaEngine.confirmFallbackSelection(activity, model.id)
                return@setOnItemClickListener
            }
            if (isEngineInitialized()) {
                activity.lifecycleScope.launch { engineProvider().stopLocalApi() }
            }
            LlamaEngine.setSelectedModel(activity, model.id)
            onToolbarModelSelected()
            onUpdateUIForModelType()
            if (!choice.installed) {
                Toast.makeText(activity, R.string.model_not_downloaded_hint, Toast.LENGTH_SHORT).show()
            } else if (isModelReady() && LlamaEngine.loadedModelId != model.id) {
                Toast.makeText(
                    activity,
                    activity.getString(R.string.model_switched_lazy, model.displayName),
                    Toast.LENGTH_SHORT,
                ).show()
            }
        }
        activeModelSelectorPopup = popup
        popup.setOnDismissListener {
            if (activeModelSelectorPopup === popup) {
                activeModelSelectorPopup = null
            }
        }
        popup.show()
    }

    fun canReuseLoadedChatModel(
        selected: ModelInfo,
        includeToolPromptCheck: Boolean = true,
        consumeReloadPending: Boolean = true,
    ): Boolean {
        val appCtx = activity.applicationContext
        if (selected.currentCompatibility().selectedBackend == null) return false
        val reacquired = onEnsureLiveEngineInstance()
        val engineInitialized = isEngineInitialized()
        val engine = if (engineInitialized) engineProvider() else null
        val budgetReload = resolveRuntimeReloadPending(
            consumeReloadPending = consumeReloadPending,
            consume = { LlamaEngine.consumeRuntimeReloadPending(appCtx) },
            peek = { ModelPrefsStore.isRuntimeReloadPending(appCtx) },
        )
        val configStale = if (engine != null) {
            ServerFirstChatBridge.needsRuntimeConfigReload(
                isModelReady = isModelReady(),
                loadedContextSize = engine.getLoadedContextSize(),
                desiredContextSize = LlamaEngine.getContextSize(appCtx),
                loadedElasticResize = engine.getLoadedElasticResize(),
                desiredElasticResize = LlamaEngine.isElasticResizeEnabled(appCtx),
                loadedMemoryBudgetMb = engine.getLoadedMemoryBudgetMb(),
                desiredMemoryBudgetMb = LlamaEngine.getEffectiveMemoryBudgetMb(appCtx),
                loadedRequestedContextSize = engine.getLoadedRequestedContextSize(),
            )
        } else {
            false
        }
        val liveEngineReady = MainActivityLifecycleGuard.isLiveEngineReadyForSend(
            activityModelReady = isModelReady(),
            engineInitialized = engineInitialized,
            engineIsReady = engine != null && engine.isReady,
            engineState = engine?.state?.value,
        )
        val promptStaleForTool = isToolPromptStale(
            includeToolPromptCheck = includeToolPromptCheck,
            appliedImageTool = lastSystemPromptHadImageTool,
            currentImageTool = LlamaEngine.isImageToolEnabled(appCtx),
            appliedAgentFingerprint = lastAgentToolsPromptFingerprint,
            currentAgentFingerprint = agentToolsCoordinator.promptFingerprint(),
        )
        if (consumeReloadPending) {
            CriticalLog.log(
                "chat",
                "canReuseLoadedChatModel: isModelReady=${isModelReady()} liveReady=$liveEngineReady reacquired=$reacquired " +
                    "loaded=${LlamaEngine.loadedModelId} selected=${selected.id} pendingRestore=${pendingRestore.isPending} " +
                    "budgetReload=$budgetReload configStale=$configStale expectedTool=$lastSystemPromptHadImageTool"
            )
        }
        if (promptStaleForTool) {
            CriticalLog.log(
                "chat",
                "system prompt out of date (applied=$lastSystemPromptHadImageTool): reloading"
            )
        }
        // Pending conversation restore is handled in-place by sendPrompt() and
        // prepareFirstTurnContextBeforeImagePrefill() without unloading resident weights.
        if (!LlamaEngine.canReuseLoadedWeights(appCtx, selected)) return false
        return MainActivityLifecycleGuard.shouldReuseLoadedModel(
            activityModelReady = isModelReady(),
            engineInitialized = engineInitialized,
            engineIsReady = engine != null && engine.isReady,
            engineState = engine?.state?.value,
            reacquired = reacquired,
            engineLoadedModelId = LlamaEngine.loadedModelId,
            selectedModelId = selected.id,
            budgetReloadPending = budgetReload,
            configStale = configStale,
            promptStaleForTool = promptStaleForTool,
        )
    }

    fun loadDefaultModel(reloadResident: Boolean = false) {
        val ctx = activity.applicationContext
        val model = LlamaEngine.getSelectedModel(ctx)
        if (!model.checkActivation(activity)) return
        if ((model.isLocal || (!model.hasRemoteSources && !model.hasDirectUrls)) &&
            !LlamaEngine.modelsExist(ctx, model)
        ) {
            Toast.makeText(activity, R.string.local_import_unavailable, Toast.LENGTH_LONG).show()
            return
        }
        val ggufFile = File(LlamaEngine.modelPath(ctx, model))
        val mmprojPathStr = ModelStorage.mmprojPath(ctx, model)
        val mmprojFile = mmprojPathStr?.let { File(it) }

        val ggufMissing = !ggufFile.exists()
        val mmprojMissing = !model.isTextOnly && !model.mmprojOptionalForInference &&
            (mmprojFile == null || !mmprojFile.exists())

        if (!LlamaEngine.modelsExist(ctx)) {
            if (model.hasRemoteSources || model.hasDirectUrls) {
                ChatStreamErrorFormatter.showMissingModelDownloadPrompt(activity, ggufMissing, mmprojMissing)
            } else {
                Toast.makeText(activity, R.string.local_import_unavailable, Toast.LENGTH_LONG).show()
            }
            return
        }

        if (isDefaultModelLoad) return
        if (historyReplay.hasPersistableHistory()) pendingRestore.markPending()
        isDefaultModelLoad = true
        onShowLoading(true)
        activity.lifecycleScope.launch(Dispatchers.IO) {
            val engine = engineProvider()
            try {
                val refresh = withContext(Dispatchers.Main) {
                    awaitPostCallRelease()
                    contextRefreshJobProvider()
                }
                refresh?.join()
                model.requireCurrentSelection(ctx)
                checkHexagonQuarantine(true)
                if (reloadResident && engine.needsResidualAdapterReload()) {
                    engine.unloadModel()
                    checkHexagonQuarantine(true)
                } else if (reloadResident && engine.isReady) {
                    withContext(Dispatchers.Main) {
                        isDefaultModelLoad = false
                        onShowLoading(false)
                        onEnableInput(true)
                    }
                    return@launch
                } else if (engine.state.value is LlamaState.Error) {
                    runCatchingNonCancellation { engine.unloadModel() }
                    checkHexagonQuarantine(true)
                }
                val mmprojArg = LlamaEngine.resolveEffectiveMmprojPath(ctx, model)
                engine.loadModel(ggufFile.absolutePath, mmprojArg)
                applyChatSystemPrompt()
                withContext(Dispatchers.Main) {
                    isDefaultModelLoad = false
                    if (engine.isReady && !onRestoreCurrentConversationHistory() && !isBusy()) {
                        onEnableInput(true)
                    }
                }
            } catch (e: CancellationException) {
                withContext(NonCancellable + Dispatchers.Main) { isDefaultModelLoad = false }
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Error loading model", e)
                if (e !is ModelActivationException && e !is HexagonQuarantineGate.ReloadBlockedException) {
                    runCatchingNonCancellation { engine.unloadModel() }
                    engine.resetToInitialized()
                }
                hasAutoLoaded = false
                withContext(NonCancellable + Dispatchers.Main) {
                    isDefaultModelLoad = false
                    ChatStreamErrorFormatter.showChatModelLoadError(activity, e)
                }
            }
        }
    }

    fun beginModelFlow(
        userMsg: String,
        imageRequest: ImageRequest? = null,
        attachedDoc: DocumentTextExtractor.ExtractedDocument? = null,
    ) {
        if (isInlineDownloading() || isInlineModelLoad) {
            Toast.makeText(activity, R.string.toast_please_wait_model, Toast.LENGTH_SHORT).show()
            return
        }
        if (isGenerationActive()) {
            CriticalLog.log("chat", "beginModelFlow ignored: a stream is already active")
            return
        }
        val model = imageRequest?.model ?: LlamaEngine.getSelectedModel(activity.applicationContext)
        if (!model.checkActivation(activity)) return
        val installed = LlamaEngine.modelsExist(activity.applicationContext, model)
        if (model.isLocal && !installed) {
            Toast.makeText(activity, R.string.local_import_unavailable, Toast.LENGTH_LONG).show()
            return
        }
        onClearAttachedDocument()
        pendingPrompt = userMsg
        pendingDocument = attachedDoc
        pendingImageRequest = imageRequest
        chatMediaCoordinatorIfReady()?.clearPendingMedia()
        etInput.text = null
        etInput.clearFocus()
        (activity.getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager)
            .hideSoftInputFromWindow(etInput.windowToken, 0)
        onCollapseAppBar()

        if (!installed) {
            onShowDownloadPrompt(model)
        } else {
            loadModelThenSend()
        }
    }

    fun loadModelThenSend(
        modelId: String? = null,
        loadWeights: suspend (String, String?) -> Unit = { path, mmproj -> engineProvider().loadModel(path, mmproj) },
        preparePrompt: suspend () -> Unit = ::applyChatSystemPrompt,
        replayHistory: suspend (List<ChatHistoryTurn>) -> Unit = ::restoreHistoryTurns,
        downloaded: ModelInfo? = null,
    ): Job? {
        val appCtx = activity.applicationContext
        val pendingText = pendingPrompt
        val pendingDoc = pendingDocument
        val mediaCoordinator = chatMediaCoordinatorIfReady()
        val pendingImage = mediaCoordinator?.pendingImageSubmission
        val pendingVideo = mediaCoordinator?.pendingVideo
        if (pendingText == null && pendingImage == null && pendingVideo == null) return null
        if (isInlineModelLoad) return null
        val selectedForLoad = RuntimeModelCompatibility.resumeModel(
            LlamaEngine.getSelectedModel(appCtx), LlamaEngine.getActiveBackend(), modelId, downloaded,
        )
        if (selectedForLoad == null || (downloaded != null && hasNewDraft()) ||
            !selectedForLoad.checkActivation(activity)
        ) {
            if (selectedForLoad == null) Toast.makeText(activity, R.string.model_activation_variant, Toast.LENGTH_LONG).show()
            restorePendingDraft(clearImageRequest = true)
            if (!isBusy()) onEnableInput(true)
            return null
        }
        if (selectedForLoad.isImage && pendingText != null) {
            val request = pendingImageRequest
            clearPendingPromptAndImageRequest()
            imageToolCoordinatorProvider().beginImageGeneration(pendingText, request, selectedForLoad)
            return null
        }
        scrollAnchorController.resetForNewOutgoingTurn()
        isInlineModelLoad = true
        onEnableInput(false)
        (activity.getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager)
            .hideSoftInputFromWindow(etInput.windowToken, 0)

        val ggufFile = File(LlamaEngine.modelPath(appCtx, selectedForLoad))
        val mmprojFile = LlamaEngine.resolveEffectiveMmprojPath(appCtx, selectedForLoad)?.let { File(it) }
        val effectivePendingDoc = pendingDoc?.refitToContext(
            LlamaEngine.getContextSize(appCtx),
            LlamaEngine.getMaxContextSize(appCtx),
        )
        val pendingPromptOverride = if (pendingText != null && effectivePendingDoc != null) {
            DocumentTextExtractor.buildPrompt(
                effectivePendingDoc,
                pendingText,
                activity.getString(R.string.doc_default_question),
            )
        } else {
            null
        }
        val effectiveImageDoc = pendingImage?.attachedDoc?.refitToContext(
            LlamaEngine.getContextSize(appCtx),
            LlamaEngine.getMaxContextSize(appCtx),
        )
        val pendingImagePromptOverride = if (pendingImage != null && effectiveImageDoc != null) {
            DocumentTextExtractor.buildPrompt(
                effectiveImageDoc,
                pendingImage.prompt,
                activity.getString(R.string.doc_default_question),
            )
        } else {
            null
        }

        val token = currentConversationLoadToken()
        val sourceId = currentConversationId()
        val replayTarget = historyReplay.capture()
        if (replayTarget?.expectsHistory == true) pendingRestore.markPending()
        val refresh = contextRefreshJobProvider()
        val job = activity.lifecycleScope.launch(Dispatchers.IO, start = CoroutineStart.LAZY) {
            val self = coroutineContext[Job]
            val engine = engineProvider()
            fun ownsSend() = inlineSendJob === self && token == currentConversationLoadToken() &&
                sourceId == currentConversationId() && !activity.isDestroyed && !activity.isFinishing
            var placeholderId = -1L
            var imageMessageId: Long? = null
            var textMessageId: Long? = null
            try {
                val preparedImage = pendingImage?.let {
                    MediaAttachmentHelper.prepareImage(activity, it.uri, it.prompt)
                }

                withContext(Dispatchers.Main) {
                    awaitPostCallRelease()
                    if (!ownsSend()) throw CancellationException("Conversation changed")
                    when {
                        pendingImage != null && preparedImage != null -> {
                            imageMessageId = chatMediaCoordinatorProvider().addImageUserMessage(
                                uri = pendingImage.uri,
                                image = preparedImage,
                                persistUri = !pendingImage.fromShare,
                                attachedDoc = effectiveImageDoc,
                                promptOverride = pendingImagePromptOverride,
                            )
                        }
                        pendingText != null -> {
                            val id = nextMessageId()
                            textMessageId = id
                            messages.add(
                                ChatMessage.UserMessage(
                                    id = id,
                                    text = pendingText,
                                    // A checkpoint taken while loading must stay out of replay
                                    // even if the load fails and a retry gets a different ID.
                                    excludeFromHistory = true,
                                    documentName = effectivePendingDoc?.fileName,
                                    documentMeta = effectivePendingDoc?.let { documentAttachmentCoordinator.formatDocumentMeta(it) },
                                    promptText = pendingPromptOverride,
                                )
                            )
                        }
                    }
                    placeholderId = nextMessageId()
                    messages.add(
                        ChatMessage.AiMessage(
                            id = placeholderId,
                            text = "",
                            isGenerating = true,
                            isLoadingPlaceholder = true,
                        )
                    )
                    chatAdapter.setActiveAiMessage(placeholderId)
                    chatAdapter.submitList(messages.toList()) {
                        scrollAnchorController.scrollToBottom()
                    }
                }

                refresh?.join()
                coroutineContext.ensureActive()
                selectedForLoad.requireCurrentSelection(appCtx)
                checkHexagonQuarantine(true)

                if (isModelReady() ||
                    engine.state.value is LlamaState.ModelReady ||
                    engine.state.value is LlamaState.Error
                ) {
                    runCatchingNonCancellation { engine.unloadModel() }
                    setModelReady(false)
                    checkHexagonQuarantine(true)
                }
                val mmprojArg = mmprojFile?.takeIf { it.exists() }?.absolutePath
                loadWeights(ggufFile.absolutePath, mmprojArg)
                coroutineContext.ensureActive()
                preparePrompt()

                coroutineContext.ensureActive()
                withContext(Dispatchers.Main) {
                    if (!ownsSend()) return@withContext
                    if (replayTarget != null) {
                        restoreConversationHistory(replayTarget, imageMessageId ?: textMessageId, replayHistory)
                    }
                    if (!ownsSend()) return@withContext
                    isInlineModelLoad = false
                    chatAdapter.clearActiveAiMessage()
                    if (placeholderId >= 0) onRemoveMessage(placeholderId)
                    setModelReady(true)
                    onUpdateUIForModelType()
                    pendingPrompt = null
                    pendingDocument = null
                    chatMediaCoordinatorIfReady()?.clearPendingMedia()
                    if (pendingImage != null && preparedImage != null) {
                        val activeMedia = chatMediaCoordinatorProvider()
                        if (!engine.isVisionSupported) {
                            imageMessageId?.let { activeMedia.finishImagePrefill(it, accepted = false) }
                            onEnableInput(true)
                            Toast.makeText(
                                activity,
                                R.string.share_image_vision_unsupported_toast,
                                Toast.LENGTH_LONG,
                            ).show()
                        } else {
                            activeMedia.handleSelectedImage(
                                uri = pendingImage.uri,
                                prompt = pendingImage.prompt,
                                preparedImage = preparedImage,
                                userMessageId = imageMessageId,
                                persistUriPermission = !pendingImage.fromShare,
                                attachedDoc = effectiveImageDoc,
                                promptOverride = pendingImagePromptOverride,
                            )
                        }
                    } else if (pendingVideo != null) {
                        onEnableInput(true)
                        chatMediaCoordinatorProvider().prefillVideo(pendingVideo)
                    } else if (pendingText != null) {
                        // sendPrompt checkpoints the accepted turn synchronously on the UI thread.
                        val index = messages.indexOfFirst { it.id == textMessageId }
                        val user = messages.getOrNull(index) as? ChatMessage.UserMessage
                        if (user != null) messages[index] = user.copy(excludeFromHistory = false)
                        onEnableInput(true)
                        onSendPrompt(
                            pendingText,
                            true,
                            effectivePendingDoc,
                            pendingPromptOverride,
                        )
                    } else {
                        onEnableInput(true)
                    }
                }
            } catch (e: CancellationException) {
                withContext(NonCancellable + Dispatchers.Main.immediate) {
                    if (ownsSend()) {
                        chatAdapter.clearActiveAiMessage()
                        if (placeholderId >= 0) onRemoveMessage(placeholderId)
                        imageMessageId?.let { onRemoveMessage(it) }
                        textMessageId?.let { onRemoveMessage(it) }
                        restorePendingDraft(clearImageRequest = true)
                        onPersistConversation()
                        isInlineModelLoad = false
                        onEnableInput(true)
                    }
                }
                throw e
            } catch (e: Exception) {
                coroutineContext.ensureActive()
                Log.e(TAG, "Inline model load failed", e)
                if (e !is ModelActivationException && e !is HexagonQuarantineGate.ReloadBlockedException) {
                    runCatchingNonCancellation { engine.unloadModel() }
                }
                withContext(NonCancellable + Dispatchers.Main) {
                    if (!ownsSend()) return@withContext
                    isInlineModelLoad = false
                    chatAdapter.clearActiveAiMessage()
                    if (placeholderId >= 0) onRemoveMessage(placeholderId)
                    imageMessageId?.let { onRemoveMessage(it) }
                    textMessageId?.let { onRemoveMessage(it) }
                    if (e !is ModelActivationException && e !is HexagonQuarantineGate.ReloadBlockedException) {
                        runCatchingNonCancellation { engine.resetToInitialized() }
                        setModelReady(false)
                    }
                    restorePendingDraft(clearImageRequest = false)
                    onEnableInput(true)
                    ChatStreamErrorFormatter.showChatModelLoadError(activity, e)
                }
            } finally {
                withContext(NonCancellable + Dispatchers.Main.immediate) {
                    if (inlineSendJob === self) {
                        inlineSendJob = null
                        isInlineModelLoad = false
                    }
                }
            }
        }
        inlineSendJob = job
        val task = if (pendingVideo != null) GenerationForegroundServicePolicy.Task.VIDEO
            else GenerationForegroundServicePolicy.Task.CHAT
        GenerationForegroundService.track(activity, task, job)
        job.start()
        return job
    }

    suspend fun restoreHistoryForCurrentConversation() {
        withContext(Dispatchers.Main.immediate) {
            historyReplay.capture()?.let { restoreConversationHistory(it) }
        }
    }

    suspend fun restoreConversationHistory(
        target: ConversationReplay.Target,
        pendingUserId: Long? = null,
        replayHistory: suspend (List<ChatHistoryTurn>) -> Unit = ::restoreHistoryTurns,
    ) {
        // Replay from the authoritative in-memory timeline so newly appended Omni
        // turns cannot race with asynchronous ConversationStore.writeScope saves,
        // while keeping the pending outgoing prompt excluded by message ID.
        val excludeIds = pendingUserId?.let(::setOf) ?: emptySet()
        val generation = pendingRestore.generation
        historyReplay.restoreFromMemory(target, excludeIds) { turns ->
            if (turns.isNotEmpty()) replayHistory(turns)
        }
        check(pendingRestore.clearIfGenerationMatches(generation)) {
            "Conversation history changed during model-load replay"
        }
    }

    private suspend fun restoreHistoryTurns(turns: List<ChatHistoryTurn>) {
        val engine = engineProvider()
        check(engine.isReady) { "Cannot replay history before the model is ready" }
        engine.restoreConversation(turns)
        CriticalLog.log("chat", "history replayed: ${turns.size} turns")
    }

    fun prepareChatAfterSettingsLoad(): Boolean {
        if (!isActivityResumed() || isNavigatingInternalActivity() || isInlineModelLoad ||
            isQuietReloadActive() || isDefaultModelLoad ||
            !isEngineInitialized() ||
            !engineProvider().claimSettingsChatSetup()
        ) return false

        val target = historyReplay.capture()
        if (target != null) pendingRestore.markPending()
        isInlineModelLoad = true
        activity.lifecycleScope.launch {
            var setupFailed = false
            try {
                contextRefreshJobProvider()?.join()
                applyChatSystemPrompt()
                if (target != null) restoreConversationHistory(target)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Failed to initialize chat after loading from Settings", e)
                if (target != null && historyReplay.isCurrent(target)) {
                    // Settings may have replaced a working engine with an empty one.
                    // Even a previously synchronized chat now needs a replay before reuse.
                    setupFailed = true
                }
                ChatStreamErrorFormatter.showChatModelLoadError(activity, e)
            } finally {
                withContext(NonCancellable + Dispatchers.Main) {
                    isInlineModelLoad = false
                    val ready = isEngineInitialized() && engineProvider().isReady
                    if (ready && (setupFailed || !onRestoreCurrentConversationHistory()) && !isBusy()) {
                        onEnableInput(true)
                    }
                }
            }
        }
        return true
    }

    fun onDestroy() {
        detachInlineSend()
        modelSelectorJob?.cancel()
        activeModelSelectorPopup?.dismiss()
        activeModelSelectorPopup = null
    }
}
