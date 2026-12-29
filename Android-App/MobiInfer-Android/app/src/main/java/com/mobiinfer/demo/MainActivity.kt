package com.mobiinfer.demo

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.res.Configuration
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.text.Editable
import android.text.TextWatcher
import android.util.Log
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.view.inputmethod.InputMethodManager
import android.widget.ImageButton
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding
import androidx.drawerlayout.widget.DrawerLayout
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.lifecycleScope
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.appbar.AppBarLayout
import com.google.android.material.button.MaterialButton
import com.google.android.material.progressindicator.CircularProgressIndicator
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.google.android.material.textfield.TextInputEditText
import com.mobiinfer.demo.tools.AgentToolsCoordinator
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : AppCompatActivity() {

    private lateinit var recyclerChat: RecyclerView
    private lateinit var chatAdapter: ChatAdapter
    private lateinit var etInput: TextInputEditText
    private lateinit var btnSend: ImageButton
    private lateinit var btnImage: ImageButton
    private lateinit var btnDocument: ImageButton
    private lateinit var btnThink: MaterialButton
    private lateinit var layoutDocumentAttachment: View
    private lateinit var tvDocumentName: TextView
    private lateinit var tvDocumentMeta: TextView
    private lateinit var btnExpandDocumentContext: MaterialButton
    private lateinit var progressDocumentExtract: LinearProgressIndicator
    private lateinit var btnRemoveDocument: ImageButton
    private lateinit var layoutImageAttachment: View
    private lateinit var ivStagedImageThumb: ImageView
    private lateinit var progressStagedImage: CircularProgressIndicator
    private lateinit var tvStagedImageName: TextView
    private lateinit var tvStagedImageMeta: TextView
    private lateinit var btnRemoveImage: ImageButton
    private lateinit var btnModelManager: ImageButton
    private lateinit var btnModelSelect: ImageButton
    private lateinit var cardInputBar: View
    private lateinit var appBarLayout: AppBarLayout
    private lateinit var tvTitle: TextView
    private lateinit var tvTitleModel: TextView
    private lateinit var loadingOverlay: View
    private lateinit var tvLoadingText: TextView
    private lateinit var localApiStatusCapsule: LocalApiStatusCapsule
    private lateinit var imageApiStatusCapsule: ImageApiStatusCapsule
    private lateinit var drawerLayout: DrawerLayout
    private lateinit var recyclerConversations: RecyclerView

    private val conversationDrawerController: ConversationDrawerAndPersistenceController by lazy {
        ConversationDrawerAndPersistenceController(
            activity = this,
            drawerLayout = drawerLayout,
            recyclerConversations = recyclerConversations,
            messages = messages,
            currentConversationId = { currentConversationId },
            currentConversationLoadToken = { conversationLoadToken },
            isLoadingConversation = { isLoadingConversation },
            advanceMessageIdCounter = { next -> messageIdCounter = maxOf(messageIdCounter, next) },
            onOpenConversation = { id -> openConversation(id, restoreContext = true) },
            onConfirmDeleteConversations = ::confirmDeleteConversations,
        )
    }

    private var currentConversationId: String? = null
    private var conversationLoadJob: Job? = null
    private var exportConversationJob: Job? = null
    private var conversationLoadToken = 0L
    private var isLoadingConversation = false
    private val imagesCompletedDuringLoad = mutableListOf<ImageToolCoordinator.CompletedDraw>()
    // Set when the UI is showing a conversation whose history still needs to be
    // pushed into the engine (cold start, model reload, or conversation switch).
    private var pendingRestore = false
    private val scrollAnchorController = ChatScrollAnchorController(
        recyclerViewProvider = { if (::recyclerChat.isInitialized) recyclerChat else null },
        chatAdapterProvider = { chatAdapter },
        isHostAlive = { !isDestroyed && !isFinishing },
    )

    private lateinit var engine: LlamaEngine
    private var contextRefreshJob: Job? = null

    private var isModelReady = false
    /** Single source of truth for the model currently resident in [LlamaEngine]. */
    private val loadedModelId: String?
        get() = LlamaEngine.loadedModelId

    private var onDownloadNotificationReady: ((Boolean) -> Unit)? = null
    private val downloadNotificationPrompt = DownloadNotificationPrompt(this) { proceed ->
        val callback = onDownloadNotificationReady
        onDownloadNotificationReady = null
        callback?.invoke(proceed)
    }
    private var messageIdCounter = 1L
    private val messages = mutableListOf<ChatMessage>()

    // A blank draft has no messages file. Loading and a lazy model switch can
    // both hide the current conversation's history without starting a draft.
    private fun restorableConversationId(): String? = currentConversationId?.takeIf {
        ConversationStore.isValidConversationId(it) &&
            (isLoadingConversation || conversationDrawerController.hasPersistableHistory())
    }

    private val localeSync = LocaleSyncDelegate { activity ->
        // Store the active conversation ID in a process-local atomic slot rather
        // than an Intent extra because MainActivity is exported.
        pendingLocaleRestoreConversationId.set(
            restorableConversationId()
        )
        Intent(activity, MainActivity::class.java)
    }
    private var engineStateObserverJob: Job? = null
    private var localApiCapsuleObserverJob: Job? = null
    private var imageApiCapsuleObserverJob: Job? = null
    private var isActivityResumed = false
    private var isTopResumed = true
    private var navigatingInternalActivity = false

    // Returning from "install unknown apps" must resume the install even if the
    // activity was recreated while the user was in Settings.
    private val installPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { otaUpdateCoordinator.retryPendingInstall() }

    private val otaUpdateCoordinator: OtaUpdateCoordinator by lazy {
        OtaUpdateCoordinator(
            activity = this,
            isBusy = ::isBusy,
            launchInstallPermission = { intent -> installPermissionLauncher.launch(intent) },
        )
    }

    private val deviceCompatibilityNotices: DeviceCompatibilityNoticeController by lazy {
        DeviceCompatibilityNoticeController(activity = this)
    }

    private val inlineDownloadCoordinatorDelegate: Lazy<InlineDownloadCoordinator> = lazy {
        InlineDownloadCoordinator(
            activity = this,
            messages = messages,
            chatAdapter = chatAdapter,
            nextMessageId = { messageIdCounter++ },
            removeMessage = ::removeMessage,
            scrollToBottom = ::scrollToBottom,
            enableInput = ::enableInput,
            withDownloadNotification = ::withDownloadNotification,
            onRestorePendingDraft = { clearImageRequest ->
                modelSessionCoordinator.restorePendingDraft(clearImageRequest)
            },
            onDownloadCompleted = { model -> modelSessionCoordinator.loadModelThenSend(model.id, downloaded = model) },
            currentConversationToken = { conversationLoadToken },
            onFocusInput = { etInput.requestFocus() },
            selectedModelId = { LlamaEngine.getSelectedModel(applicationContext).id },
        )
    }
    internal val inlineDownloadCoordinator: InlineDownloadCoordinator by inlineDownloadCoordinatorDelegate
    private val isInlineDownloading: Boolean
        get() = inlineDownloadCoordinatorDelegate.isInitialized() && inlineDownloadCoordinator.isDownloading

    private val crashReportCoordinator: CrashReportCoordinator by lazy {
        CrashReportCoordinator(activity = this)
    }

    private val chatExportCoordinator: ChatExportCoordinator by lazy {
        ChatExportCoordinator(this)
    }

    private val contextCompactionCoordinatorDelegate: Lazy<ContextCompactionCoordinator> = lazy {
        ContextCompactionCoordinator(
            activity = this,
            isBusy = { isBusy() || isVideoProcessingActive() },
            isChatModelReady = {
                !isImageMode() &&
                    ::engine.isInitialized &&
                    modelSessionCoordinator.canReuseLoadedChatModel(
                        selected = LlamaEngine.getSelectedModel(applicationContext),
                        includeToolPromptCheck = false,
                        consumeReloadPending = false,
                    )
            },
            isEngineReady = { ::engine.isInitialized && engine.isReady },
            engineProvider = { engine },
            agentToolsCoordinator = agentToolsCoordinator,
            currentConversationId = { currentConversationId },
            currentConversationLoadToken = { conversationLoadToken },
            currentConversationMessages = { conversationDrawerController.currentConversationMessages() },
            expectedChatSystemPrompt = ::expectedChatSystemPrompt,
            chatSystemPrompt = ::chatSystemPrompt,
            onClearPendingRestore = { pendingRestore = false },
            onEnableInput = ::enableInput,
        )
    }
    private val contextCompactionCoordinator: ContextCompactionCoordinator by contextCompactionCoordinatorDelegate

    private fun isContextCompacting(): Boolean =
        contextCompactionCoordinatorDelegate.isInitialized() && contextCompactionCoordinator.isCompacting

    private fun resetManualCompactionState(cancelInFlight: Boolean = false) {
        if (contextCompactionCoordinatorDelegate.isInitialized()) {
            if (cancelInFlight) contextCompactionCoordinator.cancel()
            contextCompactionCoordinator.resetSessionState()
        }
    }

    private val createReplyDocument = registerForActivityResult(
        ActivityResultContracts.CreateDocument(ReplyFileExport.MIME)
    ) { uri -> replyFileCoordinator.onDocumentChosen(uri) }

    private val replyFileCoordinator: ReplyFileCoordinator by lazy {
        ReplyFileCoordinator(
            activity = this,
            save = ViewModelProvider(this)[PendingReplySave::class.java],
            launchDocument = { name -> createReplyDocument.launch(name) },
            currentConversation = { currentConversationId },
            loadToken = { conversationLoadToken },
            messages = messages,
        )
    }

    private val rolePresetSheetControllerDelegate: Lazy<RolePresetSheetController> = lazy {
        RolePresetSheetController(
            activity = this,
            onActiveRoleChanged = ::handleActiveRoleChanged,
        )
    }
    private val rolePresetSheetController: RolePresetSheetController by rolePresetSheetControllerDelegate

    private val agentToolsCoordinatorDelegate = lazy {
        AgentToolsCoordinator(
            activity = this,
            engineProvider = { if (::engine.isInitialized) engine else null },
        )
    }
    private val agentToolsCoordinator: AgentToolsCoordinator by agentToolsCoordinatorDelegate

    private val documentAttachmentCoordinator: DocumentAttachmentCoordinator by lazy {
        DocumentAttachmentCoordinator(
            activity = this,
            layoutDocumentAttachment = layoutDocumentAttachment,
            tvDocumentName = tvDocumentName,
            tvDocumentMeta = tvDocumentMeta,
            btnExpandDocumentContext = btnExpandDocumentContext,
            progressDocumentExtract = progressDocumentExtract,
            loadedVisionSupportOverride = {
                val selected = LlamaEngine.getSelectedModel(applicationContext)
                when {
                    selected.isImage || selected.isTts -> false
                    isModelReady && LlamaEngine.hasLoadedWeights(selected) && ::engine.isInitialized ->
                        engine.isVisionSupported
                    else -> null
                }
            },
            isVideoSupported = {
                val selected = LlamaEngine.getSelectedModel(applicationContext)
                if (isModelReady && LlamaEngine.hasLoadedWeights(selected) && ::engine.isInitialized) {
                    selected.supportsVideo && engine.isVideoUnderstandingSupported
                } else {
                    selected.supportsVideo
                }
            },
            onRouteToMedia = { uri -> chatMediaCoordinator.handleSelectedMedia(uri) },
            onStateChanged = ::refreshSendButtonState,
        )
    }

    private val imageAttachmentCoordinator: ImageAttachmentCoordinator by lazy {
        ImageAttachmentCoordinator(
            activity = this,
            layoutImageAttachment = layoutImageAttachment,
            ivStagedImageThumb = ivStagedImageThumb,
            progressStagedImage = progressStagedImage,
            tvStagedImageName = tvStagedImageName,
            tvStagedImageMeta = tvStagedImageMeta,
            onStateChanged = ::refreshSendButtonState,
        )
    }

    private val shareIntentCoordinator: ShareIntentCoordinator by lazy {
        ShareIntentCoordinator(
            activity = this,
            drawerLayout = drawerLayout,
            etInput = etInput,
            isBusyForShare = {
                isGenerationActive() ||
                    isContextCompacting() ||
                    isImagePrefillingActive() ||
                    isVideoProcessingActive() ||
                    isDocumentExtracting() ||
                    isImageStaging() ||
                    isLoadingConversation ||
                    isInlineModelLoadActive() ||
                    isInlineDownloading
            },
            isImageMode = ::isImageMode,
            isSelectedModelVisionAvailable = { isSelectedModelVisionAvailable() },
            onSharedDocument = { uri -> documentAttachmentCoordinator.handleSelectedDocument(uri) },
            onSharedImage = { uri ->
                triggerVisionPrewarmIfEligible("share_image_staged")
                imageAttachmentCoordinator.stageImage(uri, fromShare = true)
            },
        )
    }

    private val imageStackCoordinator: ImageStackLifecycleCoordinator by lazy {
        ImageStackLifecycleCoordinator(
            activity = this,
            isImageJobActive = ::isImageJobActive,
            createLoadProgressUi = { id, isCurrent -> imageToolCoordinator.createImageProgressUi(id, isCurrent = isCurrent) },
            updateAiStatus = ::updateAiStatus,
            showInsufficientStorageDialog = { modelName, decision ->
                ChatDialogs.showInsufficientStorageDialog(this, modelName, decision)
            },
            isDownloadNotificationBusy = { onDownloadNotificationReady != null },
            withDownloadNotification = { onReady -> withDownloadNotification(onReady) },
            isChatModelReady = { isModelReady },
            onChatModelUnloadedForImage = {
                isModelReady = false
            },
            llamaEngineProvider = { engine },
        )
    }

    private val imageToolCoordinatorDelegate = lazy {
        ImageToolCoordinator(
            activity = this,
            imageStackCoordinator = imageStackCoordinator,
            messages = messages,
            chatAdapter = chatAdapter,
            nextMessageId = { messageIdCounter++ },
            currentConversationId = { currentConversationId },
            currentConversationLoadToken = { conversationLoadToken },
            isEngineInitialized = { ::engine.isInitialized },
            engineProvider = { engine },
            isModelReady = { isModelReady },
            setModelReady = { isModelReady = it },
            isPendingRestore = { pendingRestore },
            setPendingRestore = { pendingRestore = it },
            isInlineBusy = { isInlineDownloading || isInlineModelLoadActive() },
            isReseedBusy = {
                isBusy() || isInlineDownloading || isVideoProcessingActive() || isDocumentExtracting() ||
                    DualStackArbitrator.isLlmActive
            },
            contextRefreshJobProvider = { contextRefreshJob },
            generationJobProvider = { promptExecutionCoordinatorIfReady()?.generationJob },
            setGenerationJob = { promptExecutionCoordinator.generationJob = it },
            onPrepareComposerForImageDraw = {
                etInput.text = null
                etInput.clearFocus()
                (getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager)
                    .hideSoftInputFromWindow(etInput.windowToken, 0)
                collapseAppBar()
                scrollAnchorController.resetForNewOutgoingTurn()
            },
            onBeginModelFlow = { prompt, requestOverride ->
                beginModelFlow(prompt, requestOverride)
            },
            onCancelActiveGeneration = ::cancelActiveGeneration,
            onEnableInput = ::enableInput,
            onScrollToBottom = { scrollToBottom() },
            onSubmitMessages = ::submitMessages,
            onSetAiText = ::setAiText,
            onAppendAiText = ::appendAiText,
            onUpdateAiStatus = ::updateAiStatus,
            onPersistConversation = ::persistCurrentConversation,
            onPersistConversationThen = ::persistCurrentConversationThen,
            onRefreshConversationList = ::refreshConversationList,
            onApplyChatSystemPrompt = ::applyChatSystemPrompt,
            onRestoreHistoryForCurrentConversation = ::restoreHistoryForCurrentConversation,
            onFormatStreamError = ::formatStreamErrorMessage,
            onImageStackIdle = {
                if (!isDestroyed && !isFinishing && !isBusy() && !isLoadingConversation && !etInput.isEnabled) {
                    enableInput(true)
                }
            },
        )
    }
    private val imageToolCoordinator: ImageToolCoordinator by imageToolCoordinatorDelegate

    private val chatMediaCoordinatorDelegate: Lazy<ChatMediaCoordinator> = lazy {
        ChatMediaCoordinator(
            activity = this,
            etInput = etInput,
            messages = messages,
            chatAdapter = chatAdapter,
            nextMessageId = { messageIdCounter++ },
            engineProvider = { engine },
            imageAttachmentCoordinatorProvider = { imageAttachmentCoordinator },
            documentAttachmentCoordinatorProvider = { documentAttachmentCoordinator },
            isSelectedModelVisionAvailable = ::isSelectedModelVisionAvailable,
            canReuseLoadedChatModel = ::canReuseLoadedChatModel,
            isInlineBusy = { isInlineDownloading || isInlineModelLoadActive() },
            isGenerationActive = ::isGenerationActive,
            onClearStagedImage = ::clearStagedImage,
            onTriggerVisionPrewarm = ::triggerVisionPrewarmIfEligible,
            onClearPendingTextAndImageRequest = {
                if (modelSessionCoordinatorDelegate.isInitialized()) {
                    modelSessionCoordinator.clearPendingPromptAndImageRequest()
                }
            },
            onShowDownloadPrompt = ::showDownloadPrompt,
            onLoadModelThenSend = { loadModelThenSend() },
            onEnableInput = ::enableInput,
            onRefreshSendButtonState = ::refreshSendButtonState,
            onScrollToBottom = { scrollToBottom() },
            onPersistConversation = ::persistCurrentConversation,
            onPrepareFirstTurnContextIfNeeded = ::prepareFirstTurnContextBeforeImagePrefill,
            onSendPrompt = { userMsg, userMessageAlreadyAdded, attachedDoc, promptOverride ->
                sendPrompt(
                    userMsg = userMsg,
                    userMessageAlreadyAdded = userMessageAlreadyAdded,
                    attachedDoc = attachedDoc,
                    promptOverride = promptOverride,
                )
            },
        )
    }
    private val chatMediaCoordinator: ChatMediaCoordinator by chatMediaCoordinatorDelegate

    private val promptExecutionCoordinatorDelegate: Lazy<ChatPromptExecutionCoordinator> = lazy {
        ChatPromptExecutionCoordinator(
            activity = this,
            etInput = etInput,
            messages = messages,
            chatAdapter = chatAdapter,
            scrollAnchorController = scrollAnchorController,
            conversationDrawerController = conversationDrawerController,
            documentAttachmentCoordinator = documentAttachmentCoordinator,
            agentToolsCoordinator = agentToolsCoordinator,
            imageToolCoordinatorProvider = { imageToolCoordinator },
            chatMediaCoordinatorIfReady = {
                if (chatMediaCoordinatorDelegate.isInitialized()) chatMediaCoordinator else null
            },
            isEngineInitialized = { ::engine.isInitialized },
            engineProvider = { engine },
            nextMessageId = { messageIdCounter++ },
            contextRefreshJobProvider = { contextRefreshJob },
            isPendingRestore = { pendingRestore },
            onClearPendingRestore = { pendingRestore = false },
            isImageMode = ::isImageMode,
            isH3VideoMode = ::isH3VideoMode,
            isBusy = ::isBusy,
            onEnableInput = ::enableInput,
            onRefreshSendButtonState = ::refreshSendButtonState,
            onCollapseAppBar = ::collapseAppBar,
            onPersistConversation = ::persistCurrentConversation,
            onPersistDuringStreaming = ::persistDuringStreaming,
            onRefreshConversationList = ::refreshConversationList,
            onEnsureLiveEngineInstance = ::ensureLiveEngineInstance,
            onModelNotReadyReset = {
                isModelReady = false
                if (modelSessionCoordinatorDelegate.isInitialized()) {
                    modelSessionCoordinator.lastSystemPromptHadImageTool = null
                }
            },
            expectedChatSystemPrompt = ::expectedChatSystemPrompt,
            chatSystemPrompt = ::chatSystemPrompt,
            onFormatStreamError = ::formatStreamErrorMessage,
        )
    }
    private val promptExecutionCoordinator: ChatPromptExecutionCoordinator by promptExecutionCoordinatorDelegate
    private fun promptExecutionCoordinatorIfReady(): ChatPromptExecutionCoordinator? =
        if (promptExecutionCoordinatorDelegate.isInitialized()) promptExecutionCoordinator else null

    private val modelSessionCoordinatorDelegate: Lazy<ChatModelSessionCoordinator> = lazy {
        ChatModelSessionCoordinator(
            activity = this,
            historyReplay = conversationDrawerController.historyReplay,
            hasNewDraft = {
                MainActivityLifecycleGuard.hasNewDraft(
                    text = etInput.text,
                    imageStaged = currentImageStage() !is ImageAttachmentStage.Empty,
                    documentAttached = hasAttachedDocument(),
                    documentExtracting = isDocumentExtracting(),
                )
            },
            etInput = etInput,
            messages = messages,
            chatAdapter = chatAdapter,
            scrollAnchorController = scrollAnchorController,
            documentAttachmentCoordinator = documentAttachmentCoordinator,
            agentToolsCoordinator = agentToolsCoordinator,
            inlineDownloadCoordinatorIfReady = {
                if (inlineDownloadCoordinatorDelegate.isInitialized()) inlineDownloadCoordinator else null
            },
            chatMediaCoordinatorProvider = { chatMediaCoordinator },
            chatMediaCoordinatorIfReady = {
                if (chatMediaCoordinatorDelegate.isInitialized()) chatMediaCoordinator else null
            },
            imageToolCoordinatorProvider = { imageToolCoordinator },
            isEngineInitialized = { ::engine.isInitialized },
            engineProvider = { engine },
            isModelReady = { isModelReady },
            setModelReady = { isModelReady = it },
            isPendingRestore = { pendingRestore },
            setPendingRestore = { pendingRestore = it },
            isActivityResumed = { isActivityResumed },
            isNavigatingInternalActivity = { navigatingInternalActivity },
            isInlineDownloading = { isInlineDownloading },
            isQuietReloadActive = ::isQuietReloadActive,
            isGenerationActive = ::isGenerationActive,
            isBusy = ::isBusy,
            currentConversationId = { currentConversationId },
            currentConversationLoadToken = { conversationLoadToken },
            contextRefreshJobProvider = { contextRefreshJob },
            nextMessageId = { messageIdCounter++ },
            onEnsureLiveEngineInstance = ::ensureLiveEngineInstance,
            onClearAttachedDocument = ::clearAttachedDocument,
            onCollapseAppBar = ::collapseAppBar,
            onEnableInput = ::enableInput,
            onShowLoading = { show -> showLoading(show) },
            onToolbarModelSelected = {
                syncSelectedModelUi()
                if (inlineDownloadCoordinatorDelegate.isInitialized()) {
                    inlineDownloadCoordinator.onModelSelectionChanged(LlamaEngine.getSelectedModel(applicationContext).id)
                }
                // Switching back to the resident model emits no new ModelReady.
                restorePendingConversationIfReady()
            },
            onUpdateUIForModelType = ::updateUIForModelType,
            onShowDownloadPrompt = ::showDownloadPrompt,
            onRemoveMessage = ::removeMessage,
            onRestoreCurrentConversationHistory = ::restoreCurrentConversationHistory,
            onSendPrompt = { userMsg, userMessageAlreadyAdded, attachedDoc, promptOverride ->
                sendPrompt(
                    userMsg = userMsg,
                    userMessageAlreadyAdded = userMessageAlreadyAdded,
                    attachedDoc = attachedDoc,
                    promptOverride = promptOverride,
                )
            },
        )
    }
    internal val modelSessionCoordinator: ChatModelSessionCoordinator by modelSessionCoordinatorDelegate

    private fun isGenerationActive(): Boolean =
        promptExecutionCoordinatorDelegate.isInitialized() && promptExecutionCoordinator.isGenerating

    private fun isInlineModelLoadActive(): Boolean =
        modelSessionCoordinatorDelegate.isInitialized() && modelSessionCoordinator.isInlineModelLoad

    private fun isDefaultModelLoadActive(): Boolean =
        modelSessionCoordinatorDelegate.isInitialized() && modelSessionCoordinator.isDefaultModelLoad

    private fun isImageJobActive(): Boolean =
        imageToolCoordinatorDelegate.isInitialized() && imageToolCoordinator.isActive

    private fun isQuietReloadActive(): Boolean =
        imageToolCoordinatorDelegate.isInitialized() && imageToolCoordinator.isQuietReload

    private fun isImagePrefillingActive(): Boolean =
        chatMediaCoordinatorDelegate.isInitialized() && chatMediaCoordinator.isPrefillingImage

    private fun isVideoProcessingActive(): Boolean =
        chatMediaCoordinatorDelegate.isInitialized() && chatMediaCoordinator.isProcessingVideo

    private fun isDocumentExtracting(): Boolean =
        ::layoutDocumentAttachment.isInitialized && documentAttachmentCoordinator.isExtractingDocument

    private fun hasAttachedDocument(): Boolean =
        ::layoutDocumentAttachment.isInitialized && documentAttachmentCoordinator.attachedDocument != null

    private fun clearAttachedDocument() {
        if (::layoutDocumentAttachment.isInitialized) {
            documentAttachmentCoordinator.clearAttachedDocument()
        }
    }

    private fun isImageStaging(): Boolean =
        ::layoutImageAttachment.isInitialized && imageAttachmentCoordinator.isLoading

    private fun currentImageStage(): ImageAttachmentStage =
        if (::layoutImageAttachment.isInitialized) {
            imageAttachmentCoordinator.stage
        } else {
            ImageAttachmentStage.Empty
        }

    private fun clearStagedImage() {
        if (::layoutImageAttachment.isInitialized) {
            imageAttachmentCoordinator.clearStagedImage()
        }
    }

    private fun clearStagedImageIfIncompatible(
        visionAvailable: Boolean,
        imageMode: Boolean = isImageMode(),
    ) {
        if (::layoutImageAttachment.isInitialized) {
            imageAttachmentCoordinator.clearIfIncompatibleModel(visionAvailable, imageMode)
        }
    }

    private fun cancelActiveImagePrefill() {
        if (chatMediaCoordinatorDelegate.isInitialized()) {
            chatMediaCoordinator.cancelActiveImagePrefill()
        }
    }

    override fun onConfigurationChanged(newConfig: android.content.res.Configuration) {
        super.onConfigurationChanged(newConfig)
        if (localeSync.onConfigurationChanged(this)) return
        updateWindowOrientation(newConfig)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        activeInstanceCount++
        localeSync.onCreate(this)
        // Reconcile any pending cold-start locale recreation BEFORE consuming
        // one-shot incoming ACTION_SEND intents so shared payloads are preserved.
        if (localeSync.recreateIfColdStartPending(this, preserveIncomingIntent = savedInstanceState == null)) {
            return
        }

        // Roll an outdated stored selection forward to the shipped default
        // (MiniCPM). Must run before anything reads getSelectedModel().
        LlamaEngine.applyDefaultModelIfNeeded(applicationContext)

        // If the selected model is a TTS model, redirect to TtsActivity immediately.
        // The chat interface is only meaningful for LLM/VLM models.
        if (shouldRedirectToTts()) {
            if (ShareIntentParser.extractRawSnapshot(intent) != null) {
                ShareIntentParser.consumeShareIntent(intent)
                Toast.makeText(
                    this,
                    R.string.share_tts_mode_unsupported_toast,
                    Toast.LENGTH_LONG
                ).show()
            }
            startActivity(Intent(this, TtsActivity::class.java))
            finish()
            return
        }

        setContentView(R.layout.activity_main)
        lifecycleScope.launch {
            (application as MiniCPMApplication).isInBackground.collect { inBackground ->
                if (inBackground && navigatingInternalActivity) requestGenerationStop()
            }
        }
        updateWindowOrientation(resources.configuration)
        findViewById<AdaptiveColumnLayout>(R.id.main_column).maxWidthDp = 640

        // Edge-to-edge: pad the root content for status/nav bars and the IME
        // so the bottom input bar follows the soft keyboard up. Without this,
        // targetSdk=35+ draws content behind the IME and the input bar gets
        // covered.
        WindowCompat.setDecorFitsSystemWindows(window, false)
        val rootContent = findViewById<View>(android.R.id.content)
        ViewCompat.setOnApplyWindowInsetsListener(rootContent) { v, insets ->
            val sysBars = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
            )
            val ime = insets.getInsets(WindowInsetsCompat.Type.ime())
            v.updatePadding(
                left = sysBars.left,
                top = sysBars.top,
                right = sysBars.right,
                bottom = maxOf(sysBars.bottom, ime.bottom)
            )
            insets
        }

        LlamaEngine.migrateLegacyLayoutIfNeeded(applicationContext)

        initViews()
        syncSelectedModelUi()
        setupRecyclerView()
        lifecycleScope.launch {
            ImageToolCoordinator.detachedResults.collect { draw ->
                if (currentConversationId != draw.conversationId || isFinishing || isDestroyed) return@collect
                if (isLoadingConversation) {
                    imagesCompletedDuringLoad.add(draw)
                } else if (addCompletedImage(draw)) {
                    submitMessages(scrollToEnd = false)
                }
            }
        }

        val restoredConversation = (
            savedInstanceState?.getString(STATE_CURRENT_CONVERSATION)
                ?: pendingLocaleRestoreConversationId.getAndSet(null)
            )?.takeIf { ConversationStore.isValidConversationId(it) }
        if (restoredConversation != null) {
            // Activity recreation (rotation / trusted locale restart / process restore): keep the chat.
            openConversation(restoredConversation, restoreContext = true)
        } else {
            // Fresh launch: always begin a new conversation.  It stays a draft
            // (not in the history list) until the user actually sends something.
            openFreshDraft()
        }

        lifecycleScope.launch {
            HtpLifecycleDefenseManager.thermalUnloadEvents.collect {
                if (isDestroyed || isFinishing) return@collect
                handleForegroundThermalUnload()
            }
        }
        setupClickListeners()
        initEngine()

        if (savedInstanceState == null) {
            handleIncomingShareIntent(intent)
        }

        // Silent once-a-day check; the manual entry is in the drawer footer.
        otaUpdateCoordinator.checkForUpdates(manual = false)

        // If the previous process run ended abnormally, ask for explicit consent
        // before uploading the sanitized crash/diagnostic log.
        crashReportCoordinator.checkAndPromptOnLaunch()

        deviceCompatibilityNotices.maybeShowNotices()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIncomingShareIntent(intent)
    }

    private fun handleIncomingShareIntent(incoming: Intent?) {
        shareIntentCoordinator.handleIncomingShareIntent(incoming)
    }

    private fun initViews() {
        recyclerChat = findViewById(R.id.recycler_chat)
        findViewById<TextView>(R.id.tv_version).text =
            getString(R.string.version_label, UpdateChecker.installedVersionName(this))
        etInput = findViewById(R.id.et_input)
        btnSend = findViewById(R.id.btn_send)
        btnImage = findViewById(R.id.btn_image)
        btnDocument = findViewById(R.id.btn_document)
        btnThink = findViewById(R.id.btn_think)
        layoutDocumentAttachment = findViewById(R.id.layout_document_attachment)
        tvDocumentName = findViewById(R.id.tv_document_name)
        tvDocumentMeta = findViewById(R.id.tv_document_meta)
        btnExpandDocumentContext = findViewById(R.id.btn_expand_document_context)
        progressDocumentExtract = findViewById(R.id.progress_document_extract)
        btnRemoveDocument = findViewById(R.id.btn_remove_document)
        layoutImageAttachment = findViewById(R.id.layout_image_attachment)
        ivStagedImageThumb = findViewById(R.id.iv_staged_image_thumb)
        progressStagedImage = findViewById(R.id.progress_staged_image)
        tvStagedImageName = findViewById(R.id.tv_staged_image_name)
        tvStagedImageMeta = findViewById(R.id.tv_staged_image_meta)
        btnRemoveImage = findViewById(R.id.btn_remove_image)
        btnModelManager = findViewById(R.id.btn_model_manager)
        btnModelSelect = findViewById(R.id.btn_model_select)
        cardInputBar = findViewById(R.id.card_input_bar)
        appBarLayout = findViewById(R.id.appBarLayout)
        tvTitle = findViewById(R.id.tv_title)
        tvTitleModel = findViewById(R.id.tv_title_model)
        syncSelectedModelUi()
        loadingOverlay = findViewById(R.id.loading_overlay)
        tvLoadingText = findViewById(R.id.tv_loading_text)
        localApiStatusCapsule = LocalApiStatusCapsule(
            activity = this,
            container = findViewById(R.id.layout_local_api_capsule),
            triggerView = findViewById(R.id.layout_local_api_capsule_trigger),
            dotView = findViewById(R.id.view_local_api_capsule_dot),
            workingProgress = findViewById(R.id.pb_local_api_capsule_working),
            labelView = findViewById(R.id.tv_local_api_capsule_label),
            copyButton = findViewById(R.id.btn_local_api_capsule_copy),
            stopButton = findViewById(R.id.btn_local_api_capsule_stop),
            engineProvider = { if (::engine.isInitialized) engine else null },
        )
        imageApiStatusCapsule = ImageApiStatusCapsule(
            activity = this,
            container = findViewById(R.id.layout_image_api_capsule),
            triggerView = findViewById(R.id.layout_image_api_capsule_trigger),
            dotView = findViewById(R.id.view_image_api_capsule_dot),
            workingProgress = findViewById(R.id.pb_image_api_capsule_working),
            labelView = findViewById(R.id.tv_image_api_capsule_label),
            copyButton = findViewById(R.id.btn_image_api_capsule_copy),
            stopButton = findViewById(R.id.btn_image_api_capsule_stop),
        )
        imageApiCapsuleObserverJob?.cancel()
        imageApiCapsuleObserverJob = lifecycleScope.launch {
            ImageLocalApiController.runningInfoFlow.collect { info ->
                if (::imageApiStatusCapsule.isInitialized) {
                    imageApiStatusCapsule.render(info)
                }
            }
        }
        lifecycleScope.launch {
            DualStackArbitrator.activeStackFlow.collect { stack ->
                if (stack == DualStackArbitrator.ActiveStack.IDLE &&
                    !isBusy() &&
                    !isLoadingConversation
                ) {
                    val restoring = isActivityResumed && restorePendingConversationIfReady()
                    if (!restoring && !etInput.isEnabled) {
                        enableInput(true)
                    }
                }
            }
        }
        drawerLayout = findViewById(R.id.drawer_layout)
        recyclerConversations = findViewById(R.id.recycler_conversations)
        rolePresetSheetController.bindDrawerViews(
            icon = findViewById(R.id.iv_drawer_role_icon),
            badge = findViewById(R.id.tv_drawer_active_role),
        )
    }

    private fun showLoading(show: Boolean, textRes: Int = R.string.status_loading) {
        if (show) {
            tvLoadingText.setText(textRes)
            loadingOverlay.visibility = View.VISIBLE
        } else {
            loadingOverlay.visibility = View.GONE
        }
    }

    private fun setupRecyclerView() {
        chatAdapter = ChatAdapter(
            markwon = MarkdownRenderer.create(this),
            streamingMarkwon = MarkdownRenderer.createStreaming(this),
            onStreamingRender = ::followStreamingIfAtBottom,
        )
        lifecycleScope.launch {
            combine(
                LlamaEngine.backendProbedFlow,
                LlamaEngine.htpLoadRejectedFlow,
                LlamaEngine.htpProbeCrashedFallbackFlow,
            ) { probed, _, _ -> probed }.collect { probed ->
                val index = chatAdapter.currentList.indexOfFirst { it is ChatMessage.WelcomeCard }
                if (index >= 0) chatAdapter.notifyItemChanged(index)
                if (probed) {
                    deviceCompatibilityNotices.maybeShowNotices()
                }
            }
        }
        chatAdapter.setOnStopClick {
            requestGenerationStop()
            // A draw is not part of the llama stream: without this the stop
            // button left the image job running for its full minute.
            cancelImageJob()
        }
        chatAdapter.setOnImageClick { path -> ImageViewer.show(this, path) }
        chatAdapter.setOnImageLongClick { path -> ImageViewer.saveToGallery(this, path) }
        chatAdapter.imageReseedAction = { item -> imageToolCoordinator.imageReseedAction(item) }
        chatAdapter.onReplyFile = { anchor, row -> replyFileCoordinator.show(anchor, row) }
        chatAdapter.setOnCopyResponse { response ->
            val message = try {
                val clipboard = checkNotNull(getSystemService(ClipboardManager::class.java))
                clipboard.setPrimaryClip(ClipData.newPlainText(getString(R.string.copy_response), response))
                R.string.response_copied
            } catch (_: RuntimeException) {
                R.string.response_copy_failed
            }
            Toast.makeText(this, message, Toast.LENGTH_SHORT).show()
        }
        chatAdapter.setOnImageErrorClick { message ->
            val clipboard = getSystemService(ClipboardManager::class.java)
            clipboard?.setPrimaryClip(ClipData.newPlainText("MobiInfer image error", message))
            Toast.makeText(this, R.string.image_error_copied, Toast.LENGTH_SHORT).show()
        }
        chatAdapter.setOnDownloadAction { prompt, action ->
            inlineDownloadCoordinator.onAction(prompt, action)
        }
        chatAdapter.setOnSuggestionClick { suggestion ->
            if (isVideoProcessingActive()) {
                Toast.makeText(this, R.string.toast_wait_video, Toast.LENGTH_SHORT).show()
            } else {
                etInput.setText(suggestion)
                handleUserInput()
            }
        }
        chatAdapter.setOnSuggestionImageClick {
            when {
                isBusy() -> explainBusy()
                isVideoProcessingActive() ->
                    Toast.makeText(this, R.string.toast_wait_video, Toast.LENGTH_SHORT).show()
                else -> {
                    // Pick the image first; the model is loaded only after the
                    // user has chosen a file (see ChatMediaCoordinator.handleSelectedMedia()).
                    chatMediaCoordinator.pendingSuggestionImagePrompt = getString(R.string.suggestion_2)
                    triggerVisionPrewarmIfEligible("suggestion_picker_open")
                    getMedia.launch(arrayOf("image/*"))
                }
            }
        }

        // Prevent focused selectable TextViews inside chat bubbles from hijacking
        // RecyclerView scroll position via bringPointIntoView() during token updates.
        recyclerChat.layoutManager = object : LinearLayoutManager(this) {
            override fun requestChildRectangleOnScreen(
                parent: RecyclerView,
                child: View,
                rect: android.graphics.Rect,
                immediate: Boolean,
                focusedChildVisible: Boolean,
            ): Boolean = false

            override fun requestChildRectangleOnScreen(
                parent: RecyclerView,
                child: View,
                rect: android.graphics.Rect,
                immediate: Boolean,
            ): Boolean = false
        }
        recyclerChat.adapter = chatAdapter
        (recyclerChat.itemAnimator as? androidx.recyclerview.widget.SimpleItemAnimator)?.supportsChangeAnimations = false
        scrollAnchorController.attachScrollListener(recyclerChat)

        cardInputBar.viewTreeObserver.addOnGlobalLayoutListener {
            recyclerChat.setPadding(
                recyclerChat.paddingLeft,
                recyclerChat.paddingTop,
                recyclerChat.paddingRight,
                cardInputBar.height
            )
        }

        setupConversationDrawer()
    }

    // -------------------------------------------------------- conversation drawer

    private fun setupConversationDrawer() = conversationDrawerController.setup()

    private fun refreshConversationList() = conversationDrawerController.refreshList()

    private fun requestGenerationStop(job: Job? = promptExecutionCoordinatorIfReady()?.generationJob) {
        promptExecutionCoordinatorIfReady()?.requestGenerationStop(job)
    }

    private fun cancelActiveGeneration() {
        promptExecutionCoordinatorIfReady()?.cancelActiveGeneration()
    }

    private fun detachInlineSend() {
        if (modelSessionCoordinatorDelegate.isInitialized()) {
            modelSessionCoordinator.detachInlineSend()
        }
    }

    private fun cancelImageJob() {
        if (imageToolCoordinatorDelegate.isInitialized()) {
            imageToolCoordinator.cancelImageJob()
            // A tool continuation has no active text reply, but can still own this holder.
            if (promptExecutionCoordinatorIfReady()?.activeReplyMessageId == null) {
                chatAdapter.clearActiveAiMessage()
            }
        }
    }

    private fun showConversationStorageError() = conversationDrawerController.showStorageError()

    /** Opens [id] and optionally restores its messages into the model context. */
    private fun openConversation(
        id: String,
        restoreContext: Boolean,
        isFreshDraft: Boolean = false
    ) {
        // Switching conversations must abort the in-flight generation; otherwise
        // it keeps running against a cleared message list (wasted compute, and
        // the new chat's input stays disabled until it finishes). The draw goes
        // with it: its result would otherwise land in the new conversation.
        cancelBottomSettleAnchor()
        detachInlineSend()
        cancelActiveGeneration()
        cancelActiveImagePrefill()
        cancelImageJob()
        resetManualCompactionState(cancelInFlight = true)
        conversationLoadJob?.cancel()
        val loadToken = ++conversationLoadToken
        // The selection is global, but leaving an image conversation for a chat
        // one leaves the multi-GB image stack resident with nothing to use it.
        // Drop it when the model that is selected now is not the loaded one.
        if (imageStackCoordinator.loadedImageModelId != null &&
            imageStackCoordinator.loadedImageModelId != LlamaEngine.getSelectedModel(applicationContext).id
        ) {
            imageStackCoordinator.releaseImageEngine()
        }
        if (!isLoadingConversation) {
            persistCurrentConversation()
        }
        conversationDrawerController.forgetHiddenHistory()
        currentConversationId = id
        imagesCompletedDuringLoad.clear()
        if (chatMediaCoordinatorDelegate.isInitialized()) {
            chatMediaCoordinator.clearPrefillState()
        }
        clearAttachedDocument()
        clearStagedImage()

        val appCtx = applicationContext
        if (isFreshDraft) {
            isLoadingConversation = false
            messages.clear()
            val selectedModel = LlamaEngine.getSelectedModel(appCtx)
            messages.add(
                ChatMessage.WelcomeCard(
                    isTextOnly = !isSelectedModelVisionAvailable(selectedModel),
                    isImageMode = selectedModel.isImage && isImageMode(),
                    isH3Video = selectedModel.isH3Video,
                )
            )
            messageIdCounter = 1L
            chatAdapter.submitList(messages.toList())
            // Cancellation can return before a native turn finishes writing its state.
            // Keep the reset pending until the resident model is ready again.
            val state = if (::engine.isInitialized) engine.state.value else null
            pendingRestore = state is LlamaState.ModelReady ||
                state is LlamaState.PrefillingImage ||
                state is LlamaState.ProcessingUserPrompt ||
                state is LlamaState.Generating ||
                state is LlamaState.ProcessingSystemPrompt
            if (pendingRestore && state !is LlamaState.ModelReady) {
                enableInput(false)
            } else if (!restorePendingConversationIfReady() && !isBusy()) {
                enableInput(true)
            }
            conversationLoadJob = lifecycleScope.launch {
                val list = withContext(ConversationStore.ioDispatcher) {
                    ConversationStore.list(appCtx)
                }
                if (loadToken != conversationLoadToken || isDestroyed || isFinishing) return@launch
                conversationDrawerController.submitList(list, currentConversationId)
                // A short-lived busy state may be conflated by the state observer.
                restorePendingConversationIfReady()
            }
            return
        }

        isLoadingConversation = true
        pendingRestore = false
        messages.clear()
        chatAdapter.submitList(emptyList())
        enableInput(false)
        conversationLoadJob = lifecycleScope.launch {
            val (loaded, list, selectionSaved) = withContext(ConversationStore.ioDispatcher) {
                val msgs = ConversationStore.loadForDisplay(appCtx, id)
                val saved = msgs != null && runCatchingNonCancellation { ConversationStore.setCurrentId(appCtx, id) }.isSuccess
                Triple(msgs, ConversationStore.list(appCtx), saved)
            }
            if (loadToken != conversationLoadToken || isDestroyed || isFinishing) return@launch
            if (!selectionSaved) showConversationStorageError()
            if (loaded == null) {
                // Stay in loading mode until the draft takes ownership. Never
                // checkpoint an empty or partial view over the damaged file.
                startNewConversation()
                return@launch
            }
            isLoadingConversation = false
            messages.clear()
            val selectedModel = LlamaEngine.getSelectedModel(appCtx)
            if (loaded.rows.isEmpty()) {
                messages.add(
                    ChatMessage.WelcomeCard(
                        isTextOnly = !isSelectedModelVisionAvailable(selectedModel),
                        isImageMode = selectedModel.isImage && isImageMode(),
                        isH3Video = selectedModel.isH3Video,
                    )
                )
            }
            messages.addAll(loaded.rows)
            messageIdCounter = (loaded.rows.maxOfOrNull { it.id } ?: 0L) + 1L
            conversationDrawerController.historyReplay.rememberLoaded(loaded)
            imagesCompletedDuringLoad.forEach { addCompletedImage(it) }
            imagesCompletedDuringLoad.clear()
            chatAdapter.submitList(messages.toList())
            conversationDrawerController.submitList(list, currentConversationId)

            pendingRestore = restoreContext
            if (!restorePendingConversationIfReady() && !isBusy()) {
                enableInput(true)
            }
        }
    }

    private fun addCompletedImage(draw: ImageToolCoordinator.CompletedDraw): Boolean =
        conversationDrawerController.addCompletedImage(draw.result, draw.beforeAiId)

    private fun persistCurrentConversationThen(afterwards: () -> Unit) =
        conversationDrawerController.persistCurrentThen(afterwards)

    private fun persistCurrentConversation() = conversationDrawerController.persistCurrent()

    private fun persistDuringStreaming() = conversationDrawerController.persistDuringStreaming()

    private fun restorePendingConversationIfReady(): Boolean {
        if (!pendingRestore || isGenerationActive() || !::engine.isInitialized ||
            !MainActivityLifecycleGuard.shouldRunObserverContextSync(
                engineIsReady = engine.isReady,
                engineLoadedModelId = loadedModelId,
                selectedModelId = LlamaEngine.getSelectedModel(applicationContext).id,
                isInlineModelLoad = isInlineModelLoadActive(),
                isQuietReload = isQuietReloadActive(),
                isDefaultModelLoad = isDefaultModelLoadActive(),
                navigatingInternalActivity = navigatingInternalActivity,
                settingsChatSetupPending = engine.hasPendingSettingsChatSetup,
            )
        ) return false
        restoreCurrentConversationHistory()
        return true
    }

    private fun restoreCurrentConversationHistory() {
        val replay = conversationDrawerController.historyReplay
        val target = replay.capture() ?: return
        pendingRestore = false
        resetManualCompactionState()
        if (!::engine.isInitialized) return
        val prev = contextRefreshJob
        enableInput(false)
        contextRefreshJob = lifecycleScope.launch(Dispatchers.Main) {
            val selfJob = coroutineContext[Job]
            try {
                prev?.join()
                if (!engine.isReady) {
                    if (replay.isCurrent(target)) pendingRestore = true
                    return@launch
                }
                replay.restore(target) { turns ->
                    val toolEnabled = LlamaEngine.isImageToolEnabled(applicationContext)
                    if (agentToolsCoordinator.isAnyToolEnabled()) {
                        agentToolsCoordinator.syncAndDiscoverEnabledMcpServers()
                    }
                    val toolSchemas = agentToolsCoordinator.composeToolSchemasJson(toolEnabled)
                    if (turns.isEmpty()) {
                        // A draft or an all-excluded history still needs to discard the old session.
                        engine.resetContextWithSystemPrompt(chatSystemPrompt(), toolEnabled, toolSchemas)
                    } else {
                        engine.resetAndRestoreConversation(
                            turns = turns,
                            systemPrompt = chatSystemPrompt(),
                            toolEnabled = toolEnabled,
                            toolSchemasOverride = toolSchemas,
                        )
                    }
                }
                refreshConversationList()
            } catch (e: CancellationException) {
                throw e
            } catch (e: DualStackBusyException) {
                Log.i(TAG, "Deferring conversation history restore while image stack is busy: ${e.message}")
                if (replay.isCurrent(target)) pendingRestore = true
            } catch (e: Exception) {
                Log.e(TAG, "Failed to restore conversation history", e)
                if (replay.isCurrent(target)) {
                    pendingRestore = true
                    if (e is java.io.IOException) showConversationStorageError()
                    else ChatStreamErrorFormatter.showChatModelLoadError(this@MainActivity, e)
                }
            } finally {
                withContext(NonCancellable + Dispatchers.Main) {
                    if (contextRefreshJob === selfJob) {
                        contextRefreshJob = null
                        if (engine.isReady && !isBusy()) {
                            enableInput(true)
                        }
                    }
                }
            }
        }
    }

    // The fresh-draft path owns the engine reset, including after the last deletion.
    private fun openFreshDraft() {
        openConversation(ConversationStore.newDraftId(), restoreContext = false, isFreshDraft = true)
    }

    private fun startNewConversation() {
        openFreshDraft()
        drawerLayout.closeDrawers()
    }

    private suspend fun prepareFirstTurnContextBeforeImagePrefill() {
        val pendingRefresh = withContext(Dispatchers.Main) { contextRefreshJob }
        pendingRefresh?.join()
        if (!::engine.isInitialized || !engine.isReady) return
        val (isFirstUserTurn, wasPendingRestore) = withContext(Dispatchers.Main) {
            conversationDrawerController.historyReplay.isFirstUserTurn(pendingRestore) to pendingRestore
        }
        val needsReset = ChatPromptExecutionCoordinator.shouldResetContextBeforeFirstTurn(
            isFirstUserTurn = isFirstUserTurn,
            resetStatsForTextOnlyTurn = true,
            appliedSystemPrompt = engine.appliedSystemPrompt,
            expectedSystemPrompt = expectedChatSystemPrompt(),
            hasCommittedTurns = engine.hasCommittedConversationTurns,
            pendingRestore = wasPendingRestore,
        )
        if (!needsReset) return
        val toolEnabled = LlamaEngine.isImageToolEnabled(applicationContext)
        if (agentToolsCoordinator.isAnyToolEnabled()) {
            agentToolsCoordinator.syncAndDiscoverEnabledMcpServers()
        }
        val toolSchemas = agentToolsCoordinator.composeToolSchemasJson(toolEnabled)
        engine.resetContextWithSystemPrompt(chatSystemPrompt(), toolEnabled, toolSchemas)
        withContext(Dispatchers.Main) { pendingRestore = false }
    }

    private fun clearEngineContext() {
        if (!::engine.isInitialized) return
        if (engine.state.value !is LlamaState.ModelReady ||
            !MainActivityLifecycleGuard.shouldRunObserverContextSync(
                engineIsReady = engine.isReady,
                engineLoadedModelId = loadedModelId,
                selectedModelId = LlamaEngine.getSelectedModel(applicationContext).id,
                isInlineModelLoad = isInlineModelLoadActive(),
                isQuietReload = isQuietReloadActive(),
                isDefaultModelLoad = isDefaultModelLoadActive(),
                navigatingInternalActivity = navigatingInternalActivity,
                settingsChatSetupPending = engine.hasPendingSettingsChatSetup,
            )
        ) {
            pendingRestore = true
            return
        }
        val prev = contextRefreshJob
        resetManualCompactionState()
        enableInput(false)
        contextRefreshJob = lifecycleScope.launch(Dispatchers.IO) {
            val selfJob = coroutineContext[Job]
            try {
                prev?.join()
                if (!engine.isReady) {
                    withContext(NonCancellable + Dispatchers.Main) { pendingRestore = true }
                    return@launch
                }
                val toolEnabled = LlamaEngine.isImageToolEnabled(applicationContext)
                if (agentToolsCoordinator.isAnyToolEnabled()) {
                    agentToolsCoordinator.syncAndDiscoverEnabledMcpServers()
                }
                val toolSchemas = agentToolsCoordinator.composeToolSchemasJson(toolEnabled)
                engine.resetContextWithSystemPrompt(chatSystemPrompt(), toolEnabled, toolSchemas)
                withContext(NonCancellable + Dispatchers.Main) { pendingRestore = false }
                CriticalLog.log("chat", "context cleared and system prompt re-applied")
            } catch (e: CancellationException) {
                throw e
            } catch (e: DualStackBusyException) {
                Log.i(TAG, "Deferring clearContext while image stack is busy: ${e.message}")
                withContext(NonCancellable + Dispatchers.Main) { pendingRestore = true }
            } catch (e: Exception) {
                Log.w(TAG, "clearContext failed", e)
                CriticalLog.log("chat", "clearContext failed: ${e.javaClass.simpleName}")
                withContext(NonCancellable + Dispatchers.Main) { pendingRestore = true }
            } finally {
                withContext(NonCancellable + Dispatchers.Main) {
                    if (contextRefreshJob === selfJob) {
                        contextRefreshJob = null
                        if (engine.isReady && !isBusy()) {
                            enableInput(true)
                        }
                    }
                }
            }
        }
    }

    private fun confirmDeleteConversations(ids: Set<String>) {
        if (ids.isEmpty() || conversationDrawerController.isDeletingConversations) return
        ChatDialogs.showDeleteConversationDialog(this, ids.size) {
            conversationDrawerController.isDeletingConversations = true
            conversationDrawerController.setSelecting(false)
            conversationDrawerController.updateSelectionControls()

            val current = currentConversationId
            val deleteToken = if (current in ids) {
                // Silence callbacks and detach so queued checkpoints cannot recreate the chat.
                cancelBottomSettleAnchor()
                detachInlineSend()
                cancelActiveGeneration()
                cancelActiveImagePrefill()
                cancelImageJob()
                resetManualCompactionState(cancelInFlight = true)
                conversationLoadJob?.cancel()
                persistCurrentConversation()
                conversationDrawerController.forgetHiddenHistory()
                currentConversationId = null
                isLoadingConversation = true
                clearAttachedDocument()
                clearStagedImage()
                messages.clear()
                chatAdapter.submitList(emptyList())
                enableInput(false)
                ++conversationLoadToken
            } else null

            val appCtx = applicationContext
            lifecycleScope.launch {
                val (failed, nextId) = withContext(ConversationStore.ioDispatcher + NonCancellable) {
                    val failed = runCatchingNonCancellation { ConversationStore.deleteAll(appCtx, ids) }
                        .getOrElse {
                            Log.w(TAG, "Conversation deletion failed", it)
                            ids
                        }
                    val remaining = if (deleteToken != null) ConversationStore.list(appCtx) else emptyList()
                    val next = remaining.firstOrNull { it.id == current } ?: remaining.firstOrNull()
                    failed to next?.id
                }
                if (isDestroyed || isFinishing) return@launch
                conversationDrawerController.isDeletingConversations = false
                conversationDrawerController.updateSelectionControls()
                if (failed.isNotEmpty()) showConversationStorageError()
                if (deleteToken == conversationLoadToken) {
                    if (nextId != null) openConversation(nextId, restoreContext = true)
                    else openFreshDraft()
                } else {
                    refreshConversationList()
                }
            }
        }
    }

    private fun setupClickListeners() {
        // Pick image OR video.  iOS demo's HXPhotoPicker exposes both
        // photo and video in a single picker; on Android we ask SAF
        // for either MIME, so the user gets the same "pick anything
        // viewable" affordance with no extra "video" button.  Video is
        // only fed to the model if the loaded model is V-4.6 (gated in
        // [handleSelectedMedia] / [LlamaEngine.isVideoUnderstandingSupported]).
        btnImage.setOnClickListener {
            when {
                isBusy() -> explainBusy()
                isVideoProcessingActive() ->
                    Toast.makeText(this, R.string.toast_wait_video, Toast.LENGTH_SHORT).show()
                else -> {
                    if (chatMediaCoordinatorDelegate.isInitialized()) {
                        chatMediaCoordinator.pendingSuggestionImagePrompt = null
                    }
                    triggerVisionPrewarmIfEligible("picker_open")
                    getMedia.launch(arrayOf("image/*", "video/*"))
                }
            }
        }
        btnDocument.setOnClickListener {
            when {
                isBusy() -> explainBusy()
                isDocumentExtracting() ->
                    Toast.makeText(this, R.string.doc_wait_extracting, Toast.LENGTH_SHORT).show()
                else -> getDocument.launch(DocumentTextExtractor.PICKER_MIME_TYPES)
            }
        }
        btnRemoveDocument.setOnClickListener { clearAttachedDocument() }
        btnRemoveImage.setOnClickListener { clearStagedImage() }
        etInput.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
            override fun afterTextChanged(s: Editable?) {
                refreshSendButtonState()
            }
        })
        btnThink.setOnClickListener {
            val next = !LlamaEngine.getEnableThinking(this)
            engine.setEnableThinking(next)
            refreshThinkButton()
        }
        findViewById<View>(R.id.btn_language).setOnClickListener {
            val languages = LocaleManager.AppLanguage.entries
            AlertDialog.Builder(this)
                .setTitle(R.string.language_picker_title)
                .setSingleChoiceItems(
                    languages.map { it.displayName }.toTypedArray(),
                    languages.indexOf(LocaleManager.currentLanguage(this))
                ) { dialog, which ->
                    dialog.dismiss()
                    localeSync.switchLanguage(this, languages[which])
                }
                .show()
        }
        btnSend.setOnClickListener { if (isBusy()) explainBusy() else handleUserInput() }
        tvTitleModel.setOnClickListener { showModelSelector() }
        btnModelSelect.setOnClickListener { showModelSelector() }
        btnModelManager.setOnClickListener {
            navigatingInternalActivity = true
            startActivity(Intent(this, ModelManagerActivity::class.java))
        }
        findViewById<ImageButton>(R.id.btn_menu).setOnClickListener {
            refreshConversationList()
            rolePresetSheetController.refreshDrawerBadge()
            findViewById<View>(R.id.btn_compact_context).alpha =
                if (contextCompactionCoordinator.canCompactNow()) 1.0f else 0.5f
            drawerLayout.openDrawer(androidx.core.view.GravityCompat.START)
        }
        findViewById<com.google.android.material.button.MaterialButton>(R.id.btn_new_conversation)
            .setOnClickListener { startNewConversation() }
        findViewById<View>(R.id.btn_role_presets).setOnClickListener {
            drawerLayout.closeDrawers()
            rolePresetSheetController.show()
        }
        findViewById<View>(R.id.btn_compact_context).setOnClickListener {
            drawerLayout.closeDrawers()
            contextCompactionCoordinator.compactActiveConversation()
        }
        findViewById<View>(R.id.btn_export_conversation).setOnClickListener {
            drawerLayout.closeDrawers()
            if (exportConversationJob?.isActive == true) return@setOnClickListener
            val conversationId = currentConversationId
            val messagesSnapshot = messages.toList()
            val model = LlamaEngine.getSelectedModel(applicationContext)
        val modelName = if (model.isLocal) ModelFamilyGroup.localizedDisplayName(this, model) else model.displayName
            val appCtx = applicationContext
            exportConversationJob = lifecycleScope.launch {
                val storedMeta = withContext(ConversationStore.ioDispatcher) {
                    ConversationStore.findMeta(appCtx, conversationId)
                }
                if (isDestroyed || isFinishing) return@launch
                if (currentConversationId != conversationId) return@launch
                val exportTitle = storedMeta?.takeUnless { ConversationStore.isUntitled(it) }?.title
                chatExportCoordinator.exportConversationMarkdown(
                    messages = messagesSnapshot,
                    modelName = modelName,
                    conversationTitle = exportTitle,
                )
            }
        }
        findViewById<View>(R.id.btn_check_update).setOnClickListener {
            drawerLayout.closeDrawers()
            otaUpdateCoordinator.checkForUpdates(manual = true)
        }

        etInput.setOnFocusChangeListener { _, hasFocus ->
            if (hasFocus) {
                collapseAppBar()
                scrollToBottom()
            }
        }
    }

    private fun collapseAppBar() {
        appBarLayout.setExpanded(false, true)
    }

    private fun handleActiveRoleChanged(activeRole: RolePreset?) {
        val hasActiveConversation = conversationDrawerController.hasPersistableHistory() ||
            messages.any { it is ChatMessage.UserMessage || it is ChatMessage.AiMessage }
        if (!hasActiveConversation) {
            if (::engine.isInitialized && !isImageMode()) {
                clearEngineContext()
            }
            val msg = if (activeRole != null) {
                getString(R.string.role_switched_now_toast, activeRole.name)
            } else {
                getString(R.string.role_cleared_now_toast)
            }
            Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
        } else {
            val msg = if (activeRole != null) {
                getString(R.string.role_switched_next_chat_toast, activeRole.name)
            } else {
                getString(R.string.role_cleared_next_chat_toast)
            }
            Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
        }
    }

    private suspend fun applyChatSystemPrompt() =
        modelSessionCoordinator.applyChatSystemPrompt()

    private fun expectedChatSystemPrompt(): String =
        modelSessionCoordinator.expectedChatSystemPrompt()

    private fun chatSystemPrompt(): String =
        modelSessionCoordinator.chatSystemPrompt()

    private fun followStreamingIfAtBottom() = scrollAnchorController.followStreamingIfAtBottom()

    private fun scrollToBottom() = scrollAnchorController.scrollToBottom()

    private fun cancelBottomSettleAnchor() = scrollAnchorController.cancel()

    private fun submitCompletedStreamList() =
        scrollAnchorController.submitCompletedStreamList(messages.toList())

    private fun showClearChatDialog() {
        ChatDialogs.showClearChatDialog(this, onConfirmed = ::clearChat)
    }

    private fun clearChatUI(retainHistory: Boolean) {
        // A lazy switch keeps the conversation and its earlier message IDs.
        if (retainHistory) conversationDrawerController.retainHistoryForModelSwitch()
        else conversationDrawerController.forgetHiddenHistory()
        detachInlineSend()
        cancelBottomSettleAnchor()
        messages.clear()
        val selectedModel = LlamaEngine.getSelectedModel(applicationContext)
        messages.add(
            ChatMessage.WelcomeCard(
                isTextOnly = !isSelectedModelVisionAvailable(selectedModel),
                isImageMode = selectedModel.isImage && isImageMode(),
                isH3Video = selectedModel.isH3Video,
            )
        )
        if (chatMediaCoordinatorDelegate.isInitialized()) {
            chatMediaCoordinator.clearPrefillState()
        }
        clearAttachedDocument()
        clearStagedImage()
        chatAdapter.submitList(messages.toList())
    }

    private fun clearChat() {
        val token = conversationLoadToken
        cancelActiveGeneration()
        resetManualCompactionState(cancelInFlight = true)
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                engine.clearContext()
                withContext(Dispatchers.Main) {
                    if (token != conversationLoadToken) return@withContext
                    clearChatUI(retainHistory = false)
                    persistCurrentConversation()
                    Toast.makeText(this@MainActivity, R.string.clear_chat_toast, Toast.LENGTH_SHORT).show()
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: DualStackBusyException) {
                Log.i(TAG, "clearChat deferred while image stack is busy: ${e.message}")
                withContext(Dispatchers.Main) {
                    val msg = if (ImageLocalApiController.isBusy) {
                        getString(R.string.image_api_busy_interactive_conflict)
                    } else {
                        getString(R.string.chat_image_busy_conflict)
                    }
                    Toast.makeText(this@MainActivity, msg, Toast.LENGTH_LONG).show()
                }
            } catch (e: Exception) {
                Log.e(TAG, "Error clearing context", e)
                withContext(Dispatchers.Main) {
                    Toast.makeText(this@MainActivity, getString(R.string.toast_clear_chat_failed, e.message), Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    private fun initEngine() {
        lifecycleScope.launch(Dispatchers.Default) {
            engine = LlamaEngine.getInstance(applicationContext)
            withContext(Dispatchers.Main) {
                updateDmaPaceMode(resumed = isActivityResumed)
                observeEngineState()
                inlineDownloadCoordinator.observeDownloads()
            }
        }
    }

    private fun updateKeepScreenOn(active: Boolean) {
        if (active) {
            window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        } else {
            window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        }
    }

    private fun ensureLiveEngineInstance(): Boolean {
        val currentState = if (::engine.isInitialized) engine.state.value else null
        if (!MainActivityLifecycleGuard.needsEngineReacquisition(::engine.isInitialized, currentState)) {
            return false
        }
        CriticalLog.log(
            "chat",
            "Re-acquiring LlamaEngine (initialized=${::engine.isInitialized}, state=${currentState?.javaClass?.simpleName})"
        )
        isModelReady = false
        if (modelSessionCoordinatorDelegate.isInitialized()) {
            modelSessionCoordinator.resetAppliedPromptFingerprints()
        }
        engine = LlamaEngine.getInstance(applicationContext)
        updateDmaPaceMode(resumed = isActivityResumed)
        observeEngineState()
        return true
    }

    private fun observeEngineState() {
        localApiCapsuleObserverJob?.cancel()
        localApiCapsuleObserverJob = lifecycleScope.launch {
            engine.localApiRunningInfoFlow.collect { info ->
                if (::localApiStatusCapsule.isInitialized) {
                    localApiStatusCapsule.render(info)
                }
            }
        }
        engineStateObserverJob?.cancel()
        engineStateObserverJob = lifecycleScope.launch {
            engine.state.collect { state ->
                val activeInference = state is LlamaState.LoadingModel ||
                    state is LlamaState.ProcessingSystemPrompt ||
                    state is LlamaState.PrefillingImage ||
                    state is LlamaState.ProcessingUserPrompt ||
                    state is LlamaState.Generating
                updateKeepScreenOn(activeInference)
                when (state) {
                    is LlamaState.Uninitialized,
                    is LlamaState.Initializing -> {
                        isModelReady = false
                        resetManualCompactionState(cancelInFlight = true)
                        if (modelSessionCoordinatorDelegate.isInitialized()) {
                            modelSessionCoordinator.resetAppliedPromptFingerprints()
                        }
                        enableInput(false)
                    }
                    is LlamaState.Initialized -> {
                        isModelReady = false
                        showLoading(false)
                        syncSelectedModelUi()
                        updateUIForModelType()
                        enableTextInput()
                    }
                    is LlamaState.LoadingModel -> {
                        enableInput(false)
                        // A reload after a draw is ours, not the user's: keep the
                        // chat visible and let the bubble's own status line
                        // report it, instead of covering the new picture with a
                        // full-screen spinner.
                        if (!isInlineModelLoadActive() && !isQuietReloadActive()) showLoading(true)
                    }
                    is LlamaState.ModelReady -> {
                        isModelReady = true
                        showLoading(false)
                        if (!isGenerationActive() &&
                            !isContextCompacting() &&
                            contextRefreshJob?.isActive != true &&
                            !isImagePrefillingActive() &&
                            !isInlineModelLoadActive() &&
                            !isQuietReloadActive() &&
                            !isDefaultModelLoadActive()
                        ) {
                            enableInput(true)
                        }
                        updateUIForModelType()
                        val selectedId = LlamaEngine.getSelectedModel(applicationContext).id
                        val canObserverSync = MainActivityLifecycleGuard.shouldRunObserverContextSync(
                            engineIsReady = engine.isReady,
                            engineLoadedModelId = loadedModelId,
                            selectedModelId = selectedId,
                            isInlineModelLoad = isInlineModelLoadActive(),
                            isQuietReload = isQuietReloadActive(),
                            isDefaultModelLoad = isDefaultModelLoadActive(),
                            navigatingInternalActivity = navigatingInternalActivity,
                            settingsChatSetupPending = engine.hasPendingSettingsChatSetup,
                        )
                        if (!prepareChatAfterSettingsLoad() && canObserverSync) {
                            if (pendingRestore) {
                                restoreCurrentConversationHistory()
                            } else {
                                // Switching UI language restarts MainActivity while keeping the
                                // singleton LlamaEngine resident. Refresh the KV system prompt
                                // atomically when the locale prompt no longer matches.
                                val applied = engine.appliedSystemPrompt
                                val expected = expectedChatSystemPrompt()
                                val hasTurns = messages.any {
                                    it is ChatMessage.UserMessage || it is ChatMessage.AiMessage
                                }
                                if (!hasTurns &&
                                    contextRefreshJob?.isActive != true &&
                                    !isGenerationActive() &&
                                    applied != null &&
                                    applied != expected
                                ) {
                                    clearEngineContext()
                                }
                            }
                        }
                    }
                    is LlamaState.ProcessingSystemPrompt,
                    is LlamaState.ProcessingUserPrompt,
                    is LlamaState.Generating -> {
                        enableInput(false)
                    }
                    is LlamaState.PrefillingImage -> {
                        isModelReady = true
                        // Video prefill keeps etInput enabled so the user can draft a
                        // question while frames encode; single-image prefill runs right
                        // after Send, so keep input locked until generation completes.
                        etInput.isEnabled = isVideoProcessingActive()
                        btnImage.isEnabled = false
                        btnDocument.isEnabled = false
                        btnDocument.alpha = 0.38f
                        refreshSendButtonState()
                    }
                    is LlamaState.UnloadingModel -> {
                        isModelReady = false
                        resetManualCompactionState(cancelInFlight = true)
                        enableInput(false)
                    }
                    is LlamaState.Error -> {
                        isModelReady = false
                        resetManualCompactionState(cancelInFlight = true)
                        showLoading(false)
                        enableTextInput()
                    }
                }
            }
        }
    }

    private fun refreshSendButtonState() {
        if (!::btnSend.isInitialized || !::etInput.isInitialized) return
        val busy = isBusy() || isVideoProcessingActive() || !etInput.isEnabled
        val canSend = ImageAttachmentComposerState.canSend(
            inputText = etInput.text?.toString().orEmpty(),
            stage = currentImageStage(),
            hasAttachedDocument = hasAttachedDocument(),
            isImageMode = isImageMode(),
            isBusy = busy,
            isDocumentExtracting = isDocumentExtracting(),
        )
        // Keep the send button clickable on purpose: tapping while busy
        // explains the wait, and tapping while empty explains what is missing
        // instead of looking frozen.
        btnSend.isEnabled = true
        btnSend.alpha = when {
            busy -> 0.38f
            canSend -> 1f
            else -> 0.55f
        }
    }

    private fun enableInput(enable: Boolean) {
        etInput.isEnabled = enable
        if (!enable) {
            btnImage.isEnabled = false
            btnDocument.isEnabled = false
            btnDocument.alpha = 0.38f
        } else {
            val allowVision = isSelectedModelVisionAvailable()
            btnImage.visibility = if (allowVision) View.VISIBLE else View.GONE
            btnImage.isEnabled = allowVision
            val allowDoc = !isImageMode()
            btnDocument.visibility = if (allowDoc) View.VISIBLE else View.GONE
            btnDocument.isEnabled = allowDoc
            btnDocument.alpha = if (allowDoc) 1f else 0.38f
        }
        refreshSendButtonState()
    }

    /**
     * True while ANY image load/generation holds `imagegen-native` or the
     * process-wide HTP0 IMAGE lease (including a cancelled UI draw whose
     * native `generate()` is still draining on `imagegen-native` or an active
     * `:8081` Image Local API request).
     */
    private fun isImageStackBusy(): Boolean =
        isImageJobActive() ||
            imageStackCoordinator.isGenerating ||
            ImageLocalApiController.isBusy ||
            ImageLocalApiController.isInteractiveEngineActive() ||
            DualStackArbitrator.isImageActive

    /** True while a draw, image prefill, context refresh, or stream owns the chat. */
    private fun isBusy(): Boolean =
        isImageStackBusy() ||
            isGenerationActive() ||
            isContextCompacting() ||
            isImagePrefillingActive() ||
            contextRefreshJob?.isActive == true ||
            isLoadingConversation ||
            isInlineModelLoadActive() ||
            isQuietReloadActive() ||
            isDefaultModelLoadActive()

    private fun triggerVisionPrewarmIfEligible(reason: String) {
        if (!isModelReady || !::engine.isInitialized || isBusy() || isVideoProcessingActive() || isImageMode()) {
            return
        }
        val selected = LlamaEngine.visionPrewarmTarget(applicationContext) ?: return
        if (!isSelectedModelVisionAvailable(selected)) {
            return
        }
        engine.prewarmVisionAsync(
            reason = reason,
            isCallerBusy = isBusy() || isVideoProcessingActive(),
            isImageMode = isImageMode(),
        )
    }

    /** Says why a send was not accepted instead of swallowing it. */
    private fun explainBusy() {
        val text = when {
            ImageLocalApiController.isBusy -> getString(R.string.image_api_busy_interactive_conflict)
            isImageStackBusy() -> getString(R.string.image_generating)
            isContextCompacting() -> getString(R.string.compact_context_busy_toast)
            isInlineModelLoadActive() -> getString(R.string.model_loading_in_progress)
            isImagePrefillingActive() -> getString(R.string.status_prefilling_image)
            isVideoProcessingActive() -> getString(R.string.toast_wait_video)
            else -> getString(R.string.thinking_in_progress)
        }
        Toast.makeText(this, text, Toast.LENGTH_SHORT).show()
    }

    /**
     * Before any model is loaded we still want the user to type and send, so the
     * request itself can trigger the download/load flow.  Thinking is stored as
     * a preference and applied when the selected model is loaded; vision stays
     * hidden until its mmproj is actually available.
     */
    private fun enableTextInput() {
        etInput.isEnabled = true
        val allowVision = isSelectedModelVisionAvailable()
        btnImage.visibility = if (allowVision) View.VISIBLE else View.GONE
        btnImage.isEnabled = allowVision
        val allowDoc = !isImageMode()
        btnDocument.visibility = if (allowDoc) View.VISIBLE else View.GONE
        btnDocument.isEnabled = allowDoc
        btnDocument.alpha = if (allowDoc) 1f else 0.38f
        val supportsThinking = LlamaEngine.getSelectedModel(applicationContext).supportsThinking
        btnThink.visibility = if (supportsThinking) View.VISIBLE else View.GONE
        if (supportsThinking) refreshThinkButton()
        refreshImageModeUi()
        refreshSendButtonState()
    }

    private fun shouldRedirectToTts(): Boolean {
        val model = LlamaEngine.getSelectedModel(applicationContext)
        return model.isTts
    }

    private fun isSelectedModelVisionAvailable(
        model: ModelInfo = LlamaEngine.getSelectedModel(applicationContext)
    ): Boolean {
        if (model.isImage || model.isTts) return false
        if (isModelReady && LlamaEngine.hasLoadedWeights(model) && ::engine.isInitialized) {
            return engine.isVisionSupported
        }
        return LlamaEngine.hasVisionSupport(applicationContext, model)
    }

    private fun updateUIForModelType() {
        val model = LlamaEngine.getSelectedModel(applicationContext)
        val isVision = isSelectedModelVisionAvailable(model)

        tvTitle.setText(if (isVision) R.string.app_title else R.string.app_title_text)
        syncSelectedModelUi()
        btnImage.visibility = if (isVision) View.VISIBLE else View.GONE
        btnImage.isEnabled = isVision && etInput.isEnabled
        clearStagedImageIfIncompatible(visionAvailable = isVision, imageMode = isImageMode())
        btnThink.visibility = if (model.supportsThinking) View.VISIBLE else View.GONE
        if (model.supportsThinking) {
            refreshThinkButton()
        }
        // A model switch may cross the chat/image boundary (or pick a different
        // image checkpoint): drop the stale image engine and re-sync the UI.
        if (imageStackCoordinator.loadedImageModelId != null &&
            imageStackCoordinator.loadedImageModelId != model.id
        ) {
            imageStackCoordinator.releaseImageEngine()
        }
        refreshImageModeUi()
        refreshWelcomeCard(!isVision)
    }

    private fun syncSelectedModelUi() {
        val model = LlamaEngine.getSelectedModel(applicationContext)
        val modelName = if (model.isLocal) ModelFamilyGroup.localizedDisplayName(this, model) else model.displayName
        val switchHint = getString(R.string.select_model_named, modelName)
        tvTitleModel.text = getString(R.string.model_label, modelName)
        tvTitleModel.contentDescription = switchHint
        btnModelSelect.contentDescription = switchHint
    }

    /** Toolbar dropdown that changes [selectedModelId] only (lazy loading). */
    private fun showModelSelector() = modelSessionCoordinator.showModelSelector(findViewById(R.id.toolbar))

    // ------------------------------------------------------------------
    // Text-to-image (an image checkpoint is the selected model)
    // ------------------------------------------------------------------

    /** True when the selected model draws pictures instead of chatting. */
    private fun isImageMode(): Boolean =
        LlamaEngine.getSelectedModel(applicationContext).isImage

    private fun isH3VideoMode(): Boolean =
        LlamaEngine.getSelectedModel(applicationContext).isH3Video

    /**
     * Re-syncs everything whose answer depends on the selected model: the
     * attachment / deep-thinking buttons, the input hint and, when the model
     * is a text-to-image checkpoint, the image prompt placeholder.
     *
     * There is deliberately no separate "text to image" switch: an image
     * checkpoint turns the input into an image prompt by itself, and a chat
     * model reaches the same engine through the generate_image tool.
     */
    private fun refreshImageModeUi() {
        if (::chatAdapter.isInitialized) chatAdapter.refreshImageReseedActions()
        val model = LlamaEngine.getSelectedModel(applicationContext)
        val imageModel = model.isImage
        if (imageModel) {
            // sdcpp takes text only and has no reasoning channel, but the deep
            // thinking button belongs to the chat flow: leave both of its
            // visibility rules alone (they follow model support) so the button
            // never disappears just because a picture model is selected.
            btnImage.visibility = View.GONE
            btnImage.isEnabled = false
            btnDocument.visibility = View.GONE
            btnDocument.isEnabled = false
            clearAttachedDocument()
            clearStagedImage()
            val hint = if (model.isH3Video) R.string.h3_video_main_hint else R.string.image_prompt_hint
            etInput.setHint(hint)
            etInput.contentDescription = getString(hint)
        } else {
            btnDocument.visibility = View.VISIBLE
            btnDocument.isEnabled = etInput.isEnabled
            btnDocument.alpha = if (etInput.isEnabled) 1f else 0.38f
            documentAttachmentCoordinator.refitAttachedDocumentIfNeeded()
            etInput.setHint(R.string.hint_input)
            etInput.contentDescription = getString(R.string.hint_input)
        }
        refreshSendButtonState()
        refreshWelcomeCard(!isSelectedModelVisionAvailable(model))
    }

    // ---- small helpers used by both paths -----------------------------

    private fun submitMessages(scrollToEnd: Boolean) =
        promptExecutionCoordinator.submitMessages(scrollToEnd)

    private fun setAiText(id: Long, text: String, isGenerating: Boolean, replyComplete: Boolean) =
        promptExecutionCoordinator.setAiText(id, text, isGenerating, replyComplete)

    private fun appendAiText(id: Long, extra: String, isGenerating: Boolean = false) =
        promptExecutionCoordinator.appendAiText(id, extra, isGenerating)

    private fun updateAiStatus(id: Long, status: String?) =
        promptExecutionCoordinator.updateAiStatus(id, status)

    private fun refreshThinkButton() {
        val on = LlamaEngine.getEnableThinking(this)
        btnThink.isChecked = on
        btnThink.alpha = 1f
    }

    private fun refreshWelcomeCard(isTextOnly: Boolean) =
        promptExecutionCoordinator.refreshWelcomeCard(isTextOnly)

    private val getMedia = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            chatMediaCoordinator.handleSelectedMedia(uri)
        } else if (chatMediaCoordinatorDelegate.isInitialized()) {
            chatMediaCoordinator.pendingSuggestionImagePrompt = null
        }
    }

    private val getDocument = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            documentAttachmentCoordinator.handleSelectedDocument(uri)
        }
    }

    private fun canReuseLoadedChatModel(
        selected: ModelInfo,
        includeToolPromptCheck: Boolean = true,
    ): Boolean = modelSessionCoordinator.canReuseLoadedChatModel(selected, includeToolPromptCheck)

    private fun handleUserInput() {
        if (isVideoProcessingActive()) {
            Toast.makeText(this, R.string.toast_wait_video, Toast.LENGTH_SHORT).show()
            return
        }
        val selected = LlamaEngine.getSelectedModel(applicationContext)
        val rawInput = etInput.text?.toString().orEmpty()
        if (selected.isH3Video) {
            // H3 uses its own video+audio generator screen (the imagegen video API).
            startActivity(
                Intent(this, H3VideoActivity::class.java)
                    .putExtra(H3VideoActivity.EXTRA_MODEL_ID, selected.id)
                    .putExtra(H3VideoActivity.EXTRA_PROMPT, rawInput.trim())
            )
            etInput.setText("")
            return
        }
        val currentDoc = documentAttachmentCoordinator.attachedDocument
        val imageMode = selected.isImage && isImageMode()
        val defaultDocQuestion = getString(R.string.doc_default_question)
        val defaultImageQuestion = getString(R.string.image_only_prompt)

        when (
            val action = ImageAttachmentComposerState.resolveSendAction(
                rawInput = rawInput,
                stage = currentImageStage(),
                hasAttachedDocument = currentDoc != null,
                isImageMode = imageMode,
                visionAvailable = isSelectedModelVisionAvailable(selected),
                isBusy = isBusy(),
                isDocumentExtracting = isDocumentExtracting(),
                defaultImagePrompt = defaultImageQuestion,
                defaultDocumentPrompt = defaultDocQuestion,
            )
        ) {
            is ComposerSendAction.Blocked -> {
                when (action.reason) {
                    SendBlockReason.BUSY -> explainBusy()
                    SendBlockReason.DOCUMENT_EXTRACTING ->
                        Toast.makeText(this, R.string.doc_wait_extracting, Toast.LENGTH_SHORT).show()
                    SendBlockReason.IMAGE_LOADING ->
                        Toast.makeText(this, R.string.image_attachment_loading_wait, Toast.LENGTH_SHORT).show()
                    SendBlockReason.EMPTY_INPUT ->
                        Toast.makeText(this, R.string.toast_empty_input, Toast.LENGTH_SHORT).show()
                    SendBlockReason.VISION_UNAVAILABLE -> {
                        clearStagedImage()
                        Toast.makeText(this, R.string.share_image_vision_unsupported_toast, Toast.LENGTH_LONG).show()
                    }
                }
                return
            }
            is ComposerSendAction.SendImageGeneration -> {
                if (!selected.checkActivation(this)) return
                if (!imageToolCoordinator.checkImageActivation()) return
                clearStagedImage()
                imageToolCoordinator.beginImageGeneration(action.prompt)
                return
            }
            is ComposerSendAction.SendStagedImage -> {
                if (!selected.checkActivation(this)) return
                val consumed = imageAttachmentCoordinator.consumeForSend() ?: return
                val effectiveDoc = currentDoc?.refitToContext(
                    LlamaEngine.getContextSize(applicationContext),
                    LlamaEngine.getMaxContextSize(applicationContext)
                )
                clearAttachedDocument()
                etInput.text = null
                etInput.clearFocus()
                (getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager)
                    .hideSoftInputFromWindow(etInput.windowToken, 0)
                collapseAppBar()
                chatMediaCoordinator.submitImageMessage(
                    uri = consumed.uri,
                    prompt = action.prompt,
                    fromShare = action.spec.fromShare,
                    rawUserInput = action.rawUserInput,
                    stagedPreview = consumed,
                    attachedDoc = effectiveDoc,
                )
                return
            }
            is ComposerSendAction.SendTextOrDocument -> {
                if (!selected.checkActivation(this)) return
                val effectiveDoc = currentDoc?.refitToContext(
                    LlamaEngine.getContextSize(applicationContext),
                    LlamaEngine.getMaxContextSize(applicationContext)
                )
                val promptOverride = effectiveDoc?.let {
                    DocumentTextExtractor.buildPrompt(it, action.rawUserInput, defaultDocQuestion)
                }
                if (canReuseLoadedChatModel(selected)) {
                    clearAttachedDocument()
                    sendPrompt(action.userMessage, attachedDoc = effectiveDoc, promptOverride = promptOverride)
                    return
                }
                beginModelFlow(action.userMessage, attachedDoc = effectiveDoc)
            }
        }
    }

    private fun beginModelFlow(
        userMsg: String,
        imageRequest: ImageRequest? = null,
        attachedDoc: DocumentTextExtractor.ExtractedDocument? = null,
    ) = modelSessionCoordinator.beginModelFlow(userMsg, imageRequest, attachedDoc)

    private fun showDownloadPrompt(model: ModelInfo) {
        inlineDownloadCoordinator.showDownloadPrompt(model)
    }

    private fun withDownloadNotification(onReady: (Boolean) -> Unit) {
        if (onDownloadNotificationReady != null) return
        onDownloadNotificationReady = onReady
        downloadNotificationPrompt.request()
    }

    internal fun loadModelThenSend(
        modelId: String? = null,
        loadWeights: suspend (String, String?) -> Unit = { path, mmproj -> engine.loadModel(path, mmproj) },
        preparePrompt: suspend () -> Unit = ::applyChatSystemPrompt,
    ): Job? = modelSessionCoordinator.loadModelThenSend(modelId, loadWeights, preparePrompt)

    private suspend fun restoreHistoryForCurrentConversation() =
        modelSessionCoordinator.restoreHistoryForCurrentConversation()

    private fun removeMessage(id: Long) =
        promptExecutionCoordinator.removeMessage(id)

    private fun formatStreamErrorMessage(error: Throwable): String =
        ChatStreamErrorFormatter.formatStreamErrorMessage(
            context = this,
            error = error,
            loadedContextSize = if (::engine.isInitialized) engine.getLoadedContextSize() else null,
        )

    private fun sendPrompt(
        userMsg: String,
        userMessageAlreadyAdded: Boolean = false,
        attachedDoc: DocumentTextExtractor.ExtractedDocument? = null,
        promptOverride: String? = null,
    ) = promptExecutionCoordinator.sendPrompt(
        userMsg = userMsg,
        userMessageAlreadyAdded = userMessageAlreadyAdded,
        attachedDoc = attachedDoc,
        promptOverride = promptOverride,
    )

    override fun dispatchTouchEvent(ev: MotionEvent): Boolean {
        if (ev.action == MotionEvent.ACTION_DOWN) {
            val v = currentFocus
            if (v is TextInputEditText) {
                val barRect = android.graphics.Rect()
                cardInputBar.getGlobalVisibleRect(barRect)
                if (!barRect.contains(ev.rawX.toInt(), ev.rawY.toInt())) {
                    v.clearFocus()
                    val imm = getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
                    imm.hideSoftInputFromWindow(v.windowToken, 0)
                }
            }
        }
        return super.dispatchTouchEvent(ev)
    }

    private fun updateDmaPaceMode(
        resumed: Boolean,
        multiWindow: Boolean = Build.VERSION.SDK_INT >= Build.VERSION_CODES.N && isInMultiWindowMode,
        topResumed: Boolean = isTopResumed
    ) {
        if (!::engine.isInitialized) return
        val inAppSettings = navigatingInternalActivity && !multiWindow
        val coResident = !inAppSettings && (!resumed || multiWindow || !topResumed)
        val mode = if (LlamaEngine.isForegroundDmaPacingEnabled(this) || coResident) {
            LlamaEngine.DMA_PACE_MODE_HYBRID
        } else {
            LlamaEngine.DMA_PACE_MODE_OFF
        }
        engine.setDmaPaceMode(mode)
        engine.updateElasticCoResidency(coResident)
    }

    override fun onResume() {
        super.onResume()
        val returningFromInternal = navigatingInternalActivity
        navigatingInternalActivity = false
        isActivityResumed = true
        if (returningFromInternal) {
            isTopResumed = true
        }
        if (::engine.isInitialized) {
            engine.onForeground()
        }
        ImageIdleReleaseController.onForeground()
        val defensiveUnloadInProgress = reconcileDefensiveUnloadOnReturn()
        if (::localApiStatusCapsule.isInitialized) {
            localApiStatusCapsule.setActivityResumed(true)
        }
        updateDmaPaceMode(resumed = true)
        if (localeSync.syncOnResume(this)) return
        // Re-check: if the model was switched to a TTS model while this
        // activity was in the background, redirect to TtsActivity.
        if (shouldRedirectToTts()) {
            startActivity(Intent(this, TtsActivity::class.java))
            finish()
            return
        }
        otaUpdateCoordinator.retryPendingInstall()
        if (ScannedModelRegistry.models().any { it.localSourcePath != null }) {
            lifecycleScope.launch {
                withContext(Dispatchers.IO) { ScannedModelRegistry.refresh(applicationContext) }
                if (isActivityResumed && !isFinishing && !isDestroyed) {
                    syncSelectedModelUi()
                    updateUIForModelType()
                }
            }
        }
        if (!::engine.isInitialized) return
        // The image model / generation parameters may have changed in the
        // configuration page while we were in the background.
        if (imageStackCoordinator.loadedImageModelId != null &&
            imageStackCoordinator.loadedImageModelId != LlamaEngine.getSelectedModel(applicationContext).id
        ) {
            imageStackCoordinator.releaseImageEngine()
        }
        refreshImageModeUi()
        // The generate_image toggle changes the system prompt, which is only
        // read when a model is loaded: drop the resident model so the next
        // request picks the new prompt up.
        if (!isGenerationActive() && isModelReady &&
            LlamaEngine.hasLoadedWeights(LlamaEngine.getSelectedModel(applicationContext))
        ) {
            val appliedTool = if (modelSessionCoordinatorDelegate.isInitialized()) {
                modelSessionCoordinator.lastSystemPromptHadImageTool
            } else {
                null
            }
            val appliedAgentFingerprint = if (modelSessionCoordinatorDelegate.isInitialized()) {
                modelSessionCoordinator.lastAgentToolsPromptFingerprint
            } else {
                null
            }
            val reloadReason = ChatModelSessionCoordinator.resolveToolPromptReloadReason(
                includeToolPromptCheck = true,
                appliedImageTool = appliedTool,
                currentImageTool = LlamaEngine.isImageToolEnabled(applicationContext),
                appliedAgentFingerprint = appliedAgentFingerprint,
                currentAgentFingerprint = agentToolsCoordinator.promptFingerprint(),
            )
            if (reloadReason != ChatModelSessionCoordinator.ToolPromptReloadReason.NONE) {
                val toastRes = when (reloadReason) {
                    ChatModelSessionCoordinator.ToolPromptReloadReason.IMAGE_TOOL_ONLY ->
                        R.string.config_reload_for_prompt
                    ChatModelSessionCoordinator.ToolPromptReloadReason.AGENT_TOOLS ->
                        R.string.config_reload_for_tools
                    ChatModelSessionCoordinator.ToolPromptReloadReason.NONE ->
                        R.string.config_reload_for_tools
                }
                lifecycleScope.launch {
                    runCatchingNonCancellation { engine.unloadModel() }
                    isModelReady = false
                    if (modelSessionCoordinatorDelegate.isInitialized()) {
                        modelSessionCoordinator.lastAgentToolsPromptFingerprint = null
                    }
                    Toast.makeText(
                        this@MainActivity,
                        toastRes,
                        Toast.LENGTH_SHORT
                    ).show()
                }
            }
        }
        // Selection is lazy: a model switch (here or on the model manager page)
        // only updates the title/selection. The engine keeps whatever model it
        // currently has until the next request, which then unloads + loads the
        // selected model. loadedModelId is read strictly from LlamaEngine so
        // handleUserInput() always detects loadedModelId != selected.id.
        val selectedOnResume = LlamaEngine.getSelectedModel(applicationContext)
        if (returningFromInternal) syncSelectedModelUi()
        if (inlineDownloadCoordinatorDelegate.isInitialized()) {
            inlineDownloadCoordinator.onModelSelectionChanged(selectedOnResume.id)
        }
        if (LlamaEngine.consumeModelSwitched(applicationContext)) {
            val hasVisibleTurns = messages.any {
                it is ChatMessage.UserMessage || it is ChatMessage.AiMessage
            }
            when (
                MainActivityLifecycleGuard.resolvePostModelSwitchAction(
                    engineIsReady = engine.isReady,
                    engineLoadedModelId = loadedModelId,
                    selectedModelId = selectedOnResume.id,
                    hasVisibleTurns = hasVisibleTurns,
                )
            ) {
                MainActivityLifecycleGuard.PostModelSwitchAction.CLEAR_CHAT_FOR_NEW_MODEL -> {
                    resetManualCompactionState(cancelInFlight = true)
                    clearChatUI(retainHistory = true)
                    updateUIForModelType()
                    pendingRestore = currentConversationId != null
                }
                MainActivityLifecycleGuard.PostModelSwitchAction.KEEP_RESIDENT_CHAT -> {
                    updateUIForModelType()
                }
                MainActivityLifecycleGuard.PostModelSwitchAction.RESET_RESIDENT_CONTEXT -> {
                    updateUIForModelType()
                    pendingRestore = false
                    clearEngineContext()
                }
            }
        } else {
            val selected = selectedOnResume
            if (selected.supportsThinking) {
                refreshThinkButton()
            }
            if (returningFromInternal && !selected.isImage && !selected.isTts) {
                lifecycleScope.launch {
                    val hasDiskVision = withContext(Dispatchers.IO) {
                        LlamaEngine.hasVisionSupport(applicationContext, selected)
                    }
                    if (isDestroyed || isFinishing) return@launch
                    val current = LlamaEngine.getSelectedModel(applicationContext)
                    if (!RuntimeModelCompatibility.sameWeights(current, selected)) return@launch
                    val effectiveVision = if (isModelReady && LlamaEngine.hasLoadedWeights(current) && ::engine.isInitialized) {
                        engine.isVisionSupported
                    } else {
                        hasDiskVision
                    }
                    tvTitle.setText(if (effectiveVision) R.string.app_title else R.string.app_title_text)
                    val showImageBtn = effectiveVision && !isImageMode()
                    btnImage.visibility = if (showImageBtn) View.VISIBLE else View.GONE
                    btnImage.isEnabled = showImageBtn && etInput.isEnabled
                    clearStagedImageIfIncompatible(visionAvailable = effectiveVision, imageMode = isImageMode())
                    refreshWelcomeCard(!effectiveVision)
                }
            }
        }
        if (!defensiveUnloadInProgress && !prepareChatAfterSettingsLoad()) {
            restorePendingConversationIfReady()
        }
    }

    private fun handleForegroundThermalUnload() {
        requestGenerationStop()
        cancelActiveImagePrefill()
        resetManualCompactionState(cancelInFlight = true)
        isModelReady = false
        showLoading(false)
        if (modelSessionCoordinatorDelegate.isInitialized()) {
            modelSessionCoordinator.resetAppliedPromptFingerprints()
        }
        val hasVisibleTurns = messages.any {
            it is ChatMessage.UserMessage || it is ChatMessage.AiMessage
        }
        if (HtpLifecycleDefenseController.shouldMarkPendingRestoreOnReturn(
                engineIsReady = false,
                hasRestorableConversation = restorableConversationId() != null,
                hasVisibleTurns = hasVisibleTurns,
            )
        ) {
            pendingRestore = true
        }
        if (isActivityResumed && HtpLifecycleDefenseManager.consumePendingThermalNotice()) {
            Toast.makeText(this, R.string.thermal_critical_unload_notice, Toast.LENGTH_LONG).show()
        }
        if (!isBusy() && !isLoadingConversation) {
            enableTextInput()
        }
    }

    private fun reconcileDefensiveUnloadOnReturn(): Boolean {
        val returnState = HtpLifecycleDefenseManager.consumePendingReturnUnload()
        val deferredThermalNotice = HtpLifecycleDefenseManager.consumePendingThermalNotice()
        if (returnState == null && !deferredThermalNotice) return false

        val reacquired = if (::engine.isInitialized) ensureLiveEngineInstance() else false
        val engineReady = ::engine.isInitialized && !reacquired && engine.isReady
        val hasVisibleTurns = messages.any {
            it is ChatMessage.UserMessage || it is ChatMessage.AiMessage
        }
        val defensiveUnloadHappened = returnState != null
        if (HtpLifecycleDefenseController.shouldMarkPendingRestoreOnReturn(
                engineIsReady = engineReady && !defensiveUnloadHappened,
                hasRestorableConversation = restorableConversationId() != null,
                hasVisibleTurns = hasVisibleTurns,
            )
        ) {
            pendingRestore = true
        }
        if (!engineReady || defensiveUnloadHappened) {
            resetManualCompactionState(cancelInFlight = true)
            isModelReady = false
            showLoading(false)
            if (modelSessionCoordinatorDelegate.isInitialized()) {
                modelSessionCoordinator.resetAppliedPromptFingerprints()
            }
            if (!engineReady && !isBusy() && !isLoadingConversation) {
                enableTextInput()
            }
        }
        if (returnState?.showThermalNotice == true || deferredThermalNotice) {
            Toast.makeText(this, R.string.thermal_critical_unload_notice, Toast.LENGTH_LONG).show()
        }
        return defensiveUnloadHappened
    }

    private fun prepareChatAfterSettingsLoad(): Boolean =
        modelSessionCoordinator.prepareChatAfterSettingsLoad()

    override fun onSaveInstanceState(outState: Bundle) {
        restorableConversationId()?.let { outState.putString(STATE_CURRENT_CONVERSATION, it) }
        super.onSaveInstanceState(outState)
    }

    override fun onPause() {
        isActivityResumed = false
        if (::localApiStatusCapsule.isInitialized) {
            localApiStatusCapsule.setActivityResumed(false)
        }
        updateDmaPaceMode(resumed = false)
        super.onPause()
    }

    override fun onTopResumedActivityChanged(isTopResumedActivity: Boolean) {
        super.onTopResumedActivityChanged(isTopResumedActivity)
        isTopResumed = isTopResumedActivity
        updateDmaPaceMode(resumed = isActivityResumed, topResumed = isTopResumedActivity)
    }

    override fun onMultiWindowModeChanged(isInMultiWindowMode: Boolean, newConfig: Configuration) {
        super.onMultiWindowModeChanged(isInMultiWindowMode, newConfig)
        updateDmaPaceMode(resumed = isActivityResumed, multiWindow = isInMultiWindowMode)
    }

    override fun onStop() {
        // While Model Manager is visible, the chat job continues on this Activity.
        // Its process-background observer handles leaving the app from that screen.
        if ((application as MiniCPMApplication).isModelManagerVisible) navigatingInternalActivity = true
        if (!navigatingInternalActivity) requestGenerationStop()
        // An image draw is not. It runs for a minute on the native thread and
        // cannot be interrupted; cancelling the job here would report a
        // failure while the GPU is still working. It keeps running and the
        // result is written to the history even if we never come back.
        persistCurrentConversation()
        super.onStop()
    }

    override fun onDestroy() {
        requestGenerationStop()
        resetManualCompactionState(cancelInFlight = true)
        if (modelSessionCoordinatorDelegate.isInitialized()) {
            modelSessionCoordinator.onDestroy()
        }
        if (imageToolCoordinatorDelegate.isInitialized()) imageToolCoordinator.detachHost()
        cancelBottomSettleAnchor()
        cancelActiveImagePrefill()
        clearStagedImage()
        updateKeepScreenOn(false)
        otaUpdateCoordinator.dismissDialogs()
        crashReportCoordinator.dismissDialogs()
        if (rolePresetSheetControllerDelegate.isInitialized()) {
            rolePresetSheetController.dismiss()
        }
        if (agentToolsCoordinatorDelegate.isInitialized()) {
            agentToolsCoordinator.onDestroy()
        }
        deviceCompatibilityNotices.dismiss()
        if (::localApiStatusCapsule.isInitialized) {
            localApiStatusCapsule.dismissDialogs()
        }
        if (::imageApiStatusCapsule.isInitialized) {
            imageApiStatusCapsule.dismissDialogs()
        }
        val remaining = (activeInstanceCount - 1).coerceAtLeast(0)
        activeInstanceCount = remaining
        val shouldDestroySharedEngines = MainActivityLifecycleGuard.shouldDestroySharedEngineOnMainDestroy(
            activeInstancesAfterDecrement = remaining,
            isFinishing = isFinishing,
            isChangingConfigurations = isChangingConfigurations,
            isLocaleRestart = localeSync.isLocaleRestart,
        )
        // Never let the image stack go away underneath a running draw, active
        // HTP0 IMAGE lease, live Image API server, or Activity recreation
        // (rotation / locale restart / overlapping replacement Activity).
        val imageBusy = isImageStackBusy() || ImageLocalApiController.isRunning
        if (imageBusy) {
            CriticalLog.log("image", "onDestroy during image generation or Image API: keeping the engine alive")
        } else {
            if (shouldDestroySharedEngines) {
                imageStackCoordinator.releaseImageEngine()
            }
            if (imageToolCoordinatorDelegate.isInitialized()) {
                imageToolCoordinator.destroyIfIdle()
            }
        }
        if (shouldDestroySharedEngines && ::engine.isInitialized) {
            engine.destroy()
        }
        super.onDestroy()
    }

    companion object {
        private val TAG = MainActivity::class.java.simpleName
        private var activeInstanceCount = 0
        private const val STATE_CURRENT_CONVERSATION = "state_current_conversation"
        // Process-local handoff for trusted locale restarts (never read from external Intents).
        private val pendingLocaleRestoreConversationId =
            java.util.concurrent.atomic.AtomicReference<String?>(null)
    }
}
