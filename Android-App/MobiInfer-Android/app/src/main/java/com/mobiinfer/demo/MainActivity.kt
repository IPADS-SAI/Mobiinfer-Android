package com.mobiinfer.demo

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.content.res.Configuration
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import android.util.TypedValue
import android.view.Gravity
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.runtime.snapshotFlow
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.platform.AndroidUiDispatcher
import androidx.compose.ui.platform.ComposeView
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.input.TextFieldValue
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.withStarted
import com.google.android.material.bottomsheet.BottomSheetDialog
import com.google.android.material.color.MaterialColors
import com.mobiinfer.demo.tools.AgentToolsCoordinator
import com.mobiinfer.demo.tools.AgentToolsPrefsStore
import com.mobiinfer.demo.ui.home.*
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import kotlin.math.roundToInt

class MainActivity : AppCompatActivity() {

    private val readAloud by lazy {
        ChatReadAloudController(
            scope = lifecycleScope,
            system = SystemTtsSpeaker(this),
            neural = VoxCpmStreamingSpeaker(applicationContext) {
                promptExecutionCoordinatorIfReady()?.isGenerating == true
            },
            engine = { ModelPrefsStore.getReadAloudEngine(this) },
            autoEnabled = { ModelPrefsStore.getReadAloudAutoSpeak(this) },
            rate = { ModelPrefsStore.getReadAloudSpeechRate(this) },
            codeCue = getString(R.string.read_aloud_code_cue),
            tableCue = getString(R.string.read_aloud_table_cue),
            onFallback = { reason ->
                val message = when (reason) {
                    VoxCpmFallback.NOT_INSTALLED -> R.string.read_aloud_fallback_missing
                    VoxCpmFallback.BUSY -> R.string.read_aloud_fallback_busy
                    VoxCpmFallback.UNAVAILABLE -> R.string.read_aloud_fallback_unavailable
                }
                Toast.makeText(this, message, Toast.LENGTH_SHORT).show()
            },
            onError = { Toast.makeText(this, it, Toast.LENGTH_SHORT).show() },
            playbackError = getString(R.string.read_aloud_playback_error),
        )
    }

    private fun canReadAloud() =
        lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED) && !isFinishing && !isOmniCallActive()

    private lateinit var homeUi: HomeUiStateHolder
    private lateinit var homeComposeView: ComposeView
    private lateinit var homeCallbacks: HomeScreenCallbacks
    private lateinit var homeChatListState: HomeChatListState
    private lateinit var homeChatListCallbacks: HomeChatListCallbacks
    private lateinit var homeMarkdownRenderers: HomeMarkdownRenderers
    private lateinit var homeScrollController: HomeChatScrollController
    private lateinit var homeListState: LazyListState
    private var restoreScrollJob: Job? = null
    private var pendingRestoredListIndex: Int? = null
    private var pendingRestoredListOffset: Int = 0
    private var pendingRestoredDrawerOpen: Boolean = false
    private lateinit var chatListPort: ChatListUiPort
    private var chatScrollPort: ChatScrollUiPort? = null
    private val drawerBackCallback = object : OnBackPressedCallback(false) {
        override fun handleOnBackPressed() = closeDrawer()
    }
    private lateinit var inputPort: ChatInputPort
    private lateinit var modelSelectorAnchor: View
    private var composerFocused = false
    private var inputBarBounds = android.graphics.Rect()
    private var duplexComposerModelId: String? = null
    private var useVoiceInput = false
    private val voiceTranscriptions = VoiceTranscriptionQueue()
    private val deliverVoiceTranscription = Runnable {
        deliverPendingVoiceTranscription()
        if (voiceTranscriptions.isEmpty) restorePendingConversationIfReady()
    }
    private var heldVoiceTurn: OmniVoiceSession.Turn? = null
    private var heldVoiceSession: OmniVoiceSession? = null
    private var heldVoiceJob: Job? = null
    private var cancelHoldOnRelease = false
    private var recordingCapped = false
    private var omniCallSheet: BottomSheetDialog? = null
    private lateinit var localApiStatusCapsule: LocalApiStatusCapsule
    private lateinit var imageApiStatusCapsule: ImageApiStatusCapsule

    private val conversationDrawerController: ConversationDrawerAndPersistenceController by lazy {
        ConversationDrawerAndPersistenceController(
            activity = this,
            messages = messages,
            currentConversationId = { currentConversationId },
            currentConversationLoadToken = { conversationLoadToken },
            isLoadingConversation = { isLoadingConversation },
            advanceMessageIdCounter = { next -> messageIdCounter = maxOf(messageIdCounter, next) },
            onOpenConversation = { id -> openConversation(id, restoreContext = true) },
            onConfirmDeleteConversations = ::confirmDeleteConversations,
            onExportConversations = ::exportConversationsZip,
        )
    }

    private var currentConversationId: String? = null
    private var omniConversationId: String? = null
    private var conversationLoadJob: Job? = null
    private var exportConversationJob: Job? = null
    private var exportConversationsJob: Job? = null
    private var conversationLoadToken = 0L
    private var isLoadingConversation = false
    private var pendingDeleteConversationIds: Set<String> = emptySet()
    private val imagesCompletedDuringLoad = mutableListOf<ImageToolCoordinator.CompletedDraw>()
    // Set when the UI is showing a conversation whose history still needs to be
    // pushed into the engine (cold start, model reload, or conversation switch).
    private val pendingRestoreState = PendingRestoreState()

    private lateinit var engine: LlamaEngine
    private var contextRefreshJob: Job? = null
    private var isResidualAdapterReloading = false
    private var isToolPromptUnloading = false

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
    private var isActivityStarted = false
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
            isBusy = { isBusy() || isOmniPostCallFinishing() },
            launchInstallPermission = { intent -> installPermissionLauncher.launch(intent) },
        )
    }

    private val deviceCompatibilityNotices: DeviceCompatibilityNoticeController by lazy {
        DeviceCompatibilityNoticeController(activity = this)
    }

    private val modelStoragePicker = ModelStoragePicker(this)

    private val inlineDownloadCoordinatorDelegate: Lazy<InlineDownloadCoordinator> = lazy {
        InlineDownloadCoordinator(
            activity = this,
            messages = messages,
            chatAdapter = chatListPort,
            nextMessageId = { messageIdCounter++ },
            removeMessage = ::removeMessage,
            scrollToBottom = ::scrollToBottom,
            enableInput = ::enableInput,
            withDownloadNotification = ::withDownloadNotification,
            onRestorePendingDraft = { clearImageRequest ->
                modelSessionCoordinator.restorePendingDraft(clearImageRequest)
            },
            onDownloadCompleted = { model ->
                val token = conversationLoadToken
                lifecycleScope.launch {
                    lifecycle.withStarted {
                        if (!isFinishing && token == conversationLoadToken) {
                            modelSessionCoordinator.loadModelThenSend(model.id, downloaded = model)
                        }
                    }
                }
            },
            currentConversationToken = { conversationLoadToken },
            onFocusInput = { homeUi.inputController.requestFocus(showKeyboard = false) },
            selectedModelId = { LlamaEngine.getSelectedModel(applicationContext).id },
            confirmModelStorage = modelStoragePicker::ensureConfirmed,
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
            captureReplayTarget = { conversationDrawerController.historyReplay.capture() },
            capturePendingRestoreGeneration = { pendingRestoreState.generation },
            onCompactionRestored = { replayTarget, compactedTurns, capturedGen ->
                pendingRestoreState.clearIfGenerationMatches(capturedGen).also { restored ->
                    if (restored) conversationDrawerController.historyReplay.markRestored(replayTarget, compactedTurns)
                }
            },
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
            shareMarkdown = { markdown -> chatExportCoordinator.shareReplyMarkdown(markdown) },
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
            ui = homeUi.documentUiPort,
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
            onRouteToMedia = { uri -> cancelBackfillAndRun { chatMediaCoordinator.handleSelectedMedia(uri) } },
            onStateChanged = ::refreshSendButtonState,
        )
    }

    private val imageAttachmentCoordinator: ImageAttachmentCoordinator by lazy {
        ImageAttachmentCoordinator(
            activity = this,
            ui = homeUi.imageUiPort,
            onStateChanged = ::refreshSendButtonState,
        )
    }

    private val shareIntentCoordinator: ShareIntentCoordinator by lazy {
        ShareIntentCoordinator(
            activity = this,
            isDrawerOpen = { homeUi.drawerVisible },
            closeDrawer = { closeDrawer() },
            inputPort = inputPort,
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
            confirmModelStorage = modelStoragePicker::ensureConfirmed,
        )
    }

    private val imageToolCoordinatorDelegate = lazy {
        ImageToolCoordinator(
            activity = this,
            imageStackCoordinator = imageStackCoordinator,
            messages = messages,
            chatAdapter = chatListPort,
            nextMessageId = { messageIdCounter++ },
            currentConversationId = { currentConversationId },
            currentConversationLoadToken = { conversationLoadToken },
            isEngineInitialized = { ::engine.isInitialized },
            engineProvider = { engine },
            isModelReady = { isModelReady },
            setModelReady = { isModelReady = it },
            onMarkPendingRestore = { pendingRestoreState.markPending() },
            isInlineBusy = { isInlineDownloading || isInlineModelLoadActive() },
            isReseedBusy = {
                isBusy() || isInlineDownloading || isVideoProcessingActive() || isDocumentExtracting() ||
                    DualStackArbitrator.isLlmActive
            },
            contextRefreshJobProvider = { contextRefreshJob },
            generationJobProvider = { promptExecutionCoordinatorIfReady()?.generationJob },
            setGenerationJob = { promptExecutionCoordinator.generationJob = it },
            onPrepareComposerForImageDraw = {
                homeUi.inputController.clearText()
                homeUi.inputController.clearFocus()
                homeUi.inputController.hideKeyboard()
                collapseAppBar()
                chatScrollPort?.resetForNewOutgoingTurn()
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
                if (!isDestroyed && !isFinishing && !isBusy() && !isLoadingConversation && !homeUi.inputBar.input.enabled) {
                    enableInput(true)
                }
            },
        )
    }
    private val imageToolCoordinator: ImageToolCoordinator by imageToolCoordinatorDelegate

    private val chatMediaCoordinatorDelegate: Lazy<ChatMediaCoordinator> = lazy {
        ChatMediaCoordinator(
            activity = this,
            inputPort = inputPort,
            messages = messages,
            chatAdapter = chatListPort,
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
            onMediaPrefillInvalidated = ::invalidateConversationReplay,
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

    private val liveCameraSheetDelegate = lazy {
        LiveCameraSheetController(
            activity = this,
            onPhoto = { uri ->
                chatMediaCoordinator.pendingSuggestionImagePrompt = null
                cancelBackfillAndRun { chatMediaCoordinator.handleSelectedMedia(uri) }
            },
            onBurst = { frames -> cancelBackfillAndRun { chatMediaCoordinator.prefillCapturedFrames(frames) } },
            onStartVideoCall = { preferFront ->
                requestOrStartOmniVideoCall(preferFrontCamera = preferFront)
            },
        )
    }
    private val liveCameraSheetController by liveCameraSheetDelegate
    private val omniVoiceSheetDelegate: Lazy<OmniVoiceSheetController> = lazy {
        OmniVoiceSheetController(
            activity = this,
            onTranscription = { text, model -> sendVoiceTranscription(text, omniConversationId, model) },
            onSpokenReply = ::appendCallTurn,
            onUserTurnTranscribed = ::onCallUserTurnTranscribed,
            onUserTurnBackfillFallback = ::onCallUserTurnBackfillFallback,
            onToolActivity = { _, summary -> appendCallTurn("", summary) },
            onSessionStateChanged = ::refreshSendButtonState,
            onRecap = ::appendCallRecap,
            onSessionIdle = ::onOmniVoiceIdle,
        )
    }
    private val omniVoiceSheetController: OmniVoiceSheetController by omniVoiceSheetDelegate
    private val omniVideoCallDelegate: Lazy<OmniVideoCallController> = lazy {
        OmniVideoCallController(
            activity = this,
            onSpokenReply = ::appendCallTurn,
            onUserTurnTranscribed = ::onCallUserTurnTranscribed,
            onUserTurnBackfillFallback = ::onCallUserTurnBackfillFallback,
            onToolActivity = { _, summary -> appendCallTurn("", summary) },
            onRecap = ::appendCallRecap,
            onSessionStateChanged = {
                refreshSendButtonState()
                restorePendingConversationIfReady()
            },
            onTranscriptFinished = ::scrollToBottom,
            onRetryScreenShare = {
                requestOrStartOmniVideoCall(startWithCameraOn = false, shareScreen = true)
            },
            requestCameraPermission = { result ->
                if (pendingOmniCameraPermission == null) {
                    pendingOmniCameraPermission = result
                    requestOmniCameraPermission.launch(Manifest.permission.CAMERA)
                }
            },
        )
    }
    private val omniVideoCallController by omniVideoCallDelegate
    private data class OmniCallRequest(
        val model: ModelInfo,
        val preferFrontCamera: Boolean,
        val startWithCameraOn: Boolean,
        val shareScreen: Boolean = false,
    )

    private var pendingOmniCall: OmniCallRequest? = null
    private var pendingOmniCameraPermission: ((Boolean) -> Unit)? = null

    private val promptExecutionCoordinatorDelegate: Lazy<ChatPromptExecutionCoordinator> = lazy {
        ChatPromptExecutionCoordinator(
            activity = this,
            inputPort = inputPort,
            messages = messages,
            chatAdapter = chatListPort,
            chatScroll = requireNotNull(chatScrollPort),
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
            capturePendingRestore = { pendingRestoreState.capture() },
            onClearPendingRestoreIfGenerationMatches = { gen ->
                pendingRestoreState.clearIfGenerationMatches(gen)
            },
            onMarkPendingRestore = { pendingRestoreState.markPending() },
            isImageMode = ::isImageMode,
            isH3VideoMode = ::isH3VideoMode,
            isOmniDuplexMode = { isOmniDuplexMode() },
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
            onOutgoingTurn = { readAloud.stop() },
            onReplyCompleted = { id, text -> if (canReadAloud()) readAloud.speakIfAutoEnabled(id, text) },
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
                    text = homeUi.inputText(),
                    imageStaged = currentImageStage() !is ImageAttachmentStage.Empty,
                    documentAttached = hasAttachedDocument(),
                    documentExtracting = isDocumentExtracting(),
                )
            },
            inputPort = inputPort,
            messages = messages,
            chatAdapter = chatListPort,
            chatScroll = requireNotNull(chatScrollPort),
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
            pendingRestore = pendingRestoreState,
            awaitPostCallRelease = {
                cancelOmniBackfill()
                awaitOmniPostCallReleased()
            },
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
            onRestoreDraftText = ::restoreComposerDraft,
            onEnableInput = ::enableInput,
            onShowLoading = { show -> showLoading(show) },
            onToolbarModelSelected = {
                cancelOmniBackfill()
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
            onPersistConversation = ::persistCurrentConversation,
            onRestoreCurrentConversationHistory = ::restorePendingConversationIfReady,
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
        ::homeUi.isInitialized && documentAttachmentCoordinator.isExtractingDocument

    private fun hasAttachedDocument(): Boolean =
        ::homeUi.isInitialized && documentAttachmentCoordinator.attachedDocument != null

    private fun clearAttachedDocument() {
        if (::homeUi.isInitialized) {
            documentAttachmentCoordinator.clearAttachedDocument()
        }
    }

    private fun isImageStaging(): Boolean =
        ::homeUi.isInitialized && imageAttachmentCoordinator.isLoading

    private fun currentImageStage(): ImageAttachmentStage =
        if (::homeUi.isInitialized) {
            imageAttachmentCoordinator.stage
        } else {
            ImageAttachmentStage.Empty
        }

    private fun clearStagedImage() {
        if (::homeUi.isInitialized) {
            imageAttachmentCoordinator.clearStagedImage()
        }
    }

    private fun clearStagedImageIfIncompatible(
        visionAvailable: Boolean,
        imageMode: Boolean = isImageMode(),
    ) {
        if (::homeUi.isInitialized) {
            imageAttachmentCoordinator.clearIfIncompatibleModel(visionAvailable, imageMode)
        }
    }

    private fun cancelActiveImagePrefill() {
        if (chatMediaCoordinatorDelegate.isInitialized()) {
            chatMediaCoordinator.cancelActiveImagePrefill()
            chatMediaCoordinator.cancelActiveVideoPrefill()
        }
    }

    @Suppress("DEPRECATION")
    private fun configureSystemBars() {
        val dark = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
            Configuration.UI_MODE_NIGHT_YES
        window.statusBarColor = Color.TRANSPARENT
        window.navigationBarColor = Color.TRANSPARENT
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            window.isNavigationBarContrastEnforced = false
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            val attrs = window.attributes
            attrs.layoutInDisplayCutoutMode =
                WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
            window.attributes = attrs
        }
        WindowInsetsControllerCompat(window, window.decorView).apply {
            isAppearanceLightStatusBars = !dark
            isAppearanceLightNavigationBars = !dark
        }
    }

    override fun onConfigurationChanged(newConfig: android.content.res.Configuration) {
        super.onConfigurationChanged(newConfig)
        if (localeSync.onConfigurationChanged(this)) return
        updateWindowOrientation(newConfig)
        if (::modelSelectorAnchor.isInitialized) {
            val params = modelSelectorAnchor.layoutParams
            val height = modelSelectorAnchorHeight()
            if (params.height != height) {
                params.height = height
                modelSelectorAnchor.layoutParams = params
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        modelStoragePicker.restore()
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

        homeComposeView = ComposeView(this)
        setContentView(homeComposeView)
        lifecycleScope.launch {
            (application as MiniCPMApplication).isInBackground.collect { inBackground ->
                if (omniVideoCallDelegate.isInitialized()) omniVideoCallController.onBackgroundChanged(inBackground)
            }
        }
        updateWindowOrientation(resources.configuration)

        // Edge-to-edge: keep the Compose root full-bleed and let HomeScreen own
        // system-bar, cutout and IME insets so the drawer can extend behind the
        // status bar while the chat column keeps its safe-area padding.
        WindowCompat.setDecorFitsSystemWindows(window, false)
        val chatCanvas = ContextCompat.getColor(this, R.color.chat_canvas)
        window.decorView.setBackgroundColor(chatCanvas)
        configureSystemBars()

        LlamaEngine.migrateLegacyLayoutIfNeeded(applicationContext)

        initViews()
        refreshChatCapabilityToggles(LlamaEngine.getSelectedModel(applicationContext))
        syncSelectedModelUi()
        setupRecyclerView()
        restoreComposerDraft(savedInstanceState)
        restoreListAndDrawerState(savedInstanceState)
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
        if (pendingRestoredDrawerOpen) {
            pendingRestoredDrawerOpen = false
            openDrawer()
        }

        lifecycleScope.launch {
            HtpLifecycleDefenseManager.thermalUnloadEvents.collect {
                if (isDestroyed || isFinishing) return@collect
                handleForegroundThermalUnload()
            }
        }
        setupClickListeners()
        attachHomeComposeContent()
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
        homeUi = HomeUiStateHolder(
            versionLabel = getString(R.string.version_label, UpdateChecker.installedVersionName(this))
        )
        homeUi.onInputTextChanged = { refreshSendButtonState() }
        inputPort = homeUi.inputController
        rolePresetSheetController.setDrawerBadgeListener { name ->
            homeUi.drawerRoleBadge = HomeDrawerRoleBadge(name)
        }
        localApiStatusCapsule = LocalApiStatusCapsule(
            activity = this,
            uiPort = LocalApiCapsuleUiPort { state -> homeUi.localApiCapsule = state },
            engineProvider = { if (::engine.isInitialized) engine else null },
        )
        imageApiStatusCapsule = ImageApiStatusCapsule(
            activity = this,
            uiPort = LocalApiCapsuleUiPort { state -> homeUi.imageApiCapsule = state },
        )
        imageApiCapsuleObserverJob?.cancel()
        imageApiCapsuleObserverJob = lifecycleScope.launch {
            ImageLocalApiController.runningInfoFlow.collect { info ->
                imageApiStatusCapsule.render(info)
            }
        }
        lifecycleScope.launch {
            DualStackArbitrator.activeStackFlow.collect { stack ->
                if (stack == DualStackArbitrator.ActiveStack.IDLE &&
                    !isBusy() &&
                    !isLoadingConversation
                ) {
                    val restoring = isActivityResumed && restorePendingConversationIfReady()
                    if (!restoring && !homeUi.inputBar.input.enabled) {
                        enableInput(true)
                    }
                }
            }
        }
        val content = findViewById<ViewGroup>(android.R.id.content)
        modelSelectorAnchor = View(this).apply {
            isFocusable = false
            isClickable = false
            importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
        }
        content.addView(
            modelSelectorAnchor,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                modelSelectorAnchorHeight(),
                Gravity.TOP,
            ),
        )
        ViewCompat.setOnApplyWindowInsetsListener(modelSelectorAnchor) { v, insets ->
            val safe = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
            )
            val lp = v.layoutParams as? FrameLayout.LayoutParams
            if (lp != null &&
                (lp.topMargin != safe.top || lp.leftMargin != safe.left || lp.rightMargin != safe.right)
            ) {
                lp.topMargin = safe.top
                lp.leftMargin = safe.left
                lp.rightMargin = safe.right
                v.layoutParams = lp
            }
            insets
        }
        onBackPressedDispatcher.addCallback(this, drawerBackCallback)
    }

    private fun modelSelectorAnchorHeight(): Int =
        (56f * resources.displayMetrics.density).roundToInt()

    private fun showLoading(show: Boolean, textRes: Int = R.string.status_loading) {
        homeUi.loading = if (show) {
            HomeScreenLoadingState(visible = true, message = getString(textRes))
        } else {
            HomeScreenLoadingState(visible = false)
        }
    }

    private fun setupRecyclerView() {
        homeMarkdownRenderers = HomeMarkdownRenderers(
            MarkdownRenderer.create(this), MarkdownRenderer.createStreaming(this),
        )
        homeListState = LazyListState()
        homeScrollController = HomeChatScrollController(
            isHostAlive = { isActivityStarted && !isDestroyed && !isFinishing },
        )
        homeChatListState = HomeChatListState(
            onStreamingRender = { homeScrollController.followStreamingIfAtBottom() },
        )
        chatListPort = homeChatListState
        chatScrollPort = ComposeChatScrollPort(homeScrollController, homeChatListState)
        homeChatListCallbacks = HomeChatListCallbacks(
            onSuggestionClick = { suggestion ->
                if (isVideoProcessingActive()) {
                    Toast.makeText(this, R.string.toast_wait_video, Toast.LENGTH_SHORT).show()
                } else {
                    homeUi.setInputText(suggestion)
                    handleUserInput()
                }
            },
            onSuggestionImageClick = {
                when {
                    isBusy() -> explainBusy()
                    isVideoProcessingActive() ->
                        Toast.makeText(this, R.string.toast_wait_video, Toast.LENGTH_SHORT).show()
                    else -> {
                        cancelOmniBackfill()
                        chatMediaCoordinator.pendingSuggestionImagePrompt = getString(R.string.suggestion_2)
                        triggerVisionPrewarmIfEligible("suggestion_picker_open")
                        getMedia.launch(arrayOf("image/*"))
                    }
                }
            },
            onWelcomeVideoCallClick = { requestOrStartOmniVideoCall() },
            onWelcomeVoiceCallClick = { requestOrStartOmniVideoCall(startWithCameraOn = false) },
            onCallRecapAction = ::runRecapAction,
            onStopClick = {
                requestGenerationStop()
                if (imageToolCoordinatorDelegate.isInitialized()) imageToolCoordinator.stopGeneration()
            },
            onDownloadAction = { prompt, action ->
                inlineDownloadCoordinator.onAction(prompt, action)
            },
            onImageClick = { path -> ImageViewer.show(this, path) },
            onImageLongClick = { path -> ImageViewer.saveToGallery(this, path) },
            onCopyResponse = { response ->
                val message = try {
                    val clipboard = checkNotNull(getSystemService(ClipboardManager::class.java))
                    clipboard.setPrimaryClip(ClipData.newPlainText(getString(R.string.copy_response), response))
                    R.string.response_copied
                } catch (_: RuntimeException) {
                    R.string.response_copy_failed
                }
                Toast.makeText(this, message, Toast.LENGTH_SHORT).show()
            },
            onReplyFile = { anchor, row, markdown ->
                replyFileCoordinator.show(anchor, row, markdown)
            },
            onSpeakClick = { item ->
                if (canReadAloud()) readAloud.toggleSpeak(item.id, item.text)
            },
            onImageErrorClick = { message ->
                val clipboard = getSystemService(ClipboardManager::class.java)
                clipboard?.setPrimaryClip(ClipData.newPlainText("MobiInfer image error", message))
                Toast.makeText(this, R.string.image_error_copied, Toast.LENGTH_SHORT).show()
            },
            imageReseedAction = { item -> imageToolCoordinator.imageReseedAction(item) },
        )
        lifecycleScope.launch {
            readAloud.speakingMessageId.collect(homeChatListState::setSpeakingMessage)
        }
        lifecycleScope.launch {
            combine(
                LlamaEngine.backendProbedFlow,
                LlamaEngine.htpLoadRejectedFlow,
                LlamaEngine.htpProbeCrashedFallbackFlow,
            ) { probed, _, _ -> probed }.collect { probed ->
                val index = homeChatListState.currentList.indexOfFirst { it is ChatMessage.WelcomeCard }
                if (index >= 0) homeChatListState.notifyItemChanged(index)
                if (probed) {
                    deviceCompatibilityNotices.maybeShowNotices()
                }
            }
        }
        setupConversationDrawer()
    }

    // -------------------------------------------------------- conversation drawer

    private fun setupConversationDrawer() {
        val controller = conversationDrawerController
        val port = ComposeConversationDrawerUiPort(
            onRender = { content -> homeUi.drawerContent = content },
            onCloseDrawer = { closeDrawer() },
        )
        controller.setup(port)
    }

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
                chatListPort.clearActiveAiMessage()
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
        readAloud.stop()
        restoreScrollJob?.cancel()
        val restoredIndex = pendingRestoredListIndex
        val restoredOffset = pendingRestoredListOffset
        pendingRestoredListIndex = null
        pendingRestoredListOffset = 0
        // Switching conversations must abort the in-flight generation; otherwise
        // it keeps running against a cleared message list (wasted compute, and
        // the new chat's input stays disabled until it finishes). The draw goes
        // with it: its result would otherwise land in the new conversation.
        cancelOmniBackfill()
        cancelBottomSettleAnchor()
        detachInlineSend()
        cancelActiveGeneration()
        cancelActiveImagePrefill()
        cancelImageJob()
        resetManualCompactionState(cancelInFlight = true)
        conversationLoadJob?.cancel()
        val loadToken = ++conversationLoadToken
        if (::homeChatListState.isInitialized) {
            homeChatListState.setConversationListToken(loadToken)
        }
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
                    isOmniDuplex = isOmniDuplexMode(selectedModel),
                )
            )
            messageIdCounter = 1L
            chatListPort.submitList(messages.toList())
            // Cancellation can return before a native turn finishes writing its state.
            // Keep the reset pending until the resident model is ready again.
            val state = if (::engine.isInitialized) engine.state.value else null
            pendingRestoreState.setPending(
                state is LlamaState.ModelReady ||
                    state is LlamaState.PrefillingImage ||
                    state is LlamaState.ProcessingUserPrompt ||
                    state is LlamaState.Generating ||
                    state is LlamaState.ProcessingSystemPrompt
            )
            if (pendingRestoreState.isPending && state !is LlamaState.ModelReady) {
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
        pendingRestoreState.clearUnconditionally()
        messages.clear()
        chatListPort.submitList(emptyList())
        enableInput(false)
        conversationLoadJob = lifecycleScope.launch {
            awaitOmniPostCallReleased()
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
                        isOmniDuplex = isOmniDuplexMode(selectedModel),
                    )
                )
            }
            messages.addAll(loaded.rows)
            messageIdCounter = (loaded.rows.maxOfOrNull { it.id } ?: 0L) + 1L
            imagesCompletedDuringLoad.forEach { addCompletedImage(it) }
            imagesCompletedDuringLoad.clear()
            chatListPort.submitList(messages.toList())
            restorePendingListScrollIfNeeded(restoredIndex, restoredOffset)
            conversationDrawerController.submitList(list, currentConversationId)

            pendingRestoreState.setPending(restoreContext)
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

    private fun ensureCurrentConversationId(): String =
        ConversationReplay.ensureConversationId(currentConversationId).also { currentConversationId = it }

    private fun restorePendingConversationIfReady(): Boolean {
        if (!pendingRestoreState.isPending || isFinishing || isDestroyed ||
            pendingBackfillAction || isBusy() || isOmniPostCallFinishing() || isVideoProcessingActive() ||
            (chatMediaCoordinatorDelegate.isInitialized() && chatMediaCoordinator.isImagePrefilled) ||
            !::engine.isInitialized ||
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
        if (!voiceTranscriptions.isEmpty && isActivityResumed) {
            scheduleVoiceTranscriptionDelivery()
            return false
        }
        return restoreCurrentConversationHistory()
    }

    private fun restoreCurrentConversationHistory(): Boolean {
        val replay = conversationDrawerController.historyReplay
        val target = replay.capture() ?: return false
        val restoreGen = pendingRestoreState.beginInFlightRestore() ?: return false
        resetManualCompactionState()
        val prev = contextRefreshJob
        enableInput(false)
        contextRefreshJob = lifecycleScope.launch(Dispatchers.Main) {
            val selfJob = coroutineContext[Job]
            try {
                prev?.join()
                if (!engine.isReady) {
                    return@launch
                }
                replay.restoreFromMemory(target) { turns ->
                    val toolEnabled = LlamaEngine.isImageToolEnabled(applicationContext)
                    if (agentToolsCoordinator.isAnyToolEnabled()) {
                        agentToolsCoordinator.syncAndDiscoverEnabledMcpServers()
                    }
                    val toolSchemas = agentToolsCoordinator.composeToolSchemasJson(toolEnabled)
                    val prompt = withContext(Dispatchers.Main) { chatSystemPrompt() }
                    if (turns.isEmpty()) {
                        // A draft or an all-excluded history still needs to discard the old session.
                        engine.resetContextWithSystemPrompt(prompt, toolEnabled, toolSchemas)
                    } else {
                        engine.resetAndRestoreConversation(
                            turns = turns,
                            systemPrompt = prompt,
                            toolEnabled = toolEnabled,
                            toolSchemasOverride = toolSchemas,
                        )
                    }
                }
                if (replay.isCurrent(target)) {
                    pendingRestoreState.clearIfGenerationMatches(restoreGen)
                }
                refreshConversationList()
            } catch (e: CancellationException) {
                throw e
            } catch (e: DualStackBusyException) {
                Log.i(TAG, "Deferring conversation history restore while image stack is busy: ${e.message}")
            } catch (e: Exception) {
                Log.e(TAG, "Failed to restore conversation history", e)
                if (replay.isCurrent(target)) {
                    if (e is java.io.IOException) showConversationStorageError()
                    else ChatStreamErrorFormatter.showChatModelLoadError(this@MainActivity, e)
                }
            } finally {
                withContext(NonCancellable + Dispatchers.Main) {
                    pendingRestoreState.endInFlightRestore(restoreGen)
                    if (contextRefreshJob === selfJob) {
                        contextRefreshJob = null
                        val superseded = pendingRestoreState.generation != restoreGen
                        if (!(superseded && restorePendingConversationIfReady()) && engine.isReady && !isBusy()) {
                            enableInput(true)
                        }
                    }
                }
            }
        }
        return true
    }

    // The fresh-draft path owns the engine reset, including after the last deletion.
    private fun openFreshDraft() {
        pendingRestoredListIndex = null
        pendingRestoredListOffset = 0
        openConversation(ConversationStore.newDraftId(), restoreContext = false, isFreshDraft = true)
    }

    private fun startNewConversation() {
        openFreshDraft()
        closeDrawer()
    }

    private suspend fun prepareFirstTurnContextBeforeImagePrefill(pendingUserMessageId: Long) {
        val pendingRefresh = withContext(Dispatchers.Main) {
            cancelOmniBackfill()
            awaitOmniPostCallReleased()
            contextRefreshJob
        }
        pendingRefresh?.join()
        check(::engine.isInitialized && engine.isReady) { "Cannot prefill media before the model is ready" }
        val replay = conversationDrawerController.historyReplay
        val (replayTarget, capturedGen, syncPlan) = withContext(Dispatchers.Main) {
            val (wasPendingRestore, gen) = pendingRestoreState.capture()
            val target = replay.capture()
            val priorTurns = if (wasPendingRestore) {
                replay.snapshotHistoryTurns(setOf(pendingUserMessageId))
            } else {
                emptyList()
            }
            val plan = ChatPromptExecutionCoordinator.planPreTurnContextSync(
                pendingRestore = wasPendingRestore,
                priorTurns = priorTurns,
                isFirstUserTurn = replay.isFirstUserTurn(wasPendingRestore),
                resetStatsForTextOnlyTurn = true,
                appliedSystemPrompt = engine.appliedSystemPrompt,
                expectedSystemPrompt = expectedChatSystemPrompt(),
                hasCommittedTurns = engine.hasCommittedConversationTurns,
            )
            Triple(target, gen, plan)
        }
        ChatPromptExecutionCoordinator.executePreTurnContextSync(
            plan = syncPlan,
            resetAndRestore = { turns ->
                val toolEnabled = LlamaEngine.isImageToolEnabled(applicationContext)
                if (agentToolsCoordinator.isAnyToolEnabled()) {
                    agentToolsCoordinator.syncAndDiscoverEnabledMcpServers()
                }
                val toolSchemas = agentToolsCoordinator.composeToolSchemasJson(toolEnabled)
                val prompt = withContext(Dispatchers.Main) { chatSystemPrompt() }
                engine.resetAndRestoreConversation(
                    turns = turns,
                    systemPrompt = prompt,
                    toolEnabled = toolEnabled,
                    toolSchemasOverride = toolSchemas,
                )
            },
            resetEmptyContext = {
                val toolEnabled = LlamaEngine.isImageToolEnabled(applicationContext)
                if (agentToolsCoordinator.isAnyToolEnabled()) {
                    agentToolsCoordinator.syncAndDiscoverEnabledMcpServers()
                }
                val toolSchemas = agentToolsCoordinator.composeToolSchemasJson(toolEnabled)
                val prompt = withContext(Dispatchers.Main) { chatSystemPrompt() }
                engine.resetContextWithSystemPrompt(prompt, toolEnabled, toolSchemas)
            },
            onSuccess = { restoredTurns ->
                withContext(Dispatchers.Main) {
                    if (replayTarget != null && !replay.isCurrent(replayTarget)) {
                        throw CancellationException("Conversation changed")
                    }
                    if (!pendingRestoreState.clearIfGenerationMatches(capturedGen)) {
                        error("Conversation history changed during media context sync")
                    }
                    replay.markRestored(replayTarget, restoredTurns)
                }
            },
            onSoftPromptRefreshFailure = { e ->
                Log.w(TAG, "Failed to refresh system prompt before image prefill", e)
            },
        )
    }

    private fun clearEngineContext() {
        if (!::engine.isInitialized) return
        if (isOmniPostCallFinishing()) {
            cancelOmniBackfill()
            pendingRestoreState.markPending()
            return
        }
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
            pendingRestoreState.markPending()
            return
        }
        val clearGen = pendingRestoreState.markPending()
        val prev = contextRefreshJob
        resetManualCompactionState()
        enableInput(false)
        contextRefreshJob = lifecycleScope.launch(Dispatchers.IO) {
            val selfJob = coroutineContext[Job]
            try {
                prev?.join()
                if (!engine.isReady) {
                    withContext(NonCancellable + Dispatchers.Main) {
                        pendingRestoreState.markPendingIfGenerationMatches(clearGen)
                    }
                    return@launch
                }
                val toolEnabled = LlamaEngine.isImageToolEnabled(applicationContext)
                if (agentToolsCoordinator.isAnyToolEnabled()) {
                    agentToolsCoordinator.syncAndDiscoverEnabledMcpServers()
                }
                val toolSchemas = agentToolsCoordinator.composeToolSchemasJson(toolEnabled)
                val prompt = withContext(Dispatchers.Main) { chatSystemPrompt() }
                engine.resetContextWithSystemPrompt(prompt, toolEnabled, toolSchemas)
                withContext(Dispatchers.Main) {
                    pendingRestoreState.clearIfGenerationMatches(clearGen)
                }
                CriticalLog.log("chat", "context cleared and system prompt re-applied")
            } catch (e: CancellationException) {
                throw e
            } catch (e: DualStackBusyException) {
                Log.i(TAG, "Deferring clearContext while image stack is busy: ${e.message}")
                withContext(NonCancellable + Dispatchers.Main) {
                    pendingRestoreState.markPendingIfGenerationMatches(clearGen)
                }
            } catch (e: Exception) {
                Log.w(TAG, "clearContext failed", e)
                CriticalLog.log("chat", "clearContext failed: ${e.javaClass.simpleName}")
                withContext(NonCancellable + Dispatchers.Main) {
                    pendingRestoreState.markPendingIfGenerationMatches(clearGen)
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

    private fun confirmDeleteConversations(ids: Set<String>) {
        if (ids.isEmpty() || conversationDrawerController.isDeletingConversations ||
            conversationDrawerController.isExportingConversations
        ) return
        if (isDestroyed || isFinishing || !::homeUi.isInitialized) return
        pendingDeleteConversationIds = ids
        homeUi.confirmDialog = HomeConfirmDialogState(
            title = getString(R.string.delete_conversation_title),
            message = if (ids.size == 1) {
                getString(R.string.delete_conversation_confirm)
            } else {
                getString(R.string.delete_conversations_confirm, ids.size)
            },
            confirmText = getString(R.string.delete),
            dismissText = getString(R.string.cancel),
            // Batch select-all is L3; a single remaining chat stays L2.
            countdownSeconds = if (conversationDrawerController.allChecked && ids.size > 1) 3 else 0,
        )
    }

    private fun confirmDialogConfirmed() {
        val ids = pendingDeleteConversationIds
        pendingDeleteConversationIds = emptySet()
        if (::homeUi.isInitialized) homeUi.confirmDialog = null
        executeConfirmedDeleteConversations(ids)
    }

    private fun dismissConfirmDialog() {
        pendingDeleteConversationIds = emptySet()
        if (::homeUi.isInitialized) homeUi.confirmDialog = null
    }

    internal fun executeConfirmedDeleteConversations(ids: Set<String>) {
        if (ids.isEmpty() || conversationDrawerController.isDeletingConversations ||
            conversationDrawerController.isExportingConversations
        ) return
        // A closed call can still publish its final turn or recap during teardown.
        // Detach before drawer UI updates or async IO so late callbacks cannot recreate it.
        if (omniConversationId in ids) omniConversationId = null
        conversationDrawerController.isDeletingConversations = true
        conversationDrawerController.setSelecting(false)
        conversationDrawerController.updateSelectionControls()

        val current = currentConversationId
        val deleteToken = if (current in ids) {
            // Silence callbacks and detach so queued checkpoints cannot recreate the chat.
            cancelBottomSettleAnchor()
            detachInlineSend()
            cancelOmniBackfill()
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
            chatListPort.submitList(emptyList())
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

    private fun setupClickListeners() {
        homeCallbacks = HomeScreenCallbacks(
            topChrome = HomeTopChromeCallbacks(
                onMenuClick = { openDrawer() },
                onNewChatClick = { startNewConversation() },
                onModelSelectClick = { showModelSelector() },
                onLanguageClick = { showLanguagePicker() },
                onSettingsClick = {
                    navigatingInternalActivity = true
                    startActivity(Intent(this, ModelManagerActivity::class.java))
                },
                onLocalApiTriggerClick = { localApiStatusCapsule.onTriggerClick() },
                onLocalApiCopyClick = { localApiStatusCapsule.onCopyClick() },
                onLocalApiStopClick = { localApiStatusCapsule.onStopClick() },
                onImageApiTriggerClick = { imageApiStatusCapsule.onTriggerClick() },
                onImageApiCopyClick = { imageApiStatusCapsule.onCopyClick() },
                onImageApiStopClick = { imageApiStatusCapsule.onStopClick() },
            ),
            input = HomeInputBarCallbacks(
                onInputValueChange = { value -> homeUi.updateInputValue(value) },
                onInputFocusChanged = { hasFocus ->
                    composerFocused = hasFocus
                    if (hasFocus) {
                        collapseAppBar()
                    }
                },
                onThinkClick = {
                    val next = !LlamaEngine.getEnableThinking(this)
                    if (::engine.isInitialized) {
                        engine.setEnableThinking(next)
                    } else {
                        LlamaEngine.setEnableThinkingPref(applicationContext, next)
                    }
                    refreshThinkButton()
                },
                onWebSearchClick = {
                    val next = !AgentToolsPrefsStore.load(applicationContext).webSearchEnabled
                    AgentToolsPrefsStore.setWebSearchEnabled(applicationContext, next)
                    homeUi.updateInput { st -> st.copy(webSearch = st.webSearch.copy(checked = next)) }
                    unloadForStaleToolPromptIfIdle()
                },
                onRemoveDocumentClick = { clearAttachedDocument() },
                onExpandDocumentContextClick = { homeUi.documentExpandAction?.invoke() },
                onRemoveImageClick = { clearStagedImage() },
                onVoiceModeToggleClick = {
                    if (useVoiceInput) releaseHeldVoiceTurn(discard = true)
                    useVoiceInput = !useVoiceInput
                    if (useVoiceInput) hideComposerKeyboard()
                    refreshSendButtonState()
                    if (!useVoiceInput && homeUi.inputBar.input.enabled) {
                        homeUi.inputController.requestFocus(showKeyboard = true)
                    }
                },
                onHoldToTalkStart = {
                    if (heldVoiceTurn != null) releaseHeldVoiceTurn(discard = true)
                    val started = startHeldVoiceTurn()
                    refreshSendButtonState()
                    started
                },
                onHoldToTalkCancelChanged = { cancelled ->
                    cancelHoldOnRelease = cancelled
                    updateRecordingHint()
                    window.decorView.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                    refreshSendButtonState()
                },
                onHoldToTalkEnd = { cancelled ->
                    releaseHeldVoiceTurn(discard = cancelled)
                    refreshSendButtonState()
                },
                onHoldToTalkClick = {
                    if (heldVoiceTurn == null) startHeldVoiceTurn()
                    else releaseHeldVoiceTurn(discard = false)
                    refreshSendButtonState()
                },
                onDocumentClick = {
                    when {
                        isBusy() -> explainBusy()
                        isDocumentExtracting() ->
                            Toast.makeText(this, R.string.doc_wait_extracting, Toast.LENGTH_SHORT).show()
                        else -> {
                            cancelOmniBackfill()
                            getDocument.launch(DocumentTextExtractor.PICKER_MIME_TYPES)
                        }
                    }
                },
                onImageClick = {
                    when {
                        isBusy() -> explainBusy()
                        isVideoProcessingActive() ->
                            Toast.makeText(this, R.string.toast_wait_video, Toast.LENGTH_SHORT).show()
                        else -> {
                            cancelOmniBackfill()
                            if (chatMediaCoordinatorDelegate.isInitialized()) {
                                chatMediaCoordinator.pendingSuggestionImagePrompt = null
                            }
                            triggerVisionPrewarmIfEligible("picker_open")
                            getMedia.launch(arrayOf("image/*", "video/*"))
                        }
                    }
                },
                onCameraClick = {
                    if (isBusy() || isVideoProcessingActive()) {
                        explainBusy()
                    } else if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                        cancelOmniBackfill()
                        showLiveCamera()
                    } else {
                        cancelOmniBackfill()
                        requestCameraPermission.launch(Manifest.permission.CAMERA)
                    }
                },
                onOmniVoiceClick = { requestOrStartOmniVoice() },
                onVideoCallClick = { requestOrStartOmniVideoCall() },
                onOmniVideoCallClick = { showOmniCallChoices() },
                onSendClick = {
                    if (isBusy()) explainBusy() else handleUserInput()
                },
                onBarBoundsChanged = { bounds -> inputBarBounds = bounds },
            ),
            drawer = object : HomeDrawerCallbacks {
                override fun onNewConversation() {
                    startNewConversation()
                }

                override fun onOpenConversation(conversationId: String) {
                    conversationDrawerController.onConversationClicked(conversationId)
                }

                override fun onDeleteConversation(conversationId: String) {
                    conversationDrawerController.onConversationDeleteClicked(conversationId)
                }

                override fun onRenameConversation(conversationId: String) {
                    conversationDrawerController.onConversationRenameClicked(conversationId)
                }

                override fun onToggleSelectMode() {
                    conversationDrawerController.onSelectModeClick()
                }

                override fun onToggleSelectAll() {
                    conversationDrawerController.onSelectAllClick()
                }

                override fun onBulkDelete() {
                    conversationDrawerController.onBulkDeleteClick()
                }

                override fun onBulkExport() {
                    conversationDrawerController.onBulkExportClick()
                }

                override fun onToggleConversationSelection(conversationId: String) {
                    conversationDrawerController.onConversationSelectionToggled(conversationId)
                }

                override fun onMultiSelectConversation(conversationId: String) {
                    conversationDrawerController.onConversationMultiSelectClicked(conversationId)
                }

                override fun onOpenRolePresets() {
                    closeDrawer()
                    rolePresetSheetController.show()
                }

                override fun onCompactContext() {
                    closeDrawer()
                    cancelBackfillAndRun { contextCompactionCoordinator.compactActiveConversation() }
                }

                override fun onExportConversation(conversationId: String) {
                    closeDrawer()
                    exportConversation(conversationId)
                }

                override fun onLanguageClick() {
                    closeDrawer()
                    showLanguagePicker()
                }

                override fun onCheckForUpdates() {
                    closeDrawer()
                    otaUpdateCoordinator.checkForUpdates(manual = true)
                }
            },
            onDrawerDismissRequest = { closeDrawer() },
            onConfirmDialogConfirm = ::confirmDialogConfirmed,
            onConfirmDialogDismiss = ::dismissConfirmDialog,
        )
    }

    private fun showLanguagePicker() {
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

    private fun attachHomeComposeContent() {
        homeComposeView.setContent {
            HomeScreen(
                homeUi = homeUi,
                callbacks = homeCallbacks,
                chatListState = homeChatListState,
                markdownRenderers = homeMarkdownRenderers,
                chatListCallbacks = homeChatListCallbacks,
                listState = homeListState,
                scrollController = homeScrollController,
                isHostAlive = { isActivityStarted && !isDestroyed && !isFinishing },
            )
        }
    }

    private fun openDrawer() {
        refreshConversationList()
        rolePresetSheetController.refreshDrawerBadge()
        // The exact eligibility plan needs a full deterministic fold; run it
        // off the main thread so opening the drawer never blocks on long history.
        // Keep the previous state while pending: resetting to false here made a
        // ready conversation blink 1.0 -> 0.5 -> 1.0. Obvious negatives are
        // reported synchronously by requestCanCompactNow; only its callback
        // writes the state for the deferred path.
        contextCompactionCoordinator.requestCanCompactNow { canCompact ->
            if (!isDestroyed && !isFinishing && ::homeUi.isInitialized) {
                homeUi.drawerCompactContext = HomeDrawerCompactContextState(canCompact)
            }
        }
        homeUi.drawerVisible = true
        drawerBackCallback.isEnabled = homeUi.drawerVisible
    }

    private fun closeDrawer() {
        if (::homeUi.isInitialized) {
            homeUi.drawerVisible = false
        }
        drawerBackCallback.isEnabled = false
        conversationDrawerController.onDrawerClosed()
    }

    private fun exportConversation(conversationId: String) {
        if (exportConversationJob?.isActive == true ||
            conversationDrawerController.isExportingConversations
        ) return
        val isActiveConversation = currentConversationId == conversationId
        val activeMessagesSnapshot = if (isActiveConversation) {
            conversationDrawerController.currentConversationMessages()
        } else {
            emptyList()
        }
        val model = LlamaEngine.getSelectedModel(applicationContext)
        val modelName = if (model.isLocal) {
            ModelFamilyGroup.localizedDisplayName(this, model)
        } else {
            model.displayName
        }
        val appCtx = applicationContext
        exportConversationJob = lifecycleScope.launch {
            val storedMeta = withContext(ConversationStore.ioDispatcher) {
                ConversationStore.findMeta(appCtx, conversationId)
            }
            if (isDestroyed || isFinishing) return@launch
            val messagesToExport = if (isActiveConversation) {
                if (currentConversationId != conversationId) return@launch
                activeMessagesSnapshot
            } else {
                withContext(ConversationStore.ioDispatcher) {
                    ConversationStore.loadForReplay(appCtx, conversationId, loaded = null).orEmpty()
                }
            }
            if (isDestroyed || isFinishing) return@launch
            val exportTitle = storedMeta?.takeUnless { ConversationStore.isUntitled(it) }?.title
            chatExportCoordinator.exportConversationMarkdown(
                messages = messagesToExport,
                modelName = modelName,
                conversationTitle = exportTitle,
            )
        }
    }

    private fun exportConversationsZip(ids: Set<String>) {
        if (ids.isEmpty() || exportConversationJob?.isActive == true ||
            exportConversationsJob?.isActive == true
        ) {
            conversationDrawerController.setExportingConversations(false)
            return
        }
        val activeId = currentConversationId
        val activeMessagesSnapshot = if (activeId != null && activeId in ids) {
            conversationDrawerController.currentConversationMessages().toList()
        } else {
            emptyList()
        }
        val model = LlamaEngine.getSelectedModel(applicationContext)
        val modelName = if (model.isLocal) {
            ModelFamilyGroup.localizedDisplayName(this, model)
        } else {
            model.displayName
        }
        val exportedAt = ChatExportCoordinator.formatExportedAt()
        val labels = chatExportCoordinator.exportLabels()
        val defaultFileTitle = getString(R.string.export_chat_default_title)
        val appCtx = applicationContext
        exportConversationsJob = lifecycleScope.launch {
            try {
                val inputs = withContext(ConversationStore.ioDispatcher) {
                    ids.map { id ->
                        val meta = ConversationStore.findMeta(appCtx, id)
                        val conversationMessages = if (id == activeId) {
                            activeMessagesSnapshot
                        } else {
                            ConversationStore.loadForReplay(appCtx, id, loaded = null).orEmpty()
                        }
                        ConversationBatchExporter.ConversationExportInput(
                            id = id,
                            title = meta?.takeUnless { ConversationStore.isUntitled(it) }?.title,
                            messages = conversationMessages,
                        )
                    }
                }
                if (isDestroyed || isFinishing) return@launch
                val result = withContext(Dispatchers.Default) {
                    ConversationBatchExporter.buildEntries(
                        inputs = inputs,
                        modelName = modelName,
                        exportedAt = exportedAt,
                        labels = labels,
                        defaultFileTitle = defaultFileTitle,
                    )
                }
                if (isDestroyed || isFinishing) return@launch
                if (result.entries.isEmpty()) {
                    Toast.makeText(
                        this@MainActivity,
                        R.string.export_conversations_empty_toast,
                        Toast.LENGTH_SHORT,
                    ).show()
                    return@launch
                }
                val zipFile = withContext(Dispatchers.IO) {
                    ChatExportCoordinator.stageBatchZipFile(
                        cacheDir = cacheDir,
                        exportedAt = exportedAt,
                        entries = result.entries,
                    )
                }
                if (isDestroyed || isFinishing) return@launch
                chatExportCoordinator.shareBatchZip(zipFile)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Batch conversation export failed", e)
                if (!isDestroyed && !isFinishing) {
                    Toast.makeText(
                        this@MainActivity,
                        R.string.export_conversations_failed_toast,
                        Toast.LENGTH_SHORT,
                    ).show()
                }
            } finally {
                if (!isDestroyed && !isFinishing) {
                    conversationDrawerController.setExportingConversations(false)
                }
            }
        }
    }

    private fun collapseAppBar() {
        // The Compose top bar is fixed and has no collapsible range.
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

    private fun followStreamingIfAtBottom() {
        chatScrollPort?.followStreamingIfAtBottom()
    }

    private fun scrollToBottom() {
        chatScrollPort?.scrollToBottom()
    }

    private fun cancelBottomSettleAnchor() {
        chatScrollPort?.cancel()
    }

    private fun submitCompletedStreamList() {
        chatScrollPort?.submitCompletedStreamList(messages.toList())
    }

    private fun showClearChatDialog() {
        ChatDialogs.showClearChatDialog(this, onConfirmed = ::clearChat)
    }

    private fun clearChatUI(retainHistory: Boolean) {
        // A lazy switch keeps the conversation and its earlier message IDs.
        if (retainHistory) conversationDrawerController.retainHistoryForModelSwitch()
        else conversationDrawerController.forgetHiddenHistory()
        detachInlineSend()
        cancelBottomSettleAnchor()
        if (::homeChatListState.isInitialized) {
            homeChatListState.setConversationListToken(Any())
        }
        messages.clear()
        val selectedModel = LlamaEngine.getSelectedModel(applicationContext)
        messages.add(
            ChatMessage.WelcomeCard(
                isTextOnly = !isSelectedModelVisionAvailable(selectedModel),
                isImageMode = selectedModel.isImage && isImageMode(),
                isH3Video = selectedModel.isH3Video,
                isOmniDuplex = isOmniDuplexMode(selectedModel),
            )
        )
        if (chatMediaCoordinatorDelegate.isInitialized()) {
            chatMediaCoordinator.clearPrefillState()
        }
        clearAttachedDocument()
        clearStagedImage()
        chatListPort.submitList(messages.toList())
    }

    private fun clearChat() {
        cancelBackfillAndRun {
            val token = conversationLoadToken
            cancelActiveGeneration()
            cancelActiveImagePrefill()
            val priorRefresh = contextRefreshJob
            val compactionJob = contextCompactionCoordinator.cancel()
            resetManualCompactionState()
            val clearGeneration = pendingRestoreState.markPending()
            enableInput(false)
            contextRefreshJob = lifecycleScope.launch(Dispatchers.Main) {
                val selfJob = coroutineContext[Job]
                try {
                    priorRefresh?.join()
                    compactionJob?.join()
                    if (token != conversationLoadToken) return@launch
                    engine.clearContext()
                    if (token != conversationLoadToken ||
                        !pendingRestoreState.clearIfGenerationMatches(clearGeneration)
                    ) return@launch
                    clearChatUI(retainHistory = false)
                    persistCurrentConversation()
                    Toast.makeText(this@MainActivity, R.string.clear_chat_toast, Toast.LENGTH_SHORT).show()
                } catch (e: CancellationException) {
                    throw e
                } catch (e: DualStackBusyException) {
                    Log.i(TAG, "clearChat deferred while image stack is busy: ${e.message}")
                    val msg = if (ImageLocalApiController.isBusy) {
                        getString(R.string.image_api_busy_interactive_conflict)
                    } else {
                        getString(R.string.chat_image_busy_conflict)
                    }
                    Toast.makeText(this@MainActivity, msg, Toast.LENGTH_LONG).show()
                } catch (e: Exception) {
                    Log.e(TAG, "Error clearing context", e)
                    Toast.makeText(this@MainActivity, getString(R.string.toast_clear_chat_failed, e.message), Toast.LENGTH_SHORT).show()
                } finally {
                    if (contextRefreshJob === selfJob) {
                        contextRefreshJob = null
                        val switched = token != conversationLoadToken
                        if (!(switched && restorePendingConversationIfReady()) && !isBusy()) enableInput(true)
                    }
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
                        if (!reloadResidualAdapterIfNeeded() && !prepareChatAfterSettingsLoad() && canObserverSync) {
                            if (pendingRestoreState.isPending) {
                                restorePendingConversationIfReady()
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
                        // Video prefill keeps the composer enabled so the user can draft a
                        // question while frames encode; single-image prefill runs right
                        // after Send, so keep input locked until generation completes.
                        homeUi.updateInput { st ->
                            st.copy(
                                input = st.input.copy(enabled = isVideoProcessingActive()),
                                imageButton = st.imageButton.copy(enabled = false),
                                cameraButton = st.cameraButton.copy(visible = false, enabled = false),
                                omniVoiceButton = st.omniVoiceButton.copy(enabled = false, alpha = 0.38f),
                                videoCallButton = st.videoCallButton.copy(enabled = false, alpha = 0.38f),
                                documentButton = st.documentButton.copy(enabled = false, alpha = 0.38f),
                            )
                        }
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
        if (!::homeUi.isInitialized) return
        scheduleVoiceTranscriptionDelivery()
        val busy = MainActivityLifecycleGuard.isComposerBusy(
            coreBusy = isBusy(),
            isVideoProcessing = isVideoProcessingActive(),
            inputEnabled = homeUi.inputBar.input.enabled,
        )
        refreshDuplexComposer(busy)
        val canSend = ImageAttachmentComposerState.canSend(
            inputText = homeUi.inputText(),
            stage = currentImageStage(),
            hasAttachedDocument = hasAttachedDocument(),
            isImageMode = isImageMode(),
            isBusy = busy,
            isDocumentExtracting = isDocumentExtracting(),
        )
        // Keep the send button clickable on purpose: tapping while busy
        // explains the wait, and tapping while empty explains what is missing
        // instead of looking frozen.
        val alpha = when {
            busy -> 0.38f
            canSend -> 1f
            else -> 0.55f
        }
        homeUi.updateInput { st ->
            st.copy(sendButton = st.sendButton.copy(enabled = true, alpha = alpha))
        }
    }

    private fun refreshDuplexComposer(busy: Boolean) {
        val model = LlamaEngine.getSelectedModel(applicationContext)
        val duplex = isOmniDuplexMode(model)
        val composerModelId = model.id.takeIf { duplex }
        if (duplexComposerModelId != composerModelId) {
            cancelHeldVoiceSession()
            omniCallSheet?.dismiss()
            useVoiceInput = false
            duplexComposerModelId = composerModelId
        }
        val inputEnabledNow = homeUi.inputBar.input.enabled
        val showCall = duplex && (useVoiceInput || homeUi.inputText().isBlank())
        val holdStatus = when {
            heldVoiceTurn != null && cancelHoldOnRelease -> HomeHoldToTalkStatus.RELEASE_TO_CANCEL
            heldVoiceTurn != null -> HomeHoldToTalkStatus.RELEASE_TO_SEND
            heldVoiceJob?.isCompleted == false -> HomeHoldToTalkStatus.PROCESSING
            else -> HomeHoldToTalkStatus.HOLD
        }
        homeUi.updateInput { st ->
            var next = st.copy(
                voiceModeToggle = HomeVoiceModeToggleUiState(
                    visible = duplex,
                    enabled = st.input.enabled || useVoiceInput,
                    voiceInputActive = useVoiceInput,
                ),
                holdToTalk = if (duplex && useVoiceInput) {
                    HomeHoldToTalkUiState(
                        status = holdStatus,
                        enabled = heldVoiceTurn != null || !busy,
                    )
                } else {
                    null
                },
                input = st.input.copy(visible = !duplex || !useVoiceInput),
                omniVideoCallButton = st.omniVideoCallButton.copy(
                    visible = showCall,
                    alpha = if (busy) 0.38f else 1f,
                ),
                sendButton = st.sendButton.copy(visible = !showCall),
            )
            if (duplex) {
                next = next.copy(
                    imageButton = next.imageButton.copy(visible = false),
                    documentButton = next.documentButton.copy(visible = false),
                    omniVoiceButton = next.omniVoiceButton.copy(visible = false),
                    videoCallButton = next.videoCallButton.copy(visible = false),
                    voiceModeToggle = next.voiceModeToggle.copy(
                        enabled = inputEnabledNow || useVoiceInput,
                    ),
                    omniVideoCallButton = next.omniVideoCallButton.copy(
                        alpha = if (busy) 0.38f else 1f,
                    ),
                    holdToTalk = next.holdToTalk?.copy(enabled = heldVoiceTurn != null || !busy),
                )
            }
            next
        }
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).roundToInt()

    private fun hideComposerKeyboard() {
        homeUi.inputController.clearFocusAndHideKeyboard()
        composerFocused = false
    }

    private fun startHeldVoiceTurn(): Boolean {
        if (isBusy() || isVideoProcessingActive() || !homeUi.inputBar.input.enabled) {
            explainBusy()
            return false
        }
        val model = LlamaEngine.getSelectedModel(applicationContext)
        if (!isOmniDuplexMode(model) || !model.checkActivation(this)) return false
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestHoldToTalkPermission.launch(Manifest.permission.RECORD_AUDIO)
            return false
        }
        cancelOmniBackfill()

        val conversationId = ensureCurrentConversationId()
        val turn = OmniVoiceSession.Turn(reply = false)
        val session = OmniVoiceSession()
        heldVoiceTurn = turn
        heldVoiceSession = session
        recordingCapped = false
        cancelHoldOnRelease = false
        if (::homeUi.isInitialized) {
            homeUi.updateInput { st ->
                st.copy(
                    holdToTalkHud = HomeHoldToTalkHudUiState(
                        visible = true,
                        cancelling = false,
                        capped = false,
                        startedAtElapsedRealtime = SystemClock.elapsedRealtime(),
                    )
                )
            }
        }
        homeUi.holdToTalkLevel.floatValue = 0f
        window.decorView.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
        heldVoiceJob = lifecycleScope.launch(start = CoroutineStart.LAZY) {
            try {
                session.run(
                    context = applicationContext,
                    model = model,
                    transcribeReplies = false,
                    heldTurn = turn,
                    onMicLevel = { level ->
                        if (heldVoiceTurn === turn && ::homeUi.isInitialized) {
                            homeUi.holdToTalkLevel.floatValue = level
                        }
                    },
                    onReady = {},
                    onRecordingLimit = {
                        if (heldVoiceTurn === turn) {
                            recordingCapped = true
                            updateRecordingHint()
                        }
                    },
                    beforeAcquireEngine = ::awaitOmniPostCallReleased,
                    onProcessing = ::refreshSendButtonState,
                    onShort = { Toast.makeText(this@MainActivity, R.string.omni_voice_short, Toast.LENGTH_SHORT).show() },
                    onPlaybackError = {},
                    onResult = { transcript, _ -> sendVoiceTranscription(transcript, conversationId, model) },
                )
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                if (e !is Exception && e !is LinkageError && e !is OutOfMemoryError) throw e
                Log.w(TAG, "Omni hold-to-talk turn failed", e)
                val reason = ChatStreamErrorFormatter.formatFailureDetail(this@MainActivity, e, R.string.omni_voice_error)
                Toast.makeText(this@MainActivity, reason, Toast.LENGTH_LONG).show()
            } finally {
                releaseHeldVoiceTurn(discard = true)
                heldVoiceJob = null
                heldVoiceSession = null
                refreshSendButtonState()
                onOmniVoiceIdle()
            }
        }
        heldVoiceJob?.start()
        return true
    }

    private fun updateRecordingHint() {
        if (!::homeUi.isInitialized) return
        if (recordingCapped) homeUi.holdToTalkLevel.floatValue = 0f
        homeUi.updateInput { st ->
            st.copy(
                holdToTalkHud = st.holdToTalkHud.copy(
                    cancelling = cancelHoldOnRelease,
                    capped = recordingCapped,
                )
            )
        }
    }

    private fun releaseHeldVoiceTurn(discard: Boolean) {
        val turn = heldVoiceTurn ?: return
        if (discard) turn.discarded.set(true)
        turn.held.set(false)
        heldVoiceTurn = null
        cancelHoldOnRelease = false
        recordingCapped = false
        if (::homeUi.isInitialized) {
            homeUi.holdToTalkLevel.floatValue = 0f
            homeUi.updateInput { st -> st.copy(holdToTalkHud = HomeHoldToTalkHudUiState()) }
        }
    }

    private fun cancelHeldVoiceSession() {
        releaseHeldVoiceTurn(discard = true)
        heldVoiceJob?.cancel()
        heldVoiceSession?.stop()
    }

    private fun showOmniCallChoices() {
        if (isBusy() || isVideoProcessingActive()) {
            explainBusy()
            return
        }
        if (!isOmniDuplexMode() || omniCallSheet != null) return
        hideComposerKeyboard()

        val dialog = BottomSheetDialog(this)
        val surfaceColor = MaterialColors.getColor(findViewById<View>(android.R.id.content),
            com.google.android.material.R.attr.colorSurface)
        val handleColor = MaterialColors.getColor(findViewById<View>(android.R.id.content),
            com.google.android.material.R.attr.colorOutline)
        val choices = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = android.graphics.drawable.GradientDrawable().apply {
                setColor(surfaceColor)
                val radius = dp(24).toFloat()
                cornerRadii = floatArrayOf(radius, radius, radius, radius, 0f, 0f, 0f, 0f)
            }
            addView(View(context).apply {
                background = android.graphics.drawable.GradientDrawable().apply {
                    cornerRadius = dp(2).toFloat()
                    setColor(handleColor)
                }
                importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
            }, LinearLayout.LayoutParams(dp(32), dp(4)).apply {
                gravity = Gravity.CENTER_HORIZONTAL
                bottomMargin = dp(8)
            })
            setPadding(dp(8), dp(12), dp(8), dp(8))
        }
        val selectable = TypedValue()
        theme.resolveAttribute(android.R.attr.selectableItemBackground, selectable, true)
        fun addChoice(icon: Int, title: Int, subtitle: Int, cameraOn: Boolean, shareScreen: Boolean = false) {
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(20), dp(14), dp(20), dp(14))
                setBackgroundResource(selectable.resourceId)
                isFocusable = true
            }
            row.addView(ImageView(this).apply {
                setImageResource(icon)
                imageTintList = ColorStateList.valueOf(
                    MaterialColors.getColor(this, com.google.android.material.R.attr.colorPrimary),
                )
                importantForAccessibility = View.IMPORTANT_FOR_ACCESSIBILITY_NO
            }, LinearLayout.LayoutParams(dp(24), dp(24)).apply { marginEnd = dp(16) })

            val labels = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
            labels.addView(TextView(this).apply {
                setTextAppearance(android.R.style.TextAppearance_Material_Subhead)
                setTextColor(MaterialColors.getColor(this, com.google.android.material.R.attr.colorOnSurface))
                setText(title)
            })
            labels.addView(TextView(this).apply {
                setTextAppearance(android.R.style.TextAppearance_Material_Body1)
                setTextColor(MaterialColors.getColor(this, com.google.android.material.R.attr.colorOnSurfaceVariant))
                setPadding(0, dp(4), 0, 0)
                setText(subtitle)
            })
            row.addView(labels, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            row.setOnClickListener {
                dialog.dismiss()
                requestOrStartOmniVideoCall(startWithCameraOn = cameraOn, shareScreen = shareScreen)
            }
            choices.addView(row)
        }
        addChoice(R.drawable.ic_videocam, R.string.omni_wechat_video_call, R.string.omni_wechat_video_subtitle, true)
        addChoice(R.drawable.ic_call, R.string.omni_wechat_voice_call, R.string.omni_wechat_voice_subtitle, false)
        if (android.os.Build.VERSION.SDK_INT >= 34) {
            addChoice(R.drawable.ic_screen_share, R.string.omni_screen_share_start,
                R.string.omni_share_call_subtitle, false, shareScreen = true)
        }
        choices.addView(TextView(this).apply {
            minHeight = dp(56)
            gravity = Gravity.CENTER
            setTextAppearance(android.R.style.TextAppearance_Material_Subhead)
            setTextColor(MaterialColors.getColor(this, com.google.android.material.R.attr.colorOnSurface))
            setText(R.string.omni_wechat_cancel)
            setBackgroundResource(selectable.resourceId)
            isFocusable = true
            setOnClickListener { dialog.dismiss() }
        }, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT))
        dialog.setContentView(choices)
        dialog.setOnShowListener {
            dialog.findViewById<View>(com.google.android.material.R.id.design_bottom_sheet)
                ?.setBackgroundColor(android.graphics.Color.TRANSPARENT)
        }
        dialog.setOnDismissListener { if (omniCallSheet === dialog) omniCallSheet = null }
        omniCallSheet = dialog
        dialog.show()
    }

    private fun enableInput(enable: Boolean) {
        homeUi.updateInput { st ->
            if (!enable) {
                st.copy(
                    input = st.input.copy(enabled = false),
                    imageButton = st.imageButton.copy(enabled = false),
                    cameraButton = st.cameraButton.copy(visible = false, enabled = false),
                    omniVoiceButton = st.omniVoiceButton.copy(enabled = false, alpha = 0.38f),
                    videoCallButton = st.videoCallButton.copy(enabled = false, alpha = 0.38f),
                    documentButton = st.documentButton.copy(enabled = false, alpha = 0.38f),
                )
            } else {
                val allowVision = isSelectedModelVisionAvailable()
                val allowDoc = !isImageMode()
                st.copy(
                    input = st.input.copy(enabled = true),
                    imageButton = st.imageButton.copy(visible = allowVision, enabled = allowVision),
                    documentButton = st.documentButton.copy(
                        visible = allowDoc,
                        enabled = allowDoc,
                        alpha = if (allowDoc) 1f else 0.38f,
                    ),
                )
            }
        }
        if (enable) updateCameraButton(isSelectedModelVisionAvailable())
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

    private var pendingBackfillYieldToken = 0L
    private var pendingBackfillAction = false

    private fun isOmniCallActive(): Boolean =
        (omniVoiceSheetDelegate.isInitialized() && omniVoiceSheetController.isCallActive) ||
            (omniVideoCallDelegate.isInitialized() && omniVideoCallController.isCallActive)

    private fun isOmniPostCallFinishing(): Boolean =
        (omniVoiceSheetDelegate.isInitialized() && omniVoiceSheetController.isPostCallFinishing) ||
            (omniVideoCallDelegate.isInitialized() && omniVideoCallController.isPostCallFinishing)

    private fun cancelOmniBackfill() {
        if (omniVoiceSheetDelegate.isInitialized() && omniVoiceSheetController.isPostCallFinishing) {
            omniVoiceSheetController.cancelBackfill()
        }
        if (omniVideoCallDelegate.isInitialized() && omniVideoCallController.isPostCallFinishing) {
            omniVideoCallController.cancelBackfill()
        }
    }

    private fun onOmniPostCallReleased(action: () -> Unit) {
        val waitVideo = omniVideoCallDelegate.isInitialized() && omniVideoCallController.isPostCallFinishing
        val waitVoice = omniVoiceSheetDelegate.isInitialized() && omniVoiceSheetController.isPostCallFinishing
        val next: () -> Unit = {
            if (!isFinishing && !isDestroyed) action()
        }
        when {
            waitVideo && waitVoice -> omniVideoCallController.onReleased {
                omniVoiceSheetController.onReleased(next)
            }
            waitVideo -> omniVideoCallController.onReleased(next)
            waitVoice -> omniVoiceSheetController.onReleased(next)
            else -> next()
        }
    }

    private fun cancelBackfillAndRun(action: () -> Unit) {
        if (!isOmniPostCallFinishing()) {
            action()
            return
        }
        val token = ++pendingBackfillYieldToken
        val loadToken = conversationLoadToken
        pendingBackfillAction = true
        cancelOmniBackfill()
        onOmniPostCallReleased {
            if (token != pendingBackfillYieldToken) return@onOmniPostCallReleased
            pendingBackfillAction = false
            if (loadToken == conversationLoadToken) action()
            else restorePendingConversationIfReady()
        }
    }

    private suspend fun awaitOmniPostCallReleased() {
        if (!isOmniPostCallFinishing()) return
        kotlinx.coroutines.suspendCancellableCoroutine<Unit> { cont ->
            onOmniPostCallReleased {
                if (cont.isActive) cont.resumeWith(Result.success(Unit))
            }
        }
    }

    /** True while a draw, image prefill, context refresh, active call, or stream owns the chat. */
    private fun isBusy(): Boolean =
        heldVoiceJob?.isCompleted == false ||
            isOmniCallActive() ||
            isImageStackBusy() ||
            isGenerationActive() ||
            isContextCompacting() ||
            isImagePrefillingActive() ||
            contextRefreshJob?.isActive == true ||
            isToolPromptUnloading ||
            isResidualAdapterReloading ||
            isLoadingConversation ||
            isInlineModelLoadActive() ||
            isQuietReloadActive() ||
            isDefaultModelLoadActive()

    private fun triggerVisionPrewarmIfEligible(reason: String) {
        if (!isModelReady || !::engine.isInitialized || isBusy() || isOmniPostCallFinishing() ||
            isVideoProcessingActive() || isImageMode()
        ) {
            return
        }
        val selected = LlamaEngine.visionPrewarmTarget(applicationContext) ?: return
        if (!isSelectedModelVisionAvailable(selected)) {
            return
        }
        engine.prewarmVisionAsync(
            reason = reason,
            isCallerBusy = isBusy() || isOmniPostCallFinishing() || isVideoProcessingActive(),
            isImageMode = isImageMode(),
        )
    }

    /** Says why a send was not accepted instead of swallowing it. */
    private fun explainBusy() {
        val reason = MainActivityLifecycleGuard.resolveBusyReason(
            imageApiBusy = ImageLocalApiController.isBusy,
            imageStackBusy = isImageStackBusy(),
            contextCompacting = isContextCompacting(),
            inlineModelLoading = isInlineModelLoadActive(),
            imagePrefilling = isImagePrefillingActive(),
            videoProcessing = isVideoProcessingActive(),
            coreBusy = isBusy(),
            omniPostCallFinishing = isOmniPostCallFinishing(),
        )
        val text = when (reason) {
            MainActivityLifecycleGuard.BusyReason.IMAGE_API_CONFLICT ->
                getString(R.string.image_api_busy_interactive_conflict)
            MainActivityLifecycleGuard.BusyReason.IMAGE_STACK ->
                getString(R.string.image_generating)
            MainActivityLifecycleGuard.BusyReason.CONTEXT_COMPACTING ->
                getString(R.string.compact_context_busy_toast)
            MainActivityLifecycleGuard.BusyReason.INLINE_MODEL_LOAD ->
                getString(R.string.model_loading_in_progress)
            MainActivityLifecycleGuard.BusyReason.IMAGE_PREFILLING ->
                getString(R.string.status_prefilling_image)
            MainActivityLifecycleGuard.BusyReason.VIDEO_PROCESSING ->
                getString(R.string.toast_wait_video)
            MainActivityLifecycleGuard.BusyReason.OMNI_BACKFILL_FINISHING ->
                getString(R.string.omni_call_backfill_finishing)
            MainActivityLifecycleGuard.BusyReason.THINKING,
            MainActivityLifecycleGuard.BusyReason.NONE,
            -> getString(R.string.thinking_in_progress)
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
        val allowVision = isSelectedModelVisionAvailable()
        val allowDoc = !isImageMode()
        homeUi.updateInput { st ->
            st.copy(
                input = st.input.copy(enabled = true),
                imageButton = st.imageButton.copy(visible = allowVision, enabled = allowVision),
                documentButton = st.documentButton.copy(
                    visible = allowDoc,
                    enabled = allowDoc,
                    alpha = if (allowDoc) 1f else 0.38f,
                ),
            )
        }
        updateCameraButton(allowVision)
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
        homeUi.topBar = homeUi.topBar.copy(
            titleRes = if (isVision) R.string.app_title else R.string.app_title_text
        )
        syncSelectedModelUi()
        val inputEnabledNow = homeUi.inputBar.input.enabled
        homeUi.updateInput { st ->
            st.copy(
                imageButton = st.imageButton.copy(
                    visible = isVision,
                    enabled = isVision && inputEnabledNow,
                ),
            )
        }
        updateCameraButton(isVision)
        clearStagedImageIfIncompatible(visionAvailable = isVision, imageMode = isImageMode())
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
        homeUi.topBar = homeUi.topBar.copy(modelName = modelName)
        val showOmniVoice = model.isOmni && !model.isImage && !isOmniDuplexMode(model)
        val enableOmniVoice = showOmniVoice && homeUi.inputBar.input.enabled
        homeUi.updateInput { st ->
            st.copy(
                omniVoiceButton = st.omniVoiceButton.copy(
                    visible = showOmniVoice,
                    enabled = enableOmniVoice,
                    alpha = if (enableOmniVoice) 1f else 0.38f,
                )
            )
        }
    }

    /** Toolbar dropdown that changes [selectedModelId] only (lazy loading). */
    private fun showModelSelector() = modelSessionCoordinator.showModelSelector(modelSelectorAnchor)

    // ------------------------------------------------------------------
    // Text-to-image (an image checkpoint is the selected model)
    // ------------------------------------------------------------------

    /** True when the selected model draws pictures instead of chatting. */
    private fun isImageMode(): Boolean =
        LlamaEngine.getSelectedModel(applicationContext).isImage

    private fun isH3VideoMode(): Boolean =
        LlamaEngine.getSelectedModel(applicationContext).isH3Video

    private fun isOmniDuplexMode(
        model: ModelInfo = LlamaEngine.getSelectedModel(applicationContext),
    ): Boolean = model.isOmni && model.supportsDuplex && !model.isImage && !model.isH3Video

    /**
     * Re-syncs everything whose answer depends on the selected model: the
     * attachment and chat capability buttons, the input hint and, when the model
     * is a text-to-image checkpoint, the image prompt placeholder.
     *
     * There is deliberately no separate "text to image" switch: an image
     * checkpoint turns the input into an image prompt by itself, and a chat
     * model reaches the same engine through the generate_image tool.
     */
    private fun refreshImageModeUi() {
        if (::chatListPort.isInitialized) chatListPort.refreshImageReseedActions()
        val model = LlamaEngine.getSelectedModel(applicationContext)
        refreshChatCapabilityToggles(model)
        val imageModel = model.isImage
        if (imageModel) {
            homeUi.updateInput { st ->
                st.copy(
                    imageButton = st.imageButton.copy(visible = false, enabled = false),
                    documentButton = st.documentButton.copy(visible = false, enabled = false),
                    input = st.input.copy(
                        hintRes = if (model.isH3Video) R.string.h3_video_main_hint else R.string.image_prompt_hint
                    ),
                )
            }
            updateCameraButton(false)
            clearAttachedDocument()
            clearStagedImage()
        } else {
            val inputEnabledNow = homeUi.inputBar.input.enabled
            updateCameraButton(isSelectedModelVisionAvailable(model))
            homeUi.updateInput { st ->
                st.copy(
                    documentButton = st.documentButton.copy(
                        visible = true,
                        enabled = inputEnabledNow,
                        alpha = if (inputEnabledNow) 1f else 0.38f,
                    ),
                    input = st.input.copy(hintRes = R.string.hint_input),
                )
            }
            documentAttachmentCoordinator.refitAttachedDocumentIfNeeded()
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

    private fun refreshChatCapabilityToggles(model: ModelInfo) {
        val showThinking = model.supportsThinking
        val showWebSearch = shouldShowChatWebSearchToggle(model)
        val webSearchEnabled = AgentToolsPrefsStore.load(applicationContext).webSearchEnabled
        homeUi.updateInput { st ->
            st.copy(
                think = st.think.copy(
                    visible = showThinking,
                    checked = LlamaEngine.getEnableThinking(this),
                ),
                webSearch = st.webSearch.copy(
                    visible = showWebSearch,
                    checked = webSearchEnabled,
                ),
            )
        }
    }

    private fun refreshThinkButton() {
        val on = LlamaEngine.getEnableThinking(this)
        homeUi.updateInput { st ->
            st.copy(think = st.think.copy(checked = on))
        }
    }

    private fun refreshWelcomeCard(isTextOnly: Boolean) =
        promptExecutionCoordinator.refreshWelcomeCard(isTextOnly)

    private val requestCameraPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        if (granted) showLiveCamera()
        else Toast.makeText(this, R.string.live_camera_permission, Toast.LENGTH_SHORT).show()
    }

    private val requestVoicePermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        if (granted) showOmniVoice()
        else Toast.makeText(this, R.string.omni_voice_permission, Toast.LENGTH_SHORT).show()
    }

    private val requestVideoCallPermissions = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions(),
    ) { results ->
        val request = pendingOmniCall
        pendingOmniCall = null
        if (request != null) {
            val micGranted = results[Manifest.permission.RECORD_AUDIO] == true ||
                checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
            if (micGranted) showOmniVideoCall(request)
            else Toast.makeText(this, R.string.omni_voice_permission, Toast.LENGTH_SHORT).show()
        }
    }

    private val requestOmniCameraPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        val result = pendingOmniCameraPermission
        pendingOmniCameraPermission = null
        result?.invoke(granted)
    }

    private val requestHoldToTalkPermission = registerForActivityResult(
        ActivityResultContracts.RequestPermission(),
    ) { granted ->
        when {
            granted -> Toast.makeText(this, R.string.omni_hold_record_again, Toast.LENGTH_SHORT).show()
            shouldShowRequestPermissionRationale(Manifest.permission.RECORD_AUDIO) ->
                Toast.makeText(this, R.string.omni_voice_permission, Toast.LENGTH_SHORT).show()
            else -> AlertDialog.Builder(this)
                .setMessage(R.string.omni_hold_mic_settings_message)
                .setPositiveButton(R.string.omni_hold_mic_settings_action) { _, _ ->
                    startActivity(Intent(android.provider.Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                        Uri.fromParts("package", packageName, null)))
                }
                .setNegativeButton(android.R.string.cancel, null)
                .show()
        }
    }

    private fun requestOrStartOmniVoice() {
        if (isBusy() || isVideoProcessingActive()) {
            explainBusy()
        } else if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
            showOmniVoice()
        } else {
            requestVoicePermission.launch(Manifest.permission.RECORD_AUDIO)
        }
    }

    private fun requestOrStartOmniVideoCall(
        preferFrontCamera: Boolean = false,
        startWithCameraOn: Boolean = true,
        shareScreen: Boolean = false,
    ) {
        if (isBusy() || isVideoProcessingActive()) {
            explainBusy()
            return
        }
        val model = LlamaEngine.getSelectedModel(applicationContext)
        if (!isOmniDuplexMode(model) || pendingOmniCall != null || projectionCallRequest != null) return
        val request = OmniCallRequest(model, preferFrontCamera, startWithCameraOn, shareScreen)
        val requiredPermissions = buildList {
            add(Manifest.permission.RECORD_AUDIO)
            if (startWithCameraOn) add(Manifest.permission.CAMERA)
        }
        val missing = requiredPermissions.filter { checkSelfPermission(it) != PackageManager.PERMISSION_GRANTED }
        if (missing.isEmpty()) {
            showOmniVideoCall(request)
        } else {
            pendingOmniCall = request
            requestVideoCallPermissions.launch(missing.toTypedArray())
        }
    }

    private fun updateCameraButton(visionAvailable: Boolean) {
        // Redundant bottom-bar live camera icon stays permanently hidden per UX simplification.
        val selected = LlamaEngine.getSelectedModel(applicationContext)
        val imageMode = selected.isImage || isImageMode()
        val showOmniVoice = !imageMode && selected.isOmni && !isOmniDuplexMode(selected)
        val inputEnabledNow = homeUi.inputBar.input.enabled
        val enableOmniVoice = showOmniVoice && inputEnabledNow
        val showVideoCall = !imageMode && !isOmniDuplexMode(selected) &&
            (visionAvailable || selected.isOmni) && selected.supportsDuplex
        val enableVideoCall = showVideoCall && inputEnabledNow
        homeUi.updateInput { st ->
            st.copy(
                cameraButton = st.cameraButton.copy(visible = false, enabled = false),
                omniVoiceButton = st.omniVoiceButton.copy(
                    visible = showOmniVoice,
                    enabled = enableOmniVoice,
                    alpha = if (enableOmniVoice) 1f else 0.38f,
                ),
                videoCallButton = st.videoCallButton.copy(
                    visible = showVideoCall,
                    enabled = enableVideoCall,
                    alpha = if (enableVideoCall) 1f else 0.38f,
                ),
            )
        }
    }

    private fun showLiveCamera() {
        if (isFinishing || isDestroyed || isBusy() || isVideoProcessingActive() ||
            !homeUi.inputBar.input.enabled
        ) return
        cancelOmniBackfill()
        val model = LlamaEngine.getSelectedModel(applicationContext)
        if (!isSelectedModelVisionAvailable(model) || !model.checkActivation(this)) return
        hideComposerKeyboard()
        liveCameraSheetController.show(
            videoSupported = model.supportsVideo,
            duplexVideoCallSupported = model.supportsDuplex,
        )
    }

    private var projectionCallRequest: OmniCallRequest? = null
    private val requestOmniProjection = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult(),
    ) { result ->
        val request = projectionCallRequest
        projectionCallRequest = null
        val consent = result.data
        if (request != null && result.resultCode == RESULT_OK && consent != null) {
            showOmniVideoCall(request, consent)
        }
    }

    private data class TrackedCallTurn(
        val conversationId: String,
        val userMessageId: Long?,
        val placeholderText: String,
        val resolvedUserMessageId: java.util.concurrent.atomic.AtomicLong = java.util.concurrent.atomic.AtomicLong(0L),
    )

    private data class TrackedCallRecap(
        val conversationId: String,
        val recapMessageId: Long?,
    )

    private val trackedCallTurns = LinkedHashMap<String, TrackedCallTurn>()
    private val trackedCallRecaps = LinkedHashMap<Long, TrackedCallRecap>()

    private fun showOmniVideoCall(request: OmniCallRequest, screenConsent: Intent? = null) {
        if (isFinishing || isDestroyed || isVideoProcessingActive()) return
        if (isOmniPostCallFinishing()) {
            cancelBackfillAndRun { showOmniVideoCall(request, screenConsent) }
            return
        }
        if (isBusy()) return
        val model = LlamaEngine.getSelectedModel(applicationContext)
        if (!RuntimeModelCompatibility.sameWeights(request.model, model) || !model.checkActivation(this)) return
        if (request.shareScreen && screenConsent == null) {
            if (projectionCallRequest != null) return
            val projection = getSystemService(android.media.projection.MediaProjectionManager::class.java) ?: return
            projectionCallRequest = request
            requestOmniProjection.launch(projection.createScreenCaptureIntent())
            return
        }
        readAloud.stop()
        hideComposerKeyboard()
        val conversation = ensureCurrentConversationId()
        omniConversationId = conversation
        omniVideoCallController.show(model, request.preferFrontCamera, request.startWithCameraOn, screenConsent)
    }

    private fun showOmniVoice(autoStartVideoCall: Boolean = false) {
        if (isFinishing || isDestroyed || isVideoProcessingActive()) return
        if (isOmniPostCallFinishing()) {
            cancelBackfillAndRun { showOmniVoice(autoStartVideoCall) }
            return
        }
        if (isBusy()) return
        val model = LlamaEngine.getSelectedModel(applicationContext)
        if (!model.isOmni || !model.checkActivation(this)) return
        readAloud.stop()
        hideComposerKeyboard()
        omniConversationId = ensureCurrentConversationId()
        omniVoiceSheetController.show(model, autoStartVideoCall = autoStartVideoCall)
    }

    private fun sendVoiceTranscription(transcript: String, conversationId: String?, model: ModelInfo) {
        if (isDestroyed || isFinishing || transcript.isBlank()) return
        voiceTranscriptions.add(VoiceTranscriptionQueue.Entry(transcript, conversationId, model))
        scheduleVoiceTranscriptionDelivery()
    }

    private fun onOmniVoiceIdle() {
        if (!pendingBackfillAction) deliverPendingVoiceTranscription()
        restorePendingConversationIfReady()
    }

    private fun scheduleVoiceTranscriptionDelivery() {
        if (!::homeComposeView.isInitialized || voiceTranscriptions.isEmpty || !isActivityResumed) return
        homeComposeView.removeCallbacks(deliverVoiceTranscription)
        homeComposeView.post(deliverVoiceTranscription)
    }

    private fun restoreComposerDraft(text: String) {
        useVoiceInput = false
        homeUi.setInputText(text)
        refreshSendButtonState()
    }

    private fun deliverPendingVoiceTranscription() {
        if (isDestroyed || isFinishing || pendingBackfillAction || !::engine.isInitialized || !::homeUi.isInitialized) return
        val selected = LlamaEngine.getSelectedModel(applicationContext)
        val delivery = voiceTranscriptions.take(
            resumed = isActivityResumed,
            composerAvailable = homeUi.inputBar.input.enabled && !isBusy() && !isVideoProcessingActive(),
            engineState = engine.state.value,
            conversationId = currentConversationId,
            matchesModel = { RuntimeModelCompatibility.sameWeights(it, selected) },
        ) ?: return
        val value = homeUi.inputBar.input.value
        val existingDraft = value.text
        val transcript = delivery.entry.text
        if (existingDraft.isBlank()) {
            if (delivery.matchesOriginalTarget) {
                homeUi.setInputText(transcript)
                handleUserInput()
                if (homeUi.inputText() == transcript && useVoiceInput) {
                    // A send rejected before the reload starts can leave the transcript in place.
                    useVoiceInput = false
                    refreshSendButtonState()
                }
            } else {
                restoreComposerDraft(transcript)
            }
        } else {
            val start = value.selection.start.coerceIn(0, existingDraft.length)
            val end = if (delivery.matchesOriginalTarget) {
                value.selection.end.coerceIn(start, existingDraft.length)
            } else {
                start
            }
            useVoiceInput = false
            val updated = existingDraft.replaceRange(start, end, transcript)
            homeUi.updateInputValue(
                TextFieldValue(updated, TextRange(start + transcript.length))
            )
            refreshSendButtonState()
        }
        scheduleVoiceTranscriptionDelivery()
    }

    private fun appendCallMessages(
        transcript: String,
        reply: String,
        callRecap: MeetingMinutesExporter.Session? = null,
    ): CallTurnMessageIds {
        if (transcript.isBlank() && reply.isBlank()) return CallTurnMessageIds(null, null)
        ensureCurrentConversationId()
        chatScrollPort?.resetForNewOutgoingTurn()
        val ids = messages.appendCallTurnMessages(transcript, reply, callRecap) { messageIdCounter++ }
        invalidateConversationReplay()
        chatListPort.submitList(messages.toList()) { scrollToBottom() }
        persistCurrentConversation()
        return ids
    }

    private fun appendCallTurn(transcript: String, reply: String, turnKey: String? = null) {
        val id = omniConversationId ?: return
        if (currentConversationId == id && !isDestroyed && !isLoadingConversation) {
            val ids = appendCallMessages(transcript, reply)
            if (turnKey != null && transcript.isNotBlank()) {
                if (trackedCallTurns.size >= 64) trackedCallTurns.remove(trackedCallTurns.keys.first())
                trackedCallTurns[turnKey] = TrackedCallTurn(id, ids.userMessageId, transcript)
            }
        } else {
            val tracked = if (turnKey != null && transcript.isNotBlank()) {
                if (trackedCallTurns.size >= 64) trackedCallTurns.remove(trackedCallTurns.keys.first())
                TrackedCallTurn(id, null, transcript).also { trackedCallTurns[turnKey] = it }
            } else null
            appendToCallConversation(id, transcript, reply, onUserMessageId = { userId ->
                tracked?.resolvedUserMessageId?.set(userId)
            })
        }
    }

    private fun onCallUserTurnBackfillFallback(
        turnKey: String,
        fallbackLabel: String,
    ) {
        onCallUserTurnTranscribed(
            turnKey = turnKey,
            transcript = fallbackLabel,
            callSessionId = 0L,
            updatedRecap = null,
        )
    }

    private fun onCallUserTurnTranscribed(
        turnKey: String,
        transcript: String,
        callSessionId: Long,
        updatedRecap: MeetingMinutesExporter.Session?,
    ) {
        val clean = transcript.trim()
        if (clean.isEmpty()) return
        val tracked = trackedCallTurns.remove(turnKey) ?: return
        val trackedRecap = trackedCallRecaps[callSessionId]?.takeIf { it.conversationId == tracked.conversationId }
        val appCtx = applicationContext
        val convId = tracked.conversationId
        val oldPlaceholder = tracked.placeholderText
        val targetUserId = tracked.userMessageId ?: tracked.resolvedUserMessageId.get().takeIf { it > 0L }
        if (currentConversationId == convId && !isDestroyed && !isLoadingConversation) {
            val changedInMessages = messages.replaceCallTurnTranscript(
                userMessageId = targetUserId,
                placeholderText = oldPlaceholder,
                transcript = clean,
                recapMessageId = trackedRecap?.recapMessageId,
                updatedRecap = updatedRecap,
            )
            val changedInHidden = conversationDrawerController.replaceCallTurnTranscriptInHiddenHistory(
                userMessageId = targetUserId,
                placeholderText = oldPlaceholder,
                transcript = clean,
                recapMessageId = trackedRecap?.recapMessageId,
                updatedRecap = updatedRecap,
            )
            if (changedInMessages || changedInHidden) {
                invalidateConversationReplay()
                if (changedInMessages) {
                    chatListPort.submitList(messages.toList())
                }
                val snapshot = conversationDrawerController.currentConversationMessages()
                ConversationStore.writeScope.launch {
                    try {
                        ConversationStore.save(appCtx, convId, snapshot)
                        if (ConversationStore.refreshAutoTitleIfPlaceholder(appCtx, convId, snapshot, oldPlaceholder)) {
                            runOnUiThread {
                                if (!isDestroyed && !isFinishing) refreshConversationList()
                            }
                        }
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Exception) {
                        Log.w(TAG, "Could not persist backfilled call transcript", e)
                    }
                }
                return
            }
        } else if (currentConversationId == convId && !isDestroyed) {
            // Conversation is reloading; still patch hiddenHistory if present before disk fallback.
            if (conversationDrawerController.replaceCallTurnTranscriptInHiddenHistory(
                    userMessageId = targetUserId,
                    placeholderText = oldPlaceholder,
                    transcript = clean,
                    recapMessageId = trackedRecap?.recapMessageId,
                    updatedRecap = updatedRecap,
                )
            ) {
                invalidateConversationReplay()
            }
        }
        ConversationStore.writeScope.launch {
            try {
                val saved = ConversationStore.loadOrNull(appCtx, convId) ?: return@launch
                val resolvedUserId = tracked.userMessageId ?: tracked.resolvedUserMessageId.get().takeIf { it > 0L }
                val changed = saved.replaceCallTurnTranscript(
                    userMessageId = resolvedUserId,
                    placeholderText = oldPlaceholder,
                    transcript = clean,
                    recapMessageId = trackedRecap?.recapMessageId,
                    updatedRecap = updatedRecap,
                )
                if (!changed) return@launch
                ConversationStore.save(appCtx, convId, saved)
                if (ConversationStore.refreshAutoTitleIfPlaceholder(appCtx, convId, saved, oldPlaceholder)) {
                    runOnUiThread {
                        if (!isDestroyed && !isFinishing) refreshConversationList()
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Could not persist backfilled call transcript for background conversation", e)
            }
        }
    }

    private fun invalidateConversationReplay() {
        resetManualCompactionState()
        pendingRestoreState.markPending()
    }

    private fun appendToCallConversation(
        id: String,
        transcript: String,
        reply: String,
        recap: MeetingMinutesExporter.Session? = null,
        onUserMessageId: ((Long) -> Unit)? = null,
    ) {
        val context = applicationContext
        ConversationStore.writeScope.launch {
            try {
                val saved = ConversationStore.load(context, id)
                var nextId = (saved.maxOfOrNull { it.id } ?: 0L) + 1L
                if (transcript.isNotBlank()) {
                    val userId = nextId++
                    saved.add(ChatMessage.UserMessage(id = userId, text = transcript))
                    onUserMessageId?.invoke(userId)
                }
                if (reply.isNotBlank()) saved.add(ChatMessage.AiMessage(
                    id = nextId, text = reply, replyComplete = true, callRecap = recap,
                ))
                ConversationStore.save(context, id, saved)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Could not persist the call transcript", e)
            }
        }
    }

    private fun appendCallRecap(
        summary: String,
        session: MeetingMinutesExporter.Session,
        callSessionId: Long,
    ) {
        val id = omniConversationId ?: return
        val recap = MeetingMinutesExporter.boundedSession(session)
        if (currentConversationId == id && !isDestroyed && !isLoadingConversation) {
            val ids = appendCallMessages("", summary, recap)
            if (trackedCallRecaps.size >= 16) trackedCallRecaps.remove(trackedCallRecaps.keys.first())
            trackedCallRecaps[callSessionId] = TrackedCallRecap(id, ids.aiMessageId)
        } else {
            if (trackedCallRecaps.size >= 16) trackedCallRecaps.remove(trackedCallRecaps.keys.first())
            trackedCallRecaps[callSessionId] = TrackedCallRecap(id, null)
            appendToCallConversation(id, "", summary, recap)
        }
    }

    private fun runRecapAction(session: MeetingMinutesExporter.Session, organize: Boolean) {
        val locale = LocaleManager.currentResourceLocale(this)
        if (organize) {
            if (isBusy() || !homeUi.inputBar.input.enabled) {
                explainBusy()
                return
            }
            cancelBackfillAndRun {
                if (isBusy() || !homeUi.inputBar.input.enabled) {
                    explainBusy()
                    return@cancelBackfillAndRun
                }
                val selected = LlamaEngine.getSelectedModel(applicationContext)
                if (selected.isImage || selected.isTts || selected.isH3Video || !selected.checkActivation(this)) return@cancelBackfillAndRun
                val prompt = MeetingMinutesExporter.buildLlmMinutesPrompt(session, locale)
                if (canReuseLoadedChatModel(selected)) sendPrompt(prompt) else beginModelFlow(prompt)
            }
        } else {
            val exported = MeetingMinutesExporter.copyMarkdownToClipboard(
                this, MeetingMinutesExporter.buildMarkdown(session, locale),
            )
            Toast.makeText(this, if (exported) R.string.image_error_copied else R.string.omni_recap_copy_failed,
                Toast.LENGTH_SHORT).show()
        }
    }

    private val getMedia = registerForActivityResult(
        ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            cancelBackfillAndRun { chatMediaCoordinator.handleSelectedMedia(uri) }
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
        if (isOmniPostCallFinishing()) {
            cancelBackfillAndRun { handleUserInput() }
            return
        }
        val selected = LlamaEngine.getSelectedModel(applicationContext)
        val rawInput = homeUi.inputText()
        if (selected.isH3Video) {
            // H3 uses its own video+audio generator screen (the imagegen video API).
            startActivity(
                Intent(this, H3VideoActivity::class.java)
                    .putExtra(H3VideoActivity.EXTRA_MODEL_ID, selected.id)
                    .putExtra(H3VideoActivity.EXTRA_PROMPT, rawInput.trim())
            )
            homeUi.inputController.clearText()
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
                readAloud.stop()
                clearStagedImage()
                imageToolCoordinator.beginImageGeneration(action.prompt)
                return
            }
            is ComposerSendAction.SendStagedImage -> {
                if (!selected.checkActivation(this)) return
                val consumed = imageAttachmentCoordinator.consumeForSend() ?: return
                readAloud.stop()
                val effectiveDoc = currentDoc?.refitToContext(
                    LlamaEngine.getContextSize(applicationContext),
                    LlamaEngine.getMaxContextSize(applicationContext)
                )
                clearAttachedDocument()
                homeUi.inputController.clearText()
                homeUi.inputController.clearFocus()
                homeUi.inputController.hideKeyboard()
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
                readAloud.stop()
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
        if (ev.action == MotionEvent.ACTION_DOWN && composerFocused) {
            if (!inputBarBounds.contains(ev.x.toInt(), ev.y.toInt())) {
                homeUi.inputController.clearFocusAndHideKeyboard()
                composerFocused = false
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

    private fun unloadForStaleToolPromptIfIdle() {
        // The send path checks the prompt fingerprints again if chat is busy now.
        if (!::engine.isInitialized || !isModelReady || !engine.isReady ||
            !modelSessionCoordinatorDelegate.isInitialized() || engine.hasPendingSettingsChatSetup ||
            isBusy() || isVideoProcessingActive() || isOmniPostCallFinishing()
        ) return

        val model = LlamaEngine.getSelectedModel(applicationContext)
        if (!LlamaEngine.hasLoadedWeights(model)) return

        val reloadReason = ChatModelSessionCoordinator.resolveToolPromptReloadReason(
            includeToolPromptCheck = true,
            appliedImageTool = modelSessionCoordinator.lastSystemPromptHadImageTool,
            currentImageTool = LlamaEngine.isImageToolEnabled(applicationContext),
            appliedAgentFingerprint = modelSessionCoordinator.lastAgentToolsPromptFingerprint,
            currentAgentFingerprint = agentToolsCoordinator.promptFingerprint(),
        )
        val toastRes = when (reloadReason) {
            ChatModelSessionCoordinator.ToolPromptReloadReason.NONE -> return
            ChatModelSessionCoordinator.ToolPromptReloadReason.IMAGE_TOOL_ONLY ->
                R.string.config_reload_for_prompt
            ChatModelSessionCoordinator.ToolPromptReloadReason.AGENT_TOOLS ->
                R.string.config_reload_for_tools
        }

        isToolPromptUnloading = true
        refreshSendButtonState()
        lifecycleScope.launch {
            try {
                val unloaded = runCatchingNonCancellation { engine.unloadModel() }.isSuccess &&
                    !LlamaEngine.hasLoadedWeights(model)
                if (unloaded) {
                    isModelReady = false
                    modelSessionCoordinator.resetAppliedPromptFingerprints()
                    Toast.makeText(this@MainActivity, toastRes, Toast.LENGTH_SHORT).show()
                }
            } finally {
                isToolPromptUnloading = false
                refreshSendButtonState()
            }
        }
    }

    override fun onStart() {
        super.onStart()
        isActivityStarted = true
        if (::homeChatListState.isInitialized) homeChatListState.setStreamingVisible(true)
        if (GenerationForegroundService.isActive()) {
            GenerationForegroundService.ensureForegroundIfActive(this, requireStartedLifecycle = false)
        }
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
        val selectedOnResume = LlamaEngine.getSelectedModel(applicationContext)
        if (::homeUi.isInitialized && (selectedOnResume.isTts || !::engine.isInitialized)) {
            refreshChatCapabilityToggles(selectedOnResume)
        }
        // Re-check: if the model was switched to a TTS model while this
        // activity was in the background, redirect to TtsActivity.
        if (selectedOnResume.isTts) {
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
        // Selection is lazy: a model switch (here or on the model manager page)
        // only updates the title/selection. The engine keeps whatever model it
        // currently has until the next request, which then unloads + loads the
        // selected model. loadedModelId is read strictly from LlamaEngine so
        // handleUserInput() always detects loadedModelId != selected.id.
        if (returningFromInternal) syncSelectedModelUi()
        if (inlineDownloadCoordinatorDelegate.isInitialized()) {
            inlineDownloadCoordinator.onModelSelectionChanged(selectedOnResume.id)
        }
        if (LlamaEngine.consumeModelSwitched(applicationContext)) {
            cancelOmniBackfill()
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
                    pendingRestoreState.setPending(currentConversationId != null)
                }
                MainActivityLifecycleGuard.PostModelSwitchAction.KEEP_RESIDENT_CHAT -> {
                    updateUIForModelType()
                }
                MainActivityLifecycleGuard.PostModelSwitchAction.RESET_RESIDENT_CONTEXT -> {
                    updateUIForModelType()
                    pendingRestoreState.clearUnconditionally()
                    clearEngineContext()
                }
            }
        } else {
            val selected = selectedOnResume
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
                    homeUi.topBar = homeUi.topBar.copy(
                        titleRes = if (effectiveVision) R.string.app_title else R.string.app_title_text
                    )
                    val showImageBtn = effectiveVision && !isImageMode() && !isOmniDuplexMode(current)
                    val inputEnabledNow = homeUi.inputBar.input.enabled
                    homeUi.updateInput { st ->
                        st.copy(
                            imageButton = st.imageButton.copy(
                                visible = showImageBtn,
                                enabled = showImageBtn && inputEnabledNow,
                            )
                        )
                    }
                    updateCameraButton(showImageBtn)
                    clearStagedImageIfIncompatible(visionAvailable = effectiveVision, imageMode = isImageMode())
                    refreshWelcomeCard(!effectiveVision)
                }
            }
        }
        if (!defensiveUnloadInProgress && !reloadResidualAdapterIfNeeded()) {
            unloadForStaleToolPromptIfIdle()
            if (!isToolPromptUnloading && !prepareChatAfterSettingsLoad()) {
                restorePendingConversationIfReady()
            }
        }
        scheduleVoiceTranscriptionDelivery()
    }

    private fun reloadResidualAdapterIfNeeded(): Boolean {
        if (isResidualAdapterReloading) return true
        if (!isActivityResumed || navigatingInternalActivity || !::engine.isInitialized ||
            !engine.needsResidualAdapterReload()
        ) return false

        isResidualAdapterReloading = true
        refreshSendButtonState()
        val generation = promptExecutionCoordinatorIfReady()?.generationJob
        requestGenerationStop(generation)
        lifecycleScope.launch {
            try {
                generation?.join()
                if (!isActivityResumed || !engine.needsResidualAdapterReload()) return@launch
                val selected = LlamaEngine.getSelectedModel(applicationContext)
                if (LlamaEngine.hasLoadedWeights(selected)) {
                    modelSessionCoordinator.loadDefaultModel(reloadResident = true)
                } else {
                    engine.unloadModel()
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                ChatStreamErrorFormatter.showChatModelLoadError(this@MainActivity, e)
            } finally {
                isResidualAdapterReloading = false
                refreshSendButtonState()
            }
        }
        return true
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
            pendingRestoreState.markPending()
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
            pendingRestoreState.markPending()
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
        !isOmniCallActive() && !isOmniPostCallFinishing() && !pendingBackfillAction &&
            modelSessionCoordinator.prepareChatAfterSettingsLoad()

    override fun onSaveInstanceState(outState: Bundle) {
        restorableConversationId()?.let { outState.putString(STATE_CURRENT_CONVERSATION, it) }
        if (::homeUi.isInitialized) {
            val value = homeUi.inputBar.input.value
            outState.putString(STATE_INPUT_TEXT, value.text)
            outState.putInt(STATE_INPUT_SELECTION_START, value.selection.start)
            outState.putInt(STATE_INPUT_SELECTION_END, value.selection.end)
            outState.putBoolean(STATE_DRAWER_OPEN, homeUi.drawerVisible)
        }
        if (::homeListState.isInitialized) {
            outState.putInt(STATE_LIST_INDEX, homeListState.firstVisibleItemIndex)
            outState.putInt(STATE_LIST_OFFSET, homeListState.firstVisibleItemScrollOffset)
        }
        super.onSaveInstanceState(outState)
    }

    private fun restoreListAndDrawerState(savedInstanceState: Bundle?) {
        if (savedInstanceState == null) return
        if (savedInstanceState.containsKey(STATE_LIST_INDEX)) {
            pendingRestoredListIndex = savedInstanceState
                .getInt(STATE_LIST_INDEX, 0)
                .coerceAtLeast(0)
            pendingRestoredListOffset = savedInstanceState
                .getInt(STATE_LIST_OFFSET, 0)
                .coerceAtLeast(0)
        }
        pendingRestoredDrawerOpen = savedInstanceState.getBoolean(STATE_DRAWER_OPEN, false)
    }

    private fun restorePendingListScrollIfNeeded(index: Int?, offset: Int) {
        restoreScrollJob?.cancel()
        if (messages.isEmpty() || index == null || (index <= 0 && offset <= 0)) return
        val loadToken = conversationLoadToken
        // Use AndroidUiDispatcher.Main (non-immediate and backed by
        // AndroidUiFrameClock) plus withFrameNanos so the snapshot emission from
        // inside AndroidComposeView.onMeasure never re-enters measure/layout
        // synchronously via LazyListState.scrollToItem.
        restoreScrollJob = lifecycleScope.launch(AndroidUiDispatcher.Main) {
            val itemCount = withTimeoutOrNull(2_000L) {
                snapshotFlow { homeListState.layoutInfo.totalItemsCount }.first { it > 0 }
            } ?: return@launch
            withFrameNanos {}
            if (conversationLoadToken != loadToken || isDestroyed || isFinishing) return@launch
            val target = index.coerceIn(0, itemCount - 1)
            homeListState.scrollToItem(target, offset)
            // Tables can grow after the first measurement and clamp the initial offset.
            delay(200)
            if (conversationLoadToken == loadToken && !isDestroyed && !isFinishing &&
                !homeListState.isScrollInProgress && homeListState.firstVisibleItemIndex == target &&
                homeListState.firstVisibleItemScrollOffset < offset
            ) {
                homeListState.scrollToItem(target, offset)
            }
        }
    }

    private fun restoreComposerDraft(savedInstanceState: Bundle?) {
        val text = savedInstanceState?.getString(STATE_INPUT_TEXT) ?: return
        if (text.isEmpty()) return
        val start = savedInstanceState
            .getInt(STATE_INPUT_SELECTION_START, text.length)
            .coerceIn(0, text.length)
        val end = savedInstanceState
            .getInt(STATE_INPUT_SELECTION_END, start)
            .coerceIn(0, text.length)
        homeUi.updateInputValue(TextFieldValue(text, TextRange(start, end)))
    }

    override fun onPause() {
        if (heldVoiceTurn != null) {
            releaseHeldVoiceTurn(discard = true)
            refreshSendButtonState()
        }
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
        readAloud.stop()
        omniCallSheet?.dismiss()
        releaseHeldVoiceTurn(discard = true)
        if (liveCameraSheetDelegate.isInitialized()) liveCameraSheetController.dismiss()
        if (omniVoiceSheetDelegate.isInitialized()) omniVoiceSheetController.dismiss()
        if (omniVideoCallDelegate.isInitialized() && !omniVideoCallController.keepsRunningInBackground) {
            omniVideoCallController.dismiss()
        }
        if ((application as MiniCPMApplication).isModelManagerVisible) navigatingInternalActivity = true
        isActivityStarted = false
        cancelBottomSettleAnchor()
        if (::homeChatListState.isInitialized) homeChatListState.setStreamingVisible(false)
        persistCurrentConversation()
        super.onStop()
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        ImageResultImageLoader.clear()
    }

    override fun onDestroy() {
        readAloud.release()
        restoreScrollJob?.cancel()
        ImageResultImageLoader.clear()
        omniCallSheet?.dismiss()
        cancelHeldVoiceSession()
        val destroyStopPlan = MainActivityLifecycleGuard.planDestroyStops(isFinishing = isFinishing)
        if (destroyStopPlan.stopChatGeneration) {
            requestGenerationStop()
        }
        if (destroyStopPlan.stopImageGeneration && imageToolCoordinatorDelegate.isInitialized()) {
            imageToolCoordinator.stopGeneration()
        }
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
        if (omniVoiceSheetDelegate.isInitialized()) omniVoiceSheetController.dismiss()
        if (omniVideoCallDelegate.isInitialized()) omniVideoCallController.dismiss()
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
            val sharedEngine = engine
            val videoActive = omniVideoCallDelegate.isInitialized() && omniVideoCallController.isActive
            val voiceActive = omniVoiceSheetDelegate.isInitialized() && omniVoiceSheetController.isActive
            when {
                videoActive && voiceActive -> omniVideoCallController.onReleased {
                    omniVoiceSheetController.onReleased {
                        if (activeInstanceCount == 0) sharedEngine.destroy()
                    }
                }
                videoActive -> omniVideoCallController.onReleased {
                    if (activeInstanceCount == 0) sharedEngine.destroy()
                }
                voiceActive -> omniVoiceSheetController.onReleased {
                    if (activeInstanceCount == 0) sharedEngine.destroy()
                }
                else -> sharedEngine.destroy()
            }
        }
        super.onDestroy()
    }

    companion object {
        private val TAG = MainActivity::class.java.simpleName
        private var activeInstanceCount = 0
        private const val STATE_CURRENT_CONVERSATION = "state_current_conversation"
        private const val STATE_INPUT_TEXT = "state_input_text"
        private const val STATE_INPUT_SELECTION_START = "state_input_selection_start"
        private const val STATE_INPUT_SELECTION_END = "state_input_selection_end"
        private const val STATE_LIST_INDEX = "state_list_index"
        private const val STATE_LIST_OFFSET = "state_list_offset"
        private const val STATE_DRAWER_OPEN = "state_drawer_open"
        // Process-local handoff for trusted locale restarts (never read from external Intents).
        private val pendingLocaleRestoreConversationId =
            java.util.concurrent.atomic.AtomicReference<String?>(null)
    }
}

/** Holds completed voice input until the current composer can dispatch it. */
internal class VoiceTranscriptionQueue {
    data class Entry(val text: String, val conversationId: String?, val model: ModelInfo)
    data class Delivery(val entry: Entry, val matchesOriginalTarget: Boolean)

    private val pending = ArrayDeque<Entry>()
    val isEmpty: Boolean get() = pending.isEmpty()

    fun add(entry: Entry) {
        pending.addLast(entry)
    }

    fun take(
        resumed: Boolean,
        composerAvailable: Boolean,
        engineState: LlamaState,
        conversationId: String?,
        matchesModel: (ModelInfo) -> Boolean,
    ): Delivery? {
        if (!resumed || !composerAvailable) return null
        when (engineState) {
            LlamaState.Initialized, LlamaState.ModelReady, is LlamaState.Error -> Unit
            else -> return null
        }
        val entry = pending.removeFirstOrNull() ?: return null
        return Delivery(entry, entry.conversationId == conversationId && matchesModel(entry.model))
    }
}
