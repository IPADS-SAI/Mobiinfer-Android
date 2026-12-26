package com.mobiinfer.demo

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.res.Configuration
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Looper
import android.os.SystemClock
import android.text.Editable
import android.text.TextWatcher
import android.util.Log
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.view.inputmethod.InputMethodManager
import android.widget.ArrayAdapter
import android.widget.ImageButton
import android.widget.ImageView
import android.widget.ListPopupWindow
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.GravityCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding
import androidx.drawerlayout.widget.DrawerLayout
import androidx.lifecycle.lifecycleScope
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.appbar.AppBarLayout
import com.google.android.material.button.MaterialButton
import com.google.android.material.progressindicator.CircularProgressIndicator
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.google.android.material.textfield.TextInputEditText
import com.mobiinfer.demo.imagegen.ImageTool
import com.mobiinfer.demo.imagegen.SystemPrompts
import com.mobiinfer.demo.tools.AgentToolsCoordinator
import com.mobiinfer.demo.tools.AgentToolsEngine
import com.mobiinfer.demo.tools.AgentToolsProtocol
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.onCompletion
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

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
    private lateinit var conversationAdapter: ConversationAdapter

    private var currentConversationId: String? = null
    private var conversationLoadJob: Job? = null
    private var conversationListJob: Job? = null
    private var exportConversationJob: Job? = null
    private var conversationLoadToken = 0L
    private var isLoadingConversation = false
    // Set when the UI is showing a conversation whose history still needs to be
    // pushed into the engine (cold start, model reload, or conversation switch).
    private var pendingRestore = false
    // Throttle for the in-flight streaming checkpoint (see [persistDuringStreaming]).
    private var lastStreamPersistAt = 0L
    // While the model streams, only keep the list pinned to the bottom when the
    // user has not scrolled away. Scrolling up disables it until they return to
    // the bottom (or send a new message).
    private var autoFollowStreaming = true
    private val bottomSettleAnchor = StreamingBottomAnchor()
    private var bottomSettleListenerAttached = false
    private var bottomSettlePinPosted = false
    private var bottomSettleTimeoutRunnable: Runnable? = null

    private val bottomSettlePinRunnable = Runnable {
        bottomSettlePinPosted = false
        if (bottomSettleAnchor.isArmed) {
            pinChatToBottomNow(onlyIfFollowing = true)
        }
    }

    private val bottomSettleLayoutListener = View.OnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
        if (!bottomSettleAnchor.isArmed) {
            detachBottomSettleObservers()
            return@OnLayoutChangeListener
        }
        val adapterCount = chatAdapter.itemCount
        val layoutManager = recyclerChat.layoutManager as? LinearLayoutManager
        val lastItemHeight = if (layoutManager != null && adapterCount > 0) {
            layoutManager.findViewByPosition(adapterCount - 1)
                ?.let { measureLastItemSpan(layoutManager, it) } ?: 0
        } else {
            0
        }
        val action = bottomSettleAnchor.onLayoutChanged(
            nowMs = SystemClock.uptimeMillis(),
            autoFollow = autoFollowStreaming,
            itemCount = adapterCount,
            lastItemHeight = lastItemHeight,
            recyclerHeight = recyclerChat.height,
            paddingTop = recyclerChat.paddingTop,
            paddingBottom = recyclerChat.paddingBottom,
            canScrollDown = recyclerChat.canScrollVertically(1),
        )
        when (action) {
            StreamingBottomAnchor.LayoutAction.PIN_BOTTOM -> {
                if (!bottomSettlePinPosted) {
                    bottomSettlePinPosted = true
                    recyclerChat.post(bottomSettlePinRunnable)
                }
            }
            StreamingBottomAnchor.LayoutAction.DISARM -> detachBottomSettleObservers()
            StreamingBottomAnchor.LayoutAction.NONE -> Unit
        }
    }

    private lateinit var engine: LlamaEngine
    private var generationJob: Job? = null

    // Whether the resident chat model was loaded with the generate_image tool
    // in its system prompt; null while no model is loaded.
    private var lastSystemPromptHadImageTool: Boolean? = null
    // Secret-free fingerprint of active opt-in agent tools applied to the
    // resident system prompt ("" when all agent tools are OFF).
    private var lastAgentToolsPromptFingerprint: String? = null
    private var contextRefreshJob: Job? = null

    private var isModelReady = false
    private var hasAutoLoaded = false
    /** Single source of truth for the model currently resident in [LlamaEngine]. */
    private val loadedModelId: String?
        get() = LlamaEngine.loadedModelId

    private class InlineDownload(val id: Long, val modelId: String) {
        var preflightInProgress = false
    }

    private var pendingPrompt: String? = null
    private var pendingDocument: DocumentTextExtractor.ExtractedDocument? = null
    private var inlineDownload: InlineDownload? = null
    private var inlineSendJob: Job? = null
    private var pendingImageRequest: ImageRequest? = null
    private var onDownloadNotificationReady: ((Boolean) -> Unit)? = null
    private val downloadNotificationPrompt = DownloadNotificationPrompt(this) { proceed ->
        val callback = onDownloadNotificationReady
        onDownloadNotificationReady = null
        callback?.invoke(proceed)
    }
    private var isInlineDownloading = false
    @Volatile
    private var isInlineModelLoad = false
    @Volatile
    private var isDefaultModelLoad = false
    private var lastDownloadUiAt = 0L
    private var messageIdCounter = 1L
    private val messages = mutableListOf<ChatMessage>()

    // A blank draft has no messages file. An in-flight history load, however,
    // temporarily has an empty UI and must keep its original ID.
    private fun restorableConversationId(): String? = currentConversationId?.takeIf {
        ConversationStore.isValidConversationId(it) &&
            (isLoadingConversation || ConversationStore.hasPersistableContent(messages))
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

    private var xiaomiNpuNoticeDialog: AlertDialog? = null
    private var legacySnapdragonNoticeDialog: AlertDialog? = null

    private val crashReportCoordinator: CrashReportCoordinator by lazy {
        CrashReportCoordinator(activity = this)
    }

    private val chatExportCoordinator: ChatExportCoordinator by lazy {
        ChatExportCoordinator(this)
    }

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
                    isModelReady && loadedModelId == selected.id && ::engine.isInitialized ->
                        engine.isVisionSupported
                    else -> null
                }
            },
            isVideoSupported = {
                val selected = LlamaEngine.getSelectedModel(applicationContext)
                if (isModelReady && loadedModelId == selected.id && ::engine.isInitialized) {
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
                generationJob?.isActive == true ||
                    isImagePrefillingActive() ||
                    isVideoProcessingActive() ||
                    isDocumentExtracting() ||
                    isImageStaging() ||
                    isLoadingConversation ||
                    isInlineModelLoad ||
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
            currentGenerationToken = {
                if (imageToolCoordinatorDelegate.isInitialized()) imageToolCoordinator.currentGenerationToken else 0L
            },
            createLoadProgressUi = { statusMessageId -> imageToolCoordinator.createImageProgressUi(statusMessageId) },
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
            isEngineInitialized = { ::engine.isInitialized },
            engineProvider = { engine },
            isModelReady = { isModelReady },
            setModelReady = { isModelReady = it },
            isPendingRestore = { pendingRestore },
            setPendingRestore = { pendingRestore = it },
            isInlineBusy = { isInlineDownloading || isInlineModelLoad },
            contextRefreshJobProvider = { contextRefreshJob },
            generationJobProvider = { generationJob },
            setGenerationJob = { generationJob = it },
            onPrepareComposerForImageDraw = {
                etInput.text = null
                etInput.clearFocus()
                (getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager)
                    .hideSoftInputFromWindow(etInput.windowToken, 0)
                collapseAppBar()
                cancelBottomSettleAnchor()
                autoFollowStreaming = true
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

    private val chatMediaCoordinatorDelegate = lazy {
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
            isInlineBusy = { isInlineDownloading || isInlineModelLoad },
            isGenerationActive = { generationJob?.isActive == true },
            onClearStagedImage = ::clearStagedImage,
            onTriggerVisionPrewarm = ::triggerVisionPrewarmIfEligible,
            onClearPendingTextAndImageRequest = {
                pendingPrompt = null
                pendingDocument = null
                pendingImageRequest = null
            },
            onShowDownloadPrompt = ::showDownloadPrompt,
            onLoadModelThenSend = { loadModelThenSend() },
            onEnableInput = ::enableInput,
            onRefreshSendButtonState = ::refreshSendButtonState,
            onScrollToBottom = { scrollToBottom() },
            onPersistConversation = ::persistCurrentConversation,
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

        if (!maybeShowLegacySnapdragonNotice()) {
            maybeShowXiaomiNpuMmapNotice()
        }
    }

    private fun maybeShowLegacySnapdragonNotice(): Boolean {
        if (isFinishing || isDestroyed) return false
        if (!ModelPrefsStore.shouldShowLegacySnapdragonNotice(this)) return false
        val chip = ModelPrefsStore.detectLegacySnapdragonChip() ?: return false
        if (legacySnapdragonNoticeDialog?.isShowing == true) return true
        val chipNameRes = when (chip) {
            ModelPrefsStore.LegacySnapdragonChip.SD_8_GEN_1 -> R.string.legacy_snapdragon_chip_8_gen_1
            ModelPrefsStore.LegacySnapdragonChip.SD_8_PLUS_GEN_1 -> R.string.legacy_snapdragon_chip_8_plus_gen_1
            ModelPrefsStore.LegacySnapdragonChip.SD_8_GEN_2 -> R.string.legacy_snapdragon_chip_8_gen_2
            ModelPrefsStore.LegacySnapdragonChip.SD_8S_GEN_3 -> R.string.legacy_snapdragon_chip_8s_gen_3
            ModelPrefsStore.LegacySnapdragonChip.SD_8_GEN_3 -> R.string.legacy_snapdragon_chip_8_gen_3
        }
        val chipLabel = getString(chipNameRes)
        val deviceModel = Build.MODEL.orEmpty().trim()
        val deviceLabel = if (deviceModel.isNotEmpty()) {
            getString(R.string.legacy_snapdragon_device_with_model, deviceModel, chipLabel)
        } else {
            chipLabel
        }
        val dialog = AlertDialog.Builder(this)
            .setTitle(R.string.legacy_snapdragon_notice_title)
            .setMessage(getString(R.string.legacy_snapdragon_notice_message, deviceLabel))
            .setPositiveButton(R.string.legacy_snapdragon_notice_ok) { _, _ ->
                ModelPrefsStore.markLegacySnapdragonNoticeShown(this)
            }
            .setOnCancelListener {
                ModelPrefsStore.markLegacySnapdragonNoticeShown(this)
            }
            .setOnDismissListener {
                legacySnapdragonNoticeDialog = null
                if (!isFinishing && !isDestroyed) {
                    maybeShowXiaomiNpuMmapNotice()
                }
            }
            .create()
        legacySnapdragonNoticeDialog = dialog
        dialog.show()
        return true
    }

    private fun maybeShowXiaomiNpuMmapNotice() {
        if (isFinishing || isDestroyed) return
        if (!ModelPrefsStore.shouldShowXiaomiNpuMmapNotice(this)) return
        if (xiaomiNpuNoticeDialog?.isShowing == true) return
        val dialog = AlertDialog.Builder(this)
            .setTitle(R.string.xiaomi_npu_mmap_notice_title)
            .setMessage(R.string.xiaomi_npu_mmap_notice_message)
            .setPositiveButton(R.string.xiaomi_npu_mmap_notice_ok) { _, _ ->
                ModelPrefsStore.markXiaomiNpuMmapNoticeShown(this)
            }
            .setOnCancelListener {
                ModelPrefsStore.markXiaomiNpuMmapNoticeShown(this)
            }
            .setOnDismissListener {
                xiaomiNpuNoticeDialog = null
            }
            .create()
        xiaomiNpuNoticeDialog = dialog
        dialog.show()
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
                    if (isActivityResumed &&
                        pendingRestore &&
                        ::engine.isInitialized &&
                        engine.isReady &&
                        MainActivityLifecycleGuard.shouldRunObserverContextSync(
                            engineIsReady = engine.isReady,
                            engineLoadedModelId = loadedModelId,
                            selectedModelId = LlamaEngine.getSelectedModel(applicationContext).id,
                            isInlineModelLoad = isInlineModelLoad,
                            isQuietReload = isQuietReloadActive(),
                            isDefaultModelLoad = isDefaultModelLoad,
                            navigatingInternalActivity = navigatingInternalActivity,
                            settingsChatSetupPending = engine.hasPendingSettingsChatSetup,
                        )
                    ) {
                        restoreCurrentConversationHistory()
                    } else if (!etInput.isEnabled) {
                        enableInput(true)
                    }
                }
            }
        }
        drawerLayout = findViewById(R.id.drawer_layout)
        recyclerConversations = findViewById(R.id.recycler_conversations)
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
            MarkdownRenderer.create(this),
            MarkdownRenderer.createStreaming(this)
        )
        lifecycleScope.launch {
            combine(
                LlamaEngine.backendProbedFlow,
                LlamaEngine.htpLoadRejectedFlow,
                LlamaEngine.htpProbeCrashedFallbackFlow,
            ) { _, _, _ -> Unit }.collect {
                val index = chatAdapter.currentList.indexOfFirst { it is ChatMessage.WelcomeCard }
                if (index >= 0) chatAdapter.notifyItemChanged(index)
            }
        }
        chatAdapter.setOnStopClick {
            engine.cancelGeneration()
            if (agentToolsCoordinatorDelegate.isInitialized() && agentToolsCoordinator.isAnyToolEnabled()) {
                generationJob?.cancel()
            }
            // A draw is not part of the llama stream: without this the stop
            // button left the image job running for its full minute.
            cancelImageJob()
        }
        chatAdapter.setOnImageClick { path -> ImageViewer.show(this, path) }
        chatAdapter.setOnImageLongClick { path -> ImageViewer.saveToGallery(this, path) }
        chatAdapter.setOnImageReseed { id -> imageToolCoordinator.reseedImageGeneration(id) }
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
        chatAdapter.setOnDownloadConfirm {
            startInlineDownload()
        }
        chatAdapter.setOnDownloadCancel {
            cancelDownloadPrompt()
        }
        chatAdapter.setOnDownloadPause {
            if (isInlineDownloading && inlineDownload?.modelId == ModelDownloadController.runningModelId()) {
                ModelDownloadService.pause(this)
            }
        }
        chatAdapter.setOnDownloadResume {
            startInlineDownload()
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

        recyclerChat.layoutManager = LinearLayoutManager(this)
        recyclerChat.adapter = chatAdapter
        (recyclerChat.itemAnimator as? androidx.recyclerview.widget.SimpleItemAnimator)?.supportsChangeAnimations = false
        recyclerChat.addOnScrollListener(object : RecyclerView.OnScrollListener() {
            override fun onScrollStateChanged(view: RecyclerView, newState: Int) {
                if (newState == RecyclerView.SCROLL_STATE_DRAGGING ||
                    newState == RecyclerView.SCROLL_STATE_SETTLING
                ) {
                    // User initiated a drag or fling: immediately cancel any
                    // post-stream settle anchor so we never fight their touch.
                    cancelBottomSettleAnchor()
                }
                if (newState == RecyclerView.SCROLL_STATE_DRAGGING) {
                    // The user grabbed the list: follow only if they are at the bottom.
                    autoFollowStreaming = isChatAtBottom()
                } else if (newState == RecyclerView.SCROLL_STATE_IDLE && isChatAtBottom()) {
                    autoFollowStreaming = true
                }
            }

            override fun onScrolled(view: RecyclerView, dx: Int, dy: Int) {
                // During a user drag/fling follow the viewport; while idle only
                // re-enable following, never disable it (layout changes from
                // growing messages also emit onScrolled).
                if (view.scrollState == RecyclerView.SCROLL_STATE_IDLE) {
                    if (isChatAtBottom()) autoFollowStreaming = true
                } else {
                    autoFollowStreaming = isChatAtBottom()
                }
            }
        })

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

    private fun setupConversationDrawer() {
        conversationAdapter = ConversationAdapter(
            onOpen = { meta ->
                if (meta.id != currentConversationId) openConversation(meta.id, restoreContext = true)
                drawerLayout.closeDrawers()
            },
            onDelete = { meta -> confirmDeleteConversation(meta) },
            onRename = { meta -> showRenameDialog(meta) }
        )
        recyclerConversations.layoutManager = LinearLayoutManager(this)
        recyclerConversations.adapter = conversationAdapter
    }

    private fun refreshConversationList() {
        val appCtx = applicationContext
        conversationListJob?.cancel()
        conversationListJob = lifecycleScope.launch {
            val items = withContext(ConversationStore.ioDispatcher) {
                ConversationStore.list(appCtx)
            }
            if (isDestroyed || isFinishing) return@launch
            conversationAdapter.submit(items, currentConversationId)
        }
    }

    /**
     * Shows [id] in the chat and, when [restoreContext] is set, replays its
     * history into the engine so follow-up turns keep their context.
     */
    private fun cancelActiveGeneration() {
        val job = generationJob
        if (job != null && job.isActive) {
            if (::engine.isInitialized) {
                runCatching { engine.cancelGeneration() }
            }
            job.cancel()
        }
        generationJob = null
    }

    // Message IDs restart in each conversation. Detach the inline card and
    // pending send before replacing the list, leaving any service download alone.
    private fun detachInlineSend() {
        val job = inlineSendJob
        if (job == null && inlineDownload == null) return
        if (job != null) {
            inlineSendJob = null
            job.cancel()
            isInlineModelLoad = false
            chatAdapter.clearActiveAiMessage()
        }
        removeDownloadPrompt()
        isInlineDownloading = false
        pendingPrompt = null
        pendingDocument = null
        pendingImageRequest = null
        if (chatMediaCoordinatorDelegate.isInitialized()) {
            chatMediaCoordinator.clearPendingMedia()
        }
    }

    private fun cancelImageJob() {
        if (imageToolCoordinatorDelegate.isInitialized()) {
            imageToolCoordinator.cancelImageJob()
        }
    }

    private fun showConversationStorageError() {
        runOnUiThread {
            if (!isDestroyed && !isFinishing) {
                Toast.makeText(this, R.string.conversation_storage_error, Toast.LENGTH_LONG).show()
            }
        }
    }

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
        currentConversationId = id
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
                    isImageMode = selectedModel.isImage && isImageMode()
                )
            )
            messageIdCounter = 1L
            chatAdapter.submitList(messages.toList())
            pendingRestore = false
            if (::engine.isInitialized && engine.isReady) {
                clearEngineContext()
            } else if (!isBusy()) {
                enableInput(true)
            }
            conversationLoadJob = lifecycleScope.launch {
                val list = withContext(ConversationStore.ioDispatcher) {
                    ConversationStore.list(appCtx)
                }
                if (loadToken != conversationLoadToken || isDestroyed || isFinishing) return@launch
                conversationAdapter.submit(list, currentConversationId)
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
                val msgs = ConversationStore.loadOrNull(appCtx, id)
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
            if (loaded.isEmpty()) {
                messages.add(
                    ChatMessage.WelcomeCard(
                        isTextOnly = !isSelectedModelVisionAvailable(selectedModel),
                        isImageMode = selectedModel.isImage && isImageMode()
                    )
                )
            }
            messages.addAll(loaded)
            messageIdCounter = (loaded.maxOfOrNull { it.id } ?: 0L) + 1L
            chatAdapter.submitList(messages.toList())
            conversationAdapter.submit(list, currentConversationId)

            pendingRestore = restoreContext && loaded.isNotEmpty()
            if (pendingRestore &&
                ::engine.isInitialized &&
                engine.state.value is LlamaState.ModelReady &&
                MainActivityLifecycleGuard.shouldRunObserverContextSync(
                    engineIsReady = engine.isReady,
                    engineLoadedModelId = loadedModelId,
                    selectedModelId = selectedModel.id,
                    isInlineModelLoad = isInlineModelLoad,
                    isQuietReload = isQuietReloadActive(),
                    isDefaultModelLoad = isDefaultModelLoad,
                    navigatingInternalActivity = navigatingInternalActivity,
                    settingsChatSetupPending = engine.hasPendingSettingsChatSetup,
                )
            ) {
                restoreCurrentConversationHistory()
            } else if (!isBusy()) {
                enableInput(true)
            }
        }
    }

    /**
     * Saves now, then runs [afterwards] in the same IO task. Ordering is what
     * matters here, not blocking: image pruning must not read an older
     * messages.json than the one that references the new PNG, or it deletes a
     * picture that is already on screen. Sequencing them avoids that without
     * freezing the main thread on disk I/O.
     */
    private fun persistCurrentConversationThen(afterwards: () -> Unit) {
        val id = currentConversationId
        if (id == null || isLoadingConversation) {
            afterwards()
            return
        }
        val appCtx = applicationContext
        val snapshot = ArrayList<ChatMessage>(messages.size).apply { addAll(messages) }
        ConversationStore.writeScope.launch {
            try {
                ConversationStore.save(appCtx, id, snapshot)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Conversation save failed", e)
                showConversationStorageError()
                return@launch
            }
            try {
                afterwards()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Post-save maintenance failed", e)
            }
        }
    }

    private fun persistCurrentConversation() {
        val id = currentConversationId ?: return
        if (isLoadingConversation) return
        // `messages` is only mutated on the main thread; snapshotting from an
        // IO/Default coroutine could race (ConcurrentModificationException or a
        // torn list), so marshal the snapshot to the main thread.
        if (Looper.myLooper() != Looper.getMainLooper()) {
            runOnUiThread { persistCurrentConversation() }
            return
        }
        val appCtx = applicationContext
        val snapshot = ArrayList<ChatMessage>(messages.size).apply { addAll(messages) }
        ConversationStore.writeScope.launch {
            try {
                ConversationStore.save(appCtx, id, snapshot)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Conversation save failed", e)
                showConversationStorageError()
            }
        }
    }

    /**
     * Checkpoints the conversation while the assistant answer is still
     * streaming, throttled to [STREAM_PERSIST_INTERVAL_MS]. Without this a
     * process kill mid-generation would leave the saved assistant bubble empty;
     * now at most ~1s of tokens are lost.
     */
    private fun persistDuringStreaming() {
        val now = System.currentTimeMillis()
        if (now - lastStreamPersistAt < STREAM_PERSIST_INTERVAL_MS) return
        lastStreamPersistAt = now
        persistCurrentConversation()
    }

    private fun restoreCurrentConversationHistory() {
        val id = currentConversationId ?: return
        pendingRestore = false
        if (!::engine.isInitialized) return
        val prev = contextRefreshJob
        enableInput(false)
        contextRefreshJob = lifecycleScope.launch(Dispatchers.IO) {
            val selfJob = coroutineContext[Job]
            try {
                prev?.join()
                if (!engine.isReady) return@launch
                val turns = ConversationStore.toHistoryTurns(
                    withContext(ConversationStore.ioDispatcher) {
                        ConversationStore.load(applicationContext, id)
                    }
                )
                val toolEnabled = LlamaEngine.isImageToolEnabled(applicationContext)
                if (agentToolsCoordinator.isAnyToolEnabled()) {
                    agentToolsCoordinator.syncAndDiscoverEnabledMcpServers()
                }
                val toolSchemas = agentToolsCoordinator.composeToolSchemasJson(toolEnabled)
                if (turns.isEmpty()) {
                    val applied = engine.appliedSystemPrompt
                    val expected = expectedChatSystemPrompt()
                    if (applied != null && applied != expected) {
                        engine.resetContextWithSystemPrompt(chatSystemPrompt(), toolEnabled, toolSchemas)
                        CriticalLog.log("chat", "empty restore refreshed stale system prompt")
                    }
                    return@launch
                }
                engine.resetAndRestoreConversation(
                    turns = turns,
                    systemPrompt = chatSystemPrompt(),
                    toolEnabled = toolEnabled,
                    toolSchemasOverride = toolSchemas,
                )
                withContext(Dispatchers.Main) { refreshConversationList() }
            } catch (e: CancellationException) {
                throw e
            } catch (e: DualStackBusyException) {
                Log.i(TAG, "Deferring conversation history restore while image stack is busy: ${e.message}")
                withContext(NonCancellable + Dispatchers.Main) {
                    if (currentConversationId == id) {
                        pendingRestore = true
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Failed to restore conversation history", e)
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

    private fun clearEngineContext() {
        if (!::engine.isInitialized ||
            engine.state.value !is LlamaState.ModelReady ||
            !MainActivityLifecycleGuard.shouldRunObserverContextSync(
                engineIsReady = engine.isReady,
                engineLoadedModelId = loadedModelId,
                selectedModelId = LlamaEngine.getSelectedModel(applicationContext).id,
                isInlineModelLoad = isInlineModelLoad,
                isQuietReload = isQuietReloadActive(),
                isDefaultModelLoad = isDefaultModelLoad,
                navigatingInternalActivity = navigatingInternalActivity,
                settingsChatSetupPending = engine.hasPendingSettingsChatSetup,
            )
        ) return
        val prev = contextRefreshJob
        enableInput(false)
        contextRefreshJob = lifecycleScope.launch(Dispatchers.IO) {
            val selfJob = coroutineContext[Job]
            try {
                prev?.join()
                if (!engine.isReady) return@launch
                val toolEnabled = LlamaEngine.isImageToolEnabled(applicationContext)
                if (agentToolsCoordinator.isAnyToolEnabled()) {
                    agentToolsCoordinator.syncAndDiscoverEnabledMcpServers()
                }
                val toolSchemas = agentToolsCoordinator.composeToolSchemasJson(toolEnabled)
                engine.resetContextWithSystemPrompt(chatSystemPrompt(), toolEnabled, toolSchemas)
                CriticalLog.log("chat", "context cleared and system prompt re-applied")
            } catch (e: CancellationException) {
                throw e
            } catch (e: DualStackBusyException) {
                Log.i(TAG, "Deferring clearContext while image stack is busy: ${e.message}")
            } catch (e: Exception) {
                Log.w(TAG, "clearContext failed", e)
                CriticalLog.log("chat", "clearContext failed: ${e.javaClass.simpleName}")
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

    private fun confirmDeleteConversation(meta: ConversationMeta) {
        ChatDialogs.showDeleteConversationDialog(
            activity = this,
            meta = meta,
            isCurrentConversation = { meta.id == currentConversationId },
            prepareDetachCurrent = {
                // Detach and silence the doomed conversation immediately so
                // neither onStop() nor openConversation() can re-save it.
                detachInlineSend()
                cancelActiveGeneration()
                cancelActiveImagePrefill()
                cancelImageJob()
                conversationLoadJob?.cancel()
                currentConversationId = null
                isLoadingConversation = true
                clearAttachedDocument()
                clearStagedImage()
                messages.clear()
                chatAdapter.submitList(emptyList())
                enableInput(false)
                ++conversationLoadToken
            },
            onDeletedCurrent = { deleteToken, nextId ->
                if (deleteToken != conversationLoadToken) {
                    refreshConversationList()
                    return@showDeleteConversationDialog
                }
                isLoadingConversation = false
                if (nextId != null) {
                    openConversation(nextId, restoreContext = true)
                } else {
                    openFreshDraft()
                }
            },
            onDeletedOther = ::refreshConversationList,
        )
    }

    private fun showRenameDialog(meta: ConversationMeta) {
        ChatDialogs.showRenameConversationDialog(this, meta, onRenamed = ::refreshConversationList)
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
            drawerLayout.openDrawer(androidx.core.view.GravityCompat.START)
        }
        findViewById<com.google.android.material.button.MaterialButton>(R.id.btn_new_conversation)
            .setOnClickListener { startNewConversation() }
        findViewById<View>(R.id.btn_export_conversation).setOnClickListener {
            drawerLayout.closeDrawers()
            if (exportConversationJob?.isActive == true) return@setOnClickListener
            val conversationId = currentConversationId
            val messagesSnapshot = messages.toList()
            val modelName = LlamaEngine.getSelectedModel(applicationContext).displayName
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

    /**
     * System message the chat model is loaded with. The generate_image tool is
     * described here; switching it off in the config page changes the text
     * and reloads the model (see onResume).
     */
    /**
     * Applies the chat system prompt to the freshly loaded model. The tool
     * schema has to be declared first: a tool-aware template (Qwen et al.)
     * only renders tools that were passed to common_chat_templates_apply(),
     * and that happens while the system prompt is formatted. Templates that
     * do not know about tools get them as text in the prompt instead.
     */
    private suspend fun applyChatSystemPrompt() {
        val toolEnabled = LlamaEngine.isImageToolEnabled(applicationContext)
        if (agentToolsCoordinator.isAnyToolEnabled()) {
            agentToolsCoordinator.syncAndDiscoverEnabledMcpServers()
        }
        val template = engine.chatTemplate()
        val templateKnowsTools = SystemPrompts.templateSupportsTools(template)
        val composedSchemas = agentToolsCoordinator.composeToolSchemasJson(toolEnabled)
        engine.setToolSchemas(
            if (templateKnowsTools) composedSchemas else null
        )
        DebugLogBridge.dump(
            "system-prompt",
            "templateKnowsTools=$templateKnowsTools toolEnabled=$toolEnabled " +
                "agentTools=${agentToolsCoordinator.isAnyToolEnabled()}\n--- template (head) ---\n" +
                template?.take(600)
        )
        engine.setSystemPrompt(chatSystemPrompt())
    }

    private fun expectedChatSystemPrompt(): String {
        val ctx = applicationContext
        val language = LocaleManager.currentLanguage(ctx)
        val base = SystemPrompts.chatSystemMessage(
            language = language,
            toolEnabled = LlamaEngine.isImageToolEnabled(ctx),
            defaultWidth = LlamaEngine.getImageGenWidth(ctx),
            defaultHeight = LlamaEngine.getImageGenHeight(ctx),
            defaultSteps = LlamaEngine.getImageGenSteps(ctx),
            defaultCfg = LlamaEngine.getImageGenCfg(ctx)
        )
        return agentToolsCoordinator.composeSystemPrompt(base, language)
    }

    private fun chatSystemPrompt(): String {
        val ctx = applicationContext
        val locale = LocaleManager.currentLanguage(ctx).tag
        val toolEnabled = LlamaEngine.isImageToolEnabled(ctx)
        lastSystemPromptHadImageTool = toolEnabled
        lastAgentToolsPromptFingerprint = agentToolsCoordinator.promptFingerprint()
        val prompt = expectedChatSystemPrompt()
        // The system prompt is the model's only source of truth about the
        // image tool; "it did not call the tool" is almost always this text
        // not having reached it, so keep a copy in the debug log.
        DebugLogBridge.dump("system-prompt", prompt)
        // DebugLogBridge only writes in debug builds; the shipped build needs a
        // durable record too, because "the model says it has no tool" is
        // indistinguishable from "the prompt never carried the tool".
        CriticalLog.log(
            "chat",
            "system prompt built: locale=$locale toolEnabled=$toolEnabled " +
                "agentTools=${agentToolsCoordinator.isAnyToolEnabled()} " +
                "hasToolSection=${prompt.contains(ImageTool.NAME)} " +
                "toolsJson=${agentToolsCoordinator.composeToolSchemasJson(toolEnabled) != null} " +
                "chars=${prompt.length}"
        )
        return prompt
    }

    private fun isChatAtBottom(): Boolean = !recyclerChat.canScrollVertically(1)

    /**
     * Auto-scroll used by the streaming path: keeps the newest tokens visible
     * only while the user is following along at the bottom.
     */
    private fun followStreamingIfAtBottom() {
        scrollToBottom(onlyIfFollowing = true)
    }

    private fun measureLastItemSpan(layoutManager: LinearLayoutManager, view: View): Int {
        val lp = view.layoutParams as? ViewGroup.MarginLayoutParams
        val margins = if (lp != null) lp.topMargin + lp.bottomMargin else 0
        val decorated = layoutManager.getDecoratedBottom(view) - layoutManager.getDecoratedTop(view)
        val baseHeight = if (decorated > 0) decorated else view.height
        return baseHeight + margins
    }

    private fun pinChatToBottomNow(onlyIfFollowing: Boolean) {
        if (isDestroyed || isFinishing) return
        if (onlyIfFollowing && !autoFollowStreaming) return
        val adapterCount = chatAdapter.itemCount
        if (adapterCount == 0) return
        val layoutManager = recyclerChat.layoutManager as? LinearLayoutManager ?: return
        val lastPos = adapterCount - 1
        val lastView = layoutManager.findViewByPosition(lastPos)
        val offset = lastView?.let {
            StreamingBottomAnchor.computeBottomAnchorOffset(
                recyclerHeight = recyclerChat.height,
                paddingTop = recyclerChat.paddingTop,
                paddingBottom = recyclerChat.paddingBottom,
                lastItemHeight = measureLastItemSpan(layoutManager, it),
            )
        }
        if (offset != null) {
            layoutManager.scrollToPositionWithOffset(lastPos, offset)
        } else {
            recyclerChat.scrollToPosition(lastPos)
        }
    }

    private fun scrollToBottom(onlyIfFollowing: Boolean = false) {
        recyclerChat.post {
            pinChatToBottomNow(onlyIfFollowing)
        }
    }

    private fun attachBottomSettleObservers(token: Long) {
        if (!bottomSettleListenerAttached) {
            recyclerChat.addOnLayoutChangeListener(bottomSettleLayoutListener)
            bottomSettleListenerAttached = true
        }
        bottomSettleTimeoutRunnable?.let { recyclerChat.removeCallbacks(it) }
        val timeout = Runnable {
            if (bottomSettleAnchor.onTimeout(token)) {
                detachBottomSettleObservers()
            }
        }
        bottomSettleTimeoutRunnable = timeout
        recyclerChat.postDelayed(timeout, StreamingBottomAnchor.DEFAULT_SETTLE_WINDOW_MS)
    }

    private fun detachBottomSettleObservers() {
        if (bottomSettleListenerAttached) {
            recyclerChat.removeOnLayoutChangeListener(bottomSettleLayoutListener)
            bottomSettleListenerAttached = false
        }
        bottomSettleTimeoutRunnable?.let { recyclerChat.removeCallbacks(it) }
        bottomSettleTimeoutRunnable = null
        if (bottomSettlePinPosted) {
            recyclerChat.removeCallbacks(bottomSettlePinRunnable)
            bottomSettlePinPosted = false
        }
    }

    private fun cancelBottomSettleAnchor() {
        bottomSettleAnchor.cancel()
        if (::recyclerChat.isInitialized) {
            detachBottomSettleObservers()
        }
    }

    /**
     * Commits a stream-completion snapshot to [chatAdapter] and, when the user
     * was following along at the bottom, pins the viewport after `DiffUtil`
     * commits and keeps a bounded settle observer armed while Markwon's
     * `TableRowsScheduler` finishes measuring any final `TableRowSpan` rows.
     */
    private fun submitCompletedStreamList(shouldFollowBottom: Boolean) {
        val token = bottomSettleAnchor.beginPendingCommit(shouldFollowBottom)
        detachBottomSettleObservers()
        chatAdapter.submitList(messages.toList()) {
            if (isDestroyed || isFinishing) return@submitList
            if (bottomSettleAnchor.onCommit(token, SystemClock.uptimeMillis(), autoFollowStreaming)) {
                attachBottomSettleObservers(token)
                if (!bottomSettlePinPosted) {
                    bottomSettlePinPosted = true
                    recyclerChat.post(bottomSettlePinRunnable)
                }
            }
        }
    }

    private fun showClearChatDialog() {
        ChatDialogs.showClearChatDialog(this, onConfirmed = ::clearChat)
    }

    private fun clearChatUI() {
        detachInlineSend()
        cancelBottomSettleAnchor()
        messages.clear()
        val selectedModel = LlamaEngine.getSelectedModel(applicationContext)
        messages.add(
            ChatMessage.WelcomeCard(
                isTextOnly = !isSelectedModelVisionAvailable(selectedModel),
                isImageMode = selectedModel.isImage && isImageMode()
            )
        )
        messageIdCounter = 1L
        if (chatMediaCoordinatorDelegate.isInitialized()) {
            chatMediaCoordinator.clearPrefillState()
        }
        clearAttachedDocument()
        clearStagedImage()
        chatAdapter.submitList(messages.toList())
    }

    private fun clearChat() {
        val token = conversationLoadToken
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                engine.clearContext()
                withContext(Dispatchers.Main) {
                    if (token != conversationLoadToken) return@withContext
                    clearChatUI()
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
                observeDownloads()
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
        lastSystemPromptHadImageTool = null
        lastAgentToolsPromptFingerprint = null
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
                        lastSystemPromptHadImageTool = null
                        lastAgentToolsPromptFingerprint = null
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
                        if (!isInlineModelLoad && !isQuietReloadActive()) showLoading(true)
                    }
                    is LlamaState.ModelReady -> {
                        isModelReady = true
                        showLoading(false)
                        if (generationJob?.isActive != true &&
                            contextRefreshJob?.isActive != true &&
                            !isImagePrefillingActive() &&
                            !isInlineModelLoad &&
                            !isQuietReloadActive() &&
                            !isDefaultModelLoad
                        ) {
                            enableInput(true)
                        }
                        updateUIForModelType()
                        val selectedId = LlamaEngine.getSelectedModel(applicationContext).id
                        val canObserverSync = MainActivityLifecycleGuard.shouldRunObserverContextSync(
                            engineIsReady = engine.isReady,
                            engineLoadedModelId = loadedModelId,
                            selectedModelId = selectedId,
                            isInlineModelLoad = isInlineModelLoad,
                            isQuietReload = isQuietReloadActive(),
                            isDefaultModelLoad = isDefaultModelLoad,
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
                                    generationJob?.isActive != true &&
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
                        enableInput(false)
                    }
                    is LlamaState.Error -> {
                        isModelReady = false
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
            generationJob?.isActive == true ||
            isImagePrefillingActive() ||
            contextRefreshJob?.isActive == true ||
            isLoadingConversation ||
            isInlineModelLoad ||
            isQuietReloadActive() ||
            isDefaultModelLoad

    private fun triggerVisionPrewarmIfEligible(reason: String) {
        if (!isModelReady || !::engine.isInitialized || isBusy() || isVideoProcessingActive() || isImageMode()) {
            return
        }
        val selected = LlamaEngine.resolveLoadedOrSelectedModel(applicationContext)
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
            isInlineModelLoad -> getString(R.string.model_loading_in_progress)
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
        if (isModelReady && loadedModelId == model.id && ::engine.isInitialized) {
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
        val modelName = LlamaEngine.getSelectedModel(applicationContext).displayName
        val switchHint = getString(R.string.select_model_named, modelName)
        tvTitleModel.text = getString(R.string.model_label, modelName)
        tvTitleModel.contentDescription = switchHint
        btnModelSelect.contentDescription = switchHint
    }

    /** Toolbar dropdown that changes [selectedModelId] only (lazy loading). */
    private fun showModelSelector() {
        val models = ModelInfo.availableModelsFor(LlamaEngine.getActiveBackend())
        val selectedId = LlamaEngine.getSelectedModel(this).id
        val labels = models.map { it.displayName }
        val popup = ListPopupWindow(this)
        popup.anchorView = btnModelSelect
        val popupAdapter = object : ArrayAdapter<String>(
            this, R.layout.item_model_option, R.id.tv_option_text, labels
        ) {
            override fun getView(position: Int, convertView: View?, parent: ViewGroup): View {
                val view = super.getView(position, convertView, parent)
                view.findViewById<View>(R.id.iv_option_check).visibility =
                    if (models[position].id == selectedId) View.VISIBLE else View.INVISIBLE
                return view
            }
        }
        popup.setAdapter(popupAdapter)
        popup.isModal = true
        popup.width = (resources.displayMetrics.widthPixels * 0.8f).toInt()
        popup.setOnItemClickListener { _, _, position, _ ->
            popup.dismiss()
            val model = models[position]
            if (model.id == LlamaEngine.getSelectedModel(this).id) return@setOnItemClickListener
            lifecycleScope.launch { engine.stopLocalApi() }
            LlamaEngine.setSelectedModel(this, model.id)
            syncSelectedModelUi()
            updateUIForModelType()
            if (!LlamaEngine.modelsExist(this, model)) {
                Toast.makeText(this, R.string.model_not_downloaded_hint, Toast.LENGTH_SHORT).show()
            } else if (isModelReady && loadedModelId != model.id) {
                Toast.makeText(
                    this,
                    getString(R.string.model_switched_lazy, model.displayName),
                    Toast.LENGTH_SHORT
                ).show()
            }
        }
        popup.show()
    }

    // ------------------------------------------------------------------
    // Text-to-image (an image checkpoint is the selected model)
    // ------------------------------------------------------------------

    /** True when the selected model draws pictures instead of chatting. */
    private fun isImageMode(): Boolean =
        LlamaEngine.getSelectedModel(applicationContext).isImage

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
            etInput.setHint(R.string.image_prompt_hint)
            etInput.contentDescription = getString(R.string.image_prompt_hint)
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

    private fun submitMessages(scrollToEnd: Boolean) {
        chatAdapter.submitList(messages.toList()) {
            if (scrollToEnd) followStreamingIfAtBottom()
        }
    }

    /** Replaces the AI message's text (used by status and continuation paths). */
    private fun setAiText(id: Long, text: String, isGenerating: Boolean) {
        val index = messages.indexOfFirst { it.id == id }
        if (index < 0) return
        val current = messages[index] as? ChatMessage.AiMessage ?: return
        messages[index] = current.copy(text = text, isGenerating = isGenerating)
        if (isGenerating) {
            chatAdapter.updateStreamingText(id, text)
        } else {
            submitCompletedStreamList(autoFollowStreaming)
        }
    }

    /** Appends to the assistant text and pushes it to the bound holder. */
    private fun appendAiText(id: Long, extra: String, isGenerating: Boolean = false) {
        val index = messages.indexOfFirst { it.id == id }
        if (index < 0) return
        val current = messages[index] as? ChatMessage.AiMessage ?: return
        val text = if (current.text.isBlank()) extra else current.text.trimEnd() + "\n\n" + extra
        messages[index] = current.copy(text = text, isGenerating = isGenerating)
        chatAdapter.updateStreamingText(id, text)
        if (!isGenerating) submitCompletedStreamList(autoFollowStreaming)
    }

    /** Shows (or clears, with null) the display-only status line of a bubble. */
    private fun updateAiStatus(id: Long, status: String?) {
        val index = messages.indexOfFirst { it.id == id }
        if (index < 0) return
        val current = messages[index] as? ChatMessage.AiMessage ?: return
        if (current.status == status) return
        messages[index] = current.copy(status = status)
        chatAdapter.submitList(messages.toList()) {
            if (status != null) followStreamingIfAtBottom()
        }
    }

    /** Updates the collapsible tool-activity chip on an assistant bubble. */
    private fun updateAiToolActivity(id: Long, summary: String?, details: String?) {
        val index = messages.indexOfFirst { it.id == id }
        if (index < 0) return
        val current = messages[index] as? ChatMessage.AiMessage ?: return
        if (current.toolSummary == summary && current.toolDetails == details) return
        messages[index] = current.copy(toolSummary = summary, toolDetails = details)
        chatAdapter.submitList(messages.toList()) {
            if (summary != null) followStreamingIfAtBottom()
        }
    }

    private fun refreshThinkButton() {
        val on = LlamaEngine.getEnableThinking(this)
        btnThink.isChecked = on
        btnThink.alpha = 1f
    }

    private fun refreshWelcomeCard(isTextOnly: Boolean) {
        val welcomeIndex = messages.indexOfFirst { it is ChatMessage.WelcomeCard }
        if (welcomeIndex >= 0) {
            messages[welcomeIndex] = ChatMessage.WelcomeCard(
                isTextOnly = isTextOnly,
                isImageMode = isImageMode()
            )
            chatAdapter.submitList(messages.toList())
        }
    }

    private fun showChatModelLoadError(error: Exception) {
        if (error is DualStackBusyException) {
            val msg = if (ImageLocalApiController.isBusy) {
                getString(R.string.image_api_busy_interactive_conflict)
            } else {
                getString(R.string.chat_image_busy_conflict)
            }
            Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
            return
        }
        val reason = AppErrorFormatter.formatThrowable(
            context = this,
            throwable = error,
            fallbackRes = R.string.error_model_load_generic,
            includeDetail = false,
        )
        val detail = getString(R.string.toast_model_load_failed, reason)
        if (error is LlamaEngine.HtpLoadException) {
            AlertDialog.Builder(this)
                .setTitle(R.string.htp_load_rejected_title)
                .setMessage(getString(R.string.htp_load_rejected_message, detail))
                .setPositiveButton(android.R.string.ok, null)
                .show()
        } else {
            Toast.makeText(this, detail, Toast.LENGTH_LONG).show()
        }
    }

    private fun loadDefaultModel() {
        val ctx = applicationContext
        val model = LlamaEngine.getSelectedModel(ctx)
        val ggufFile = File(LlamaEngine.modelPath(ctx, model))
        val mmprojPathStr = ModelStorage.mmprojPath(ctx, model)
        val mmprojFile = mmprojPathStr?.let { File(it) }

        val ggufMissing = !ggufFile.exists()
        val mmprojMissing = !model.isTextOnly && !model.mmprojOptionalForInference &&
            (mmprojFile == null || !mmprojFile.exists())

        // modelsExist() also validates bundle payloads (expert layers + draft),
        // so a partially-downloaded flow-through model is treated as "not
        // downloaded" and routed to the download prompt instead of a load
        // that would fail.
        if (!LlamaEngine.modelsExist(ctx)) {
            promptDownloadModels(
                ggufMissing = ggufMissing,
                mmprojMissing = mmprojMissing
            )
            return
        }

        if (isDefaultModelLoad) return
        val shouldRestore = pendingRestore
        pendingRestore = false
        isDefaultModelLoad = true
        showLoading(true)
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                contextRefreshJob?.join()
                val mmprojArg = LlamaEngine.resolveEffectiveMmprojPath(ctx, model)
                engine.loadModel(ggufFile.absolutePath, mmprojArg)
                applyChatSystemPrompt()
                if (shouldRestore) {
                    restoreHistoryForCurrentConversation()
                }
                withContext(Dispatchers.Main) {
                    isDefaultModelLoad = false
                    if (pendingRestore && engine.isReady) {
                        restoreCurrentConversationHistory()
                    } else if (!isBusy() && engine.isReady) {
                        enableInput(true)
                    }
                }
            } catch (e: CancellationException) {
                isDefaultModelLoad = false
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Error loading model", e)
                runCatchingNonCancellation { engine.unloadModel() }
                engine.resetToInitialized()
                hasAutoLoaded = false
                withContext(NonCancellable + Dispatchers.Main) {
                    isDefaultModelLoad = false
                    if (shouldRestore) pendingRestore = true
                    showChatModelLoadError(e)
                }
            } finally {
                isDefaultModelLoad = false
            }
        }
    }

    private fun promptDownloadModels(ggufMissing: Boolean, mmprojMissing: Boolean) {
        val message = when {
            ggufMissing && mmprojMissing ->
                getString(R.string.download_prompt_all_missing)
            mmprojMissing ->
                getString(R.string.download_prompt_mmproj_missing)
            else ->
                getString(R.string.download_prompt_incomplete)
        }
        AlertDialog.Builder(this)
            .setTitle(R.string.download_prompt_title)
            .setMessage(message)
            .setCancelable(false)
            .setPositiveButton(R.string.go_download) { _, _ ->
                startActivity(Intent(this, ModelManagerActivity::class.java))
            }
            .setNegativeButton(R.string.later) { _, _ ->
                Toast.makeText(
                    this,
                    R.string.download_prompt_hint,
                    Toast.LENGTH_LONG
                ).show()
            }
            .show()
    }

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
    ): Boolean {
        val reacquired = ensureLiveEngineInstance()
        val budgetReload = LlamaEngine.consumeRuntimeReloadPending(applicationContext)
        val configStale = ServerFirstChatBridge.needsRuntimeConfigReload(
            isModelReady = isModelReady,
            loadedContextSize = engine.getLoadedContextSize(),
            desiredContextSize = LlamaEngine.getContextSize(applicationContext),
            loadedElasticResize = engine.getLoadedElasticResize(),
            desiredElasticResize = LlamaEngine.isElasticResizeEnabled(applicationContext),
            loadedMemoryBudgetMb = engine.getLoadedMemoryBudgetMb(),
            desiredMemoryBudgetMb = LlamaEngine.getEffectiveMemoryBudgetMb(applicationContext),
            loadedRequestedContextSize = engine.getLoadedRequestedContextSize(),
        )
        val liveEngineReady = MainActivityLifecycleGuard.isLiveEngineReadyForSend(
            activityModelReady = isModelReady,
            engineInitialized = ::engine.isInitialized,
            engineIsReady = ::engine.isInitialized && engine.isReady,
            engineState = if (::engine.isInitialized) engine.state.value else null,
        )
        val appliedTool = lastSystemPromptHadImageTool
        val appliedAgentFingerprint = lastAgentToolsPromptFingerprint
        val agentPromptStale = appliedAgentFingerprint != null &&
            appliedAgentFingerprint != agentToolsCoordinator.promptFingerprint()
        val promptStaleForTool = includeToolPromptCheck && (
            (appliedTool != null && appliedTool != LlamaEngine.isImageToolEnabled(applicationContext)) ||
                agentPromptStale
            )
        CriticalLog.log(
            "chat",
            "canReuseLoadedChatModel: isModelReady=$isModelReady liveReady=$liveEngineReady reacquired=$reacquired " +
                "loaded=$loadedModelId selected=${selected.id} budgetReload=$budgetReload " +
                "configStale=$configStale expectedTool=$appliedTool"
        )
        if (promptStaleForTool) {
            CriticalLog.log(
                "chat",
                "system prompt out of date (applied=$lastSystemPromptHadImageTool): reloading"
            )
        }
        return MainActivityLifecycleGuard.shouldReuseLoadedModel(
            activityModelReady = isModelReady,
            engineInitialized = ::engine.isInitialized,
            engineIsReady = ::engine.isInitialized && engine.isReady,
            engineState = if (::engine.isInitialized) engine.state.value else null,
            reacquired = reacquired,
            engineLoadedModelId = loadedModelId,
            selectedModelId = selected.id,
            budgetReloadPending = budgetReload,
            configStale = configStale,
            promptStaleForTool = promptStaleForTool,
        )
    }

    private fun handleUserInput() {
        if (isVideoProcessingActive()) {
            Toast.makeText(this, R.string.toast_wait_video, Toast.LENGTH_SHORT).show()
            return
        }
        val selected = LlamaEngine.getSelectedModel(applicationContext)
        val rawInput = etInput.text?.toString().orEmpty()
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
                clearStagedImage()
                imageToolCoordinator.beginImageGeneration(action.prompt)
                return
            }
            is ComposerSendAction.SendStagedImage -> {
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

    /**
     * First request before any model is loaded: make sure the files are present
     * (download inline in the chat stream if not) and then load the model, all
     * without leaving the home screen and without any dialog.
     */
    private fun beginModelFlow(
        userMsg: String,
        imageRequest: ImageRequest? = null,
        attachedDoc: DocumentTextExtractor.ExtractedDocument? = null
    ) {
        if (isInlineDownloading || isInlineModelLoad) {
            Toast.makeText(this, R.string.toast_please_wait_model, Toast.LENGTH_SHORT).show()
            return
        }
        // A stream is already answering (or the model is being prepared for
        // one): a second send would start a parallel load and fight for the
        // same context.
        if (generationJob?.isActive == true) {
            CriticalLog.log("chat", "beginModelFlow ignored: a stream is already active")
            return
        }
        clearAttachedDocument()
        pendingPrompt = userMsg
        pendingDocument = attachedDoc
        pendingImageRequest = imageRequest
        if (chatMediaCoordinatorDelegate.isInitialized()) {
            chatMediaCoordinator.clearPendingMedia()
        }
        etInput.text = null
        etInput.clearFocus()
        (getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager)
            .hideSoftInputFromWindow(etInput.windowToken, 0)
        collapseAppBar()

        val model = imageRequest?.model ?: LlamaEngine.getSelectedModel(applicationContext)
        if (!LlamaEngine.modelsExist(applicationContext, model)) {
            showDownloadPrompt(model)
        } else {
            loadModelThenSend()
        }
    }

    private fun showDownloadPrompt(model: ModelInfo = LlamaEngine.getSelectedModel(applicationContext)) {
        removeDownloadPrompt()
        val id = messageIdCounter++
        val card = InlineDownload(id, model.id)
        inlineDownload = card
        messages.add(ChatMessage.ModelDownloadPrompt(id = id, modelName = model.displayName))
        chatAdapter.submitList(messages.toList()) { scrollToBottom() }
        lifecycleScope.launch {
            val snapshot = withContext(Dispatchers.IO) {
                LlamaEngine.partialDownloadProgress(applicationContext, model)
            }
            if (inlineDownload !== card || isInlineDownloading) return@launch
            val paused = (ModelDownloadController.status.value as? ModelDownloadController.Status.Paused)
                ?.takeIf { it.modelId == model.id }?.progress
            (snapshot ?: paused)?.let(::showPausedDownload)
        }
    }

    private fun showPausedDownload(progress: LlamaEngine.Companion.DownloadProgress) {
        isInlineDownloading = false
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

    private fun removeDownloadPrompt() {
        val card = inlineDownload ?: return
        inlineDownload = null
        chatAdapter.clearActiveDownload()
        removeMessage(card.id)
    }

    private fun cancelDownloadPrompt() {
        if (inlineDownload == null || isInlineDownloading) return
        removeDownloadPrompt()
        pendingPrompt?.let { etInput.setText(it) }
        pendingPrompt = null
        pendingDocument?.let { doc ->
            documentAttachmentCoordinator.restoreAttachedDocument(doc)
        }
        pendingDocument = null
        pendingImageRequest = null
        if (chatMediaCoordinatorDelegate.isInitialized()) {
            chatMediaCoordinator.restoreAndClearPendingMedia()
        }
        enableInput(true)
        etInput.requestFocus()
    }

    private fun startInlineDownload() {
        val card = inlineDownload ?: return
        val modelId = card.modelId
        if (ModelDownloadController.isRunning && ModelDownloadController.runningModelId() != modelId) {
            Toast.makeText(this, R.string.toast_downloading, Toast.LENGTH_SHORT).show()
            return
        }
        if (card.preflightInProgress) return
        card.preflightInProgress = true
        fun ownsCard() = !isDestroyed && !isFinishing && inlineDownload === card
        lifecycleScope.launch {
            try {
                LlamaEngine.awaitBackendProbed()
                if (!ownsCard()) return@launch
                val resolved = ModelInfo.findModelFor(modelId, LlamaEngine.getActiveBackend())
                if (resolved == null) {
                    if (!isDestroyed && !isFinishing) {
                        Toast.makeText(
                            this@MainActivity,
                            R.string.model_retired_download_disabled,
                            Toast.LENGTH_SHORT
                        ).show()
                    }
                    return@launch
                }
                val spaceDecision = withContext(Dispatchers.IO) {
                    StoragePreflight.checkModelDownloadSpace(applicationContext, resolved)
                }
                if (!ownsCard()) return@launch
                if (!spaceDecision.hasEnoughSpace) {
                    ChatDialogs.showInsufficientStorageDialog(this@MainActivity, resolved.displayName, spaceDecision)
                    return@launch
                }
                withDownloadNotification { proceed ->
                    if (!proceed || !ownsCard()) return@withDownloadNotification
                    isInlineDownloading = true
                    updateDownloadPrompt(
                        downloading = true,
                        fraction = 0f,
                        status = getString(R.string.download_preparing),
                        paused = false
                    )
                    chatAdapter.setActiveDownload(card.id)
                    enableInput(false)
                    ModelDownloadService.start(this@MainActivity, modelId)
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Download preflight failed for $modelId", e)
                if (ownsCard()) {
                    val msg = AppErrorFormatter.formatThrowable(
                        context = this@MainActivity,
                        throwable = e,
                        fallbackRes = R.string.error_backend_preflight_failed,
                        includeDetail = false,
                    )
                    Toast.makeText(this@MainActivity, msg, Toast.LENGTH_LONG).show()
                }
            } finally {
                card.preflightInProgress = false
            }
        }
    }

    private fun withDownloadNotification(onReady: (Boolean) -> Unit) {
        if (onDownloadNotificationReady != null) return
        onDownloadNotificationReady = onReady
        downloadNotificationPrompt.request()
    }

    /**
     * Mirrors the shared [ModelDownloadController] into the inline chat card.
     * Downloads started elsewhere (model manager) are ignored here because
     * [inlineDownload] is only set while a card exists.
     */
    private fun observeDownloads() {
        lifecycleScope.launch {
            ModelDownloadController.status.collect { status ->
                val card = inlineDownload ?: return@collect
                val modelId = card.modelId
                when (status) {
                    is ModelDownloadController.Status.Idle -> Unit
                    is ModelDownloadController.Status.Running -> {
                        if (status.modelId == modelId) {
                            if (!isInlineDownloading) {
                                isInlineDownloading = true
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
                            Toast.makeText(this@MainActivity, R.string.download_paused, Toast.LENGTH_SHORT).show()
                        }
                    }
                    is ModelDownloadController.Status.Completed -> {
                        if (status.modelId == modelId) {
                            isInlineDownloading = false
                            removeDownloadPrompt()
                            ModelDownloadController.acknowledge()
                            loadModelThenSend(modelId)
                        }
                    }
                    is ModelDownloadController.Status.Failed -> {
                        if (status.modelId == modelId) {
                            isInlineDownloading = false
                            updateDownloadPrompt(downloading = false)
                            Toast.makeText(
                                this@MainActivity,
                                AppErrorFormatter.formatDownloadFailure(
                                    context = this@MainActivity,
                                    error = status.error,
                                    fallbackMessage = status.message,
                                ),
                                Toast.LENGTH_LONG
                            ).show()
                            pendingPrompt?.let { etInput.setText(it) }
                            pendingPrompt = null
                            pendingDocument?.let { doc ->
                                documentAttachmentCoordinator.restoreAttachedDocument(doc)
                            }
                            pendingDocument = null
                            if (chatMediaCoordinatorDelegate.isInitialized()) {
                                chatMediaCoordinator.restoreAndClearPendingMedia()
                            }
                            enableInput(true)
                            ModelDownloadController.acknowledge()
                        }
                    }
                    is ModelDownloadController.Status.Cancelled -> {
                        if (status.modelId == modelId) {
                            isInlineDownloading = false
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

    private fun loadModelThenSend(modelId: String? = null) {
        val pendingText = pendingPrompt
        val pendingDoc = pendingDocument
        val imageModel = modelId?.let { ModelInfo.findModelFor(it, LlamaEngine.getActiveBackend()) }
            ?: LlamaEngine.getSelectedModel(applicationContext)
        if (imageModel.isImage && pendingText != null) {
            val request = pendingImageRequest
            pendingImageRequest = null
            pendingPrompt = null
            pendingDocument = null
            imageToolCoordinator.beginImageGeneration(pendingText, request, imageModel)
            return
        }
        val pendingImage = if (chatMediaCoordinatorDelegate.isInitialized()) {
            chatMediaCoordinator.pendingImageSubmission
        } else {
            null
        }
        val pendingVideo = if (chatMediaCoordinatorDelegate.isInitialized()) {
            chatMediaCoordinator.pendingVideoUri
        } else {
            null
        }
        if (pendingText == null && pendingImage == null && pendingVideo == null) return
        if (isInlineModelLoad) return
        val hadPendingRestore = pendingRestore
        pendingRestore = false
        cancelBottomSettleAnchor()
        autoFollowStreaming = true
        isInlineModelLoad = true
        enableInput(false)
        (getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager)
            .hideSoftInputFromWindow(etInput.windowToken, 0)

        val selectedForLoad = LlamaEngine.getSelectedModel(applicationContext)
        val ggufFile = File(LlamaEngine.modelPath(applicationContext, selectedForLoad))
        val mmprojFile = LlamaEngine.resolveEffectiveMmprojPath(applicationContext, selectedForLoad)?.let { File(it) }
        val effectivePendingDoc = pendingDoc?.refitToContext(
            LlamaEngine.getContextSize(applicationContext),
            LlamaEngine.getMaxContextSize(applicationContext)
        )
        val pendingPromptOverride = if (pendingText != null && effectivePendingDoc != null) {
            DocumentTextExtractor.buildPrompt(
                effectivePendingDoc,
                pendingText,
                getString(R.string.doc_default_question)
            )
        } else {
            null
        }
        val effectiveImageDoc = pendingImage?.attachedDoc?.refitToContext(
            LlamaEngine.getContextSize(applicationContext),
            LlamaEngine.getMaxContextSize(applicationContext)
        )
        val pendingImagePromptOverride = if (pendingImage != null && effectiveImageDoc != null) {
            DocumentTextExtractor.buildPrompt(
                effectiveImageDoc,
                pendingImage.prompt,
                getString(R.string.doc_default_question)
            )
        } else {
            null
        }

        val token = conversationLoadToken
        val sourceId = currentConversationId
        val refresh = contextRefreshJob
        val job = lifecycleScope.launch(Dispatchers.IO, start = CoroutineStart.LAZY) {
            val self = coroutineContext[Job]
            // Only check UI ownership on Main, including in non-cancellable cleanup.
            fun ownsSend() = inlineSendJob === self && token == conversationLoadToken &&
                sourceId == currentConversationId && !isDestroyed && !isFinishing
            var placeholderId = -1L
            var imageMessageId: Long? = null
            try {
                val preparedImage = pendingImage?.let {
                    MediaAttachmentHelper.prepareImage(this@MainActivity, it.uri, it.prompt)
                }

                // Show the selected image/question before model loading starts.
                // The loading placeholder follows the user's turn so the chat
                // order matches the already-loaded path.
                withContext(Dispatchers.Main) {
                    if (!ownsSend()) throw CancellationException("Conversation changed")
                    when {
                        pendingImage != null && preparedImage != null -> {
                            imageMessageId = chatMediaCoordinator.addImageUserMessage(
                                uri = pendingImage.uri,
                                image = preparedImage,
                                persistUri = !pendingImage.fromShare,
                                attachedDoc = effectiveImageDoc,
                                promptOverride = pendingImagePromptOverride,
                            )
                        }
                        pendingText != null -> {
                            messages.add(
                                ChatMessage.UserMessage(
                                    id = messageIdCounter++,
                                    text = pendingText,
                                    documentName = effectivePendingDoc?.fileName,
                                    documentMeta = effectivePendingDoc?.let { documentAttachmentCoordinator.formatDocumentMeta(it) },
                                    promptText = pendingPromptOverride
                                )
                            )
                        }
                    }
                    placeholderId = messageIdCounter++
                    messages.add(
                        ChatMessage.AiMessage(
                            id = placeholderId,
                            text = "",
                            isGenerating = true,
                            isLoadingPlaceholder = true
                        )
                    )
                    chatAdapter.setActiveAiMessage(placeholderId)
                    chatAdapter.submitList(messages.toList()) {
                        scrollToBottom()
                    }
                }

                // Wait for any in-flight conversation context refresh before
                // unloading/reloading so it cannot race with applyChatSystemPrompt().
                refresh?.join()
                coroutineContext.ensureActive()

                // A different model may still be loaded (selection is lazy), or a
                // previous generation/load may have left the engine in Error with
                // native resources still held. Drop them before loading fresh.
                if (isModelReady ||
                    engine.state.value is LlamaState.ModelReady ||
                    engine.state.value is LlamaState.Error
                ) {
                    runCatchingNonCancellation { engine.unloadModel() }
                    isModelReady = false
                }
                val mmprojArg = mmprojFile?.takeIf { it.exists() }?.absolutePath
                engine.loadModel(ggufFile.absolutePath, mmprojArg)
                coroutineContext.ensureActive()
                applyChatSystemPrompt()

                // The lazy (re)load starts from an empty context. Replay the
                // saved turns so follow-up messages keep the conversation
                // context instead of silently forgetting it. Media also needs
                // the history replayed before its image/audio prefill.
                coroutineContext.ensureActive()
                sourceId?.let { restoreConversationHistory(it) }

                withContext(Dispatchers.Main) {
                    if (!ownsSend()) return@withContext
                    isInlineModelLoad = false
                    chatAdapter.clearActiveAiMessage()
                    if (placeholderId >= 0) removeMessage(placeholderId)
                    isModelReady = true
                    updateUIForModelType()
                    pendingPrompt = null
                    pendingDocument = null
                    if (chatMediaCoordinatorDelegate.isInitialized()) {
                        chatMediaCoordinator.clearPendingMedia()
                    }
                    if (pendingImage != null && preparedImage != null) {
                        if (!engine.isVisionSupported) {
                            imageMessageId?.let { chatMediaCoordinator.setImagePrefilling(it, false) }
                            enableInput(true)
                            Toast.makeText(
                                this@MainActivity,
                                R.string.share_image_vision_unsupported_toast,
                                Toast.LENGTH_LONG
                            ).show()
                        } else {
                            chatMediaCoordinator.handleSelectedImage(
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
                        enableInput(true)
                        if (!engine.isVideoUnderstandingSupported) {
                            Toast.makeText(this@MainActivity, R.string.video_only_v46, Toast.LENGTH_LONG).show()
                        } else {
                            chatMediaCoordinator.handleSelectedVideo(pendingVideo)
                        }
                    } else if (pendingText != null) {
                        enableInput(true)
                        sendPrompt(
                            pendingText,
                            userMessageAlreadyAdded = true,
                            attachedDoc = effectivePendingDoc,
                            promptOverride = pendingPromptOverride
                        )
                    } else {
                        enableInput(true)
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                coroutineContext.ensureActive()
                Log.e(TAG, "Inline model load failed", e)
                runCatchingNonCancellation { engine.unloadModel() }
                withContext(NonCancellable + Dispatchers.Main) {
                    if (!ownsSend()) return@withContext
                    isInlineModelLoad = false
                    if (hadPendingRestore) pendingRestore = true
                    chatAdapter.clearActiveAiMessage()
                    if (placeholderId >= 0) removeMessage(placeholderId)
                    imageMessageId?.let { removeMessage(it) }
                    runCatchingNonCancellation { engine.resetToInitialized() }
                    isModelReady = false
                    pendingPrompt?.let { etInput.setText(it) }
                    pendingPrompt = null
                    pendingDocument?.let { doc ->
                        documentAttachmentCoordinator.restoreAttachedDocument(doc)
                    }
                    pendingDocument = null
                    if (chatMediaCoordinatorDelegate.isInitialized()) {
                        chatMediaCoordinator.restoreAndClearPendingMedia()
                    }
                    enableInput(true)
                    showChatModelLoadError(e)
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
        job.start()
    }

    private suspend fun restoreHistoryForCurrentConversation() {
        currentConversationId?.let { restoreConversationHistory(it) }
    }

    private suspend fun restoreConversationHistory(id: String) {
        // clearContext/restoreConversation require a ready engine. They are
        // called right after loadModel(), which sets that state on the llama
        // dispatcher - the StateFlow the UI collects has not caught up yet, so
        // asking engine.state here used to throw on every replay and leave the
        // model with an empty context (no history, no tool turn).
        if (!engine.isReady) {
            CriticalLog.log("chat", "history replay skipped: engine not ready")
            return
        }
        try {
            val turns = ConversationStore.toHistoryTurns(
                withContext(ConversationStore.ioDispatcher) {
                    ConversationStore.load(applicationContext, id)
                }
            )
            if (turns.isEmpty()) return
            // No clearContext() here: on a fresh load the context is already
            // empty, and fullReset() also drops the tool schema, the replayed
            // tool history and the chat templates - wiping exactly what
            // applyChatSystemPrompt() had just installed a moment earlier.
            engine.restoreConversation(turns)
            CriticalLog.log("chat", "history replayed: ${turns.size} turns")
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            // Silence here used to hide a permanently empty context.
            Log.e(TAG, "Failed to replay conversation history", e)
            CriticalLog.log("chat", "history replay failed: ${e.javaClass.simpleName}: ${e.message}")
        }
    }

    private fun removeMessage(id: Long) {
        val index = messages.indexOfFirst { it.id == id }
        if (index >= 0) {
            messages.removeAt(index)
            chatAdapter.submitList(messages.toList())
        }
    }

    private fun formatStreamErrorMessage(error: Throwable): String {
        if (error is DualStackBusyException) {
            return if (ImageLocalApiController.isBusy) {
                getString(R.string.image_api_busy_interactive_conflict)
            } else {
                getString(R.string.chat_image_busy_conflict)
            }
        }
        ServerFirstChatBridge.parsePrefillAllocationError(error)?.let {
            if (it.availableMiB != null && it.reserveMiB != null && it.chunkMiB != null) {
                return getString(
                    R.string.moe_prefill_memory_limit, it.availableMiB, it.reserveMiB, it.chunkMiB,
                    it.layer, it.group, it.requiredSlots,
                )
            }
            return getString(R.string.moe_prefill_allocation_error, it.layer, it.group, it.requiredSlots)
        }
        if (ServerFirstChatBridge.isContextOverflowError(error)) {
            val details = ServerFirstChatBridge.parseContextOverflowDetails(error)
            val promptTokens = details?.promptTokens ?: 0
            val effectiveLimit = details?.contextLimit?.takeIf { it > 0 }
                ?: engine.getLoadedContextSize()?.takeIf { it > 0 }
                ?: 0
            return when {
                promptTokens > 0 && effectiveLimit > 0 ->
                    getString(R.string.context_overflow_prompt_with_usage, promptTokens, effectiveLimit)
                effectiveLimit > 0 ->
                    getString(R.string.context_overflow_prompt_with_limit, effectiveLimit)
                else -> getString(R.string.context_overflow_prompt)
            }
        }
        return error.message.orEmpty().ifBlank { getString(android.R.string.dialog_alert_title) }
    }

    private fun sendPrompt(
        userMsg: String,
        userMessageAlreadyAdded: Boolean = false,
        attachedDoc: DocumentTextExtractor.ExtractedDocument? = null,
        promptOverride: String? = null
    ) {
        cancelBottomSettleAnchor()
        autoFollowStreaming = true
        etInput.clearFocus()
        (getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager)
            .hideSoftInputFromWindow(etInput.windowToken, 0)

        etInput.text = null
        enableInput(false)

        collapseAppBar()

        val userMsgId: Long? = if (!userMessageAlreadyAdded) {
            val msgId = messageIdCounter++
            val userMessage = ChatMessage.UserMessage(
                id = msgId,
                text = userMsg,
                imageBitmap = null,
                imageInfo = null,
                documentName = attachedDoc?.fileName,
                documentMeta = attachedDoc?.let { documentAttachmentCoordinator.formatDocumentMeta(it) },
                promptText = promptOverride
            )
            messages.add(userMessage)
            chatAdapter.submitList(messages.toList()) {
                scrollToBottom()
            }
            msgId
        } else {
            (messages.lastOrNull { it is ChatMessage.UserMessage } as? ChatMessage.UserMessage)?.id
        }
        // Persist immediately so the new conversation enters the history list
        // (and the user's turn survives an interruption).
        persistCurrentConversation()

        val mediaReady = chatMediaCoordinatorDelegate.isInitialized()
        val wasImagePrefilled = mediaReady && chatMediaCoordinator.isImagePrefilled
        val imageProcessingMs = if (wasImagePrefilled) chatMediaCoordinator.pendingImageProcessingMs else null
        val resetStatsForTextOnlyTurn = !wasImagePrefilled
        if (mediaReady) {
            chatMediaCoordinator.clearPrefillState()
        }

        val aiMsgId = messageIdCounter++
        val aiMessage = ChatMessage.AiMessage(id = aiMsgId, text = "", isGenerating = true)
        messages.add(aiMessage)
        chatAdapter.setActiveAiMessage(aiMsgId)
        chatAdapter.submitList(messages.toList()) {
            scrollToBottom()
        }
        persistCurrentConversation()

        val isFirstUserTurn = messages.count { it is ChatMessage.UserMessage } <= 1
        val pendingRefresh = contextRefreshJob
        generationJob = lifecycleScope.launch(Dispatchers.Default) {
            val selfJob = coroutineContext[Job]
            try {
            pendingRefresh?.join()
            if (resetStatsForTextOnlyTurn && isFirstUserTurn && engine.isReady) {
                val expected = expectedChatSystemPrompt()
                if (engine.appliedSystemPrompt != expected) {
                    try {
                        val toolEnabled = LlamaEngine.isImageToolEnabled(applicationContext)
                        if (agentToolsCoordinator.isAnyToolEnabled()) {
                            agentToolsCoordinator.syncAndDiscoverEnabledMcpServers()
                        }
                        val toolSchemas = agentToolsCoordinator.composeToolSchemasJson(toolEnabled)
                        engine.resetContextWithSystemPrompt(chatSystemPrompt(), toolEnabled, toolSchemas)
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Exception) {
                        Log.w(TAG, "Failed to refresh stale system prompt before send", e)
                    }
                }
            }
            if (!engine.isReady || engine.state.value is LlamaState.Uninitialized) {
                Log.w(TAG, "Aborting sendPrompt: engine is no longer ready (${engine.state.value.javaClass.simpleName})")
                withContext(Dispatchers.Main) {
                    chatAdapter.clearActiveAiMessage()
                    removeMessage(aiMsgId)
                    ensureLiveEngineInstance()
                    isModelReady = false
                    lastSystemPromptHadImageTool = null
                    if (generationJob === selfJob) generationJob = null
                    enableInput(true)
                }
                return@launch
            }
            val inferenceStartNs = System.nanoTime()
            if (resetStatsForTextOnlyTurn) engine.resetPerformanceStats()
            var fullResponse = StringBuilder()
            val firstTokenSeen = AtomicBoolean(false)
            var toolInvoked = false
            var streamError: Throwable? = null
            // Stream live prefill progress into the active bubble while the prompt
            // is being evaluated, without triggering full RecyclerView rebinds.
            val prefillStatusJob = launch(Dispatchers.Main) {
                engine.prefillProgress.collect { progress ->
                    if (firstTokenSeen.get()) return@collect
                    val label = progress?.formatLabel(
                        formatWithRate = { evaluated, total, rate ->
                            getString(R.string.prefill_progress_with_rate, evaluated, total, rate)
                        },
                        formatWithoutRate = { evaluated, total ->
                            getString(R.string.prefill_progress_no_rate, evaluated, total)
                        }
                    )
                    val index = messages.indexOfFirst { it.id == aiMsgId }
                    if (index >= 0) {
                        val current = messages[index] as? ChatMessage.AiMessage
                        if (current != null && current.isGenerating && current.text.isEmpty()) {
                            messages[index] = current.copy(status = label)
                        }
                    }
                    chatAdapter.updatePrefillStatus(aiMsgId, label)
                }
            }
            engine.sendUserPrompt(promptOverride ?: userMsg)
                .onCompletion { cause ->
                    prefillStatusJob.cancel()
                    if (cause != null && cause !is CancellationException) {
                        streamError = cause
                    }
                    withContext(NonCancellable) {
                        val (prefillRate, decodeRate) = runCatchingNonCancellation {
                            engine.readPerformanceRates()
                        }.getOrDefault(null to null)
                        val visionEncodingMs = if (imageProcessingMs != null) {
                            runCatchingNonCancellation { engine.readVisionEncodingMs() }.getOrNull()
                        } else null
                        val totalMs = imageProcessingMs?.plus((System.nanoTime() - inferenceStartNs) / 1_000_000)
                            ?: ((System.nanoTime() - inferenceStartNs) / 1_000_000)
                        val metrics = if (cause == null) InferenceMetrics(
                            imageProcessingMs = visionEncodingMs ?: imageProcessingMs,
                            prefillTokensPerSecond = prefillRate,
                            decodeTokensPerSecond = decodeRate,
                            totalMs = totalMs
                        ) else null
                        val truncationInfo = if (cause == null) {
                            try {
                                engine.lastGenerationTruncationInfo()
                            } catch (e: CancellationException) {
                                throw e
                            } catch (_: Throwable) {
                                ContextTruncationInfo(TruncationReason.NONE)
                            }
                        } else {
                            ContextTruncationInfo(TruncationReason.NONE)
                        }
                        val contextLimitToastMsg = if (truncationInfo.reason == TruncationReason.CONTEXT_LIMIT) {
                            when {
                                truncationInfo.contextLimit > 0 && truncationInfo.usedTokens > 0 ->
                                    getString(
                                        R.string.context_limit_reached_with_usage,
                                        truncationInfo.usedTokens,
                                        truncationInfo.contextLimit
                                    )
                                truncationInfo.contextLimit > 0 ->
                                    getString(
                                        R.string.context_limit_reached_with_limit,
                                        truncationInfo.contextLimit
                                    )
                                else -> getString(R.string.context_limit_reached)
                            }
                        } else null
                        val errorNotice = if (cause != null && cause !is CancellationException) {
                            formatStreamErrorMessage(cause)
                        } else null
                        val finalStatus = errorNotice ?: contextLimitToastMsg
                        val excludeUserFromHistory = cause != null &&
                            cause !is CancellationException &&
                            (fullResponse.isEmpty() || ServerFirstChatBridge.isContextOverflowError(cause))
                        withContext(Dispatchers.Main) {
                            if (excludeUserFromHistory && userMsgId != null) {
                                val uIdx = messages.indexOfFirst { it.id == userMsgId }
                                val uMsg = if (uIdx >= 0) messages[uIdx] as? ChatMessage.UserMessage else null
                                if (uMsg != null && !uMsg.excludeFromHistory) {
                                    messages[uIdx] = uMsg.copy(excludeFromHistory = true)
                                }
                            }
                            if (cause != null && generationJob === selfJob) {
                                generationJob = null
                            }
                            val index = messages.indexOfFirst { it.id == aiMsgId }
                            if (index >= 0) {
                                val shouldFollowBottom = autoFollowStreaming
                                // Keep whatever the collector last rendered
                                // (protocol already stripped); a cancelled or
                                // failed stream must not paint the raw bytes.
                                messages[index] = (messages[index] as ChatMessage.AiMessage).copy(
                                    text = ImageTool.strip(fullResponse.toString()),
                                    isGenerating = false,
                                    metrics = metrics,
                                    status = finalStatus
                                )
                                chatAdapter.setGeneratingDone(aiMsgId)
                                chatAdapter.clearActiveAiMessage()
                                enableInput(true)
                                submitCompletedStreamList(shouldFollowBottom)
                            } else {
                                chatAdapter.setGeneratingDone(aiMsgId)
                                if (generationJob?.isActive != true) {
                                    chatAdapter.clearActiveAiMessage()
                                }
                                if (!isLoadingConversation && !isBusy()) {
                                    enableInput(true)
                                }
                            }
                            when (truncationInfo.reason) {
                                TruncationReason.CONTEXT_LIMIT -> {
                                    Toast.makeText(
                                        this@MainActivity,
                                        contextLimitToastMsg ?: getString(R.string.context_limit_reached),
                                        Toast.LENGTH_LONG
                                    ).show()
                                }
                                TruncationReason.OUTPUT_TOKEN_LIMIT -> {
                                    Toast.makeText(
                                        this@MainActivity,
                                        R.string.output_limit_reached,
                                        Toast.LENGTH_LONG
                                    ).show()
                                }
                                TruncationReason.NONE -> Unit
                            }
                        }
                        persistCurrentConversation()
                        withContext(Dispatchers.Main) { refreshConversationList() }
                    }
                }
                .catch { error ->
                    streamError = error
                    withContext(Dispatchers.Main) {
                        val text = formatStreamErrorMessage(error)
                        Toast.makeText(this@MainActivity, text, Toast.LENGTH_LONG).show()
                    }
                }
                .collect { token ->
                    if (firstTokenSeen.compareAndSet(false, true)) {
                        prefillStatusJob.cancel()
                    }
                    fullResponse.append(token)
                    // The raw stream may already contain a tool call: keep the
                    // protocol out of the bubble from the first token on (a
                    // partial call is stripped too), so it never flashes.
                    val visible = ImageTool.strip(fullResponse.toString())
                    withContext(Dispatchers.Main) {
                        val index = messages.indexOfFirst { it.id == aiMsgId }
                        if (index >= 0) {
                            val existing = messages[index] as? ChatMessage.AiMessage
                            messages[index] = (existing ?: ChatMessage.AiMessage(id = aiMsgId, text = "")).copy(
                                text = visible,
                                isGenerating = true
                            )
                        }
                        chatAdapter.updateStreamingText(aiMsgId, visible)
                        followStreamingIfAtBottom()
                    }
                    persistDuringStreaming()
                }

            if (streamError != null) {
                return@launch
            }

            // The model asked for a picture. The text so far is what it said
            // before the call; from here on the image path owns this bubble.
            val call = takeIf { LlamaEngine.isImageToolEnabled(applicationContext) }
                ?.let { ImageTool.parse("$fullResponse") }
            // Whether or not a call was found, keep what the model produced:
            // when the tool does not fire, this is the only record of how the
            // model phrased it (the chat bubble only shows the cleaned text).
            DebugLogBridge.dump(
                "image-tool",
                "call=${call?.prompt ?: "none"}\n--- model output ---\n" + fullResponse
            )
            if (call != null) {
                toolInvoked = true
                val visible = ImageTool.strip(fullResponse.toString())
                withContext(Dispatchers.Main) {
                    setAiText(aiMsgId, visible, isGenerating = true)
                    // The model usually emits nothing before the call. An empty
                    // assistant bubble above the picture reads as a second
                    // "Qwen3-VL" header with nothing under it, so drop the
                    // placeholder until the continuation fills it.
                    if (visible.isBlank()) {
                        imageToolCoordinator.markAssistantWaitingForImage(aiMsgId, true)
                    }
                    persistCurrentConversation()
                }
                // Dedicated scope: generationJob is cancelled above, and a
                // coroutine started from it (or from a NonCancellable block
                // whose parent is still that job) silently never resumes after
                // a suspension point -- this is the "generating image" that
                // never finishes. The image job owns its own parent.
                // Wait for the image flow here so the outer coroutine keeps
                // its lifecycle (it is cancelled when the screen goes away,
                // which also cancels the image job through cancelActiveGeneration).
                imageToolCoordinator.launchToolFlow(aiMsgId, call).join()
            } else if (agentToolsCoordinator.isAnyToolEnabled()) {
                val initialAgentCalls = AgentToolsProtocol.parseAgentToolCalls(fullResponse.toString())
                if (initialAgentCalls.isNotEmpty()) {
                    toolInvoked = true
                    runAgentToolsFollowUpLoop(
                        aiMsgId = aiMsgId,
                        rawUserMessage = userMsg,
                        initialModelOutput = fullResponse.toString(),
                    )
                }
            }
            if (!toolInvoked) {
                // Any stray protocol text must never reach the screen.
                val raw = fullResponse.toString()
                val clean = ImageTool.strip(raw)
                if (clean != raw) {
                    withContext(Dispatchers.Main) { setAiText(aiMsgId, clean, isGenerating = false) }
                }
            }
            } finally {
                withContext(NonCancellable + Dispatchers.Main) {
                    if (generationJob === selfJob) {
                        generationJob = null
                        if (!isBusy() && !isLoadingConversation) {
                            enableInput(true)
                        } else {
                            refreshSendButtonState()
                        }
                    }
                }
            }
        }
    }

    /**
     * Executes bounded optional Web Fetch / Web Search / MCP tool rounds for
     * [aiMsgId], updating the bubble's collapsible tool chip and streaming each
     * follow-up synthesis turn back into the same bubble.
     */
    private suspend fun runAgentToolsFollowUpLoop(
        aiMsgId: Long,
        rawUserMessage: String,
        initialModelOutput: String,
    ) {
        withContext(Dispatchers.Main) {
            enableInput(false)
            chatAdapter.setActiveAiMessage(aiMsgId)
            val idx = messages.indexOfFirst { it.id == aiMsgId }
            if (idx >= 0) {
                val cur = messages[idx] as? ChatMessage.AiMessage
                if (cur != null) {
                    messages[idx] = cur.copy(
                        text = AgentToolsProtocol.stripToolCalls(initialModelOutput),
                        isGenerating = true,
                    )
                    chatAdapter.submitList(messages.toList()) { followStreamingIfAtBottom() }
                }
            }
        }

        var latestVisibleText = AgentToolsProtocol.stripToolCalls(initialModelOutput)
        try {
            val outcome = agentToolsCoordinator.runToolLoop(
                rawUserMessage = rawUserMessage,
                initialModelOutput = initialModelOutput,
                onStatusUpdate = { statusLabel ->
                    withContext(Dispatchers.Main) {
                        updateAiStatus(aiMsgId, statusLabel)
                    }
                },
                onTraceUpdated = { summary, details ->
                    withContext(Dispatchers.Main) {
                        updateAiToolActivity(aiMsgId, summary, details)
                    }
                },
                runFollowUpModelTurn = { followUpPrompt ->
                    withContext(Dispatchers.Main) {
                        updateAiStatus(aiMsgId, null)
                    }
                    if (!engine.isReady) {
                        null
                    } else {
                        val roundRaw = StringBuilder()
                        var followUpError: Throwable? = null
                        engine.sendUserPrompt(followUpPrompt)
                            .catch { err ->
                                if (err is CancellationException) throw err
                                followUpError = err
                                withContext(Dispatchers.Main) {
                                    Toast.makeText(
                                        this@MainActivity,
                                        formatStreamErrorMessage(err),
                                        Toast.LENGTH_LONG,
                                    ).show()
                                }
                            }
                            .collect { token ->
                                roundRaw.append(token)
                                val visible = AgentToolsProtocol.stripToolCalls(roundRaw.toString())
                                latestVisibleText = visible
                                withContext(Dispatchers.Main) {
                                    val idx = messages.indexOfFirst { it.id == aiMsgId }
                                    if (idx >= 0) {
                                        val cur = messages[idx] as? ChatMessage.AiMessage
                                        if (cur != null) {
                                            messages[idx] = cur.copy(text = visible, isGenerating = true)
                                        }
                                    }
                                    chatAdapter.updateStreamingText(aiMsgId, visible)
                                    followStreamingIfAtBottom()
                                }
                                persistDuringStreaming()
                            }
                        if (followUpError != null) null else roundRaw.toString()
                    }
                },
            )
            if (outcome is AgentToolsEngine.LoopOutcome.Completed) {
                latestVisibleText = AgentToolsProtocol.stripToolCalls(outcome.finalRawOutput)
            }
        } finally {
            withContext(NonCancellable + Dispatchers.Main) {
                if (isDestroyed) return@withContext
                val shouldFollowBottom = autoFollowStreaming
                val idx = messages.indexOfFirst { it.id == aiMsgId }
                if (idx >= 0) {
                    val cur = messages[idx] as? ChatMessage.AiMessage
                    if (cur != null) {
                        messages[idx] = cur.copy(
                            text = latestVisibleText,
                            isGenerating = false,
                            status = null,
                        )
                    }
                }
                chatAdapter.setGeneratingDone(aiMsgId)
                chatAdapter.clearActiveAiMessage()
                if (generationJob?.isActive != true && !isLoadingConversation && !isBusy()) {
                    enableInput(true)
                }
                submitCompletedStreamList(shouldFollowBottom)
                persistCurrentConversation()
                refreshConversationList()
            }
        }
    }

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
        if (isModelReady && loadedModelId != null &&
            loadedModelId == LlamaEngine.getSelectedModel(applicationContext).id
        ) {
            val appliedTool = lastSystemPromptHadImageTool
            val appliedAgentFingerprint = lastAgentToolsPromptFingerprint
            val imageToolChanged = appliedTool != null &&
                appliedTool != LlamaEngine.isImageToolEnabled(applicationContext)
            val agentToolsChanged = appliedAgentFingerprint != null &&
                appliedAgentFingerprint != agentToolsCoordinator.promptFingerprint()
            if (imageToolChanged || agentToolsChanged) {
                lifecycleScope.launch {
                    runCatchingNonCancellation { engine.unloadModel() }
                    isModelReady = false
                    lastAgentToolsPromptFingerprint = null
                    Toast.makeText(
                        this@MainActivity,
                        R.string.config_reload_for_prompt,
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
                    clearChatUI()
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
                    if (current.id != selected.id) return@launch
                    val effectiveVision = if (isModelReady && loadedModelId == current.id && ::engine.isInitialized) {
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
        if (!prepareChatAfterSettingsLoad() &&
            pendingRestore &&
            MainActivityLifecycleGuard.shouldRunObserverContextSync(
                engineIsReady = engine.isReady,
                engineLoadedModelId = loadedModelId,
                selectedModelId = selectedOnResume.id,
                isInlineModelLoad = isInlineModelLoad,
                isQuietReload = isQuietReloadActive(),
                isDefaultModelLoad = isDefaultModelLoad,
                navigatingInternalActivity = navigatingInternalActivity,
                settingsChatSetupPending = engine.hasPendingSettingsChatSetup,
            )
        ) {
            restoreCurrentConversationHistory()
        }
    }

    private fun prepareChatAfterSettingsLoad(): Boolean {
        if (!isActivityResumed || navigatingInternalActivity || isInlineModelLoad ||
            isQuietReloadActive() || isDefaultModelLoad ||
            !engine.claimSettingsChatSetup()
        ) return false

        val hadPendingRestore = pendingRestore
        pendingRestore = false
        isInlineModelLoad = true
        lifecycleScope.launch {
            try {
                contextRefreshJob?.join()
                applyChatSystemPrompt()
                restoreHistoryForCurrentConversation()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Failed to initialize chat after loading from Settings", e)
                if (hadPendingRestore) pendingRestore = true
                showChatModelLoadError(e)
            } finally {
                withContext(NonCancellable + Dispatchers.Main) {
                    isInlineModelLoad = false
                    if (pendingRestore && engine.isReady) {
                        restoreCurrentConversationHistory()
                    } else if (!isBusy() && engine.isReady) {
                        enableInput(true)
                    }
                }
            }
        }
        return true
    }

    private fun reloadAfterModelSwitch() {
        enableInput(false)
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                if (engine.state.value is LlamaState.ModelReady ||
                    engine.state.value is LlamaState.Error
                ) {
                    engine.unloadModel()
                }
            } catch (e: Exception) {
                Log.w(TAG, "Error unloading during model switch", e)
            }
            withContext(Dispatchers.Main) {
                clearChatUI()
                pendingRestore = currentConversationId != null
                loadDefaultModel()
            }
        }
    }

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
        // The chat stream is tied to this screen: leaving it stops the answer.
        generationJob?.cancel()
        // An image draw is not. It runs for a minute on the native thread and
        // cannot be interrupted; cancelling the job here would report a
        // failure while the GPU is still working. It keeps running and the
        // result is written to the history even if we never come back.
        persistCurrentConversation()
        super.onStop()
    }

    override fun onDestroy() {
        detachInlineSend()
        cancelBottomSettleAnchor()
        cancelActiveImagePrefill()
        clearStagedImage()
        updateKeepScreenOn(false)
        otaUpdateCoordinator.dismissDialogs()
        crashReportCoordinator.dismissDialogs()
        if (agentToolsCoordinatorDelegate.isInitialized()) {
            agentToolsCoordinator.onDestroy()
        }
        xiaomiNpuNoticeDialog?.dismiss()
        xiaomiNpuNoticeDialog = null
        legacySnapdragonNoticeDialog?.dismiss()
        legacySnapdragonNoticeDialog = null
        if (::localApiStatusCapsule.isInitialized) {
            localApiStatusCapsule.dismissDialogs()
        }
        if (::imageApiStatusCapsule.isInitialized) {
            imageApiStatusCapsule.dismissDialogs()
        }
        // Never let the image stack go away underneath a running draw, active
        // HTP0 IMAGE lease, or live Image API server; the job outlives this
        // Activity and finishes on the native thread it owns.
        val imageBusy = isImageStackBusy() || ImageLocalApiController.isRunning
        if (imageBusy) {
            CriticalLog.log("image", "onDestroy during image generation or Image API: keeping the engine alive")
        } else {
            imageStackCoordinator.releaseImageEngine()
            if (imageToolCoordinatorDelegate.isInitialized()) {
                imageToolCoordinator.destroyIfIdle()
            }
        }
        val remaining = (activeInstanceCount - 1).coerceAtLeast(0)
        activeInstanceCount = remaining
        if (MainActivityLifecycleGuard.shouldDestroySharedEngineOnMainDestroy(
                activeInstancesAfterDecrement = remaining,
                isFinishing = isFinishing,
                isChangingConfigurations = isChangingConfigurations,
                isLocaleRestart = localeSync.isLocaleRestart,
            ) && ::engine.isInitialized
        ) {
            engine.destroy()
        }
        super.onDestroy()
    }

    companion object {
        private val TAG = MainActivity::class.java.simpleName
        private var activeInstanceCount = 0
        private const val STREAM_PERSIST_INTERVAL_MS = 1000L
        private const val STATE_CURRENT_CONVERSATION = "state_current_conversation"
        // Process-local handoff for trusted locale restarts (never read from external Intents).
        private val pendingLocaleRestoreConversationId =
            java.util.concurrent.atomic.AtomicReference<String?>(null)
        private const val KEY_IMAGE_PROMPTS = "recent_image_prompts"
        private const val MAX_IMAGE_PROMPTS = 10
    }
}
