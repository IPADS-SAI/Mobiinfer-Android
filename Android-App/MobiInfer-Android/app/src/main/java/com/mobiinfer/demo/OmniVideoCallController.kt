package com.mobiinfer.demo

import android.Manifest
import android.animation.ValueAnimator
import android.annotation.SuppressLint
import android.app.Dialog
import android.content.Intent
import android.view.HapticFeedbackConstants
import android.hardware.camera2.CaptureRequest
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.SurfaceTexture
import android.graphics.drawable.GradientDrawable
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.display.DisplayManager
import android.media.Image
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.view.PixelCopy
import android.view.Surface
import android.view.TextureView
import android.view.WindowManager
import android.widget.ImageButton
import android.widget.TextView
import android.widget.Toast
import androidx.annotation.DrawableRes
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.TooltipCompat
import androidx.core.content.ContextCompat
import androidx.core.graphics.drawable.DrawableCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.isVisible
import androidx.core.widget.ImageViewCompat
import androidx.core.widget.TextViewCompat
import androidx.lifecycle.lifecycleScope
import com.mobiinfer.demo.databinding.DialogOmniVideoCallBinding
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import org.json.JSONObject
import java.io.File
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Full-screen edge-to-edge voice and video calls inside [MainActivity].
 */
internal class OmniVideoCallController(
    private val activity: AppCompatActivity,
    private val onSpokenReply: (transcript: String, reply: String, turnKey: String?) -> Unit,
    private val onUserTurnTranscribed: (
        turnKey: String,
        transcript: String,
        callSessionId: Long,
        updatedRecap: MeetingMinutesExporter.Session?,
    ) -> Unit = { _, _, _, _ -> },
    private val onUserTurnBackfillFallback: (
        turnKey: String,
        fallbackLabel: String,
    ) -> Unit = { _, _ -> },
    private val onToolActivity: (tag: String, summary: String) -> Unit = { _, _ -> },
    private val onSessionStateChanged: () -> Unit,
    private val onTranscriptFinished: () -> Unit,
    private val onRecap: (String, MeetingMinutesExporter.Session, Long) -> Unit = { _, _, _ -> },
    private val requestCameraPermission: ((Boolean) -> Unit) -> Unit,
    private val onRetryScreenShare: () -> Unit,
) {
    private var activeCallUi: VideoPhoneOverlay? = null
    private var runningOverlay: VideoPhoneOverlay? = null
    private var worker: Job? = null

    val keepsRunningInBackground: Boolean get() = activeCallUi?.canUseBackgroundAudio == true

    fun onBackgroundChanged(background: Boolean) {
        activeCallUi?.setBackground(background)
    }

    /** True while the call UI or native worker still holds the Omni runtime (including post-call backfill). */
    val isActive: Boolean
        get() = activeCallUi != null || worker?.isCompleted == false

    /** True only while an interactive call UI is open (excludes post-call ASR backfill / teardown). */
    val isCallActive: Boolean
        get() = activeCallUi != null

    val isBackfillingOnly: Boolean
        get() = activeCallUi == null && worker?.isCompleted == false && runningOverlay?.isBackfillingOnly == true

    /** True after the call UI has closed while post-call teardown or ASR backfill is releasing the runtime. */
    val isPostCallFinishing: Boolean
        get() = activeCallUi == null && worker?.isCompleted == false

    fun cancelBackfill() {
        runningOverlay?.cancelBackfill()
    }

    fun show(
        model: ModelInfo,
        preferFrontCamera: Boolean = false,
        startWithCameraOn: Boolean = true,
        screenShareConsent: Intent? = null,
    ) {
        if (isActive || activity.isFinishing || activity.isDestroyed) return
        val overlay = VideoPhoneOverlay(model, preferFrontCamera, startWithCameraOn, screenShareConsent)
        activeCallUi = overlay
        runningOverlay = overlay
        overlay.show()
        onSessionStateChanged()
        worker = activity.lifecycleScope.launch {
            try {
                overlay.runSession()
                overlay.close(finishedRunning = true)
            } catch (e: CancellationException) {
                overlay.close(finishedRunning = true)
                throw e
            } catch (e: Throwable) {
                if (e !is Exception && e !is LinkageError && e !is OutOfMemoryError) throw e
                Log.e(TAG, "Omni full-screen call failed", e)
                overlay.showFatalError(e)
            } finally {
                worker = null
                if (runningOverlay === overlay) runningOverlay = null
                overlay.publishRecap()
                onSessionStateChanged()
                if (activeCallUi !== overlay) onTranscriptFinished()
            }
        }
    }

    fun onReleased(action: () -> Unit) {
        val current = worker
        if (current == null || current.isCompleted) action()
        else current.invokeOnCompletion { Handler(Looper.getMainLooper()).post { action() } }
    }

    fun dismiss() {
        runningOverlay?.cancelBackfill()
        activeCallUi?.close()
    }

    private enum class PendingQuickTool {
        NONE,
        SAVE_NOTE,
        COPY_OCR,
    }

    private inner class VideoPhoneOverlay(
        private val model: ModelInfo,
        private val preferFrontCamera: Boolean,
        private val startWithCameraOn: Boolean,
        private val screenShareConsent: Intent?,
    ) {
        private val binding = DialogOmniVideoCallBinding.inflate(activity.layoutInflater)
        private val dialog = Dialog(activity, android.R.style.Theme_Black_NoTitleBar_Fullscreen)
        private val session = OmniVoiceSession()
        private val hardware: DuplexHardwareActionController = DuplexHardwareActionController(
            activity.applicationContext,
            isFrontCameraActive = { cameraActive && cameraEngine.isFront },
            isRearCameraActive = { cameraActive && !cameraEngine.isFront },
            applyCamera2Torch = { cameraEngine.applyTorch(it) },
        )
        init {
            hardware.onTorchStateChanged = {
                activity.runOnUiThread { if (!closed) refreshDockControls() }
            }
        }

        private val toolBridge = OmniDuplexToolBridge(appContext = activity.applicationContext, hardware = hardware)
        private val callSessionId = nextCallSessionId.incrementAndGet()
        private val startedAt = System.currentTimeMillis()
        private var endedElapsed = 0L
        private var recapPublished = false
        private var publishedRecapMode: DuplexCallMode? = null
        private var publishedRecapDurationMs = 0L
        private val perfSnapshots = java.util.concurrent.ConcurrentLinkedQueue<Pair<String, Int>>()
        private val recap = localizedDuplexCallRecap(activity)
        private var everVideo = false
        val isBackfillingOnly: Boolean get() = session.isBackfillingOnly
        fun cancelBackfill() = session.cancelBackfill()
        val isSharing: Boolean get() = screenShareConsent != null && !closed
        private val screenShare = screenShareConsent?.let {
            OmniScreenShareEngine(activity.applicationContext, onProjectionStopped = { close() })
        }
        private var inBackground = false
        private var cameraBeforeBackground = false
        private var foregroundServiceRequested = false
        var canUseBackgroundAudio = false
            private set
        private var subtitle: String? = null
        private val floating = OmniFloatingOverlayController(
            activity, object : OmniFloatingOverlayController.Callbacks {
                override fun onSetMuted(sessionGeneration: Long, muted: Boolean) {
                    duplexCall?.setMicMuted(muted)
                    refreshDockControls()
                    refreshDuplexHint()
                    updateFloating()
                }

                override fun onReturnToCall(sessionGeneration: Long) {
                    activity.startActivity(Intent(activity, MainActivity::class.java)
                        .addFlags(Intent.FLAG_ACTIVITY_REORDER_TO_FRONT))
                }

                override fun onHangup(sessionGeneration: Long) = close()
                override fun onStopShare(sessionGeneration: Long) = close()
            },
        ).apply { beginSession(1) }

        fun setBackground(background: Boolean) {
            if (inBackground != background) {
                inBackground = background
                if (background) {
                    cameraBeforeBackground = cameraActive
                    if (cameraBeforeBackground) setCameraActive(false)
                    else hardware.turnOffFlashlightSafely()
                } else if (cameraBeforeBackground && visionLoaded && hasCameraPermission() && !closed) {
                    cameraBeforeBackground = false
                    setCameraActive(true)
                }
            }
            updateFloating()
        }

        private fun updateFloating() {
            val call = duplexCall
            floating.showOrUpdate(
                OmniFloatingOverlayState(
                    mode = when {
                        isSharing -> OmniFloatingPillMode.SCREEN_SHARE
                        everVideo || startWithCameraOn -> OmniFloatingPillMode.VIDEO_CALL
                        else -> OmniFloatingPillMode.VOICE_CALL
                    },
                    speechState = when {
                        call == null -> OmniFloatingSpeechState.CONNECTING
                        call.micMuted.get() -> OmniFloatingSpeechState.MUTED
                        aiCurrentlySpeaking -> OmniFloatingSpeechState.SPEAKING
                        else -> OmniFloatingSpeechState.LISTENING
                    },
                    subtitlePreview = subtitle,
                    isScreenSharing = isSharing,
                    isMuted = call?.micMuted?.get() == true,
                    sessionGeneration = 1,
                ),
                isOmniFullDuplexActive = canUseBackgroundAudio,
                isAppInBackground = inBackground,
                isSessionEnding = closed,
            )
        }

        fun publishRecap() {
            if (callConnectedElapsedMs == 0L || recapPublished) return
            recapPublished = true
            val duration = ((endedElapsed.takeIf { it > 0L } ?: SystemClock.elapsedRealtime()) -
                callConnectedElapsedMs).coerceAtLeast(0L)
            val mode = when {
                screenShareConsent != null -> DuplexCallMode.SCREEN_SHARE
                everVideo -> DuplexCallMode.VIDEO
                else -> DuplexCallMode.VOICE
            }
            publishedRecapMode = mode
            publishedRecapDurationMs = duration
            val perf = DuplexCallPerfSummary.fromSnapshots(duration, perfSnapshots.toList())
            recap.publish(mode, duration, startedAt, perf) { summary, session ->
                onRecap(summary, session, callSessionId)
            }
        }
        private val transcriptHistory = DuplexTranscriptHistory()
        private var nextTurnId = 1L
        private var visionLoaded = false
        private var visionUpgradeJob: Job? = null
        private var fatalDialog: AlertDialog? = null
        private val cameraEngine: FullscreenDuplexCamera = FullscreenDuplexCamera(
            preview = binding.videoCallPreview,
            preferFront = preferFrontCamera,
            onFlipAvailabilityChanged = { canFlip ->
                canFlipCamera = canFlip
                refreshDockControls()
            },
            onPreviewClosed = hardware::onCameraPreviewClosed,
        )

        private var duplexCall: OmniVoiceSession.DuplexCall? = null
        private var timerJob: Job? = null
        private var toolCardHideJob: Job? = null
        private var subtitleResetJob: Job? = null

        private var callConnectedElapsedMs = 0L
        private val bargeInHint = BargeInHint(Handler(Looper.getMainLooper()), ::refreshDuplexHint)
        private var aiCurrentlySpeaking = false
        private var canFlipCamera = false
        @Volatile private var cameraActive = false
        @Volatile private var closed = false
        private var quickToolPromptGen = 0L
        @Volatile private var pendingQuickTool = PendingQuickTool.NONE
        @Volatile private var pendingQuickToolGen = 0L

        private val density = activity.resources.displayMetrics.density
        private fun dpInt(v: Int): Int = (v * density).roundToInt()

        private fun resolveVisionPath(): String = runCatchingNonCancellation {
            ModelStorage.ensureDigestCacheLoaded(activity.applicationContext)
            val directory = File(ModelStorage.modelDirFor(activity.applicationContext, model))
            OmniVoiceSession.resolveOmniVisionPath(directory, model)
        }.getOrDefault("")

        private fun hasCameraPermission(): Boolean =
            ContextCompat.checkSelfPermission(activity, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED

        fun show() {
            val modelTitle = if (model.isLocal) {
                ModelFamilyGroup.localizedDisplayName(activity, model)
            } else {
                model.displayName
            }
            binding.videoCallVoiceModelTitle.text = modelTitle

            binding.videoCallTopScrim.background = GradientDrawable(
                GradientDrawable.Orientation.TOP_BOTTOM,
                intArrayOf(0xBF06090F.toInt(), 0x5906090F, Color.TRANSPARENT),
            )
            binding.videoCallBottomScrim.background = GradientDrawable(
                GradientDrawable.Orientation.BOTTOM_TOP,
                intArrayOf(0xE006090F.toInt(), 0x7306090F, Color.TRANSPARENT),
            )
            setLiveDotColor(COLOR_DOT_CONNECTING)

            val basePadH = dpInt(16)
            val basePadTop = dpInt(12)
            val basePadBottom = dpInt(16)
            ViewCompat.setOnApplyWindowInsetsListener(binding.videoCallRoot) { _, insets ->
                val bars = insets.getInsets(
                    WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout(),
                )
                binding.videoCallTopHud.setPadding(
                    basePadH + bars.left,
                    basePadTop + bars.top,
                    basePadH + bars.right,
                    0,
                )
                binding.videoCallBottomContainer.setPadding(
                    basePadH + bars.left,
                    0,
                    basePadH + bars.right,
                    basePadBottom + bars.bottom,
                )
                insets
            }

            wireControls()
            bindChipAndInitialIcons()
            refreshStageAndHudForCameraState()
            refreshDockControls()
            refreshDuplexHint()

            dialog.setContentView(binding.root)
            dialog.setCancelable(true)
            dialog.setCanceledOnTouchOutside(false)
            dialog.setOnDismissListener { teardown() }

            dialog.window?.let { win ->
                WindowCompat.setDecorFitsSystemWindows(win, false)
                win.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                win.clearFlags(WindowManager.LayoutParams.FLAG_FULLSCREEN)
                @Suppress("DEPRECATION")
                run {
                    win.statusBarColor = Color.TRANSPARENT
                    win.navigationBarColor = Color.TRANSPARENT
                }
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    win.attributes = win.attributes.apply {
                        layoutInDisplayCutoutMode =
                            WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
                    }
                }
                WindowCompat.getInsetsController(win, binding.root).apply {
                    isAppearanceLightStatusBars = false
                    isAppearanceLightNavigationBars = false
                }
            }

            dialog.show()
            binding.videoCallSubtitleText.setText(R.string.omni_vc_connect_loading)
            if (startWithCameraOn && hasCameraPermission()) setCameraActive(true)
            ViewCompat.requestApplyInsets(binding.videoCallRoot)
        }

        private fun wireControls() {
            binding.btnVcMute.setOnClickListener {
                val call = duplexCall ?: return@setOnClickListener
                val nextMuted = !call.micMuted.get()
                call.setMicMuted(nextMuted)
                binding.videoCallDuplexWaveform.updateLevels(
                    micLevel = 0f,
                    aiLevel = 0f,
                    userSpeaking = false,
                    aiSpeaking = aiCurrentlySpeaking,
                    micMuted = nextMuted,
                )
                refreshDockControls()
                refreshDuplexHint()
            }

            binding.btnVcTorch.setOnClickListener {
                val result = hardware.setFlashlight(!hardware.isTorchEnabled)
                result.errorMessageResId?.let { Toast.makeText(activity, it, Toast.LENGTH_SHORT).show() }
                refreshDockControls()
            }
            binding.btnVcCamera.setOnClickListener {
                toggleCameraLive()
            }

            binding.btnVcFlip.setOnClickListener {
                if (cameraActive && canFlipCamera) {
                    hardware.turnOffFlashlightSafely()
                    duplexCall?.bumpCameraGeneration()
                    cameraEngine.flip()
                    refreshDockControls()
                }
            }

            binding.btnVcHangup.setOnClickListener {
                close()
            }

            binding.chipVcNote.setOnClickListener {
                dispatchQuickTask(
                    PendingQuickTool.SAVE_NOTE, R.string.omni_vc_prompt_note, binding.chipVcNote.text.toString(),
                )
            }
            binding.chipVcOcr.setOnClickListener {
                dispatchQuickTask(
                    PendingQuickTool.COPY_OCR, R.string.omni_vc_prompt_ocr, binding.chipVcOcr.text.toString(),
                )
            }
            binding.chipVcStatus.setOnClickListener {
                dispatchQuickStatusTask()
            }
            binding.chipVcLink.setOnClickListener {
                val call = duplexCall ?: return@setOnClickListener
                val field = android.widget.EditText(activity).apply {
                    inputType = android.text.InputType.TYPE_CLASS_TEXT or android.text.InputType.TYPE_TEXT_VARIATION_URI
                    filters = arrayOf(android.text.InputFilter.LengthFilter(2_048))
                    setSingleLine(true)
                }
                AlertDialog.Builder(activity)
                    .setTitle(R.string.omni_vc_fetch_link)
                    .setView(field)
                    .setNegativeButton(android.R.string.cancel, null)
                    .setPositiveButton(android.R.string.ok) { _, _ ->
                        val url = field.text.toString().trim()
                        if (url.isNotEmpty() && !closed && duplexCall === call) {
                            val label = activity.getString(R.string.omni_vc_fetch_link)
                            call.sendQuickPrompt("Fetch this URL and summarize it for me: $url", label,
                                explicitUserText = url)
                        }
                    }.show()
            }
        }

        private fun bindChipAndInitialIcons() {
            bindStartIcon(binding.chipVcNote, R.drawable.ic_vc_note, COLOR_CHIP_ICON, sizeDp = 15, paddingDp = 5)
            bindStartIcon(binding.chipVcOcr, R.drawable.ic_vc_copy, COLOR_CHIP_ICON, sizeDp = 15, paddingDp = 5)
            bindStartIcon(binding.chipVcStatus, R.drawable.ic_vc_status, COLOR_CHIP_ICON, sizeDp = 15, paddingDp = 5)
            bindStartIcon(binding.chipVcLink, R.drawable.ic_vc_link, COLOR_CHIP_ICON, sizeDp = 15, paddingDp = 5)
            bindStartIcon(
                binding.videoCallSubtitleText,
                R.drawable.ic_vc_duplex_arrows,
                COLOR_SUBTITLE_LISTENING,
            )
        }

        private fun bindStartIcon(
            view: TextView,
            @DrawableRes iconRes: Int,
            tintColor: Int,
            sizeDp: Int = 16,
            paddingDp: Int = 6,
        ) {
            val raw = ContextCompat.getDrawable(activity, iconRes)?.mutate()
            if (raw == null) {
                view.setCompoundDrawablesRelativeWithIntrinsicBounds(null, null, null, null)
                return
            }
            val wrapped = DrawableCompat.wrap(raw)
            val px = dpInt(sizeDp).coerceAtLeast(1)
            wrapped.setBounds(0, 0, px, px)
            DrawableCompat.setTint(wrapped, tintColor)
            view.compoundDrawablePadding = dpInt(paddingDp)
            view.setCompoundDrawablesRelative(wrapped, null, null, null)
            TextViewCompat.setCompoundDrawableTintList(view, ColorStateList.valueOf(tintColor))
        }

        private fun clearPendingQuickTool() {
            pendingQuickTool = PendingQuickTool.NONE
            pendingQuickToolGen = 0L
        }

        private fun dispatchQuickTask(tool: PendingQuickTool, promptRes: Int, chipLabel: String) {
            val call = duplexCall ?: return
            val requestId = ++quickToolPromptGen
            if (call.sendQuickPrompt(
                    activity.getString(promptRes), chipLabel,
                    requiresVision = tool == PendingQuickTool.COPY_OCR,
                    requestId = requestId,
                )
            ) {
                pendingQuickTool = tool
                pendingQuickToolGen = requestId
                showToolCard(
                    text = activity.getString(R.string.omni_vc_tool_running, chipLabel),
                    textColor = COLOR_TOOL_RUNNING_TEXT,
                    iconRes = R.drawable.ic_vc_running,
                    autoHideDelayMs = null,
                )
            } else {
                showQuickPromptError(cameraMissing = false)
            }
        }

        private fun dispatchQuickStatusTask() {
            val call = duplexCall ?: return
            val chipLabel = binding.chipVcStatus.text.toString()
            clearPendingQuickTool()
            val statusGen = ++quickToolPromptGen
            showToolCard(
                text = activity.getString(R.string.omni_vc_tool_running, chipLabel),
                textColor = COLOR_TOOL_RUNNING_TEXT,
                iconRes = R.drawable.ic_vc_running,
                autoHideDelayMs = null,
            )
            activity.lifecycleScope.launch {
                val outcome = runCatchingNonCancellation {
                    toolBridge.executeAsync(
                        OmniDuplexToolBridge.ParsedCall(
                            signature = "quick_status:${SystemClock.uptimeMillis()}",
                            name = OmniDuplexToolBridge.TOOL_DEVICE_STATUS,
                            argumentsJson = "{}",
                        ),
                        turn = call.toolTurn(nextTurnId),
                    )
                }.getOrNull() ?: return@launch
                val spokenRequest =
                    "${activity.getString(R.string.omni_vc_report_status)}\n${outcome.duplexEventPayload}"
                if (closed || !call.sendQuickPrompt(spokenRequest, chipLabel, requestId = statusGen, toolOutcome = outcome)) {
                    recordToolOutcome(null, outcome)
                    if (!closed && statusGen == quickToolPromptGen) showToolConfirmation(outcome)
                }
            }
        }

        private fun completePendingQuickToolIfNeeded(turn: OmniVoiceSession.DuplexTranscriptTurn) {
            if (turn.requestId == 0L || turn.requestId != pendingQuickToolGen) return
            val committedReply = turn.reply
            val pending = pendingQuickTool
            val capturedGen = pendingQuickToolGen
            clearPendingQuickTool()
            if (turn.interrupted || committedReply.isBlank()) return

            val (toolName, chipLabel, argsJson) = when (pending) {
                PendingQuickTool.SAVE_NOTE -> {
                    val label = activity.getString(R.string.omni_vc_chip_note)
                    Triple(
                        OmniDuplexToolBridge.TOOL_SAVE_NOTE,
                        label,
                        JSONObject()
                            .put("title", label)
                            .put("content", committedReply.trim())
                            .toString(),
                    )
                }

                PendingQuickTool.COPY_OCR -> {
                    val label = activity.getString(R.string.omni_vc_chip_ocr)
                    Triple(
                        OmniDuplexToolBridge.TOOL_COPY_CLIPBOARD,
                        label,
                        JSONObject()
                            .put("text", committedReply.trim())
                            .put("label", label)
                            .toString(),
                    )
                }

                PendingQuickTool.NONE -> return
            }

            if (toolName in turn.dispatchedTools) return
            val claims = duplexCall?.toolTurn(turn.id) ?: return
            activity.lifecycleScope.launch {
                val outcome = runCatchingNonCancellation {
                    toolBridge.executeAsync(
                        OmniDuplexToolBridge.ParsedCall(
                            signature = "quick_commit_${toolName}:${SystemClock.uptimeMillis()}",
                            name = toolName,
                            argumentsJson = argsJson,
                        ),
                        turn = claims,
                    )
                }.getOrNull() ?: return@launch
                if (!closed && capturedGen == quickToolPromptGen) showToolConfirmation(outcome)
                recordToolOutcome(turn.id, outcome)
            }
        }

        private fun showQuickPromptError(cameraMissing: Boolean) {
            if (closed) return
            showToolCard(
                text = activity.getString(
                    if (cameraMissing) R.string.omni_vc_quick_frame_unavailable else R.string.omni_vc_quick_busy,
                ),
                textColor = COLOR_HINT_AMBER,
                iconRes = R.drawable.ic_vc_running,
                autoHideDelayMs = 4_000L,
            )
        }

        private fun showToolConfirmation(outcome: OmniDuplexToolBridge.ExecutionOutcome) {
            binding.videoCallToolCard.maxLines = 4
            val failed = outcome.errorCode != null
            showToolCard(
                text = if (failed) outcome.displayLabel else activity.getString(
                    R.string.omni_vc_tool_completed, outcome.preview.ifBlank { outcome.toolName },
                ),
                textColor = if (failed) COLOR_HINT_AMBER else COLOR_TOOL_DONE_TEXT,
                iconRes = if (failed) R.drawable.ic_vc_bolt else R.drawable.ic_vc_check,
                autoHideDelayMs = 6_500L,
            )
        }

        private fun recordToolOutcome(
            turnId: Long?,
            outcome: OmniDuplexToolBridge.ExecutionOutcome,
        ) {
            if (outcome.chatSummary.isBlank() || outcome.errorCode == "duplicate_action") return
            val recapId = (turnId ?: nextTurnId).toInt()
            recap.recordTurn(DuplexRecapTurn(recapId, null, 0L, "", listOf(outcome.chatSummary), false))
            onToolActivity("", outcome.chatSummary)
        }

        private fun toggleCameraLive() {
            val call = duplexCall ?: return
            if (!call.active.get() || isSharing || inBackground || visionUpgradeJob?.isActive == true) return
            if (cameraActive) {
                setCameraActive(false)
                return
            }
            if (!hasCameraPermission()) {
                requestCameraPermission { granted ->
                    if (!closed && duplexCall === call) {
                        if (granted && hasCameraPermission()) toggleCameraLive() else showCameraPermissionHint()
                    }
                }
                return
            }
            if (visionLoaded) {
                setCameraActive(true)
                return
            }

            visionUpgradeJob = activity.lifecycleScope.launch {
                try {
                    val path = withContext(Dispatchers.IO) { resolveVisionPath() }
                    if (closed || duplexCall !== call || !call.active.get()) return@launch
                    if (path.isEmpty()) {
                        Toast.makeText(activity, R.string.omni_vc_no_vision_toast, Toast.LENGTH_SHORT).show()
                        return@launch
                    }
                    val ready = runCatchingNonCancellation { call.enableVision(path, model) }
                        .onFailure { Log.w(TAG, "Could not enable Vision for the active call", it) }
                        .getOrDefault(false)
                    if (closed || duplexCall !== call || !call.active.get()) return@launch
                    if (ready) {
                        visionLoaded = true
                        if (!inBackground && hasCameraPermission()) setCameraActive(true)
                    } else {
                        Toast.makeText(activity, R.string.omni_wechat_vision_failed, Toast.LENGTH_SHORT).show()
                    }
                } finally {
                    visionUpgradeJob = null
                    if (!closed) {
                        refreshDockControls()
                        refreshDuplexHint()
                    }
                }
            }
            refreshDockControls()
            refreshDuplexHint()
        }

        private fun showCameraPermissionHint() {
            Toast.makeText(activity, R.string.omni_voice_duplex_camera_perm_hint, Toast.LENGTH_SHORT).show()
        }

        private fun setCameraActive(enabled: Boolean) {
            if (!enabled && cameraActive) hardware.turnOffFlashlightSafely()
            cameraActive = enabled
            everVideo = everVideo || (enabled && duplexCall != null)
            duplexCall?.setCameraEnabled(enabled || isSharing)
            if (enabled) {
                hardware.turnOffFlashlightSafely()
                duplexCall?.requestVisionRefresh()
                cameraEngine.start()
            } else {
                cameraEngine.stop()
            }
            refreshStageAndHudForCameraState()
            refreshDockControls()
            refreshDuplexHint()
            if (!aiCurrentlySpeaking && callConnectedElapsedMs > 0L) showListeningSubtitle()
        }

        private fun refreshStageAndHudForCameraState() {
            binding.videoCallPreview.isVisible = cameraActive
            binding.videoCallVoiceStage.isVisible = !cameraActive
            binding.videoCallModeTitle.setText(when {
                isSharing -> R.string.omni_screen_share_active
                cameraActive -> R.string.omni_vc_title_video
                else -> R.string.omni_vc_title_voice
            })
            binding.videoCallVisionBadge.setText(
                if (cameraActive) R.string.omni_vc_vision_ready else R.string.omni_vc_vision_voice_only,
            )
            bindStartIcon(
                binding.videoCallVisionBadge,
                if (cameraActive) R.drawable.ic_vc_eye else R.drawable.ic_videocam_off,
                COLOR_HINT_DEFAULT,
                sizeDp = 15,
                paddingDp = 4,
            )
        }

        private fun refreshDockControls() {
            binding.vcCameraCol.isVisible = screenShareConsent == null
            val torchEnabled = hardware.isTorchEnabled
            val hasFlash = if (cameraActive) cameraEngine.hasRearFlash() else hardware.hasRearFlash()
            binding.vcTorchCol.isVisible = torchEnabled || (screenShareConsent == null && hasFlash)
            setButtonIconTint(binding.btnVcTorch, Color.WHITE)
            binding.btnVcTorch.isActivated = torchEnabled
            binding.btnVcTorch.setImageResource(if (torchEnabled) R.drawable.ic_flashlight_off
                else R.drawable.ic_flashlight_on)
            binding.btnVcTorch.contentDescription = activity.getString(
                if (torchEnabled) R.string.duplex_hardware_turn_flashlight_off
                else R.string.duplex_hardware_turn_flashlight_on,
            )
            val connected = duplexCall?.active?.get() == true
            binding.btnVcMute.isEnabled = connected
            binding.btnVcCamera.isEnabled = connected && visionUpgradeJob?.isActive != true
            binding.chipVcNote.isEnabled = connected
            binding.chipVcNote.setText(
                if (cameraActive || isSharing) R.string.omni_vc_chip_note else R.string.omni_vc_chip_note_voice,
            )
            binding.chipVcOcr.isVisible = cameraActive && visionLoaded
            binding.chipVcOcr.isEnabled = connected && cameraActive && visionLoaded
            binding.chipVcStatus.isEnabled = connected
            binding.chipVcLink.isEnabled = connected
            val controlsAlpha = if (connected) 1f else 0.45f
            binding.btnVcMute.alpha = controlsAlpha
            binding.btnVcCamera.alpha = controlsAlpha
            binding.chipVcNote.alpha = controlsAlpha
            binding.chipVcOcr.alpha = controlsAlpha
            binding.chipVcStatus.alpha = controlsAlpha
            binding.chipVcLink.alpha = controlsAlpha
            val muted = duplexCall?.micMuted?.get() == true
            binding.btnVcMute.isSelected = muted
            binding.btnVcMute.setImageResource(if (muted) R.drawable.ic_mic_off else R.drawable.ic_mic)
            setButtonIconTint(binding.btnVcMute, if (muted) COLOR_ICON_MUTED else Color.WHITE)
            val muteDesc = activity.getString(
                if (muted) R.string.omni_vc_btn_unmute else R.string.omni_vc_btn_mute,
            )
            binding.btnVcMute.contentDescription = muteDesc
            TooltipCompat.setTooltipText(binding.btnVcMute, muteDesc)
            binding.tvVcMuteLabel.setText(
                if (muted) R.string.omni_vc_label_mic_off else R.string.omni_vc_label_mic_on,
            )

            val camOff = !cameraActive
            binding.btnVcCamera.isSelected = camOff
            binding.btnVcCamera.setImageResource(
                if (camOff) R.drawable.ic_videocam_off else R.drawable.ic_videocam,
            )
            setButtonIconTint(binding.btnVcCamera, if (camOff) COLOR_ICON_MUTED else Color.WHITE)
            val camDesc = activity.getString(
                if (camOff) R.string.omni_vc_btn_camera_on else R.string.omni_vc_btn_camera_off,
            )
            binding.btnVcCamera.contentDescription = camDesc
            TooltipCompat.setTooltipText(binding.btnVcCamera, camDesc)
            binding.tvVcCameraLabel.setText(
                if (camOff) R.string.omni_vc_label_cam_off else R.string.omni_vc_label_cam_on,
            )

            val flipEnabled = connected && cameraActive && canFlipCamera
            binding.btnVcFlip.isEnabled = flipEnabled
            binding.btnVcFlip.alpha = if (flipEnabled) 1f else 0.38f
            binding.tvVcFlipLabel.alpha = if (flipEnabled) 1f else 0.38f
            setButtonIconTint(binding.btnVcFlip, Color.WHITE)
            val flipDesc = activity.getString(R.string.omni_vc_btn_flip)
            TooltipCompat.setTooltipText(binding.btnVcFlip, flipDesc)

            setButtonIconTint(binding.btnVcHangup, Color.WHITE)
            TooltipCompat.setTooltipText(
                binding.btnVcHangup,
                activity.getString(R.string.omni_vc_btn_hangup),
            )
        }

        private fun setButtonIconTint(button: ImageButton, color: Int) {
            ImageViewCompat.setImageTintList(button, ColorStateList.valueOf(color))
        }

        private fun setLiveDotColor(color: Int) {
            val dot = GradientDrawable().apply {
                shape = GradientDrawable.OVAL
                setColor(color)
            }
            binding.videoCallLiveDot.background = dot
        }

        private fun ensureCallTimerStarted() {
            if (callConnectedElapsedMs != 0L || closed) return
            callConnectedElapsedMs = SystemClock.elapsedRealtime()
            setLiveDotColor(COLOR_DOT_LIVE)
            val confirmed = Build.VERSION.SDK_INT >= 30 &&
                binding.root.performHapticFeedback(HapticFeedbackConstants.CONFIRM)
            if (!confirmed) hardware.vibrate(DuplexHardwareActionController.VibrationPattern.GENTLE)
            timerJob?.cancel()
            timerJob = activity.lifecycleScope.launch {
                while (isActive && !closed) {
                    val elapsedSec = ((SystemClock.elapsedRealtime() - callConnectedElapsedMs) / 1_000L)
                        .coerceAtLeast(0L)
                    val hours = elapsedSec / 3_600L
                    val mins = (elapsedSec % 3_600L) / 60L
                    val secs = elapsedSec % 60L
                    binding.videoCallTimer.text = if (hours > 0L) {
                        String.format(Locale.US, "%d:%02d:%02d", hours, mins, secs)
                    } else {
                        String.format(Locale.US, "%02d:%02d", mins, secs)
                    }
                    delay(1_000L)
                }
            }
        }

        private fun refreshDuplexHint() {
            if (closed) return
            val call = duplexCall
            if (call == null || callConnectedElapsedMs == 0L || visionUpgradeJob?.isActive == true) {
                binding.videoCallDuplexHint.setText(
                    if (visionUpgradeJob?.isActive == true) R.string.omni_wechat_starting_vision else R.string.omni_vc_hint_connecting,
                )
                binding.videoCallDuplexHint.setTextColor(COLOR_HINT_DEFAULT)
                bindStartIcon(binding.videoCallDuplexHint, R.drawable.ic_vc_duplex_arrows, COLOR_HINT_DEFAULT)
                return
            }
            if (call.micMuted.get()) {
                binding.videoCallDuplexHint.setText(R.string.omni_vc_hint_mic_muted)
                binding.videoCallDuplexHint.setTextColor(COLOR_HINT_AMBER)
                bindStartIcon(binding.videoCallDuplexHint, R.drawable.ic_mic_off, COLOR_HINT_AMBER)
                return
            }
            if (bargeInHint.isVisible()) {
                binding.videoCallDuplexHint.setText(R.string.omni_vc_hint_barge_in)
                binding.videoCallDuplexHint.setTextColor(COLOR_HINT_AMBER)
                bindStartIcon(binding.videoCallDuplexHint, R.drawable.ic_vc_bolt, COLOR_HINT_AMBER)
                return
            }
            if (aiCurrentlySpeaking) {
                binding.videoCallDuplexHint.setText(R.string.omni_vc_hint_ai_speaking)
                binding.videoCallDuplexHint.setTextColor(COLOR_HINT_EMERALD)
                bindStartIcon(binding.videoCallDuplexHint, R.drawable.ic_vc_duplex_arrows, COLOR_HINT_EMERALD)
            } else {
                binding.videoCallDuplexHint.setText(
                    if (cameraActive) R.string.omni_vc_hint_listening else R.string.omni_vc_hint_listening_voice,
                )
                binding.videoCallDuplexHint.setTextColor(COLOR_HINT_DEFAULT)
                bindStartIcon(binding.videoCallDuplexHint, R.drawable.ic_vc_duplex_arrows, COLOR_HINT_DEFAULT)
            }
        }

        private fun showListeningSubtitle() {
            binding.videoCallSubtitleText.setText(
                if (cameraActive) {
                    R.string.omni_vc_subtitle_listening_video
                } else {
                    R.string.omni_vc_subtitle_listening_voice
                },
            )
            binding.videoCallSubtitleText.setTextColor(COLOR_SUBTITLE_LISTENING)
            bindStartIcon(binding.videoCallSubtitleText, R.drawable.ic_mic, COLOR_SUBTITLE_LISTENING)
        }

        private fun showToolCard(
            text: String,
            textColor: Int,
            @DrawableRes iconRes: Int,
            autoHideDelayMs: Long?,
        ) {
            toolCardHideJob?.cancel()
            binding.videoCallToolCard.text = text
            binding.videoCallToolCard.setTextColor(textColor)
            bindStartIcon(binding.videoCallToolCard, iconRes, textColor)
            binding.videoCallToolCard.alpha = 1f
            binding.videoCallToolCard.isVisible = true
            if (autoHideDelayMs != null) {
                toolCardHideJob = activity.lifecycleScope.launch {
                    delay(autoHideDelayMs)
                    if (!closed) {
                        binding.videoCallToolCard.isVisible = false
                    }
                }
            }
        }

        private fun pulseVisionBadge() {
            if (!animationsEnabled()) return
            binding.videoCallVisionBadge.animate().cancel()
            binding.videoCallVisionBadge.alpha = 0.80f
            binding.videoCallVisionBadge.scaleX = 1.035f
            binding.videoCallVisionBadge.scaleY = 1.035f
            binding.videoCallVisionBadge.animate()
                .alpha(1f)
                .scaleX(1f)
                .scaleY(1f)
                .setDuration(180L)
                .start()
        }

        suspend fun runSession() {
            var foregroundServiceMs = 0L
            if (screenShareConsent == null) {
                val startedAt = SystemClock.elapsedRealtime()
                foregroundServiceRequested = true
                val started = kotlinx.coroutines.suspendCancellableCoroutine<Result<Boolean>> { continuation ->
                    OmniScreenShareService.startAndAwaitForeground(
                        activity, shareScreen = false, onStopped = { close() },
                    ) { result ->
                        if (continuation.isActive) continuation.resumeWith(Result.success(result))
                    }
                }
                foregroundServiceMs = SystemClock.elapsedRealtime() - startedAt
                canUseBackgroundAudio = started.getOrDefault(false)
                updateFloating()
            }
            var visionPath = if (startWithCameraOn || isSharing) withContext(Dispatchers.IO) {
                resolveVisionPath()
            } else ""
            if (screenShareConsent != null) {
                check(visionPath.isNotEmpty()) { activity.getString(R.string.omni_vc_no_vision_toast) }
                val startedAt = SystemClock.elapsedRealtime()
                canUseBackgroundAudio = kotlinx.coroutines.suspendCancellableCoroutine<Boolean> { continuation ->
                    checkNotNull(screenShare).start(android.app.Activity.RESULT_OK, screenShareConsent) { result ->
                        if (continuation.isActive) continuation.resumeWith(result)
                    }
                }
                foregroundServiceMs = SystemClock.elapsedRealtime() - startedAt
                updateFloating()
            }
            if (startWithCameraOn) {
                if (visionPath.isEmpty()) {
                    setCameraActive(false)
                    Toast.makeText(activity, R.string.omni_vc_no_vision_toast, Toast.LENGTH_SHORT).show()
                } else if (!hasCameraPermission()) {
                    showCameraPermissionHint()
                    visionPath = ""
                }
            }

            if (!closed) runCall(visionPath, foregroundServiceMs)
        }

        private suspend fun runCall(visionPath: String, foregroundServiceMs: Long) {
            lateinit var call: OmniVoiceSession.DuplexCall
            call = OmniVoiceSession.DuplexCall(
                enableVision = visionPath.isNotEmpty(),
                firstTurnId = nextTurnId,
                toolBridge = toolBridge,
                forceScreenShareFrames = screenShare != null,
                initialUseMediaAudio = ModelPrefsStore.getDuplexMediaAudioEnabled(activity.applicationContext),
                bargeInSensitivity = ModelPrefsStore.getDuplexBargeInSensitivity(activity.applicationContext),
                frameProvider = {
                    if (!closed && screenShare != null) {
                        screenShare.captureLatestRgb()
                    } else if (!closed && cameraActive && hasCameraPermission()) {
                        cameraEngine.captureRgb448()
                    } else {
                        null
                    }
                },
                adaptiveVisionPending = if (screenShareConsent == null) cameraEngine::hasSubmissionSlot else null,
                forceAdaptiveFrame = if (screenShareConsent == null) cameraEngine::forceNextFrame else null,
                quickFrameProvider = if (screenShareConsent == null) {
                    { if (!closed && cameraActive) cameraEngine.captureRgb448(forQuickPrompt = true) else null }
                } else null,
                recentFrameProvider = {
                    if (!closed && cameraActive) cameraEngine.recentRgb() else null
                },
                onInitStage = { stage ->
                    if (!closed) {
                        refreshDuplexHint()
                        binding.videoCallSubtitleText.setText(
                            if (stage == R.string.omni_vc_connect_audio) R.string.omni_vc_hint_connecting
                            else R.string.omni_vc_connect_loading,
                        )
                    }
                },
                onConnecting = { updateFloating() },
                onQuickPromptRejected = { requestId, cameraMissing ->
                    if (requestId == pendingQuickToolGen) clearPendingQuickTool()
                    if (requestId == quickToolPromptGen) showQuickPromptError(cameraMissing)
                },
                onPerfStats = { stats, underruns -> perfSnapshots.add(stats to underruns) },
                onListening = { _ ->
                    if (!closed && call.active.get()) {
                        if (duplexCall == null) {
                            duplexCall = call
                            visionLoaded = visionPath.isNotEmpty()
                            if (inBackground) cameraBeforeBackground = visionLoaded && screenShare == null
                            setCameraActive(!inBackground && screenShare == null && visionLoaded && hasCameraPermission())
                        }
                        val newlyConnected = callConnectedElapsedMs == 0L
                        ensureCallTimerStarted()
                        val wasSpeaking = aiCurrentlySpeaking
                        aiCurrentlySpeaking = false
                        refreshDuplexHint()
                        updateFloating()
                        if (newlyConnected) {
                            binding.videoCallSubtitleText.setText(R.string.omni_vc_connected)
                            subtitleResetJob = activity.lifecycleScope.launch {
                                delay(2_400L)
                                if (!closed && !aiCurrentlySpeaking) showListeningSubtitle()
                            }
                        } else if (wasSpeaking) {
                            subtitleResetJob?.cancel()
                            subtitleResetJob = activity.lifecycleScope.launch {
                                delay(2_400L)
                                if (!closed && !aiCurrentlySpeaking) {
                                    showListeningSubtitle()
                                }
                            }
                        } else if (subtitleResetJob?.isActive != true) {
                            showListeningSubtitle()
                        }
                    }
                },
                onSpeaking = { turn, _ ->
                    if (!closed) {
                        transcriptHistory.updatePartial(turn)
                        ensureCallTimerStarted()
                        subtitleResetJob?.cancel()
                        aiCurrentlySpeaking = true
                        refreshDuplexHint()
                        val trimmed = turn.reply.trim()
                        val visibleWindow = if (trimmed.length > MAX_SUBTITLE_CHARS) {
                            "…" + trimmed.takeLast(MAX_SUBTITLE_CHARS - 1)
                        } else {
                            trimmed.ifEmpty { "…" }
                        }
                        binding.videoCallSubtitleText.text =
                            activity.getString(R.string.omni_vc_subtitle_speaking, visibleWindow)
                        binding.videoCallSubtitleText.setTextColor(COLOR_SUBTITLE_SPEAKING)
                        bindStartIcon(
                            binding.videoCallSubtitleText,
                            R.drawable.ic_vc_speaker,
                            COLOR_SUBTITLE_SPEAKING,
                        )
                        subtitle = visibleWindow
                        updateFloating()
                    }
                },
                onBargeIn = {
                    if (!closed) {
                        subtitleResetJob?.cancel()
                        aiCurrentlySpeaking = false
                        bargeInHint.show()
                        binding.videoCallDuplexWaveform.triggerBargeInFlash()
                        refreshDuplexHint()
                        subtitle = null
                        updateFloating()
                        showListeningSubtitle()
                    }
                },
                onTranscriptTurn = ::commitTurn,
                onToolRunning = { toolName ->
                    if (!closed) {
                        showToolCard(
                            text = activity.getString(R.string.omni_vc_tool_running, toolName),
                            textColor = COLOR_TOOL_RUNNING_TEXT,
                            iconRes = R.drawable.ic_vc_running,
                            autoHideDelayMs = null,
                        )
                    }
                },
                onTranscriptTool = { turnId, outcome ->
                    recordToolOutcome(turnId, outcome)
                    if (!closed) {
                        refreshDockControls()
                        showToolConfirmation(outcome)
                    }
                },
                onAudioLevels = { micLevel, aiLevel, userSpeaking, aiSpeaking ->
                    if (!closed) {
                        cameraEngine.setIdleListening(!userSpeaking && !aiSpeaking)
                        val muted = duplexCall?.micMuted?.get() == true
                        binding.videoCallDuplexWaveform.updateLevels(
                            micLevel = micLevel,
                            aiLevel = aiLevel,
                            userSpeaking = userSpeaking,
                            aiSpeaking = aiSpeaking,
                            micMuted = muted,
                        )
                        if (!cameraActive && animationsEnabled()) {
                            val energy = maxOf(if (muted) 0f else micLevel, aiLevel).coerceIn(0f, 1f)
                            val outerScale = 1f + 0.30f * energy
                            val innerScale = 1f + 0.17f * energy
                            binding.videoCallVoiceOuterRing.scaleX = outerScale
                            binding.videoCallVoiceOuterRing.scaleY = outerScale
                            binding.videoCallVoiceInnerRing.scaleX = innerScale
                            binding.videoCallVoiceInnerRing.scaleY = innerScale
                        }
                    }
                },
                onVisionCostMs = { costMs ->
                    if (!closed && cameraActive && screenShare == null) {
                        cameraEngine.recordVisionCostMs(costMs)
                    }
                },
                onVisionFrameSynced = { frameSeq, encodeMs, _ ->
                    if (!closed && cameraActive && frameSeq > 0L) {
                        binding.videoCallVisionBadge.text = if (encodeMs > 0) {
                            activity.getString(R.string.omni_vc_vision_synced_ms, frameSeq, encodeMs)
                        } else {
                            activity.getString(R.string.omni_vc_vision_synced_seq, frameSeq)
                        }
                        pulseVisionBadge()
                    }
                },
                onCallEnded = {
                    publishRecap()
                    if (activeCallUi !== this) onTranscriptFinished()
                },
                onBackfillStateChanged = { onSessionStateChanged() },
                onUserTurnTranscribed = { turnId, transcript ->
                    recap.patchTurnUserText(turnId.toInt(), transcript)
                    val updatedSession = publishedRecapMode?.let { mode ->
                        recap.buildSession(mode, publishedRecapDurationMs, startedAt)
                    }
                    onUserTurnTranscribed("$callSessionId:$turnId", transcript, callSessionId, updatedSession)
                },
                onUserTurnBackfillFallback = { turnId, durationMs ->
                    onUserTurnBackfillFallback(
                        "$callSessionId:$turnId",
                        activity.getString(R.string.omni_call_turn_voice_message, durationMs / 1_000.0),
                    )
                },
            )
            session.runDuplexCall(
                context = activity.applicationContext,
                model = model,
                call = call,
                visionPath = visionPath,
                foregroundServiceMs = foregroundServiceMs,
                onPlaybackError = {
                    if (!closed) {
                        Toast.makeText(
                            activity,
                            R.string.omni_voice_playback_error,
                            Toast.LENGTH_SHORT,
                        ).show()
                    }
                },
            )
        }

        private fun commitTurn(turn: OmniVoiceSession.DuplexTranscriptTurn) {
            if (!transcriptHistory.markCommitted(turn.id)) return
            nextTurnId = maxOf(nextTurnId, turn.id + 1)
            recap.recordTurn(DuplexRecapTurn(turn.id.toInt(), turn.explicitUserText.takeIf(String::isNotBlank),
                turn.userSpeechDurationMs,
                turn.reply, emptyList(), turn.interrupted))
            val bubble = resolveDuplexTurnChatBubble(
                turn = turn,
                transcribingPlaceholder = activity.getString(R.string.omni_call_turn_transcribing),
            )
            if (bubble.userText.isNotBlank() || turn.reply.isNotBlank()) {
                val turnKey = if (bubble.expectBackfill) "$callSessionId:${turn.id}" else null
                onSpokenReply(bubble.userText, turn.reply, turnKey)
            }
            if (!closed) completePendingQuickToolIfNeeded(turn)
        }

        fun showFatalError(error: Throwable) {
            if (closed) return
            bargeInHint.clear()
            cameraEngine.release()
            duplexCall = null
            timerJob?.cancel()
            subtitleResetJob?.cancel()
            setCameraActive(false)
            canUseBackgroundAudio = false
            updateFloating()
            binding.videoCallDuplexHint.isVisible = false
            setLiveDotColor(COLOR_ICON_MUTED)
            val reason = ChatStreamErrorFormatter.formatFailureDetail(activity, error, R.string.omni_voice_error)
            binding.videoCallSubtitleText.text = reason
            binding.videoCallSubtitleText.setTextColor(COLOR_HINT_AMBER)
            bindStartIcon(binding.videoCallSubtitleText, R.drawable.ic_mic_off, COLOR_HINT_AMBER)
            fatalDialog = AlertDialog.Builder(activity)
                .setTitle(R.string.omni_vc_connect_failed)
                .setMessage(reason)
                .setPositiveButton(R.string.omni_vc_retry) { _, _ ->
                    close()
                    onReleased {
                        if (screenShareConsent != null) onRetryScreenShare()
                        else this@OmniVideoCallController.show(
                            model, preferFrontCamera = preferFrontCamera, startWithCameraOn = startWithCameraOn,
                        )
                    }
                }
                .setNegativeButton(R.string.omni_vc_btn_hangup) { _, _ -> close() }
                .setOnCancelListener { close() }
                .show()
        }

        fun close(finishedRunning: Boolean = false) {
            teardown(finishedRunning)
            runCatchingNonCancellation {
                if (dialog.isShowing) dialog.dismiss()
            }
        }

        private fun animationsEnabled(): Boolean =
            Build.VERSION.SDK_INT < Build.VERSION_CODES.O || ValueAnimator.areAnimatorsEnabled()

        private fun teardown(finishedRunning: Boolean = false) {
            if (closed) return
            closed = true
            bargeInHint.clear()
            endedElapsed = SystemClock.elapsedRealtime()
            floating.destroy()
            screenShare?.release()
            if (foregroundServiceRequested) OmniScreenShareService.stop(activity)
            hardware.release()
            fatalDialog?.dismiss()
            fatalDialog = null
            if (activeCallUi === this) {
                activeCallUi = null
            }
            timerJob?.cancel()
            timerJob = null
            toolCardHideJob?.cancel()
            toolCardHideJob = null
            subtitleResetJob?.cancel()
            subtitleResetJob = null
            duplexCall?.active?.set(false)
            transcriptHistory.pendingReply?.let(::commitTurn)
            duplexCall = null
            visionUpgradeJob?.cancel()
            cameraEngine.release()
            if (!finishedRunning && callConnectedElapsedMs == 0L) worker?.cancel()
            if (worker == null) publishRecap()
            onSessionStateChanged()
            if (worker == null) onTranscriptFinished()
        }
    }

    /**
     * Full-screen Camera2 preview (`720p` / `1280×960` center-cropped) + 1 Hz `448 px` RGB sampler
     * for live full-duplex video calls.
     */
    private data class CapturedRgb(val image: OmniDuplexImage.RawRgb, val generation: Long, val capturedAtMs: Long)

    private inner class FullscreenDuplexCamera(
        private val preview: TextureView,
        private val preferFront: Boolean,
        private val onFlipAvailabilityChanged: (Boolean) -> Unit,
        private val onPreviewClosed: () -> Unit,
    ) : TextureView.SurfaceTextureListener, DisplayManager.DisplayListener {
        private val cameraManager = activity.getSystemService(CameraManager::class.java)
        private val displayManager = activity.getSystemService(DisplayManager::class.java)
        private val mainHandler = Handler(Looper.getMainLooper())
        private var workerThread: HandlerThread? = null
        private var cameraHandler: Handler? = null
        private var camera: CameraDevice? = null
        private var captureSession: CameraCaptureSession? = null
        private var previewRequest: CaptureRequest.Builder? = null
        val isFront: Boolean get() = cameraId != null && cameraId == frontId

        fun hasRearFlash(): Boolean = !isFront && runCatchingNonCancellation {
            cameraId?.let { cameraManager?.getCameraCharacteristics(it)?.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) }
        }.getOrNull() == true

        fun applyTorch(enabled: Boolean): Boolean {
            val configured = captureSession ?: return false
            val request = previewRequest ?: return false
            if (!hasRearFlash()) return false
            request.set(CaptureRequest.FLASH_MODE, if (enabled) CaptureRequest.FLASH_MODE_TORCH else CaptureRequest.FLASH_MODE_OFF)
            configured.setRepeatingRequest(request.build(), null, cameraHandler)
            return true
        }
        private var surface: Surface? = null
        private var previewSize: Size? = null
        private var sensorOrientation = 0
        private var transformRotation = -1
        private var generation = 0
        private val camGen = AtomicLong(0L)
        private var frontId: String? = null
        private var backId: String? = null
        private var cameraId: String? = null
        private var availabilityRegistered = false
        private val reopenRunnable = Runnable { attemptCameraReopen() }
        private val cameraRecovery = CameraRecoveryState(
            schedule = { delayMs -> mainHandler.postDelayed(reopenRunnable, delayMs) },
            cancel = { mainHandler.removeCallbacks(reopenRunnable) },
        )
        private val cameraAvailabilityCallback = object : CameraManager.AvailabilityCallback() {
            override fun onCameraUnavailable(unavailableId: String) {
                if (released || !started) return
                cameraRecovery.onCameraUnavailable(
                    isActiveCamera = cameraId != null && cameraId == unavailableId,
                    hasOpenCamera = camera != null,
                )
            }

            override fun onCameraAvailable(availableId: String) {
                if (released || !started) return
                val delayMs = cameraRecovery.onCameraAvailable(
                    isActiveCamera = cameraId != null && cameraId == availableId,
                    hasOpenCamera = camera != null,
                )
                if (delayMs != null) {
                    Log.i(TAG, "Camera $availableId became available again; scheduling preview reopen in ${delayMs}ms")
                }
            }
        }
        private val fpsGate = CameraAdaptiveFpsGate.forLiveVideo()
        private val submissionSlot = CameraCaptureSlot()
        private var readyFrame: CapturedRgb? = null
        private var frameRequest = 0L
        @Volatile private var analysisStream: AnalysisStream? = null
        @Volatile private var frameView: CameraFrameView? = null

        fun hasSubmissionSlot(): Boolean = submissionSlot.canClaim(null)

        fun setIdleListening(idle: Boolean) = fpsGate.setIdleListening(idle)

        fun recordVisionCostMs(costMs: Long) = fpsGate.recordVisionCostMs(costMs)

        fun forceNextFrame() = synchronized(fpsGate) {
            if (submissionSlot.clearRoutineSlot()) {
                frameRequest++
                fpsGate.forceNextFrame()
            }
        }

        @Volatile private var lastCapture: CapturedRgb? = null
        @Volatile private var previewReady = false
        @Volatile private var started = false
        @Volatile private var released = false

        init {
            preview.surfaceTextureListener = this
        }

        fun start() {
            if (released || started) return
            started = true
            camGen.incrementAndGet()
            lastCapture = null
            if (workerThread == null) {
                val thread = HandlerThread("omni-video-call-cam").apply { start() }
                workerThread = thread
                cameraHandler = Handler(thread.looper)
            }
            if (cameraId == null) {
                runCatchingNonCancellation {
                    val ids = cameraManager?.cameraIdList.orEmpty()
                    for (id in ids) {
                        val facing = cameraManager?.getCameraCharacteristics(id)
                            ?.get(CameraCharacteristics.LENS_FACING)
                        when (facing) {
                            CameraCharacteristics.LENS_FACING_FRONT -> if (frontId == null) frontId = id
                            CameraCharacteristics.LENS_FACING_BACK -> if (backId == null) backId = id
                        }
                    }
                    cameraId = if (preferFront) {
                        frontId ?: backId ?: ids.firstOrNull()
                    } else {
                        backId ?: frontId ?: ids.firstOrNull()
                    }
                }.onFailure { e ->
                    Log.w(TAG, "Unable to enumerate cameras for video call", e)
                }
            }
            onFlipAvailabilityChanged(frontId != null && backId != null)
            cameraRecovery.reset()
            if (!availabilityRegistered) {
                runCatchingNonCancellation {
                    cameraManager?.registerAvailabilityCallback(cameraAvailabilityCallback, mainHandler)
                    availabilityRegistered = true
                }
            }
            displayManager?.registerDisplayListener(this, mainHandler)
            preview.surfaceTexture?.let(::openCamera)
        }

        fun flip() {
            if (released || !started) return
            val next = if (cameraId == frontId) backId else frontId
            if (next != null && next != cameraId) {
                cameraId = next
                cameraRecovery.reset()
                camGen.incrementAndGet()
                lastCapture = null
                preview.surfaceTexture?.let(::openCamera)
            }
        }

        fun stop() {
            if (!started) return
            started = false
            cameraRecovery.reset()
            if (availabilityRegistered) {
                availabilityRegistered = false
                runCatchingNonCancellation {
                    cameraManager?.unregisterAvailabilityCallback(cameraAvailabilityCallback)
                }
            }
            camGen.incrementAndGet()
            lastCapture = null
            closePreview()
            runCatchingNonCancellation { displayManager?.unregisterDisplayListener(this) }
        }

        fun release() {
            if (released) return
            released = true
            camGen.incrementAndGet()
            cameraRecovery.reset()
            if (availabilityRegistered) {
                availabilityRegistered = false
                runCatchingNonCancellation {
                    cameraManager?.unregisterAvailabilityCallback(cameraAvailabilityCallback)
                }
            }
            stop()
            preview.surfaceTextureListener = null
            workerThread?.quitSafely()
            workerThread = null
            cameraHandler = null
        }

        fun recentRgb(): OmniDuplexImage.RawRgb? {
            if (released || !started || !previewReady) return null
            val frame = lastCapture ?: return null
            return frame.image.takeIf {
                frame.generation == camGen.get() &&
                    SystemClock.elapsedRealtime() - frame.capturedAtMs in 0L until RECENT_FRAME_REUSE_MS
            }
        }

        suspend fun captureRgb448(forQuickPrompt: Boolean = false): OmniDuplexImage.RawRgb? {
            val captureGen = camGen.get()
            fun isCurrent() = !released && started && camGen.get() == captureGen
            val reservation = if (forQuickPrompt) {
                synchronized(fpsGate) {
                    if (!isCurrent()) return null
                    val owner = submissionSlot.reserveForced() ?: return null
                    frameRequest++
                    fpsGate.forceNextFrame()
                    owner
                }
            } else null

            try {
                if (reservation != null) {
                    val ready = withTimeoutOrNull(FORCED_CAPTURE_TIMEOUT_MS) {
                        while (isCurrent() && !submissionSlot.canClaim(reservation)) delay(16L)
                        isCurrent()
                    }
                    if (ready != true) return null
                }
                return synchronized(fpsGate) {
                    if (!isCurrent() || !submissionSlot.claim(reservation)) return@synchronized null
                    try {
                        val frame = readyFrame
                        readyFrame = null
                        if (frame?.generation != captureGen) return@synchronized null
                        lastCapture = frame
                        frame.image
                    } finally {
                        submissionSlot.finishCapture()
                    }
                }
            } finally {
                if (reservation != null) synchronized(fpsGate) {
                    if (isCurrent()) frameRequest++
                    submissionSlot.releaseForced(reservation)
                }
            }
        }

        private fun closePreview() {
            generation++
            synchronized(fpsGate) {
                camGen.incrementAndGet()
                readyFrame = null
                lastCapture = null
                frameView = null
                fpsGate.reset()
                submissionSlot.reset()
            }
            previewReady = false
            previewRequest = null
            val hadCaptureSession = captureSession != null
            runCatchingNonCancellation { captureSession?.close() }
            captureSession = null
            cameraRecovery.onOwnDeviceClosed()
            runCatchingNonCancellation { camera?.close() }
            camera = null
            closeAnalysisStream()
            runCatchingNonCancellation { surface?.release() }
            surface = null
            if (hadCaptureSession) onPreviewClosed()
        }

        private fun closeAnalysisStream() {
            val stream = analysisStream ?: return
            analysisStream = null
            // Close on the listener's handler after any borrowed planes have been consumed.
            stream.handler.post { stream.reader?.close() }
        }

        override fun onSurfaceTextureAvailable(texture: SurfaceTexture, width: Int, height: Int) {
            if (started && !released) openCamera(texture)
        }

        override fun onSurfaceTextureSizeChanged(texture: SurfaceTexture, width: Int, height: Int) {
            updateTransform()
        }

        override fun onSurfaceTextureDestroyed(texture: SurfaceTexture): Boolean {
            closePreview()
            return true
        }

        override fun onSurfaceTextureUpdated(texture: SurfaceTexture) {
            if (released || !started || captureSession == null) return
            previewReady = true
            val stream = analysisStream ?: return
            val source = surface ?: return
            val size = previewSize ?: return
            stream.requestFallback(source, size, sensorOrientation % 180 != 0)
        }

        private inner class AnalysisStream(
            val handler: Handler,
            val reader: ImageReader?,
            private val captureGen: Long,
        ) {
            private val luma = ByteArray(fpsGate.thumbnailSize * fpsGate.thumbnailSize)
            private var lastSampleMs = -SAMPLE_INTERVAL_MS
            @Volatile private var lastReaderFrameMs = SystemClock.elapsedRealtime()
            // Fallback requests originate on Main and complete on the camera handler.
            private var lastFallbackMs = -FALLBACK_INTERVAL_MS
            private val copyPending = AtomicBoolean(false)

            private fun isCurrent(): Boolean = analysisStream === this && camGen.get() == captureGen

            fun onImageAvailable(source: ImageReader) {
                if (!isCurrent()) {
                    runCatchingNonCancellation { source.acquireLatestImage()?.close() }
                    return
                }
                val now = SystemClock.elapsedRealtime()
                val request = synchronized(fpsGate) {
                    frameRequest.takeIf { fpsGate.isSampleDue(now - lastSampleMs, SAMPLE_INTERVAL_MS) }
                }
                val image = source.acquireLatestImage() ?: return
                try {
                    if (request == null) return
                    val view = frameView ?: return
                    val crop = view.cropImage(image)
                    val yuv = CameraYuvFrame(image)
                    crop.sampleLuma(luma, fpsGate.thumbnailSize, yuv::luma)
                    lastReaderFrameMs = now
                    sample(view, crop, now, request, yuv::rgb)
                } catch (e: RuntimeException) {
                    Log.w(TAG, "Could not sample camera analysis frame", e)
                } finally {
                    image.close()
                }
            }

            fun requestFallback(surface: Surface, previewSize: Size, sensorSwapsAxes: Boolean) {
                val now = SystemClock.elapsedRealtime()
                if (!needsFallback(now) || !fpsGate.isSampleDue(now - lastFallbackMs, FALLBACK_INTERVAL_MS) ||
                    !copyPending.compareAndSet(false, true)
                ) return
                lastFallbackMs = now
                val size = if (sensorSwapsAxes) liveCameraSize(previewSize.height, previewSize.width)
                    else liveCameraSize(previewSize.width, previewSize.height)
                if (!handler.post { copyPreview(surface, size) }) copyPending.set(false)
            }

            private fun needsFallback(now: Long): Boolean =
                reader == null || now - lastReaderFrameMs >= READER_STARTUP_GRACE_MS

            private fun copyPreview(surface: Surface, size: ScreenCaptureSize) {
                if (!isCurrent() || !needsFallback(SystemClock.elapsedRealtime())) {
                    copyPending.set(false)
                    return
                }
                val request = synchronized(fpsGate) { frameRequest }
                val bitmap = Bitmap.createBitmap(size.width, size.height, Bitmap.Config.ARGB_8888)
                try {
                    PixelCopy.request(surface, bitmap, { result ->
                        try {
                            val now = SystemClock.elapsedRealtime()
                            val view = frameView
                            if (result == PixelCopy.SUCCESS && isCurrent() && needsFallback(now) && view != null) {
                                val crop = view.cropPreviewCopy(size.width, size.height)
                                val pixels = IntArray(size.width * size.height)
                                bitmap.getPixels(pixels, 0, size.width, 0, 0, size.width, size.height)
                                fun rgb(x: Int, y: Int) = pixels[y * size.width + x]
                                crop.sampleLuma(luma, fpsGate.thumbnailSize) { x, y ->
                                    val rgb = rgb(x, y)
                                    (77 * ((rgb ushr 16) and 0xff) + 150 * ((rgb ushr 8) and 0xff) +
                                        29 * (rgb and 0xff)) ushr 8
                                }
                                sample(view, crop, now, request, ::rgb)
                            }
                        } finally {
                            bitmap.recycle()
                            copyPending.set(false)
                        }
                    }, handler)
                } catch (_: IllegalArgumentException) {
                    // The preview surface can be destroyed while PixelCopy is starting.
                    bitmap.recycle()
                    copyPending.set(false)
                }
            }

            private fun sample(
                view: CameraFrameView,
                crop: CameraFrameCrop,
                now: Long,
                request: Long,
                rgb: RgbPixelReader,
            ) {
                synchronized(fpsGate) {
                    if (!isCurrent() || frameView != view || request != frameRequest) return
                    lastSampleMs = now
                    if (!fpsGate.shouldSubmitFrame(luma, now, OmniWarmSessions.thermalLevel)) return
                }
                val frame = CapturedRgb(crop.packRgb(rgb), captureGen, now)
                synchronized(fpsGate) {
                    if (isCurrent() && request == frameRequest) {
                        readyFrame = frame
                        submissionSlot.frameReady()
                    }
                }
            }
        }

        override fun onDisplayAdded(displayId: Int) = Unit
        override fun onDisplayRemoved(displayId: Int) = Unit
        override fun onDisplayChanged(displayId: Int) {
            if (preview.display?.displayId == displayId && preview.display?.rotation != transformRotation) {
                updateTransform()
            }
        }

        private fun scheduleCameraReopen(reason: String) {
            if (released || !started) return
            val delayMs = cameraRecovery.scheduleReopen()
            if (delayMs == null) {
                Log.w(TAG, "Camera recovery exhausted ($reason after ${cameraRecovery.reopenAttempts} attempts)")
                return
            }
            val nextAttempt = cameraRecovery.reopenAttempts + 1
            Log.w(TAG, "Camera interrupted ($reason); scheduling reopen attempt #$nextAttempt in ${delayMs}ms")
        }

        private fun attemptCameraReopen() {
            if (released || !started || camera != null) return
            if (cameraRecovery.isExhausted) {
                cameraRecovery.onExhausted()
                return
            }
            val texture = preview.surfaceTexture ?: return
            if (cameraRecovery.beginAttempt(hasOpenCamera = false) == null) return
            openCamera(texture)
        }

        @SuppressLint("MissingPermission")
        private fun openCamera(texture: SurfaceTexture) {
            val id = cameraId ?: return
            val manager = cameraManager ?: return
            if (released || !started) return
            if (ContextCompat.checkSelfPermission(activity, Manifest.permission.CAMERA) !=
                PackageManager.PERMISSION_GRANTED
            ) {
                return
            }
            cameraRecovery.onOpenStarting()
            closePreview()
            val opening = generation
            try {
                val characteristics = manager.getCameraCharacteristics(id)
                sensorOrientation = characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
                val map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: return
                val sizes = map.getOutputSizes(SurfaceTexture::class.java)
                if (sizes.isNullOrEmpty()) return
                val size = chooseBestPreviewSize(sizes)
                val yuvSizes = map.getOutputSizes(ImageFormat.YUV_420_888)
                val analysisSize = chooseAnalysisSize(yuvSizes.orEmpty())
                previewSize = size
                updateTransform()
                texture.setDefaultBufferSize(size.width, size.height)
                val target = Surface(texture).also { surface = it }
                manager.openCamera(id, object : CameraDevice.StateCallback() {
                    override fun onOpened(device: CameraDevice) {
                        if (opening != generation || released || !started) {
                            cameraRecovery.onOwnDeviceClosed()
                            device.close()
                            return
                        }
                        cameraRecovery.onOpened()
                        camera = device
                        startPreview(device, target, opening, analysisSize)
                    }

                    override fun onDisconnected(device: CameraDevice) {
                        cameraRecovery.onOwnDeviceClosed()
                        device.close()
                        if (opening == generation) {
                            closePreview()
                            scheduleCameraReopen("disconnected")
                        }
                    }

                    override fun onError(device: CameraDevice, error: Int) {
                        cameraRecovery.onOwnDeviceClosed()
                        device.close()
                        if (opening == generation) {
                            closePreview()
                            scheduleCameraReopen("error=$error")
                        }
                    }
                }, mainHandler)
            } catch (e: Exception) {
                Log.w(TAG, "Failed to open full-screen video call camera", e)
                closePreview()
                scheduleCameraReopen("open_exception")
            }
        }

        private fun chooseBestPreviewSize(sizes: Array<Size>): Size {
            val viewW = preview.width.takeIf { it > 0 } ?: activity.resources.displayMetrics.widthPixels
            val viewH = preview.height.takeIf { it > 0 } ?: activity.resources.displayMetrics.heightPixels
            val targetRatio = maxOf(viewW, viewH).toFloat() / minOf(viewW, viewH).coerceAtLeast(1).toFloat()

            val candidates = sizes.filter { s ->
                val area = s.width.toLong() * s.height.toLong()
                area in MIN_HD_PREVIEW_PIXELS..MAX_PREVIEW_PIXELS
            }
            if (candidates.isNotEmpty()) {
                return candidates.minBy { s ->
                    val ratio = maxOf(s.width, s.height).toFloat() / minOf(s.width, s.height).coerceAtLeast(1).toFloat()
                    val ratioPenalty = abs(ratio - targetRatio)
                    // Favor close aspect ratio while preferring crisp 720p / 1280x960 resolution
                    ratioPenalty * 1_000_000.0 - (s.width.toDouble() * s.height.toDouble()) * 0.25
                }
            }
            return sizes.filter { it.width.toLong() * it.height.toLong() <= MAX_PREVIEW_PIXELS }
                .maxByOrNull { it.width.toLong() * it.height.toLong() }
                ?: sizes.minBy { it.width.toLong() * it.height.toLong() }
        }

        private fun chooseAnalysisSize(sizes: Array<out Size>): Size? {
            val byArea = compareBy<Size> { it.width.toLong() * it.height }
            return sizes.filter {
                minOf(it.width, it.height) >= OMNI_LIVE_FRAME_MAX_EDGE &&
                    it.width.toLong() * it.height <= MAX_PREVIEW_PIXELS
            }.minWithOrNull(byArea) ?: sizes.filter {
                it.width.toLong() * it.height <= 640L * 480L
            }.maxWithOrNull(byArea)
        }

        @Suppress("DEPRECATION")
        private fun startPreview(device: CameraDevice, target: Surface, opening: Int, analysisSize: Size?) {
            val handler = cameraHandler ?: return
            val reader = analysisSize?.let { size ->
                runCatchingNonCancellation {
                    ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, ANALYSIS_READER_MAX_IMAGES)
                }.getOrNull()
            }
            val stream = AnalysisStream(handler, reader, camGen.get())
            analysisStream = stream

            fun retryPreviewOnly() {
                if (opening != generation || analysisStream !== stream) return
                closeAnalysisStream()
                if (reader != null) startPreview(device, target, opening, analysisSize = null)
                else closePreview()
            }

            try {
                reader?.setOnImageAvailableListener(stream::onImageAvailable, handler)
                val outputs = listOfNotNull(target, reader?.surface)
                device.createCaptureSession(outputs, object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(configured: CameraCaptureSession) {
                        if (opening != generation || analysisStream !== stream || released || !started) {
                            configured.close()
                            return
                        }
                        try {
                            val request = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                                .apply { outputs.forEach(::addTarget) }
                            configured.setRepeatingRequest(request.build(), null, handler)
                            captureSession = configured
                            previewRequest = request
                            onFlipAvailabilityChanged(frontId != null && backId != null)
                        } catch (_: Exception) {
                            configured.close()
                            retryPreviewOnly()
                        }
                    }

                    override fun onConfigureFailed(configured: CameraCaptureSession) {
                        configured.close()
                        retryPreviewOnly()
                    }
                }, mainHandler)
            } catch (e: Exception) {
                Log.w(TAG, "Failed to configure full-screen video call camera session", e)
                retryPreviewOnly()
            }
        }

        private fun updateTransform() {
            val size = previewSize ?: return
            val width = preview.width.toFloat()
            val height = preview.height.toFloat()
            if (width <= 0f || height <= 0f) return
            val rotation = preview.display?.rotation ?: Surface.ROTATION_0
            transformRotation = rotation
            val relativeRotation = (sensorOrientation + (if (isFront) rotation else -rotation) * 90 + 360) % 360
            val view = CameraFrameView(relativeRotation, isFront, width / height, (360 - rotation * 90) % 360)
            synchronized(fpsGate) {
                if (frameView != view) {
                    frameView = view
                    readyFrame = null
                    lastCapture = null
                    frameRequest++
                    // Keep a quick prompt reservation while replacing its pre-rotation frame.
                    submissionSlot.invalidateFrame()
                    fpsGate.forceNextFrame()
                }
            }
            val sensorSwapsAxes = sensorOrientation % 180 != 0
            val displaySwapsAxes = rotation == Surface.ROTATION_90 || rotation == Surface.ROTATION_270
            val bufferWidth = if (sensorSwapsAxes) size.height else size.width
            val bufferHeight = if (sensorSwapsAxes) size.width else size.height
            val displayWidth = if (displaySwapsAxes) bufferHeight else bufferWidth
            val displayHeight = if (displaySwapsAxes) bufferWidth else bufferHeight
            val scale = maxOf(width / displayWidth, height / displayHeight)
            val cx = width / 2f
            val cy = height / 2f
            preview.setTransform(Matrix().apply {
                setScale(bufferWidth * scale / width, bufferHeight * scale / height, cx, cy)
                postRotate(-90f * rotation, cx, cy)
            })
        }
    }

    private data class CameraFrameView(
        val rotation: Int,
        val mirror: Boolean,
        val aspect: Float,
        val displayRotation: Int,
    ) {
        fun cropImage(image: Image): CameraFrameCrop {
            val rect = image.cropRect
            return CameraFrameCrop(rect.left, rect.top, rect.width(), rect.height(), rotation, mirror, aspect)
        }

        // PixelCopy applies the queued preview buffer's sensor transform, including front mirroring.
        fun cropPreviewCopy(width: Int, height: Int): CameraFrameCrop =
            CameraFrameCrop(0, 0, width, height, displayRotation, mirror = false, aspect = aspect)
    }

    internal companion object {
        const val TAG = "OmniVideoCall"
        const val FORCED_CAPTURE_TIMEOUT_MS = 500L
        const val SAMPLE_INTERVAL_MS = 200L
        const val FALLBACK_INTERVAL_MS = 250L
        const val READER_STARTUP_GRACE_MS = 500L
        const val RECENT_FRAME_REUSE_MS = 800L
        const val MIN_HD_PREVIEW_PIXELS = 960L * 540L
        const val MAX_PREVIEW_PIXELS = 1280L * 960L
        const val MAX_SUBTITLE_CHARS = 152
        const val ANALYSIS_READER_MAX_IMAGES = 3
        const val CAMERA_REOPEN_AVAILABLE_DELAY_MS = 250L
        const val CAMERA_REOPEN_MAX_ATTEMPTS = 6

        internal fun computeCameraRecoveryBackoffMs(attempt: Int): Long = when (attempt.coerceAtLeast(0)) {
            0 -> 1_000L
            1 -> 2_000L
            2 -> 4_000L
            3 -> 6_000L
            else -> 10_000L
        }

        const val COLOR_DOT_CONNECTING = 0xFFF59E0B.toInt()
        const val COLOR_DOT_LIVE = 0xFF34D399.toInt()
        const val COLOR_ICON_MUTED = 0xFFFCA5A5.toInt()

        const val COLOR_HINT_DEFAULT = 0xFFE2E8F0.toInt()
        const val COLOR_HINT_EMERALD = 0xFF6EE7B7.toInt()
        const val COLOR_HINT_AMBER = 0xFFFCD34D.toInt()

        const val COLOR_SUBTITLE_SPEAKING = 0xFFF8FAFC.toInt()
        const val COLOR_SUBTITLE_LISTENING = 0xFFCBD5E1.toInt()
        const val COLOR_CHIP_ICON = 0xFFF1F5F9.toInt()
        const val COLOR_TOOL_RUNNING_TEXT = 0xFFFDE68A.toInt()
        const val COLOR_TOOL_DONE_TEXT = 0xFF6EE7B7.toInt()

        val nextCallSessionId = AtomicLong(0L)
    }
}

/**
 * Bounded exponential-backoff state machine for Camera2 preview recovery after HAL disconnect/error.
 * Main-thread confined inside [OmniVideoCallController].
 */
internal class CameraRecoveryState(
    private val maxAttempts: Int = OmniVideoCallController.CAMERA_REOPEN_MAX_ATTEMPTS,
    private val availableDelayMs: Long = OmniVideoCallController.CAMERA_REOPEN_AVAILABLE_DELAY_MS,
    private val backoffMs: (Int) -> Long = OmniVideoCallController::computeCameraRecoveryBackoffMs,
    private val schedule: (delayMs: Long) -> Unit = {},
    private val cancel: () -> Unit = {},
) {
    var reopenPending: Boolean = false
        private set
    var reopenAttempts: Int = 0
        private set
    var cameraUnavailableSeen: Boolean = false
        private set

    val isExhausted: Boolean
        get() = reopenAttempts >= maxAttempts

    fun reset() {
        reopenPending = false
        reopenAttempts = 0
        cameraUnavailableSeen = false
        cancel()
    }

    fun onOpened() {
        reset()
    }

    fun onOpenStarting() {
        reopenPending = false
        cameraUnavailableSeen = false
        cancel()
    }

    fun onOwnDeviceClosed() {
        cameraUnavailableSeen = false
    }

    fun scheduleReopen(): Long? {
        cameraUnavailableSeen = false
        if (reopenAttempts >= maxAttempts) {
            exhaust()
            return null
        }
        reopenPending = true
        val delayMs = backoffMs(reopenAttempts)
        cancel()
        schedule(delayMs)
        return delayMs
    }

    fun onCameraUnavailable(isActiveCamera: Boolean, hasOpenCamera: Boolean) {
        if (!isActiveCamera || hasOpenCamera) return
        if (reopenAttempts >= maxAttempts) {
            exhaust()
            return
        }
        if (reopenPending) {
            cameraUnavailableSeen = true
        }
    }

    fun onCameraAvailable(isActiveCamera: Boolean, hasOpenCamera: Boolean): Long? {
        if (!isActiveCamera || hasOpenCamera) return null
        if (reopenAttempts >= maxAttempts) {
            exhaust()
            return null
        }
        if (!reopenPending || !cameraUnavailableSeen) return null
        return scheduleReopenNow()
    }

    fun scheduleReopenNow(): Long? {
        if (reopenAttempts >= maxAttempts) {
            exhaust()
            return null
        }
        if (!reopenPending) return null
        cameraUnavailableSeen = false
        cancel()
        schedule(availableDelayMs)
        return availableDelayMs
    }

    fun beginAttempt(hasOpenCamera: Boolean): Int? {
        if (hasOpenCamera) return null
        if (reopenAttempts >= maxAttempts) {
            exhaust()
            return null
        }
        if (!reopenPending) return null
        reopenPending = false
        cameraUnavailableSeen = false
        reopenAttempts++
        return reopenAttempts
    }

    fun onExhausted() {
        exhaust()
    }

    private fun exhaust() {
        reopenPending = false
        cameraUnavailableSeen = false
        cancel()
    }
}

/** A frame offered while a quick prompt is waiting belongs to that reservation. */
internal class CameraCaptureSlot {
    private var forcedOwner: Any? = null
    private var ready = false
    private var capturing = false

    @Synchronized
    fun reserveForced(): Any? {
        if (forcedOwner != null) return null
        ready = false
        return Any().also { forcedOwner = it }
    }

    @Synchronized
    fun canClaim(owner: Any?): Boolean = ready && !capturing && forcedOwner === owner

    @Synchronized
    fun claim(owner: Any?): Boolean {
        if (!canClaim(owner)) return false
        ready = false
        capturing = true
        return true
    }

    @Synchronized
    fun frameReady() {
        ready = true
    }

    @Synchronized
    fun finishCapture() {
        capturing = false
    }

    @Synchronized
    fun releaseForced(owner: Any) {
        if (forcedOwner === owner) reset()
    }

    @Synchronized
    fun reset() {
        forcedOwner = null
        ready = false
    }

    @Synchronized
    fun invalidateFrame() {
        ready = false
    }

    @Synchronized
    fun clearRoutineSlot(): Boolean {
        if (forcedOwner != null) return false
        ready = false
        return true
    }
}

internal class BargeInHint(
    private val now: () -> Long,
    private val schedule: (Runnable, Long) -> Unit,
    private val cancel: (Runnable) -> Unit,
    private val refresh: () -> Unit,
) {
    constructor(handler: Handler, refresh: () -> Unit) : this(
        SystemClock::uptimeMillis,
        { task, deadline -> handler.postAtTime(task, deadline) },
        handler::removeCallbacks,
        refresh,
    )

    private var deadline = 0L
    private var expiration: Runnable? = null

    fun show() {
        clear()
        deadline = now() + 1_700L
        val task = object : Runnable {
            override fun run() {
                if (expiration !== this) return
                clear()
                refresh()
            }
        }
        expiration = task
        schedule(task, deadline)
    }

    fun isVisible(): Boolean = now() < deadline

    fun clear() {
        expiration?.let(cancel)
        expiration = null
        deadline = 0L
    }
}

/** Main-thread transcript state shared by hangup and asynchronous turn completion. */
internal class DuplexTranscriptHistory {
    private val committedTurnIds = HashSet<Long>()
    var pendingReply: OmniVoiceSession.DuplexTranscriptTurn? = null
        private set

    fun updatePartial(turn: OmniVoiceSession.DuplexTranscriptTurn) {
        if (turn.reply.isNotBlank() && turn.id !in committedTurnIds) {
            pendingReply = turn.copy(reply = turn.reply.trim())
        }
    }

    fun markCommitted(turnId: Long): Boolean {
        if (!committedTurnIds.add(turnId)) return false
        if (pendingReply?.id == turnId) pendingReply = null
        return true
    }
}
