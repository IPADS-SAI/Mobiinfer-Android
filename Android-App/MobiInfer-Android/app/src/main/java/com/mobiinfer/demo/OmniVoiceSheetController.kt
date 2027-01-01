package com.mobiinfer.demo

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.graphics.Matrix
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.display.DisplayManager
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.util.Size
import android.util.TypedValue
import android.view.MotionEvent
import android.view.Surface
import android.view.TextureView
import android.view.WindowManager
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.isVisible
import androidx.lifecycle.lifecycleScope
import com.google.android.material.bottomsheet.BottomSheetBehavior
import com.google.android.material.bottomsheet.BottomSheetDialog
import com.mobiinfer.demo.databinding.SheetOmniVoiceBinding
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.math.roundToInt

internal class OmniVoiceSheetController(
    private val activity: AppCompatActivity,
    private val onTranscription: (String, ModelInfo) -> Unit,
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
    private val onRecap: (String, MeetingMinutesExporter.Session, Long) -> Unit,
    private val onSessionIdle: () -> Unit = {},
) {
    private var sheet: VoiceSheet? = null
    private var runningSheet: VoiceSheet? = null
    private var worker: Job? = null

    /** True while the voice sheet UI or native worker still holds the Omni runtime (including post-call backfill). */
    val isActive: Boolean
        get() = sheet != null || worker?.isCompleted == false

    /** True only while the interactive voice sheet UI is open (excludes post-call ASR backfill / teardown). */
    val isCallActive: Boolean
        get() = sheet != null

    val isBackfillingOnly: Boolean
        get() = sheet == null && worker?.isCompleted == false && runningSheet?.isBackfillingOnly == true

    /** True after the sheet UI has closed while post-call teardown or ASR backfill is releasing the runtime. */
    val isPostCallFinishing: Boolean
        get() = sheet == null && worker?.isCompleted == false

    fun cancelBackfill() {
        runningSheet?.cancelBackfill()
    }

    fun show(model: ModelInfo, autoStartVideoCall: Boolean = false) {
        if (isActive) return
        val current = VoiceSheet(model, autoStartVideoCall = autoStartVideoCall)
        sheet = current
        runningSheet = current
        current.show()
        onSessionStateChanged()
        worker = activity.lifecycleScope.launch {
            try {
                current.run()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Omni voice sheet failed", e)
                current.showError()
            } finally {
                worker = null
                if (runningSheet === current) runningSheet = null
                current.publishRecap()
                dispatchSessionExit(
                    pendingTranscription = current.transcription,
                    isStillActive = { isActive },
                    onSessionStateChanged = onSessionStateChanged,
                    onTranscription = { onTranscription(it, model) },
                    onSessionIdle = onSessionIdle,
                )
            }
        }
    }

    fun onReleased(action: () -> Unit) {
        val current = worker
        if (current == null || current.isCompleted) action()
        else current.invokeOnCompletion { Handler(Looper.getMainLooper()).post { action() } }
    }

    fun dismiss() {
        runningSheet?.cancelBackfill()
        sheet?.close()
    }

    private class CallRecap(activity: AppCompatActivity, val mode: DuplexCallMode) {
        val callSessionId: Long = nextCallSessionId.incrementAndGet()
        val startedAtMs = System.currentTimeMillis()
        val formatter = localizedDuplexCallRecap(activity)
        var connectedAtMs: Long? = null
        var endedAtMs: Long? = null
        var perfSnapshot: Pair<String, Int>? = null
        var published = false
        var publishedDurationMs = 0L

        fun markEnded() {
            if (endedAtMs == null) endedAtMs = SystemClock.elapsedRealtime()
        }
    }

    private inner class VoiceSheet(
        private val model: ModelInfo,
        private val autoStartVideoCall: Boolean = false,
    ) {
        private val binding = SheetOmniVoiceBinding.inflate(activity.layoutInflater)
        private val dialog = BottomSheetDialog(activity)
        private val session = OmniVoiceSession()
        private val hardware: DuplexHardwareActionController = DuplexHardwareActionController(
            activity,
            isFrontCameraActive = { inlineCamera.isActive && inlineCamera.isFront },
            isRearCameraActive = { inlineCamera.isActive && !inlineCamera.isFront },
            applyCamera2Torch = { inlineCamera.applyTorch(it) },
        )
        private val inlineCamera = InlineDuplexCamera(
            preview = binding.sheetVoiceCameraPreview,
            onFlipAvailabilityChanged = { canFlip ->
                binding.sheetVoiceCameraFlip.isVisible = canFlip && binding.sheetVoiceCameraToggle.isChecked
            },
            onPreviewClosed = hardware::onCameraPreviewClosed,
        )
        private val toolBridge = OmniDuplexToolBridge(
            appContext = activity.applicationContext,
            hardware = hardware,
            onCommitNoteToChat = { title, body ->
                onToolActivity(
                    "",
                    "**$title**\n$body".trim(),
                )
            },
        )
        private var turn: OmniVoiceSession.Turn? = null
        private var duplexCall: OmniVoiceSession.DuplexCall? = null
        private var callRecap: CallRecap? = null
        private var sessionReady = false
        private var autoDialTriggered = false
        private var cameraPermissionHintShown = false
        private var readyStatus = R.string.omni_voice_ready
        var transcription: String? = null
            private set
        val isBackfillingOnly: Boolean get() = session.isBackfillingOnly
        fun cancelBackfill() = session.cancelBackfill()

        private val hasVisionCapability: Boolean by lazy {
            if (model.mmprojFileName != null) {
                true
            } else {
                runCatchingNonCancellation {
                    val dir = File(ModelStorage.modelDirFor(activity.applicationContext, model))
                    OmniVoiceSession.resolveOmniVisionPath(dir, model).isNotEmpty()
                }.getOrDefault(false)
            }
        }

        private fun hasCameraPermission(): Boolean =
            ContextCompat.checkSelfPermission(activity, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED

        @SuppressLint("ClickableViewAccessibility")
        fun show() {
            binding.sheetVoiceDuplex.isVisible = model.supportsDuplex
            if (autoStartVideoCall && model.supportsDuplex) {
                binding.sheetVoiceTitle.setText(R.string.omni_voice_video_call_title)
                binding.sheetVoiceModeGroup.isVisible = false
                binding.sheetVoiceDuplex.isChecked = true
                val previewLp = binding.sheetVoiceCameraPreviewContainer.layoutParams
                previewLp.height = TypedValue.applyDimension(
                    TypedValue.COMPLEX_UNIT_DIP,
                    VIDEO_CALL_PREVIEW_HEIGHT_DP,
                    activity.resources.displayMetrics,
                ).roundToInt()
                binding.sheetVoiceCameraPreviewContainer.layoutParams = previewLp
            }

            binding.sheetVoiceModeGroup.setOnCheckedChangeListener { _, checkedId ->
                if (duplexCall != null) return@setOnCheckedChangeListener
                val isDuplex = checkedId == R.id.sheet_voice_duplex
                if (isDuplex) {
                    val camGranted = hasCameraPermission()
                    binding.sheetVoiceCameraCard.isVisible = hasVisionCapability && camGranted
                    if (hasVisionCapability && !camGranted) {
                        binding.sheetVoiceCameraToggle.isChecked = false
                        stopCameraPreview()
                        readyStatus = R.string.omni_voice_duplex_camera_perm_hint
                        if (!cameraPermissionHintShown) {
                            cameraPermissionHintShown = true
                            Toast.makeText(
                                activity,
                                R.string.omni_voice_duplex_camera_perm_hint,
                                Toast.LENGTH_SHORT,
                            ).show()
                        }
                    } else {
                        readyStatus = R.string.omni_voice_duplex_ready
                    }
                } else {
                    binding.sheetVoiceCameraCard.isVisible = false
                    stopCameraPreview()
                    readyStatus = R.string.omni_voice_ready
                }
                refreshIdleControls()
            }

            binding.sheetVoiceCameraToggle.setOnCheckedChangeListener { _, isChecked ->
                if (isChecked && hasCameraPermission() && binding.sheetVoiceDuplex.isChecked) {
                    binding.sheetVoiceCameraPreviewContainer.isVisible = true
                    hardware.turnOffFlashlightSafely()
                    inlineCamera.start()
                    dialog.behavior.state = BottomSheetBehavior.STATE_EXPANDED
                } else {
                    if (isChecked) {
                        binding.sheetVoiceCameraToggle.isChecked = false
                    }
                    stopCameraPreview()
                }
            }

            binding.sheetVoiceCameraFlip.setOnClickListener {
                hardware.turnOffFlashlightSafely()
                inlineCamera.flip()
            }

            val record = binding.sheetVoiceRecord
            record.setOnClickListener {
                if (binding.sheetVoiceDuplex.isChecked) {
                    toggleDuplexCall()
                    return@setOnClickListener
                }
                val recording = turn
                if (recording != null) {
                    recording.held.set(false)
                } else {
                    val next = OmniVoiceSession.Turn(binding.sheetVoiceReply.isChecked)
                    if (session.enqueue(next)) {
                        turn = next
                        readyStatus = R.string.omni_voice_ready
                        setModeRadiosEnabled(false)
                        record.setText(R.string.omni_voice_stop_recording)
                        binding.sheetVoiceStatus.setText(R.string.omni_voice_recording)
                    }
                }
            }
            record.setOnTouchListener { view, event ->
                // Full-duplex mode uses normal tap-to-start / tap-to-hangup clicks.
                if (binding.sheetVoiceDuplex.isChecked || duplexCall != null) {
                    return@setOnTouchListener false
                }
                when (event.actionMasked) {
                    MotionEvent.ACTION_DOWN -> {
                        view.parent?.requestDisallowInterceptTouchEvent(true)
                        view.isPressed = true
                        view.performClick()
                    }
                    MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                        view.parent?.requestDisallowInterceptTouchEvent(false)
                        view.isPressed = false
                        turn?.let {
                            if (event.actionMasked == MotionEvent.ACTION_CANCEL) it.discarded.set(true)
                            it.held.set(false)
                        }
                    }
                }
                true
            }
            binding.sheetVoiceClose.setOnClickListener { close() }
            dialog.setContentView(binding.root)
            dialog.setOnDismissListener { stop() }
            dialog.window?.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            dialog.behavior.state = BottomSheetBehavior.STATE_EXPANDED
            if (autoStartVideoCall && model.supportsDuplex) {
                val camGranted = hasCameraPermission()
                binding.sheetVoiceCameraCard.isVisible = hasVisionCapability && camGranted
                if (hasVisionCapability && camGranted) {
                    binding.sheetVoiceCameraToggle.isChecked = true
                    binding.sheetVoiceCameraPreviewContainer.isVisible = true
                    inlineCamera.start()
                    readyStatus = R.string.omni_voice_duplex_ready
                } else {
                    readyStatus = R.string.omni_voice_duplex_camera_perm_hint
                }
                binding.sheetVoiceStatus.setText(R.string.omni_voice_duplex_starting)
            }
            dialog.show()
        }

        private fun toggleDuplexCall() {
            val existing = duplexCall
            if (existing != null) {
                callRecap?.markEnded()
                existing.active.set(false)
                hardware.turnOffFlashlightSafely()
                session.stopDuplexCall()
                binding.sheetVoiceRecord.isEnabled = false
                return
            }
            if (!sessionReady) return
            val useLiveCamera = binding.sheetVoiceCameraToggle.isChecked &&
                hasVisionCapability &&
                hasCameraPermission()
            if (!useLiveCamera) {
                binding.sheetVoiceCameraToggle.isEnabled = false
            }
            val recap = CallRecap(activity, if (useLiveCamera) DuplexCallMode.VIDEO else DuplexCallMode.VOICE)
            val call = OmniVoiceSession.DuplexCall(
                enableVision = useLiveCamera,
                toolBridge = toolBridge,
                initialUseMediaAudio = ModelPrefsStore.getDuplexMediaAudioEnabled(activity.applicationContext),
                bargeInSensitivity = ModelPrefsStore.getDuplexBargeInSensitivity(activity.applicationContext),
                frameProvider = {
                    if (binding.sheetVoiceCameraToggle.isChecked && hasCameraPermission()) {
                        inlineCamera.captureRgb448()
                    } else {
                        null
                    }
                },
                onConnecting = {
                    setModeRadiosEnabled(false)
                    binding.sheetVoiceToolBanner.isVisible = false
                    binding.sheetVoiceRecord.isEnabled = true
                    binding.sheetVoiceRecord.setText(R.string.omni_voice_duplex_hangup)
                    binding.sheetVoiceStatus.setText(R.string.omni_voice_duplex_starting)
                },
                onListening = { latencyMs ->
                    if (duplexCall != null) {
                        if (recap.connectedAtMs == null) recap.connectedAtMs = SystemClock.elapsedRealtime()
                        binding.sheetVoiceStatus.text = if (latencyMs != null && latencyMs > 0) {
                            activity.getString(R.string.omni_voice_duplex_listening_latency, latencyMs)
                        } else {
                            activity.getString(R.string.omni_voice_duplex_listening)
                        }
                    }
                },
                onSpeaking = { turn, latencyMs ->
                    if (duplexCall != null) {
                        val previewText = turn.reply.ifEmpty { "..." }
                        binding.sheetVoiceStatus.text = activity.getString(
                            R.string.omni_voice_duplex_speaking_latency,
                            previewText,
                            latencyMs,
                        )
                    }
                },
                onBargeIn = {
                    if (duplexCall != null) {
                        binding.sheetVoiceStatus.setText(R.string.omni_voice_duplex_interrupted)
                    }
                },
                onPerfStats = { stats, underruns -> recap.perfSnapshot = stats to underruns },
                onCallEnded = { publishRecap(recap) },
                onBackfillStateChanged = { onSessionStateChanged() },
                onUserTurnTranscribed = { turnId, transcript ->
                    recap.formatter.patchTurnUserText(turnId.toInt(), transcript)
                    val updatedSession = if (recap.published) {
                        recap.formatter.buildSession(recap.mode, recap.publishedDurationMs, recap.startedAtMs)
                    } else null
                    onUserTurnTranscribed(
                        "${recap.callSessionId}:$turnId",
                        transcript,
                        recap.callSessionId,
                        updatedSession,
                    )
                },
                onUserTurnBackfillFallback = { turnId, durationMs ->
                    onUserTurnBackfillFallback(
                        "${recap.callSessionId}:$turnId",
                        activity.getString(R.string.omni_call_turn_voice_message, durationMs / 1_000.0),
                    )
                },
                onTranscriptTurn = { turn ->
                    recap.formatter.recordTurn(DuplexRecapTurn(
                        turn.id.toInt(), turn.explicitUserText.takeIf(String::isNotBlank), turn.userSpeechDurationMs,
                        turn.reply, emptyList(), turn.interrupted,
                    ))
                    val bubble = resolveDuplexTurnChatBubble(
                        turn = turn,
                        transcribingPlaceholder = activity.getString(R.string.omni_call_turn_transcribing),
                    )
                    if (bubble.userText.isNotBlank() || turn.reply.isNotBlank()) {
                        val turnKey = if (bubble.expectBackfill) "${recap.callSessionId}:${turn.id}" else null
                        onSpokenReply(bubble.userText, turn.reply, turnKey)
                    }
                },
                onToolRunning = { toolName ->
                    if (duplexCall != null) {
                        binding.sheetVoiceToolBanner.text =
                            activity.getString(R.string.omni_duplex_tool_running, toolName)
                        binding.sheetVoiceToolBanner.isVisible = true
                    }
                },
                onTranscriptTool = { turnId, outcome ->
                    val (toolName, displayLabel, chatSummary) = outcome
                    if (turnId != null && chatSummary.isNotBlank()) {
                        recap.formatter.recordTurn(DuplexRecapTurn(
                            turnId.toInt(), null, 0L, "", listOf(chatSummary), false,
                        ))
                    }
                    if (duplexCall != null) {
                        binding.sheetVoiceToolBanner.text =
                            activity.getString(R.string.omni_duplex_tool_done, "$toolName · $displayLabel")
                        binding.sheetVoiceToolBanner.isVisible = true
                    }
                    if (toolName != OmniDuplexToolBridge.TOOL_SAVE_NOTE && chatSummary.isNotBlank()) {
                        onToolActivity("", chatSummary)
                    }
                },
            )
            if (session.enqueueDuplex(call)) {
                callRecap = recap
                duplexCall = call
                setModeRadiosEnabled(false)
                binding.sheetVoiceRecord.setText(R.string.omni_voice_duplex_hangup)
                binding.sheetVoiceStatus.setText(R.string.omni_voice_duplex_starting)
            }
        }

        private fun setModeRadiosEnabled(enabled: Boolean) {
            binding.sheetVoiceTranscribe.isEnabled = enabled
            binding.sheetVoiceReply.isEnabled = enabled
            binding.sheetVoiceDuplex.isEnabled = enabled
        }

        private fun refreshIdleControls() {
            if (!sessionReady || turn != null || duplexCall != null) return
            setModeRadiosEnabled(true)
            binding.sheetVoiceCameraToggle.isEnabled = true
            binding.sheetVoiceRecord.isEnabled = true
            if (binding.sheetVoiceDuplex.isChecked) {
                binding.sheetVoiceRecord.setText(R.string.omni_voice_duplex_start)
            } else {
                binding.sheetVoiceRecord.setText(R.string.omni_voice_record)
            }
            binding.sheetVoiceStatus.setText(readyStatus)
        }

        private fun stopCameraPreview() {
            hardware.turnOffFlashlightSafely()
            inlineCamera.stop()
            binding.sheetVoiceCameraPreviewContainer.isVisible = false
            binding.sheetVoiceCameraFlip.isVisible = false
        }

        fun close() {
            stop()
            dialog.dismiss()
        }

        private fun stop() {
            if (sheet !== this) return
            sheet = null
            sessionReady = false
            turn?.discarded?.set(true)
            turn?.held?.set(false)
            callRecap?.markEnded()
            duplexCall?.active?.set(false)
            duplexCall = null
            hardware.release()
            inlineCamera.release()
            worker?.cancel()
            session.stop()
            onSessionStateChanged()
            if (!isActive) {
                onSessionIdle()
            }
        }

        fun publishRecap(target: CallRecap? = callRecap) {
            val recap = target ?: return
            if (recap.published) return
            val connected = recap.connectedAtMs ?: return
            recap.published = true
            if (callRecap === recap) callRecap = null
            val duration = ((recap.endedAtMs ?: SystemClock.elapsedRealtime()) - connected).coerceAtLeast(0L)
            recap.publishedDurationMs = duration
            val perf = DuplexCallPerfSummary.fromSnapshots(duration, listOfNotNull(recap.perfSnapshot))
            recap.formatter.publish(recap.mode, duration, recap.startedAtMs, perf) { summary, session ->
                onRecap(summary, session, recap.callSessionId)
            }
        }

        fun showError() {
            hardware.turnOffFlashlightSafely()
            sessionReady = false
            duplexCall = null
            turn = null
            binding.sheetVoiceRecord.isEnabled = false
            binding.sheetVoiceStatus.setText(R.string.omni_voice_error)
        }

        suspend fun run() = session.run(
            context = activity.applicationContext,
            model = model,
            transcribeReplies = true,
            startInDuplexWithVision = autoStartVideoCall && model.supportsDuplex,
            onReady = {
                if (duplexCall != null) hardware.turnOffFlashlightSafely()
                turn = null
                duplexCall = null
                publishRecap()
                sessionReady = true
                if (binding.sheetVoiceDuplex.isChecked &&
                    readyStatus == R.string.omni_voice_ready
                ) {
                    readyStatus = if (hasVisionCapability && !hasCameraPermission()) {
                        R.string.omni_voice_duplex_camera_perm_hint
                    } else {
                        R.string.omni_voice_duplex_ready
                    }
                }
                refreshIdleControls()
                if (autoStartVideoCall && !autoDialTriggered && model.supportsDuplex) {
                    autoDialTriggered = true
                    toggleDuplexCall()
                }
            },
            onProcessing = {
                setModeRadiosEnabled(false)
                binding.sheetVoiceRecord.isEnabled = false
                binding.sheetVoiceStatus.setText(R.string.omni_voice_processing)
            },
            onShort = { readyStatus = R.string.omni_voice_short },
            onNoSpeech = { readyStatus = R.string.omni_voice_no_speech },
            onPlaybackError = {
                readyStatus = R.string.omni_voice_playback_error
                binding.sheetVoiceStatus.setText(R.string.omni_voice_playback_error)
            },
            onResult = { text, transcript ->
                if (turn?.reply == true) {
                    onSpokenReply(checkNotNull(transcript), text, null)
                } else {
                    transcription = text
                    close()
                }
            },
        )
    }

    /** Compact inline Camera2 preview & 1 fps 448 px JPEG frame sampler for full-duplex calls. */
    private inner class InlineDuplexCamera(
        private val preview: TextureView,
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
        val isActive: Boolean get() = started && !released
        val isFront: Boolean get() = cameraId != null && cameraId == frontId

        fun applyTorch(enabled: Boolean): Boolean {
            val configured = captureSession ?: return false
            val request = previewRequest ?: return false
            val id = cameraId ?: return false
            if (isFront || cameraManager?.getCameraCharacteristics(id)
                    ?.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) != true
            ) return false
            request.set(
                CaptureRequest.FLASH_MODE,
                if (enabled) CaptureRequest.FLASH_MODE_TORCH else CaptureRequest.FLASH_MODE_OFF,
            )
            configured.setRepeatingRequest(request.build(), null, cameraHandler)
            return true
        }

        private var surface: Surface? = null
        private var previewSize: Size? = null
        private var sensorOrientation = 0
        private var transformRotation = -1
        private var generation = 0
        private var frontId: String? = null
        private var backId: String? = null
        private var cameraId: String? = null
        @Volatile private var previewReady = false
        private var started = false
        private var released = false
        private val frameSampler = OmniCameraFrameSampler()

        init {
            preview.surfaceTextureListener = this
        }

        fun start() {
            if (released || started) return
            started = true
            if (workerThread == null) {
                val thread = HandlerThread("omni-duplex-camera").apply { start() }
                workerThread = thread
                cameraHandler = Handler(thread.looper)
            }
            if (cameraId == null) {
                try {
                    val ids = cameraManager?.cameraIdList.orEmpty()
                    for (id in ids) {
                        when (cameraManager?.getCameraCharacteristics(id)?.get(CameraCharacteristics.LENS_FACING)) {
                            CameraCharacteristics.LENS_FACING_FRONT -> if (frontId == null) frontId = id
                            CameraCharacteristics.LENS_FACING_BACK -> if (backId == null) backId = id
                        }
                    }
                    cameraId = backId ?: frontId ?: ids.firstOrNull()
                } catch (e: Exception) {
                    Log.w(TAG, "Unable to enumerate cameras for duplex preview", e)
                }
            }
            onFlipAvailabilityChanged(frontId != null && backId != null)
            displayManager?.registerDisplayListener(this, mainHandler)
            preview.surfaceTexture?.let(::openCamera)
        }

        fun flip() {
            if (released || !started) return
            val next = if (cameraId == frontId) backId else frontId
            if (next != null && next != cameraId) {
                cameraId = next
                preview.surfaceTexture?.let(::openCamera)
            }
        }

        fun stop() {
            if (!started) return
            started = false
            closePreview()
            runCatchingNonCancellation { displayManager?.unregisterDisplayListener(this) }
            onFlipAvailabilityChanged(false)
        }

        fun release() {
            if (released) return
            released = true
            stop()
            preview.surfaceTextureListener = null
            frameSampler.release()
            workerThread?.quitSafely()
            workerThread = null
            cameraHandler = null
        }

        suspend fun captureRgb448(): OmniDuplexImage.RawRgb? = withContext(Dispatchers.Main.immediate) {
            val captureGeneration = generation
            runCatchingNonCancellation {
                frameSampler.capture(preview, mirror = false) {
                    !released && started && previewReady && generation == captureGeneration
                }
            }.getOrNull()
        }

        private fun closePreview() {
            generation++
            previewReady = false
            val hadCaptureSession = captureSession != null
            runCatchingNonCancellation { captureSession?.close() }
            captureSession = null
            previewRequest = null
            runCatchingNonCancellation { camera?.close() }
            camera = null
            runCatchingNonCancellation { surface?.release() }
            surface = null
            if (hadCaptureSession) onPreviewClosed()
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
            if (!previewReady && captureSession != null) {
                previewReady = true
            }
        }

        override fun onDisplayAdded(displayId: Int) = Unit
        override fun onDisplayRemoved(displayId: Int) = Unit
        override fun onDisplayChanged(displayId: Int) {
            if (preview.display?.displayId == displayId && preview.display?.rotation != transformRotation) {
                updateTransform()
            }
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
            closePreview()
            val opening = generation
            try {
                val characteristics = manager.getCameraCharacteristics(id)
                sensorOrientation = characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
                val map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP) ?: return
                val sizes = map.getOutputSizes(SurfaceTexture::class.java)
                if (sizes.isNullOrEmpty()) return
                val size = sizes.filter { it.width.toLong() * it.height <= MAX_PREVIEW_PIXELS }
                    .maxByOrNull { it.width.toLong() * it.height }
                    ?: sizes.minBy { it.width.toLong() * it.height }
                previewSize = size
                updateTransform()
                texture.setDefaultBufferSize(size.width, size.height)
                val target = Surface(texture).also { surface = it }
                manager.openCamera(id, object : CameraDevice.StateCallback() {
                    override fun onOpened(device: CameraDevice) {
                        if (opening != generation || released || !started) {
                            device.close()
                            return
                        }
                        camera = device
                        startPreview(device, target, opening)
                    }

                    override fun onDisconnected(device: CameraDevice) {
                        device.close()
                        if (opening == generation) closePreview()
                    }

                    override fun onError(device: CameraDevice, error: Int) {
                        device.close()
                        if (opening == generation) closePreview()
                    }
                }, mainHandler)
            } catch (e: Exception) {
                Log.w(TAG, "Failed to open duplex inline camera", e)
                closePreview()
            }
        }

        @Suppress("DEPRECATION")
        private fun startPreview(device: CameraDevice, target: Surface, opening: Int) {
            val handler = cameraHandler ?: return
            try {
                device.createCaptureSession(listOf(target), object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(configured: CameraCaptureSession) {
                        if (opening != generation || released || !started) {
                            configured.close()
                            return
                        }
                        captureSession = configured
                        try {
                            val request = device.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                                .apply { addTarget(target) }
                            configured.setRepeatingRequest(request.build(), null, handler)
                            previewRequest = request
                        } catch (e: Exception) {
                            Log.w(TAG, "Failed to start duplex inline camera preview", e)
                            closePreview()
                        }
                    }

                    override fun onConfigureFailed(configured: CameraCaptureSession) {
                        configured.close()
                        if (opening == generation) closePreview()
                    }
                }, mainHandler)
            } catch (e: Exception) {
                Log.w(TAG, "Failed to configure duplex inline camera session", e)
                closePreview()
            }
        }

        private fun updateTransform() {
            val size = previewSize ?: return
            val width = preview.width.toFloat()
            val height = preview.height.toFloat()
            if (width <= 0f || height <= 0f) return
            val rotation = preview.display?.rotation ?: Surface.ROTATION_0
            transformRotation = rotation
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

    internal companion object {
        const val TAG = "OmniVoiceSheet"
        const val MAX_PREVIEW_PIXELS = 640L * 480
        const val VIDEO_CALL_PREVIEW_HEIGHT_DP = 340f
        val nextCallSessionId = java.util.concurrent.atomic.AtomicLong(1_000_000L)

        /**
         * Delivers post-session callbacks in non-blocking order: UI state refreshes
         * first, any pending voice-to-text transcription is delivered before background
         * history restore claims `isBusy()`, and [onSessionIdle] runs only after the
         * sheet is fully idle so auto-send is never blocked as `BUSY`.
         */
        internal fun dispatchSessionExit(
            pendingTranscription: String?,
            isStillActive: () -> Boolean,
            onSessionStateChanged: () -> Unit,
            onTranscription: (String) -> Unit,
            onSessionIdle: () -> Unit,
        ) {
            onSessionStateChanged()
            if (pendingTranscription != null) {
                onTranscription(pendingTranscription)
            }
            if (!isStillActive()) {
                onSessionIdle()
            }
        }
    }
}
