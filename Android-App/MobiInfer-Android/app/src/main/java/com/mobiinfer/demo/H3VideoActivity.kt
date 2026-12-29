package com.mobiinfer.demo

import android.content.ContentValues
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import android.view.View
import android.widget.MediaController
import android.widget.TextView
import android.widget.Toast
import android.widget.VideoView
import androidx.activity.OnBackPressedCallback
import androidx.annotation.StringRes
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.lifecycle.lifecycleScope
import com.google.android.material.button.MaterialButton
import com.google.android.material.button.MaterialButtonToggleGroup
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.google.android.material.textfield.TextInputEditText
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.TimeUnit

/**
 * MiniMax-H3 local video + stereo audio generation screen.
 *
 * Uses the shared [ImageEngine] (libimagegen) video path: the 4B Qwen3-VL
 * ClipProj text encoder runs on CPU, the pruned DiT and the two VAEs on
 * Hexagon HTP with disk-streamed weights and VAE tiling. The raw frames and
 * PCM are muxed into an H.264 + AAC MP4 with [H3VideoMuxer].
 */
class H3VideoActivity : AppCompatActivity() {

    companion object {
        const val EXTRA_MODEL_ID = "h3_model_id"
        const val EXTRA_PROMPT = "h3_prompt"
        private const val TAG = "H3VideoActivity"
        private const val VIDEO_WIDTH = 512
        private const val VIDEO_HEIGHT = 288
        private const val VIDEO_FRAMES_45S = 107
        private const val VIDEO_FRAMES_66S = 158
        private const val VIDEO_FRAMES_DEFAULT = VIDEO_FRAMES_66S
        private const val VIDEO_FPS = 24
        // Two 320 px tiles cover the 512 px frame with 128 px of overlap.
        private const val VAE_TILE_W = 320
        private const val VAE_TILE_H = 288
        private const val CHAT_DRAIN_TIMEOUT_MS = 5_000L
        private const val STATE_OWNED_VIDEO_SESSION = "h3_owned_video_session"
        private const val STATE_LAST_OUTPUT_PATH = "h3_last_output_path"
    }

    private class VideoStartBlockedException(@get:StringRes val messageRes: Int) : RuntimeException()

    private var model: ModelInfo? = null
    private var engine: ImageEngine? = null
    private var generationJob: Job? = null
    private var isGenerating = false
    private var ownedVideoSession = false
    private var activeVideoSessionToken = 0L
    private var lastOutput: File? = null

    private lateinit var etPrompt: TextInputEditText
    private lateinit var btnGenerate: MaterialButton
    private lateinit var framesToggle: MaterialButtonToggleGroup
    private var selectedFrames = VIDEO_FRAMES_DEFAULT
    private lateinit var btnSave: MaterialButton
    private lateinit var progress: LinearProgressIndicator
    private lateinit var tvStatus: TextView
    private lateinit var tvOutput: TextView
    private lateinit var videoView: VideoView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        ownedVideoSession = savedInstanceState?.getBoolean(STATE_OWNED_VIDEO_SESSION, false) == true
        lastOutput = savedInstanceState?.getString(STATE_LAST_OUTPUT_PATH)
            ?.takeIf { it.isNotBlank() }
            ?.let { File(it) }
            ?.takeIf { it.isFile && it.length() > 0L }
        setContentView(R.layout.activity_h3_video)
        // An HTP run can take ~10 minutes and must not hit the display timeout.
        window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(android.R.id.content)) { v, insets ->
            val bars = insets.getInsets(androidx.core.view.WindowInsetsCompat.Type.systemBars())
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }

        etPrompt = findViewById(R.id.et_h3_prompt)
        val prefillPrompt = intent.getStringExtra(EXTRA_PROMPT)?.trim().orEmpty()
        if (prefillPrompt.isNotEmpty()) {
            etPrompt.setText(prefillPrompt)
            etPrompt.setSelection(etPrompt.text?.length ?: 0)
        }
        btnGenerate = findViewById(R.id.btn_h3_generate)
        btnSave = findViewById(R.id.btn_h3_save)
        progress = findViewById(R.id.progress_h3)
        tvStatus = findViewById(R.id.tv_h3_status)
        tvOutput = findViewById(R.id.tv_h3_output)
        videoView = findViewById(R.id.vv_h3_preview)
        framesToggle = findViewById(R.id.toggle_h3_frames)
        framesToggle.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (!isChecked) return@addOnButtonCheckedListener
            selectedFrames = when (checkedId) {
                R.id.btn_h3_frames_45s -> VIDEO_FRAMES_45S
                else -> VIDEO_FRAMES_66S
            }
            if (!isGenerating) updateReadyStatus()
        }
        framesToggle.check(R.id.btn_h3_frames_66s)

        findViewById<MaterialButton>(R.id.btn_h3_back).setOnClickListener { finishOrWarn() }
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                finishOrWarn()
            }
        })

        val requestedId = intent.getStringExtra(EXTRA_MODEL_ID)
        val selected = LlamaEngine.getSelectedModel(applicationContext)
        val resolved = ModelInfo.ALL_KNOWN_MODELS.firstOrNull { it.id == requestedId && it.isH3Video }
            ?: selected.takeIf { it.isH3Video }
            ?: ModelInfo.AVAILABLE_MODELS.firstOrNull { it.isH3Video }
        model = resolved
        if (resolved == null) {
            tvStatus.setText(R.string.h3_video_model_missing)
            btnGenerate.isEnabled = false
            return
        }
        if (!LlamaEngine.modelsExist(this, resolved)) {
            tvStatus.text = getString(R.string.h3_video_model_missing_named, resolved.displayName)
            btnGenerate.isEnabled = false
            return
        }

        updateReadyStatus()
        engine = ImageEngine.getInstance(applicationContext)
        lifecycleScope.launch(Dispatchers.IO) {
            H3VideoStoragePolicy.prune(
                dir = File(filesDir, H3VideoStoragePolicy.VIDEO_SUBDIR),
                protectedFile = lastOutput,
            )
        }
        btnGenerate.setOnClickListener { startGeneration() }
        btnSave.setOnClickListener { saveToGallery() }
    }

    private fun updateReadyStatus() {
        val m = model ?: return
        tvStatus.text = getString(
            R.string.h3_video_ready,
            m.displayName,
            VIDEO_WIDTH,
            VIDEO_HEIGHT,
            selectedFrames / VIDEO_FPS.toFloat(),
        )
    }

    private fun estimatedMinutes(frames: Int): Int =
        if (frames <= VIDEO_FRAMES_45S) 8 else 10

    private fun finishOrWarn() {
        if (isGenerating) {
            Toast.makeText(this, R.string.h3_video_still_generating, Toast.LENGTH_SHORT).show()
        } else {
            finish()
        }
    }

    private fun startGeneration() {
        val m = model ?: return
        val eng = engine ?: return
        if (isGenerating) return
        val prompt = etPrompt.text?.toString()?.trim().orEmpty()
        if (prompt.isEmpty()) {
            Toast.makeText(this, R.string.h3_video_prompt_empty, Toast.LENGTH_SHORT).show()
            return
        }
        if (ImageLocalApiController.isRunning || ImageLocalApiController.isBusy) {
            CriticalLog.log("h3-video", "start blocked: Image Local API is running or busy")
            fail(getString(R.string.image_api_busy_interactive_conflict))
            return
        }
        val frames = selectedFrames
        val sessionToken = eng.allocateVideoSessionToken()
        activeVideoSessionToken = sessionToken
        isGenerating = true
        setBusy(true)
        generationJob = lifecycleScope.launch {
            try {
                val policy = RuntimeCapabilities.awaitImagePolicy(applicationContext)
                val compatibility = m.currentCompatibility()
                val liveLlama = LlamaEngine.getInstanceOrNull()
                val gate = H3VideoSessionGuard.evaluateStartGate(
                    imageApiRunning = ImageLocalApiController.isRunning,
                    imageApiBusy = ImageLocalApiController.isBusy,
                    interactiveImageBusy = ImageLocalApiController.isInteractiveEngineActive() ||
                        eng.isGenerating ||
                        eng.state.value is ImageState.LoadingModel,
                    imageLeaseActive = DualStackArbitrator.isImageActive,
                    llmExternalApiBusy = liveLlama?.hasActiveExternalLocalApiRequests() == true,
                    hasImagePolicy = policy != null,
                    compatibilityVerdict = compatibility,
                )
                if (gate is H3VideoSessionGuard.StartDecision.Blocked) {
                    CriticalLog.log("h3-video", "start blocked: ${gate.reason}")
                    fail(getString(gate.messageRes))
                    return@launch
                }

                // Wait briefly for an active in-app chat turn to unwind before claiming the IMAGE lease.
                if (liveLlama != null && (DualStackArbitrator.isLlmActive || liveLlama.isActivelyBusyForImageArbitration())) {
                    tvStatus.setText(R.string.h3_video_unloading_chat)
                    liveLlama.cancelGeneration()
                    val drained = DualStackArbitrator.awaitLlmIdle(
                        timeoutMs = CHAT_DRAIN_TIMEOUT_MS,
                        isExternalBusy = { liveLlama.isActivelyBusyForImageArbitration() },
                    )
                    if (!drained) {
                        CriticalLog.log("h3-video", "start blocked: chat model did not go idle within ${CHAT_DRAIN_TIMEOUT_MS}ms")
                        fail(getString(R.string.image_llm_busy_conflict))
                        return@launch
                    }
                } else if (DualStackArbitrator.isLlmActive) {
                    val drained = DualStackArbitrator.awaitLlmIdle(timeoutMs = CHAT_DRAIN_TIMEOUT_MS)
                    if (!drained) {
                        fail(getString(R.string.image_llm_busy_conflict))
                        return@launch
                    }
                }

                var started = System.currentTimeMillis()
                var loadFailedError: String? = null
                var idleDrawStarted = false
                val result = try {
                    eng.withVideoLease(
                        sessionToken = sessionToken,
                        evaluateAdmission = {
                            if (ImageLocalApiController.isRunning || ImageLocalApiController.isBusy) {
                                throw VideoStartBlockedException(R.string.image_api_busy_interactive_conflict)
                            }
                            val llama = LlamaEngine.getInstanceOrNull()
                            when {
                                llama != null && llama.isActivelyBusyForImageArbitration() ->
                                    DualStackArbitrator.ImageAdmissionAction.REJECT_LLM_BUSY
                                LlamaEngine.loadedModelId != null || llama?.isLoadedForImageArbitration() == true ->
                                    DualStackArbitrator.ImageAdmissionAction.UNLOAD_LLM_FIRST
                                else -> DualStackArbitrator.ImageAdmissionAction.PROCEED
                            }
                        },
                        unloadLlm = {
                            // H3 needs the whole phone: release the chat LLM before the ~21 GB stack loads.
                            tvStatus.setText(R.string.h3_video_unloading_chat)
                            val llama = LlamaEngine.getInstanceOrNull()
                            if (llama == null) {
                                true
                            } else {
                                ChatModelRelease.forImage(llama, cancelGenerationFirst = true)
                            }
                        },
                        onLlmUnloaded = {
                            runCatchingNonCancellation { System.gc() }
                        },
                        onBusy = { reason ->
                            val resId = if (reason == DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE) {
                                R.string.image_api_busy_interactive_conflict
                            } else {
                                R.string.image_llm_busy_conflict
                            }
                            CriticalLog.log("h3-video", "video lease rejected ($reason)")
                            throw VideoStartBlockedException(resId)
                        },
                        onUnloadFailed = {
                            throw VideoStartBlockedException(R.string.image_chat_release_failed)
                        },
                    ) {
                        if (ImageLocalApiController.isRunning || ImageLocalApiController.isBusy) {
                            throw VideoStartBlockedException(R.string.image_api_busy_interactive_conflict)
                        }
                        ImageIdleReleaseController.onDrawStarted()
                        idleDrawStarted = true
                        ImageLocalApiController.beginInteractiveEngineSession()
                        try {
                            tvStatus.setText(R.string.h3_video_loading)
                            val session = ImageModelSession.forModel(
                                applicationContext,
                                m,
                                // Both 4.5s and 6.6s exceed the 56-frame budget and need 4 GB.
                                maxVramOverride = "4",
                            )
                            if (!eng.canReuse(session)) {
                                if (eng.isLoaded) {
                                    eng.destroyIfLoaded()
                                    ImageLocalApiController.syncLoadedModelState()
                                }
                                val loaded = withContext(Dispatchers.IO) { eng.loadModel(session) }
                                if (!loaded) {
                                    loadFailedError = eng.lastError ?: "unknown"
                                    return@withVideoLease null
                                }
                                ImageLocalApiController.syncLoadedModelState()
                            }
                            ownedVideoSession = true
                            tvStatus.text = getString(
                                R.string.h3_video_generating_for,
                                frames / VIDEO_FPS.toFloat(),
                                estimatedMinutes(frames),
                            )
                            started = System.currentTimeMillis()
                            val seed = LlamaEngine.getImageGenSeed(applicationContext)
                            eng.generateVideo(
                                prompt = prompt,
                                width = VIDEO_WIDTH,
                                height = VIDEO_HEIGHT,
                                frames = frames,
                                fps = VIDEO_FPS,
                                steps = 2,
                                cfg = 1.0f,
                                seed = seed,
                                vaeTileSize = VAE_TILE_W,
                                vaeTileHeight = VAE_TILE_H,
                                temporalTiling = true,
                            )
                        } finally {
                            ImageLocalApiController.endInteractiveEngineSession()
                        }
                    }
                } finally {
                    // Always pair onDrawStarted() once the IMAGE lease is released so
                    // deferred low-memory/trim releases and idle TTL timers still fire
                    // on failure or cancellation (e.g., configuration recreation).
                    H3VideoSessionGuard.finalizeIdleReleaseAfterLease(
                        drawStarted = idleDrawStarted,
                        engineLoaded = eng.isLoaded,
                        engineDestroyed = eng.isDestroyed,
                        onStandaloneDrawFinished = { ImageIdleReleaseController.onStandaloneDrawFinished() },
                    )
                }
                if (loadFailedError != null) {
                    fail(getString(R.string.h3_video_load_failed, loadFailedError))
                    return@launch
                }
                if (result == null) {
                    fail(getString(R.string.h3_video_generate_failed, eng.lastError ?: "unknown"))
                    return@launch
                }
                tvStatus.setText(R.string.h3_video_muxing)
                val outDir = File(filesDir, H3VideoStoragePolicy.VIDEO_SUBDIR).apply { mkdirs() }
                val outFile = File(outDir, "h3_${started}_seed${result.seed}.mp4")
                val muxed = withContext(Dispatchers.IO) {
                    H3VideoMuxer.mux(
                        rgb = result.rgb,
                        width = result.width,
                        height = result.height,
                        frames = result.frames,
                        fps = result.fps,
                        pcm = result.pcm,
                        sampleRate = result.sampleRate,
                        channels = result.channels,
                        sampleCount = result.sampleCount,
                        outFile = outFile,
                    )
                }
                if (!muxed || !outFile.exists() || outFile.length() == 0L) {
                    withContext(Dispatchers.IO) {
                        runCatchingNonCancellation { outFile.delete() }
                    }
                    fail(getString(R.string.h3_video_mux_failed))
                    return@launch
                }
                val pruneResult = withContext(Dispatchers.IO) {
                    H3VideoStoragePolicy.prune(outDir, protectedFile = outFile)
                }
                if (pruneResult.deletedFiles > 0) {
                    CriticalLog.log(
                        "h3-video",
                        "pruned ${pruneResult.deletedFiles} old video(s) (${pruneResult.deletedBytes / (1024 * 1024)} MB), " +
                            "remaining=${pruneResult.remainingFiles}",
                    )
                }
                lastOutput = outFile
                val elapsedSec = TimeUnit.MILLISECONDS.toSeconds(System.currentTimeMillis() - started)
                val audioNote = if (result.sampleCount > 0L) {
                    getString(R.string.h3_video_audio_info, result.sampleRate, result.channels)
                } else {
                    ""
                }
                tvStatus.text = getString(
                    R.string.h3_video_done,
                    elapsedSec,
                    outFile.length() / (1024f * 1024f),
                    result.seed,
                    audioNote,
                )
                tvOutput.text = outFile.absolutePath
                tvOutput.visibility = View.VISIBLE
                btnSave.isEnabled = true
                btnSave.visibility = View.VISIBLE
                videoView.setVideoPath(outFile.absolutePath)
                val controller = MediaController(this@H3VideoActivity)
                controller.setAnchorView(videoView)
                videoView.setMediaController(controller)
                videoView.setOnPreparedListener { mp ->
                    mp.isLooping = true
                    videoView.start()
                }
                videoView.visibility = View.VISIBLE
            } catch (e: VideoStartBlockedException) {
                fail(getString(e.messageRes))
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "H3 video generation failed", e)
                fail(getString(R.string.h3_video_generate_failed, e.message ?: e.javaClass.simpleName))
            } finally {
                isGenerating = false
                setBusy(false)
            }
        }
    }

    private fun fail(message: String) {
        tvStatus.text = message
        Toast.makeText(this, message, Toast.LENGTH_LONG).show()
    }

    private fun setBusy(busy: Boolean) {
        progress.visibility = if (busy) View.VISIBLE else View.GONE
        btnGenerate.isEnabled = !busy
        btnGenerate.text = if (busy) {
            getString(R.string.h3_video_generating_short)
        } else {
            getString(R.string.h3_video_generate)
        }
        etPrompt.isEnabled = !busy
        for (i in 0 until framesToggle.childCount) {
            framesToggle.getChildAt(i).isEnabled = !busy
        }
    }

    private fun saveToGallery() {
        val src = lastOutput ?: return
        if (!src.exists()) return
        lifecycleScope.launch {
            val ok = withContext(Dispatchers.IO) {
                runCatchingNonCancellation { exportVideo(src) }.getOrDefault(false)
            }
            Toast.makeText(
                this@H3VideoActivity,
                if (ok) R.string.h3_video_saved else R.string.h3_video_save_failed,
                Toast.LENGTH_LONG,
            ).show()
        }
    }

    private fun exportVideo(src: File): Boolean {
        val name = "MobiInfer_H3_${System.currentTimeMillis()}.mp4"
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val values = ContentValues().apply {
                put(MediaStore.Video.Media.DISPLAY_NAME, name)
                put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/MobiInfer")
                put(MediaStore.Video.Media.IS_PENDING, 1)
            }
            val collection = MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
            val uri = contentResolver.insert(collection, values) ?: return false
            val copied = contentResolver.openOutputStream(uri)?.use { out ->
                src.inputStream().use { it.copyTo(out) }
                true
            } ?: false
            if (!copied) {
                runCatching { contentResolver.delete(uri, null, null) }
                return false
            }
            values.clear()
            values.put(MediaStore.Video.Media.IS_PENDING, 0)
            contentResolver.update(uri, values, null, null)
            return true
        }
        val dir = File(
            Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_MOVIES),
            "MobiInfer",
        )
        if (!dir.exists() && !dir.mkdirs()) return false
        src.copyTo(File(dir, name), overwrite = true)
        return true
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putBoolean(STATE_OWNED_VIDEO_SESSION, ownedVideoSession || isGenerating)
        lastOutput?.absolutePath?.let { outState.putString(STATE_LAST_OUTPUT_PATH, it) }
    }

    override fun onDestroy() {
        val action = H3VideoSessionGuard.decideDestroyAction(
            isChangingConfigurations = isChangingConfigurations,
            isGenerating = isGenerating,
            ownedVideoSession = ownedVideoSession,
            imageApiRunning = ImageLocalApiController.isRunning,
            imageApiBusy = ImageLocalApiController.isBusy,
            hasLoadedH3VideoSession = engine?.loadedSession?.h3Video == true,
        )
        when (action) {
            H3VideoSessionGuard.DestroyAction.NONE -> Unit
            H3VideoSessionGuard.DestroyAction.DEFER_RELEASE_UNTIL_IDLE,
            H3VideoSessionGuard.DestroyAction.RELEASE_IDLE_VIDEO_CONTEXT -> {
                engine?.requestDeferredVideoRelease(activeVideoSessionToken)
            }
        }
        generationJob?.cancel()
        super.onDestroy()
    }
}
