package com.mobiinfer.demo

import android.content.ContentValues
import android.content.res.Configuration
import android.graphics.Color
import android.graphics.drawable.ColorDrawable
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.appcompat.app.AppCompatActivity
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.platform.ComposeView
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import com.mobiinfer.demo.ui.theme.MobiColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.combine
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
        internal const val VIDEO_FRAMES_45S = 107
        internal const val VIDEO_FRAMES_66S = 158
        private const val TAG = "H3VideoActivity"
        private const val STATE_PROMPT = "h3_state_prompt"
        private const val STATE_FRAMES = "h3_state_frames"
        private const val STATE_OUTPUT = "h3_state_output"
        private const val STATE_STATUS = "h3_state_status"
        private const val VIDEO_WIDTH = 512
        private const val VIDEO_HEIGHT = 288
        private const val VIDEO_FRAMES_DEFAULT = VIDEO_FRAMES_66S
        private const val VIDEO_FPS = 24
        // Two 320 px tiles cover the 512 px frame with 128 px of overlap.
        private const val VAE_TILE_W = 320
        private const val VAE_TILE_H = 288
    }

    private var model: ModelInfo? = null
    private var engine: ImageEngine? = null
    private var generationJob: Job? = null
    private var isGenerating = false
    private var lastOutput: File? = null

    private var prompt by mutableStateOf("")
    private var selectedFrames by mutableIntStateOf(VIDEO_FRAMES_DEFAULT)
    private var isBusy by mutableStateOf(false)
    private var generateEnabled by mutableStateOf(false)
    private var sharedImageBusy by mutableStateOf(false)
    private var statusText by mutableStateOf("")
    private var videoPath by mutableStateOf<String?>(null)
    private var outputPath by mutableStateOf<String?>(null)
    private var saveVisible by mutableStateOf(false)
    private var saveEnabled by mutableStateOf(false)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // An HTP run can take ~10 minutes and must not hit the display timeout.
        window.addFlags(android.view.WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        configureSystemBars()

        val restoredPrompt = savedInstanceState?.getString(STATE_PROMPT)
        if (restoredPrompt != null) {
            prompt = restoredPrompt
        } else {
            prompt = getString(R.string.h3_video_prompt_default)
            val prefillPrompt = intent.getStringExtra(EXTRA_PROMPT)?.trim().orEmpty()
            if (prefillPrompt.isNotEmpty()) {
                prompt = prefillPrompt
            }
        }
        val restoredFrames = savedInstanceState?.getInt(STATE_FRAMES, 0) ?: 0
        if (restoredFrames == VIDEO_FRAMES_45S || restoredFrames == VIDEO_FRAMES_66S) {
            selectedFrames = restoredFrames
        }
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
            statusText = getString(R.string.h3_video_model_missing)
        } else if (!LlamaEngine.modelsExist(this, resolved)) {
            statusText = getString(R.string.h3_video_model_missing_named, resolved.displayName)
        } else {
            generateEnabled = true
            updateReadyStatus()
            val eng = ImageEngine.getInstance(applicationContext)
            engine = eng
            sharedImageBusy = DualStackArbitrator.isImageActive || eng.isGenerating ||
                eng.state.value is ImageState.LoadingModel
            lifecycleScope.launch {
                combine(DualStackArbitrator.activeStackFlow, eng.state) { _, state ->
                    DualStackArbitrator.isImageActive || eng.isGenerating ||
                        state is ImageState.Generating || state is ImageState.LoadingModel
                }.collect { sharedImageBusy = it }
            }
        }

        val restoredOutput = savedInstanceState?.getString(STATE_OUTPUT)?.let(::File)
        if (restoredOutput != null && restoredOutput.exists() && restoredOutput.length() > 0L) {
            lastOutput = restoredOutput
            outputPath = restoredOutput.absolutePath
            videoPath = restoredOutput.absolutePath
            saveVisible = true
            saveEnabled = true
            val restoredStatus = savedInstanceState.getString(STATE_STATUS)
            if (!restoredStatus.isNullOrBlank()) {
                statusText = restoredStatus
            }
        }

        setContentView(ComposeView(this).apply {
            setContent {
                H3VideoScreen(
                    prompt = prompt,
                    selectedFrames = selectedFrames,
                    busy = isBusy,
                    generateEnabled = generateEnabled && !sharedImageBusy,
                    statusText = statusText,
                    videoPath = videoPath,
                    outputPath = outputPath,
                    saveVisible = saveVisible,
                    saveEnabled = saveEnabled,
                    onPromptChange = { prompt = it },
                    onFramesSelected = { frames ->
                        if (!isBusy && frames != selectedFrames) {
                            selectedFrames = frames
                            updateReadyStatus()
                        }
                    },
                    onGenerate = { startGeneration() },
                    onBack = { finishOrWarn() },
                    onSave = { saveToGallery() },
                )
            }
        })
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
        val background = if (dark) MobiColors.Dark.background else MobiColors.Light.background
        window.setBackgroundDrawable(ColorDrawable(background.toArgb()))
        WindowInsetsControllerCompat(window, window.decorView).apply {
            isAppearanceLightStatusBars = !dark
            isAppearanceLightNavigationBars = !dark
        }
    }

    private fun updateReadyStatus() {
        if (!generateEnabled) return
        val m = model ?: return
        statusText = getString(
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
        if (!generateEnabled || isGenerating) return
        val m = model ?: return
        if (DualStackArbitrator.isImageActive || ImageEngine.getInstanceOrNull()?.isGenerating == true) {
            return
        }
        if (ImageLocalApiController.isRunning || ImageLocalApiController.isBusy ||
            ImageLocalApiController.isInteractiveEngineActive()
        ) {
            fail(getString(R.string.image_api_busy_interactive_conflict))
            return
        }
        val promptText = prompt.trim()
        if (promptText.isEmpty()) {
            Toast.makeText(this, R.string.h3_video_prompt_empty, Toast.LENGTH_SHORT).show()
            return
        }
        val frames = selectedFrames
        isGenerating = true
        updateBusy(true)
        statusText = getString(R.string.h3_video_unloading_chat)
        val job = lifecycleScope.launch(start = CoroutineStart.LAZY) {
            try {
                val eng = ImageEngine.getInstance(applicationContext)
                engine = eng
                val session = ImageModelSession.forModel(
                    applicationContext,
                    m,
                    // Both 4.5s and 6.6s exceed the 56-frame budget and need 4 GB.
                    maxVramOverride = "4",
                )
                val generated = DualStackArbitrator.withImageLease(
                    evaluateAdmission = {
                        checkImageAvailable(eng)
                        check(eng.awaitInitialized()) {
                            getString(R.string.h3_video_load_failed, eng.lastError ?: "unknown")
                        }
                        val llama = LlamaEngine.getInstanceOrNull()
                        when {
                            llama == null -> DualStackArbitrator.ImageAdmissionAction.PROCEED
                            llama.isLocalApiUserExposed || llama.isActivelyBusyForImageArbitration() ->
                                DualStackArbitrator.ImageAdmissionAction.REJECT_LLM_BUSY
                            llama.isLoadedForImageArbitration() ->
                                DualStackArbitrator.ImageAdmissionAction.UNLOAD_LLM_FIRST
                            else -> DualStackArbitrator.ImageAdmissionAction.PROCEED
                        }
                    },
                    unloadLlm = {
                        LlamaEngine.getInstanceOrNull()?.let { llama ->
                            ChatModelRelease.forImage(llama, cancelGenerationFirst = false)
                        } ?: true
                    },
                    onLlmUnloaded = { System.gc() },
                    onBusy = { reason ->
                        val message = if (reason == DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE) {
                            R.string.image_api_busy_interactive_conflict
                        } else {
                            R.string.image_llm_busy_conflict
                        }
                        throw IllegalStateException(getString(message))
                    },
                    onUnloadFailed = {
                        throw IllegalStateException(getString(R.string.image_chat_release_failed))
                    },
                ) {
                    checkImageAvailable(eng)
                    ImageLocalApiController.beginInteractiveEngineSession()
                    try {
                        check(TtsEngine.releaseIdleIfUnowned()) { getString(R.string.tts_generating) }
                        statusText = getString(R.string.h3_video_loading)
                        if (eng.isLoaded) eng.destroyIfLoaded()
                        if (!eng.loadModel(session)) {
                            fail(getString(R.string.h3_video_load_failed, eng.lastError ?: "unknown"))
                            return@withImageLease null
                        }
                        statusText = getString(
                            R.string.h3_video_generating_for,
                            frames / VIDEO_FPS.toFloat(),
                            estimatedMinutes(frames),
                        )
                        val started = System.currentTimeMillis()
                        val result = eng.generateVideo(
                            prompt = promptText,
                            width = VIDEO_WIDTH,
                            height = VIDEO_HEIGHT,
                            frames = frames,
                            fps = VIDEO_FPS,
                            steps = 2,
                            cfg = 1.0f,
                            seed = LlamaEngine.getImageGenSeed(applicationContext),
                            vaeTileSize = VAE_TILE_W,
                            vaeTileHeight = VAE_TILE_H,
                            temporalTiling = true,
                        )
                        if (result == null) {
                            fail(getString(R.string.h3_video_generate_failed, eng.lastError ?: "unknown"))
                            return@withImageLease null
                        }
                        started to result
                    } finally {
                        ImageLocalApiController.endInteractiveEngineSession()
                    }
                } ?: return@launch
                val (started, result) = generated
                statusText = getString(R.string.h3_video_muxing)
                val outDir = File(filesDir, "h3_videos").apply { mkdirs() }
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
                    fail(getString(R.string.h3_video_mux_failed))
                    return@launch
                }
                lastOutput = outFile
                val elapsedSec = TimeUnit.MILLISECONDS.toSeconds(System.currentTimeMillis() - started)
                val audioNote = if (result.sampleCount > 0L) {
                    getString(R.string.h3_video_audio_info, result.sampleRate, result.channels)
                } else {
                    ""
                }
                statusText = getString(
                    R.string.h3_video_done,
                    elapsedSec,
                    outFile.length() / (1024f * 1024f),
                    result.seed,
                    audioNote,
                )
                outputPath = outFile.absolutePath
                saveEnabled = true
                saveVisible = true
                videoPath = outFile.absolutePath
            } catch (e: CancellationException) {
                statusText = getString(R.string.reply_stopped)
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "H3 video generation failed", e)
                fail(getString(R.string.h3_video_generate_failed, e.message ?: e.javaClass.simpleName))
            } finally {
                isGenerating = false
                updateBusy(false)
                if (isDestroyed) releaseH3EngineIfFinished()
            }
        }
        generationJob = job
        GenerationForegroundService.track(this, GenerationForegroundServicePolicy.Task.VIDEO, job)
        job.start()
    }

    private fun checkImageAvailable(eng: ImageEngine) {
        check(!ImageLocalApiController.isRunning && !ImageLocalApiController.isBusy &&
            !ImageLocalApiController.isInteractiveEngineActive() &&
            !eng.isGenerating && eng.state.value !is ImageState.LoadingModel
        ) { getString(R.string.image_api_busy_interactive_conflict) }
    }

    private fun fail(message: String) {
        statusText = message
        if (!isDestroyed && !isFinishing && lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) {
            Toast.makeText(this, message, Toast.LENGTH_LONG).show()
        }
    }

    private fun updateBusy(busy: Boolean) {
        isBusy = busy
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
        outState.putString(STATE_PROMPT, prompt)
        outState.putInt(STATE_FRAMES, selectedFrames)
        outState.putString(STATE_OUTPUT, lastOutput?.absolutePath)
        if (!isGenerating) {
            outState.putString(STATE_STATUS, statusText)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        generationJob?.cancel()
        releaseH3EngineIfFinished()
    }

    private fun releaseH3EngineIfFinished() {
        if (isFinishing && !isChangingConfigurations && !ImageLocalApiController.isRunning &&
            !isGenerating && !DualStackArbitrator.isProcessImageBusy()
        ) {
            val eng = engine ?: return
            val loadedModelId = eng.loadedSession?.modelId ?: return
            if (loadedModelId == model?.id) DualStackArbitrator.destroyImageEngineAsync(eng)
        }
    }
}
