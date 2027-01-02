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
import java.util.UUID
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
                val started = System.currentTimeMillis()
                val request = ImageLocalApiServer.VideoRequest(
                    modelId = m.id, prompt = promptText, width = VIDEO_WIDTH, height = VIDEO_HEIGHT,
                    frames = frames, fps = VIDEO_FPS, seed = LlamaEngine.getImageGenSeed(applicationContext),
                    vaeTileSize = VAE_TILE_W, vaeTileHeight = VAE_TILE_H,
                )
                val requestedPath = File(File(filesDir, "h3_videos"), "h3_${UUID.randomUUID()}.mp4").absolutePath
                val enabled = ImageEngine.serverFirstVideoEnabled
                val endpoint = if (enabled) ImageLocalApiController.ensureSilentLoopbackListener(applicationContext) else null
                var lastProgressStage: Int? = null
                var lastProgressLabel: String? = null
                val progress: (Int, String?) -> Unit = { stage, label ->
                    if (stage != lastProgressStage || label != lastProgressLabel) {
                        lastProgressStage = stage
                        lastProgressLabel = label
                        runOnUiThread {
                            if (isGenerating && !isDestroyed) updateGenerationStatus(stage, label, frames)
                        }
                    }
                }
                val completed = if (ServerFirstMediaBridge.shouldUseServerFirst(enabled, endpoint)) {
                    try {
                        LocalImageVideoServerClient.streamVideoGeneration(requireNotNull(endpoint), request, requestedPath) { event ->
                            if (event is LocalImageVideoServerClient.Event.Progress) progress(event.stage, event.label)
                        }
                    } catch (_: LocalImageVideoServerClient.ListenerUnavailable) {
                        null
                    }
                } else null
                val result = if (completed == null) {
                    ImageLocalApiController.generateVideoDirect(applicationContext, request, requestedPath, progress)
                } else null
                val outFile = File(completed?.filePath ?: requireNotNull(result?.filePath))
                val seed = completed?.seed ?: requireNotNull(result).seedUsed
                val sampleRate = completed?.sampleRate ?: result?.sampleRate
                val channels = completed?.channels ?: result?.channels
                lastOutput = outFile
                val elapsedSec = TimeUnit.MILLISECONDS.toSeconds(System.currentTimeMillis() - started)
                val audioNote = if (sampleRate != null && channels != null) {
                    getString(R.string.h3_video_audio_info, sampleRate, channels)
                } else {
                    ""
                }
                statusText = getString(
                    R.string.h3_video_done,
                    elapsedSec,
                    outFile.length() / (1024f * 1024f),
                    seed,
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
                val code = when (e) {
                    is LocalImageVideoServerClient.MediaException -> e.error.code
                    is ImageLocalApiServer.HttpError -> e.errorCode
                    else -> null
                }
                val detail = when (code) {
                    "llm_busy" -> getString(R.string.image_llm_busy_conflict)
                    "engine_busy" -> getString(R.string.image_api_busy_interactive_conflict)
                    "tts_busy" -> getString(R.string.tts_generating)
                    else -> e.message ?: e.javaClass.simpleName
                }
                val message = if (code == "model_load_failed") getString(R.string.h3_video_load_failed, detail)
                    else getString(R.string.h3_video_generate_failed, detail)
                fail(message)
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

    private fun updateGenerationStatus(stage: Int, label: String?, frames: Int) {
        val next = when {
            label == "muxing" -> getString(R.string.h3_video_muxing)
            stage == ImageEngine.STAGE_LOADING -> getString(R.string.h3_video_loading)
            stage in ImageEngine.STAGE_ENCODING..ImageEngine.STAGE_DECODING -> getString(
                R.string.h3_video_generating_for, frames / VIDEO_FPS.toFloat(), estimatedMinutes(frames),
            )
            else -> return
        }
        if (statusText != next) statusText = next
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
            val eng = ImageEngine.getInstanceOrNull() ?: return
            val loadedModelId = eng.loadedSession?.modelId ?: return
            if (loadedModelId == model?.id) DualStackArbitrator.destroyImageEngineAsync(eng)
        }
    }
}
