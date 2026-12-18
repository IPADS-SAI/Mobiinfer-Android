package com.mobiinfer.demo

import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.View
import android.widget.ImageButton
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding
import androidx.lifecycle.lifecycleScope
import com.google.android.material.button.MaterialButton
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.google.android.material.slider.Slider
import com.google.android.material.textfield.TextInputEditText
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class TtsActivity : AppCompatActivity() {

    companion object {
        private val TAG = TtsActivity::class.java.simpleName
        private const val TTS_MAX_CHARS = 500
        private const val MAX_WAV_PCM_BYTES = 256L * 1024L * 1024L
    }

    private lateinit var etText: TextInputEditText
    private lateinit var btnPlayRef: MaterialButton
    private lateinit var btnClearRef: MaterialButton
    private lateinit var tvRefInfo: TextView
    private lateinit var sliderCfg: Slider
    private lateinit var tvCfgValue: TextView
    private lateinit var sliderTimesteps: Slider
    private lateinit var tvTimestepsValue: TextView
    private lateinit var tvTimestepsHint: TextView
    private lateinit var btnGenerate: MaterialButton
    private lateinit var progressGenerate: LinearProgressIndicator
    private lateinit var tvStatus: TextView
    private lateinit var cardPlayback: View
    private lateinit var btnPlayPause: MaterialButton
    private lateinit var tvPlayTime: TextView
    private lateinit var sliderPlayback: Slider

    private lateinit var btnPresetFemale: MaterialButton
    private lateinit var btnPresetMale: MaterialButton

    private lateinit var engine: TtsEngine
    private var referenceWavFile: File? = null
    private var isGenerating = false
    private var isCancelling = false
    private var generationJob: Job? = null
    private var createdWithLocale: String? = null
    private var loadedTtsModelId: String? = null

    // Playback
    private var audioTrack: AudioTrack? = null
    private var isPlaying = false
    private var isPlaybackPaused = false
    private var playbackFramesTotal = 0
    private var playbackSampleRate = 48000
    private var generatedWavPath: String? = null
    private var playbackHandler = Handler(Looper.getMainLooper())
    private var playbackTicker: Runnable? = null
    private var playbackLoadJob: Job? = null
    private var generatedDurationMs = 0
    private var playbackLoadToken = 0L

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        createdWithLocale = LocaleManager.currentLanguage(this).tag
        setContentView(R.layout.activity_tts)

        // targetSdk 35+ enforces edge-to-edge on Android 15+; handle both the
        // system bars and the IME explicitly instead of relying on the no-op
        // decorFitsSystemWindows(true).
        WindowCompat.setDecorFitsSystemWindows(window, false)
        val root = findViewById<View>(android.R.id.content)
        ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
            val sysBars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            val ime = insets.getInsets(WindowInsetsCompat.Type.ime())
            v.updatePadding(
                left = sysBars.left,
                top = sysBars.top,
                right = sysBars.right,
                bottom = maxOf(sysBars.bottom, ime.bottom)
            )
            insets
        }

        initViews()
        setupListeners()
        initEngine()
    }

    private fun initViews() {
        etText = findViewById(R.id.et_tts_text)
        etText.filters = arrayOf(android.text.InputFilter.LengthFilter(TTS_MAX_CHARS))
        btnPlayRef = findViewById(R.id.btn_play_ref)
        btnClearRef = findViewById(R.id.btn_clear_ref)
        btnPresetFemale = findViewById(R.id.btn_preset_female)
        btnPresetMale = findViewById(R.id.btn_preset_male)
        tvRefInfo = findViewById(R.id.tv_ref_audio_info)
        sliderCfg = findViewById(R.id.slider_cfg)
        tvCfgValue = findViewById(R.id.tv_cfg_value)
        sliderTimesteps = findViewById(R.id.slider_timesteps)
        tvTimestepsValue = findViewById(R.id.tv_timesteps_value)
        tvTimestepsHint = findViewById(R.id.tv_timesteps_hint)
        btnGenerate = findViewById(R.id.btn_generate)
        progressGenerate = findViewById(R.id.progress_generate)
        tvStatus = findViewById(R.id.tv_status)
        cardPlayback = findViewById(R.id.card_playback)
        btnPlayPause = findViewById(R.id.btn_play_pause)
        tvPlayTime = findViewById(R.id.tv_play_time)
        sliderPlayback = findViewById(R.id.slider_playback)

        findViewById<ImageButton>(R.id.btn_model_manager).setOnClickListener {
            startActivity(Intent(this, ModelManagerActivity::class.java))
        }
    }

    private fun setupListeners() {
        findViewById<com.google.android.material.appbar.MaterialToolbar>(R.id.toolbar).setNavigationOnClickListener {
            finish()
        }

        sliderCfg.addOnChangeListener { _, value, _ ->
            tvCfgValue.text = "%.1f".format(value)
        }
        sliderTimesteps.addOnChangeListener { _, value, _ ->
            val steps = value.toInt()
            tvTimestepsValue.text = steps.toString()
            tvTimestepsHint.visibility = if (steps > 8) View.VISIBLE else View.GONE
        }

        findViewById<MaterialButton>(R.id.btn_import_ref).setOnClickListener {
            chooseReferenceAudio.launch(arrayOf("audio/*"))
        }

        btnPlayRef.setOnClickListener {
            referenceWavFile?.let { playWavFile(it.absolutePath) }
        }

        btnClearRef.setOnClickListener {
            referenceWavFile?.delete()
            referenceWavFile = null
            updateRefAudioUI()
        }

        btnPresetFemale.setOnClickListener { selectPresetRefAudio("默认女声.wav") }
        btnPresetMale.setOnClickListener { selectPresetRefAudio("默认男声.wav") }

        btnGenerate.setOnClickListener {
            if (isGenerating) {
                cancelGeneration()
            } else {
                doGenerate()
            }
        }

        btnPlayPause.setOnClickListener {
            if (isPlaying) pausePlayback() else resumeOrStartPlayback()
        }

        sliderPlayback.addOnChangeListener { _, value, fromUser ->
            if (fromUser && generatedDurationMs > 0) {
                seekPlaybackTo(value / 100f)
            }
        }
    }

    private fun initEngine() {
        lifecycleScope.launch(Dispatchers.Default) {
            engine = TtsEngine.getInstance(this@TtsActivity)
            withContext(Dispatchers.Main) {
                observeEngineState()
                // Wait for Initializing to finish (native lib loaded), then load model
                loadTtsModels()
            }
        }
    }

    private fun loadTtsModels() {
        lifecycleScope.launch {
            try {
                // Brief delay for async init (native lib loading) to complete
                delay(300)

                val currentState = engine.state.value
                if (currentState is TtsState.Error) {
                    Toast.makeText(this@TtsActivity,
                        getString(R.string.tts_error, (currentState as TtsState.Error).exception.message),
                        Toast.LENGTH_LONG).show()
                    return@launch
                }

                // Check if model files exist
                val ctx = applicationContext
                val model = LlamaEngine.getSelectedModel(ctx)
                val baseLmFile = File(LlamaEngine.modelPath(ctx))
                val acousticFile = File(LlamaEngine.acousticPath(ctx) ?: "")
                val baseLmMissing = !baseLmFile.exists()
                val acousticMissing = model.acousticFileName != null && !acousticFile.exists()

                if (baseLmMissing || acousticMissing) {
                    promptDownloadModels(baseLmMissing, acousticMissing)
                    return@launch
                }

                // Load model on IO thread
                loadedTtsModelId = model.id
                withContext(Dispatchers.Default) {
                    val ok = engine.loadModel()
                    withContext(Dispatchers.Main) {
                        if (!ok) {
                            Toast.makeText(this@TtsActivity,
                                R.string.tts_model_load_failed, Toast.LENGTH_LONG).show()
                        }
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Error in loadTtsModels", e)
            }
        }
    }

    private fun promptDownloadModels(baseLmMissing: Boolean, acousticMissing: Boolean) {
        val message = when {
            baseLmMissing && acousticMissing ->
                getString(R.string.download_prompt_all_missing)
            baseLmMissing ->
                getString(R.string.tts_baselm_missing)
            else ->
                getString(R.string.tts_acoustic_missing)
        }
        AlertDialog.Builder(this)
            .setTitle(R.string.tts_download_prompt_title)
            .setMessage(message)
            .setCancelable(false)
            .setPositiveButton(R.string.go_download) { _, _ ->
                startActivity(Intent(this, ModelManagerActivity::class.java))
                finish()
            }
            .setNegativeButton(R.string.cancel) { _, _ ->
                Toast.makeText(this, R.string.tts_download_prompt_message, Toast.LENGTH_LONG).show()
            }
            .show()
    }

    private fun observeEngineState() {
        lifecycleScope.launch {
            engine.state.collect { state ->
                when (state) {
                    is TtsState.Uninitialized, is TtsState.Initializing -> {
                        btnGenerate.isEnabled = false
                    }
                    is TtsState.LoadingModel -> {
                        btnGenerate.isEnabled = false
                        progressGenerate.visibility = View.VISIBLE
                        tvStatus.visibility = View.VISIBLE
                        tvStatus.setText(R.string.tts_loading_model)
                    }
                    is TtsState.Ready -> {
                        isGenerating = false
                        isCancelling = false
                        btnGenerate.isEnabled = true
                        btnGenerate.setText(R.string.tts_generate)
                        progressGenerate.visibility = View.GONE
                        tvStatus.visibility = View.GONE
                    }
                    is TtsState.Generating -> {
                        isGenerating = true
                        btnGenerate.isEnabled = !isCancelling
                        btnGenerate.setText(if (isCancelling) R.string.tts_cancelling else R.string.tts_cancel)
                        progressGenerate.visibility = View.VISIBLE
                        tvStatus.visibility = View.VISIBLE
                        tvStatus.setText(if (isCancelling) R.string.tts_cancelling else R.string.tts_generating)
                    }
                    is TtsState.Error -> {
                        isGenerating = false
                        isCancelling = false
                        btnGenerate.isEnabled = true
                        btnGenerate.setText(R.string.tts_generate)
                        progressGenerate.visibility = View.GONE
                        tvStatus.visibility = View.VISIBLE
                        tvStatus.text = getString(R.string.tts_error, state.exception.message)
                    }
                }
            }
        }
    }

    private val chooseReferenceAudio =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri != null) importReferenceAudio(uri)
        }

    private fun importReferenceAudio(uri: Uri) {
        lifecycleScope.launch {
            var destination: File? = null
            try {
                val durationMs = withContext(Dispatchers.IO) {
                    destination = File.createTempFile("ref_audio_", ".wav", cacheDir)
                    val input = checkNotNull(contentResolver.openInputStream(uri))
                    input.use { source ->
                        destination!!.outputStream().use { target -> source.copyTo(target) }
                    }
                    getWavDurationMs(destination!!).also { require(it > 0) }
                }
                referenceWavFile?.delete()
                referenceWavFile = destination
                btnPresetMale.isChecked = false
                btnPresetFemale.isChecked = false
                showReferenceAudio(destination!!, durationMs)
            } catch (e: Exception) {
                runCatching { destination?.delete() }
                if (e is kotlinx.coroutines.CancellationException) throw e
                Log.w(TAG, "Could not import reference WAV", e)
                Toast.makeText(this@TtsActivity, R.string.tts_import_ref_failed, Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun showReferenceAudio(file: File, durationMs: Int) {
        tvRefInfo.visibility = View.VISIBLE
        tvRefInfo.text = getString(R.string.tts_ref_audio_info, durationMs / 1000.0, file.length() / 1024)
        updateRefAudioUI()
    }

    private fun updateRefAudioUI() {
        val hasRef = referenceWavFile?.exists() == true
        btnClearRef.visibility = if (hasRef) View.VISIBLE else View.GONE
        btnPlayRef.visibility = if (hasRef) View.VISIBLE else View.GONE
        if (!hasRef) {
            tvRefInfo.visibility = View.GONE
        }
    }

    private fun selectPresetRefAudio(assetName: String) {
        // Clear previous reference
        referenceWavFile?.delete()

        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val destFile = File(cacheDir, "preset_$assetName")
                destFile.parentFile?.mkdirs()

                // Copy from assets
                assets.open("ref_audios/$assetName").use { input ->
                    destFile.outputStream().use { output ->
                        input.copyTo(output)
                    }
                }

                val durMs = getWavDurationMs(destFile)
                withContext(Dispatchers.Main) {
                    referenceWavFile = destFile
                    showReferenceAudio(destFile, durMs)

                    // Highlight the selected preset (filename always uses Chinese characters)
                    val isFemale = assetName == "默认女声.wav"
                    btnPresetFemale.isChecked = isFemale
                    btnPresetMale.isChecked = !isFemale
                }
            } catch (e: Exception) {
                Log.e(TAG, "Failed to copy preset: $assetName", e)
                withContext(Dispatchers.Main) {
                    Toast.makeText(this@TtsActivity,
                        getString(R.string.tts_preset_load_failed, e.message ?: ""), Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    private fun doGenerate() {
        if (isGenerating) return
        if (isCancelling) {
            Toast.makeText(this, R.string.tts_cancelling, Toast.LENGTH_SHORT).show()
            return
        }
        val text = etText.text.toString().trim()
        if (text.isEmpty()) {
            Toast.makeText(this, R.string.tts_text_empty, Toast.LENGTH_SHORT).show()
            return
        }

        stopPlayback()
        val outputDir = File(cacheDir, "tts_output")
        outputDir.mkdirs()
        val outputFile = File(outputDir, "tts_${System.currentTimeMillis()}.wav")
        generatedWavPath = outputFile.absolutePath

        val cfg = sliderCfg.value
        val steps = sliderTimesteps.value.toInt()
        val refPath = referenceWavFile?.absolutePath
        isCancelling = false

        generationJob = lifecycleScope.launch(Dispatchers.Default) {
            try {
                val ok = engine.generate(text, cfg, steps, refPath, outputFile.absolutePath)
                withContext(Dispatchers.Main) {
                    if (engine.wasLastGenerationCancelled()) {
                        engine.clearGenerationCancelled()
                        isCancelling = false
                        isGenerating = false
                        generationJob = null
                        btnGenerate.isEnabled = true
                        btnGenerate.setText(R.string.tts_generate)
                        progressGenerate.visibility = View.GONE
                        tvStatus.setText(R.string.tts_cancelled)
                    } else {
                        onGenerationComplete(ok, outputFile)
                    }
                }
            } catch (e: kotlinx.coroutines.CancellationException) {
                // Screen left while generating; do not touch UI from here.
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "TTS generation threw", e)
                withContext(Dispatchers.Main) {
                    isCancelling = false
                    isGenerating = false
                    generationJob = null
                    btnGenerate.isEnabled = true
                    btnGenerate.setText(R.string.tts_generate)
                    progressGenerate.visibility = View.GONE
                    tvStatus.setText(R.string.tts_generate_failed)
                    Toast.makeText(this@TtsActivity, R.string.tts_generate_failed, Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun cancelGeneration() {
        // The native call is blocking and cannot be interrupted; mark it as
        // cancelled and keep the button disabled until the engine returns so a
        // second tap cannot race a non-Ready engine state.
        engine.cancelGeneration()
        isCancelling = true
        btnGenerate.isEnabled = false
        btnGenerate.setText(R.string.tts_cancelling)
        tvStatus.visibility = View.VISIBLE
        tvStatus.setText(R.string.tts_cancelling)
        progressGenerate.visibility = View.VISIBLE
        Toast.makeText(this, R.string.tts_cancelled, Toast.LENGTH_SHORT).show()
    }

    private fun onGenerationComplete(ok: Boolean, outputFile: File) {
        generationJob = null
        isGenerating = false
        isCancelling = false
        btnGenerate.isEnabled = true
        btnGenerate.setText(R.string.tts_generate)
        progressGenerate.visibility = View.GONE
        if (ok && outputFile.exists() && outputFile.length() > 0) {
            tvStatus.visibility = View.GONE
            cardPlayback.visibility = View.VISIBLE
            generatedDurationMs = getWavDurationMs(outputFile)
            sliderPlayback.value = 0f
            updatePlaybackTime(0)
            Toast.makeText(this, R.string.tts_generate_done, Toast.LENGTH_SHORT).show()
        } else {
            tvStatus.visibility = View.VISIBLE
            tvStatus.setText(R.string.tts_generate_failed)
            Toast.makeText(this, R.string.tts_generate_failed, Toast.LENGTH_LONG).show()
        }
    }

    private fun resumeOrStartPlayback() {
        if (isPlaying) return
        val track = audioTrack
        if (track != null) {
            try {
                if (!isPlaybackPaused || track.playbackHeadPosition >= playbackFramesTotal) {
                    if (track.playbackHeadPosition >= playbackFramesTotal) {
                        track.pause()
                        track.setPlaybackHeadPosition(0)
                    }
                }
                track.play()
                isPlaying = true
                isPlaybackPaused = false
                btnPlayPause.setIconResource(R.drawable.ic_pause)
                startPlaybackTicker()
            } catch (e: Exception) {
                Log.w(TAG, "resumePlayback error", e)
                playWavFile(generatedWavPath ?: return)
            }
            return
        }
        generatedWavPath?.let { playWavFile(it) }
    }

    private fun playWavFile(path: String) {
        stopPlayback()
        val token = ++playbackLoadToken
        playbackLoadJob = lifecycleScope.launch {
            val wav = withContext(Dispatchers.IO) {
                try {
                    parseWavForPlayback(File(path))
                } catch (e: kotlinx.coroutines.CancellationException) {
                    throw e
                } catch (e: Exception) {
                    Log.w(TAG, "Could not parse WAV: $path", e)
                    null
                }
            }
            if (token != playbackLoadToken) return@launch
            if (wav == null) {
                Toast.makeText(this@TtsActivity, R.string.tts_play_failed, Toast.LENGTH_SHORT).show()
                return@launch
            }
            try {
                val channelMask = if (wav.channels == 1)
                    AudioFormat.CHANNEL_OUT_MONO else AudioFormat.CHANNEL_OUT_STEREO
                val audioEncoding = if (wav.bitsPerSample == 16)
                    AudioFormat.ENCODING_PCM_16BIT else AudioFormat.ENCODING_PCM_8BIT
                val minBuf = AudioTrack.getMinBufferSize(wav.sampleRate, channelMask, audioEncoding)
                val bufferSize = maxOf(if (minBuf > 0) minBuf else 0, wav.pcm.size)
                val track = AudioTrack(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build(),
                    AudioFormat.Builder()
                        .setSampleRate(wav.sampleRate)
                        .setChannelMask(channelMask)
                        .setEncoding(audioEncoding)
                        .build(),
                    bufferSize,
                    AudioTrack.MODE_STATIC,
                    0
                )
                if (track.state != AudioTrack.STATE_INITIALIZED) {
                    track.release()
                    Toast.makeText(this@TtsActivity, R.string.tts_play_failed, Toast.LENGTH_SHORT).show()
                    return@launch
                }
                track.write(wav.pcm, 0, wav.pcm.size)
                if (token != playbackLoadToken) {
                    track.release()
                    return@launch
                }
                audioTrack = track
                playbackSampleRate = wav.sampleRate
                val bytesPerFrame = (wav.bitsPerSample / 8) * wav.channels
                playbackFramesTotal = if (bytesPerFrame > 0) wav.pcm.size / bytesPerFrame else 0
                generatedDurationMs = if (wav.sampleRate > 0) {
                    (playbackFramesTotal.toLong() * 1000L / wav.sampleRate).toInt()
                } else 0
                isPlaying = true
                isPlaybackPaused = false
                btnPlayPause.setIconResource(R.drawable.ic_pause)
                sliderPlayback.value = 0f
                updatePlaybackTime(0)
                track.play()
                startPlaybackTicker()
            } catch (e: Exception) {
                Log.e(TAG, "playWavFile failed", e)
                stopPlayback()
                Toast.makeText(this@TtsActivity, getString(R.string.tts_play_failed, e.message), Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun startPlaybackTicker() {
        stopPlaybackTicker()
        val ticker = object : Runnable {
            override fun run() {
                val track = audioTrack ?: return
                if (!isPlaying) return
                val frames = try {
                    track.playbackHeadPosition
                } catch (e: Exception) {
                    Log.w(TAG, "playbackHeadPosition failed", e)
                    return
                }
                updatePlaybackTime(frames)
                if (frames >= playbackFramesTotal) {
                    stopPlayback()
                } else {
                    playbackHandler.postDelayed(this, 120L)
                }
            }
        }
        playbackTicker = ticker
        playbackHandler.post(ticker)
    }

    private fun stopPlaybackTicker() {
        playbackTicker?.let { playbackHandler.removeCallbacks(it) }
        playbackTicker = null
    }

    private fun updatePlaybackTime(frames: Int) {
        val elapsedMs = if (playbackSampleRate > 0) {
            frames.toLong() * 1000L / playbackSampleRate
        } else 0L
        val duration = generatedDurationMs.coerceAtLeast(0)
        val percent = if (duration > 0) {
            (elapsedMs.toFloat() / duration * 100f).coerceIn(0f, 100f)
        } else 0f
        if (sliderPlayback.value != percent) sliderPlayback.value = percent
        val emin = elapsedMs / 60000
        val esec = (elapsedMs % 60000) / 1000
        val dmin = duration / 60000
        val dsec = (duration % 60000) / 1000
        tvPlayTime.text = String.format("%d:%02d / %d:%02d", emin, esec, dmin, dsec)
    }

    private fun seekPlaybackTo(fraction: Float) {
        val track = audioTrack ?: return
        val target = (fraction.coerceIn(0f, 1f) * playbackFramesTotal).toInt()
            .coerceIn(0, playbackFramesTotal)
        try {
            val wasPlaying = isPlaying
            track.pause()
            var status = track.setPlaybackHeadPosition(target)
            if (status != AudioTrack.SUCCESS) {
                // Static tracks need a stop + reload before the head can move.
                track.stop()
                track.reloadStaticData()
                status = track.setPlaybackHeadPosition(target)
            }
            if (status != AudioTrack.SUCCESS) {
                Log.w(TAG, "setPlaybackHeadPosition rejected target=$target status=$status")
            }
            updatePlaybackTime(target)
            if (wasPlaying) {
                track.play()
            } else {
                isPlaybackPaused = true
                isPlaying = false
            }
        } catch (e: Exception) {
            Log.w(TAG, "seekPlaybackTo error", e)
            updatePlaybackTime(target)
        }
    }

    private fun pausePlayback() {
        try {
            audioTrack?.let {
                if (it.state == AudioTrack.STATE_INITIALIZED) it.pause()
            }
        } catch (e: Exception) {
            Log.w(TAG, "pausePlayback error", e)
        }
        isPlaying = false
        isPlaybackPaused = audioTrack != null
        stopPlaybackTicker()
        btnPlayPause.setIconResource(R.drawable.ic_play_arrow)
    }

    private fun stopPlayback() {
        playbackLoadToken++
        playbackLoadJob?.cancel()
        playbackLoadJob = null
        stopPlaybackTicker()
        try {
            audioTrack?.let {
                if (it.state == AudioTrack.STATE_INITIALIZED) {
                    it.pause()
                    it.flush()
                }
                it.release()
            }
        } catch (e: Exception) {
            Log.w(TAG, "stopPlayback error", e)
        } finally {
            audioTrack = null
            isPlaying = false
            isPlaybackPaused = false
            btnPlayPause.setIconResource(R.drawable.ic_play_arrow)
        }
    }

    private data class WavPlayback(
        val sampleRate: Int,
        val channels: Int,
        val bitsPerSample: Int,
        val pcm: ByteArray,
    )

    private fun parseWavForPlayback(file: File): WavPlayback? {
        if (!file.exists() || file.length() <= 44) return null
        java.io.RandomAccessFile(file, "r").use { raf ->
            val headerSize = minOf(file.length(), 65536L).toInt()
            val header = ByteArray(headerSize)
            raf.readFully(header)
            if (String(header, 0, 4, Charsets.US_ASCII) != "RIFF" ||
                String(header, 8, 4, Charsets.US_ASCII) != "WAVE") return null
            var pos = 12
            var audioFormat = 0
            var channels = 0
            var sampleRate = 0
            var bits = 0
            var dataOffset = -1
            var dataSize = 0L
            while (pos + 8 <= headerSize) {
                val id = String(header, pos, 4, Charsets.US_ASCII)
                val size = (header[pos + 4].toLong() and 0xFF) or
                    ((header[pos + 5].toLong() and 0xFF) shl 8) or
                    ((header[pos + 6].toLong() and 0xFF) shl 16) or
                    ((header[pos + 7].toLong() and 0xFF) shl 24)
                if (id == "fmt " && pos + 24 <= headerSize) {
                    audioFormat = (header[pos + 8].toInt() and 0xFF) or
                        ((header[pos + 9].toInt() and 0xFF) shl 8)
                    channels = (header[pos + 10].toInt() and 0xFF) or
                        ((header[pos + 11].toInt() and 0xFF) shl 8)
                    sampleRate = (header[pos + 12].toInt() and 0xFF) or
                        ((header[pos + 13].toInt() and 0xFF) shl 8) or
                        ((header[pos + 14].toInt() and 0xFF) shl 16) or
                        ((header[pos + 15].toInt() and 0xFF) shl 24)
                    bits = (header[pos + 22].toInt() and 0xFF) or
                        ((header[pos + 23].toInt() and 0xFF) shl 8)
                } else if (id == "data") {
                    dataOffset = pos + 8
                    dataSize = size
                    break
                }
                if (size < 0) break
                val padded = 8 + size + (size and 1L)
                if (padded <= 8 || pos + padded > headerSize) break
                pos += padded.toInt()
            }
            if (audioFormat != 1 || channels !in 1..2 || sampleRate <= 0 ||
                bits !in listOf(8, 16) || dataOffset < 0) {
                Log.e(TAG, "Unsupported WAV format: fmt=$audioFormat ch=$channels sr=$sampleRate bits=$bits")
                return null
            }
            val available = file.length() - dataOffset
            val bytesToRead = if (dataSize > 0) minOf(dataSize, available) else available
            if (bytesToRead <= 0 || bytesToRead > MAX_WAV_PCM_BYTES) {
                Log.e(TAG, "WAV data size unusable: $bytesToRead")
                return null
            }
            val pcm = ByteArray(bytesToRead.toInt())
            raf.seek(dataOffset.toLong())
            raf.readFully(pcm)
            return WavPlayback(sampleRate, channels, bits, pcm)
        }
    }

    private fun getWavDurationMs(file: File): Int {
        return try {
            val header = ByteArray(44)
            file.inputStream().use { java.io.DataInputStream(it).readFully(header) }
            if (String(header, 0, 4, Charsets.US_ASCII) != "RIFF" ||
                String(header, 8, 8, Charsets.US_ASCII) != "WAVEfmt " ||
                header[20].toInt() != 1 || header[21].toInt() != 0
            ) return 0
            val sampleRate = ((header[27].toInt() and 0xFF) shl 24) or
                             ((header[26].toInt() and 0xFF) shl 16) or
                             ((header[25].toInt() and 0xFF) shl 8) or
                             (header[24].toInt() and 0xFF)
            val numChannels = ((header[23].toInt() and 0xFF) shl 8) or
                              (header[22].toInt() and 0xFF)
            val bits = (header[34].toInt() and 0xFF) or ((header[35].toInt() and 0xFF) shl 8)
            val dataSize = file.length() - 44
            if (dataSize <= 0 || sampleRate <= 0 || numChannels !in 1..2 || bits !in listOf(8, 16)) 0
            else ((dataSize * 1000) / (sampleRate.toLong() * numChannels * (bits / 8))).toInt()
        } catch (e: Exception) {
            0
        }
    }

    override fun onResume() {
        super.onResume()
        // If user switched language in ModelManagerActivity, restart seamlessly.
        val currentTag = LocaleManager.currentLanguage(this).tag
        if (createdWithLocale != null && createdWithLocale != currentTag) {
            LocaleManager.recreateSeamlessly(this)
            return
        }
        // If user switched to a non-TTS model from ModelManagerActivity,
        // redirect back to MainActivity.
        val selected = LlamaEngine.getSelectedModel(applicationContext)
        if (!selected.isTts) {
            val intent = Intent(this, MainActivity::class.java)
            intent.flags = Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP
            startActivity(intent)
            finish()
            return
        }
        // A different TTS checkpoint was selected in Model Manager: restart
        // the screen so the engine is torn down and the new checkpoint loads.
        val loadedId = loadedTtsModelId
        if (loadedId != null && loadedId != selected.id) {
            finish()
            startActivity(Intent(this, TtsActivity::class.java))
            @Suppress("DEPRECATION")
            overridePendingTransition(0, 0)
        }
    }

    override fun onDestroy() {
        stopPlayback()
        if (isFinishing && ::engine.isInitialized) {
            engine.destroy()
        }
        super.onDestroy()
    }
}
