package com.mobiinfer.demo

import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.util.Log
import android.view.View
import android.widget.ImageButton
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.annotation.MainThread
import androidx.annotation.StringRes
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
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class TtsActivity : AppCompatActivity() {

    companion object {
        private val TAG = TtsActivity::class.java.simpleName
        private var activeInstanceCount = 0

        @StringRes
        internal fun resolveArbitrationFeedbackRes(
            decision: EngineCapabilityArbitrator.ArbitrationDecision?,
        ): Int? {
            if (decision == null) return null
            val reasons = decision.reasons
            return when {
                EngineCapabilityArbitrator.ArbitrationReason.UNSUPPORTED_ABI in reasons ||
                    EngineCapabilityArbitrator.ArbitrationReason.SDK_TOO_LOW in reasons ->
                    R.string.model_activation_unsupported
                EngineCapabilityArbitrator.ArbitrationReason.PEER_IMAGE_BUSY in reasons ->
                    R.string.image_api_busy_interactive_conflict
                EngineCapabilityArbitrator.ArbitrationReason.PEER_LLM_BUSY in reasons ||
                    EngineCapabilityArbitrator.ArbitrationReason.BACKEND_QUARANTINED in reasons ||
                    EngineCapabilityArbitrator.ArbitrationReason.RUNTIME_UNAVAILABLE in reasons ->
                    R.string.model_activation_temporary
                EngineCapabilityArbitrator.ArbitrationReason.PROBE_PENDING in reasons ->
                    R.string.model_activation_checking
                EngineCapabilityArbitrator.ArbitrationReason.RAM_TIER_TOO_LOW in reasons ||
                    EngineCapabilityArbitrator.ArbitrationReason.RAM_TIER_CONSTRAINED in reasons ||
                    EngineCapabilityArbitrator.ArbitrationReason.HYPEROS_DMABUF_CAPPED in reasons ||
                    EngineCapabilityArbitrator.ArbitrationReason.OS_LOW_MEMORY in reasons ||
                    EngineCapabilityArbitrator.ArbitrationReason.AVAILABLE_RAM_BELOW_WINDOW in reasons ->
                    R.string.model_activation_large_weights
                !decision.isPermitted -> R.string.tts_model_load_failed
                else -> null
            }
        }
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
    private var generationJob: Job? = null
    private val localeSync = LocaleSyncDelegate()

    // Playback
    private var playbackJob: Job? = null
    private var isPlaying = false
    private var generatedWavPath: String? = null
    private var generatedDurationMs = 0

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        activeInstanceCount++
        localeSync.onCreate(this)
        setContentView(R.layout.activity_tts)

        WindowCompat.setDecorFitsSystemWindows(window, true)
        val root = findViewById<View>(android.R.id.content)
        ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
            val sysBars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            val ime = insets.getInsets(WindowInsetsCompat.Type.ime())
            v.updatePadding(
                left = 0, top = 0,
                right = 0, bottom = ime.bottom
            )
            insets
        }

        initViews()
        setupListeners()
        initEngine()
    }

    private fun initViews() {
        etText = findViewById(R.id.et_tts_text)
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

        sliderPlayback.addOnChangeListener { _, value, _ ->
            if (generatedDurationMs > 0) {
                val seekMs = (value / 100f * generatedDurationMs).toInt()
                // Seek not implemented for simplicity; just update time display
                val min = seekMs / 60000
                val sec = (seekMs % 60000) / 1000
                tvPlayTime.text = String.format("%d:%02d / %d:%02d",
                    min, sec,
                    generatedDurationMs / 60000,
                    (generatedDurationMs % 60000) / 1000)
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
                withContext(Dispatchers.Default) {
                    val ok = engine.loadModel()
                    val decision = engine.lastArbitrationDecision
                    withContext(Dispatchers.Main) {
                        if (!ok) {
                            val resId = resolveArbitrationFeedbackRes(decision) ?: R.string.tts_model_load_failed
                            Toast.makeText(this@TtsActivity, resId, Toast.LENGTH_LONG).show()
                        } else if (decision?.status == EngineCapabilityArbitrator.DecisionStatus.ADMIT_DEGRADED) {
                            resolveArbitrationFeedbackRes(decision)?.let { advisoryRes ->
                                tvStatus.visibility = View.VISIBLE
                                tvStatus.setText(advisoryRes)
                            }
                        }
                    }
                }
            } catch (e: CancellationException) {
                throw e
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
                        btnGenerate.isEnabled = true
                        btnGenerate.setText(R.string.tts_generate)
                        progressGenerate.visibility = View.GONE
                        val decision = engine.lastArbitrationDecision
                        val advisoryRes = if (decision?.status == EngineCapabilityArbitrator.DecisionStatus.ADMIT_DEGRADED) {
                            resolveArbitrationFeedbackRes(decision)
                        } else {
                            null
                        }
                        if (advisoryRes != null) {
                            tvStatus.visibility = View.VISIBLE
                            tvStatus.setText(advisoryRes)
                        } else {
                            tvStatus.visibility = View.GONE
                        }
                    }
                    is TtsState.Generating -> {
                        isGenerating = true
                        btnGenerate.isEnabled = generationJob?.isCancelled != true
                        btnGenerate.setText(R.string.tts_cancel)
                        progressGenerate.visibility = View.VISIBLE
                        tvStatus.visibility = View.VISIBLE
                        tvStatus.setText(R.string.tts_generating)
                    }
                    is TtsState.Error -> {
                        isGenerating = false
                        btnGenerate.isEnabled = engine.isLoaded
                        btnGenerate.setText(R.string.tts_generate)
                        progressGenerate.visibility = View.GONE
                        tvStatus.visibility = View.VISIBLE
                        val ex = state.exception
                        if (ex is TtsArbitrationException) {
                            val resId = resolveArbitrationFeedbackRes(ex.decision) ?: R.string.tts_model_load_failed
                            tvStatus.setText(resId)
                        } else {
                            tvStatus.text = getString(R.string.tts_error, ex.message)
                        }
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
            val destination = File.createTempFile("ref_audio_", ".wav", cacheDir)
            try {
                val durationMs = withContext(Dispatchers.IO) {
                    val input = checkNotNull(contentResolver.openInputStream(uri))
                    input.use { source ->
                        destination.outputStream().use { target -> source.copyTo(target) }
                    }
                    getWavDurationMs(destination).also { require(it > 0) }
                }
                referenceWavFile?.delete()
                referenceWavFile = destination
                btnPresetMale.isChecked = false
                btnPresetFemale.isChecked = false
                showReferenceAudio(destination, durationMs)
            } catch (e: Exception) {
                destination.delete()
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
        val hasRef = referenceWavFile != null && referenceWavFile!!.exists()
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
        if (generationJob?.isActive == true) return
        val text = etText.text.toString().trim()
        if (text.isEmpty()) {
            Toast.makeText(this, R.string.tts_text_empty, Toast.LENGTH_SHORT).show()
            return
        }

        val outputDir = File(cacheDir, "tts_output")
        outputDir.mkdirs()
        val outputFile = File(outputDir, "tts_${System.currentTimeMillis()}.wav")
        generatedWavPath = outputFile.absolutePath

        val cfg = sliderCfg.value
        val steps = sliderTimesteps.value.toInt()
        val refPath = referenceWavFile?.absolutePath

        btnGenerate.isEnabled = false
        generationJob = lifecycleScope.launch {
            try {
                val ok = engine.generate(text, cfg, steps, refPath, outputFile.absolutePath)
                onGenerationComplete(ok, outputFile)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "TTS generation failed", e)
                onGenerationComplete(false, outputFile)
                tvStatus.visibility = View.VISIBLE
                tvStatus.text = getString(R.string.tts_error, e.message)
                btnGenerate.isEnabled = engine.isLoaded &&
                    (engine.state.value is TtsState.Ready || engine.state.value is TtsState.Error)
            }
        }
    }

    private fun cancelGeneration() {
        btnGenerate.isEnabled = false
        generationJob?.cancel()
        engine.cancel()
        tvStatus.setText(R.string.tts_cancelled)
        Toast.makeText(this, R.string.tts_cancelled, Toast.LENGTH_SHORT).show()
    }

    private fun onGenerationComplete(ok: Boolean, outputFile: File) {
        generationJob = null
        isGenerating = false
        btnGenerate.setText(R.string.tts_generate)
        progressGenerate.visibility = View.GONE
        if (ok && outputFile.exists() && outputFile.length() > 0) {
            tvStatus.visibility = View.GONE
            cardPlayback.visibility = View.VISIBLE
            generatedDurationMs = getWavDurationMs(outputFile)
            sliderPlayback.value = 0f
            tvPlayTime.text = String.format("0:00 / %d:%02d",
                generatedDurationMs / 60000,
                (generatedDurationMs % 60000) / 1000)
            Toast.makeText(this, R.string.tts_generate_done, Toast.LENGTH_SHORT).show()
        } else {
            tvStatus.setText(R.string.tts_generate_failed)
            Toast.makeText(this, R.string.tts_generate_failed, Toast.LENGTH_LONG).show()
        }
    }

    private fun resumeOrStartPlayback() {
        if (isPlaying) return
        generatedWavPath?.let { playWavFile(it) }
    }

    private fun playWavFile(path: String) {
        stopPlayback()

        isPlaying = true
        btnPlayPause.setIconResource(R.drawable.ic_pause)
        playbackJob = lifecycleScope.launch {
            try {
                withContext(Dispatchers.IO) {
                    val file = File(path)
                    java.io.RandomAccessFile(file, "r").use { raf ->
                        // Parse WAV header
                        val header = ByteArray(44)
                        raf.readFully(header)
                        val sampleRate = ((header[27].toInt() and 0xFF) shl 24) or
                                         ((header[26].toInt() and 0xFF) shl 16) or
                                         ((header[25].toInt() and 0xFF) shl 8) or
                                         (header[24].toInt() and 0xFF)
                        val numChannels = ((header[23].toInt() and 0xFF) shl 8) or
                                          (header[22].toInt() and 0xFF)
                        val bitsPerSample = ((header[35].toInt() and 0xFF) shl 8) or
                                            (header[34].toInt() and 0xFF)

                        // Find "data" chunk — read more of the file header if needed
                        val headerSize = minOf(file.length(), 4096).toInt()
                        val headerBuf = ByteArray(headerSize)
                        raf.seek(0)
                        raf.readFully(headerBuf)
                        var dataOffset = 36
                        var declaredDataSize = -1
                        while (dataOffset + 8 <= headerSize) {
                            val chunkId = String(headerBuf, dataOffset, 4)
                            val chunkSize = ((headerBuf[dataOffset + 7].toInt() and 0xFF) shl 24) or
                                            ((headerBuf[dataOffset + 6].toInt() and 0xFF) shl 16) or
                                            ((headerBuf[dataOffset + 5].toInt() and 0xFF) shl 8) or
                                            (headerBuf[dataOffset + 4].toInt() and 0xFF)
                            if (chunkId == "data") {
                                dataOffset += 8
                                declaredDataSize = chunkSize
                                break
                            }
                            if (chunkSize < 0 || chunkSize > headerSize - dataOffset - 8) break
                            dataOffset += 8 + chunkSize + (chunkSize and 1)
                        }
                        check(declaredDataSize >= 0) { "No valid data chunk found in WAV" }
                        raf.seek(dataOffset.toLong())

                        val channelMask = if (numChannels == 1)
                            AudioFormat.CHANNEL_OUT_MONO else AudioFormat.CHANNEL_OUT_STEREO
                        val audioEncoding = if (bitsPerSample == 16)
                            AudioFormat.ENCODING_PCM_16BIT else AudioFormat.ENCODING_PCM_8BIT
                        check(sampleRate > 0 && numChannels in 1..2 && (bitsPerSample == 8 || bitsPerSample == 16)) {
                            "Invalid WAV format"
                        }
                        val frameSize = numChannels * (bitsPerSample / 8)
                        val availableBytes = minOf(declaredDataSize.toLong(), file.length() - dataOffset).toInt()
                        val dataSize = availableBytes - availableBytes % frameSize
                        if (dataSize <= 0) return@withContext
                        val durationMs = (dataSize * 1000L / frameSize / sampleRate).toInt()
                        val bufferSize = AudioTrack.getMinBufferSize(sampleRate, channelMask, audioEncoding)
                        val playBufferSize = maxOf(bufferSize, 4096)
                        val track = AudioTrack(
                            AudioAttributes.Builder()
                                .setUsage(AudioAttributes.USAGE_MEDIA)
                                .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                                .build(),
                            AudioFormat.Builder()
                                .setSampleRate(sampleRate)
                                .setChannelMask(channelMask)
                                .setEncoding(audioEncoding)
                                .build(),
                            playBufferSize,
                            AudioTrack.MODE_STREAM,
                            0
                        )
                        try {
                            check(track.state == AudioTrack.STATE_INITIALIZED) { "AudioTrack initialization failed" }
                            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                                track.setStartThresholdInFrames(1)
                            }
                            withContext(Dispatchers.Main) {
                                generatedDurationMs = durationMs
                                sliderPlayback.value = 0f
                                tvPlayTime.text = String.format("0:00 / %d:%02d",
                                    durationMs / 60000, (durationMs % 60000) / 1000)
                            }
                            track.play()
                            val chunk = ByteArray(playBufferSize)
                            var written = 0
                            while (written < dataSize) {
                                val bytesRead = minOf(chunk.size, dataSize - written)
                                raf.readFully(chunk, 0, bytesRead)
                                var offset = 0
                                while (offset < bytesRead) {
                                    ensureActive()
                                    val count = track.write(chunk, offset, bytesRead - offset, AudioTrack.WRITE_NON_BLOCKING)
                                    check(count >= 0) { "AudioTrack write failed ($count)" }
                                    if (count == 0) delay(10)
                                    offset += count
                                }
                                written += bytesRead
                                if (written % (playBufferSize * 2) == 0) {
                                    val played = track.playbackHeadPosition.toLong() and 0xFFFF_FFFFL
                                    withContext(Dispatchers.Main) {
                                        sliderPlayback.value = (played * frameSize * 100f / dataSize).coerceAtMost(100f)
                                    }
                                }
                            }
                            // The playback head can stall just short of the submitted frame count.
                            val submittedFrames = written.toLong() / frameSize
                            val playedFrames = track.playbackHeadPosition.toLong() and 0xFFFF_FFFFL
                            val remainingFrames = (submittedFrames - playedFrames).coerceAtLeast(0L)
                            val drainDeadline = System.nanoTime() + remainingFrames * 1_000_000_000L / sampleRate +
                                1_500_000_000L
                            while ((track.playbackHeadPosition.toLong() and 0xFFFF_FFFFL) < submittedFrames &&
                                System.nanoTime() - drainDeadline < 0L
                            ) {
                                ensureActive()
                                delay(10)
                            }
                            withContext(Dispatchers.Main) { sliderPlayback.value = 100f }
                        } finally {
                            runCatchingNonCancellation {
                                if (track.state == AudioTrack.STATE_INITIALIZED) {
                                    track.pause()
                                    track.flush()
                                }
                            }
                            track.release()
                        }
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                ensureActive()
                Log.e(TAG, "playWavFile failed", e)
                Toast.makeText(this@TtsActivity, getString(R.string.tts_play_failed, e.message), Toast.LENGTH_SHORT).show()
            } finally {
                if (playbackJob === coroutineContext[Job]) stopPlayback()
            }
        }
    }

    private fun pausePlayback() = stopPlayback()

    // All callers run on Main. The cancelled job releases its own track on IO.
    @MainThread
    private fun stopPlayback() {
        val job = playbackJob
        playbackJob = null
        job?.cancel()
        isPlaying = false
        btnPlayPause.setIconResource(R.drawable.ic_play_arrow)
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

    override fun onConfigurationChanged(newConfig: android.content.res.Configuration) {
        super.onConfigurationChanged(newConfig)
        localeSync.onConfigurationChanged(this)
    }

    override fun onResume() {
        super.onResume()
        // Reconcile any OS Settings locale change / cold-start mutation and restart seamlessly.
        if (localeSync.syncOnResume(this)) return
        // If user switched to a non-TTS model from ModelManagerActivity,
        // redirect back to MainActivity.
        if (!LlamaEngine.getSelectedModel(applicationContext).isTts) {
            val intent = Intent(this, MainActivity::class.java)
            intent.flags = Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP
            startActivity(intent)
            finish()
        }
    }

    override fun onDestroy() {
        generationJob?.let {
            if (it.isActive) {
                it.cancel()
                engine.cancel()
            }
        }
        stopPlayback()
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
}
