package com.mobiinfer.demo

import android.net.Uri
import android.os.Bundle
import android.os.Environment
import android.os.SystemClock
import android.util.Log
import android.view.View
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.ProgressBar
import android.widget.Spinner
import android.widget.TextView
import android.widget.VideoView
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale

class VideoActivity : AppCompatActivity() {
    companion object {
        private const val TAG = "VideoActivity"
        private const val WAN21_MODEL_ID = "sd-wan2.1-t2v-1.3b"
        private const val WAN22_MODEL_ID = "sd-wan2.2-ti2v-5b-turbo"
        private const val SIZE_GRID = 32
        private const val MIN_SIDE = 256
        private const val MAX_SIDE = 1280
        private const val MAX_AREA = 1280L * 704L
        private val WAN21_FRAME_OPTIONS = listOf(17 to R.string.video_frames_17, 33 to R.string.video_frames_33)
        private val WAN21_STEP_OPTIONS = listOf(8 to R.string.video_steps_8, 12 to R.string.video_steps_12, 20 to R.string.video_steps_20)
        private val WAN22_FRAME_OPTIONS = listOf(49 to R.string.video_frames_49, 121 to R.string.video_frames_121)
        private val WAN22_STEP_OPTIONS = listOf(4 to R.string.video_steps_4)
        private const val TOTAL_STAGES = 4

        private data class VideoModelSpec(
            val defaultWidth: Int,
            val defaultHeight: Int,
            val frameOptions: List<Pair<Int, Int>>,
            val stepOptions: List<Pair<Int, Int>>,
            val fps: Int,
            val cfg: Float,
            val flowShift: Float,
            val usesTae: Boolean,
            val filePrefix: String,
        )

        private fun specFor(model: ModelInfo): VideoModelSpec = if (model.id == WAN22_MODEL_ID) {
            VideoModelSpec(
                defaultWidth = 480,
                defaultHeight = 320,
                frameOptions = WAN22_FRAME_OPTIONS,
                stepOptions = WAN22_STEP_OPTIONS,
                fps = 24,
                cfg = 1.0f,
                flowShift = 5.0f,
                usesTae = true,
                filePrefix = "wan22",
            )
        } else {
            VideoModelSpec(
                defaultWidth = 256,
                defaultHeight = 256,
                frameOptions = WAN21_FRAME_OPTIONS,
                stepOptions = WAN21_STEP_OPTIONS,
                fps = 16,
                cfg = 6.0f,
                flowShift = 3.0f,
                usesTae = false,
                filePrefix = "wan21",
            )
        }

        private fun snapSide(value: Int): Int {
            val snapped = ((value + SIZE_GRID / 2) / SIZE_GRID) * SIZE_GRID
            return snapped.coerceIn(MIN_SIDE, MAX_SIDE)
        }

        private fun sanitizeSize(rawWidth: Int, rawHeight: Int): Pair<Int, Int> {
            var width = snapSide(rawWidth)
            var height = snapSide(rawHeight)
            val area = width.toLong() * height.toLong()
            if (area > MAX_AREA) {
                val scale = kotlin.math.sqrt(MAX_AREA.toDouble() / area.toDouble())
                width = snapSide(kotlin.math.floor(width * scale).toInt())
                height = snapSide(kotlin.math.floor(height * scale).toInt())
            }
            while (width.toLong() * height.toLong() > MAX_AREA) {
                if (width >= height) {
                    width = (width - SIZE_GRID).coerceAtLeast(MIN_SIDE)
                } else {
                    height = (height - SIZE_GRID).coerceAtLeast(MIN_SIDE)
                }
            }
            return width to height
        }
    }

    private lateinit var tvStatus: TextView
    private lateinit var etPrompt: EditText
    private lateinit var etNegative: EditText
    private lateinit var etWidth: EditText
    private lateinit var etHeight: EditText
    private lateinit var spFrames: Spinner
    private lateinit var spSteps: Spinner
    private lateinit var cbVaeTiling: CheckBox
    private lateinit var cbUseNpu: CheckBox
    private lateinit var btnGenerate: Button
    private lateinit var pbProgress: ProgressBar
    private lateinit var tvStages: TextView
    private lateinit var tvProgress: TextView
    private lateinit var tvStats: TextView
    private lateinit var videoView: VideoView
    private lateinit var tvOutput: TextView

    @Volatile private var genPhase: String = ""
    @Volatile private var genStep: Int = 0
    @Volatile private var genSteps: Int = 0
    @Volatile private var genOverall: Int = 0
    @Volatile private var genStartedAt: Long = 0L
    @Volatile private var genRunning: Boolean = false
    @Volatile private var genUsesNpu: Boolean = false
    @Volatile private var genStageIndex: Int = 0
    @Volatile private var genStageDone: Boolean = false
    @Volatile private var lastLoggedStage: Int = -1
    @Volatile private var lastLoggedPass: Int = -1

    private var activeModel: ModelInfo? = null
    private var activeModelId: String? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_video)
        tvStatus = findViewById(R.id.tv_video_status)
        etPrompt = findViewById(R.id.et_video_prompt)
        etNegative = findViewById(R.id.et_video_negative)
        etWidth = findViewById(R.id.et_video_width)
        etHeight = findViewById(R.id.et_video_height)
        spFrames = findViewById(R.id.sp_video_frames)
        spSteps = findViewById(R.id.sp_video_steps)
        cbVaeTiling = findViewById(R.id.cb_video_vae_tiling)
        cbUseNpu = findViewById(R.id.cb_video_use_npu)
        btnGenerate = findViewById(R.id.btn_video_generate)
        pbProgress = findViewById(R.id.pb_video_progress)
        tvStages = findViewById(R.id.tv_video_stages)
        tvProgress = findViewById(R.id.tv_video_progress)
        tvStats = findViewById(R.id.tv_video_stats)
        videoView = findViewById(R.id.video_view)
        tvOutput = findViewById(R.id.tv_video_output)
        if (savedInstanceState == null) {
            if (etPrompt.text.isNullOrBlank()) etPrompt.setText(R.string.video_default_prompt)
            if (etNegative.text.isNullOrBlank()) etNegative.setText(R.string.video_default_negative)
        }
        pbProgress.max = 1000
        renderStages(0, false)
        cbUseNpu.isChecked = ModelInfo.deviceHexArchNumber() != null

        btnGenerate.setOnClickListener { startGeneration() }
        refreshModelStatus()
        startStatsMonitor()
    }

    override fun onResume() {
        super.onResume()
        refreshModelStatus()
    }

    private fun refreshModelStatus() {
        val installed = ModelInfo.ALL_KNOWN_MODELS.filter {
            it.isVideoModel && LlamaEngine.modelsExist(applicationContext, it)
        }
        val chosen = installed.firstOrNull { it.id == WAN22_MODEL_ID }
            ?: installed.firstOrNull()
            ?: ModelInfo.ALL_KNOWN_MODELS.firstOrNull { it.id == WAN22_MODEL_ID }
            ?: return
        activeModel = chosen
        if (activeModelId != chosen.id) {
            activeModelId = chosen.id
            bindOptions(specFor(chosen))
        }
        val ready = installed.any { it.id == chosen.id }
        tvStatus.text = "${chosen.displayName} · " + getString(if (ready) R.string.video_model_ready else R.string.video_model_missing)
        btnGenerate.isEnabled = ready && !genRunning
    }

    private fun bindOptions(spec: VideoModelSpec) {
        etWidth.setText(spec.defaultWidth.toString())
        etHeight.setText(spec.defaultHeight.toString())
        spFrames.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_item, spec.frameOptions.map { getString(it.second) }
        ).apply { setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item) }
        spSteps.adapter = ArrayAdapter(
            this, android.R.layout.simple_spinner_item, spec.stepOptions.map { getString(it.second) }
        ).apply { setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item) }
        spFrames.setSelection(0)
        spSteps.setSelection(0)
        cbVaeTiling.visibility = if (spec.usesTae) View.GONE else View.VISIBLE
        cbVaeTiling.isChecked = !spec.usesTae
    }

    private fun stageName(stage: Int, pass: Int, steps: Int): String = when (stage) {
        ImageEngine.STAGE_LOADING -> getString(R.string.video_stage_loading)
        ImageEngine.STAGE_ENCODING -> if (pass == 0) getString(R.string.video_stage_text) else getString(R.string.video_stage_weights)
        ImageEngine.STAGE_RELOADING -> getString(R.string.video_stage_text)
        ImageEngine.STAGE_SAMPLING -> if (steps in 1..64) getString(R.string.video_stage_sampling) else getString(R.string.video_stage_vae)
        ImageEngine.STAGE_DECODING -> getString(R.string.video_stage_vae)
        else -> getString(R.string.video_stage_loading)
    }

    private fun renderStages(active: Int, done: Boolean) {
        val labels = listOf(
            getString(R.string.video_stage_text),
            getString(R.string.video_stage_sampling),
            getString(R.string.video_stage_vae),
            getString(R.string.video_stage_mp4)
        )
        val parts = labels.mapIndexed { i, label ->
            when {
                done || i < active -> "✓ $label"
                i == active -> "▶ $label"
                else -> "○ $label"
            }
        }
        tvStages.text = parts.joinToString("  →  ")
    }

    private fun updateProgressUi() {
        val sec = if (genStartedAt > 0L) (SystemClock.elapsedRealtime() - genStartedAt) / 1000 else 0L
        val percent = genOverall.coerceIn(0, 1000) / 10
        pbProgress.progress = genOverall.coerceIn(0, 1000)
        tvProgress.text = if (genSteps > 0) {
            getString(R.string.video_progress_fmt, genPhase, genStep, genSteps, percent, sec)
        } else {
            getString(R.string.video_progress_stage_fmt, genPhase, percent, sec)
        }
        renderStages(genStageIndex, genStageDone)
    }

    private fun startStatsMonitor() {
        lifecycleScope.launch {
            val primedSys = readCpuTicks()
            var prevSysTotal = primedSys.first
            var prevSysIdle = primedSys.second
            var prevProcTicks = readProcCpuTicks()
            var prevAt = SystemClock.elapsedRealtime()
            while (isActive) {
                delay(1000)
                val now = SystemClock.elapsedRealtime()
                val dtMs = (now - prevAt).coerceAtLeast(1L)
                prevAt = now
                val (total, idle) = readCpuTicks()
                val procTicks = readProcCpuTicks()
                val sysPct = if (prevSysTotal > 0L && total > prevSysTotal) {
                    val busy = ((total - prevSysTotal) - (idle - prevSysIdle)).coerceAtLeast(0L)
                    (busy * 100L / (total - prevSysTotal)).toInt().coerceIn(0, 100)
                } else -1
                val procPct = if (prevProcTicks >= 0L && procTicks >= prevProcTicks) {
                    ((procTicks - prevProcTicks) * 1000.0 / dtMs).toInt().coerceIn(0, 1600)
                } else -1
                val cpuText = when {
                    sysPct >= 0 -> getString(R.string.video_stats_cpu, sysPct)
                    procPct >= 0 -> getString(R.string.video_stats_cpu_proc, procPct)
                    else -> getString(R.string.video_stats_cpu_na)
                }
                prevSysTotal = total
                prevSysIdle = idle
                prevProcTicks = procTicks
                val (totalKb, availKb) = readMemInfo()
                val rssMb = readAppRssKb() / 1024
                val memStr = String.format(Locale.US, "%.1f/%.1fGB", (totalKb - availKb) / 1048576.0, totalKb / 1048576.0)
                val memText = getString(R.string.video_stats_mem, memStr, rssMb)
                val npuText = when {
                    !genRunning -> getString(R.string.video_stats_npu_idle)
                    genUsesNpu -> getString(R.string.video_stats_npu_active)
                    else -> getString(R.string.video_stats_npu_cpu)
                }
                tvStats.text = getString(R.string.video_stats_line, cpuText, memText, npuText)
            }
        }
    }

    private fun readProcCpuTicks(): Long {
        return try {
            val stat = File("/proc/self/stat").readText()
            val end = stat.lastIndexOf(')')
            if (end < 0) return -1L
            val fields = stat.substring(end + 2).trim().split(Regex("\\s+"))
            if (fields.size < 13) return -1L
            val utime = fields[11].toLongOrNull() ?: return -1L
            val stime = fields[12].toLongOrNull() ?: return -1L
            utime + stime
        } catch (e: Exception) {
            -1L
        }
    }

    private fun readCpuTicks(): Pair<Long, Long> {
        return try {
            val line = File("/proc/stat").bufferedReader().use { it.readLine() } ?: return 0L to 0L
            val parts = line.trim().split(Regex("\\s+"))
            if (parts.size < 5) return 0L to 0L
            var total = 0L
            for (i in 1 until parts.size) total += parts[i].toLongOrNull() ?: 0L
            val idle = (parts[4].toLongOrNull() ?: 0L) + (parts.getOrNull(5)?.toLongOrNull() ?: 0L)
            total to idle
        } catch (e: Exception) {
            0L to 0L
        }
    }

    private fun readMemInfo(): Pair<Long, Long> {
        var total = 0L
        var avail = 0L
        try {
            File("/proc/meminfo").forEachLine { line ->
                when {
                    line.startsWith("MemTotal:") -> total = line.filter { it.isDigit() }.toLongOrNull() ?: 0L
                    line.startsWith("MemAvailable:") -> avail = line.filter { it.isDigit() }.toLongOrNull() ?: 0L
                }
            }
        } catch (_: Exception) {
        }
        return total to avail
    }

    private fun readAppRssKb(): Long {
        return try {
            for (line in File("/proc/self/status").readLines()) {
                if (line.startsWith("VmRSS:")) {
                    return line.filter { it.isDigit() }.toLongOrNull() ?: 0L
                }
            }
            0L
        } catch (e: Exception) {
            0L
        }
    }

    private fun startGeneration() {
        val selectedModel = activeModel
        if (selectedModel == null) {
            refreshModelStatus()
            return
        }
        val spec = specFor(selectedModel)
        val prompt = etPrompt.text.toString().trim()
        if (prompt.isEmpty()) {
            tvProgress.text = getString(R.string.video_failed, "prompt is empty")
            return
        }
        val rawWidth = etWidth.text.toString().trim().toIntOrNull()
        val rawHeight = etHeight.text.toString().trim().toIntOrNull()
        if (rawWidth == null || rawHeight == null || rawWidth <= 0 || rawHeight <= 0) {
            tvProgress.text = getString(R.string.video_invalid_size, MIN_SIDE, MAX_SIDE, SIZE_GRID)
            return
        }
        val (width, height) = sanitizeSize(rawWidth, rawHeight)
        if (width != rawWidth || height != rawHeight) {
            etWidth.setText(width.toString())
            etHeight.setText(height.toString())
        }
        val frames = spec.frameOptions[spFrames.selectedItemPosition.coerceIn(spec.frameOptions.indices)].first
        val steps = spec.stepOptions[spSteps.selectedItemPosition.coerceIn(spec.stepOptions.indices)].first
        val negative = etNegative.text.toString().trim()
        val vaeTiling = !spec.usesTae && cbVaeTiling.isChecked
        val useNpu = cbUseNpu.isChecked
        val context = applicationContext

        if (!LlamaEngine.modelsExist(context, selectedModel)) {
            refreshModelStatus()
            return
        }
        val ditPath = ModelStorage.modelPath(context, selectedModel)
        val t5Path = ModelStorage.imageTextEncoderPath(context, selectedModel)
        val decoderPath = ModelStorage.imageVaePath(context, selectedModel)
        if (t5Path == null || decoderPath == null) {
            tvProgress.text = getString(R.string.video_failed, "model accessory files missing")
            return
        }
        val vaePath = if (spec.usesTae) null else decoderPath
        val taesdPath = if (spec.usesTae) decoderPath else null

        btnGenerate.isEnabled = false
        tvOutput.text = ""
        videoView.visibility = View.GONE
        val engine = ImageEngine.getInstance(context)
        val token = SystemClock.elapsedRealtime()
        genStartedAt = token
        genRunning = true
        genUsesNpu = useNpu
        genPhase = getString(R.string.video_stage_loading)
        genStep = 0
        genSteps = 0
        genOverall = 0
        genStageIndex = 0
        genStageDone = false
        lastLoggedStage = -1
        lastLoggedPass = -1
        updateProgressUi()
        val params = "model=${selectedModel.id} prompt_len=${prompt.length} neg_len=${negative.length} ${width}x$height frames=$frames fps=${spec.fps} steps=$steps cfg=${spec.cfg} shift=${spec.flowShift} vaeTiling=$vaeTiling backend=${if (useNpu) "HTP0+cpu" else "cpu"} override=${DebugProps.getprop("debug.mobiinfer.backend") ?: "-"}"
        Log.i(TAG, "generate start: $params")
        CriticalLog.log("video", "generate start: $params")
        engine.setProgressListener(token, object : ImageEngine.ProgressListener {
            override fun onStep(samplePass: Int, stage: Int, step: Int, steps: Int, elapsedMs: Double): Boolean {
                val name = stageName(stage, samplePass, steps)
                genPhase = name
                genStep = step
                genSteps = steps
                when {
                    stage == ImageEngine.STAGE_ENCODING && samplePass == 0 -> {
                        genStageIndex = 0
                        genOverall = 20 + ratio(step, steps) * 150 / 1000
                    }
                    stage == ImageEngine.STAGE_ENCODING -> {
                        genStageIndex = 0
                        genOverall = 180 + ratio(step, steps) * 70 / 1000
                    }
                    stage == ImageEngine.STAGE_SAMPLING && steps in 1..64 -> {
                        genStageIndex = 1
                        genOverall = 250 + ratio(step, steps) * 550 / 1000
                    }
                    stage == ImageEngine.STAGE_SAMPLING -> {
                        genStageIndex = 2
                        genOverall = if (steps > 0 && step >= steps) 900 else 800 + ratio(step, steps) * 90 / 1000
                    }
                    stage == ImageEngine.STAGE_DECODING -> {
                        genStageIndex = 2
                        genOverall = maxOf(genOverall, 900)
                    }
                    stage == ImageEngine.STAGE_LOADING -> {
                        genStageIndex = 0
                        genOverall = ratio(step, steps) * 20 / 1000
                    }
                }
                val logNow = stage != lastLoggedStage || samplePass != lastLoggedPass ||
                    stage == ImageEngine.STAGE_SAMPLING || step == steps
                if (logNow) {
                    lastLoggedStage = stage
                    lastLoggedPass = samplePass
                    val sec = (SystemClock.elapsedRealtime() - genStartedAt) / 1000
                    val line = "progress $name stage=$stage pass=$samplePass step=$step/$steps overall=${genOverall / 10}% elapsed=${sec}s"
                    Log.i(TAG, line)
                    CriticalLog.log("video", line)
                }
                runOnUiThread { updateProgressUi() }
                return true
            }

            override fun onPreview(samplePass: Int, step: Int, width: Int, height: Int, rgb: ByteArray) = Unit
        })

        lifecycleScope.launch {
            val ticker = launch {
                while (isActive) {
                    delay(1000)
                    tvProgress.post { updateProgressUi() }
                    val sec = (SystemClock.elapsedRealtime() - genStartedAt) / 1000
                    if (sec > 0 && sec % 10 == 0L) {
                        val line = "tick ${genPhase} ${genStep}/${genSteps} overall=${genOverall / 10}% elapsed=${sec}s"
                        CriticalLog.log("video", line)
                        Log.i(TAG, line)
                    }
                }
            }
            var outcome = ""
            try {
                withContext(Dispatchers.IO) {
                    LlamaEngine.getInstanceOrNull()?.let { llama ->
                        if (llama.isModelLoaded) {
                            withContext(NonCancellable) { llama.unloadModel() }
                        }
                    }
                }
                engine.destroyIfLoaded()
                val npuBackend = if (spec.usesTae) "diffusion=HTP0,te=cpu,vae=cpu" else "diffusion=HTP0,te=cpu,vae=HTP0"
                val backend = DebugProps.backendOverride(if (useNpu) npuBackend else "cpu")
                val loadStart = SystemClock.elapsedRealtime()
                genPhase = getString(R.string.video_stage_loading)
                genStageIndex = 0
                genOverall = 10
                CriticalLog.log("video", "loadModel start model=${selectedModel.id} backend=$backend vae=${vaePath ?: "-"} tae=${taesdPath ?: "-"}")
                val base = ImageModelSession.forModel(context, selectedModel)
                val session = base.copy(
                    diffusionModelPath = ditPath,
                    vaePath = vaePath,
                    taesdPath = taesdPath,
                    t5xxlPath = t5Path,
                    backend = backend
                )
                val loaded = engine.loadModel(session)
                if (!loaded) {
                    outcome = getString(R.string.video_failed, engine.lastError ?: "loadModel failed")
                    return@launch
                }
                CriticalLog.log("video", "Video model loaded in ${SystemClock.elapsedRealtime() - loadStart} ms")
                val rawFile = File(cacheDir, "${spec.filePrefix}_frames.rgb")
                val genStart = SystemClock.elapsedRealtime()
                genOverall = maxOf(genOverall, 20)
                val result = engine.generateVideo(
                    prompt = prompt,
                    negativePrompt = negative,
                    width = width,
                    height = height,
                    frameCount = frames,
                    fps = spec.fps,
                    steps = steps,
                    cfg = spec.cfg,
                    flowShift = spec.flowShift,
                    seed = -1L,
                    sampleMethod = "euler",
                    vaeTiling = vaeTiling,
                    rawPath = rawFile.absolutePath
                )
                if (result == null) {
                    outcome = getString(R.string.video_failed, engine.lastError ?: "generateVideo failed")
                    return@launch
                }
                CriticalLog.log("video", "Wan frames generated in ${SystemClock.elapsedRealtime() - genStart} ms: ${result.width}x${result.height} x${result.frameCount} seed=${result.seed}")
                genPhase = getString(R.string.video_stage_mp4)
                genStageIndex = 3
                genStep = 0
                genSteps = 0
                genOverall = 950
                runOnUiThread { updateProgressUi() }
                CriticalLog.log("video", "MP4 encode start: ${result.width}x${result.height} frames=${result.frameCount} fps=${result.fps}")
                val movieDir = getExternalFilesDir(Environment.DIRECTORY_MOVIES) ?: filesDir
                val mp4 = File(movieDir, "${spec.filePrefix}_${System.currentTimeMillis()}.mp4")
                val encoded = withContext(Dispatchers.IO) {
                    VideoMp4Encoder.encode(
                        result.rawPath, result.width, result.height, result.frameCount, result.fps, mp4.absolutePath
                    )
                }
                rawFile.delete()
                CriticalLog.log("video", "MP4 encode done: ok=$encoded size=${mp4.length()}")
                if (!encoded || !mp4.isFile || mp4.length() == 0L) {
                    outcome = getString(R.string.video_failed, "MP4 encode failed")
                    return@launch
                }
                val total = (SystemClock.elapsedRealtime() - genStart) / 1000
                genOverall = 1000
                genStageDone = true
                outcome = getString(R.string.video_done, "${mp4.name} (${mp4.length() / 1024} KB, ${total}s)")
                genPhase = getString(R.string.video_stage_done)
                genStep = 0
                genSteps = 0
                updateProgressUi()
                tvProgress.text = "$outcome · ${genOverall / 10}%"
                tvOutput.text = mp4.absolutePath
                videoView.visibility = View.VISIBLE
                videoView.setVideoURI(Uri.fromFile(mp4))
                videoView.setOnPreparedListener {
                    it.isLooping = true
                    videoView.start()
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                outcome = getString(R.string.video_failed, "${e.javaClass.simpleName}: ${e.message}")
                tvProgress.text = outcome
                CriticalLog.log("video", "generation exception: $outcome")
            } finally {
                ticker.cancel()
                genRunning = false
                engine.setProgressListener(token, null)
                if (outcome.isNotEmpty()) {
                    btnGenerate.isEnabled = true
                } else {
                    refreshModelStatus()
                }
                updateProgressUi()
                if (outcome.isNotEmpty()) tvProgress.text = outcome
            }
        }
    }

    private fun ratio(step: Int, steps: Int): Int {
        if (steps <= 0) return 0
        return (step.toLong() * 1000L / steps).toInt().coerceIn(0, 1000)
    }
}