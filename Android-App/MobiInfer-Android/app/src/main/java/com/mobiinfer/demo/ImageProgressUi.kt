package com.mobiinfer.demo

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlin.math.roundToInt

/**
 * Tracks native image-generation stages, drives the smooth 1-second progress
 * bar + countdown timer, converts throttled RGB preview frames into Bitmaps,
 * and persists measured per-checkpoint timings on completion.
 *
 * Extracted out of [MainActivity] so image progress state has no implicit
 * Activity reference and delegates all duration math to [ImageTimingEstimator].
 */
internal class ImageProgressUi(
    private val resultId: Long,
    private val spec: ImageDrawSpec? = null,
    context: Context,
    private val scope: CoroutineScope,
    private val isHostActive: () -> Boolean,
    private val runOnUi: (() -> Unit) -> Unit,
    private val imageEngineProvider: () -> ImageEngine?,
    private val isMessageGenerating: (Long) -> Boolean,
    private val onPreviewBitmap: (resultId: Long, bitmap: Bitmap) -> Boolean,
    private val onProgressLabel: (resultId: Long, fraction: Float, label: String) -> Unit,
    private val formatLocalizedString: (resId: Int, args: Array<out Any>) -> String,
) : ImageEngine.ProgressListener {

    private val appContext = context.applicationContext

    private val startedAt = SystemClock.elapsedRealtime()
    @Volatile private var currentStage = ImageEngine.STAGE_LOADING
    @Volatile private var samplingStartedAt = 0L
    @Volatile private var decodeStartedAt = 0L
    @Volatile private var encodingStartedAt = 0L
    private var expectedSteps = 0
    private var reloadLabelSeen = false

    private var lastPreviewStep = -1
    private var lastPreviewMs = 0L
    @Volatile private var loadStepSeen = 0
    @Volatile private var decodeStepSeen = 0
    @Volatile private var lastStepSeen = 0
    @Volatile private var totalSteps = 0
    private var shownPercent = 0
    private var lastStageTitle = 0

    private var cachedEta = ""
    private var cachedEtaStage = -1
    private var shownFraction = 0f
    private var tickJob: Job? = null
    private var tickStarted = false

    fun expectSteps(steps: Int) {
        if (steps > 0) expectedSteps = steps
    }

    override fun onStep(
        samplePass: Int,
        stage: Int,
        step: Int,
        steps: Int,
        elapsedMs: Double,
    ): Boolean {
        when (stage) {
            ImageEngine.STAGE_LOADING -> {
                if (steps > 0 && step > loadStepSeen) loadStepSeen = step
                if (currentStage == ImageEngine.STAGE_LOADING ||
                    (!reloadLabelSeen && encodingStartedAt > 0L && samplingStartedAt == 0L)
                ) {
                    enterStage(ImageEngine.STAGE_LOADING)
                    reloadLabelSeen = true
                }
            }
            ImageEngine.STAGE_SAMPLING -> {
                if (step > lastStepSeen) lastStepSeen = step
                if (steps > 0) totalSteps = steps
                enterStage(ImageEngine.STAGE_SAMPLING)
            }
            ImageEngine.STAGE_DECODING -> {
                if (steps > 0 && step > decodeStepSeen) decodeStepSeen = step
                enterStage(ImageEngine.STAGE_DECODING)
            }
            ImageEngine.STAGE_ENCODING -> enterStage(ImageEngine.STAGE_ENCODING)
            else -> Unit
        }
        return true
    }

    override fun onPreview(samplePass: Int, step: Int, width: Int, height: Int, rgb: ByteArray) {
        if (samplePass != 1 || step < PREVIEW_FIRST_STEP || width <= 0 || height <= 0) return
        if (step <= lastPreviewStep) return
        val now = SystemClock.elapsedRealtime()
        if (now - lastPreviewMs < PREVIEW_INTERVAL_MS) return
        val argb = ImageTimingEstimator.rgbToArgbPixels(rgb, width, height) ?: return
        lastPreviewStep = step
        lastPreviewMs = now

        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        bitmap.setPixels(argb, 0, width, 0, 0, width, height)
        runOnUi {
            if (!isHostActive() || !onPreviewBitmap(resultId, bitmap)) {
                bitmap.recycle()
            }
        }
    }

    private fun enterStage(stage: Int) {
        if (stage == currentStage) return
        if (stage == ImageEngine.STAGE_LOADING && currentStage != ImageEngine.STAGE_LOADING) return
        currentStage = stage
        val now = SystemClock.elapsedRealtime()
        when (stage) {
            ImageEngine.STAGE_ENCODING -> if (encodingStartedAt == 0L) encodingStartedAt = now
            ImageEngine.STAGE_RELOADING -> if (encodingStartedAt == 0L) encodingStartedAt = now
            ImageEngine.STAGE_SAMPLING -> if (samplingStartedAt == 0L) samplingStartedAt = now
            ImageEngine.STAGE_DECODING -> if (decodeStartedAt == 0L) decodeStartedAt = now
        }
        val title = stageTitleResFor(stage)
        runOnUi { if (isHostActive()) publish(title) }
    }

    fun saveTiming(steps: Int) {
        val stats = imageEngineProvider() ?: return
        val perStep = stats.stepMs
        val encode = stats.encodeMs
        val decode = stats.decodeMs
        if (!ImageTimingEstimator.isPlausibleTiming(steps, encode, perStep, decode)) return
        val req = spec ?: return
        LlamaEngine.setImageTiming(
            appContext,
            LlamaEngine.Companion.ImageTiming(
                encodeMs = encode,
                perStepMs = perStep,
                decodeMs = decode,
                steps = steps,
                width = req.width,
                height = req.height,
                cfg = req.cfg,
                promptChars = req.promptChars,
                modelId = req.modelId,
            ),
        )
    }

    fun onStart() {
        publish(R.string.image_stage_loading_title)
        startTicking()
    }

    fun stop() {
        tickJob?.cancel()
        tickJob = null
    }

    fun onEncoding() {
        enterStage(ImageEngine.STAGE_ENCODING)
        startTicking()
    }

    private fun startTicking() {
        if (tickJob?.isActive == true) return
        tickStarted = true
        tickJob = scope.launch {
            while (isActive) {
                delay(TICK_INTERVAL_MS)
                if (!isHostActive()) break
                if (!isMessageGenerating(resultId)) break
                publish(stageTitleResFor(currentStage))
            }
            tickJob = null
        }
    }

    private fun totalEstimateMs(): Long = ImageTimingEstimator.totalEstimateMs(
        spec = spec,
        stored = spec?.let { LlamaEngine.getImageTiming(appContext) },
        expectedSteps = expectedSteps,
    )

    private fun publish(stageTitleRes: Int) {
        if (!isHostActive()) return
        val elapsed = (SystemClock.elapsedRealtime() - startedAt).coerceAtLeast(0L)
        val total = totalEstimateMs()
        val fraction = ImageTimingEstimator.progressFraction(
            totalEstimateMs = total,
            elapsedMs = elapsed,
            shownFraction = shownFraction,
            tickStarted = tickStarted,
        )
        shownFraction = fraction
        val nowMs = SystemClock.elapsedRealtime()
        // The bar and countdown are derived from a duration estimate, not from
        // native progress: once elapsed passes it the label would sit at
        // "99% · remaining 1 s" for as long as the VAE decode actually runs
        // (tens of seconds on v73). In the decode phase show a live elapsed
        // counter instead so the UI does not look frozen.
        cachedEta = if (
            currentStage == ImageEngine.STAGE_DECODING &&
            decodeStartedAt > 0L &&
            elapsed >= total
        ) {
            val decodeSec = ((nowMs - decodeStartedAt).coerceAtLeast(0L) / 1000L).toInt()
            formatLocalizedString(R.string.image_elapsed_seconds, arrayOf(decodeSec))
        } else {
            formatEtaText(ImageTimingEstimator.remainingMs(total, elapsed))
        }
        cachedEtaStage = currentStage
        lastStageTitle = stageTitleRes
        shownPercent = (fraction * 100f).roundToInt().coerceIn(0, 100)
        postLabel(shownPercent)
    }

    private fun postLabel(percent: Int) {
        val stageTitleRes = lastStageTitle
        val stageTitle = formatLocalizedString(stageTitleRes, emptyArray())
        val label = if (cachedEta.isEmpty()) {
            formatLocalizedString(R.string.image_progress_label_short, arrayOf<Any>(percent, stageTitle))
        } else {
            formatLocalizedString(R.string.image_progress_label, arrayOf<Any>(percent, stageTitle, cachedEta))
        }
        val fraction = shownFraction
        runOnUi {
            if (isHostActive()) {
                onProgressLabel(resultId, fraction, label)
            }
        }
    }

    private fun formatEtaText(remainingMs: Long): String =
        if (remainingMs < 60_000L) {
            formatLocalizedString(R.string.image_eta_seconds, arrayOf((remainingMs + 999L) / 1000L))
        } else {
            formatLocalizedString(R.string.image_eta_minutes, arrayOf((remainingMs + 30_000L) / 60_000L))
        }

    companion object {
        private const val PREVIEW_FIRST_STEP = 2
        private const val PREVIEW_INTERVAL_MS = 500L
        private const val TICK_INTERVAL_MS = 1_000L

        internal fun stageTitleResFor(stage: Int): Int = when (stage) {
            ImageEngine.STAGE_ENCODING -> R.string.image_stage_encoding_title
            ImageEngine.STAGE_RELOADING -> R.string.image_stage_reloading_title
            ImageEngine.STAGE_SAMPLING -> R.string.image_stage_sampling_title
            ImageEngine.STAGE_DECODING -> R.string.image_stage_decoding_title
            else -> R.string.image_stage_loading_title
        }
    }
}
