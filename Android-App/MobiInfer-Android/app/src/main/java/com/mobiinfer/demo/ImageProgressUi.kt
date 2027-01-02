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
 * Tracks native image-generation stages, drives the smooth progress
 * bar + countdown timer, converts throttled RGB preview frames into Bitmaps,
 * and persists measured per-checkpoint timings on completion.
 *
 * Extracted out of [MainActivity] so image progress state has no implicit
 * Activity reference and delegates all duration math to [ImageTimingEstimator].
 */
internal class ImageProgressUi(
    private val resultId: Long,
    private val spec: ImageDrawSpec,
    context: Context,
    private val scope: CoroutineScope,
    private val isHostActive: () -> Boolean,
    private val runOnUi: (() -> Unit) -> Unit,
    private val isMessageGenerating: (Long) -> Boolean,
    private val onPreviewBitmap: (resultId: Long, bitmap: Bitmap) -> Boolean,
    private val onProgressLabel: (resultId: Long, fraction: Float, label: String) -> Unit,
    private val formatLocalizedString: (resId: Int, args: Array<out Any>) -> String,
) : ImageEngine.ProgressListener {

    private val appContext = context.applicationContext

    private val estimates = ImageTimingEstimator.stageEstimates(
        spec = spec,
        stored = LlamaEngine.getImageTiming(appContext, spec.modelId),
    )
    @Volatile private var progressState =
        ImageTimingEstimator.StageProgress(ImageEngine.STAGE_LOADING, SystemClock.elapsedRealtime())

    private var lastPreviewStep = -1
    private var lastPreviewMs = 0L
    @Volatile private var preparationLabel: String? = null
    private var shownFraction = 0f
    private var tickJob: Job? = null

    private var lastSamplingStepMs = 0L

    override fun onStep(
        samplePass: Int,
        stage: Int,
        step: Int,
        steps: Int,
        elapsedMs: Double,
    ): Boolean {
        if (stage == ImageEngine.STAGE_SAMPLING && elapsedMs > 0.0) {
            lastSamplingStepMs = elapsedMs.toLong()
        }
        val current = progressState
        val next = reduceStep(current, samplePass, stage, step, steps, SystemClock.elapsedRealtime())
            ?: return true
        val entered = next.stage != current.stage
        progressState = next
        if (entered) runOnUi { publish() }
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

    fun saveTiming(stats: ImageEngine) = saveTimingValues(
        encode = stats.encodeMs,
        perStep = stats.stepMs,
        decode = stats.decodeMs,
    )

    fun saveTiming(serverTimings: ImageLocalApiServer.GenerationTimings?) {
        val timings = serverTimings ?: return
        val perStep = timings.diffusionSteadyMsPerStep?.toLong()
            ?: timings.diffusionMsPerStep?.toLong()
            ?: lastSamplingStepMs
        saveTimingValues(
            encode = timings.textEncodeMs ?: 0L,
            perStep = perStep,
            decode = timings.vaeDecodeMs ?: 0L,
        )
    }

    private fun saveTimingValues(encode: Long, perStep: Long, decode: Long) {
        if (!ImageTimingEstimator.isPlausibleTiming(spec.steps, encode, perStep, decode)) return
        LlamaEngine.setImageTiming(
            appContext,
            LlamaEngine.Companion.ImageTiming(
                encodeMs = encode,
                perStepMs = perStep,
                decodeMs = decode,
                steps = spec.steps,
                width = spec.width,
                height = spec.height,
                cfg = spec.cfg,
                promptChars = spec.promptChars,
                modelId = spec.modelId,
            ),
        )
    }

    fun setPreparationLabel(label: String?) {
        preparationLabel = label
        runOnUi { publish() }
    }

    fun onStart() {
        publish()
        if (tickJob?.isActive == true) return
        tickJob = scope.launch {
            while (isActive) {
                delay(TICK_INTERVAL_MS)
                if (!isHostActive() || !isMessageGenerating(resultId)) break
                publish()
            }
        }
    }

    fun stop() {
        tickJob?.cancel()
        tickJob = null
    }

    private fun publish() {
        if (!isHostActive()) return
        val state = progressState
        val progress = ImageTimingEstimator.progress(estimates, state, SystemClock.elapsedRealtime(), shownFraction)
        shownFraction = progress.fraction
        val percent = (shownFraction * 100f).roundToInt()
        val title = formatLocalizedString(stageTitleResFor(state.stage), emptyArray())
        val label = preparationLabel ?: if (stageOrder(state.stage) == 0) {
            formatLocalizedString(R.string.image_progress_label_short, arrayOf<Any>(percent, title))
        } else {
            formatLocalizedString(R.string.image_progress_label, arrayOf<Any>(percent, title, formatEtaText(progress.remainingMs)))
        }
        onProgressLabel(resultId, shownFraction, label)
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
        private const val TICK_INTERVAL_MS = 250L

        internal fun stageOrder(stage: Int): Int = when (stage) {
            ImageEngine.STAGE_LOADING, ImageEngine.STAGE_RELOADING -> 0
            ImageEngine.STAGE_ENCODING -> 1
            ImageEngine.STAGE_SAMPLING -> 2
            ImageEngine.STAGE_DECODING -> 3
            else -> -1
        }

        internal fun reduceStep(
            current: ImageTimingEstimator.StageProgress,
            samplePass: Int,
            stage: Int,
            step: Int,
            steps: Int,
            nowMs: Long,
            uploading: Boolean = false,
        ): ImageTimingEstimator.StageProgress? {
            if (uploading && (stage == ImageEngine.STAGE_SAMPLING || stage == ImageEngine.STAGE_DECODING)) {
                return null
            }
            if (stageOrder(stage) < stageOrder(current.stage)) return null
            if (current.stage == ImageEngine.STAGE_RELOADING && stage == ImageEngine.STAGE_LOADING) return null
            val entered = stage != current.stage
            var next = if (entered) ImageTimingEstimator.StageProgress(stage, nowMs) else current
            if (stage == ImageEngine.STAGE_DECODING || (stage == ImageEngine.STAGE_SAMPLING && samplePass <= 1)) {
                val minStepMs = if (stage == ImageEngine.STAGE_SAMPLING) {
                    ImageTimingEstimator.MIN_PLAUSIBLE_STEP_MS
                } else {
                    ImageTimingEstimator.MIN_PLAUSIBLE_DECODE_TILE_MS
                }
                next = next.copy(
                    steps = next.steps.record(
                        step = step,
                        steps = steps,
                        nowMs = nowMs,
                        startedAtMs = next.startedAtMs,
                        minStepMs = minStepMs,
                    ),
                )
            }
            return next
        }

        internal fun stageTitleResFor(stage: Int): Int = when (stage) {
            ImageEngine.STAGE_ENCODING -> R.string.image_stage_encoding_title
            ImageEngine.STAGE_RELOADING -> R.string.image_stage_reloading_title
            ImageEngine.STAGE_SAMPLING -> R.string.image_stage_sampling_title
            ImageEngine.STAGE_DECODING -> R.string.image_stage_decoding_title
            else -> R.string.image_stage_loading_title
        }
    }
}
