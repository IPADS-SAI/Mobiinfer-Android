package com.mobiinfer.demo

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.expm1
import kotlin.math.floor
import kotlin.math.pow

/**
 * Parameters of one image-generation draw needed for duration estimation and
 * timing persistence, decoupled from UI / Android framework types.
 */
data class ImageDrawSpec(
    val modelId: String,
    val width: Int,
    val height: Int,
    val steps: Int,
    val cfg: Float,
    val promptChars: Int,
)

/**
 * Pure-Kotlin timing estimator, VAE tiling geometry calculator, and preview
 * RGB-to-ARGB pixel converter for on-device image generation progress UI.
 */
object ImageTimingEstimator {

    data class BaseTiming(
        val encodeMs: Long,
        val perStepMs: Long,
        val decodeMs: Long,
        val recorded: LlamaEngine.Companion.ImageTiming,
    )

    // 99% is the highest progress shown before the finished image arrives.
    const val PROGRESS_MAX: Float = 0.99f
    // Floor for countdown once estimate elapses while the draw is still finishing.
    const val MIN_REMAINING_MS: Long = 1_000L
    const val LOAD_FLOOR: Float = 0.03f
    private const val LOAD_CRAWL_MS = 5_000.0

    // Reference settings used for default checkpoint timings and area/CFG scaling.
    const val REFERENCE_SIDE: Int = 256
    const val REFERENCE_STEPS: Int = 4
    const val REFERENCE_PROMPT_CHARS: Int = 13

    // Additive encoder cost per prompt character beyond reference length.
    const val PROMPT_MS_PER_CHAR: Double = 18.6

    // VAE tiling geometry in latent units (pixels / 8).
    const val VAE_TILE_LATENT: Int = 32
    const val VAE_TILE_OVERLAP: Double = 0.5

    const val DEFAULT_ENCODE_MS: Long = 3_500L
    const val DEFAULT_PER_STEP_MS: Long = 900L
    const val DEFAULT_DECODE_MS: Long = 400L

    // Plausibility floors preventing partial/corrupted timings or upload bursts
    // from polluting step calibration or prefs.
    const val MIN_PLAUSIBLE_ENCODE_MS: Long = 1_000L
    const val MIN_PLAUSIBLE_STEP_MS: Long = 50L
    const val MIN_PLAUSIBLE_DECODE_TILE_MS: Long = 20L

    fun isPlausibleTiming(steps: Int, encodeMs: Long, perStepMs: Long, decodeMs: Long): Boolean =
        steps > 0 &&
            perStepMs >= MIN_PLAUSIBLE_STEP_MS &&
            encodeMs >= MIN_PLAUSIBLE_ENCODE_MS &&
            decodeMs > 0L

    data class StageEstimates(val encodeMs: Long, val perStepMs: Long, val steps: Int, val decodeMs: Long) {
        val samplingMs: Long get() = perStepMs * steps
        val totalMs: Long get() = encodeMs + samplingMs + decodeMs
    }

    fun totalEstimateMs(
        spec: ImageDrawSpec?,
        stored: LlamaEngine.Companion.ImageTiming?,
        expectedSteps: Int = 1,
    ): Long = stageEstimates(spec, stored, expectedSteps).totalMs

    /** Scale a same-checkpoint measurement or first-run defaults to this draw. */
    fun stageEstimates(
        spec: ImageDrawSpec?,
        stored: LlamaEngine.Companion.ImageTiming?,
        expectedSteps: Int = 1,
    ): StageEstimates {
        if (spec == null) {
            return StageEstimates(
                DEFAULT_ENCODE_MS, DEFAULT_PER_STEP_MS, expectedSteps.coerceAtLeast(1), DEFAULT_DECODE_MS,
            )
        }
        val modelId = spec.modelId
        val base: BaseTiming = if (
            stored != null &&
            stored.modelId.isNotEmpty() &&
            stored.modelId == modelId &&
            stored.encodeMs >= MIN_PLAUSIBLE_ENCODE_MS &&
            stored.perStepMs >= MIN_PLAUSIBLE_STEP_MS &&
            stored.decodeMs > 0L
        ) {
            BaseTiming(stored.encodeMs, stored.perStepMs, stored.decodeMs, stored)
        } else {
            defaultsFor(modelId)
        }

        val ref = base.recorded
        val stepsThis = spec.steps.coerceAtLeast(1)
        val areaThis = (spec.width.toLong() * spec.height).coerceAtLeast(1L)
        val areaRef = if (ref.width > 0 && ref.height > 0) {
            (ref.width.toLong() * ref.height).coerceAtLeast(1L)
        } else {
            areaThis
        }

        val areaScale = areaThis.toDouble() / areaRef.toDouble()
        val encodeArea = 1.0 + (areaScale - 1.0) * 0.03
        val stepArea = areaScale.pow(0.89)

        fun cfgFactor(cfg: Float) = if (cfg > 1.05f) 2.3 else 1.0
        fun cfgEncodeFactor(cfg: Float) = if (cfg > 1.05f) 1.7 else 1.0
        val cfgScale = cfgFactor(spec.cfg) / cfgFactor(ref.cfg)
        val cfgEncodeScale = cfgEncodeFactor(spec.cfg) / cfgEncodeFactor(ref.cfg)

        val promptExtraMs = (spec.promptChars - ref.promptChars.coerceAtLeast(0)) * PROMPT_MS_PER_CHAR

        val encode = (base.encodeMs * encodeArea * cfgEncodeScale).toLong() + promptExtraMs.toLong()
        val perStep = (base.perStepMs * stepArea * cfgScale).toLong()
        val decode = (base.decodeMs * areaScale.pow(0.85)).toLong()
        return StageEstimates(encode.coerceAtLeast(1L), perStep.coerceAtLeast(1L), stepsThis, decode.coerceAtLeast(1L))
    }

    private val checkpointTimings = mapOf(
        "sd-moss-image-q4" to referenceTiming(3_500L, 480L, 350L),
        "sd-moss-image-fp16" to referenceTiming(3_500L, 1_800L, 350L),
        "sd-krea2-turbo-q4" to referenceTiming(2_500L, 900L, 400L),
        "sd-krea2-raw-q4" to referenceTiming(2_500L, 900L, 400L, cfg = 4.0f),
    )
    private val fallbackTiming = referenceTiming(DEFAULT_ENCODE_MS, DEFAULT_PER_STEP_MS, DEFAULT_DECODE_MS)

    /** First-run reference timings at 256x256 and the checkpoint's default CFG. */
    fun defaultsFor(modelId: String): BaseTiming = checkpointTimings[modelId] ?: fallbackTiming

    private fun referenceTiming(encodeMs: Long, perStepMs: Long, decodeMs: Long, cfg: Float = 1.0f): BaseTiming =
        BaseTiming(
            encodeMs = encodeMs,
            perStepMs = perStepMs,
            decodeMs = decodeMs,
            recorded = LlamaEngine.Companion.ImageTiming(
                encodeMs = 0L,
                perStepMs = 0L,
                decodeMs = 0L,
                steps = REFERENCE_STEPS,
                width = REFERENCE_SIDE,
                height = REFERENCE_SIDE,
                cfg = cfg,
                promptChars = REFERENCE_PROMPT_CHARS,
            ),
        )

    /**
     * Number of VAE tiles for an image of [width]x[height] pixels, mirroring
     * sd_tiling_plan_axis() (32-latent tiles with 0.5 clamped overlap).
     */
    fun vaeTileCount(width: Int, height: Int): Int {
        val latentW = (width.coerceAtLeast(8) / 8).coerceAtLeast(1)
        val latentH = (height.coerceAtLeast(8) / 8).coerceAtLeast(1)
        return axisTiles(latentW) * axisTiles(latentH)
    }

    fun axisTiles(dimension: Int): Int {
        if (VAE_TILE_LATENT >= dimension) return 1
        val extent = dimension - VAE_TILE_LATENT
        val target = extent / ((1.0 - VAE_TILE_OVERLAP) * VAE_TILE_LATENT)
        val minIntervals = 1 + (extent - 1) / (VAE_TILE_LATENT - 1)
        val maxIntervals = maxOf(1, 2 * extent / VAE_TILE_LATENT)
        fun clamp(v: Int) = v.coerceIn(minIntervals, maxIntervals)
        val lower = clamp(floor(target).toInt())
        val upper = clamp(ceil(target).toInt())
        fun error(count: Int) = abs(1.0 / count - 1.0 / target)
        val intervals = if (error(upper) < error(lower)) upper else lower
        return intervals + 1
    }

    data class StageWeights(val encodeShare: Float, val sampleShare: Float, val decodeShare: Float) {
        val encodeEnd: Float get() = LOAD_FLOOR + encodeShare
        val sampleEnd: Float get() = PROGRESS_MAX - decodeShare
    }

    fun stageWeights(est: StageEstimates): StageWeights {
        val total = est.totalMs.coerceAtLeast(1L).toFloat()
        val encodeShare = (est.encodeMs.coerceAtLeast(0L) / total).coerceIn(0.06f, 0.35f)
        val decodeShare = (est.decodeMs.coerceAtLeast(0L) / total).coerceIn(0.05f, 0.25f)
        return StageWeights(encodeShare, PROGRESS_MAX - LOAD_FLOOR - encodeShare - decodeShare, decodeShare)
    }

    /** Step 0 announces the stage; positive indices count completed steps or tiles. */
    data class StepProgress(
        val completed: Int = 0,
        val total: Int = 0,
        val lastStepAtMs: Long? = null,
    ) {
        fun record(
            step: Int,
            steps: Int,
            nowMs: Long,
            startedAtMs: Long? = null,
            minStepMs: Long = 0L,
            uploading: Boolean = false,
        ): StepProgress {
            if (uploading || steps <= 0 || step !in 0..steps || step < completed) return this
            if (total > 0 && steps != total) return this
            if (step > completed && minStepMs > 0L) {
                val baselineMs = lastStepAtMs ?: startedAtMs
                if (baselineMs != null && nowMs - baselineMs < minStepMs * (step - completed)) {
                    return this
                }
            }
            return StepProgress(step, steps, if (step > completed) nowMs else lastStepAtMs)
        }

        fun measuredPerStepMs(startedAtMs: Long): Double? {
            val spentMs = (lastStepAtMs ?: return null) - startedAtMs
            return if (completed > 0 && spentMs > 0) spentMs.toDouble() / completed else null
        }

        fun interpolatedSteps(startedAtMs: Long, nowMs: Long, perStepMs: Double, totalSteps: Int): Double {
            val elapsedMs = (nowMs - (lastStepAtMs ?: startedAtMs)).coerceAtLeast(0L)
            val subStep = if (perStepMs > 0.0 && perStepMs.isFinite()) {
                (elapsedMs / perStepMs).coerceIn(0.0, 0.92)
            } else {
                0.0
            }
            return (completed + subStep).coerceAtMost(totalSteps.coerceAtLeast(0).toDouble())
        }
    }

    data class StageProgress(
        val stage: Int,
        val startedAtMs: Long,
        val steps: StepProgress = StepProgress(),
    )

    data class ProgressEstimate(val fraction: Float, val remainingMs: Long)

    fun progress(
        est: StageEstimates,
        state: StageProgress,
        nowMs: Long,
        previousFraction: Float,
    ): ProgressEstimate {
        val weights = stageWeights(est)
        val elapsedMs = (nowMs - state.startedAtMs).coerceAtLeast(0L)
        val (fraction, remainingMs) = when (state.stage) {
            ImageEngine.STAGE_ENCODING -> {
                val part = softProgress(elapsedMs, est.encodeMs.toDouble())
                val encodeRemaining = (est.encodeMs - elapsedMs).coerceAtLeast(0L)
                (LOAD_FLOOR + weights.encodeShare * 0.95f * part) to
                    (encodeRemaining + est.samplingMs + est.decodeMs)
            }
            ImageEngine.STAGE_SAMPLING -> {
                val steps = state.steps
                val total = (if (steps.total > 0) steps.total else est.steps).coerceAtLeast(1)
                val speed = steps.measuredPerStepMs(state.startedAtMs) ?: est.perStepMs.toDouble()
                val done = steps.interpolatedSteps(state.startedAtMs, nowMs, speed, total)
                val fraction = weights.encodeEnd + weights.sampleShare * (done / total).toFloat()
                val remaining = if (speed > 0.0 && speed.isFinite()) {
                    ((total - done) * speed + est.decodeMs.coerceAtLeast(0L)).toLong()
                } else {
                    est.decodeMs.coerceAtLeast(0L)
                }
                fraction.coerceAtMost(weights.sampleEnd) to remaining
            }
            ImageEngine.STAGE_DECODING -> {
                val steps = state.steps
                if (steps.total > 0) {
                    val speed = steps.measuredPerStepMs(state.startedAtMs)
                        ?: (est.decodeMs.coerceAtLeast(0L).toDouble() / steps.total)
                    val done = steps.interpolatedSteps(state.startedAtMs, nowMs, speed, steps.total)
                    val part = (done / steps.total).toFloat()
                    val remaining = if (speed > 0.0 && speed.isFinite()) {
                        ((steps.total - done) * speed).toLong()
                    } else {
                        est.decodeMs - elapsedMs
                    }
                    (weights.sampleEnd + weights.decodeShare * part) to remaining
                } else {
                    val part = softProgress(elapsedMs, est.decodeMs.toDouble()).coerceAtMost(0.98f)
                    (weights.sampleEnd + weights.decodeShare * part) to (est.decodeMs - elapsedMs)
                }
            }
            else -> (LOAD_FLOOR * softProgress(elapsedMs, LOAD_CRAWL_MS)) to est.totalMs
        }
        val safePrevious = if (previousFraction.isFinite()) previousFraction else 0f
        val safeFraction = if (fraction.isFinite()) fraction else safePrevious
        return ProgressEstimate(
            maxOf(safePrevious, safeFraction).coerceIn(0f, PROGRESS_MAX),
            remainingMs.coerceAtLeast(MIN_REMAINING_MS),
        )
    }

    private fun softProgress(elapsedMs: Long, estimateMs: Double): Float {
        if (estimateMs <= 0.0 || !estimateMs.isFinite()) return 0f
        return (-expm1(-elapsedMs / estimateMs)).toFloat()
    }

    /**
     * Converts packed RGB24 preview bytes into an ARGB_8888 pixel array,
     * returning `null` if dimensions are invalid or [rgb] is truncated.
     */
    fun rgbToArgbPixels(rgb: ByteArray, width: Int, height: Int): IntArray? {
        if (width <= 0 || height <= 0) return null
        val pixelCount = width.toLong() * height.toLong()
        if (pixelCount <= 0L || pixelCount > Int.MAX_VALUE / 3) return null
        val count = pixelCount.toInt()
        if (rgb.size < count * 3) return null
        val argb = IntArray(count)
        for (i in 0 until count) {
            val o = i * 3
            argb[i] = (0xFF shl 24) or
                ((rgb[o].toInt() and 0xFF) shl 16) or
                ((rgb[o + 1].toInt() and 0xFF) shl 8) or
                (rgb[o + 2].toInt() and 0xFF)
        }
        return argb
    }
}
