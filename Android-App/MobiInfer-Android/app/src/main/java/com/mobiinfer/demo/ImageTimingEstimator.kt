package com.mobiinfer.demo

import kotlin.math.abs
import kotlin.math.ceil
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
    const val MIN_TOTAL_ESTIMATE_MS: Long = 3_000L

    // Reference settings used for default checkpoint timings and area/CFG scaling.
    const val REFERENCE_SIDE: Int = 256
    const val REFERENCE_STEPS: Int = 4
    const val REFERENCE_PROMPT_CHARS: Int = 13

    // Additive encoder cost per prompt character beyond reference length.
    const val PROMPT_MS_PER_CHAR: Double = 18.6

    // Affine VAE decode cost: fixed setup plus constant per tile.
    const val DECODE_SETUP_MS: Long = 287L
    const val DECODE_MS_PER_TILE: Long = 2_554L

    // VAE tiling geometry in latent units (pixels / 8).
    const val VAE_TILE_LATENT: Int = 32
    const val VAE_TILE_OVERLAP: Double = 0.5

    // Default fallback timings when no draw spec is attached yet (weight load).
    const val DEFAULT_ENCODE_MS: Long = 11_500L
    const val DEFAULT_PER_STEP_MS: Long = 1_060L
    const val DEFAULT_DECODE_MS: Long = 2_800L

    // Plausibility floors preventing partial/corrupted timings from polluting prefs.
    const val MIN_PLAUSIBLE_ENCODE_MS: Long = 1_000L
    const val MIN_PLAUSIBLE_STEP_MS: Long = 50L

    fun isPlausibleTiming(steps: Int, encodeMs: Long, perStepMs: Long, decodeMs: Long): Boolean =
        steps > 0 &&
            perStepMs >= MIN_PLAUSIBLE_STEP_MS &&
            encodeMs >= MIN_PLAUSIBLE_ENCODE_MS &&
            decodeMs > 0L

    /**
     * Estimates total draw duration in ms by scaling either the last plausible
     * measurement for the same checkpoint or [defaultsFor] across area, step
     * count, CFG mode, prompt length, and VAE tile grid count.
     */
    fun totalEstimateMs(
        spec: ImageDrawSpec?,
        stored: LlamaEngine.Companion.ImageTiming?,
        expectedSteps: Int = 1,
    ): Long {
        if (spec == null) {
            return DEFAULT_ENCODE_MS + DEFAULT_DECODE_MS +
                DEFAULT_PER_STEP_MS * expectedSteps.coerceAtLeast(1)
        }
        val modelId = spec.modelId
        val isFp16 = !modelId.contains("q4", ignoreCase = true)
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
        val stepArea = areaScale.pow(if (isFp16) 0.20 else 0.62)

        fun cfgFactor(cfg: Float) = if (cfg > 1.05f) 2.3 else 1.0
        fun cfgEncodeFactor(cfg: Float) = if (cfg > 1.05f) 1.7 else 1.0
        val cfgScale = cfgFactor(spec.cfg) / cfgFactor(ref.cfg)
        val cfgEncodeScale = cfgEncodeFactor(spec.cfg) / cfgEncodeFactor(ref.cfg)

        val promptExtraMs = (spec.promptChars - ref.promptChars.coerceAtLeast(0)) * PROMPT_MS_PER_CHAR

        val encode = (base.encodeMs * encodeArea * cfgEncodeScale).toLong() + promptExtraMs.toLong()
        val perStep = (base.perStepMs * stepArea * cfgScale).toLong()
        val decode = (DECODE_SETUP_MS + DECODE_MS_PER_TILE * vaeTileCount(spec.width, spec.height)).toLong()
        return (encode + perStep * stepsThis + decode).coerceAtLeast(MIN_TOTAL_ESTIMATE_MS)
    }

    /** First-run reference timings for a checkpoint (256x256, 4 steps, CFG 1.0). */
    fun defaultsFor(modelId: String): BaseTiming {
        val isFp16 = !modelId.contains("q4", ignoreCase = true)
        return BaseTiming(
            encodeMs = if (isFp16) 9_500L else 10_600L,
            perStepMs = if (isFp16) 4_180L else 991L,
            decodeMs = 2_790L,
            recorded = LlamaEngine.Companion.ImageTiming(
                encodeMs = 0L,
                perStepMs = 0L,
                decodeMs = 0L,
                steps = REFERENCE_STEPS,
                width = REFERENCE_SIDE,
                height = REFERENCE_SIDE,
                cfg = 1.0f,
                promptChars = REFERENCE_PROMPT_CHARS,
            ),
        )
    }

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

    fun remainingMs(totalEstimateMs: Long, elapsedMs: Long): Long =
        (totalEstimateMs - elapsedMs.coerceAtLeast(0L)).coerceAtLeast(MIN_REMAINING_MS)

    fun progressFraction(
        totalEstimateMs: Long,
        elapsedMs: Long,
        shownFraction: Float,
        tickStarted: Boolean,
    ): Float {
        if (!tickStarted) return shownFraction.coerceIn(0f, PROGRESS_MAX)
        val raw = elapsedMs.coerceAtLeast(0L).toFloat() / totalEstimateMs.coerceAtLeast(1L)
        return maxOf(shownFraction, raw).coerceIn(0f, PROGRESS_MAX)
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
