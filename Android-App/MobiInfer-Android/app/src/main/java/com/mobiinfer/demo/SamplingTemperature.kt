package com.mobiinfer.demo

import android.content.Context
import java.util.Locale
import kotlin.math.roundToInt

/**
 * Pure sampling temperature sanitization, tier classification, and display formatting.
 *
 * Kept Android-free in its core functions so JVM unit tests can exhaustively verify
 * clamping, NaN/Inf fallback, 0.1 step snapping, and bilingual label formatting.
 */
object SamplingTemperature {
    const val DEFAULT = 0.6f
    const val MIN = 0.0f
    const val MAX = 1.5f
    const val STEP = 0.1f

    private const val MIN_TENTHS = 0
    private const val MAX_TENTHS = 15
    private const val DEFAULT_TENTHS = 6

    enum class Tier {
        GREEDY,
        FOCUSED,
        BALANCED,
        CREATIVE,
    }

    /**
     * Clamps [raw] into [[MIN], [MAX]] and snaps it onto the exact 0.1 slider grid.
     * Non-finite inputs (NaN / +/-Infinity) safely fall back to [DEFAULT].
     */
    fun sanitize(raw: Float): Float {
        if (!raw.isFinite()) return DEFAULT
        val clamped = raw.coerceIn(MIN, MAX)
        val tenths = (clamped * 10f).roundToInt().coerceIn(MIN_TENTHS, MAX_TENTHS)
        return if (tenths == 0) 0.0f else tenths / 10f
    }

    /** Returns the integer tenth-step representation (`0..15`) for exact grid comparisons. */
    fun toTenths(raw: Float): Int =
        (sanitize(raw) * 10f).roundToInt().coerceIn(MIN_TENTHS, MAX_TENTHS)

    fun isDefault(raw: Float): Boolean = toTenths(raw) == DEFAULT_TENTHS

    fun classify(raw: Float): Tier = when (val tenths = toTenths(raw)) {
        0 -> Tier.GREEDY
        in 1..5 -> Tier.FOCUSED
        DEFAULT_TENTHS -> Tier.BALANCED
        else -> Tier.CREATIVE
    }

    fun formatValue(raw: Float): String =
        String.format(Locale.US, "%.1f", sanitize(raw))

    fun formatLabel(
        raw: Float,
        greedyLabel: String,
        focusedLabel: String,
        balancedLabel: String,
        creativeLabel: String,
    ): String {
        val tierLabel = when (classify(raw)) {
            Tier.GREEDY -> greedyLabel
            Tier.FOCUSED -> focusedLabel
            Tier.BALANCED -> balancedLabel
            Tier.CREATIVE -> creativeLabel
        }
        return "${formatValue(raw)} · $tierLabel"
    }

    fun formatLabel(context: Context, raw: Float): String = formatLabel(
        raw = raw,
        greedyLabel = context.getString(R.string.sampling_temp_tier_greedy),
        focusedLabel = context.getString(R.string.sampling_temp_tier_focused),
        balancedLabel = context.getString(R.string.sampling_temp_tier_balanced),
        creativeLabel = context.getString(R.string.sampling_temp_tier_creative),
    )
}
