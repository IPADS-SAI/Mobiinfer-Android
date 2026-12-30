package com.mobiinfer.demo

import android.animation.ValueAnimator
import android.content.Context
import android.content.res.Configuration
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.graphics.drawable.Drawable
import android.os.Build
import android.os.SystemClock
import android.util.AttributeSet
import android.util.TypedValue
import android.view.View
import androidx.core.content.ContextCompat
import com.google.android.material.color.MaterialColors
import androidx.core.graphics.drawable.DrawableCompat
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * Dual-channel live full-duplex audio HUD view with zero allocations inside [onDraw].
 *
 * Left track renders 14 emerald/teal capsule bars for the user's continuously open
 * microphone (instant barge-in), center renders a bi-directional full-duplex status bridge,
 * and right track renders 14 sky/indigo capsule bars for 24 kHz AI speech playback.
 */
class DuplexWaveformView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0,
) : View(context, attrs, defStyleAttr) {

    private val density = resources.displayMetrics.density

    private fun dp(value: Float): Float = value * density
    private fun sp(value: Float): Float =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, value, resources.displayMetrics)

    private val cardRect = RectF()
    private val flashRect = RectF()
    private val badgeRect = RectF()
    private val barRect = RectF()

    private val micHistory = FloatArray(BAR_COUNT)
    private val micDisplay = FloatArray(BAR_COUNT)
    private val aiHistory = FloatArray(BAR_COUNT)
    private val aiDisplay = FloatArray(BAR_COUNT)
    private val aiBarColors = IntArray(BAR_COUNT)

    private var userSpeaking = false
    private var aiSpeaking = false
    private var micMuted = false
    private var latestMicLevel = 0f
    private var latestAiLevel = 0f
    private var bargeInFlashUntilMs = 0L
    private var lastFrameMs = 0L

    private var userLiveLabel = ""
    private var userMutedLabel = ""
    private var duplexBadgeLabel = ""
    private var aiLabel = ""
    private var aiLabelWidthPx = 0f
    private var badgeContentWidthPx = 0f
    private var badgeWidthPx = 0f

    private val headerIconSizePx = dp(13f).roundToInt().coerceAtLeast(1)
    private val badgeIconSizePx = dp(12f).roundToInt().coerceAtLeast(1)
    private val badgeIconGapPx = dp(3.5f)

    // Pre-loaded vector icons (mutated + wrapped once in init; zero allocation in onDraw).
    private val micOnDrawable: Drawable? =
        ContextCompat.getDrawable(context, R.drawable.ic_mic)?.mutate()?.let(DrawableCompat::wrap)
    private val micOffDrawable: Drawable? =
        ContextCompat.getDrawable(context, R.drawable.ic_mic_off)?.mutate()?.let(DrawableCompat::wrap)
    private val duplexArrowsDrawable: Drawable? =
        ContextCompat.getDrawable(context, R.drawable.ic_vc_duplex_arrows)?.mutate()?.let(DrawableCompat::wrap)
    private val speakerDrawable: Drawable? =
        ContextCompat.getDrawable(context, R.drawable.ic_vc_speaker)?.mutate()?.let(DrawableCompat::wrap)

    private var lastMicOnTint = 0
    private var lastMicOffTint = 0
    private var lastDuplexTint = 0
    private var lastSpeakerTint = 0

    private val cardFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = COLOR_CARD_BG
    }
    private val cardBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(1f)
        color = COLOR_CARD_BORDER
    }
    private val flashWashPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = COLOR_BARGE_IN_AMBER
    }
    private val flashBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(2f)
        color = COLOR_BARGE_IN_AMBER
    }
    private val barPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val dotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = sp(11.5f)
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        color = COLOR_LABEL_TEXT
    }
    private val badgeFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val badgeBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = dp(1f)
    }
    private val badgeTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = sp(10.5f)
        typeface = Typeface.create("sans-serif-medium", Typeface.BOLD)
        textAlign = Paint.Align.LEFT
        color = COLOR_BADGE_TEXT
    }

    init {
        for (i in 0 until BAR_COUNT) {
            val t = i.toFloat() / (BAR_COUNT - 1).coerceAtLeast(1)
            aiBarColors[i] = blendRgb(COLOR_AI_SKY, COLOR_AI_INDIGO, t)
            micDisplay[i] = AMBIENT_FLOOR
            aiDisplay[i] = SILENT_FLOOR
        }
        reloadLocalizedLabels()
    }

    private fun reloadLocalizedLabels() {
        userLiveLabel = context.getString(R.string.omni_vc_waveform_user_live)
        userMutedLabel = context.getString(R.string.omni_vc_waveform_user_muted)
        duplexBadgeLabel = context.getString(R.string.omni_vc_waveform_duplex_badge)
        aiLabel = context.getString(R.string.omni_vc_waveform_ai_24k)
        aiLabelWidthPx = labelPaint.measureText(aiLabel)
        val duplexLabelWidthPx = badgeTextPaint.measureText(duplexBadgeLabel)
        badgeContentWidthPx = if (duplexArrowsDrawable != null) {
            badgeIconSizePx + badgeIconGapPx + duplexLabelWidthPx
        } else {
            duplexLabelWidthPx
        }
        badgeWidthPx = badgeContentWidthPx + dp(16f)
    }

    override fun onConfigurationChanged(newConfig: Configuration?) {
        super.onConfigurationChanged(newConfig)
        reloadLocalizedLabels()
        invalidate()
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        val inset = dp(1f)
        cardRect.set(inset, inset, w - inset, h - inset)
        val flashInset = dp(1.5f)
        flashRect.set(flashInset, flashInset, w - flashInset, h - flashInset)
    }

    fun updateLevels(
        micLevel: Float,
        aiLevel: Float,
        userSpeaking: Boolean,
        aiSpeaking: Boolean,
        micMuted: Boolean,
    ) {
        val clampedMic = if (micMuted) 0f else micLevel.coerceIn(0f, 1f)
        val clampedAi = aiLevel.coerceIn(0f, 1f)
        this.latestMicLevel = clampedMic
        this.latestAiLevel = clampedAi
        this.userSpeaking = !micMuted && userSpeaking
        this.aiSpeaking = aiSpeaking
        this.micMuted = micMuted

        pushSample(micHistory, clampedMic)
        // Move the rendered envelope with its sample instead of smoothing a different sample into each bar.
        System.arraycopy(micDisplay, 1, micDisplay, 0, BAR_COUNT - 1)
        pushSample(aiHistory, clampedAi)
        postInvalidateOnAnimation()
    }

    fun triggerBargeInFlash() {
        bargeInFlashUntilMs = SystemClock.uptimeMillis() + BARGE_IN_FLASH_MS
        postInvalidateOnAnimation()
    }

    private fun pushSample(history: FloatArray, value: Float) {
        System.arraycopy(history, 1, history, 0, BAR_COUNT - 1)
        history[BAR_COUNT - 1] = value
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return

        val nowMs = SystemClock.uptimeMillis()
        val animationsEnabled =
            Build.VERSION.SDK_INT < Build.VERSION_CODES.O || ValueAnimator.areAnimatorsEnabled()
        val dtFactor = if (!animationsEnabled || lastFrameMs == 0L) {
            1f
        } else {
            val dtMs = (nowMs - lastFrameMs).coerceIn(8L, 80L)
            (dtMs / 48f).coerceIn(0.22f, 1f)
        }
        lastFrameMs = nowMs

        val cornerRadius = dp(18f)
        canvas.drawRoundRect(cardRect, cornerRadius, cornerRadius, cardFillPaint)

        val flashRemaining = bargeInFlashUntilMs - nowMs
        val flashFraction = if (flashRemaining > 0L) {
            (flashRemaining.toFloat() / BARGE_IN_FLASH_MS.toFloat()).coerceIn(0f, 1f)
        } else {
            0f
        }

        if (flashFraction > 0f) {
            flashWashPaint.alpha = (42f * flashFraction).toInt().coerceIn(0, 255)
            canvas.drawRoundRect(cardRect, cornerRadius, cornerRadius, flashWashPaint)
            flashBorderPaint.alpha = (245f * flashFraction).toInt().coerceIn(0, 255)
            canvas.drawRoundRect(flashRect, cornerRadius, cornerRadius, flashBorderPaint)
        } else {
            canvas.drawRoundRect(cardRect, cornerRadius, cornerRadius, cardBorderPaint)
        }

        val padX = dp(14f)
        val headerBaselineY = dp(21f)
        val dotRadius = dp(3.5f)
        val headerMidY = headerBaselineY + (labelPaint.ascent() + labelPaint.descent()) * 0.5f
        val headerIconTop = (headerMidY - headerIconSizePx * 0.5f).roundToInt()

        // Left header: User live mic indicator dot + mic/mic_off vector icon + label
        val leftChannelAccent = when {
            micMuted -> COLOR_MIC_MUTED
            flashFraction > 0f -> COLOR_BARGE_IN_AMBER
            userSpeaking -> COLOR_USER_ACTIVE
            else -> COLOR_USER_AMBIENT
        }
        dotPaint.color = leftChannelAccent
        val leftDotX = padX + dotRadius
        canvas.drawCircle(leftDotX, headerMidY, dotRadius, dotPaint)

        var leftTextStartX = leftDotX + dotRadius + dp(5.5f)
        val activeMicDrawable = if (micMuted) micOffDrawable else micOnDrawable
        if (activeMicDrawable != null) {
            if (micMuted) {
                if (lastMicOffTint != leftChannelAccent) {
                    DrawableCompat.setTint(activeMicDrawable, leftChannelAccent)
                    lastMicOffTint = leftChannelAccent
                }
            } else if (lastMicOnTint != leftChannelAccent) {
                DrawableCompat.setTint(activeMicDrawable, leftChannelAccent)
                lastMicOnTint = leftChannelAccent
            }
            val iconLeft = (leftDotX + dotRadius + dp(4.5f)).roundToInt()
            activeMicDrawable.setBounds(
                iconLeft,
                headerIconTop,
                iconLeft + headerIconSizePx,
                headerIconTop + headerIconSizePx,
            )
            activeMicDrawable.draw(canvas)
            leftTextStartX = iconLeft + headerIconSizePx + dp(3.5f)
        }

        labelPaint.textAlign = Paint.Align.LEFT
        labelPaint.color = if (micMuted) COLOR_LABEL_MUTED else COLOR_LABEL_TEXT
        val userLabel = if (micMuted) userMutedLabel else userLiveLabel
        canvas.drawText(userLabel, leftTextStartX, headerBaselineY, labelPaint)

        // Right header: speaker vector icon + AI 24kHz label + live indicator dot
        val rightDotX = w - padX - dotRadius
        val aiActiveNow = aiSpeaking || latestAiLevel > 0.05f
        dotPaint.color = if (aiActiveNow) COLOR_AI_SKY else COLOR_IDLE_DOT
        canvas.drawCircle(rightDotX, headerMidY, dotRadius, dotPaint)

        val rightTextEndX = rightDotX - dotRadius - dp(5.5f)
        labelPaint.textAlign = Paint.Align.RIGHT
        labelPaint.color = COLOR_LABEL_TEXT
        canvas.drawText(aiLabel, rightTextEndX, headerBaselineY, labelPaint)

        val speakerIcon = speakerDrawable
        if (speakerIcon != null) {
            val speakerAccent = if (aiActiveNow) COLOR_AI_SKY else COLOR_AI_IDLE_ICON
            if (lastSpeakerTint != speakerAccent) {
                DrawableCompat.setTint(speakerIcon, speakerAccent)
                lastSpeakerTint = speakerAccent
            }
            val speakerRight = (rightTextEndX - aiLabelWidthPx - dp(3.5f)).roundToInt()
            speakerIcon.setBounds(
                speakerRight - headerIconSizePx,
                headerIconTop,
                speakerRight,
                headerIconTop + headerIconSizePx,
            )
            speakerIcon.draw(canvas)
        }

        // Waveform stage & center full-duplex badge
        val trackTop = dp(31f)
        val trackBottom = (h - dp(11f)).coerceAtLeast(trackTop + dp(16f))
        val trackCenterY = (trackTop + trackBottom) * 0.5f
        val maxBarHeight = trackBottom - trackTop
        val minBarHeight = dp(4.5f)

        val centerX = w * 0.5f
        val badgeHalfW = (badgeWidthPx * 0.5f).coerceAtMost(w * 0.25f)
        val badgeHalfH = dp(11.5f)
        badgeRect.set(
            centerX - badgeHalfW,
            trackCenterY - badgeHalfH,
            centerX + badgeHalfW,
            trackCenterY + badgeHalfH,
        )

        val bothActive = !micMuted && (userSpeaking || latestMicLevel > 0.06f) &&
            (aiSpeaking || latestAiLevel > 0.06f)
        val duplexIconTint: Int
        when {
            flashFraction > 0f -> {
                badgeFillPaint.color = COLOR_BADGE_BG_FLASH
                badgeBorderPaint.color = COLOR_BARGE_IN_AMBER
                badgeTextPaint.color = COLOR_BADGE_TEXT_FLASH
                duplexIconTint = COLOR_BADGE_TEXT_FLASH
            }
            bothActive -> {
                badgeFillPaint.color = COLOR_BADGE_BG_DUPLEX
                badgeBorderPaint.color = COLOR_USER_ACTIVE
                badgeTextPaint.color = COLOR_BADGE_TEXT
                duplexIconTint = COLOR_USER_ACTIVE
            }
            else -> {
                badgeFillPaint.color = COLOR_BADGE_BG_IDLE
                badgeBorderPaint.color = COLOR_CARD_BORDER
                badgeTextPaint.color = COLOR_BADGE_TEXT
                duplexIconTint = COLOR_BADGE_TEXT
            }
        }
        val badgeRadius = badgeHalfH
        canvas.drawRoundRect(badgeRect, badgeRadius, badgeRadius, badgeFillPaint)
        canvas.drawRoundRect(badgeRect, badgeRadius, badgeRadius, badgeBorderPaint)

        val badgeTextY = trackCenterY - (badgeTextPaint.descent() + badgeTextPaint.ascent()) * 0.5f
        val contentStartX = centerX - badgeContentWidthPx * 0.5f
        val arrowsIcon = duplexArrowsDrawable
        if (arrowsIcon != null) {
            if (lastDuplexTint != duplexIconTint) {
                DrawableCompat.setTint(arrowsIcon, duplexIconTint)
                lastDuplexTint = duplexIconTint
            }
            val iconLeft = contentStartX.roundToInt()
            val iconTop = (trackCenterY - badgeIconSizePx * 0.5f).roundToInt()
            arrowsIcon.setBounds(
                iconLeft,
                iconTop,
                iconLeft + badgeIconSizePx,
                iconTop + badgeIconSizePx,
            )
            arrowsIcon.draw(canvas)
            canvas.drawText(
                duplexBadgeLabel,
                contentStartX + badgeIconSizePx + badgeIconGapPx,
                badgeTextY,
                badgeTextPaint,
            )
        } else {
            canvas.drawText(duplexBadgeLabel, contentStartX, badgeTextY, badgeTextPaint)
        }

        // Animate and draw Left 14 bars (User Mic) & Right 14 bars (AI 24kHz)
        var needsNextFrame = flashFraction > 0f
        val phaseRad = if (animationsEnabled) (nowMs % 2400L).toFloat() * (TWO_PI / 2400f) else 0f

        val leftTrackStart = padX
        val leftTrackEnd = (badgeRect.left - dp(10f)).coerceAtLeast(leftTrackStart + dp(28f))
        if (drawBarTrack(
                canvas = canvas,
                startX = leftTrackStart,
                endX = leftTrackEnd,
                centerY = trackCenterY,
                minBarH = minBarHeight,
                maxBarH = maxBarHeight,
                history = micHistory,
                display = micDisplay,
                isLeftUserTrack = true,
                dtFactor = dtFactor,
                phaseRad = phaseRad,
                flashFraction = flashFraction,
                animationsEnabled = animationsEnabled,
            )
        ) {
            needsNextFrame = true
        }

        val rightTrackStart = (badgeRect.right + dp(10f)).coerceAtMost(w - padX - dp(28f))
        val rightTrackEnd = w - padX
        if (drawBarTrack(
                canvas = canvas,
                startX = rightTrackStart,
                endX = rightTrackEnd,
                centerY = trackCenterY,
                minBarH = minBarHeight,
                maxBarH = maxBarHeight,
                history = aiHistory,
                display = aiDisplay,
                isLeftUserTrack = false,
                dtFactor = dtFactor,
                phaseRad = phaseRad,
                flashFraction = flashFraction,
                animationsEnabled = animationsEnabled,
            )
        ) {
            needsNextFrame = true
        }

        // Keep gentle ambient breathing on the open mic track when animations are enabled
        // so the user visually sees their mic channel stays live even while AI is talking.
        if (needsNextFrame || (animationsEnabled && isShown && (!micMuted || aiSpeaking))) {
            postInvalidateDelayed(if (needsNextFrame) 16L else 48L)
        }
    }

    private fun drawBarTrack(
        canvas: Canvas,
        startX: Float,
        endX: Float,
        centerY: Float,
        minBarH: Float,
        maxBarH: Float,
        history: FloatArray,
        display: FloatArray,
        isLeftUserTrack: Boolean,
        dtFactor: Float,
        phaseRad: Float,
        flashFraction: Float,
        animationsEnabled: Boolean,
    ): Boolean {
        val span = endX - startX
        if (span <= 4f) return false
        val step = span / BAR_COUNT.toFloat()
        val barWidth = (step * 0.56f).coerceIn(dp(2.5f), dp(5.5f))
        val barRadius = barWidth * 0.5f
        var animating = false

        for (i in 0 until BAR_COUNT) {
            // Left track flows oldest -> newest toward the center bridge;
            // Right track mirrors newest -> oldest outward from the center bridge.
            val sampleIndex = if (isLeftUserTrack) i else (BAR_COUNT - 1 - i)
            val raw = history[sampleIndex]

            val target = if (isLeftUserTrack) {
                if (micMuted) {
                    MUTED_FLOOR
                } else {
                    val wave = if (animationsEnabled) {
                        0.015f * (0.5f + 0.5f * sin(phaseRad + i * 0.55f))
                    } else {
                        0.008f
                    }
                    max(AMBIENT_FLOOR + wave, raw)
                }
            } else {
                val envelope = 0.72f + 0.28f * sin((i + 1).toFloat() / (BAR_COUNT + 1).toFloat() * PI_F)
                val idleWave = if (aiSpeaking && animationsEnabled) {
                    0.05f * (0.5f + 0.5f * sin(phaseRad * 1.4f + i * 0.6f))
                } else {
                    0f
                }
                max(SILENT_FLOOR + idleWave, (raw * envelope).coerceIn(0f, 1f))
            }

            val current = display[i]
            val speed = if (isLeftUserTrack) {
                if (target >= current || micMuted) 1f else minOf(1f, dtFactor * 0.55f)
            } else if (target > current) {
                minOf(1f, dtFactor * 0.62f)
            } else {
                minOf(1f, dtFactor * 0.32f)
            }
            val next = if (!animationsEnabled) target else current + (target - current) * speed
            display[i] = next
            if (abs(target - next) > 0.008f) {
                animating = true
            }

            val barH = (minBarH + (maxBarH - minBarH) * next.coerceIn(0f, 1f)).coerceAtLeast(barWidth)
            val cx = startX + step * (i + 0.5f)
            barRect.set(
                cx - barRadius,
                centerY - barH * 0.5f,
                cx + barRadius,
                centerY + barH * 0.5f,
            )

            barPaint.color = if (isLeftUserTrack) {
                when {
                    micMuted -> COLOR_MIC_MUTED
                    flashFraction > 0.25f && (userSpeaking || next > 0.22f) ->
                        blendRgb(COLOR_USER_ACTIVE, COLOR_BARGE_IN_AMBER, flashFraction * 0.55f)
                    userSpeaking || next > 0.18f -> COLOR_USER_ACTIVE
                    else -> COLOR_USER_AMBIENT
                }
            } else {
                if (aiSpeaking || next > 0.16f) {
                    aiBarColors[i]
                } else {
                    COLOR_AI_IDLE_BAR
                }
            }
            canvas.drawRoundRect(barRect, barRadius, barRadius, barPaint)
        }
        return animating
    }

    private companion object {
        const val BAR_COUNT = 14
        const val BARGE_IN_FLASH_MS = 650L
        const val PI_F = 3.1415927f
        const val TWO_PI = 6.2831855f

        const val MUTED_FLOOR = 0.08f
        const val SILENT_FLOOR = 0.09f
        const val AMBIENT_FLOOR = 0.06f

        const val COLOR_CARD_BG = 0xCC0B0F17.toInt()
        const val COLOR_CARD_BORDER = 0x2EFFFFFF
        const val COLOR_USER_ACTIVE = 0xFF34D399.toInt()
        const val COLOR_USER_AMBIENT = 0x736EE7B7.toInt()
        const val COLOR_MIC_MUTED = 0xFF6B7280.toInt()
        const val COLOR_AI_SKY = 0xFF60A5FA.toInt()
        const val COLOR_AI_INDIGO = 0xFF818CF8.toInt()
        const val COLOR_AI_IDLE_BAR = 0x66475569
        const val COLOR_AI_IDLE_ICON = 0xFF94A3B8.toInt()
        const val COLOR_IDLE_DOT = 0xFF475569.toInt()
        const val COLOR_BARGE_IN_AMBER = 0xFFF59E0B.toInt()

        const val COLOR_LABEL_TEXT = 0xFFF1F5F9.toInt()
        const val COLOR_LABEL_MUTED = 0xFF9CA3AF.toInt()
        const val COLOR_BADGE_BG_IDLE = 0x1FFFFFFF
        const val COLOR_BADGE_BG_DUPLEX = 0x3334D399
        const val COLOR_BADGE_BG_FLASH = 0x3DF59E0B
        const val COLOR_BADGE_TEXT = 0xFFE2E8F0.toInt()
        const val COLOR_BADGE_TEXT_FLASH = 0xFFFDE68A.toInt()

        fun blendRgb(c1: Int, c2: Int, ratio: Float): Int {
            val t = ratio.coerceIn(0f, 1f)
            val inv = 1f - t
            val a = (Color.alpha(c1) * inv + Color.alpha(c2) * t).toInt()
            val r = (Color.red(c1) * inv + Color.red(c2) * t).toInt()
            val g = (Color.green(c1) * inv + Color.green(c2) * t).toInt()
            val b = (Color.blue(c1) * inv + Color.blue(c2) * t).toInt()
            return Color.argb(a, r, g, b)
        }
    }
}

/** Seven live level bars for the composer recording HUD. */
internal class HoldToTalkLevelView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val activeColor = MaterialColors.getColor(this, com.google.android.material.R.attr.colorPrimary)
    private val cancelColor = MaterialColors.getColor(this, com.google.android.material.R.attr.colorError)
    private var level = 0f
    private var canceling = false

    fun updateLevel(value: Float) {
        level = maxOf(value, level * 0.72f)
        invalidate()
    }

    fun setCanceling(value: Boolean) {
        canceling = value
        invalidate()
    }

    fun reset() {
        level = 0f
        canceling = false
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        paint.color = if (canceling) cancelColor else activeColor
        val step = width / 7f
        val radius = step / 4f
        val centerY = height / 2f
        for (i in 0..6) {
            val weight = 1f - abs(3 - i) * 0.17f
            val halfHeight = maxOf(radius, centerY * level * weight)
            val centerX = step * (i + 0.5f)
            canvas.drawRoundRect(
                centerX - radius, centerY - halfHeight, centerX + radius, centerY + halfHeight,
                radius, radius, paint,
            )
        }
    }
}
