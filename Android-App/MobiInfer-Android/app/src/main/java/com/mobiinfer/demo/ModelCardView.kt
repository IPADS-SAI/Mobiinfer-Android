package com.mobiinfer.demo

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BlurMaskFilter
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Rect
import android.graphics.RectF
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import android.widget.FrameLayout
import kotlin.math.ceil

/**
 * Model card container: continuous 16dp corners, soft blurred shadow, and
 * widened vertical hit targets for compact text actions.
 */
class ModelCardView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0,
) : FrameLayout(context, attrs, defStyleAttr) {

    private class Target(val view: View, val expandY: Int)

    private val targets = ArrayList<Target>()
    private var activeTarget: View? = null
    private var activeLeft = 0
    private var activeTop = 0

    private val density = resources.displayMetrics.density
    private val visualRadiusPx = resources.getDimension(R.dimen.model_card_corner_radius)
    private val shadowOffsetYPx = resources.getDimension(R.dimen.model_card_shadow_offset_y)
    private val shadowBlurPx = resources.getDimension(R.dimen.model_card_shadow_blur_radius)
    private val shadowPaddingPx = resources.getDimension(R.dimen.model_card_shadow_padding)
    private val shadowColor = context.getColor(R.color.model_card_shadow)
    private val shadowPaint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private var shapePath: Path? = null
    private var shadowBitmap: Bitmap? = null

    init {
        setWillNotDraw(false)
    }

    fun setCardBackgroundColor(color: Int) {
        fillPaint.color = color
        invalidate()
    }

    fun clearTouchTargets() {
        targets.clear()
        activeTarget = null
    }

    fun addTouchTarget(view: View, expandY: Int) {
        targets.removeAll { it.view === view }
        if (expandY >= 0) targets.add(Target(view, expandY))
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        shapePath = if (w > 0 && h > 0) {
            continuousCornerPath(0f, 0f, w.toFloat(), h.toFloat(), visualRadiusPx)
        } else {
            null
        }
        buildShadowBitmap(w, h)
        invalidate()
    }

    private fun buildShadowBitmap(w: Int, h: Int) {
        if (w <= 0 || h <= 0 || shadowColor == 0) {
            shadowBitmap = null
            return
        }
        val padDp = shadowPaddingPx / density
        val wDp = ceil(w / density).toInt() + ceil(padDp).toInt() * 2
        val hDp = ceil(h / density).toInt() + ceil(padDp).toInt() * 2
        val bitmap = Bitmap.createBitmap(wDp, hDp, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        val path = continuousCornerPath(
            padDp,
            padDp,
            padDp + w / density,
            padDp + h / density,
            visualRadiusPx / density,
        )
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = shadowColor
            maskFilter = BlurMaskFilter(shadowBlurPx / density, BlurMaskFilter.Blur.NORMAL)
        }
        canvas.translate(0f, shadowOffsetYPx / density)
        canvas.drawPath(path, paint)
        shadowBitmap = bitmap
    }

    override fun onDraw(canvas: Canvas) {
        shapePath?.let { canvas.drawPath(it, fillPaint) }
    }

    override fun draw(canvas: Canvas) {
        shadowBitmap?.let { bitmap ->
            val left = -shadowPaddingPx
            val top = -shadowPaddingPx
            val dst = RectF(
                left,
                top,
                left + bitmap.width * density,
                top + bitmap.height * density,
            )
            canvas.drawBitmap(bitmap, null, dst, shadowPaint)
        }
        val path = shapePath
        if (path == null) {
            super.draw(canvas)
            return
        }
        val save = canvas.save()
        canvas.clipPath(path)
        super.draw(canvas)
        canvas.restoreToCount(save)
    }

    override fun dispatchTouchEvent(ev: MotionEvent): Boolean {
        val action = ev.actionMasked
        activeTarget?.let { target ->
            val copy = MotionEvent.obtain(ev)
            copy.offsetLocation(-activeLeft.toFloat(), -activeTop.toFloat())
            val handled = target.dispatchTouchEvent(copy)
            copy.recycle()
            if (action == MotionEvent.ACTION_UP || action == MotionEvent.ACTION_CANCEL) {
                activeTarget = null
            }
            return handled
        }
        if (action == MotionEvent.ACTION_DOWN) {
            val base = Rect()
            val hit = Rect()
            val cardLoc = IntArray(2)
            getLocationInWindow(cardLoc)
            var bestTarget: View? = null
            var bestLeft = 0
            var bestTop = 0
            var bestDistance = Float.MAX_VALUE
            val x = ev.x.toInt()
            val y = ev.y.toInt()
            for (t in targets) {
                if (t.view.visibility != View.VISIBLE) continue
                val viewLoc = IntArray(2)
                t.view.getLocationInWindow(viewLoc)
                val left = viewLoc[0] - cardLoc[0]
                val top = viewLoc[1] - cardLoc[1]
                base.set(left, top, left + t.view.width, top + t.view.height)
                hit.set(base)
                hit.top -= t.expandY
                hit.bottom += t.expandY
                if (hit.contains(x, y)) {
                    val distance = kotlin.math.abs(ev.y - base.exactCenterY())
                    if (distance < bestDistance) {
                        bestDistance = distance
                        bestTarget = t.view
                        bestLeft = base.left
                        bestTop = base.top
                    }
                }
            }
            bestTarget?.let { target ->
                activeTarget = target
                activeLeft = bestLeft
                activeTop = bestTop
                val copy = MotionEvent.obtain(ev)
                copy.offsetLocation(-activeLeft.toFloat(), -activeTop.toFloat())
                val handled = target.dispatchTouchEvent(copy)
                copy.recycle()
                return handled
            }
        }
        return super.dispatchTouchEvent(ev)
    }
}

private const val REACH = 1.52866483f
private const val R_EDGE = 1.52866483f
private const val C1X = 1.08849323f
private const val C2X = 0.86840689f
private const val C1Y = 1.08849299f
private const val C2Y = 0.86840701f
private const val P1X = 0.66993427f
private const val P1Y = 0.06549600f
private const val P2X = 0.63149399f
private const val P2Y = 0.07491100f
private const val C3X = 0.37282392f
private const val C3Y = 0.16905899f
private const val C4X = 0.16906013f
private const val C4Y = 0.37282401f
private const val P3X = 0.07491176f
private const val P3Y = 0.63149399f

private fun continuousCornerPath(
    left: Float,
    top: Float,
    right: Float,
    bottom: Float,
    visualRadiusPx: Float,
): Path {
    val width = right - left
    val height = bottom - top
    val halfShort = minOf(width, height) / 2f
    if (width <= 0f || height <= 0f) {
        return Path().apply { addRect(left, top, right, bottom, Path.Direction.CW) }
    }
    if (visualRadiusPx >= halfShort - 0.5f) {
        return Path().apply {
            addRoundRect(left, top, right, bottom, halfShort, halfShort, Path.Direction.CW)
        }
    }
    var r = visualRadiusPx / REACH
    val limit = halfShort / REACH
    if (r > limit) r = limit
    if (r <= 0f) {
        return Path().apply { addRect(left, top, right, bottom, Path.Direction.CW) }
    }

    fun tlX(x: Float) = left + x * r
    fun tlY(y: Float) = top + y * r
    fun trX(x: Float) = right - x * r
    fun trY(y: Float) = top + y * r
    fun brX(x: Float) = right - x * r
    fun brY(y: Float) = bottom - y * r
    fun blX(x: Float) = left + x * r
    fun blY(y: Float) = bottom - y * r

    val path = Path()
    path.moveTo(tlX(R_EDGE), tlY(0f))
    path.lineTo(trX(R_EDGE), trY(0f))
    path.cubicTo(trX(C1X), trY(0f), trX(C2X), trY(0f), trX(P1X), trY(P1Y))
    path.lineTo(trX(P2X), trY(P2Y))
    path.cubicTo(trX(C3X), trY(C3Y), trX(C4X), trY(C4Y), trX(P3X), trY(P3Y))
    path.cubicTo(trX(0f), trY(C2Y), trX(0f), trY(C1Y), trX(0f), trY(R_EDGE))
    path.lineTo(brX(0f), brY(R_EDGE))
    path.cubicTo(brX(0f), brY(C1Y), brX(0f), brY(C2Y), brX(P1Y), brY(P1X))
    path.lineTo(brX(P2Y), brY(P2X))
    path.cubicTo(brX(C4Y), brY(C4X), brX(C3Y), brY(C3X), brX(P3Y), brY(P3X))
    path.cubicTo(brX(C2X), brY(0f), brX(C1X), brY(0f), brX(R_EDGE), brY(0f))
    path.lineTo(blX(R_EDGE), blY(0f))
    path.cubicTo(blX(C1X), blY(0f), blX(C2X), blY(0f), blX(P1X), blY(P1Y))
    path.lineTo(blX(P2X), blY(P2Y))
    path.cubicTo(blX(C3X), blY(C3Y), blX(C4X), blY(C4Y), blX(P3X), blY(P3Y))
    path.cubicTo(blX(0f), blY(C2Y), blX(0f), blY(C1Y), blX(0f), blY(R_EDGE))
    path.lineTo(tlX(0f), tlY(R_EDGE))
    path.cubicTo(tlX(0f), tlY(C1Y), tlX(0f), tlY(C2Y), tlX(P1Y), tlY(P1X))
    path.lineTo(tlX(P2Y), tlY(P2X))
    path.cubicTo(tlX(C4Y), tlY(C4X), tlX(C3Y), tlY(C3X), tlX(P3Y), tlY(P3X))
    path.cubicTo(tlX(C2X), tlY(0f), tlX(C1X), tlY(0f), tlX(R_EDGE), tlY(0f))
    path.close()
    return path
}
