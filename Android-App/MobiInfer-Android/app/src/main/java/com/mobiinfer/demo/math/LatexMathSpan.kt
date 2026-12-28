package com.mobiinfer.demo.math

import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Typeface
import android.text.style.ReplacementSpan
import androidx.collection.LruCache
import com.mobiinfer.demo.math.LatexMathParser.AccentKind
import com.mobiinfer.demo.math.LatexMathParser.ColAlign
import com.mobiinfer.demo.math.LatexMathParser.FontStyle
import com.mobiinfer.demo.math.LatexMathParser.MathNode
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * 2D TeX box-layout [ReplacementSpan] rendering parsed [MathNode] trees onto Android [Canvas].
 *
 * - Dynamically inherits foreground color from the [TextView]'s [Paint] at draw time (adapts to
 *   dark/light theme, headings, and thinking-block muted text automatically).
 * - Scales down overly wide formulas smoothly when [maxWidthPx] is set so equations never clip
 *   off the right edge of narrow screens.
 * - Caches laid-out [MathBox] trees in a bounded [LruCache] for O(1) RecyclerView scrolling.
 */
internal class LatexMathSpan(
    private val latex: String,
    private val node: MathNode,
    val isDisplay: Boolean,
) : ReplacementSpan() {

    @Volatile
    private var maxWidthPx: Int = 0

    internal fun setMaxWidthPx(widthPx: Int) {
        if (widthPx > 0) {
            maxWidthPx = widthPx
        }
    }

    override fun getSize(
        paint: Paint,
        text: CharSequence?,
        start: Int,
        end: Int,
        fm: Paint.FontMetricsInt?,
    ): Int {
        val baseSize = resolveBaseSize(paint.textSize, isDisplay)
        val box = getOrBuildBox(latex, node, isDisplay, baseSize)
        val scale = computeFitScale(box.width, maxWidthPx)
        val scaledWidth = box.width * scale
        val scaledAscent = box.ascent * scale
        val scaledDescent = box.descent * scale

        if (fm != null) {
            val padTop = if (isDisplay) (baseSize * 0.34f).roundToInt() else (baseSize * 0.08f).roundToInt()
            val padBottom = if (isDisplay) (baseSize * 0.34f).roundToInt() else (baseSize * 0.08f).roundToInt()
            val reqAscent = -(ceil(scaledAscent).toInt() + padTop)
            val reqDescent = ceil(scaledDescent).toInt() + padBottom
            // Expand font metrics without ever shrinking below surrounding glyphs
            // (protects container lines like headings, list items, and table cells).
            fm.ascent = min(fm.ascent, reqAscent)
            fm.top = min(fm.top, reqAscent)
            fm.descent = max(fm.descent, reqDescent)
            fm.bottom = max(fm.bottom, reqDescent)
        }
        return ceil(scaledWidth).toInt().coerceAtLeast(1)
    }

    override fun draw(
        canvas: Canvas,
        text: CharSequence?,
        start: Int,
        end: Int,
        x: Float,
        top: Int,
        y: Int,
        bottom: Int,
        paint: Paint,
    ) {
        val baseSize = resolveBaseSize(paint.textSize, isDisplay)
        val box = getOrBuildBox(latex, node, isDisplay, baseSize)
        val scale = computeFitScale(box.width, maxWidthPx)

        val drawPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.SUBPIXEL_TEXT_FLAG).apply {
            color = paint.color
            alpha = paint.alpha
            textSize = baseSize
        }

        canvas.save()
        canvas.translate(x, y.toFloat())
        if (scale < 0.999f) {
            canvas.scale(scale, scale)
        }
        box.draw(canvas, 0f, 0f, drawPaint)
        canvas.restore()
    }

    internal companion object {
        private const val MIN_FIT_SCALE = 0.55f
        private const val SCRIPT_SCALE = 0.72f
        private const val MIN_SCRIPT_TEXT_PX = 14f

        private data class LayoutKey(
            val latex: String,
            val isDisplay: Boolean,
            val sizeDeciPx: Int,
        )

        private val layoutCache = object : LruCache<LayoutKey, MathBox>(96) {}

        private val tfSerifNormal: Typeface by lazy { Typeface.create(Typeface.SERIF, Typeface.NORMAL) }
        private val tfSerifItalic: Typeface by lazy { Typeface.create(Typeface.SERIF, Typeface.ITALIC) }
        private val tfSerifBold: Typeface by lazy { Typeface.create(Typeface.SERIF, Typeface.BOLD) }
        private val tfSerifBoldItalic: Typeface by lazy { Typeface.create(Typeface.SERIF, Typeface.BOLD_ITALIC) }
        private val tfSans: Typeface by lazy { Typeface.create(Typeface.SANS_SERIF, Typeface.NORMAL) }
        private val tfMono: Typeface by lazy { Typeface.create(Typeface.MONOSPACE, Typeface.NORMAL) }

        internal fun resolveBaseSize(paintTextSize: Float, isDisplay: Boolean): Float {
            val safe = if (paintTextSize > 1f) paintTextSize else 42f
            return if (isDisplay) safe * 1.12f else safe * 1.02f
        }

        internal fun computeFitScale(boxWidth: Float, maxWidthPx: Int): Float {
            if (maxWidthPx <= 0 || boxWidth <= maxWidthPx) return 1f
            return (maxWidthPx.toFloat() / boxWidth).coerceAtLeast(MIN_FIT_SCALE)
        }

        private fun getOrBuildBox(
            latex: String,
            node: MathNode,
            isDisplay: Boolean,
            baseSize: Float,
        ): MathBox {
            val key = LayoutKey(latex, isDisplay, (baseSize * 10f).roundToInt())
            layoutCache[key]?.let { return it }
            val measurePaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.SUBPIXEL_TEXT_FLAG)
            val built = layoutNode(node, baseSize, isDisplay, styleOverride = null, measurePaint)
            layoutCache.put(key, built)
            return built
        }

        private fun typefaceFor(style: FontStyle): Typeface =
            when (style) {
                FontStyle.ITALIC -> tfSerifItalic
                FontStyle.BOLD -> tfSerifBold
                FontStyle.BOLD_ITALIC -> tfSerifBoldItalic
                FontStyle.SANS -> tfSans
                FontStyle.MONO -> tfMono
                else -> tfSerifNormal
            }

        private fun applyStyle(paint: Paint, style: FontStyle, textSize: Float) {
            paint.typeface = typefaceFor(style)
            paint.textSize = textSize
            paint.style = Paint.Style.FILL
            paint.isFakeBoldText = false
        }

        private fun mathAxis(textSize: Float): Float = textSize * 0.28f

        private fun layoutNode(
            node: MathNode,
            textSize: Float,
            display: Boolean,
            styleOverride: FontStyle?,
            paint: Paint,
        ): MathBox = when (node) {
            is MathNode.Row -> layoutRow(node.children, textSize, display, styleOverride, paint)
            is MathNode.Symbol -> layoutSymbol(node, textSize, display, styleOverride, paint)
            is MathNode.Space -> MathBox(width = max(0f, node.emWidth * textSize), ascent = 0f, descent = 0f) { _, _, _, _ -> }
            is MathNode.Styled -> layoutNode(node.content, textSize, display, node.style, paint)
            is MathNode.Script -> layoutScript(node, textSize, display, styleOverride, paint)
            is MathNode.Frac -> layoutFrac(node, textSize, display, styleOverride, paint)
            is MathNode.Sqrt -> layoutSqrt(node, textSize, display, styleOverride, paint)
            is MathNode.Delimited -> layoutDelimited(node, textSize, display, styleOverride, paint)
            is MathNode.Accent -> layoutAccent(node, textSize, display, styleOverride, paint)
            is MathNode.Stack -> layoutStack(node, textSize, display, styleOverride, paint)
            is MathNode.Matrix -> layoutMatrix(node, textSize, display, styleOverride, paint)
        }

        private fun layoutRow(
            children: List<MathNode>,
            textSize: Float,
            display: Boolean,
            styleOverride: FontStyle?,
            paint: Paint,
        ): MathBox {
            if (children.isEmpty()) {
                return MathBox(0f, textSize * 0.72f, textSize * 0.20f) { _, _, _, _ -> }
            }
            val boxes = ArrayList<MathBox>(children.size)
            val offsets = FloatArray(children.size)
            var x = 0f
            var maxAscent = textSize * 0.70f
            var maxDescent = textSize * 0.18f

            for (idx in children.indices) {
                val child = children[idx]
                val prev = if (idx > 0) children[idx - 1] else null
                val next = if (idx + 1 < children.size) children[idx + 1] else null

                if (child is MathNode.Space && child.emWidth < 0f) {
                    x = max(0f, x + child.emWidth * textSize)
                    offsets[idx] = x
                    boxes.add(MathBox(0f, 0f, 0f) { _, _, _, _ -> })
                    continue
                }

                val preSpace = spacingBefore(prev, child, textSize)
                x += preSpace
                val b = layoutNode(child, textSize, display, styleOverride, paint)
                offsets[idx] = x
                boxes.add(b)
                x += b.width + spacingAfter(child, next, textSize)
                maxAscent = max(maxAscent, b.ascent)
                maxDescent = max(maxDescent, b.descent)
            }

            return MathBox(x, maxAscent, maxDescent) { canvas, ox, oy, p ->
                for (i in boxes.indices) {
                    boxes[i].draw(canvas, ox + offsets[i], oy, p)
                }
            }
        }

        private fun isPrefixUnaryContext(prev: MathNode?): Boolean {
            if (prev == null) return true
            if (prev is MathNode.Symbol) {
                return prev.style == FontStyle.RELATION ||
                    prev.style == FontStyle.BIN_OP ||
                    prev.style == FontStyle.PUNCT ||
                    prev.text in setOf("(", "[", "{", "⟨", "|", "‖")
            }
            return false
        }

        private fun spacingBefore(prev: MathNode?, cur: MathNode, textSize: Float): Float {
            if (prev == null) return 0f
            if (cur is MathNode.Symbol) {
                return when (cur.style) {
                    FontStyle.RELATION -> textSize * 0.24f
                    FontStyle.BIN_OP -> if (isPrefixUnaryContext(prev)) 0f else textSize * 0.18f
                    FontStyle.OPERATOR -> if (prev is MathNode.Symbol && prev.text in setOf("(", "[", "{")) 0f else textSize * 0.14f
                    FontStyle.BIG_OP -> textSize * 0.14f
                    else -> 0f
                }
            }
            return 0f
        }

        private fun spacingAfter(cur: MathNode, next: MathNode?, textSize: Float): Float {
            if (next == null) return 0f
            if (cur is MathNode.Symbol) {
                return when (cur.style) {
                    FontStyle.RELATION -> textSize * 0.24f
                    FontStyle.BIN_OP -> textSize * 0.18f
                    FontStyle.PUNCT -> textSize * 0.18f
                    FontStyle.OPERATOR, FontStyle.BIG_OP -> textSize * 0.14f
                    else -> 0f
                }
            }
            return 0f
        }

        private fun layoutSymbol(
            sym: MathNode.Symbol,
            textSize: Float,
            display: Boolean,
            styleOverride: FontStyle?,
            paint: Paint,
        ): MathBox {
            val effectiveStyle = styleOverride ?: sym.style
            val drawSize = if (sym.style == FontStyle.BIG_OP) {
                if (display) textSize * 1.48f else textSize * 1.18f
            } else {
                textSize
            }
            applyStyle(paint, effectiveStyle, drawSize)
            val width = paint.measureText(sym.text)
            val fm = paint.fontMetrics
            val rawAscent = -fm.ascent
            val rawDescent = fm.descent
            val italicCorrection = if (effectiveStyle == FontStyle.ITALIC) drawSize * 0.06f else 0f

            if (sym.style == FontStyle.BIG_OP) {
                // Vertically center big operators on the math axis.
                val centerY = (rawDescent - rawAscent) * 0.5f
                val targetCenter = -mathAxis(textSize)
                val shiftY = targetCenter - centerY
                val ascent = max(textSize * 0.72f, rawAscent - shiftY)
                val descent = max(textSize * 0.20f, rawDescent + shiftY)
                return MathBox(width + italicCorrection, ascent, descent) { canvas, ox, oy, p ->
                    applyStyle(p, effectiveStyle, drawSize)
                    canvas.drawText(sym.text, ox, oy + shiftY, p)
                }
            }

            return MathBox(width + italicCorrection, rawAscent, rawDescent) { canvas, ox, oy, p ->
                applyStyle(p, effectiveStyle, drawSize)
                canvas.drawText(sym.text, ox, oy, p)
            }
        }

        private fun layoutScript(
            node: MathNode.Script,
            textSize: Float,
            display: Boolean,
            styleOverride: FontStyle?,
            paint: Paint,
        ): MathBox {
            val baseBox = layoutNode(node.base, textSize, display, styleOverride, paint)
            val scriptSize = max(MIN_SCRIPT_TEXT_PX, textSize * SCRIPT_SCALE)
            val subBox = node.sub?.let { layoutNode(it, scriptSize, display = false, styleOverride = null, paint) }
            val supBox = node.sup?.let { layoutNode(it, scriptSize, display = false, styleOverride = null, paint) }

            val placeAboveBelow = node.limitsAboveBelow && display
            if (placeAboveBelow) {
                val gap = textSize * 0.14f
                val totalW = max(baseBox.width, max(subBox?.width ?: 0f, supBox?.width ?: 0f))
                val baseX = (totalW - baseBox.width) * 0.5f
                val supBaselineY = if (supBox != null) -(baseBox.ascent + gap + supBox.descent) else 0f
                val subBaselineY = if (subBox != null) (baseBox.descent + gap + subBox.ascent) else 0f
                val ascent = if (supBox != null) baseBox.ascent + gap + supBox.height else baseBox.ascent
                val descent = if (subBox != null) baseBox.descent + gap + subBox.height else baseBox.descent

                return MathBox(totalW, ascent, descent) { canvas, ox, oy, p ->
                    baseBox.draw(canvas, ox + baseX, oy, p)
                    if (supBox != null) {
                        val sx = (totalW - supBox.width) * 0.5f
                        supBox.draw(canvas, ox + sx, oy + supBaselineY, p)
                    }
                    if (subBox != null) {
                        val sx = (totalW - subBox.width) * 0.5f
                        subBox.draw(canvas, ox + sx, oy + subBaselineY, p)
                    }
                }
            }

            // Standard right-side superscript & subscript placement.
            val scriptX = baseBox.width + textSize * 0.03f
            var supShift = if (supBox != null) {
                max(textSize * 0.38f, baseBox.ascent - textSize * 0.25f)
            } else 0f
            var subShift = if (subBox != null) {
                max(textSize * 0.22f, baseBox.descent + textSize * 0.12f)
            } else 0f

            if (supBox != null && subBox != null) {
                val minGap = textSize * 0.12f
                val supBottom = -supShift + supBox.descent
                val subTop = subShift - subBox.ascent
                val overlap = supBottom + minGap - subTop
                if (overlap > 0f) {
                    supShift += overlap * 0.5f
                    subShift += overlap * 0.5f
                }
            }

            val totalW = scriptX + max(supBox?.width ?: 0f, subBox?.width ?: 0f)
            val ascent = max(baseBox.ascent, if (supBox != null) supShift + supBox.ascent else 0f)
            val descent = max(baseBox.descent, if (subBox != null) subShift + subBox.descent else 0f)

            return MathBox(totalW, ascent, descent) { canvas, ox, oy, p ->
                baseBox.draw(canvas, ox, oy, p)
                supBox?.draw(canvas, ox + scriptX, oy - supShift, p)
                subBox?.draw(canvas, ox + scriptX, oy + subShift, p)
            }
        }

        private fun layoutFrac(
            node: MathNode.Frac,
            textSize: Float,
            display: Boolean,
            styleOverride: FontStyle?,
            paint: Paint,
        ): MathBox {
            val useDisplay = node.forceDisplay ?: display
            val childSize = max(MIN_SCRIPT_TEXT_PX, textSize * if (useDisplay) 0.88f else 0.76f)
            val numBox = layoutNode(node.numerator, childSize, display = false, styleOverride = styleOverride, paint)
            val denBox = layoutNode(node.denominator, childSize, display = false, styleOverride = styleOverride, paint)

            val axis = mathAxis(textSize)
            val ruleThickness = max(1.2f, textSize * 0.055f)
            val gap = textSize * if (useDisplay) 0.16f else 0.11f
            val hPad = textSize * 0.12f
            val barWidth = max(numBox.width, denBox.width) + hPad * 2f
            val totalW = barWidth + textSize * 0.10f
            val barX = textSize * 0.05f

            val numBaselineY = -(axis + ruleThickness * 0.5f + gap + numBox.descent)
            val denBaselineY = -(axis - ruleThickness * 0.5f - gap - denBox.ascent)
            val ascent = max(textSize * 0.72f, -numBaselineY + numBox.ascent)
            val descent = max(textSize * 0.20f, denBaselineY + denBox.descent)

            return MathBox(totalW, ascent, descent) { canvas, ox, oy, p ->
                val numX = ox + barX + (barWidth - numBox.width) * 0.5f
                val denX = ox + barX + (barWidth - denBox.width) * 0.5f
                numBox.draw(canvas, numX, oy + numBaselineY, p)
                denBox.draw(canvas, denX, oy + denBaselineY, p)
                if (node.hasRule) {
                    p.style = Paint.Style.STROKE
                    p.strokeWidth = ruleThickness
                    val ry = oy - axis
                    canvas.drawLine(ox + barX, ry, ox + barX + barWidth, ry, p)
                    p.style = Paint.Style.FILL
                }
            }
        }

        private fun layoutSqrt(
            node: MathNode.Sqrt,
            textSize: Float,
            display: Boolean,
            styleOverride: FontStyle?,
            paint: Paint,
        ): MathBox {
            val radBox = layoutNode(node.radicand, textSize, display, styleOverride, paint)
            val idxSize = max(MIN_SCRIPT_TEXT_PX, textSize * 0.58f)
            val idxBox = node.index?.let { layoutNode(it, idxSize, display = false, styleOverride = null, paint) }

            val strokeW = max(1.3f, textSize * 0.058f)
            val topGap = textSize * 0.16f
            val radTop = -(radBox.ascent + topGap)
            val radBottom = radBox.descent
            val signW = textSize * 0.58f
            val idxExtraW = if (idxBox != null) max(0f, idxBox.width - signW * 0.38f) else 0f
            val startX = idxExtraW
            val contentX = startX + signW + textSize * 0.06f
            val totalW = contentX + radBox.width + textSize * 0.08f
            val idxAscent = if (idxBox != null) {
                val midY = (radTop + radBottom) * 0.5f + textSize * 0.04f
                val idxBaselineY = midY - textSize * 0.10f - idxBox.descent
                -(idxBaselineY - idxBox.ascent)
            } else 0f
            val ascent = max(radBox.ascent + topGap + strokeW, idxAscent)
            val descent = max(radBox.descent, textSize * 0.18f)

            return MathBox(totalW, ascent, descent) { canvas, ox, oy, p ->
                radBox.draw(canvas, ox + contentX, oy, p)
                val sx = ox + startX
                val barY = oy + radTop
                val bottomY = oy + radBottom - strokeW * 0.5f
                val midY = oy + (radTop + radBottom) * 0.5f + textSize * 0.04f

                val path = Path().apply {
                    moveTo(sx, midY + textSize * 0.04f)
                    lineTo(sx + signW * 0.22f, midY)
                    lineTo(sx + signW * 0.48f, bottomY)
                    lineTo(sx + signW, barY)
                    lineTo(ox + contentX + radBox.width + textSize * 0.04f, barY)
                }
                p.style = Paint.Style.STROKE
                p.strokeWidth = strokeW
                p.strokeJoin = Paint.Join.MITER
                p.strokeCap = Paint.Cap.SQUARE
                canvas.drawPath(path, p)
                p.style = Paint.Style.FILL

                if (idxBox != null) {
                    val ix = ox + max(0f, startX + signW * 0.34f - idxBox.width)
                    val iy = midY - textSize * 0.10f - idxBox.descent
                    idxBox.draw(canvas, ix, iy, p)
                }
            }
        }

        private fun layoutDelimited(
            node: MathNode.Delimited,
            textSize: Float,
            display: Boolean,
            styleOverride: FontStyle?,
            paint: Paint,
        ): MathBox {
            val contentBox = layoutNode(node.content, textSize, display, styleOverride, paint)
            return wrapWithDelimiters(contentBox, node.left, node.right, textSize, paint)
        }

        private fun wrapWithDelimiters(
            content: MathBox,
            left: String,
            right: String,
            textSize: Float,
            paint: Paint,
        ): MathBox {
            val axis = mathAxis(textSize)
            val halfSpan = max(content.ascent - axis, content.descent + axis)
            val delimTop = -(axis + max(halfSpan, textSize * 0.45f))
            val delimBottom = -axis + max(halfSpan, textSize * 0.45f)
            val delimHeight = delimBottom - delimTop

            val leftBox = if (left.isNotEmpty()) layoutDelimiterGlyph(left, delimTop, delimBottom, delimHeight, textSize, paint) else null
            val rightBox = if (right.isNotEmpty()) layoutDelimiterGlyph(right, delimTop, delimBottom, delimHeight, textSize, paint) else null
            val innerPad = textSize * 0.06f

            var x = 0f
            val leftX = x
            if (leftBox != null) x += leftBox.width + innerPad
            val contentX = x
            x += content.width
            val rightX = x + if (rightBox != null) innerPad else 0f
            if (rightBox != null) x = rightX + rightBox.width

            val ascent = max(content.ascent, max(leftBox?.ascent ?: 0f, rightBox?.ascent ?: 0f))
            val descent = max(content.descent, max(leftBox?.descent ?: 0f, rightBox?.descent ?: 0f))

            return MathBox(x, ascent, descent) { canvas, ox, oy, p ->
                leftBox?.draw(canvas, ox + leftX, oy, p)
                content.draw(canvas, ox + contentX, oy, p)
                rightBox?.draw(canvas, ox + rightX, oy, p)
            }
        }

        private fun layoutDelimiterGlyph(
            delim: String,
            topY: Float,
            bottomY: Float,
            height: Float,
            textSize: Float,
            paint: Paint,
        ): MathBox {
            // Short delimiters: render crisp native font glyph.
            if (height <= textSize * 1.45f || delim !in SCALABLE_DELIMITERS) {
                applyStyle(paint, FontStyle.NORMAL, textSize)
                val w = paint.measureText(delim)
                val fm = paint.fontMetrics
                return MathBox(w, -fm.ascent, fm.descent) { canvas, ox, oy, p ->
                    applyStyle(p, FontStyle.NORMAL, textSize)
                    canvas.drawText(delim, ox, oy, p)
                }
            }

            // Tall delimiters: crisp vector path spanning [topY, bottomY].
            val strokeW = max(1.3f, textSize * 0.055f)
            val w = when (delim) {
                "|" -> textSize * 0.24f
                "‖" -> textSize * 0.36f
                "{", "}" -> textSize * 0.44f
                else -> textSize * 0.38f
            }
            val pad = strokeW * 0.5f
            val ascent = max(0f, -topY + pad)
            val descent = max(0f, bottomY + pad)

            return MathBox(w, ascent, descent) { canvas, ox, oy, p ->
                p.style = Paint.Style.STROKE
                p.strokeWidth = strokeW
                p.strokeCap = Paint.Cap.ROUND
                p.strokeJoin = Paint.Join.ROUND
                val y0 = oy + topY
                val y1 = oy + bottomY
                val ym = (y0 + y1) * 0.5f
                val path = Path()
                when (delim) {
                    "(" -> {
                        val rx = ox + w * 0.80f
                        val lx = ox + w * 0.20f
                        path.moveTo(rx, y0)
                        path.cubicTo(lx, y0 + height * 0.22f, lx, y1 - height * 0.22f, rx, y1)
                    }
                    ")" -> {
                        val lx = ox + w * 0.20f
                        val rx = ox + w * 0.80f
                        path.moveTo(lx, y0)
                        path.cubicTo(rx, y0 + height * 0.22f, rx, y1 - height * 0.22f, lx, y1)
                    }
                    "[" -> {
                        val rx = ox + w * 0.85f
                        val lx = ox + w * 0.25f
                        path.moveTo(rx, y0)
                        path.lineTo(lx, y0)
                        path.lineTo(lx, y1)
                        path.lineTo(rx, y1)
                    }
                    "]" -> {
                        val lx = ox + w * 0.15f
                        val rx = ox + w * 0.75f
                        path.moveTo(lx, y0)
                        path.lineTo(rx, y0)
                        path.lineTo(rx, y1)
                        path.lineTo(lx, y1)
                    }
                    "⌊" -> {
                        val rx = ox + w * 0.85f
                        val lx = ox + w * 0.25f
                        path.moveTo(lx, y0)
                        path.lineTo(lx, y1)
                        path.lineTo(rx, y1)
                    }
                    "⌋" -> {
                        val lx = ox + w * 0.15f
                        val rx = ox + w * 0.75f
                        path.moveTo(rx, y0)
                        path.lineTo(rx, y1)
                        path.lineTo(lx, y1)
                    }
                    "⌈" -> {
                        val rx = ox + w * 0.85f
                        val lx = ox + w * 0.25f
                        path.moveTo(rx, y0)
                        path.lineTo(lx, y0)
                        path.lineTo(lx, y1)
                    }
                    "⌉" -> {
                        val lx = ox + w * 0.15f
                        val rx = ox + w * 0.75f
                        path.moveTo(lx, y0)
                        path.lineTo(rx, y0)
                        path.lineTo(rx, y1)
                    }
                    "{" -> {
                        val rx = ox + w * 0.85f
                        val mx = ox + w * 0.48f
                        val lx = ox + w * 0.14f
                        val c = min(height * 0.16f, textSize * 0.35f)
                        path.moveTo(rx, y0)
                        path.quadTo(mx, y0, mx, y0 + c)
                        path.lineTo(mx, ym - c)
                        path.quadTo(mx, ym, lx, ym)
                        path.quadTo(mx, ym, mx, ym + c)
                        path.lineTo(mx, y1 - c)
                        path.quadTo(mx, y1, rx, y1)
                    }
                    "}" -> {
                        val lx = ox + w * 0.15f
                        val mx = ox + w * 0.52f
                        val rx = ox + w * 0.86f
                        val c = min(height * 0.16f, textSize * 0.35f)
                        path.moveTo(lx, y0)
                        path.quadTo(mx, y0, mx, y0 + c)
                        path.lineTo(mx, ym - c)
                        path.quadTo(mx, ym, rx, ym)
                        path.quadTo(mx, ym, mx, ym + c)
                        path.lineTo(mx, y1 - c)
                        path.quadTo(mx, y1, lx, y1)
                    }
                    "|" -> {
                        val cx = ox + w * 0.5f
                        path.moveTo(cx, y0)
                        path.lineTo(cx, y1)
                    }
                    "‖" -> {
                        val x1 = ox + w * 0.34f
                        val x2 = ox + w * 0.66f
                        path.moveTo(x1, y0)
                        path.lineTo(x1, y1)
                        path.moveTo(x2, y0)
                        path.lineTo(x2, y1)
                    }
                    "⟨" -> {
                        val rx = ox + w * 0.85f
                        val lx = ox + w * 0.15f
                        path.moveTo(rx, y0)
                        path.lineTo(lx, ym)
                        path.lineTo(rx, y1)
                    }
                    "⟩" -> {
                        val lx = ox + w * 0.15f
                        val rx = ox + w * 0.85f
                        path.moveTo(lx, y0)
                        path.lineTo(rx, ym)
                        path.lineTo(lx, y1)
                    }
                }
                canvas.drawPath(path, p)
                p.style = Paint.Style.FILL
            }
        }

        private val SCALABLE_DELIMITERS = setOf(
            "(", ")", "[", "]", "{", "}", "|", "‖", "⟨", "⟩", "⌊", "⌋", "⌈", "⌉"
        )

        private fun layoutAccent(
            node: MathNode.Accent,
            textSize: Float,
            display: Boolean,
            styleOverride: FontStyle?,
            paint: Paint,
        ): MathBox {
            val base = layoutNode(node.content, textSize, display, styleOverride, paint)
            val strokeW = max(1.2f, textSize * 0.052f)

            return when (node.kind) {
                AccentKind.BOXED -> {
                    val pad = textSize * 0.18f
                    val w = base.width + pad * 2f
                    val ascent = base.ascent + pad
                    val descent = base.descent + pad
                    MathBox(w, ascent, descent) { canvas, ox, oy, p ->
                        base.draw(canvas, ox + pad, oy, p)
                        p.style = Paint.Style.STROKE
                        p.strokeWidth = strokeW
                        canvas.drawRect(ox + strokeW * 0.5f, oy - ascent + strokeW * 0.5f, ox + w - strokeW * 0.5f, oy + descent - strokeW * 0.5f, p)
                        p.style = Paint.Style.FILL
                    }
                }
                AccentKind.UNDERLINE -> {
                    val gap = textSize * 0.12f
                    val descent = base.descent + gap + strokeW
                    MathBox(base.width, base.ascent, descent) { canvas, ox, oy, p ->
                        base.draw(canvas, ox, oy, p)
                        p.style = Paint.Style.STROKE
                        p.strokeWidth = strokeW
                        val ly = oy + base.descent + gap
                        canvas.drawLine(ox, ly, ox + base.width, ly, p)
                        p.style = Paint.Style.FILL
                    }
                }
                AccentKind.CANCEL -> {
                    MathBox(base.width, base.ascent, base.descent) { canvas, ox, oy, p ->
                        base.draw(canvas, ox, oy, p)
                        p.style = Paint.Style.STROKE
                        p.strokeWidth = strokeW
                        canvas.drawLine(ox, oy + base.descent * 0.5f, ox + base.width, oy - base.ascent * 0.85f, p)
                        p.style = Paint.Style.FILL
                    }
                }
                else -> {
                    val gap = textSize * 0.10f
                    val accentH = when (node.kind) {
                        AccentKind.HAT, AccentKind.TILDE -> textSize * 0.18f
                        AccentKind.VEC, AccentKind.LEFT_VEC -> textSize * 0.20f
                        AccentKind.DOT, AccentKind.DDOT -> textSize * 0.14f
                        else -> strokeW
                    }
                    val ascent = base.ascent + gap + accentH
                    MathBox(base.width, ascent, base.descent) { canvas, ox, oy, p ->
                        base.draw(canvas, ox, oy, p)
                        val yBase = oy - base.ascent - gap
                        val x0 = ox + base.width * 0.08f
                        val x1 = ox + base.width * 0.92f
                        val xm = ox + base.width * 0.50f
                        p.style = Paint.Style.STROKE
                        p.strokeWidth = strokeW
                        p.strokeCap = Paint.Cap.ROUND
                        p.strokeJoin = Paint.Join.ROUND
                        when (node.kind) {
                            AccentKind.BAR, AccentKind.OVERLINE -> {
                                val lx0 = if (node.kind == AccentKind.OVERLINE) ox else x0
                                val lx1 = if (node.kind == AccentKind.OVERLINE) ox + base.width else x1
                                canvas.drawLine(lx0, yBase, lx1, yBase, p)
                            }
                            AccentKind.HAT -> {
                                val path = Path().apply {
                                    moveTo(x0, yBase)
                                    lineTo(xm, yBase - accentH)
                                    lineTo(x1, yBase)
                                }
                                canvas.drawPath(path, p)
                            }
                            AccentKind.TILDE -> {
                                val path = Path().apply {
                                    moveTo(x0, yBase - accentH * 0.25f)
                                    cubicTo(
                                        x0 + (x1 - x0) * 0.30f, yBase - accentH * 1.15f,
                                        x0 + (x1 - x0) * 0.70f, yBase + accentH * 0.55f,
                                        x1, yBase - accentH * 0.35f,
                                    )
                                }
                                canvas.drawPath(path, p)
                            }
                            AccentKind.VEC -> {
                                val ay = yBase - accentH * 0.45f
                                val head = min(accentH * 0.55f, (x1 - x0) * 0.35f)
                                canvas.drawLine(x0, ay, x1, ay, p)
                                canvas.drawLine(x1 - head, ay - head * 0.7f, x1, ay, p)
                                canvas.drawLine(x1 - head, ay + head * 0.7f, x1, ay, p)
                            }
                            AccentKind.LEFT_VEC -> {
                                val ay = yBase - accentH * 0.45f
                                val head = min(accentH * 0.55f, (x1 - x0) * 0.35f)
                                canvas.drawLine(x0, ay, x1, ay, p)
                                canvas.drawLine(x0 + head, ay - head * 0.7f, x0, ay, p)
                                canvas.drawLine(x0 + head, ay + head * 0.7f, x0, ay, p)
                            }
                            AccentKind.DOT -> {
                                p.style = Paint.Style.FILL
                                canvas.drawCircle(xm, yBase - accentH * 0.45f, strokeW * 0.9f, p)
                            }
                            AccentKind.DDOT -> {
                                p.style = Paint.Style.FILL
                                val r = strokeW * 0.85f
                                val sep = textSize * 0.12f
                                canvas.drawCircle(xm - sep, yBase - accentH * 0.45f, r, p)
                                canvas.drawCircle(xm + sep, yBase - accentH * 0.45f, r, p)
                            }
                            else -> Unit
                        }
                        p.style = Paint.Style.FILL
                    }
                }
            }
        }

        private fun layoutStack(
            node: MathNode.Stack,
            textSize: Float,
            display: Boolean,
            styleOverride: FontStyle?,
            paint: Paint,
        ): MathBox {
            val baseBox = layoutNode(node.base, textSize, display, styleOverride, paint)
            val scriptSize = max(MIN_SCRIPT_TEXT_PX, textSize * SCRIPT_SCALE)
            val overBox = node.over?.let { layoutNode(it, scriptSize, display = false, styleOverride = null, paint) }
            val underBox = node.under?.let { layoutNode(it, scriptSize, display = false, styleOverride = null, paint) }
            val gap = textSize * 0.10f
            val totalW = max(baseBox.width, max(overBox?.width ?: 0f, underBox?.width ?: 0f))
            val overY = if (overBox != null) -(baseBox.ascent + gap + overBox.descent) else 0f
            val underY = if (underBox != null) (baseBox.descent + gap + underBox.ascent) else 0f
            val ascent = if (overBox != null) baseBox.ascent + gap + overBox.height else baseBox.ascent
            val descent = if (underBox != null) baseBox.descent + gap + underBox.height else baseBox.descent

            return MathBox(totalW, ascent, descent) { canvas, ox, oy, p ->
                baseBox.draw(canvas, ox + (totalW - baseBox.width) * 0.5f, oy, p)
                overBox?.draw(canvas, ox + (totalW - overBox.width) * 0.5f, oy + overY, p)
                underBox?.draw(canvas, ox + (totalW - underBox.width) * 0.5f, oy + underY, p)
            }
        }

        private fun layoutMatrix(
            node: MathNode.Matrix,
            textSize: Float,
            display: Boolean,
            styleOverride: FontStyle?,
            paint: Paint,
        ): MathBox {
            if (node.rows.isEmpty()) {
                return MathBox(0f, textSize * 0.72f, textSize * 0.20f) { _, _, _, _ -> }
            }
            val cellSize = if (node.compact) max(MIN_SCRIPT_TEXT_PX, textSize * 0.74f) else textSize * 0.92f
            val nCols = node.rows.maxOf { it.size }
            val grid = Array(node.rows.size) { r ->
                Array(node.rows[r].size) { c ->
                    layoutNode(node.rows[r][c], cellSize, display = display && !node.compact, styleOverride = styleOverride, paint)
                }
            }
            val colWidths = FloatArray(nCols)
            val rowAscents = FloatArray(node.rows.size)
            val rowDescents = FloatArray(node.rows.size)
            for (r in grid.indices) {
                rowAscents[r] = cellSize * 0.72f
                rowDescents[r] = cellSize * 0.22f
                for (c in grid[r].indices) {
                    val cell = grid[r][c]
                    colWidths[c] = max(colWidths[c], cell.width)
                    rowAscents[r] = max(rowAscents[r], cell.ascent)
                    rowDescents[r] = max(rowDescents[r], cell.descent)
                }
            }

            val colGap = cellSize * node.colGapEm
            val rowGap = cellSize * node.rowGapEm
            val totalW = colWidths.sum() + if (nCols > 1) colGap * (nCols - 1) else 0f
            var totalH = 0f
            for (r in grid.indices) {
                totalH += rowAscents[r] + rowDescents[r]
                if (r + 1 < grid.size) totalH += rowGap
            }

            // Vertically center the entire matrix on the math axis.
            val axis = mathAxis(textSize)
            val topY = -axis - totalH * 0.5f
            val ascent = max(textSize * 0.72f, -topY)
            val descent = max(textSize * 0.20f, topY + totalH)

            val matrixBody = MathBox(totalW, ascent, descent) { canvas, ox, oy, p ->
                var curY = oy + topY
                for (r in grid.indices) {
                    val baselineY = curY + rowAscents[r]
                    var curX = ox
                    for (c in 0 until nCols) {
                        if (c < grid[r].size) {
                            val cell = grid[r][c]
                            val align = node.colAligns.getOrElse(c) { ColAlign.CENTER }
                            val dx = when (align) {
                                ColAlign.LEFT -> 0f
                                ColAlign.CENTER -> (colWidths[c] - cell.width) * 0.5f
                                ColAlign.RIGHT -> colWidths[c] - cell.width
                            }
                            cell.draw(canvas, curX + dx, baselineY, p)
                        }
                        curX += colWidths[c] + colGap
                    }
                    curY += rowAscents[r] + rowDescents[r] + rowGap
                }
            }

            if (node.leftDelim.isEmpty() && node.rightDelim.isEmpty()) {
                return matrixBody
            }
            return wrapWithDelimiters(matrixBody, node.leftDelim, node.rightDelim, textSize, paint)
        }
    }

    internal class MathBox(
        val width: Float,
        val ascent: Float,
        val descent: Float,
        val draw: (canvas: Canvas, x: Float, baselineY: Float, paint: Paint) -> Unit,
    ) {
        val height: Float get() = ascent + descent
    }
}
