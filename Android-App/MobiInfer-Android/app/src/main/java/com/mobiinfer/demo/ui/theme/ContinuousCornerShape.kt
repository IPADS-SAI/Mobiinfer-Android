package com.mobiinfer.demo.ui.theme

import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.drawWithCache
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Outline
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.drawscope.clipPath
import androidx.compose.ui.unit.Density
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.LayoutDirection
import androidx.graphics.shapes.CornerRounding
import androidx.graphics.shapes.RoundedPolygon
import androidx.graphics.shapes.rectangle

/**
 * Smooth corner shape with a circular arc core and blended flanking curves
 * (smoothing = 0.6). Radii reaching half of the short edge fall back to a
 * true arc capsule.
 */
class ContinuousCornerShape(
    private val visualRadius: Dp,
) : Shape {

    private data class OutlineKey(
        val width: Float,
        val height: Float,
        val density: Float,
        val direction: LayoutDirection,
    )

    private val cache = HashMap<OutlineKey, Outline>()

    override fun createOutline(
        size: Size,
        layoutDirection: LayoutDirection,
        density: Density,
    ): Outline {
        val key = OutlineKey(size.width, size.height, density.density, layoutDirection)
        synchronized(cache) { cache[key] }?.let { return it }
        val outline = buildOutline(size, density)
        synchronized(cache) {
            if (cache.size >= 8) cache.clear()
            cache[key] = outline
        }
        return outline
    }

    private fun buildOutline(
        size: Size,
        density: Density,
    ): Outline {
        if (size.width <= 0f || size.height <= 0f) {
            return Outline.Rectangle(Rect(Offset.Zero, size))
        }
        val visualPx = with(density) { visualRadius.toPx() }
        val halfShort = minOf(size.width, size.height) / 2f
        if (visualPx >= halfShort - 0.5f) {
            return Outline.Rounded(
                RoundRect(Rect(Offset.Zero, size), CornerRadius(halfShort)),
            )
        }
        if (visualPx <= 0f) {
            return Outline.Rectangle(Rect(Offset.Zero, size))
        }
        return Outline.Generic(
            smoothCornerPath(
                left = 0f,
                top = 0f,
                right = size.width,
                bottom = size.height,
                radiusPx = visualPx,
            ),
        )
    }
}

/**
 * Clips child drawing (content, ripples) to [shape] with path clipping.
 *
 * Draw this after `background(color, shape)` so the background keeps its own
 * anti-aliased path draw. Avoid `Modifier.clip(shape)` for [Outline.Generic]:
 * layer clipping does not anti-alias generic paths on HWUI.
 */
fun Modifier.clipContentTo(shape: Shape): Modifier = drawWithCache {
    val path = shape.toPath(size.width, size.height, layoutDirection, this)
    onDrawWithContent {
        clipPath(path) { this@onDrawWithContent.drawContent() }
    }
}

internal fun Shape.toPath(
    width: Float,
    height: Float,
    layoutDirection: LayoutDirection,
    density: Density,
): Path {
    val outline = createOutline(Size(width, height), layoutDirection, density)
    return when (outline) {
        is Outline.Rounded -> Path().apply { addRoundRect(outline.roundRect) }
        is Outline.Generic -> outline.path
        is Outline.Rectangle -> Path().apply { addRect(outline.rect) }
    }
}

private const val CORNER_SMOOTHING = 0.6f

internal fun smoothCornerPath(
    left: Float,
    top: Float,
    right: Float,
    bottom: Float,
    radiusPx: Float,
): Path {
    val width = right - left
    val height = bottom - top
    val polygon = RoundedPolygon.rectangle(
        width = width,
        height = height,
        rounding = CornerRounding(radiusPx, CORNER_SMOOTHING),
        centerX = (left + right) / 2f,
        centerY = (top + bottom) / 2f,
    )
    val path = Path()
    polygon.cubics.forEachIndexed { index, cubic ->
        if (index == 0) {
            path.moveTo(cubic.anchor0X, cubic.anchor0Y)
        }
        path.cubicTo(
            cubic.control0X,
            cubic.control0Y,
            cubic.control1X,
            cubic.control1Y,
            cubic.anchor1X,
            cubic.anchor1Y,
        )
    }
    path.close()
    return path
}
