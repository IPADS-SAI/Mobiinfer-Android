package com.mobiinfer.demo

import android.graphics.Bitmap
import android.media.Image
import android.view.TextureView
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.nio.ByteBuffer
import kotlin.math.roundToInt

internal const val OMNI_LIVE_FRAME_MAX_EDGE = 448
internal const val OMNI_CAMERA_MIN_ASPECT = 3f / 4f
internal const val OMNI_CAMERA_MAX_ASPECT = 4f / 3f

internal fun interface RgbPixelReader {
    fun read(x: Int, y: Int): Int
}

internal sealed interface OmniDuplexImage {
    class Encoded(val bytes: ByteArray) : OmniDuplexImage

    /** The camera cache and admission queue may retain this snapshot. Treat it as read-only. */
    class RawRgb internal constructor(
        internal val bytes: ByteArray,
        internal val width: Int,
        internal val height: Int,
    ) : OmniDuplexImage
}

internal fun liveCameraSize(width: Int, height: Int): ScreenCaptureSize {
    val scale = minOf(1f, OMNI_LIVE_FRAME_MAX_EDGE.toFloat() / maxOf(width, height))
    return ScreenCaptureSize(
        (width * scale).roundToInt().coerceAtLeast(1),
        (height * scale).roundToInt().coerceAtLeast(1),
    )
}

internal fun packCameraRgb(pixels: IntArray, size: ScreenCaptureSize, mirror: Boolean): OmniDuplexImage.RawRgb {
    val rgb = ByteArray(size.width * size.height * 3)
    var offset = 0
    for (y in 0 until size.height) {
        val row = y * size.width
        var pixel = if (mirror) row + size.width - 1 else row
        val step = if (mirror) -1 else 1
        repeat(size.width) {
            val argb = pixels[pixel]
            rgb[offset++] = (argb ushr 16).toByte()
            rgb[offset++] = (argb ushr 8).toByte()
            rgb[offset++] = argb.toByte()
            pixel += step
        }
    }
    return OmniDuplexImage.RawRgb(rgb, size.width, size.height)
}

/** TextureView readback on main so its existing crop, transform and rotation are preserved. */
internal class OmniCameraFrameSampler {
    private val captureLock = Mutex()
    private var bitmap: Bitmap? = null
    private var pixels = IntArray(0)

    suspend fun capture(preview: TextureView, mirror: Boolean, isCurrent: () -> Boolean): OmniDuplexImage.RawRgb? =
        captureLock.withLock {
            if (!isCurrent() || !preview.isAvailable || preview.width <= 0 || preview.height <= 0) return null
            val size = liveCameraSize(preview.width, preview.height)
            val target = bitmap?.takeIf { it.width == size.width && it.height == size.height }
                ?: Bitmap.createBitmap(size.width, size.height, Bitmap.Config.ARGB_8888).also {
                    bitmap?.recycle()
                    bitmap = it
                }
            // A failed readback leaves the bitmap unchanged. A camera frame is opaque
            // at the center, so clear just that pixel to detect a failed copy.
            val centerX = size.width / 2
            val centerY = size.height / 2
            target.setPixel(centerX, centerY, 0)
            preview.getBitmap(target)
            val count = size.width * size.height
            if (pixels.size < count) pixels = IntArray(count)
            val source = pixels
            target.getPixels(source, 0, size.width, 0, 0, size.width, size.height)
            if (source[centerY * size.width + centerX] ushr 24 == 0) return null
            val frame = withContext(Dispatchers.Default) { packCameraRgb(source, size, mirror) }
            frame.takeIf { isCurrent() }
        }

    // Main thread. A suspended packer only reads its local reference to the pixels.
    fun release() {
        bitmap?.recycle()
        bitmap = null
        pixels = IntArray(0)
    }
}

/** Maps an upright, center-cropped preview back to the camera buffer. */
internal class CameraFrameCrop(
    private val left: Int,
    private val top: Int,
    private val width: Int,
    private val height: Int,
    private val rotation: Int,
    private val mirror: Boolean,
    aspect: Float,
) {
    init {
        require(width > 0 && height > 0) { "CameraFrameCrop requires positive dimensions: ${width}x${height}" }
    }

    private val swapsAxes = rotation == 90 || rotation == 270
    private val uprightWidth = if (swapsAxes) height else width
    private val uprightHeight = if (swapsAxes) width else height
    private val bufferAspect = uprightWidth.toFloat() / uprightHeight.coerceAtLeast(1).toFloat()
    private val effectiveAspect = (if (aspect.isFinite() && aspect > 0f) aspect else bufferAspect)
        .coerceIn(minOf(OMNI_CAMERA_MIN_ASPECT, bufferAspect), maxOf(OMNI_CAMERA_MAX_ASPECT, bufferAspect))
    private val cropWidth = (uprightHeight * effectiveAspect).roundToInt().coerceIn(1, uprightWidth)
    private val cropHeight = (uprightWidth / effectiveAspect).roundToInt().coerceIn(1, uprightHeight)
    private val cropLeft = (uprightWidth - cropWidth) / 2
    private val cropTop = (uprightHeight - cropHeight) / 2
    val rgbSize = liveCameraSize(cropWidth, cropHeight)

    fun uprightX(x: Int, outputWidth: Int): Int {
        val sample = ((x + 0.5) * cropWidth / outputWidth).toInt()
        return cropLeft + if (mirror) cropWidth - 1 - sample else sample
    }

    fun uprightY(y: Int, outputHeight: Int): Int =
        cropTop + ((y + 0.5) * cropHeight / outputHeight).toInt()

    fun sourceX(x: Int, y: Int): Int = left + when (rotation) {
        90 -> y
        180 -> width - 1 - x
        270 -> width - 1 - y
        else -> x
    }

    fun sourceY(x: Int, y: Int): Int = top + when (rotation) {
        90 -> height - 1 - x
        180 -> height - 1 - y
        270 -> x
        else -> y
    }

    fun sampleLuma(output: ByteArray, side: Int, read: (Int, Int) -> Int) {
        for (y in 0 until side) {
            val uy = uprightY(y, side)
            for (x in 0 until side) {
                val ux = uprightX(x, side)
                output[y * side + x] = read(sourceX(ux, uy), sourceY(ux, uy)).toByte()
            }
        }
    }

    fun packRgb(read: RgbPixelReader): OmniDuplexImage.RawRgb {
        val outW = rgbSize.width
        val outH = rgbSize.height
        val rgb = ByteArray(outW * outH * 3)
        var offset = 0
        if (cropWidth == outW && cropHeight == outH) {
            for (y in 0 until outH) {
                val uy = cropTop + y
                for (x in 0 until outW) {
                    val ux = cropLeft + if (mirror) cropWidth - 1 - x else x
                    val pixel = read.read(sourceX(ux, uy), sourceY(ux, uy))
                    rgb[offset++] = (pixel ushr 16).toByte()
                    rgb[offset++] = (pixel ushr 8).toByte()
                    rgb[offset++] = pixel.toByte()
                }
            }
            return OmniDuplexImage.RawRgb(rgb, outW, outH)
        }

        // Fast allocation-free area-box downsampling over the exact upright source span of each
        // output pixel so every source pixel contributes and 1-2 px text strokes are never skipped.
        for (y in 0 until outH) {
            val sy0 = (y * cropHeight / outH).coerceAtMost(cropHeight - 1)
            val sy1 = ((y + 1) * cropHeight / outH).coerceIn(sy0 + 1, cropHeight)
            for (x in 0 until outW) {
                val sx0 = (x * cropWidth / outW).coerceAtMost(cropWidth - 1)
                val sx1 = ((x + 1) * cropWidth / outW).coerceIn(sx0 + 1, cropWidth)
                var rSum = 0
                var gSum = 0
                var bSum = 0
                val count = (sy1 - sy0) * (sx1 - sx0)
                for (sy in sy0 until sy1) {
                    val uy = cropTop + sy
                    for (sx in sx0 until sx1) {
                        val ux = cropLeft + if (mirror) cropWidth - 1 - sx else sx
                        val pixel = read.read(sourceX(ux, uy), sourceY(ux, uy))
                        rSum += (pixel ushr 16) and 0xff
                        gSum += (pixel ushr 8) and 0xff
                        bSum += pixel and 0xff
                    }
                }
                val half = count ushr 1
                rgb[offset++] = ((rSum + half) / count).toByte()
                rgb[offset++] = ((gSum + half) / count).toByte()
                rgb[offset++] = ((bSum + half) / count).toByte()
            }
        }
        return OmniDuplexImage.RawRgb(rgb, outW, outH)
    }
}

internal class CameraYuvPlane(
    private val pixels: ByteBuffer,
    private val rowStride: Int,
    private val pixelStride: Int,
) {
    constructor(plane: Image.Plane) : this(plane.buffer, plane.rowStride, plane.pixelStride)

    private val start = pixels.position()

    operator fun get(x: Int, y: Int): Int =
        pixels.get(start + y * rowStride + x * pixelStride).toInt() and 0xff
}

/** This view borrows ImageReader planes and must be consumed before closing the Image. */
internal class CameraYuvFrame(
    private val yPlane: CameraYuvPlane,
    private val uPlane: CameraYuvPlane,
    private val vPlane: CameraYuvPlane,
) {
    constructor(image: Image) : this(image.planes.map(::CameraYuvPlane))

    private constructor(planes: List<CameraYuvPlane>) : this(planes[0], planes[1], planes[2])

    fun luma(x: Int, y: Int): Int = yPlane[x, y]

    fun rgb(x: Int, y: Int): Int {
        val luma = (luma(x, y) - 16).coerceAtLeast(0)
        val u = uPlane[x / 2, y / 2] - 128
        val v = vPlane[x / 2, y / 2] - 128
        // BT.601 limited-range YUV to RGB.
        val red = ((298 * luma + 409 * v + 128) shr 8).coerceIn(0, 255)
        val green = ((298 * luma - 100 * u - 208 * v + 128) shr 8).coerceIn(0, 255)
        val blue = ((298 * luma + 516 * u + 128) shr 8).coerceIn(0, 255)
        return (red shl 16) or (green shl 8) or blue
    }
}
