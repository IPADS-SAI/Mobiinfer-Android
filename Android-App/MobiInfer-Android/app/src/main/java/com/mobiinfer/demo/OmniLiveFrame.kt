package com.mobiinfer.demo

import android.graphics.Bitmap
import android.view.TextureView
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlin.math.roundToInt

internal const val OMNI_LIVE_FRAME_MAX_EDGE = 448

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
