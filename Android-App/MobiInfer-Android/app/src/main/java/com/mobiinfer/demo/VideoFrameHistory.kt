package com.mobiinfer.demo

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import java.io.ByteArrayOutputStream
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlin.math.ceil
import kotlin.math.round
import kotlin.math.roundToInt
import kotlin.math.sqrt

/** Bounded JPEGs for replaying MiniCPM video turns after the still-image slice cap is restored. */
internal object VideoFrameHistory {
    private const val IMAGE_SIZE = 448
    private const val IMAGE_AREA = IMAGE_SIZE * IMAGE_SIZE
    private const val PATCH_ALIGN = 14 * 4

    /**
     * [prefillFrame] returns the encoded frame, or throws on prefill failure.
     * Publish only after every prefill and progress callback succeeds. History is
     * best effort: if a frame cannot be re-encoded, the already prefilled video
     * still succeeds, but none of its frames are published.
     */
    suspend fun prefillAndPublish(
        frames: List<ByteArray>,
        retainForHistory: Boolean,
        prefillFrame: (index: Int, frame: ByteArray) -> ByteArray,
        prepareFrame: (ByteArray) -> ByteArray,
        onProgress: suspend (current: Int, total: Int) -> Unit,
        publishFrame: (ByteArray) -> Unit,
    ) {
        val bridgeFrames = mutableListOf<ByteArray>()
        var retain = retainForHistory
        for ((idx, frame) in frames.withIndex()) {
            val encodedFrame = prefillFrame(idx, frame)
            if (retain) {
                val prepared = runCatchingNonCancellation { prepareFrame(encodedFrame) }.getOrNull()
                if (prepared != null) {
                    bridgeFrames.add(prepared)
                } else {
                    retain = false
                    bridgeFrames.clear()
                }
            }
            onProgress(idx + 1, frames.size)
        }
        currentCoroutineContext().ensureActive()
        // The next turn can switch to Server-First and rebuild the prompt
        // from bridge history. Publish only the complete, bounded sequence.
        bridgeFrames.forEach(publishFrame)
    }

    // Match mtmd_image_preprocessor_minicpmv::get_best_resize: float aspect ratio,
    // integer truncation before patch alignment, and ties-to-even rounding.
    private fun overviewArea(width: Int, height: Int): Long {
        val ratio = width.toFloat() / height
        val h = (IMAGE_SIZE / sqrt(ratio)).toInt()
        val w = (h * ratio).toInt()
        fun align(length: Int): Long =
            round(length.toDouble() / PATCH_ALIGN).toLong().coerceAtLeast(1) * PATCH_ALIGN
        return align(w) * align(h)
    }

    internal fun dimensions(width: Int, height: Int): Pair<Int, Int> {
        require(width > 0 && height > 0) { "Invalid video frame dimensions: ${width}x${height}" }
        if (width.toLong() * height <= IMAGE_AREA) return width to height
        val ratio = width.toFloat() / height
        val originalArea = overviewArea(width, height)
        val maxHeight = (IMAGE_SIZE / sqrt(ratio)).toInt().coerceIn(1, minOf(height, IMAGE_AREA))
        // An aligned overview can exceed 448^2 (e.g. 616x336), which would be
        // sliced again. Keep encoded pixels below that threshold, preserving
        // the aspect ratio to integer-pixel precision. Near patch boundaries,
        // try the next smaller size to avoid increasing the replay token count.
        for (h in maxHeight downTo 1) {
            val idealWidth = h * ratio
            for (w in intArrayOf(idealWidth.roundToInt(), idealWidth.toInt(), ceil(idealWidth).toInt())) {
                if (w !in 1..width || w.toLong() * h > IMAGE_AREA) continue
                if (overviewArea(w, h) <= originalArea) return w to h
            }
        }
        error("Cannot preserve video frame budget for ${width}x${height}")
    }

    fun prepareJpeg(bytes: ByteArray): ByteArray {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
        val (width, height) = dimensions(bounds.outWidth, bounds.outHeight)
        if (width == bounds.outWidth && height == bounds.outHeight) return bytes
        val decoded = requireNotNull(BitmapFactory.decodeByteArray(bytes, 0, bytes.size)) {
            "Cannot decode video frame for history"
        }
        try {
            val scaled = Bitmap.createScaledBitmap(decoded, width, height, true)
            try {
                return ByteArrayOutputStream().use { output ->
                    // Same JPEG quality as VideoFrameExtractor.
                    check(scaled.compress(Bitmap.CompressFormat.JPEG, 50, output))
                    output.toByteArray()
                }
            } finally {
                if (scaled !== decoded) scaled.recycle()
            }
        } finally {
            decoded.recycle()
        }
    }
}
