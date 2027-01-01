package com.mobiinfer.demo

import android.content.Context
import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.util.Log
import java.io.ByteArrayOutputStream
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToLong
import kotlin.math.roundToInt

/**
 * Uniform-sampling video frame extractor that mirrors iOS demo's
 * `MBVideoFrameExtractor` so that the three platforms feed MiniCPM-V-4.6
 * with the exact same frame set for a given clip.
 *
 * The model is fed up to [MAX_FRAMES] still images per turn:
 *   - If the clip is short enough (`ceil(durationSeconds) <= MAX_FRAMES`)
 *     we sample at 1 fps - one frame per second, anchored to `i + 0.5s`
 *     so the first frame isn't a black SOF.
 *   - Otherwise we slice the duration into [MAX_FRAMES] equal segments
 *     and grab the midpoint of each, which keeps temporal coverage
 *     while honouring the model's KV budget.
 *
 * Each frame is compressed to JPEG (quality 50) and returned as raw
 * bytes ready for `LlamaEngine.prefillImage(...)`.  The first frame is
 * also returned as a Bitmap for the chat-cell thumbnail.
 *
 * @see MobiInfer-demo/Sources/Base/VideoFrameExtractor/MBVideoFrameExtractor.swift
 */
object VideoFrameExtractor {

    private const val TAG = "VideoFrameExtractor"

    /** Hard cap on frames per turn; matches iOS demo on V4.6. */
    const val MAX_FRAMES = 64

    /** JPEG quality used for each extracted frame; matches iOS (0.5). */
    private const val JPEG_QUALITY = 50

    /** Strip height used when packing ARGB_8888 frames directly into RGB24. */
    private const val RGB_EXTRACT_STRIP_ROWS = 256

    /**
     * Header for self-describing direct RGB24 video frame packets:
     * 8-byte magic ("MBIRGB24") + 4-byte big-endian width + 4-byte big-endian height,
     * followed by `width * height * 3` tightly packed RGB bytes.
     * Never collides with JPEG (0xFF 0xD8) or PNG (0x89 0x50 0x4E 0x47).
     */
    internal val RAW_RGB_MAGIC = byteArrayOf(
        'M'.code.toByte(),
        'B'.code.toByte(),
        'I'.code.toByte(),
        'R'.code.toByte(),
        'G'.code.toByte(),
        'B'.code.toByte(),
        '2'.code.toByte(),
        '4'.code.toByte(),
    )
    internal const val RAW_RGB_HEADER_BYTES = 16

    /**
     * Upper bound on total raw RGB24 bytes buffered across all frames of one video
     * extraction so 64-frame high-resolution (e.g. 1080p/4K) clips fall back to JPEG
     * instead of risking JVM heap OOM.
     */
    internal const val MAX_RAW_RGB_VIDEO_BYTES = 64L * 1024L * 1024L

    internal data class DecodedRawRgbFrame(
        val rgbBytes: ByteArray,
        val width: Int,
        val height: Int,
    ) {
        override fun equals(other: Any?): Boolean {
            if (this === other) return true
            if (other !is DecodedRawRgbFrame) return false
            return width == other.width && height == other.height && rgbBytes.contentEquals(other.rgbBytes)
        }

        override fun hashCode(): Int {
            var result = rgbBytes.contentHashCode()
            result = 31 * result + width
            result = 31 * result + height
            return result
        }
    }

    internal fun shouldUseDirectRgbForVideo(
        preferRawRgb: Boolean,
        frameWidth: Int,
        frameHeight: Int,
        expectedFrameCount: Int,
        maxTotalBytes: Long = MAX_RAW_RGB_VIDEO_BYTES,
    ): Boolean {
        if (!preferRawRgb || frameWidth <= 0 || frameHeight <= 0 || expectedFrameCount <= 0 || maxTotalBytes <= 0L) {
            return false
        }
        val pixels = frameWidth.toLong() * frameHeight.toLong()
        if (pixels <= 0L || pixels > (Int.MAX_VALUE - RAW_RGB_HEADER_BYTES) / 3L) {
            return false
        }
        val frameBytes = pixels * 3L
        return frameBytes <= maxTotalBytes / expectedFrameCount.toLong()
    }

    internal fun writeRawRgbHeader(out: ByteArray, width: Int, height: Int) {
        require(out.size >= RAW_RGB_HEADER_BYTES) { "Buffer too small for RGB header: ${out.size}" }
        System.arraycopy(RAW_RGB_MAGIC, 0, out, 0, RAW_RGB_MAGIC.size)
        out[8] = ((width ushr 24) and 0xFF).toByte()
        out[9] = ((width ushr 16) and 0xFF).toByte()
        out[10] = ((width ushr 8) and 0xFF).toByte()
        out[11] = (width and 0xFF).toByte()
        out[12] = ((height ushr 24) and 0xFF).toByte()
        out[13] = ((height ushr 16) and 0xFF).toByte()
        out[14] = ((height ushr 8) and 0xFF).toByte()
        out[15] = (height and 0xFF).toByte()
    }

    internal fun encodeRawRgbFrame(rgbBytes: ByteArray, width: Int, height: Int): ByteArray {
        require(width > 0 && height > 0) { "Invalid RGB frame dimensions: ${width}x${height}" }
        val expectedBytes = width.toLong() * height.toLong() * 3L
        require(expectedBytes <= Int.MAX_VALUE - RAW_RGB_HEADER_BYTES) {
            "RGB frame too large: ${width}x${height}"
        }
        require(rgbBytes.size.toLong() == expectedBytes) {
            "RGB payload size ${rgbBytes.size} does not match ${width}x${height} ($expectedBytes)"
        }
        val packet = ByteArray(RAW_RGB_HEADER_BYTES + rgbBytes.size)
        writeRawRgbHeader(packet, width, height)
        System.arraycopy(rgbBytes, 0, packet, RAW_RGB_HEADER_BYTES, rgbBytes.size)
        return packet
    }

    internal fun isRawRgbFramePacket(bytes: ByteArray): Boolean {
        if (bytes.size < RAW_RGB_HEADER_BYTES) return false
        for (i in RAW_RGB_MAGIC.indices) {
            if (bytes[i] != RAW_RGB_MAGIC[i]) return false
        }
        return true
    }

    internal fun decodeRawRgbFrame(bytes: ByteArray): DecodedRawRgbFrame? {
        if (!isRawRgbFramePacket(bytes)) return null
        val width = ((bytes[8].toInt() and 0xFF) shl 24) or
            ((bytes[9].toInt() and 0xFF) shl 16) or
            ((bytes[10].toInt() and 0xFF) shl 8) or
            (bytes[11].toInt() and 0xFF)
        val height = ((bytes[12].toInt() and 0xFF) shl 24) or
            ((bytes[13].toInt() and 0xFF) shl 16) or
            ((bytes[14].toInt() and 0xFF) shl 8) or
            (bytes[15].toInt() and 0xFF)
        if (width <= 0 || height <= 0) return null
        val expectedBytes = width.toLong() * height.toLong() * 3L
        val payloadBytes = (bytes.size - RAW_RGB_HEADER_BYTES).toLong()
        if (expectedBytes != payloadBytes) return null
        return DecodedRawRgbFrame(
            rgbBytes = bytes.copyOfRange(RAW_RGB_HEADER_BYTES, bytes.size),
            width = width,
            height = height,
        )
    }

    internal fun encodeRawRgbToJpeg(frame: DecodedRawRgbFrame, quality: Int = JPEG_QUALITY): ByteArray {
        val pixelCount = frame.width * frame.height
        val argb = IntArray(pixelCount)
        val rgb = frame.rgbBytes
        var src = 0
        for (i in 0 until pixelCount) {
            val r = rgb[src].toInt() and 0xFF
            val g = rgb[src + 1].toInt() and 0xFF
            val b = rgb[src + 2].toInt() and 0xFF
            argb[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            src += 3
        }
        val bmp = Bitmap.createBitmap(argb, frame.width, frame.height, Bitmap.Config.ARGB_8888)
        try {
            val bos = ByteArrayOutputStream()
            bmp.compress(Bitmap.CompressFormat.JPEG, quality, bos)
            return bos.toByteArray()
        } finally {
            if (!bmp.isRecycled) bmp.recycle()
        }
    }

    private fun extractRawRgbPacket(bitmap: Bitmap, reusableStripBuf: IntArray?): Pair<ByteArray, IntArray> {
        val w = bitmap.width
        val h = bitmap.height
        val totalRgbBytes = w.toLong() * h.toLong() * 3L
        require(w > 0 && h > 0 && totalRgbBytes <= Int.MAX_VALUE - RAW_RGB_HEADER_BYTES) {
            "Invalid bitmap dimensions for direct RGB video frame: ${w}x${h}"
        }
        val argbBitmap = if (bitmap.config == Bitmap.Config.ARGB_8888) {
            bitmap
        } else {
            bitmap.copy(Bitmap.Config.ARGB_8888, false)
                ?: throw RuntimeException("Failed to convert video frame bitmap to ARGB_8888")
        }
        try {
            val packet = ByteArray(RAW_RGB_HEADER_BYTES + totalRgbBytes.toInt())
            writeRawRgbHeader(packet, w, h)
            val stripRows = minOf(h, RGB_EXTRACT_STRIP_ROWS)
            val neededStripLen = w * stripRows
            val stripBuf = if (reusableStripBuf != null && reusableStripBuf.size >= neededStripLen) {
                reusableStripBuf
            } else {
                IntArray(neededStripLen)
            }
            var y = 0
            var outOffset = RAW_RGB_HEADER_BYTES
            while (y < h) {
                val rows = minOf(stripRows, h - y)
                argbBitmap.getPixels(stripBuf, 0, w, 0, y, w, rows)
                val count = w * rows
                MediaAttachmentHelper.packArgbRowSliceToRgb(stripBuf, count, packet, outOffset)
                outOffset += count * 3
                y += rows
            }
            return packet to stripBuf
        } finally {
            if (argbBitmap !== bitmap && !argbBitmap.isRecycled) {
                argbBitmap.recycle()
            }
        }
    }

    data class Result(
        /** First extracted frame, used as the chat-cell thumbnail. */
        val thumbnail: Bitmap,
        /** Original video duration in milliseconds. */
        val durationMs: Long,
        /** Original video file size in bytes (best-effort). */
        val fileSizeBytes: Long,
        /** Original frame size before re-encoding (best-effort). */
        val width: Int,
        val height: Int,
        /** JPEG-encoded frames in display order. */
        val frames: List<ByteArray>
    ) {
        val frameCount: Int get() = frames.size
    }

    /**
     * Extracts a fixed-size, evenly-spaced set of frames from the video
     * referenced by [uri]. When [preferRawRgb] is true and total uncompressed
     * RGB24 frame bytes stay within [MAX_RAW_RGB_VIDEO_BYTES], frames are
     * packed directly as self-describing RGB24 packets (`MBIRGB24`) to avoid
     * up to 64x JPEG encode/decode round-trips; otherwise frames are compressed
     * to JPEG (quality 50) for MoE/embedded-server or oversized clips.
     *
     * Caller MUST run this off the main thread - frame extraction on long clips
     * can easily take 5-10s on a mid-range Android device.
     */
    fun extract(
        context: Context,
        uri: Uri,
        imageScaleFactor: Float = 1.0f,
        preferRawRgb: Boolean = LlamaEngine.prefersDirectRgbImagePrefillCurrent(),
    ): Result {
        val scale = imageScaleFactor.coerceIn(
            LlamaEngine.MIN_IMAGE_SCALE_FACTOR,
            LlamaEngine.MAX_IMAGE_SCALE_FACTOR
        )
        val retriever = MediaMetadataRetriever()
        var thumbnail: Bitmap? = null
        try {
            retriever.setDataSource(context, uri)

            val durationMs = retriever.extractMetadata(
                MediaMetadataRetriever.METADATA_KEY_DURATION
            )?.toLongOrNull() ?: 0L
            val width = retriever.extractMetadata(
                MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH
            )?.toIntOrNull() ?: 0
            val height = retriever.extractMetadata(
                MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT
            )?.toIntOrNull() ?: 0

            val durationSec = durationMs / 1000.0
            require(durationMs > 0) { "Video duration unknown or zero" }

            val timestampsSec = computeSampleTimestamps(durationSec)
            Log.i(TAG, "Sampling ${timestampsSec.size} frames from $durationMs ms video " +
                "(${width}x${height}), strategy=${if (timestampsSec.size <= MAX_FRAMES && durationSec <= MAX_FRAMES) "1fps" else "uniform"}")

            val frames = ArrayList<ByteArray>(timestampsSec.size)
            var stripBuf: IntArray? = null
            var accumulatedRawRgbBytes = 0L
            var directRgbFrameCount = 0

            for ((idx, tSec) in timestampsSec.withIndex()) {
                val timeUs = (tSec * 1_000_000L).roundToLong()
                val bmp = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST)
                if (bmp == null) {
                    Log.w(TAG, "Frame #$idx at ${tSec}s returned null; skipping")
                    continue
                }
                var scaled: Bitmap? = null
                try {
                    if (thumbnail == null) {
                        thumbnail = bmp.copy(bmp.config ?: Bitmap.Config.ARGB_8888, false)
                    }
                    val scaledWidth = (bmp.width * scale).roundToInt().coerceAtLeast(1)
                    val scaledHeight = (bmp.height * scale).roundToInt().coerceAtLeast(1)
                    scaled = if (scaledWidth == bmp.width && scaledHeight == bmp.height) {
                        bmp
                    } else {
                        Bitmap.createScaledBitmap(bmp, scaledWidth, scaledHeight, true)
                    }
                    val remainingFrames = (timestampsSec.size - idx).coerceAtLeast(1)
                    val remainingBudget = MAX_RAW_RGB_VIDEO_BYTES - accumulatedRawRgbBytes
                    val useDirectRgb = shouldUseDirectRgbForVideo(
                        preferRawRgb = preferRawRgb,
                        frameWidth = scaledWidth,
                        frameHeight = scaledHeight,
                        expectedFrameCount = remainingFrames,
                        maxTotalBytes = remainingBudget,
                    )
                    if (useDirectRgb) {
                        val (packet, nextStrip) = extractRawRgbPacket(scaled, stripBuf)
                        stripBuf = nextStrip
                        accumulatedRawRgbBytes += (packet.size - RAW_RGB_HEADER_BYTES).toLong()
                        directRgbFrameCount++
                        frames.add(packet)
                    } else {
                        frames.add(encodeJpeg(scaled))
                    }
                } finally {
                    if (scaled != null && scaled !== bmp && !scaled.isRecycled) {
                        scaled.recycle()
                    }
                    if (bmp !== thumbnail && !bmp.isRecycled) {
                        bmp.recycle()
                    }
                }
            }

            Log.i(TAG, "Extracted ${frames.size} frames (directRgb=$directRgbFrameCount, jpeg=${frames.size - directRgbFrameCount})")
            require(frames.isNotEmpty()) { "No frames could be extracted" }
            val finalThumb = requireNotNull(thumbnail) { "Thumbnail extraction failed" }

            val fileSize = queryFileSize(context, uri)
            return Result(
                thumbnail = finalThumb,
                durationMs = durationMs,
                fileSizeBytes = fileSize,
                width = width,
                height = height,
                frames = frames
            )
        } catch (t: Throwable) {
            if (thumbnail != null && !thumbnail.isRecycled) {
                thumbnail.recycle()
            }
            throw t
        } finally {
            try { retriever.release() } catch (_: Throwable) { /* no-op */ }
        }
    }

    internal fun fromCapturedFrames(bitmaps: List<Bitmap>, scaleFactor: Float): Result {
        val thumbnail = bitmaps.first()
        val frames = bitmaps.map { bitmap ->
            val (width, height) = MediaAttachmentHelper.computeScaledDimensions(
                bitmap.width, bitmap.height, scaleFactor,
            )
            val scaled = Bitmap.createScaledBitmap(bitmap, width, height, true)
            try {
                encodeJpeg(scaled)
            } finally {
                if (scaled !== bitmap) scaled.recycle()
            }
        }
        return Result(
            thumbnail = thumbnail,
            durationMs = bitmaps.size * LIVE_CAPTURE_INTERVAL_MS,
            fileSizeBytes = -1L,
            width = thumbnail.width,
            height = thumbnail.height,
            frames = frames,
        )
    }

    internal const val LIVE_CAPTURE_INTERVAL_MS = 500L

    private fun encodeJpeg(bitmap: Bitmap): ByteArray {
        val output = ByteArrayOutputStream()
        check(bitmap.compress(Bitmap.CompressFormat.JPEG, JPEG_QUALITY, output))
        return output.toByteArray()
    }

    /**
     * Returns the wall-clock timestamps (seconds) at which frames
     * should be extracted, mirroring iOS [MBVideoFrameExtractor].
     */
    private fun computeSampleTimestamps(durationSec: Double): List<Double> {
        if (durationSec <= 0.0) return emptyList()
        val totalSecsCeil = ceil(durationSec).toInt()
        return if (totalSecsCeil <= MAX_FRAMES) {
            // 1 fps - one frame per integer second, anchored at i+0.5s
            // so the first sample isn't black at t=0.
            val n = max(1, totalSecsCeil)
            (0 until n).map { (it + 0.5).coerceAtMost(durationSec - 0.001) }
        } else {
            // Uniform sampling: midpoint of each of MAX_FRAMES equal
            // slices.  Matches iOS's "ceil(duration) > maxFrames" branch.
            val slice = durationSec / MAX_FRAMES
            (0 until MAX_FRAMES).map {
                ((it + 0.5) * slice).coerceAtMost(durationSec - 0.001)
            }
        }
    }

    private fun queryFileSize(context: Context, uri: Uri): Long {
        return try {
            context.contentResolver.openAssetFileDescriptor(uri, "r")?.use { afd ->
                if (afd.length >= 0L) afd.length else -1L
            } ?: -1L
        } catch (e: Exception) {
            Log.w(TAG, "Could not query file size for $uri: ${e.message}")
            -1L
        }
    }

    /** Human-readable summary used in chat-cell perf log. */
    fun formatVideoInfo(context: Context, result: Result): String {
        val sec = result.durationMs / 1000.0
        val sizeStr = if (result.fileSizeBytes > 0) {
            " (${result.fileSizeBytes / 1024} KB)"
        } else ""
        val resStr = if (result.width > 0 && result.height > 0) {
            "${result.width}x${result.height}"
        } else context.getString(R.string.video_label)
        val durStr = String.format("%.1fs", sec)
        return context.getString(R.string.video_frame_info, resStr, sizeStr, durStr, result.frameCount)
    }
}
