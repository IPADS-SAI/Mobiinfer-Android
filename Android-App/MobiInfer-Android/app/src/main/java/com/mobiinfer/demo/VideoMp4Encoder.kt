package com.mobiinfer.demo

import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.util.Log
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer

/**
 * Encodes packed RGB24 frames (width * height * 3 per frame) into an H.264 MP4
 * using MediaCodec + MediaMuxer.
 *
 * Prefers requesting COLOR_FormatYUV420SemiPlanar (NV12) and feeding bytes
 * directly, which avoids device-specific YUV420Flexible plane/stride quirks.
 * Falls back to YUV420Flexible + Image planes when semi-planar is unsupported.
 */
object VideoMp4Encoder {
    private const val TAG = "VideoMp4Encoder"
    private const val MIME = MediaFormat.MIMETYPE_VIDEO_AVC
    private const val DEQUEUE_TIMEOUT_US = 10_000L

    fun encode(
        rawPath: String,
        width: Int,
        height: Int,
        frameCount: Int,
        fps: Int,
        outMp4: String
    ): Boolean {
        if (width <= 0 || height <= 0 || frameCount <= 0 || (width and 1) != 0 || (height and 1) != 0) return false
        val safeFps = fps.coerceIn(1, 60)
        val frameBytes = width * height * 3
        val rawFile = File(rawPath)
        if (!rawFile.isFile || rawFile.length() < frameBytes.toLong() * frameCount) {
            Log.e(TAG, "raw frames missing or short: ${rawFile.length()} < ${frameBytes.toLong() * frameCount}")
            return false
        }
        File(outMp4).parentFile?.mkdirs()

        var codec: MediaCodec? = null
        var muxer: MediaMuxer? = null
        var muxerStarted = false
        var trackIndex = -1
        var raf: RandomAccessFile? = null
        try {
            val bitRate = (width.toLong() * height * safeFps * 0.12).toInt()
                .coerceIn(1_000_000, 8_000_000)
            codec = MediaCodec.createEncoderByType(MIME)
            val caps = codec.codecInfo.getCapabilitiesForType(MIME)
            val useSemiPlanar = caps.colorFormats.contains(MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar)
            val colorFormat = if (useSemiPlanar) {
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar
            } else {
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
            }
            Log.i(TAG, "encoder ${codec.name} semiPlanar=$useSemiPlanar colorFormat=$colorFormat")
            val format = MediaFormat.createVideoFormat(MIME, width, height).apply {
                setInteger(MediaFormat.KEY_COLOR_FORMAT, colorFormat)
                setInteger(MediaFormat.KEY_BIT_RATE, bitRate)
                setInteger(MediaFormat.KEY_FRAME_RATE, safeFps)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            }
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            codec.start()
            muxer = MediaMuxer(outMp4, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            raf = RandomAccessFile(rawFile, "r")
            val rgb = ByteArray(frameBytes)
            val nv12 = if (useSemiPlanar) ByteArray(width * height * 3 / 2) else null
            val info = MediaCodec.BufferInfo()

            fun drain(endOfStream: Boolean): Boolean {
                var idlePolls = 0
                while (true) {
                    val outIndex = codec.dequeueOutputBuffer(info, if (endOfStream) DEQUEUE_TIMEOUT_US else 0L)
                    if (outIndex == MediaCodec.INFO_TRY_AGAIN_LATER) {
                        if (!endOfStream) return true
                        idlePolls++
                        if (idlePolls >= 500) {
                            Log.e(TAG, "EOS drain timed out after 5s")
                            return false
                        }
                        continue
                    }
                    idlePolls = 0
                    if (outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                        if (!muxerStarted) {
                            trackIndex = muxer.addTrack(codec.outputFormat)
                            muxer.start()
                            muxerStarted = true
                        }
                        continue
                    }
                    if (outIndex == MediaCodec.INFO_OUTPUT_BUFFERS_CHANGED) continue
                    if (outIndex < 0) continue
                    val outBuf: ByteBuffer = codec.getOutputBuffer(outIndex) ?: run {
                        codec.releaseOutputBuffer(outIndex, false)
                        return@drain true
                    }
                    if (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) {
                        info.size = 0
                    }
                    if (info.size > 0 && muxerStarted) {
                        outBuf.position(info.offset)
                        outBuf.limit(info.offset + info.size)
                        muxer.writeSampleData(trackIndex, outBuf, info)
                    }
                    codec.releaseOutputBuffer(outIndex, false)
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) return true
                }
            }

            for (i in 0 until frameCount) {
                raf.seek(i.toLong() * frameBytes)
                raf.readFully(rgb)
                var inIndex = -1
                var inputPolls = 0
                while (inIndex < 0) {
                    inIndex = codec.dequeueInputBuffer(DEQUEUE_TIMEOUT_US)
                    if (inIndex < 0 && ++inputPolls >= 500) {
                        throw IllegalStateException("encoder input buffer timeout at frame $i/$frameCount")
                    }
                }
                if (nv12 != null) {
                    fillNv12(nv12, rgb, width, height)
                    val inBuf = codec.getInputBuffer(inIndex)
                        ?: throw IllegalStateException("encoder returned no input buffer")
                    inBuf.clear()
                    inBuf.put(nv12)
                    val ptsUs = i.toLong() * 1_000_000L / safeFps
                    codec.queueInputBuffer(inIndex, 0, nv12.size, ptsUs, 0)
                } else {
                    val image = codec.getInputImage(inIndex)
                        ?: throw IllegalStateException("encoder returned no input image")
                    fillYuvImage(image, rgb, width, height)
                    val ptsUs = i.toLong() * 1_000_000L / safeFps
                    codec.queueInputBuffer(inIndex, 0, width * height * 3 / 2, ptsUs, 0)
                }
                drain(false)
            }

            var inIndex = -1
            var eosPolls = 0
            while (inIndex < 0) {
                inIndex = codec.dequeueInputBuffer(DEQUEUE_TIMEOUT_US)
                if (inIndex < 0 && ++eosPolls >= 500) {
                    throw IllegalStateException("encoder EOS input buffer timeout")
                }
            }
            val endPts = frameCount.toLong() * 1_000_000L / safeFps
            codec.queueInputBuffer(inIndex, 0, 0, endPts, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
            val drained = drain(true)
            if (!drained) Log.w(TAG, "EOS drain incomplete; output may be truncated")
            return drained
        } catch (e: Exception) {
            Log.e(TAG, "MP4 encode failed", e)
            return false
        } finally {
            runCatching { raf?.close() }
            runCatching { codec?.stop() }
            runCatching { codec?.release() }
            if (muxer != null) {
                if (muxerStarted) runCatching { muxer.stop() }
                runCatching { muxer.release() }
            }
        }
    }

    private fun fillNv12(nv12: ByteArray, rgb: ByteArray, width: Int, height: Int) {
        var di = 0
        for (y in 0 until height) {
            var si = y * width * 3
            for (x in 0 until width) {
                val r = rgb[si].toInt() and 0xff
                val g = rgb[si + 1].toInt() and 0xff
                val b = rgb[si + 2].toInt() and 0xff
                val yVal = ((66 * r + 129 * g + 25 * b + 128) shr 8) + 16
                nv12[di++] = yVal.coerceIn(0, 255).toByte()
                si += 3
            }
        }
        var uvIndex = width * height
        for (y in 0 until height step 2) {
            for (x in 0 until width step 2) {
                var r = 0
                var g = 0
                var b = 0
                for (dy in 0..1) {
                    val yy = (y + dy).coerceAtMost(height - 1)
                    for (dx in 0..1) {
                        val xx = (x + dx).coerceAtMost(width - 1)
                        val o = (yy * width + xx) * 3
                        r += rgb[o].toInt() and 0xff
                        g += rgb[o + 1].toInt() and 0xff
                        b += rgb[o + 2].toInt() and 0xff
                    }
                }
                r = r shr 2
                g = g shr 2
                b = b shr 2
                val uVal = ((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128
                val vVal = ((112 * r - 94 * g - 18 * b + 128) shr 8) + 128
                nv12[uvIndex++] = uVal.coerceIn(0, 255).toByte()
                nv12[uvIndex++] = vVal.coerceIn(0, 255).toByte()
            }
        }
    }

    private fun fillYuvImage(image: android.media.Image, rgb: ByteArray, width: Int, height: Int) {
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer
        val yRowStride = yPlane.rowStride
        val yPixelStride = yPlane.pixelStride
        val uRowStride = uPlane.rowStride
        val uPixelStride = uPlane.pixelStride
        val vRowStride = vPlane.rowStride
        val vPixelStride = vPlane.pixelStride
        for (y in 0 until height) {
            var rgbOff = y * width * 3
            var yOff = y * yRowStride
            for (x in 0 until width) {
                val r = rgb[rgbOff].toInt() and 0xff
                val g = rgb[rgbOff + 1].toInt() and 0xff
                val b = rgb[rgbOff + 2].toInt() and 0xff
                val yVal = ((66 * r + 129 * g + 25 * b + 128) shr 8) + 16
                yBuf.put(yOff, yVal.coerceIn(0, 255).toByte())
                rgbOff += 3
                yOff += yPixelStride
            }
        }
        val uvWidth = (width + 1) / 2
        val uvHeight = (height + 1) / 2
        for (y in 0 until uvHeight) {
            val sy = (y * 2).coerceAtMost(height - 1)
            var uOff = y * uRowStride
            var vOff = y * vRowStride
            for (x in 0 until uvWidth) {
                val sx = (x * 2).coerceAtMost(width - 1)
                val rgbOff = (sy * width + sx) * 3
                val r = rgb[rgbOff].toInt() and 0xff
                val g = rgb[rgbOff + 1].toInt() and 0xff
                val b = rgb[rgbOff + 2].toInt() and 0xff
                val uVal = ((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128
                val vVal = ((112 * r - 94 * g - 18 * b + 128) shr 8) + 128
                uBuf.put(uOff, uVal.coerceIn(0, 255).toByte())
                vBuf.put(vOff, vVal.coerceIn(0, 255).toByte())
                uOff += uPixelStride
                vOff += vPixelStride
            }
        }
    }
}