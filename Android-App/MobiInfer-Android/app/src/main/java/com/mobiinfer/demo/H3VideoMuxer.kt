package com.mobiinfer.demo

import android.graphics.ImageFormat
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.media.MediaMuxer
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Encodes the raw frames + float PCM returned by ImageEngine.generateVideo()
 * into one H.264 + AAC-LC MP4 using Android MediaCodec/MediaMuxer.
 * No external ffmpeg dependency; works on API 24+.
 */
object H3VideoMuxer {
    private const val TAG = "H3VideoMuxer"

    private data class EncodedSample(val ptsUs: Long, val flags: Int, val data: ByteArray)
    private data class EncodedTrack(val format: MediaFormat, val samples: List<EncodedSample>)

    /** Returns true and writes [outFile] on success. */
    fun mux(
        rgb: ByteArray,
        width: Int,
        height: Int,
        frames: Int,
        fps: Int,
        pcm: FloatArray,
        sampleRate: Int,
        channels: Int,
        sampleCount: Long,
        outFile: File,
        isCancelled: () -> Boolean = { false },
    ): Boolean {
        return try {
            outFile.parentFile?.mkdirs()
            val video = encodeVideo(rgb, width, height, frames, fps, isCancelled) ?: return false
            val audio = if (isCancelled()) return false else encodeAudio(pcm, sampleRate, channels, sampleCount, isCancelled)
            if (isCancelled()) false else writeMp4(outFile, video, audio, isCancelled)
        } catch (t: Throwable) {
            Log.e(TAG, "mux failed", t)
            false
        }
    }

    private fun encodeVideo(
        rgb: ByteArray, width: Int, height: Int, frames: Int, fps: Int, isCancelled: () -> Boolean,
    ): EncodedTrack? {
        val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
        val bitRate = (width * height * fps * 0.20).toInt().coerceIn(2_000_000, 14_000_000)
        val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
            setInteger(MediaFormat.KEY_BIT_RATE, bitRate)
            setInteger(MediaFormat.KEY_FRAME_RATE, fps)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
        }
        codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        codec.start()
        val info = MediaCodec.BufferInfo()
        val samples = ArrayList<EncodedSample>(frames)
        var outFormat: MediaFormat? = null
        val frameBytes = width * height * 3
        try {
            for (i in 0 until frames) {
                if (isCancelled()) return null
                val inIdx = dequeueInput(codec, 100_000, isCancelled) { drain(codec, info, samples) { outFormat = it } }
                if (inIdx < 0) {
                    Log.e(TAG, "video encoder: no input buffer at frame $i")
                    return null
                }
                val image = codec.getInputImage(inIdx)
                if (image == null) {
                    Log.e(TAG, "video encoder: getInputImage returned null (format not flexible?)")
                    return null
                }
                fillYuv420(image, rgb, i * frameBytes, width, height)
                codec.queueInputBuffer(inIdx, 0, imageBufferSize(codec, inIdx, width, height), i * 1_000_000L / fps, 0)
                drain(codec, info, samples, { outFormat = it })
            }
            val eosIdx = dequeueInput(codec, 100_000, isCancelled) { drain(codec, info, samples) { outFormat = it } }
            if (eosIdx >= 0) {
                codec.queueInputBuffer(eosIdx, 0, 0, frames * 1_000_000L / fps, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
            }
            var idle = 0
            while (idle < 400) {
                if (isCancelled()) return null
                val r = drain(codec, info, samples, { outFormat = it })
                if (r) break
                idle++
                Thread.sleep(2)
            }
            val fmt = outFormat ?: runCatching { codec.outputFormat }.getOrNull() ?: return null
            if (fmt.getString(MediaFormat.KEY_MIME) == null) return null
            return EncodedTrack(fmt, samples)
        } finally {
            runCatching { codec.stop() }
            runCatching { codec.release() }
        }
    }

    internal fun audioFrameCount(sampleValues: Int, channels: Int, sampleCount: Long): Int {
        if (channels <= 0 || sampleCount <= 0) return 0
        return minOf(sampleCount, (sampleValues / channels).toLong()).toInt()
    }

    internal fun aacInputFrameCount(chunkFrames: Int, remainingFrames: Int, remainingBytes: Int, channels: Int): Int =
        minOf(chunkFrames, remainingFrames, remainingBytes / Short.SIZE_BYTES / channels)

    private fun encodeAudio(
        pcm: FloatArray, sampleRate: Int, channels: Int, sampleCount: Long, isCancelled: () -> Boolean,
    ): EncodedTrack? {
        val totalFrames = audioFrameCount(pcm.size, channels, sampleCount)
        if (totalFrames == 0 || sampleRate <= 0) return null
        val codec = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC)
        val chunkSamples = 1024
        val format = MediaFormat.createAudioFormat(MediaFormat.MIMETYPE_AUDIO_AAC, sampleRate, channels).apply {
            setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC)
            setInteger(MediaFormat.KEY_BIT_RATE, 128_000)
            setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, chunkSamples * channels * 2)
        }
        codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        codec.start()
        val info = MediaCodec.BufferInfo()
        val samples = ArrayList<EncodedSample>()
        var outFormat: MediaFormat? = null
        try {
            var offset = 0
            while (offset < totalFrames) {
                if (isCancelled()) return null
                val inIdx = dequeueInput(codec, 100_000, isCancelled) { drain(codec, info, samples) { outFormat = it } }
                if (inIdx < 0) {
                    Log.e(TAG, "audio encoder: no input buffer at $offset")
                    return null
                }
                val input = codec.getInputBuffer(inIdx) ?: return null
                input.clear()
                val count = aacInputFrameCount(chunkSamples, totalFrames - offset, input.remaining(), channels)
                if (count <= 0) return null
                input.order(ByteOrder.LITTLE_ENDIAN)
                for (n in 0 until count) {
                    for (c in 0 until channels) {
                        val v = pcm[(offset + n) * channels + c].coerceIn(-1f, 1f)
                        val s = (v * 32767f).toInt().toShort()
                        input.put(s.toByte())
                        input.put((s.toInt() shr 8).toByte())
                    }
                }
                codec.queueInputBuffer(inIdx, 0, count * channels * 2, offset * 1_000_000L / sampleRate, 0)
                drain(codec, info, samples, { outFormat = it })
                offset += count
            }
            val eosIdx = dequeueInput(codec, 100_000, isCancelled) { drain(codec, info, samples) { outFormat = it } }
            if (eosIdx >= 0) {
                codec.queueInputBuffer(eosIdx, 0, 0, totalFrames * 1_000_000L / sampleRate, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
            }
            var idle = 0
            while (idle < 400) {
                if (isCancelled()) return null
                if (drain(codec, info, samples, { outFormat = it })) break
                idle++
                Thread.sleep(2)
            }
            if (samples.isEmpty()) return null
            val fmt = outFormat ?: runCatching { codec.outputFormat }.getOrNull() ?: return null
            return EncodedTrack(fmt, samples)
        } finally {
            runCatching { codec.stop() }
            runCatching { codec.release() }
        }
    }

    private fun writeMp4(
        outFile: File, video: EncodedTrack, audio: EncodedTrack?, isCancelled: () -> Boolean,
    ): Boolean {
        val muxer = MediaMuxer(outFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        var muxerStarted = false
        var stopped = false
        try {
            val videoTrack = muxer.addTrack(video.format)
            val audioTrack = if (audio != null) muxer.addTrack(audio.format) else -1
            muxer.start()
            muxerStarted = true
            val merged = ArrayList<Pair<Int, EncodedSample>>(video.samples.size + (audio?.samples?.size ?: 0))
            video.samples.forEach { merged.add(videoTrack to it) }
            audio?.samples?.forEach { merged.add(audioTrack to it) }
            if (audio != null) merged.sortBy { it.second.ptsUs }
            for ((track, sample) in merged) {
                if (isCancelled()) return false
                val buffer = ByteBuffer.wrap(sample.data)
                val bi = MediaCodec.BufferInfo()
                bi.set(0, sample.data.size, sample.ptsUs, sample.flags and MediaCodec.BUFFER_FLAG_KEY_FRAME)
                muxer.writeSampleData(track, buffer, bi)
            }
            muxer.stop()
            stopped = true
            return true
        } finally {
            if (muxerStarted && !stopped) runCatching { muxer.stop() }
            runCatching { muxer.release() }
        }
    }

    private fun dequeueInput(
        codec: MediaCodec,
        timeoutUs: Long,
        isCancelled: () -> Boolean,
        onDrain: () -> Unit,
    ): Int {
        var tries = 0
        while (tries < 100 && !isCancelled()) {
            val idx = codec.dequeueInputBuffer(timeoutUs)
            if (idx >= 0) return idx
            if (idx == MediaCodec.INFO_TRY_AGAIN_LATER) {
                onDrain()
                Thread.sleep(2)
            }
            tries++
        }
        return -1
    }

    /** Drains available output buffers and returns true when EOS was consumed. */
    private fun drain(
        codec: MediaCodec,
        info: MediaCodec.BufferInfo,
        out: MutableList<EncodedSample>,
        onFormat: (MediaFormat) -> Unit,
    ): Boolean {
        while (true) {
            val outIdx = codec.dequeueOutputBuffer(info, 0)
            if (outIdx == MediaCodec.INFO_TRY_AGAIN_LATER) return false
            if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                onFormat(codec.outputFormat)
                continue
            }
            if (outIdx == MediaCodec.INFO_OUTPUT_BUFFERS_CHANGED) continue
            if (outIdx < 0) return false
            if (info.size > 0 && (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                val buf = codec.getOutputBuffer(outIdx)
                if (buf != null) {
                    val data = ByteArray(info.size)
                    buf.position(info.offset)
                    buf.get(data, 0, info.size)
                    out.add(EncodedSample(info.presentationTimeUs, info.flags, data))
                }
            }
            val eos = (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
            codec.releaseOutputBuffer(outIdx, false)
            if (eos) return true
        }
    }

    private fun imageBufferSize(codec: MediaCodec, inIdx: Int, width: Int, height: Int): Int {
        // Raw YUV420 input must report the actual frame size, not the buffer capacity.
        val frameBytes = width * height * 3 / 2
        val capacity = codec.getInputBuffer(inIdx)?.capacity() ?: 0
        return if (capacity >= frameBytes) frameBytes else frameBytes.coerceAtMost(capacity)
    }

    private fun fillYuv420(image: Image, rgb: ByteArray, offset: Int, width: Int, height: Int) {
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
        val chromaWidth = width / 2
        val chromaHeight = height / 2
        // Y plane (one byte per pixel)
        for (row in 0 until height) {
            var src = offset + row * width * 3
            var dst = row * yRowStride
            for (col in 0 until width) {
                val r = rgb[src].toInt() and 0xFF
                val g = rgb[src + 1].toInt() and 0xFF
                val b = rgb[src + 2].toInt() and 0xFF
                var y = ((66 * r + 129 * g + 25 * b + 128) shr 8) + 16
                if (y < 0) y = 0 else if (y > 255) y = 255
                yBuf.put(dst, y.toByte())
                src += 3
                dst += yPixelStride
            }
        }
        // U/V planes: sample top-left pixel of each 2x2 block (BT.601 limited range)
        for (crow in 0 until chromaHeight) {
            val row0 = crow * 2
            val row1 = minOf(row0 + 1, height - 1)
            var dstU = crow * uRowStride
            var dstV = crow * vRowStride
            for (ccol in 0 until chromaWidth) {
                val col0 = ccol * 2
                val col1 = minOf(col0 + 1, width - 1)
                var sr = 0; var sg = 0; var sb = 0
                for (rr in intArrayOf(row0, row1)) {
                    for (cc in intArrayOf(col0, col1)) {
                        val p = offset + (rr * width + cc) * 3
                        sr += rgb[p].toInt() and 0xFF
                        sg += rgb[p + 1].toInt() and 0xFF
                        sb += rgb[p + 2].toInt() and 0xFF
                    }
                }
                val r = sr / 4; val g = sg / 4; val b = sb / 4
                var u = ((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128
                var v = ((112 * r - 94 * g - 18 * b + 128) shr 8) + 128
                if (u < 0) u = 0 else if (u > 255) u = 255
                if (v < 0) v = 0 else if (v > 255) v = 255
                uBuf.put(dstU, u.toByte())
                vBuf.put(dstV, v.toByte())
                dstU += uPixelStride
                dstV += vPixelStride
            }
        }
    }
}
