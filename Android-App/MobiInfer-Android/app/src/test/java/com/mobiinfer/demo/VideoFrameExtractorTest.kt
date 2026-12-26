package com.mobiinfer.demo

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class VideoFrameExtractorTest {

    @Test
    fun shouldUseDirectRgbEnforcesMemoryCapAndPreference() {
        // 64 frames of 448x448 RGB24 (~38.5 MiB) fit comfortably inside 64 MiB cap.
        assertTrue(
            VideoFrameExtractor.shouldUseDirectRgbForVideo(
                preferRawRgb = true,
                frameWidth = 448,
                frameHeight = 448,
                expectedFrameCount = 64,
            ),
        )
        // 64 frames of 640x480 RGB24 (~56.25 MiB) fit inside 64 MiB cap.
        assertTrue(
            VideoFrameExtractor.shouldUseDirectRgbForVideo(
                preferRawRgb = true,
                frameWidth = 640,
                frameHeight = 480,
                expectedFrameCount = 64,
            ),
        )
        // 10 frames of 1920x1080 RGB24 (~59.3 MiB) fit inside 64 MiB cap.
        assertTrue(
            VideoFrameExtractor.shouldUseDirectRgbForVideo(
                preferRawRgb = true,
                frameWidth = 1920,
                frameHeight = 1080,
                expectedFrameCount = 10,
            ),
        )
        // 64 frames of 1920x1080 RGB24 (~380 MiB) must fall back to JPEG to avoid heap OOM.
        assertFalse(
            VideoFrameExtractor.shouldUseDirectRgbForVideo(
                preferRawRgb = true,
                frameWidth = 1920,
                frameHeight = 1080,
                expectedFrameCount = 64,
            ),
        )
        // MoE / embedded-server disables direct RGB regardless of frame dimensions.
        assertFalse(
            VideoFrameExtractor.shouldUseDirectRgbForVideo(
                preferRawRgb = false,
                frameWidth = 448,
                frameHeight = 448,
                expectedFrameCount = 1,
            ),
        )
        // Invalid or overflowing geometry always fails closed.
        assertFalse(
            VideoFrameExtractor.shouldUseDirectRgbForVideo(
                preferRawRgb = true,
                frameWidth = 0,
                frameHeight = 448,
                expectedFrameCount = 1,
            ),
        )
        assertFalse(
            VideoFrameExtractor.shouldUseDirectRgbForVideo(
                preferRawRgb = true,
                frameWidth = 448,
                frameHeight = -1,
                expectedFrameCount = 1,
            ),
        )
        assertFalse(
            VideoFrameExtractor.shouldUseDirectRgbForVideo(
                preferRawRgb = true,
                frameWidth = 100_000,
                frameHeight = 100_000,
                expectedFrameCount = 1,
            ),
        )
    }

    @Test
    fun rawRgbPacketRoundTripPreservesExactDimensionsAndPayload() {
        val dims = listOf(1 to 1, 3 to 2, 17 to 13, 64 to 48)
        for ((w, h) in dims) {
            val rgb = ByteArray(w * h * 3) { idx -> ((idx * 37 + w * 11 + h * 7) and 0xFF).toByte() }
            val packet = VideoFrameExtractor.encodeRawRgbFrame(rgb, w, h)
            assertEquals(VideoFrameExtractor.RAW_RGB_HEADER_BYTES + rgb.size, packet.size)
            assertTrue(VideoFrameExtractor.isRawRgbFramePacket(packet))

            val decoded = VideoFrameExtractor.decodeRawRgbFrame(packet)
            assertNotNull("Decoded frame must not be null for ${w}x${h}", decoded)
            assertEquals(w, decoded!!.width)
            assertEquals(h, decoded.height)
            assertArrayEquals(rgb, decoded.rgbBytes)
        }
    }

    @Test
    fun decodeRawRgbFrameRejectsJpegPngAndMalformedPackets() {
        val jpegBytes = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xE0.toByte(), 0, 16, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
        val pngBytes = byteArrayOf(0x89.toByte(), 'P'.code.toByte(), 'N'.code.toByte(), 'G'.code.toByte(), 0x0D, 0x0A, 0x1A, 0x0A, 0, 0, 0, 13, 0, 0, 0, 1)
        assertFalse(VideoFrameExtractor.isRawRgbFramePacket(jpegBytes))
        assertFalse(VideoFrameExtractor.isRawRgbFramePacket(pngBytes))
        assertNull(VideoFrameExtractor.decodeRawRgbFrame(jpegBytes))
        assertNull(VideoFrameExtractor.decodeRawRgbFrame(pngBytes))
        assertNull(VideoFrameExtractor.decodeRawRgbFrame(ByteArray(0)))
        assertNull(VideoFrameExtractor.decodeRawRgbFrame(ByteArray(15)))

        // Valid magic with mismatched payload length must fail closed.
        val validPacket = VideoFrameExtractor.encodeRawRgbFrame(ByteArray(2 * 2 * 3), 2, 2)
        val truncated = validPacket.copyOf(validPacket.size - 1)
        assertNull(VideoFrameExtractor.decodeRawRgbFrame(truncated))

        // Valid magic with zero width must fail closed.
        val zeroWidth = ByteArray(VideoFrameExtractor.RAW_RGB_HEADER_BYTES)
        VideoFrameExtractor.writeRawRgbHeader(zeroWidth, 0, 1)
        assertNull(VideoFrameExtractor.decodeRawRgbFrame(zeroWidth))
    }

    @Test
    fun llamaEngineVideoFrameRoutingSelectsDirectRgbOrSafeFallback() {
        val rgbPacket = VideoFrameExtractor.encodeRawRgbFrame(ByteArray(4 * 3 * 3) { it.toByte() }, 4, 3)
        val jpegBytes = byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte(), 0xD9.toByte())

        assertEquals(
            LlamaEngine.VideoFramePrefillPath.DIRECT_RGB,
            LlamaEngine.resolveVideoFramePrefillPath(rgbPacket, directRgbAllowed = true),
        )
        assertEquals(
            LlamaEngine.VideoFramePrefillPath.REENCODE_RGB_TO_JPEG,
            LlamaEngine.resolveVideoFramePrefillPath(rgbPacket, directRgbAllowed = false),
        )
        assertEquals(
            LlamaEngine.VideoFramePrefillPath.ENCODED_BYTES,
            LlamaEngine.resolveVideoFramePrefillPath(jpegBytes, directRgbAllowed = true),
        )
        assertEquals(
            LlamaEngine.VideoFramePrefillPath.ENCODED_BYTES,
            LlamaEngine.resolveVideoFramePrefillPath(jpegBytes, directRgbAllowed = false),
        )
    }

    @Test
    fun prefersDirectRgbImagePrefillCurrentDefaultsFalseWithoutLoadedEngine() {
        assertFalse(LlamaEngine.prefersDirectRgbImagePrefillCurrent())
    }
}
