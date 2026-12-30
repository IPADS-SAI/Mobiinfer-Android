package com.mobiinfer.demo

import java.nio.ByteBuffer
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class OmniLiveFrameYuvTest {
    @Test
    fun frameMappingRotatesAndMirrorsAfterRotation() {
        val expected = mapOf(
            0 to byteArrayOf(1, 2, 3, 4, 5, 6),
            90 to byteArrayOf(4, 1, 5, 2, 6, 3),
            180 to byteArrayOf(6, 5, 4, 3, 2, 1),
            270 to byteArrayOf(3, 6, 2, 5, 1, 4),
        )
        for ((degrees, values) in expected) {
            val portrait = degrees % 180 != 0
            val aspect = if (portrait) 2f / 3f else 3f / 2f
            for (mirror in listOf(false, true)) {
                val crop = CameraFrameCrop(1, 2, 3, 2, degrees, mirror, aspect)
                val rgb = crop.packRgb { x, y -> (y - 2) * 3 + x }
                val width = if (portrait) 2 else 3
                assertEquals(width, rgb.width)
                assertEquals(if (portrait) 3 else 2, rgb.height)
                val blue = rgb.bytes.filterIndexed { index, _ -> index % 3 == 2 }.toByteArray()
                val target = if (mirror) values.toList().chunked(width).flatMap { it.reversed() }.toByteArray() else values
                assertArrayEquals("rotation=$degrees mirror=$mirror", target, blue)
            }
        }
    }

    @Test
    fun yuvReadsPaddedRowsAndInterleavedChromaUsingPlanePositions() {
        val y = ByteBuffer.wrap(byteArrayOf(0, 16, 16, 81, 81, 0, 0, 16, 16, 81, 81)).apply { position(1) }
        val chroma = byteArrayOf(0, 128.toByte(), 128.toByte(), 90, 240.toByte())
        val frame = CameraYuvFrame(
            CameraYuvPlane(y, 6, 1),
            CameraYuvPlane(ByteBuffer.wrap(chroma).apply { position(1) }, 4, 2),
            CameraYuvPlane(ByteBuffer.wrap(chroma).apply { position(2) }, 4, 2),
        )
        assertEquals(16, frame.luma(1, 1))
        assertEquals(81, frame.luma(3, 1))
        assertEquals(0, frame.rgb(1, 1))
        assertEquals(0xff0000, frame.rgb(3, 1))

        val sample = ByteArray(4)
        CameraFrameCrop(0, 0, 4, 2, 0, false, 1f).sampleLuma(sample, 2, frame::luma)
        assertArrayEquals(byteArrayOf(16, 81, 16, 81), sample)
    }

    @Test
    fun aspectClampKeepsThreeByFourOnNarrowPhoneDisplays() {
        val portraitDisplayAspect = 1440f / 3168f
        val portraitCrop = CameraFrameCrop(0, 0, 960, 720, 90, false, portraitDisplayAspect)
        assertEquals(ScreenCaptureSize(336, 448), portraitCrop.rgbSize)

        val landscapeDisplayAspect = 3168f / 1440f
        val landscapeCrop = CameraFrameCrop(0, 0, 960, 720, 0, false, landscapeDisplayAspect)
        assertEquals(ScreenCaptureSize(448, 336), landscapeCrop.rgbSize)

        // When the upright sensor buffer is itself narrower than 3:4 (e.g., 9:16), stay bounded by it.
        val tallSensorCrop = CameraFrameCrop(0, 0, 1280, 720, 90, false, portraitDisplayAspect)
        assertEquals(ScreenCaptureSize(252, 448), tallSensorCrop.rgbSize)
    }

    @Test
    fun areaBoxDownsamplingPreservesThinOnePixelStrokes() {
        val srcW = 960
        val srcH = 720
        val crop = CameraFrameCrop(0, 0, srcW, srcH, 90, false, 1440f / 3168f)
        assertEquals(ScreenCaptureSize(336, 448), crop.rgbSize)

        // Test several thin 1-px vertical strokes (different sub-pixel phases) on black background.
        for (lineX in listOf(0, 1, 2, 17, 359, 718, 719)) {
            // For rotation=90: sourceX(ux, uy) = uy, sourceY(ux, uy) = height - 1 - ux.
            val targetSrcY = srcH - 1 - lineX
            val rgb = crop.packRgb { _, y -> if (y == targetSrcY) 0xffffff else 0x000000 }
            var maxRed = 0
            for (i in rgb.bytes.indices step 3) {
                val r = rgb.bytes[i].toInt() and 0xff
                if (r > maxRed) maxRed = r
            }
            org.junit.Assert.assertTrue(
                "1-px vertical stroke at upright x=$lineX must not be dropped (maxRed=$maxRed)",
                maxRed >= 64,
            )
        }

        // Test thin 1-px horizontal strokes across phases as well.
        for (lineY in listOf(0, 1, 2, 23, 479, 958, 959)) {
            val rgb = crop.packRgb { x, _ -> if (x == lineY) 0xffffff else 0x000000 }
            var maxGreen = 0
            for (i in 1 until rgb.bytes.size step 3) {
                val g = rgb.bytes[i].toInt() and 0xff
                if (g > maxGreen) maxGreen = g
            }
            org.junit.Assert.assertTrue(
                "1-px horizontal stroke at upright y=$lineY must not be dropped (maxGreen=$maxGreen)",
                maxGreen >= 64,
            )
        }
    }

    @Test
    fun oddDimensionsAndAllRotationsWithMirrorStayStrictlyInBounds() {
        val left = 3
        val top = 5
        val width = 641
        val height = 481
        val luma = ByteArray(16 * 16)
        for (degrees in listOf(0, 90, 180, 270)) {
            val aspect = if (degrees % 180 != 0) 1440f / 3168f else 3168f / 1440f
            for (mirror in listOf(false, true)) {
                val crop = CameraFrameCrop(left, top, width, height, degrees, mirror, aspect)
                val rgb = crop.packRgb { x, y ->
                    org.junit.Assert.assertTrue("x=$x out of [$left, ${left + width})", x in left until (left + width))
                    org.junit.Assert.assertTrue("y=$y out of [$top, ${top + height})", y in top until (top + height))
                    0x123456
                }
                assertEquals(rgb.width * rgb.height * 3, rgb.bytes.size)
                assertEquals(0x12.toByte(), rgb.bytes[0])
                assertEquals(0x34.toByte(), rgb.bytes[1])
                assertEquals(0x56.toByte(), rgb.bytes[2])

                crop.sampleLuma(luma, 16) { x, y ->
                    org.junit.Assert.assertTrue("luma x=$x out of bounds", x in left until (left + width))
                    org.junit.Assert.assertTrue("luma y=$y out of bounds", y in top until (top + height))
                    128
                }
            }
        }
    }
}
