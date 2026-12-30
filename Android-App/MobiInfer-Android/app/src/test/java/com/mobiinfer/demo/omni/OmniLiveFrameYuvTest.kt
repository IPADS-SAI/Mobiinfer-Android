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
}
