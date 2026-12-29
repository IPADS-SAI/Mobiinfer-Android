package com.mobiinfer.demo

import java.nio.ByteBuffer
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Test

class OmniLiveFrameTest {
    @Test
    fun cameraBoundsPreservePortraitLandscapeAndSmallInputs() {
        assertEquals(ScreenCaptureSize(448, 252), liveCameraSize(1280, 720))
        assertEquals(ScreenCaptureSize(252, 448), liveCameraSize(720, 1280))
        assertEquals(ScreenCaptureSize(448, 448), liveCameraSize(449, 449))
        assertEquals(ScreenCaptureSize(37, 23), liveCameraSize(37, 23))
    }

    @Test
    fun cameraMirrorsWithinEachRowAndOwnsItsSnapshot() {
        val pixels = intArrayOf(
            0xff010203.toInt(), 0xff040506.toInt(), 0xff070809.toInt(),
            0xff0a0b0c.toInt(), 0xff0d0e0f.toInt(), 0xff101112.toInt(),
        )
        val size = ScreenCaptureSize(3, 2)
        val rear = packCameraRgb(pixels, size, mirror = false)
        val front = packCameraRgb(pixels, size, mirror = true)
        pixels.fill(0)

        assertEquals(3, front.width)
        assertEquals(2, front.height)
        assertArrayEquals(ByteArray(18) { (it + 1).toByte() }, rear.bytes)
        assertArrayEquals(
            byteArrayOf(7, 8, 9, 4, 5, 6, 1, 2, 3, 16, 17, 18, 13, 14, 15, 10, 11, 12),
            front.bytes,
        )
    }

    @Test
    fun screenReusesRgbaStorageWithoutChangingDeferredRgbOrReadingPadding() {
        val size = ScreenCaptureSize(2, 2)
        val padded = ByteBuffer.wrap(byteArrayOf(
            1, 2, 3, -1, 4, 5, 6, -1, 99, 99, 99, 99,
            7, 8, 9, -1, 10, 11, 12, -1,
        ))
        val rgba = ByteArray(16)
        assertSame(rgba, extractRowStrideSafeRgba(padded, 2, 2, 12, 4, rgba))
        val rgb = packScreenRgb(rgba, size)
        assertSame(rgba, extractRowStrideSafeRgba(ByteBuffer.wrap(ByteArray(16)), 2, 2, 8, 4, rgba))

        assertEquals(2, rgb.width)
        assertEquals(2, rgb.height)
        assertArrayEquals(ByteArray(12) { (it + 1).toByte() }, rgb.bytes)
        assertArrayEquals(ByteArray(12), packScreenRgb(rgba, size).bytes)
    }
}
