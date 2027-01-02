package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class VideoFrameHistoryTest {
    @Test
    fun galleryAndCameraFramesStayWithinOneTileWithoutUpscaling() {
        // Gallery defaults to 0.5x: 4K, 1080p, 720p; also camera burst sizes,
        // portrait, 4:3, square and cinema-aspect frames.
        val sizes = listOf(1920 to 1080, 960 to 540, 640 to 360, 1080 to 1920,
            540 to 960, 360 to 640, 640 to 480, 480 to 640, 1280 to 720,
            720 to 1280, 448 to 448, 224 to 224, 1280 to 540, 540 to 1280)
        for ((width, height) in sizes) {
            val (w, h) = VideoFrameHistory.dimensions(width, height)
            assertTrue("$width x $height -> $w x $h", w.toLong() * h <= 448 * 448)
            assertTrue(w in 1..width && h in 1..height)
            assertTrue(kotlin.math.abs(w - h * width.toDouble() / height) <= 1.01)
            assertEquals(w to h, VideoFrameHistory.dimensions(w, h))
        }
        assertEquals(597 to 336, VideoFrameHistory.dimensions(1920, 1080))
        assertEquals(336 to 597, VideoFrameHistory.dimensions(1080, 1920))
        assertEquals(448 to 448, VideoFrameHistory.dimensions(448, 448))
        assertEquals(224 to 224, VideoFrameHistory.dimensions(224, 224))
    }

    @Test
    fun patchRoundingBoundaryDoesNotIncreaseTheNativeOverview() {
        // A simple area fit of 478x420 to 477x419 changes the native overview
        // from 448x392 (56 embeddings) to 504x392 (63). Choose a nearby size
        // that stays on the original side of the patch-rounding boundary.
        assertEquals(470 to 413, VideoFrameHistory.dimensions(478, 420))
    }

    @Test(expected = IllegalArgumentException::class)
    fun invalidDimensionsAreRejected() {
        VideoFrameHistory.dimensions(0, 1080)
    }
}
