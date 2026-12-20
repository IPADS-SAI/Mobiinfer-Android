package com.mobiinfer.demo

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ImageTimingEstimatorTest {

    @Test
    fun vaeTileCountMatchesVerifiedLatentTilingGeometry() {
        assertEquals(1, ImageTimingEstimator.vaeTileCount(256, 256))
        assertEquals(6, ImageTimingEstimator.vaeTileCount(448, 576))
        assertEquals(9, ImageTimingEstimator.vaeTileCount(512, 512))
        assertEquals(25, ImageTimingEstimator.vaeTileCount(768, 768))
        // Sub-tile and minimum dimensions clamp cleanly to 1 tile.
        assertEquals(1, ImageTimingEstimator.vaeTileCount(128, 128))
        assertEquals(1, ImageTimingEstimator.vaeTileCount(0, 0))
    }

    @Test
    fun defaultsDifferentiateFp16AndQ4Checkpoints() {
        val fp16 = ImageTimingEstimator.defaultsFor("moss-image-fp16")
        val q4 = ImageTimingEstimator.defaultsFor("moss-image-q4")
        assertTrue(fp16.perStepMs > q4.perStepMs * 3)
        assertEquals(ImageTimingEstimator.REFERENCE_SIDE, fp16.recorded.width)
        assertEquals(ImageTimingEstimator.REFERENCE_SIDE, q4.recorded.height)
    }

    @Test
    fun totalEstimateScalesStepsAreaCfgPromptAndGuardsModelMismatch() {
        // Null spec (weight-loading phase before draw spec exists).
        assertEquals(
            ImageTimingEstimator.DEFAULT_ENCODE_MS +
                ImageTimingEstimator.DEFAULT_DECODE_MS +
                ImageTimingEstimator.DEFAULT_PER_STEP_MS * 8,
            ImageTimingEstimator.totalEstimateMs(spec = null, stored = null, expectedSteps = 8),
        )

        val smallSpec = ImageDrawSpec(
            modelId = "moss-image-q4",
            width = 256,
            height = 256,
            steps = 8,
            cfg = 1.0f,
            promptChars = 20,
        )
        val smallEst = ImageTimingEstimator.totalEstimateMs(smallSpec, stored = null)
        val moreStepsEst = ImageTimingEstimator.totalEstimateMs(smallSpec.copy(steps = 16), stored = null)
        val largerEst = ImageTimingEstimator.totalEstimateMs(smallSpec.copy(width = 512, height = 512), stored = null)
        val cfgEst = ImageTimingEstimator.totalEstimateMs(smallSpec.copy(cfg = 2.0f), stored = null)
        val longPromptEst = ImageTimingEstimator.totalEstimateMs(smallSpec.copy(promptChars = 400), stored = null)

        assertTrue("More steps must increase estimate", moreStepsEst > smallEst)
        assertTrue("Larger 512x512 image must increase estimate", largerEst > smallEst)
        assertTrue("CFG > 1.05 must increase estimate", cfgEst > smallEst)
        assertTrue("Longer prompt must increase estimate", longPromptEst > smallEst)

        // Matching plausible stored timing overrides defaults.
        val fastStored = LlamaEngine.Companion.ImageTiming(
            encodeMs = 4_000L,
            perStepMs = 500L,
            decodeMs = 2_000L,
            steps = 8,
            width = 256,
            height = 256,
            cfg = 1.0f,
            promptChars = 20,
            modelId = "moss-image-q4",
        )
        val storedEst = ImageTimingEstimator.totalEstimateMs(smallSpec, fastStored)
        assertTrue("Faster same-model measurement must reduce estimate", storedEst < smallEst)

        // Mismatched modelId or implausible stored timing must NOT override defaults.
        val otherModelEst = ImageTimingEstimator.totalEstimateMs(
            smallSpec,
            fastStored.copy(modelId = "moss-image-fp16"),
        )
        assertEquals(smallEst, otherModelEst)

        val implausibleEst = ImageTimingEstimator.totalEstimateMs(
            smallSpec,
            fastStored.copy(encodeMs = 100L),
        )
        assertEquals(smallEst, implausibleEst)
    }

    @Test
    fun plausibilityAndMonotonicProgressAndRemainingFloors() {
        assertTrue(ImageTimingEstimator.isPlausibleTiming(steps = 4, encodeMs = 1_500L, perStepMs = 200L, decodeMs = 500L))
        assertFalse(ImageTimingEstimator.isPlausibleTiming(steps = 0, encodeMs = 1_500L, perStepMs = 200L, decodeMs = 500L))
        assertFalse(ImageTimingEstimator.isPlausibleTiming(steps = 4, encodeMs = 999L, perStepMs = 200L, decodeMs = 500L))
        assertFalse(ImageTimingEstimator.isPlausibleTiming(steps = 4, encodeMs = 1_500L, perStepMs = 49L, decodeMs = 500L))
        assertFalse(ImageTimingEstimator.isPlausibleTiming(steps = 4, encodeMs = 1_500L, perStepMs = 200L, decodeMs = 0L))

        assertEquals(ImageTimingEstimator.MIN_REMAINING_MS, ImageTimingEstimator.remainingMs(10_000L, 25_000L))
        assertEquals(7_000L, ImageTimingEstimator.remainingMs(10_000L, 3_000L))

        // Progress never moves backwards and caps at PROGRESS_MAX (0.99f).
        assertEquals(0.25f, ImageTimingEstimator.progressFraction(10_000L, 5_000L, shownFraction = 0.25f, tickStarted = false))
        assertEquals(0.60f, ImageTimingEstimator.progressFraction(10_000L, 4_000L, shownFraction = 0.60f, tickStarted = true))
        assertEquals(ImageTimingEstimator.PROGRESS_MAX, ImageTimingEstimator.progressFraction(10_000L, 20_000L, shownFraction = 0.50f, tickStarted = true))
    }

    @Test
    fun rgbToArgbPixelsConvertsValidFramesAndRejectsTruncatedInput() {
        val rgb = byteArrayOf(
            0xFF.toByte(), 0x00, 0x10,
            0x01, 0x80.toByte(), 0xFE.toByte(),
        )
        val argb = ImageTimingEstimator.rgbToArgbPixels(rgb, width = 2, height = 1)
        assertArrayEquals(
            intArrayOf(
                0xFFFF0010.toInt(),
                0xFF0180FE.toInt(),
            ),
            argb,
        )
        assertNull(ImageTimingEstimator.rgbToArgbPixels(byteArrayOf(1, 2), width = 1, height = 1))
        assertNull(ImageTimingEstimator.rgbToArgbPixels(rgb, width = 0, height = 1))
        assertNull(ImageTimingEstimator.rgbToArgbPixels(rgb, width = 1, height = -1))
    }
}
