package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Test

class H3VideoMuxerTest {
    @Test
    fun emptyOrIncompletePcmHasNoEncodableFrames() {
        assertEquals(0, H3VideoMuxer.audioFrameCount(0, channels = 2, sampleCount = 10))
        assertEquals(0, H3VideoMuxer.audioFrameCount(1, channels = 2, sampleCount = 10))
        assertEquals(0, H3VideoMuxer.audioFrameCount(32, channels = 2, sampleCount = 0))
        assertEquals(0, H3VideoMuxer.audioFrameCount(32, channels = 0, sampleCount = 10))
        assertEquals(16, H3VideoMuxer.audioFrameCount(32, channels = 2, sampleCount = Long.MAX_VALUE))
    }

    @Test
    fun aacInputUsesWholeFramesAndRespectsAllThreeLimits() {
        assertEquals(1024, H3VideoMuxer.aacInputFrameCount(1024, 1200, 8192, channels = 2))
        assertEquals(20, H3VideoMuxer.aacInputFrameCount(1024, 20, 8192, channels = 2))
        assertEquals(15, H3VideoMuxer.aacInputFrameCount(1024, 1200, 63, channels = 2))
        assertEquals(31, H3VideoMuxer.aacInputFrameCount(1024, 1200, 63, channels = 1))
        assertEquals(0, H3VideoMuxer.aacInputFrameCount(1024, 1200, 3, channels = 2))
    }
}
