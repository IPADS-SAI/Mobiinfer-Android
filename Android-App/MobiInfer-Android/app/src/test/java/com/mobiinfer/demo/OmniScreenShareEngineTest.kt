package com.mobiinfer.demo

import android.content.pm.ServiceInfo
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import kotlin.math.abs

class OmniScreenShareEngineTest {
    @Test
    fun taskRemovalTeardownClearsActiveRequestBeforeStoppingAndNotifying() {
        val requests = OmniScreenShareService.ForegroundRequests()
        val events = mutableListOf<String>()
        val current = OmniScreenShareService.Request(
            id = 1,
            shareScreen = true,
            onStopped = {
                assertNull(requests.request)
                assertNull(requests.foregroundRequest)
                events += "callback"
            },
            onReady = null,
        )
        requests.request = current
        requests.foregroundRequest = current

        requests.stopForeground(2) { error("A stale stop must leave the current request active") }
        requests.stopForeground(1) {
            assertNull(requests.request)
            assertNull(requests.foregroundRequest)
            events += "stop service"
        }
        requests.stopForeground(1) { error("The service was already stopped") }

        assertEquals(listOf("stop service", "callback"), events)
        assertNull(current.onStopped)
    }

    @Test
    fun projectionOnlyFallbackReportsNoMicrophoneForegroundService() {
        val projection = ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
        val mic = ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
        val attempts = mutableListOf<Int>()
        val hasMicFgs = OmniScreenShareService.promoteProjectionWithMicrophone { types ->
            attempts += types
            if (types and mic != 0) throw SecurityException("Microphone promotion denied")
        }

        assertEquals(listOf(projection or mic, projection), attempts)
        assertFalse(hasMicFgs)
        assertTrue(OmniScreenShareService.promoteProjectionWithMicrophone { types ->
            assertEquals(projection or mic, types)
        })
    }

    @Test
    fun captureSizePreservesOrientationAndScalesDownToAlignedBounds() {
        val phoneScreen = computeCaptureSize(1440, 3168)
        assertEquals(ScreenCaptureSize(400, 896), phoneScreen)

        val portrait = computeCaptureSize(1264, 2780)
        val landscape = computeCaptureSize(2780, 1264)
        assertEquals(ScreenCaptureSize(400, 896), portrait)
        assertEquals(ScreenCaptureSize(portrait.height, portrait.width), landscape)
        assertTrue(abs(portrait.width - portrait.height * 1264.0 / 2780) < 8)
        assertTrue(abs(landscape.height - landscape.width * 1264.0 / 2780) < 8)

        val square = computeCaptureSize(1440, 1440)
        val small = computeCaptureSize(113, 67)
        val tiny = computeCaptureSize(5, 7)
        assertEquals(ScreenCaptureSize(896, 896), square)
        assertEquals(ScreenCaptureSize(112, 64), small)
        assertEquals(ScreenCaptureSize(8, 8), tiny)
        assertEquals(ScreenCaptureSize(224, 496), computeCaptureSize(1264, 2780, maxLongEdge = 503))

        for (size in listOf(phoneScreen, portrait, landscape, square, small, tiny)) {
            assertTrue(size.width in 1..OMNI_SCREEN_SHARE_MAX_EDGE && size.height in 1..OMNI_SCREEN_SHARE_MAX_EDGE)
            assertEquals(0, size.width % 8)
            assertEquals(0, size.height % 8)
        }
    }

    @Test
    fun gateComparesToLastEmissionAtTheMadThreshold() {
        val gate = ScreenFrameDiffGate()
        val first = ByteArray(SCREEN_THUMBNAIL_BYTES) { 127 }
        assertTrue(gate.shouldEmit(first, nowMs = 0))
        gate.markEmitted(first, nowMs = 0)
        assertFalse(gate.shouldEmit(first, nowMs = 1))

        val belowThreshold = ByteArray(SCREEN_THUMBNAIL_BYTES) { 130.toByte() }
        assertFalse(gate.shouldEmit(belowThreshold, nowMs = 2))
        val atThreshold = ByteArray(SCREEN_THUMBNAIL_BYTES) { 131.toByte() }
        assertTrue(gate.shouldEmit(atThreshold, nowMs = 3))
        gate.markEmitted(atThreshold, nowMs = 3)
        assertFalse(gate.shouldEmit(atThreshold, nowMs = 4))
    }

    @Test
    fun gateForcesFreshFramesAndHeartbeatsAndResets() {
        val gate = ScreenFrameDiffGate()
        val frame = ByteArray(SCREEN_THUMBNAIL_BYTES)
        gate.markEmitted(frame, nowMs = 100)

        val oneChangedSample = frame.copyOf().apply { this[0] = 255.toByte() }
        assertFalse(gate.shouldEmit(oneChangedSample, nowMs = 101))
        assertTrue(gate.shouldEmit(frame, nowMs = 101, forceFresh = true))
        gate.markEmitted(frame, nowMs = 101)
        assertFalse(gate.shouldEmit(frame, nowMs = 8100))
        assertTrue(gate.shouldEmit(frame, nowMs = 8101))
        gate.markEmitted(frame, nowMs = 8101)
        assertFalse(gate.shouldEmit(frame, nowMs = 8102))
        gate.reset()
        assertTrue(gate.shouldEmit(frame, nowMs = 8102))
    }

    @Test
    fun thumbnailUsesRgbLumaInBothAxesAndIgnoresAlpha() {
        val size = ScreenCaptureSize(32, 32)
        val rgba = ByteArray(32 * 32 * 4)
        for (y in 0 until 32) {
            for (x in 0 until 32) {
                val offset = (y * 32 + x) * 4
                val channel = if (y >= 16) 2 else if (x >= 16) 1 else 0
                rgba[offset + channel] = 255.toByte()
            }
        }

        val thumbnail = ByteArray(SCREEN_THUMBNAIL_BYTES)
        writeScreenThumbnail(rgba, size, thumbnail)
        assertEquals(77, thumbnail[0].toInt() and 0xff)
        assertEquals(149, thumbnail[15].toInt() and 0xff)
        assertEquals(29, thumbnail[255].toInt() and 0xff)
    }

    @Test
    fun extractsTightlyPackedRgbaWithoutChangingSourcePosition() {
        val expected = ByteArray(16) { (it + 1).toByte() }
        val source = ByteBuffer.wrap(byteArrayOf(99) + expected).apply { position(1) }
        assertArrayEquals(expected, extractRowStrideSafeRgba(source, 2, 2, 8, 4))
        assertEquals(1, source.position())
    }

    @Test
    fun extractsPaddedRgbaWithoutRequiringFinalRowPadding() {
        val expected = ByteArray(16) { (it + 1).toByte() }
        val source = ByteBuffer.allocateDirect(20).apply {
            put(expected, 0, 8)
            put(byteArrayOf(99, 98, 97, 96))
            put(expected, 8, 8)
            flip()
        }
        val reused = ByteArray(16)
        assertArrayEquals(expected, extractRowStrideSafeRgba(source, 2, 2, 12, 4, reused))
        assertArrayEquals(expected, reused)
        assertEquals(0, source.position())
    }
}
