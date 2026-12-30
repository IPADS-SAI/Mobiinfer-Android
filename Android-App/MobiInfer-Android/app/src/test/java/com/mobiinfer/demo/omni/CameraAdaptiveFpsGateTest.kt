package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CameraAdaptiveFpsGateTest {
    @Test
    fun idleMovingFramesRespectCostAndCadenceFloor() {
        val gate = CameraAdaptiveFpsGate.forLiveVideo()
        val frame = ByteArray(256)
        assertTrue(gate.shouldSubmitFrame(frame, 0))
        assertFalse(gate.shouldSubmitFrame(frame.apply { fill(24) }, 2_499))
        assertTrue(gate.shouldSubmitFrame(frame.apply { fill(0) }, 2_500))

        gate.recordVisionCostMs(1_601)
        assertEquals(4_002L, gate.snapshot().intervalMs)
        assertFalse(gate.shouldSubmitFrame(frame.apply { fill(24) }, 6_501))
        assertTrue(gate.shouldSubmitFrame(frame.apply { fill(0) }, 6_502))

        gate.recordVisionCostMs(-1)
        assertEquals(2_500L, gate.snapshot().intervalMs)
        gate.setIdleListening(false)
        assertEquals(1_000L, gate.snapshot().intervalMs)
    }

    @Test
    fun quietSceneIgnoresNoiseAndCapsANewMotionSpikeAtTheIdleInterval() {
        val gate = CameraAdaptiveFpsGate.forLiveVideo()
        val frame = ByteArray(256)
        assertTrue(gate.shouldSubmitFrame(frame, 0))
        for (sample in 1..3) {
            frame.fill((sample * 7).toByte())
            assertFalse(gate.shouldSubmitFrame(frame, sample * 200L))
        }
        // Local 19-point noise stays below the 20-point block threshold.
        for (y in 0 until 4) frame.fill(40, y * 16, y * 16 + 4)
        assertFalse(gate.shouldSubmitFrame(frame, 800))
        assertEquals(5_000L, gate.snapshot().intervalMs)
        assertFalse(gate.shouldSubmitFrame(frame, 4_999))
        assertTrue(gate.shouldSubmitFrame(frame, 5_000))

        for (y in 0 until 4) frame.fill(60, y * 16, y * 16 + 4)
        assertFalse(gate.shouldSubmitFrame(frame, 5_200))
        assertEquals(0, gate.snapshot().staticStreak)
        assertEquals(2_500L, gate.snapshot().intervalMs)
        frame.fill(80)
        assertTrue(gate.shouldSubmitFrame(frame, 7_500))
    }

    @Test
    fun forceBypassesIdleCostAndResetDropsCostFromPreviousCamera() {
        val gate = CameraAdaptiveFpsGate.forLiveVideo()
        val frame = ByteArray(256)
        gate.recordVisionCostMs(2_000)
        assertTrue(gate.shouldSubmitFrame(frame, 0))
        gate.forceNextFrame()
        assertFalse(gate.shouldSubmitFrame(frame, 0))
        assertTrue(gate.shouldSubmitFrame(frame, 200))
        assertFalse(gate.shouldSubmitFrame(frame.apply { fill(32) }, 400))
        gate.reset()
        assertEquals(2_500L, gate.snapshot().intervalMs)
        assertTrue(gate.shouldSubmitFrame(frame, 0))
    }
}
