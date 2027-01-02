package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class OmniVideoCallCameraRecoveryTest {
    private class Harness {
        val scheduledDelays = mutableListOf<Long>()
        var activeTimerDelayMs: Long? = null
        var cancelCount = 0

        val state = CameraRecoveryState(
            schedule = { delayMs ->
                scheduledDelays.add(delayMs)
                activeTimerDelayMs = delayMs
            },
            cancel = {
                cancelCount++
                activeTimerDelayMs = null
            },
        )
    }

    @Test
    fun exponentialBackoffScheduleRunsExactlyMaxAttemptsThenExhaustsCleanly() {
        val h = Harness()
        val expectedBackoffs = listOf(1_000L, 2_000L, 4_000L, 6_000L, 10_000L, 10_000L)

        for ((index, expectedDelay) in expectedBackoffs.withIndex()) {
            assertEquals(expectedDelay, h.state.scheduleReopen())
            assertTrue(h.state.reopenPending)
            assertFalse(h.state.isExhausted)
            assertEquals(expectedDelay, h.activeTimerDelayMs)

            // Execute the scheduled attempt and simulate immediate failure.
            assertEquals(index + 1, h.state.beginAttempt(hasOpenCamera = false))
            assertFalse(h.state.reopenPending)
            assertEquals(index + 1, h.state.reopenAttempts)
        }

        // After 6 attempts fail, recovery is exhausted and clears pending state + cancels timers.
        assertTrue(h.state.isExhausted)
        assertNull(h.state.scheduleReopen())
        assertFalse(h.state.reopenPending)
        assertFalse(h.state.cameraUnavailableSeen)
        assertNull(h.activeTimerDelayMs)
        assertEquals(expectedBackoffs, h.scheduledDelays)
    }

    @Test
    fun exhaustionIgnoresSubsequentAvailabilityEventsAndPreventsInfiniteLoop() {
        val h = Harness()
        repeat(OmniVideoCallController.CAMERA_REOPEN_MAX_ATTEMPTS) {
            assertTrue(h.state.scheduleReopen() != null)
            assertTrue(h.state.beginAttempt(hasOpenCamera = false) != null)
        }

        assertNull(h.state.scheduleReopen())
        assertFalse(h.state.reopenPending)
        assertNull(h.activeTimerDelayMs)
        val scheduledBefore = h.scheduledDelays.size

        // Even repeated availability / unavailability / direct scheduleReopenNow calls cannot restart a loop.
        repeat(5) {
            h.state.onCameraUnavailable(isActiveCamera = true, hasOpenCamera = false)
            assertFalse(h.state.cameraUnavailableSeen)
            assertNull(h.state.onCameraAvailable(isActiveCamera = true, hasOpenCamera = false))
            assertNull(h.state.scheduleReopenNow())
            assertNull(h.state.beginAttempt(hasOpenCamera = false))
        }

        assertFalse(h.state.reopenPending)
        assertNull(h.activeTimerDelayMs)
        assertEquals(scheduledBefore, h.scheduledDelays.size)
        assertEquals(OmniVideoCallController.CAMERA_REOPEN_MAX_ATTEMPTS, h.state.reopenAttempts)
    }

    @Test
    fun selfInflictedDeviceCloseAvailabilityEchoDoesNotDefeatExponentialBackoff() {
        val h = Harness()

        // Attempt 1 fails -> device.close() -> scheduleReopen(1000ms) -> immediate onCameraAvailable echo.
        h.state.onOwnDeviceClosed()
        assertEquals(1_000L, h.state.scheduleReopen())
        assertNull(h.state.onCameraAvailable(isActiveCamera = true, hasOpenCamera = false))
        assertEquals(1_000L, h.activeTimerDelayMs)
        assertEquals(listOf(1_000L), h.scheduledDelays)

        // Attempt 1 runs and fails -> scheduleReopen(2000ms) -> another self-inflicted onCameraAvailable echo.
        assertEquals(1, h.state.beginAttempt(hasOpenCamera = false))
        h.state.onOwnDeviceClosed()
        assertEquals(2_000L, h.state.scheduleReopen())
        assertNull(h.state.onCameraAvailable(isActiveCamera = true, hasOpenCamera = false))
        assertEquals(2_000L, h.activeTimerDelayMs)
        assertEquals(listOf(1_000L, 2_000L), h.scheduledDelays)

        // Unavailability while WE own the camera must not arm accelerated reopen after our own close.
        h.state.onCameraUnavailable(isActiveCamera = true, hasOpenCamera = true)
        assertFalse(h.state.cameraUnavailableSeen)
        assertNull(h.state.onCameraAvailable(isActiveCamera = true, hasOpenCamera = false))
        assertEquals(listOf(1_000L, 2_000L), h.scheduledDelays)
    }

    @Test
    fun externalUnavailableToAvailableTriggersBoundedAcceleratedReopen() {
        val h = Harness()

        assertEquals(1_000L, h.state.scheduleReopen())

        // Unrelated camera ID transitions are ignored.
        h.state.onCameraUnavailable(isActiveCamera = false, hasOpenCamera = false)
        assertFalse(h.state.cameraUnavailableSeen)
        assertNull(h.state.onCameraAvailable(isActiveCamera = false, hasOpenCamera = false))
        assertEquals(1_000L, h.activeTimerDelayMs)

        // Active camera externally taken and then released accelerates reopen to 250ms.
        h.state.onCameraUnavailable(isActiveCamera = true, hasOpenCamera = false)
        assertTrue(h.state.cameraUnavailableSeen)
        assertEquals(
            OmniVideoCallController.CAMERA_REOPEN_AVAILABLE_DELAY_MS,
            h.state.onCameraAvailable(isActiveCamera = true, hasOpenCamera = false),
        )
        assertFalse(h.state.cameraUnavailableSeen)
        assertEquals(OmniVideoCallController.CAMERA_REOPEN_AVAILABLE_DELAY_MS, h.activeTimerDelayMs)

        // A duplicate onCameraAvailable without a fresh external unavailable event does not reschedule.
        assertNull(h.state.onCameraAvailable(isActiveCamera = true, hasOpenCamera = false))

        // Accelerated attempts still count toward the 6-attempt ceiling.
        for (attempt in 1..OmniVideoCallController.CAMERA_REOPEN_MAX_ATTEMPTS) {
            assertEquals(attempt, h.state.beginAttempt(hasOpenCamera = false))
            if (attempt < OmniVideoCallController.CAMERA_REOPEN_MAX_ATTEMPTS) {
                assertTrue(h.state.scheduleReopen() != null)
                h.state.onCameraUnavailable(isActiveCamera = true, hasOpenCamera = false)
                assertEquals(
                    OmniVideoCallController.CAMERA_REOPEN_AVAILABLE_DELAY_MS,
                    h.state.onCameraAvailable(isActiveCamera = true, hasOpenCamera = false),
                )
            }
        }

        assertNull(h.state.scheduleReopen())
        assertTrue(h.state.isExhausted)
        assertFalse(h.state.reopenPending)
        h.state.onCameraUnavailable(isActiveCamera = true, hasOpenCamera = false)
        assertNull(h.state.onCameraAvailable(isActiveCamera = true, hasOpenCamera = false))
    }

    @Test
    fun onOpenedAndResetForFlipOrTeardownRestoreFreshRecoveryBudget() {
        val h = Harness()

        // Exhaust recovery completely on the current camera.
        repeat(OmniVideoCallController.CAMERA_REOPEN_MAX_ATTEMPTS) {
            assertTrue(h.state.scheduleReopen() != null)
            assertTrue(h.state.beginAttempt(hasOpenCamera = false) != null)
        }
        assertNull(h.state.scheduleReopen())
        assertTrue(h.state.isExhausted)

        // Flip / stop / release resets budget and cancels pending callbacks.
        val cancelsBefore = h.cancelCount
        h.state.reset()
        assertFalse(h.state.reopenPending)
        assertFalse(h.state.cameraUnavailableSeen)
        assertFalse(h.state.isExhausted)
        assertEquals(0, h.state.reopenAttempts)
        assertNull(h.activeTimerDelayMs)
        assertEquals(cancelsBefore + 1, h.cancelCount)

        // Fresh camera gets the full backoff schedule again, and onOpened resets mid-backoff.
        assertEquals(1_000L, h.state.scheduleReopen())
        h.state.onCameraUnavailable(isActiveCamera = true, hasOpenCamera = false)
        assertTrue(h.state.cameraUnavailableSeen)
        assertEquals(1, h.state.beginAttempt(hasOpenCamera = false))
        assertEquals(2_000L, h.state.scheduleReopen())

        h.state.onOpened()
        assertFalse(h.state.reopenPending)
        assertFalse(h.state.cameraUnavailableSeen)
        assertEquals(0, h.state.reopenAttempts)
        assertNull(h.activeTimerDelayMs)
        assertEquals(1_000L, h.state.scheduleReopen())
    }
}
