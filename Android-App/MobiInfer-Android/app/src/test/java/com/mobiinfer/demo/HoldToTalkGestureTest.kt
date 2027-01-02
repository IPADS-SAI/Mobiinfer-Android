package com.mobiinfer.demo

import com.mobiinfer.demo.ui.home.HoldToTalkGesture
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class HoldToTalkGestureTest {
    private val gesture = HoldToTalkGesture()

    @Test
    fun unconsumedReleaseSubmits() {
        assertTrue(gesture.onPointer(false, false, false, false))
        assertFalse(gesture.cancelled)
    }

    @Test
    fun releasingAfterSlidingUpCancels() {
        assertTrue(gesture.onPointer(false, false, false, true))
        assertTrue(gesture.cancelled)
    }

    @Test
    fun platformCancelArrivesAsConsumedRelease() {
        assertTrue(gesture.onPointer(false, true, false, false))
        assertTrue(gesture.cancelled)
    }

    @Test
    fun secondaryPointerCancelsEvenWhenThePrimaryReleases() {
        assertTrue(gesture.onPointer(false, false, true, false))
        assertTrue(gesture.cancelled)
    }

    @Test
    fun lostPointerCancels() {
        assertTrue(gesture.onPointer(null, false, false, false))
        assertTrue(gesture.cancelled)
    }

    @Test
    fun disposingBeforeReleaseCancels() {
        assertFalse(gesture.onPointer(true, false, false, false))
        assertTrue(gesture.cancelled)
    }
}
