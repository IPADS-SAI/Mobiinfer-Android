package com.mobiinfer.demo

import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/** Exercises the production pressure owner boundary without loading a native model. */
class MoePressureLifecycleTest {
    private class RecordingOwner : MoeMemoryPressure.Owner {
        val requests = mutableListOf<MoePressureRequest>()
        override fun onPressureRequested(request: MoePressureRequest) {
            requests += request
        }
    }

    private lateinit var owner: RecordingOwner
    private var epoch = 0L

    @Before
    fun attachOwner() {
        owner = RecordingOwner()
        epoch = MoeMemoryPressure.attach(owner)
    }

    @After
    fun detachOwner() {
        MoeMemoryPressure.detach(owner)
    }

    @Test
    fun reloadDiscardsUnconsumedPressureAndWakesOnlyTheNewOwner() {
        MoeMemoryPressure.onLowMemory()
        assertEquals(1, owner.requests.size)
        val oldOwner = owner
        val previousEpoch = epoch
        owner = RecordingOwner()
        epoch = MoeMemoryPressure.attach(owner)

        assertTrue(epoch > previousEpoch)
        assertNull(MoeMemoryPressure.takeIfCurrent(epoch))
        assertTrue(owner.requests.isEmpty())
        MoeMemoryPressure.onTrimMemory(10)
        assertEquals(1, oldOwner.requests.size)
        assertEquals(1, owner.requests.size)
        assertEquals(epoch, owner.requests.single().epoch)
        assertEquals(MoePressureReason.RUNNING_LOW, MoeMemoryPressure.takeIfCurrent(epoch)?.reason)
        assertNull(MoeMemoryPressure.takeIfCurrent(epoch))
    }

    @Test
    fun detachDropsPendingAndAttachDiscardsCallbacksReceivedWithoutAContext() {
        MoeMemoryPressure.onLowMemory()
        MoeMemoryPressure.detach(owner)
        assertNull(MoeMemoryPressure.snapshot().pending)
        MoeMemoryPressure.onLowMemory()
        assertEquals(1, owner.requests.size)

        owner = RecordingOwner()
        epoch = MoeMemoryPressure.attach(owner)
        assertTrue(owner.requests.isEmpty())
        assertNull(MoeMemoryPressure.takeIfCurrent(epoch))
        MoeMemoryPressure.onLowMemory()
        assertEquals(epoch, owner.requests.single().epoch)
    }

    @Test
    fun retriedRequestFromDestroyedContextCannotExecute() {
        MoeMemoryPressure.onLowMemory()
        val request = MoeMemoryPressure.takeIfCurrent(epoch)!!
        MoeMemoryPressure.detach(owner)
        owner = RecordingOwner()
        epoch = MoeMemoryPressure.attach(owner)
        val dropped = MoeMemoryPressure.snapshot().staleDropped
        MoeMemoryPressure.requeue(request)

        assertNull(MoeMemoryPressure.takeIfCurrent(epoch))
        assertEquals(dropped + 1, MoeMemoryPressure.snapshot().staleDropped)
        assertTrue(owner.requests.isEmpty())
        MoeMemoryPressure.onLowMemory()
        assertEquals(epoch, MoeMemoryPressure.takeIfCurrent(epoch)?.epoch)
    }

    @Test
    fun backgroundHintIsDeliveredWithoutRequestingMemoryReclamation() {
        val hints = MoeMemoryPressure.backgroundHintCount()
        MoeMemoryPressure.onTrimMemory(20)
        val request = MoeMemoryPressure.takeIfCurrent(epoch)!!
        assertEquals(MoePressureReason.UI_HIDDEN, request.reason)
        assertFalse(request.reason.actionable)
        assertEquals(hints + 1, MoeMemoryPressure.backgroundHintCount())
        assertEquals(request, owner.requests.single())
    }

    @Test
    fun ignoredTrimLevelsDoNotQueueOrWakeTheOwner() {
        val ignored = MoeMemoryPressure.ignoredTrimLevels()
        for (level in intArrayOf(5, 40, 80, -1, Int.MAX_VALUE)) {
            MoeMemoryPressure.onTrimMemory(level)
        }
        assertEquals(ignored + 5, MoeMemoryPressure.ignoredTrimLevels())
        assertTrue(owner.requests.isEmpty())
        assertNull(MoeMemoryPressure.takeIfCurrent(epoch))
    }
}
