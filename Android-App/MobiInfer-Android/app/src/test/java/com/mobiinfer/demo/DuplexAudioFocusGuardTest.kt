package com.mobiinfer.demo

import android.media.AudioAttributes
import android.media.AudioManager
import com.mobiinfer.demo.DuplexAudioFocusState.Change
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DuplexAudioFocusGuardTest {
    private val events = mutableListOf<String>()
    private val state = DuplexAudioFocusState(
        onPermanentLoss = { events += "loss" },
        onTransientPause = { events += "pause" },
        onDuck = { events += "duck:$it" },
        onFocusRegained = { events += "gain" },
    )

    @Test
    fun transientLossPausesUntilFocusRegains() {
        assertTrue(state.request { true })
        state.onFocusChange(Change.PAUSE)
        state.onFocusChange(Change.PAUSE)
        assertFalse(state.request { error("Focus request already active") })
        state.onFocusChange(Change.GAIN)
        assertTrue(state.request { error("Focus already held") })

        assertEquals(listOf("pause", "gain"), events)
    }

    @Test
    fun gainRestoresVolumeAndResumesAfterDuckAndPause() {
        assertTrue(state.request { true })
        state.onFocusChange(Change.DUCK)
        state.onFocusChange(Change.DUCK)
        state.onFocusChange(Change.GAIN)
        state.onFocusChange(Change.DUCK)
        state.onFocusChange(Change.PAUSE)
        state.onFocusChange(Change.GAIN)

        assertEquals(listOf("duck:true", "duck:false", "gain", "duck:true", "pause", "duck:false", "gain"), events)
    }

    @Test
    fun permanentLossIsTerminalButStillAbandonsFocus() {
        assertTrue(state.request { true })
        state.onFocusChange(Change.LOSS)
        state.onFocusChange(Change.GAIN)
        state.onFocusChange(Change.LOSS)
        assertFalse(state.request { error("Call already lost focus permanently") })
        state.release { events += "abandon" }

        assertEquals(listOf("loss", "abandon"), events)
    }

    @Test
    fun releaseAbandonsEvenAfterDenialAndSuppressesLateCallbacks() {
        assertFalse(state.request { false })
        state.onFocusChange(Change.LOSS)
        state.release { events += "abandon" }
        state.release { error("Focus already abandoned") }
        for (change in Change.entries) state.onFocusChange(change)
        assertFalse(state.request { error("Call already released") })

        assertEquals(listOf("abandon"), events)
    }

    @Test
    fun legacyStreamTypeMatchesAudioUsage() {
        assertEquals(
            AudioManager.STREAM_VOICE_CALL,
            DuplexAudioFocusGuard.legacyStreamTypeForUsage(AudioAttributes.USAGE_VOICE_COMMUNICATION),
        )
        assertEquals(
            AudioManager.STREAM_MUSIC,
            DuplexAudioFocusGuard.legacyStreamTypeForUsage(AudioAttributes.USAGE_MEDIA),
        )
    }
}
