package com.mobiinfer.demo.ui.call

import android.content.SharedPreferences
import com.mobiinfer.demo.ModelPrefsStore
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OmniCallUiStateTest {

    @Test
    fun formatCallElapsed_formatsMinutesAndHours() {
        assertEquals("00:00", formatCallElapsed(-5L))
        assertEquals("00:00", formatCallElapsed(0L))
        assertEquals("00:59", formatCallElapsed(59L))
        assertEquals("01:05", formatCallElapsed(65L))
        assertEquals("1:01:01", formatCallElapsed(3_661L))
    }

    @Test
    fun resolveOmniCallPhase_respectsPriorityOrder() {
        assertEquals(
            OmniCallPhase.ERROR,
            resolveOmniCallPhase(
                fatalError = true,
                connected = true,
                visionUpgrading = true,
                micMuted = true,
                bargeInVisible = true,
                aiSpeaking = true,
            ),
        )
        assertEquals(
            OmniCallPhase.UPGRADING_VISION,
            resolveOmniCallPhase(
                fatalError = false,
                connected = true,
                visionUpgrading = true,
                micMuted = false,
                bargeInVisible = false,
                aiSpeaking = false,
            ),
        )
        assertEquals(
            OmniCallPhase.CONNECTING,
            resolveOmniCallPhase(
                fatalError = false,
                connected = false,
                visionUpgrading = false,
                micMuted = false,
                bargeInVisible = false,
                aiSpeaking = false,
            ),
        )
        assertEquals(
            OmniCallPhase.MUTED,
            resolveOmniCallPhase(
                fatalError = false,
                connected = true,
                visionUpgrading = false,
                micMuted = true,
                bargeInVisible = true,
                aiSpeaking = true,
            ),
        )
        assertEquals(
            OmniCallPhase.BARGE_IN,
            resolveOmniCallPhase(
                fatalError = false,
                connected = true,
                visionUpgrading = false,
                micMuted = false,
                bargeInVisible = true,
                aiSpeaking = true,
            ),
        )
        assertEquals(
            OmniCallPhase.AI_SPEAKING,
            resolveOmniCallPhase(
                fatalError = false,
                connected = true,
                visionUpgrading = false,
                micMuted = false,
                bargeInVisible = false,
                aiSpeaking = true,
            ),
        )
        assertEquals(
            OmniCallPhase.LISTENING,
            resolveOmniCallPhase(
                fatalError = false,
                connected = true,
                visionUpgrading = false,
                micMuted = false,
                bargeInVisible = false,
                aiSpeaking = false,
            ),
        )
    }

    @Test
    fun trimCallSubtitleWindow_trimsTailWithEllipsis() {
        assertEquals("", trimCallSubtitleWindow("   ", maxChars = 10))
        assertEquals("hello", trimCallSubtitleWindow("  hello  ", maxChars = 10))
        assertEquals("0123456789", trimCallSubtitleWindow("0123456789", maxChars = 10))
        assertEquals("…234567890", trimCallSubtitleWindow("01234567890", maxChars = 10))
    }

    @Test
    fun debugHudPref_defaultsOffAndPersistsToggle() {
        val prefs = InMemorySharedPreferences()
        assertFalse(ModelPrefsStore.getDuplexDebugHudEnabled(prefs))
        ModelPrefsStore.setDuplexDebugHudEnabled(prefs, true)
        assertTrue(ModelPrefsStore.getDuplexDebugHudEnabled(prefs))
        ModelPrefsStore.setDuplexDebugHudEnabled(prefs, false)
        assertFalse(ModelPrefsStore.getDuplexDebugHudEnabled(prefs))
    }

    private class InMemorySharedPreferences : SharedPreferences {
        private val map = LinkedHashMap<String, Any?>()

        override fun getAll(): MutableMap<String, *> = HashMap(map)
        override fun getString(key: String?, defValue: String?): String? = map[key] as? String ?: defValue
        @Suppress("UNCHECKED_CAST")
        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? =
            map[key] as? MutableSet<String> ?: defValues
        override fun getInt(key: String?, defValue: Int): Int = map[key] as? Int ?: defValue
        override fun getLong(key: String?, defValue: Long): Long = map[key] as? Long ?: defValue
        override fun getFloat(key: String?, defValue: Float): Float = map[key] as? Float ?: defValue
        override fun getBoolean(key: String?, defValue: Boolean): Boolean = map[key] as? Boolean ?: defValue
        override fun contains(key: String?): Boolean = map.containsKey(key)
        override fun registerOnSharedPreferenceChangeListener(l: SharedPreferences.OnSharedPreferenceChangeListener?) {}
        override fun unregisterOnSharedPreferenceChangeListener(l: SharedPreferences.OnSharedPreferenceChangeListener?) {}

        override fun edit(): SharedPreferences.Editor = object : SharedPreferences.Editor {
            private val pending = LinkedHashMap<String, Any?>()
            private var clearAll = false

            override fun putString(key: String?, value: String?) = apply { if (key != null) pending[key] = value }
            override fun putStringSet(key: String?, values: MutableSet<String>?) =
                apply { if (key != null) pending[key] = values }
            override fun putInt(key: String?, value: Int) = apply { if (key != null) pending[key] = value }
            override fun putLong(key: String?, value: Long) = apply { if (key != null) pending[key] = value }
            override fun putFloat(key: String?, value: Float) = apply { if (key != null) pending[key] = value }
            override fun putBoolean(key: String?, value: Boolean) = apply { if (key != null) pending[key] = value }
            override fun remove(key: String?) = apply { if (key != null) pending[key] = null }
            override fun clear() = apply { clearAll = true }
            override fun commit(): Boolean {
                apply()
                return true
            }
            override fun apply() {
                if (clearAll) map.clear()
                for ((k, v) in pending) {
                    if (v == null) map.remove(k) else map[k] = v
                }
            }
        }
    }
}
