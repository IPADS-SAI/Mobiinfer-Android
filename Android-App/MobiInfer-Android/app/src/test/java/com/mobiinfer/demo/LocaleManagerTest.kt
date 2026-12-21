package com.mobiinfer.demo

import android.content.SharedPreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Test
import java.util.Locale

class LocaleManagerTest {

    private class FakeSharedPreferences : SharedPreferences {
        val data = LinkedHashMap<String, Any?>()

        override fun getAll(): MutableMap<String, *> = LinkedHashMap(data)
        override fun getString(key: String?, defValue: String?): String? =
            if (key != null && data.containsKey(key)) data[key] as? String else defValue
        @Suppress("UNCHECKED_CAST")
        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? =
            if (key != null && data.containsKey(key)) data[key] as? MutableSet<String> else defValues
        override fun getInt(key: String?, defValue: Int): Int =
            if (key != null && data.containsKey(key)) (data[key] as? Int) ?: defValue else defValue
        override fun getLong(key: String?, defValue: Long): Long =
            if (key != null && data.containsKey(key)) (data[key] as? Long) ?: defValue else defValue
        override fun getFloat(key: String?, defValue: Float): Float =
            if (key != null && data.containsKey(key)) (data[key] as? Float) ?: defValue else defValue
        override fun getBoolean(key: String?, defValue: Boolean): Boolean =
            if (key != null && data.containsKey(key)) (data[key] as? Boolean) ?: defValue else defValue
        override fun contains(key: String?): Boolean = key != null && data.containsKey(key)
        override fun edit(): SharedPreferences.Editor = EditorImpl()
        override fun registerOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) {}
        override fun unregisterOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) {}

        private inner class EditorImpl : SharedPreferences.Editor {
            private val updates = LinkedHashMap<String, Any?>()
            private val removals = LinkedHashSet<String>()
            private var clearAll = false

            override fun putString(key: String?, value: String?): SharedPreferences.Editor = apply {
                if (key != null) {
                    if (value == null) removals += key else updates[key] = value
                }
            }
            override fun putStringSet(key: String?, values: MutableSet<String>?): SharedPreferences.Editor = apply {
                if (key != null) {
                    if (values == null) removals += key else updates[key] = LinkedHashSet(values)
                }
            }
            override fun putInt(key: String?, value: Int): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun putLong(key: String?, value: Long): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun putFloat(key: String?, value: Float): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun putBoolean(key: String?, value: Boolean): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun remove(key: String?): SharedPreferences.Editor = apply {
                if (key != null) {
                    removals += key
                    updates.remove(key)
                }
            }
            override fun clear(): SharedPreferences.Editor = apply {
                clearAll = true
                updates.clear()
                removals.clear()
            }
            override fun commit(): Boolean {
                apply()
                return true
            }
            override fun apply() {
                if (clearAll) data.clear()
                for (k in removals) data.remove(k)
                data.putAll(updates)
            }
        }
    }

    @Test
    fun resolvesChineseSystemLocalesToZh() {
        val chineseLocales = listOf(
            Locale.forLanguageTag("zh"),
            Locale.forLanguageTag("zh-CN"),
            Locale.forLanguageTag("zh-TW"),
            Locale.forLanguageTag("zh-HK"),
            Locale.forLanguageTag("zh-Hans"),
            Locale.forLanguageTag("zh-Hant"),
            Locale.SIMPLIFIED_CHINESE,
            Locale.TRADITIONAL_CHINESE,
        )
        for (locale in chineseLocales) {
            assertEquals(
                "Expected ZH for $locale",
                LocaleManager.AppLanguage.ZH,
                LocaleManager.resolveDefaultLanguage(locale),
            )
        }
    }

    @Test
    fun resolvesGermanSystemLocalesToDe() {
        val germanLocales = listOf(
            Locale.forLanguageTag("de"),
            Locale.forLanguageTag("de-DE"),
            Locale.forLanguageTag("de-AT"),
            Locale.forLanguageTag("de-CH"),
            Locale.GERMAN,
            Locale.GERMANY,
        )
        for (locale in germanLocales) {
            assertEquals(
                "Expected DE for $locale",
                LocaleManager.AppLanguage.DE,
                LocaleManager.resolveDefaultLanguage(locale),
            )
        }
    }

    @Test
    fun resolvesOtherSystemLocalesToEn() {
        val otherLocales = listOf(
            Locale.forLanguageTag("en"),
            Locale.US,
            Locale.UK,
            Locale.JAPAN,
            Locale.FRANCE,
            Locale.KOREA,
            Locale.forLanguageTag("es-ES"),
            Locale.ROOT,
        )
        for (locale in otherLocales) {
            assertEquals(
                "Expected EN for $locale",
                LocaleManager.AppLanguage.EN,
                LocaleManager.resolveDefaultLanguage(locale),
            )
        }
    }

    @Test
    fun honorsSavedOverrideOverSystemLocaleAndFallsBackOnInvalidTag() {
        assertEquals(
            LocaleManager.AppLanguage.ZH,
            LocaleManager.resolveLanguage("zh", Locale.US),
        )
        assertEquals(
            LocaleManager.AppLanguage.EN,
            LocaleManager.resolveLanguage("en", Locale.SIMPLIFIED_CHINESE),
        )
        assertEquals(
            LocaleManager.AppLanguage.EN,
            LocaleManager.resolveLanguage(" EN ", Locale.SIMPLIFIED_CHINESE),
        )
        assertEquals(
            LocaleManager.AppLanguage.DE,
            LocaleManager.resolveLanguage("de", Locale.SIMPLIFIED_CHINESE),
        )
        assertEquals(
            LocaleManager.AppLanguage.DE,
            LocaleManager.resolveLanguage(null, Locale.GERMANY),
        )
        assertEquals(
            LocaleManager.AppLanguage.ZH,
            LocaleManager.resolveLanguage(null, Locale.TAIWAN),
        )
        assertEquals(
            LocaleManager.AppLanguage.EN,
            LocaleManager.resolveLanguage("fr", Locale.JAPAN),
        )
        assertEquals(
            LocaleManager.AppLanguage.ZH,
            LocaleManager.resolveLanguage("", Locale.SIMPLIFIED_CHINESE),
        )
    }

    @Test
    fun applyOnAppStartDoesNotPersistDefaultWhenUnsetAndFollowsOsChanges() {
        val prefs = FakeSharedPreferences()
        val applied = mutableListOf<LocaleManager.AppLanguage>()

        // First launch on an overseas English phone: applies EN without writing prefs.
        LocaleManager.applyOnAppStart(prefs, Locale.US) { applied += it }
        assertEquals(listOf(LocaleManager.AppLanguage.EN), applied)
        assertFalse(prefs.contains(LocaleManager.KEY_APP_LANGUAGE))
        assertNull(prefs.getString(LocaleManager.KEY_APP_LANGUAGE, null))

        // User later changes OS language to Simplified Chinese: still follows OS seamlessly.
        LocaleManager.applyOnAppStart(prefs, Locale.SIMPLIFIED_CHINESE) { applied += it }
        assertEquals(
            listOf(LocaleManager.AppLanguage.EN, LocaleManager.AppLanguage.ZH),
            applied,
        )
        assertFalse(prefs.contains(LocaleManager.KEY_APP_LANGUAGE))
    }

    @Test
    fun applyOnAppStartPreservesExistingUserChoice() {
        val prefs = FakeSharedPreferences()
        prefs.edit().putString(LocaleManager.KEY_APP_LANGUAGE, "zh").apply()
        val applied = mutableListOf<LocaleManager.AppLanguage>()

        LocaleManager.applyOnAppStart(prefs, Locale.US) { applied += it }
        assertEquals(listOf(LocaleManager.AppLanguage.ZH), applied)
        assertEquals("zh", prefs.getString(LocaleManager.KEY_APP_LANGUAGE, null))
    }
}
