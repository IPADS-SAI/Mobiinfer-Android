package com.mobiinfer.demo

import android.content.SharedPreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.util.Locale

class LocaleManagerTest {

    @Before
    fun resetColdStartFlag() {
        LocaleManager.resetPendingColdStartRecreateForTest()
    }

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

    private fun serviceTag(
        vararg systemTags: String,
        saved: String? = null,
        lastApplied: String? = null,
        platform: String? = null,
        api33: Boolean = true,
    ): String {
        val locales = systemTags.map { Locale.forLanguageTag(it) }
        val osLocale = platform?.let { Locale.forLanguageTag(it) }
        val decision = LocaleManager.reconcile(
            saved, lastApplied, LocaleManager.AppLanguage.fromLocale(osLocale), locales, api33,
        )
        return LocaleManager.resourceLocale(decision, osLocale, locales).toLanguageTag()
    }

    @Test
    fun serviceRetainsFirstSupportedSystemScriptAndRegion() {
        for (tag in listOf("zh-Hant", "zh-Hant-HK", "zh-TW", "zh-HK", "zh-MO", "zh-Hans-CN")) {
            for (api33 in listOf(false, true)) {
                assertEquals(tag, serviceTag("ja-JP", tag, "zh-CN", api33 = api33))
            }
        }
        assertEquals("de-AT", serviceTag("de-AT", "zh-Hant"))
        assertEquals("en", serviceTag("ja-JP"))
    }

    @Test
    fun serviceHonorsManualLanguageAndPlatformReset() {
        assertEquals("zh", serviceTag("zh-Hant-TW", saved = "zh", api33 = false))
        assertEquals("zh", serviceTag("zh-Hant-TW", saved = "zh", lastApplied = "zh", platform = "zh"))
        assertEquals("en", serviceTag("zh-TW", saved = "en"))
        assertEquals("zh-Hant-HK", serviceTag("zh-CN", saved = "en", lastApplied = "en", platform = "zh-Hant-HK"))
        assertEquals("zh-TW", serviceTag("zh-TW", saved = "de", lastApplied = "de"))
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

    @Test
    fun api33FreshLaunchNativeLocalesStayOnSystemDefaultWithoutOverwritingOs() {
        for ((sysLocale, expected) in listOf(
            Locale.SIMPLIFIED_CHINESE to LocaleManager.AppLanguage.ZH,
            Locale.US to LocaleManager.AppLanguage.EN,
            Locale.GERMANY to LocaleManager.AppLanguage.DE,
        )) {
            val prefs = FakeSharedPreferences()
            val appliedTags = mutableListOf<String>()
            val active = LocaleManager.applyOnAppStart(
                prefs = prefs,
                systemLocale = sysLocale,
                osAppLocale = null,
                isApi33Plus = true,
            ) { tag ->
                appliedTags += tag
                LocaleManager.PlatformWriteResult.UPDATED
            }
            assertEquals(expected, active)
            assertEquals(emptyList<String>(), appliedTags)
            assertFalse(prefs.contains(LocaleManager.KEY_APP_LANGUAGE))
            assertFalse(prefs.contains(LocaleManager.KEY_LAST_APPLIED_OS_TAG))
            assertFalse(LocaleManager.consumePendingColdStartRecreate())
        }
    }

    @Test
    fun api33FreshLaunchUnsupportedLocaleUsesDefaultEnglishBucketWithoutOverwritingOs() {
        val prefs = FakeSharedPreferences()
        val appliedTags = mutableListOf<String>()

        // res/values/ is English, so a French phone resolves to English natively without
        // writing a forced OS per-app locale override or triggering a cold-start recreate.
        val first = LocaleManager.applyOnAppStart(
            prefs = prefs,
            systemLocale = Locale.FRANCE,
            osAppLocale = null,
            isApi33Plus = true,
        ) { tag ->
            appliedTags += tag
            LocaleManager.PlatformWriteResult.UPDATED
        }
        assertEquals(LocaleManager.AppLanguage.EN, first)
        assertEquals(emptyList<String>(), appliedTags)
        assertFalse(prefs.contains(LocaleManager.KEY_APP_LANGUAGE))
        assertFalse(prefs.contains(LocaleManager.KEY_LAST_APPLIED_OS_TAG))
        assertFalse(LocaleManager.consumePendingColdStartRecreate())

        // Upgrading from a legacy build that auto-wrote "en" without a user override
        // clears it cleanly back to System default.
        prefs.edit().putString(LocaleManager.KEY_LAST_APPLIED_OS_TAG, "en").apply()
        val migrated = LocaleManager.applyOnAppStart(
            prefs = prefs,
            systemLocale = Locale.FRANCE,
            osAppLocale = LocaleManager.AppLanguage.EN,
            isApi33Plus = true,
        ) { tag ->
            appliedTags += tag
            LocaleManager.PlatformWriteResult.UPDATED
        }
        assertEquals(LocaleManager.AppLanguage.EN, migrated)
        assertEquals(listOf(""), appliedTags)
        assertFalse(prefs.contains(LocaleManager.KEY_APP_LANGUAGE))
        assertFalse(prefs.contains(LocaleManager.KEY_LAST_APPLIED_OS_TAG))
        assertTrue(LocaleManager.consumePendingColdStartRecreate())
        assertFalse(LocaleManager.consumePendingColdStartRecreate())
    }

    @Test
    fun api33HonorsExternalOsPerAppLocaleFromSettingsOrCmdLocale() {
        val prefs = FakeSharedPreferences()
        val appliedTags = mutableListOf<String>()

        // Fresh install on Chinese phone where user ran `adb shell cmd locale set-app-locale ... en`
        // or picked English in OS Settings -> Apps -> Languages: must honor EN, never clobber back to ZH!
        val active = LocaleManager.applyOnAppStart(
            prefs = prefs,
            systemLocale = Locale.SIMPLIFIED_CHINESE,
            osAppLocale = LocaleManager.AppLanguage.EN,
            isApi33Plus = true,
        ) { tag ->
            appliedTags += tag
            LocaleManager.PlatformWriteResult.UPDATED
        }
        assertEquals(LocaleManager.AppLanguage.EN, active)
        assertEquals(emptyList<String>(), appliedTags)
        assertEquals("en", prefs.getString(LocaleManager.KEY_APP_LANGUAGE, null))
        assertEquals("en", prefs.getString(LocaleManager.KEY_LAST_APPLIED_OS_TAG, null))
        assertFalse(LocaleManager.consumePendingColdStartRecreate())

        // User then switches to Deutsch in OS Settings -> Apps -> Languages: updates immediately.
        val switched = LocaleManager.applyOnAppStart(
            prefs = prefs,
            systemLocale = Locale.SIMPLIFIED_CHINESE,
            osAppLocale = LocaleManager.AppLanguage.DE,
            isApi33Plus = true,
        ) { tag ->
            appliedTags += tag
            LocaleManager.PlatformWriteResult.UPDATED
        }
        assertEquals(LocaleManager.AppLanguage.DE, switched)
        assertEquals(emptyList<String>(), appliedTags)
        assertEquals("de", prefs.getString(LocaleManager.KEY_APP_LANGUAGE, null))
        assertEquals("de", prefs.getString(LocaleManager.KEY_LAST_APPLIED_OS_TAG, null))

        // User resets to "System default" in OS Settings (osAppLocale becomes null while lastApplied="de").
        val reset = LocaleManager.applyOnAppStart(
            prefs = prefs,
            systemLocale = Locale.SIMPLIFIED_CHINESE,
            osAppLocale = null,
            isApi33Plus = true,
        ) { tag ->
            appliedTags += tag
            LocaleManager.PlatformWriteResult.UPDATED
        }
        assertEquals(LocaleManager.AppLanguage.ZH, reset)
        assertEquals(emptyList<String>(), appliedTags)
        assertFalse(prefs.contains(LocaleManager.KEY_APP_LANGUAGE))
        assertFalse(prefs.contains(LocaleManager.KEY_LAST_APPLIED_OS_TAG))
    }

    @Test
    fun api33BackgroundResetToSystemDefaultOnUnsupportedLocaleClearsStalePrefsCleanly() {
        val prefs = FakeSharedPreferences()
        prefs.edit().putString(LocaleManager.KEY_LAST_APPLIED_OS_TAG, "de").apply()
        val appliedTags = mutableListOf<String>()

        // On a French phone, tapping "System default" in OS Settings clears osAppLocale to null.
        // Because res/values/ is English, no forced OS write is needed and stale prefs clear cleanly.
        val active = LocaleManager.applyOnAppStart(
            prefs = prefs,
            systemLocale = Locale.FRANCE,
            osAppLocale = null,
            isApi33Plus = true,
        ) { tag ->
            appliedTags += tag
            LocaleManager.PlatformWriteResult.UPDATED
        }
        assertEquals(LocaleManager.AppLanguage.EN, active)
        assertEquals(emptyList<String>(), appliedTags)
        assertFalse(prefs.contains(LocaleManager.KEY_APP_LANGUAGE))
        assertFalse(prefs.contains(LocaleManager.KEY_LAST_APPLIED_OS_TAG))
        assertFalse(LocaleManager.consumePendingColdStartRecreate())
    }

    @Test
    fun localeSyncDelegateDetectsLocaleDriftAndPendingColdStartFlag() {
        assertTrue(LocaleSyncDelegate.shouldRecreate(serviceTag("zh-CN"), serviceTag("zh-TW"), false))
        assertTrue(LocaleSyncDelegate.shouldRecreate(serviceTag("zh-Hant"), serviceTag("zh-Hans"), false))
        assertFalse(LocaleSyncDelegate.shouldRecreate(serviceTag("zh-TW"), serviceTag("zh-TW"), false))
        assertFalse(LocaleSyncDelegate.shouldRecreate(null, "en", false))
        assertFalse(LocaleSyncDelegate.shouldRecreate("en", "en", false))
        assertTrue(LocaleSyncDelegate.shouldRecreate("en", "zh", false))
        assertTrue(LocaleSyncDelegate.shouldRecreate("en", "en", true))
        assertTrue(LocaleSyncDelegate.shouldRecreate(null, "en", true))
    }

    @Test
    fun api33MigratesPreLocaleConfigSavedOverrideToOsLocaleManager() {
        val prefs = FakeSharedPreferences()
        // Simulates upgrade from v0.5.9/v0.5.10 where user picked English in-app (saved in prefs)
        // but OS per-app locale was empty due to missing android:localeConfig.
        prefs.edit().putString(LocaleManager.KEY_APP_LANGUAGE, "en").apply()
        val appliedTags = mutableListOf<String>()

        val active = LocaleManager.applyOnAppStart(
            prefs = prefs,
            systemLocale = Locale.SIMPLIFIED_CHINESE,
            osAppLocale = null,
            isApi33Plus = true,
        ) { tag ->
            appliedTags += tag
            LocaleManager.PlatformWriteResult.UPDATED
        }
        assertEquals(LocaleManager.AppLanguage.EN, active)
        assertEquals(listOf("en"), appliedTags)
        assertEquals("en", prefs.getString(LocaleManager.KEY_APP_LANGUAGE, null))
        assertEquals("en", prefs.getString(LocaleManager.KEY_LAST_APPLIED_OS_TAG, null))
        assertTrue(LocaleManager.consumePendingColdStartRecreate())
        assertFalse(LocaleManager.consumePendingColdStartRecreate())
    }

    @Test
    fun api33FailedPlatformWriteDoesNotPersistLastAppliedOrArmRecreate() {
        val prefs = FakeSharedPreferences()
        prefs.edit().putString(LocaleManager.KEY_APP_LANGUAGE, "en").apply()
        val appliedTags = mutableListOf<String>()

        // Failed OS write must NOT advance KEY_LAST_APPLIED_OS_TAG or set recreate flag.
        val first = LocaleManager.applyOnAppStart(
            prefs = prefs,
            systemLocale = Locale.SIMPLIFIED_CHINESE,
            osAppLocale = null,
            isApi33Plus = true,
        ) { tag ->
            appliedTags += tag
            LocaleManager.PlatformWriteResult.FAILED
        }
        assertEquals(LocaleManager.AppLanguage.EN, first)
        assertEquals(listOf("en"), appliedTags)
        assertEquals("en", prefs.getString(LocaleManager.KEY_APP_LANGUAGE, null))
        assertFalse(prefs.contains(LocaleManager.KEY_LAST_APPLIED_OS_TAG))
        assertFalse(LocaleManager.consumePendingColdStartRecreate())

        // On next launch, because KEY_LAST_APPLIED_OS_TAG stayed null, saved "en" is NOT erased
        // as a bogus OS reset — it retries cleanly and succeeds when the platform write succeeds.
        appliedTags.clear()
        val second = LocaleManager.applyOnAppStart(
            prefs = prefs,
            systemLocale = Locale.SIMPLIFIED_CHINESE,
            osAppLocale = null,
            isApi33Plus = true,
        ) { tag ->
            appliedTags += tag
            LocaleManager.PlatformWriteResult.ALREADY_MATCHED
        }
        assertEquals(LocaleManager.AppLanguage.EN, second)
        assertEquals(listOf("en"), appliedTags)
        assertEquals("en", prefs.getString(LocaleManager.KEY_APP_LANGUAGE, null))
        assertEquals("en", prefs.getString(LocaleManager.KEY_LAST_APPLIED_OS_TAG, null))
        // ALREADY_MATCHED must NOT arm pendingColdStartRecreate.
        assertFalse(LocaleManager.consumePendingColdStartRecreate())
    }

    @Test
    fun preApi33FiveArgApplyOnAppStartLeavesOsEmptyWhenFollowingSystemAndPersistsExplicitChoice() {
        val prefs = FakeSharedPreferences()
        val appliedTags = mutableListOf<String>()

        // No explicit user override: passes empty locale list ("") so AppCompat's
        // autoStoreLocales does NOT freeze an inferred system language across an
        // Android 12 -> 13 OS upgrade.
        val autoLang = LocaleManager.applyOnAppStart(
            prefs = prefs,
            systemLocale = Locale.GERMANY,
            osAppLocale = null,
            isApi33Plus = false,
        ) { tag ->
            appliedTags += tag
            LocaleManager.PlatformWriteResult.UPDATED
        }
        assertEquals(LocaleManager.AppLanguage.DE, autoLang)
        assertEquals(listOf(""), appliedTags)
        assertFalse(prefs.contains(LocaleManager.KEY_APP_LANGUAGE))
        assertFalse(prefs.contains(LocaleManager.KEY_LAST_APPLIED_OS_TAG))
        assertFalse(LocaleManager.consumePendingColdStartRecreate())

        // After upgrading to API 33+, the OS per-app store remains empty and
        // continues following the OS system language seamlessly.
        appliedTags.clear()
        val postUpgrade = LocaleManager.applyOnAppStart(
            prefs = prefs,
            systemLocale = Locale.SIMPLIFIED_CHINESE,
            osAppLocale = null,
            isApi33Plus = true,
        ) { tag ->
            appliedTags += tag
            LocaleManager.PlatformWriteResult.UPDATED
        }
        assertEquals(LocaleManager.AppLanguage.ZH, postUpgrade)
        assertEquals(emptyList<String>(), appliedTags)
        assertFalse(prefs.contains(LocaleManager.KEY_APP_LANGUAGE))

        // Explicit saved override on API < 33 applies the chosen tag directly.
        prefs.edit().putString(LocaleManager.KEY_APP_LANGUAGE, "zh").apply()
        appliedTags.clear()
        val overrideLang = LocaleManager.applyOnAppStart(
            prefs = prefs,
            systemLocale = Locale.US,
            osAppLocale = LocaleManager.AppLanguage.EN, // ignored on API < 33
            isApi33Plus = false,
        ) { tag ->
            appliedTags += tag
            LocaleManager.PlatformWriteResult.UPDATED
        }
        assertEquals(LocaleManager.AppLanguage.ZH, overrideLang)
        assertEquals(listOf("zh"), appliedTags)
        assertEquals("zh", prefs.getString(LocaleManager.KEY_APP_LANGUAGE, null))
        assertFalse(prefs.contains(LocaleManager.KEY_LAST_APPLIED_OS_TAG))
        assertFalse(LocaleManager.consumePendingColdStartRecreate())
    }

    @Test
    fun resolvesMultiLocaleSystemListByFirstSupportedLanguage() {
        assertEquals(
            LocaleManager.AppLanguage.DE,
            LocaleManager.resolveDefaultLanguage(listOf(Locale.FRANCE, Locale.GERMANY)),
        )
        assertEquals(
            LocaleManager.AppLanguage.ZH,
            LocaleManager.resolveDefaultLanguage(listOf(Locale.JAPAN, Locale.TAIWAN)),
        )
        assertEquals(
            LocaleManager.AppLanguage.EN,
            LocaleManager.resolveDefaultLanguage(listOf(Locale.FRANCE, Locale.US)),
        )
        assertEquals(
            LocaleManager.AppLanguage.EN,
            LocaleManager.resolveDefaultLanguage(listOf(Locale.FRANCE, Locale.forLanguageTag("es-ES"))),
        )
    }

    @Test
    fun fromLocaleMapsRegionalVariantsAndRejectsUnsupported() {
        assertEquals(LocaleManager.AppLanguage.ZH, LocaleManager.AppLanguage.fromLocale(Locale.forLanguageTag("zh-Hans-CN")))
        assertEquals(LocaleManager.AppLanguage.EN, LocaleManager.AppLanguage.fromLocale(Locale.UK))
        assertEquals(LocaleManager.AppLanguage.DE, LocaleManager.AppLanguage.fromLocale(Locale.forLanguageTag("de-AT")))
        assertNull(LocaleManager.AppLanguage.fromLocale(Locale.FRANCE))
        assertNull(LocaleManager.AppLanguage.fromLocale(null))
    }
}
