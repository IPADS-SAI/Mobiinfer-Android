package com.mobiinfer.demo

import android.content.SharedPreferences
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.IOException

class UpdateCheckerTest {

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

    private val primaryUrl = "https://primary.example.com/update.json"
    private val globalUrl = ApkMirrorSelector.GLOBAL_MANIFEST_URL
    private val sampleInfo = UpdateInfo(
        versionCode = 25L,
        versionName = "0.5.7",
        sha256 = "a".repeat(64),
        sizeBytes = 123_456L,
        apkUrls = listOf("https://github.com/IPADS-SAI/Mobiinfer-Android/releases/download/v0.5.7/app.apk"),
        notes = "Release notes",
        minSupportedVersionCode = 0L,
    )

    @Test
    fun etagPrefKeyIsDeterministicAndDistinctPerUrl() {
        val k1 = UpdateChecker.etagPrefKey(primaryUrl)
        val k2 = UpdateChecker.etagPrefKey(globalUrl)
        assertTrue(k1.startsWith("etag_"))
        assertEquals(k1, UpdateChecker.etagPrefKey("  $primaryUrl  "))
        assertNotEquals(k1, k2)
    }

    @Test
    fun pickNotesTextHonorsLanguageAndFallsBackBilingually() {
        assertEquals(
            "English notes",
            UpdateChecker.pickNotesText("中文说明", "English notes", LocaleManager.AppLanguage.EN),
        )
        assertEquals(
            "English notes",
            UpdateChecker.pickNotesText("中文说明", "English notes", LocaleManager.AppLanguage.DE),
        )
        assertEquals(
            "中文说明",
            UpdateChecker.pickNotesText("中文说明", "English notes", LocaleManager.AppLanguage.ZH),
        )
        assertEquals(
            "中文说明",
            UpdateChecker.pickNotesText("中文说明", "   ", LocaleManager.AppLanguage.EN),
        )
        assertEquals(
            "English notes",
            UpdateChecker.pickNotesText("", "English notes", LocaleManager.AppLanguage.ZH),
        )
        assertEquals(
            "",
            UpdateChecker.pickNotesText(null, null, LocaleManager.AppLanguage.EN),
        )
    }

    @Test
    fun scopesEtagPerUrlAndNeverLeaksPrimaryEtagToFallback() = runBlocking {
        val prefs = FakeSharedPreferences()
        // Pre-populate both a scoped primary ETag and a legacy unscoped "etag".
        prefs.edit()
            .putString("etag", "\"legacy-etag\"")
            .putString(UpdateChecker.etagPrefKey(primaryUrl), "\"primary-v1\"")
            .apply()

        val seenRequests = mutableListOf<Pair<String, String?>>()
        val result = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = UpdateChecker.CHECK_INTERVAL_MS + 1_000L,
            force = false,
            installedVersionCode = 24L,
            candidateUrls = listOf(primaryUrl, globalUrl),
            fetcher = { url, etag ->
                seenRequests += url to etag
                if (url == primaryUrl) {
                    throw IOException("primary timed out")
                }
                UpdateChecker.ManifestFetchResult.Ok(
                    body = "valid-manifest",
                    etag = "\"github-v2\"",
                )
            },
            parser = { body -> if (body == "valid-manifest") sampleInfo else null },
            logger = {},
        )

        assertEquals(UpdateCheck.Available(sampleInfo), result)
        assertEquals(
            listOf(
                primaryUrl to "\"primary-v1\"",
                globalUrl to null, // primary's ETag MUST NOT be sent to GitHub!
            ),
            seenRequests,
        )
        assertEquals("\"github-v2\"", prefs.getString(UpdateChecker.etagPrefKey(globalUrl), null))
        assertEquals("\"primary-v1\"", prefs.getString(UpdateChecker.etagPrefKey(primaryUrl), null))
        assertFalse(prefs.contains("etag"))
    }

    @Test
    fun returnsUpToDateOn304FromMatchedUrlWithoutCallingFallback() = runBlocking {
        val prefs = FakeSharedPreferences()
        prefs.edit().putString(UpdateChecker.etagPrefKey(globalUrl), "\"gh-etag\"").apply()

        val seenUrls = mutableListOf<String>()
        val now = UpdateChecker.CHECK_INTERVAL_MS + 2_000L
        val result = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = now,
            force = false,
            installedVersionCode = 25L,
            candidateUrls = listOf(globalUrl, primaryUrl),
            fetcher = { url, etag ->
                seenUrls += url
                assertEquals("\"gh-etag\"", etag)
                UpdateChecker.ManifestFetchResult.NotModified
            },
            parser = { sampleInfo },
            logger = {},
        )

        assertEquals(UpdateCheck.UpToDate, result)
        assertEquals(listOf(globalUrl), seenUrls)
        assertEquals(now, prefs.getLong("lastCheck", 0L))
    }

    @Test
    fun manualForceCheckBypassesIfNoneMatchSoDismissedUpdateIsReoffered() = runBlocking {
        val prefs = FakeSharedPreferences()
        prefs.edit()
            .putLong("lastCheck", 5_000_000L)
            .putString(UpdateChecker.etagPrefKey(globalUrl), "\"cached-etag\"")
            .apply()

        val seenEtags = mutableListOf<String?>()
        val result = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = 5_001_000L,
            force = true,
            installedVersionCode = 24L,
            candidateUrls = listOf(globalUrl, primaryUrl),
            fetcher = { _, etag ->
                seenEtags += etag
                UpdateChecker.ManifestFetchResult.Ok("valid-json", "\"cached-etag\"")
            },
            parser = { sampleInfo },
            logger = {},
        )

        assertEquals(UpdateCheck.Available(sampleInfo), result)
        assertEquals(listOf<String?>(null), seenEtags)
    }

    @Test
    fun failsOverWhenPrimaryReturnsSpaHtmlOrHttpError() = runBlocking {
        val prefs = FakeSharedPreferences()
        val seenUrls = mutableListOf<String>()

        // Case 1: primary returns 200 OK with SPA HTML (parser rejects -> null).
        val res1 = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = 3_000_000L,
            force = true,
            installedVersionCode = 24L,
            candidateUrls = listOf(primaryUrl, globalUrl),
            fetcher = { url, _ ->
                seenUrls += url
                if (url == primaryUrl) {
                    UpdateChecker.ManifestFetchResult.Ok("<!doctype html><html></html>", "\"spa\"")
                } else {
                    UpdateChecker.ManifestFetchResult.Ok("valid-json", "\"gh-ok\"")
                }
            },
            parser = { body -> if (body == "valid-json") sampleInfo else null },
            logger = {},
        )

        assertEquals(UpdateCheck.Available(sampleInfo), res1)
        assertEquals(listOf(primaryUrl, globalUrl), seenUrls)
        assertNull(prefs.getString(UpdateChecker.etagPrefKey(primaryUrl), null))
        assertEquals("\"gh-ok\"", prefs.getString(UpdateChecker.etagPrefKey(globalUrl), null))

        // Case 2: primary returns HTTP 502, fallback returns current version -> UpToDate.
        seenUrls.clear()
        val res2 = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = 4_000_000L,
            force = true,
            installedVersionCode = 25L,
            candidateUrls = listOf(primaryUrl, globalUrl),
            fetcher = { url, _ ->
                seenUrls += url
                if (url == primaryUrl) {
                    UpdateChecker.ManifestFetchResult.HttpError(502)
                } else {
                    UpdateChecker.ManifestFetchResult.Ok("valid-json", null)
                }
            },
            parser = { sampleInfo },
            logger = {},
        )

        assertEquals(UpdateCheck.UpToDate, res2)
        assertEquals(listOf(primaryUrl, globalUrl), seenUrls)
        // Blank/null response ETag clears the cached ETag for that URL.
        assertNull(prefs.getString(UpdateChecker.etagPrefKey(globalUrl), null))
    }

    @Test
    fun respectsDailyThrottleUnlessForcedAndReturnsFailedWhenAllFail() = runBlocking {
        val prefs = FakeSharedPreferences()
        val now = 10_000_000L
        prefs.edit().putLong("lastCheck", now - 1_000L).apply()

        var fetchCount = 0
        val throttled = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = now,
            force = false,
            installedVersionCode = 24L,
            candidateUrls = listOf(primaryUrl, globalUrl),
            fetcher = { _, _ ->
                fetchCount++
                UpdateChecker.ManifestFetchResult.HttpError(500)
            },
            parser = { sampleInfo },
            logger = {},
        )
        assertEquals(UpdateCheck.UpToDate, throttled)
        assertEquals(0, fetchCount)

        val failed = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = now,
            force = true,
            installedVersionCode = 24L,
            candidateUrls = listOf(primaryUrl, globalUrl),
            fetcher = { _, _ ->
                fetchCount++
                UpdateChecker.ManifestFetchResult.HttpError(503)
            },
            parser = { sampleInfo },
            logger = {},
        )
        assertEquals(UpdateCheck.Failed, failed)
        assertEquals(2, fetchCount)
    }

    @Test
    fun rethrowsCancellationExceptionImmediately() = runBlocking {
        val prefs = FakeSharedPreferences()
        var attempts = 0
        try {
            UpdateChecker.checkWithCandidates(
                prefs = prefs,
                nowMs = 5_000_000L,
                force = true,
                installedVersionCode = 24L,
                candidateUrls = listOf(primaryUrl, globalUrl),
                fetcher = { _, _ ->
                    attempts++
                    throw CancellationException("caller cancelled")
                },
                parser = { sampleInfo },
                logger = {},
            )
            fail("Expected CancellationException to propagate")
        } catch (_: CancellationException) {
            assertEquals(1, attempts)
        }
    }
}
