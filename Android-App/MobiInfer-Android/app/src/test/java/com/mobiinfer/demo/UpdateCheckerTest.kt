package com.mobiinfer.demo

import android.content.SharedPreferences
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.IOException
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.Collections
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import kotlin.coroutines.ContinuationInterceptor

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
        seedManifest(prefs, primaryUrl, "valid-manifest", "\"primary-v1\"", sampleInfo)
        // The legacy unscoped ETag must never be sent.
        prefs.edit()
            .putString("etag", "\"legacy-etag\"")
            .apply()

        val seenRequests = ConcurrentHashMap<String, String>()
        val primaryAttempted = CompletableDeferred<Unit>()
        val result = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = UpdateChecker.CHECK_INTERVAL_MS + 1_000L,
            force = false,
            installedVersionCode = 24L,
            candidateUrls = listOf(primaryUrl, globalUrl),
            fetcher = { url, etag ->
                seenRequests[url] = etag ?: "<null>"
                if (url == primaryUrl) {
                    primaryAttempted.complete(Unit)
                    throw IOException("primary timed out")
                }
                primaryAttempted.await()
                UpdateChecker.ManifestFetchResult.Ok(
                    body = "valid-manifest",
                    etag = "\"github-v2\"",
                )
            },
            parser = { body -> if (body == "valid-manifest") sampleInfo else null },
            logger = {},
        )

        assertEquals(UpdateCheck.Available(sampleInfo), result)
        assertEquals("\"primary-v1\"", seenRequests[primaryUrl])
        // Primary's ETag MUST NOT be sent to GitHub.
        assertEquals("<null>", seenRequests[globalUrl])
        assertEquals("\"github-v2\"", prefs.getString(UpdateChecker.etagPrefKey(globalUrl), null))
        assertEquals("\"primary-v1\"", prefs.getString(UpdateChecker.etagPrefKey(primaryUrl), null))
        assertFalse(prefs.contains("etag"))
    }

    @Test
    fun old304WaitsForSlowerMirrorAndNew304ReoffersCachedUpdate() = runBlocking {
        val prefs = FakeSharedPreferences()
        val old = sampleInfo.copy(versionCode = 24L)
        seedManifest(prefs, globalUrl, "old", "old-etag", old)
        val now = 2 * UpdateChecker.CHECK_INTERVAL_MS + 1L
        val parser: (String) -> UpdateInfo? = { body ->
            when (body) {
                "old" -> old
                "new" -> sampleInfo
                else -> null
            }
        }
        // An immediate old 304 must not cancel the slower mirror.
        val available = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = now,
            force = false,
            installedVersionCode = old.versionCode,
            candidateUrls = listOf(globalUrl, primaryUrl),
            fetcher = { url, etag ->
                if (url == globalUrl) {
                    assertEquals("old-etag", etag)
                    UpdateChecker.ManifestFetchResult.NotModified
                } else {
                    assertNull(etag)
                    delay(50L)
                    UpdateChecker.ManifestFetchResult.Ok("new", "new-etag")
                }
            },
            parser = parser,
            logger = {},
            raceDispatcher = coroutineContext[ContinuationInterceptor] as CoroutineDispatcher,
        )
        assertEquals(UpdateCheck.Available(sampleInfo), available)
        assertEquals(now, prefs.getLong("lastCheck", 0L))

        val cached = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = now + UpdateChecker.CHECK_INTERVAL_MS,
            force = false,
            installedVersionCode = old.versionCode,
            candidateUrls = listOf(globalUrl, primaryUrl),
            fetcher = { url, etag ->
                assertEquals(if (url == globalUrl) "old-etag" else "new-etag", etag)
                UpdateChecker.ManifestFetchResult.NotModified
            },
            parser = parser,
            logger = {},
        )
        assertEquals(UpdateCheck.Available(sampleInfo), cached)
    }

    @Test
    fun legacyEtagWithoutManifestRequiresFullFetch() = runBlocking {
        val prefs = FakeSharedPreferences()
        prefs.edit().putString(UpdateChecker.etagPrefKey(primaryUrl), "legacy").apply()
        val result = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = UpdateChecker.CHECK_INTERVAL_MS,
            force = false,
            installedVersionCode = sampleInfo.versionCode,
            candidateUrls = listOf(primaryUrl),
            fetcher = { _, etag ->
                assertNull(etag)
                UpdateChecker.ManifestFetchResult.NotModified
            },
            parser = { sampleInfo },
            logger = {},
        )
        assertEquals(UpdateCheck.Failed, result)
        assertEquals(0L, prefs.getLong("lastCheck", 0L))
    }

    private suspend fun seedManifest(
        prefs: SharedPreferences,
        url: String,
        body: String,
        etag: String,
        info: UpdateInfo,
    ) {
        UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = 1L,
            force = true,
            installedVersionCode = info.versionCode,
            candidateUrls = listOf(url),
            fetcher = { _, _ -> UpdateChecker.ManifestFetchResult.Ok(body, etag) },
            parser = { if (it == body) info else null },
            logger = {},
        )
    }

    @Test
    fun manualForceCheckBypassesIfNoneMatchSoDismissedUpdateIsReoffered() = runBlocking {
        val prefs = FakeSharedPreferences()
        prefs.edit()
            .putLong("lastCheck", 5_000_000L)
            .putString(UpdateChecker.etagPrefKey(globalUrl), "\"cached-etag\"")
            .putString(UpdateChecker.etagPrefKey(primaryUrl), "\"primary-cached-etag\"")
            .apply()

        val seenEtags = Collections.synchronizedList(mutableListOf<String?>())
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
        assertTrue(seenEtags.isNotEmpty())
        assertTrue(seenEtags.all { it == null })
    }

    @Test
    fun failsOverWhenPrimaryReturnsSpaHtmlOrHttpError() = runBlocking {
        val prefs = FakeSharedPreferences()
        val seenUrls = ConcurrentHashMap.newKeySet<String>()

        // Case 1: primary returns 200 OK with SPA HTML (parser rejects -> null).
        val primaryReturnedHtml = CompletableDeferred<Unit>()
        val res1 = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = 3_000_000L,
            force = true,
            installedVersionCode = 24L,
            candidateUrls = listOf(primaryUrl, globalUrl),
            fetcher = { url, _ ->
                seenUrls += url
                if (url == primaryUrl) {
                    primaryReturnedHtml.complete(Unit)
                    UpdateChecker.ManifestFetchResult.Ok("<!doctype html><html></html>", "\"spa\"")
                } else {
                    primaryReturnedHtml.await()
                    UpdateChecker.ManifestFetchResult.Ok("valid-json", "\"gh-ok\"")
                }
            },
            parser = { body -> if (body == "valid-json") sampleInfo else null },
            logger = {},
        )

        assertEquals(UpdateCheck.Available(sampleInfo), res1)
        assertEquals(setOf(primaryUrl, globalUrl), seenUrls)
        assertNull(prefs.getString(UpdateChecker.etagPrefKey(primaryUrl), null))
        assertEquals("\"gh-ok\"", prefs.getString(UpdateChecker.etagPrefKey(globalUrl), null))

        // Case 2: primary returns HTTP 502, fallback returns current version -> UpToDate.
        seenUrls.clear()
        val primaryReturned502 = CompletableDeferred<Unit>()
        val res2 = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = 4_000_000L,
            force = true,
            installedVersionCode = 25L,
            candidateUrls = listOf(primaryUrl, globalUrl),
            fetcher = { url, _ ->
                seenUrls += url
                if (url == primaryUrl) {
                    primaryReturned502.complete(Unit)
                    UpdateChecker.ManifestFetchResult.HttpError(502)
                } else {
                    primaryReturned502.await()
                    UpdateChecker.ManifestFetchResult.Ok("valid-json", null)
                }
            },
            parser = { sampleInfo },
            logger = {},
        )

        assertEquals(UpdateCheck.UpToDate, res2)
        assertEquals(setOf(primaryUrl, globalUrl), seenUrls)
        // Blank/null response ETag clears the cached ETag for that URL.
        assertNull(prefs.getString(UpdateChecker.etagPrefKey(globalUrl), null))
    }

    @Test
    fun respectsDailyThrottleUnlessForcedAndReturnsFailedWhenAllFail() = runBlocking {
        val prefs = FakeSharedPreferences()
        val now = 10_000_000L
        prefs.edit().putLong("lastCheck", now - 1_000L).apply()

        val fetchCount = AtomicInteger(0)
        val throttled = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = now,
            force = false,
            installedVersionCode = 24L,
            candidateUrls = listOf(primaryUrl, globalUrl),
            fetcher = { _, _ ->
                fetchCount.incrementAndGet()
                UpdateChecker.ManifestFetchResult.HttpError(500)
            },
            parser = { sampleInfo },
            logger = {},
        )
        assertEquals(UpdateCheck.UpToDate, throttled)
        assertEquals(0, fetchCount.get())

        val failed = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = now,
            force = true,
            installedVersionCode = 24L,
            candidateUrls = listOf(primaryUrl, globalUrl),
            fetcher = { _, _ ->
                fetchCount.incrementAndGet()
                UpdateChecker.ManifestFetchResult.HttpError(503)
            },
            parser = { sampleInfo },
            logger = {},
        )
        assertEquals(UpdateCheck.Failed, failed)
        assertEquals(2, fetchCount.get())
        // Failed check must not advance lastCheck timestamp.
        assertEquals(now - 1_000L, prefs.getLong("lastCheck", 0L))
    }

    @Test
    fun slowOrHangingPrimaryIsBeatenImmediatelyByFastSecondaryAndCancelled() = runBlocking {
        val prefs = FakeSharedPreferences()
        prefs.edit()
            .putString(UpdateChecker.etagPrefKey(primaryUrl), "\"primary-existing\"")
            .apply()

        val primaryEntered = CompletableDeferred<Unit>()
        val primaryCancelled = CompletableDeferred<Boolean>()
        val now = UpdateChecker.CHECK_INTERVAL_MS + 5_000L
        val startMs = System.nanoTime() / 1_000_000L

        val result = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = now,
            force = false,
            installedVersionCode = 24L,
            candidateUrls = listOf(primaryUrl, globalUrl),
            fetcher = { url, _ ->
                if (url == primaryUrl) {
                    suspendCancellableCoroutine { cont ->
                        cont.invokeOnCancellation {
                            primaryCancelled.complete(true)
                        }
                        primaryEntered.complete(Unit)
                    }
                } else {
                    primaryEntered.await()
                    UpdateChecker.ManifestFetchResult.Ok(
                        body = "fast-secondary",
                        etag = "\"gh-fast\"",
                    )
                }
            },
            parser = { body -> if (body == "fast-secondary") sampleInfo else null },
            logger = {},
        )

        val elapsedMs = System.nanoTime() / 1_000_000L - startMs
        assertEquals(UpdateCheck.Available(sampleInfo), result)
        assertTrue("Expected losing primary to be cancelled promptly", withTimeout(2_000L) { primaryCancelled.await() })
        assertTrue("Expected race to return immediately (<2000ms), took ${elapsedMs}ms", elapsedMs < 2_000L)
        assertEquals(now, prefs.getLong("lastCheck", 0L))
        // Only the winning URL's ETag is persisted; losing primary's ETag is untouched.
        assertEquals("\"gh-fast\"", prefs.getString(UpdateChecker.etagPrefKey(globalUrl), null))
        assertEquals("\"primary-existing\"", prefs.getString(UpdateChecker.etagPrefKey(primaryUrl), null))
    }

    @Test
    fun fastFailingPrimaryDoesNotAbortRaceAndValidSecondaryWins() = runBlocking {
        val prefs = FakeSharedPreferences()
        val primaryFailed = CompletableDeferred<Unit>()
        val now = UpdateChecker.CHECK_INTERVAL_MS + 6_000L

        val result = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = now,
            force = false,
            installedVersionCode = 24L,
            candidateUrls = listOf(primaryUrl, globalUrl),
            fetcher = { url, _ ->
                if (url == primaryUrl) {
                    primaryFailed.complete(Unit)
                    throw IOException("connection reset")
                } else {
                    primaryFailed.await()
                    UpdateChecker.ManifestFetchResult.Ok("valid-secondary", "\"gh-v3\"")
                }
            },
            parser = { body -> if (body == "valid-secondary") sampleInfo else null },
            logger = {},
        )

        assertEquals(UpdateCheck.Available(sampleInfo), result)
        assertEquals(now, prefs.getLong("lastCheck", 0L))
        assertEquals("\"gh-v3\"", prefs.getString(UpdateChecker.etagPrefKey(globalUrl), null))
        assertNull(prefs.getString(UpdateChecker.etagPrefKey(primaryUrl), null))
    }

    @Test
    fun winningRaceDisconnectsStalledHttpConnectionPromptly() = runBlocking {
        val prefs = FakeSharedPreferences()
        val connDisconnected = CountDownLatch(1)
        val primaryReading = CompletableDeferred<Unit>()
        val stalledConn = object : HttpURLConnection(URL(primaryUrl)) {
            override fun connect() {}
            override fun disconnect() {
                connDisconnected.countDown()
            }
            override fun usingProxy(): Boolean = false
            override fun getContentLengthLong(): Long = -1L
            override fun getInputStream(): InputStream = object : InputStream() {
                override fun read(): Int {
                    primaryReading.complete(Unit)
                    connDisconnected.await(5, TimeUnit.SECONDS)
                    throw IOException("disconnected")
                }
                override fun read(b: ByteArray, off: Int, len: Int): Int {
                    primaryReading.complete(Unit)
                    connDisconnected.await(5, TimeUnit.SECONDS)
                    throw IOException("disconnected")
                }
            }
        }

        val startMs = System.nanoTime() / 1_000_000L
        val result = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = UpdateChecker.CHECK_INTERVAL_MS + 7_000L,
            force = true,
            installedVersionCode = 24L,
            candidateUrls = listOf(primaryUrl, globalUrl),
            fetcher = { url, _ ->
                if (url == primaryUrl) {
                    val body = UpdateChecker.readCappedCancellable(stalledConn, 64 * 1024)
                    if (body == null) {
                        UpdateChecker.ManifestFetchResult.Invalid
                    } else {
                        UpdateChecker.ManifestFetchResult.Ok(body, "\"stalled\"")
                    }
                } else {
                    primaryReading.await()
                    UpdateChecker.ManifestFetchResult.Ok("fast-ok", "\"gh-ok\"")
                }
            },
            parser = { body -> if (body == "fast-ok") sampleInfo else null },
            logger = {},
        )

        val elapsedMs = System.nanoTime() / 1_000_000L - startMs
        assertEquals(UpdateCheck.Available(sampleInfo), result)
        assertTrue(
            "Expected stalled HttpURLConnection.disconnect() on race loss",
            connDisconnected.await(2, TimeUnit.SECONDS),
        )
        assertTrue("Expected prompt unblock (<2000ms), took ${elapsedMs}ms", elapsedMs < 2_000L)
    }

    @Test
    fun rethrowsCancellationExceptionImmediately() = runBlocking {
        val prefs = FakeSharedPreferences()
        val attempts = AtomicInteger(0)
        try {
            UpdateChecker.checkWithCandidates(
                prefs = prefs,
                nowMs = 5_000_000L,
                force = true,
                installedVersionCode = 24L,
                candidateUrls = listOf(primaryUrl, globalUrl),
                fetcher = { _, _ ->
                    attempts.incrementAndGet()
                    throw CancellationException("caller cancelled")
                },
                parser = { sampleInfo },
                logger = {},
            )
            fail("Expected CancellationException to propagate")
        } catch (_: CancellationException) {
            assertTrue("Expected 1..2 concurrent attempts, got ${attempts.get()}", attempts.get() in 1..2)
        }
    }

    @Test
    fun externalParentCancellationPropagatesAndCancelsAllInFlightCandidates() = runBlocking {
        val prefs = FakeSharedPreferences()
        val enteredCount = AtomicInteger(0)
        val bothEntered = CompletableDeferred<Unit>()
        val cancelledCount = AtomicInteger(0)
        val bothCancelled = CompletableDeferred<Unit>()

        val job = async(Dispatchers.IO) {
            UpdateChecker.checkWithCandidates(
                prefs = prefs,
                nowMs = 6_000_000L,
                force = true,
                installedVersionCode = 24L,
                candidateUrls = listOf(primaryUrl, globalUrl),
                fetcher = { _, _ ->
                    suspendCancellableCoroutine { cont ->
                        cont.invokeOnCancellation {
                            if (cancelledCount.incrementAndGet() == 2) {
                                bothCancelled.complete(Unit)
                            }
                        }
                        if (enteredCount.incrementAndGet() == 2) {
                            bothEntered.complete(Unit)
                        }
                    }
                },
                parser = { sampleInfo },
                logger = {},
            )
        }

        withTimeout(2_000L) { bothEntered.await() }
        job.cancel(CancellationException("caller aborted"))
        try {
            job.await()
            fail("Expected external CancellationException to propagate")
        } catch (_: CancellationException) {
            // Expected
        }
        withTimeout(2_000L) { bothCancelled.await() }
        assertEquals(2, cancelledCount.get())
        assertEquals(0L, prefs.getLong("lastCheck", 0L))
    }

    @Test
    fun singleCandidatePathWorksForOkNotModifiedAndFailed() = runBlocking {
        val prefs = FakeSharedPreferences()
        val now = UpdateChecker.CHECK_INTERVAL_MS + 9_000L

        val ok = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = now,
            force = true,
            installedVersionCode = 24L,
            candidateUrls = listOf(primaryUrl, primaryUrl), // deduplicates to 1
            fetcher = { _, _ -> UpdateChecker.ManifestFetchResult.Ok("valid", "\"single-etag\"") },
            parser = { sampleInfo },
            logger = {},
        )
        assertEquals(UpdateCheck.Available(sampleInfo), ok)
        assertEquals("\"single-etag\"", prefs.getString(UpdateChecker.etagPrefKey(primaryUrl), null))

        val notModified = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = now + UpdateChecker.CHECK_INTERVAL_MS + 1L,
            force = false,
            installedVersionCode = 25L,
            candidateUrls = listOf(primaryUrl),
            fetcher = { _, etag ->
                assertEquals("\"single-etag\"", etag)
                UpdateChecker.ManifestFetchResult.NotModified
            },
            parser = { sampleInfo },
            logger = {},
        )
        assertEquals(UpdateCheck.UpToDate, notModified)

        val failed = UpdateChecker.checkWithCandidates(
            prefs = prefs,
            nowMs = now + UpdateChecker.CHECK_INTERVAL_MS + 2L,
            force = true,
            installedVersionCode = 25L,
            candidateUrls = listOf(primaryUrl),
            fetcher = { _, _ -> UpdateChecker.ManifestFetchResult.HttpError(500) },
            parser = { sampleInfo },
            logger = {},
        )
        assertEquals(UpdateCheck.Failed, failed)
    }
}
