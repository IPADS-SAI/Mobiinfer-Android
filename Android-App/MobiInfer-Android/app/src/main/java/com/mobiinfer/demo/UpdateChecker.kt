package com.mobiinfer.demo

import android.content.Context
import android.content.SharedPreferences
import android.content.pm.ApplicationInfo
import android.os.Build
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withTimeoutOrNull
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.Locale
import java.util.TimeZone
import kotlin.coroutines.EmptyCoroutineContext
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

/**
 * Optional binary delta patch entry inside `update.json` (both release and
 * debug channels). Clients matching [fromVersionCode] and [fromSha256] on
 * their installed `base.apk` can download the small patch and reconstruct
 * the full signed APK locally, falling back to full [UpdateInfo.apkUrls] on
 * any mismatch or error.
 */
data class UpdatePatchInfo(
    val fromVersionCode: Long,
    val fromSha256: String,
    val patchSha256: String,
    val patchSizeBytes: Long,
    val patchUrls: List<String>,
)

/**
 * An update offered by the OTA manifest.
 *
 * [apkUrls] is ordered: the first reachable mirror whose bytes match [sha256]
 * and whose signature matches the installed app wins.
 */
data class UpdateInfo(
    val versionCode: Long,
    val versionName: String,
    val sha256: String,
    val sizeBytes: Long,
    val apkUrls: List<String>,
    val notes: String,
    val minSupportedVersionCode: Long,
    val patches: List<UpdatePatchInfo> = emptyList(),
)

/** Outcome of one manifest check, so callers can tell "no update" from "offline". */
sealed interface UpdateCheck {
    data object UpToDate : UpdateCheck
    data object Failed : UpdateCheck
    data class Available(val info: UpdateInfo) : UpdateCheck
}

/**
 * Checks the validated HTTPS manifest mirrors concurrently. A source that offers
 * an update can finish the check early. To report up to date, every pending
 * source must finish and at least one must supply a valid manifest.
 *
 * A validated manifest body and its ETag are stored together per URL. On a 304
 * the body is parsed with the current locale and compared with the installed version.
 */
object UpdateChecker {
    private const val TAG = "UpdateChecker"
    private const val PREFS = "updater"
    private const val KEY_LAST_CHECK = "lastCheck"
    private const val KEY_LEGACY_ETAG = "etag"
    internal const val CHECK_INTERVAL_MS = 24L * 60 * 60 * 1000
    private const val MAX_MANIFEST_BYTES = 64 * 1024
    private const val MANIFEST_CONNECT_TIMEOUT_MS = 6_000
    private const val MANIFEST_READ_TIMEOUT_MS = 6_000

    internal sealed interface ManifestFetchResult {
        data object NotModified : ManifestFetchResult
        data class Ok(val body: String, val etag: String?) : ManifestFetchResult
        data class HttpError(val code: Int) : ManifestFetchResult
        data object Invalid : ManifestFetchResult
    }

    private data class Candidate(val url: String, val etag: String?, val cachedInfo: UpdateInfo?)

    private sealed interface AttemptOutcome {
        data class Resolved(
            val url: String,
            val info: UpdateInfo,
            val response: ManifestFetchResult.Ok? = null,
        ) : AttemptOutcome
        data object Failed : AttemptOutcome
        data class Cancelled(val cause: CancellationException) : AttemptOutcome
    }

    /** versionCode of the installed package; 0 if the lookup fails. */
    fun installedVersionCode(context: Context): Long = runCatching {
        val info = context.packageManager.getPackageInfo(context.packageName, 0)
        if (Build.VERSION.SDK_INT >= 28) {
            info.longVersionCode
        } else {
            @Suppress("DEPRECATION")
            info.versionCode.toLong()
        }
    }.getOrDefault(0L)

    fun installedVersionName(context: Context): String = runCatching {
        context.packageManager.getPackageInfo(context.packageName, 0).versionName.orEmpty()
    }.getOrDefault("")

    /**
     * @param force skip the daily throttle (manual "check for updates").
     */
    suspend fun check(context: Context, force: Boolean = false): UpdateCheck =
        withContext(Dispatchers.IO) {
            val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            val now = System.currentTimeMillis()
            val preferGlobal = !ApkMirrorSelector.isLikelyChinaLocaleOrTimezone(
                languageTag = LocaleManager.currentLanguage(context).tag,
                timeZoneId = TimeZone.getDefault().id,
            )
            val candidates = ApkMirrorSelector.orderManifestUrls(
                primaryUrl = manifestUrl(context),
                fallbackUrls = listOf(ApkMirrorSelector.GLOBAL_MANIFEST_URL),
                preferGlobal = preferGlobal,
            )
            checkWithCandidates(
                prefs = prefs,
                nowMs = now,
                force = force,
                installedVersionCode = installedVersionCode(context),
                candidateUrls = candidates,
                fetcher = { url, etag -> fetchManifest(url, etag) },
                parser = { body -> parse(context, body) },
            )
        }

    internal suspend fun checkWithCandidates(
        prefs: SharedPreferences,
        nowMs: Long,
        force: Boolean,
        installedVersionCode: Long,
        candidateUrls: List<String>,
        fetcher: suspend (url: String, etag: String?) -> ManifestFetchResult,
        parser: (body: String) -> UpdateInfo?,
        logger: (String) -> Unit = { Log.w(TAG, it) },
        raceDispatcher: CoroutineDispatcher = Dispatchers.IO,
    ): UpdateCheck {
        currentCoroutineContext().ensureActive()
        if (!force && nowMs - prefs.getLong(KEY_LAST_CHECK, 0L) < CHECK_INTERVAL_MS) {
            // Throttled: report "up to date" so the caller stays silent.
            return UpdateCheck.UpToDate
        }
        val validatedUrls = ApkMirrorSelector.normalizeMirrorUrls(candidateUrls)
        if (validatedUrls.isEmpty()) {
            return UpdateCheck.Failed
        }

        // Take a single snapshot so another check cannot change the pairing between
        // these reads. Legacy ETags without a validated body require a full fetch.
        val cached = prefs.all
        val candidates = validatedUrls.map { url ->
            val etagKey = etagPrefKey(url)
            val etag = (cached[etagKey] as? String)?.takeIf { it.isNotBlank() && !force }
            val cachedInfo = etag?.let { (cached[manifestPrefKey(url)] as? String)?.let(parser) }
            Candidate(url, etag.takeIf { cachedInfo != null }, cachedInfo)
        }

        val resolved = if (candidates.size == 1) {
            listOfNotNull(evaluateCandidate(candidates.single(), fetcher, parser, logger) as? AttemptOutcome.Resolved)
        } else {
            raceCandidates(candidates, installedVersionCode, fetcher, parser, logger, raceDispatcher)
        }
        if (resolved.isEmpty()) return UpdateCheck.Failed
        currentCoroutineContext().ensureActive()

        prefs.edit().apply {
            putLong(KEY_LAST_CHECK, nowMs)
            remove(KEY_LEGACY_ETAG)
            for (attempt in resolved) {
                val response = attempt.response ?: continue
                val etagKey = etagPrefKey(attempt.url)
                val bodyKey = manifestPrefKey(attempt.url)
                val etag = response.etag?.takeUnless(String::isBlank)
                if (etag == null) {
                    remove(etagKey)
                    remove(bodyKey)
                } else {
                    putString(etagKey, etag)
                    putString(bodyKey, response.body)
                }
            }
        }.apply()
        val info = resolved.maxBy { it.info.versionCode }.info
        return if (info.versionCode > installedVersionCode) UpdateCheck.Available(info) else UpdateCheck.UpToDate
    }

    private suspend fun raceCandidates(
        candidates: List<Candidate>,
        installedVersionCode: Long,
        fetcher: suspend (url: String, etag: String?) -> ManifestFetchResult,
        parser: (body: String) -> UpdateInfo?,
        logger: (String) -> Unit,
        raceDispatcher: CoroutineDispatcher,
    ): List<AttemptOutcome.Resolved> = coroutineScope {
        val outcomes = Channel<AttemptOutcome>(capacity = candidates.size)
        val jobs = candidates.map { candidate ->
            launch(raceDispatcher) {
                val outcome = try {
                    evaluateCandidate(candidate, fetcher, parser, logger)
                } catch (e: CancellationException) {
                    outcomes.trySend(AttemptOutcome.Cancelled(e))
                    throw e
                }
                outcomes.trySend(outcome)
            }
        }

        val resolved = mutableListOf<AttemptOutcome.Resolved>()
        var remaining = candidates.size
        suspend fun receive(): Boolean {
            remaining--
            return when (val outcome = outcomes.receive()) {
                is AttemptOutcome.Resolved -> {
                    resolved.add(outcome)
                    outcome.info.versionCode > installedVersionCode
                }
                AttemptOutcome.Failed -> false
                is AttemptOutcome.Cancelled -> throw outcome.cause
            }
        }
        try {
            while (remaining > 0) {
                if (receive()) {
                    // A peer may already be returning a more recent manifest.
                    withTimeoutOrNull(200L) {
                        while (remaining > 0) receive()
                    }
                    break
                }
            }
        } finally {
            jobs.forEach { it.cancel() }
            outcomes.close()
        }
        resolved
    }

    private suspend fun evaluateCandidate(
        candidate: Candidate,
        fetcher: suspend (url: String, etag: String?) -> ManifestFetchResult,
        parser: (body: String) -> UpdateInfo?,
        logger: (String) -> Unit,
    ): AttemptOutcome {
        currentCoroutineContext().ensureActive()
        val url = candidate.url
        val result = try {
            fetcher(url, candidate.etag)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            logger("check failed for $url: ${e.javaClass.simpleName}")
            return AttemptOutcome.Failed
        }

        return when (result) {
            ManifestFetchResult.NotModified -> {
                val info = candidate.cachedInfo
                if (info == null) {
                    logger("manifest returned HTTP 304 without a cached body for $url")
                    AttemptOutcome.Failed
                } else {
                    AttemptOutcome.Resolved(url, info)
                }
            }
            is ManifestFetchResult.Ok -> {
                val info = parser(result.body)
                if (info == null) {
                    logger("manifest parse failed for $url")
                    AttemptOutcome.Failed
                } else {
                    AttemptOutcome.Resolved(url, info, result)
                }
            }
            is ManifestFetchResult.HttpError -> {
                logger("manifest returned HTTP ${result.code} for $url")
                AttemptOutcome.Failed
            }
            ManifestFetchResult.Invalid -> {
                logger("manifest response invalid for $url")
                AttemptOutcome.Failed
            }
        }
    }

    private fun manifestPrefKey(url: String): String = "manifest_${etagPrefKey(url)}"

    /**
     * Scopes cached ETag storage to the exact manifest URL so an ETag from one
     * origin is never sent to a different failover host.
     */
    internal fun etagPrefKey(url: String): String {
        val digest = MessageDigest.getInstance("SHA-256")
            .digest(url.trim().toByteArray(Charsets.UTF_8))
        val prefix = digest.take(12).joinToString("") { "%02x".format(it.toInt() and 0xff) }
        return "etag_$prefix"
    }

    /** Configured in app/build.gradle.kts via the `updateManifestUrl` property. */
    private fun manifestUrl(context: Context): String =
        context.getString(R.string.update_manifest_url)

    private suspend fun fetchManifest(url: String, etag: String?): ManifestFetchResult {
        val opened = openManifestConnection(url, etag) ?: return ManifestFetchResult.Invalid
        val (conn, code) = opened
        try {
            if (code == HttpURLConnection.HTTP_NOT_MODIFIED) {
                return if (!etag.isNullOrBlank()) {
                    ManifestFetchResult.NotModified
                } else {
                    ManifestFetchResult.HttpError(code)
                }
            }
            if (code != HttpURLConnection.HTTP_OK) {
                return ManifestFetchResult.HttpError(code)
            }
            val responseEtag = conn.getHeaderField("ETag")
            // Do not let a misconfigured or hostile host stream the whole
            // disk into memory before the JSON parser rejects it.
            val body = readCappedCancellable(conn, MAX_MANIFEST_BYTES)
                ?: return ManifestFetchResult.Invalid
            return ManifestFetchResult.Ok(
                body = body,
                etag = responseEtag,
            )
        } finally {
            disconnectQuietly(conn)
        }
    }

    private suspend fun openManifestConnection(startUrl: String, etag: String?): Pair<HttpURLConnection, Int>? {
        var current = startUrl
        for (hop in 0..ApkMirrorSelector.MAX_REDIRECT_HOPS) {
            currentCoroutineContext().ensureActive()
            if (!ApkMirrorSelector.isSafeHttpsUrl(current)) return null
            val conn = (URL(current).openConnection() as HttpURLConnection).apply {
                connectTimeout = MANIFEST_CONNECT_TIMEOUT_MS
                readTimeout = MANIFEST_READ_TIMEOUT_MS
                instanceFollowRedirects = false
                setRequestProperty("Accept", "application/json")
                etag?.let { setRequestProperty("If-None-Match", it) }
            }
            val code = try {
                ApkUpdater.awaitResponseCode(conn)
            } catch (e: Throwable) {
                disconnectQuietly(conn)
                throw e
            }
            if (ApkMirrorSelector.isRedirectStatus(code)) {
                val location = conn.getHeaderField("Location")
                disconnectQuietly(conn)
                val next = ApkMirrorSelector.resolveSafeRedirect(current, location, hop)
                if (next == null) {
                    Log.w(TAG, "blocked unsafe manifest redirect from $current")
                    return null
                }
                current = next
                continue
            }
            return conn to code
        }
        return null
    }

    /**
     * Reads a capped manifest response body in a cancellation-responsive manner:
     * when a faster sibling wins the race or the caller cancels, immediately
     * schedules [HttpURLConnection.disconnect] on [Dispatchers.IO] and aborts
     * without waiting for a stalled socket read.
     */
    internal suspend fun readCappedCancellable(conn: HttpURLConnection, cap: Int): String? =
        suspendCancellableCoroutine { cont ->
            cont.invokeOnCancellation {
                Dispatchers.IO.dispatch(EmptyCoroutineContext) {
                    disconnectQuietly(conn)
                }
            }
            Dispatchers.IO.dispatch(EmptyCoroutineContext) {
                try {
                    val body = readCapped(conn, cap)
                    if (cont.isActive) {
                        cont.resume(body)
                    } else {
                        disconnectQuietly(conn)
                    }
                } catch (t: Throwable) {
                    if (cont.isActive) {
                        cont.resumeWithException(t)
                    } else {
                        disconnectQuietly(conn)
                    }
                }
            }
        }

    private fun disconnectQuietly(conn: HttpURLConnection) {
        try {
            conn.disconnect()
        } catch (_: Exception) {
        }
    }

    private fun readCapped(conn: HttpURLConnection, cap: Int): String? {
        if (conn.contentLengthLong > cap) {
            Log.w(TAG, "manifest larger than $cap bytes")
            return null
        }
        val body = StringBuilder()
        conn.inputStream.bufferedReader().use { reader ->
            val buffer = CharArray(4096)
            while (true) {
                val n = reader.read(buffer)
                if (n < 0) break
                if (body.length + n > cap) {
                    Log.w(TAG, "manifest larger than $cap bytes")
                    return null
                }
                body.append(buffer, 0, n)
            }
        }
        return body.toString()
    }

    /**
     * The landing page is a SPA: unknown paths return index.html with a 200.
     * Anything that is not the expected JSON shape is treated as "no manifest".
     */
    private fun parse(context: Context, body: String): UpdateInfo? = runCatching {
        val root = JSONObject(body)
        // Debug builds ship from their own channel; the signature check would
        // reject a release APK anyway, so pick the block instead of downloading
        // 30 MB that can never install.
        val debugBuild = (context.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0
        val o = if (debugBuild) root.optJSONObject("debug") ?: root else root
        val rawUrlArray = o.optJSONArray("apkUrls") ?: o.optJSONArray("apk_urls")
        val rawUrls = rawUrlArray
            ?.let { array -> List(array.length()) { array.optString(it) } }
            .orEmpty()
        val singleUrl = o.optString("apkUrl").ifBlank { o.optString("apk_url") }
        val urls = ApkMirrorSelector.normalizeMirrorUrls(rawUrls, singleUrl)
        if (urls.isEmpty()) return null
        val sha256 = o.optString("sha256").ifBlank { o.optString("apk_sha256") }.trim().lowercase(Locale.ROOT)
        if (!ApkMirrorSelector.isValidSha256Hex(sha256)) return null
        UpdateInfo(
            versionCode = o.getLong("versionCode"),
            versionName = o.optString("versionName"),
            sha256 = sha256,
            sizeBytes = o.optLong("sizeBytes", o.optLong("size_bytes", 0L)),
            apkUrls = urls,
            notes = pickNotes(context, o),
            minSupportedVersionCode = o.optLong("minSupportedVersionCode", 0L),
            patches = parsePatches(o),
        )
    }.getOrNull()

    internal fun parsePatches(o: JSONObject): List<UpdatePatchInfo> {
        val arr = o.optJSONArray("patches") ?: return emptyList()
        val list = ArrayList<UpdatePatchInfo>(arr.length())
        for (i in 0 until arr.length()) {
            val item = arr.optJSONObject(i) ?: continue
            val fromCode = item.optLong("fromVersionCode", item.optLong("from_version_code", 0L))
            val fromSha = item.optString("fromSha256").ifBlank { item.optString("from_sha256") }
                .trim().lowercase(Locale.ROOT)
            val patchSha = item.optString("patchSha256").ifBlank { item.optString("patch_sha256") }
                .trim().lowercase(Locale.ROOT)
            val patchSize = item.optLong("patchSizeBytes", item.optLong("patch_size_bytes", 0L))
            val rawPatchUrlArray = item.optJSONArray("patchUrls") ?: item.optJSONArray("patch_urls")
            val rawPatchUrls = rawPatchUrlArray
                ?.let { a -> List(a.length()) { a.optString(it) } }
                .orEmpty()
            val singlePatchUrl = item.optString("patchUrl").ifBlank { item.optString("patch_url") }
            val patchUrls = ApkMirrorSelector.normalizeMirrorUrls(rawPatchUrls, singlePatchUrl)
            if (fromCode <= 0L || patchSize <= 0L || patchUrls.isEmpty()) continue
            if (!ApkMirrorSelector.isValidSha256Hex(fromSha) || !ApkMirrorSelector.isValidSha256Hex(patchSha)) continue
            list.add(
                UpdatePatchInfo(
                    fromVersionCode = fromCode,
                    fromSha256 = fromSha,
                    patchSha256 = patchSha,
                    patchSizeBytes = patchSize,
                    patchUrls = patchUrls,
                ),
            )
        }
        return list
    }

    private fun pickNotes(context: Context, o: JSONObject): String {
        val notes = o.optJSONObject("notes") ?: return ""
        val zh = if (notes.isNull("zh")) null else notes.optString("zh")
        val en = if (notes.isNull("en")) null else notes.optString("en")
        val de = if (notes.isNull("de")) null else notes.optString("de")
        return pickNotesText(
            zhNotes = zh,
            enNotes = en,
            deNotes = de,
            language = LocaleManager.currentLanguage(context),
        )
    }

    internal fun pickNotesText(
        zhNotes: String?,
        enNotes: String?,
        language: LocaleManager.AppLanguage,
        deNotes: String? = null,
    ): String {
        val zh = zhNotes?.trim().orEmpty()
        val en = enNotes?.trim().orEmpty()
        val de = deNotes?.trim().orEmpty()
        return when (language) {
            LocaleManager.AppLanguage.ZH -> zh.ifEmpty { en }
            LocaleManager.AppLanguage.EN -> en.ifEmpty { zh }
            LocaleManager.AppLanguage.DE -> de.ifEmpty { en }.ifEmpty { zh }
        }
    }
}
