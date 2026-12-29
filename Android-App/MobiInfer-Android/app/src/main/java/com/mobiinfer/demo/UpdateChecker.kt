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
)

/** Outcome of one manifest check, so callers can tell "no update" from "offline". */
sealed interface UpdateCheck {
    data object UpToDate : UpdateCheck
    data object Failed : UpdateCheck
    data class Available(val info: UpdateInfo) : UpdateCheck
    data class Installed(val info: UpdateInfo) : UpdateCheck
}

/**
 * Fetches the update manifest by concurrently racing all validated HTTPS
 * manifest sources (primary manifest URL plus the global GitHub Releases
 * manifest) and compares its versionCode with ours.
 *
 * Checks are throttled to once a day. Responses are cached with per-URL ETags,
 * so a repeat check against the winning source costs one 304 and an ETag from
 * one origin is never sent to a different origin. The first source to return a
 * valid parsed manifest or 304 Not Modified wins immediately and cancels slower
 * siblings; failures (offline, timeout, 404, malformed JSON, SPA HTML) never
 * abort the race and [UpdateCheck.Failed] is returned only if every source
 * fails.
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

    private sealed interface AttemptOutcome {
        data class WonNotModified(val url: String) : AttemptOutcome
        data class WonOk(val url: String, val info: UpdateInfo, val etag: String?) : AttemptOutcome
        data class Failed(val url: String) : AttemptOutcome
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
    suspend fun check(
        context: Context,
        force: Boolean = false,
        includeInstalledNotes: Boolean = false,
    ): UpdateCheck =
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
                includeInstalledNotes = includeInstalledNotes,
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
        includeInstalledNotes: Boolean = false,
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

        // Snapshot per-URL ETags before launching concurrent requests so
        // SharedPreferences is never accessed concurrently across race threads.
        val candidateInputs = validatedUrls.map { url ->
            val etagKey = etagPrefKey(url)
            // Skip If-None-Match on manual force checks so a user who previously
            // dismissed an available update ("Later") is not falsely told "Up to date"
            // by a cached 304 Not Modified response.
            val savedEtag = if (force) {
                null
            } else {
                prefs.getString(etagKey, null)?.takeIf { it.isNotBlank() }
            }
            url to savedEtag
        }

        val winner = if (candidateInputs.size == 1) {
            val (url, savedEtag) = candidateInputs[0]
            evaluateCandidate(
                url = url,
                savedEtag = savedEtag,
                fetcher = fetcher,
                parser = parser,
                logger = logger,
            )
        } else {
            raceCandidates(
                candidateInputs = candidateInputs,
                fetcher = fetcher,
                parser = parser,
                logger = logger,
                raceDispatcher = raceDispatcher,
            )
        }

        return when (winner) {
            is AttemptOutcome.WonNotModified -> {
                prefs.edit().putLong(KEY_LAST_CHECK, nowMs).apply()
                UpdateCheck.UpToDate
            }
            is AttemptOutcome.WonOk -> {
                val etagKey = etagPrefKey(winner.url)
                prefs.edit().apply {
                    putLong(KEY_LAST_CHECK, nowMs)
                    remove(KEY_LEGACY_ETAG)
                    val nextEtag = winner.etag?.takeIf { it.isNotBlank() }
                    if (nextEtag != null) {
                        putString(etagKey, nextEtag)
                    } else {
                        remove(etagKey)
                    }
                }.apply()
                when {
                    winner.info.versionCode > installedVersionCode -> UpdateCheck.Available(winner.info)
                    includeInstalledNotes && winner.info.versionCode == installedVersionCode &&
                        winner.info.notes.isNotBlank() -> UpdateCheck.Installed(winner.info)
                    else -> UpdateCheck.UpToDate
                }
            }
            is AttemptOutcome.Failed,
            is AttemptOutcome.Cancelled,
            null -> UpdateCheck.Failed
        }
    }

    private suspend fun raceCandidates(
        candidateInputs: List<Pair<String, String?>>,
        fetcher: suspend (url: String, etag: String?) -> ManifestFetchResult,
        parser: (body: String) -> UpdateInfo?,
        logger: (String) -> Unit,
        raceDispatcher: CoroutineDispatcher,
    ): AttemptOutcome? = coroutineScope {
        val outcomes = Channel<AttemptOutcome>(capacity = candidateInputs.size)
        val jobs = candidateInputs.map { (url, savedEtag) ->
            launch(raceDispatcher) {
                val outcome = try {
                    evaluateCandidate(
                        url = url,
                        savedEtag = savedEtag,
                        fetcher = fetcher,
                        parser = parser,
                        logger = logger,
                    )
                } catch (e: CancellationException) {
                    outcomes.trySend(AttemptOutcome.Cancelled(e))
                    throw e
                }
                outcomes.trySend(outcome)
            }
        }

        var winningOutcome: AttemptOutcome? = null
        var firstCancellation: CancellationException? = null
        try {
            var remaining = jobs.size
            while (remaining > 0) {
                when (val outcome = outcomes.receive()) {
                    is AttemptOutcome.WonNotModified,
                    is AttemptOutcome.WonOk -> {
                        winningOutcome = outcome
                        break
                    }
                    is AttemptOutcome.Failed -> {
                        remaining--
                    }
                    is AttemptOutcome.Cancelled -> {
                        firstCancellation = outcome.cause
                        break
                    }
                }
            }
        } finally {
            jobs.forEach { it.cancel() }
            outcomes.close()
        }

        currentCoroutineContext().ensureActive()
        if (winningOutcome == null && firstCancellation != null) {
            throw firstCancellation
        }
        winningOutcome
    }

    private suspend fun evaluateCandidate(
        url: String,
        savedEtag: String?,
        fetcher: suspend (url: String, etag: String?) -> ManifestFetchResult,
        parser: (body: String) -> UpdateInfo?,
        logger: (String) -> Unit,
    ): AttemptOutcome {
        currentCoroutineContext().ensureActive()
        val result = try {
            fetcher(url, savedEtag)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            // Offline, DNS failure, TLS error, truncated body: let sibling sources win.
            logger("check failed for $url: ${e.javaClass.simpleName}")
            return AttemptOutcome.Failed(url)
        }

        return when (result) {
            ManifestFetchResult.NotModified -> AttemptOutcome.WonNotModified(url)
            is ManifestFetchResult.Ok -> {
                val info = parser(result.body)
                if (info == null) {
                    logger("manifest parse failed for $url")
                    AttemptOutcome.Failed(url)
                } else {
                    AttemptOutcome.WonOk(
                        url = url,
                        info = info,
                        etag = result.etag,
                    )
                }
            }
            is ManifestFetchResult.HttpError -> {
                logger("manifest returned HTTP ${result.code} for $url")
                AttemptOutcome.Failed(url)
            }
            ManifestFetchResult.Invalid -> {
                logger("manifest response invalid for $url")
                AttemptOutcome.Failed(url)
            }
        }
    }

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
        val response = JSONObject(body)
        // GitCode's public contents API wraps the JSON file in base64.
        val root = if (response.optString("encoding") == "base64" &&
            response.optString("path") == "update.json"
        ) {
            val bytes = android.util.Base64.decode(response.getString("content"), android.util.Base64.DEFAULT)
            JSONObject(bytes.toString(Charsets.UTF_8))
        } else {
            response
        }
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
            notes = pickChannelNotes(o, root, LocaleManager.currentLanguage(context)),
            minSupportedVersionCode = o.optLong("minSupportedVersionCode", 0L),
        )
    }.getOrNull()

    internal fun pickChannelNotes(
        channel: JSONObject,
        root: JSONObject,
        language: LocaleManager.AppLanguage,
    ): String = pickNotes(channel, language).ifBlank {
        if (channel === root) "" else pickNotes(root, language)
    }

    private fun pickNotes(channel: JSONObject, language: LocaleManager.AppLanguage): String {
        val notes = channel.optJSONObject("notes") ?: return ""
        val zh = if (notes.isNull("zh")) null else notes.optString("zh")
        val en = if (notes.isNull("en")) null else notes.optString("en")
        val de = if (notes.isNull("de")) null else notes.optString("de")
        return pickNotesText(
            zhNotes = zh,
            enNotes = en,
            deNotes = de,
            language = language,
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
