package com.mobiinfer.demo

import android.content.Context
import android.content.pm.ApplicationInfo
import android.os.Build
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import java.util.Locale

/**
 * An update offered by the manifest served from mobiinfer.yiguzhaojin.cn.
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
}

/**
 * Fetches the update manifest and compares its versionCode with ours.
 *
 * The manifest is a small JSON file hosted next to the landing page:
 * https://mobiinfer.yiguzhaojin.cn/update.json
 *
 * Checks are throttled to once a day. The response is cached with ETag, so a
 * repeat check costs one 304. Every failure (offline, 404, malformed JSON) is
 * reported as [UpdateCheck.Failed] and never interrupts the user.
 */
object UpdateChecker {
    private const val TAG = "UpdateChecker"
    private const val PREFS = "updater"
    private const val CHECK_INTERVAL_MS = 24L * 60 * 60 * 1000
    private const val MAX_MANIFEST_BYTES = 64 * 1024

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
            if (!force && now - prefs.getLong("lastCheck", 0L) < CHECK_INTERVAL_MS) {
                // Throttled: report "up to date" so the caller stays silent.
                return@withContext UpdateCheck.UpToDate
            }

            var conn: HttpURLConnection? = null
            try {
                conn = openManifestConnection(manifestUrl(context), prefs.getString("etag", null))
                    ?: return@withContext UpdateCheck.Failed
                val code = conn.responseCode
                if (code == HttpURLConnection.HTTP_NOT_MODIFIED) {
                    prefs.edit().putLong("lastCheck", now).apply()
                    return@withContext UpdateCheck.UpToDate
                }
                if (code != HttpURLConnection.HTTP_OK) {
                    Log.w(TAG, "manifest returned HTTP $code")
                    return@withContext UpdateCheck.Failed
                }

                // Do not let a misconfigured or hostile host stream the whole
                // disk into memory before the JSON parser rejects it.
                val body = readCapped(conn, MAX_MANIFEST_BYTES)
                    ?: return@withContext UpdateCheck.Failed
                val info = parse(context, body) ?: return@withContext UpdateCheck.Failed

                prefs.edit()
                    .putLong("lastCheck", now)
                    .putString("etag", conn.getHeaderField("ETag"))
                    .apply()
                if (info.versionCode <= installedVersionCode(context)) {
                    UpdateCheck.UpToDate
                } else {
                    UpdateCheck.Available(info)
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                // Offline, DNS failure, TLS error, truncated body: all silent.
                Log.w(TAG, "check failed: ${e.javaClass.simpleName}")
                UpdateCheck.Failed
            } finally {
                conn?.disconnect()
            }
        }

    /** Configured in app/build.gradle.kts via the `updateManifestUrl` property. */
    private fun manifestUrl(context: Context): String =
        context.getString(R.string.update_manifest_url)

    private fun openManifestConnection(startUrl: String, etag: String?): HttpURLConnection? {
        var current = startUrl
        for (hop in 0..ApkMirrorSelector.MAX_REDIRECT_HOPS) {
            if (!ApkMirrorSelector.isSafeHttpsUrl(current)) return null
            val conn = (URL(current).openConnection() as HttpURLConnection).apply {
                connectTimeout = 8000
                readTimeout = 8000
                instanceFollowRedirects = false
                setRequestProperty("Accept", "application/json")
                etag?.let { setRequestProperty("If-None-Match", it) }
            }
            val code = try {
                conn.responseCode
            } catch (e: Throwable) {
                conn.disconnect()
                throw e
            }
            if (ApkMirrorSelector.isRedirectStatus(code)) {
                val location = conn.getHeaderField("Location")
                conn.disconnect()
                val next = ApkMirrorSelector.resolveSafeRedirect(current, location, hop)
                if (next == null) {
                    Log.w(TAG, "blocked unsafe manifest redirect from $current")
                    return null
                }
                current = next
                continue
            }
            return conn
        }
        return null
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
        )
    }.getOrNull()

    private fun pickNotes(context: Context, o: JSONObject): String {
        val notes = o.optJSONObject("notes") ?: return ""
        val chinese = LocaleManager.currentLanguage(context) == LocaleManager.AppLanguage.ZH
        return notes.optString(if (chinese) "zh" else "en").ifBlank { notes.optString("zh") }
    }
}
