package com.mobiinfer.demo

import java.net.URI
import java.net.URL
import java.util.Locale

/**
 * Result of a lightweight `HEAD` reachability probe against one OTA APK mirror.
 */
data class MirrorProbeResult(
    val url: String,
    val reachable: Boolean,
    val rttMs: Long = Long.MAX_VALUE,
    val httpStatus: Int = -1,
)

/**
 * Pure-Kotlin helper for OTA manifest URL validation, global/regional manifest
 * ordering, multi-mirror failover normalization, probe-based mirror ranking,
 * HTTPS-only redirect verification, and SHA-256 integrity checks.
 *
 * Keeps all security validation logic free of Android framework dependencies so
 * every rule is covered directly by fast JVM unit tests.
 */
object ApkMirrorSelector {

    const val MAX_REDIRECT_HOPS: Int = 5
    const val DEFAULT_APK_SAFETY_MARGIN_BYTES: Long = 32L * 1024L * 1024L // 32 MiB
    const val GLOBAL_MANIFEST_URL: String =
        "https://github.com/IPADS-SAI/Mobiinfer-Android/releases/latest/download/update.json"

    private val SHA256_HEX_REGEX = Regex("^[0-9a-fA-F]{64}$")
    private val CHINA_TIMEZONE_IDS = setOf(
        "asia/shanghai",
        "asia/chongqing",
        "asia/chungking",
        "asia/harbin",
        "asia/urumqi",
        "asia/kashgar",
        "prc",
    )

    /**
     * Returns `true` only when [sha256] is a well-formed 64-character hex digest.
     * Rejects blank, truncated, or malformed manifests before downloading an APK.
     */
    fun isValidSha256Hex(sha256: String?): Boolean {
        if (sha256.isNullOrBlank()) return false
        return SHA256_HEX_REGEX.matches(sha256.trim())
    }

    /**
     * Constant-time-style case-insensitive comparison of two validated SHA-256 hex digests.
     */
    fun matchesSha256(actualHex: String?, expectedHex: String?): Boolean {
        if (!isValidSha256Hex(actualHex) || !isValidSha256Hex(expectedHex)) return false
        val a = actualHex!!.trim().lowercase(Locale.ROOT)
        val b = expectedHex!!.trim().lowercase(Locale.ROOT)
        var diff = 0
        for (i in 0 until 64) {
            diff = diff or (a[i].code xor b[i].code)
        }
        return diff == 0
    }

    /**
     * Validates that [rawUrl] is a strict `https://` URL with a non-empty host
     * and no embedded control characters.
     */
    fun isSafeHttpsUrl(rawUrl: String?): Boolean {
        val trimmed = rawUrl?.trim() ?: return false
        if (trimmed.isEmpty()) return false
        if (trimmed.any { it.code <= 0x1F || it.code == 0x7F }) return false
        return try {
            val uri = URI(trimmed)
            val scheme = uri.scheme?.lowercase(Locale.ROOT) ?: return false
            if (scheme != "https") return false
            if (!uri.rawUserInfo.isNullOrEmpty() || uri.userInfo != null) return false
            val host = uri.host?.trim().orEmpty()
            host.isNotEmpty()
        } catch (_: Exception) {
            false
        }
    }

    /**
     * Filters and deduplicates OTA mirror URLs while preserving priority order
     * (e.g., primary mirror -> fallback mirror), dropping any non-HTTPS or
     * malformed entries.
     */
    fun normalizeMirrorUrls(
        apkUrls: List<String>,
        fallbackSingleUrl: String? = null
    ): List<String> {
        val out = LinkedHashSet<String>()
        for (candidate in apkUrls) {
            val trimmed = candidate.trim()
            if (isSafeHttpsUrl(trimmed)) {
                out += trimmed
            }
        }
        val single = fallbackSingleUrl?.trim()
        if (!single.isNullOrEmpty() && isSafeHttpsUrl(single)) {
            out += single
        }
        return out.toList()
    }

    /**
     * Resolves an HTTP 301/302/303/307/308 `Location` header against [currentUrl]
     * while enforcing a maximum hop limit ([maxHops]) and strictly rejecting any
     * downgrade to `http://` or non-HTTPS schemes.
     *
     * Returns the safe next HTTPS URL, or `null` if the redirect must be rejected.
     */
    fun resolveSafeRedirect(
        currentUrl: String,
        locationHeader: String?,
        hopCount: Int,
        maxHops: Int = MAX_REDIRECT_HOPS
    ): String? {
        if (hopCount >= maxHops) return null
        if (!isSafeHttpsUrl(currentUrl)) return null
        val loc = locationHeader?.trim() ?: return null
        if (loc.isEmpty() || loc.any { it.code <= 0x1F || it.code == 0x7F }) return null
        return try {
            val resolved = URL(URL(currentUrl), loc).toExternalForm()
            if (isSafeHttpsUrl(resolved)) resolved else null
        } catch (_: Exception) {
            null
        }
    }

    fun isRedirectStatus(code: Int): Boolean =
        code == 301 || code == 302 || code == 303 || code == 307 || code == 308

    /**
     * Heuristic for choosing whether to query the domestic primary OTA manifest
     * first (`true`) or the global CDN fallback first (`false`).
     *
     * Returns `true` when the active app language is Chinese (`zh*`) or the
     * device's default timezone is a Mainland China IANA zone.
     */
    fun isLikelyChinaLocaleOrTimezone(
        languageTag: String?,
        timeZoneId: String?,
    ): Boolean {
        val lang = languageTag?.trim()?.lowercase(Locale.ROOT).orEmpty()
        if (lang == "zh" || lang.startsWith("zh-") || lang.startsWith("zh_")) {
            return true
        }
        val tz = timeZoneId?.trim()?.lowercase(Locale.ROOT).orEmpty()
        return tz in CHINA_TIMEZONE_IDS
    }

    /**
     * Orders and validates OTA manifest URLs for seamless dual-source failover.
     *
     * When [preferGlobal] is `true`, [fallbackUrls] (e.g. GitHub Releases CDN)
     * are tried before [primaryUrl]; otherwise [primaryUrl] is tried first.
     * Invalid/non-HTTPS URLs are dropped and duplicates are removed while
     * preserving first-seen priority.
     */
    fun orderManifestUrls(
        primaryUrl: String?,
        fallbackUrls: List<String> = listOf(GLOBAL_MANIFEST_URL),
        preferGlobal: Boolean,
    ): List<String> {
        val ordered = if (preferGlobal) {
            fallbackUrls + listOfNotNull(primaryUrl)
        } else {
            listOfNotNull(primaryUrl) + fallbackUrls
        }
        return normalizeMirrorUrls(ordered)
    }

    /**
     * Returns `true` when an HTTP status from a lightweight `HEAD` probe confirms
     * the mirror is reachable and willing to serve the APK payload.
     */
    fun isReachableProbeStatus(code: Int): Boolean =
        code == 200 || code == 206

    /**
     * Ranks validated HTTPS [mirrors] using concurrent probe outcomes:
     *  1. Reachable mirrors (`reachable == true`, `rttMs >= 0`), sorted by lowest
     *     [MirrorProbeResult.rttMs] ascending (ties preserve original manifest order).
     *  2. All remaining mirrors (failed, timed out, `405 Method Not Allowed`, or
     *     unprobed) preserved in their original manifest order so no fallback is
     *     ever dropped.
     */
    fun rankMirrorsByProbe(
        mirrors: List<String>,
        probeResults: Map<String, MirrorProbeResult>,
    ): List<String> {
        val normalized = normalizeMirrorUrls(mirrors)
        if (normalized.size <= 1 || probeResults.isEmpty()) return normalized

        val reachable = mutableListOf<Pair<String, Long>>()
        val fallback = mutableListOf<String>()
        for (url in normalized) {
            val result = probeResults[url]
            if (result != null && result.reachable && result.rttMs >= 0L) {
                reachable += url to result.rttMs
            } else {
                fallback += url
            }
        }
        val orderedReachable = reachable.sortedBy { it.second }.map { it.first }
        return orderedReachable + fallback
    }
}
