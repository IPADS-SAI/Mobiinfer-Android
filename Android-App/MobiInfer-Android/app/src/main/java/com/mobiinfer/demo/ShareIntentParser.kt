package com.mobiinfer.demo

import android.content.Intent
import android.net.Uri
import android.os.BadParcelableException
import androidx.core.content.IntentCompat
import java.util.Locale

/**
 * Security-hardened parser for incoming Android Share-Sheet (`ACTION_SEND`) intents.
 *
 * Design & security invariants:
 * - Strictly validates `action == Intent.ACTION_SEND` and ignores relaunches from
 *   Recents (`FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY`) or already-consumed intents.
 * - Extracts `EXTRA_STREAM` with [IntentCompat.getParcelableExtra] (API 33+ safe)
 *   inside defensive try/catch blocks so malformed Parcelables never crash the app.
 * - Accepts ONLY `content://` stream URIs with a non-empty external authority,
 *   rejecting `file://` / network / resource schemes, app-private authorities
 *   (e.g. our own `FileProvider`), path traversal (`..`), and control characters.
 * - Never reads or forwards nested `Intent` extras (zero Intent Redirection surface)
 *   and never requests persistable URI permissions for shared streams.
 * - Caps shared plain text length and provides bounded bitmap sampling calculations
 *   to defend against OOM / UI-freeze payloads.
 *
 * All validation and classification rules live in pure-Kotlin helpers so they are
 * exercised directly by fast JVM unit tests.
 */
object ShareIntentParser {

    const val ACTION_SEND = "android.intent.action.SEND"
    const val FLAG_LAUNCHED_FROM_HISTORY = Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY
    const val MAX_SHARED_TEXT_CHARS = 32_000
    const val MAX_IMAGE_BYTES = 20L * 1024L * 1024L
    const val MAX_IMAGE_DIMENSION = 4096
    const val MAX_IMAGE_PIXELS = 16_777_216L // 4096 x 4096

    internal const val EXTRA_SHARE_CONSUMED = "com.mobiinfer.demo.internal.SHARE_CONSUMED"
    private const val MAX_PERCENT_DECODE_PASSES = 3

    private val SUPPORTED_DOCUMENT_MIMES = setOf(
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/json",
        "application/xml",
        "application/javascript",
        "application/x-javascript",
        "application/yaml",
        "application/x-yaml",
        "application/toml"
    )

    private val SUPPORTED_IMAGE_EXTENSIONS = setOf(
        "jpg", "jpeg", "png", "webp", "bmp", "gif", "heic", "heif"
    )

    enum class RejectionReason {
        UNSAFE_URI_SCHEME,
        APP_PRIVATE_URI,
        UNSUPPORTED_TYPE,
        EMPTY_PAYLOAD,
        MALFORMED_INTENT
    }

    sealed class ShareResult {
        /** Not a share intent, or launched from history / already consumed. */
        data object Ignored : ShareResult()

        data class Document(
            val uriString: String,
            val mimeType: String?
        ) : ShareResult()

        data class Image(
            val uriString: String,
            val mimeType: String?
        ) : ShareResult()

        data class PlainText(
            val text: String,
            val wasTruncated: Boolean
        ) : ShareResult()

        data class Rejected(val reason: RejectionReason) : ShareResult()
    }

    /**
     * In-memory snapshot extracted synchronously from an Android [Intent] without
     * performing any ContentProvider IPC.
     */
    data class RawShareSnapshot(
        val action: String?,
        val flags: Int,
        val alreadyConsumed: Boolean,
        val mimeType: String?,
        val streamUri: Uri?,
        val sharedText: String?,
        val malformed: Boolean = false
    ) {
        val needsProviderMetadataLookup: Boolean
            get() {
                if (streamUri == null) return false
                val norm = normalizeMime(mimeType)
                return norm.isEmpty() || norm == "*/*" || norm == "application/octet-stream"
            }
    }

    /**
     * Reads only the allowlisted fields (`action`, `flags`, `type`, `EXTRA_STREAM`
     * or first `ClipData` URI, and `EXTRA_TEXT`) from [intent] inside defensive
     * try/catch guards. Returns `null` when the intent is not a share action, was
     * launched from Recents, or has already been consumed.
     */
    fun extractRawSnapshot(intent: Intent?): RawShareSnapshot? {
        if (intent == null) return null
        val action = try {
            intent.action
        } catch (_: RuntimeException) {
            return RawShareSnapshot(
                action = ACTION_SEND,
                flags = 0,
                alreadyConsumed = false,
                mimeType = null,
                streamUri = null,
                sharedText = null,
                malformed = true
            )
        }
        if (action != ACTION_SEND) return null

        val flags = intent.flags
        if ((flags and FLAG_LAUNCHED_FROM_HISTORY) != 0) return null

        val alreadyConsumed = try {
            intent.getBooleanExtra(EXTRA_SHARE_CONSUMED, false)
        } catch (_: BadParcelableException) {
            return RawShareSnapshot(action, flags, false, null, null, null, malformed = true)
        } catch (_: RuntimeException) {
            return RawShareSnapshot(action, flags, false, null, null, null, malformed = true)
        }
        if (alreadyConsumed) return null

        val streamUri: Uri? = try {
            IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java)
                ?: extractFirstClipDataUri(intent)
        } catch (_: BadParcelableException) {
            return RawShareSnapshot(action, flags, false, null, null, null, malformed = true)
        } catch (_: RuntimeException) {
            return RawShareSnapshot(action, flags, false, null, null, null, malformed = true)
        }

        val sharedText: String? = try {
            intent.getCharSequenceExtra(Intent.EXTRA_TEXT)?.toString()
        } catch (_: BadParcelableException) {
            return RawShareSnapshot(action, flags, false, null, null, null, malformed = true)
        } catch (_: RuntimeException) {
            return RawShareSnapshot(action, flags, false, null, null, null, malformed = true)
        }

        val intentMime = try {
            intent.type
        } catch (_: RuntimeException) {
            null
        }

        return RawShareSnapshot(
            action = action,
            flags = flags,
            alreadyConsumed = false,
            mimeType = intentMime,
            streamUri = streamUri,
            sharedText = sharedText,
            malformed = false
        )
    }

    /**
     * Evaluates a previously captured [RawShareSnapshot]. If [RawShareSnapshot.needsProviderMetadataLookup]
     * is true, callers may invoke this on `Dispatchers.IO` with ContentProvider callbacks.
     */
    fun evaluateSnapshot(
        snapshot: RawShareSnapshot,
        appPackageName: String,
        resolveStreamMimeType: ((Uri) -> String?)? = null,
        resolveDisplayName: ((Uri) -> String?)? = null
    ): ShareResult {
        if (snapshot.malformed) return ShareResult.Rejected(RejectionReason.MALFORMED_INTENT)

        val streamUri = snapshot.streamUri
        var effectiveMime = snapshot.mimeType
        var displayName: String? = null
        if (streamUri != null) {
            val uriValidationError = validateContentUri(streamUri.toString(), appPackageName)
            if (uriValidationError != null) {
                return ShareResult.Rejected(uriValidationError)
            }
            if (snapshot.needsProviderMetadataLookup) {
                effectiveMime = try {
                    resolveStreamMimeType?.invoke(streamUri)?.takeIf { it.isNotBlank() } ?: snapshot.mimeType
                } catch (_: SecurityException) {
                    snapshot.mimeType
                } catch (_: RuntimeException) {
                    snapshot.mimeType
                }
                displayName = try {
                    resolveDisplayName?.invoke(streamUri)
                } catch (_: SecurityException) {
                    null
                } catch (_: RuntimeException) {
                    null
                }
            }
        }

        return parseRaw(
            action = snapshot.action,
            flags = snapshot.flags,
            alreadyConsumed = snapshot.alreadyConsumed,
            mimeType = effectiveMime,
            streamUri = streamUri?.toString(),
            streamDisplayName = displayName,
            sharedText = snapshot.sharedText,
            appPackageName = appPackageName
        )
    }

    /**
     * Extracts and validates an incoming Android [Intent]. Never mutates the intent
     * here; callers should invoke [consumeShareIntent] immediately after receiving
     * a non-[ShareResult.Ignored] result so configuration changes never replay it.
     */
    fun extractFromIntent(
        intent: Intent?,
        appPackageName: String,
        resolveStreamMimeType: ((Uri) -> String?)? = null,
        resolveDisplayName: ((Uri) -> String?)? = null
    ): ShareResult {
        val snapshot = extractRawSnapshot(intent) ?: return ShareResult.Ignored
        return evaluateSnapshot(snapshot, appPackageName, resolveStreamMimeType, resolveDisplayName)
    }

    private fun extractFirstClipDataUri(intent: Intent): Uri? {
        val clip = intent.clipData ?: return null
        if (clip.itemCount <= 0) return null
        return clip.getItemAt(0)?.uri
    }

    /**
     * Marks and strips an already-handled share intent so screen rotation, locale
     * recreation, or duplicate delivery cannot re-import the same payload.
     */
    fun consumeShareIntent(intent: Intent?) {
        if (intent == null) return
        try {
            intent.action = Intent.ACTION_MAIN
            intent.data = null
            intent.clipData = null
            intent.removeExtra(Intent.EXTRA_STREAM)
            intent.removeExtra(Intent.EXTRA_TEXT)
            intent.removeExtra(Intent.EXTRA_SUBJECT)
            intent.putExtra(EXTRA_SHARE_CONSUMED, true)
        } catch (_: RuntimeException) {
            // Best-effort cleanup; caller also replaces the Activity intent.
        }
    }

    /**
     * Pure-Kotlin parser/sanitizer exercised directly by JVM unit tests.
     */
    internal fun parseRaw(
        action: String?,
        flags: Int = 0,
        alreadyConsumed: Boolean = false,
        mimeType: String? = null,
        streamUri: String? = null,
        streamDisplayName: String? = null,
        sharedText: String? = null,
        appPackageName: String = "com.mobiinfer.demo"
    ): ShareResult {
        if (action != ACTION_SEND) return ShareResult.Ignored
        if ((flags and FLAG_LAUNCHED_FROM_HISTORY) != 0) return ShareResult.Ignored
        if (alreadyConsumed) return ShareResult.Ignored

        val normalizedMime = normalizeMime(mimeType)

        if (streamUri != null) {
            val uriError = validateContentUri(streamUri, appPackageName)
            if (uriError != null) return ShareResult.Rejected(uriError)

            if (normalizedMime.startsWith("image/")) {
                return ShareResult.Image(streamUri, normalizedMime)
            }
            if (isSupportedDocumentMime(normalizedMime)) {
                return ShareResult.Document(streamUri, normalizedMime)
            }
            if (normalizedMime.isEmpty() ||
                normalizedMime == "*/*" ||
                normalizedMime == "application/octet-stream"
            ) {
                val ext = extractExtension(streamDisplayName) ?: extractExtensionFromUriPath(streamUri)
                if (ext != null) {
                    if (ext in SUPPORTED_IMAGE_EXTENSIONS) {
                        return ShareResult.Image(streamUri, null)
                    }
                    if (DocumentTextExtractor.isSupportedExtension(ext)) {
                        val concreteMime = normalizedMime.takeIf { it.isNotEmpty() && it != "*/*" }
                        return ShareResult.Document(streamUri, concreteMime)
                    }
                }
            }
            return ShareResult.Rejected(RejectionReason.UNSUPPORTED_TYPE)
        }

        if (sharedText != null) {
            val textMimeAllowed = normalizedMime.isEmpty() ||
                normalizedMime == "*/*" ||
                normalizedMime.startsWith("text/")
            if (!textMimeAllowed) {
                return ShareResult.Rejected(RejectionReason.EMPTY_PAYLOAD)
            }
            val trimmed = sharedText.trim()
            if (trimmed.isEmpty()) {
                return ShareResult.Rejected(RejectionReason.EMPTY_PAYLOAD)
            }
            val truncated = trimmed.length > MAX_SHARED_TEXT_CHARS
            val capped = if (truncated) trimmed.substring(0, MAX_SHARED_TEXT_CHARS) else trimmed
            return ShareResult.PlainText(text = capped, wasTruncated = truncated)
        }

        return ShareResult.Rejected(RejectionReason.EMPTY_PAYLOAD)
    }

    /**
     * Validates a shared stream URI string.
     * Returns `null` when valid, or the specific [RejectionReason] when rejected.
     */
    internal fun validateContentUri(uriString: String, appPackageName: String): RejectionReason? {
        val raw = uriString.trim()
        if (raw.isEmpty() || containsControlChar(raw)) return RejectionReason.UNSAFE_URI_SCHEME

        val schemeIdx = raw.indexOf("://")
        if (schemeIdx <= 0) return RejectionReason.UNSAFE_URI_SCHEME
        val scheme = raw.substring(0, schemeIdx).lowercase(Locale.ROOT)
        if (scheme != "content") return RejectionReason.UNSAFE_URI_SCHEME

        if (containsControlChar(percentDecodeFixedPoint(raw))) {
            return RejectionReason.UNSAFE_URI_SCHEME
        }

        val afterScheme = raw.substring(schemeIdx + 3)
        val authorityEnd = afterScheme.indexOfAny(charArrayOf('/', '?', '#')).let {
            if (it < 0) afterScheme.length else it
        }
        val rawAuthority = afterScheme.substring(0, authorityEnd)
        val decodedAuthority = percentDecodeFixedPoint(rawAuthority)
        if (containsControlChar(decodedAuthority) ||
            decodedAuthority.contains('/') ||
            decodedAuthority.contains('\\')
        ) {
            return RejectionReason.UNSAFE_URI_SCHEME
        }
        // Strip optional userinfo (`user@`) and `:port` after percent-decoding to isolate host/authority.
        val authorityHost = decodedAuthority
            .substringAfterLast('@')
            .substringBefore(':')
            .trim()
            .lowercase(Locale.ROOT)
        if (authorityHost.isEmpty()) return RejectionReason.UNSAFE_URI_SCHEME

        val pkgLower = appPackageName.trim().lowercase(Locale.ROOT)
        if (pkgLower.isNotEmpty() && (
                authorityHost == pkgLower ||
                authorityHost.startsWith("$pkgLower.")
            )
        ) {
            return RejectionReason.APP_PRIVATE_URI
        }

        val rawPath = if (authorityEnd < afterScheme.length) {
            afterScheme.substring(authorityEnd).substringBefore('?').substringBefore('#')
        } else {
            ""
        }
        val decodedPath = percentDecodeFixedPoint(rawPath)
        if (containsControlChar(decodedPath)) {
            return RejectionReason.UNSAFE_URI_SCHEME
        }
        val normalizedPath = decodedPath
            .replace('\\', '/')
            .lowercase(Locale.ROOT)
        if (containsPathTraversal(normalizedPath)) {
            return RejectionReason.APP_PRIVATE_URI
        }
        if (pkgLower.isNotEmpty() && (
                normalizedPath.contains("/data/data/$pkgLower") ||
                Regex("/data/user/\\d+/${Regex.escape(pkgLower)}(?:/|$)").containsMatchIn(normalizedPath)
            )
        ) {
            return RejectionReason.APP_PRIVATE_URI
        }
        return null
    }

    /**
     * Merges newly shared text into an existing composer draft without exceeding [maxChars].
     * Returns `(mergedText, wasTruncated)`.
     */
    internal fun mergeSharedTextIntoDraft(
        existingDraft: String,
        sharedText: String,
        maxChars: Int = MAX_SHARED_TEXT_CHARS
    ): Pair<String, Boolean> {
        val limit = maxChars.coerceAtLeast(1)
        val existingTrimmed = existingDraft.trimEnd()
        val combined = if (existingTrimmed.isEmpty()) {
            sharedText
        } else {
            "$existingTrimmed\n\n$sharedText"
        }
        return if (combined.length > limit) {
            combined.substring(0, limit) to true
        } else {
            combined to false
        }
    }

    /**
     * Computes a power-of-two `BitmapFactory.Options.inSampleSize` so decoding an
     * untrusted image stays strictly within [maxDim] per side and [maxPixels] total.
     */
    internal fun computeBoundedSampleSize(
        srcWidth: Int,
        srcHeight: Int,
        maxDim: Int = MAX_IMAGE_DIMENSION,
        maxPixels: Long = MAX_IMAGE_PIXELS
    ): Int {
        if (srcWidth <= 0 || srcHeight <= 0) return 1
        var sample = 1
        while (
            (srcWidth / sample) > maxDim ||
            (srcHeight / sample) > maxDim ||
            ((srcWidth / sample).toLong() * (srcHeight / sample).toLong()) > maxPixels
        ) {
            if (sample >= (1 shl 20)) break
            sample = sample shl 1
        }
        return sample
    }

    private fun normalizeMime(mimeType: String?): String =
        mimeType
            ?.trim()
            ?.substringBefore(';')
            ?.trim()
            ?.lowercase(Locale.ROOT)
            .orEmpty()

    private fun isSupportedDocumentMime(normalizedMime: String): Boolean {
        if (normalizedMime.isEmpty()) return false
        if (normalizedMime.startsWith("text/")) return true
        return normalizedMime in SUPPORTED_DOCUMENT_MIMES
    }

    private fun extractExtension(fileName: String?): String? {
        val clean = fileName?.trim()?.substringAfterLast('/')?.substringAfterLast('\\') ?: return null
        val dot = clean.lastIndexOf('.')
        if (dot <= 0 || dot >= clean.length - 1) return null
        return clean.substring(dot + 1).lowercase(Locale.ROOT)
    }

    private fun extractExtensionFromUriPath(uriString: String): String? {
        val path = uriString
            .substringAfter("://", "")
            .substringAfter('/', "")
            .substringBefore('?')
            .substringBefore('#')
        if (path.isEmpty()) return null
        return extractExtension(percentDecodeLenient(path))
    }

    private fun containsPathTraversal(normalizedPath: String): Boolean {
        if (normalizedPath.isEmpty()) return false
        return normalizedPath.split('/').any { it == ".." }
    }

    private fun containsControlChar(value: String): Boolean =
        value.any { it.code <= 0x1F || it.code == 0x7F }

    private fun percentDecodeFixedPoint(input: String): String {
        var current = input
        repeat(MAX_PERCENT_DECODE_PASSES) {
            val next = percentDecodeLenient(current)
            if (next == current) return current
            current = next
        }
        return current
    }

    private fun percentDecodeLenient(input: String): String {
        if (!input.contains('%')) return input
        val sb = StringBuilder(input.length)
        var i = 0
        while (i < input.length) {
            val c = input[i]
            if (c == '%' && i + 2 < input.length) {
                val hi = input[i + 1].digitToIntOrNull(16)
                val lo = input[i + 2].digitToIntOrNull(16)
                if (hi != null && lo != null) {
                    sb.append(((hi shl 4) or lo).toChar())
                    i += 3
                    continue
                }
            }
            sb.append(c)
            i++
        }
        return sb.toString()
    }
}
