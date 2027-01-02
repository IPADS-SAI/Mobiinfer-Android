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
    const val ACTION_SEND_MULTIPLE = "android.intent.action.SEND_MULTIPLE"
    const val FLAG_LAUNCHED_FROM_HISTORY = Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY
    const val MAX_SHARED_TEXT_CHARS = 32_000
    const val MAX_MULTI_SHARE_URIS = 16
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
            val mimeType: String?,
            val skippedCount: Int = 0,
            val companionText: String? = null,
            val companionTextTruncated: Boolean = false
        ) : ShareResult()

        data class Image(
            val uriString: String,
            val mimeType: String?,
            val skippedCount: Int = 0,
            val companionText: String? = null,
            val companionTextTruncated: Boolean = false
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
        val malformed: Boolean = false,
        val streamUris: List<Uri> = listOfNotNull(streamUri),
        val totalStreamCount: Int = streamUris.size
    ) {
        val needsProviderMetadataLookup: Boolean
            get() {
                if (streamUris.isEmpty()) return false
                return isGenericMime(normalizeMime(mimeType))
            }
    }

    /**
     * Reads only the allowlisted fields (`action`, `flags`, `type`, `EXTRA_STREAM`
     * or `ClipData` URIs capped at [MAX_MULTI_SHARE_URIS], and `EXTRA_TEXT`) from
     * [intent] inside defensive try/catch guards. Returns `null` when the intent is
     * not a share action, was launched from Recents, or has already been consumed.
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
        if (action != ACTION_SEND && action != ACTION_SEND_MULTIPLE) return null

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

        val extractedUris: Pair<List<Uri>, Int> = try {
            if (action == ACTION_SEND_MULTIPLE) {
                val parcelableList = IntentCompat.getParcelableArrayListExtra(
                    intent,
                    Intent.EXTRA_STREAM,
                    Uri::class.java
                )
                if (!parcelableList.isNullOrEmpty()) {
                    val total = parcelableList.size
                    val bounded = parcelableList.asSequence()
                        .take(MAX_MULTI_SHARE_URIS)
                        .filterNotNull()
                        .toList()
                    bounded to total
                } else {
                    extractClipDataUris(intent, MAX_MULTI_SHARE_URIS)
                }
            } else {
                val single = IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java)
                    ?: extractFirstClipDataUri(intent)
                val list = listOfNotNull(single)
                list to list.size
            }
        } catch (_: BadParcelableException) {
            return RawShareSnapshot(action, flags, false, null, null, null, malformed = true)
        } catch (_: RuntimeException) {
            return RawShareSnapshot(action, flags, false, null, null, null, malformed = true)
        }

        val sharedText: String? = try {
            intent.getCharSequenceExtra(Intent.EXTRA_TEXT)?.toString()
                ?: if (action == ACTION_SEND_MULTIPLE) {
                    intent.getCharSequenceArrayListExtra(Intent.EXTRA_TEXT)
                        ?.asSequence()
                        ?.take(MAX_MULTI_SHARE_URIS)
                        ?.mapNotNull { it?.toString()?.takeIf { s -> s.isNotBlank() } }
                        ?.firstOrNull()
                } else {
                    null
                }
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

        val (streamUris, totalCount) = extractedUris
        return RawShareSnapshot(
            action = action,
            flags = flags,
            alreadyConsumed = false,
            mimeType = intentMime,
            streamUri = streamUris.firstOrNull(),
            sharedText = sharedText,
            malformed = false,
            streamUris = streamUris,
            totalStreamCount = totalCount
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

        if (snapshot.action == ACTION_SEND_MULTIPLE) {
            val boundedUris = snapshot.streamUris.take(MAX_MULTI_SHARE_URIS)
            // Security-first: validate EVERY scanned URI before touching any ContentProvider.
            for (uri in boundedUris) {
                val err = validateContentUri(uri.toString(), appPackageName)
                if (err != null) return ShareResult.Rejected(err)
            }
            if (boundedUris.isEmpty()) {
                return parseRawMultiple(
                    action = snapshot.action,
                    flags = snapshot.flags,
                    alreadyConsumed = snapshot.alreadyConsumed,
                    mimeType = snapshot.mimeType,
                    streamUris = emptyList(),
                    totalStreamCount = snapshot.totalStreamCount,
                    sharedText = snapshot.sharedText,
                    appPackageName = appPackageName
                )
            }
            val normalizedBatchMime = normalizeMime(snapshot.mimeType)
            val effectiveTotal = maxOf(snapshot.totalStreamCount, boundedUris.size)
            val skipped = (effectiveTotal - 1).coerceAtLeast(0)
            val (companion, companionTruncated) = sanitizeCompanionText(snapshot.sharedText)

            // Lazily query provider metadata one item at a time and stop as soon as the
            // first supported attachment is found so we avoid unnecessary IPC on skipped URIs.
            for (uri in boundedUris) {
                val itemMime = if (snapshot.needsProviderMetadataLookup) {
                    val resolved = try {
                        resolveStreamMimeType?.invoke(uri)?.takeIf { it.isNotBlank() }
                    } catch (_: SecurityException) {
                        null
                    } catch (_: RuntimeException) {
                        null
                    }
                    normalizeMime(resolved).ifEmpty { normalizedBatchMime }
                } else {
                    normalizedBatchMime
                }
                val itemName = if (snapshot.needsProviderMetadataLookup &&
                    isGenericMime(itemMime)
                ) {
                    try {
                        resolveDisplayName?.invoke(uri)
                    } catch (_: SecurityException) {
                        null
                    } catch (_: RuntimeException) {
                        null
                    }
                } else {
                    null
                }
                val matched = classifySingleStream(
                    streamUri = uri.toString(),
                    normalizedMime = itemMime,
                    streamDisplayName = itemName,
                    skippedCount = skipped,
                    companionText = companion,
                    companionTextTruncated = companionTruncated
                )
                if (matched != null) return matched
            }
            return ShareResult.Rejected(RejectionReason.UNSUPPORTED_TYPE)
        }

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

    private fun extractClipDataUris(intent: Intent, maxCount: Int): Pair<List<Uri>, Int> {
        val clip = intent.clipData ?: return emptyList<Uri>() to 0
        val total = clip.itemCount.coerceAtLeast(0)
        if (total == 0) return emptyList<Uri>() to 0
        val limit = total.coerceAtMost(maxCount)
        val uris = ArrayList<Uri>(limit)
        for (i in 0 until limit) {
            clip.getItemAt(i)?.uri?.let { uris += it }
        }
        return uris to total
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

            val (companion, companionTruncated) = sanitizeCompanionText(sharedText)
            return classifySingleStream(
                streamUri = streamUri,
                normalizedMime = normalizedMime,
                streamDisplayName = streamDisplayName,
                skippedCount = 0,
                companionText = companion,
                companionTextTruncated = companionTruncated
            ) ?: ShareResult.Rejected(RejectionReason.UNSUPPORTED_TYPE)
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
            val capped = truncateSurrogateSafe(trimmed, MAX_SHARED_TEXT_CHARS)
            return ShareResult.PlainText(text = capped, wasTruncated = truncated)
        }

        return ShareResult.Rejected(RejectionReason.EMPTY_PAYLOAD)
    }

    /**
     * Pure-Kotlin parser/sanitizer for `ACTION_SEND_MULTIPLE` batches.
     *
     * Security invariants:
     * - Caps iteration to [MAX_MULTI_SHARE_URIS] entries to prevent huge-Parcel DoS.
     * - Validates EVERY scanned URI with [validateContentUri] (fail closed: any
     *   unsafe or app-private URI anywhere in the scanned batch rejects the share).
     * - Picks the first supported attachment (image or document), records how many
     *   extra items were skipped (`totalStreamCount - 1`), and preserves optional
     *   capped companion text when present.
     */
    internal fun parseRawMultiple(
        action: String?,
        flags: Int = 0,
        alreadyConsumed: Boolean = false,
        mimeType: String? = null,
        streamUris: List<String> = emptyList(),
        totalStreamCount: Int = streamUris.size,
        streamMimeTypes: List<String?> = emptyList(),
        streamDisplayNames: List<String?> = emptyList(),
        sharedText: String? = null,
        appPackageName: String = "com.mobiinfer.demo"
    ): ShareResult {
        if (action != ACTION_SEND_MULTIPLE) return ShareResult.Ignored
        if ((flags and FLAG_LAUNCHED_FROM_HISTORY) != 0) return ShareResult.Ignored
        if (alreadyConsumed) return ShareResult.Ignored

        val normalizedBatchMime = normalizeMime(mimeType)
        val bounded = streamUris.take(MAX_MULTI_SHARE_URIS)
        if (bounded.isEmpty()) {
            if (sharedText != null) {
                val textMimeAllowed = normalizedBatchMime.isEmpty() ||
                    normalizedBatchMime == "*/*" ||
                    normalizedBatchMime.startsWith("text/")
                if (!textMimeAllowed) return ShareResult.Rejected(RejectionReason.EMPTY_PAYLOAD)
                val trimmed = sharedText.trim()
                if (trimmed.isEmpty()) return ShareResult.Rejected(RejectionReason.EMPTY_PAYLOAD)
                val truncated = trimmed.length > MAX_SHARED_TEXT_CHARS
                val capped = truncateSurrogateSafe(trimmed, MAX_SHARED_TEXT_CHARS)
                return ShareResult.PlainText(text = capped, wasTruncated = truncated)
            }
            return ShareResult.Rejected(RejectionReason.EMPTY_PAYLOAD)
        }

        // Fail closed if ANY scanned URI violates URI scheme / app-private isolation.
        for (uri in bounded) {
            val uriError = validateContentUri(uri, appPackageName)
            if (uriError != null) return ShareResult.Rejected(uriError)
        }

        val effectiveTotal = maxOf(totalStreamCount, bounded.size)
        val skipped = (effectiveTotal - 1).coerceAtLeast(0)
        val (companion, companionTruncated) = sanitizeCompanionText(sharedText)

        for (i in bounded.indices) {
            val uri = bounded[i]
            val itemMime = normalizeMime(streamMimeTypes.getOrNull(i)).ifEmpty { normalizedBatchMime }
            val itemName = streamDisplayNames.getOrNull(i)
            val matched = classifySingleStream(
                streamUri = uri,
                normalizedMime = itemMime,
                streamDisplayName = itemName,
                skippedCount = skipped,
                companionText = companion,
                companionTextTruncated = companionTruncated
            )
            if (matched != null) return matched
        }

        return ShareResult.Rejected(RejectionReason.UNSUPPORTED_TYPE)
    }

    private fun classifySingleStream(
        streamUri: String,
        normalizedMime: String,
        streamDisplayName: String?,
        skippedCount: Int,
        companionText: String?,
        companionTextTruncated: Boolean
    ): ShareResult? {
        if (normalizedMime.startsWith("image/")) {
            return ShareResult.Image(
                uriString = streamUri,
                mimeType = normalizedMime,
                skippedCount = skippedCount,
                companionText = companionText,
                companionTextTruncated = companionTextTruncated
            )
        }
        if (isSupportedDocumentMime(normalizedMime)) {
            return ShareResult.Document(
                uriString = streamUri,
                mimeType = normalizedMime,
                skippedCount = skippedCount,
                companionText = companionText,
                companionTextTruncated = companionTextTruncated
            )
        }
        if (isGenericMime(normalizedMime)) {
            val ext = extractExtension(streamDisplayName) ?: extractExtensionFromUriPath(streamUri)
            if (ext != null) {
                if (ext in SUPPORTED_IMAGE_EXTENSIONS) {
                    return ShareResult.Image(
                        uriString = streamUri,
                        mimeType = null,
                        skippedCount = skippedCount,
                        companionText = companionText,
                        companionTextTruncated = companionTextTruncated
                    )
                }
                if (DocumentTextExtractor.isSupportedExtension(ext)) {
                    val concreteMime = normalizedMime.takeIf { it.isNotEmpty() && !it.endsWith("/*") }
                    return ShareResult.Document(
                        uriString = streamUri,
                        mimeType = concreteMime,
                        skippedCount = skippedCount,
                        companionText = companionText,
                        companionTextTruncated = companionTextTruncated
                    )
                }
            }
        }
        return null
    }

    private fun sanitizeCompanionText(sharedText: String?): Pair<String?, Boolean> {
        val trimmed = sharedText?.trim().orEmpty()
        if (trimmed.isEmpty()) return null to false
        return if (trimmed.length > MAX_SHARED_TEXT_CHARS) {
            truncateSurrogateSafe(trimmed, MAX_SHARED_TEXT_CHARS) to true
        } else {
            trimmed to false
        }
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
                normalizedPath.contains("/data/data/$pkgLower") || // ci-allow-android-data-path: reject app-private URI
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
            truncateSurrogateSafe(combined, limit) to true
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

    // MIME values that do not identify a concrete format: empty, the full wildcard,
    // application/octet-stream, and partial wildcards such as "application/" + "*" that
    // Files apps send for a multi-file share of e.g. a PDF + a DOCX. Image and text
    // partial wildcards are already routable by their top-level type.
    internal fun isGenericMime(normalizedMime: String): Boolean =
        normalizedMime.isEmpty() ||
            normalizedMime == "application/octet-stream" ||
            (normalizedMime.endsWith("/*") &&
                !normalizedMime.startsWith("image/") &&
                !normalizedMime.startsWith("text/"))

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
