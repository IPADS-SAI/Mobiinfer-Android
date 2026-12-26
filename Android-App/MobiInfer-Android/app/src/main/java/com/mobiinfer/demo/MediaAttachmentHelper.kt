package com.mobiinfer.demo

import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.ExifInterface
import android.net.Uri
import android.provider.OpenableColumns
import android.util.Log
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.util.Locale
import kotlin.math.roundToInt

/**
 * Decoded, scaled, and encoded image ready for native VLM prefill.
 */
internal data class PreparedImage(
    val prompt: String,
    val bytes: ByteArray,
    val bitmap: Bitmap,
    val info: String,
    val preparationMs: Long,
    val rawRgbBytes: ByteArray? = null,
    val rawRgbWidth: Int = 0,
    val rawRgbHeight: Int = 0,
    /** Original bounded encoded payload retained for history replay after direct-RGB prefill. */
    val replayableBytes: ByteArray? = null,
) {
    val hasRawRgb: Boolean
        get() = rawRgbBytes != null &&
            rawRgbWidth > 0 &&
            rawRgbHeight > 0 &&
            rawRgbBytes.size.toLong() == rawRgbWidth.toLong() * rawRgbHeight.toLong() * 3L
}

/**
 * Lightweight decoded preview and metadata for an image staged in the composer.
 */
internal data class StagedImagePreview(
    val uri: Uri,
    val displayName: String,
    val originalWidth: Int,
    val originalHeight: Int,
    val thumbnail: Bitmap,
)

/**
 * SAF URI metadata, persistable-permission, MIME classification, and bounded
 * image decoding utilities extracted from [MainActivity].
 */
internal object MediaAttachmentHelper {

    private const val TAG = "MediaAttachmentHelper"
    private const val READ_BUFFER_BYTES = 16 * 1024
    internal const val JPEG_REENCODE_QUALITY = 92
    internal const val MAX_PASSTHROUGH_BYTES = 10L * 1024L * 1024L
    private const val PASSTHROUGH_PREVIEW_MAX_PX = 512

    internal const val EXIF_ORIENTATION_NORMAL = 1
    internal const val EXIF_ORIENTATION_FLIP_HORIZONTAL = 2
    internal const val EXIF_ORIENTATION_ROTATE_180 = 3
    internal const val EXIF_ORIENTATION_FLIP_VERTICAL = 4
    internal const val EXIF_ORIENTATION_TRANSPOSE = 5
    internal const val EXIF_ORIENTATION_ROTATE_90 = 6
    internal const val EXIF_ORIENTATION_TRANSVERSE = 7
    internal const val EXIF_ORIENTATION_ROTATE_270 = 8

    internal enum class ImageContainerFormat {
        JPEG,
        PNG,
        OTHER,
    }

    internal enum class ImageEncodeAction {
        PASSTHROUGH_RAW,
        REENCODE_JPEG,
    }

    internal data class EncodedImageInspection(
        val format: ImageContainerFormat,
        val stbCompatible: Boolean,
        val exifOrientation: Int,
        val exifParseFailed: Boolean = false,
    )

    internal data class ImageEncodePlan(
        val action: ImageEncodeAction,
        val jpegQuality: Int,
        val exifOrientation: Int,
        val needsTransform: Boolean,
        val reason: String,
    )

    enum class MediaKind {
        VIDEO,
        IMAGE,
        UNSUPPORTED,
    }

    enum class DocumentPickerRoute {
        DOCUMENT,
        IMAGE,
        VIDEO,
    }

    private val IMAGE_EXTENSIONS = setOf(
        "png", "jpg", "jpeg", "webp", "bmp", "gif", "heic", "heif",
    )

    private val VIDEO_EXTENSIONS = setOf(
        "mp4", "mov", "m4v", "webm", "mkv", "3gp", "avi",
    )

    private fun isGenericMime(normalizedMime: String): Boolean =
        normalizedMime.isEmpty() ||
            normalizedMime == "application/octet-stream" ||
            normalizedMime == "*/*" ||
            normalizedMime == "application/binary"

    private fun fileExtension(displayName: String?): String {
        val name = displayName?.trim().orEmpty()
        val dot = name.lastIndexOf('.')
        if (dot < 0 || dot == name.lastIndex) return ""
        return name.substring(dot + 1).lowercase(Locale.ROOT)
    }

    fun needsDisplayNameFallback(mime: String?): Boolean =
        isGenericMime(mime?.trim()?.lowercase(Locale.ROOT).orEmpty())

    fun classifyMediaMime(mime: String?, displayName: String? = null): MediaKind {
        val normalized = mime?.trim()?.lowercase(Locale.ROOT).orEmpty()
        val ext = fileExtension(displayName)
        return when {
            normalized.startsWith("video/") -> MediaKind.VIDEO
            normalized == "image/svg+xml" -> MediaKind.UNSUPPORTED
            normalized.startsWith("image/") -> MediaKind.IMAGE
            normalized.isEmpty() ->
                if (ext in VIDEO_EXTENSIONS) MediaKind.VIDEO else MediaKind.IMAGE
            isGenericMime(normalized) -> when (ext) {
                in IMAGE_EXTENSIONS -> MediaKind.IMAGE
                in VIDEO_EXTENSIONS -> MediaKind.VIDEO
                else -> MediaKind.UNSUPPORTED
            }
            else -> MediaKind.UNSUPPORTED
        }
    }

    /**
     * Classifies a file chosen from the document/paperclip picker:
     * routes raster images and videos to the media pipeline (including when SAF
     * returns a generic `application/octet-stream` MIME with an image/video
     * filename extension), while sending documents, SVGs, and unknown files to
     * [DocumentTextExtractor].
     */
    fun classifyDocumentPickerRoute(mime: String?, displayName: String?): DocumentPickerRoute {
        val normalized = mime?.trim()?.lowercase(Locale.ROOT).orEmpty()
        if (normalized == "image/svg+xml") return DocumentPickerRoute.DOCUMENT
        if (normalized.startsWith("image/")) return DocumentPickerRoute.IMAGE
        if (normalized.startsWith("video/")) return DocumentPickerRoute.VIDEO
        if (isGenericMime(normalized)) {
            return when (fileExtension(displayName)) {
                in IMAGE_EXTENSIONS -> DocumentPickerRoute.IMAGE
                in VIDEO_EXTENSIONS -> DocumentPickerRoute.VIDEO
                else -> DocumentPickerRoute.DOCUMENT
            }
        }
        return DocumentPickerRoute.DOCUMENT
    }

    fun computeScaledDimensions(width: Int, height: Int, scaleFactor: Float): Pair<Int, Int> {
        val safeScale = if (scaleFactor.isFinite() && scaleFactor > 0f) scaleFactor else 1f
        val scaledWidth = (width * safeScale).roundToInt().coerceAtLeast(1)
        val scaledHeight = (height * safeScale).roundToInt().coerceAtLeast(1)
        return scaledWidth to scaledHeight
    }

    /**
     * Computes a power-of-two [BitmapFactory.Options.inSampleSize] suitable for
     * decoding a lightweight square preview thumbnail, always respecting
     * [ShareIntentParser.computeBoundedSampleSize] so huge images cannot OOM.
     */
    fun computeThumbnailSampleSize(width: Int, height: Int, targetMaxPx: Int): Int {
        if (width <= 0 || height <= 0 || targetMaxPx <= 0) return 1
        val safeFloor = ShareIntentParser.computeBoundedSampleSize(width, height)
        var sample = 1
        val minDim = minOf(width, height)
        while ((minDim / (sample * 2)) >= targetMaxPx && sample < 1024) {
            sample *= 2
        }
        return maxOf(sample, safeFloor)
    }

    /**
     * Reads [input] up to [maxBytes], returning `null` if the stream exceeds
     * [maxBytes] so oversized provider streams cannot trigger OOM.
     */
    fun readBoundedStream(input: InputStream, maxBytes: Long): ByteArray? {
        if (maxBytes < 0L) return null
        val out = ByteArrayOutputStream()
        val buf = ByteArray(READ_BUFFER_BYTES)
        var total = 0L
        while (true) {
            val read = input.read(buf)
            if (read <= 0) break
            total += read
            if (total > maxBytes) return null
            out.write(buf, 0, read)
        }
        return out.toByteArray()
    }

    fun takePersistableReadPermission(context: Context, uri: Uri) {
        try {
            context.contentResolver.takePersistableUriPermission(
                uri,
                Intent.FLAG_GRANT_READ_URI_PERMISSION,
            )
        } catch (e: SecurityException) {
            Log.w(TAG, "Provider offers no persistable grant for $uri", e)
        }
    }

    fun getFileSize(context: Context, uri: Uri): Long {
        return try {
            val cursor = context.contentResolver.query(uri, null, null, null, null)
            cursor?.use {
                if (it.moveToFirst()) {
                    val sizeIndex = it.getColumnIndex(OpenableColumns.SIZE)
                    if (sizeIndex >= 0 && !it.isNull(sizeIndex)) {
                        return it.getLong(sizeIndex)
                    }
                }
            }
            -1L
        } catch (e: SecurityException) {
            Log.w(TAG, "Provider denied file size query", e)
            -1L
        } catch (e: Exception) {
            Log.w(TAG, "Provider file size query failed", e)
            -1L
        }
    }

    fun getFileName(context: Context, uri: Uri): String {
        try {
            val cursor = context.contentResolver.query(uri, null, null, null, null)
            cursor?.use {
                if (it.moveToFirst()) {
                    val nameIndex = it.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (nameIndex >= 0 && !it.isNull(nameIndex)) {
                        val name = it.getString(nameIndex)
                        if (!name.isNullOrBlank()) return name
                    }
                }
            }
        } catch (e: SecurityException) {
            Log.w(TAG, "Provider denied file name query", e)
        } catch (e: Exception) {
            Log.w(TAG, "Provider file name query failed", e)
        }
        return "file-${System.currentTimeMillis()}"
    }

    fun readBoundedImageBytes(
        context: Context,
        uri: Uri,
        maxBytes: Long = ShareIntentParser.MAX_IMAGE_BYTES,
    ): ByteArray {
        val rawSizeHint = getFileSize(context, uri)
        if (rawSizeHint > maxBytes) {
            throw RuntimeException(context.getString(R.string.share_image_too_large_toast))
        }
        val bytes = context.contentResolver.openInputStream(uri)?.use { input ->
            readBoundedStream(input, maxBytes)
                ?: throw RuntimeException(context.getString(R.string.share_image_too_large_toast))
        }
        return bytes ?: throw RuntimeException(context.getString(R.string.error_read_image))
    }

    /**
     * Parses a TIFF header (starting at `II` or `MM`) for IFD0 tag `0x0112`
     * (Orientation). Returns orientation `1..8`, `null` if the tag is absent,
     * or `-1` if the TIFF structure is malformed or exceeds safe entry bounds.
     */
    internal fun parseTiffOrientation(bytes: ByteArray, tiffStart: Int, tiffLen: Int): Int? {
        if (tiffStart < 0 || tiffLen < 8 ||
            tiffStart.toLong() + tiffLen.toLong() > bytes.size.toLong()
        ) {
            return -1
        }
        val b0 = bytes[tiffStart].toInt() and 0xFF
        val b1 = bytes[tiffStart + 1].toInt() and 0xFF
        val littleEndian = when {
            b0 == 0x49 && b1 == 0x49 -> true   // "II"
            b0 == 0x4D && b1 == 0x4D -> false  // "MM"
            else -> return -1
        }
        fun u16(off: Int): Int {
            val idx = tiffStart + off
            return if (littleEndian) {
                (bytes[idx].toInt() and 0xFF) or ((bytes[idx + 1].toInt() and 0xFF) shl 8)
            } else {
                ((bytes[idx].toInt() and 0xFF) shl 8) or (bytes[idx + 1].toInt() and 0xFF)
            }
        }
        fun u32(off: Int): Long {
            val idx = tiffStart + off
            return if (littleEndian) {
                (bytes[idx].toLong() and 0xFFL) or
                    ((bytes[idx + 1].toLong() and 0xFFL) shl 8) or
                    ((bytes[idx + 2].toLong() and 0xFFL) shl 16) or
                    ((bytes[idx + 3].toLong() and 0xFFL) shl 24)
            } else {
                ((bytes[idx].toLong() and 0xFFL) shl 24) or
                    ((bytes[idx + 1].toLong() and 0xFFL) shl 16) or
                    ((bytes[idx + 2].toLong() and 0xFFL) shl 8) or
                    (bytes[idx + 3].toLong() and 0xFFL)
            }
        }
        if (u16(2) != 0x002A) return -1
        val ifdOffset = u32(4)
        if (ifdOffset < 8L || ifdOffset + 2L > tiffLen.toLong()) return -1
        val ifdOffInt = ifdOffset.toInt()
        val entryCount = u16(ifdOffInt)
        // Fail closed rather than silently ignoring Orientation tags past cap.
        if (entryCount > 256) return -1
        val entriesStart = ifdOffInt + 2
        if (entriesStart.toLong() + entryCount.toLong() * 12L > tiffLen.toLong()) return -1
        for (i in 0 until entryCount) {
            val entryOff = entriesStart + i * 12
            val tag = u16(entryOff)
            if (tag == 0x0112) { // Orientation
                val type = u16(entryOff + 2)
                val count = u32(entryOff + 4)
                if (type != 3 || count != 1L) return -1
                val orientation = u16(entryOff + 8)
                return if (orientation in 1..8) orientation else -1
            }
        }
        return null
    }

    /**
     * Inspects raw encoded image bytes without decoding pixels:
     * - Detects JPEG / PNG container format.
     * - Verifies `stb_image` compatibility (8-bit 1/3-channel baseline/progressive JPEG
     *   with valid dimensions/sampling factors/quant tables, or spec-valid PNG with IHDR first).
     * - Parses EXIF orientation from JPEG APP1 `"Exif\0\0"` or PNG `eXIf` chunks
     *   (including `eXIf` placed after `IDAT`), failing closed on truncated/capped streams.
     */
    internal fun inspectEncodedImage(rawBytes: ByteArray): EncodedImageInspection {
        if (rawBytes.size >= 2 &&
            (rawBytes[0].toInt() and 0xFF) == 0xFF &&
            (rawBytes[1].toInt() and 0xFF) == 0xD8
        ) {
            var pos = 2
            val len = rawBytes.size
            var orientation = EXIF_ORIENTATION_NORMAL
            var exifParseFailed = false
            var sawExifOrientation = false
            var sofSupported = false
            var sawSof = false
            var sawSosOrEoi = false
            var segments = 0

            while (pos < len - 1 && segments < 256) {
                if ((rawBytes[pos].toInt() and 0xFF) != 0xFF) break
                while (pos < len && (rawBytes[pos].toInt() and 0xFF) == 0xFF) pos++
                if (pos >= len) break
                val marker = rawBytes[pos].toInt() and 0xFF
                pos++
                if (marker == 0xD9 || marker == 0xDA) { // EOI or SOS
                    sawSosOrEoi = true
                    break
                }
                if (marker == 0x01 || (marker in 0xD0..0xD8)) continue
                if (pos + 2 > len) break
                val segLen = ((rawBytes[pos].toInt() and 0xFF) shl 8) or
                    (rawBytes[pos + 1].toInt() and 0xFF)
                if (segLen < 2 || pos + segLen > len) break
                val payloadStart = pos + 2
                val payloadLen = segLen - 2
                segments++

                if (marker == 0xE1 && !sawExifOrientation && payloadLen >= 6 &&
                    rawBytes[payloadStart] == 'E'.code.toByte() &&
                    rawBytes[payloadStart + 1] == 'x'.code.toByte() &&
                    rawBytes[payloadStart + 2] == 'i'.code.toByte() &&
                    rawBytes[payloadStart + 3] == 'f'.code.toByte() &&
                    rawBytes[payloadStart + 4] == 0.toByte() &&
                    rawBytes[payloadStart + 5] == 0.toByte()
                ) {
                    val parsed = parseTiffOrientation(rawBytes, payloadStart + 6, payloadLen - 6)
                    when {
                        parsed == null -> Unit
                        parsed < 0 -> exifParseFailed = true
                        else -> {
                            orientation = parsed
                            sawExifOrientation = true
                        }
                    }
                } else if (marker in setOf(0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF)) {
                    sawSof = true
                    var validSof = false
                    if ((marker == 0xC0 || marker == 0xC2) && payloadLen >= 6) {
                        val precision = rawBytes[payloadStart].toInt() and 0xFF
                        val sofHeight = ((rawBytes[payloadStart + 1].toInt() and 0xFF) shl 8) or
                            (rawBytes[payloadStart + 2].toInt() and 0xFF)
                        val sofWidth = ((rawBytes[payloadStart + 3].toInt() and 0xFF) shl 8) or
                            (rawBytes[payloadStart + 4].toInt() and 0xFF)
                        val components = rawBytes[payloadStart + 5].toInt() and 0xFF
                        if (precision == 8 &&
                            sofHeight > 0 && sofWidth > 0 &&
                            (components == 1 || components == 3) &&
                            segLen == 8 + 3 * components
                        ) {
                            val hs = IntArray(components)
                            val vs = IntArray(components)
                            var hMax = 0
                            var vMax = 0
                            var compsOk = true
                            for (c in 0 until components) {
                                val compOff = payloadStart + 6 + c * 3
                                val hv = rawBytes[compOff + 1].toInt() and 0xFF
                                val h = (hv ushr 4) and 0x0F
                                val v = hv and 0x0F
                                val tq = rawBytes[compOff + 2].toInt() and 0xFF
                                if (h !in 1..4 || v !in 1..4 || tq > 3) {
                                    compsOk = false
                                    break
                                }
                                hs[c] = h
                                vs[c] = v
                                if (h > hMax) hMax = h
                                if (v > vMax) vMax = v
                            }
                            if (compsOk && hMax > 0 && vMax > 0) {
                                for (c in 0 until components) {
                                    if (hMax % hs[c] != 0 || vMax % vs[c] != 0) {
                                        compsOk = false
                                        break
                                    }
                                }
                                validSof = compsOk
                            }
                        }
                    }
                    sofSupported = validSof
                }
                pos += segLen
            }
            if (!sawSosOrEoi) {
                // Fail closed when header stream truncated or exceeded 256-segment cap before SOS.
                exifParseFailed = true
                sofSupported = false
            }
            return EncodedImageInspection(
                format = ImageContainerFormat.JPEG,
                stbCompatible = sawSof && sofSupported,
                exifOrientation = orientation,
                exifParseFailed = exifParseFailed,
            )
        }

        if (rawBytes.size >= 33 &&
            (rawBytes[0].toInt() and 0xFF) == 0x89 &&
            rawBytes[1] == 'P'.code.toByte() &&
            rawBytes[2] == 'N'.code.toByte() &&
            rawBytes[3] == 'G'.code.toByte() &&
            rawBytes[4] == 0x0D.toByte() &&
            rawBytes[5] == 0x0A.toByte() &&
            rawBytes[6] == 0x1A.toByte() &&
            rawBytes[7] == 0x0A.toByte()
        ) {
            var pos = 8
            val len = rawBytes.size
            var sawValidIhdr = false
            var sawIend = false
            var orientation = EXIF_ORIENTATION_NORMAL
            var exifParseFailed = false
            var totalChunks = 0
            var nonIdatChunks = 0

            while (pos + 12 <= len && totalChunks < 65536 && nonIdatChunks < 512) {
                val chunkLen = ((rawBytes[pos].toLong() and 0xFFL) shl 24) or
                    ((rawBytes[pos + 1].toLong() and 0xFFL) shl 16) or
                    ((rawBytes[pos + 2].toLong() and 0xFFL) shl 8) or
                    (rawBytes[pos + 3].toLong() and 0xFFL)
                val dataStart = pos + 8
                if (chunkLen < 0L || chunkLen > Int.MAX_VALUE.toLong() ||
                    dataStart.toLong() + chunkLen + 4L > len.toLong()
                ) {
                    break
                }
                val c0 = rawBytes[pos + 4].toInt() and 0xFF
                val c1 = rawBytes[pos + 5].toInt() and 0xFF
                val c2 = rawBytes[pos + 6].toInt() and 0xFF
                val c3 = rawBytes[pos + 7].toInt() and 0xFF
                val isFirstChunk = totalChunks == 0
                totalChunks++

                val isIdat = c0 == 'I'.code && c1 == 'D'.code && c2 == 'A'.code && c3 == 'T'.code
                if (!isIdat) {
                    nonIdatChunks++
                }

                if (isFirstChunk) {
                    // PNG spec requires IHDR as the very first chunk (rejects Apple CgBI).
                    if (c0 == 'I'.code && c1 == 'H'.code && c2 == 'D'.code && c3 == 'R'.code && chunkLen == 13L) {
                        val width = ((rawBytes[dataStart].toLong() and 0xFFL) shl 24) or
                            ((rawBytes[dataStart + 1].toLong() and 0xFFL) shl 16) or
                            ((rawBytes[dataStart + 2].toLong() and 0xFFL) shl 8) or
                            (rawBytes[dataStart + 3].toLong() and 0xFFL)
                        val height = ((rawBytes[dataStart + 4].toLong() and 0xFFL) shl 24) or
                            ((rawBytes[dataStart + 5].toLong() and 0xFFL) shl 16) or
                            ((rawBytes[dataStart + 6].toLong() and 0xFFL) shl 8) or
                            (rawBytes[dataStart + 7].toLong() and 0xFFL)
                        val bitDepth = rawBytes[dataStart + 8].toInt() and 0xFF
                        val colorType = rawBytes[dataStart + 9].toInt() and 0xFF
                        val compression = rawBytes[dataStart + 10].toInt() and 0xFF
                        val filter = rawBytes[dataStart + 11].toInt() and 0xFF
                        val interlace = rawBytes[dataStart + 12].toInt() and 0xFF
                        val validColorBitPair = when (colorType) {
                            0 -> bitDepth in setOf(1, 2, 4, 8, 16)
                            2, 4, 6 -> bitDepth == 8 || bitDepth == 16
                            3 -> bitDepth in setOf(1, 2, 4, 8)
                            else -> false
                        }
                        sawValidIhdr = width in 1L..Int.MAX_VALUE.toLong() &&
                            height in 1L..Int.MAX_VALUE.toLong() &&
                            validColorBitPair &&
                            compression == 0 &&
                            filter == 0 &&
                            (interlace == 0 || interlace == 1)
                    } else {
                        sawValidIhdr = false
                    }
                } else if (c0 == 'e'.code && c1 == 'X'.code && c2 == 'I'.code && c3 == 'f'.code) {
                    val parsed = parseTiffOrientation(rawBytes, dataStart, chunkLen.toInt())
                    when {
                        parsed == null -> Unit
                        parsed < 0 -> exifParseFailed = true
                        else -> orientation = parsed
                    }
                } else if (c0 == 'I'.code && c1 == 'E'.code && c2 == 'N'.code && c3 == 'D'.code) {
                    sawIend = true
                    break
                }
                pos = dataStart + chunkLen.toInt() + 4
            }
            if (!sawIend) {
                // Fail closed if truncated or chunk cap reached before IEND (could hide trailing eXIf).
                exifParseFailed = true
            }
            return EncodedImageInspection(
                format = ImageContainerFormat.PNG,
                stbCompatible = sawValidIhdr && sawIend,
                exifOrientation = orientation,
                exifParseFailed = exifParseFailed,
            )
        }

        return EncodedImageInspection(
            format = ImageContainerFormat.OTHER,
            stbCompatible = false,
            exifOrientation = EXIF_ORIENTATION_NORMAL,
        )
    }

    /**
     * Pure-Kotlin decision policy for [prepareImage]:
     * - Passthrough original bytes with zero re-encoding when `sampleSize == 1`,
     *   no scaling is needed (`scaled == decoded`), payload is within
     *   [maxPassthroughBytes], container is an `stb_image`-compatible JPEG/PNG,
     *   and no EXIF orientation transform is needed.
     * - Otherwise re-encode as JPEG quality [JPEG_REENCODE_QUALITY] (92) after
     *   applying any EXIF rotation/flip and scaling.
     */
    internal fun decideImageEncodePlan(
        rawBytes: ByteArray,
        sampleSize: Int,
        decodedWidth: Int,
        decodedHeight: Int,
        scaledWidth: Int,
        scaledHeight: Int,
        exifOrientationOverride: Int? = null,
        maxPassthroughBytes: Long = MAX_PASSTHROUGH_BYTES,
        precomputedInspection: EncodedImageInspection? = null,
    ): ImageEncodePlan {
        val inspection = precomputedInspection ?: inspectEncodedImage(rawBytes)
        val effectiveOrientation = exifOrientationOverride
            ?.takeIf { it in 1..8 }
            ?: inspection.exifOrientation
        val needsTransform = effectiveOrientation != EXIF_ORIENTATION_NORMAL

        val reason = when {
            rawBytes.isEmpty() -> "empty-input"
            sampleSize != 1 -> "subsampled"
            needsTransform -> "exif-orientation-$effectiveOrientation"
            inspection.exifParseFailed -> "exif-parse-fallback"
            scaledWidth != decodedWidth || scaledHeight != decodedHeight -> "resized"
            rawBytes.size.toLong() > maxPassthroughBytes -> "oversized-raw"
            inspection.format == ImageContainerFormat.OTHER -> "convert-format"
            !inspection.stbCompatible -> "unsupported-subformat"
            else -> "passthrough-${inspection.format.name.lowercase(Locale.ROOT)}"
        }

        val passthrough = reason.startsWith("passthrough-")
        return ImageEncodePlan(
            action = if (passthrough) ImageEncodeAction.PASSTHROUGH_RAW else ImageEncodeAction.REENCODE_JPEG,
            jpegQuality = JPEG_REENCODE_QUALITY,
            exifOrientation = effectiveOrientation,
            needsTransform = needsTransform,
            reason = reason,
        )
    }

    private fun downscaleForChatPreview(source: Bitmap, maxSidePx: Int = PASSTHROUGH_PREVIEW_MAX_PX): Bitmap {
        val maxSide = maxOf(source.width, source.height)
        if (maxSide <= maxSidePx) return source
        val scale = maxSidePx.toFloat() / maxSide.toFloat()
        val (pw, ph) = computeScaledDimensions(source.width, source.height, scale)
        return Bitmap.createScaledBitmap(source, pw, ph, true)
    }

    private fun readPlatformExifOrientationIfNeeded(
        rawBytes: ByteArray,
        inspection: EncodedImageInspection,
    ): Int? {
        if (inspection.format != ImageContainerFormat.OTHER && !inspection.exifParseFailed) {
            return null
        }
        return runCatching {
            val exif = ExifInterface(ByteArrayInputStream(rawBytes))
            val ori = exif.getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL,
            )
            if (ori in 1..8) ori else EXIF_ORIENTATION_NORMAL
        }.getOrNull()
    }

    private fun applyExifOrientation(bitmap: Bitmap, orientation: Int): Bitmap {
        val matrix = Matrix()
        when (orientation) {
            EXIF_ORIENTATION_FLIP_HORIZONTAL -> matrix.setScale(-1f, 1f)
            EXIF_ORIENTATION_ROTATE_180 -> matrix.setRotate(180f)
            EXIF_ORIENTATION_FLIP_VERTICAL -> {
                matrix.setRotate(180f)
                matrix.postScale(-1f, 1f)
            }
            EXIF_ORIENTATION_TRANSPOSE -> {
                matrix.setRotate(90f)
                matrix.postScale(-1f, 1f)
            }
            EXIF_ORIENTATION_ROTATE_90 -> matrix.setRotate(90f)
            EXIF_ORIENTATION_TRANSVERSE -> {
                matrix.setRotate(-90f)
                matrix.postScale(-1f, 1f)
            }
            EXIF_ORIENTATION_ROTATE_270 -> matrix.setRotate(-90f)
            else -> return bitmap
        }
        val transformed = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        if (transformed !== bitmap) {
            bitmap.recycle()
        }
        return transformed
    }

    private const val RGB_EXTRACT_STRIP_ROWS = 256

    internal fun shouldExtractDirectRgb(action: ImageEncodeAction, preferRawRgb: Boolean): Boolean =
        preferRawRgb && action == ImageEncodeAction.REENCODE_JPEG

    internal fun packArgbRowSliceToRgb(
        argbPixels: IntArray,
        pixelCount: Int,
        outRgb: ByteArray,
        outByteOffset: Int,
    ) {
        var dst = outByteOffset
        for (i in 0 until pixelCount) {
            val px = argbPixels[i]
            outRgb[dst] = ((px ushr 16) and 0xFF).toByte()
            outRgb[dst + 1] = ((px ushr 8) and 0xFF).toByte()
            outRgb[dst + 2] = (px and 0xFF).toByte()
            dst += 3
        }
    }

    internal fun packArgbToRgb(argbPixels: IntArray, width: Int, height: Int): ByteArray {
        require(width > 0 && height > 0) { "Invalid dimensions: ${width}x${height}" }
        val pixelCount = width.toLong() * height.toLong()
        require(pixelCount <= argbPixels.size.toLong()) {
            "Pixel buffer too small (${argbPixels.size}) for ${width}x${height}"
        }
        val out = ByteArray((pixelCount * 3L).toInt())
        packArgbRowSliceToRgb(argbPixels, pixelCount.toInt(), out, 0)
        return out
    }

    private fun extractRgbBytes(bitmap: Bitmap): ByteArray {
        val w = bitmap.width
        val h = bitmap.height
        val totalBytes = w.toLong() * h.toLong() * 3L
        require(w > 0 && h > 0 && totalBytes <= Int.MAX_VALUE) {
            "Invalid bitmap dimensions for RGB extraction: ${w}x${h}"
        }
        val argbBitmap = if (bitmap.config == Bitmap.Config.ARGB_8888) {
            bitmap
        } else {
            bitmap.copy(Bitmap.Config.ARGB_8888, false)
                ?: throw RuntimeException("Failed to convert bitmap to ARGB_8888")
        }
        try {
            val out = ByteArray(totalBytes.toInt())
            val stripRows = minOf(h, RGB_EXTRACT_STRIP_ROWS)
            val stripBuf = IntArray(w * stripRows)
            var y = 0
            var outOffset = 0
            while (y < h) {
                val rows = minOf(stripRows, h - y)
                argbBitmap.getPixels(stripBuf, 0, w, 0, y, w, rows)
                val count = w * rows
                packArgbRowSliceToRgb(stripBuf, count, out, outOffset)
                outOffset += count * 3
                y += rows
            }
            return out
        } finally {
            if (argbBitmap !== bitmap && !argbBitmap.isRecycled) {
                argbBitmap.recycle()
            }
        }
    }

    fun prepareImage(
        context: Context,
        uri: Uri,
        prompt: String,
        preferRawRgb: Boolean = false,
    ): PreparedImage {
        val startNs = System.nanoTime()
        val rawBytes = readBoundedImageBytes(context, uri)
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, bounds)
        val rawWidth = bounds.outWidth
        val rawHeight = bounds.outHeight
        if (rawWidth <= 0 || rawHeight <= 0) {
            throw RuntimeException(context.getString(R.string.error_decode_image))
        }
        val sampleSize = ShareIntentParser.computeBoundedSampleSize(rawWidth, rawHeight)
        val scaleFactor = LlamaEngine.getImageScaleFactor(context.applicationContext)
        val inspection = inspectEncodedImage(rawBytes)
        val platformExif = readPlatformExifOrientationIfNeeded(rawBytes, inspection)
        val (estScaledWidth, estScaledHeight) = computeScaledDimensions(rawWidth, rawHeight, scaleFactor)
        val plan = decideImageEncodePlan(
            rawBytes = rawBytes,
            sampleSize = sampleSize,
            decodedWidth = rawWidth,
            decodedHeight = rawHeight,
            scaledWidth = estScaledWidth,
            scaledHeight = estScaledHeight,
            exifOrientationOverride = platformExif,
            precomputedInspection = inspection,
        )

        val previewBitmap: Bitmap
        val outBytes: ByteArray
        var rawRgbBytes: ByteArray? = null
        var rawRgbWidth = 0
        var rawRgbHeight = 0
        val srcWidth: Int
        val srcHeight: Int
        val outWidth: Int
        val outHeight: Int

        if (plan.action == ImageEncodeAction.PASSTHROUGH_RAW) {
            // Fast path: keep original JPEG/PNG bytes untouched (zero re-encode)
            // and decode only a lightweight preview bitmap for the chat bubble.
            val previewOpts = BitmapFactory.Options().apply {
                inSampleSize = computeThumbnailSampleSize(rawWidth, rawHeight, PASSTHROUGH_PREVIEW_MAX_PX)
                inPreferredConfig = Bitmap.Config.RGB_565
            }
            previewBitmap = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, previewOpts)
                ?: throw RuntimeException(context.getString(R.string.error_decode_image))
            outBytes = rawBytes
            srcWidth = rawWidth
            srcHeight = rawHeight
            outWidth = rawWidth
            outHeight = rawHeight
        } else {
            val decodeOpts = BitmapFactory.Options().apply { inSampleSize = sampleSize }
            val decoded = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, decodeOpts)
                ?: throw RuntimeException(context.getString(R.string.error_decode_image))
            var oriented: Bitmap? = null
            var modelBitmap: Bitmap? = null
            var preview: Bitmap? = null
            try {
                oriented = if (plan.needsTransform) {
                    applyExifOrientation(decoded, plan.exifOrientation)
                } else {
                    decoded
                }
                val (scaledWidth, scaledHeight) = computeScaledDimensions(oriented.width, oriented.height, scaleFactor)
                modelBitmap = if (scaledWidth == oriented.width && scaledHeight == oriented.height) {
                    oriented
                } else {
                    Bitmap.createScaledBitmap(oriented, scaledWidth, scaledHeight, true)
                }
                val encoded: ByteArray
                if (shouldExtractDirectRgb(plan.action, preferRawRgb)) {
                    // Direct RGB24 handoff to JNI mtmd_bitmap_init(): avoids
                    // Bitmap.compress(JPEG) + native JPEG re-decode round-trip.
                    rawRgbBytes = extractRgbBytes(modelBitmap)
                    rawRgbWidth = scaledWidth
                    rawRgbHeight = scaledHeight
                    encoded = ByteArray(0)
                } else {
                    val stream = ByteArrayOutputStream()
                    val compressed = modelBitmap.compress(Bitmap.CompressFormat.JPEG, plan.jpegQuality, stream)
                    if (!compressed) {
                        throw RuntimeException(context.getString(R.string.error_decode_image))
                    }
                    encoded = stream.toByteArray()
                }
                if (modelBitmap !== oriented) {
                    modelBitmap.recycle()
                }
                modelBitmap = null
                preview = downscaleForChatPreview(oriented)
                srcWidth = oriented.width
                srcHeight = oriented.height
                if (preview !== oriented) {
                    oriented.recycle()
                }
                oriented = null
                previewBitmap = preview
                outBytes = encoded
                outWidth = scaledWidth
                outHeight = scaledHeight
            } catch (t: Throwable) {
                if (modelBitmap != null && modelBitmap !== oriented && modelBitmap !== decoded && !modelBitmap.isRecycled) {
                    modelBitmap.recycle()
                }
                if (preview != null && preview !== oriented && preview !== decoded && !preview.isRecycled) {
                    preview.recycle()
                }
                if (oriented != null && oriented !== decoded && !oriented.isRecycled) {
                    oriented.recycle()
                }
                if (!decoded.isRecycled) {
                    decoded.recycle()
                }
                throw t
            }
        }

        val payloadKB = ((rawRgbBytes?.size ?: outBytes.size) / 1024)
        val prepMs = (System.nanoTime() - startNs) / 1_000_000
        Log.i(
            TAG,
            "prepareImage: action=${plan.action} directRgb=${rawRgbBytes != null} reason=${plan.reason} " +
                "src=${srcWidth}x${srcHeight} out=${outWidth}x${outHeight} " +
                "exif=${plan.exifOrientation} inKB=${rawBytes.size / 1024} " +
                "outKB=$payloadKB prepMs=$prepMs",
        )
        val imageInfo = context.getString(
            R.string.image_info_scaled,
            srcWidth,
            srcHeight,
            outWidth,
            outHeight,
            payloadKB,
        )
        return PreparedImage(
            prompt = prompt,
            bytes = outBytes,
            bitmap = previewBitmap,
            info = imageInfo,
            preparationMs = prepMs,
            rawRgbBytes = rawRgbBytes,
            rawRgbWidth = rawRgbWidth,
            rawRgbHeight = rawRgbHeight,
            replayableBytes = rawRgbBytes?.let { rawBytes },
        )
    }

    /**
     * Decodes a lightweight preview thumbnail plus original dimensions off the
     * main thread for staging in the composer attachment bar.
     */
    fun decodeStagedImagePreview(
        context: Context,
        uri: Uri,
        targetMaxPx: Int = 144,
    ): StagedImagePreview {
        val displayName = getFileName(context, uri)
        val rawBytes = readBoundedImageBytes(context, uri)
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, bounds)
        val origWidth = bounds.outWidth
        val origHeight = bounds.outHeight
        if (origWidth <= 0 || origHeight <= 0) {
            throw RuntimeException(context.getString(R.string.error_decode_image))
        }
        val inspection = inspectEncodedImage(rawBytes)
        val orientation = readPlatformExifOrientationIfNeeded(rawBytes, inspection)
            ?: inspection.exifOrientation
        val swapAxes = orientation in EXIF_ORIENTATION_TRANSPOSE..EXIF_ORIENTATION_ROTATE_270
        val sampleSize = computeThumbnailSampleSize(origWidth, origHeight, targetMaxPx)
        val decodeOpts = BitmapFactory.Options().apply {
            inSampleSize = sampleSize
            inPreferredConfig = Bitmap.Config.RGB_565
        }
        val decoded = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, decodeOpts)
            ?: throw RuntimeException(context.getString(R.string.error_decode_image))
        val maxSide = maxOf(decoded.width, decoded.height)
        val capPx = (targetMaxPx * 2).coerceAtLeast(96)
        val thumbnail = if (maxSide > capPx) {
            val scale = capPx.toFloat() / maxSide.toFloat()
            val (tw, th) = computeScaledDimensions(decoded.width, decoded.height, scale)
            Bitmap.createScaledBitmap(decoded, tw, th, true).also {
                if (it !== decoded) decoded.recycle()
            }
        } else {
            decoded
        }
        return StagedImagePreview(
            uri = uri,
            displayName = displayName,
            originalWidth = if (swapAxes) origHeight else origWidth,
            originalHeight = if (swapAxes) origWidth else origHeight,
            thumbnail = applyExifOrientation(thumbnail, orientation),
        )
    }
}
