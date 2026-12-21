package com.mobiinfer.demo

import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.provider.OpenableColumns
import android.util.Log
import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.util.Locale
import kotlin.math.roundToInt

/**
 * Decoded, scaled, and PNG-encoded image ready for native VLM prefill.
 */
internal data class PreparedImage(
    val prompt: String,
    val bytes: ByteArray,
    val bitmap: Bitmap,
    val info: String,
    val preparationMs: Long,
)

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

    fun prepareImage(context: Context, uri: Uri, prompt: String): PreparedImage {
        val startNs = System.nanoTime()
        val rawBytes = readBoundedImageBytes(context, uri)
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, bounds)
        val sampleSize = ShareIntentParser.computeBoundedSampleSize(bounds.outWidth, bounds.outHeight)
        val decodeOpts = BitmapFactory.Options().apply { inSampleSize = sampleSize }
        val bitmap = BitmapFactory.decodeByteArray(rawBytes, 0, rawBytes.size, decodeOpts)
            ?: throw RuntimeException(context.getString(R.string.error_decode_image))
        val scaleFactor = LlamaEngine.getImageScaleFactor(context.applicationContext)
        val (scaledWidth, scaledHeight) = computeScaledDimensions(bitmap.width, bitmap.height, scaleFactor)
        val modelBitmap = if (scaledWidth == bitmap.width && scaledHeight == bitmap.height) {
            bitmap
        } else {
            Bitmap.createScaledBitmap(bitmap, scaledWidth, scaledHeight, true)
        }
        val stream = ByteArrayOutputStream()
        modelBitmap.compress(Bitmap.CompressFormat.PNG, 100, stream)
        if (modelBitmap !== bitmap) modelBitmap.recycle()
        val bytes = stream.toByteArray()
        val imageInfo = context.getString(
            R.string.image_info_scaled,
            bitmap.width,
            bitmap.height,
            scaledWidth,
            scaledHeight,
            bytes.size / 1024,
        )
        return PreparedImage(
            prompt = prompt,
            bytes = bytes,
            bitmap = bitmap,
            info = imageInfo,
            preparationMs = (System.nanoTime() - startNs) / 1_000_000,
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
            originalWidth = origWidth,
            originalHeight = origHeight,
            thumbnail = thumbnail,
        )
    }
}
