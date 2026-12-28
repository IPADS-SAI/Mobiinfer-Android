package com.mobiinfer.demo

import java.io.BufferedInputStream
import java.io.EOFException
import java.io.File
import java.io.FileInputStream
import java.io.InputStream

/**
 * Minimal GGUF header/metadata reader used to identify user-supplied local
 * models dropped into the active model storage directory.
 *
 * Only the few text metadata fields needed by the app are decoded:
 * - general.architecture
 * - general.name / general.basename
 * - general.file_type (llama_ftype fallback for quant label when filename omits it)
 * - tokenizer.chat_template (used to detect `enable_thinking` support)
 *
 * All other metadata values (including large tokenizer vocab arrays) are
 * skipped without allocating them. Pure JVM code, unit-testable without
 * Android framework dependencies.
 */
object GgufMetadataReader {
    private const val MAGIC_0 = 'G'.code
    private const val MAGIC_1 = 'G'.code
    private const val MAGIC_2 = 'U'.code
    private const val MAGIC_3 = 'F'.code

    private const val TYPE_UINT8 = 0
    private const val TYPE_INT8 = 1
    private const val TYPE_UINT16 = 2
    private const val TYPE_INT16 = 3
    private const val TYPE_UINT32 = 4
    private const val TYPE_INT32 = 5
    private const val TYPE_FLOAT32 = 6
    private const val TYPE_BOOL = 7
    private const val TYPE_STRING = 8
    private const val TYPE_ARRAY = 9
    private const val TYPE_UINT64 = 10
    private const val TYPE_INT64 = 11
    private const val TYPE_FLOAT64 = 12

    private const val MAX_KEY_LENGTH = 4096L
    private const val MAX_STRING_VALUE_LENGTH = 16L * 1024 * 1024
    private const val MAX_METADATA_KV = 100_000L
    private const val MAX_ARRAY_ITEMS = 50_000_000L
    private const val MAX_SKIP_BYTES = 512L * 1024 * 1024

    data class Metadata(
        val architecture: String? = null,
        val name: String? = null,
        val basename: String? = null,
        val chatTemplate: String? = null,
        val fileType: Int? = null,
    ) {
        val supportsThinking: Boolean
            get() = chatTemplate?.contains("enable_thinking", ignoreCase = true) == true
    }

    fun read(file: File): Metadata? {
        if (!file.isFile || !file.canRead() || file.length() < 4L) return null
        return try {
            BufferedInputStream(FileInputStream(file), 64 * 1024).use { input ->
                read(input)
            }
        } catch (_: Throwable) {
            null
        }
    }

    internal fun read(input: InputStream): Metadata? {
        if (readByte(input) != MAGIC_0 || readByte(input) != MAGIC_1 ||
            readByte(input) != MAGIC_2 || readByte(input) != MAGIC_3
        ) {
            return null
        }
        val version = readUInt32(input)
        if (version !in 2L..3L) return null
        val tensorCount = readUInt64(input)
        val kvCount = readUInt64(input)
        if (tensorCount < 0L || kvCount < 0L || kvCount > MAX_METADATA_KV) return null

        var architecture: String? = null
        var name: String? = null
        var basename: String? = null
        var chatTemplate: String? = null
        var fileType: Int? = null

        for (i in 0 until kvCount) {
            val keyLen = readUInt64(input)
            if (keyLen <= 0L || keyLen > MAX_KEY_LENGTH) return null
            val key = readStringBytes(input, keyLen.toInt())
            val valueType = readUInt32(input).toInt()
            when (key) {
                "general.architecture" -> {
                    val value = readWantedString(input, valueType)
                    if (value != null) architecture = value
                }
                "general.name" -> {
                    val value = readWantedString(input, valueType)
                    if (value != null) name = value
                }
                "general.basename" -> {
                    val value = readWantedString(input, valueType)
                    if (value != null) basename = value
                }
                "general.file_type" -> {
                    val value = readWantedUint32(input, valueType)
                    if (value != null && value in 0L..Int.MAX_VALUE.toLong()) fileType = value.toInt()
                }
                "tokenizer.chat_template" -> {
                    val value = readWantedString(input, valueType)
                    if (value != null) chatTemplate = value
                }
                else -> skipValue(input, valueType)
            }
        }
        return Metadata(
            architecture = architecture?.trim()?.takeIf { it.isNotEmpty() },
            name = name?.trim()?.takeIf { it.isNotEmpty() },
            basename = basename?.trim()?.takeIf { it.isNotEmpty() },
            chatTemplate = chatTemplate?.takeIf { it.isNotEmpty() },
            fileType = fileType,
        )
    }

    private fun readWantedString(input: InputStream, valueType: Int): String? {
        if (valueType != TYPE_STRING) {
            skipValue(input, valueType)
            return null
        }
        val len = readUInt64(input)
        if (len < 0L) return null
        if (len > MAX_STRING_VALUE_LENGTH) {
            skipFully(input, len)
            return null
        }
        return readStringBytes(input, len.toInt())
    }

    private fun readWantedUint32(input: InputStream, valueType: Int): Long? {
        if (valueType != TYPE_UINT32 && valueType != TYPE_INT32) {
            skipValue(input, valueType)
            return null
        }
        return readUInt32(input)
    }

    private fun skipValue(input: InputStream, valueType: Int) {
        when (valueType) {
            TYPE_UINT8, TYPE_INT8, TYPE_BOOL -> skipFully(input, 1L)
            TYPE_UINT16, TYPE_INT16 -> skipFully(input, 2L)
            TYPE_UINT32, TYPE_INT32, TYPE_FLOAT32 -> skipFully(input, 4L)
            TYPE_UINT64, TYPE_INT64, TYPE_FLOAT64 -> skipFully(input, 8L)
            TYPE_STRING -> {
                val len = readUInt64(input)
                if (len < 0L || len > MAX_SKIP_BYTES) throw EOFException("Invalid GGUF string length")
                skipFully(input, len)
            }
            TYPE_ARRAY -> skipArray(input)
            else -> throw EOFException("Unknown GGUF value type $valueType")
        }
    }

    private fun skipArray(input: InputStream) {
        val elementType = readUInt32(input).toInt()
        val count = readUInt64(input)
        if (count < 0L || count > MAX_ARRAY_ITEMS) throw EOFException("Invalid GGUF array count")
        if (elementType == TYPE_STRING) {
            for (i in 0 until count) {
                val len = readUInt64(input)
                if (len < 0L || len > MAX_SKIP_BYTES) throw EOFException("Invalid GGUF string length")
                skipFully(input, len)
            }
            return
        }
        val elementSize = when (elementType) {
            TYPE_UINT8, TYPE_INT8, TYPE_BOOL -> 1L
            TYPE_UINT16, TYPE_INT16 -> 2L
            TYPE_UINT32, TYPE_INT32, TYPE_FLOAT32 -> 4L
            TYPE_UINT64, TYPE_INT64, TYPE_FLOAT64 -> 8L
            else -> throw EOFException("Unsupported GGUF array element type $elementType")
        }
        val total = try {
            Math.multiplyExact(count, elementSize)
        } catch (_: ArithmeticException) {
            throw EOFException("Invalid GGUF array byte size")
        }
        if (total > MAX_SKIP_BYTES) throw EOFException("GGUF array too large to skip")
        skipFully(input, total)
    }

    private fun readStringBytes(input: InputStream, length: Int): String {
        if (length == 0) return ""
        val bytes = ByteArray(length)
        var offset = 0
        while (offset < length) {
            val read = input.read(bytes, offset, length - offset)
            if (read < 0) throw EOFException("Unexpected end of GGUF metadata")
            offset += read
        }
        return String(bytes, Charsets.UTF_8)
    }

    private fun readByte(input: InputStream): Int {
        val value = input.read()
        if (value < 0) throw EOFException("Unexpected end of GGUF header")
        return value
    }

    private fun readUInt32(input: InputStream): Long =
        readByte(input).toLong() or
            (readByte(input).toLong() shl 8) or
            (readByte(input).toLong() shl 16) or
            (readByte(input).toLong() shl 24)

    private fun readUInt64(input: InputStream): Long {
        val b0 = readByte(input).toLong()
        val b1 = readByte(input).toLong() shl 8
        val b2 = readByte(input).toLong() shl 16
        val b3 = readByte(input).toLong() shl 24
        val b4 = readByte(input).toLong() shl 32
        val b5 = readByte(input).toLong() shl 40
        val b6 = readByte(input).toLong() shl 48
        val b7 = readByte(input).toLong() shl 56
        return b0 or b1 or b2 or b3 or b4 or b5 or b6 or b7
    }

    private fun skipFully(input: InputStream, count: Long) {
        var remaining = count
        val buffer = ByteArray(16 * 1024)
        while (remaining > 0L) {
            val skipped = input.skip(remaining)
            if (skipped > 0L) {
                remaining -= skipped
                continue
            }
            val chunk = minOf(buffer.size.toLong(), remaining).toInt()
            val read = input.read(buffer, 0, chunk)
            if (read < 0) throw EOFException("Unexpected end of GGUF metadata")
            remaining -= read.toLong()
        }
    }
}