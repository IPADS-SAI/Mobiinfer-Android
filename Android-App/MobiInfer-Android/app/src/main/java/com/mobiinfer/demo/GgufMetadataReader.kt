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
    private const val MAX_STRING_VALUE_LENGTH = 4096L
    private const val MAX_METADATA_KV = 100_000L
    private const val MAX_ARRAY_ITEMS = 50_000_000L
    private const val MAX_SKIP_BYTES = 512L * 1024 * 1024

    data class Metadata(
        val architecture: String? = null,
        val name: String? = null,
        val basename: String? = null,
        val supportsThinking: Boolean = false,
        val fileType: Int? = null,
        val type: String? = null,
        val tensorCount: Long = 0L,
        val splitIndex: Int? = null,
        val splitCount: Int? = null,
        val totalTensors: Long? = null,
        val alignment: Long = 32L,
    )

    fun read(file: File): Metadata? {
        if (!file.isFile || !file.canRead() || file.length() < 4L) return null
        return try {
            BufferedInputStream(FileInputStream(file), 64 * 1024).use { input ->
                read(input)
            }
        } catch (_: java.io.IOException) {
            null
        } catch (_: SecurityException) {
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
        var supportsThinking = false
        var fileType: Int? = null
        var type: String? = null
        var splitIndex: Int? = null
        var splitCount: Int? = null
        var totalTensors: Long? = null
        var alignment = 32L

        for (i in 0 until kvCount) {
            val keyLen = readUInt64(input)
            if (keyLen <= 0L || keyLen > MAX_KEY_LENGTH) return null
            val key = readStringBytes(input, keyLen.toInt())
            val valueType = readUInt32(input).toInt()
            when (key) {
                "general.alignment" -> {
                    alignment = readWantedUint32(input, valueType) ?: return null
                    if (alignment <= 0 || alignment and (alignment - 1) != 0L) return null
                }
                "general.type" -> type = readWantedString(input, valueType)
                "split.no", "split.count" -> {
                    if (valueType != TYPE_UINT16) return null
                    val number = readByte(input) or (readByte(input) shl 8)
                    if (key == "split.no") splitIndex = number else splitCount = number
                }
                "split.tensors.count" -> totalTensors = readWantedUint32(input, valueType) ?: return null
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
                    val value = readWantedString(input, valueType, 1024L * 1024)
                    supportsThinking = value?.contains("enable_thinking", ignoreCase = true) == true
                }
                else -> skipValue(input, valueType)
            }
        }
        return Metadata(
            architecture = architecture?.trim()?.takeIf { it.isNotEmpty() },
            name = name?.trim()?.takeIf { it.isNotEmpty() },
            basename = basename?.trim()?.takeIf { it.isNotEmpty() },
            supportsThinking = supportsThinking,
            fileType = fileType,
            type = type?.trim(),
            tensorCount = tensorCount,
            splitIndex = splitIndex,
            splitCount = splitCount,
            totalTensors = totalTensors,
            alignment = alignment,
        )
    }

    private class HeaderStream(private val source: FileInputStream) : BufferedInputStream(source, 64 * 1024) {
        val offset: Long get() = source.channel.position() - (count - pos)
    }

    /**
     * Check the tensor table before publishing a newly imported file. The native
     * loader validates the exact quantization layout when the model is opened.
     */
    internal fun hasTensorData(file: File, checkCancelled: () -> Unit = {}): Boolean {
        val length = file.length()
        return try {
            HeaderStream(FileInputStream(file)).use { input ->
                val metadata = read(input) ?: return false
                // gguf-split --no-tensor-first-split can put just metadata
                // in the first shard. LocalGgufParts verifies the complete set.
                if (metadata.tensorCount == 0L) {
                    return metadata.splitIndex == 0 && (metadata.splitCount ?: 0) > 1 &&
                        (metadata.totalTensors ?: 0L) > 0L && input.offset <= length
                }
                if (metadata.tensorCount !in 1L..1_000_000L) return false
                var required = 0L
                repeat(metadata.tensorCount.toInt()) {
                    checkCancelled()
                    val nameLength = readUInt64(input)
                    if (nameLength !in 1..MAX_KEY_LENGTH) return false
                    skipFully(input, nameLength)
                    val dimensions = readUInt32(input)
                    if (dimensions !in 1..4) return false
                    var elements = 1L
                    repeat(dimensions.toInt()) {
                        val size = readUInt64(input)
                        if (size <= 0L || size > Long.MAX_VALUE / elements) return false
                        elements *= size
                    }
                    val type = readUInt32(input)
                    // ggml_type values supported by this build (ggml.h).
                    if (type !in 0L..49L || type in 4L..5L || type in 31L..33L || type in 36L..38L) return false
                    val offset = readUInt64(input)
                    if (offset < 0L || offset % metadata.alignment != 0L) return false
                    val bytes = when (type) {
                        0L, 26L -> Math.multiplyExact(elements, 4L) // F32, I32
                        1L, 25L, 30L -> Math.multiplyExact(elements, 2L) // F16, I16, BF16
                        24L -> elements // I8
                        27L, 28L -> Math.multiplyExact(elements, 8L) // I64, F64
                        else -> (elements - 1) / 8 + 1 // lower bound for packed weights
                    }
                    required = maxOf(required, Math.addExact(offset, bytes))
                }
                val dataStart = (input.offset + metadata.alignment - 1) and -metadata.alignment
                dataStart <= length && required <= length - dataStart
            }
        } catch (_: java.io.IOException) {
            false
        } catch (_: SecurityException) {
            false
        } catch (_: ArithmeticException) {
            false
        }
    }

    private fun readWantedString(
        input: InputStream, valueType: Int, limit: Long = MAX_STRING_VALUE_LENGTH,
    ): String? {
        if (valueType != TYPE_STRING) {
            skipValue(input, valueType)
            return null
        }
        val len = readUInt64(input)
        if (len < 0L || len > MAX_SKIP_BYTES) throw EOFException("Invalid metadata string length")
        if (len > limit) {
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
        while (remaining > 0L) {
            val skipped = input.skip(remaining)
            if (skipped > 0L) {
                remaining -= skipped
                continue
            }
            if (input.read() < 0) throw EOFException("Unexpected end of GGUF metadata")
            remaining--
        }
    }
}
