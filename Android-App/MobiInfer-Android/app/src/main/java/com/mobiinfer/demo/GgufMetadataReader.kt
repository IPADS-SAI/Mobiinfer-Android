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
 * Only the metadata fields needed by the app are decoded, including:
 * - general.architecture
 * - general.name / general.basename
 * - general.file_type (llama_ftype fallback for quant label when filename omits it)
 * - voxcpm.model_version (float32 acoustic model version)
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
        val voxCpmModelVersion: Float? = null,
        val promptCacheTimesteps: Long? = null,
        val contextLength: Int? = null,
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

    internal fun read(input: InputStream, checkCancelled: () -> Unit = {}): Metadata? {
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
        var voxCpmModelVersion: Float? = null
        var promptCacheTimesteps: Long? = null
        var contextLength: Int? = null

        for (i in 0 until kvCount) {
            checkCancelled()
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
                "mtmd.prompt_cache.n_timesteps" -> {
                    if (valueType == TYPE_INT32) promptCacheTimesteps = readUInt32(input)
                    else skipValue(input, valueType, checkCancelled)
                }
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
                "voxcpm.model_version" -> {
                    if (valueType == TYPE_FLOAT32) {
                        voxCpmModelVersion = Float.fromBits(readUInt32(input).toInt())
                    } else {
                        skipValue(input, valueType, checkCancelled)
                    }
                }
                "tokenizer.chat_template" -> {
                    val value = readWantedString(input, valueType, 1024L * 1024)
                    supportsThinking = value?.contains("enable_thinking", ignoreCase = true) == true
                }
                else -> {
                    if (key.endsWith(".context_length")) {
                        val value = readWantedUint32(input, valueType)
                        if (value != null && value in 1L..Int.MAX_VALUE.toLong()) {
                            contextLength = value.toInt()
                        }
                    } else {
                        skipValue(input, valueType, checkCancelled)
                    }
                }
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
            voxCpmModelVersion = voxCpmModelVersion,
            promptCacheTimesteps = promptCacheTimesteps,
            contextLength = contextLength,
        )
    }

    private class HeaderStream(private val source: FileInputStream) : BufferedInputStream(source, 64 * 1024) {
        val offset: Long get() = source.channel.position() - (count - pos)
    }

    // Values from ggml_blck_size and ggml_type_size. Verify against a host
    // build with scripts/ci/check-android-gguf-layouts.py after GGML changes.
    private data class Block(val elements: Int, val bytes: Int)
    private val blocks = mapOf(
        0L to Block(1, 4), // F32
        1L to Block(1, 2), // F16
        2L to Block(32, 18), // Q4_0
        3L to Block(32, 20), // Q4_1
        6L to Block(32, 22), // Q5_0
        7L to Block(32, 24), // Q5_1
        8L to Block(32, 34), // Q8_0
        9L to Block(32, 36), // Q8_1
        10L to Block(256, 84), // Q2_K
        11L to Block(256, 110), // Q3_K
        12L to Block(256, 144), // Q4_K
        13L to Block(256, 176), // Q5_K
        14L to Block(256, 210), // Q6_K
        15L to Block(256, 292), // Q8_K
        16L to Block(256, 66), // IQ2_XXS
        17L to Block(256, 74), // IQ2_XS
        18L to Block(256, 98), // IQ3_XXS
        19L to Block(256, 50), // IQ1_S
        20L to Block(32, 18), // IQ4_NL
        21L to Block(256, 110), // IQ3_S
        22L to Block(256, 82), // IQ2_S
        23L to Block(256, 136), // IQ4_XS
        24L to Block(1, 1), // I8
        25L to Block(1, 2), // I16
        26L to Block(1, 4), // I32
        27L to Block(1, 8), // I64
        28L to Block(1, 8), // F64
        29L to Block(256, 56), // IQ1_M
        30L to Block(1, 2), // BF16
        34L to Block(256, 54), // TQ1_0
        35L to Block(256, 66), // TQ2_0
        39L to Block(32, 17), // MXFP4
        40L to Block(64, 36), // NVFP4
        41L to Block(128, 18), // Q1_0
        42L to Block(64, 18), // Q2_0
        43L to Block(32, 10), // IQ2_NL
        44L to Block(32, 14), // IQ3_NL
        45L to Block(16, 5), // IQ2_NL_G16
        46L to Block(16, 7), // IQ3_NL_G16
        47L to Block(16, 11), // IQ5_NL_G16
        48L to Block(128, 66), // TQ4_0
        49L to Block(128, 50), // TQ3_0
    )

    private fun align(offset: Long, alignment: Long) =
        Math.addExact(offset, alignment - 1) and -alignment

    private val promptCacheTensors = setOf(
        "prompt_cache.spk_cb",
        "prompt_cache.conformer_cnn_cache", "prompt_cache.conformer_att_cache",
        "prompt_cache.estimator_cnn_cache", "prompt_cache.estimator_att_cache",
    )

    internal fun hasNt2PromptCache(file: File): Boolean =
        hasTensorData(file, checkNt2PromptCache = true)

    /** Validate the tensor table without reading or allocating the weights. */
    internal fun hasTensorData(
        file: File,
        checkCancelled: () -> Unit = {},
        splitNames: MutableSet<String>? = null,
        checkNt2PromptCache: Boolean = false,
    ): Boolean {
        val length = file.length()
        return try {
            HeaderStream(FileInputStream(file)).use { input ->
                val metadata = read(input, checkCancelled) ?: return false
                if (checkNt2PromptCache && metadata.promptCacheTimesteps != 2L) return false
                // gguf-split --no-tensor-first-split can put just metadata
                // in the first shard. LocalGgufParts verifies the complete set.
                if (metadata.tensorCount == 0L) {
                    return !checkNt2PromptCache && metadata.splitIndex == 0 && (metadata.splitCount ?: 0) > 1 &&
                        (metadata.totalTensors ?: 0L) > 0L && input.offset <= length
                }
                if (metadata.tensorCount !in 1L..1_000_000L) return false
                val names = if ((metadata.splitCount ?: 1) > 1 && splitNames != null) splitNames else HashSet()
                var required = 0L
                repeat(metadata.tensorCount.toInt()) {
                    checkCancelled()
                    val nameLength = readUInt64(input)
                    if (nameLength !in 1L until 64L) return false // GGML_MAX_NAME
                    val name = readStringBytes(input, nameLength.toInt())
                    if ('\u0000' in name || !names.add(name)) return false
                    val dimensions = readUInt32(input)
                    if (dimensions !in 1..4) return false
                    val rowWidth = readUInt64(input)
                    if (rowWidth <= 0L) return false
                    var elements = rowWidth
                    repeat(dimensions.toInt() - 1) {
                        val size = readUInt64(input)
                        if (size <= 0L) return false
                        elements = Math.multiplyExact(elements, size)
                    }
                    val tensorType = readUInt32(input)
                    if (checkNt2PromptCache && name in promptCacheTensors && tensorType != 0L) return false
                    val block = blocks[tensorType] ?: return false
                    if (rowWidth % block.elements != 0L) return false
                    val bytes = Math.multiplyExact(elements / block.elements, block.bytes.toLong())
                    val offset = readUInt64(input)
                    if (offset != align(required, metadata.alignment)) return false
                    required = Math.addExact(offset, bytes)
                }
                val dataStart = align(input.offset, metadata.alignment)
                dataStart <= length && required <= length - dataStart &&
                    (!checkNt2PromptCache || names.containsAll(promptCacheTensors))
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

    private fun skipValue(input: InputStream, valueType: Int, checkCancelled: () -> Unit = {}) {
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
            TYPE_ARRAY -> skipArray(input, checkCancelled)
            else -> throw EOFException("Unknown GGUF value type $valueType")
        }
    }

    private fun skipArray(input: InputStream, checkCancelled: () -> Unit) {
        val elementType = readUInt32(input).toInt()
        val count = readUInt64(input)
        if (count < 0L || count > MAX_ARRAY_ITEMS) throw EOFException("Invalid GGUF array count")
        if (elementType == TYPE_STRING) {
            for (i in 0 until count) {
                if (i % 1024 == 0L) checkCancelled()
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
