package com.mobiinfer.demo

import java.io.ByteArrayOutputStream

/** Tiny little-endian GGUF v3 header/metadata writer for unit tests. */
internal class GgufBuilder {
    private val kvs = ArrayList<(ByteArrayOutputStream) -> Unit>()

    fun addString(key: String, value: String) = apply {
        kvs += { out ->
            writeString(out, key)
            writeUInt32(out, 8u)
            writeString(out, value)
        }
    }

    fun addStringArray(key: String, values: List<String>) = apply {
        kvs += { out ->
            writeString(out, key)
            writeUInt32(out, 9u)
            writeUInt32(out, 8u)
            writeUInt64(out, values.size.toLong())
            for (value in values) writeString(out, value)
        }
    }

    fun addUint32(key: String, value: UInt) = apply {
        kvs += { out ->
            writeString(out, key)
            writeUInt32(out, 4u)
            writeUInt32(out, value)
        }
    }

    fun addInt64(key: String, value: Long) = apply {
        kvs += { out ->
            writeString(out, key)
            writeUInt32(out, 11u)
            writeUInt64(out, value)
        }
    }

    fun addSplit(index: Int, count: Int, total: Int = count) = apply {
        for ((key, value) in listOf("split.no" to index, "split.count" to count)) {
            kvs += { out ->
                writeString(out, key)
                writeUInt32(out, 2u)
                out.write(value and 255)
                out.write(value shr 8)
            }
        }
        kvs += { out ->
            writeString(out, "split.tensors.count")
            writeUInt32(out, 5u)
            writeUInt32(out, total.toUInt())
        }
    }

    fun build(
        tensor: String? = null,
        shape: LongArray = longArrayOf(1),
        type: UInt = 0u,
        bytes: Int = 4,
        offset: Long = 0L,
    ): ByteArray {
        val out = ByteArrayOutputStream()
        out.write("GGUF".toByteArray(Charsets.US_ASCII))
        writeUInt32(out, 3u)
        writeUInt64(out, if (tensor == null) 0L else 1L)
        writeUInt64(out, kvs.size.toLong())
        for (kv in kvs) kv(out)
        if (tensor != null) {
            writeString(out, tensor)
            writeUInt32(out, shape.size.toUInt())
            for (dimension in shape) writeUInt64(out, dimension)
            writeUInt32(out, type)
            writeUInt64(out, offset)
            while (out.size() % 32 != 0) out.write(0)
            out.write(ByteArray(bytes))
        }
        return out.toByteArray()
    }

    private fun writeString(out: ByteArrayOutputStream, value: String) {
        val bytes = value.toByteArray(Charsets.UTF_8)
        writeUInt64(out, bytes.size.toLong())
        out.write(bytes)
    }

    private fun writeUInt32(out: ByteArrayOutputStream, value: UInt) {
        out.write((value and 0xFFu).toInt())
        out.write(((value shr 8) and 0xFFu).toInt())
        out.write(((value shr 16) and 0xFFu).toInt())
        out.write(((value shr 24) and 0xFFu).toInt())
    }

    private fun writeUInt64(out: ByteArrayOutputStream, value: Long) {
        for (shift in 0 until 8) {
            out.write(((value shr (shift * 8)) and 0xFFL).toInt())
        }
    }
}
