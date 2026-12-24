package com.mobiinfer.demo

import java.io.InputStream

/**
 * ApplicationExitInfo.REASON_CRASH_NATIVE supplies a binary Tombstone on API 31+.
 * Schema: AOSP system/core/debuggerd/proto/tombstone.proto. Only project the
 * crashing thread. Never render arbitrary strings, registers, logs or memory.
 */
internal object NativeExitTrace {
    private const val LIMIT = 4 * 1024 * 1024
    private const val MAX_FRAMES = 32
    private val library = Regex("""lib(?:c|c\+\+_shared|art|android_runtime|omp|llama|llama-common|ggml(?:-base|-cpu|-hexagon|-vulkan)?|mtmd|omni|mobiinfer|imagegen|stable-diffusion|vulkan|cdsprpc|adsprpc)\.so""")
    private val buildId = Regex("[a-fA-F0-9]{8,80}")
    private val queueError = Regex("""dspqueue_read failed:\s*(0x[0-9a-fA-F]{1,8})\b""")
    private val knownSymbols = listOf(
        "__kmp_aux_affinity_initialize", "__kmp_debug_assert", "__kmp_abort_process",
        "ggml_abort", "flush_pending", "ggml_backend_sched_graph_compute_async",
        "ggml_backend_sched_graph_compute", "llama_kv_cache::seq_add", "llama_memory_seq_add", "vkCmdBindPipeline",
    )

    fun read(input: InputStream): String {
        var bytes = ByteArray(64 * 1024)
        var size = 0
        while (size < LIMIT) {
            if (size == bytes.size) bytes = bytes.copyOf(minOf(LIMIT, size * 2))
            val n = input.read(bytes, size, bytes.size - size)
            if (n <= 0) break
            size += n
        }
        if (size == 0) return "native trace unavailable"
        return try {
            decode(Message(bytes, 0, size))
        } catch (_: IllegalArgumentException) {
            "native trace incomplete or unsupported"
        }
    }

    private fun decode(tombstone: Message): String {
        val tid = tombstone.number(6) ?: return "native trace missing tid"
        var thread: Message? = null
        val complete = try {
            tombstone.fields { tag, _, entry ->
                if (tag == 16 && entry?.number(1) == tid) {
                    thread = entry.child(2)
                    true
                } else false
            }
            true
        } catch (_: IllegalArgumentException) {
            false
        }
        val frames = mutableListOf<String>()
        val symbols = linkedSetOf<String>()
        var site: String? = null
        thread?.fields { tag, _, frame ->
            if (tag == 4 && frame != null) {
                val name = frame.text(6)?.substringAfterLast('/')?.takeIf(library::matches) ?: "unknown"
                val pc = frame.number(1)?.toString(16) ?: "0"
                val id = frame.text(8)?.takeIf(buildId::matches)
                val fn = frame.text(4).orEmpty()
                val symbol = knownSymbols.firstOrNull { fn.contains(it) }
                if (symbol != null) symbols.add(symbol)
                // Stripped libomp frames may precede a symbolized scheduler far down
                // the stack. Use the first actionable frame, not the deepest symbol.
                if (site == null && name != "unknown" && name != "libc.so" && symbol != "ggml_abort") {
                    site = "$name+" + (symbol ?: "0x$pc")
                }
                frames.add(buildString {
                    append("#").append(frames.size).append(" pc ").append(pc).append(" ").append(name)
                    if (symbol != null) append(" ").append(symbol)
                    if (id != null) append(" build_id=").append(id)
                })
            }
            frames.size >= MAX_FRAMES
        }
        // A large memory map can cross the read limit after complete thread data.
        val abort = try {
            tombstone.text(14).orEmpty()
        } catch (_: IllegalArgumentException) {
            ""
        }
        val queue = queueError.find(abort)
        val cause = when {
            queue != null -> "dspqueue_read " + queue.groupValues[1]
            "INVAL-PARAMS" in abort -> "INVAL-PARAMS"
            "__kmp_aux_affinity_initialize" in symbols -> "OpenMP affinity"
            "llama_kv_cache::seq_add" in symbols -> "KV seq_add"
            "flush_pending" in symbols -> "Hexagon flush_pending"
            else -> site ?: symbols.firstOrNull() ?: "unclassified"
        }
        return buildString {
            append("native: ").append(cause)
            if (!complete) append(" (incomplete)")
            if (frames.isEmpty()) append(" (no crashing-thread frames)")
            for (frame in frames) append('\n').append(frame)
        }
    }

    // Read a bounded protobuf slice. Walk only requested submessages at fixed
    // schema depth, skipping unknown fields without copying their payload.
    private class Message(val bytes: ByteArray, val start: Int, val end: Int) {
        fun number(field: Int): Long? {
            var result: Long? = null
            fields { tag, value, _ ->
                if (tag == field) result = value
                result != null
            }
            return result
        }

        fun child(field: Int): Message? {
            var result: Message? = null
            fields { tag, _, value ->
                if (tag == field) result = value
                result != null
            }
            return result
        }

        fun text(field: Int): String? = child(field)?.let {
            String(bytes, it.start, minOf(it.end - it.start, 2048), Charsets.UTF_8)
        }

        fun fields(visit: (Int, Long?, Message?) -> Boolean) {
            var pos = start
            fun varint(): Long {
                var result = 0L
                for (shift in 0..63 step 7) {
                    require(pos < end)
                    val b = bytes[pos++].toInt() and 255
                    require(shift < 63 || b <= 1)
                    result = result or ((b and 127).toLong() shl shift)
                    if (b < 128) return result
                }
                throw IllegalArgumentException()
            }
            while (pos < end) {
                val key = varint()
                require(key in 8L..0xffffffffL)
                val field = (key ushr 3).toInt()
                when (key.toInt() and 7) {
                    0 -> if (visit(field, varint(), null)) return
                    1 -> pos += 8
                    2 -> {
                        val length = varint()
                        require(length in 0L..(end - pos).toLong())
                        val next = pos + length.toInt()
                        if (visit(field, null, Message(bytes, pos, next))) return
                        pos = next
                    }
                    5 -> pos += 4
                    else -> throw IllegalArgumentException()
                }
                require(pos <= end)
            }
        }
    }
}
