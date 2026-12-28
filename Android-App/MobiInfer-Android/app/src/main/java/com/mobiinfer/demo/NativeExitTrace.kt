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
    private val uncaughtException = Regex("""terminating (?:due to|with) uncaught exception of type ([^\n\r]+?)(?:(?<!:):(?!:)\s*([^\n\r]*)|[\r\n]|$)""")
    private val uncaughtForeign = Regex("""terminating (?:due to|with) uncaught foreign exception\b""")
    private val allowedExceptionTypes = setOf(
        "vk::DeviceLostError",
        "vk::OutOfDeviceMemoryError",
        "vk::OutOfHostMemoryError",
        "vk::InitializationFailedError",
        "vk::MemoryMapFailedError",
        "vk::LayerNotPresentError",
        "vk::ExtensionNotPresentError",
        "vk::FeatureNotPresentError",
        "vk::IncompatibleDriverError",
        "vk::TooManyObjectsError",
        "vk::FormatNotSupportedError",
        "vk::FragmentedPoolError",
        "vk::UnknownError",
        "vk::OutOfPoolMemoryError",
        "vk::InvalidExternalHandleError",
        "vk::FragmentationError",
        "vk::SystemError",
        "vk::LogicError",
        "vk_pipeline_failure",
        "vk_runtime_failure",
        "std::runtime_error",
        "std::bad_alloc",
        "std::logic_error",
        "std::invalid_argument",
        "std::out_of_range",
        "std::length_error",
        "std::overflow_error",
        "std::system_error",
        "std::bad_function_call",
        "std::bad_optional_access",
        "std::bad_variant_access",
    )
    private val allowedVkCalls = listOf(
        "vk::Device::createComputePipeline",
        "vk::Device::allocateMemory",
        "vk::Device::createBuffer",
        "vk::Device::createDescriptorPool",
        "vk::Device::allocateDescriptorSets",
        "vk::Device::allocateCommandBuffers",
        "vk::Device::waitForFences",
        "vk::Device::waitSemaphores",
        "vk::Device::resetFences",
        "vk::Device::createEvent",
        "vk::Device::createFence",
        "vk::Device::createSemaphore",
        "vk::Queue::submit",
        "vk::CommandBuffer::begin",
        "vk::CommandBuffer::end",
    )
    private val allowedVkResults = listOf(
        "ErrorDeviceLost",
        "ErrorOutOfDeviceMemory",
        "ErrorOutOfHostMemory",
        "ErrorOutOfPoolMemory",
        "ErrorFragmentedPool",
        "ErrorInitializationFailed",
        "ErrorMemoryMapFailed",
        "ErrorLayerNotPresent",
        "ErrorExtensionNotPresent",
        "ErrorFeatureNotPresent",
        "ErrorIncompatibleDriver",
        "ErrorTooManyObjects",
        "ErrorFormatNotSupported",
        "ErrorUnknown",
        "ErrorInvalidExternalHandle",
        "ErrorFragmentation",
        "VK_ERROR_DEVICE_LOST",
        "VK_ERROR_OUT_OF_DEVICE_MEMORY",
        "VK_ERROR_OUT_OF_HOST_MEMORY",
        "VK_ERROR_OUT_OF_POOL_MEMORY",
        "VK_ERROR_FRAGMENTED_POOL",
        "VK_ERROR_INITIALIZATION_FAILED",
        "VK_ERROR_MEMORY_MAP_FAILED",
        "VK_ERROR_LAYER_NOT_PRESENT",
        "VK_ERROR_EXTENSION_NOT_PRESENT",
        "VK_ERROR_FEATURE_NOT_PRESENT",
        "VK_ERROR_INCOMPATIBLE_DRIVER",
        "VK_ERROR_TOO_MANY_OBJECTS",
        "VK_ERROR_FORMAT_NOT_SUPPORTED",
        "VK_ERROR_UNKNOWN",
    )
    private val allowedStaticErrors = listOf(
        "Shared memory size too small",
        "Requested buffer size exceeds device buffer size limit",
        "Requested preallocation size",
        "No suitable memory type found",
        "unsupported FaCodePath",
        "compute pipeline creation",
        "Vulkan 1.2 required",
        "Device not found",
        "Unsupported device",
        "missing compute pipeline",
    )
    private val knownSymbols = listOf(
        "__kmp_aux_affinity_initialize", "__kmp_debug_assert", "__kmp_abort_process",
        "ggml_abort", "abort_message", "flush_pending", "ggml_backend_sched_graph_compute_async",
        "ggml_backend_sched_graph_compute", "ggml_backend_vk_graph_compute",
        "ggml_backend_vk_synchronize", "llama_kv_cache::seq_add", "llama_memory_seq_add",
        "vkCmdBindPipeline", "vkCreateComputePipelines", "vkQueueSubmit",
        "vkWaitForFences", "vkAllocateMemory",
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
                if (site == null && name != "unknown" && name != "libc.so" &&
                    symbol != "ggml_abort" && symbol != "abort_message"
                ) {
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
        val uncaught = classifyUncaughtException(abort)
        val cause = when {
            queue != null -> "dspqueue_read " + queue.groupValues[1]
            "INVAL-PARAMS" in abort -> "INVAL-PARAMS"
            uncaught != null -> uncaught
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

    /**
     * Strict allowlist extraction for libc++abi abort_message lines. Never copies
     * arbitrary exception names or driver/user text into the output.
     */
    private fun classifyUncaughtException(abort: String): String? {
        val match = uncaughtException.find(abort)
        if (match != null) {
            val normalizedType = match.groupValues[1].trim()
                .replace("std::__ndk1::", "std::")
                .replace("std::__1::", "std::")
            val type = allowedExceptionTypes.firstOrNull { it == normalizedType } ?: "unlisted"
            val detail = match.groupValues[2]
            val tokens = buildList {
                allowedVkCalls.firstOrNull { it in detail }?.let(::add)
                allowedVkResults.firstOrNull { it in detail }?.let(::add)
                allowedStaticErrors.firstOrNull { it in detail }?.let(::add)
            }
            return if (tokens.isEmpty()) {
                "uncaught $type"
            } else {
                "uncaught $type (${tokens.joinToString(" / ")})"
            }
        }
        if (uncaughtForeign.containsMatchIn(abort)) {
            return "uncaught foreign exception"
        }
        return null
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
