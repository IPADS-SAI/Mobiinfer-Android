package com.mobiinfer.demo

import com.mobiinfer.demo.diagnostics.RequestDiagnosticsFormatter
import com.mobiinfer.demo.diagnostics.ServerRequestDiagnostics
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.BufferedInputStream
import java.io.BufferedReader
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.InputStreamReader
import java.io.OutputStream
import java.io.StringWriter
import java.io.Writer
import java.net.HttpRetryException
import java.net.HttpURLConnection
import java.net.Proxy
import java.net.URL
import java.nio.charset.StandardCharsets
import java.util.Locale
import java.util.concurrent.atomic.AtomicReference
import kotlin.coroutines.EmptyCoroutineContext

/**
 * Pure, loopback-only OpenAI SSE client for MobiInfer's in-process local HTTP server
 * (Issue #292 Phase 1a).
 *
 * Security & performance invariants:
 * - Fail-closed loopback-only transport: strictly `http://127.0.0.1:<port>` with
 *   [Proxy.NO_PROXY] and redirects disabled so device proxies or non-loopback hosts
 *   can never intercept or delay in-app traffic.
 * - Authenticates via per-runtime `Authorization: Bearer <internalToken>` plus
 *   `X-MobiInfer-Client: app`, enabling accurate `active_source` tracking in `/v1/status`.
 * - Deterministic JSON key ordering in `messages[]` preserves byte-identical prefixes
 *   across turns for 100% KV prefix cache reuse in `server_context`.
 * - Cooperative coroutine cancellation immediately closes the underlying TCP socket off
 *   the Main thread so the native server slot aborts promptly.
 */
object LocalServerChatClient {
    const val LOOPBACK_HOST = "127.0.0.1"
    const val MIN_PORT = 1024
    const val MAX_PORT = 65535
    const val PATH_CHAT_COMPLETIONS = "/v1/chat/completions"
    const val PATH_STATUS = "/v1/status"
    const val PATH_VISION_PREWARM = "/v1/internal/vision/prewarm"
    const val HEADER_CLIENT = "X-MobiInfer-Client"
    const val CLIENT_APP_VALUE = "app"

    const val DEFAULT_CONNECT_TIMEOUT_MS = 3_000
    const val DEFAULT_STREAM_READ_TIMEOUT_MS = 120_000
    const val DEFAULT_STATUS_TIMEOUT_MS = 500
    const val DEFAULT_PREWARM_READ_TIMEOUT_MS = 30_000

    // Match the embedded cpp-httplib CPPHTTPLIB_PAYLOAD_MAX_LENGTH (decoded body).
    private const val MAX_REQUEST_BYTES = 100 * 1024 * 1024
    private const val REQUEST_BUFFER_CHARS = 8192
    private const val MAX_ERROR_BODY_BYTES = 8 * 1024
    private const val MAX_STATUS_BODY_BYTES = 16 * 1024
    private const val MAX_SSE_EVENT_BYTES = 4 * 1024 * 1024
    private const val SSE_READER_BUFFER_BYTES = 8 * 1024

    class LocalServerHttpException(
        val statusCode: Int,
        val errorBody: String,
    ) : IOException("Local server returned HTTP $statusCode: ${errorBody.take(256)}")

    sealed class ChatMessage {
        abstract val role: String

        data class System(val content: String) : ChatMessage() {
            override val role: String = "system"
        }

        /**
         * User turn supporting plain text or multimodal images encoded as data URIs
         * (e.g. `data:image/jpeg;base64,...`). When [imageDataUris] is non-empty,
         * serializes as an OpenAI content-part array with image parts first, followed
         * by the text part.
         */
        data class User(
            val text: String,
            val imageDataUris: List<String> = emptyList(),
        ) : ChatMessage() {
            override val role: String = "user"
        }

        data class Assistant(
            val content: String? = null,
            val toolCalls: List<ToolCall> = emptyList(),
            val reasoningContent: String? = null,
        ) : ChatMessage() {
            override val role: String = "assistant"
        }

        data class Tool(
            val toolCallId: String,
            val content: String,
            val name: String? = null,
        ) : ChatMessage() {
            override val role: String = "tool"
        }
    }

    data class ToolCall(
        val id: String,
        val name: String,
        val arguments: String,
        val type: String = "function",
    )

    data class SamplingOptions(
        val temperature: Float? = null,
        val topK: Int? = null,
        val topP: Float? = null,
        val repeatPenalty: Float? = null,
        val seed: Long? = null,
    )

    data class ChatCompletionRequest(
        val model: String,
        val messages: List<ChatMessage>,
        val maxTokens: Int? = null,
        val enableThinking: Boolean? = null,
        val toolsRawJson: String? = null,
        val toolChoice: String? = null,
        val sampling: SamplingOptions = SamplingOptions(),
        val includeUsage: Boolean = true,
        val mobiProgress: Boolean = true,
    )

    data class ServerTimings(
        val cacheN: Int = 0,
        val promptN: Int = 0,
        val promptMs: Double = 0.0,
        val promptRestoreMs: Double = 0.0,
        val promptPerSecond: Double = 0.0,
        val predictedN: Int = 0,
        val predictedMs: Double = 0.0,
        val predictedPerSecond: Double = 0.0,
        val draftN: Int = 0,
        val draftNAccepted: Int = 0,
        val visionEncodeMs: Double = 0.0,
    )

    data class ServerUsage(
        val promptTokens: Int = 0,
        val completionTokens: Int = 0,
        val totalTokens: Int = 0,
        val cachedTokens: Int = 0,
    )

    sealed class StreamEvent {
        data class PrefillProgress(
            val processed: Int,
            val total: Int,
            val cache: Int = 0,
            val timeMs: Long = 0L,
        ) : StreamEvent()

        data class ReasoningDelta(val text: String) : StreamEvent()

        data class ContentDelta(val text: String) : StreamEvent()

        data class ToolCallDelta(
            val index: Int,
            val id: String? = null,
            val type: String? = null,
            val name: String? = null,
            val argumentsDelta: String? = null,
        ) : StreamEvent()

        data class Completed(
            val finishReason: String?,
            val toolCalls: List<ToolCall> = emptyList(),
            val timings: ServerTimings? = null,
            val usage: ServerUsage? = null,
            val diagnostics: ServerRequestDiagnostics? = null,
        ) : StreamEvent()
    }

    data class ServerStatusSnapshot(
        val ready: Boolean,
        val state: String,
        val activeSource: String,
        val boundHost: String = "",
        val boundPort: Int = 0,
        val lanEnabled: Boolean = false,
        val thinking: Boolean = false,
        val modelId: String = "",
        val moeSlotsCur: Int = 0,
        val moeSlotsMax: Int = 0,
        val moeWindowWidth: Int = 0,
        val pressureTier: Int = 0,
    ) {
        val isBusy: Boolean get() = state == "busy"
        val isExternalBusy: Boolean get() = isBusy && activeSource == "external"
    }

    /**
     * Validates that [host] is strictly [LOOPBACK_HOST] (`127.0.0.1`), [port] is in
     * [[MIN_PORT], [MAX_PORT]], and [path] is a clean relative API path.
     *
     * Throws [IllegalArgumentException] on any non-loopback host or invalid endpoint.
     */
    fun buildLoopbackUrl(host: String, port: Int, path: String): URL {
        require(host == LOOPBACK_HOST) {
            "LocalServerChatClient refuses non-loopback host: '$host' (only $LOOPBACK_HOST is allowed)"
        }
        require(port in MIN_PORT..MAX_PORT) {
            "LocalServerChatClient port out of range: $port (expected $MIN_PORT..$MAX_PORT)"
        }
        require(path.startsWith("/") && !path.contains('\r') && !path.contains('\n') && !path.contains(' ')) {
            "Invalid local server path: '$path'"
        }
        return URL("http", LOOPBACK_HOST, port, path)
    }

    internal fun sanitizeHeaderValue(raw: String): String {
        val trimmed = raw.trim()
        require(!trimmed.contains('\r') && !trimmed.contains('\n')) {
            "Header value must not contain CR/LF"
        }
        return trimmed
    }

    /** For small JSON fixtures only. Network requests always use [writeChatRequest]. */
    internal fun serializeChatRequest(request: ChatCompletionRequest): String =
        StringWriter().also { writeRequestJson(it, request, validatedTools(request)) }.toString()

    private fun validatedTools(request: ChatCompletionRequest): String? {
        val json = request.toolsRawJson?.trim()?.takeIf { it.isNotEmpty() } ?: return null
        require(MinimalJson.parse(json) is List<*>) { "toolsRawJson must be a valid JSON array" }
        return json
    }

    /**
     * Count the exact escaped UTF-8 bytes before opening the socket. cpp-httplib
     * collects even chunked bodies in memory and caps both encodings at 100 MiB.
     * Reusing the encoder also keeps Content-Length correct across surrogate pairs.
     */
    internal suspend fun writeChatRequest(
        request: ChatCompletionRequest,
        openStream: (contentLength: Int) -> OutputStream,
    ) {
        val context = currentCoroutineContext()
        context.ensureActive()
        val tools = validatedTools(request)

        fun encode(destination: OutputStream?): Int {
            var size = 0
            val sink = object : OutputStream() {
                override fun write(b: Int) = write(byteArrayOf(b.toByte()), 0, 1)

                override fun write(bytes: ByteArray, off: Int, len: Int) {
                    context.ensureActive()
                    if (len > MAX_REQUEST_BYTES - size) {
                        throw LocalServerHttpException(413, "Chat request exceeds 100 MiB. Reduce history or images.")
                    }
                    destination?.write(bytes, off, len)
                    size += len
                }
            }
            val writer = sink.writer(StandardCharsets.UTF_8).buffered(REQUEST_BUFFER_CHARS)
            writeRequestJson(writer, request, tools)
            // Close the encoder only on success. Closing it after a failed flush
            // could retry a partial write. The caller owns the actual stream.
            writer.close()
            return size
        }

        val length = encode(null)
        context.ensureActive()
        openStream(length).use { output ->
            if (encode(output) != length) throw IOException("Chat request length changed during upload")
            output.flush()
        }
    }

    /** Fixed field order preserves byte-identical prefixes across turns. */
    private fun writeRequestJson(sb: Writer, request: ChatCompletionRequest, toolsJson: String?) {
        sb.append('{')
        appendJsonField(sb, "model", request.model, first = true)
        appendJsonBoolField(sb, "stream", true)
        if (request.mobiProgress) {
            appendJsonBoolField(sb, "mobi_progress", true)
        }
        if (request.includeUsage) {
            sb.append(",\"stream_options\":{\"include_usage\":true}")
        }
        sb.append(",\"messages\":[")
        request.messages.forEachIndexed { idx, msg ->
            if (idx > 0) sb.append(',')
            appendMessageJson(sb, msg)
        }
        sb.append(']')

        val maxTokens = request.maxTokens
        if (maxTokens != null && maxTokens > 0) {
            sb.append(",\"max_tokens\":").append(maxTokens.toString())
        }

        if (toolsJson != null) {
            sb.append(",\"tools\":")
            sb.writeRun(toolsJson, 0, toolsJson.length)
        }

        val toolChoice = request.toolChoice?.trim()
        if (!toolChoice.isNullOrEmpty()) {
            require(toolChoice == "none" || toolChoice == "auto" || toolChoice == "required") {
                "Unsupported toolChoice '$toolChoice' (expected none, auto, or required)"
            }
            appendJsonField(sb, "tool_choice", toolChoice)
        }

        val thinking = request.enableThinking
        if (thinking != null) {
            sb.append(",\"chat_template_kwargs\":{\"enable_thinking\":")
                .append(if (thinking) "true" else "false")
                .append('}')
        }

        val sampling = request.sampling
        sampling.temperature?.takeIf { it.isFinite() }?.let { temp ->
            sb.append(",\"temperature\":").append(formatFloatNumber(temp))
        }
        sampling.topK?.let { topK ->
            sb.append(",\"top_k\":").append(topK.toString())
        }
        sampling.topP?.takeIf { it.isFinite() }?.let { topP ->
            sb.append(",\"top_p\":").append(formatFloatNumber(topP))
        }
        sampling.repeatPenalty?.takeIf { it.isFinite() }?.let { pen ->
            sb.append(",\"repeat_penalty\":").append(formatFloatNumber(pen))
        }
        sampling.seed?.let { seed ->
            sb.append(",\"seed\":").append(seed.toString())
        }

        sb.append('}')
    }

    /**
     * Streams a chat completion over `http://127.0.0.1:<port>/v1/chat/completions`.
     *
     * Invokes [onEvent] sequentially for each parsed [StreamEvent], finishing with a
     * single [StreamEvent.Completed]. Cancelling the calling coroutine immediately
     * closes the underlying socket on [ioDispatcher] and rethrows [CancellationException].
     */
    suspend fun streamChatCompletion(
        port: Int,
        internalToken: String,
        request: ChatCompletionRequest,
        host: String = LOOPBACK_HOST,
        connectTimeoutMs: Int = DEFAULT_CONNECT_TIMEOUT_MS,
        readTimeoutMs: Int = DEFAULT_STREAM_READ_TIMEOUT_MS,
        ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
        onEvent: suspend (StreamEvent) -> Unit,
    ): StreamEvent.Completed = withCancellationRaceBoundary {
        val url = buildLoopbackUrl(host, port, PATH_CHAT_COMPLETIONS)
        val cleanToken = sanitizeHeaderValue(internalToken)

        withContext(ioDispatcher) {
            currentCoroutineContext().ensureActive()
            val conn = (url.openConnection(Proxy.NO_PROXY) as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                instanceFollowRedirects = false
                useCaches = false
                connectTimeout = connectTimeoutMs
                readTimeout = readTimeoutMs
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
                setRequestProperty("Accept", "text/event-stream")
                setRequestProperty("Cache-Control", "no-cache")
                setRequestProperty(HEADER_CLIENT, CLIENT_APP_VALUE)
                if (cleanToken.isNotEmpty()) {
                    setRequestProperty("Authorization", "Bearer $cleanToken")
                }
            }

            val activeStream = AtomicReference<InputStream?>(null)
            val cancelHandle = currentCoroutineContext()[Job]?.invokeOnCompletion { cause ->
                if (cause != null) {
                    ioDispatcher.dispatch(EmptyCoroutineContext) {
                        try {
                            activeStream.get()?.close()
                        } catch (_: Throwable) {
                        }
                        try {
                            conn.disconnect()
                        } catch (_: Throwable) {
                        }
                    }
                }
            }

            try {
                writeChatRequest(request) { length ->
                    conn.setFixedLengthStreamingMode(length)
                    conn.outputStream
                }
                currentCoroutineContext().ensureActive()

                val status = try {
                    conn.responseCode
                } catch (e: HttpRetryException) {
                    val errText = try {
                        conn.errorStream?.use { readBoundedUtf8(it, MAX_ERROR_BODY_BYTES) }
                            ?: e.message.orEmpty()
                    } catch (_: IOException) {
                        e.message.orEmpty()
                    }
                    throw LocalServerHttpException(e.responseCode(), errText)
                }
                if (status != HttpURLConnection.HTTP_OK) {
                    val errStream = conn.errorStream ?: if (status < 400) {
                        try {
                            conn.inputStream
                        } catch (_: IOException) {
                            null
                        }
                    } else {
                        null
                    }
                    val errText = try {
                        // Some runtimes discard the 401 body when an upload cannot
                        // be replayed. Keep the HTTP reason without resending the POST.
                        errStream?.use { readBoundedUtf8(it, MAX_ERROR_BODY_BYTES) }
                            ?: if (status == HttpURLConnection.HTTP_UNAUTHORIZED) conn.responseMessage.orEmpty() else ""
                    } catch (_: IOException) {
                        ""
                    }
                    throw LocalServerHttpException(status, errText)
                }

                val rawStream = conn.inputStream
                activeStream.set(rawStream)
                val reader = BufferedReader(
                    InputStreamReader(rawStream, StandardCharsets.UTF_8),
                    SSE_READER_BUFFER_BYTES
                )
                reader.use { br ->
                    parseSseStream(br, onEvent)
                }
            } finally {
                cancelHandle?.dispose()
                try {
                    activeStream.getAndSet(null)?.close()
                } catch (_: Throwable) {
                }
                try {
                    conn.disconnect()
                } catch (_: Throwable) {
                }
            }
        }
    }

    data class VisionPrewarmResult(
        val status: String,
        val prewarmed: Boolean,
        val elapsedMs: Long,
        val reason: String = "",
    ) {
        val isReady: Boolean
            get() = status == "loaded" || status == "already_loaded"
    }

    /**
     * Triggers `POST http://127.0.0.1:<port>/v1/internal/vision/prewarm` on the
     * internal loopback listener to load projector weights ahead of Send.
     *
     * Fail-closed on non-loopback [host] or out-of-range [port]; fail-soft on
     * network/HTTP errors (returns `null`). Cooperative cancellation immediately
     * closes the underlying socket off the Main thread.
     */
    suspend fun prewarmVision(
        port: Int,
        internalToken: String,
        host: String = LOOPBACK_HOST,
        connectTimeoutMs: Int = DEFAULT_CONNECT_TIMEOUT_MS,
        readTimeoutMs: Int = DEFAULT_PREWARM_READ_TIMEOUT_MS,
        ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
    ): VisionPrewarmResult? {
        val url = buildLoopbackUrl(host, port, PATH_VISION_PREWARM)
        val cleanToken = sanitizeHeaderValue(internalToken)

        return withContext(ioDispatcher) {
            currentCoroutineContext().ensureActive()
            val conn = (url.openConnection(Proxy.NO_PROXY) as HttpURLConnection).apply {
                requestMethod = "POST"
                instanceFollowRedirects = false
                useCaches = false
                doOutput = true
                connectTimeout = connectTimeoutMs
                readTimeout = readTimeoutMs
                setRequestProperty("Accept", "application/json")
                setRequestProperty("Content-Type", "application/json")
                setRequestProperty(HEADER_CLIENT, CLIENT_APP_VALUE)
                if (cleanToken.isNotEmpty()) {
                    setRequestProperty("Authorization", "Bearer $cleanToken")
                }
            }

            val cancelHandle = currentCoroutineContext()[Job]?.invokeOnCompletion { cause ->
                if (cause != null) {
                    ioDispatcher.dispatch(EmptyCoroutineContext) {
                        try {
                            conn.disconnect()
                        } catch (_: Throwable) {
                        }
                    }
                }
            }

            try {
                conn.outputStream.use { out ->
                    out.write("{}".toByteArray(Charsets.UTF_8))
                    out.flush()
                }
                val status = conn.responseCode
                val stream = if (status == HttpURLConnection.HTTP_OK) conn.inputStream else conn.errorStream
                val body = stream?.use { readBoundedUtf8(it, MAX_STATUS_BODY_BYTES) }.orEmpty()
                if (status != HttpURLConnection.HTTP_OK) {
                    return@withContext parseVisionPrewarmResult(body)
                }
                parseVisionPrewarmResult(body)
            } catch (e: CancellationException) {
                throw e
            } catch (_: IOException) {
                currentCoroutineContext().ensureActive()
                null
            } catch (_: IllegalArgumentException) {
                null
            } finally {
                cancelHandle?.dispose()
                try {
                    conn.disconnect()
                } catch (_: Throwable) {
                }
            }
        }
    }

    /** Parses a `/v1/internal/vision/prewarm` JSON payload, returning `null` if malformed. */
    fun parseVisionPrewarmResult(rawJson: String): VisionPrewarmResult? {
        val parsed = try {
            MinimalJson.parse(rawJson)
        } catch (_: IllegalArgumentException) {
            return null
        } as? Map<*, *> ?: return null
        val status = (parsed["status"] as? String)?.trim().orEmpty()
        if (status.isEmpty()) return null
        val prewarmed = parsed["prewarmed"] as? Boolean ?: false
        val elapsedMs = parsed["elapsed_ms"].asLongOrDefault(0L).coerceAtLeast(0L)
        val reason = (parsed["reason"] as? String).orEmpty()
        return VisionPrewarmResult(
            status = status,
            prewarmed = prewarmed,
            elapsedMs = elapsedMs,
            reason = reason,
        )
    }

    /**
     * Fetches `GET http://127.0.0.1:<port>/v1/status` with a fast bounded timeout.
     *
     * Fail-closed on non-loopback [host] or out-of-range [port] (throws [IllegalArgumentException]).
     * Fail-soft on offline server, timeout, non-200 HTTP response, or malformed JSON (returns `null`).
     */
    suspend fun fetchStatus(
        port: Int,
        internalToken: String,
        host: String = LOOPBACK_HOST,
        timeoutMs: Int = DEFAULT_STATUS_TIMEOUT_MS,
        ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
    ): ServerStatusSnapshot? {
        val url = buildLoopbackUrl(host, port, PATH_STATUS)
        val cleanToken = sanitizeHeaderValue(internalToken)

        return withContext(ioDispatcher) {
            currentCoroutineContext().ensureActive()
            val conn = (url.openConnection(Proxy.NO_PROXY) as HttpURLConnection).apply {
                requestMethod = "GET"
                instanceFollowRedirects = false
                useCaches = false
                connectTimeout = timeoutMs
                readTimeout = timeoutMs
                setRequestProperty("Accept", "application/json")
                setRequestProperty(HEADER_CLIENT, CLIENT_APP_VALUE)
                if (cleanToken.isNotEmpty()) {
                    setRequestProperty("Authorization", "Bearer $cleanToken")
                }
            }

            val cancelHandle = currentCoroutineContext()[Job]?.invokeOnCompletion { cause ->
                if (cause != null) {
                    ioDispatcher.dispatch(EmptyCoroutineContext) {
                        try {
                            conn.disconnect()
                        } catch (_: Throwable) {
                        }
                    }
                }
            }

            try {
                val status = conn.responseCode
                if (status != HttpURLConnection.HTTP_OK) {
                    return@withContext null
                }
                val body = conn.inputStream?.use { readBoundedUtf8(it, MAX_STATUS_BODY_BYTES) }
                    ?: return@withContext null
                parseStatusSnapshot(body)
            } catch (e: CancellationException) {
                throw e
            } catch (_: IOException) {
                currentCoroutineContext().ensureActive()
                null
            } catch (_: IllegalArgumentException) {
                null
            } finally {
                cancelHandle?.dispose()
                try {
                    conn.disconnect()
                } catch (_: Throwable) {
                }
            }
        }
    }

    /** Parses a `/v1/status` JSON payload into [ServerStatusSnapshot], returning `null` if invalid. */
    fun parseStatusSnapshot(rawJson: String): ServerStatusSnapshot? {
        val parsed = try {
            MinimalJson.parse(rawJson)
        } catch (_: IllegalArgumentException) {
            return null
        }
        val obj = parsed as? Map<*, *> ?: return null
        val state = obj["state"] as? String ?: return null
        val activeSource = obj["active_source"] as? String ?: "none"
        val ready = obj["ready"] as? Boolean ?: false
        val moeSlots = obj["moe_slots"] as? Map<*, *>
        return ServerStatusSnapshot(
            ready = ready,
            state = state,
            activeSource = activeSource,
            boundHost = obj["bound_host"] as? String ?: "",
            boundPort = obj["bound_port"].asIntOrDefault(0),
            lanEnabled = obj["lan_enabled"] as? Boolean ?: false,
            thinking = obj["thinking"] as? Boolean ?: false,
            modelId = obj["model_id"] as? String ?: "",
            moeSlotsCur = moeSlots?.get("cur").asIntOrDefault(0),
            moeSlotsMax = moeSlots?.get("max").asIntOrDefault(0),
            moeWindowWidth = moeSlots?.get("width").asIntOrDefault(0),
            pressureTier = moeSlots?.get("pressure_tier").asIntOrDefault(0),
        )
    }

    private class ToolCallAccumulator {
        var id: String = ""
        var type: String = "function"
        var name: String = ""
        val arguments: StringBuilder = StringBuilder()
    }

    internal suspend fun parseSseStream(
        reader: BufferedReader,
        onEvent: suspend (StreamEvent) -> Unit,
    ): StreamEvent.Completed {
        val dataBuf = StringBuilder(256)
        val toolAccumulators = LinkedHashMap<Int, ToolCallAccumulator>()
        var eventType: String? = null
        var finishReason: String? = null
        var timings: ServerTimings? = null
        var usage: ServerUsage? = null
        var diagnostics: ServerRequestDiagnostics? = null
        var doneSeen = false

        suspend fun flushEvent() {
            val currentEventType = eventType
            eventType = null
            if (dataBuf.isEmpty()) return
            val payload = dataBuf.toString().trim()
            dataBuf.setLength(0)
            if (payload.isEmpty()) return
            if (payload == "[DONE]") {
                doneSeen = true
                return
            }
            val parsed = try {
                MinimalJson.parse(payload)
            } catch (_: IllegalArgumentException) {
                return
            }
            val root = parsed as? Map<*, *> ?: return

            // 0. Mid-stream server error events (`event: error` or OpenAI `{"error": ...}`).
            val errorObj = root["error"] as? Map<*, *>
            if (errorObj != null) {
                val errType = errorObj["type"] as? String
                val defaultCode = if (errType == "exceed_context_size_error") 400 else 500
                val code = errorObj["code"].asIntOrDefault(defaultCode)
                throw LocalServerHttpException(code, payload)
            }
            if (currentEventType == "error" && (root.containsKey("message") || root.containsKey("code"))) {
                val errType = root["type"] as? String
                val defaultCode = if (errType == "exceed_context_size_error") 400 else 500
                val code = root["code"].asIntOrDefault(defaultCode)
                throw LocalServerHttpException(code, payload)
            }

            // 1. Prompt prefill progress (`prompt_progress` from server_context or `mobi_progress`).
            val progressObj = (root["prompt_progress"] ?: root["mobi_progress"]) as? Map<*, *>
            if (progressObj != null) {
                val total = progressObj["total"].asIntOrDefault(0)
                val processed = progressObj["processed"].asIntOrDefault(0)
                val cache = progressObj["cache"].asIntOrDefault(0)
                val timeMs = progressObj["time_ms"].asLongOrDefault(0L)
                if (total > 0) {
                    onEvent(StreamEvent.PrefillProgress(processed, total, cache, timeMs))
                }
            }

            // 2. Final/partial timings, usage, and optional request diagnostics metadata.
            (root["timings"] as? Map<*, *>)?.let { t ->
                timings = ServerTimings(
                    cacheN = t["cache_n"].asIntOrDefault(0),
                    promptN = t["prompt_n"].asIntOrDefault(0),
                    promptMs = t["prompt_ms"].asDoubleOrDefault(0.0),
                    promptRestoreMs = t["prompt_restore_ms"].asDoubleOrDefault(0.0),
                    promptPerSecond = t["prompt_per_second"].asDoubleOrDefault(0.0),
                    predictedN = t["predicted_n"].asIntOrDefault(0),
                    predictedMs = t["predicted_ms"].asDoubleOrDefault(0.0),
                    predictedPerSecond = t["predicted_per_second"].asDoubleOrDefault(0.0),
                    draftN = t["draft_n"].asIntOrDefault(0),
                    draftNAccepted = t["draft_n_accepted"].asIntOrDefault(0),
                    visionEncodeMs = t["vision_encode_ms"].asDoubleOrDefault(0.0),
                )
            }

            (root["mobi_diagnostics"] as? Map<*, *>)?.let { d ->
                diagnostics = RequestDiagnosticsFormatter.parseServerDiagnosticsMap(d)
            }

            (root["usage"] as? Map<*, *>)?.let { u ->
                val details = u["prompt_tokens_details"] as? Map<*, *>
                usage = ServerUsage(
                    promptTokens = u["prompt_tokens"].asIntOrDefault(0),
                    completionTokens = u["completion_tokens"].asIntOrDefault(0),
                    totalTokens = u["total_tokens"].asIntOrDefault(0),
                    cachedTokens = details?.get("cached_tokens").asIntOrDefault(0),
                )
            }

            // 3. Choice deltas (`reasoning_content`, `content`, `tool_calls`, `finish_reason`).
            val choices = root["choices"] as? List<*> ?: return
            val choice = choices.firstOrNull() as? Map<*, *> ?: return
            val fr = choice["finish_reason"] as? String
            if (!fr.isNullOrEmpty()) {
                finishReason = fr
            }

            val delta = choice["delta"] as? Map<*, *> ?: return
            val reasoning = delta["reasoning_content"] as? String
            if (!reasoning.isNullOrEmpty()) {
                onEvent(StreamEvent.ReasoningDelta(reasoning))
            }
            val content = delta["content"] as? String
            if (!content.isNullOrEmpty()) {
                onEvent(StreamEvent.ContentDelta(content))
            }
            val toolCalls = delta["tool_calls"] as? List<*>
            if (!toolCalls.isNullOrEmpty()) {
                for (rawItem in toolCalls) {
                    val item = rawItem as? Map<*, *> ?: continue
                    val index = item["index"].asIntOrDefault(0)
                    val id = item["id"] as? String
                    val type = item["type"] as? String
                    val fn = item["function"] as? Map<*, *>
                    val fnName = fn?.get("name") as? String
                    val fnArgs = fn?.get("arguments") as? String

                    val acc = toolAccumulators.getOrPut(index) { ToolCallAccumulator() }
                    if (!id.isNullOrEmpty()) acc.id = id
                    if (!type.isNullOrEmpty()) acc.type = type
                    if (!fnName.isNullOrEmpty()) acc.name = fnName
                    if (!fnArgs.isNullOrEmpty()) acc.arguments.append(fnArgs)

                    onEvent(
                        StreamEvent.ToolCallDelta(
                            index = index,
                            id = id,
                            type = type,
                            name = fnName,
                            argumentsDelta = fnArgs,
                        )
                    )
                }
            }
        }

        while (true) {
            currentCoroutineContext().ensureActive()
            val line = reader.readLine() ?: break
            if (line.isEmpty()) {
                flushEvent()
                if (doneSeen) break
                continue
            }
            if (line[0] == ':') {
                // SSE comment / heartbeat line.
                continue
            }
            if (line.startsWith("event:")) {
                eventType = line.substring(6).trim()
                continue
            }
            if (line.startsWith("data:")) {
                val valueStart = if (line.length > 5 && line[5] == ' ') 6 else 5
                val added = (line.length - valueStart) + if (dataBuf.isNotEmpty()) 1 else 0
                if (dataBuf.length + added > MAX_SSE_EVENT_BYTES) {
                    throw IOException("SSE event exceeds $MAX_SSE_EVENT_BYTES bytes limit")
                }
                if (dataBuf.isNotEmpty()) dataBuf.append('\n')
                dataBuf.append(line, valueStart, line.length)
            }
        }
        if (!doneSeen) {
            flushEvent()
        }

        val finalToolCalls = toolAccumulators.entries
            .sortedBy { it.key }
            .map { (idx, acc) ->
                ToolCall(
                    id = acc.id.ifEmpty { "call_$idx" },
                    name = acc.name,
                    arguments = acc.arguments.toString(),
                    type = acc.type,
                )
            }
        val completed = StreamEvent.Completed(
            finishReason = finishReason,
            toolCalls = finalToolCalls,
            timings = timings,
            usage = usage,
            diagnostics = diagnostics,
        )
        onEvent(completed)
        return completed
    }

    private fun readBoundedUtf8(stream: InputStream, maxBytes: Int): String {
        val buffered = BufferedInputStream(stream)
        val out = ByteArrayOutputStream(minOf(maxBytes, 1024))
        val buf = ByteArray(1024)
        var remaining = maxBytes
        while (remaining > 0) {
            val read = buffered.read(buf, 0, minOf(buf.size, remaining))
            if (read <= 0) break
            out.write(buf, 0, read)
            remaining -= read
        }
        return out.toString(StandardCharsets.UTF_8.name())
    }

    private fun appendMessageJson(sb: Writer, msg: ChatMessage) {
        sb.append('{')
        appendJsonField(sb, "role", msg.role, first = true)
        when (msg) {
            is ChatMessage.System -> {
                appendJsonField(sb, "content", msg.content)
            }
            is ChatMessage.User -> {
                if (msg.imageDataUris.isEmpty()) {
                    appendJsonField(sb, "content", msg.text)
                } else {
                    sb.append(",\"content\":[")
                    var partIdx = 0
                    for (uri in msg.imageDataUris) {
                        if (partIdx++ > 0) sb.append(',')
                        sb.append("{\"type\":\"image_url\",\"image_url\":{\"url\":")
                        appendJsonString(sb, uri)
                        sb.append("}}")
                    }
                    if (msg.text.isNotEmpty() || partIdx == 0) {
                        if (partIdx > 0) sb.append(',')
                        sb.append("{\"type\":\"text\",\"text\":")
                        appendJsonString(sb, msg.text)
                        sb.append('}')
                    }
                    sb.append(']')
                }
            }
            is ChatMessage.Assistant -> {
                if (msg.content != null) {
                    appendJsonField(sb, "content", msg.content)
                } else {
                    sb.append(",\"content\":null")
                }
                if (!msg.reasoningContent.isNullOrEmpty()) {
                    appendJsonField(sb, "reasoning_content", msg.reasoningContent)
                }
                if (msg.toolCalls.isNotEmpty()) {
                    sb.append(",\"tool_calls\":[")
                    msg.toolCalls.forEachIndexed { i, tc ->
                        if (i > 0) sb.append(',')
                        sb.append('{')
                        appendJsonField(sb, "id", tc.id, first = true)
                        appendJsonField(sb, "type", tc.type)
                        sb.append(",\"function\":{")
                        appendJsonField(sb, "name", tc.name, first = true)
                        appendJsonField(sb, "arguments", tc.arguments)
                        sb.append("}}")
                    }
                    sb.append(']')
                }
            }
            is ChatMessage.Tool -> {
                appendJsonField(sb, "tool_call_id", msg.toolCallId)
                if (!msg.name.isNullOrBlank()) {
                    appendJsonField(sb, "name", msg.name)
                }
                appendJsonField(sb, "content", msg.content)
            }
        }
        sb.append('}')
    }

    private fun appendJsonField(sb: Writer, key: String, value: String, first: Boolean = false) {
        if (!first) sb.append(',')
        appendJsonString(sb, key)
        sb.append(':')
        appendJsonString(sb, value)
    }

    private fun appendJsonBoolField(sb: Writer, key: String, value: Boolean) {
        sb.append(',')
        appendJsonString(sb, key)
        sb.append(':').append(if (value) "true" else "false")
    }

    // Writer.append(CharSequence, start, end) can allocate a substring. Keep even
    // a single unescaped Base64 run bounded on writers that copy the input range.
    private fun Writer.writeRun(raw: String, start: Int, end: Int) {
        var offset = start
        while (offset < end) {
            val count = minOf(end - offset, REQUEST_BUFFER_CHARS)
            write(raw, offset, count)
            offset += count
        }
    }

    private fun appendJsonString(sb: Writer, raw: String) {
        sb.append('"')
        // Scan for characters that need escaping, then bulk-append the unchanged
        // runs. Image data URIs are multi-megabyte base64 strings with no escapes,
        // and are re-serialized in full on every turn; appending them one char at
        // a time dominated full-history JSON serialization. The emitted bytes are
        // identical to the previous per-character implementation.
        var runStart = 0
        for (i in raw.indices) {
            val ch = raw[i]
            val escaped: String? = when (ch) {
                '"' -> "\\\""
                '\\' -> "\\\\"
                '\b' -> "\\b"
                '\u000C' -> "\\f"
                '\n' -> "\\n"
                '\r' -> "\\r"
                '\t' -> "\\t"
                else -> if (ch.code < 0x20) {
                    String.format(Locale.ROOT, "\\u%04x", ch.code)
                } else {
                    null
                }
            }
            if (escaped != null) {
                if (i > runStart) sb.writeRun(raw, runStart, i)
                sb.append(escaped)
                runStart = i + 1
            }
        }
        if (runStart < raw.length) sb.writeRun(raw, runStart, raw.length)
        sb.append('"')
    }

    private fun formatFloatNumber(value: Float): String {
        val normalized = if (value == 0.0f) 0.0f else value
        // Avoid float-to-double noise such as 0.6000000238418579.
        val scaled = normalized.toDouble()
        val formatted = String.format(Locale.US, "%.4f", scaled)
            .trimEnd('0')
            .let { if (it.endsWith('.')) "${it}0" else it }
        return if (formatted == "-0.0") "0.0" else formatted
    }

    private fun Any?.asIntOrDefault(defaultValue: Int): Int = when (this) {
        is Number -> this.toInt()
        else -> defaultValue
    }

    private fun Any?.asLongOrDefault(defaultValue: Long): Long = when (this) {
        is Number -> this.toLong()
        else -> defaultValue
    }

    private fun Any?.asDoubleOrDefault(defaultValue: Double): Double = when (this) {
        is Number -> this.toDouble()
        else -> defaultValue
    }

    /**
     * Minimal, RFC-8259-compliant pure-Kotlin JSON parser.
     *
     * Avoids `org.json.JSONObject` (stubbed in Android local JVM tests) and preserves
     * exact UTF-16 surrogate pairs, numbers, booleans, arrays, objects, and nulls.
     */
    internal object MinimalJson {
        private const val MAX_DEPTH = 64

        fun parse(input: String): Any? {
            val parser = Parser(input)
            val result = parser.parseValue(0)
            parser.skipWhitespace()
            if (parser.pos != input.length) {
                throw IllegalArgumentException("Trailing characters at position ${parser.pos}")
            }
            return result
        }

        private class Parser(private val s: String) {
            var pos: Int = 0

            fun skipWhitespace() {
                while (pos < s.length) {
                    when (s[pos]) {
                        ' ', '\t', '\r', '\n' -> pos++
                        else -> return
                    }
                }
            }

            fun parseValue(depth: Int): Any? {
                if (depth > MAX_DEPTH) {
                    throw IllegalArgumentException("JSON nesting exceeds max depth $MAX_DEPTH")
                }
                skipWhitespace()
                if (pos >= s.length) {
                    throw IllegalArgumentException("Unexpected end of JSON input")
                }
                return when (s[pos]) {
                    '{' -> parseObject(depth + 1)
                    '[' -> parseArray(depth + 1)
                    '"' -> parseString()
                    't' -> parseLiteral("true", true)
                    'f' -> parseLiteral("false", false)
                    'n' -> parseLiteral("null", null)
                    '-', in '0'..'9' -> parseNumber()
                    else -> throw IllegalArgumentException("Unexpected character '${s[pos]}' at position $pos")
                }
            }

            private fun parseObject(depth: Int): Map<String, Any?> {
                pos++ // '{'
                skipWhitespace()
                val map = LinkedHashMap<String, Any?>()
                if (pos < s.length && s[pos] == '}') {
                    pos++
                    return map
                }
                while (true) {
                    skipWhitespace()
                    if (pos >= s.length || s[pos] != '"') {
                        throw IllegalArgumentException("Expected string key at position $pos")
                    }
                    val key = parseString()
                    skipWhitespace()
                    if (pos >= s.length || s[pos] != ':') {
                        throw IllegalArgumentException("Expected ':' at position $pos")
                    }
                    pos++
                    val value = parseValue(depth)
                    map[key] = value
                    skipWhitespace()
                    if (pos >= s.length) {
                        throw IllegalArgumentException("Unterminated JSON object")
                    }
                    when (s[pos]) {
                        ',' -> pos++
                        '}' -> {
                            pos++
                            return map
                        }
                        else -> throw IllegalArgumentException("Expected ',' or '}' at position $pos")
                    }
                }
            }

            private fun parseArray(depth: Int): List<Any?> {
                pos++ // '['
                skipWhitespace()
                val list = ArrayList<Any?>()
                if (pos < s.length && s[pos] == ']') {
                    pos++
                    return list
                }
                while (true) {
                    list.add(parseValue(depth))
                    skipWhitespace()
                    if (pos >= s.length) {
                        throw IllegalArgumentException("Unterminated JSON array")
                    }
                    when (s[pos]) {
                        ',' -> pos++
                        ']' -> {
                            pos++
                            return list
                        }
                        else -> throw IllegalArgumentException("Expected ',' or ']' at position $pos")
                    }
                }
            }

            private fun parseString(): String {
                pos++ // '"'
                val start = pos
                var sb: StringBuilder? = null
                while (pos < s.length) {
                    val c = s[pos]
                    if (c == '"') {
                        val out = if (sb == null) s.substring(start, pos) else sb.toString()
                        pos++
                        return out
                    }
                    if (c == '\\') {
                        if (sb == null) {
                            sb = StringBuilder(pos - start + 16)
                            sb.append(s, start, pos)
                        }
                        pos++
                        if (pos >= s.length) throw IllegalArgumentException("Unterminated escape sequence")
                        when (val esc = s[pos++]) {
                            '"' -> sb.append('"')
                            '\\' -> sb.append('\\')
                            '/' -> sb.append('/')
                            'b' -> sb.append('\b')
                            'f' -> sb.append('\u000C')
                            'n' -> sb.append('\n')
                            'r' -> sb.append('\r')
                            't' -> sb.append('\t')
                            'u' -> {
                                if (pos + 4 > s.length) {
                                    throw IllegalArgumentException("Truncated \\u escape at position $pos")
                                }
                                val code = s.substring(pos, pos + 4).toIntOrNull(16)
                                    ?: throw IllegalArgumentException("Invalid \\u escape at position $pos")
                                sb.append(code.toChar())
                                pos += 4
                            }
                            else -> throw IllegalArgumentException("Invalid escape '\\$esc' at position ${pos - 1}")
                        }
                    } else if (c.code < 0x20) {
                        throw IllegalArgumentException("Unescaped control char at position $pos")
                    } else {
                        sb?.append(c)
                        pos++
                    }
                }
                throw IllegalArgumentException("Unterminated JSON string")
            }

            private fun parseLiteral(literal: String, value: Any?): Any? {
                if (!s.startsWith(literal, pos)) {
                    throw IllegalArgumentException("Expected '$literal' at position $pos")
                }
                pos += literal.length
                return value
            }

            private fun parseNumber(): Number {
                val start = pos
                var isFloat = false
                if (s[pos] == '-') pos++
                if (pos >= s.length || s[pos] !in '0'..'9') {
                    throw IllegalArgumentException("Invalid JSON number at position $start")
                }
                if (s[pos] == '0') {
                    pos++
                } else {
                    while (pos < s.length && s[pos] in '0'..'9') pos++
                }
                if (pos < s.length && s[pos] == '.') {
                    isFloat = true
                    pos++
                    if (pos >= s.length || s[pos] !in '0'..'9') {
                        throw IllegalArgumentException("Invalid fraction at position $pos")
                    }
                    while (pos < s.length && s[pos] in '0'..'9') pos++
                }
                if (pos < s.length && (s[pos] == 'e' || s[pos] == 'E')) {
                    isFloat = true
                    pos++
                    if (pos < s.length && (s[pos] == '+' || s[pos] == '-')) pos++
                    if (pos >= s.length || s[pos] !in '0'..'9') {
                        throw IllegalArgumentException("Invalid exponent at position $pos")
                    }
                    while (pos < s.length && s[pos] in '0'..'9') pos++
                }
                val raw = s.substring(start, pos)
                return if (isFloat) {
                    raw.toDoubleOrNull()?.takeIf { it.isFinite() }
                        ?: throw IllegalArgumentException("Invalid or non-finite double '$raw'")
                } else {
                    raw.toLongOrNull()
                        ?: raw.toDoubleOrNull()?.takeIf { it.isFinite() }
                        ?: throw IllegalArgumentException("Invalid integer '$raw'")
                }
            }
        }
    }
}
