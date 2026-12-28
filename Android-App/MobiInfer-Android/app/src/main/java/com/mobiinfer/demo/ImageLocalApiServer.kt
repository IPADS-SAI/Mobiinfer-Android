package com.mobiinfer.demo

import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketException
import java.net.SocketTimeoutException
import java.nio.charset.StandardCharsets
import java.security.MessageDigest
import java.security.SecureRandom
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.ThreadFactory
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.round
import kotlinx.coroutines.CancellationException

/**
 * Memory & coexistence safety decision executed before loading or running
 * [ImageEngine] for an Image API request. Pure Kotlin for direct JVM unit testing.
 */
object ImageApiMemoryGuard {
    /** Minimum physical MemAvailable (5.5 GiB) floor required to keep a loaded dense chat LLM resident. */
    const val MIN_MEM_AVAILABLE_WITH_LLM_BYTES: Long = 5632L * 1024L * 1024L

    enum class Action {
        /** Safe to proceed immediately without touching the chat LLM. */
        PROCEED,
        /** Resident chat LLM cannot safely coexist (MoE, external API, or low RAM) and is idle: unload first. */
        UNLOAD_LLM_FIRST,
        /** Chat LLM is actively loading, unloading, or generating: return 503 immediately. */
        REJECT_LLM_BUSY,
    }

    /**
     * Decides whether an Image API generation may proceed alongside a chat LLM.
     *
     * Rules (strictly ordered):
     * 1. Never overlap execution on HTP0/RAM with an active LLM ([llamaBusy] -> [Action.REJECT_LLM_BUSY]),
     *    regardless of how much free RAM is reported.
     * 2. No loaded LLM -> [Action.PROCEED].
     * 3. Hexagon NPU MoE models (dynamic shared prefill delta pool) and externally
     *    exposed LLM Local API listeners (`:8080`, which can receive concurrent C++
     *    HTTP requests mid-draw) must never stay resident alongside [ImageEngine] ->
     *    [Action.UNLOAD_LLM_FIRST].
     * 4. Idle dense LLMs may remain resident only when [memAvailableBytes] meets both
     *    [MIN_MEM_AVAILABLE_WITH_LLM_BYTES] and the caller's realistic [requiredBytes]
     *    (weight footprint + runtime DiT/VAE compute buffer + OS safety reserve).
     */
    @JvmOverloads
    fun decide(
        memAvailableBytes: Long,
        llamaLoaded: Boolean,
        llamaBusy: Boolean,
        llamaIsMoe: Boolean = false,
        llmExternalApiExposed: Boolean = false,
        requiredBytes: Long = MIN_MEM_AVAILABLE_WITH_LLM_BYTES,
    ): Action {
        if (llamaBusy) return Action.REJECT_LLM_BUSY
        if (!llamaLoaded) return Action.PROCEED
        if (llamaIsMoe || llmExternalApiExposed) return Action.UNLOAD_LLM_FIRST
        val effectiveRequired = maxOf(MIN_MEM_AVAILABLE_WITH_LLM_BYTES, requiredBytes)
        return if (memAvailableBytes >= effectiveRequired) Action.PROCEED else Action.UNLOAD_LLM_FIRST
    }

    internal fun requireReleased(released: Boolean) {
        if (!released) {
            throw ImageLocalApiServer.HttpError(
                statusCode = 503,
                errorType = "server_error",
                errorCode = "llm_unload_failed",
                message = "Could not release the chat model under low memory. Please retry shortly.",
                retryAfterSeconds = ImageLocalApiServer.RETRY_AFTER_SECONDS,
            )
        }
    }

    /** Parses `MemAvailable: <N> kB` from Linux `/proc/meminfo` text, or null if absent. */
    fun parseProcMemAvailableBytes(meminfoText: String): Long? {
        for (line in meminfoText.lineSequence()) {
            if (!line.startsWith("MemAvailable:")) continue
            val parts = line.trim().split(Regex("\\s+"))
            val kb = parts.getOrNull(1)?.toLongOrNull() ?: return null
            return if (kb >= 0L) kb * 1024L else null
        }
        return null
    }
}

/**
 * Pure-Kotlin lightweight HTTP/1.1 server exposing OpenAI-compatible on-device
 * text-to-image endpoints (`GET /health`, `GET /v1/models`, `POST /v1/images/generations`).
 *
 * Designed to run independently of the LLM / `MoeRuntime` stack with zero
 * third-party networking dependencies so offline Gradle builds stay fast and
 * the entire HTTP protocol, auth, validation, and concurrency layer is directly
 * testable on the JVM with real loopback sockets.
 */
class ImageLocalApiServer(
    private val bindHost: String,
    private val requestedPort: Int,
    apiKey: String = "",
    private val backend: Backend,
    private val onStatsChanged: ((Stats) -> Unit)? = null,
    private val clockEpochSeconds: () -> Long = { System.currentTimeMillis() / 1000L },
    private val requestReadTimeoutMs: Long = HEADER_READ_TIMEOUT_MS.toLong(),
) : Closeable {

    data class InstalledImageModel(
        val id: String,
        val displayName: String,
        val defaultSteps: Int = ModelPrefsStore.DEFAULT_IMAGE_GEN_STEPS,
        val defaultCfg: Float = ModelPrefsStore.DEFAULT_IMAGE_GEN_CFG,
        val createdEpochSeconds: Long = DEFAULT_MODEL_CREATED_EPOCH,
    )

    data class GenerationTimings(
        val loadMs: Long? = null,
        val textEncodeMs: Long? = null,
        val diffusionTotalMs: Long? = null,
        val steps: Int,
        val diffusionMsPerStep: Double? = null,
        val diffusionSteadyMsPerStep: Double? = null,
        val vaeDecodeMs: Long? = null,
        val totalMs: Long? = null,
    )

    data class GenerationRequest(
        val prompt: String,
        val negativePrompt: String,
        val modelId: String,
        val width: Int,
        val height: Int,
        val steps: Int,
        val cfgScale: Float,
        val seed: Long,
    )

    data class GenerationResult(
        val pngBytes: ByteArray,
        val seedUsed: Long,
        val modelId: String,
        val width: Int,
        val height: Int,
        val timings: GenerationTimings? = null,
    )

    data class Stats(
        val busy: Boolean,
        val totalRequests: Long,
        val totalErrors: Long,
        val lastStatusCode: Int,
        val loadedModelId: String?,
    )

    /** Typed HTTP exception thrown by [Backend] to map directly to an OpenAI error JSON response. */
    class HttpError(
        val statusCode: Int,
        val errorType: String,
        val errorCode: String?,
        override val message: String,
        val param: String? = null,
        val retryAfterSeconds: Int? = null,
    ) : RuntimeException(message)

    interface Backend {
        fun listInstalledModels(): List<InstalledImageModel>
        fun defaultModelId(): String?
        fun loadedModelId(): String?
        fun isExternallyBusy(): Boolean = false
        fun generate(request: GenerationRequest): GenerationResult
    }

    private val expectedApiKeyBytes: ByteArray = apiKey.trim().toByteArray(StandardCharsets.UTF_8)
    private val authEnabled: Boolean = expectedApiKeyBytes.isNotEmpty()
    private val running = AtomicBoolean(false)
    private val generationBusy = AtomicBoolean(false)
    private val totalRequests = AtomicLong(0L)
    private val totalErrors = AtomicLong(0L)
    private val lastStatusCode = AtomicInteger(0)

    @Volatile
    private var serverSocket: ServerSocket? = null

    @Volatile
    private var acceptThread: Thread? = null

    @Volatile
    private var workerPool: ExecutorService? = null

    val boundPort: Int
        get() = serverSocket?.localPort ?: 0

    val isRunning: Boolean
        get() = running.get() && serverSocket?.isClosed == false

    /** True only while this HTTP server itself is executing a generation request. */
    val isApiGenerating: Boolean
        get() = generationBusy.get()

    val isBusy: Boolean
        get() = generationBusy.get() || runCatching { backend.isExternallyBusy() }.getOrDefault(false)

    // Includes queued clients. Keep this lock independent of lifecycle joins.
    private val clients = mutableSetOf<Socket>()
    internal val acceptedClientCount: Int
        get() = synchronized(clients) { clients.size }

    @Synchronized
    fun start(): Int {
        if (!running.compareAndSet(false, true)) {
            return boundPort
        }
        val socket = ServerSocket()
        try {
            socket.reuseAddress = true
            val inetAddr = InetAddress.getByName(bindHost)
            socket.bind(InetSocketAddress(inetAddr, requestedPort), SOCKET_BACKLOG)
        } catch (e: IOException) {
            running.set(false)
            runCatching { socket.close() }
            throw e
        }

        val workerIdx = AtomicInteger(1)
        val pool = ThreadPoolExecutor(
            WORKER_THREADS, WORKER_THREADS, 0L, TimeUnit.MILLISECONDS,
            ArrayBlockingQueue<Runnable>(SOCKET_BACKLOG),
            ThreadFactory { runnable ->
                Thread(runnable, "image-api-worker-${workerIdx.getAndIncrement()}").apply {
                    isDaemon = true
                }
            },
        )
        serverSocket = socket
        workerPool = pool

        val thread = Thread({ acceptLoop(socket, pool) }, "image-api-accept").apply {
            isDaemon = true
        }
        acceptThread = thread
        thread.start()
        return socket.localPort
    }

    @Synchronized
    override fun close() {
        if (!running.compareAndSet(true, false)) {
            return
        }
        runCatching { serverSocket?.close() }
        serverSocket = null
        // Interrupts alone cannot unblock a socket read or close queued clients.
        val pending = synchronized(clients) { clients.toList().also { clients.clear() } }
        pending.forEach { client -> runCatching { client.close() } }
        workerPool?.let { pool ->
            pool.shutdownNow()
            runCatching { pool.awaitTermination(2, TimeUnit.SECONDS) }
        }
        workerPool = null
        acceptThread?.let { t ->
            if (t !== Thread.currentThread()) {
                runCatching { t.join(1_000L) }
            }
        }
        acceptThread = null
    }

    private fun acceptLoop(socket: ServerSocket, pool: ExecutorService) {
        while (running.get() && !socket.isClosed) {
            val client = try {
                socket.accept()
            } catch (_: SocketException) {
                break
            } catch (_: IOException) {
                if (!running.get() || socket.isClosed) break
                continue
            }
            val registered = synchronized(clients) {
                running.get() && serverSocket === socket && clients.add(client)
            }
            if (!registered) {
                runCatching { client.close() }
                break
            }
            try {
                pool.execute {
                    try {
                        handleClient(client)
                    } finally {
                        synchronized(clients) { clients.remove(client) }
                    }
                }
            } catch (_: RejectedExecutionException) {
                runCatching { client.close() }
                synchronized(clients) { clients.remove(client) }
            }
        }
    }

    private fun handleClient(socket: Socket) {
        socket.use { client ->
            try {
                client.tcpNoDelay = true
                val readTimeoutMs = requestReadTimeoutMs.coerceAtLeast(1L)
                client.soTimeout = readTimeoutMs.coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
                val readDeadlineNanos = System.nanoTime() + readTimeoutMs * 1_000_000L
                val input = BufferedInputStream(client.getInputStream(), 8 * 1024)
                val output = client.getOutputStream()

                val request = try {
                    readHttpRequest(
                        input = input,
                        output = output,
                        deadlineNanos = readDeadlineNanos,
                        socket = client,
                    )
                } catch (e: HttpError) {
                    writeJsonResponse(output, e.statusCode, formatErrorJson(e), extraHeadersFor(e))
                    return
                } catch (_: SocketTimeoutException) {
                    val err = HttpError(408, "invalid_request_error", "request_timeout", "Request timed out while reading headers or body.")
                    writeJsonResponse(output, 408, formatErrorJson(err))
                    return
                } catch (_: IOException) {
                    return
                } ?: return

                // Extend timeout for potentially long on-device image generation and base64 write.
                client.soTimeout = GENERATION_IO_TIMEOUT_MS

                if (client.isClosed || !running.get()) return
                val response = dispatch(request)
                writeJsonResponse(output, response.statusCode, response.body, response.extraHeaders)
            } catch (_: IOException) {
                // Client disconnected mid-request or mid-write.
            } catch (_: CancellationException) {
                // Generation was cancelled. Close this connection without a reply.
            } catch (_: Throwable) {
                runCatching {
                    val err = HttpError(
                        statusCode = 500,
                        errorType = "server_error",
                        errorCode = "internal_error",
                        message = "Internal server error.",
                    )
                    writeJsonResponse(client.getOutputStream(), 500, formatErrorJson(err))
                }
            }
        }
    }

    internal data class RawHttpRequest(
        val method: String,
        val rawTarget: String,
        val path: String,
        val headers: Map<String, String>,
        val body: ByteArray,
    )

    internal data class HttpResponse(
        val statusCode: Int,
        val body: String,
        val extraHeaders: Map<String, String> = emptyMap(),
    )

    internal fun dispatch(request: RawHttpRequest): HttpResponse {
        val method = request.method.uppercase(Locale.ROOT)
        if (method == "OPTIONS") {
            return HttpResponse(204, "")
        }

        if (request.path == PATH_HEALTH) {
            if (method != "GET") {
                return methodNotAllowed("GET, OPTIONS")
            }
            return handleHealth()
        }

        val trackStats = request.path == PATH_MODELS || request.path == PATH_IMAGE_GENERATIONS
        if (trackStats) {
            totalRequests.incrementAndGet()
        }

        val response = try {
            if (authEnabled && !isAuthorized(request.headers["authorization"], expectedApiKeyBytes)) {
                HttpResponse(
                    statusCode = 401,
                    body = formatErrorJson(
                        HttpError(
                            statusCode = 401,
                            errorType = "authentication_error",
                            errorCode = "invalid_api_key",
                            message = "Invalid or missing API key.",
                        )
                    ),
                    extraHeaders = mapOf("WWW-Authenticate" to "Bearer"),
                )
            } else {
                when (request.path) {
                    PATH_MODELS -> {
                        if (method != "GET") methodNotAllowed("GET, OPTIONS") else handleListModels()
                    }
                    PATH_IMAGE_GENERATIONS -> {
                        if (method != "POST") methodNotAllowed("POST, OPTIONS") else handleImageGeneration(request.body)
                    }
                    else -> HttpResponse(
                        statusCode = 404,
                        body = formatErrorJson(
                            HttpError(
                                statusCode = 404,
                                errorType = "invalid_request_error",
                                errorCode = "not_found",
                                message = "Unknown endpoint.",
                            )
                        ),
                    )
                }
            }
        } catch (e: HttpError) {
            HttpResponse(e.statusCode, formatErrorJson(e), extraHeadersFor(e))
        } catch (e: CancellationException) {
            throw e
        } catch (_: Exception) {
            val err = HttpError(
                statusCode = 500,
                errorType = "server_error",
                errorCode = "internal_error",
                message = "Internal server error.",
            )
            HttpResponse(500, formatErrorJson(err))
        }

        if (trackStats) {
            lastStatusCode.set(response.statusCode)
            if (response.statusCode >= 400) {
                totalErrors.incrementAndGet()
            }
            notifyStats()
        }
        return response
    }

    private fun handleHealth(): HttpResponse {
        val loaded = runCatching { backend.loadedModelId() }.getOrNull()
        val loadedJson = if (loaded.isNullOrBlank()) "null" else LocalApiSnippetBuilder.jsonString(loaded)
        val body = "{\"status\":\"ok\",\"engine\":\"imagegen\",\"busy\":${isBusy},\"loaded_model\":$loadedJson}"
        return HttpResponse(200, body)
    }

    private fun handleListModels(): HttpResponse {
        val models = backend.listInstalledModels()
        val body = buildString {
            append("{\"object\":\"list\",\"data\":[")
            models.forEachIndexed { idx, model ->
                if (idx > 0) append(',')
                append("{\"id\":")
                append(LocalApiSnippetBuilder.jsonString(model.id))
                append(",\"object\":\"model\",\"created\":")
                append(model.createdEpochSeconds)
                append(",\"owned_by\":\"mobiinfer\",\"name\":")
                append(LocalApiSnippetBuilder.jsonString(model.displayName))
                append('}')
            }
            append("]}")
        }
        return HttpResponse(200, body)
    }

    private fun handleImageGeneration(bodyBytes: ByteArray): HttpResponse {
        val installed = backend.listInstalledModels()
        val parsed = parseGenerationRequest(
            rawBody = String(bodyBytes, StandardCharsets.UTF_8),
            installedModels = installed,
            defaultModelId = backend.defaultModelId(),
        )

        if (backend.isExternallyBusy() || !generationBusy.compareAndSet(false, true)) {
            throw HttpError(
                statusCode = 503,
                errorType = "server_error",
                errorCode = "engine_busy",
                message = "Image generation is already in progress. Please retry shortly.",
                retryAfterSeconds = RETRY_AFTER_SECONDS,
            )
        }
        notifyStats()
        val result = try {
            backend.generate(parsed)
        } finally {
            generationBusy.set(false)
            notifyStats()
        }

        val b64 = encodeBase64(result.pngBytes)
        val created = clockEpochSeconds()
        val responseJson = buildString(b64.length + 256) {
            append("{\"created\":")
            append(created)
            append(",\"data\":[{\"b64_json\":")
            append(LocalApiSnippetBuilder.jsonString(b64))
            append(",\"seed\":")
            append(result.seedUsed)
            append("}],\"model\":")
            append(LocalApiSnippetBuilder.jsonString(result.modelId))
            append(",\"size\":")
            append(LocalApiSnippetBuilder.jsonString("${result.width}x${result.height}"))
            result.timings?.let { t ->
                append(",\"timings\":{")
                var first = true
                fun addNum(key: String, value: Number?) {
                    if (value == null) return
                    if (!first) append(',')
                    first = false
                    append('"').append(key).append("\":").append(value)
                }
                addNum("load_ms", t.loadMs)
                addNum("text_encode_ms", t.textEncodeMs)
                addNum("diffusion_total_ms", t.diffusionTotalMs)
                addNum("steps", t.steps)
                addNum("diffusion_ms_per_step", t.diffusionMsPerStep?.let { round2(it) })
                addNum("diffusion_steady_ms_per_step", t.diffusionSteadyMsPerStep?.let { round2(it) })
                addNum("vae_decode_ms", t.vaeDecodeMs)
                addNum("total_ms", t.totalMs)
                append('}')
            }
            append('}')
        }
        return HttpResponse(200, responseJson)
    }

    private fun methodNotAllowed(allow: String): HttpResponse =
        HttpResponse(
            statusCode = 405,
            body = formatErrorJson(
                HttpError(
                    statusCode = 405,
                    errorType = "invalid_request_error",
                    errorCode = "method_not_allowed",
                    message = "Method not allowed.",
                )
            ),
            extraHeaders = mapOf("Allow" to allow),
        )

    private fun notifyStats() {
        val listener = onStatsChanged ?: return
        runCatching {
            listener(
                Stats(
                    busy = generationBusy.get(),
                    totalRequests = totalRequests.get(),
                    totalErrors = totalErrors.get(),
                    lastStatusCode = lastStatusCode.get(),
                    loadedModelId = runCatching { backend.loadedModelId() }.getOrNull(),
                )
            )
        }
    }

    companion object {
        const val PATH_HEALTH = "/health"
        const val PATH_MODELS = "/v1/models"
        const val PATH_IMAGE_GENERATIONS = "/v1/images/generations"

        const val MAX_REQUEST_BODY_BYTES = 256 * 1024 // 256 KiB
        const val MAX_REQUEST_LINE_BYTES = 8 * 1024
        const val MAX_HEADER_BYTES = 32 * 1024
        const val MAX_HEADER_COUNT = 64
        const val MAX_PROMPT_CHARS = 16_384

        const val DEFAULT_API_IMAGE_SIDE = 512
        const val MIN_IMAGE_SIDE = ModelPrefsStore.MIN_IMAGE_GEN_SIDE // 256
        const val MAX_IMAGE_SIDE = ModelPrefsStore.MAX_IMAGE_GEN_SIDE // 1024
        const val IMAGE_SIDE_STEP = ModelPrefsStore.IMAGE_GEN_SIDE_STEP // 64
        const val MIN_API_STEPS = 1
        const val MAX_API_STEPS = 32
        const val MIN_API_CFG = 0.5
        const val MAX_API_CFG = 15.0

        const val HEADER_READ_TIMEOUT_MS = 30_000
        const val GENERATION_IO_TIMEOUT_MS = 240_000 // >= 180s
        const val RETRY_AFTER_SECONDS = 5
        private const val WORKER_THREADS = 4
        private const val SOCKET_BACKLOG = 16
        private const val DEFAULT_MODEL_CREATED_EPOCH = 1_700_000_000L

        private val SIZE_REGEX = Regex("^(\\d+)x(\\d+)$", RegexOption.IGNORE_CASE)
        private val BASE64_ALPHABET =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/".toCharArray()
        private val HEX_ALPHABET = "0123456789abcdef".toCharArray()

        /** Generates a cryptographically strong optional Bearer API key (`sk-mobi-<32 hex>`). */
        fun generateSecureApiKey(): String {
            val bytes = ByteArray(16)
            SecureRandom().nextBytes(bytes)
            val sb = StringBuilder("sk-mobi-".length + 32)
            sb.append("sk-mobi-")
            for (b in bytes) {
                val v = b.toInt() and 0xFF
                sb.append(HEX_ALPHABET[v ushr 4])
                sb.append(HEX_ALPHABET[v and 0x0F])
            }
            return sb.toString()
        }

        /** Constant-time Bearer token check. */
        internal fun isAuthorized(authHeader: String?, expectedKeyBytes: ByteArray): Boolean {
            if (expectedKeyBytes.isEmpty()) return true
            val raw = authHeader?.trim() ?: return false
            if (raw.length < 7 || !raw.regionMatches(0, "Bearer ", 0, 7, ignoreCase = true)) {
                return false
            }
            val token = raw.substring(7).trim()
            if (token.isEmpty()) return false
            return MessageDigest.isEqual(
                expectedKeyBytes,
                token.toByteArray(StandardCharsets.UTF_8),
            )
        }

        /** Parses `WxH` where both W and H are in `[256, 1024]` and multiples of 64. */
        internal fun parseValidSize(raw: String): Pair<Int, Int>? {
            val match = SIZE_REGEX.matchEntire(raw.trim()) ?: return null
            val w = match.groupValues[1].toIntOrNull() ?: return null
            val h = match.groupValues[2].toIntOrNull() ?: return null
            if (w !in MIN_IMAGE_SIDE..MAX_IMAGE_SIDE || h !in MIN_IMAGE_SIDE..MAX_IMAGE_SIDE) {
                return null
            }
            if (w % IMAGE_SIDE_STEP != 0 || h % IMAGE_SIDE_STEP != 0) {
                return null
            }
            return w to h
        }

        internal fun parseGenerationRequest(
            rawBody: String,
            installedModels: List<InstalledImageModel>,
            defaultModelId: String?,
        ): GenerationRequest {
            val root = try {
                LocalServerChatClient.MinimalJson.parse(rawBody)
            } catch (e: Exception) {
                throw HttpError(
                    statusCode = 400,
                    errorType = "invalid_request_error",
                    errorCode = "invalid_json",
                    message = "Invalid JSON request body.",
                )
            } as? Map<*, *> ?: throw HttpError(
                statusCode = 400,
                errorType = "invalid_request_error",
                errorCode = "invalid_json",
                message = "Request body must be a JSON object.",
            )

            // 1. prompt (required, non-blank string)
            val promptRaw = root["prompt"]
            if (promptRaw !is String || promptRaw.isBlank()) {
                throw HttpError(
                    statusCode = 400,
                    errorType = "invalid_request_error",
                    errorCode = "invalid_value",
                    message = "'prompt' is required and must be a non-empty string.",
                    param = "prompt",
                )
            }
            val prompt = promptRaw.trim()
            if (prompt.length > MAX_PROMPT_CHARS) {
                throw HttpError(
                    statusCode = 400,
                    errorType = "invalid_request_error",
                    errorCode = "invalid_value",
                    message = "'prompt' exceeds maximum length of $MAX_PROMPT_CHARS characters.",
                    param = "prompt",
                )
            }

            // 2. n (optional, only 1 supported)
            if (root.containsKey("n") && root["n"] != null) {
                val nVal = parseExactLong(root["n"])
                if (nVal == null || nVal != 1L) {
                    throw HttpError(
                        statusCode = 400,
                        errorType = "invalid_request_error",
                        errorCode = "invalid_value",
                        message = "Only n=1 is supported on this device.",
                        param = "n",
                    )
                }
            }

            // 3. response_format (optional, default "b64_json", only "b64_json" supported)
            if (root.containsKey("response_format") && root["response_format"] != null) {
                val fmt = root["response_format"] as? String
                if (fmt == null || fmt.trim() != "b64_json") {
                    throw HttpError(
                        statusCode = 400,
                        errorType = "invalid_request_error",
                        errorCode = "invalid_value",
                        message = "Only response_format='b64_json' is supported.",
                        param = "response_format",
                    )
                }
            }

            // 4. size (optional, default "512x512")
            val (width, height) = if (!root.containsKey("size") || root["size"] == null) {
                DEFAULT_API_IMAGE_SIDE to DEFAULT_API_IMAGE_SIDE
            } else {
                val sizeStr = root["size"] as? String
                    ?: throw HttpError(
                        statusCode = 400,
                        errorType = "invalid_request_error",
                        errorCode = "invalid_value",
                        message = "'size' must be a string in WxH format (e.g. '512x512').",
                        param = "size",
                    )
                parseValidSize(sizeStr) ?: throw HttpError(
                    statusCode = 400,
                    errorType = "invalid_request_error",
                    errorCode = "invalid_value",
                    message = "Invalid size: width and height must be multiples of $IMAGE_SIDE_STEP in [$MIN_IMAGE_SIDE, $MAX_IMAGE_SIDE].",
                    param = "size",
                )
            }

            // 5. negative_prompt (optional string)
            val negativePrompt = if (!root.containsKey("negative_prompt") || root["negative_prompt"] == null) {
                ""
            } else {
                val neg = (root["negative_prompt"] as? String)?.trim()
                    ?: throw HttpError(
                        statusCode = 400,
                        errorType = "invalid_request_error",
                        errorCode = "invalid_value",
                        message = "'negative_prompt' must be a string.",
                        param = "negative_prompt",
                    )
                if (neg.length > MAX_PROMPT_CHARS) {
                    throw HttpError(
                        statusCode = 400,
                        errorType = "invalid_request_error",
                        errorCode = "invalid_value",
                        message = "'negative_prompt' exceeds maximum length of $MAX_PROMPT_CHARS characters.",
                        param = "negative_prompt",
                    )
                }
                neg
            }

            // 6. model (optional string; defaults to active/first installed image model)
            if (installedModels.isEmpty()) {
                throw HttpError(
                    statusCode = 404,
                    errorType = "invalid_request_error",
                    errorCode = "model_not_found",
                    message = "No local image generation model is installed on this device.",
                    param = "model",
                )
            }
            val requestedModelRaw = root["model"]
            val resolvedModel = when {
                requestedModelRaw == null -> {
                    installedModels.firstOrNull { it.id == defaultModelId }
                        ?: installedModels.firstOrNull { it.id == ModelInfo.DEFAULT_IMAGE_MODEL_ID }
                        ?: installedModels.first()
                }
                requestedModelRaw is String -> {
                    val trimmed = requestedModelRaw.trim()
                    if (trimmed.isEmpty()) {
                        installedModels.firstOrNull { it.id == defaultModelId }
                            ?: installedModels.firstOrNull { it.id == ModelInfo.DEFAULT_IMAGE_MODEL_ID }
                            ?: installedModels.first()
                    } else {
                        installedModels.firstOrNull { it.id == trimmed }
                            ?: throw HttpError(
                                statusCode = 404,
                                errorType = "invalid_request_error",
                                errorCode = "model_not_found",
                                message = "Requested image model is not installed.",
                                param = "model",
                            )
                    }
                }
                else -> throw HttpError(
                    statusCode = 400,
                    errorType = "invalid_request_error",
                    errorCode = "invalid_value",
                    message = "'model' must be a string.",
                    param = "model",
                )
            }

            // 7. steps (optional int in 1..32)
            val steps = if (!root.containsKey("steps") || root["steps"] == null) {
                resolvedModel.defaultSteps.coerceIn(MIN_API_STEPS, MAX_API_STEPS)
            } else {
                val parsedSteps = parseExactLong(root["steps"])
                if (parsedSteps == null || parsedSteps !in MIN_API_STEPS.toLong()..MAX_API_STEPS.toLong()) {
                    throw HttpError(
                        statusCode = 400,
                        errorType = "invalid_request_error",
                        errorCode = "invalid_value",
                        message = "'steps' must be an integer between $MIN_API_STEPS and $MAX_API_STEPS.",
                        param = "steps",
                    )
                }
                parsedSteps.toInt()
            }

            // 8. cfg_scale (optional number in 0.5..15.0)
            val cfgScale = if (!root.containsKey("cfg_scale") || root["cfg_scale"] == null) {
                resolvedModel.defaultCfg
            } else {
                val cfgNum = root["cfg_scale"] as? Number
                val cfgDouble = cfgNum?.toDouble()
                if (cfgDouble == null || !cfgDouble.isFinite() || cfgDouble < MIN_API_CFG || cfgDouble > MAX_API_CFG) {
                    throw HttpError(
                        statusCode = 400,
                        errorType = "invalid_request_error",
                        errorCode = "invalid_value",
                        message = "'cfg_scale' must be a number between $MIN_API_CFG and $MAX_API_CFG.",
                        param = "cfg_scale",
                    )
                }
                cfgDouble.toFloat()
            }

            // 9. seed (optional int/long; negative means random)
            val seed = if (!root.containsKey("seed") || root["seed"] == null) {
                ModelPrefsStore.RANDOM_IMAGE_SEED
            } else {
                val parsedSeed = parseExactLong(root["seed"])
                    ?: throw HttpError(
                        statusCode = 400,
                        errorType = "invalid_request_error",
                        errorCode = "invalid_value",
                        message = "'seed' must be an integer.",
                        param = "seed",
                    )
                if (parsedSeed < 0L) ModelPrefsStore.RANDOM_IMAGE_SEED else parsedSeed and 0xFFFFFFFFL
            }

            return GenerationRequest(
                prompt = prompt,
                negativePrompt = negativePrompt,
                modelId = resolvedModel.id,
                width = width,
                height = height,
                steps = steps,
                cfgScale = cfgScale,
                seed = seed,
            )
        }

        private fun parseExactLong(value: Any?): Long? = when (value) {
            is Long -> value
            is Int -> value.toLong()
            is Double -> if (value.isFinite() && value % 1.0 == 0.0 &&
                value >= Long.MIN_VALUE.toDouble() && value <= Long.MAX_VALUE.toDouble()
            ) {
                value.toLong()
            } else {
                null
            }
            else -> null
        }

        internal fun readHttpRequest(
            input: BufferedInputStream,
            output: OutputStream? = null,
            deadlineNanos: Long = Long.MAX_VALUE,
            socket: Socket? = null,
        ): RawHttpRequest? {
            enforceReadDeadline(deadlineNanos, socket)
            val requestLine = readAsciiLine(input, MAX_REQUEST_LINE_BYTES, deadlineNanos, socket) ?: return null
            if (requestLine.isEmpty()) return null
            val parts = requestLine.split(' ')
            if (parts.size < 3 || !parts[2].startsWith("HTTP/")) {
                throw HttpError(400, "invalid_request_error", "malformed_request", "Malformed HTTP request line.")
            }
            val method = parts[0].trim()
            val rawTarget = parts[1].trim()
            val path = rawTarget.substringBefore('?')

            val headers = LinkedHashMap<String, String>()
            var totalHeaderBytes = 0
            var headerCount = 0
            var sawContentLength = false
            var sawTransferEncoding = false
            while (true) {
                val line = readAsciiLine(input, MAX_REQUEST_LINE_BYTES, deadlineNanos, socket)
                    ?: throw HttpError(400, "invalid_request_error", "malformed_request", "Unexpected EOF in HTTP headers.")
                if (line.isEmpty()) break
                headerCount++
                totalHeaderBytes += line.length + 2
                if (headerCount > MAX_HEADER_COUNT || totalHeaderBytes > MAX_HEADER_BYTES) {
                    throw HttpError(431, "invalid_request_error", "headers_too_large", "HTTP headers exceed size limit.")
                }
                val colon = line.indexOf(':')
                if (colon <= 0) {
                    throw HttpError(400, "invalid_request_error", "malformed_header", "Malformed HTTP header.")
                }
                val name = line.substring(0, colon).trim().lowercase(Locale.ROOT)
                val value = line.substring(colon + 1).trim()
                if (name == "content-length") {
                    if (sawContentLength || value.contains(',')) {
                        throw HttpError(
                            statusCode = 400,
                            errorType = "invalid_request_error",
                            errorCode = "duplicate_content_length",
                            message = "Multiple Content-Length headers are not allowed.",
                        )
                    }
                    sawContentLength = true
                } else if (name == "transfer-encoding") {
                    if (sawTransferEncoding) {
                        throw HttpError(
                            statusCode = 400,
                            errorType = "invalid_request_error",
                            errorCode = "duplicate_transfer_encoding",
                            message = "Multiple Transfer-Encoding headers are not supported.",
                        )
                    }
                    sawTransferEncoding = true
                }
                headers[name] = value
            }

            if (sawTransferEncoding && sawContentLength) {
                throw HttpError(
                    statusCode = 400,
                    errorType = "invalid_request_error",
                    errorCode = "conflicting_framing",
                    message = "Requests must not specify both Transfer-Encoding and Content-Length.",
                )
            }

            val expectsContinue = headers["expect"]?.equals("100-continue", ignoreCase = true) == true
            val body = when {
                sawTransferEncoding -> {
                    val te = headers["transfer-encoding"]?.trim()?.lowercase(Locale.ROOT).orEmpty()
                    if (te != "chunked") {
                        throw HttpError(
                            statusCode = 501,
                            errorType = "invalid_request_error",
                            errorCode = "unsupported_transfer_encoding",
                            message = "Unsupported Transfer-Encoding. Only 'chunked' is supported.",
                        )
                    }
                    if (expectsContinue && output != null) {
                        output.write("HTTP/1.1 100 Continue\r\n\r\n".toByteArray(StandardCharsets.ISO_8859_1))
                        output.flush()
                    }
                    readChunkedBody(input, MAX_REQUEST_BODY_BYTES, deadlineNanos, socket)
                }
                sawContentLength -> {
                    val contentLength = headers["content-length"]?.toLongOrNull()
                        ?: throw HttpError(400, "invalid_request_error", "invalid_content_length", "Invalid Content-Length header.")
                    if (contentLength < 0L) {
                        throw HttpError(400, "invalid_request_error", "invalid_content_length", "Negative Content-Length header.")
                    }
                    if (contentLength > MAX_REQUEST_BODY_BYTES.toLong()) {
                        throw HttpError(
                            statusCode = 413,
                            errorType = "invalid_request_error",
                            errorCode = "payload_too_large",
                            message = "Request body exceeds $MAX_REQUEST_BODY_BYTES byte limit.",
                        )
                    }
                    if (expectsContinue && output != null) {
                        output.write("HTTP/1.1 100 Continue\r\n\r\n".toByteArray(StandardCharsets.ISO_8859_1))
                        output.flush()
                    }
                    readExactBytes(input, contentLength.toInt(), deadlineNanos, socket)
                }
                else -> ByteArray(0)
            }

            return RawHttpRequest(
                method = method,
                rawTarget = rawTarget,
                path = path,
                headers = headers,
                body = body,
            )
        }

        private fun enforceReadDeadline(deadlineNanos: Long, socket: Socket?) {
            if (deadlineNanos == Long.MAX_VALUE) return
            val remainingNanos = deadlineNanos - System.nanoTime()
            if (remainingNanos <= 0L) {
                throw SocketTimeoutException("Overall HTTP request read deadline exceeded")
            }
            if (socket != null) {
                val remainingMs = ((remainingNanos + 999_999L) / 1_000_000L)
                    .coerceIn(1L, Int.MAX_VALUE.toLong())
                    .toInt()
                socket.soTimeout = remainingMs
            }
        }

        private fun readAsciiLine(
            input: InputStream,
            maxBytes: Int,
            deadlineNanos: Long = Long.MAX_VALUE,
            socket: Socket? = null,
        ): String? {
            val buf = ByteArrayOutputStream(128)
            var prevCr = false
            var readsSinceCheck = 0
            while (true) {
                if (readsSinceCheck == 0 || readsSinceCheck >= 32 || input.available() == 0) {
                    enforceReadDeadline(deadlineNanos, socket)
                    readsSinceCheck = 0
                }
                val b = input.read()
                readsSinceCheck++
                if (b == -1) {
                    if (buf.size() == 0 && !prevCr) return null
                    break
                }
                if (b == '\n'.code) {
                    break
                }
                if (prevCr) {
                    buf.write('\r'.code)
                    prevCr = false
                }
                if (b == '\r'.code) {
                    prevCr = true
                } else {
                    if (buf.size() >= maxBytes) {
                        throw HttpError(431, "invalid_request_error", "line_too_long", "HTTP header line too long.")
                    }
                    buf.write(b)
                }
            }
            return buf.toString(StandardCharsets.ISO_8859_1.name())
        }

        private fun readExactBytes(
            input: InputStream,
            length: Int,
            deadlineNanos: Long = Long.MAX_VALUE,
            socket: Socket? = null,
        ): ByteArray {
            val out = ByteArray(length)
            var offset = 0
            while (offset < length) {
                enforceReadDeadline(deadlineNanos, socket)
                val read = input.read(out, offset, length - offset)
                if (read < 0) {
                    throw HttpError(400, "invalid_request_error", "truncated_body", "Request body ended prematurely.")
                }
                offset += read
            }
            return out
        }

        private fun readChunkedBody(
            input: InputStream,
            maxBytes: Int,
            deadlineNanos: Long = Long.MAX_VALUE,
            socket: Socket? = null,
        ): ByteArray {
            val out = ByteArrayOutputStream()
            while (true) {
                val sizeLine = readAsciiLine(input, 128, deadlineNanos, socket)
                    ?: throw HttpError(400, "invalid_request_error", "malformed_chunk", "Unexpected EOF in chunked body.")
                val hexPart = sizeLine.substringBefore(';').trim()
                if (hexPart.isEmpty() || hexPart.length > 16) {
                    throw HttpError(400, "invalid_request_error", "malformed_chunk", "Invalid chunk size.")
                }
                val chunkSize = hexPart.toLongOrNull(16)
                    ?: throw HttpError(400, "invalid_request_error", "malformed_chunk", "Invalid chunk size.")
                if (chunkSize < 0L) {
                    throw HttpError(400, "invalid_request_error", "malformed_chunk", "Negative chunk size.")
                }
                if (chunkSize == 0L) {
                    // Consume trailing CRLF / optional trailers with strict line & byte caps.
                    var trailerCount = 0
                    var totalTrailerBytes = 0
                    while (true) {
                        val trailer = readAsciiLine(input, 1024, deadlineNanos, socket) ?: break
                        if (trailer.isEmpty()) break
                        trailerCount++
                        totalTrailerBytes += trailer.length + 2
                        if (trailerCount > MAX_HEADER_COUNT || totalTrailerBytes > MAX_HEADER_BYTES) {
                            throw HttpError(
                                statusCode = 431,
                                errorType = "invalid_request_error",
                                errorCode = "trailers_too_large",
                                message = "Chunked trailers exceed size limit.",
                            )
                        }
                    }
                    break
                }
                val remainingAllowed = maxBytes.toLong() - out.size().toLong()
                if (chunkSize > remainingAllowed) {
                    throw HttpError(
                        statusCode = 413,
                        errorType = "invalid_request_error",
                        errorCode = "payload_too_large",
                        message = "Chunked request body exceeds $maxBytes byte limit.",
                    )
                }
                val chunk = readExactBytes(input, chunkSize.toInt(), deadlineNanos, socket)
                out.write(chunk)
                val crlf = readAsciiLine(input, 16, deadlineNanos, socket)
                if (crlf == null || crlf.isNotEmpty()) {
                    throw HttpError(400, "invalid_request_error", "malformed_chunk", "Missing CRLF after chunk payload.")
                }
            }
            return out.toByteArray()
        }

        internal fun writeJsonResponse(
            output: OutputStream,
            statusCode: Int,
            body: String,
            extraHeaders: Map<String, String> = emptyMap(),
        ) {
            val bodyBytes = body.toByteArray(StandardCharsets.UTF_8)
            val reason = httpReasonPhrase(statusCode)
            val headerBlock = buildString {
                append("HTTP/1.1 ").append(statusCode).append(' ').append(reason).append("\r\n")
                if (statusCode != 204) {
                    append("Content-Type: application/json; charset=utf-8\r\n")
                }
                append("Content-Length: ").append(bodyBytes.size).append("\r\n")
                append("Access-Control-Allow-Origin: *\r\n")
                append("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n")
                append("Access-Control-Allow-Headers: Authorization, Content-Type\r\n")
                append("Access-Control-Max-Age: 86400\r\n")
                append("Cache-Control: no-store\r\n")
                append("Connection: close\r\n")
                for ((k, v) in extraHeaders) {
                    val safeK = k.replace("\r", "").replace("\n", "")
                    val safeV = v.replace("\r", "").replace("\n", "")
                    append(safeK).append(": ").append(safeV).append("\r\n")
                }
                append("\r\n")
            }
            output.write(headerBlock.toByteArray(StandardCharsets.ISO_8859_1))
            if (bodyBytes.isNotEmpty()) {
                output.write(bodyBytes)
            }
            output.flush()
        }

        internal fun formatErrorJson(error: HttpError): String {
            val paramJson = error.param?.let { LocalApiSnippetBuilder.jsonString(it) } ?: "null"
            val codeJson = error.errorCode?.let { LocalApiSnippetBuilder.jsonString(it) } ?: "null"
            return buildString {
                append("{\"error\":{\"message\":")
                // Backend diagnostics may include private paths or prompts.
                val publicMessage = when {
                    error.statusCode != 500 -> error.message
                    error.errorCode == "model_load_failed" -> "Failed to load the image model."
                    error.errorCode == "generation_failed" -> "Image generation failed."
                    else -> "Internal server error."
                }
                append(LocalApiSnippetBuilder.jsonString(publicMessage))
                append(",\"type\":")
                append(LocalApiSnippetBuilder.jsonString(error.errorType))
                append(",\"param\":")
                append(paramJson)
                append(",\"code\":")
                append(codeJson)
                append("}}")
            }
        }

        private fun extraHeadersFor(error: HttpError): Map<String, String> {
            val retry = error.retryAfterSeconds ?: return emptyMap()
            return mapOf("Retry-After" to retry.coerceAtLeast(1).toString())
        }

        private fun httpReasonPhrase(code: Int): String = when (code) {
            200 -> "OK"
            204 -> "No Content"
            400 -> "Bad Request"
            401 -> "Unauthorized"
            404 -> "Not Found"
            405 -> "Method Not Allowed"
            408 -> "Request Timeout"
            413 -> "Payload Too Large"
            431 -> "Request Header Fields Too Large"
            500 -> "Internal Server Error"
            501 -> "Not Implemented"
            503 -> "Service Unavailable"
            else -> "Status"
        }

        private fun round2(v: Double): Double? =
            if (v.isFinite()) round(v * 100.0) / 100.0 else null

        /**
         * Pure-Kotlin RFC-4648 Base64 encoder (works identically on Android API 24+
         * and standard JVM unit tests without `java.util.Base64` API 26 lint issues
         * or Android framework stubs).
         */
        internal fun encodeBase64(input: ByteArray): String {
            if (input.isEmpty()) return ""
            val outLen = ((input.size + 2) / 3) * 4
            val out = CharArray(outLen)
            var i = 0
            var o = 0
            while (i < input.size) {
                val b0 = input[i++].toInt() and 0xFF
                val hasB1 = i < input.size
                val b1 = if (hasB1) input[i++].toInt() and 0xFF else 0
                val hasB2 = i < input.size
                val b2 = if (hasB2) input[i++].toInt() and 0xFF else 0

                val triple = (b0 shl 16) or (b1 shl 8) or b2
                out[o++] = BASE64_ALPHABET[(triple ushr 18) and 0x3F]
                out[o++] = BASE64_ALPHABET[(triple ushr 12) and 0x3F]
                out[o++] = if (hasB1) BASE64_ALPHABET[(triple ushr 6) and 0x3F] else '='
                out[o++] = if (hasB2) BASE64_ALPHABET[triple and 0x3F] else '='
            }
            return String(out)
        }
    }
}
