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
 * image and video generation endpoints, along with model discovery and health.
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
    internalToken: String? = null,
    private val internalOnly: Boolean = false,
) : Closeable {

    data class InstalledImageModel(
        val id: String,
        val displayName: String,
        val defaultSteps: Int = ModelPrefsStore.DEFAULT_IMAGE_GEN_STEPS,
        val defaultCfg: Float = ModelPrefsStore.DEFAULT_IMAGE_GEN_CFG,
        val createdEpochSeconds: Long = DEFAULT_MODEL_CREATED_EPOCH,
        val isVideo: Boolean = false,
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
        val filePath: String? = null,
        val frames: Int? = null,
        val fps: Int? = null,
        val sampleRate: Int? = null,
        val channels: Int? = null,
        internal val discardOutput: (() -> Unit)? = null,
    )

    data class VideoRequest(
        val modelId: String,
        val prompt: String,
        val width: Int = 512,
        val height: Int = 288,
        val frames: Int = 56,
        val fps: Int = 24,
        val steps: Int = 2,
        val cfgScale: Float = 1f,
        val seed: Long = -1L,
        val vaeTileSize: Int? = null,
        val vaeTileHeight: Int? = null,
        val temporalTiling: Boolean = true,
    )

    data class GenerationOptions(
        val isInternalApp: Boolean = false,
        val filePath: Boolean = false,
        val outputPath: String? = null,
        val stream: Boolean = false,
    )

    /** Disconnect and progress are scoped to one HTTP request. */
    class GenerationCall internal constructor(
        val options: GenerationOptions,
        private val emit: ((String) -> Unit)? = null,
        private val localProgress: ((Int, String?) -> Unit)? = null,
        private val isOwnerActive: () -> Boolean = { true },
    ) {
        private var cancelHook: (() -> Unit)? = null
        private var finished = false
        @Volatile private var disconnected = false
        val isCancelled: Boolean get() = disconnected || !isOwnerActive()

        @Synchronized
        fun onCancel(hook: (() -> Unit)?) {
            if (finished) return
            cancelHook = hook
            if (isCancelled) hook?.invoke()
        }

        @Synchronized
        internal fun cancel() {
            if (finished || disconnected) return
            disconnected = true
            cancelHook?.invoke()
        }

        @Synchronized
        internal fun finish() {
            finished = true
            cancelHook = null
        }

        fun ensureActive() {
            if (isCancelled) throw CancellationException("Media client disconnected")
        }

        fun progress(samplePass: Int, stage: Int, step: Int, steps: Int, elapsedMs: Double, label: String? = null): Boolean {
            if (isCancelled) return false
            localProgress?.invoke(stage, label)
            if (emit != null) {
                val elapsed = if (elapsedMs.isFinite()) elapsedMs else 0.0
                val labelField = label?.let { ",\"label\":" + LocalApiSnippetBuilder.jsonString(it) }.orEmpty()
                send("""{"type":"progress","sample_pass":$samplePass,"stage":$stage,"step":$step,"steps":$steps,"elapsed_ms":$elapsed$labelField}""")
            }
            return !isCancelled
        }

        private var lastPreviewNanos: Long? = null

        fun preview(samplePass: Int, step: Int, width: Int, height: Int, rgb: ByteArray) {
            if (emit == null || isCancelled) return
            // Internal clients already apply the native UI's preview throttle.
            val now = System.nanoTime()
            if (!options.isInternalApp && lastPreviewNanos?.let { now - it < 500_000_000L } == true) return
            lastPreviewNanos = now
            send("""{"type":"preview","sample_pass":$samplePass,"step":$step,"width":$width,"height":$height,"rgb_b64":"${encodeBase64(rgb)}"}""")
        }

        private fun send(event: String) {
            try {
                emit?.invoke(event)
            } catch (_: IOException) {
                cancel()
            }
        }
    }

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
        fun isBusyForGeneration(options: GenerationOptions): Boolean = isExternallyBusy()
        fun generate(request: GenerationRequest, call: GenerationCall): GenerationResult
        fun generateVideo(request: VideoRequest, call: GenerationCall): GenerationResult =
            throw HttpError(501, "server_error", "video_unavailable", "Video backend is unavailable.")
    }

    private val expectedApiKeyBytes: ByteArray = apiKey.trim().toByteArray(StandardCharsets.UTF_8)
    private val internalTokenBytes = internalToken.orEmpty().toByteArray(StandardCharsets.UTF_8)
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

    /** Stop accepting connections while existing requests retain their sockets. */
    @Synchronized
    fun stopAccepting() {
        running.set(false)
        runCatching { serverSocket?.close() }
        serverSocket = null
        workerPool?.shutdown()
    }

    @Synchronized
    override fun close() {
        stopAccepting()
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

                val isInternalApp = isInternalApp(client.inetAddress, request.headers, internalTokenBytes)
                val wire = GenerationWire(client, input, output)
                val response = dispatch(request, isInternalApp, wire)
                if (!wire.responded) {
                    writeJsonResponse(output, response.statusCode, response.body, response.extraHeaders)
                }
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

    private class GenerationWire(
        private val socket: Socket,
        private val input: BufferedInputStream,
        private val output: OutputStream,
    ) {
        var responded = false
            private set
        @Volatile private var writeStartedAtNanos: Long? = null

        fun startStream() {
            responded = true
            output.write(
                ("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n" +
                    "Cache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n")
                    .toByteArray(StandardCharsets.UTF_8),
            )
            output.flush()
        }

        fun sendEvent(json: String) = withWriteDeadline {
            output.write("data: $json\n\n".toByteArray(StandardCharsets.UTF_8))
            output.flush()
        }

        fun sendResult(json: String) = withWriteDeadline {
            responded = true
            writeJsonResponse(output, 200, json)
        }

        private inline fun withWriteDeadline(block: () -> Unit) {
            writeStartedAtNanos = System.nanoTime()
            try {
                block()
            } finally {
                writeStartedAtNanos = null
            }
        }

        fun watchDisconnect(call: GenerationCall) {
            socket.soTimeout = 1_000
            // A single request owns the connection. The reader detects disconnects
            // during a quiet phase and bounds writes to clients that stop reading.
            Thread({
                try {
                    while (!socket.isClosed) {
                        try {
                            input.read()
                            break
                        } catch (_: SocketTimeoutException) {
                            val started = writeStartedAtNanos
                            if (started != null && System.nanoTime() - started >= GENERATION_IO_TIMEOUT_MS * 1_000_000L) {
                                break
                            }
                        }
                    }
                } catch (_: IOException) {
                    // Closing the socket also wakes this reader.
                } finally {
                    runCatching { socket.close() }
                    call.cancel()
                }
            }, "image-api-disconnect").apply { isDaemon = true }.start()
        }
    }

    private fun dispatch(
        request: RawHttpRequest,
        isInternalApp: Boolean,
        wire: GenerationWire,
    ): HttpResponse {
        val method = request.method.uppercase(Locale.ROOT)
        if (method == "OPTIONS") {
            return HttpResponse(204, "")
        }

        if (request.path == PATH_HEALTH && (!internalOnly || isInternalApp)) {
            if (method != "GET") {
                return methodNotAllowed("GET, OPTIONS")
            }
            return handleHealth()
        }

        if (!running.get() && !isInternalApp) {
            val error = HttpError(503, "server_error", "listener_stopped", "The media listener was stopped.")
            return HttpResponse(503, formatErrorJson(error))
        }
        val trackStats = !isInternalApp && (request.path == PATH_MODELS ||
            request.path == PATH_IMAGE_GENERATIONS || request.path == PATH_VIDEO_GENERATIONS)
        if (trackStats) {
            totalRequests.incrementAndGet()
        }

        val response = try {
            if (!isInternalApp && (internalOnly ||
                    (authEnabled && !isAuthorized(request.headers["authorization"], expectedApiKeyBytes)))
            ) {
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
                    PATH_IMAGE_GENERATIONS, PATH_VIDEO_GENERATIONS -> {
                        if (method != "POST") methodNotAllowed("POST, OPTIONS") else
                            handleGeneration(request, isInternalApp, wire)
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
        } catch (e: IOException) {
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
                append(if (model.isVideo) ",\"type\":\"video\"}" else ",\"type\":\"image\"}")
            }
            append("]}")
        }
        return HttpResponse(200, body)
    }

    private fun handleGeneration(request: RawHttpRequest, isInternalApp: Boolean, wire: GenerationWire): HttpResponse {
        val root = parseRequestBody(String(request.body, StandardCharsets.UTF_8))
        val options = parseOptions(root, isInternalApp)
        val installed = backend.listInstalledModels()
        val generate: (GenerationCall) -> GenerationResult = if (request.path == PATH_VIDEO_GENERATIONS) {
            val parsed = parseVideoRequest(root, installed.filter { it.isVideo })
            val run = { call: GenerationCall -> backend.generateVideo(parsed, call) }
            run
        } else {
            val parsed = parseImageRequest(root, installed.filterNot { it.isVideo }, backend.defaultModelId(), isInternalApp)
            val run = { call: GenerationCall -> backend.generate(parsed, call) }
            run
        }
        if (backend.isBusyForGeneration(options) || !generationBusy.compareAndSet(false, true)) {
            throw HttpError(503, "server_error", "engine_busy", "Media generation is already in progress.",
                retryAfterSeconds = RETRY_AFTER_SECONDS)
        }
        notifyStats()
        val call = GenerationCall(options, emit = if (options.stream) wire::sendEvent else null)
        var outputCleanup: (() -> Unit)? = null
        try {
            if (options.stream) wire.startStream()
            wire.watchDisconnect(call)
            call.ensureActive()
            val result = try {
                generate(call)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                call.ensureActive()
                val error = e as? HttpError
                    ?: HttpError(500, "server_error", "internal_error", "Internal server error.")
                if (!options.stream) throw error
                wire.sendEvent("""{"type":"error",${formatErrorJson(error).substring(1)}""")
                return HttpResponse(error.statusCode, "")
            }
            outputCleanup = result.discardOutput
            call.ensureActive()
            val json = formatResult(result, options)
            if (options.stream) {
                wire.sendEvent("""{"type":"completed",${json.substring(1)}""")
            } else {
                wire.sendResult(json)
            }
            outputCleanup = null
            return HttpResponse(200, "")
        } finally {
            call.finish()
            generationBusy.set(false)
            runCatching { outputCleanup?.invoke() }
            notifyStats()
        }
    }

    private fun formatResult(result: GenerationResult, options: GenerationOptions): String {
        val media = if (options.filePath) requireNotNull(result.filePath) else encodeBase64(result.pngBytes)
        val created = clockEpochSeconds()
        return buildString(media.length + 256) {
            append("{\"created\":")
            append(created)
            append(if (options.filePath) ",\"data\":[{\"file_path\":" else ",\"data\":[{\"b64_json\":")
            append(LocalApiSnippetBuilder.jsonString(media))
            append(",\"seed\":")
            append(result.seedUsed)
            if (result.frames != null || options.filePath || options.stream) {
                append(",\"width\":${result.width},\"height\":${result.height}")
                result.frames?.let { append(",\"frames\":$it") }
                result.fps?.let { append(",\"fps\":$it") }
                if (options.isInternalApp) {
                    result.sampleRate?.let { append(",\"sample_rate\":$it") }
                    result.channels?.let { append(",\"channels\":$it") }
                }
            }
            append("}],\"model\":")
            append(LocalApiSnippetBuilder.jsonString(result.modelId))
            if (result.frames == null) {
                append(",\"size\":")
                append(LocalApiSnippetBuilder.jsonString("${result.width}x${result.height}"))
            }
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
            if (result.timings == null && (options.stream || result.frames != null)) append(",\"timings\":{}")
            append('}')
        }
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
        const val PATH_VIDEO_GENERATIONS = "/v1/videos/generations"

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

        private val appLoopbacks = setOf(InetAddress.getByName("127.0.0.1"), InetAddress.getByName("::1"))

        internal fun isInternalApp(peer: InetAddress, headers: Map<String, String>, token: ByteArray): Boolean =
            peer in appLoopbacks && token.isNotEmpty() && headers["x-mobiinfer-client"] == "app" &&
                isAuthorized(headers["authorization"], token)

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
            val root = parseRequestBody(rawBody)
            parseOptions(root, isInternalApp = false)
            return parseImageRequest(root, installedModels.filterNot { it.isVideo }, defaultModelId)
        }

        private fun parseRequestBody(rawBody: String): Map<*, *> =
            try {
                LocalServerChatClient.MinimalJson.parse(rawBody) as? Map<*, *>
            } catch (_: Exception) {
                null
            } ?: throw HttpError(400, "invalid_request_error", "invalid_json", "Request body must be a JSON object.")

        private fun invalid(param: String, message: String): Nothing =
            throw HttpError(400, "invalid_request_error", "invalid_value", message, param)

        private fun parseOptions(root: Map<*, *>, isInternalApp: Boolean): GenerationOptions {
            val format = root["response_format"]
            val filePath = (format as? String)?.trim() == "file_path"
            if (format != null && (format as? String)?.trim() != "b64_json" && !(filePath && isInternalApp)) {
                invalid("response_format", "Unsupported response_format.")
            }
            if (!isInternalApp && root.containsKey("output_path")) {
                invalid("output_path", "output_path requires internal file_path mode.")
            }
            val outputPath = root["output_path"]?.let {
                if (!isInternalApp || !filePath || it !is String || it.isBlank() || '\u0000' in it) {
                    invalid("output_path", "output_path requires internal file_path mode.")
                }
                it
            }
            val stream = boolean(root, "stream", false)
            val mobiProgress = boolean(root, "mobi_progress", false)
            return GenerationOptions(isInternalApp, filePath, outputPath, stream || mobiProgress)
        }

        private fun boolean(root: Map<*, *>, key: String, default: Boolean): Boolean =
            if (root[key] == null) default else root[key] as? Boolean ?: invalid(key, "'$key' must be a boolean.")

        private fun parseVideoRequest(root: Map<*, *>, models: List<InstalledImageModel>): VideoRequest {
            val prompt = (root["prompt"] as? String)?.trim()
            if (prompt.isNullOrEmpty() || prompt.length > MAX_PROMPT_CHARS) {
                invalid("prompt", "'prompt' must be a non-empty string of at most $MAX_PROMPT_CHARS characters.")
            }
            val modelValue = root["model"]
            if (modelValue != null && modelValue !is String) invalid("model", "'model' must be a string.")
            val id = (modelValue as? String)?.trim().orEmpty()
            val model = (if (id.isEmpty()) models.firstOrNull() else models.firstOrNull { it.id == id })
                ?: throw HttpError(404, "invalid_request_error", "model_not_found", "Video model is not installed.", "model")
            fun integer(key: String, default: Int, range: IntRange, alignment: Int = 1): Int {
                if (root[key] == null) return default
                val value = parseExactLong(root[key])
                if (value == null || value !in range.first.toLong()..range.last.toLong() || value % alignment != 0L) {
                    invalid(key, "'$key' must be an integer in ${range.first}..${range.last} aligned to $alignment.")
                }
                return value.toInt()
            }
            val width = integer("width", 512, 128..768, 16)
            val height = integer("height", 288, 128..768, 16)
            val frames = integer("frames", 56, 17..161)
            // Native and JNI both hold an RGB buffer. Bound each allocation to
            // the same order of magnitude as the longest supported app clip.
            if (width.toLong() * height * frames * 3 > 96L * 1024 * 1024) {
                invalid("frames", "The combined video resolution and frame count exceed the safe buffer size.")
            }
            val cfg = root["cfg_scale"]?.let {
                (it as? Number)?.toDouble()?.takeIf { value -> value in MIN_API_CFG..MAX_API_CFG }
                    ?: invalid("cfg_scale", "'cfg_scale' is outside its supported range.")
            } ?: 1.0
            return VideoRequest(
                model.id, prompt, width, height, frames,
                fps = integer("fps", 24, 1..60),
                steps = integer("steps", 2, MIN_API_STEPS..MAX_API_STEPS),
                cfgScale = cfg.toFloat(),
                seed = root["seed"]?.let { parseExactLong(it) ?: invalid("seed", "'seed' must be an integer.") } ?: -1L,
                vaeTileSize = root["vae_tile_size"]?.let { integer("vae_tile_size", 0, 128..width, 16) },
                vaeTileHeight = root["vae_tile_height"]?.let { integer("vae_tile_height", 0, 128..height, 16) },
                temporalTiling = boolean(root, "temporal_tiling", true),
            )
        }

        private fun parseImageRequest(
            root: Map<*, *>,
            installedModels: List<InstalledImageModel>,
            defaultModelId: String?,
            isInternalApp: Boolean = false,
        ): GenerationRequest {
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

            // The app also accepts the larger range from its existing draw settings.
            val maxSteps = if (isInternalApp) ModelPrefsStore.MAX_IMAGE_GEN_STEPS else MAX_API_STEPS
            val steps = if (!root.containsKey("steps") || root["steps"] == null) {
                resolvedModel.defaultSteps.coerceIn(MIN_API_STEPS, maxSteps)
            } else {
                val parsedSteps = parseExactLong(root["steps"])
                if (parsedSteps == null || parsedSteps !in MIN_API_STEPS.toLong()..maxSteps.toLong()) {
                    throw HttpError(
                        statusCode = 400,
                        errorType = "invalid_request_error",
                        errorCode = "invalid_value",
                        message = "'steps' must be an integer between $MIN_API_STEPS and $maxSteps.",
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
