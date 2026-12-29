package com.mobiinfer.demo.trust

import com.mobiinfer.demo.tools.AgentToolsProtocol
import com.mobiinfer.demo.tools.SsrfGuard
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeoutOrNull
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
import java.util.Locale
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ScheduledThreadPoolExecutor
import java.util.concurrent.ThreadFactory
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

/**
 * Pure-Kotlin lightweight HTTP/1.1 listener exposing MobiInfer's peer-to-peer
 * authenticated and end-to-end encrypted A2A endpoints:
 * - `GET /health` -> service liveness & protocol version
 * - `GET /v1/mobi/identity` -> public self-certifying [AgentIdentityCard]
 * - `POST /v1/mobi/a2a` -> verifies & decrypts [SignedPeerEnvelope] via
 *   [PeerAgentCommunicator.receiveInboundEnvelope] and returns a signed E2EE reply.
 *
 * Security invariants:
 * - Validates [bindHost] strictly to `"127.0.0.1"` (loopback) or `"0.0.0.0"` (opt-in LAN).
 * - Bounded worker pool (`2` daemon threads) and bounded accept queue prevent
 *   unauthenticated connection floods from starving local Hexagon NPU / CPU threads.
 * - Enforces strict header (`16 KiB`) and body (`256 KiB`) byte caps and read timeouts
 *   before invoking cryptographic verification.
 */
class PeerA2aLocalServer(
    private val bindHost: String = LOOPBACK_HOST,
    private val requestedPort: Int = DEFAULT_PORT,
    private val identityProvider: () -> LocalAgentIdentity,
    private val communicator: PeerAgentCommunicator,
    private val localAgentHandler: suspend (
        sender: TrustedPeerRecord,
        scope: PeerCapabilityScope,
        wrappedPrompt: String,
    ) -> String,
    private val socketTimeoutMs: Int = DEFAULT_SOCKET_TIMEOUT_MS,
    private val handlerTimeoutMs: Long = DEFAULT_HANDLER_TIMEOUT_MS,
    private val nanoClock: () -> Long = System::nanoTime,
) : Closeable {

    init {
        require(bindHost == LOOPBACK_HOST || bindHost == LAN_ANY_HOST) {
            "PeerA2aLocalServer bindHost must be '$LOOPBACK_HOST' or '$LAN_ANY_HOST', got '$bindHost'"
        }
        require(requestedPort == 0 || requestedPort in MIN_USER_PORT..MAX_PORT) {
            "Invalid PeerA2aLocalServer port: $requestedPort"
        }
        require(requestedPort !in SsrfGuard.ALWAYS_BLOCKED_LOCAL_PORTS) {
            "Port $requestedPort is reserved by MobiInfer Local API"
        }
        require(handlerTimeoutMs > 0L) { "handlerTimeoutMs must be positive" }
        require(socketTimeoutMs in 500..60_000) {
            "socketTimeoutMs out of bounds: $socketTimeoutMs"
        }
    }

    data class Stats(
        val totalRequests: Long,
        val totalAuthorizedA2a: Long,
        val totalForbidden: Long,
        val totalBusyDeferred: Long,
        val lastStatusCode: Int,
    )

    private val totalRequests = AtomicLong(0L)
    private val totalAuthorizedA2a = AtomicLong(0L)
    private val totalForbidden = AtomicLong(0L)
    private val totalBusyDeferred = AtomicLong(0L)
    private val lastStatusCode = AtomicInteger(0)

    // Publish the listener and all of its resources together. A restart cannot
    // inherit queued clients or workers from an earlier bind.
    private val lifecycleLock = Any()

    @Volatile
    private var listener: Listener? = null

    private inner class Listener(val server: ServerSocket) {
        val clients = mutableSetOf<Socket>()
        private val workerIndex = AtomicInteger(1)
        val pool = ThreadPoolExecutor(
            WORKER_THREADS,
            WORKER_THREADS,
            0L,
            TimeUnit.MILLISECONDS,
            ArrayBlockingQueue(SOCKET_BACKLOG),
            ThreadFactory { r ->
                Thread(r, "mobi-peer-a2a-worker-${workerIndex.getAndIncrement()}").apply {
                    isDaemon = true
                }
            },
        )
        val writeTimeouts = ScheduledThreadPoolExecutor(1, ThreadFactory { r ->
            Thread(r, "mobi-peer-a2a-write-timeouts").apply { isDaemon = true }
        }).apply { removeOnCancelPolicy = true }
        val acceptor = Thread({ acceptLoop(this) }, "mobi-peer-a2a-accept").apply { isDaemon = true }
    }

    val boundPort: Int
        get() = listener?.server?.localPort ?: 0

    val isRunning: Boolean
        get() = listener?.server?.isClosed == false

    fun stats(): Stats = Stats(
        totalRequests = totalRequests.get(),
        totalAuthorizedA2a = totalAuthorizedA2a.get(),
        totalForbidden = totalForbidden.get(),
        totalBusyDeferred = totalBusyDeferred.get(),
        lastStatusCode = lastStatusCode.get(),
    )

    fun start(): Int = synchronized(lifecycleLock) {
        listener?.let { return it.server.localPort }

        val server = ServerSocket()
        try {
            server.reuseAddress = true
            server.bind(InetSocketAddress(InetAddress.getByName(bindHost), requestedPort), SOCKET_BACKLOG)
            val next = Listener(server)
            listener = next
            next.acceptor.start()
            server.localPort
        } catch (e: Exception) {
            listener = null
            closeQuietly(server)
            throw e
        }
    }

    override fun close() {
        val stopped = synchronized(lifecycleLock) {
            val current = listener ?: return
            listener = null
            // Release the port before a concurrent start can try to bind it.
            closeQuietly(current.server)
            current
        }

        val pending = synchronized(stopped.clients) {
            stopped.clients.toList().also { stopped.clients.clear() }
        }
        pending.forEach(::closeQuietly)
        stopped.pool.shutdownNow()
        stopped.writeTimeouts.shutdownNow()
        try {
            stopped.pool.awaitTermination(1_000L, TimeUnit.MILLISECONDS)
            stopped.writeTimeouts.awaitTermination(1_000L, TimeUnit.MILLISECONDS)
            stopped.acceptor.join(1_000L)
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
    }

    private fun acceptLoop(active: Listener) {
        while (!active.server.isClosed) {
            val client = try {
                active.server.accept()
            } catch (_: SocketException) {
                break
            } catch (_: IOException) {
                if (active.server.isClosed) break
                continue
            }

            val registered = synchronized(active.clients) {
                listener === active && active.clients.add(client)
            }
            if (!registered) {
                closeQuietly(client)
                break
            }

            try {
                active.pool.execute {
                    try {
                        handleClient(client, active.writeTimeouts)
                    } finally {
                        closeQuietly(client)
                        synchronized(active.clients) { active.clients.remove(client) }
                    }
                }
            } catch (_: RejectedExecutionException) {
                // A full queue must never make the accept thread block on a write.
                closeQuietly(client)
                synchronized(active.clients) { active.clients.remove(client) }
            }
        }
    }

    private data class HttpResponse(
        val statusCode: Int,
        val reasonPhrase: String,
        val jsonBody: String,
        val retryAfterSeconds: Int? = null,
    )

    private fun handleClient(socket: Socket, writeTimeouts: ScheduledThreadPoolExecutor) {
        totalRequests.incrementAndGet()
        val request = try {
            socket.tcpNoDelay = true
            val deadlineNanos = nanoClock() + TimeUnit.MILLISECONDS.toNanos(socketTimeoutMs.toLong())
            readHttpRequest(BufferedInputStream(socket.getInputStream()), socket, deadlineNanos)
        } catch (_: SocketTimeoutException) {
            return respond(socket, writeTimeouts, HttpResponse(408, "Request Timeout", """{"error":"request_timeout"}"""))
        } catch (_: PayloadTooLargeException) {
            return respond(socket, writeTimeouts, HttpResponse(413, "Payload Too Large", """{"error":"payload_too_large"}"""))
        } catch (_: IOException) {
            return
        }

        if (socket.isClosed) return
        val response = try {
            if (request == null) {
                HttpResponse(400, "Bad Request", """{"error":"malformed_http_request"}""")
            } else {
                dispatch(request)
            }
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
            return
        } catch (_: CancellationException) {
            return
        } catch (_: Exception) {
            HttpResponse(500, "Internal Server Error", """{"error":"internal_error"}""")
        }
        respond(socket, writeTimeouts, response)
    }

    private fun respond(socket: Socket, writeTimeouts: ScheduledThreadPoolExecutor, response: HttpResponse) {
        if (socket.isClosed) return
        lastStatusCode.set(response.statusCode)
        // SO_TIMEOUT limits reads only. Close a stalled writer independently.
        val timeoutMs = if (response.statusCode == 408) 1_000L else socketTimeoutMs.toLong()
        try {
            val timeout = writeTimeouts.schedule({ closeQuietly(socket) }, timeoutMs, TimeUnit.MILLISECONDS)
            try {
                writeJsonResponse(socket.getOutputStream(), response)
            } finally {
                timeout.cancel(false)
            }
        } catch (_: RejectedExecutionException) {
            // The listener is shutting down.
        } catch (_: IOException) {
            // The client disconnected or the write timed out.
        }
    }

    private fun dispatch(request: ParsedHttpRequest): HttpResponse = when (request.path) {
        PATH_HEALTH -> if (request.method == "GET") {
            val body = AgentToolsProtocol.serializeJsonValue(
                linkedMapOf(
                    "status" to "ok",
                    "protocol" to SignedPeerEnvelope.PROTOCOL_VERSION,
                )
            )
            HttpResponse(200, "OK", body)
        } else {
            METHOD_NOT_ALLOWED
        }
        PATH_IDENTITY -> if (request.method == "GET") {
            HttpResponse(200, "OK", AgentToolsProtocol.serializeJsonValue(identityProvider().card.toMap()))
        } else {
            METHOD_NOT_ALLOWED
        }
        PeerEndpointGuard.A2A_HTTP_PATH -> if (request.method == "POST") {
            handleEnvelope(request.bodyUtf8)
        } else {
            METHOD_NOT_ALLOWED
        }
        else -> HttpResponse(404, "Not Found", """{"error":"not_found"}""")
    }

    private fun handleEnvelope(body: String): HttpResponse {
        val outcome = runBlocking {
            withTimeoutOrNull(handlerTimeoutMs) {
                communicator.receiveInboundEnvelope(body, localAgentHandler)
            }
        }
        return when (outcome) {
            null -> {
                totalBusyDeferred.incrementAndGet()
                HttpResponse(503, "Service Unavailable", """{"error":"handler_timeout"}""", retryAfterSeconds = 5)
            }
            is PeerAgentCommunicator.InboundHttpResult.Ok -> {
                totalAuthorizedA2a.incrementAndGet()
                HttpResponse(200, "OK", outcome.responseEnvelopeJson)
            }
            is PeerAgentCommunicator.InboundHttpResult.Busy -> {
                totalBusyDeferred.incrementAndGet()
                val error = AgentToolsProtocol.serializeJsonValue(
                    linkedMapOf("error" to "peer_busy", "message" to outcome.reason)
                )
                HttpResponse(503, "Service Unavailable", error, outcome.retryAfterSeconds)
            }
            is PeerAgentCommunicator.InboundHttpResult.Forbidden -> {
                totalForbidden.incrementAndGet()
                HttpResponse(403, "Forbidden", """{"error":"unauthorized_peer_envelope"}""")
            }
        }
    }

    private class PayloadTooLargeException : IOException("Payload exceeds limit")

    private data class ParsedHttpRequest(
        val method: String,
        val path: String,
        val bodyUtf8: String,
    )

    private fun readHttpRequest(input: InputStream, socket: Socket, deadlineNanos: Long): ParsedHttpRequest? {
        var lastTimeoutMs = 0
        fun enforceDeadline() {
            val remainingNanos = deadlineNanos - nanoClock()
            if (remainingNanos <= 0L) throw SocketTimeoutException("Request read deadline exceeded")
            val remainingMs = ((remainingNanos + 999_999L) / 1_000_000L).toInt()
            if (remainingMs != lastTimeoutMs) {
                socket.soTimeout = remainingMs
                lastTimeoutMs = remainingMs
            }
        }

        val headerBuf = ByteArrayOutputStream(1_024)
        var state = 0 // 0, 1(\r), 2(\r\n), 3(\r\n\r)
        while (headerBuf.size() < MAX_HEADER_BYTES) {
            enforceDeadline()
            val b = input.read()
            if (b < 0) return null
            headerBuf.write(b)
            state = when {
                state == 0 && b == '\r'.code -> 1
                state == 1 && b == '\n'.code -> 2
                state == 2 && b == '\r'.code -> 3
                state == 3 && b == '\n'.code -> 4
                b == '\r'.code -> 1
                else -> 0
            }
            if (state == 4) break
        }
        if (state != 4) return null

        val headerText = headerBuf.toString(StandardCharsets.ISO_8859_1.name())
        val lines = headerText.split("\r\n")
        val requestLine = lines.firstOrNull()?.trim().orEmpty()
        val parts = requestLine.split(' ')
        if (parts.size < 2) return null
        val method = parts[0].uppercase(Locale.ROOT)
        val rawTarget = parts[1]
        val path = rawTarget.substringBefore('?').ifEmpty { "/" }

        var declaredLength: Int? = null
        for (i in 1 until lines.size) {
            val line = lines[i]
            if (line.isEmpty()) break
            val colon = line.indexOf(':')
            if (colon <= 0) return null
            when (line.substring(0, colon).trim().lowercase(Locale.ROOT)) {
                "transfer-encoding" -> return null
                "content-length" -> {
                    if (declaredLength != null) return null
                    val raw = line.substring(colon + 1).trim(' ', '\t')
                    if (raw.isEmpty() || !raw.all { it in '0'..'9' }) return null
                    declaredLength = raw.toIntOrNull() ?: return null
                }
            }
        }

        val contentLength = declaredLength ?: if (method == "POST") return null else 0
        if (method != "POST" && contentLength > MAX_HEADER_BYTES) return null
        if (contentLength > MAX_BODY_BYTES) throw PayloadTooLargeException()

        val bodyBytes = ByteArray(contentLength)
        var offset = 0
        while (offset < contentLength) {
            enforceDeadline()
            val n = input.read(bodyBytes, offset, contentLength - offset)
            if (n < 0) return null
            offset += n
        }

        enforceDeadline()
        return ParsedHttpRequest(
            method = method,
            path = path,
            bodyUtf8 = bodyBytes.toString(StandardCharsets.UTF_8),
        )
    }

    private fun writeJsonResponse(out: OutputStream, response: HttpResponse) {
        val bodyBytes = response.jsonBody.toByteArray(StandardCharsets.UTF_8)
        val sb = StringBuilder(256)
        sb.append("HTTP/1.1 ").append(response.statusCode).append(' ').append(response.reasonPhrase).append("\r\n")
        sb.append("Content-Type: application/json; charset=utf-8\r\n")
        sb.append("Content-Length: ").append(bodyBytes.size).append("\r\n")
        sb.append("Connection: close\r\n")
        sb.append("Cache-Control: no-store\r\n")
        response.retryAfterSeconds?.let {
            sb.append("Retry-After: ").append(it).append("\r\n")
        }
        sb.append("\r\n")
        out.write(sb.toString().toByteArray(StandardCharsets.ISO_8859_1))
        out.write(bodyBytes)
        out.flush()
    }

    private fun closeQuietly(socket: Closeable) {
        try {
            socket.close()
        } catch (_: IOException) {
        }
    }

    companion object {
        const val LOOPBACK_HOST: String = "127.0.0.1"
        const val LAN_ANY_HOST: String = "0.0.0.0"
        const val DEFAULT_PORT: Int = 8089
        const val MIN_USER_PORT: Int = 1024
        const val MAX_PORT: Int = 65_535
        const val PATH_HEALTH: String = "/health"
        const val PATH_IDENTITY: String = "/v1/mobi/identity"

        private val METHOD_NOT_ALLOWED = HttpResponse(405, "Method Not Allowed", """{"error":"method_not_allowed"}""")
        internal const val DEFAULT_HANDLER_TIMEOUT_MS = 30_000L
        private const val WORKER_THREADS: Int = 2
        private const val SOCKET_BACKLOG: Int = 8
        private const val DEFAULT_SOCKET_TIMEOUT_MS: Int = 15_000
        private const val MAX_HEADER_BYTES: Int = 16 * 1024
        private const val MAX_BODY_BYTES: Int = PeerEnvelopeCodec.DEFAULT_MAX_ENVELOPE_BYTES
    }
}
