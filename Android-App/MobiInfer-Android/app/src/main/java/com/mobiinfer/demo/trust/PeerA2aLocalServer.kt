package com.mobiinfer.demo.trust

import com.mobiinfer.demo.tools.AgentToolsProtocol
import kotlinx.coroutines.runBlocking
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
import java.nio.charset.StandardCharsets
import java.util.Locale
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.ExecutorService
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ThreadFactory
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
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
) : Closeable {

    init {
        require(bindHost == LOOPBACK_HOST || bindHost == LAN_ANY_HOST) {
            "PeerA2aLocalServer bindHost must be '$LOOPBACK_HOST' or '$LAN_ANY_HOST', got '$bindHost'"
        }
        require(requestedPort == 0 || requestedPort in MIN_USER_PORT..MAX_PORT) {
            "Invalid PeerA2aLocalServer port: $requestedPort"
        }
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

    private val running = AtomicBoolean(false)
    private val totalRequests = AtomicLong(0L)
    private val totalAuthorizedA2a = AtomicLong(0L)
    private val totalForbidden = AtomicLong(0L)
    private val totalBusyDeferred = AtomicLong(0L)
    private val lastStatusCode = AtomicInteger(0)

    private val clientsLock = Any()
    private val activeClients = LinkedHashSet<Socket>()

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

    fun stats(): Stats = Stats(
        totalRequests = totalRequests.get(),
        totalAuthorizedA2a = totalAuthorizedA2a.get(),
        totalForbidden = totalForbidden.get(),
        totalBusyDeferred = totalBusyDeferred.get(),
        lastStatusCode = lastStatusCode.get(),
    )

    @Synchronized
    fun start(): Int {
        if (!running.compareAndSet(false, true)) {
            return boundPort
        }
        val server = ServerSocket()
        try {
            server.reuseAddress = true
            server.bind(InetSocketAddress(InetAddress.getByName(bindHost), requestedPort), SOCKET_BACKLOG)
        } catch (e: IOException) {
            running.set(false)
            try {
                server.close()
            } catch (_: IOException) {
            }
            throw e
        }

        val workerIndex = AtomicInteger(1)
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

        serverSocket = server
        workerPool = pool

        val acceptor = Thread({ acceptLoop(server, pool) }, "mobi-peer-a2a-accept").apply {
            isDaemon = true
            start()
        }
        acceptThread = acceptor
        return server.localPort
    }

    override fun close() {
        val wasRunning = running.getAndSet(false)
        val srv = serverSocket
        serverSocket = null
        try {
            srv?.close()
        } catch (_: IOException) {
        }

        val socketsSnapshot = synchronized(clientsLock) {
            val copy = activeClients.toList()
            activeClients.clear()
            copy
        }
        for (client in socketsSnapshot) {
            try {
                client.close()
            } catch (_: IOException) {
            }
        }

        val pool = workerPool
        workerPool = null
        pool?.shutdownNow()

        val acceptor = acceptThread
        acceptThread = null
        if (wasRunning && acceptor != null && acceptor !== Thread.currentThread()) {
            try {
                acceptor.join(1_000L)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
        }
    }

    private fun acceptLoop(server: ServerSocket, pool: ExecutorService) {
        while (running.get() && !server.isClosed) {
            val client = try {
                server.accept()
            } catch (_: SocketException) {
                break
            } catch (_: IOException) {
                if (!running.get()) break
                continue
            }

            if (!running.get()) {
                closeSocketQuietly(client)
                break
            }

            synchronized(clientsLock) {
                activeClients.add(client)
            }

            try {
                pool.execute {
                    try {
                        handleClient(client)
                    } finally {
                        synchronized(clientsLock) {
                            activeClients.remove(client)
                        }
                        closeSocketQuietly(client)
                    }
                }
            } catch (_: RejectedExecutionException) {
                synchronized(clientsLock) {
                    activeClients.remove(client)
                }
                try {
                    client.soTimeout = 1_000
                    writeJsonResponse(
                        out = client.getOutputStream(),
                        statusCode = 503,
                        reasonPhrase = "Service Unavailable",
                        jsonBody = """{"error":"peer_queue_full"}""",
                        extraHeaders = mapOf("Retry-After" to "5"),
                    )
                } catch (_: IOException) {
                } finally {
                    closeSocketQuietly(client)
                }
            }
        }
    }

    private fun handleClient(socket: Socket) {
        totalRequests.incrementAndGet()
        try {
            socket.soTimeout = socketTimeoutMs
            socket.tcpNoDelay = true
            val input = BufferedInputStream(socket.getInputStream())
            val output = socket.getOutputStream()

            val parsedReq = readHttpRequest(input)
            if (parsedReq == null) {
                respondError(output, 400, "Bad Request", "malformed_http_request")
                return
            }

            when {
                parsedReq.method == "GET" && parsedReq.path == PATH_HEALTH -> {
                    val body = AgentToolsProtocol.serializeJsonValue(
                        linkedMapOf(
                            "status" to "ok",
                            "protocol" to SignedPeerEnvelope.PROTOCOL_VERSION,
                        )
                    )
                    lastStatusCode.set(200)
                    writeJsonResponse(output, 200, "OK", body)
                }

                parsedReq.method == "GET" && parsedReq.path == PATH_IDENTITY -> {
                    val cardMap = identityProvider().card.toMap()
                    val body = AgentToolsProtocol.serializeJsonValue(cardMap)
                    lastStatusCode.set(200)
                    writeJsonResponse(output, 200, "OK", body)
                }

                parsedReq.method == "POST" && parsedReq.path == PeerEndpointGuard.A2A_HTTP_PATH -> {
                    val outcome = runBlocking {
                        communicator.receiveInboundEnvelope(
                            rawEnvelopeJson = parsedReq.bodyUtf8,
                            localAgentHandler = localAgentHandler,
                        )
                    }
                    when (outcome) {
                        is PeerAgentCommunicator.InboundHttpResult.Ok -> {
                            totalAuthorizedA2a.incrementAndGet()
                            lastStatusCode.set(200)
                            writeJsonResponse(output, 200, "OK", outcome.responseEnvelopeJson)
                        }
                        is PeerAgentCommunicator.InboundHttpResult.Busy -> {
                            totalBusyDeferred.incrementAndGet()
                            lastStatusCode.set(503)
                            val errJson = AgentToolsProtocol.serializeJsonValue(
                                linkedMapOf(
                                    "error" to "peer_busy",
                                    "message" to outcome.reason,
                                )
                            )
                            writeJsonResponse(
                                out = output,
                                statusCode = 503,
                                reasonPhrase = "Service Unavailable",
                                jsonBody = errJson,
                                extraHeaders = mapOf("Retry-After" to outcome.retryAfterSeconds.toString()),
                            )
                        }
                        is PeerAgentCommunicator.InboundHttpResult.Forbidden -> {
                            totalForbidden.incrementAndGet()
                            lastStatusCode.set(403)
                            val errJson = AgentToolsProtocol.serializeJsonValue(
                                linkedMapOf(
                                    "error" to "unauthorized_peer_envelope",
                                )
                            )
                            writeJsonResponse(output, 403, "Forbidden", errJson)
                        }
                    }
                }

                parsedReq.path == PATH_HEALTH ||
                    parsedReq.path == PATH_IDENTITY ||
                    parsedReq.path == PeerEndpointGuard.A2A_HTTP_PATH -> {
                    respondError(output, 405, "Method Not Allowed", "method_not_allowed")
                }

                else -> {
                    respondError(output, 404, "Not Found", "not_found")
                }
            }
        } catch (_: PayloadTooLargeException) {
            try {
                respondError(socket.getOutputStream(), 413, "Payload Too Large", "payload_too_large")
            } catch (_: IOException) {
            }
        } catch (_: IOException) {
            // Client disconnected or timed out.
        }
    }

    private fun respondError(
        out: OutputStream,
        code: Int,
        phrase: String,
        errorKey: String,
    ) {
        lastStatusCode.set(code)
        val body = """{"error":"$errorKey"}"""
        writeJsonResponse(out, code, phrase, body)
    }

    private class PayloadTooLargeException : IOException("Payload exceeds limit")

    private data class ParsedHttpRequest(
        val method: String,
        val path: String,
        val headers: Map<String, String>,
        val bodyUtf8: String,
    )

    private fun readHttpRequest(input: InputStream): ParsedHttpRequest? {
        val headerBuf = ByteArrayOutputStream(1_024)
        var state = 0 // 0, 1(\r), 2(\r\n), 3(\r\n\r)
        while (headerBuf.size() < MAX_HEADER_BYTES) {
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

        val headers = LinkedHashMap<String, String>()
        for (i in 1 until lines.size) {
            val line = lines[i]
            if (line.isEmpty()) break
            val colon = line.indexOf(':')
            if (colon <= 0) return null
            val key = line.substring(0, colon).trim().lowercase(Locale.ROOT)
            val value = line.substring(colon + 1).trim()
            headers[key] = value
        }

        // Reject Transfer-Encoding (e.g. chunked smuggling); require explicit Content-Length for POST.
        if (headers.containsKey("transfer-encoding")) {
            return null
        }

        val contentLength = if (method == "POST") {
            val rawLen = headers["content-length"] ?: return null
            val len = rawLen.toIntOrNull() ?: return null
            if (len < 0) return null
            if (len > MAX_BODY_BYTES) throw PayloadTooLargeException()
            len
        } else {
            val optLen = headers["content-length"]?.toIntOrNull() ?: 0
            if (optLen !in 0..MAX_HEADER_BYTES) return null
            optLen
        }

        val bodyBytes = ByteArray(contentLength)
        var offset = 0
        while (offset < contentLength) {
            val n = input.read(bodyBytes, offset, contentLength - offset)
            if (n < 0) return null
            offset += n
        }

        return ParsedHttpRequest(
            method = method,
            path = path,
            headers = headers,
            bodyUtf8 = bodyBytes.toString(StandardCharsets.UTF_8),
        )
    }

    private fun writeJsonResponse(
        out: OutputStream,
        statusCode: Int,
        reasonPhrase: String,
        jsonBody: String,
        extraHeaders: Map<String, String> = emptyMap(),
    ) {
        val bodyBytes = jsonBody.toByteArray(StandardCharsets.UTF_8)
        val sb = StringBuilder(256)
        sb.append("HTTP/1.1 ").append(statusCode).append(' ').append(reasonPhrase).append("\r\n")
        sb.append("Content-Type: application/json; charset=utf-8\r\n")
        sb.append("Content-Length: ").append(bodyBytes.size).append("\r\n")
        sb.append("Connection: close\r\n")
        sb.append("Cache-Control: no-store\r\n")
        for ((k, v) in extraHeaders) {
            sb.append(k).append(": ").append(v).append("\r\n")
        }
        sb.append("\r\n")
        out.write(sb.toString().toByteArray(StandardCharsets.ISO_8859_1))
        out.write(bodyBytes)
        out.flush()
    }

    private fun closeSocketQuietly(socket: Socket) {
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

        private const val WORKER_THREADS: Int = 2
        private const val SOCKET_BACKLOG: Int = 8
        private const val DEFAULT_SOCKET_TIMEOUT_MS: Int = 15_000
        private const val MAX_HEADER_BYTES: Int = 16 * 1024
        private const val MAX_BODY_BYTES: Int = PeerEnvelopeCodec.DEFAULT_MAX_ENVELOPE_BYTES
    }
}
