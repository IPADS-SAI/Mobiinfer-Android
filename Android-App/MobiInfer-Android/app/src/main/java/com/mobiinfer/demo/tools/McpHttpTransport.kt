package com.mobiinfer.demo.tools

import com.mobiinfer.demo.runCatchingNonCancellation
import java.io.IOException
import java.io.StringReader
import java.net.HttpURLConnection
import java.net.URI
import java.net.URISyntaxException
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.coroutines.EmptyCoroutineContext
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull

/**
 * Configuration for a single Model Context Protocol (MCP) server endpoint.
 *
 * Security invariants:
 * - Defaults to strict remote HTTPS-only (`allowLoopback = false`) and
 *   read-only tool visibility (`allowWriteTools = false`).
 * - [toString] redacts [authBearerToken], [customHeaders], and any credentials
 *   or query parameters in [endpointUrl] so secrets never leak into logs or
 *   diagnostics.
 */
data class McpServerConfig(
    val serverId: String,
    val slug: String,
    val endpointUrl: String,
    val allowLoopback: Boolean = false,
    val allowWriteTools: Boolean = false,
    val authBearerToken: String? = null,
    val customHeaders: Map<String, String> = emptyMap(),
    val blockedLocalPorts: Set<Int> = emptySet(),
) {
    init {
        require(serverId.isNotBlank()) { "serverId must not be blank" }
        require(slug.isNotBlank()) { "slug must not be blank" }
        require(endpointUrl.isNotBlank()) { "endpointUrl must not be blank" }
        require(blockedLocalPorts.all { it in 1..65_535 }) {
            "blockedLocalPorts must contain valid TCP ports (1..65535)"
        }
    }

    fun accessPolicy(): McpToolClassifier.McpServerAccessPolicy =
        McpToolClassifier.McpServerAccessPolicy(allowWriteTools = allowWriteTools)

    override fun toString(): String =
        "McpServerConfig(serverId=$serverId, slug=$slug, endpointUrl=${redactEndpointUrl(endpointUrl)}, " +
            "allowLoopback=$allowLoopback, allowWriteTools=$allowWriteTools, " +
            "authBearerToken=${if (authBearerToken.isNullOrEmpty()) "null" else "<redacted>"}, " +
            "customHeaderCount=${customHeaders.size}, blockedLocalPorts=$blockedLocalPorts)"

    companion object {
        internal fun redactEndpointUrl(rawUrl: String): String {
            val trimmed = rawUrl.trim()
            if (trimmed.isEmpty()) return "<empty>"
            return try {
                val uri = URI(trimmed)
                val scheme = uri.scheme?.lowercase(Locale.ROOT) ?: return "<redacted>"
                val host = uri.host ?: return "<redacted>"
                val formattedHost = if (host.contains(':') && !host.startsWith('[')) "[$host]" else host
                val portPart = if (uri.port != -1) ":${uri.port}" else ""
                val pathPart = uri.rawPath.orEmpty()
                "$scheme://$formattedHost$portPart$pathPart"
            } catch (_: URISyntaxException) {
                "<redacted>"
            }
        }
    }
}

/**
 * Pure-Kotlin, zero-dependency Streamable HTTP (`2025-03-26`) MCP JSON-RPC
 * transport layered strictly on top of [SafeHttpClient], [SsrfGuard], and
 * [McpProtocol].
 *
 * Security invariants:
 * - Strict SSRF & MobiInfer self-port isolation:
 *   - `allowLoopback == false` -> [SsrfGuard.Policy.remote] (strict HTTPS on
 *     port 443, blocking all private/loopback/link-local/metadata IPs).
 *   - `allowLoopback == true` -> [SsrfGuard.Policy.explicitLoopback] merging
 *     [SsrfGuard.ALWAYS_BLOCKED_LOCAL_PORTS] (`8080`, `8081`),
 *     [McpServerConfig.blockedLocalPorts], and any dynamic
 *     [extraBlockedLocalPortsProvider] ports (e.g., MobiInfer's
 *     `internalLoopbackPort`) so local MCP requests can NEVER hit MobiInfer's
 *     own local API servers.
 * - ALWAYS pins `maxRedirects = 0` on every MCP POST request so bearer tokens,
 *   custom headers, session IDs, and JSON-RPC bodies NEVER follow redirects to
 *   another origin.
 * - Accepts `application/json` and `text/event-stream` responses, validates
 *   `Mcp-Session-Id` strictly as printable ASCII (`0x21..0x7E`, no CRLF,
 *   bounded length), and parses SSE responses via
 *   [McpProtocol.parseJsonRpcResponseFromSse] with hard event/byte caps.
 * - Executes blocking HTTP strictly inside `withContext(ioDispatcher)` with
 *   [runCatchingNonCancellation], aborts in-flight sockets immediately upon
 *   coroutine cancellation when using the default tracking HTTP client, and
 *   provides best-effort bounded [sendCancelledNotification].
 */
class McpHttpTransport(
    val serverConfig: McpServerConfig,
    private val config: Config = Config(),
    private val httpClient: SafeHttpClient? = null,
    private val dnsResolver: SsrfGuard.DnsResolver = SsrfGuard.SystemDnsResolver,
    private val connectionOpener: SafeHttpClient.ConnectionOpener = SafeHttpClient.DefaultConnectionOpener,
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
    private val extraBlockedLocalPortsProvider: () -> Set<Int> = { emptySet() },
) {

    companion object {
        const val HEADER_MCP_SESSION_ID: String = "Mcp-Session-Id"
        const val HEADER_MCP_PROTOCOL_VERSION: String = "MCP-Protocol-Version"
        const val ACCEPT_STREAMABLE_HTTP: String = "application/json, text/event-stream"
        const val CONTENT_TYPE_JSON_UTF8: String = "application/json; charset=utf-8"

        const val MAX_SESSION_ID_CHARS: Int = 256
        const val DEFAULT_MAX_WIRE_BYTES: Long = SafeHttpClient.DEFAULT_MAX_WIRE_BYTES
        const val DEFAULT_MAX_DECOMPRESSED_BYTES: Long = SafeHttpClient.DEFAULT_MAX_DECOMPRESSED_BYTES
        const val DEFAULT_CONNECT_TIMEOUT_MS: Int = SafeHttpClient.DEFAULT_CONNECT_TIMEOUT_MS
        const val DEFAULT_READ_TIMEOUT_MS: Int = SafeHttpClient.DEFAULT_READ_TIMEOUT_MS
        const val DEFAULT_TOTAL_BUDGET_MS: Long = SafeHttpClient.DEFAULT_TOTAL_BUDGET_MS
        const val DEFAULT_CANCEL_NOTIFICATION_TIMEOUT_MS: Long = 1_500L
        const val MAX_CANCEL_NOTIFICATION_TIMEOUT_MS: Long = 2_000L

        val RPC_ALLOWED_CONTENT_TYPES: Set<String> = setOf(
            "application/json",
            "text/event-stream",
        )

        val NOTIFICATION_ALLOWED_CONTENT_TYPES: Set<String> = setOf(
            "application/json",
            "text/event-stream",
            "text/plain",
        )

        private val RESERVED_CUSTOM_HEADERS: Set<String> = setOf(
            "host",
            "accept-encoding",
            "connection",
            "content-length",
            "content-type",
            "accept",
            "mcp-session-id",
            "mcp-protocol-version",
            "transfer-encoding",
            "te",
            "trailer",
            "upgrade",
            "keep-alive",
            "proxy-connection",
            "proxy-authorization",
        )

        /**
         * Resolves the strict [SsrfGuard.Policy] for [serverConfig], always
         * blocking MobiInfer's reserved local ports (`8080`, `8081`) plus any
         * configured or dynamic local ports when loopback mode is enabled.
         */
        fun resolveSsrfPolicy(
            serverConfig: McpServerConfig,
            extraBlockedLocalPorts: Set<Int> = emptySet(),
        ): SsrfGuard.Policy = if (serverConfig.allowLoopback) {
            val allBlocked = LinkedHashSet<Int>(
                SsrfGuard.ALWAYS_BLOCKED_LOCAL_PORTS.size +
                    serverConfig.blockedLocalPorts.size +
                    extraBlockedLocalPorts.size,
            )
            allBlocked.addAll(SsrfGuard.ALWAYS_BLOCKED_LOCAL_PORTS)
            allBlocked.addAll(serverConfig.blockedLocalPorts)
            allBlocked.addAll(extraBlockedLocalPorts)
            SsrfGuard.Policy.explicitLoopback(blockedLocalPorts = allBlocked)
        } else {
            SsrfGuard.Policy.remote()
        }

        /**
         * Strictly validates an `Mcp-Session-Id` header value: non-empty,
         * bounded to [MAX_SESSION_ID_CHARS], printable visible ASCII only
         * (`0x21..0x7E`, rejecting CR/LF, spaces, control chars, and non-ASCII).
         */
        fun isValidSessionId(raw: String?): Boolean {
            if (raw.isNullOrEmpty() || raw.length > MAX_SESSION_ID_CHARS) return false
            for (ch in raw) {
                if (ch.code !in 0x21..0x7E) return false
            }
            return true
        }

        internal fun isValidBearerToken(token: String): Boolean {
            if (token.isEmpty()) return false
            for (ch in token) {
                if (ch.code !in 0x21..0x7E) return false
            }
            return true
        }

        internal fun containsForbiddenControlChar(raw: String): Boolean {
            for (ch in raw) {
                if ((ch.code < 0x20 && ch != '\t') || ch.code == 0x7F) return true
            }
            return false
        }
    }

    data class Config(
        val clientName: String = McpProtocol.DEFAULT_CLIENT_NAME,
        val clientVersion: String = McpProtocol.DEFAULT_CLIENT_VERSION,
        val protocolVersion: String = McpProtocol.DEFAULT_PROTOCOL_VERSION,
        val maxWireBytes: Long = DEFAULT_MAX_WIRE_BYTES,
        val maxDecompressedBytes: Long = DEFAULT_MAX_DECOMPRESSED_BYTES,
        val connectTimeoutMs: Int = DEFAULT_CONNECT_TIMEOUT_MS,
        val readTimeoutMs: Int = DEFAULT_READ_TIMEOUT_MS,
        val totalBudgetMs: Long = DEFAULT_TOTAL_BUDGET_MS,
        val maxSseEvents: Int = McpProtocol.DEFAULT_MAX_SSE_EVENTS,
        val maxSseEventBytes: Int = McpProtocol.DEFAULT_MAX_SSE_EVENT_BYTES,
        val maxSseTotalBytes: Long = McpProtocol.DEFAULT_MAX_SSE_TOTAL_BYTES,
        val cancelNotificationTimeoutMs: Long = DEFAULT_CANCEL_NOTIFICATION_TIMEOUT_MS,
    ) {
        init {
            require(clientName.isNotBlank()) { "clientName must not be blank" }
            require(clientVersion.isNotBlank()) { "clientVersion must not be blank" }
            require(protocolVersion.isNotBlank()) { "protocolVersion must not be blank" }
            require(SafeHttpClient.isValidHeaderValue(protocolVersion)) {
                "protocolVersion contains invalid HTTP header characters"
            }
            require(maxWireBytes in 1L until Long.MAX_VALUE) {
                "maxWireBytes must be positive, got $maxWireBytes"
            }
            require(maxDecompressedBytes in 1L..Int.MAX_VALUE.toLong()) {
                "maxDecompressedBytes must be in 1..${Int.MAX_VALUE}, got $maxDecompressedBytes"
            }
            require(connectTimeoutMs > 0) { "connectTimeoutMs must be positive" }
            require(readTimeoutMs > 0) { "readTimeoutMs must be positive" }
            require(totalBudgetMs > 0L) { "totalBudgetMs must be positive" }
            require(maxSseEvents >= 1) { "maxSseEvents must be >= 1" }
            require(maxSseEventBytes >= 1) { "maxSseEventBytes must be >= 1" }
            require(maxSseTotalBytes >= 1L) { "maxSseTotalBytes must be >= 1" }
            require(cancelNotificationTimeoutMs in 1L..MAX_CANCEL_NOTIFICATION_TIMEOUT_MS) {
                "cancelNotificationTimeoutMs must be in 1..$MAX_CANCEL_NOTIFICATION_TIMEOUT_MS"
            }
        }
    }

    enum class TransportErrorCode {
        CONFIGURATION_ERROR,
        SSRF_BLOCKED,
        REDIRECT_BLOCKED,
        TIMEOUT,
        AUTHENTICATION_ERROR,
        SESSION_EXPIRED,
        INVALID_SESSION_ID,
        HTTP_ERROR,
        DISALLOWED_CONTENT_TYPE,
        SIZE_LIMIT_EXCEEDED,
        NETWORK_ERROR,
        JSON_RPC_ERROR,
        INVALID_RESPONSE,
    }

    sealed class RpcOutcome {
        data class Success(
            val requestId: Long,
            val result: Map<String, Any?>,
            val sessionId: String?,
        ) : RpcOutcome()

        data class Failure(
            val code: TransportErrorCode,
            val safeMessage: String,
            val httpStatus: Int? = null,
            val rpcErrorCode: Int? = null,
            val ssrfCode: SsrfGuard.RejectionCode? = null,
        ) : RpcOutcome()
    }

    sealed class NotificationOutcome {
        data class Accepted(val sessionId: String?) : NotificationOutcome()
        data class Failure(
            val code: TransportErrorCode,
            val safeMessage: String,
            val httpStatus: Int? = null,
            val ssrfCode: SsrfGuard.RejectionCode? = null,
        ) : NotificationOutcome()
    }

    private class ActiveCallSlot {
        private val cancelled = AtomicBoolean(false)
        private val activeConnection = AtomicReference<HttpURLConnection?>(null)

        fun attach(connection: HttpURLConnection): Boolean {
            activeConnection.set(connection)
            if (cancelled.get()) {
                disconnectQuietly(connection)
                return false
            }
            return true
        }

        fun cancel() {
            cancelled.set(true)
            disconnectQuietly(activeConnection.getAndSet(null))
        }

        fun cancelAsync() {
            cancelled.set(true)
            val conn = activeConnection.getAndSet(null) ?: return
            try {
                Dispatchers.IO.dispatch(EmptyCoroutineContext) {
                    disconnectQuietly(conn)
                }
            } catch (_: Throwable) {
                disconnectQuietly(conn)
            }
        }

        fun clear() {
            activeConnection.set(null)
        }

        private fun disconnectQuietly(connection: HttpURLConnection?) {
            if (connection == null) return
            try {
                connection.disconnect()
            } catch (_: Throwable) {
                // Best-effort abort.
            }
        }
    }

    private val requestIdSequence = AtomicLong(1L)
    private val sessionLock = Any()
    private var _sessionId: String? = null
    private val activeCallSlot = ThreadLocal<ActiveCallSlot>()

    private val internalHttpClient: SafeHttpClient by lazy {
        SafeHttpClient(
            defaultConfig = buildBaseHttpConfig(
                allowedContentTypes = RPC_ALLOWED_CONTENT_TYPES,
                effectiveBudgetMs = config.totalBudgetMs,
            ),
            dnsResolver = dnsResolver,
            connectionOpener = SafeHttpClient.ConnectionOpener { url, target ->
                val connection = connectionOpener.open(url, target)
                val slot = activeCallSlot.get()
                if (slot != null && !slot.attach(connection)) {
                    throw IOException("MCP request cancelled before connect")
                }
                connection
            },
        )
    }

    val currentSessionId: String?
        get() = synchronized(sessionLock) { _sessionId }

    fun allocateRequestId(): Long = requestIdSequence.getAndIncrement()

    fun resetSession() {
        synchronized(sessionLock) {
            _sessionId = null
        }
    }

    /**
     * Performs the MCP `initialize` handshake and captures any validated
     * `Mcp-Session-Id` returned by the server.
     */
    suspend fun initialize(remainingBudgetMs: Long? = null): RpcOutcome {
        val requestId = allocateRequestId()
        val payload = McpProtocol.buildInitializeRequest(
            id = requestId,
            clientName = config.clientName,
            clientVersion = config.clientVersion,
            protocolVersion = config.protocolVersion,
        )
        return sendRpcRequest(
            requestId = requestId,
            jsonPayload = payload,
            remainingBudgetMs = remainingBudgetMs,
        )
    }

    /**
     * Sends the MCP `notifications/initialized` notification after a successful
     * [initialize] handshake.
     */
    suspend fun sendInitializedNotification(
        remainingBudgetMs: Long? = null,
    ): NotificationOutcome = sendNotification(
        jsonPayload = McpProtocol.buildInitializedNotification(),
        remainingBudgetMs = remainingBudgetMs,
    )

    /**
     * Calls MCP `tools/list` with an optional pagination [cursor].
     */
    suspend fun listTools(
        cursor: String? = null,
        remainingBudgetMs: Long? = null,
    ): RpcOutcome {
        val requestId = allocateRequestId()
        val payload = McpProtocol.buildToolsListRequest(
            id = requestId,
            cursor = cursor,
        )
        return sendRpcRequest(
            requestId = requestId,
            jsonPayload = payload,
            remainingBudgetMs = remainingBudgetMs,
        )
    }

    /**
     * Calls MCP `tools/call` for [rawToolName] with validated [argumentsJson].
     */
    suspend fun callTool(
        rawToolName: String,
        argumentsJson: String = "{}",
        requestId: Long = allocateRequestId(),
        remainingBudgetMs: Long? = null,
    ): RpcOutcome {
        val payload = try {
            McpProtocol.buildToolsCallRequest(
                id = requestId,
                toolName = rawToolName,
                argumentsJson = argumentsJson,
            )
        } catch (_: IllegalArgumentException) {
            return RpcOutcome.Failure(
                code = TransportErrorCode.CONFIGURATION_ERROR,
                safeMessage = "Invalid MCP tool call arguments: expected a valid JSON object.",
            )
        }
        return sendRpcRequest(
            requestId = requestId,
            jsonPayload = payload,
            remainingBudgetMs = remainingBudgetMs,
        )
    }

    /**
     * Best-effort `notifications/cancelled` delivery bounded to [timeoutMs]
     * (capped at [MAX_CANCEL_NOTIFICATION_TIMEOUT_MS]). Runs inside
     * [NonCancellable] so cleanup succeeds even from a cancelled coroutine,
     * and never throws on cleanup failure.
     */
    suspend fun sendCancelledNotification(
        requestId: Long,
        reason: String? = "User cancelled",
        timeoutMs: Long = config.cancelNotificationTimeoutMs,
    ): Boolean {
        val boundedTimeoutMs = timeoutMs.coerceIn(1L, MAX_CANCEL_NOTIFICATION_TIMEOUT_MS)
        val payload = McpProtocol.buildCancelledNotification(
            requestId = requestId,
            reason = reason,
        )
        val outcome = withContext(NonCancellable) {
            withTimeoutOrNull(boundedTimeoutMs) {
                val attempt = runCatchingNonCancellation {
                    sendNotification(
                        jsonPayload = payload,
                        remainingBudgetMs = boundedTimeoutMs,
                    )
                }
                val err = attempt.exceptionOrNull()
                if (err is Error) throw err
                attempt.getOrNull() is NotificationOutcome.Accepted
            }
        }
        return outcome == true
    }

    internal suspend fun sendRpcRequest(
        requestId: Long,
        jsonPayload: String,
        remainingBudgetMs: Long? = null,
    ): RpcOutcome {
        if (remainingBudgetMs != null && remainingBudgetMs <= 0L) {
            return RpcOutcome.Failure(
                code = TransportErrorCode.TIMEOUT,
                safeMessage = "MCP request failed: request timed out.",
            )
        }

        val sessionBeforeRequest = currentSessionId
        val requestHeaders = buildRequestHeaders(sessionBeforeRequest)
            ?: return RpcOutcome.Failure(
                code = TransportErrorCode.CONFIGURATION_ERROR,
                safeMessage = "MCP server configuration contains invalid authentication or header settings.",
            )

        val effectiveBudgetMs = computeEffectiveBudgetMs(remainingBudgetMs)
        val requestConfig = try {
            buildBaseHttpConfig(
                allowedContentTypes = RPC_ALLOWED_CONTENT_TYPES,
                effectiveBudgetMs = effectiveBudgetMs,
            )
        } catch (_: RuntimeException) {
            return RpcOutcome.Failure(
                code = TransportErrorCode.CONFIGURATION_ERROR,
                safeMessage = "MCP request blocked: failed to resolve local port security policy.",
            )
        }
        val bodyBytes = jsonPayload.toByteArray(Charsets.UTF_8)

        val httpAttempt = runCatchingNonCancellation {
            executeBlockingPost(
                headers = requestHeaders,
                bodyBytes = bodyBytes,
                requestConfig = requestConfig,
            )
        }
        val unexpectedError = httpAttempt.exceptionOrNull()
        if (unexpectedError is Error) throw unexpectedError

        val httpResult = httpAttempt.getOrElse {
            return RpcOutcome.Failure(
                code = TransportErrorCode.NETWORK_ERROR,
                safeMessage = "MCP request failed: unexpected transport error.",
            )
        }

        return when (httpResult) {
            is SafeHttpClient.Result.Failure -> {
                if (httpResult.code == SafeHttpClient.ErrorCode.HTTP_ERROR &&
                    httpResult.httpStatus == 404 &&
                    sessionBeforeRequest != null
                ) {
                    clearSessionIfMatches(sessionBeforeRequest)
                    RpcOutcome.Failure(
                        code = TransportErrorCode.SESSION_EXPIRED,
                        safeMessage = "MCP request failed: server session expired (HTTP 404).",
                        httpStatus = 404,
                    )
                } else {
                    mapHttpFailureToRpcFailure(httpResult)
                }
            }

            is SafeHttpClient.Result.Success -> parseRpcHttpResponse(
                requestId = requestId,
                response = httpResult.response,
            )
        }
    }

    internal suspend fun sendNotification(
        jsonPayload: String,
        remainingBudgetMs: Long? = null,
    ): NotificationOutcome {
        if (remainingBudgetMs != null && remainingBudgetMs <= 0L) {
            return NotificationOutcome.Failure(
                code = TransportErrorCode.TIMEOUT,
                safeMessage = "MCP notification failed: request timed out.",
            )
        }

        val sessionBeforeRequest = currentSessionId
        val requestHeaders = buildRequestHeaders(sessionBeforeRequest)
            ?: return NotificationOutcome.Failure(
                code = TransportErrorCode.CONFIGURATION_ERROR,
                safeMessage = "MCP server configuration contains invalid authentication or header settings.",
            )

        val effectiveBudgetMs = computeEffectiveBudgetMs(remainingBudgetMs)
        val requestConfig = try {
            buildBaseHttpConfig(
                allowedContentTypes = NOTIFICATION_ALLOWED_CONTENT_TYPES,
                effectiveBudgetMs = effectiveBudgetMs,
            )
        } catch (_: RuntimeException) {
            return NotificationOutcome.Failure(
                code = TransportErrorCode.CONFIGURATION_ERROR,
                safeMessage = "MCP notification blocked: failed to resolve local port security policy.",
            )
        }
        val bodyBytes = jsonPayload.toByteArray(Charsets.UTF_8)

        val httpAttempt = runCatchingNonCancellation {
            executeBlockingPost(
                headers = requestHeaders,
                bodyBytes = bodyBytes,
                requestConfig = requestConfig,
            )
        }
        val unexpectedError = httpAttempt.exceptionOrNull()
        if (unexpectedError is Error) throw unexpectedError

        val httpResult = httpAttempt.getOrElse {
            return NotificationOutcome.Failure(
                code = TransportErrorCode.NETWORK_ERROR,
                safeMessage = "MCP notification failed: unexpected transport error.",
            )
        }

        return when (httpResult) {
            is SafeHttpClient.Result.Success -> {
                val sessionParse = parseValidatedSessionId(httpResult.response.headers)
                if (!sessionParse.valid) {
                    return NotificationOutcome.Failure(
                        code = TransportErrorCode.INVALID_SESSION_ID,
                        safeMessage = sessionParse.errorMessage ?: "MCP server returned an invalid session header.",
                        httpStatus = httpResult.response.statusCode,
                    )
                }
                commitSessionId(sessionParse.sessionId)
                NotificationOutcome.Accepted(sessionId = currentSessionId)
            }

            is SafeHttpClient.Result.Failure -> {
                // Streamable HTTP (2025-03-26) allows servers to reply `202 Accepted`
                // with an empty body and no Content-Type header for notifications.
                if (httpResult.code == SafeHttpClient.ErrorCode.DISALLOWED_CONTENT_TYPE &&
                    httpResult.httpStatus == 202 &&
                    httpResult.message == "Disallowed or missing Content-Type: ''"
                ) {
                    return NotificationOutcome.Accepted(sessionId = currentSessionId)
                }
                if (httpResult.code == SafeHttpClient.ErrorCode.HTTP_ERROR &&
                    httpResult.httpStatus == 404 &&
                    sessionBeforeRequest != null
                ) {
                    clearSessionIfMatches(sessionBeforeRequest)
                    return NotificationOutcome.Failure(
                        code = TransportErrorCode.SESSION_EXPIRED,
                        safeMessage = "MCP notification failed: server session expired (HTTP 404).",
                        httpStatus = 404,
                    )
                }
                val mapped = mapHttpFailureToRpcFailure(httpResult)
                NotificationOutcome.Failure(
                    code = mapped.code,
                    safeMessage = mapped.safeMessage,
                    httpStatus = mapped.httpStatus,
                    ssrfCode = mapped.ssrfCode,
                )
            }
        }
    }

    private suspend fun executeBlockingPost(
        headers: Map<String, String>,
        bodyBytes: ByteArray,
        requestConfig: SafeHttpClient.Config,
    ): SafeHttpClient.Result = withContext(ioDispatcher) {
        currentCoroutineContext().ensureActive()
        val client = httpClient ?: internalHttpClient
        val slot = ActiveCallSlot()
        suspendCancellableCoroutine { cont ->
            val completed = AtomicBoolean(false)
            cont.invokeOnCancellation {
                slot.cancelAsync()
            }
            val blockingTask = Runnable {
                if (!cont.isActive) {
                    slot.cancel()
                    return@Runnable
                }
                try {
                    activeCallSlot.set(slot)
                    val result = client.request(
                        url = serverConfig.endpointUrl,
                        method = "POST",
                        headers = headers,
                        requestBody = bodyBytes,
                        config = requestConfig,
                    )
                    if (completed.compareAndSet(false, true) && cont.isActive) {
                        cont.resume(result)
                    }
                } catch (t: Throwable) {
                    if (completed.compareAndSet(false, true) && cont.isActive) {
                        cont.resumeWithException(t)
                    } else if (t is Error) {
                        throw t
                    }
                } finally {
                    slot.clear()
                    activeCallSlot.remove()
                }
            }
            try {
                if (ioDispatcher.isDispatchNeeded(EmptyCoroutineContext)) {
                    ioDispatcher.dispatch(EmptyCoroutineContext, blockingTask)
                } else {
                    blockingTask.run()
                }
            } catch (t: Throwable) {
                if (completed.compareAndSet(false, true) && cont.isActive) {
                    cont.resumeWithException(t)
                }
            }
        }
    }

    private fun parseRpcHttpResponse(
        requestId: Long,
        response: SafeHttpClient.Response,
    ): RpcOutcome {
        val sessionParse = parseValidatedSessionId(response.headers)
        if (!sessionParse.valid) {
            return RpcOutcome.Failure(
                code = TransportErrorCode.INVALID_SESSION_ID,
                safeMessage = sessionParse.errorMessage ?: "MCP server returned an invalid session header.",
                httpStatus = response.statusCode,
            )
        }

        val mediaType = response.contentType.trim().lowercase(Locale.ROOT)
        val parsed: McpProtocol.JsonRpcResponse = if (mediaType == "text/event-stream") {
            try {
                McpProtocol.parseJsonRpcResponseFromSse(
                    reader = StringReader(response.body),
                    expectedId = requestId,
                    maxEvents = config.maxSseEvents,
                    maxEventBytes = config.maxSseEventBytes,
                    maxTotalBytes = config.maxSseTotalBytes,
                )
            } catch (_: IOException) {
                return RpcOutcome.Failure(
                    code = TransportErrorCode.INVALID_RESPONSE,
                    safeMessage = "MCP server returned an unreadable SSE response stream.",
                    httpStatus = response.statusCode,
                )
            }
        } else {
            McpProtocol.parseJsonRpcResponse(
                json = response.body,
                expectedId = requestId,
            )
        }

        return when (parsed) {
            is McpProtocol.JsonRpcResponse.Success -> {
                // Commit Mcp-Session-Id ONLY after confirming a valid JSON-RPC success response.
                commitSessionId(sessionParse.sessionId)
                RpcOutcome.Success(
                    requestId = requestId,
                    result = parsed.result,
                    sessionId = currentSessionId,
                )
            }

            is McpProtocol.JsonRpcResponse.Error -> RpcOutcome.Failure(
                code = TransportErrorCode.JSON_RPC_ERROR,
                safeMessage = redactConfiguredSecrets(parsed.safeMessage),
                httpStatus = response.statusCode,
                rpcErrorCode = parsed.code,
            )

            is McpProtocol.JsonRpcResponse.Invalid -> RpcOutcome.Failure(
                code = TransportErrorCode.INVALID_RESPONSE,
                safeMessage = "MCP server returned an invalid JSON-RPC response.",
                httpStatus = response.statusCode,
            )
        }
    }

    private data class SessionParseResult(
        val valid: Boolean,
        val sessionId: String? = null,
        val errorMessage: String? = null,
    )

    private fun parseValidatedSessionId(headers: Map<String, List<String>>): SessionParseResult {
        val rawValues = ArrayList<String>(1)
        for ((key, values) in headers) {
            if (key.equals(HEADER_MCP_SESSION_ID, ignoreCase = true)) {
                rawValues.addAll(values)
            }
        }
        if (rawValues.isEmpty()) {
            return SessionParseResult(valid = true, sessionId = null)
        }

        val normalizedValues = LinkedHashSet<String>(rawValues.size)
        for (raw in rawValues) {
            if (raw.contains('\r') || raw.contains('\n')) {
                return SessionParseResult(
                    valid = false,
                    errorMessage = "MCP server returned an invalid session identifier.",
                )
            }
            val candidate = raw.trim { it == ' ' || it == '\t' }
            if (!isValidSessionId(candidate)) {
                return SessionParseResult(
                    valid = false,
                    errorMessage = "MCP server returned an invalid session identifier.",
                )
            }
            normalizedValues.add(candidate)
        }

        if (normalizedValues.size > 1) {
            return SessionParseResult(
                valid = false,
                errorMessage = "MCP server returned conflicting session identifiers.",
            )
        }

        return SessionParseResult(valid = true, sessionId = normalizedValues.first())
    }

    private fun commitSessionId(sessionId: String?) {
        if (sessionId == null) return
        synchronized(sessionLock) {
            _sessionId = sessionId
        }
    }

    private fun clearSessionIfMatches(expected: String) {
        synchronized(sessionLock) {
            if (_sessionId == expected) {
                _sessionId = null
            }
        }
    }

    private fun buildRequestHeaders(activeSessionId: String?): Map<String, String>? {
        val headers = LinkedHashMap<String, String>(serverConfig.customHeaders.size + 5)
        headers["Accept"] = ACCEPT_STREAMABLE_HTTP
        headers["Content-Type"] = CONTENT_TYPE_JSON_UTF8
        headers[HEADER_MCP_PROTOCOL_VERSION] = config.protocolVersion

        val rawToken = serverConfig.authBearerToken
        val hasBearer = rawToken != null && rawToken.isNotEmpty()
        if (hasBearer) {
            if (containsForbiddenControlChar(rawToken!!)) {
                return null
            }
            val trimmedToken = rawToken.trim { it == ' ' || it == '\t' }
            if (!isValidBearerToken(trimmedToken)) {
                return null
            }
            headers["Authorization"] = "Bearer $trimmedToken"
        }

        val seenLowerNames = HashSet<String>(serverConfig.customHeaders.size)
        for ((rawName, rawValue) in serverConfig.customHeaders) {
            if (containsForbiddenControlChar(rawName)) {
                return null
            }
            val name = rawName.trim { it == ' ' || it == '\t' }
            if (!SafeHttpClient.isValidHeaderToken(name) || !SafeHttpClient.isValidHeaderValue(rawValue)) {
                return null
            }
            val lower = name.lowercase(Locale.ROOT)
            if (!seenLowerNames.add(lower)) {
                return null
            }
            if (lower in RESERVED_CUSTOM_HEADERS) {
                return null
            }
            if (lower == "authorization" && hasBearer) {
                return null
            }
            headers[name] = rawValue
        }

        if (activeSessionId != null) {
            if (!isValidSessionId(activeSessionId)) {
                return null
            }
            headers[HEADER_MCP_SESSION_ID] = activeSessionId
        }

        return headers
    }

    private fun computeEffectiveBudgetMs(remainingBudgetMs: Long?): Long {
        val baseBudget = minOf(
            config.totalBudgetMs,
            httpClient?.defaultConfig?.totalBudgetMs ?: config.totalBudgetMs,
        )
        return if (remainingBudgetMs != null) {
            minOf(baseBudget, remainingBudgetMs).coerceAtLeast(1L)
        } else {
            baseBudget.coerceAtLeast(1L)
        }
    }

    private fun buildBaseHttpConfig(
        allowedContentTypes: Set<String>,
        effectiveBudgetMs: Long,
    ): SafeHttpClient.Config {
        val extraBlocked = extraBlockedLocalPortsProvider()
        val ssrfPolicy = resolveSsrfPolicy(
            serverConfig = serverConfig,
            extraBlockedLocalPorts = extraBlocked,
        )
        val connectTimeout = minOf(config.connectTimeoutMs.toLong(), effectiveBudgetMs)
            .toInt()
            .coerceAtLeast(1)
        val readTimeout = minOf(config.readTimeoutMs.toLong(), effectiveBudgetMs)
            .toInt()
            .coerceAtLeast(1)
        // SECURITY INVARIANT: maxRedirects is ALWAYS 0 for MCP POST requests so
        // Authorization tokens, custom headers, session IDs, and JSON-RPC bodies
        // can NEVER be redirected to another origin.
        return SafeHttpClient.Config(
            ssrfPolicy = ssrfPolicy,
            maxRedirects = 0,
            maxWireBytes = config.maxWireBytes,
            maxDecompressedBytes = config.maxDecompressedBytes,
            connectTimeoutMs = connectTimeout,
            readTimeoutMs = readTimeout,
            totalBudgetMs = effectiveBudgetMs,
            allowedContentTypes = allowedContentTypes,
            allowJsonSuffixMediaTypes = false,
        )
    }

    private fun redactConfiguredSecrets(message: String): String {
        var sanitized = message
        val bearer = serverConfig.authBearerToken?.trim()
        if (!bearer.isNullOrEmpty()) {
            sanitized = sanitized.replace(bearer, "<redacted>")
        }
        for ((_, value) in serverConfig.customHeaders) {
            val v = value.trim()
            if (v.length >= 4) {
                sanitized = sanitized.replace(v, "<redacted>")
            }
        }
        return sanitized
    }

    private fun mapHttpFailureToRpcFailure(failure: SafeHttpClient.Result.Failure): RpcOutcome.Failure =
        when (failure.code) {
            SafeHttpClient.ErrorCode.SSRF_BLOCKED -> RpcOutcome.Failure(
                code = TransportErrorCode.SSRF_BLOCKED,
                safeMessage = when (failure.ssrfCode) {
                    SsrfGuard.RejectionCode.MALFORMED_URL ->
                        "MCP request blocked: server URL is malformed."
                    SsrfGuard.RejectionCode.DISALLOWED_SCHEME ->
                        "MCP request blocked: server URL scheme is not permitted."
                    SsrfGuard.RejectionCode.EMBEDDED_USERINFO ->
                        "MCP request blocked: server URL must not contain embedded credentials."
                    SsrfGuard.RejectionCode.DISALLOWED_HOST ->
                        "MCP request blocked: server host is not permitted."
                    SsrfGuard.RejectionCode.BLOCKED_LOCAL_PORT ->
                        "MCP request blocked: target local port is reserved and not permitted."
                    SsrfGuard.RejectionCode.DISALLOWED_PORT ->
                        "MCP request blocked: target port is not permitted."
                    SsrfGuard.RejectionCode.DNS_RESOLUTION_FAILED ->
                        "MCP request failed: server host could not be resolved."
                    SsrfGuard.RejectionCode.UNSAFE_IP_ADDRESS ->
                        "MCP request blocked: target IP address is not permitted."
                    null ->
                        "MCP request blocked by network security policy."
                },
                httpStatus = failure.httpStatus,
                ssrfCode = failure.ssrfCode,
            )

            SafeHttpClient.ErrorCode.TOO_MANY_REDIRECTS,
            SafeHttpClient.ErrorCode.INVALID_REDIRECT -> RpcOutcome.Failure(
                code = TransportErrorCode.REDIRECT_BLOCKED,
                safeMessage = "MCP request blocked: HTTP redirects are not permitted for MCP endpoints.",
                httpStatus = failure.httpStatus,
            )

            SafeHttpClient.ErrorCode.TIMEOUT -> RpcOutcome.Failure(
                code = TransportErrorCode.TIMEOUT,
                safeMessage = "MCP request failed: request timed out.",
                httpStatus = failure.httpStatus,
            )

            SafeHttpClient.ErrorCode.HTTP_ERROR -> when (failure.httpStatus) {
                401, 403 -> RpcOutcome.Failure(
                    code = TransportErrorCode.AUTHENTICATION_ERROR,
                    safeMessage = "MCP request failed: server rejected authentication (HTTP ${failure.httpStatus}).",
                    httpStatus = failure.httpStatus,
                )

                429 -> RpcOutcome.Failure(
                    code = TransportErrorCode.HTTP_ERROR,
                    safeMessage = "MCP request failed: server rate limit exceeded (HTTP 429).",
                    httpStatus = 429,
                )

                null -> RpcOutcome.Failure(
                    code = TransportErrorCode.HTTP_ERROR,
                    safeMessage = "MCP request failed: server returned an HTTP error.",
                )

                else -> RpcOutcome.Failure(
                    code = TransportErrorCode.HTTP_ERROR,
                    safeMessage = "MCP request failed: server returned HTTP ${failure.httpStatus}.",
                    httpStatus = failure.httpStatus,
                )
            }

            SafeHttpClient.ErrorCode.DISALLOWED_CONTENT_TYPE -> RpcOutcome.Failure(
                code = TransportErrorCode.DISALLOWED_CONTENT_TYPE,
                safeMessage = "MCP request rejected: server returned an unsupported content type.",
                httpStatus = failure.httpStatus,
            )

            SafeHttpClient.ErrorCode.UNSUPPORTED_CONTENT_ENCODING -> RpcOutcome.Failure(
                code = TransportErrorCode.DISALLOWED_CONTENT_TYPE,
                safeMessage = "MCP request rejected: server used an unsupported content encoding.",
                httpStatus = failure.httpStatus,
            )

            SafeHttpClient.ErrorCode.WIRE_SIZE_LIMIT_EXCEEDED -> RpcOutcome.Failure(
                code = TransportErrorCode.SIZE_LIMIT_EXCEEDED,
                safeMessage = "MCP request rejected: server response exceeded download size limit.",
                httpStatus = failure.httpStatus,
            )

            SafeHttpClient.ErrorCode.DECOMPRESSED_SIZE_LIMIT_EXCEEDED -> RpcOutcome.Failure(
                code = TransportErrorCode.SIZE_LIMIT_EXCEEDED,
                safeMessage = "MCP request rejected: decompressed server response exceeded size limit.",
                httpStatus = failure.httpStatus,
            )

            SafeHttpClient.ErrorCode.NETWORK_ERROR -> RpcOutcome.Failure(
                code = TransportErrorCode.NETWORK_ERROR,
                safeMessage = "MCP request failed: network or TLS connection error.",
                httpStatus = failure.httpStatus,
            )
        }
}
