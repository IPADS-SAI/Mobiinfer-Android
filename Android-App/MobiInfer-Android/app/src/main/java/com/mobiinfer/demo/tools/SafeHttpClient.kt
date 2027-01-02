package com.mobiinfer.demo.tools

import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.Proxy
import java.net.SocketTimeoutException
import java.net.URI
import java.net.URISyntaxException
import java.net.URL
import java.net.UnknownHostException
import java.nio.charset.Charset
import java.nio.charset.IllegalCharsetNameException
import java.nio.charset.UnsupportedCharsetException
import java.util.Locale
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.zip.GZIPInputStream
import java.util.zip.InflaterInputStream
import javax.net.ssl.HostnameVerifier
import javax.net.ssl.HttpsURLConnection
import javax.net.ssl.SSLException
import javax.net.ssl.SSLSocketFactory
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.runInterruptible

/**
 * Zero-dependency outbound HTTP/HTTPS client hardened against SSRF, TOCTOU DNS
 * rebinding, redirect-based SSRF, binary payload smuggling, and gzip/deflate
 * decompression bombs.
 *
 * Security invariants:
 * - Every initial URL and every HTTP redirect hop is validated via [SsrfGuard]
 *   BEFORE any TCP connection is opened.
 * - Connects using the validated IP-literal URL (`Proxy.NO_PROXY`) + logical
 *   `Host` header + [PinnedIpSslSocketFactory] (with `pinnedPort` and
 *   `allowedAddresses`) + [PinnedIpSslSocketFactory.createHostnameVerifier] so
 *   Android performs ZERO second DNS lookup and ZERO TCP handshake to a
 *   rebound IP. Note: Android's `com.android.okhttp` `HttpURLConnection`
 *   preserves `setRequestProperty("Host", ...)` on the wire, whereas standard
 *   desktop JVM `sun.net.www.protocol.http.HttpURLConnection` silently ignores
 *   `"Host"` unless `-Dsun.net.http.allowRestrictedHeaders=true` is set prior
 *   to class initialization.
 * - Disables automatic redirects (`instanceFollowRedirects = false`), resolves
 *   a single `Location` header against the current logical URL, rejects
 *   missing/duplicate `Location` headers, enforces `maxRedirects`, rejects
 *   `https -> http` scheme downgrades, strips `Authorization` /
 *   `Proxy-Authorization` / `Cookie` on cross-origin redirects, and refuses
 *   cross-origin redirects carrying a request body (`307`/`308`, etc.).
 * - Enforces a strict single `Content-Type` allowlist before reading the body.
 * - Explicitly sets `Accept-Encoding: gzip, deflate` to disable Android
 *   `HttpURLConnection`'s transparent auto-decompression, then enforces BOTH
 *   `maxWireBytes` BEFORE decompression and `maxDecompressedBytes` AFTER
 *   decompression, rejecting unknown or nested `Content-Encoding` values.
 * - Enforces per-hop connect/read timeouts AND a total wall-clock budget
 *   across redirects, decompression header reads, and body streaming.
 */
class SafeHttpClient(
    internal val defaultConfig: Config = Config(),
    private val dnsResolver: SsrfGuard.DnsResolver = SsrfGuard.SystemDnsResolver,
    private val connectionOpener: ConnectionOpener = DefaultConnectionOpener,
    private val baseSslSocketFactory: SSLSocketFactory = HttpsURLConnection.getDefaultSSLSocketFactory(),
    private val baseHostnameVerifier: HostnameVerifier = HttpsURLConnection.getDefaultHostnameVerifier(),
    private val clockNanos: () -> Long = System::nanoTime,
    private val vpnActiveProvider: () -> Boolean = { false },
    private val systemProxyActiveProvider: () -> Boolean = ::isJvmSystemHttpProxyConfigured,
    private val proxyConnectionOpener: ProxyConnectionOpener = DefaultProxyConnectionOpener,
) {

    companion object {
        const val DEFAULT_MAX_REDIRECTS: Int = 5
        const val DEFAULT_MAX_WIRE_BYTES: Long = 2L * 1024L * 1024L
        const val DEFAULT_MAX_DECOMPRESSED_BYTES: Long = 4L * 1024L * 1024L
        const val DEFAULT_CONNECT_TIMEOUT_MS: Int = 10_000
        const val MULTI_CANDIDATE_CONNECT_TIMEOUT_CAP_MS: Int = 4_000
        const val DEFAULT_READ_TIMEOUT_MS: Int = 15_000
        const val DEFAULT_TOTAL_BUDGET_MS: Long = 25_000L
        const val DEFAULT_USER_AGENT: String = "MobiInfer-Android/0.6"

        internal fun isJvmSystemHttpProxyConfigured(): Boolean =
            !System.getProperty("https.proxyHost").isNullOrBlank() ||
                !System.getProperty("http.proxyHost").isNullOrBlank()

        private const val READ_BUFFER_BYTES: Int = 8_192
        private const val HTML_CHARSET_SNIFF_BYTES: Int = 2_048
        private const val NANOS_PER_MS: Long = 1_000_000L

        private val DNS_THREAD_SEQ = AtomicInteger(0)
        private val DNS_LOOKUP_EXECUTOR = Executors.newCachedThreadPool { runnable ->
            Thread(runnable, "mobi-safe-dns-${DNS_THREAD_SEQ.incrementAndGet()}").apply {
                isDaemon = true
            }
        }

        val DEFAULT_ALLOWED_CONTENT_TYPES: Set<String> = setOf(
            "text/plain",
            "text/html",
            "application/xhtml+xml",
            "text/markdown",
            "text/xml",
            "application/xml",
            "application/json",
        )

        private val REDIRECT_STATUS_CODES: Set<Int> = setOf(301, 302, 303, 307, 308)

        private val SENSITIVE_CROSS_ORIGIN_HEADERS: Set<String> = setOf(
            "authorization",
            "proxy-authorization",
            "cookie",
        )

        private val MANAGED_REQUEST_HEADERS: Set<String> = setOf(
            "host",
            "accept-encoding",
            "connection",
        )

        private val ALLOWED_METHODS: Set<String> = setOf(
            "GET",
            "HEAD",
            "POST",
            "PUT",
            "PATCH",
            "DELETE",
        )

        /**
         * Builds the IP-literal [URL] for [target] so the underlying HTTP stack
         * connects directly to [SsrfGuard.ValidatedTarget.pinnedAddress] with
         * zero second DNS lookup.
         */
        internal fun buildPinnedIpUrl(target: SsrfGuard.ValidatedTarget): URL {
            val rawIp = target.pinnedAddress.hostAddress
                ?.substringBefore('%')
                ?.takeIf { it.isNotEmpty() }
                ?: throw IOException("Pinned address has no hostAddress")
            val formattedIp = if (rawIp.contains(':')) "[$rawIp]" else rawIp
            val rawPath = target.uri.rawPath.orEmpty().ifEmpty { "/" }
            val normalizedPath = if (rawPath.startsWith('/')) rawPath else "/$rawPath"
            val rawQuery = target.uri.rawQuery
            val portPart = if (target.port == defaultPortForScheme(target.scheme)) {
                ""
            } else {
                ":${target.port}"
            }
            val urlString = buildString {
                append(target.scheme)
                append("://")
                append(formattedIp)
                append(portPart)
                append(normalizedPath)
                if (rawQuery != null) {
                    append('?')
                    append(rawQuery)
                }
            }
            return try {
                URI(urlString).toURL()
            } catch (e: URISyntaxException) {
                throw IOException("Failed to build pinned IP URL: ${e.reason}", e)
            }
        }

        internal fun isValidHeaderToken(name: String): Boolean {
            if (name.isEmpty()) return false
            for (ch in name) {
                if (ch.code <= 0x20 || ch.code >= 0x7F || ch == ':') return false
            }
            return true
        }

        internal fun isValidHeaderValue(value: String): Boolean {
            for (ch in value) {
                if (ch != '\t' && ch.code !in 0x20..0x7E) return false
            }
            return true
        }

        /**
         * Formats the RFC 9110 `Host` header for [target], bracketing IPv6
         * literals and including `:port` whenever the port is non-default.
         */
        internal fun formatHostHeader(target: SsrfGuard.ValidatedTarget): String {
            val formattedHost = if (target.host.contains(':')) "[${target.host}]" else target.host
            return if (target.port == defaultPortForScheme(target.scheme)) {
                formattedHost
            } else {
                "$formattedHost:${target.port}"
            }
        }

        internal fun defaultPortForScheme(scheme: String): Int = when (scheme) {
            "https" -> 443
            "http" -> 80
            else -> -1
        }
    }

    /**
     * Injectable connection factory for deterministic offline JVM unit tests.
     */
    fun interface ConnectionOpener {
        @Throws(IOException::class)
        fun open(url: URL, target: SsrfGuard.ValidatedTarget): HttpURLConnection
    }

    object DefaultConnectionOpener : ConnectionOpener {
        override fun open(url: URL, target: SsrfGuard.ValidatedTarget): HttpURLConnection =
            url.openConnection(Proxy.NO_PROXY) as HttpURLConnection
    }

    /**
     * Injectable system-proxy connection factory used strictly for hardcoded
     * trusted search API hosts when [Config.useSystemProxyIfTrusted] is enabled
     * and an Android/JVM system HTTP proxy is active.
     */
    fun interface ProxyConnectionOpener {
        @Throws(IOException::class)
        fun open(url: URL, target: SsrfGuard.TrustedProxyTarget): HttpURLConnection
    }

    object DefaultProxyConnectionOpener : ProxyConnectionOpener {
        override fun open(url: URL, target: SsrfGuard.TrustedProxyTarget): HttpURLConnection =
            url.openConnection() as HttpURLConnection
    }

    data class Config(
        val ssrfPolicy: SsrfGuard.Policy = SsrfGuard.Policy.remote(),
        val maxRedirects: Int = DEFAULT_MAX_REDIRECTS,
        val maxWireBytes: Long = DEFAULT_MAX_WIRE_BYTES,
        val maxDecompressedBytes: Long = DEFAULT_MAX_DECOMPRESSED_BYTES,
        val connectTimeoutMs: Int = DEFAULT_CONNECT_TIMEOUT_MS,
        val readTimeoutMs: Int = DEFAULT_READ_TIMEOUT_MS,
        val totalBudgetMs: Long = DEFAULT_TOTAL_BUDGET_MS,
        val allowedContentTypes: Set<String> = DEFAULT_ALLOWED_CONTENT_TYPES,
        val allowJsonSuffixMediaTypes: Boolean = true,
        val userAgent: String = DEFAULT_USER_AGENT,
        /**
         * Permits RFC 2544 (`198.18.0.0/15`) and IPv6 Fake-IP (`fc00::/7`)
         * resolutions ONLY for hardcoded [SsrfGuard.TRUSTED_SEARCH_API_HOSTS]
         * while [vpnActiveProvider] reports an active VPN transport.
         */
        val allowVpnFakeIp: Boolean = false,
        /**
         * Routes requests through the system HTTP proxy ONLY for hardcoded
         * [SsrfGuard.TRUSTED_SEARCH_API_HOSTS] over HTTPS port 443 when
         * [systemProxyActiveProvider] reports an active system HTTP proxy.
         */
        val useSystemProxyIfTrusted: Boolean = false,
    ) {
        init {
            require(maxRedirects >= 0) { "maxRedirects must be non-negative, got $maxRedirects" }
            require(maxWireBytes in 1L until Long.MAX_VALUE) {
                "maxWireBytes must be in 1..${Long.MAX_VALUE - 1L}, got $maxWireBytes"
            }
            require(maxDecompressedBytes in 1L..Int.MAX_VALUE.toLong()) {
                "maxDecompressedBytes must be in 1..${Int.MAX_VALUE}, got $maxDecompressedBytes"
            }
            require(connectTimeoutMs > 0) {
                "connectTimeoutMs must be positive, got $connectTimeoutMs"
            }
            require(readTimeoutMs > 0) { "readTimeoutMs must be positive, got $readTimeoutMs" }
            require(totalBudgetMs > 0L) { "totalBudgetMs must be positive, got $totalBudgetMs" }
            require(isValidHeaderValue(userAgent)) {
                "userAgent contains invalid HTTP header characters"
            }
        }
    }

    enum class ErrorCode {
        SSRF_BLOCKED,
        TOO_MANY_REDIRECTS,
        INVALID_REDIRECT,
        TIMEOUT,
        HTTP_ERROR,
        DISALLOWED_CONTENT_TYPE,
        UNSUPPORTED_CONTENT_ENCODING,
        WIRE_SIZE_LIMIT_EXCEEDED,
        DECOMPRESSED_SIZE_LIMIT_EXCEEDED,
        NETWORK_ERROR,
    }

    data class Response(
        val statusCode: Int,
        val finalUrl: String,
        val contentType: String,
        val charsetName: String,
        val body: String,
        val wireBytesRead: Long,
        val decompressedBytesRead: Long,
        val redirectCount: Int,
        val headers: Map<String, List<String>>,
    ) {
        fun header(name: String): String? =
            headers.entries.firstOrNull { it.key.equals(name, ignoreCase = true) }
                ?.value
                ?.firstOrNull()
    }

    sealed class Result {
        data class Success(val response: Response) : Result()
        data class Failure(
            val code: ErrorCode,
            val message: String,
            val httpStatus: Int? = null,
            val ssrfCode: SsrfGuard.RejectionCode? = null,
        ) : Result()
    }

    private enum class ContentEncoding {
        IDENTITY,
        GZIP,
        DEFLATE,
    }

    private data class ParsedContentType(
        val mediaType: String,
        val explicitCharset: Charset?,
    )

    private class WireLimitExceededException(message: String) : IOException(message)
    private class DecompressedLimitExceededException(message: String) : IOException(message)
    private class BudgetExceededException(message: String) : IOException(message)
    private class DnsLookupTimedOutException(message: String) : UnknownHostException(message)
    private class DnsLookupInterruptedException(message: String) : UnknownHostException(message)

    /**
     * Coroutine-cancellable GET wrapper that interrupts blocked DNS or socket
     * operations immediately when the caller's [kotlin.coroutines.CoroutineContext]
     * is cancelled.
     */
    suspend fun getSuspend(
        url: String,
        headers: Map<String, String> = emptyMap(),
        config: Config = defaultConfig,
        dispatcher: CoroutineDispatcher = Dispatchers.IO,
    ): Result = requestSuspend(
        url = url,
        method = "GET",
        headers = headers,
        requestBody = null,
        config = config,
        dispatcher = dispatcher,
    )

    /**
     * Coroutine-cancellable HTTP/HTTPS request wrapper that interrupts blocked
     * DNS resolution or socket operations immediately on coroutine cancellation.
     */
    suspend fun requestSuspend(
        url: String,
        method: String = "GET",
        headers: Map<String, String> = emptyMap(),
        requestBody: ByteArray? = null,
        config: Config = defaultConfig,
        dispatcher: CoroutineDispatcher = Dispatchers.IO,
    ): Result {
        currentCoroutineContext().ensureActive()
        val result = runInterruptible(dispatcher) {
            request(
                url = url,
                method = method,
                headers = headers,
                requestBody = requestBody,
                config = config,
            )
        }
        currentCoroutineContext().ensureActive()
        return result
    }

    /**
     * Performs a hardened HTTP/HTTPS GET request.
     */
    fun get(
        url: String,
        headers: Map<String, String> = emptyMap(),
        config: Config = defaultConfig,
    ): Result = request(
        url = url,
        method = "GET",
        headers = headers,
        requestBody = null,
        config = config,
    )

    /**
     * Performs a hardened HTTP/HTTPS request with SSRF validation, IP-pinned
     * TLS, manual redirect hopping, strict content-type filtering, and dual
     * wire/decompressed byte caps.
     */
    fun request(
        url: String,
        method: String = "GET",
        headers: Map<String, String> = emptyMap(),
        requestBody: ByteArray? = null,
        config: Config = defaultConfig,
    ): Result {
        val normalizedMethod = method.trim().uppercase(Locale.ROOT)
        require(normalizedMethod in ALLOWED_METHODS) {
            "Unsupported HTTP method: '$method'"
        }
        if (requestBody != null) {
            require(normalizedMethod != "GET" && normalizedMethod != "HEAD") {
                "HTTP $normalizedMethod request must not carry a request body"
            }
        }
        val activeHeaders = LinkedHashMap<String, String>(headers.size)
        for ((k, v) in headers) {
            require(isValidHeaderToken(k) && isValidHeaderValue(v)) {
                "Invalid HTTP header name or value"
            }
            if (k.lowercase(Locale.ROOT) !in MANAGED_REQUEST_HEADERS) {
                activeHeaders[k] = v
            }
        }

        val deadlineNanos = clockNanos() + config.totalBudgetMs * NANOS_PER_MS
        if (remainingBudgetMs(deadlineNanos) <= 0L) {
            return Result.Failure(
                code = ErrorCode.TIMEOUT,
                message = "Total wall-clock budget (${config.totalBudgetMs} ms) exceeded",
            )
        }

        if (config.useSystemProxyIfTrusted && systemProxyActiveProvider()) {
            val trustedProxyTarget = SsrfGuard.validateTrustedProxyUrl(url, config.ssrfPolicy)
            if (trustedProxyTarget != null) {
                return executeTrustedProxyRequest(
                    target = trustedProxyTarget,
                    method = normalizedMethod,
                    headers = activeHeaders,
                    requestBody = requestBody,
                    config = config,
                    deadlineNanos = deadlineNanos,
                )
            }
        }

        val effectiveSsrfPolicy = if (config.allowVpnFakeIp && vpnActiveProvider()) {
            config.ssrfPolicy.copy(allowVpnFakeIpForTrustedHosts = true)
        } else {
            config.ssrfPolicy
        }

        val initialDnsTimedOut = AtomicBoolean(false)
        val initialDnsInterrupted = AtomicBoolean(false)
        val initialValidation = SsrfGuard.validateUrl(
            rawUrl = url,
            policy = effectiveSsrfPolicy,
            dnsResolver = createBoundedDnsResolver(
                config = config,
                deadlineNanos = deadlineNanos,
                timedOutFlag = initialDnsTimedOut,
                interruptedFlag = initialDnsInterrupted,
            ),
        )
        if (initialDnsInterrupted.get()) {
            throw InterruptedException("DNS resolution interrupted")
        }
        if (initialDnsTimedOut.get()) {
            return Result.Failure(
                code = ErrorCode.TIMEOUT,
                message = "DNS resolution timed out within request budget",
            )
        }
        var currentTarget = when (initialValidation) {
            is SsrfGuard.ValidationResult.Allowed -> initialValidation.target
            is SsrfGuard.ValidationResult.Rejected -> {
                return Result.Failure(
                    code = ErrorCode.SSRF_BLOCKED,
                    message = initialValidation.reason,
                    ssrfCode = initialValidation.code,
                )
            }
        }
        if (remainingBudgetMs(deadlineNanos) <= 0L) {
            return Result.Failure(
                code = ErrorCode.TIMEOUT,
                message = "Total wall-clock budget (${config.totalBudgetMs} ms) exceeded during DNS resolution",
            )
        }

        var activeMethod = normalizedMethod
        var activeBody = requestBody
        var redirectsFollowed = 0

        while (true) {
            val candidateAddresses = buildCandidateAddresses(currentTarget)
            var candidateIndex = 0
            var redirectNextTarget: SsrfGuard.ValidatedTarget? = null

            while (candidateIndex < candidateAddresses.size) {
                val candidateAddress = candidateAddresses[candidateIndex]
                val attemptTarget = if (candidateAddress.address.contentEquals(currentTarget.pinnedAddress.address)) {
                    currentTarget
                } else {
                    currentTarget.copy(pinnedAddress = candidateAddress)
                }
                val hasMoreCandidates = candidateIndex + 1 < candidateAddresses.size

                val remainingMs = remainingBudgetMs(deadlineNanos)
                if (remainingMs <= 0L) {
                    return Result.Failure(
                        code = ErrorCode.TIMEOUT,
                        message = "Total wall-clock budget (${config.totalBudgetMs} ms) exceeded",
                    )
                }

                val effectiveConnectLimitMs = if (candidateAddresses.size > 1) {
                    minOf(config.connectTimeoutMs, MULTI_CANDIDATE_CONNECT_TIMEOUT_CAP_MS)
                } else {
                    config.connectTimeoutMs
                }
                val hopConnectTimeoutMs = minOf(effectiveConnectLimitMs.toLong(), remainingMs)
                    .toInt()
                    .coerceAtLeast(1)
                val hopReadTimeoutMs = minOf(config.readTimeoutMs.toLong(), remainingMs)
                    .toInt()
                    .coerceAtLeast(1)

                var connection: HttpURLConnection? = null
                var requestSentOrResponded = false
                try {
                    val pinnedUrl = buildPinnedIpUrl(attemptTarget)
                    connection = connectionOpener.open(pinnedUrl, attemptTarget)
                    configureConnection(
                        connection = connection,
                        target = attemptTarget,
                        method = activeMethod,
                        headers = activeHeaders,
                        body = activeBody,
                        connectTimeoutMs = hopConnectTimeoutMs,
                        readTimeoutMs = hopReadTimeoutMs,
                        config = config,
                    )

                    if (activeBody != null) {
                        connection.doOutput = true
                        connection.setFixedLengthStreamingMode(activeBody.size)
                        connection.outputStream.use { out ->
                            out.write(activeBody)
                            requestSentOrResponded = true
                        }
                    }

                    val statusCode = connection.responseCode
                    requestSentOrResponded = true
                    val responseHeaders = copyResponseHeaders(connection)
                    if (statusCode in REDIRECT_STATUS_CODES) {
                        val location = parseSingleRedirectLocation(connection, responseHeaders)
                            ?: return Result.Failure(
                                code = ErrorCode.INVALID_REDIRECT,
                                message = "Redirect response ($statusCode) must contain exactly one non-blank Location header",
                                httpStatus = statusCode,
                            )
                        if (redirectsFollowed >= config.maxRedirects) {
                            return Result.Failure(
                                code = ErrorCode.TOO_MANY_REDIRECTS,
                                message = "Exceeded maximum redirect limit (${config.maxRedirects})",
                                httpStatus = statusCode,
                            )
                        }

                        val redirectDnsTimedOut = AtomicBoolean(false)
                        val redirectDnsInterrupted = AtomicBoolean(false)
                        val redirectValidation = SsrfGuard.validateRedirect(
                            currentUri = ensureNonEmptyPath(currentTarget.uri),
                            locationHeader = location,
                            policy = effectiveSsrfPolicy,
                            dnsResolver = createBoundedDnsResolver(
                                config = config,
                                deadlineNanos = deadlineNanos,
                                timedOutFlag = redirectDnsTimedOut,
                                interruptedFlag = redirectDnsInterrupted,
                            ),
                        )
                        if (redirectDnsInterrupted.get()) {
                            throw InterruptedException("Redirect DNS resolution interrupted")
                        }
                        if (redirectDnsTimedOut.get()) {
                            return Result.Failure(
                                code = ErrorCode.TIMEOUT,
                                message = "Redirect DNS resolution timed out within request budget",
                                httpStatus = statusCode,
                            )
                        }
                        val nextTarget = when (redirectValidation) {
                            is SsrfGuard.ValidationResult.Allowed -> redirectValidation.target
                            is SsrfGuard.ValidationResult.Rejected -> {
                                return Result.Failure(
                                    code = ErrorCode.SSRF_BLOCKED,
                                    message = "Redirect blocked by SSRF guard: ${redirectValidation.reason}",
                                    httpStatus = statusCode,
                                    ssrfCode = redirectValidation.code,
                                )
                            }
                        }

                        if (currentTarget.scheme == "https" && nextTarget.scheme != "https") {
                            return Result.Failure(
                                code = ErrorCode.INVALID_REDIRECT,
                                message = "Refusing scheme downgrade redirect (${currentTarget.scheme} -> ${nextTarget.scheme})",
                                httpStatus = statusCode,
                            )
                        }

                        if ((statusCode == 303 && activeMethod != "HEAD") ||
                            ((statusCode == 301 || statusCode == 302) && activeMethod == "POST")
                        ) {
                            activeMethod = "GET"
                            activeBody = null
                            removeHeadersCaseInsensitive(activeHeaders, setOf("content-type", "content-length"))
                        }

                        if (!isSameOrigin(currentTarget, nextTarget)) {
                            if (activeBody != null) {
                                return Result.Failure(
                                    code = ErrorCode.INVALID_REDIRECT,
                                    message = "Refusing cross-origin redirect ($statusCode) carrying a request body",
                                    httpStatus = statusCode,
                                )
                            }
                            stripCrossOriginSensitiveHeaders(activeHeaders)
                        }

                        redirectNextTarget = nextTarget
                        redirectsFollowed++
                        break
                    }

                    if (statusCode !in 200..299) {
                        return Result.Failure(
                            code = ErrorCode.HTTP_ERROR,
                            message = "HTTP request failed with status $statusCode",
                            httpStatus = statusCode,
                        )
                    }

                    val rawContentTypes = extractHeaderValues(connection, responseHeaders, "Content-Type")
                    if (rawContentTypes.size > 1) {
                        return Result.Failure(
                            code = ErrorCode.DISALLOWED_CONTENT_TYPE,
                            message = "Response contains multiple Content-Type headers",
                            httpStatus = statusCode,
                        )
                    }

                    if (activeMethod == "HEAD" || statusCode == 204 || statusCode == 205) {
                        val parsedCt = parseContentType(rawContentTypes.firstOrNull())
                        return Result.Success(
                            Response(
                                statusCode = statusCode,
                                finalUrl = currentTarget.uri.toString(),
                                contentType = parsedCt?.mediaType ?: "",
                                charsetName = (parsedCt?.explicitCharset ?: Charsets.UTF_8).name(),
                                body = "",
                                wireBytesRead = 0L,
                                decompressedBytesRead = 0L,
                                redirectCount = redirectsFollowed,
                                headers = responseHeaders,
                            )
                        )
                    }

                    val rawContentType = rawContentTypes.firstOrNull()
                    val parsedContentType = parseContentType(rawContentType)
                    if (parsedContentType == null ||
                        !isContentTypeAllowed(parsedContentType.mediaType, config)
                    ) {
                        return Result.Failure(
                            code = ErrorCode.DISALLOWED_CONTENT_TYPE,
                            message = "Disallowed or missing Content-Type: '${rawContentType ?: ""}'",
                            httpStatus = statusCode,
                        )
                    }

                    val encoding = parseContentEncoding(connection, responseHeaders)
                        ?: return Result.Failure(
                            code = ErrorCode.UNSUPPORTED_CONTENT_ENCODING,
                            message = "Unsupported or nested Content-Encoding",
                            httpStatus = statusCode,
                        )

                    val declaredLength = connection.getHeaderField("Content-Length")
                        ?.trim()
                        ?.toLongOrNull()
                    if (declaredLength != null && declaredLength > config.maxWireBytes) {
                        return Result.Failure(
                            code = ErrorCode.WIRE_SIZE_LIMIT_EXCEEDED,
                            message = "Declared Content-Length ($declaredLength) exceeds wire cap (${config.maxWireBytes} bytes)",
                            httpStatus = statusCode,
                        )
                    }

                    return readBoundedResponse(
                        connection = connection,
                        statusCode = statusCode,
                        finalUrl = currentTarget.uri.toString(),
                        parsedContentType = parsedContentType,
                        encoding = encoding,
                        redirectsFollowed = redirectsFollowed,
                        responseHeaders = responseHeaders,
                        config = config,
                        deadlineNanos = deadlineNanos,
                    )
                } catch (e: BudgetExceededException) {
                    return Result.Failure(
                        code = ErrorCode.TIMEOUT,
                        message = e.message ?: "Request wall-clock budget exceeded",
                    )
                } catch (e: SocketTimeoutException) {
                    if (hasMoreCandidates && !requestSentOrResponded && remainingBudgetMs(deadlineNanos) > 0L) {
                        candidateIndex++
                        continue
                    }
                    return Result.Failure(
                        code = ErrorCode.TIMEOUT,
                        message = "Network timeout: ${e.message ?: "timed out"}",
                    )
                } catch (e: WireLimitExceededException) {
                    return Result.Failure(
                        code = ErrorCode.WIRE_SIZE_LIMIT_EXCEEDED,
                        message = e.message ?: "Wire byte limit exceeded",
                    )
                } catch (e: DecompressedLimitExceededException) {
                    return Result.Failure(
                        code = ErrorCode.DECOMPRESSED_SIZE_LIMIT_EXCEEDED,
                        message = e.message ?: "Decompressed byte limit exceeded",
                    )
                } catch (e: SSLException) {
                    if (hasMoreCandidates && !requestSentOrResponded && remainingBudgetMs(deadlineNanos) > 0L) {
                        candidateIndex++
                        continue
                    }
                    return Result.Failure(
                        code = ErrorCode.NETWORK_ERROR,
                        message = "TLS error: ${e.message ?: "TLS handshake failed"}",
                    )
                } catch (e: IOException) {
                    if (hasMoreCandidates && !requestSentOrResponded && remainingBudgetMs(deadlineNanos) > 0L) {
                        candidateIndex++
                        continue
                    }
                    return Result.Failure(
                        code = ErrorCode.NETWORK_ERROR,
                        message = "I/O error: ${e.message ?: e.javaClass.simpleName}",
                    )
                } finally {
                    connection?.disconnect()
                }
            }

            currentTarget = redirectNextTarget ?: return Result.Failure(
                code = ErrorCode.NETWORK_ERROR,
                message = "Failed to connect to any validated address",
            )
        }
    }

    /**
     * Executes a single HTTPS request to a hardcoded trusted search API host
     * via Android/JVM's configured system HTTP proxy while preserving redirect
     * refusal, TLS verification, Content-Type allowlisting, wire/decompressed
     * byte caps, and wall-clock budgets.
     */
    private fun executeTrustedProxyRequest(
        target: SsrfGuard.TrustedProxyTarget,
        method: String,
        headers: Map<String, String>,
        requestBody: ByteArray?,
        config: Config,
        deadlineNanos: Long,
    ): Result {
        val remainingMs = remainingBudgetMs(deadlineNanos)
        if (remainingMs <= 0L) {
            return Result.Failure(
                code = ErrorCode.TIMEOUT,
                message = "Total wall-clock budget (${config.totalBudgetMs} ms) exceeded",
            )
        }
        val hopConnectTimeoutMs = minOf(config.connectTimeoutMs.toLong(), remainingMs)
            .toInt()
            .coerceAtLeast(1)
        val hopReadTimeoutMs = minOf(config.readTimeoutMs.toLong(), remainingMs)
            .toInt()
            .coerceAtLeast(1)

        var connection: HttpURLConnection? = null
        try {
            connection = proxyConnectionOpener.open(target.uri.toURL(), target)
            connection.instanceFollowRedirects = false
            connection.useCaches = false
            connection.connectTimeout = hopConnectTimeoutMs
            connection.readTimeout = hopReadTimeoutMs
            connection.requestMethod = method
            connection.setRequestProperty("Accept-Encoding", "gzip, deflate")
            connection.setRequestProperty("Connection", "close")
            var hasUserAgent = false
            for ((name, value) in headers) {
                if (name.equals("user-agent", ignoreCase = true)) {
                    hasUserAgent = true
                }
                connection.setRequestProperty(name, value)
            }
            if (!hasUserAgent && config.userAgent.isNotEmpty()) {
                connection.setRequestProperty("User-Agent", config.userAgent)
            }
            if (requestBody != null && headers.keys.none { it.equals("content-type", ignoreCase = true) }) {
                connection.setRequestProperty("Content-Type", "application/json; charset=utf-8")
            }
            if (connection is HttpsURLConnection) {
                connection.sslSocketFactory = baseSslSocketFactory
                connection.hostnameVerifier = baseHostnameVerifier
            }

            if (requestBody != null) {
                connection.doOutput = true
                connection.setFixedLengthStreamingMode(requestBody.size)
                connection.outputStream.use { out ->
                    out.write(requestBody)
                }
            }

            val statusCode = connection.responseCode
            val responseHeaders = copyResponseHeaders(connection)
            if (statusCode in REDIRECT_STATUS_CODES) {
                return Result.Failure(
                    code = if (config.maxRedirects == 0) ErrorCode.TOO_MANY_REDIRECTS else ErrorCode.INVALID_REDIRECT,
                    message = "Redirects are not followed on trusted system-proxy requests ($statusCode)",
                    httpStatus = statusCode,
                )
            }
            if (statusCode !in 200..299) {
                return Result.Failure(
                    code = ErrorCode.HTTP_ERROR,
                    message = "HTTP request failed with status $statusCode",
                    httpStatus = statusCode,
                )
            }
            val rawContentTypes = extractHeaderValues(connection, responseHeaders, "Content-Type")
            if (rawContentTypes.size > 1) {
                return Result.Failure(
                    code = ErrorCode.DISALLOWED_CONTENT_TYPE,
                    message = "Response contains multiple Content-Type headers",
                    httpStatus = statusCode,
                )
            }
            if (method == "HEAD" || statusCode == 204 || statusCode == 205) {
                val parsedCt = parseContentType(rawContentTypes.firstOrNull())
                return Result.Success(
                    Response(
                        statusCode = statusCode,
                        finalUrl = target.uri.toString(),
                        contentType = parsedCt?.mediaType ?: "",
                        charsetName = (parsedCt?.explicitCharset ?: Charsets.UTF_8).name(),
                        body = "",
                        wireBytesRead = 0L,
                        decompressedBytesRead = 0L,
                        redirectCount = 0,
                        headers = responseHeaders,
                    )
                )
            }
            val rawContentType = rawContentTypes.firstOrNull()
            val parsedContentType = parseContentType(rawContentType)
            if (parsedContentType == null || !isContentTypeAllowed(parsedContentType.mediaType, config)) {
                return Result.Failure(
                    code = ErrorCode.DISALLOWED_CONTENT_TYPE,
                    message = "Disallowed or missing Content-Type: '${rawContentType ?: ""}'",
                    httpStatus = statusCode,
                )
            }
            val encoding = parseContentEncoding(connection, responseHeaders)
                ?: return Result.Failure(
                    code = ErrorCode.UNSUPPORTED_CONTENT_ENCODING,
                    message = "Unsupported or nested Content-Encoding",
                    httpStatus = statusCode,
                )
            val declaredLength = connection.getHeaderField("Content-Length")
                ?.trim()
                ?.toLongOrNull()
            if (declaredLength != null && declaredLength > config.maxWireBytes) {
                return Result.Failure(
                    code = ErrorCode.WIRE_SIZE_LIMIT_EXCEEDED,
                    message = "Declared Content-Length ($declaredLength) exceeds wire cap (${config.maxWireBytes} bytes)",
                    httpStatus = statusCode,
                )
            }
            return readBoundedResponse(
                connection = connection,
                statusCode = statusCode,
                finalUrl = target.uri.toString(),
                parsedContentType = parsedContentType,
                encoding = encoding,
                redirectsFollowed = 0,
                responseHeaders = responseHeaders,
                config = config,
                deadlineNanos = deadlineNanos,
            )
        } catch (e: BudgetExceededException) {
            return Result.Failure(
                code = ErrorCode.TIMEOUT,
                message = e.message ?: "Request wall-clock budget exceeded",
            )
        } catch (e: SocketTimeoutException) {
            return Result.Failure(
                code = ErrorCode.TIMEOUT,
                message = "Network timeout: ${e.message ?: "timed out"}",
            )
        } catch (e: WireLimitExceededException) {
            return Result.Failure(
                code = ErrorCode.WIRE_SIZE_LIMIT_EXCEEDED,
                message = e.message ?: "Wire byte limit exceeded",
            )
        } catch (e: DecompressedLimitExceededException) {
            return Result.Failure(
                code = ErrorCode.DECOMPRESSED_SIZE_LIMIT_EXCEEDED,
                message = e.message ?: "Decompressed byte limit exceeded",
            )
        } catch (e: SSLException) {
            return Result.Failure(
                code = ErrorCode.NETWORK_ERROR,
                message = "TLS error: ${e.message ?: "TLS handshake failed"}",
            )
        } catch (e: IOException) {
            return Result.Failure(
                code = ErrorCode.NETWORK_ERROR,
                message = "I/O error: ${e.message ?: e.javaClass.simpleName}",
            )
        } finally {
            connection?.disconnect()
        }
    }

    /**
     * Orders already-SSRF-validated addresses for bounded connection fallback:
     * prefers IPv4 addresses first on dual-stack hosts so a blackholed IPv6
     * AAAA record does not stall the first connect attempt on IPv4-only mobile
     * networks, then falls back to remaining unique validated IPv6 addresses.
     */
    private fun buildCandidateAddresses(target: SsrfGuard.ValidatedTarget): List<InetAddress> {
        val unique = ArrayList<InetAddress>(target.resolvedAddresses.size + 1)
        fun addIfNew(addr: InetAddress) {
            if (unique.none { it.address.contentEquals(addr.address) }) {
                unique.add(addr)
            }
        }
        if (target.pinnedAddress.address.size == 4) {
            addIfNew(target.pinnedAddress)
        }
        for (addr in target.resolvedAddresses) {
            if (addr.address.size == 4) addIfNew(addr)
        }
        addIfNew(target.pinnedAddress)
        for (addr in target.resolvedAddresses) {
            addIfNew(addr)
        }
        return unique
    }

    private fun configureConnection(
        connection: HttpURLConnection,
        target: SsrfGuard.ValidatedTarget,
        method: String,
        headers: Map<String, String>,
        body: ByteArray?,
        connectTimeoutMs: Int,
        readTimeoutMs: Int,
        config: Config,
    ) {
        connection.instanceFollowRedirects = false
        connection.useCaches = false
        connection.connectTimeout = connectTimeoutMs
        connection.readTimeout = readTimeoutMs
        connection.requestMethod = method
        // Android's com.android.okhttp preserves Host on the wire; desktop JVM
        // sun.net.www.protocol.http.HttpURLConnection ignores Host unless
        // -Dsun.net.http.allowRestrictedHeaders=true is set before class load.
        connection.setRequestProperty("Host", formatHostHeader(target))
        // Explicitly setting Accept-Encoding disables Android's transparent
        // OkHttp gzip auto-decompression so wire bytes are capped before unzip.
        connection.setRequestProperty("Accept-Encoding", "gzip, deflate")
        // Disable connection pooling drain so wire-cap / gzip-bomb aborts tear
        // down the socket immediately without draining attacker bytes.
        connection.setRequestProperty("Connection", "close")

        var hasUserAgent = false
        for ((name, value) in headers) {
            if (name.equals("user-agent", ignoreCase = true)) {
                hasUserAgent = true
            }
            connection.setRequestProperty(name, value)
        }
        if (!hasUserAgent && config.userAgent.isNotEmpty()) {
            connection.setRequestProperty("User-Agent", config.userAgent)
        }
        if (body != null && headers.keys.none { it.equals("content-type", ignoreCase = true) }) {
            connection.setRequestProperty("Content-Type", "application/json; charset=utf-8")
        }

        if (connection is HttpsURLConnection) {
            connection.sslSocketFactory = PinnedIpSslSocketFactory(
                delegate = baseSslSocketFactory,
                originalHost = target.host,
                pinnedAddress = target.pinnedAddress,
                allowedAddresses = target.resolvedAddresses.toSet(),
                pinnedPort = target.port,
                connectTimeoutMs = connectTimeoutMs,
            )
            connection.hostnameVerifier = PinnedIpSslSocketFactory.createHostnameVerifier(
                originalHost = target.host,
                delegate = baseHostnameVerifier,
            )
        }
    }

    private fun readBoundedResponse(
        connection: HttpURLConnection,
        statusCode: Int,
        finalUrl: String,
        parsedContentType: ParsedContentType,
        encoding: ContentEncoding,
        redirectsFollowed: Int,
        responseHeaders: Map<String, List<String>>,
        config: Config,
        deadlineNanos: Long,
    ): Result {
        val rawStream = connection.inputStream
        val wireStream = BoundedCountingInputStream(
            delegate = rawStream,
            maxBytes = config.maxWireBytes,
            deadlineNanos = deadlineNanos,
            totalBudgetMs = config.totalBudgetMs,
            clockNanos = clockNanos,
            onAbort = { connection.disconnect() },
        )
        val decodedStream: InputStream = try {
            when (encoding) {
                ContentEncoding.IDENTITY -> wireStream
                ContentEncoding.GZIP -> GZIPInputStream(wireStream, READ_BUFFER_BYTES)
                ContentEncoding.DEFLATE -> InflaterInputStream(wireStream)
            }
        } catch (e: BudgetExceededException) {
            connection.disconnect()
            wireStream.closeQuietly()
            return Result.Failure(
                code = ErrorCode.TIMEOUT,
                message = e.message ?: "Request wall-clock budget exceeded",
                httpStatus = statusCode,
            )
        } catch (e: WireLimitExceededException) {
            connection.disconnect()
            wireStream.closeQuietly()
            return Result.Failure(
                code = ErrorCode.WIRE_SIZE_LIMIT_EXCEEDED,
                message = e.message ?: "Wire byte limit exceeded",
                httpStatus = statusCode,
            )
        } catch (e: IOException) {
            connection.disconnect()
            wireStream.closeQuietly()
            if (wireStream.budgetExceeded) {
                return Result.Failure(
                    code = ErrorCode.TIMEOUT,
                    message = "Total wall-clock budget (${config.totalBudgetMs} ms) exceeded",
                    httpStatus = statusCode,
                )
            }
            if (wireStream.limitExceeded) {
                return Result.Failure(
                    code = ErrorCode.WIRE_SIZE_LIMIT_EXCEEDED,
                    message = "Response exceeded wire byte cap (${config.maxWireBytes} bytes)",
                    httpStatus = statusCode,
                )
            }
            return Result.Failure(
                code = ErrorCode.NETWORK_ERROR,
                message = "Failed to initialize ${encoding.name.lowercase(Locale.ROOT)} decoder: ${e.message}",
                httpStatus = statusCode,
            )
        }

        val out = ByteArrayOutputStream()
        val buffer = ByteArray(READ_BUFFER_BYTES)
        var decompressedBytes = 0L

        try {
            decodedStream.use { stream ->
                while (true) {
                    if (remainingBudgetMs(deadlineNanos) <= 0L) {
                        connection.disconnect()
                        throw BudgetExceededException(
                            "Total wall-clock budget (${config.totalBudgetMs} ms) exceeded while reading body",
                        )
                    }
                    val remainingDecompressed = config.maxDecompressedBytes - decompressedBytes
                    val toRead = if (remainingDecompressed >= buffer.size.toLong()) {
                        buffer.size
                    } else {
                        (remainingDecompressed + 1L).toInt()
                    }
                    val n = stream.read(buffer, 0, toRead)
                    if (n < 0) break
                    if (n == 0) continue
                    if (n.toLong() > remainingDecompressed) {
                        connection.disconnect()
                        throw DecompressedLimitExceededException(
                            "Decompressed body exceeded limit (${config.maxDecompressedBytes} bytes)",
                        )
                    }
                    out.write(buffer, 0, n)
                    decompressedBytes += n.toLong()
                }
            }
        } catch (e: WireLimitExceededException) {
            connection.disconnect()
            return Result.Failure(
                code = ErrorCode.WIRE_SIZE_LIMIT_EXCEEDED,
                message = e.message ?: "Wire byte limit exceeded",
                httpStatus = statusCode,
            )
        } catch (e: DecompressedLimitExceededException) {
            connection.disconnect()
            return Result.Failure(
                code = ErrorCode.DECOMPRESSED_SIZE_LIMIT_EXCEEDED,
                message = e.message ?: "Decompressed byte limit exceeded",
                httpStatus = statusCode,
            )
        } catch (e: BudgetExceededException) {
            connection.disconnect()
            return Result.Failure(
                code = ErrorCode.TIMEOUT,
                message = e.message ?: "Request wall-clock budget exceeded",
                httpStatus = statusCode,
            )
        } catch (e: IOException) {
            connection.disconnect()
            if (wireStream.budgetExceeded) {
                return Result.Failure(
                    code = ErrorCode.TIMEOUT,
                    message = "Total wall-clock budget (${config.totalBudgetMs} ms) exceeded",
                    httpStatus = statusCode,
                )
            }
            if (wireStream.limitExceeded) {
                return Result.Failure(
                    code = ErrorCode.WIRE_SIZE_LIMIT_EXCEEDED,
                    message = "Response exceeded wire byte cap (${config.maxWireBytes} bytes)",
                    httpStatus = statusCode,
                )
            }
            throw e
        }

        val rawBytes = out.toByteArray()
        val (decodedText, resolvedCharset) = decodeResponseBytes(rawBytes, parsedContentType)
        return Result.Success(
            Response(
                statusCode = statusCode,
                finalUrl = finalUrl,
                contentType = parsedContentType.mediaType,
                charsetName = resolvedCharset.name(),
                body = decodedText,
                wireBytesRead = wireStream.bytesRead,
                decompressedBytesRead = decompressedBytes,
                redirectCount = redirectsFollowed,
                headers = responseHeaders,
            )
        )
    }

    private fun createBoundedDnsResolver(
        config: Config,
        deadlineNanos: Long,
        timedOutFlag: AtomicBoolean,
        interruptedFlag: AtomicBoolean,
    ): SsrfGuard.DnsResolver = SsrfGuard.DnsResolver { host ->
        if (Thread.currentThread().isInterrupted) {
            interruptedFlag.set(true)
            throw DnsLookupInterruptedException("DNS lookup interrupted for '$host'")
        }
        val remainingMs = remainingBudgetMs(deadlineNanos)
        if (remainingMs <= 0L) {
            timedOutFlag.set(true)
            throw DnsLookupTimedOutException(
                "Total wall-clock budget (${config.totalBudgetMs} ms) exceeded before DNS lookup",
            )
        }
        val timeoutMs = minOf(config.connectTimeoutMs.toLong(), remainingMs).coerceAtLeast(1L)
        val future = DNS_LOOKUP_EXECUTOR.submit<List<InetAddress>> {
            dnsResolver.resolveAll(host)
        }
        try {
            val addresses = future.get(timeoutMs, TimeUnit.MILLISECONDS)
            if (remainingBudgetMs(deadlineNanos) <= 0L) {
                timedOutFlag.set(true)
                throw DnsLookupTimedOutException(
                    "Total wall-clock budget (${config.totalBudgetMs} ms) exceeded during DNS lookup",
                )
            }
            addresses
        } catch (_: TimeoutException) {
            future.cancel(true)
            timedOutFlag.set(true)
            throw DnsLookupTimedOutException("DNS lookup timed out after $timeoutMs ms")
        } catch (_: InterruptedException) {
            future.cancel(true)
            Thread.currentThread().interrupt()
            interruptedFlag.set(true)
            throw DnsLookupInterruptedException("DNS lookup interrupted")
        } catch (e: ExecutionException) {
            when (val cause = e.cause) {
                is UnknownHostException -> throw cause
                is SecurityException -> throw cause
                is RuntimeException -> throw cause
                is Error -> throw cause
                null -> throw UnknownHostException("DNS lookup failed")
                else -> throw UnknownHostException(cause.message ?: "DNS lookup failed").apply {
                    initCause(cause)
                }
            }
        }
    }

    private fun remainingBudgetMs(deadlineNanos: Long): Long {
        val diff = deadlineNanos - clockNanos()
        if (diff <= 0L) return 0L
        return (diff + NANOS_PER_MS - 1L) / NANOS_PER_MS
    }

    private fun ensureNonEmptyPath(uri: URI): URI {
        if (!uri.rawPath.isNullOrEmpty()) return uri
        val raw = uri.toString()
        val schemeIdx = raw.indexOf("://")
        if (schemeIdx < 0) return uri
        val afterAuthority = raw.indexOfAny(charArrayOf('?', '#'), startIndex = schemeIdx + 3)
        val normalized = if (afterAuthority < 0) {
            "$raw/"
        } else {
            raw.substring(0, afterAuthority) + "/" + raw.substring(afterAuthority)
        }
        return try {
            URI(normalized)
        } catch (e: URISyntaxException) {
            throw IOException("Failed to normalize redirect base URI: ${e.reason}", e)
        }
    }

    private fun extractHeaderValues(
        connection: HttpURLConnection,
        headers: Map<String, List<String>>,
        headerName: String,
    ): List<String> {
        val values = mutableListOf<String>()
        for ((k, list) in headers) {
            if (k.equals(headerName, ignoreCase = true)) {
                for (entry in list) {
                    val trimmed = entry.trim()
                    if (trimmed.isNotEmpty()) {
                        values.add(trimmed)
                    }
                }
            }
        }
        if (values.isEmpty()) {
            connection.getHeaderField(headerName)?.trim()?.takeIf { it.isNotEmpty() }?.let {
                values.add(it)
            }
        }
        return values
    }

    private fun parseSingleRedirectLocation(
        connection: HttpURLConnection,
        headers: Map<String, List<String>>,
    ): String? {
        val locations = extractHeaderValues(connection, headers, "Location")
        return if (locations.size == 1) locations[0] else null
    }

    private fun isSameOrigin(a: SsrfGuard.ValidatedTarget, b: SsrfGuard.ValidatedTarget): Boolean =
        a.scheme == b.scheme && a.host == b.host && a.port == b.port

    private fun stripCrossOriginSensitiveHeaders(headers: MutableMap<String, String>) {
        removeHeadersCaseInsensitive(headers, SENSITIVE_CROSS_ORIGIN_HEADERS)
    }

    private fun removeHeadersCaseInsensitive(
        headers: MutableMap<String, String>,
        namesLower: Set<String>,
    ) {
        val iter = headers.entries.iterator()
        while (iter.hasNext()) {
            val entry = iter.next()
            if (entry.key.lowercase(Locale.ROOT) in namesLower) {
                iter.remove()
            }
        }
    }

    private fun copyResponseHeaders(connection: HttpURLConnection): Map<String, List<String>> {
        val raw = connection.headerFields ?: return emptyMap()
        val copy = LinkedHashMap<String, List<String>>(raw.size)
        for ((k, v) in raw) {
            if (k != null && v != null) {
                copy[k] = v.toList()
            }
        }
        return copy
    }

    private fun parseContentType(rawHeader: String?): ParsedContentType? {
        if (rawHeader.isNullOrBlank()) return null
        val parts = rawHeader.split(';')
        val mediaType = parts[0].trim().lowercase(Locale.ROOT)
        if (mediaType.isEmpty() || !mediaType.contains('/')) return null

        var explicitCharset: Charset? = null
        for (i in 1 until parts.size) {
            val param = parts[i].trim()
            val eqIdx = param.indexOf('=')
            if (eqIdx <= 0) continue
            val name = param.substring(0, eqIdx).trim().lowercase(Locale.ROOT)
            if (name != "charset") continue
            val rawValue = param.substring(eqIdx + 1)
            explicitCharset = resolveSupportedCharset(rawValue)
            break
        }
        return ParsedContentType(mediaType = mediaType, explicitCharset = explicitCharset)
    }

    private fun decodeResponseBytes(
        rawBytes: ByteArray,
        parsedContentType: ParsedContentType,
    ): Pair<String, Charset> {
        val explicit = parsedContentType.explicitCharset
        if (explicit != null) {
            return String(rawBytes, explicit) to explicit
        }

        // 1. Sniff UTF-8 / UTF-16 BOM when HTTP Content-Type omits charset.
        if (rawBytes.size >= 3 &&
            rawBytes[0] == 0xEF.toByte() &&
            rawBytes[1] == 0xBB.toByte() &&
            rawBytes[2] == 0xBF.toByte()
        ) {
            return String(rawBytes, 3, rawBytes.size - 3, Charsets.UTF_8) to Charsets.UTF_8
        }
        if (rawBytes.size >= 2 &&
            rawBytes[0] == 0xFE.toByte() &&
            rawBytes[1] == 0xFF.toByte()
        ) {
            return String(rawBytes, 2, rawBytes.size - 2, Charsets.UTF_16BE) to Charsets.UTF_16BE
        }
        if (rawBytes.size >= 2 &&
            rawBytes[0] == 0xFF.toByte() &&
            rawBytes[1] == 0xFE.toByte()
        ) {
            return String(rawBytes, 2, rawBytes.size - 2, Charsets.UTF_16LE) to Charsets.UTF_16LE
        }

        // 2. For HTML / XHTML bodies, sniff <meta charset="..."> or
        //    <meta http-equiv="Content-Type" content="...charset=..."> in the first 2048 bytes.
        if (parsedContentType.mediaType == "text/html" ||
            parsedContentType.mediaType == "application/xhtml+xml"
        ) {
            val sniffed = sniffHtmlMetaCharset(rawBytes)
            if (sniffed != null) {
                return String(rawBytes, sniffed) to sniffed
            }
        }

        // 3. Default to UTF-8.
        return String(rawBytes, Charsets.UTF_8) to Charsets.UTF_8
    }

    internal fun resolveSupportedCharset(rawName: String?): Charset? {
        if (rawName == null) return null
        val cleaned = rawName.trim()
            .removeSurrounding("\"")
            .removeSurrounding("'")
            .trim()
        if (cleaned.isEmpty()) return null
        val canonical = when (cleaned.lowercase(Locale.ROOT)) {
            "gb2312", "gbk", "x-gbk", "gb_2312", "gb_2312-80", "csgb2312", "chinese" -> "GB18030"
            "utf8" -> "UTF-8"
            // WHATWG Encoding: Latin-1/ASCII labels decode as windows-1252 so
            // 0x80-0x9F bytes become curly quotes, dashes, euro instead of C1 controls.
            "iso-8859-1", "iso8859-1", "iso88591", "iso_8859-1", "iso_8859-1:1987",
            "latin1", "l1", "cp819", "ibm819", "csisolatin1", "iso-ir-100",
            "us-ascii", "ascii", "ansi_x3.4-1968", "x-cp1252" -> "windows-1252"
            else -> cleaned
        }
        return try {
            Charset.forName(canonical)
        } catch (_: IllegalCharsetNameException) {
            null
        } catch (_: UnsupportedCharsetException) {
            null
        }
    }

    private fun sniffHtmlMetaCharset(rawBytes: ByteArray): Charset? {
        if (rawBytes.isEmpty()) return null
        val prefixLen = minOf(rawBytes.size, HTML_CHARSET_SNIFF_BYTES)
        val head = String(rawBytes, 0, prefixLen, Charsets.ISO_8859_1)
        var i = 0
        while (i < head.length) {
            if (head.startsWith("<!--", i)) {
                val commentEnd = head.indexOf("-->", i + 4)
                if (commentEnd < 0) return null
                i = commentEnd + 3
                continue
            }
            if (head[i] != '<') {
                i++
                continue
            }
            if (i + 5 < head.length &&
                head.regionMatches(i + 1, "meta", 0, 4, ignoreCase = true) &&
                (head[i + 5].isWhitespace() || head[i + 5] == '/')
            ) {
                val (charset, nextIdx) = parseMetaTagCharset(head, i + 5)
                if (nextIdx < 0) return null
                if (charset != null) return charset
                i = nextIdx
                continue
            }
            // Advance past non-<meta> tag respecting quotes so attribute '>' doesn't desync.
            var pos = i + 1
            var quote = '\u0000'
            while (pos < head.length) {
                val c = head[pos]
                if (quote != '\u0000') {
                    if (c == quote) quote = '\u0000'
                } else if (c == '"' || c == '\'') {
                    quote = c
                } else if (c == '>') {
                    pos++
                    break
                }
                pos++
            }
            i = pos
        }
        return null
    }

    private fun parseMetaTagCharset(head: String, start: Int): Pair<Charset?, Int> {
        var pos = start
        var charsetAttr: String? = null
        var httpEquivAttr: String? = null
        var contentAttr: String? = null

        while (pos < head.length) {
            while (pos < head.length && (head[pos].isWhitespace() || head[pos] == '/')) {
                pos++
            }
            if (pos >= head.length) return null to -1
            if (head[pos] == '>') {
                val direct = resolveSupportedCharset(charsetAttr)
                if (direct != null) return direct to (pos + 1)
                if (httpEquivAttr != null &&
                    httpEquivAttr.trim().equals("content-type", ignoreCase = true) &&
                    !contentAttr.isNullOrBlank()
                ) {
                    val fromContent = extractCharsetFromContentAttr(contentAttr)
                    val resolved = resolveSupportedCharset(fromContent)
                    if (resolved != null) return resolved to (pos + 1)
                }
                return null to (pos + 1)
            }

            val nameStart = pos
            while (pos < head.length &&
                !head[pos].isWhitespace() &&
                head[pos] != '=' &&
                head[pos] != '>' &&
                head[pos] != '/'
            ) {
                pos++
            }
            val attrName = head.substring(nameStart, pos).lowercase(Locale.ROOT)
            while (pos < head.length && head[pos].isWhitespace()) pos++
            var attrVal = ""
            if (pos < head.length && head[pos] == '=') {
                pos++
                while (pos < head.length && head[pos].isWhitespace()) pos++
                if (pos >= head.length) return null to -1
                val q = head[pos]
                if (q == '"' || q == '\'') {
                    pos++
                    val valStart = pos
                    val valEnd = head.indexOf(q, valStart)
                    if (valEnd < 0) return null to -1
                    attrVal = head.substring(valStart, valEnd)
                    pos = valEnd + 1
                } else {
                    val valStart = pos
                    while (pos < head.length &&
                        !head[pos].isWhitespace() &&
                        head[pos] != '>'
                    ) {
                        pos++
                    }
                    attrVal = head.substring(valStart, pos)
                }
            }
            when (attrName) {
                "charset" -> if (charsetAttr == null) charsetAttr = attrVal
                "http-equiv" -> if (httpEquivAttr == null) httpEquivAttr = attrVal
                "content" -> if (contentAttr == null) contentAttr = attrVal
            }
        }
        return null to -1
    }

    private fun extractCharsetFromContentAttr(content: String): String? {
        val lower = content.lowercase(Locale.ROOT)
        var searchFrom = 0
        while (searchFrom < lower.length) {
            val idx = lower.indexOf("charset", searchFrom)
            if (idx < 0) return null
            val validBoundaryBefore = idx == 0 ||
                lower[idx - 1].isWhitespace() ||
                lower[idx - 1] == ';'
            var p = idx + "charset".length
            if (!validBoundaryBefore) {
                searchFrom = p
                continue
            }
            while (p < content.length && content[p].isWhitespace()) p++
            if (p >= content.length || content[p] != '=') {
                searchFrom = p
                continue
            }
            p++
            while (p < content.length && content[p].isWhitespace()) p++
            if (p >= content.length) return null
            val q = content[p]
            return if (q == '"' || q == '\'') {
                val end = content.indexOf(q, p + 1)
                if (end < 0) content.substring(p + 1).trim() else content.substring(p + 1, end).trim()
            } else {
                var end = p
                while (end < content.length && !content[end].isWhitespace() && content[end] != ';') {
                    end++
                }
                content.substring(p, end).trim()
            }
        }
        return null
    }

    private fun isContentTypeAllowed(mediaType: String, config: Config): Boolean {
        val normalizedAllowlist = config.allowedContentTypes
        if (mediaType in normalizedAllowlist) return true
        if (normalizedAllowlist.any { it.equals(mediaType, ignoreCase = true) }) return true
        if (config.allowJsonSuffixMediaTypes && isApplicationJsonSuffixMediaType(mediaType)) {
            return true
        }
        return false
    }

    private fun isApplicationJsonSuffixMediaType(mediaType: String): Boolean {
        if (!mediaType.startsWith("application/") || !mediaType.endsWith("+json")) {
            return false
        }
        val subtypePrefix = mediaType.substring("application/".length, mediaType.length - "+json".length)
        if (subtypePrefix.isEmpty()) return false
        return subtypePrefix.all { ch ->
            (ch in 'a'..'z') || (ch in '0'..'9') || ch == '.' || ch == '-' || ch == '_' || ch == '+'
        }
    }

    private fun parseContentEncoding(
        connection: HttpURLConnection,
        headers: Map<String, List<String>>,
    ): ContentEncoding? {
        val rawValues = mutableListOf<String>()
        for ((k, values) in headers) {
            if (k.equals("Content-Encoding", ignoreCase = true)) {
                rawValues.addAll(values)
            }
        }
        if (rawValues.isEmpty()) {
            connection.getHeaderField("Content-Encoding")?.let { rawValues.add(it) }
        }
        val tokens = mutableListOf<String>()
        for (value in rawValues) {
            for (part in value.split(',')) {
                val trimmed = part.trim().lowercase(Locale.ROOT)
                if (trimmed.isNotEmpty()) {
                    tokens.add(trimmed)
                }
            }
        }
        if (tokens.isEmpty()) return ContentEncoding.IDENTITY
        if (tokens.size > 1) return null // Reject nested/chained encodings
        return when (tokens[0]) {
            "identity" -> ContentEncoding.IDENTITY
            "gzip" -> ContentEncoding.GZIP
            "deflate" -> ContentEncoding.DEFLATE
            else -> null
        }
    }

    /**
     * InputStream wrapper that enforces BOTH a strict upper bound on wire bytes
     * read BEFORE decompression and the total wall-clock budget across every
     * wire read (including inside `GZIPInputStream`/`InflaterInputStream`
     * header and frame parsing).
     */
    private class BoundedCountingInputStream(
        private val delegate: InputStream,
        private val maxBytes: Long,
        private val deadlineNanos: Long,
        private val totalBudgetMs: Long,
        private val clockNanos: () -> Long,
        private val onAbort: () -> Unit,
    ) : InputStream() {
        var bytesRead: Long = 0L
            private set
        var limitExceeded: Boolean = false
            private set
        var budgetExceeded: Boolean = false
            private set

        private fun checkBudget() {
            if (deadlineNanos - clockNanos() <= 0L) {
                budgetExceeded = true
                onAbort()
                throw BudgetExceededException(
                    "Total wall-clock budget ($totalBudgetMs ms) exceeded while reading wire stream",
                )
            }
        }

        override fun read(): Int {
            checkBudget()
            val value = delegate.read()
            checkBudget()
            if (value < 0) return -1
            bytesRead++
            if (bytesRead > maxBytes) {
                limitExceeded = true
                onAbort()
                throw WireLimitExceededException(
                    "Response exceeded wire byte cap ($maxBytes bytes)",
                )
            }
            return value
        }

        override fun read(b: ByteArray, off: Int, len: Int): Int {
            if (len == 0) return 0
            checkBudget()
            val remaining = maxBytes - bytesRead
            if (remaining <= 0L) {
                val probe = delegate.read()
                checkBudget()
                if (probe < 0) return -1
                bytesRead++
                limitExceeded = true
                onAbort()
                throw WireLimitExceededException(
                    "Response exceeded wire byte cap ($maxBytes bytes)",
                )
            }
            val toRead = if (remaining >= len.toLong()) len else (remaining + 1L).toInt()
            val n = delegate.read(b, off, toRead)
            checkBudget()
            if (n < 0) return -1
            if (n.toLong() > remaining) {
                bytesRead += n.toLong()
                limitExceeded = true
                onAbort()
                throw WireLimitExceededException(
                    "Response exceeded wire byte cap ($maxBytes bytes)",
                )
            }
            bytesRead += n.toLong()
            return n
        }

        override fun close() {
            delegate.close()
        }

        fun closeQuietly() {
            try {
                close()
            } catch (_: IOException) {
                // Best-effort cleanup.
            }
        }
    }
}
