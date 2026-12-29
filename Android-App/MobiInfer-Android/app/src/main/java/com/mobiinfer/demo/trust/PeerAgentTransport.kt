package com.mobiinfer.demo.trust

import com.mobiinfer.demo.LocalNetworkAddress
import com.mobiinfer.demo.LocalServerChatClient
import com.mobiinfer.demo.runCatchingNonCancellation
import com.mobiinfer.demo.tools.McpToolClassifier
import com.mobiinfer.demo.tools.SourceCitation
import com.mobiinfer.demo.tools.SsrfGuard
import com.mobiinfer.demo.tools.ToolCallRequest
import com.mobiinfer.demo.tools.ToolExecutionContext
import com.mobiinfer.demo.tools.ToolExecutionResult
import com.mobiinfer.demo.tools.ToolHandler
import com.mobiinfer.demo.tools.ToolOrchestrator
import com.mobiinfer.demo.tools.UntrustedContentEnvelope
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.InputStream
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.Socket
import java.net.URI
import java.net.URISyntaxException
import java.net.URL
import java.net.UnknownHostException
import java.nio.charset.StandardCharsets
import java.security.GeneralSecurityException
import java.security.SecureRandom
import java.util.Locale
import java.util.concurrent.atomic.AtomicReference
import javax.net.ssl.HostnameVerifier
import javax.net.ssl.HttpsURLConnection
import javax.net.ssl.SNIHostName
import javax.net.ssl.SSLException
import javax.net.ssl.SSLParameters
import javax.net.ssl.SSLSocket
import javax.net.ssl.SSLSocketFactory
import kotlin.coroutines.EmptyCoroutineContext

/**
 * SSRF-hardened endpoint validator dedicated to explicitly paired MobiInfer peers.
 *
 * Bridges the gap between [SsrfGuard] (which blocks all private RFC 1918 and
 * Tailscale CGNAT `100.64.0.0/10` addresses for untrusted web URLs) and local
 * LAN/mesh peer communication:
 * - Permits RFC 1918 LAN (`10/8`, `172.16/12`, `192.168/16`) and Tailscale CGNAT
 *   (`100.64/10`) IPs **ONLY** when `(scheme, host, port)` is explicitly pinned
 *   on an authorized [TrustedPeerRecord] in [PeerTrustStore].
 * - Blocks reserved Local API ports, loopback (`127/8`, `::1`), cloud metadata / link-local
 *   (`169.254/16`, `fe80::/10`), multicast, broadcast, unspecified `0.0.0.0`,
 *   and MobiInfer's own local listener `(selfHost, selfPort)` pairs.
 * - Resolves DNS once via injectable [SsrfGuard.DnsResolver] and pins the
 *   address used by [SocketPeerWireTransport].
 */
object PeerEndpointGuard {

    const val A2A_HTTP_PATH: String = "/v1/mobi/a2a"

    data class ValidatedPeerTarget(
        val endpoint: PeerEndpoint,
        val pinnedAddress: InetAddress,
        val pinnedIpUrl: URL,
        val hostHeader: String,
    )

    fun validatePinnedEndpoint(
        peer: TrustedPeerRecord,
        candidate: PeerEndpoint,
        dnsResolver: SsrfGuard.DnsResolver = SsrfGuard.SystemDnsResolver,
        selfEndpoints: Set<Pair<String, Int>> = emptySet(),
        allowLoopbackForTesting: Boolean = false,
    ): ValidatedPeerTarget {
        if (candidate.port in SsrfGuard.ALWAYS_BLOCKED_LOCAL_PORTS) {
            throw GeneralSecurityException("Port ${candidate.port} is reserved by MobiInfer Local API")
        }
        val matchesPinned = peer.endpoints.any { pinned ->
            pinned.normalizedScheme == candidate.normalizedScheme &&
                pinned.normalizedHost == candidate.normalizedHost &&
                pinned.port == candidate.port
        }
        if (!matchesPinned) {
            throw GeneralSecurityException(
                "Endpoint ${candidate.baseUrl} is not pinned for trusted peer ${peer.did}",
            )
        }

        val localHosts = selfEndpoints.mapNotNull { (host, port) ->
            if (port == candidate.port) ToolOrchestrator.normalizeHost(host) else null
        }
        if (candidate.normalizedHost in localHosts) {
            throw GeneralSecurityException("Refusing peer connection to local MobiInfer listener")
        }
        val localAddresses = localHosts.mapNotNullTo(mutableSetOf(), ::parseIpLiteral)

        val resolved = try {
            dnsResolver.resolveAll(candidate.normalizedHost)
        } catch (e: UnknownHostException) {
            throw IOException("DNS resolution failed for peer host '${candidate.normalizedHost}'", e)
        }
        if (resolved.isEmpty()) {
            throw IOException("DNS resolver returned zero addresses for '${candidate.normalizedHost}'")
        }

        for (addr in resolved) {
            validatePeerAddressBytes(
                bytes = addr.address,
                candidate = candidate,
                localAddresses = localAddresses,
                allowLoopbackForTesting = allowLoopbackForTesting,
            )
        }

        val pinned = resolved.first()
        val rawIp = pinned.hostAddress?.substringBefore('%')?.takeIf { it.isNotEmpty() }
            ?: throw IOException("Resolved peer address has no hostAddress")
        val bracketedIp = if (rawIp.contains(':')) "[$rawIp]" else rawIp
        val pinnedUrl = URI("${candidate.normalizedScheme}://$bracketedIp:${candidate.port}$A2A_HTTP_PATH").toURL()
        val formattedHost = if (candidate.normalizedHost.contains(':')) {
            "[${candidate.normalizedHost}]:${candidate.port}"
        } else {
            "${candidate.normalizedHost}:${candidate.port}"
        }

        return ValidatedPeerTarget(
            endpoint = candidate,
            pinnedAddress = pinned,
            pinnedIpUrl = pinnedUrl,
            hostHeader = formattedHost,
        )
    }

    // Never send a listener hostname to DNS. Bracketed URI syntax validates
    // the entire IPv6 literal before asking InetAddress for its numeric form.
    private fun parseIpLiteral(host: String): InetAddress? {
        if (':' in host) {
            return try {
                URI("http://[$host]/")
                InetAddress.getByName(host)
            } catch (_: URISyntaxException) {
                null
            } catch (_: UnknownHostException) {
                null
            }
        }
        val octets = host.split('.')
        if (octets.size != 4) return null
        val bytes = ByteArray(4) { i ->
            val part = octets[i]
            if (!part.all { it in '0'..'9' }) return null
            val value = part.toIntOrNull()?.takeIf { it in 0..255 } ?: return null
            value.toByte()
        }
        return InetAddress.getByAddress(bytes)
    }

    private fun validatePeerAddressBytes(
        bytes: ByteArray,
        candidate: PeerEndpoint,
        localAddresses: Set<InetAddress>,
        allowLoopbackForTesting: Boolean,
    ) {
        // getByAddress also canonicalizes IPv4-mapped IPv6 for the self check.
        if (InetAddress.getByAddress(bytes) in localAddresses) {
            throw GeneralSecurityException("Refusing peer connection to local MobiInfer listener")
        }
        val scheme = candidate.normalizedScheme
        when (bytes.size) {
            4 -> {
                // A resolver can collapse ::ffff:a.b.c.d into a four-byte address.
                // Apply the same public-HTTPS rule as for native 16-byte results.
                if (':' in candidate.normalizedHost &&
                    (scheme != "https" || SsrfGuard.classifyUnsafeIpBytes(bytes) != null)
                ) {
                    throw GeneralSecurityException("Mapped IPv6 peer address must be public HTTPS")
                }
                val b0 = bytes[0].toInt() and 0xFF
                val b1 = bytes[1].toInt() and 0xFF
                val dotted = "$b0.$b1.${bytes[2].toInt() and 0xFF}.${bytes[3].toInt() and 0xFF}"
                if (b0 == 127 && allowLoopbackForTesting) {
                    return
                }
                val isForbiddenAlways = b0 == 0 ||
                    b0 == 127 ||
                    (b0 == 169 && b1 == 254) ||
                    (b0 and 0xF0) == 224 ||
                    (b0 and 0xF0) == 240
                if (isForbiddenAlways) {
                    throw GeneralSecurityException("Peer IP $dotted is in a forbidden loopback/link-local/multicast range")
                }
                val isPrivateLanOrMesh = b0 == 10 ||
                    (b0 == 172 && (b1 and 0xF0) == 16) ||
                    (b0 == 192 && b1 == 168) ||
                    (b0 == 100 && (b1 and 0xC0) == 64)
                val isPublicGlobal = SsrfGuard.classifyUnsafeIpBytes(bytes) == null
                if (!isPrivateLanOrMesh && !(isPublicGlobal && scheme == "https")) {
                    throw GeneralSecurityException(
                        "Peer IP $dotted is neither RFC1918/Tailscale LAN nor public HTTPS",
                    )
                }
            }
            16 -> {
                if (SsrfGuard.isLoopbackAddressBytes(bytes)) {
                    throw GeneralSecurityException("Loopback IPv6 address forbidden for peer agent transport")
                }
                val b0 = bytes[0].toInt() and 0xFF
                val b1 = bytes[1].toInt() and 0xFF
                val isUnspecified = bytes.all { it.toInt() == 0 }
                val isLinkLocal = b0 == 0xFE && (b1 and 0xC0) == 0x80
                val isMulticast = b0 == 0xFF
                if (isUnspecified || isLinkLocal || isMulticast) {
                    throw GeneralSecurityException("Forbidden IPv6 range for peer agent transport")
                }
                // Only ULA may use HTTP. SsrfGuard also checks embedded IPv4
                // for mapped, translated, NAT64 and 6to4 addresses.
                val isUla = (b0 and 0xFE) == 0xFC
                val isGlobal = SsrfGuard.classifyUnsafeIpBytes(bytes) == null
                if (!isUla && !(isGlobal && scheme == "https")) {
                    throw GeneralSecurityException("IPv6 peer address must be ULA mesh or public HTTPS")
                }
            }
            else -> throw GeneralSecurityException("Unsupported IP byte length: ${bytes.size}")
        }
    }
}

/**
 * Pluggable transport interface for delivering a sealed [SignedPeerEnvelope]
 * to a [PeerEndpointGuard.ValidatedPeerTarget]. Defaults to an IP-pinned
 * socket with redirects disabled and supports in-memory transport in tests.
 */
fun interface PeerWireTransport {
    @Throws(IOException::class)
    suspend fun postEnvelope(
        target: PeerEndpointGuard.ValidatedPeerTarget,
        envelopeJson: String,
        timeoutMs: Int,
        maxResponseBytes: Int,
    ): WireResponse

    data class WireResponse(
        val statusCode: Int,
        val body: String,
        val timing: NetworkTiming? = null,
    )

    data class NetworkTiming(val connectMs: Long, val bodyReadMs: Long)
}

/**
 * Direct IP-pinned TCP/TLS HTTP/1.1 wire transport for [SignedPeerEnvelope].
 *
 * Why direct [Socket] instead of `HttpURLConnection`:
 * 1. Android's global `network_security_config.xml` rightly blocks cleartext
 *    `HttpURLConnection` calls to non-loopback hosts so ordinary HTTP clients
 *    can never leak plaintext. Because [PeerAgentCommunicator] ONLY transmits
 *    authenticated AES-256-GCM + ECDSA [SignedPeerEnvelope] ciphertexts,
 *    a dedicated IP-pinned [Socket] works on
 *    Wi-Fi LAN (`192.168.x.x`) and Tailscale (`100.64.x.x`) while keeping
 *    `network_security_config.xml` 100% locked down (`cleartextTrafficPermitted="false"`).
 * 2. Guarantees zero second DNS lookup (connects straight to [PeerEndpointGuard.ValidatedPeerTarget.pinnedAddress]),
 *    zero system proxy leakage, zero HTTP redirect following, and exact wire-level
 *    `Host` header formatting on both Android and desktop JVMs.
 * 3. Automatically upgrades `https` peer endpoints via [SSLSocketFactory] with
 *    TLS SNI and strict [HostnameVerifier] validation.
 */
class SocketPeerWireTransport(
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
    private val plainSocketFactory: () -> Socket = { Socket() },
    private val sslSocketFactory: SSLSocketFactory = HttpsURLConnection.getDefaultSSLSocketFactory(),
    private val hostnameVerifier: HostnameVerifier = HttpsURLConnection.getDefaultHostnameVerifier(),
) : PeerWireTransport {

    override suspend fun postEnvelope(
        target: PeerEndpointGuard.ValidatedPeerTarget,
        envelopeJson: String,
        timeoutMs: Int,
        maxResponseBytes: Int,
    ): PeerWireTransport.WireResponse = withContext(ioDispatcher) {
        currentCoroutineContext().ensureActive()
        val bodyBytes = envelopeJson.toByteArray(StandardCharsets.UTF_8)
        withCancellableSocket { rawSocket, activeSocket ->
            rawSocket.tcpNoDelay = true
            rawSocket.soTimeout = timeoutMs
            val connectStart = System.nanoTime()
            rawSocket.connect(InetSocketAddress(target.pinnedAddress, target.endpoint.port), minOf(timeoutMs, 15_000))
            val connectMs = elapsedMs(connectStart)
            if (target.endpoint.normalizedScheme == "https") {
                val hostForTls = target.endpoint.normalizedHost
                val ssl = sslSocketFactory.createSocket(
                    rawSocket,
                    hostForTls,
                    target.endpoint.port,
                    true,
                ) as SSLSocket
                activeSocket.set(ssl)
                ensureActive()
                ssl.soTimeout = timeoutMs
                val params: SSLParameters = ssl.sslParameters
                params.serverNames = if (SsrfGuard.isSniEligibleHostname(hostForTls)) {
                    listOf(SNIHostName(hostForTls))
                } else {
                    emptyList()
                }
                if (hostnameVerifier === HttpsURLConnection.getDefaultHostnameVerifier()) {
                    params.endpointIdentificationAlgorithm = "HTTPS"
                }
                ssl.sslParameters = params
                ssl.startHandshake()
                if (!hostnameVerifier.verify(hostForTls, ssl.session)) {
                    throw SSLException("TLS hostname verification failed for peer '$hostForTls'")
                }
            }

            ensureActive()
            val reqHeaders = buildString(256) {
                append("POST ").append(PeerEndpointGuard.A2A_HTTP_PATH).append(" HTTP/1.1\r\n")
                append("Host: ").append(target.hostHeader).append("\r\n")
                append("User-Agent: MobiInfer-Android-A2A/1.0\r\n")
                append("Content-Type: application/json; charset=utf-8\r\n")
                append("Accept: application/json\r\n")
                append("Content-Length: ").append(bodyBytes.size).append("\r\n")
                append("Connection: close\r\n")
                append("\r\n")
            }

            val socket = activeSocket.get()
            val out = socket.getOutputStream()
            out.write(reqHeaders.toByteArray(StandardCharsets.ISO_8859_1))
            out.write(bodyBytes)
            out.flush()

            readHttpResponse(BufferedInputStream(socket.getInputStream()), maxResponseBytes, connectMs)
        }
    }

    private suspend fun withCancellableSocket(
        exchange: (Socket, AtomicReference<Socket>) -> PeerWireTransport.WireResponse,
    ): PeerWireTransport.WireResponse {
        val rawSocket = plainSocketFactory()
        val activeSocket = AtomicReference(rawSocket)
        try {
            // Job completion waits for blocked I/O. A cancellation handler runs
            // as soon as cancellation starts, including during startHandshake.
            return suspendCancellableCoroutine { cont ->
                cont.invokeOnCancellation {
                    Dispatchers.IO.dispatch(EmptyCoroutineContext) {
                        closeSocketQuietly(rawSocket)
                        closeSocketQuietly(activeSocket.get())
                    }
                }
                if (cont.isActive) {
                    cont.resumeWith(runCatchingNonCancellation { exchange(rawSocket, activeSocket) })
                }
            }
        } finally {
            closeSocketQuietly(activeSocket.get())
            closeSocketQuietly(rawSocket)
        }
    }

    private fun elapsedMs(startNanos: Long): Long =
        ((System.nanoTime() - startNanos) / 1_000_000L).coerceAtLeast(1L)

    private fun readHttpResponse(
        input: InputStream,
        maxResponseBytes: Int,
        connectMs: Long,
    ): PeerWireTransport.WireResponse {
        val headerBuf = ByteArrayOutputStream(1_024)
        var state = 0
        while (headerBuf.size() < MAX_RESPONSE_HEADER_BYTES) {
            val b = input.read()
            if (b < 0) throw IOException("Unexpected EOF reading peer HTTP response headers")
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
        if (state != 4) {
            throw IOException("Peer HTTP response headers exceeded $MAX_RESPONSE_HEADER_BYTES bytes")
        }

        val headerLines = headerBuf.toString(StandardCharsets.ISO_8859_1.name()).split("\r\n")
        val statusLine = headerLines.firstOrNull()?.trim().orEmpty()
        val statusParts = statusLine.split(' ', limit = 3)
        if (statusParts.size < 2 || !statusParts[0].startsWith("HTTP/1.")) {
            throw IOException("Malformed HTTP status line from peer")
        }
        val statusCode = statusParts[1].toIntOrNull()
            ?: throw IOException("Invalid HTTP status code from peer")
        if (statusCode in 300..399) {
            throw IOException("Peer endpoint attempted disallowed HTTP redirect ($statusCode)")
        }

        var contentLength: Int? = null
        for (i in 1 until headerLines.size) {
            val line = headerLines[i]
            if (line.isEmpty()) break
            val colon = line.indexOf(':')
            if (colon <= 0) continue
            val name = line.substring(0, colon).trim().lowercase(Locale.ROOT)
            val value = line.substring(colon + 1).trim(' ', '\t')
            if (name == "transfer-encoding") {
                throw IOException("Transfer-Encoding not permitted on peer A2A responses")
            }
            if (name == "content-length") {
                if (contentLength != null) throw IOException("Duplicate Content-Length header from peer")
                if (value.isEmpty() || !value.all { it in '0'..'9' }) {
                    throw IOException("Invalid Content-Length from peer")
                }
                val parsed = value.toIntOrNull()
                    ?: throw IOException("Invalid Content-Length from peer")
                if (parsed > maxResponseBytes) {
                    throw IOException("Peer Content-Length ($parsed) exceeds budget ($maxResponseBytes)")
                }
                contentLength = parsed
            }
        }

        // The peer finishes inference before sending the response headers.
        val bodyStart = System.nanoTime()
        val bodyUtf8 = if (contentLength != null) {
            val exact = ByteArray(contentLength)
            var offset = 0
            while (offset < contentLength) {
                val n = input.read(exact, offset, contentLength - offset)
                if (n < 0) throw IOException("Truncated peer HTTP response body")
                offset += n
            }
            exact.toString(StandardCharsets.UTF_8)
        } else {
            readBoundedUtf8(input, maxResponseBytes)
        }
        return PeerWireTransport.WireResponse(
            statusCode, bodyUtf8, PeerWireTransport.NetworkTiming(connectMs, elapsedMs(bodyStart)),
        )
    }

    private fun readBoundedUtf8(stream: InputStream, maxBytes: Int): String {
        val out = ByteArrayOutputStream(minOf(maxBytes, 4_096))
        val buf = ByteArray(4_096)
        var total = 0
        while (true) {
            val n = stream.read(buf)
            if (n < 0) break
            total += n
            if (total > maxBytes) {
                throw IOException("Peer response exceeded $maxBytes bytes limit")
            }
            out.write(buf, 0, n)
        }
        return out.toString(StandardCharsets.UTF_8.name())
    }

    private fun closeSocketQuietly(socket: Socket) {
        try {
            socket.close()
        } catch (_: IOException) {
        } catch (_: RuntimeException) {
        }
    }

    private companion object {
        const val MAX_RESPONSE_HEADER_BYTES: Int = 16 * 1024
    }
}

/**
 * End-to-end coordinator combining [LocalAgentIdentity], [PeerTrustStore],
 * [ReplayWindowGuard], [PeerBandwidthGate], [PeerEndpointGuard], and
 * [UntrustedContentEnvelope] for both outbound and inbound A2A messages.
 */
class PeerAgentCommunicator(
    private val localIdentityProvider: () -> LocalAgentIdentity,
    private val trustStore: PeerTrustStore,
    private val bandwidthGate: PeerBandwidthGate,
    private val wireTransport: PeerWireTransport = SocketPeerWireTransport(),
    private val replayGuard: ReplayWindowGuard = ReplayWindowGuard(),
    private val dnsResolver: SsrfGuard.DnsResolver = SsrfGuard.SystemDnsResolver,
    private val selfEndpointsProvider: () -> Set<Pair<String, Int>> = { emptySet() },
    private val clockMs: () -> Long = System::currentTimeMillis,
    private val random: SecureRandom = SecureRandom(),
    private val requestTimeoutMs: Int = DEFAULT_REQUEST_TIMEOUT_MS,
    internal val allowLoopbackForTesting: Boolean = false,
) {

    sealed class SendOutcome {
        data class Success(
            val peer: TrustedPeerRecord,
            val replyPayload: PeerA2aPayload,
            val wrappedForLlm: String,
            val endpointUsed: PeerEndpoint,
            val rttMs: Long,
        ) : SendOutcome()

        data class DeferredByBandwidth(
            val decision: PeerBandwidthGate.GateDecision.Deferred,
        ) : SendOutcome()

        data class Failed(
            val reason: String,
        ) : SendOutcome()
    }

    sealed class InboundHttpResult {
        data class Ok(val responseEnvelopeJson: String) : InboundHttpResult()
        data class Busy(val retryAfterSeconds: Int, val reason: String) : InboundHttpResult()
        data class Forbidden(val reason: String) : InboundHttpResult()
    }

    /**
     * Sends a signed, E2EE-encrypted A2A request to [peerDid] if and only if:
     * 1. [peerDid] is TRUSTED and granted [scope] in [PeerTrustStore], and
     * 2. [PeerBandwidthGate] confirms sufficient bandwidth and healthy device load.
     */
    suspend fun sendQuery(
        peerDid: String,
        queryText: String,
        scope: PeerCapabilityScope = PeerCapabilityScope.CHAT_QUERY,
        trafficClass: PeerTrafficClass = PeerTrafficClass.TEXT_A2A_QUERY,
        contextId: String = "ctx_${UntrustedContentEnvelope.generateNonce(random)}",
        traceId: String = "trc_${UntrustedContentEnvelope.generateNonce(random)}",
    ): SendOutcome {
        currentCoroutineContext().ensureActive()

        val peer = try {
            trustStore.requireAuthorizedPeer(peerDid, scope)
        } catch (e: GeneralSecurityException) {
            return SendOutcome.Failed("Trust check failed: ${e.message}")
        }

        when (val gate = bandwidthGate.evaluate(trafficClass, peer.did, reserveProbe = true)) {
            is PeerBandwidthGate.GateDecision.Deferred -> {
                return SendOutcome.DeferredByBandwidth(gate)
            }
            is PeerBandwidthGate.GateDecision.Allowed -> try {
                val localIdentity = localIdentityProvider()
                val now = clockMs()
                val requestEnvelope = PeerEnvelopeCodec.seal(
                    sender = localIdentity,
                    recipientCard = peer.card,
                    scope = scope,
                    payload = PeerA2aPayload(
                        kind = PeerA2aPayload.PayloadKind.QUERY,
                        text = queryText,
                        metadata = mapOf("sender_name" to localIdentity.card.displayName),
                    ),
                    traceId = traceId,
                    contextId = contextId,
                    nowMs = now,
                    random = random,
                )
                val envelopeJson = requestEnvelope.toJson()
                val envelopeBytes = envelopeJson.toByteArray(StandardCharsets.UTF_8).size
                if (envelopeBytes > gate.maxEnvelopeBytes) {
                    return SendOutcome.Failed(
                        "Outbound envelope ($envelopeBytes B) exceeds ${trafficClass.name} budget (${gate.maxEnvelopeBytes} B)",
                    )
                }

                val rankedEndpoints = rankPeerEndpoints(peer.endpoints, gate.transport)
                val selfEndpoints = selfEndpointsProvider()
                var lastError = "No valid pinned peer endpoints"

                for (candidate in rankedEndpoints) {
                    currentCoroutineContext().ensureActive()
                    val validatedTarget = runCatchingNonCancellation {
                        PeerEndpointGuard.validatePinnedEndpoint(
                            peer = peer,
                            candidate = candidate,
                            dnsResolver = dnsResolver,
                            selfEndpoints = selfEndpoints,
                            allowLoopbackForTesting = allowLoopbackForTesting,
                        )
                    }.getOrElse { e ->
                        lastError = "Endpoint validation failed (${e.javaClass.simpleName})"
                        continue
                    }

                    val startMs = clockMs()
                    val attempt = runCatchingNonCancellation {
                        wireTransport.postEnvelope(
                            target = validatedTarget,
                            envelopeJson = envelopeJson,
                            timeoutMs = requestTimeoutMs,
                            maxResponseBytes = gate.maxEnvelopeBytes,
                        )
                    }
                    val wireResp = attempt.getOrElse { err ->
                        lastError = "Transport failed (${err.javaClass.simpleName})"
                        continue
                    }
                    val rttMs = (clockMs() - startMs).coerceAtLeast(1L)

                    if (wireResp.statusCode == 503) {
                        return SendOutcome.Failed("Peer agent is currently busy or throttled (HTTP 503)")
                    }
                    if (wireResp.statusCode !in 200..299) {
                        lastError = "HTTP ${wireResp.statusCode}"
                        continue
                    }

                    val verifiedReply = try {
                        PeerEnvelopeCodec.open(
                            rawJson = wireResp.body,
                            recipient = localIdentity,
                            trustStore = trustStore,
                            replayGuard = replayGuard,
                            nowMs = clockMs(),
                            maxEnvelopeBytes = gate.maxEnvelopeBytes,
                        )
                    } catch (_: GeneralSecurityException) {
                        return SendOutcome.Failed("Peer response failed cryptographic verification")
                    }

                    // Only authenticated replies to this request may affect the bandwidth gate.
                    if (!AgentCrypto.constantTimeEqualsUtf8(verifiedReply.sender.did, peer.did)) {
                        return SendOutcome.Failed("Peer response DID mismatch (expected ${peer.did})")
                    }
                    if (verifiedReply.envelope.contextId != contextId) {
                        return SendOutcome.Failed("Peer response context_id mismatch (possible cross-session replay)")
                    }
                    if (verifiedReply.envelope.traceId != traceId) {
                        return SendOutcome.Failed("Peer response trace_id mismatch")
                    }
                    if (verifiedReply.envelope.scope != scope) {
                        return SendOutcome.Failed("Peer response scope mismatch")
                    }
                    val kind = verifiedReply.payload.kind
                    if (kind != expectedReplyKind(scope) && kind != PeerA2aPayload.PayloadKind.ERROR) {
                        return SendOutcome.Failed("Unexpected peer payload kind: ${kind.wireName}")
                    }

                    wireResp.timing?.let { timing ->
                        bandwidthGate.recordTransferSample(
                            peerDid = peer.did,
                            bytesTransferred = wireResp.body.toByteArray(StandardCharsets.UTF_8).size.toLong(),
                            transferDurationMs = timing.bodyReadMs,
                            rttMs = timing.connectMs,
                            isRecoveryProbe = gate.isRecoveryProbe,
                        )
                    }
                    if (kind == PeerA2aPayload.PayloadKind.ERROR) {
                        return SendOutcome.Failed("Peer agent returned an error response")
                    }

                    val wrapped = UntrustedContentEnvelope.wrap(
                        source = "peer:${peer.displayName}:${peer.did}",
                        rawContent = verifiedReply.payload.text,
                    )
                    return SendOutcome.Success(
                        peer = peer,
                        replyPayload = verifiedReply.payload,
                        wrappedForLlm = wrapped,
                        endpointUsed = candidate,
                        rttMs = rttMs,
                    )
                }
                return SendOutcome.Failed("Peer ${peer.did} unreachable ($lastError)")
            } finally {
                if (gate.isRecoveryProbe) bandwidthGate.finishProbe(peer.did)
            }
        }
    }

    /**
     * Authenticates, decrypts, and dispatches an inbound `/v1/mobi/a2a` request
     * from a paired peer, wrapping the incoming text in [UntrustedContentEnvelope]
     * before invoking [localAgentHandler] and sealing the signed E2EE reply.
     */
    suspend fun receiveInboundEnvelope(
        rawEnvelopeJson: String,
        localAgentHandler: suspend (sender: TrustedPeerRecord, scope: PeerCapabilityScope, wrappedPrompt: String) -> String,
    ): InboundHttpResult {
        currentCoroutineContext().ensureActive()
        val localIdentity = localIdentityProvider()
        val verified = try {
            PeerEnvelopeCodec.open(
                rawJson = rawEnvelopeJson,
                recipient = localIdentity,
                trustStore = trustStore,
                replayGuard = replayGuard,
                nowMs = clockMs(),
            )
        } catch (_: GeneralSecurityException) {
            return InboundHttpResult.Forbidden("Unauthorized peer envelope")
        }
        if (verified.payload.kind != PeerA2aPayload.PayloadKind.QUERY) {
            return InboundHttpResult.Forbidden("Inbound A2A request must have kind='query'")
        }

        when (val readiness = bandwidthGate.evaluateInboundReadiness(verified.envelope.scope)) {
            is PeerBandwidthGate.GateDecision.Deferred -> {
                val retrySec = ((readiness.retryAfterMs + 999L) / 1_000L).toInt().coerceIn(1, 300)
                return InboundHttpResult.Busy(retrySec, readiness.explanation)
            }
            is PeerBandwidthGate.GateDecision.Allowed -> {
                val safePrompt = UntrustedContentEnvelope.wrap(
                    source = "peer:${verified.sender.displayName}:${verified.sender.did}",
                    rawContent = verified.payload.text,
                )
                val replyText = localAgentHandler(verified.sender, verified.envelope.scope, safePrompt)
                val replyEnvelope = PeerEnvelopeCodec.seal(
                    sender = localIdentity,
                    recipientCard = verified.sender.card,
                    scope = verified.envelope.scope,
                    payload = PeerA2aPayload(
                        kind = expectedReplyKind(verified.envelope.scope),
                        text = replyText,
                    ),
                    traceId = verified.envelope.traceId,
                    contextId = verified.envelope.contextId,
                    nowMs = clockMs(),
                    random = random,
                )
                return InboundHttpResult.Ok(replyEnvelope.toJson())
            }
        }
    }

    private fun expectedReplyKind(scope: PeerCapabilityScope): PeerA2aPayload.PayloadKind =
        if (scope == PeerCapabilityScope.PING_STATUS) {
            PeerA2aPayload.PayloadKind.STATUS
        } else {
            PeerA2aPayload.PayloadKind.REPLY
        }

    private fun rankPeerEndpoints(
        endpoints: List<PeerEndpoint>,
        activeTransport: PeerTransportKind,
    ): List<PeerEndpoint> = endpoints.sortedWith(
        compareBy<PeerEndpoint>(
            { endpointAffinityScore(it.transportHint, activeTransport) },
            { it.transportHint.priority },
        )
    )

    private fun endpointAffinityScore(
        hint: LocalNetworkAddress.InterfaceKind,
        activeTransport: PeerTransportKind,
    ): Int {
        val matches = when (activeTransport) {
            PeerTransportKind.WIFI -> hint == LocalNetworkAddress.InterfaceKind.WIFI
            PeerTransportKind.USB_TETHER -> hint == LocalNetworkAddress.InterfaceKind.USB_TETHER
            PeerTransportKind.TAILSCALE -> hint == LocalNetworkAddress.InterfaceKind.TAILSCALE
            PeerTransportKind.VPN -> hint == LocalNetworkAddress.InterfaceKind.VPN
            PeerTransportKind.ETHERNET -> hint == LocalNetworkAddress.InterfaceKind.ETHERNET
            else -> false
        }
        return if (matches) 0 else 1
    }

    companion object {
        const val DEFAULT_REQUEST_TIMEOUT_MS: Int = PeerA2aLocalServer.DEFAULT_HANDLER_TIMEOUT_MS.toInt() + 5_000
    }
}

/**
 * MobiInfer [ToolHandler] integration (`ask_peer_agent`) compatible with
 * `ToolOrchestrator` and `AgentToolsEngine`.
 *
 * Security invariants:
 * - Classified as [McpToolClassifier.ToolRisk.MUTATING_OR_SENSITIVE] whenever
 *   sending outbound queries to another device (requiring explicit user consent
 *   via `ToolOrchestrator` unless explicitly whitelisted).
 * - Always sets `taintsTurn = true` and returns peer replies wrapped inside
 *   `<untrusted_data source="peer:..." nonce="...">...</untrusted_data>` so a
 *   remote peer agent can never prompt-inject the local phone's tool loop.
 */
class AskPeerAgentTool(
    private val communicator: PeerAgentCommunicator,
) : ToolHandler {

    override suspend fun execute(
        request: ToolCallRequest,
        context: ToolExecutionContext,
    ): ToolExecutionResult {
        val args = try {
            LocalServerChatClient.MinimalJson.parse(request.argumentsJson) as? Map<*, *>
        } catch (_: IllegalArgumentException) {
            null
        } ?: return ToolExecutionResult(
            callId = request.callId,
            toolName = TOOL_NAME,
            content = "Invalid arguments: expected JSON object with 'peer_did' and 'query'",
            isError = true,
        )

        val peerDid = (args["peer_did"] as? String)?.trim()?.lowercase(Locale.ROOT).orEmpty()
        val query = (args["query"] as? String)?.trim().orEmpty()
        val rawScope = (args["scope"] as? String)?.trim()
        val scope = if (rawScope.isNullOrEmpty()) {
            PeerCapabilityScope.CHAT_QUERY
        } else {
            PeerCapabilityScope.fromWireName(rawScope) ?: return ToolExecutionResult(
                callId = request.callId,
                toolName = TOOL_NAME,
                content = "Invalid arguments: unsupported scope '$rawScope'",
                isError = true,
            )
        }

        if (!peerDid.startsWith(AgentIdentityCard.DID_PREFIX) || query.isEmpty()) {
            return ToolExecutionResult(
                callId = request.callId,
                toolName = TOOL_NAME,
                content = "Invalid arguments: 'peer_did' (did:mobi:...) and non-empty 'query' are required",
                isError = true,
            )
        }

        val trafficClass = when (scope) {
            PeerCapabilityScope.PING_STATUS -> PeerTrafficClass.CONTROL_HANDSHAKE
            PeerCapabilityScope.PROFILE_EXCHANGE -> PeerTrafficClass.BULK_CONTEXT_SYNC
            PeerCapabilityScope.CHAT_QUERY, PeerCapabilityScope.TASK_DELEGATE ->
                if (query.toByteArray(StandardCharsets.UTF_8).size > 16 * 1024) {
                    PeerTrafficClass.BULK_CONTEXT_SYNC
                } else {
                    PeerTrafficClass.TEXT_A2A_QUERY
                }
        }

        // One deadline covers all candidate endpoints, including retries.
        val outcome = withTimeoutOrNull(context.remainingBudgetMs) {
            communicator.sendQuery(peerDid = peerDid, queryText = query, scope = scope, trafficClass = trafficClass)
        } ?: PeerAgentCommunicator.SendOutcome.Failed("Turn wall-clock budget exceeded")
        return when (outcome) {
            is PeerAgentCommunicator.SendOutcome.Success -> ToolExecutionResult(
                callId = request.callId,
                toolName = TOOL_NAME,
                content = outcome.wrappedForLlm,
                isError = false,
                taintsTurn = true,
                citations = listOf(
                    SourceCitation(
                        url = outcome.endpointUsed.baseUrl,
                        title = "${outcome.peer.displayName} (${outcome.peer.did.take(18)}…)",
                        host = outcome.endpointUsed.normalizedHost,
                    )
                ),
            )
            is PeerAgentCommunicator.SendOutcome.DeferredByBandwidth -> ToolExecutionResult(
                callId = request.callId,
                toolName = TOOL_NAME,
                content = "Peer agent communication deferred (${outcome.decision.reason.name}): ${outcome.decision.explanation}",
                isError = true,
            )
            is PeerAgentCommunicator.SendOutcome.Failed -> ToolExecutionResult(
                callId = request.callId,
                toolName = TOOL_NAME,
                content = "Peer agent request failed: ${outcome.reason}",
                isError = true,
            )
        }
    }

    companion object {
        const val TOOL_NAME: String = "ask_peer_agent"
        val DEFAULT_RISK: McpToolClassifier.ToolRisk = McpToolClassifier.ToolRisk.MUTATING_OR_SENSITIVE

        fun toolSchemaJson(): String =
            """{"type":"function","function":{"name":"$TOOL_NAME",""" +
                """"description":"Send an authenticated, end-to-end encrypted query to a paired local/LAN MobiInfer peer agent when sufficient bandwidth is available.",""" +
                """"parameters":{"type":"object","properties":{""" +
                """"peer_did":{"type":"string","description":"Pinned peer agent DID (did:mobi:...)"},""" +
                """"query":{"type":"string","description":"Standalone question or task for the peer agent"},""" +
                """"scope":{"type":"string","enum":["ping_status","chat_query","task_delegate","profile_exchange"],"description":"Requested capability scope (default: chat_query)"}},""" +
                """"required":["peer_did","query"],"additionalProperties":false}}}"""
    }
}
