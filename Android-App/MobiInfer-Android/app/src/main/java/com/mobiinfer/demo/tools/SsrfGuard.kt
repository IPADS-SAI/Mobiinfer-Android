package com.mobiinfer.demo.tools

import androidx.annotation.RequiresApi
import java.io.IOException
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.Socket
import java.net.SocketAddress
import java.net.SocketException
import java.net.URI
import java.net.URISyntaxException
import java.net.UnknownHostException
import java.util.Locale
import javax.net.ssl.HandshakeCompletedListener
import javax.net.ssl.HostnameVerifier
import javax.net.ssl.HttpsURLConnection
import javax.net.ssl.SNIHostName
import javax.net.ssl.SSLException
import javax.net.ssl.SSLParameters
import javax.net.ssl.SSLSession
import javax.net.ssl.SSLSocket
import javax.net.ssl.SSLSocketFactory

/**
 * SSRF validation guard and DNS-pinning TLS socket factory for optional
 * outbound web fetch, web search, and MCP requests.
 *
 * Security invariants:
 * - Default remote mode permits `https` ONLY, rejects embedded userinfo,
 *   enforces an explicit port allowlist (default `{443}`), resolves ALL DNS
 *   A/AAAA records via an injectable [DnsResolver], and rejects the URL if
 *   ANY resolved IP falls in a non-global/unsafe range (checked on raw
 *   [InetAddress.getAddress] bytes, never string regexes).
 * - Optional explicit local-MCP loopback mode (`allowExplicitLoopback = true`)
 *   permits `http`/`https` ONLY to literal `127.0.0.1`, `::1`, or `localhost`
 *   resolving strictly to loopback, while ALWAYS blocking MobiInfer's own
 *   loopback API ports (`8080`, `8081`, plus caller-supplied
 *   `blockedLocalPorts` such as `internalLoopbackPort`).
 * - [PinnedIpSslSocketFactory] connects directly to the pre-validated
 *   [InetAddress] while preserving TLS SNI and HTTPS hostname verification
 *   for the original host, preventing TOCTOU DNS-rebinding attacks.
 */
object SsrfGuard {

    val DEFAULT_REMOTE_PORTS: Set<Int> = setOf(443)
    val ALWAYS_BLOCKED_LOCAL_PORTS: Set<Int> = setOf(8080, 8081)

    /**
     * Hardcoded built-in remote search API hostnames eligible for opt-in VPN
     * Fake-IP (`198.18.0.0/15` / `fc00::/7`) and system HTTP proxy routing when
     * Android reports an active VPN or system proxy. Arbitrary URLs (e.g.
     * `fetch_url`, custom search endpoints, MCP servers) are NEVER eligible.
     */
    val TRUSTED_SEARCH_API_HOSTS: Set<String> = setOf(
        "mcp.exa.ai",
        "search.parallel.ai",
        "agent.tinyfish.ai",
        "api.deepseek.com",
        "api.tavily.com",
        "api.search.brave.com",
        "api.keenable.ai",
    )

    private const val MIN_VALID_PORT: Int = 1
    private const val MAX_VALID_PORT: Int = 65_535
    private const val DEFAULT_HTTP_PORT: Int = 80
    private const val DEFAULT_HTTPS_PORT: Int = 443

    /**
     * Injectable DNS resolver enabling 100% deterministic offline JVM tests.
     */
    fun interface DnsResolver {
        @Throws(UnknownHostException::class)
        fun resolveAll(host: String): List<InetAddress>
    }

    object SystemDnsResolver : DnsResolver {
        override fun resolveAll(host: String): List<InetAddress> =
            InetAddress.getAllByName(host).toList()
    }

    data class Policy(
        val allowedPorts: Set<Int>? = null,
        val allowExplicitLoopback: Boolean = false,
        val blockedLocalPorts: Set<Int> = emptySet(),
        val allowVpnFakeIpForTrustedHosts: Boolean = false,
        val trustedVpnFakeIpHosts: Set<String> = TRUSTED_SEARCH_API_HOSTS,
        val allowedRequestHosts: Set<String>? = null,
    ) {
        companion object {
            fun remote(
                allowedPorts: Set<Int> = DEFAULT_REMOTE_PORTS,
                allowVpnFakeIpForTrustedHosts: Boolean = false,
            ): Policy = Policy(
                allowedPorts = allowedPorts,
                allowExplicitLoopback = false,
                allowVpnFakeIpForTrustedHosts = allowVpnFakeIpForTrustedHosts,
            )

            fun explicitLoopback(
                blockedLocalPorts: Set<Int> = emptySet(),
                allowedPorts: Set<Int>? = null,
            ): Policy = Policy(
                allowedPorts = allowedPorts,
                allowExplicitLoopback = true,
                blockedLocalPorts = blockedLocalPorts,
            )
        }
    }

    enum class RejectionCode {
        MALFORMED_URL,
        DISALLOWED_SCHEME,
        EMBEDDED_USERINFO,
        DISALLOWED_HOST,
        DISALLOWED_PORT,
        BLOCKED_LOCAL_PORT,
        DNS_RESOLUTION_FAILED,
        UNSAFE_IP_ADDRESS,
    }

    data class ValidatedTarget(
        val uri: URI,
        val scheme: String,
        val host: String,
        val port: Int,
        val resolvedAddresses: List<InetAddress>,
        val pinnedAddress: InetAddress,
    )

    data class TrustedProxyTarget(
        val uri: URI,
        val scheme: String,
        val host: String,
        val port: Int,
    )

    /**
     * Syntactically validates [rawUrl] for system-proxy forwarding ONLY when
     * the target is an HTTPS port-443 endpoint on one of the hardcoded
     * [TRUSTED_SEARCH_API_HOSTS] with no embedded credentials or disallowed
     * authority characters. Returns `null` for all other URLs so callers fall
     * back to full DNS-pinned [validateUrl].
     */
    fun validateTrustedProxyUrl(
        rawUrl: String,
        policy: Policy = Policy.remote(),
    ): TrustedProxyTarget? {
        if (policy.allowExplicitLoopback) return null
        val trimmed = rawUrl.trim()
        if (trimmed.isEmpty() || containsControlOrWhitespace(trimmed)) return null
        val uri = try {
            URI(trimmed)
        } catch (_: URISyntaxException) {
            return null
        }
        val scheme = uri.scheme?.lowercase(Locale.ROOT) ?: return null
        if (scheme != "https") return null
        val rawAuthority = uri.rawAuthority
        if (rawAuthority.isNullOrEmpty()) return null
        if (uri.rawUserInfo != null || uri.userInfo != null || rawAuthority.contains('@')) return null
        if (rawAuthority.contains('\\') || rawAuthority.contains('%')) return null
        val rawHost = uri.host ?: return null
        val normalizedHost = normalizeHost(rawHost)
        if (normalizedHost.isEmpty() || containsControlOrWhitespace(normalizedHost)) return null
        if (policy.allowedRequestHosts?.contains(normalizedHost) == false) return null
        if (normalizedHost !in TRUSTED_SEARCH_API_HOSTS) return null
        if (normalizedHost !in policy.trustedVpnFakeIpHosts) return null
        val port = resolveEffectivePort(uri, scheme) ?: return null
        val effectiveAllowedPorts = policy.allowedPorts ?: DEFAULT_REMOTE_PORTS
        if (port != DEFAULT_HTTPS_PORT || port !in effectiveAllowedPorts) return null
        return TrustedProxyTarget(
            uri = uri,
            scheme = scheme,
            host = normalizedHost,
            port = port,
        )
    }

    sealed class ValidationResult {
        data class Allowed(val target: ValidatedTarget) : ValidationResult()
        data class Rejected(val code: RejectionCode, val reason: String) : ValidationResult()
    }

    /**
     * Validates [rawUrl] against [policy] using [dnsResolver].
     */
    fun validateUrl(
        rawUrl: String,
        policy: Policy = Policy(),
        dnsResolver: DnsResolver = SystemDnsResolver,
    ): ValidationResult {
        val trimmed = rawUrl.trim()
        if (trimmed.isEmpty() || containsControlOrWhitespace(trimmed)) {
            return ValidationResult.Rejected(
                RejectionCode.MALFORMED_URL,
                "URL is empty or contains whitespace/control characters",
            )
        }

        val uri = try {
            URI(trimmed)
        } catch (e: URISyntaxException) {
            return ValidationResult.Rejected(
                RejectionCode.MALFORMED_URL,
                "Malformed URL: ${e.reason}",
            )
        }

        return validateUri(uri, policy, dnsResolver)
    }

    /**
     * Resolves a redirect [locationHeader] relative to [currentUri] and
     * validates the resulting hop against [policy] and [dnsResolver].
     */
    fun validateRedirect(
        currentUri: URI,
        locationHeader: String,
        policy: Policy = Policy(),
        dnsResolver: DnsResolver = SystemDnsResolver,
    ): ValidationResult {
        val trimmed = locationHeader.trim()
        if (trimmed.isEmpty() || containsControlOrWhitespace(trimmed)) {
            return ValidationResult.Rejected(
                RejectionCode.MALFORMED_URL,
                "Redirect Location is empty or contains whitespace/control characters",
            )
        }

        val resolved = try {
            currentUri.resolve(URI(trimmed))
        } catch (e: URISyntaxException) {
            return ValidationResult.Rejected(
                RejectionCode.MALFORMED_URL,
                "Malformed redirect Location: ${e.reason}",
            )
        } catch (e: IllegalArgumentException) {
            return ValidationResult.Rejected(
                RejectionCode.MALFORMED_URL,
                "Invalid redirect Location: ${e.message}",
            )
        }

        return validateUri(resolved, policy, dnsResolver)
    }

    /**
     * Validates a parsed [URI] against [policy] and [dnsResolver].
     */
    fun validateUri(
        uri: URI,
        policy: Policy = Policy(),
        dnsResolver: DnsResolver = SystemDnsResolver,
    ): ValidationResult {
        val scheme = uri.scheme?.lowercase(Locale.ROOT)
        if (scheme.isNullOrEmpty()) {
            return ValidationResult.Rejected(
                RejectionCode.DISALLOWED_SCHEME,
                "URL is missing a scheme",
            )
        }

        if (policy.allowExplicitLoopback) {
            if (scheme != "http" && scheme != "https") {
                return ValidationResult.Rejected(
                    RejectionCode.DISALLOWED_SCHEME,
                    "Explicit loopback mode permits only http/https schemes, got '$scheme'",
                )
            }
        } else {
            if (scheme != "https") {
                return ValidationResult.Rejected(
                    RejectionCode.DISALLOWED_SCHEME,
                    "Remote mode permits only https scheme, got '$scheme'",
                )
            }
        }

        val rawAuthority = uri.rawAuthority
        if (rawAuthority.isNullOrEmpty()) {
            return ValidationResult.Rejected(
                RejectionCode.DISALLOWED_HOST,
                "URL is missing a host authority",
            )
        }

        // Reject embedded userinfo (user:pass@host, user@host, or bare @host).
        if (uri.rawUserInfo != null || uri.userInfo != null || rawAuthority.contains('@')) {
            return ValidationResult.Rejected(
                RejectionCode.EMBEDDED_USERINFO,
                "Embedded userinfo in URL is not permitted",
            )
        }

        // Reject backslashes or zone identifiers in authority to avoid URL parser differentials.
        if (rawAuthority.contains('\\') || rawAuthority.contains('%')) {
            return ValidationResult.Rejected(
                RejectionCode.MALFORMED_URL,
                "URL authority contains disallowed characters",
            )
        }

        val rawHost = uri.host
        if (rawHost.isNullOrEmpty()) {
            return ValidationResult.Rejected(
                RejectionCode.DISALLOWED_HOST,
                "URL host could not be parsed",
            )
        }

        val normalizedHost = normalizeHost(rawHost)
        if (normalizedHost.isEmpty() || containsControlOrWhitespace(normalizedHost)) {
            return ValidationResult.Rejected(
                RejectionCode.DISALLOWED_HOST,
                "Normalized host is invalid",
            )
        }

        if (policy.allowedRequestHosts?.contains(normalizedHost) == false) {
            return ValidationResult.Rejected(RejectionCode.DISALLOWED_HOST, "Host is not in the user-provided allowlist")
        }

        val port = resolveEffectivePort(uri, scheme)
            ?: return ValidationResult.Rejected(
                RejectionCode.DISALLOWED_PORT,
                "URL port is out of valid range ($MIN_VALID_PORT..$MAX_VALID_PORT)",
            )

        if (policy.allowExplicitLoopback) {
            val blockedPorts = ALWAYS_BLOCKED_LOCAL_PORTS + policy.blockedLocalPorts
            if (port in blockedPorts) {
                return ValidationResult.Rejected(
                    RejectionCode.BLOCKED_LOCAL_PORT,
                    "Loopback port $port is reserved/blocked",
                )
            }
            val explicitAllowedPorts = policy.allowedPorts
            if (explicitAllowedPorts != null && port !in explicitAllowedPorts) {
                return ValidationResult.Rejected(
                    RejectionCode.DISALLOWED_PORT,
                    "Loopback port $port is not in allowlist",
                )
            }
            if (!isAllowedExplicitLoopbackHost(normalizedHost)) {
                return ValidationResult.Rejected(
                    RejectionCode.DISALLOWED_HOST,
                    "Explicit loopback mode allows only 127.0.0.1, ::1, or localhost",
                )
            }
        } else {
            val effectiveAllowedPorts = policy.allowedPorts ?: DEFAULT_REMOTE_PORTS
            if (port !in effectiveAllowedPorts) {
                return ValidationResult.Rejected(
                    RejectionCode.DISALLOWED_PORT,
                    "Port $port is not allowed in remote mode",
                )
            }
        }

        val resolved = try {
            dnsResolver.resolveAll(normalizedHost)
        } catch (e: UnknownHostException) {
            return ValidationResult.Rejected(
                RejectionCode.DNS_RESOLUTION_FAILED,
                "DNS resolution failed for host '$normalizedHost': ${e.message ?: "unknown host"}",
            )
        } catch (e: SecurityException) {
            return ValidationResult.Rejected(
                RejectionCode.DNS_RESOLUTION_FAILED,
                "DNS resolution denied for host '$normalizedHost': ${e.message ?: "security error"}",
            )
        }

        if (resolved.isEmpty()) {
            return ValidationResult.Rejected(
                RejectionCode.DNS_RESOLUTION_FAILED,
                "DNS resolver returned zero addresses for host '$normalizedHost'",
            )
        }

        if (policy.allowExplicitLoopback) {
            for (addr in resolved) {
                if (!isLoopbackAddressBytes(addr.address)) {
                    return ValidationResult.Rejected(
                        RejectionCode.UNSAFE_IP_ADDRESS,
                        "Loopback host '$normalizedHost' resolved to non-loopback address",
                    )
                }
            }
        } else {
            val allowVpnFakeIp = policy.allowVpnFakeIpForTrustedHosts &&
                normalizedHost in TRUSTED_SEARCH_API_HOSTS &&
                normalizedHost in policy.trustedVpnFakeIpHosts
            for (addr in resolved) {
                val unsafeReason = classifyUnsafeIpBytes(addr.address, allowVpnFakeIp = allowVpnFakeIp)
                if (unsafeReason != null) {
                    return ValidationResult.Rejected(
                        RejectionCode.UNSAFE_IP_ADDRESS,
                        "Host '$normalizedHost' resolved to blocked address ($unsafeReason)",
                    )
                }
            }
        }

        return ValidationResult.Allowed(
            ValidatedTarget(
                uri = uri,
                scheme = scheme,
                host = normalizedHost,
                port = port,
                resolvedAddresses = resolved.toList(),
                pinnedAddress = resolved.first(),
            )
        )
    }

    /**
     * Returns `true` iff [address] is a globally routable public IPv4 or IPv6
     * address according to raw byte range checks.
     */
    fun isGlobalPublicAddress(address: InetAddress): Boolean =
        classifyUnsafeIpBytes(address.address) == null

    /**
     * Inspects raw IPv4 (4-byte) or IPv6 (16-byte) address bytes and returns a
     * non-null rejection reason when the address is non-global/unsafe, or
     * `null` when globally routable.
     *
     * When [allowVpnFakeIp] is `true` (strictly gated on hardcoded built-in
     * search API hosts while Android reports an active VPN), RFC 2544
     * `198.18.0.0/15` and IPv6 Fake-IP `fc00::/7` are permitted while all
     * private, loopback, link-local, metadata, multicast, and reserved ranges
     * remain unconditionally blocked.
     */
    internal fun classifyUnsafeIpBytes(bytes: ByteArray, allowVpnFakeIp: Boolean = false): String? = when (bytes.size) {
        4 -> classifyUnsafeIpv4Bytes(bytes, allowVpnFakeIp = allowVpnFakeIp)
        16 -> classifyUnsafeIpv6Bytes(bytes, allowVpnFakeIp = allowVpnFakeIp)
        else -> "unsupported address length ${bytes.size}"
    }

    /**
     * Returns `true` iff raw IP bytes represent IPv4 loopback (`127/8`) or IPv6
     * loopback (`::1`), or an IPv4-mapped IPv6 loopback (`::ffff:127/8`).
     */
    internal fun isLoopbackAddressBytes(bytes: ByteArray): Boolean = when (bytes.size) {
        4 -> (bytes[0].toInt() and 0xFF) == 127
        16 -> {
            val isIpv6Loopback = (0 until 15).all { bytes[it].toInt() == 0 } &&
                (bytes[15].toInt() and 0xFF) == 1
            if (isIpv6Loopback) {
                true
            } else if (isIpv4MappedIpv6(bytes)) {
                (bytes[12].toInt() and 0xFF) == 127
            } else {
                false
            }
        }
        else -> false
    }

    private fun classifyUnsafeIpv4Bytes(b: ByteArray, allowVpnFakeIp: Boolean = false): String? {
        val b0 = b[0].toInt() and 0xFF
        val b1 = b[1].toInt() and 0xFF
        val b2 = b[2].toInt() and 0xFF

        return when {
            b0 == 0 -> "IPv4 unspecified (0/8)"
            b0 == 10 -> "IPv4 private RFC1918 (10/8)"
            b0 == 100 && (b1 and 0xC0) == 64 -> "IPv4 CGNAT (100.64/10)"
            b0 == 127 -> "IPv4 loopback (127/8)"
            b0 == 169 && b1 == 254 -> "IPv4 link-local/metadata (169.254/16)"
            b0 == 172 && (b1 and 0xF0) == 16 -> "IPv4 private RFC1918 (172.16/12)"
            b0 == 192 && b1 == 0 && b2 == 0 -> "IPv4 IETF protocol assignments (192.0.0/24)"
            b0 == 192 && b1 == 0 && b2 == 2 -> "IPv4 TEST-NET-1 (192.0.2/24)"
            b0 == 192 && b1 == 88 && b2 == 99 -> "IPv4 deprecated 6to4 relay (192.88.99/24)"
            b0 == 192 && b1 == 168 -> "IPv4 private RFC1918 (192.168/16)"
            b0 == 198 && (b1 and 0xFE) == 18 -> if (allowVpnFakeIp) null else "IPv4 benchmarking (198.18/15)"
            b0 == 198 && b1 == 51 && b2 == 100 -> "IPv4 TEST-NET-2 (198.51.100/24)"
            b0 == 203 && b1 == 0 && b2 == 113 -> "IPv4 TEST-NET-3 (203.0.113/24)"
            (b0 and 0xF0) == 224 -> "IPv4 multicast (224/4)"
            (b0 and 0xF0) == 240 -> "IPv4 reserved/broadcast (240/4)"
            else -> null
        }
    }

    private fun classifyUnsafeIpv6Bytes(b: ByteArray, allowVpnFakeIp: Boolean = false): String? {
        val b0 = b[0].toInt() and 0xFF
        val b1 = b[1].toInt() and 0xFF
        val b2 = b[2].toInt() and 0xFF
        val b3 = b[3].toInt() and 0xFF
        val b4 = b[4].toInt() and 0xFF
        val b5 = b[5].toInt() and 0xFF

        // ::/128 (unspecified)
        if (allZero(b, 0, 16)) {
            return "IPv6 unspecified (::/128)"
        }
        // ::1/128 (loopback)
        if (allZero(b, 0, 15) && (b[15].toInt() and 0xFF) == 1) {
            return "IPv6 loopback (::1/128)"
        }
        // ::ffff:0:0/96 (IPv4-mapped IPv6) -> recursively validate embedded IPv4
        if (isIpv4MappedIpv6(b)) {
            val embedded = byteArrayOf(b[12], b[13], b[14], b[15])
            val innerReason = classifyUnsafeIpv4Bytes(embedded)
            return innerReason?.let { "IPv4-mapped IPv6 embedding $it" }
        }
        // ::ffff:0:0:0/96 (IPv4-translated RFC 2765) -> recursively validate embedded IPv4
        if (allZero(b, 0, 8) &&
            (b[8].toInt() and 0xFF) == 0xFF &&
            (b[9].toInt() and 0xFF) == 0xFF &&
            b[10].toInt() == 0 &&
            b[11].toInt() == 0
        ) {
            val embedded = byteArrayOf(b[12], b[13], b[14], b[15])
            val innerReason = classifyUnsafeIpv4Bytes(embedded)
            return innerReason?.let { "IPv4-translated IPv6 embedding $it" }
        }
        // Deprecated IPv4-compatible ::/96 (bytes 0..11 all zero)
        if (allZero(b, 0, 12)) {
            return "IPv6 deprecated IPv4-compatible (::/96)"
        }
        // 64:ff9b::/96 (RFC 6052 Well-Known NAT64) -> recursively validate embedded IPv4
        if (b0 == 0x00 && b1 == 0x64 && b2 == 0xFF && b3 == 0x9B && allZero(b, 4, 12)) {
            val embedded = byteArrayOf(b[12], b[13], b[14], b[15])
            val innerReason = classifyUnsafeIpv4Bytes(embedded)
            return innerReason?.let { "NAT64 (64:ff9b::/96) embedding $it" }
        }
        // 64:ff9b:1::/48 (RFC 8215 Local-Use NAT64) -> recursively validate embedded IPv4
        // when in /96 form (bytes 6..11 zero); fail closed for ambiguous sub-prefix layouts.
        if (b0 == 0x00 && b1 == 0x64 && b2 == 0xFF && b3 == 0x9B && b4 == 0x00 && b5 == 0x01) {
            if (!allZero(b, 6, 12)) {
                return "NAT64 local-use (64:ff9b:1::/48) non-global prefix"
            }
            val embedded = byteArrayOf(b[12], b[13], b[14], b[15])
            val innerReason = classifyUnsafeIpv4Bytes(embedded)
            return innerReason?.let { "NAT64 local-use (64:ff9b:1::/48) embedding $it" }
        }
        // fc00::/7 (Unique Local Address / VPN Fake-IP)
        if ((b0 and 0xFE) == 0xFC) {
            return if (allowVpnFakeIp) null else "IPv6 ULA (fc00::/7)"
        }
        // fe80::/10 (Link-Local)
        if (b0 == 0xFE && (b1 and 0xC0) == 0x80) {
            return "IPv6 link-local (fe80::/10)"
        }
        // fec0::/10 (Deprecated Site-Local)
        if (b0 == 0xFE && (b1 and 0xC0) == 0xC0) {
            return "IPv6 site-local (fec0::/10)"
        }
        // ff00::/8 (Multicast)
        if (b0 == 0xFF) {
            return "IPv6 multicast (ff00::/8)"
        }
        // 2001:db8::/32 (Documentation)
        if (b0 == 0x20 && b1 == 0x01 && b2 == 0x0D && b3 == 0xB8) {
            return "IPv6 documentation (2001:db8::/32)"
        }
        // 3fff::/20 (RFC 9637 Documentation)
        if (b0 == 0x3F && b1 == 0xFF && (b2 and 0xF0) == 0x00) {
            return "IPv6 documentation (3fff::/20)"
        }
        // 2001:2::/48 (RFC 5180 Benchmarking)
        if (b0 == 0x20 && b1 == 0x01 && b2 == 0x00 && b3 == 0x02 && b4 == 0x00 && b5 == 0x00) {
            return "IPv6 benchmarking (2001:2::/48)"
        }
        // 2001::/32 (Teredo tunneling)
        if (b0 == 0x20 && b1 == 0x01 && b2 == 0x00 && b3 == 0x00) {
            return "IPv6 Teredo tunnel (2001::/32)"
        }
        // 2002::/16 (6to4 tunneling) -> recursively validate embedded IPv4 in bytes 2..5
        if (b0 == 0x20 && b1 == 0x02) {
            val embedded = byteArrayOf(b[2], b[3], b[4], b[5])
            val innerReason = classifyUnsafeIpv4Bytes(embedded)
            return innerReason?.let { "IPv6 6to4 (2002::/16) embedding $it" }
        }
        // 100::/64 (RFC 6666 Discard-Only)
        if (b0 == 0x01 && b1 == 0x00 && allZero(b, 2, 8)) {
            return "IPv6 discard-only (100::/64)"
        }

        return null
    }

    private fun isIpv4MappedIpv6(b: ByteArray): Boolean =
        b.size == 16 &&
            allZero(b, 0, 10) &&
            (b[10].toInt() and 0xFF) == 0xFF &&
            (b[11].toInt() and 0xFF) == 0xFF

    private fun allZero(b: ByteArray, fromInclusive: Int, toExclusive: Int): Boolean {
        for (i in fromInclusive until toExclusive) {
            if (b[i].toInt() != 0) return false
        }
        return true
    }

    private fun normalizeHost(rawHost: String): String {
        val unbracketed = if (rawHost.startsWith("[") && rawHost.endsWith("]")) {
            rawHost.substring(1, rawHost.length - 1)
        } else {
            rawHost
        }
        // Strip at most one optional FQDN root dot and reject empty/double-dot/leading-dot forms.
        val lowered = unbracketed.trim().lowercase(Locale.ROOT).removeSuffix(".")
        if (lowered.isEmpty() ||
            lowered.startsWith('.') ||
            lowered.endsWith('.') ||
            lowered.contains("..")
        ) {
            return ""
        }
        return lowered
    }

    private fun isAllowedExplicitLoopbackHost(normalizedHost: String): Boolean =
        normalizedHost == "127.0.0.1" ||
            normalizedHost == "::1" ||
            normalizedHost == "0:0:0:0:0:0:0:1" ||
            normalizedHost == "localhost"

    private fun resolveEffectivePort(uri: URI, scheme: String): Int? {
        val rawPort = uri.port
        val port = if (rawPort != -1) {
            rawPort
        } else {
            when (scheme) {
                "https" -> DEFAULT_HTTPS_PORT
                "http" -> DEFAULT_HTTP_PORT
                else -> return null
            }
        }
        return port.takeIf { it in MIN_VALID_PORT..MAX_VALID_PORT }
    }

    private fun containsControlOrWhitespace(value: String): Boolean {
        for (ch in value) {
            if (ch.code <= 0x20 || ch.code == 0x7F) return true
        }
        return false
    }

    /**
     * Checks whether [host] is an ASCII DNS hostname suitable for TLS SNI
     * (RFC 6066 prohibits IP literals in the SNI extension).
     */
    internal fun isSniEligibleHostname(host: String): Boolean {
        if (host.isEmpty() || host.length > 253) return false
        if (host.contains(':')) return false // IPv6 literal
        // Reject dotted-decimal IPv4 literals (all labels purely digits).
        val labels = host.split('.')
        if (labels.all { label -> label.isNotEmpty() && label.all { it in '0'..'9' } }) {
            return false
        }
        return labels.all { label ->
            label.isNotEmpty() &&
                label.length <= 63 &&
                label.first() != '-' &&
                label.last() != '-' &&
                label.all { it in 'a'..'z' || it in 'A'..'Z' || it in '0'..'9' || it == '-' }
        }
    }
}

/**
 * [SSLSocketFactory] wrapper that pins TCP connections directly to a
 * pre-validated [pinnedAddress] (and optional [allowedAddresses] set for
 * multi-IP CDNs) while preserving TLS SNI and HTTPS certificate hostname
 * verification for [originalHost].
 *
 * This eliminates TOCTOU DNS-rebinding attacks between [SsrfGuard.validateUrl]
 * and the actual TLS handshake inside `HttpsURLConnection`.
 *
 * Android `HttpsURLConnection` usage note: Android's internal HTTP stack opens
 * a raw TCP socket before calling [createSocket]`(s, host, port, autoClose)`.
 * To guarantee zero second DNS lookup and zero TCP handshake to a rebound IP on
 * Android, callers should open the `HttpsURLConnection` against the validated
 * IP-literal URL (`https://<pinnedIp>:<port>/...` or `https://[<ipv6>]:<port>/...`),
 * set the `Host: <originalHost>` HTTP header, attach this [PinnedIpSslSocketFactory],
 * and attach [createHostnameVerifier]`(originalHost)`. When hostname URLs are
 * used across multi-IP CDNs, pass all pre-validated addresses from
 * [SsrfGuard.ValidatedTarget.resolvedAddresses] via [allowedAddresses] so any
 * pre-connected socket to an unvalidated IP is rejected before TLS handshake.
 */
class PinnedIpSslSocketFactory(
    private val delegate: SSLSocketFactory,
    val originalHost: String,
    val pinnedAddress: InetAddress,
    val allowedAddresses: Set<InetAddress> = setOf(pinnedAddress),
    val pinnedPort: Int? = null,
    private val connectTimeoutMs: Int = DEFAULT_CONNECT_TIMEOUT_MS,
    private val plainSocketSupplier: () -> Socket = { Socket() },
) : SSLSocketFactory() {

    companion object {
        const val DEFAULT_CONNECT_TIMEOUT_MS: Int = 15_000

        /**
         * Returns a [HostnameVerifier] that always verifies the peer TLS
         * certificate against [originalHost] regardless of the URL host
         * (e.g. when connecting via an IP-literal URL to avoid a second DNS
         * lookup on Android's `HttpsURLConnection`).
         */
        fun createHostnameVerifier(
            originalHost: String,
            delegate: HostnameVerifier = HttpsURLConnection.getDefaultHostnameVerifier(),
        ): HostnameVerifier {
            require(originalHost.isNotBlank()) { "originalHost must not be blank" }
            return HostnameVerifier { _, session ->
                delegate.verify(originalHost, session)
            }
        }
    }

    private val allowedAddressBytes: List<ByteArray>

    init {
        require(originalHost.isNotBlank()) { "originalHost must not be blank" }
        require(connectTimeoutMs >= 0) { "connectTimeoutMs must be non-negative" }
        if (pinnedPort != null) {
            require(pinnedPort in 1..65_535) { "pinnedPort out of valid range: $pinnedPort" }
        }
        val combined = LinkedHashSet<InetAddress>(allowedAddresses.size + 1)
        combined.add(pinnedAddress)
        combined.addAll(allowedAddresses)
        allowedAddressBytes = combined.map { it.address }
    }

    override fun getDefaultCipherSuites(): Array<String> = delegate.defaultCipherSuites

    override fun getSupportedCipherSuites(): Array<String> = delegate.supportedCipherSuites

    override fun createSocket(): Socket = PinnedConnectSSLSocket(
        delegateFactory = delegate,
        originalHost = originalHost,
        pinnedAddress = pinnedAddress,
        pinnedPort = pinnedPort,
        defaultConnectTimeoutMs = connectTimeoutMs,
        plainSocketSupplier = plainSocketSupplier,
        configureSocket = ::configureTlsSocket,
    )

    override fun createSocket(
        s: Socket,
        host: String,
        port: Int,
        autoClose: Boolean,
    ): Socket {
        val remoteAddr = s.inetAddress
        if (remoteAddr == null || !isAllowedAddress(remoteAddr)) {
            if (autoClose) {
                try {
                    s.close()
                } catch (_: IOException) {
                    // Best-effort close on rejected socket.
                }
            }
            throw SSLException(
                "Refusing TLS wrap over socket not connected to an allowed pinned IP address",
            )
        }
        if (pinnedPort != null && (port != pinnedPort || (s.port > 0 && s.port != pinnedPort))) {
            if (autoClose) {
                try {
                    s.close()
                } catch (_: IOException) {
                    // Best-effort close on rejected socket.
                }
            }
            throw SSLException(
                "Refusing TLS wrap over socket with unpinned port (expected $pinnedPort)",
            )
        }
        val wrapped = delegate.createSocket(s, originalHost, port, autoClose) as SSLSocket
        return SniLockedSSLSocket(
            delegate = configureTlsSocket(wrapped),
            configureSocket = ::configureTlsSocket,
        )
    }

    override fun createSocket(host: String, port: Int): Socket =
        connectAndWrap(port = port, localHost = null, localPort = 0)

    override fun createSocket(
        host: String,
        port: Int,
        localHost: InetAddress,
        localPort: Int,
    ): Socket = connectAndWrap(port = port, localHost = localHost, localPort = localPort)

    override fun createSocket(host: InetAddress, port: Int): Socket =
        connectAndWrap(port = port, localHost = null, localPort = 0)

    override fun createSocket(
        address: InetAddress,
        port: Int,
        localAddress: InetAddress,
        localPort: Int,
    ): Socket = connectAndWrap(port = port, localHost = localAddress, localPort = localPort)

    private fun isAllowedAddress(addr: InetAddress): Boolean {
        val raw = addr.address
        return allowedAddressBytes.any { it.contentEquals(raw) }
    }

    private fun connectAndWrap(
        port: Int,
        localHost: InetAddress?,
        localPort: Int,
    ): SSLSocket {
        if (pinnedPort != null && port != pinnedPort) {
            throw SSLException(
                "Refusing pinned TLS connection to unpinned port $port (expected $pinnedPort)",
            )
        }
        val rawSocket = plainSocketSupplier()
        try {
            if (localHost != null) {
                rawSocket.bind(InetSocketAddress(localHost, localPort))
            }
            rawSocket.connect(InetSocketAddress(pinnedAddress, port), connectTimeoutMs)
            val sslSocket = delegate.createSocket(rawSocket, originalHost, port, true) as SSLSocket
            return SniLockedSSLSocket(
                delegate = configureTlsSocket(sslSocket),
                configureSocket = ::configureTlsSocket,
            )
        } catch (t: Throwable) {
            try {
                rawSocket.close()
            } catch (_: IOException) {
                // Suppress secondary close error.
            }
            throw t
        }
    }

    internal fun configureTlsSocket(socket: SSLSocket): SSLSocket {
        val params = socket.sslParameters ?: SSLParameters()
        params.endpointIdentificationAlgorithm = "HTTPS"
        if (SsrfGuard.isSniEligibleHostname(originalHost)) {
            params.serverNames = listOf(SNIHostName(originalHost))
        } else {
            params.serverNames = emptyList()
        }
        socket.sslParameters = params
        return socket
    }

    /**
     * Unconnected [SSLSocket] returned by the 0-arg [createSocket] overload.
     * On [connect], opens the TCP connection directly to [pinnedAddress]
     * (ignoring any re-resolved host in the caller's [SocketAddress]) and
     * wraps the connected socket with [originalHost] for SNI + certificate
     * verification.
     */
    private class PinnedConnectSSLSocket(
        private val delegateFactory: SSLSocketFactory,
        private val originalHost: String,
        private val pinnedAddress: InetAddress,
        private val pinnedPort: Int?,
        private val defaultConnectTimeoutMs: Int,
        private val plainSocketSupplier: () -> Socket,
        private val configureSocket: (SSLSocket) -> SSLSocket,
    ) : SSLSocket() {

        private var active: SSLSocket = configureSocket(delegateFactory.createSocket() as SSLSocket)
        private var pendingBind: SocketAddress? = null
        private var pendingSoTimeout: Int? = null
        private var pendingTcpNoDelay: Boolean? = null
        private var pendingKeepAlive: Boolean? = null
        private var pendingSoLinger: Pair<Boolean, Int>? = null
        private var pendingSendBufferSize: Int? = null
        private var pendingReceiveBufferSize: Int? = null
        private var pendingReuseAddress: Boolean? = null
        private var pendingTrafficClass: Int? = null
        private var pendingCipherSuites: Array<String>? = null
        private var pendingProtocols: Array<String>? = null
        private var pendingSslParameters: SSLParameters? = null
        private var pendingUseClientMode: Boolean? = null
        private var pendingNeedClientAuth: Boolean? = null
        private var pendingWantClientAuth: Boolean? = null
        private var pendingEnableSessionCreation: Boolean? = null
        private val pendingListeners = mutableListOf<HandshakeCompletedListener>()
        private var pinnedConnected: Boolean = false

        override fun bind(bindpoint: SocketAddress?) {
            if (pinnedConnected) {
                active.bind(bindpoint)
            } else {
                pendingBind = bindpoint
            }
        }

        override fun connect(endpoint: SocketAddress) {
            connect(endpoint, defaultConnectTimeoutMs)
        }

        override fun connect(endpoint: SocketAddress, timeout: Int) {
            if (pinnedConnected) {
                throw SocketException("Socket is already connected")
            }
            val inetEndpoint = endpoint as? InetSocketAddress
                ?: throw IOException("Unsupported SocketAddress for pinned TLS socket: $endpoint")
            val targetPort = inetEndpoint.port
            if (pinnedPort != null && targetPort != pinnedPort) {
                throw SSLException(
                    "Refusing pinned TLS connection to unpinned port $targetPort (expected $pinnedPort)",
                )
            }
            val effectiveTimeout = if (timeout > 0) timeout else defaultConnectTimeoutMs
            val rawSocket = plainSocketSupplier()
            try {
                pendingReuseAddress?.let { rawSocket.reuseAddress = it }
                pendingBind?.let { rawSocket.bind(it) }
                pendingSoTimeout?.let { rawSocket.soTimeout = it }
                pendingTcpNoDelay?.let { rawSocket.tcpNoDelay = it }
                pendingKeepAlive?.let { rawSocket.keepAlive = it }
                pendingSoLinger?.let { (on, linger) -> rawSocket.setSoLinger(on, linger) }
                pendingSendBufferSize?.let { rawSocket.sendBufferSize = it }
                pendingReceiveBufferSize?.let { rawSocket.receiveBufferSize = it }
                pendingTrafficClass?.let { rawSocket.trafficClass = it }
                rawSocket.connect(InetSocketAddress(pinnedAddress, targetPort), effectiveTimeout)
                val wrapped = delegateFactory.createSocket(
                    rawSocket,
                    originalHost,
                    targetPort,
                    true,
                ) as SSLSocket
                pendingSoTimeout?.let { wrapped.soTimeout = it }
                pendingTcpNoDelay?.let { wrapped.tcpNoDelay = it }
                pendingKeepAlive?.let { wrapped.keepAlive = it }
                pendingSoLinger?.let { (on, linger) -> wrapped.setSoLinger(on, linger) }
                pendingSendBufferSize?.let { wrapped.sendBufferSize = it }
                pendingReceiveBufferSize?.let { wrapped.receiveBufferSize = it }
                pendingReuseAddress?.let { wrapped.reuseAddress = it }
                pendingTrafficClass?.let { wrapped.trafficClass = it }
                pendingCipherSuites?.let { wrapped.enabledCipherSuites = it }
                pendingProtocols?.let { wrapped.enabledProtocols = it }
                pendingSslParameters?.let { wrapped.sslParameters = it }
                pendingUseClientMode?.let { wrapped.useClientMode = it }
                pendingNeedClientAuth?.let { wrapped.needClientAuth = it }
                pendingWantClientAuth?.let { wrapped.wantClientAuth = it }
                pendingEnableSessionCreation?.let { wrapped.enableSessionCreation = it }
                for (listener in pendingListeners) {
                    wrapped.addHandshakeCompletedListener(listener)
                }
                configureSocket(wrapped)
                val previous = active
                active = wrapped
                pinnedConnected = true
                try {
                    previous.close()
                } catch (_: IOException) {
                    // Ignore close error on replaced unconnected placeholder.
                }
            } catch (t: Throwable) {
                try {
                    rawSocket.close()
                } catch (_: IOException) {
                    // Suppress secondary close error.
                }
                throw t
            }
        }

        override fun setSoTimeout(timeout: Int) {
            pendingSoTimeout = timeout
            active.soTimeout = timeout
        }

        override fun getSoTimeout(): Int = active.soTimeout

        override fun setTcpNoDelay(on: Boolean) {
            pendingTcpNoDelay = on
            active.tcpNoDelay = on
        }

        override fun getTcpNoDelay(): Boolean = active.tcpNoDelay

        override fun setKeepAlive(on: Boolean) {
            pendingKeepAlive = on
            active.keepAlive = on
        }

        override fun getKeepAlive(): Boolean = active.keepAlive

        override fun setSoLinger(on: Boolean, linger: Int) {
            pendingSoLinger = on to linger
            active.setSoLinger(on, linger)
        }

        override fun getSoLinger(): Int = active.soLinger

        override fun setSendBufferSize(size: Int) {
            pendingSendBufferSize = size
            active.sendBufferSize = size
        }

        override fun getSendBufferSize(): Int = active.sendBufferSize

        override fun setReceiveBufferSize(size: Int) {
            pendingReceiveBufferSize = size
            active.receiveBufferSize = size
        }

        override fun getReceiveBufferSize(): Int = active.receiveBufferSize

        override fun setReuseAddress(on: Boolean) {
            pendingReuseAddress = on
            active.reuseAddress = on
        }

        override fun getReuseAddress(): Boolean = active.reuseAddress

        override fun setTrafficClass(tc: Int) {
            pendingTrafficClass = tc
            active.trafficClass = tc
        }

        override fun getTrafficClass(): Int = active.trafficClass

        override fun shutdownInput() = active.shutdownInput()
        override fun shutdownOutput() = active.shutdownOutput()
        override fun isInputShutdown(): Boolean = active.isInputShutdown
        override fun isOutputShutdown(): Boolean = active.isOutputShutdown

        override fun getInputStream() = active.inputStream
        override fun getOutputStream() = active.outputStream
        override fun getInetAddress(): InetAddress? = active.inetAddress
        override fun getLocalAddress(): InetAddress = active.localAddress
        override fun getPort(): Int = active.port
        override fun getLocalPort(): Int = active.localPort
        override fun getRemoteSocketAddress(): SocketAddress? = active.remoteSocketAddress
        override fun getLocalSocketAddress(): SocketAddress? = active.localSocketAddress
        override fun isConnected(): Boolean = active.isConnected
        override fun isBound(): Boolean = active.isBound
        override fun isClosed(): Boolean = active.isClosed
        override fun close() = active.close()

        override fun getSupportedCipherSuites(): Array<String> = active.supportedCipherSuites
        override fun getEnabledCipherSuites(): Array<String> = active.enabledCipherSuites
        override fun setEnabledCipherSuites(suites: Array<String>) {
            pendingCipherSuites = suites
            active.enabledCipherSuites = suites
        }

        override fun getSupportedProtocols(): Array<String> = active.supportedProtocols
        override fun getEnabledProtocols(): Array<String> = active.enabledProtocols
        override fun setEnabledProtocols(protocols: Array<String>) {
            pendingProtocols = protocols
            active.enabledProtocols = protocols
        }

        override fun getSSLParameters(): SSLParameters = active.sslParameters
        override fun setSSLParameters(params: SSLParameters) {
            pendingSslParameters = params
            active.sslParameters = params
            configureSocket(active)
        }

        override fun getSession(): SSLSession = active.session
        override fun getHandshakeSession(): SSLSession? = active.handshakeSession
        @RequiresApi(29)
        override fun getApplicationProtocol(): String? = active.applicationProtocol
        @RequiresApi(29)
        override fun getHandshakeApplicationProtocol(): String? = active.handshakeApplicationProtocol

        override fun addHandshakeCompletedListener(listener: HandshakeCompletedListener) {
            pendingListeners += listener
            active.addHandshakeCompletedListener(listener)
        }

        override fun removeHandshakeCompletedListener(listener: HandshakeCompletedListener) {
            pendingListeners -= listener
            active.removeHandshakeCompletedListener(listener)
        }

        override fun startHandshake() {
            configureSocket(active)
            active.startHandshake()
        }
        override fun setUseClientMode(mode: Boolean) {
            pendingUseClientMode = mode
            active.useClientMode = mode
        }

        override fun getUseClientMode(): Boolean = active.useClientMode
        override fun setNeedClientAuth(need: Boolean) {
            pendingNeedClientAuth = need
            active.needClientAuth = need
        }

        override fun getNeedClientAuth(): Boolean = active.needClientAuth
        override fun setWantClientAuth(want: Boolean) {
            pendingWantClientAuth = want
            active.wantClientAuth = want
        }

        override fun getWantClientAuth(): Boolean = active.wantClientAuth
        override fun setEnableSessionCreation(flag: Boolean) {
            pendingEnableSessionCreation = flag
            active.enableSessionCreation = flag
        }

        override fun getEnableSessionCreation(): Boolean = active.enableSessionCreation
    }

    /**
     * Delegating [SSLSocket] wrapper that shields the underlying platform
     * [SSLSocket] (e.g., Android Conscrypt `OpenSSLSocketImpl`) from
     * `com.android.okhttp` reflective `setHostname("<pinnedIp>")` calls when
     * `HttpsURLConnection` is opened against an IP-literal URL, and re-pins
     * [SSLParameters] SNI + HTTPS endpoint identification before every
     * handshake.
     */
    private class SniLockedSSLSocket(
        private val delegate: SSLSocket,
        private val configureSocket: (SSLSocket) -> SSLSocket,
    ) : SSLSocket() {

        override fun bind(bindpoint: SocketAddress?) = delegate.bind(bindpoint)
        override fun connect(endpoint: SocketAddress) = delegate.connect(endpoint)
        override fun connect(endpoint: SocketAddress, timeout: Int) = delegate.connect(endpoint, timeout)

        override fun setSoTimeout(timeout: Int) {
            delegate.soTimeout = timeout
        }

        override fun getSoTimeout(): Int = delegate.soTimeout

        override fun setTcpNoDelay(on: Boolean) {
            delegate.tcpNoDelay = on
        }

        override fun getTcpNoDelay(): Boolean = delegate.tcpNoDelay

        override fun setKeepAlive(on: Boolean) {
            delegate.keepAlive = on
        }

        override fun getKeepAlive(): Boolean = delegate.keepAlive

        override fun setSoLinger(on: Boolean, linger: Int) = delegate.setSoLinger(on, linger)
        override fun getSoLinger(): Int = delegate.soLinger

        override fun setSendBufferSize(size: Int) {
            delegate.sendBufferSize = size
        }

        override fun getSendBufferSize(): Int = delegate.sendBufferSize

        override fun setReceiveBufferSize(size: Int) {
            delegate.receiveBufferSize = size
        }

        override fun getReceiveBufferSize(): Int = delegate.receiveBufferSize

        override fun setReuseAddress(on: Boolean) {
            delegate.reuseAddress = on
        }

        override fun getReuseAddress(): Boolean = delegate.reuseAddress

        override fun setTrafficClass(tc: Int) {
            delegate.trafficClass = tc
        }

        override fun getTrafficClass(): Int = delegate.trafficClass

        override fun setOOBInline(on: Boolean) {
            delegate.oobInline = on
        }

        override fun getOOBInline(): Boolean = delegate.oobInline
        override fun sendUrgentData(data: Int) = delegate.sendUrgentData(data)

        override fun shutdownInput() = delegate.shutdownInput()
        override fun shutdownOutput() = delegate.shutdownOutput()
        override fun isInputShutdown(): Boolean = delegate.isInputShutdown
        override fun isOutputShutdown(): Boolean = delegate.isOutputShutdown

        override fun getInputStream() = delegate.inputStream
        override fun getOutputStream() = delegate.outputStream
        override fun getInetAddress(): InetAddress? = delegate.inetAddress
        override fun getLocalAddress(): InetAddress = delegate.localAddress
        override fun getPort(): Int = delegate.port
        override fun getLocalPort(): Int = delegate.localPort
        override fun getRemoteSocketAddress(): SocketAddress? = delegate.remoteSocketAddress
        override fun getLocalSocketAddress(): SocketAddress? = delegate.localSocketAddress
        override fun getChannel() = delegate.channel
        override fun isConnected(): Boolean = delegate.isConnected
        override fun isBound(): Boolean = delegate.isBound
        override fun isClosed(): Boolean = delegate.isClosed
        override fun close() = delegate.close()

        override fun getSupportedCipherSuites(): Array<String> = delegate.supportedCipherSuites
        override fun getEnabledCipherSuites(): Array<String> = delegate.enabledCipherSuites
        override fun setEnabledCipherSuites(suites: Array<String>) {
            delegate.enabledCipherSuites = suites
        }

        override fun getSupportedProtocols(): Array<String> = delegate.supportedProtocols
        override fun getEnabledProtocols(): Array<String> = delegate.enabledProtocols
        override fun setEnabledProtocols(protocols: Array<String>) {
            delegate.enabledProtocols = protocols
        }

        override fun getSSLParameters(): SSLParameters = delegate.sslParameters
        override fun setSSLParameters(params: SSLParameters) {
            delegate.sslParameters = params
            configureSocket(delegate)
        }

        override fun getSession(): SSLSession = delegate.session
        override fun getHandshakeSession(): SSLSession? = delegate.handshakeSession
        @RequiresApi(29)
        override fun getApplicationProtocol(): String? = delegate.applicationProtocol
        @RequiresApi(29)
        override fun getHandshakeApplicationProtocol(): String? = delegate.handshakeApplicationProtocol

        override fun addHandshakeCompletedListener(listener: HandshakeCompletedListener) =
            delegate.addHandshakeCompletedListener(listener)

        override fun removeHandshakeCompletedListener(listener: HandshakeCompletedListener) =
            delegate.removeHandshakeCompletedListener(listener)

        override fun startHandshake() {
            configureSocket(delegate)
            delegate.startHandshake()
        }

        override fun setUseClientMode(mode: Boolean) {
            delegate.useClientMode = mode
        }

        override fun getUseClientMode(): Boolean = delegate.useClientMode

        override fun setNeedClientAuth(need: Boolean) {
            delegate.needClientAuth = need
        }

        override fun getNeedClientAuth(): Boolean = delegate.needClientAuth

        override fun setWantClientAuth(want: Boolean) {
            delegate.wantClientAuth = want
        }

        override fun getWantClientAuth(): Boolean = delegate.wantClientAuth

        override fun setEnableSessionCreation(flag: Boolean) {
            delegate.enableSessionCreation = flag
        }

        override fun getEnableSessionCreation(): Boolean = delegate.enableSessionCreation
    }
}
