package com.mobiinfer.demo.tools

import com.mobiinfer.demo.tools.SsrfGuard.DnsResolver
import com.mobiinfer.demo.tools.SsrfGuard.Policy
import com.mobiinfer.demo.tools.SsrfGuard.RejectionCode
import com.mobiinfer.demo.tools.SsrfGuard.ValidationResult
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.Socket
import java.net.SocketAddress
import java.net.SocketException
import java.net.URI
import java.net.UnknownHostException
import javax.net.ssl.HandshakeCompletedListener
import javax.net.ssl.HostnameVerifier
import javax.net.ssl.SNIHostName
import javax.net.ssl.SSLException
import javax.net.ssl.SSLParameters
import javax.net.ssl.SSLSession
import javax.net.ssl.SSLSocket
import javax.net.ssl.SSLSocketFactory
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class SsrfGuardTest {

    private fun ipv4(a: Int, b: Int, c: Int, d: Int): InetAddress =
        InetAddress.getByAddress(byteArrayOf(a.toByte(), b.toByte(), c.toByte(), d.toByte()))

    private fun ipv4Text(a: Int, b: Int, c: Int, d: Int): String =
        listOf(a, b, c, d).joinToString(".")

    private fun ipv6Bytes(vararg words: Int): ByteArray {
        require(words.size == 8)
        val out = ByteArray(16)
        for (i in 0 until 8) {
            out[i * 2] = ((words[i] ushr 8) and 0xFF).toByte()
            out[i * 2 + 1] = (words[i] and 0xFF).toByte()
        }
        return out
    }

    private fun ipv6WithEmbeddedIpv4(prefixWords: IntArray, a: Int, b: Int, c: Int, d: Int): ByteArray {
        require(prefixWords.size == 6)
        val out = ByteArray(16)
        for (i in 0 until 6) {
            out[i * 2] = ((prefixWords[i] ushr 8) and 0xFF).toByte()
            out[i * 2 + 1] = (prefixWords[i] and 0xFF).toByte()
        }
        out[12] = a.toByte()
        out[13] = b.toByte()
        out[14] = c.toByte()
        out[15] = d.toByte()
        return out
    }

    private fun ipv6Addr(vararg words: Int): InetAddress =
        InetAddress.getByAddress(ipv6Bytes(*words))

    @Test
    fun vpnFakeIpAllowedStrictlyForTrustedSearchHostsWhilePrivateAndUntrustedRemainBlocked() {
        val fakeIpv4 = ipv4(198, 18, 0, 42)
        val fakeIpv6 = ipv6Addr(0xFC00, 0, 0, 0, 0, 0, 0, 1)
        val vpnPolicy = Policy.remote(allowVpnFakeIpForTrustedHosts = true)

        val dns = fakeDns(
            "search.parallel.ai" to listOf(fakeIpv4),
            "mcp.exa.ai" to listOf(fakeIpv6),
            "evil.example.com" to listOf(fakeIpv4),
            "evil6.example.com" to listOf(fakeIpv6),
        )

        // 1. Default policy (VPN fake-IP OFF) STILL blocks 198.18/15 and fc00::/7 even for trusted hosts.
        assertRejected(
            SsrfGuard.validateUrl("https://search.parallel.ai/mcp", Policy.remote(), dns),
            RejectionCode.UNSAFE_IP_ADDRESS,
        )
        assertRejected(
            SsrfGuard.validateUrl("https://mcp.exa.ai/mcp", Policy.remote(), dns),
            RejectionCode.UNSAFE_IP_ADDRESS,
        )

        // 2. VPN policy ALLOWS 198.18/15 and fc00::/7 for hardcoded trusted search hosts.
        val parallelOk = SsrfGuard.validateUrl("https://search.parallel.ai/mcp", vpnPolicy, dns)
        assertTrue("Expected trusted search host with 198.18/15 allowed under VPN, got $parallelOk", parallelOk is ValidationResult.Allowed)
        val exaOk = SsrfGuard.validateUrl("https://mcp.exa.ai/mcp", vpnPolicy, dns)
        assertTrue("Expected trusted search host with fc00::/7 allowed under VPN, got $exaOk", exaOk is ValidationResult.Allowed)
        val keenableDns = fakeDns("api.keenable.ai" to listOf(fakeIpv4))
        val keenableOk = SsrfGuard.validateUrl("https://api.keenable.ai/v1/search", vpnPolicy, keenableDns)
        assertTrue("Expected api.keenable.ai allowed under VPN, got $keenableOk", keenableOk is ValidationResult.Allowed)
        assertNotNull(SsrfGuard.validateTrustedProxyUrl("https://api.keenable.ai/v1/search"))

        // 3. Untrusted hosts remain strictly blocked even under VPN policy (and even if injected into trustedVpnFakeIpHosts).
        val tamperedPolicy = vpnPolicy.copy(trustedVpnFakeIpHosts = vpnPolicy.trustedVpnFakeIpHosts + "evil.example.com")
        assertRejected(
            SsrfGuard.validateUrl("https://evil.example.com/secret", tamperedPolicy, dns),
            RejectionCode.UNSAFE_IP_ADDRESS,
        )
        assertRejected(
            SsrfGuard.validateUrl("https://evil6.example.com/secret", vpnPolicy, dns),
            RejectionCode.UNSAFE_IP_ADDRESS,
        )

        // 4. Private/loopback/metadata/link-local IPs remain 100% blocked even for trusted hosts under VPN!
        val dangerousIps = listOf(
            ipv4(127, 0, 0, 1),
            ipv4(10, 0, 0, 1),
            ipv4(172, 16, 0, 1),
            ipv4(192, 168, 1, 1),
            ipv4(169, 254, 169, 254),
            ipv6Addr(0, 0, 0, 0, 0, 0, 0, 1),
            ipv6Addr(0xFE80, 0, 0, 0, 0, 0, 0, 1),
        )
        for (badIp in dangerousIps) {
            val poisonDns = fakeDns("search.parallel.ai" to listOf(badIp))
            assertRejected(
                SsrfGuard.validateUrl("https://search.parallel.ai/mcp", vpnPolicy, poisonDns),
                RejectionCode.UNSAFE_IP_ADDRESS,
            )
        }
    }

    @Test
    fun validateTrustedProxyUrlAcceptsOnlyHttps443HardcodedSearchHosts() {
        assertNotNull(SsrfGuard.validateTrustedProxyUrl("https://search.parallel.ai/mcp"))
        assertNotNull(SsrfGuard.validateTrustedProxyUrl("https://mcp.exa.ai/mcp"))
        assertNotNull(SsrfGuard.validateTrustedProxyUrl("https://agent.tinyfish.ai/mcp"))
        assertNotNull(SsrfGuard.validateTrustedProxyUrl("https://api.deepseek.com/v1/tools/search"))
        assertNotNull(SsrfGuard.validateTrustedProxyUrl("https://api.tavily.com/search"))
        assertNotNull(SsrfGuard.validateTrustedProxyUrl("https://api.search.brave.com/res/v1/web/search"))

        assertNull(SsrfGuard.validateTrustedProxyUrl("http://search.parallel.ai/mcp"))
        assertNull(SsrfGuard.validateTrustedProxyUrl("https://search.parallel.ai:8443/mcp"))
        assertNull(SsrfGuard.validateTrustedProxyUrl("https://user:pass@search.parallel.ai/mcp"))
        assertNull(SsrfGuard.validateTrustedProxyUrl("https://evil.example.com/mcp"))
        assertNull(SsrfGuard.validateTrustedProxyUrl("https://127.0.0.1/mcp"))
        assertNull(
            SsrfGuard.validateTrustedProxyUrl(
                "https://search.parallel.ai/mcp",
                Policy.explicitLoopback(),
            )
        )
    }

    private fun fakeDns(vararg entries: Pair<String, List<InetAddress>>): DnsResolver {
        val map = entries.toMap()
        return DnsResolver { host ->
            map[host] ?: throw UnknownHostException("Unmapped test host: $host")
        }
    }

    private fun assertRejected(
        result: ValidationResult,
        expectedCode: RejectionCode,
        context: String = "",
    ) {
        when (result) {
            is ValidationResult.Allowed ->
                fail("Expected rejection $expectedCode ($context), but allowed: ${result.target}")
            is ValidationResult.Rejected ->
                assertEquals("Wrong rejection code ($context): ${result.reason}", expectedCode, result.code)
        }
    }

    private fun assertAllowed(result: ValidationResult, context: String = ""): SsrfGuard.ValidatedTarget =
        when (result) {
            is ValidationResult.Allowed -> result.target
            is ValidationResult.Rejected ->
                fail("Expected allowed ($context), but rejected with ${result.code}: ${result.reason}") as Nothing
        }

    // -------------------------------------------------------------------------
    // Remote mode: scheme, userinfo, authority, and port validation
    // -------------------------------------------------------------------------

    @Test
    fun remoteMode_allowsPublicHttpsAndBlocksNonHttpsSchemes() {
        val publicIp = ipv4(93, 184, 216, 34)
        val dns = fakeDns("example.com" to listOf(publicIp))

        val target = assertAllowed(SsrfGuard.validateUrl("https://example.com/docs?q=1", dnsResolver = dns))
        assertEquals("https", target.scheme)
        assertEquals("example.com", target.host)
        assertEquals(443, target.port)
        assertArrayEquals(publicIp.address, target.pinnedAddress.address)

        assertAllowed(SsrfGuard.validateUrl("HTTPS://EXAMPLE.COM:443/path", dnsResolver = dns))

        for (badSchemeUrl in listOf(
            "http://example.com/",
            "file:///etc/passwd",
            "ftp://example.com/file",
            "gopher://example.com:70/1",
            "data:text/plain;base64,SGVsbG8=",
            "javascript:alert(1)",
            "//example.com/no-scheme",
        )) {
            assertRejected(
                SsrfGuard.validateUrl(badSchemeUrl, dnsResolver = dns),
                RejectionCode.DISALLOWED_SCHEME,
                badSchemeUrl,
            )
        }
    }

    @Test
    fun remoteMode_rejectsEmbeddedUserinfoAndMalformedAuthorities() {
        val dns = fakeDns("example.com" to listOf(ipv4(93, 184, 216, 34)))

        for (userinfoUrl in listOf(
            "https://user:pass@example.com/",
            "https://user@example.com/",
            "https://@example.com/",
            "https://example.com:443@example.com/",
        )) {
            assertRejected(
                SsrfGuard.validateUrl(userinfoUrl, dnsResolver = dns),
                RejectionCode.EMBEDDED_USERINFO,
                userinfoUrl,
            )
        }

        for (malformed in listOf(
            "",
            "   ",
            "https://example.com/path with spaces",
            "https://example.com/\nheader-inject",
            "https://example.com\\@127.0.0.1/",
            "https://[fe80::1%25eth0]/",
        )) {
            assertRejected(
                SsrfGuard.validateUrl(malformed, dnsResolver = dns),
                RejectionCode.MALFORMED_URL,
                malformed,
            )
        }
    }

    @Test
    fun remoteMode_enforcesPortAllowlist() {
        val dns = fakeDns("example.com" to listOf(ipv4(93, 184, 216, 34)))

        assertRejected(SsrfGuard.validateUrl("https://example.com:8443/", dnsResolver = dns), RejectionCode.DISALLOWED_PORT)
        assertRejected(SsrfGuard.validateUrl("https://example.com:80/", dnsResolver = dns), RejectionCode.DISALLOWED_PORT)
        assertRejected(SsrfGuard.validateUrl("https://example.com:8080/", dnsResolver = dns), RejectionCode.DISALLOWED_PORT)
        assertRejected(SsrfGuard.validateUrl("https://example.com:0/", dnsResolver = dns), RejectionCode.DISALLOWED_PORT)
        assertRejected(SsrfGuard.validateUrl("https://example.com:65536/", dnsResolver = dns), RejectionCode.DISALLOWED_PORT)

        // Negative and overflowing ports must never silently fall back to default 443.
        for (badPortUrl in listOf(
            "https://example.com:-1/",
            "https://example.com:99999999999/",
        )) {
            assertTrue(
                "Expected rejection for $badPortUrl",
                SsrfGuard.validateUrl(badPortUrl, dnsResolver = dns) is ValidationResult.Rejected,
            )
        }

        // Single optional FQDN root dot allowed; double trailing dot / empty label rejected.
        assertAllowed(SsrfGuard.validateUrl("https://example.com./path", dnsResolver = dns))
        assertRejected(SsrfGuard.validateUrl("https://example.com../path", dnsResolver = dns), RejectionCode.DISALLOWED_HOST)
        assertRejected(SsrfGuard.validateUrl("https://a..b.example/", dnsResolver = dns), RejectionCode.DISALLOWED_HOST)

        val customPolicy = Policy.remote(allowedPorts = setOf(443, 8443))
        val target = assertAllowed(SsrfGuard.validateUrl("https://example.com:8443/api", customPolicy, dns))
        assertEquals(8443, target.port)
        assertRejected(SsrfGuard.validateUrl("https://example.com:9443/api", customPolicy, dns), RejectionCode.DISALLOWED_PORT)
    }

    // -------------------------------------------------------------------------
    // Exhaustive IPv4 CIDR checks
    // -------------------------------------------------------------------------

    @Test
    fun ipv4Ranges_blocksAllNonGlobalRangesAndAllowsAdjacentPublicIps() {
        val blockedIpv4 = listOf(
            "unspecified-start" to ipv4(0, 0, 0, 0),
            "unspecified-end" to ipv4(0, 255, 255, 255),
            "rfc1918-10-start" to ipv4(10, 0, 0, 1),
            "rfc1918-10-end" to ipv4(10, 255, 255, 254),
            "cgnat-start" to ipv4(100, 64, 0, 1),
            "cgnat-end" to ipv4(100, 127, 255, 254),
            "loopback-1" to ipv4(127, 0, 0, 1),
            "loopback-other" to ipv4(127, 255, 255, 254),
            "link-local-start" to ipv4(169, 254, 0, 1),
            "cloud-metadata" to ipv4(169, 254, 169, 254),
            "rfc1918-172-start" to ipv4(172, 16, 0, 1),
            "rfc1918-172-end" to ipv4(172, 31, 255, 254),
            "ietf-192-0-0" to ipv4(192, 0, 0, 1),
            "test-net-1" to ipv4(192, 0, 2, 1),
            "deprecated-6to4-relay" to ipv4(192, 88, 99, 1),
            "rfc1918-192-168-start" to ipv4(192, 168, 0, 1),
            "rfc1918-192-168-end" to ipv4(192, 168, 255, 254),
            "benchmark-198-18" to ipv4(198, 18, 0, 1),
            "benchmark-198-19" to ipv4(198, 19, 255, 254),
            "test-net-2" to ipv4(198, 51, 100, 42),
            "test-net-3" to ipv4(203, 0, 113, 9),
            "multicast-start" to ipv4(224, 0, 0, 1),
            "multicast-end" to ipv4(239, 255, 255, 255),
            "reserved-start" to ipv4(240, 0, 0, 1),
            "broadcast" to ipv4(255, 255, 255, 255),
        )
        for ((label, addr) in blockedIpv4) {
            assertFalse("Expected blocked IPv4 ($label)", SsrfGuard.isGlobalPublicAddress(addr))
            val dns = fakeDns("target.example" to listOf(addr))
            assertRejected(
                SsrfGuard.validateUrl("https://target.example/", dnsResolver = dns),
                RejectionCode.UNSAFE_IP_ADDRESS,
                label,
            )
        }

        val allowedIpv4 = listOf(
            "cloudflare" to ipv4(1, 1, 1, 1),
            "google-dns" to ipv4(8, 8, 8, 8),
            "example-com" to ipv4(93, 184, 216, 34),
            "below-cgnat" to ipv4(100, 63, 255, 254),
            "above-cgnat" to ipv4(100, 128, 0, 1),
            "below-172-16" to ipv4(172, 15, 255, 254),
            "above-172-31" to ipv4(172, 32, 0, 1),
            "below-benchmark" to ipv4(198, 17, 255, 254),
            "above-benchmark" to ipv4(198, 20, 0, 1),
            "fastly" to ipv4(151, 101, 1, 69),
        )
        for ((label, addr) in allowedIpv4) {
            assertTrue("Expected allowed public IPv4 ($label)", SsrfGuard.isGlobalPublicAddress(addr))
            val dns = fakeDns("public.example" to listOf(addr))
            assertAllowed(SsrfGuard.validateUrl("https://public.example/", dnsResolver = dns), label)
        }
    }

    // -------------------------------------------------------------------------
    // Exhaustive IPv6, IPv4-mapped, and NAT64 checks
    // -------------------------------------------------------------------------

    @Test
    fun ipv6Ranges_blocksNonGlobalAndRecursivelyValidatesMappedAndNat64() {
        val blockedIpv6Bytes = listOf(
            "unspecified" to ipv6Bytes(0, 0, 0, 0, 0, 0, 0, 0),
            "loopback" to ipv6Bytes(0, 0, 0, 0, 0, 0, 0, 1),
            "ula-fc00" to ipv6Bytes(0xFC00, 0, 0, 0, 0, 0, 0, 1),
            "ula-fd00" to ipv6Bytes(0xFD12, 0x3456, 0, 0, 0, 0, 0, 1),
            "link-local-fe80" to ipv6Bytes(0xFE80, 0, 0, 0, 0, 0, 0, 1),
            "link-local-febf" to ipv6Bytes(0xFEBF, 0xFFFF, 0, 0, 0, 0, 0, 1),
            "site-local-fec0" to ipv6Bytes(0xFEC0, 0, 0, 0, 0, 0, 0, 1),
            "multicast-ff02" to ipv6Bytes(0xFF02, 0, 0, 0, 0, 0, 0, 1),
            "doc-2001-db8" to ipv6Bytes(0x2001, 0x0DB8, 0, 0, 0, 0, 0, 1),
            "doc-3fff-start" to ipv6Bytes(0x3FFF, 0x0000, 0, 0, 0, 0, 0, 1),
            "doc-3fff-end" to ipv6Bytes(0x3FFF, 0x0FFF, 0xFFFF, 0, 0, 0, 0, 1),
            "benchmark-2001-2" to ipv6Bytes(0x2001, 0x0002, 0x0000, 0x0001, 0, 0, 0, 1),
            "discard-100" to ipv6Bytes(0x0100, 0, 0, 0, 0, 0, 0, 1),
            "teredo-2001-0" to ipv6Bytes(0x2001, 0x0000, 0x4136, 0xE378, 0, 0, 0, 1),
            // Deprecated IPv4-compatible ::/96
            "deprecated-ipv4-compat" to ipv6WithEmbeddedIpv4(intArrayOf(0, 0, 0, 0, 0, 0), 93, 184, 216, 34),
            // IPv4-translated RFC 2765 (::ffff:0:0:0/96) embedding unsafe IPv4
            "translated-loopback" to ipv6WithEmbeddedIpv4(intArrayOf(0, 0, 0, 0, 0xFFFF, 0), 127, 0, 0, 1),
            "translated-metadata" to ipv6WithEmbeddedIpv4(intArrayOf(0, 0, 0, 0, 0xFFFF, 0), 169, 254, 169, 254),
            // 6to4 (2002::/16) embedding unsafe IPv4 in words 1..2
            "6to4-loopback" to ipv6Bytes(0x2002, 0x7F00, 0x0001, 0, 0, 0, 0, 1),
            "6to4-rfc1918" to ipv6Bytes(0x2002, 0x0A00, 0x0001, 0, 0, 0, 0, 1),
            // IPv4-mapped IPv6 (::ffff:0:0/96) embedding unsafe IPv4
            "mapped-loopback" to ipv6WithEmbeddedIpv4(intArrayOf(0, 0, 0, 0, 0, 0xFFFF), 127, 0, 0, 1),
            "mapped-rfc1918-10" to ipv6WithEmbeddedIpv4(intArrayOf(0, 0, 0, 0, 0, 0xFFFF), 10, 0, 0, 5),
            "mapped-metadata" to ipv6WithEmbeddedIpv4(intArrayOf(0, 0, 0, 0, 0, 0xFFFF), 169, 254, 169, 254),
            "mapped-cgnat" to ipv6WithEmbeddedIpv4(intArrayOf(0, 0, 0, 0, 0, 0xFFFF), 100, 64, 1, 1),
            // NAT64 well-known (64:ff9b::/96) embedding unsafe IPv4
            "nat64-wk-loopback" to ipv6WithEmbeddedIpv4(intArrayOf(0x0064, 0xFF9B, 0, 0, 0, 0), 127, 0, 0, 1),
            "nat64-wk-metadata" to ipv6WithEmbeddedIpv4(intArrayOf(0x0064, 0xFF9B, 0, 0, 0, 0), 169, 254, 169, 254),
            "nat64-wk-rfc1918" to ipv6WithEmbeddedIpv4(intArrayOf(0x0064, 0xFF9B, 0, 0, 0, 0), 192, 168, 1, 1),
            // NAT64 local-use (64:ff9b:1::/48) embedding unsafe IPv4 or ambiguous sub-prefix
            "nat64-local-loopback" to ipv6WithEmbeddedIpv4(intArrayOf(0x0064, 0xFF9B, 0x0001, 0, 0, 0), 127, 0, 0, 1),
            "nat64-local-rfc1918" to ipv6WithEmbeddedIpv4(intArrayOf(0x0064, 0xFF9B, 0x0001, 0, 0, 0), 172, 16, 0, 9),
            "nat64-local-ambiguous" to ipv6Bytes(0x0064, 0xFF9B, 0x0001, 0xCAFE, 0, 0, 0, 1),
        )
        for ((label, rawBytes) in blockedIpv6Bytes) {
            assertNotNull("Expected blocked 16-byte IPv6 ($label)", SsrfGuard.classifyUnsafeIpBytes(rawBytes))
            val addr = InetAddress.getByAddress(rawBytes)
            assertFalse("Expected blocked InetAddress ($label)", SsrfGuard.isGlobalPublicAddress(addr))
            val dns = fakeDns("v6.example" to listOf(addr))
            assertRejected(
                SsrfGuard.validateUrl("https://v6.example/", dnsResolver = dns),
                RejectionCode.UNSAFE_IP_ADDRESS,
                label,
            )
        }

        // Public global IPv6 and mapped/NAT64/6to4/translated wrapping global public IPv4 must be allowed.
        val allowedIpv6Bytes = listOf(
            "example-com-v6" to ipv6Bytes(0x2606, 0x2800, 0x0220, 0x0001, 0x0248, 0x1893, 0x25C8, 0x1946),
            "above-doc-3fff" to ipv6Bytes(0x3FFF, 0x1000, 0, 0, 0, 0, 0, 1),
            "above-benchmark-2001-2" to ipv6Bytes(0x2001, 0x0002, 0x0001, 0, 0, 0, 0, 1),
            "6to4-public-v4" to ipv6Bytes(0x2002, 0x5DB8, 0xD822, 0, 0, 0, 0, 1),
            "translated-public-v4" to ipv6WithEmbeddedIpv4(intArrayOf(0, 0, 0, 0, 0xFFFF, 0), 93, 184, 216, 34),
            "mapped-public-v4" to ipv6WithEmbeddedIpv4(intArrayOf(0, 0, 0, 0, 0, 0xFFFF), 93, 184, 216, 34),
            "nat64-wk-public-v4" to ipv6WithEmbeddedIpv4(intArrayOf(0x0064, 0xFF9B, 0, 0, 0, 0), 93, 184, 216, 34),
            "nat64-local-public-v4" to ipv6WithEmbeddedIpv4(intArrayOf(0x0064, 0xFF9B, 0x0001, 0, 0, 0), 93, 184, 216, 34),
        )
        for ((label, rawBytes) in allowedIpv6Bytes) {
            assertNull("Expected allowed 16-byte IPv6 ($label)", SsrfGuard.classifyUnsafeIpBytes(rawBytes))
            val addr = InetAddress.getByAddress(rawBytes)
            assertTrue("Expected allowed InetAddress ($label)", SsrfGuard.isGlobalPublicAddress(addr))
            val dns = fakeDns("v6pub.example" to listOf(addr))
            assertAllowed(SsrfGuard.validateUrl("https://v6pub.example/", dnsResolver = dns), label)
        }
    }

    // -------------------------------------------------------------------------
    // Multi-record DNS poisoning & redirect-hop re-validation
    // -------------------------------------------------------------------------

    @Test
    fun multiRecordDnsPoisoning_rejectsIfAnyRecordIsUnsafe() {
        val publicV4 = ipv4(93, 184, 216, 34)
        val publicV6 = ipv6Addr(0x2606, 0x2800, 0x0220, 0x0001, 0x0248, 0x1893, 0x25C8, 0x1946)
        val dns = fakeDns(
            "dual-poison-loopback.example" to listOf(publicV4, ipv4(127, 0, 0, 1)),
            "dual-poison-metadata.example" to listOf(publicV4, ipv4(169, 254, 169, 254)),
            "dual-poison-ula.example" to listOf(publicV6, ipv6Addr(0xFD00, 0, 0, 0, 0, 0, 0, 1)),
            "empty.example" to emptyList(),
        )

        assertRejected(
            SsrfGuard.validateUrl("https://dual-poison-loopback.example/", dnsResolver = dns),
            RejectionCode.UNSAFE_IP_ADDRESS,
        )
        assertRejected(
            SsrfGuard.validateUrl("https://dual-poison-metadata.example/", dnsResolver = dns),
            RejectionCode.UNSAFE_IP_ADDRESS,
        )
        assertRejected(
            SsrfGuard.validateUrl("https://dual-poison-ula.example/", dnsResolver = dns),
            RejectionCode.UNSAFE_IP_ADDRESS,
        )
        assertRejected(
            SsrfGuard.validateUrl("https://empty.example/", dnsResolver = dns),
            RejectionCode.DNS_RESOLUTION_FAILED,
        )
        assertRejected(
            SsrfGuard.validateUrl("https://nxdomain.example/", dnsResolver = dns),
            RejectionCode.DNS_RESOLUTION_FAILED,
        )
    }

    @Test
    fun validateRedirect_revalidatesEveryHopAgainstPolicy() {
        val publicIp = ipv4(93, 184, 216, 34)
        val dns = fakeDns(
            "example.com" to listOf(publicIp),
            "cdn.example.com" to listOf(ipv4(151, 101, 1, 69)),
            "internal.corp" to listOf(ipv4(10, 0, 0, 12)),
            "169.254.169.254" to listOf(ipv4(169, 254, 169, 254)),
        )
        val origin = URI("https://example.com/start")

        // Relative hop on same public host -> allowed
        val relTarget = assertAllowed(SsrfGuard.validateRedirect(origin, "/next/page", dnsResolver = dns))
        assertEquals("https://example.com/next/page", relTarget.uri.toString())

        // Absolute hop to another public HTTPS host -> allowed
        val cdnTarget = assertAllowed(SsrfGuard.validateRedirect(origin, "https://cdn.example.com/a", dnsResolver = dns))
        assertEquals("cdn.example.com", cdnTarget.host)

        // Scheme downgrade hop -> rejected
        assertRejected(
            SsrfGuard.validateRedirect(origin, "http://example.com/downgrade", dnsResolver = dns),
            RejectionCode.DISALLOWED_SCHEME,
        )

        // Redirect to internal RFC1918 host -> rejected
        assertRejected(
            SsrfGuard.validateRedirect(origin, "https://internal.corp/admin", dnsResolver = dns),
            RejectionCode.UNSAFE_IP_ADDRESS,
        )

        // Redirect to cloud metadata IP -> rejected
        assertRejected(
            SsrfGuard.validateRedirect(origin, "https://169.254.169.254/latest/meta-data/", dnsResolver = dns),
            RejectionCode.UNSAFE_IP_ADDRESS,
        )
    }

    // -------------------------------------------------------------------------
    // Explicit local-MCP loopback mode
    // -------------------------------------------------------------------------

    @Test
    fun explicitLoopbackMode_allowsValidLoopbackAndAlwaysBlocksReservedAndCallerPorts() {
        val loopbackV4 = ipv4(127, 0, 0, 1)
        val loopbackV6 = ipv6Addr(0, 0, 0, 0, 0, 0, 0, 1)
        val dns = fakeDns(
            "127.0.0.1" to listOf(loopbackV4),
            "::1" to listOf(loopbackV6),
            "localhost" to listOf(loopbackV4, loopbackV6),
            "example.com" to listOf(ipv4(93, 184, 216, 34)),
            "127.0.0.2" to listOf(ipv4(127, 0, 0, 2)),
            ipv4Text(192, 168, 1, 5) to listOf(ipv4(192, 168, 1, 5)),
        )

        val internalLoopbackPort = 41_234
        val mcpPolicy = Policy.explicitLoopback(blockedLocalPorts = setOf(internalLoopbackPort))

        // Allowed explicit loopback targets (including omitted default http=80 / https=443 ports)
        assertEquals(80, assertAllowed(SsrfGuard.validateUrl("http://127.0.0.1/mcp", mcpPolicy, dns)).port)
        assertEquals(443, assertAllowed(SsrfGuard.validateUrl("https://127.0.0.1/mcp", mcpPolicy, dns)).port)
        assertEquals(3000, assertAllowed(SsrfGuard.validateUrl("http://127.0.0.1:3000/mcp", mcpPolicy, dns)).port)
        assertEquals(8443, assertAllowed(SsrfGuard.validateUrl("https://127.0.0.1:8443/mcp", mcpPolicy, dns)).port)
        assertEquals(9000, assertAllowed(SsrfGuard.validateUrl("http://[::1]:9000/mcp", mcpPolicy, dns)).port)
        assertEquals(3001, assertAllowed(SsrfGuard.validateUrl("http://localhost:3001/mcp", mcpPolicy, dns)).port)
        assertEquals(3002, assertAllowed(SsrfGuard.validateUrl("http://localhost.:3002/mcp", mcpPolicy, dns)).port)
        assertRejected(SsrfGuard.validateUrl("http://localhost..:3002/mcp", mcpPolicy, dns), RejectionCode.DISALLOWED_HOST)

        // ALWAYS block MobiInfer's own live ports 8080, 8081, and caller-supplied internalLoopbackPort
        for (blockedUrl in listOf(
            "http://127.0.0.1:8080/v1/chat/completions",
            "https://127.0.0.1:8080/v1/models",
            "http://[::1]:8081/v1/images/generations",
            "http://localhost:8081/health",
            "http://127.0.0.1:$internalLoopbackPort/v1/chat/completions",
            "http://localhost:$internalLoopbackPort/v1/models",
        )) {
            assertRejected(
                SsrfGuard.validateUrl(blockedUrl, mcpPolicy, dns),
                RejectionCode.BLOCKED_LOCAL_PORT,
                blockedUrl,
            )
        }

        // Even if someone passes allowedPorts containing 8080/8081, ALWAYS_BLOCKED_LOCAL_PORTS wins
        val permissivePolicy = Policy.explicitLoopback(allowedPorts = setOf(8080, 8081, 3000))
        assertRejected(
            SsrfGuard.validateUrl("http://127.0.0.1:8080/", permissivePolicy, dns),
            RejectionCode.BLOCKED_LOCAL_PORT,
        )
        assertRejected(
            SsrfGuard.validateUrl("http://127.0.0.1:8081/", permissivePolicy, dns),
            RejectionCode.BLOCKED_LOCAL_PORT,
        )
        assertAllowed(SsrfGuard.validateUrl("http://127.0.0.1:3000/", permissivePolicy, dns))

        // Rejects non-loopback hosts, non-canonical 127.0.0.2, remote hosts, RFC1918, userinfo, non-http schemes
        assertRejected(SsrfGuard.validateUrl("https://example.com:3000/mcp", mcpPolicy, dns), RejectionCode.DISALLOWED_HOST)
        assertRejected(SsrfGuard.validateUrl("http://127.0.0.2:3000/mcp", mcpPolicy, dns), RejectionCode.DISALLOWED_HOST)
        assertRejected(
            SsrfGuard.validateUrl("http://${ipv4Text(192, 168, 1, 5)}:3000/mcp", mcpPolicy, dns),
            RejectionCode.DISALLOWED_HOST,
        )
        assertRejected(SsrfGuard.validateUrl("http://user:pass@127.0.0.1:3000/mcp", mcpPolicy, dns), RejectionCode.EMBEDDED_USERINFO)
        assertRejected(SsrfGuard.validateUrl("file://localhost/etc/passwd", mcpPolicy, dns), RejectionCode.DISALLOWED_SCHEME)

        // Rejects localhost when DNS is poisoned with a non-loopback address
        val poisonedDns = fakeDns("localhost" to listOf(loopbackV4, ipv4(10, 0, 0, 1)))
        assertRejected(
            SsrfGuard.validateUrl("http://localhost:3000/mcp", mcpPolicy, poisonedDns),
            RejectionCode.UNSAFE_IP_ADDRESS,
        )

        // Rejects non-canonical IPv4 literals in both remote mode and loopback mode
        val obfuscatedRemoteCases = listOf(
            "0177.0.0.1" to RejectionCode.UNSAFE_IP_ADDRESS,
            "2130706433" to RejectionCode.UNSAFE_IP_ADDRESS,
            "0x7f000001" to RejectionCode.UNSAFE_IP_ADDRESS,
            "127.1" to RejectionCode.DISALLOWED_HOST,
        )
        val obfuscatedDns = fakeDns(*obfuscatedRemoteCases.map { it.first to listOf(loopbackV4) }.toTypedArray())
        for ((obf, expectedRemoteCode) in obfuscatedRemoteCases) {
            assertRejected(
                SsrfGuard.validateUrl("https://$obf/", dnsResolver = obfuscatedDns),
                expectedRemoteCode,
                "remote $obf",
            )
            assertRejected(
                SsrfGuard.validateUrl("http://$obf:3000/mcp", mcpPolicy, obfuscatedDns),
                RejectionCode.DISALLOWED_HOST,
                "loopback $obf",
            )
        }
    }

    // -------------------------------------------------------------------------
    // PinnedIpSslSocketFactory (anti-DNS-rebinding + SNI + hostname verification)
    // -------------------------------------------------------------------------

    @Test
    fun pinnedSslSocketFactory_connectsToPinnedIpAndPreservesSniAndHttpsVerification() {
        val pinnedIp = ipv4(93, 184, 216, 34)
        val decoyIp = ipv4(127, 0, 0, 1)
        val connectedEndpoints = mutableListOf<InetSocketAddress>()
        val delegate = RecordingSslSocketFactory()

        val factory = PinnedIpSslSocketFactory(
            delegate = delegate,
            originalHost = "api.example.com",
            pinnedAddress = pinnedIp,
            plainSocketSupplier = { RecordingPlainSocket(connectedEndpoints) },
        )

        // 1. createSocket(host, port) pins to pinnedIp and sets SNI + HTTPS endpoint id
        val s1 = factory.createSocket("rebound.evil.test", 443) as SSLSocket
        assertEquals(1, connectedEndpoints.size)
        assertArrayEquals(pinnedIp.address, connectedEndpoints[0].address.address)
        assertEquals(443, connectedEndpoints[0].port)
        assertEquals("api.example.com", delegate.lastWrappedHost)
        assertEquals("HTTPS", s1.sslParameters.endpointIdentificationAlgorithm)
        assertEquals(listOf(SNIHostName("api.example.com")), s1.sslParameters.serverNames)

        // 2. createSocket(wrongInetAddress, port) ignores wrongInetAddress and connects to pinnedIp
        val s2 = factory.createSocket(decoyIp, 8443) as SSLSocket
        assertEquals(2, connectedEndpoints.size)
        assertArrayEquals(pinnedIp.address, connectedEndpoints[1].address.address)
        assertEquals(8443, connectedEndpoints[1].port)
        assertEquals("HTTPS", s2.sslParameters.endpointIdentificationAlgorithm)
        assertEquals(listOf(SNIHostName("api.example.com")), s2.sslParameters.serverNames)

        // 3. createSocket() 0-arg + connect(wrongIp) redirects to pinnedIp, forwards socket options,
        //    keeps SNI/HTTPS even after setSSLParameters, and rejects double-connect
        val s3 = factory.createSocket() as SSLSocket
        s3.tcpNoDelay = true
        s3.keepAlive = true
        s3.setSoLinger(true, 5)
        s3.sendBufferSize = 32_768
        s3.receiveBufferSize = 65_536
        s3.reuseAddress = true
        s3.trafficClass = 0x10
        s3.sslParameters = SSLParameters() // caller clears params before connect
        s3.connect(InetSocketAddress(decoyIp, 443), 2500)
        assertEquals(3, connectedEndpoints.size)
        assertArrayEquals(pinnedIp.address, connectedEndpoints[2].address.address)
        assertEquals(443, connectedEndpoints[2].port)
        assertEquals("HTTPS", s3.sslParameters.endpointIdentificationAlgorithm)
        assertEquals(listOf(SNIHostName("api.example.com")), s3.sslParameters.serverNames)
        assertTrue(s3.tcpNoDelay)
        assertTrue(s3.keepAlive)
        assertEquals(5, s3.soLinger)
        assertEquals(32_768, s3.sendBufferSize)
        assertEquals(65_536, s3.receiveBufferSize)
        assertTrue(s3.reuseAddress)
        assertEquals(0x10, s3.trafficClass)
        s3.shutdownInput()
        s3.shutdownOutput()
        assertTrue(s3.isInputShutdown)
        assertTrue(s3.isOutputShutdown)
        assertNull(s3.handshakeSession)
        assertEquals("h2", s3.applicationProtocol)
        assertEquals("h2", s3.handshakeApplicationProtocol)

        try {
            s3.connect(InetSocketAddress(decoyIp, 443), 2500)
            fail("Expected SocketException on double connect")
        } catch (_: SocketException) {
            // expected
        }
    }

    @Test
    fun pinnedSslSocketFactory_rejectsUnpinnedOrUnconnectedWrappedSocketsAndSkipsSniForIpLiterals() {
        val pinnedIp = ipv4(93, 184, 216, 34)
        val secondaryCdnIp = ipv4(151, 101, 1, 69)
        val wrongIp = ipv4(127, 0, 0, 1)
        val delegate = RecordingSslSocketFactory()
        val factory = PinnedIpSslSocketFactory(
            delegate = delegate,
            originalHost = "api.example.com",
            pinnedAddress = pinnedIp,
            allowedAddresses = setOf(pinnedIp, secondaryCdnIp),
            pinnedPort = 443,
        )

        // Pre-connected socket to wrong IP -> SSLException + closed
        val wrongSocket = RecordingPlainSocket(mutableListOf(), preConnectedAddress = wrongIp, preConnectedPort = 443)
        try {
            factory.createSocket(wrongSocket, "api.example.com", 443, true)
            fail("Expected SSLException when wrapping socket connected to unpinned IP")
        } catch (_: SSLException) {
            assertTrue("Rejected socket should be closed when autoClose=true", wrongSocket.wasClosed)
        }

        // Unconnected socket -> SSLException (fail closed)
        val unconnected = RecordingPlainSocket(mutableListOf(), preConnectedAddress = null)
        try {
            factory.createSocket(unconnected, "api.example.com", 443, true)
            fail("Expected SSLException when wrapping unconnected socket")
        } catch (_: SSLException) {
            assertTrue(unconnected.wasClosed)
        }

        // Pre-connected socket to pinned IP on wrong port -> SSLException + closed
        val wrongPortSocket = RecordingPlainSocket(mutableListOf(), preConnectedAddress = pinnedIp, preConnectedPort = 8443)
        try {
            factory.createSocket(wrongPortSocket, "api.example.com", 8443, true)
            fail("Expected SSLException when wrapping socket connected to unpinned port")
        } catch (_: SSLException) {
            assertTrue(wrongPortSocket.wasClosed)
        }

        // Direct createSocket(host, unpinnedPort) also rejected when pinnedPort is set
        try {
            factory.createSocket("api.example.com", 8443)
            fail("Expected SSLException when connecting to unpinned port")
        } catch (_: SSLException) {
            // expected
        }

        // Pre-connected socket to primary or secondary allowed CDN IP on pinned port -> succeeds
        for (allowedIp in listOf(pinnedIp, secondaryCdnIp)) {
            val validSocket = RecordingPlainSocket(mutableListOf(), preConnectedAddress = allowedIp, preConnectedPort = 443)
            val wrapped = factory.createSocket(validSocket, "93.184.216.34", 443, true) as SSLSocket
            assertFalse(
                "Returned SSLSocket must be wrapped so platform HTTP stack cannot call reflective setHostname(<ip>)",
                wrapped is RecordingSslSocket,
            )
            assertEquals("api.example.com", delegate.lastWrappedHost)
            assertEquals("HTTPS", wrapped.sslParameters.endpointIdentificationAlgorithm)
            assertEquals(listOf(SNIHostName("api.example.com")), wrapped.sslParameters.serverNames)

            // Attempting to clear SNI / endpoint ID via setSSLParameters must not weaken pinning.
            wrapped.sslParameters = SSLParameters()
            assertEquals("HTTPS", wrapped.sslParameters.endpointIdentificationAlgorithm)
            assertEquals(listOf(SNIHostName("api.example.com")), wrapped.sslParameters.serverNames)

            // Mutating the underlying socket directly must still be re-pinned by startHandshake().
            delegate.lastCreatedSocket!!.sslParameters = SSLParameters()
            wrapped.startHandshake()
            assertEquals("HTTPS", delegate.lastCreatedSocket!!.sslParameters.endpointIdentificationAlgorithm)
            assertEquals(listOf(SNIHostName("api.example.com")), delegate.lastCreatedSocket!!.sslParameters.serverNames)
        }

        // createHostnameVerifier always passes originalHost to delegate regardless of URL host
        var verifiedHost: String? = null
        val verifier = PinnedIpSslSocketFactory.createHostnameVerifier(
            originalHost = "api.example.com",
            delegate = HostnameVerifier { host, _ ->
                verifiedHost = host
                true
            },
        )
        assertTrue(verifier.verify("93.184.216.34", null))
        assertEquals("api.example.com", verifiedHost)

        // IP-literal originalHost must explicitly clear SNI serverNames (emptyList) while retaining HTTPS endpoint id
        val ipFactory = PinnedIpSslSocketFactory(
            delegate = delegate,
            originalHost = "93.184.216.34",
            pinnedAddress = pinnedIp,
            plainSocketSupplier = { RecordingPlainSocket(mutableListOf()) },
        )
        val ipSocket = ipFactory.createSocket("93.184.216.34", 443) as SSLSocket
        assertEquals("HTTPS", ipSocket.sslParameters.endpointIdentificationAlgorithm)
        assertEquals(emptyList<SNIHostName>(), ipSocket.sslParameters.serverNames)
    }

    // -------------------------------------------------------------------------
    // Offline socket test doubles
    // -------------------------------------------------------------------------

    private class RecordingPlainSocket(
        private val recordedEndpoints: MutableList<InetSocketAddress>,
        private var preConnectedAddress: InetAddress? = null,
        private var preConnectedPort: Int = 0,
    ) : Socket() {
        var wasClosed: Boolean = false
        private var noDelay: Boolean = false
        private var keepAliveFlag: Boolean = false
        private var lingerSec: Int = -1
        private var sendBuf: Int = 0
        private var recvBuf: Int = 0
        private var reuseAddr: Boolean = false
        private var traffic: Int = 0

        override fun bind(bindpoint: SocketAddress?) {}

        override fun connect(endpoint: SocketAddress) {
            connect(endpoint, 0)
        }

        override fun connect(endpoint: SocketAddress, timeout: Int) {
            val inet = endpoint as InetSocketAddress
            recordedEndpoints += inet
            preConnectedAddress = inet.address
            preConnectedPort = inet.port
        }

        override fun getInetAddress(): InetAddress? = preConnectedAddress
        override fun getPort(): Int = preConnectedPort
        override fun setTcpNoDelay(on: Boolean) { noDelay = on }
        override fun getTcpNoDelay(): Boolean = noDelay
        override fun setKeepAlive(on: Boolean) { keepAliveFlag = on }
        override fun getKeepAlive(): Boolean = keepAliveFlag
        override fun setSoLinger(on: Boolean, linger: Int) { lingerSec = if (on) linger else -1 }
        override fun getSoLinger(): Int = lingerSec
        override fun setSendBufferSize(size: Int) { sendBuf = size }
        override fun getSendBufferSize(): Int = sendBuf
        override fun setReceiveBufferSize(size: Int) { recvBuf = size }
        override fun getReceiveBufferSize(): Int = recvBuf
        override fun setReuseAddress(on: Boolean) { reuseAddr = on }
        override fun getReuseAddress(): Boolean = reuseAddr
        override fun setTrafficClass(tc: Int) { traffic = tc }
        override fun getTrafficClass(): Int = traffic

        override fun close() {
            wasClosed = true
        }
    }

    private class RecordingSslSocketFactory : SSLSocketFactory() {
        var lastWrappedHost: String? = null
        var lastWrappedPort: Int = -1
        var lastCreatedSocket: RecordingSslSocket? = null

        override fun getDefaultCipherSuites(): Array<String> = emptyArray()
        override fun getSupportedCipherSuites(): Array<String> = emptyArray()
        override fun createSocket(): Socket = RecordingSslSocket().also { lastCreatedSocket = it }

        override fun createSocket(s: Socket, host: String, port: Int, autoClose: Boolean): Socket {
            lastWrappedHost = host
            lastWrappedPort = port
            return RecordingSslSocket().also { lastCreatedSocket = it }
        }

        override fun createSocket(host: String, port: Int): Socket = RecordingSslSocket()
        override fun createSocket(host: String, port: Int, localHost: InetAddress, localPort: Int): Socket = RecordingSslSocket()
        override fun createSocket(host: InetAddress, port: Int): Socket = RecordingSslSocket()
        override fun createSocket(address: InetAddress, port: Int, localAddress: InetAddress, localPort: Int): Socket = RecordingSslSocket()
    }

    private class RecordingSslSocket : SSLSocket() {
        private var params: SSLParameters = SSLParameters()
        private var suites: Array<String> = emptyArray()
        private var protocols: Array<String> = emptyArray()
        private var clientMode: Boolean = true
        private var needAuth: Boolean = false
        private var wantAuth: Boolean = false
        private var sessionCreation: Boolean = true
        private var noDelay: Boolean = false
        private var keepAliveFlag: Boolean = false
        private var lingerSec: Int = -1
        private var sendBuf: Int = 0
        private var recvBuf: Int = 0
        private var reuseAddr: Boolean = false
        private var traffic: Int = 0
        private var inputClosed: Boolean = false
        private var outputClosed: Boolean = false

        override fun setTcpNoDelay(on: Boolean) { noDelay = on }
        override fun getTcpNoDelay(): Boolean = noDelay
        override fun setKeepAlive(on: Boolean) { keepAliveFlag = on }
        override fun getKeepAlive(): Boolean = keepAliveFlag
        override fun setSoLinger(on: Boolean, linger: Int) { lingerSec = if (on) linger else -1 }
        override fun getSoLinger(): Int = lingerSec
        override fun setSendBufferSize(size: Int) { sendBuf = size }
        override fun getSendBufferSize(): Int = sendBuf
        override fun setReceiveBufferSize(size: Int) { recvBuf = size }
        override fun getReceiveBufferSize(): Int = recvBuf
        override fun setReuseAddress(on: Boolean) { reuseAddr = on }
        override fun getReuseAddress(): Boolean = reuseAddr
        override fun setTrafficClass(tc: Int) { traffic = tc }
        override fun getTrafficClass(): Int = traffic
        override fun shutdownInput() { inputClosed = true }
        override fun shutdownOutput() { outputClosed = true }
        override fun isInputShutdown(): Boolean = inputClosed
        override fun isOutputShutdown(): Boolean = outputClosed

        override fun getSupportedCipherSuites(): Array<String> = suites
        override fun getEnabledCipherSuites(): Array<String> = suites
        override fun setEnabledCipherSuites(suites: Array<String>) { this.suites = suites }
        override fun getSupportedProtocols(): Array<String> = protocols
        override fun getEnabledProtocols(): Array<String> = protocols
        override fun setEnabledProtocols(protocols: Array<String>) { this.protocols = protocols }
        override fun getSSLParameters(): SSLParameters = params
        override fun setSSLParameters(params: SSLParameters) { this.params = params }
        override fun getSession(): SSLSession = throw UnsupportedOperationException()
        override fun getHandshakeSession(): SSLSession? = null
        override fun getApplicationProtocol(): String = "h2"
        override fun getHandshakeApplicationProtocol(): String = "h2"
        override fun addHandshakeCompletedListener(listener: HandshakeCompletedListener) {}
        override fun removeHandshakeCompletedListener(listener: HandshakeCompletedListener) {}
        override fun startHandshake() {}
        override fun setUseClientMode(mode: Boolean) { clientMode = mode }
        override fun getUseClientMode(): Boolean = clientMode
        override fun setNeedClientAuth(need: Boolean) { needAuth = need }
        override fun getNeedClientAuth(): Boolean = needAuth
        override fun setWantClientAuth(want: Boolean) { wantAuth = want }
        override fun getWantClientAuth(): Boolean = wantAuth
        override fun setEnableSessionCreation(flag: Boolean) { sessionCreation = flag }
        override fun getEnableSessionCreation(): Boolean = sessionCreation
    }

    @Test
    fun everyBuiltInWebSearchProviderDefaultEndpointHostIsInTrustedSearchApiHosts() {
        val providersWithDefaults = WebSearchProviderType.entries.filter { !it.defaultEndpointUrl.isNullOrBlank() }
        assertTrue(providersWithDefaults.isNotEmpty())
        for (provider in providersWithDefaults) {
            val endpoint = provider.defaultEndpointUrl!!
            val host = ToolOrchestrator.extractNormalizedHostFromUrl(endpoint)
            assertNotNull("Expected valid HTTPS URL for ${provider.name}: $endpoint", host)
            assertTrue(
                "WebSearchProviderType.${provider.name} host '$host' is missing from SsrfGuard.TRUSTED_SEARCH_API_HOSTS",
                host in SsrfGuard.TRUSTED_SEARCH_API_HOSTS,
            )
        }
    }
}
