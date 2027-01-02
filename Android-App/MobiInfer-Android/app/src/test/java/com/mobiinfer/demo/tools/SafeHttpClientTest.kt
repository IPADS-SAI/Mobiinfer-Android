package com.mobiinfer.demo.tools

import com.mobiinfer.demo.tools.SafeHttpClient.Config
import com.mobiinfer.demo.tools.SafeHttpClient.ConnectionOpener
import com.mobiinfer.demo.tools.SafeHttpClient.ErrorCode
import com.mobiinfer.demo.tools.SafeHttpClient.Result
import java.io.BufferedInputStream
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.URL
import java.net.UnknownHostException
import java.nio.charset.Charset
import java.security.cert.Certificate
import java.util.Locale
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.zip.DeflaterOutputStream
import java.util.zip.GZIPOutputStream
import javax.net.ssl.HostnameVerifier
import javax.net.ssl.HttpsURLConnection
import javax.net.ssl.SSLSocketFactory
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class SafeHttpClientTest {

    private fun ipv4(a: Int, b: Int, c: Int, d: Int): InetAddress =
        InetAddress.getByAddress(byteArrayOf(a.toByte(), b.toByte(), c.toByte(), d.toByte()))

    private fun ipv6(vararg words: Int): InetAddress {
        require(words.size == 8)
        val out = ByteArray(16)
        for (i in 0 until 8) {
            out[i * 2] = ((words[i] ushr 8) and 0xFF).toByte()
            out[i * 2 + 1] = (words[i] and 0xFF).toByte()
        }
        return InetAddress.getByAddress(out)
    }

    private fun loopbackDns(): SsrfGuard.DnsResolver {
        val v4 = ipv4(127, 0, 0, 1)
        val v6 = ipv6(0, 0, 0, 0, 0, 0, 0, 1)
        val map = mapOf(
            "127.0.0.1" to listOf(v4),
            "localhost" to listOf(v4),
            "::1" to listOf(v6),
            "169.254.169.254" to listOf(ipv4(169, 254, 169, 254)),
        )
        return SsrfGuard.DnsResolver { host ->
            map[host] ?: throw UnknownHostException("Unmapped host: $host")
        }
    }

    private fun loopbackConfig(
        blockedLocalPorts: Set<Int> = emptySet(),
        maxRedirects: Int = SafeHttpClient.DEFAULT_MAX_REDIRECTS,
        maxWireBytes: Long = SafeHttpClient.DEFAULT_MAX_WIRE_BYTES,
        maxDecompressedBytes: Long = SafeHttpClient.DEFAULT_MAX_DECOMPRESSED_BYTES,
        totalBudgetMs: Long = 10_000L,
    ): Config = Config(
        ssrfPolicy = SsrfGuard.Policy.explicitLoopback(blockedLocalPorts = blockedLocalPorts),
        maxRedirects = maxRedirects,
        maxWireBytes = maxWireBytes,
        maxDecompressedBytes = maxDecompressedBytes,
        connectTimeoutMs = 5_000,
        readTimeoutMs = 5_000,
        totalBudgetMs = totalBudgetMs,
    )

    private fun gzipBytes(raw: ByteArray): ByteArray {
        val baos = ByteArrayOutputStream()
        GZIPOutputStream(baos).use { it.write(raw) }
        return baos.toByteArray()
    }

    private fun deflateBytes(raw: ByteArray): ByteArray {
        val baos = ByteArrayOutputStream()
        DeflaterOutputStream(baos).use { it.write(raw) }
        return baos.toByteArray()
    }

    private fun assertSuccess(result: Result): SafeHttpClient.Response = when (result) {
        is Result.Success -> result.response
        is Result.Failure -> fail("Expected Success, got Failure(${result.code}): ${result.message}") as Nothing
    }

    private fun assertFailure(result: Result, expectedCode: ErrorCode): Result.Failure = when (result) {
        is Result.Success -> fail("Expected Failure($expectedCode), got Success(${result.response.statusCode})") as Nothing
        is Result.Failure -> {
            assertEquals("Unexpected failure code: ${result.message}", expectedCode, result.code)
            result
        }
    }

    // -------------------------------------------------------------------------
    // Real loopback ServerSocket: GET, Content-Type allowlist, charset decoding
    // -------------------------------------------------------------------------

    @Test
    fun get_latin1LabelsDecodeAsWindows1252LikeBrowsers() {
        // "It’s – 5€" typed in a Windows editor and served as Latin-1.
        val cp1252Bytes = byteArrayOf(
            'I'.code.toByte(), 't'.code.toByte(), 0x92.toByte(), 's'.code.toByte(), ' '.code.toByte(),
            0x96.toByte(), ' '.code.toByte(), '5'.code.toByte(), 0x80.toByte(),
        )
        LoopbackHttpServer { req ->
            when (req.path) {
                "/header" -> RawHttpResponse(
                    status = 200,
                    headers = mapOf("Content-Type" to "text/html; charset=ISO-8859-1"),
                    body = cp1252Bytes,
                )
                "/meta" -> RawHttpResponse(
                    status = 200,
                    headers = mapOf("Content-Type" to "text/html"),
                    body = "<meta charset=\"iso-8859-1\">".toByteArray(Charsets.US_ASCII) + cp1252Bytes,
                )
                else -> RawHttpResponse(status = 404, headers = mapOf("Content-Type" to "text/plain"), body = ByteArray(0))
            }
        }.use { server ->
            val client = SafeHttpClient(defaultConfig = loopbackConfig(), dnsResolver = loopbackDns())
            val header = assertSuccess(client.get("http://127.0.0.1:${server.port}/header"))
            assertEquals("It\u2019s \u2013 5\u20AC", header.body)
            val meta = assertSuccess(client.get("http://127.0.0.1:${server.port}/meta"))
            assertTrue(meta.body, meta.body.endsWith("It\u2019s \u2013 5\u20AC"))
        }
    }

    @Test
    fun get_allowsSupportedTextAndJsonMediaTypesAndDecodesCharsetsSafely() {
        LoopbackHttpServer { req ->
            when (req.path) {
                "/utf8" -> RawHttpResponse(
                    status = 200,
                    headers = mapOf("Content-Type" to "text/html; charset=UTF-8"),
                    body = "<p>Hello 世界 🚀</p>".toByteArray(Charsets.UTF_8),
                )
                "/latin1" -> RawHttpResponse(
                    status = 200,
                    headers = mapOf("Content-Type" to "text/plain; charset=\"ISO-8859-1\""),
                    body = "caf\u00E9".toByteArray(Charset.forName("ISO-8859-1")),
                )
                "/unknown-charset" -> RawHttpResponse(
                    status = 200,
                    headers = mapOf("Content-Type" to "application/problem+json; charset=not-a-real-charset"),
                    body = """{"ok":true,"msg":"fallback"}""".toByteArray(Charsets.UTF_8),
                )
                "/markdown" -> RawHttpResponse(
                    status = 200,
                    headers = mapOf("Content-Type" to "text/markdown"),
                    body = "# Title\nBody".toByteArray(Charsets.UTF_8),
                )
                else -> RawHttpResponse(status = 404, headers = mapOf("Content-Type" to "text/plain"), body = ByteArray(0))
            }
        }.use { server ->
            val client = SafeHttpClient(defaultConfig = loopbackConfig(), dnsResolver = loopbackDns())

            val rUtf8 = assertSuccess(client.get("http://127.0.0.1:${server.port}/utf8"))
            assertEquals(200, rUtf8.statusCode)
            assertEquals("text/html", rUtf8.contentType)
            assertEquals("UTF-8", rUtf8.charsetName)
            assertEquals("<p>Hello 世界 🚀</p>", rUtf8.body)
            assertEquals(0, rUtf8.redirectCount)

            val rLatin1 = assertSuccess(client.get("http://127.0.0.1:${server.port}/latin1"))
            assertEquals("text/plain", rLatin1.contentType)
            assertEquals("windows-1252", rLatin1.charsetName)
            assertEquals("caf\u00E9", rLatin1.body)

            val rJsonSuffix = assertSuccess(client.get("http://127.0.0.1:${server.port}/unknown-charset"))
            assertEquals("application/problem+json", rJsonSuffix.contentType)
            assertEquals("UTF-8", rJsonSuffix.charsetName)
            assertEquals("""{"ok":true,"msg":"fallback"}""", rJsonSuffix.body)

            val rMd = assertSuccess(client.get("http://127.0.0.1:${server.port}/markdown"))
            assertEquals("text/markdown", rMd.contentType)
            assertEquals("# Title\nBody", rMd.body)

            val r404 = assertFailure(client.get("http://127.0.0.1:${server.port}/missing"), ErrorCode.HTTP_ERROR)
            assertEquals(404, r404.httpStatus)
        }
    }

    @Test
    fun get_rejectsDisallowedBinaryAndMissingContentTypes() {
        LoopbackHttpServer { req ->
            when (req.path) {
                "/bin" -> RawHttpResponse(200, mapOf("Content-Type" to "application/octet-stream"), byteArrayOf(1, 2, 3, 4))
                "/png" -> RawHttpResponse(200, mapOf("Content-Type" to "image/png"), byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47))
                "/pdf" -> RawHttpResponse(200, mapOf("Content-Type" to "application/pdf"), "%PDF-1.7".toByteArray())
                "/missing-ct" -> RawHttpResponse(200, emptyMap(), "hello".toByteArray())
                "/bad-plus-json" -> RawHttpResponse(200, mapOf("Content-Type" to "application/+json"), "{}".toByteArray())
                else -> RawHttpResponse(404, emptyMap(), ByteArray(0))
            }
        }.use { server ->
            val client = SafeHttpClient(defaultConfig = loopbackConfig(), dnsResolver = loopbackDns())

            for (path in listOf("/bin", "/png", "/pdf", "/missing-ct", "/bad-plus-json")) {
                val failure = assertFailure(
                    client.get("http://127.0.0.1:${server.port}$path"),
                    ErrorCode.DISALLOWED_CONTENT_TYPE,
                )
                assertEquals(200, failure.httpStatus)
            }
        }
    }

    // -------------------------------------------------------------------------
    // Redirect chains, cross-origin credential stripping, loops & SSRF traps
    // -------------------------------------------------------------------------

    @Test
    fun redirects_followsRelativeHopsAndStripsSensitiveHeadersCrossOrigin() {
        val originBSawAuth = AtomicBoolean(false)
        val originBSawCookie = AtomicBoolean(false)
        val originBSawCustom = AtomicBoolean(false)

        LoopbackHttpServer { req ->
            originBSawAuth.set(req.headers.containsKey("authorization"))
            originBSawCookie.set(req.headers.containsKey("cookie"))
            originBSawCustom.set(req.headers["x-trace"] == "keep-me")
            RawHttpResponse(
                status = 200,
                headers = mapOf("Content-Type" to "text/plain"),
                body = "arrived-at-origin-b".toByteArray(Charsets.UTF_8),
            )
        }.use { serverB ->
            val sameOriginSawAuth = AtomicBoolean(false)
            LoopbackHttpServer { req ->
                when (req.path) {
                    "/start" -> RawHttpResponse(
                        status = 302,
                        headers = mapOf("Location" to "/step2?x=1"),
                        body = ByteArray(0),
                    )
                    "/step2?x=1" -> {
                        sameOriginSawAuth.set(req.headers["authorization"] == "Bearer secret-token")
                        RawHttpResponse(
                            status = 302,
                            headers = mapOf("Location" to "http://127.0.0.1:${serverB.port}/final"),
                            body = ByteArray(0),
                        )
                    }
                    else -> RawHttpResponse(404, emptyMap(), ByteArray(0))
                }
            }.use { serverA ->
                val client = SafeHttpClient(defaultConfig = loopbackConfig(), dnsResolver = loopbackDns())
                val resp = assertSuccess(
                    client.get(
                        url = "http://localhost:${serverA.port}/start",
                        headers = mapOf(
                            "Authorization" to "Bearer secret-token",
                            "Cookie" to "sid=abc123",
                            "X-Trace" to "keep-me",
                        ),
                    )
                )
                assertEquals("arrived-at-origin-b", resp.body)
                assertEquals(2, resp.redirectCount)
                assertEquals("http://127.0.0.1:${serverB.port}/final", resp.finalUrl)
                assertTrue("Same-origin redirect should preserve Authorization", sameOriginSawAuth.get())
                assertFalse("Cross-origin redirect MUST strip Authorization", originBSawAuth.get())
                assertFalse("Cross-origin redirect MUST strip Cookie", originBSawCookie.get())
                assertTrue("Non-sensitive headers may remain across redirect", originBSawCustom.get())
            }
        }
    }

    @Test
    fun redirects_blocksRedirectLoopsAndExceedingMaxRedirects() {
        val hitCount = AtomicInteger(0)
        LoopbackHttpServer { req ->
            hitCount.incrementAndGet()
            when (req.path) {
                "/loop-a" -> RawHttpResponse(302, mapOf("Location" to "/loop-b"), ByteArray(0))
                "/loop-b" -> RawHttpResponse(302, mapOf("Location" to "/loop-a"), ByteArray(0))
                "/no-loc" -> RawHttpResponse(302, emptyMap(), ByteArray(0))
                else -> RawHttpResponse(200, mapOf("Content-Type" to "text/plain"), "ok".toByteArray())
            }
        }.use { server ->
            val client = SafeHttpClient(
                defaultConfig = loopbackConfig(maxRedirects = 3),
                dnsResolver = loopbackDns(),
            )

            val loopFailure = assertFailure(
                client.get("http://127.0.0.1:${server.port}/loop-a"),
                ErrorCode.TOO_MANY_REDIRECTS,
            )
            assertEquals(302, loopFailure.httpStatus)
            // Initial request + 3 followed redirects = 4 total requests before refusing the 4th hop.
            assertEquals(4, hitCount.get())

            assertFailure(
                client.get("http://127.0.0.1:${server.port}/no-loc"),
                ErrorCode.INVALID_REDIRECT,
            )
        }
    }

    @Test
    fun ssrfRedirectTrap_blocksReservedLocalPortsAndCloudMetadataBeforeConnecting() {
        val blockedTargetHits = AtomicInteger(0)

        // Spin up a second ephemeral loopback server and mark its port as blockedLocalPorts
        // so we can prove ZERO TCP connection is ever attempted to it when redirected!
        LoopbackHttpServer {
            blockedTargetHits.incrementAndGet()
            RawHttpResponse(200, mapOf("Content-Type" to "application/json"), """{"leaked":true}""".toByteArray())
        }.use { forbiddenLocalServer ->
            LoopbackHttpServer { req ->
                when (req.path) {
                    "/to-8080" -> RawHttpResponse(
                        302,
                        mapOf("Location" to "http://127.0.0.1:8080/v1/chat/completions"),
                        ByteArray(0),
                    )
                    "/to-blocked-internal" -> RawHttpResponse(
                        302,
                        mapOf("Location" to "http://127.0.0.1:${forbiddenLocalServer.port}/internal"),
                        ByteArray(0),
                    )
                    "/to-metadata" -> RawHttpResponse(
                        302,
                        mapOf("Location" to "https://169.254.169.254/latest/meta-data/"),
                        ByteArray(0),
                    )
                    else -> RawHttpResponse(404, emptyMap(), ByteArray(0))
                }
            }.use { trapServer ->
                val client = SafeHttpClient(
                    defaultConfig = loopbackConfig(blockedLocalPorts = setOf(forbiddenLocalServer.port)),
                    dnsResolver = loopbackDns(),
                )

                val f8080 = assertFailure(
                    client.get("http://127.0.0.1:${trapServer.port}/to-8080"),
                    ErrorCode.SSRF_BLOCKED,
                )
                assertEquals(SsrfGuard.RejectionCode.BLOCKED_LOCAL_PORT, f8080.ssrfCode)

                val fInternal = assertFailure(
                    client.get("http://127.0.0.1:${trapServer.port}/to-blocked-internal"),
                    ErrorCode.SSRF_BLOCKED,
                )
                assertEquals(SsrfGuard.RejectionCode.BLOCKED_LOCAL_PORT, fInternal.ssrfCode)
                assertEquals(
                    "Forbidden redirect target must NEVER receive a TCP connection",
                    0,
                    blockedTargetHits.get(),
                )

                val fMeta = assertFailure(
                    client.get("http://127.0.0.1:${trapServer.port}/to-metadata"),
                    ErrorCode.SSRF_BLOCKED,
                )
                assertEquals(SsrfGuard.RejectionCode.DISALLOWED_HOST, fMeta.ssrfCode)
            }
        }
    }

    // -------------------------------------------------------------------------
    // Gzip/Deflate decompression, Gzip Bomb, Wire Cap, Unsupported Encoding
    // -------------------------------------------------------------------------

    @Test
    fun compression_decompressesValidGzipAndDeflateAndRejectsGzipBomb() {
        val normalText = "MobiInfer on-device safe fetch payload. ".repeat(200)
        val normalGzip = gzipBytes(normalText.toByteArray(Charsets.UTF_8))
        val normalDeflate = deflateBytes(normalText.toByteArray(Charsets.UTF_8))

        // 512 KiB of zeros compresses down to ~550 bytes (well under 64 KiB wire cap,
        // but 8x larger than our 64 KiB decompressed cap in this test!).
        val bombRaw = ByteArray(512 * 1024) { 'A'.code.toByte() }
        val bombGzip = gzipBytes(bombRaw)
        assertTrue("Gzip bomb wire payload must be tiny (< 4 KiB)", bombGzip.size < 4 * 1024)

        val bombDeflate = deflateBytes(bombRaw)
        assertTrue("Deflate bomb wire payload must be tiny (< 4 KiB)", bombDeflate.size < 4 * 1024)

        LoopbackHttpServer { req ->
            when (req.path) {
                "/gzip-ok" -> RawHttpResponse(
                    200,
                    mapOf("Content-Type" to "text/plain; charset=utf-8", "Content-Encoding" to "gzip"),
                    normalGzip,
                )
                "/deflate-ok" -> RawHttpResponse(
                    200,
                    mapOf("Content-Type" to "text/plain; charset=utf-8", "Content-Encoding" to "deflate"),
                    normalDeflate,
                )
                "/gzip-bomb" -> RawHttpResponse(
                    200,
                    mapOf("Content-Type" to "text/plain", "Content-Encoding" to "gzip"),
                    bombGzip,
                )
                "/deflate-bomb" -> RawHttpResponse(
                    200,
                    mapOf("Content-Type" to "text/plain", "Content-Encoding" to "deflate"),
                    bombDeflate,
                )
                "/br" -> RawHttpResponse(
                    200,
                    mapOf("Content-Type" to "text/plain", "Content-Encoding" to "br"),
                    "not-really-br".toByteArray(),
                )
                "/nested-gzip" -> RawHttpResponse(
                    200,
                    mapOf("Content-Type" to "text/plain", "Content-Encoding" to "gzip, gzip"),
                    normalGzip,
                )
                else -> RawHttpResponse(404, emptyMap(), ByteArray(0))
            }
        }.use { server ->
            val client = SafeHttpClient(
                defaultConfig = loopbackConfig(
                    maxWireBytes = 64L * 1024L,
                    maxDecompressedBytes = 64L * 1024L,
                ),
                dnsResolver = loopbackDns(),
            )

            val rGzip = assertSuccess(client.get("http://127.0.0.1:${server.port}/gzip-ok"))
            assertEquals(normalText, rGzip.body)
            assertEquals(normalGzip.size.toLong(), rGzip.wireBytesRead)
            assertEquals(normalText.toByteArray(Charsets.UTF_8).size.toLong(), rGzip.decompressedBytesRead)

            val rDeflate = assertSuccess(client.get("http://127.0.0.1:${server.port}/deflate-ok"))
            assertEquals(normalText, rDeflate.body)
            assertEquals(normalDeflate.size.toLong(), rDeflate.wireBytesRead)
            assertEquals(normalText.toByteArray(Charsets.UTF_8).size.toLong(), rDeflate.decompressedBytesRead)

            // Gzip & Deflate bombs MUST fail with DECOMPRESSED_SIZE_LIMIT_EXCEEDED!
            assertFailure(
                client.get("http://127.0.0.1:${server.port}/gzip-bomb"),
                ErrorCode.DECOMPRESSED_SIZE_LIMIT_EXCEEDED,
            )
            assertFailure(
                client.get("http://127.0.0.1:${server.port}/deflate-bomb"),
                ErrorCode.DECOMPRESSED_SIZE_LIMIT_EXCEEDED,
            )

            // Unsupported & nested encodings MUST fail BEFORE decompression!
            assertFailure(
                client.get("http://127.0.0.1:${server.port}/br"),
                ErrorCode.UNSUPPORTED_CONTENT_ENCODING,
            )
            assertFailure(
                client.get("http://127.0.0.1:${server.port}/nested-gzip"),
                ErrorCode.UNSUPPORTED_CONTENT_ENCODING,
            )
        }
    }

    @Test
    fun wireByteCap_allowsExactCapAndRejectsOverflowWithAndWithoutContentLength() {
        val exactPayload = ByteArray(16 * 1024) { 'x'.code.toByte() }
        val overflowPayload = ByteArray(16 * 1024 + 1) { 'y'.code.toByte() }

        LoopbackHttpServer { req ->
            when (req.path) {
                "/exact" -> RawHttpResponse(
                    200,
                    mapOf("Content-Type" to "text/plain"),
                    exactPayload,
                    omitContentLength = true,
                )
                "/overflow-declared" -> RawHttpResponse(
                    200,
                    mapOf("Content-Type" to "text/plain"),
                    overflowPayload,
                    omitContentLength = false,
                )
                "/overflow-streamed" -> RawHttpResponse(
                    200,
                    mapOf("Content-Type" to "text/plain"),
                    overflowPayload,
                    omitContentLength = true,
                )
                else -> RawHttpResponse(404, emptyMap(), ByteArray(0))
            }
        }.use { server ->
            val client = SafeHttpClient(
                defaultConfig = loopbackConfig(
                    maxWireBytes = 16L * 1024L,
                    maxDecompressedBytes = 64L * 1024L,
                ),
                dnsResolver = loopbackDns(),
            )

            val ok = assertSuccess(client.get("http://127.0.0.1:${server.port}/exact"))
            assertEquals(16L * 1024L, ok.wireBytesRead)
            assertEquals(16 * 1024, ok.body.length)

            assertFailure(
                client.get("http://127.0.0.1:${server.port}/overflow-declared"),
                ErrorCode.WIRE_SIZE_LIMIT_EXCEEDED,
            )
            assertFailure(
                client.get("http://127.0.0.1:${server.port}/overflow-streamed"),
                ErrorCode.WIRE_SIZE_LIMIT_EXCEEDED,
            )
        }
    }

    // -------------------------------------------------------------------------
    // IP-literal URL, Host header preservation, IPv6 brackets, TLS pinning & budget
    // -------------------------------------------------------------------------

    @Test
    fun ipLiteralConnection_preservesHostHeaderAndWiresPinnedTlsForIpv4AndIpv6() {
        val publicV4 = ipv4(93, 184, 216, 34)
        val secondaryV4 = ipv4(151, 101, 1, 69)
        val publicV6 = ipv6(0x2606, 0x2800, 0x0220, 0x0001, 0x0248, 0x1893, 0x25C8, 0x1946)
        val dns = SsrfGuard.DnsResolver { host ->
            when (host) {
                "example.com" -> listOf(publicV4, secondaryV4)
                "v6.example.com" -> listOf(publicV6)
                else -> throw UnknownHostException(host)
            }
        }

        val openedUrls = mutableListOf<URL>()
        val openedConnections = mutableListOf<FakeHttpsConnection>()
        val opener = ConnectionOpener { url, _ ->
            openedUrls += url
            val conn = FakeHttpsConnection(url, responseBody = """{"ok":true}""")
            openedConnections += conn
            conn
        }

        val verifiedHosts = mutableListOf<String>()
        val client = SafeHttpClient(
            defaultConfig = Config(
                ssrfPolicy = SsrfGuard.Policy.remote(allowedPorts = setOf(443, 8443)),
            ),
            dnsResolver = dns,
            connectionOpener = opener,
            baseHostnameVerifier = HostnameVerifier { host, _ ->
                verifiedHosts += host
                true
            },
        )

        // 1. Default HTTPS port 443 -> Host omits :443, URL uses raw IPv4 literal
        val r1 = assertSuccess(client.get("https://example.com/docs/page%201?a=1#frag"))
        assertEquals("""{"ok":true}""", r1.body)
        assertEquals("https://93.184.216.34/docs/page%201?a=1", openedUrls[0].toString())
        val c1 = openedConnections[0]
        assertFalse(c1.instanceFollowRedirects)
        assertEquals("example.com", c1.recordedRequestHeaders["Host"])
        assertEquals("gzip, deflate", c1.recordedRequestHeaders["Accept-Encoding"])
        val sf1 = c1.sslSocketFactory as PinnedIpSslSocketFactory
        assertEquals("example.com", sf1.originalHost)
        assertArrayEquals(publicV4.address, sf1.pinnedAddress.address)
        assertEquals(2, sf1.allowedAddresses.size)
        assertEquals(443, sf1.pinnedPort)
        assertTrue(c1.hostnameVerifier.verify("93.184.216.34", null))
        assertEquals(listOf("example.com"), verifiedHosts)

        // 2. Non-default HTTPS port 8443 -> Host includes :8443, URL includes :8443
        assertSuccess(client.get("https://example.com:8443/api"))
        assertEquals("https://93.184.216.34:8443/api", openedUrls[1].toString())
        val c2 = openedConnections[1]
        assertEquals("example.com:8443", c2.recordedRequestHeaders["Host"])
        val sf2 = c2.sslSocketFactory as PinnedIpSslSocketFactory
        assertEquals(8443, sf2.pinnedPort)

        // 3. IPv6 address -> IP-literal URL brackets IPv6, Host preserves logical hostname
        assertSuccess(client.get("https://v6.example.com/v6"))
        assertEquals("https://[2606:2800:220:1:248:1893:25c8:1946]/v6", openedUrls[2].toString())
        val c3 = openedConnections[2]
        assertEquals("v6.example.com", c3.recordedRequestHeaders["Host"])
        val sf3 = c3.sslSocketFactory as PinnedIpSslSocketFactory
        assertEquals("v6.example.com", sf3.originalHost)
        assertArrayEquals(publicV6.address, sf3.pinnedAddress.address)
        assertEquals(443, sf3.pinnedPort)
    }

    @Test
    fun loopbackIpLiteral_setsHostHeaderForLocalhostOnRealServerRoundTrip() {
        LoopbackHttpServer {
            RawHttpResponse(200, mapOf("Content-Type" to "text/plain"), "hello-host".toByteArray())
        }.use { server ->
            var observedUrl: URL? = null
            var observedHostProperty: String? = null
            // Note: Android's com.android.okhttp preserves setRequestProperty("Host", ...)
            // on the wire, whereas desktop JVM sun.net.www.protocol.http.HttpURLConnection
            // drops "Host" unless -Dsun.net.http.allowRestrictedHeaders=true is set prior
            // to class load. This spy verifies the exact IP-literal URL and Host header
            // passed to HttpURLConnection during a live loopback ServerSocket round-trip.
            val spyOpener = ConnectionOpener { url, target ->
                observedUrl = url
                val real = SafeHttpClient.DefaultConnectionOpener.open(url, target)
                // Wrap minimally by inspecting request property right after configure via a delegating opener
                object : HttpURLConnection(url) {
                    override fun setRequestProperty(key: String?, value: String?) {
                        if (key.equals("Host", ignoreCase = true)) {
                            observedHostProperty = value
                        }
                        real.setRequestProperty(key, value)
                    }
                    override fun setInstanceFollowRedirects(followRedirects: Boolean) { real.instanceFollowRedirects = followRedirects }
                    override fun setUseCaches(usecaches: Boolean) { real.useCaches = usecaches }
                    override fun setConnectTimeout(timeout: Int) { real.connectTimeout = timeout }
                    override fun setReadTimeout(timeout: Int) { real.readTimeout = timeout }
                    override fun setRequestMethod(method: String?) { real.requestMethod = method }
                    override fun getResponseCode(): Int = real.responseCode
                    override fun getHeaderField(name: String?): String? = real.getHeaderField(name)
                    override fun getHeaderFields(): MutableMap<String, MutableList<String>> = real.headerFields
                    override fun getInputStream(): InputStream = real.inputStream
                    override fun disconnect() = real.disconnect()
                    override fun usingProxy(): Boolean = real.usingProxy()
                    override fun connect() = real.connect()
                }
            }

            val client = SafeHttpClient(
                defaultConfig = loopbackConfig(),
                dnsResolver = loopbackDns(),
                connectionOpener = spyOpener,
            )
            val resp = assertSuccess(client.get("http://localhost:${server.port}/ping"))
            assertEquals("hello-host", resp.body)
            assertEquals("http://127.0.0.1:${server.port}/ping", observedUrl.toString())
            assertEquals("localhost:${server.port}", observedHostProperty)
        }
    }

    @Test
    fun totalWallClockBudget_abortsWhenClockAdvancesPastDeadline() {
        val nowNanos = AtomicLong(1_000_000_000L)
        val dns = SsrfGuard.DnsResolver { listOf(ipv4(93, 184, 216, 34)) }
        val opener = ConnectionOpener { url, _ ->
            // Advance clock by 500ms while reading each chunk; total budget is 200ms.
            FakeHttpsConnection(
                url = url,
                responseBody = "0123456789".repeat(2000),
                onReadChunk = { nowNanos.addAndGet(500_000_000L) },
            )
        }
        val client = SafeHttpClient(
            defaultConfig = Config(totalBudgetMs = 200L),
            dnsResolver = dns,
            connectionOpener = opener,
            clockNanos = { nowNanos.get() },
        )

        assertFailure(client.get("https://example.com/slow"), ErrorCode.TIMEOUT)
    }

    @Test
    fun formatHostHeader_bracketsIpv6AndIncludesOnlyNonDefaultPorts() {
        val v6Target = SsrfGuard.ValidatedTarget(
            uri = java.net.URI("http://[::1]:9000/mcp"),
            scheme = "http",
            host = "::1",
            port = 9000,
            resolvedAddresses = listOf(ipv6(0, 0, 0, 0, 0, 0, 0, 1)),
            pinnedAddress = ipv6(0, 0, 0, 0, 0, 0, 0, 1),
        )
        assertEquals("[::1]:9000", SafeHttpClient.formatHostHeader(v6Target))
        assertEquals("[::1]", SafeHttpClient.formatHostHeader(v6Target.copy(port = 80)))
    }

    @Test
    fun gzipWireCap_rejectsCompressedStreamExceedingWireLimitBeforeDecompressing() {
        // Pseudo-random incompressible bytes so compressed wire payload > 8 KiB
        val rng = java.util.Random(42L)
        val raw = ByteArray(16 * 1024).also { rng.nextBytes(it) }
        val gzipped = gzipBytes(raw)
        assertTrue("Expected gzipped random payload > 8 KiB, got ${gzipped.size}", gzipped.size > 8 * 1024)

        LoopbackHttpServer {
            RawHttpResponse(
                status = 200,
                headers = mapOf("Content-Type" to "text/plain", "Content-Encoding" to "gzip"),
                body = gzipped,
                omitContentLength = true,
            )
        }.use { server ->
            val client = SafeHttpClient(
                defaultConfig = loopbackConfig(
                    maxWireBytes = 8L * 1024L,
                    maxDecompressedBytes = 64L * 1024L,
                ),
                dnsResolver = loopbackDns(),
            )
            assertFailure(
                client.get("http://127.0.0.1:${server.port}/big-gzip"),
                ErrorCode.WIRE_SIZE_LIMIT_EXCEEDED,
            )
        }
    }

    @Test
    fun request_rejectsHeaderInjectionInvalidMethodsAndBadConfig() {
        val client = SafeHttpClient(defaultConfig = loopbackConfig(), dnsResolver = loopbackDns())
        try {
            client.get("http://127.0.0.1:9999/", headers = mapOf("X-Test" to "ok\r\nEvil: injected"))
            fail("Expected IllegalArgumentException on CRLF header injection")
        } catch (_: IllegalArgumentException) {
            // expected
        }
        try {
            client.get("http://127.0.0.1:9999/", headers = mapOf("X-Test" to "non-ascii-\u00E9"))
            fail("Expected IllegalArgumentException on non-ASCII header value")
        } catch (_: IllegalArgumentException) {
            // expected
        }
        try {
            client.request("http://127.0.0.1:9999/", method = "TRACE")
            fail("Expected IllegalArgumentException on unsupported HTTP method")
        } catch (_: IllegalArgumentException) {
            // expected
        }
        try {
            Config(maxWireBytes = Long.MAX_VALUE)
            fail("Expected IllegalArgumentException on maxWireBytes == Long.MAX_VALUE")
        } catch (_: IllegalArgumentException) {
            // expected
        }
        try {
            Config(userAgent = "Bad\r\nAgent")
            fail("Expected IllegalArgumentException on invalid userAgent")
        } catch (_: IllegalArgumentException) {
            // expected
        }
    }

    @Test
    fun redirects_postMethodTransitionsCrossOriginBodyReplayAndProxyAuthStripping() {
        val originBMethods = CopyOnWriteArrayList<String>()
        val originBBodies = CopyOnWriteArrayList<String>()
        val originBSawAuth = AtomicBoolean(false)
        val originBSawProxyAuth = AtomicBoolean(false)
        val originBSawCookie = AtomicBoolean(false)

        LoopbackHttpServer { req ->
            originBMethods.add(req.method)
            originBBodies.add(req.body)
            if (req.headers.containsKey("authorization")) originBSawAuth.set(true)
            if (req.headers.containsKey("proxy-authorization")) originBSawProxyAuth.set(true)
            if (req.headers.containsKey("cookie")) originBSawCookie.set(true)
            RawHttpResponse(200, mapOf("Content-Type" to "text/plain"), "b:${req.method}:${req.body}".toByteArray())
        }.use { serverB ->
            LoopbackHttpServer { req ->
                when (req.path) {
                    "/post-301-cross" -> RawHttpResponse(301, mapOf("Location" to "http://127.0.0.1:${serverB.port}/dest"), ByteArray(0))
                    "/post-302-cross" -> RawHttpResponse(302, mapOf("Location" to "http://127.0.0.1:${serverB.port}/dest"), ByteArray(0))
                    "/post-303-cross" -> RawHttpResponse(303, mapOf("Location" to "http://127.0.0.1:${serverB.port}/dest"), ByteArray(0))
                    "/post-307-same" -> RawHttpResponse(307, mapOf("Location" to "/echo"), ByteArray(0))
                    "/post-308-same" -> RawHttpResponse(308, mapOf("Location" to "/echo"), ByteArray(0))
                    "/post-307-cross" -> RawHttpResponse(307, mapOf("Location" to "http://127.0.0.1:${serverB.port}/never"), ByteArray(0))
                    "/post-308-cross" -> RawHttpResponse(308, mapOf("Location" to "http://127.0.0.1:${serverB.port}/never"), ByteArray(0))
                    "/put-302-cross" -> RawHttpResponse(302, mapOf("Location" to "http://127.0.0.1:${serverB.port}/never"), ByteArray(0))
                    "/echo" -> RawHttpResponse(200, mapOf("Content-Type" to "text/plain"), "a:${req.method}:${req.body}".toByteArray())
                    else -> RawHttpResponse(404, emptyMap(), ByteArray(0))
                }
            }.use { serverA ->
                val client = SafeHttpClient(defaultConfig = loopbackConfig(), dnsResolver = loopbackDns())
                val payload = """{"secret":"body"}""".toByteArray(Charsets.UTF_8)
                val sensitiveHeaders = mapOf(
                    "Authorization" to "Bearer secret",
                    "Proxy-Authorization" to "Basic cHJveHk=",
                    "Cookie" to "sid=xyz",
                )

                // POST + 301/302/303 cross-origin -> converted to GET, body dropped, ALL sensitive headers stripped
                for (path in listOf("/post-301-cross", "/post-302-cross", "/post-303-cross")) {
                    val r = assertSuccess(
                        client.request(
                            url = "http://localhost:${serverA.port}$path",
                            method = "POST",
                            headers = sensitiveHeaders,
                            requestBody = payload,
                        )
                    )
                    assertEquals("b:GET:", r.body)
                }
                assertFalse("Cross-origin redirect MUST strip Authorization", originBSawAuth.get())
                assertFalse("Cross-origin redirect MUST strip Proxy-Authorization", originBSawProxyAuth.get())
                assertFalse("Cross-origin redirect MUST strip Cookie", originBSawCookie.get())

                // POST + 307/308 same-origin -> preserves POST + body
                for (path in listOf("/post-307-same", "/post-308-same")) {
                    val r = assertSuccess(
                        client.request(
                            url = "http://localhost:${serverA.port}$path",
                            method = "POST",
                            requestBody = payload,
                        )
                    )
                    assertEquals("""a:POST:{"secret":"body"}""", r.body)
                }

                // Cross-origin redirects that would replay a request body MUST fail closed BEFORE connecting to origin B!
                val countBefore = originBMethods.size
                assertFailure(
                    client.request("http://localhost:${serverA.port}/post-307-cross", "POST", requestBody = payload),
                    ErrorCode.INVALID_REDIRECT,
                )
                assertFailure(
                    client.request("http://localhost:${serverA.port}/post-308-cross", "POST", requestBody = payload),
                    ErrorCode.INVALID_REDIRECT,
                )
                assertFailure(
                    client.request("http://localhost:${serverA.port}/put-302-cross", "PUT", requestBody = payload),
                    ErrorCode.INVALID_REDIRECT,
                )
                assertEquals("Origin B must NEVER receive replayed cross-origin body", countBefore, originBMethods.size)
            }
        }
    }

    @Test
    fun redirects_rejectsHttpsToHttpDowngradeEvenInExplicitLoopbackMode() {
        var hopCount = 0
        val opener = ConnectionOpener { url, _ ->
            hopCount++
            FakeHttpsConnection(
                url = url,
                responseBody = "",
                responseStatus = 302,
                responseHeaders = mapOf("Location" to listOf("http://127.0.0.1:9000/downgraded")),
            )
        }
        val client = SafeHttpClient(
            defaultConfig = loopbackConfig(),
            dnsResolver = loopbackDns(),
            connectionOpener = opener,
        )

        val failure = assertFailure(
            client.get("https://127.0.0.1:9443/start"),
            ErrorCode.INVALID_REDIRECT,
        )
        assertEquals(302, failure.httpStatus)
        assertEquals("Must not open a second connection on https->http downgrade", 1, hopCount)
    }

    @Test
    fun duplicateHeaders_rejectsMultipleLocationAndMultipleContentTypeHeaders() {
        LoopbackHttpServer { req ->
            when (req.path) {
                "/dup-location" -> RawHttpResponse(
                    status = 302,
                    headers = emptyMap(),
                    body = ByteArray(0),
                    extraHeaderLines = listOf(
                        "Location" to "/a",
                        "Location" to "/b",
                    ),
                )
                "/dup-ct" -> RawHttpResponse(
                    status = 200,
                    headers = emptyMap(),
                    body = "ambiguous".toByteArray(),
                    extraHeaderLines = listOf(
                        "Content-Type" to "text/plain",
                        "Content-Type" to "application/octet-stream",
                    ),
                )
                else -> RawHttpResponse(404, emptyMap(), ByteArray(0))
            }
        }.use { server ->
            val client = SafeHttpClient(defaultConfig = loopbackConfig(), dnsResolver = loopbackDns())
            assertFailure(
                client.get("http://127.0.0.1:${server.port}/dup-location"),
                ErrorCode.INVALID_REDIRECT,
            )
            assertFailure(
                client.get("http://127.0.0.1:${server.port}/dup-ct"),
                ErrorCode.DISALLOWED_CONTENT_TYPE,
            )
        }
    }

    @Test
    fun headAnd204_succeedWithEmptyBodyAndHeadPreservedOn303() {
        val methodsSeen = CopyOnWriteArrayList<String>()
        LoopbackHttpServer { req ->
            methodsSeen.add("${req.method}:${req.path}")
            when (req.path) {
                "/head-303" -> RawHttpResponse(303, mapOf("Location" to "/head-target"), ByteArray(0))
                "/head-target" -> RawHttpResponse(200, mapOf("Content-Type" to "text/plain"), ByteArray(0))
                "/no-content" -> RawHttpResponse(204, emptyMap(), ByteArray(0))
                else -> RawHttpResponse(404, emptyMap(), ByteArray(0))
            }
        }.use { server ->
            val client = SafeHttpClient(defaultConfig = loopbackConfig(), dnsResolver = loopbackDns())

            val rHead = assertSuccess(client.request("http://127.0.0.1:${server.port}/head-303", method = "HEAD"))
            assertEquals(200, rHead.statusCode)
            assertEquals("", rHead.body)
            assertEquals(1, rHead.redirectCount)
            assertEquals(listOf("HEAD:/head-303", "HEAD:/head-target"), methodsSeen.toList())

            val r204 = assertSuccess(client.get("http://127.0.0.1:${server.port}/no-content"))
            assertEquals(204, r204.statusCode)
            assertEquals("", r204.body)
            assertEquals(0L, r204.wireBytesRead)
        }
    }

    @Test
    fun slowLorisGzipHeader_abortsInsideGzipInputStreamConstructorOnBudgetExpiry() {
        val nowNanos = AtomicLong(1_000_000_000L)
        val dns = SsrfGuard.DnsResolver { listOf(ipv4(93, 184, 216, 34)) }
        val validGzip = gzipBytes("hello gzip slow loris".toByteArray(Charsets.UTF_8))
        var connRef: FakeHttpsConnection? = null
        val opener = ConnectionOpener { url, _ ->
            // Advance clock 100ms on every single-byte read inside GZIPInputStream header parsing;
            // totalBudgetMs = 250ms, so reading the 10-byte gzip header exceeds budget immediately.
            FakeHttpsConnection(
                url = url,
                rawBodyBytes = validGzip,
                responseHeaders = mapOf(
                    "Content-Type" to listOf("text/plain; charset=utf-8"),
                    "Content-Encoding" to listOf("gzip"),
                ),
                onReadChunk = { nowNanos.addAndGet(100_000_000L) },
            ).also { connRef = it }
        }

        val client = SafeHttpClient(
            defaultConfig = Config(totalBudgetMs = 250L),
            dnsResolver = dns,
            connectionOpener = opener,
            clockNanos = { nowNanos.get() },
        )

        val failure = assertFailure(client.get("https://example.com/slow-gzip"), ErrorCode.TIMEOUT)
        assertEquals(200, failure.httpStatus)
        assertTrue("Connection must be disconnected immediately on budget abort", connRef!!.disconnected)
    }

    @Test
    fun multiAddressFallback_prefersIpv4FirstCapsConnectTimeoutAndFallsBackToIpv6() {
        val publicV6 = ipv6(0x2606, 0x4700, 0, 0, 0, 0, 0x6812, 0x0E3B)
        val publicV4 = ipv4(104, 18, 14, 59)
        val dns = SsrfGuard.DnsResolver { listOf(publicV6, publicV4) }

        // 1. When DNS returns [IPv6, IPv4], IPv4 is tried FIRST so a blackholed IPv6 AAAA does not stall.
        val attemptedFirstRun = mutableListOf<String>()
        val capturedTimeouts = mutableListOf<Int>()
        val openerIpv4Ok = ConnectionOpener { url, _ ->
            attemptedFirstRun += url.toString()
            object : FakeHttpsConnection(url, responseBody = """{"ok":true}""") {
                override fun getOutputStream(): OutputStream = ByteArrayOutputStream()
                override fun setConnectTimeout(timeout: Int) {
                    super.setConnectTimeout(timeout)
                    capturedTimeouts += timeout
                }
            }
        }
        val client1 = SafeHttpClient(
            defaultConfig = Config(connectTimeoutMs = 10_000),
            dnsResolver = dns,
            connectionOpener = openerIpv4Ok,
        )
        val resp1 = assertSuccess(
            client1.request(
                url = "https://dual.example.com/mcp",
                method = "POST",
                requestBody = """{"q":"news"}""".toByteArray(Charsets.UTF_8),
            )
        )
        assertEquals("""{"ok":true}""", resp1.body)
        assertEquals(listOf("https://104.18.14.59/mcp"), attemptedFirstRun)
        assertEquals(listOf(SafeHttpClient.MULTI_CANDIDATE_CONNECT_TIMEOUT_CAP_MS), capturedTimeouts)

        // 2. When primary IPv4 connect fails, falls back cleanly to validated IPv6 with pinned TLS factory.
        val attemptedUrls = mutableListOf<String>()
        var lastFactory: PinnedIpSslSocketFactory? = null
        val opener = ConnectionOpener { url, _ ->
            attemptedUrls += url.toString()
            if (!url.host.contains(':')) {
                object : FakeHttpsConnection(url) {
                    override fun getOutputStream(): OutputStream {
                        throw IOException("ENETUNREACH (IPv4 unreachable)")
                    }
                    override fun getResponseCode(): Int {
                        throw IOException("ENETUNREACH (IPv4 unreachable)")
                    }
                }
            } else {
                object : FakeHttpsConnection(url, responseBody = """{"ok":"v6"}""") {
                    override fun getOutputStream(): OutputStream = ByteArrayOutputStream()
                    override fun setSSLSocketFactory(sf: SSLSocketFactory?) {
                        super.setSSLSocketFactory(sf)
                        lastFactory = sf as? PinnedIpSslSocketFactory
                    }
                }
            }
        }

        val client2 = SafeHttpClient(
            defaultConfig = Config(),
            dnsResolver = dns,
            connectionOpener = opener,
        )

        val resp2 = assertSuccess(
            client2.request(
                url = "https://dual.example.com/mcp",
                method = "POST",
                requestBody = """{"q":"news"}""".toByteArray(Charsets.UTF_8),
            )
        )
        assertEquals("""{"ok":"v6"}""", resp2.body)
        assertEquals(
            listOf(
                "https://104.18.14.59/mcp",
                "https://[2606:4700:0:0:0:0:6812:e3b]/mcp",
            ),
            attemptedUrls,
        )
        assertNotNull(lastFactory)
        assertEquals("dual.example.com", lastFactory!!.originalHost)
        assertArrayEquals(publicV6.address, lastFactory!!.pinnedAddress.address)
    }

    @Test
    fun vpnFakeIpAndSystemProxyApplyOnlyToTrustedSearchHosts() {
        val fakeIp = ipv4(198, 18, 0, 55)
        val dns = SsrfGuard.DnsResolver { listOf(fakeIp) }

        val vpnClient = SafeHttpClient(
            defaultConfig = Config(allowVpnFakeIp = true),
            dnsResolver = dns,
            connectionOpener = ConnectionOpener { url, _ ->
                FakeHttpsConnection(url, responseBody = """{"ok":"vpn"}""")
            },
            vpnActiveProvider = { true },
            systemProxyActiveProvider = { false },
        )
        assertEquals("""{"ok":"vpn"}""", assertSuccess(vpnClient.get("https://search.parallel.ai/mcp")).body)
        // Untrusted host must remain SSRF_BLOCKED even with allowVpnFakeIp=true and active VPN.
        assertFailure(vpnClient.get("https://untrusted.example.com/page"), ErrorCode.SSRF_BLOCKED)

        // System proxy routes ONLY trusted search hosts when enabled and active; untrusted hosts stay on strict DNS SSRF guard.
        val proxiedHosts = mutableListOf<String>()
        val proxyClient = SafeHttpClient(
            defaultConfig = Config(useSystemProxyIfTrusted = true),
            dnsResolver = SsrfGuard.DnsResolver { throw java.net.UnknownHostException("proxy-only DNS") },
            connectionOpener = ConnectionOpener { url, _ -> FakeHttpsConnection(url) },
            vpnActiveProvider = { false },
            systemProxyActiveProvider = { true },
            proxyConnectionOpener = SafeHttpClient.ProxyConnectionOpener { url, target ->
                proxiedHosts += target.host
                FakeHttpsConnection(url, responseBody = """{"ok":"proxy"}""")
            },
        )
        assertEquals("""{"ok":"proxy"}""", assertSuccess(proxyClient.get("https://mcp.exa.ai/mcp")).body)
        assertEquals(listOf("mcp.exa.ai"), proxiedHosts)
        assertFailure(proxyClient.get("https://untrusted.example.com/page"), ErrorCode.SSRF_BLOCKED)
        assertEquals(listOf("mcp.exa.ai"), proxiedHosts)
    }

    @Test
    fun multiAddressFallback_doesNotReplayPostAfterBodyWasWritten() {
        val ip1 = ipv4(104, 18, 7, 160)
        val ip2 = ipv4(104, 18, 6, 160)
        val dns = SsrfGuard.DnsResolver { listOf(ip1, ip2) }

        val attemptedUrls = mutableListOf<String>()
        val opener = ConnectionOpener { url, _ ->
            attemptedUrls += url.toString()
            object : FakeHttpsConnection(url) {
                override fun getOutputStream(): OutputStream = ByteArrayOutputStream()
                override fun getResponseCode(): Int {
                    throw IOException("Connection reset after POST write")
                }
            }
        }

        val client = SafeHttpClient(
            defaultConfig = Config(),
            dnsResolver = dns,
            connectionOpener = opener,
        )

        assertFailure(
            client.request(
                url = "https://api.example.com/mcp",
                method = "POST",
                requestBody = """{"q":"news"}""".toByteArray(Charsets.UTF_8),
            ),
            ErrorCode.NETWORK_ERROR,
        )
        assertEquals(listOf("https://104.18.7.160/mcp"), attemptedUrls)
    }

    @Test
    fun dnsResolutionIsBoundedByDeadlineAndConnectTimeoutAndRespectsCoroutineCancellation() = runBlocking {
        // 1) deadlineNanos computed BEFORE DNS resolution: DNS consuming totalBudgetMs returns TIMEOUT with 0 socket opens.
        val nowNanos = AtomicLong(1_000_000_000L)
        val socketOpens = AtomicInteger(0)
        val fakeClockDnsClient = SafeHttpClient(
            defaultConfig = Config(connectTimeoutMs = 5_000, totalBudgetMs = 200L),
            dnsResolver = SsrfGuard.DnsResolver {
                nowNanos.addAndGet(250_000_000L) // 250ms > 200ms budget
                listOf(ipv4(93, 184, 216, 34))
            },
            connectionOpener = ConnectionOpener { url, _ ->
                socketOpens.incrementAndGet()
                FakeHttpsConnection(url, responseBody = """{"ok":true}""")
            },
            clockNanos = { nowNanos.get() },
        )
        assertFailure(fakeClockDnsClient.get("https://slow-dns.example.com/doc"), ErrorCode.TIMEOUT)
        assertEquals(0, socketOpens.get())

        // 2) Real wall-clock hung DNS is bounded by min(connectTimeoutMs, remainingBudgetMs).
        val releaseHungDns = CountDownLatch(1)
        try {
            val hungDnsClient = SafeHttpClient(
                defaultConfig = Config(connectTimeoutMs = 120, totalBudgetMs = 5_000L),
                dnsResolver = SsrfGuard.DnsResolver {
                    releaseHungDns.await(5, TimeUnit.SECONDS)
                    listOf(ipv4(93, 184, 216, 34))
                },
                connectionOpener = ConnectionOpener { url, _ ->
                    socketOpens.incrementAndGet()
                    FakeHttpsConnection(url)
                },
            )
            val startMs = System.nanoTime() / 1_000_000L
            assertFailure(hungDnsClient.get("https://hung-dns.example.com/doc"), ErrorCode.TIMEOUT)
            val elapsedMs = (System.nanoTime() / 1_000_000L) - startMs
            assertTrue("Expected DNS timeout near 120ms (<1200ms), took ${elapsedMs}ms", elapsedMs < 1_200L)
            assertEquals(0, socketOpens.get())

            // 3) Coroutine cancellation interrupts hung DNS immediately via getSuspend.
            val enteredDns = CountDownLatch(1)
            val cancelClient = SafeHttpClient(
                defaultConfig = Config(connectTimeoutMs = 10_000, totalBudgetMs = 15_000L),
                dnsResolver = SsrfGuard.DnsResolver {
                    enteredDns.countDown()
                    releaseHungDns.await(15, TimeUnit.SECONDS)
                    listOf(ipv4(93, 184, 216, 34))
                },
                connectionOpener = ConnectionOpener { url, _ -> FakeHttpsConnection(url) },
            )
            val cancelStartMs = System.nanoTime() / 1_000_000L
            val deferred = async(Dispatchers.Default) {
                cancelClient.getSuspend("https://cancel-dns.example.com/doc", dispatcher = Dispatchers.IO)
            }
            assertTrue("DNS resolver did not start in time", enteredDns.await(2, TimeUnit.SECONDS))
            deferred.cancel()
            try {
                deferred.await()
                fail("Expected CancellationException when cancelling hung DNS getSuspend")
            } catch (_: CancellationException) {
                // Expected.
            }
            val cancelElapsedMs = (System.nanoTime() / 1_000_000L) - cancelStartMs
            assertTrue("Expected immediate DNS cancellation (<1200ms), took ${cancelElapsedMs}ms", cancelElapsedMs < 1_200L)
        } finally {
            releaseHungDns.countDown()
        }
    }

    @Test
    fun sniffsBomAndHtmlMetaCharsetIncludingGb2312GbkMappingWhenHeaderOmitsCharset() {
        val gbCharset = Charset.forName("GB18030")
        val utf8Bom = byteArrayOf(0xEF.toByte(), 0xBB.toByte(), 0xBF.toByte())
        val utf16BeBom = byteArrayOf(0xFE.toByte(), 0xFF.toByte())
        val utf16LeBom = byteArrayOf(0xFF.toByte(), 0xFE.toByte())

        val htmlGb2312 = "<!doctype html><html><head><!-- <meta charset=\"iso-8859-1\"> -->" +
            "<meta charset=\"gb2312\"><title>中文标题</title></head><body>端侧大模型推理</body></html>"
        val htmlHttpEquivGbk = "<html><head>" +
            "<meta content='text/html; charset=gbk' http-equiv='Content-Type'>" +
            "</head><body>混合专家模型加速</body></html>"
        val htmlLateMetaPast2048 = "<html><head>" + " ".repeat(2_200) +
            "<meta charset=\"iso-8859-1\"></head><body>默认UTF8文本</body></html>"

        LoopbackHttpServer { req ->
            when (req.path) {
                "/bom-utf8" -> RawHttpResponse(
                    status = 200,
                    headers = mapOf("Content-Type" to "text/plain"),
                    body = utf8Bom + "BOM UTF-8 你好".toByteArray(Charsets.UTF_8),
                )
                "/bom-utf16be" -> RawHttpResponse(
                    status = 200,
                    headers = mapOf("Content-Type" to "text/plain"),
                    body = utf16BeBom + "BOM UTF-16BE 世界".toByteArray(Charsets.UTF_16BE),
                )
                "/bom-utf16le" -> RawHttpResponse(
                    status = 200,
                    headers = mapOf("Content-Type" to "text/html"),
                    body = utf16LeBom + "<p>BOM UTF-16LE 测试</p>".toByteArray(Charsets.UTF_16LE),
                )
                "/meta-gb2312" -> RawHttpResponse(
                    status = 200,
                    headers = mapOf("Content-Type" to "text/html"),
                    body = htmlGb2312.toByteArray(gbCharset),
                )
                "/meta-gbk-equiv" -> RawHttpResponse(
                    status = 200,
                    headers = mapOf("Content-Type" to "text/html"),
                    body = htmlHttpEquivGbk.toByteArray(gbCharset),
                )
                "/meta-late" -> RawHttpResponse(
                    status = 200,
                    headers = mapOf("Content-Type" to "text/html"),
                    body = htmlLateMetaPast2048.toByteArray(Charsets.UTF_8),
                )
                else -> RawHttpResponse(404, mapOf("Content-Type" to "text/plain"), ByteArray(0))
            }
        }.use { server ->
            val client = SafeHttpClient(defaultConfig = loopbackConfig(), dnsResolver = loopbackDns())

            val rUtf8Bom = assertSuccess(client.get("http://127.0.0.1:${server.port}/bom-utf8"))
            assertEquals("UTF-8", rUtf8Bom.charsetName)
            assertEquals("BOM UTF-8 你好", rUtf8Bom.body)
            assertFalse(rUtf8Bom.body.startsWith("\uFEFF"))

            val rUtf16Be = assertSuccess(client.get("http://127.0.0.1:${server.port}/bom-utf16be"))
            assertEquals("UTF-16BE", rUtf16Be.charsetName)
            assertEquals("BOM UTF-16BE 世界", rUtf16Be.body)

            val rUtf16Le = assertSuccess(client.get("http://127.0.0.1:${server.port}/bom-utf16le"))
            assertEquals("UTF-16LE", rUtf16Le.charsetName)
            assertEquals("<p>BOM UTF-16LE 测试</p>", rUtf16Le.body)

            val rGb2312 = assertSuccess(client.get("http://127.0.0.1:${server.port}/meta-gb2312"))
            assertEquals("GB18030", rGb2312.charsetName)
            assertTrue(rGb2312.body.contains("中文标题"))
            assertTrue(rGb2312.body.contains("端侧大模型推理"))

            val rGbk = assertSuccess(client.get("http://127.0.0.1:${server.port}/meta-gbk-equiv"))
            assertEquals("GB18030", rGbk.charsetName)
            assertTrue(rGbk.body.contains("混合专家模型加速"))

            val rLate = assertSuccess(client.get("http://127.0.0.1:${server.port}/meta-late"))
            assertEquals("UTF-8", rLate.charsetName)
            assertTrue(rLate.body.contains("默认UTF8文本"))
        }
    }

    // -------------------------------------------------------------------------
    // Ephemeral loopback HTTP/1.1 ServerSocket test harness
    // -------------------------------------------------------------------------

    private data class ParsedRequest(
        val method: String,
        val path: String,
        val headers: Map<String, String>,
        val body: String = "",
    )

    private data class RawHttpResponse(
        val status: Int,
        val headers: Map<String, String>,
        val body: ByteArray,
        val omitContentLength: Boolean = false,
        val extraHeaderLines: List<Pair<String, String>> = emptyList(),
    )

    private class LoopbackHttpServer(
        private val handler: (ParsedRequest) -> RawHttpResponse,
    ) : Closeable {
        private val serverSocket = ServerSocket(0, 16, InetAddress.getByAddress(byteArrayOf(127, 0, 0, 1)))
        private val running = AtomicBoolean(true)
        private val executor = Executors.newCachedThreadPool()
        private val activeSockets = CopyOnWriteArrayList<Socket>()

        val port: Int get() = serverSocket.localPort

        init {
            executor.submit {
                while (running.get()) {
                    val client = try {
                        serverSocket.accept()
                    } catch (_: IOException) {
                        break
                    }
                    activeSockets.add(client)
                    executor.submit { handleClient(client) }
                }
            }
        }

        private fun handleClient(socket: Socket) {
            try {
                socket.soTimeout = 5_000
                val input = BufferedInputStream(socket.getInputStream())
                val requestLine = readLineCrlf(input) ?: return
                val parts = requestLine.split(' ')
                if (parts.size < 2) return
                val method = parts[0]
                val path = parts[1]
                val headers = LinkedHashMap<String, String>()
                while (true) {
                    val line = readLineCrlf(input) ?: break
                    if (line.isEmpty()) break
                    val colon = line.indexOf(':')
                    if (colon > 0) {
                        val k = line.substring(0, colon).trim().lowercase(Locale.ROOT)
                        val v = line.substring(colon + 1).trim()
                        headers[k] = v
                    }
                }
                val contentLength = headers["content-length"]?.toIntOrNull() ?: 0
                val bodyText = if (contentLength > 0) {
                    val buf = ByteArray(contentLength)
                    var offset = 0
                    while (offset < contentLength) {
                        val n = input.read(buf, offset, contentLength - offset)
                        if (n < 0) break
                        offset += n
                    }
                    String(buf, 0, offset, Charsets.UTF_8)
                } else {
                    ""
                }
                val resp = handler(ParsedRequest(method, path, headers, bodyText))
                writeResponse(socket.getOutputStream(), resp)
            } catch (_: IOException) {
                // Client disconnected early (e.g. wire-cap / gzip-bomb abort) — expected.
            } finally {
                activeSockets.remove(socket)
                try {
                    socket.close()
                } catch (_: IOException) {
                    // Ignore.
                }
            }
        }

        private fun readLineCrlf(input: InputStream): String? {
            val sb = StringBuilder()
            var sawAny = false
            while (true) {
                val b = input.read()
                if (b < 0) return if (sawAny) sb.toString() else null
                sawAny = true
                if (b == '\n'.code) {
                    if (sb.isNotEmpty() && sb[sb.length - 1] == '\r') {
                        sb.setLength(sb.length - 1)
                    }
                    return sb.toString()
                }
                sb.append(b.toChar())
            }
        }

        private fun writeResponse(out: OutputStream, resp: RawHttpResponse) {
            val sb = StringBuilder()
            sb.append("HTTP/1.1 ").append(resp.status).append(' ').append(reasonPhrase(resp.status)).append("\r\n")
            sb.append("Connection: close\r\n")
            if (!resp.omitContentLength) {
                sb.append("Content-Length: ").append(resp.body.size).append("\r\n")
            }
            for ((k, v) in resp.headers) {
                sb.append(k).append(": ").append(v).append("\r\n")
            }
            for ((k, v) in resp.extraHeaderLines) {
                sb.append(k).append(": ").append(v).append("\r\n")
            }
            sb.append("\r\n")
            out.write(sb.toString().toByteArray(Charsets.ISO_8859_1))
            if (resp.body.isNotEmpty()) {
                out.write(resp.body)
            }
            out.flush()
        }

        private fun reasonPhrase(code: Int): String = when (code) {
            200 -> "OK"
            204 -> "No Content"
            301 -> "Moved Permanently"
            302 -> "Found"
            303 -> "See Other"
            307 -> "Temporary Redirect"
            308 -> "Permanent Redirect"
            404 -> "Not Found"
            else -> "Status"
        }

        override fun close() {
            running.set(false)
            try {
                serverSocket.close()
            } catch (_: IOException) {
                // Ignore.
            }
            for (s in activeSockets) {
                try {
                    s.close()
                } catch (_: IOException) {
                    // Ignore.
                }
            }
            executor.shutdownNow()
        }
    }

    // -------------------------------------------------------------------------
    // Offline FakeHttpsConnection for verifying TLS + IP-literal wiring
    // -------------------------------------------------------------------------

    private open class FakeHttpsConnection(
        url: URL,
        private val responseBody: String = "",
        private val rawBodyBytes: ByteArray? = null,
        private val responseStatus: Int = 200,
        private val contentType: String = "application/json; charset=utf-8",
        private val responseHeaders: Map<String, List<String>>? = null,
        private val onReadChunk: (() -> Unit)? = null,
    ) : HttpsURLConnection(url) {
        val recordedRequestHeaders = LinkedHashMap<String, String>()
        var disconnected: Boolean = false

        private val effectiveHeaders: Map<String, List<String>> =
            responseHeaders ?: mapOf("Content-Type" to listOf(contentType))

        override fun setRequestProperty(key: String?, value: String?) {
            if (key != null && value != null) {
                recordedRequestHeaders[key] = value
            }
        }

        override fun getResponseCode(): Int = responseStatus

        override fun getHeaderField(name: String?): String? =
            effectiveHeaders.entries
                .firstOrNull { it.key.equals(name, ignoreCase = true) }
                ?.value
                ?.firstOrNull()

        override fun getHeaderFields(): MutableMap<String, MutableList<String>> =
            effectiveHeaders.mapValues { it.value.toMutableList() }.toMutableMap()

        override fun getInputStream(): InputStream {
            val bytes = rawBodyBytes ?: responseBody.toByteArray(Charsets.UTF_8)
            val base = ByteArrayInputStream(bytes)
            return object : InputStream() {
                override fun read(): Int {
                    onReadChunk?.invoke()
                    return base.read()
                }
                override fun read(b: ByteArray, off: Int, len: Int): Int {
                    onReadChunk?.invoke()
                    return base.read(b, off, len)
                }
            }
        }

        override fun disconnect() {
            disconnected = true
        }

        override fun usingProxy(): Boolean = false
        override fun connect() {}
        override fun getCipherSuite(): String = "TLS_AES_128_GCM_SHA256"
        override fun getLocalCertificates(): Array<Certificate>? = null
        override fun getServerCertificates(): Array<Certificate> = emptyArray()
    }
}
