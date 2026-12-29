package com.mobiinfer.demo.trust

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.IOException
import java.net.InetAddress
import java.net.ServerSocket
import java.net.URI

class SocketPeerWireTransportTest {
    private val transport = SocketPeerWireTransport()

    private fun listener() = ServerSocket(0, 1, InetAddress.getByAddress(byteArrayOf(127, 0, 0, 1))).apply {
        soTimeout = 5_000
    }

    private fun target(server: ServerSocket, scheme: String): PeerEndpointGuard.ValidatedPeerTarget {
        val endpoint = PeerEndpoint(scheme, "peer.example", server.localPort)
        return PeerEndpointGuard.ValidatedPeerTarget(
            endpoint = endpoint,
            pinnedAddress = server.inetAddress,
            pinnedIpUrl = URI("$scheme://127.0.0.1:${server.localPort}${PeerEndpointGuard.A2A_HTTP_PATH}").toURL(),
            hostHeader = "${endpoint.host}:${endpoint.port}",
        )
    }

    private fun exchange(contentLength: String) = runBlocking {
        listener().use { server ->
            launch(Dispatchers.IO) {
                server.accept().use { client ->
                    client.soTimeout = 5_000
                    val input = client.getInputStream().bufferedReader(Charsets.US_ASCII)
                    while (!input.readLine().isNullOrEmpty()) {
                        // Consume the request headers before reading the two-byte body.
                    }
                    assertEquals('{'.code, input.read())
                    assertEquals('}'.code, input.read())
                    val response = "HTTP/1.1 200 OK\r\nContent-Length: $contentLength\r\n\r\n{}"
                    client.getOutputStream().write(response.toByteArray(Charsets.US_ASCII))
                }
            }
            transport.postEnvelope(target(server, "http"), "{}", timeoutMs = 5_000, maxResponseBytes = 64)
        }
    }

    @Test
    fun rejectsDuplicateOrNonDecimalContentLength() {
        val response = exchange("2")
        assertEquals(200, response.statusCode)
        assertEquals("{}", response.body)
        val timing = requireNotNull(response.timing)
        assertTrue(timing.connectMs > 0 && timing.bodyReadMs > 0)
        for (length in listOf("2\r\ncOnTeNt-LeNgTh: 2", "+2", "-0", "", "2, 2", "2147483648")) {
            val error = assertThrows(IOException::class.java) { exchange(length) }
            assertTrue("Unexpected failure for '$length': $error", error.message.orEmpty().contains("Content-Length"))
        }
    }

    @Test
    fun cancellationClosesConnectionDuringTlsHandshake() = runBlocking {
        listener().use { server ->
            val request = async(Dispatchers.IO) {
                transport.postEnvelope(target(server, "https"), "{}", timeoutMs = 30_000, maxResponseBytes = 64)
            }
            server.accept().use { client ->
                client.soTimeout = 5_000
                val input = client.getInputStream().buffered()
                // Wait for the TLS handshake record, then deliberately withhold ServerHello.
                assertEquals(22, input.read())
                assertTrue(request.isActive)
                withTimeout(3_000) { request.cancelAndJoin() }
                while (input.read() != -1) {
                    // The rest of ClientHello may already be buffered. Require EOF.
                }
            }
        }
    }
}
