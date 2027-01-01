package com.mobiinfer.demo.trust

import kotlinx.coroutines.awaitCancellation
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.net.InetSocketAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.SocketException
import java.net.SocketTimeoutException
import java.util.concurrent.CyclicBarrier
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class PeerA2aLocalServerTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private val host = PeerA2aLocalServer.LOOPBACK_HOST
    private val identity by lazy { LocalAgentIdentity.generate("Receiver") }
    private val trust by lazy { PeerTrustStore({ tempFolder.root }, InMemoryTrustWrappingKey()) }

    private fun server(
        port: Int = 0,
        readTimeoutMs: Int = 15_000,
        handler: suspend () -> String = { error("Unexpected A2A request") },
    ) = PeerA2aLocalServer(
        requestedPort = port,
        identityProvider = { identity },
        communicator = PeerAgentCommunicator(
            localIdentityProvider = { identity },
            trustStore = trust,
            bandwidthGate = PeerBandwidthGate({ NetworkQualitySnapshot.offline() }),
        ),
        localAgentHandler = { _, _, _ -> handler() },
        socketTimeoutMs = readTimeoutMs,
        handlerTimeoutMs = 500L,
    )

    private fun send(port: Int, request: String): String = Socket(host, port).use { client ->
        client.soTimeout = 3_000
        client.getOutputStream().write(request.toByteArray())
        client.getInputStream().readBytes().toString(Charsets.UTF_8)
    }

    @Test
    fun reservedPortsAreRejectedBeforeBinding() {
        for (port in listOf(8080, 8081)) {
            assertThrows(IllegalArgumentException::class.java) { server(port) }
        }
    }

    @Test
    fun concurrentStartAndCloseReleaseThePortAndAcceptor() {
        fun runningAcceptors() = Thread.getAllStackTraces().keys.filter { it.name == "mobi-peer-a2a-accept" }
        val existing = runningAcceptors()
        val executor = Executors.newFixedThreadPool(2)
        try {
            server().use { server ->
                repeat(50) {
                    val barrier = CyclicBarrier(2)
                    val start = executor.submit<Int> {
                        barrier.await()
                        server.start()
                    }
                    val close = executor.submit {
                        barrier.await()
                        server.close()
                    }
                    val port = start.get(3, TimeUnit.SECONDS)
                    close.get(3, TimeUnit.SECONDS)
                    // If close won the race, stop the newly started server too.
                    server.close()
                    assertFalse(server.isRunning)
                    assertEquals(0, server.boundPort)
                    assertTrue(port > 0)
                    ServerSocket().use { it.bind(InetSocketAddress(host, port)) }
                }
            }
            assertTrue((runningAcceptors() - existing.toSet()).isEmpty())
        } finally {
            executor.shutdownNow()
        }
    }

    @Test
    fun overflowIsClosedWithoutAWriteAndShutdownDisconnectsQueuedClients() {
        fun assertDisconnected(client: Socket) {
            client.soTimeout = 2_000
            try {
                assertEquals(-1, client.getInputStream().read())
            } catch (_: SocketException) {
                // A reset also signals a closed connection.
            }
        }

        server().use { server ->
            val port = server.start()
            val clients = mutableListOf<Socket>()
            try {
                // Two active readers and eight queued clients.
                repeat(10) { clients.add(Socket(host, port)) }
                Socket(host, port).use { assertDisconnected(it) }
                server.close()
                clients.forEach { assertDisconnected(it) }
                assertTrue(send(server.start(), "GET /health HTTP/1.1\r\n\r\n").startsWith("HTTP/1.1 200"))
            } finally {
                clients.forEach { it.close() }
            }
        }
    }

    @Test
    fun slowHeadersAndBodyEachTimeOutEvenWhenReadsMakeProgress() {
        val timer = Executors.newSingleThreadScheduledExecutor()
        try {
            server(readTimeoutMs = 500).use { server ->
                val port = server.start()
                val partialRequests = listOf(
                    "GET /health HTTP/1.1\r\nX-Test: ",
                    "POST /v1/mobi/a2a HTTP/1.1\r\nContent-Length: 100\r\n\r\n",
                )
                for (prefix in partialRequests) {
                    Socket(host, port).use { client ->
                        client.soTimeout = 2_000
                        val out = client.getOutputStream()
                        out.write(prefix.toByteArray())
                        val trickle = timer.scheduleAtFixedRate({ out.write('x'.code) }, 0, 80, TimeUnit.MILLISECONDS)
                        try {
                            val status = client.getInputStream().bufferedReader().readLine()
                            assertEquals("HTTP/1.1 408 Request Timeout", status)
                        } finally {
                            trickle.cancel(false)
                        }
                    }
                }
            }
        } finally {
            timer.shutdownNow()
        }
    }

    @Test
    fun duplicateAndInvalidContentLengthsAreRejectedOnGetAndPost() {
        server().use { server ->
            val port = server.start()
            for (target in listOf("GET /health", "POST /v1/mobi/a2a")) {
                for (value in listOf("0\r\ncOnTeNt-LeNgTh: 0", "", "+0", "-0", "0,0", "2147483648", "0\u00A0")) {
                    val response = send(port, "$target HTTP/1.1\r\nContent-Length: $value\r\n\r\n")
                    assertTrue(response, response.startsWith("HTTP/1.1 400 Bad Request"))
                }
            }
        }
    }

    @Test
    fun handlerTimeoutCancelsWorkAndHandlerExceptionsDoNotExposeDetails() {
        val sender = LocalAgentIdentity.generate("Sender")
        val invite = SignedPairingInvite.create(sender, listOf(PeerEndpoint("http", host, 8089)))
        trust.pairFromInvite(invite, identity.did)

        fun query(port: Int): String {
            val body = PeerEnvelopeCodec.seal(
                sender, identity.card, PeerCapabilityScope.CHAT_QUERY,
                PeerA2aPayload(PeerA2aPayload.PayloadKind.QUERY, "hi"),
            ).toJson()
            return send(port, "POST /v1/mobi/a2a HTTP/1.1\r\nContent-Length: ${body.toByteArray().size}\r\n\r\n$body")
        }

        val calls = AtomicInteger()
        val cancelled = AtomicBoolean()
        server {
            when (calls.incrementAndGet()) {
                1 -> try {
                    awaitCancellation()
                } finally {
                    cancelled.set(true)
                }
                2 -> throw SocketTimeoutException("private handler failure")
                else -> error("private handler failure")
            }
        }.use { server ->
            val port = server.start()
            val timeout = query(port)
            assertTrue(timeout.startsWith("HTTP/1.1 503 Service Unavailable"))
            assertTrue(timeout.contains("\r\nRetry-After: 5\r\n"))
            assertTrue(cancelled.get())
            assertEquals(1L, server.stats().totalBusyDeferred)
            repeat(2) {
                val failure = query(port)
                assertTrue(failure.startsWith("HTTP/1.1 500 Internal Server Error"))
                assertFalse(failure.contains("private handler failure"))
            }
            assertEquals(3, calls.get())
        }
    }
}
