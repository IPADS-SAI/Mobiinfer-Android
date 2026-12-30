package com.mobiinfer.demo

import kotlinx.coroutines.async
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import kotlinx.coroutines.yield
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import okhttp3.OkHttpClient
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.URL
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class ModelDownloadHttpTest {
    @get:Rule val folder = TemporaryFolder()
    private val http = ModelDownloadHttp(
        OkHttpClient.Builder().readTimeout(5, TimeUnit.SECONDS).build(),
    )

    @Test
    fun responseLengthIsCheckedAgainstReservationBeforeReplacingPrefix() {
        val part = partial("abc")
        Server({ it.respond(200, "abcdef") }).use { server ->
            assertThrows(IOException::class.java) {
                runBlocking {
                    http.withSession { session ->
                        http.transfer(session, listOf(server.source()), part, null, beforeWrite = { extra ->
                            assertEquals(3L, extra)
                            throw IOException("Reservation is full")
                        })
                    }
                }
            }
        }
        assertEquals("abc", part.readText())
    }

    @Test
    fun matchingRangeAppendsOnlyTheTail() {
        val part = partial("abc")
        Server({ it.respond(206, "def", "Content-Range: bytes 3-5/6") }).use { server ->
            transfer(server, part)
            assertEquals(listOf("bytes=3-"), server.ranges)
            assertEquals("abcdef", part.readText())
        }
    }

    @Test
    fun invalidRangeRetriesWithoutAppendingAndKeepsPrefixIfFullRequestFails() {
        val invalid = listOf(
            "bytes 2-4/6", "bytes 3-6/6", "bytes 3-5/7", "bytes 3-5/*",
            "bytes 3-5/9223372036854775808", "bytes 3-4/6", null,
        )
        for (range in invalid) {
            val part = partial("abc")
            val headers = listOfNotNull(range?.let { "Content-Range: $it" }).toTypedArray()
            Server({ it.respond(206, "BAD", *headers) }, { it.respond(503, "") }).use { server ->
                assertThrows(IOException::class.java) { transfer(server, part) }
                assertEquals(listOf("bytes=3-", null), server.ranges)
                assertEquals("abc", part.readText())
            }
        }
    }

    @Test
    fun rangedRequestReceiving200ReplacesPrefixAfterValidation() {
        val part = partial("old")
        Server({ it.respond(200, "abcdef") }).use { server ->
            transfer(server, part)
            assertEquals(listOf("bytes=3-"), server.ranges)
            assertEquals("abcdef", part.readText())
        }
        Server({ it.respond(200, "wrong") }).use { server ->
            val existing = partial("abc")
            assertThrows(IOException::class.java) { transfer(server, existing) }
            assertEquals("abc", existing.readText())
        }
    }

    @Test
    fun onlyStrict416CanTreatPrefixAsComplete() {
        val part = partial("abcdef")
        Server({ it.respond(416, "", "Content-Range: bytes */6") }).use { server ->
            transfer(server, part)
            assertEquals(listOf("bytes=6-"), server.ranges)
            assertEquals("abcdef", part.readText())
        }
        Server(
            { it.respond(416, "", "Content-Range: bytes 0-5/6") },
            { it.respond(200, "ABCDEF") },
        ).use { server ->
            transfer(server, part)
            assertEquals(listOf("bytes=6-", null), server.ranges)
            assertEquals("ABCDEF", part.readText())
        }
    }

    @Test
    fun shortRangeEofRetainsPrefixAndNextRequestResumesIt() {
        val part = partial("abc")
        Server(
            { it.respond(206, "d", "Content-Range: bytes 3-5/6", length = null) },
            { it.respond(206, "ef", "Content-Range: bytes 4-5/6") },
        ).use { server ->
            assertThrows(IOException::class.java) { transfer(server, part) }
            assertEquals("abcd", part.readText())
            transfer(server, part)
            assertEquals(listOf("bytes=3-", "bytes=4-"), server.ranges)
            assertEquals("abcdef", part.readText())
        }
    }

    @Test
    fun overlongRangeRollsBackTheResponse() {
        val part = partial("abc")
        Server({ it.respond(206, "defEXTRA", "Content-Range: bytes 3-5/6", length = null) }).use { server ->
            assertThrows(IOException::class.java) { transfer(server, part) }
            assertEquals("abc", part.readText())
        }
    }

    @Test
    fun streamingIOExceptionRetainsPrefixAndNextRequestResumesIt() {
        val part = partial("")
        Server(
            { it.respond(200, "abcd", length = 6) },
            { it.respond(206, "ef", "Content-Range: bytes 4-5/6") },
        ).use { server ->
            assertThrows(IOException::class.java) { transfer(server, part) }
            assertEquals("abcd", part.readText())
            transfer(server, part)
            assertEquals(listOf(null, "bytes=4-"), server.ranges)
            assertEquals("abcdef", part.readText())
        }
    }

    @Test
    fun invalidMirrorCannotWinRaceOrModifyPrefix() {
        val part = partial("abc")
        val invalidSent = CountDownLatch(1)
        Server({
            it.respond(206, "BAD", "Content-Range: bytes 2-4/6")
            invalidSent.countDown()
        }).use { bad ->
            Server({
                check(invalidSent.await(3, TimeUnit.SECONDS))
                it.respond(206, "def", "Content-Range: bytes 3-5/6")
            }).use { good ->
                val labels = mutableListOf<String>()
                runBlocking {
                    http.withSession {
                        http.transfer(it, listOf(bad.source("bad"), good.source("good")), part, 6L, labels::add)
                    }
                }
                assertEquals(listOf("good"), labels)
                assertEquals("abcdef", part.readText())
            }
        }
    }

    @Test
    fun fasterFullResponseCannotDisplaceResumableMirror() {
        val part = partial("abc")
        val invalidSent = CountDownLatch(1)
        Server({
            it.respond(200, "BADBAD")
            invalidSent.countDown()
        }).use { bad ->
            Server({
                check(invalidSent.await(3, TimeUnit.SECONDS))
                it.respond(206, "def", "Content-Range: bytes 3-5/6")
            }).use { good ->
                val labels = mutableListOf<String>()
                runBlocking {
                    http.withSession {
                        http.transfer(it, listOf(bad.source("bad"), good.source("good")), part, 6L, labels::add)
                    }
                }
                assertEquals(listOf("good"), labels)
                assertEquals("abcdef", part.readText())
            }
        }
    }

    @Test
    fun pauseCancelsBlockedBodyReadAndKeepsPrefix() = runBlocking {
        val prefixWritten = CountDownLatch(1)
        val disconnected = CountDownLatch(1)
        val part = partial("")
        Server({
            it.respond(200, "abc", length = 6)
            if (it.getInputStream().read() == -1) disconnected.countDown()
        }).use { server ->
            val download = async {
                http.withSession {
                    http.transfer(it, listOf(server.source()), part, 6L, onProgress = { bytes ->
                        if (bytes == 3L) prefixWritten.countDown()
                    })
                }
            }
            // Start the async task before awaiting the worker from the test thread.
            yield()
            assertTrue(prefixWritten.await(3, TimeUnit.SECONDS))
            withTimeout(3_000) { download.cancelAndJoin() }
            assertTrue(disconnected.await(3, TimeUnit.SECONDS))
            assertEquals("abc", part.readText())
        }
    }

    @Test
    fun cancelClosesCallWaitingForHeaders() = runBlocking {
        val requested = CountDownLatch(1)
        val disconnected = CountDownLatch(1)
        val part = partial("abc")
        Server({
            requested.countDown()
            if (it.getInputStream().read() == -1) disconnected.countDown()
        }).use { server ->
            val download = async {
                http.withSession { http.transfer(it, listOf(server.source()), part, 6L) }
            }
            yield()
            assertTrue(requested.await(3, TimeUnit.SECONDS))
            withTimeout(3_000) { download.cancelAndJoin() }
            assertTrue(disconnected.await(3, TimeUnit.SECONDS))
            assertEquals("abc", part.readText())
        }
    }

    @Test
    fun preferredMirrorWinsWithinHeadStartWithoutCallingSecondary() {
        val part = partial("")
        val gatedHttp = ModelDownloadHttp(
            OkHttpClient.Builder().readTimeout(5, TimeUnit.SECONDS).build(),
            secondaryMirrorDelayMs = 600L,
        )
        Server({
            Thread.sleep(80L)
            it.respond(200, "abcdef")
        }).use { primary ->
            Server({
                it.respond(200, "WRONG!")
            }).use { secondary ->
                val labels = mutableListOf<String>()
                runBlocking {
                    gatedHttp.withSession {
                        gatedHttp.transfer(
                            it,
                            listOf(primary.source("ModelScope"), secondary.source("HuggingFace")),
                            part,
                            6L,
                            labels::add,
                        )
                    }
                }
                assertEquals(listOf("ModelScope"), labels)
                assertEquals("abcdef", part.readText())
                assertTrue(secondary.paths.isEmpty())
            }
        }
    }

    @Test
    fun secondaryMirrorTakesOverWhenPrimaryStallsPastHeadStart() {
        val part = partial("")
        val gatedHttp = ModelDownloadHttp(
            OkHttpClient.Builder().readTimeout(5, TimeUnit.SECONDS).build(),
            secondaryMirrorDelayMs = 150L,
        )
        Server({
            // Stall until client cancels after secondary wins.
            it.getInputStream().read()
        }).use { stalledPrimary ->
            Server({
                it.respond(200, "abcdef")
            }).use { secondary ->
                val labels = mutableListOf<String>()
                runBlocking {
                    gatedHttp.withSession {
                        gatedHttp.transfer(
                            it,
                            listOf(stalledPrimary.source("ModelScope"), secondary.source("HuggingFace")),
                            part,
                            6L,
                            labels::add,
                        )
                    }
                }
                assertEquals(listOf("HuggingFace"), labels)
                assertEquals("abcdef", part.readText())
            }
        }
    }

    @Test
    fun manifestConflictFailsBeforeAnyPayloadGet() {
        val first = "a".repeat(64)
        val second = "b".repeat(64)
        val part = partial("")
        Server({ it.respond(200, "$first  ./shard.gguf\n$second  shard.gguf\n") }).use { server ->
            val error = assertThrows(IllegalArgumentException::class.java) {
                runBlocking {
                    http.withSession { session ->
                        val entries = http.fetchManifest(session, server.url("/SHA256SUMS"))
                        for ((_, path) in entries) {
                            http.transfer(session, listOf(server.source(path = "/$path")), part, null)
                        }
                    }
                }
            }
            assertEquals("Conflicting SHA-256 entries for shard.gguf", error.message)
            assertEquals(listOf("/SHA256SUMS"), server.paths)
            assertEquals(0L, part.length())
        }
    }

    private fun partial(prefix: String) = folder.newFile().apply { writeText(prefix) }

    private fun transfer(server: Server, part: File) = runBlocking {
        http.withSession { http.transfer(it, listOf(server.source()), part, 6L) }
    }

    private class Server(vararg handlers: (Socket) -> Unit) : Closeable {
        private val listener = ServerSocket(0, 8, InetAddress.getByName("127.0.0.1"))
        private val worker = Executors.newSingleThreadExecutor()
        private val connections = CopyOnWriteArrayList<Socket>()
        val paths = CopyOnWriteArrayList<String>()
        val ranges = CopyOnWriteArrayList<String?>()

        init {
            worker.submit {
                for (handler in handlers) {
                    listener.accept().use { socket ->
                        connections.add(socket)
                        socket.soTimeout = 8_000
                        val input = socket.getInputStream().bufferedReader()
                        paths.add(requireNotNull(input.readLine()).split(" ")[1])
                        val headers = generateSequence(input::readLine).takeWhile(String::isNotEmpty).toList()
                        ranges.add(headers.firstOrNull { it.startsWith("Range:", ignoreCase = true) }
                            ?.substringAfter(':')?.trim())
                        handler(socket)
                    }
                }
                listener.close()
            }
        }

        fun url(path: String) = URL("http://127.0.0.1:${listener.localPort}$path")

        fun source(label: String = "test", path: String = "/shard.gguf") = ModelDownloadHttp.Source(label, url(path))

        override fun close() {
            listener.close()
            connections.forEach(Socket::close)
            worker.shutdownNow()
        }
    }

    private fun Socket.respond(status: Int, body: String, vararg headers: String, length: Int? = body.length) {
        val response = buildString {
            append("HTTP/1.1 $status Test\r\nConnection: close\r\n")
            if (length != null) append("Content-Length: $length\r\n")
            headers.forEach { append(it).append("\r\n") }
            append("\r\n").append(body)
        }
        getOutputStream().apply {
            write(response.toByteArray(Charsets.US_ASCII))
            flush()
        }
    }
}
