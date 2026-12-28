package com.mobiinfer.demo

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.IOException
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

class LinuxShellImageTest {
    private val bytes = "alpine".toByteArray()
    private val first = "https://first.example.org/image"
    private val second = "https://second.example.org/image"
    private val original = "https://origin.example.org/image"
    private val hash = MessageDigest.getInstance("SHA-256").digest(bytes)
        .joinToString("") { "%02x".format(it.toInt() and 0xff) }

    private fun image(
        length: Int = bytes.size,
        checksum: String = hash,
        mirror: String = first,
        version: String = "alpine-3.25.1-1",
    ) = LinuxShellImage(
        """
        version=$version
        bytes=$length
        sha256=$checksum
        mirror1=$mirror
        mirror2=$second
        origin=$original
        """.trimIndent().byteInputStream(),
    )

    private open class Response(
        url: String,
        val data: ByteArray,
        val code: Int = 200,
        val location: String? = null,
        val length: Long? = null,
    ) : HttpURLConnection(URL(url)) {
        @Volatile var closed = false
        override fun getResponseCode() = code
        override fun usingProxy() = false
        override fun connect() = Unit
        override fun disconnect() { closed = true }
        override fun getInputStream(): InputStream = data.inputStream()
        override fun getHeaderField(name: String): String? = when (name) {
            "Location" -> location
            "Content-Length" -> length?.toString()
            else -> null
        }
    }

    @Test
    fun overseasUsesOnlyTheOriginAndMakesNoDomesticProbe() = runBlocking {
        val attempts = mutableListOf<String>()
        val progress = mutableListOf<Int>()
        val result = image().download(false, { progress.add(it) }, { error("No mirror probe") }) {
            attempts.add(it)
            Response(it, bytes)
        }
        assertArrayEquals(bytes, result)
        assertEquals(listOf(original), attempts)
        assertEquals(listOf(0, 100), progress)
    }

    @Test
    fun usesOnlyFastestBodyIfVerifiedAndFollowsRelativeRedirects() = runBlocking {
        val opened = mutableListOf<Response>()
        val result = image().download(true, {}, { it.reversed() }) {
            val response = if (it == second) Response(it, bytes, 302, "/final") else Response(it, bytes)
            opened.add(response)
            response
        }
        assertArrayEquals(bytes, result)
        assertEquals(listOf(second, "https://second.example.org/final"), opened.map { it.url.toString() })
        assertTrue(opened.all { it.closed && !it.instanceFollowRedirects })
    }

    @Test
    fun rejectsUntrustedRedirectsAndIncorrectBodiesThenTriesTheNextSource() = runBlocking {
        val failures = listOf(
            Response(first, bytes, 301, "http://example.org"),
            Response(first, bytes, 302, "https://user@example.org"),
            Response(first, bytes, 404),
            Response(first, bytes, length = Long.MAX_VALUE),
            Response(first, bytes.copyOf(bytes.size - 1)),
            Response(first, bytes + 0.toByte()),
            Response(first, "Alpine".toByteArray()),
        )
        for (failure in failures) {
            val attempts = mutableListOf<String>()
            val result = image().download(true, {}, { it }) { url ->
                attempts.add(url)
                when (url) {
                    first -> failure
                    second -> throw IOException("Offline")
                    else -> Response(url, bytes)
                }
            }
            assertArrayEquals(bytes, result)
            assertTrue(failure.closed)
            assertEquals(listOf(first, second, original), attempts)
        }
    }

    @Test
    fun rejectsBadMetadataAndNeverAcceptsAnImageAfterAllSourcesFail() {
        assertThrows(IllegalArgumentException::class.java) { image(length = 9 * 1024 * 1024) }
        assertThrows(IllegalArgumentException::class.java) { image(checksum = "bad") }
        assertThrows(IllegalArgumentException::class.java) { image(mirror = "http://example.org") }
        assertThrows(IllegalArgumentException::class.java) { image(version = "../outside") }
        assertThrows(IOException::class.java) {
            runBlocking { image().download(true, {}, { it }) { Response(it, "broken".toByteArray()) } }
        }
    }

    @Test
    fun cancellingDuringAReadDisconnectsAndDoesNotFallback() = runBlocking {
        val started = CompletableDeferred<Unit>()
        val disconnected = CountDownLatch(1)
        val opened = mutableListOf<String>()
        val job = launch(Dispatchers.Default) {
            image().download(true, {}, { it }) {
                opened.add(it)
                object : Response(it, bytes) {
                    override fun getInputStream() = object : InputStream() {
                        override fun read(): Int {
                            started.complete(Unit)
                            if (!disconnected.await(5, TimeUnit.SECONDS)) error("Blocked after cancellation")
                            throw IOException("Disconnected")
                        }
                    }
                    override fun disconnect() { disconnected.countDown() }
                }
            }
        }
        withTimeout(3_000) {
            started.await()
            job.cancelAndJoin()
        }
        assertFalse(job.isActive)
        assertEquals(0L, disconnected.count)
        assertEquals(listOf(first), opened)
    }
}
