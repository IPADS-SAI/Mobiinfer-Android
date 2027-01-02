package com.mobiinfer.demo

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.async
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.net.InetAddress
import java.net.ServerSocket
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread

class LocalImageVideoServerClientTest {
    private val image = ImageLocalApiServer.GenerationRequest("a cat", "", "image", 512, 512, 2, 1f, -1)

    private open class Backend : ImageLocalApiServer.Backend {
        override fun listInstalledModels() = listOf(
            ImageLocalApiServer.InstalledImageModel("image", "Image"),
            ImageLocalApiServer.InstalledImageModel("video", "Video", isVideo = true),
        )
        override fun defaultModelId() = "image"
        override fun loadedModelId(): String? = null

        override fun generate(
            request: ImageLocalApiServer.GenerationRequest,
            call: ImageLocalApiServer.GenerationCall,
        ): ImageLocalApiServer.GenerationResult {
            call.progress(1, 2, 2, 2, 100.0)
            call.preview(1, 2, 1, 1, byteArrayOf(1, 2, 3))
            return ImageLocalApiServer.GenerationResult(
                ByteArray(0), 42, "image", 512, 512,
                timings = ImageLocalApiServer.GenerationTimings(steps = 2, vaeDecodeMs = 1234),
                filePath = call.options.outputPath,
            )
        }

        override fun generateVideo(
            request: ImageLocalApiServer.VideoRequest,
            call: ImageLocalApiServer.GenerationCall,
        ): ImageLocalApiServer.GenerationResult {
            call.progress(0, 4, 0, 0, 0.0, "muxing")
            return ImageLocalApiServer.GenerationResult(
                ByteArray(0), 43, "video", 512, 288, filePath = "video.mp4",
                frames = 56, fps = 24, sampleRate = 24_000, channels = 2,
            )
        }
    }

    @Test
    fun acceptsOnlyTheIpv4LoopbackLiteral() {
        for (host in listOf("localhost", "::1", "127.0.0.2", "example.org", "0.0.0.0", "127.1")) {
            assertThrows(IllegalArgumentException::class.java) {
                LocalImageVideoServerClient.buildLoopbackUrl(host, 8081, "/v1/models")
            }
        }
        assertEquals("http://127.0.0.1:8081/v1/models",
            LocalImageVideoServerClient.buildLoopbackUrl("127.0.0.1", 8081, "/v1/models").toString())
    }

    @Test
    fun forwardsImageAndVideoEventsAndReturnsFileMetadata() = runBlocking {
        ImageLocalApiServer(
            "127.0.0.1", 0, backend = Backend(), internalToken = "fixture", internalOnly = true,
        ).use { server ->
            val endpoint = ServerFirstMediaBridge.LoopbackEndpoint(server.start(), "fixture")
            val events = mutableListOf<LocalImageVideoServerClient.Event>()
            val result = LocalImageVideoServerClient.streamImageGeneration(endpoint, image, "test.png", events::add)
            assertEquals(42L, result.seed)
            assertEquals("test.png", result.filePath)
            assertEquals(1234L, result.timings?.vaeDecodeMs)
            assertEquals(2, (events[0] as LocalImageVideoServerClient.Event.Progress).step)
            assertArrayEquals(byteArrayOf(1, 2, 3), (events[1] as LocalImageVideoServerClient.Event.Preview).rgb)
            assertEquals(result, events[2])
            events.clear()
            val video = LocalImageVideoServerClient.streamVideoGeneration(
                endpoint, ImageLocalApiServer.VideoRequest("video", "a cat"), onEvent = events::add,
            )
            assertEquals(43L, video.seed)
            assertEquals(24_000, video.sampleRate)
            assertEquals("muxing", (events.first() as LocalImageVideoServerClient.Event.Progress).label)
            assertEquals(video, events.last())
        }
    }

    @Test
    fun cancellationClosesSocketWithoutWaitingForAnotherEvent() = runBlocking {
        val progressSeen = CompletableDeferred<Unit>()
        val cancelled = CompletableDeferred<Unit>()
        val backend = object : Backend() {
            override fun generate(
                request: ImageLocalApiServer.GenerationRequest,
                call: ImageLocalApiServer.GenerationCall,
            ): ImageLocalApiServer.GenerationResult {
                val disconnect = CountDownLatch(1)
                call.onCancel { disconnect.countDown() }
                call.progress(1, 2, 1, 2, 10.0)
                if (disconnect.await(5, TimeUnit.SECONDS)) cancelled.complete(Unit)
                call.ensureActive()
                error("Generation outlived the cancelled stream")
            }
        }
        ImageLocalApiServer("127.0.0.1", 0, backend = backend, internalToken = "fixture").use { server ->
            val endpoint = ServerFirstMediaBridge.LoopbackEndpoint(server.start(), "fixture")
            val stream = async {
                LocalImageVideoServerClient.streamImageGeneration(endpoint, image, "test.png") {
                    if (it is LocalImageVideoServerClient.Event.Progress) progressSeen.complete(Unit)
                }
            }
            withTimeout(3_000) { progressSeen.await() }
            withTimeout(3_000) {
                stream.cancelAndJoin()
                cancelled.await()
            }
        }
    }

    @Test
    fun retiringListenerLetsAnAcceptedInternalStreamComplete() = runBlocking {
        val release = CountDownLatch(1)
        val streaming = CompletableDeferred<Unit>()
        val backend = object : Backend() {
            override fun generate(
                request: ImageLocalApiServer.GenerationRequest,
                call: ImageLocalApiServer.GenerationCall,
            ): ImageLocalApiServer.GenerationResult {
                call.progress(1, 2, 1, 2, 10.0)
                check(release.await(5, TimeUnit.SECONDS))
                assertFalse(call.isCancelled)
                return super.generate(request, call)
            }
        }
        ImageLocalApiServer("127.0.0.1", 0, backend = backend, internalToken = "fixture").use { server ->
            val endpoint = ServerFirstMediaBridge.LoopbackEndpoint(server.start(), "fixture")
            val stream = async {
                LocalImageVideoServerClient.streamImageGeneration(endpoint, image, "test.png") { streaming.complete(Unit) }
            }
            withTimeout(3_000) { streaming.await() }
            server.stopAccepting()
            assertFalse(server.isRunning)
            release.countDown()
            assertEquals(42L, withTimeout(3_000) { stream.await() }.seed)
        }
    }

    @Test
    fun doesNotFollowRedirects() {
        ServerSocket(0, 2, InetAddress.getByName("127.0.0.1")).use { listener ->
            val served = CountDownLatch(1)
            thread(isDaemon = true) {
                listener.accept().use { socket ->
                    val input = socket.getInputStream().bufferedReader()
                    var length = 0
                    while (true) {
                        val line = input.readLine()
                        if (line.isNullOrEmpty()) break
                        if (line.startsWith("Content-Length:")) length = line.substringAfter(':').trim().toInt()
                    }
                    repeat(length) { input.read() }
                    val redirect = "HTTP/1.1 307 Temporary Redirect\r\nLocation: /other\r\nContent-Length: 0\r\n\r\n"
                    socket.getOutputStream().write(redirect.toByteArray())
                    served.countDown()
                }
            }
            val error = assertThrows(LocalImageVideoServerClient.MediaException::class.java) {
                runBlocking {
                    LocalImageVideoServerClient.streamImageGeneration(
                        ServerFirstMediaBridge.LoopbackEndpoint(listener.localPort, "fixture"), image,
                    ) {}
                }
            }
            assertTrue(error.message.orEmpty().contains("307"))
            assertTrue(served.await(1, TimeUnit.SECONDS))
        }
    }
}
