package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.Socket
import java.net.SocketException
import java.net.URL
import java.nio.charset.StandardCharsets
import java.util.Base64
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

class ImageLocalApiServerTest {

    private class FakeBackend(
        var models: List<ImageLocalApiServer.InstalledImageModel> = listOf(
            ImageLocalApiServer.InstalledImageModel(
                id = "sd-moss-image-q4",
                displayName = "MOSS-Image Q4 (8-step)",
                defaultSteps = 8,
                defaultCfg = 1.0f,
            )
        ),
        var defaultId: String? = "sd-moss-image-q4",
        @Volatile var loadedId: String? = null,
        @Volatile var externallyBusy: Boolean = false,
        var onGenerate: ((ImageLocalApiServer.GenerationRequest) -> ImageLocalApiServer.GenerationResult)? = null,
        var onDraw: ((ImageLocalApiServer.GenerationCall) -> Unit)? = null,
        var videoRequest: ImageLocalApiServer.VideoRequest? = null,
    ) : ImageLocalApiServer.Backend {
        override fun listInstalledModels(): List<ImageLocalApiServer.InstalledImageModel> = models
        override fun defaultModelId(): String? = defaultId
        override fun loadedModelId(): String? = loadedId
        override fun isExternallyBusy(): Boolean = externallyBusy
        override fun generate(
            request: ImageLocalApiServer.GenerationRequest,
            call: ImageLocalApiServer.GenerationCall,
        ): ImageLocalApiServer.GenerationResult {
            onDraw?.invoke(call)
            onGenerate?.let { return it(request) }
            loadedId = request.modelId
            return ImageLocalApiServer.GenerationResult(
                pngBytes = SAMPLE_PNG_BYTES,
                seedUsed = if (request.seed >= 0L) request.seed else 1234L,
                modelId = request.modelId,
                width = request.width,
                height = request.height,
                filePath = appPath(call),
                timings = ImageLocalApiServer.GenerationTimings(
                    loadMs = 150L,
                    textEncodeMs = 420L,
                    diffusionTotalMs = 1600L,
                    steps = request.steps,
                    diffusionMsPerStep = 200.0,
                    diffusionSteadyMsPerStep = 195.5,
                    vaeDecodeMs = 310L,
                    totalMs = 2480L,
                ),
            )
        }

        override fun generateVideo(
            request: ImageLocalApiServer.VideoRequest,
            call: ImageLocalApiServer.GenerationCall,
        ): ImageLocalApiServer.GenerationResult {
            videoRequest = request
            call.progress(1, 2, 1, request.steps, 100.0)
            return ImageLocalApiServer.GenerationResult(
                SAMPLE_PNG_BYTES, 78L, request.modelId, request.width, request.height,
                filePath = appPath(call), frames = request.frames, fps = request.fps,
            )
        }

        private fun appPath(call: ImageLocalApiServer.GenerationCall): String? =
            if (call.options.filePath) call.options.outputPath ?: "generated-media" else null
    }

    private data class HttpReply(
        val status: Int,
        val body: String,
        val headers: Map<String, List<String>>,
    )

    private fun sendHttp(
        port: Int,
        method: String,
        path: String,
        body: String? = null,
        headers: Map<String, String> = emptyMap(),
    ): HttpReply {
        val conn = URL("http://127.0.0.1:$port$path").openConnection() as HttpURLConnection
        conn.requestMethod = method
        conn.connectTimeout = 5_000
        conn.readTimeout = 10_000
        for ((k, v) in headers) {
            conn.setRequestProperty(k, v)
        }
        if (body != null) {
            conn.doOutput = true
            if (!headers.keys.any { it.equals("Content-Type", ignoreCase = true) }) {
                conn.setRequestProperty("Content-Type", "application/json")
            }
            conn.outputStream.use { it.write(body.toByteArray(StandardCharsets.UTF_8)) }
        }
        val code = conn.responseCode
        val stream = if (code in 200..399) conn.inputStream else conn.errorStream
        val respText = stream?.use { it.readBytes().toString(StandardCharsets.UTF_8) }.orEmpty()
        return HttpReply(code, respText, conn.headerFields)
    }

    private fun mediaBackend(): FakeBackend = FakeBackend().apply {
        models = models + ImageLocalApiServer.InstalledImageModel("h3", "MiniMax-H3", isVideo = true)
    }

    @Test
    fun listsMediaTypesAndServesVideoDefaultsAndCustomParameters() {
        val backend = mediaBackend()
        ImageLocalApiServer("127.0.0.1", 0, backend = backend).use { server ->
            val port = server.start()
            val models = sendHttp(port, "GET", "/v1/models")
            assertTrue(models.body.contains(""""type":"image""""))
            assertTrue(models.body.contains(""""type":"video""""))
            val reply = sendHttp(port, "POST", "/v1/videos/generations", """{"prompt":"A river"}""")
            assertEquals(200, reply.status)
            val result = LocalServerChatClient.MinimalJson.parse(reply.body) as Map<*, *>
            assertEquals("h3", result["model"])
            val item = (result["data"] as List<*>).single() as Map<*, *>
            assertEquals(Base64.getEncoder().encodeToString(SAMPLE_PNG_BYTES), item["b64_json"])
            assertEquals(78L, item["seed"])
            assertEquals(512L, item["width"])
            assertEquals(288L, item["height"])
            assertEquals(56L, item["frames"])
            assertEquals(24L, item["fps"])
            assertNotNull(result["timings"])
            val custom = sendHttp(
                port, "POST", "/v1/videos/generations",
                """{"model":"h3","prompt":"Night","width":320,"height":240,"frames":107,"fps":12,"steps":4,
                    "cfg_scale":1.5,"seed":42,"vae_tile_size":256,"vae_tile_height":224,"temporal_tiling":false}""",
            )
            assertEquals(200, custom.status)
            assertEquals(
                ImageLocalApiServer.VideoRequest("h3", "Night", 320, 240, 107, 12, 4, 1.5f, 42, 256, 224, false),
                backend.videoRequest,
            )
        }
    }

    @Test
    fun videoValidationFailsBeforeGeneration() {
        val backend = mediaBackend()
        ImageLocalApiServer("127.0.0.1", 0, backend = backend).use { server ->
            val port = server.start()
            for ((key, value) in mapOf(
                "width" to "513", "height" to "1024", "frames" to "162", "fps" to "0", "steps" to "2.5",
                "cfg_scale" to "400", "seed" to "0.2", "vae_tile_size" to "95", "vae_tile_height" to "304",
                "temporal_tiling" to "1", "stream" to "1", "response_format" to """"url"""",
            )) {
                val reply = sendHttp(port, "POST", "/v1/videos/generations", """{"prompt":"river","$key":$value}""")
                assertEquals(key, 400, reply.status)
                assertTrue(reply.body.contains(""""param":"$key""""))
            }
            assertEquals(400, sendHttp(port, "POST", "/v1/videos/generations", """{"prompt":" "}""").status)
            assertEquals(404, sendHttp(port, "POST", "/v1/videos/generations", """{"prompt":"x","model":"sd-moss-image-q4"}""").status)
            assertEquals(404, sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"x","model":"h3"}""").status)
            assertNull(backend.videoRequest)
        }
    }

    @Test
    fun appAuthChecksTheRealPeerAndBothHeaders() {
        val headers = mapOf(
            "authorization" to "Bearer fixture", "x-mobiinfer-client" to "app", "x-forwarded-for" to "127.0.0.1",
        )
        val token = "fixture".toByteArray()
        for (host in listOf("127.0.0.1", "::1")) {
            assertTrue(ImageLocalApiServer.isInternalApp(InetAddress.getByName(host), headers, token))
        }
        for (host in listOf("192.0.2.4", "127.0.0.2")) {
            assertFalse(ImageLocalApiServer.isInternalApp(InetAddress.getByName(host), headers, token))
        }
        val loopback = InetAddress.getByName("127.0.0.1")
        assertFalse(ImageLocalApiServer.isInternalApp(loopback, headers - "x-mobiinfer-client", token))
        assertFalse(ImageLocalApiServer.isInternalApp(loopback, headers, byteArrayOf()))
        assertFalse(ImageLocalApiServer.isInternalApp(loopback, headers, "wrong".toByteArray()))
    }

    @Test
    fun eachEndpointRestrictsPathsToTheInternalAppAndStreamsCompletion() {
        val backend = mediaBackend().apply {
            onDraw = { call ->
                call.progress(1, 2, 2, 8, 12.5)
                call.preview(1, 2, 1, 1, byteArrayOf(1, 2, 3))
            }
        }
        ImageLocalApiServer("127.0.0.1", 0, backend = backend).use { server ->
            val port = server.start()
            val reply = sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"cat","stream":true}""")
            assertEquals(200, reply.status)
            assertTrue(reply.headers.values.flatten().any { it.startsWith("text/event-stream") })
            assertTrue(reply.body.contains(""""type":"progress""""))
            assertTrue(reply.body.contains(""""rgb_b64":"AQID""""))
            assertTrue(reply.body.contains(""""type":"completed""""))
            assertTrue(reply.body.contains(""""b64_json":"""))
            assertFalse(reply.body.contains("file_path"))
        }
        val externalKey = ImageLocalApiServer.generateSecureApiKey()
        ImageLocalApiServer(
            "127.0.0.1", 0, apiKey = externalKey, backend = backend, internalToken = "internal",
        ).use { server ->
            val port = server.start()
            for ((kind, output) in listOf("images" to "app.png", "videos" to "app.mp4")) {
                val route = "/v1/$kind/generations"
                val app = mapOf("Authorization" to "Bearer internal", "X-MobiInfer-Client" to "app")
                val pathBody = """{"prompt":"a cat","response_format":"file_path","output_path":"$output"}"""
                assertEquals(401, sendHttp(port, "POST", route, pathBody, app - "X-MobiInfer-Client").status)
                val external = app + ("Authorization" to "Bearer $externalKey")
                assertEquals(400, sendHttp(port, "POST", route, pathBody, external).status)
                assertEquals(400, sendHttp(port, "POST", route, """{"prompt":"cat","output_path":"$output"}""", external).status)
                val json = sendHttp(port, "POST", route, pathBody, app)
                assertEquals(200, json.status)
                assertTrue(json.body.contains(""""file_path":"$output""""))
                assertFalse(json.body.contains("b64_json"))
                val stream = sendHttp(port, "POST", route, pathBody.dropLast(1) + ""","mobi_progress":true}""", app)
                assertEquals(200, stream.status)
                assertTrue(stream.body.contains(""""type":"progress""""))
                assertTrue(stream.body.contains(""""type":"completed""""))
                assertTrue(stream.body.contains(""""file_path":"$output""""))
                assertFalse(stream.body.contains("b64_json"))
            }
        }
    }

    @Test
    fun videoModelAddsASeparateCurlExample() {
        val spec = ImageApiSnippetBuilder.Spec(
            baseUrl = "http://127.0.0.1:8081/v1", modelId = "still", videoModelId = "h3",
            authEnabled = true,
        )
        val snippet = ImageApiSnippetBuilder.buildCurlCommand(spec)
        assertTrue(snippet.contains("/v1/images/generations"))
        assertTrue(snippet.contains("/v1/videos/generations"))
        assertTrue(snippet.contains(""""model":"h3""""))
        assertTrue(snippet.contains(""""frames":56"""))
        assertFalse(ImageApiSnippetBuilder.buildCurlCommand(spec.copy(includeImage = false)).contains("/v1/images/"))
    }

    @Test
    fun streamFailureSendsAnErrorEvent() {
        val backend = mediaBackend().apply {
            onDraw = { throw ImageLocalApiServer.HttpError(503, "server_error", "engine_busy", "Busy.") }
        }
        ImageLocalApiServer("127.0.0.1", 0, backend = backend).use { server ->
            val reply = sendHttp(server.start(), "POST", "/v1/images/generations", """{"prompt":"cat","stream":true}""")
            assertEquals(200, reply.status)
            assertTrue(reply.body.contains(""""type":"error""""))
            assertTrue(reply.body.contains(""""code":"engine_busy""""))
            assertFalse(reply.body.contains("completed"))
        }
    }

    @Test
    fun closeDisconnectsPartialRequestsIncludingQueuedClientsAndRejectsOverflow() {
        fun assertDisconnected(socket: Socket) {
            socket.soTimeout = 2_000
            try {
                assertEquals(-1, socket.getInputStream().read())
            } catch (_: SocketException) {
                // Closing a socket with unread request bytes can send a reset.
            }
        }

        ImageLocalApiServer("127.0.0.1", 0, backend = FakeBackend(), requestReadTimeoutMs = 60_000).use { server ->
            val port = server.start()
            val clients = mutableListOf<Socket>()
            try {
                // Occupy four workers and all sixteen queue slots with incomplete bodies.
                val partial = "POST /v1/images/generations HTTP/1.1\r\nContent-Length: 32\r\n\r\n{".toByteArray()
                repeat(20) {
                    val socket = Socket("127.0.0.1", port)
                    clients.add(socket)
                    socket.getOutputStream().write(partial)
                }
                val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
                while (server.acceptedClientCount < clients.size && System.nanoTime() < deadline) {
                    Thread.sleep(5)
                }
                assertEquals(clients.size, server.acceptedClientCount)
                Socket("127.0.0.1", port).use { assertDisconnected(it) }
                server.close()
                assertEquals(0, server.acceptedClientCount)
                clients.forEach { assertDisconnected(it) }
                assertEquals(200, sendHttp(server.start(), "GET", "/health").status)
            } finally {
                clients.forEach { it.close() }
            }
        }
    }

    @Test
    fun unloadExceptionOrSkippedUnloadReturnsRetryable503AndReleasesGenerationSlot() {
        val backend = FakeBackend()
        ImageLocalApiServer("127.0.0.1", 0, backend = backend).use { server ->
            val port = server.start()
            for (throws in listOf(true, false)) {
                backend.onGenerate = {
                    runBlocking {
                        ImageApiMemoryGuard.requireReleased(
                            ChatModelRelease.confirm(
                                unload = { if (throws) error("private-engine-error") },
                                state = { LlamaState.ModelReady },
                                modelId = { "chat" },
                            ),
                        )
                    }
                    error("Image loading must not start")
                }
                val reply = sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"test"}""")
                assertEquals(503, reply.status)
                assertEquals("5", reply.headers["Retry-After"]?.firstOrNull())
                assertTrue(reply.body.contains("llm_unload_failed"))
                assertFalse(reply.body.contains("private-engine-error"))
                assertFalse(server.isApiGenerating)
            }
        }
    }

    @Test
    fun unloadChecksCompletionAndPropagatesCancellation() = runBlocking {
        var released = false
        ImageApiMemoryGuard.requireReleased(ChatModelRelease.confirm(
            unload = { released = true }, state = { LlamaState.Initialized }, modelId = { null },
        ))
        assertTrue(released)
        val cancellation = CancellationException("cancelled")
        try {
            ChatModelRelease.confirm(
                unload = { throw cancellation }, state = { LlamaState.Initialized }, modelId = { null },
            )
            error("Expected cancellation")
        } catch (e: CancellationException) {
            assertTrue(e === cancellation)
        }
    }

    @Test
    fun backendFailuresKeepErrorCodesWithoutExposingDiagnostics() {
        val secret = "/private/engine/prompt-secret"
        val backend = FakeBackend()
        ImageLocalApiServer("127.0.0.1", 0, backend = backend).use { server ->
            val port = server.start()
            for (code in listOf("internal_error", "generation_failed", "model_load_failed")) {
                backend.onGenerate = {
                    if (code == "internal_error") error(secret)
                    throw ImageLocalApiServer.HttpError(500, "server_error", code, secret)
                }
                val reply = sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"test"}""")
                assertEquals(500, reply.status)
                assertTrue(reply.body.contains(code))
                assertFalse(reply.body.contains(secret))
            }
            val malformed = sendHttp(port, "POST", "/v1/images/generations", "{" + secret)
            assertEquals(400, malformed.status)
            assertTrue(malformed.body.contains("invalid_json"))
            assertFalse(malformed.body.contains(secret))
        }
    }

    @Test
    fun healthAndModelsEndpointsReturnExpectedOpenAiJson() {
        val backend = FakeBackend(loadedId = "sd-moss-image-q4")
        ImageLocalApiServer(
            bindHost = "127.0.0.1",
            requestedPort = 0,
            backend = backend,
            clockEpochSeconds = { 1_735_000_000L },
        ).use { server ->
            val port = server.start()
            assertTrue(port > 0)

            val health = sendHttp(port, "GET", "/health")
            assertEquals(200, health.status)
            val healthJson = LocalServerChatClient.MinimalJson.parse(health.body) as Map<*, *>
            assertEquals("ok", healthJson["status"])
            assertEquals("imagegen", healthJson["engine"])
            assertEquals(false, healthJson["busy"])
            assertEquals("sd-moss-image-q4", healthJson["loaded_model"])

            val models = sendHttp(port, "GET", "/v1/models")
            assertEquals(200, models.status)
            val modelsJson = LocalServerChatClient.MinimalJson.parse(models.body) as Map<*, *>
            assertEquals("list", modelsJson["object"])
            val data = modelsJson["data"] as List<*>
            assertEquals(1, data.size)
            val entry = data[0] as Map<*, *>
            assertEquals("sd-moss-image-q4", entry["id"])
            assertEquals("model", entry["object"])
            assertEquals("mobiinfer", entry["owned_by"])
        }
    }

    @Test
    fun imageGenerationReturnsOpenAiB64JsonAndTimings() {
        val capturedReq = AtomicReference<ImageLocalApiServer.GenerationRequest?>(null)
        val backend = FakeBackend(
            onGenerate = { req ->
                capturedReq.set(req)
                ImageLocalApiServer.GenerationResult(
                    pngBytes = SAMPLE_PNG_BYTES,
                    seedUsed = req.seed,
                    modelId = req.modelId,
                    width = req.width,
                    height = req.height,
                    timings = ImageLocalApiServer.GenerationTimings(
                        loadMs = 100L,
                        textEncodeMs = 250L,
                        diffusionTotalMs = 800L,
                        steps = req.steps,
                        diffusionMsPerStep = 100.0,
                        vaeDecodeMs = 150L,
                        totalMs = 1300L,
                    ),
                )
            }
        )
        ImageLocalApiServer(
            bindHost = "127.0.0.1",
            requestedPort = 0,
            backend = backend,
            clockEpochSeconds = { 1_735_000_123L },
        ).use { server ->
            val port = server.start()
            val payload = """
                {
                  "prompt": "A sunlit ceramic teapot",
                  "negative_prompt": "blurry",
                  "size": "256x256",
                  "n": 1,
                  "response_format": "b64_json",
                  "steps": 6,
                  "cfg_scale": 1.5,
                  "seed": 42
                }
            """.trimIndent()
            val reply = sendHttp(port, "POST", "/v1/images/generations", payload)
            assertEquals(200, reply.status)

            val req = capturedReq.get()
            assertNotNull(req)
            assertEquals("A sunlit ceramic teapot", req!!.prompt)
            assertEquals("blurry", req.negativePrompt)
            assertEquals("sd-moss-image-q4", req.modelId)
            assertEquals(256, req.width)
            assertEquals(256, req.height)
            assertEquals(6, req.steps)
            assertEquals(1.5f, req.cfgScale, 0.001f)
            assertEquals(42L, req.seed)

            val json = LocalServerChatClient.MinimalJson.parse(reply.body) as Map<*, *>
            assertEquals(1_735_000_123L, json["created"])
            val data = json["data"] as List<*>
            assertEquals(1, data.size)
            val item = data[0] as Map<*, *>
            val decoded = Base64.getDecoder().decode(item["b64_json"] as String)
            assertArrayEquals(SAMPLE_PNG_BYTES, decoded)
            assertEquals(42L, item["seed"])

            val timings = json["timings"] as Map<*, *>
            assertEquals(100L, timings["load_ms"])
            assertEquals(250L, timings["text_encode_ms"])
            assertEquals(800L, timings["diffusion_total_ms"])
            assertEquals(6L, timings["steps"])
            assertEquals(150L, timings["vae_decode_ms"])
            assertEquals(1300L, timings["total_ms"])
        }
    }

    @Test
    fun requestValidationRejectsInvalidParametersWith400AndUnknownModelWith404() {
        val backend = FakeBackend()
        ImageLocalApiServer(
            bindHost = "127.0.0.1",
            requestedPort = 0,
            backend = backend,
        ).use { server ->
            val port = server.start()

            // Blank prompt -> 400
            assertEquals(400, sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"   "}""").status)
            // Missing prompt -> 400
            assertEquals(400, sendHttp(port, "POST", "/v1/images/generations", """{}""").status)
            // Invalid size (not multiple of 64 or out of range) -> 400
            assertEquals(400, sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"cat","size":"300x300"}""").status)
            assertEquals(400, sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"cat","size":"128x128"}""").status)
            assertEquals(400, sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"cat","size":"2048x2048"}""").status)
            // n != 1 -> 400
            assertEquals(400, sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"cat","n":2}""").status)
            assertEquals(400, sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"cat","n":0}""").status)
            // response_format != b64_json -> 400
            assertEquals(400, sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"cat","response_format":"url"}""").status)
            // steps out of 1..32 -> 400
            assertEquals(400, sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"cat","steps":0}""").status)
            assertEquals(400, sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"cat","steps":33}""").status)
            // cfg_scale out of 0.5..15.0 -> 400
            assertEquals(400, sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"cat","cfg_scale":0.4}""").status)
            assertEquals(400, sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"cat","cfg_scale":15.5}""").status)
            // Malformed JSON -> 400
            assertEquals(400, sendHttp(port, "POST", "/v1/images/generations", """{"prompt": """).status)
            // Unknown model -> 404
            assertEquals(404, sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"cat","model":"missing-model"}""").status)
            // Wrong method -> 405
            assertEquals(405, sendHttp(port, "GET", "/v1/images/generations").status)
            // Unknown route -> 404
            assertEquals(404, sendHttp(port, "GET", "/v1/unknown").status)
            // Default size (omitted) -> 512x512 succeeds
            val ok = sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"cat"}""")
            assertEquals(200, ok.status)
            val parsed = LocalServerChatClient.MinimalJson.parse(ok.body) as Map<*, *>
            assertEquals("512x512", parsed["size"])
            // Non-square valid multiple-of-64 size -> succeeds
            val rect = sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"cat","size":"320x448"}""")
            assertEquals(200, rect.status)
            val rectParsed = LocalServerChatClient.MinimalJson.parse(rect.body) as Map<*, *>
            assertEquals("320x448", rectParsed["size"])
        }
    }

    @Test
    fun bearerAuthProtectsV1RoutesWhileHealthAndOptionsRemainAccessible() {
        val secretKey = ImageLocalApiServer.generateSecureApiKey()
        assertTrue(secretKey.startsWith("sk-mobi-"))
        assertEquals("sk-mobi-".length + 32, secretKey.length)

        val backend = FakeBackend()
        ImageLocalApiServer(
            bindHost = "127.0.0.1",
            requestedPort = 0,
            apiKey = secretKey,
            backend = backend,
        ).use { server ->
            val port = server.start()

            // /health remains open for liveness probes.
            assertEquals(200, sendHttp(port, "GET", "/health").status)
            // OPTIONS CORS preflight succeeds with 204.
            val preflight = sendHttp(port, "OPTIONS", "/v1/images/generations")
            assertEquals(204, preflight.status)

            // Missing or wrong key -> 401
            assertEquals(401, sendHttp(port, "GET", "/v1/models").status)
            assertEquals(
                401,
                sendHttp(port, "GET", "/v1/models", headers = mapOf("Authorization" to "Bearer wrong-key")).status,
            )
            assertEquals(
                401,
                sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"cat"}""").status,
            )

            // Exact Bearer key -> 200
            assertEquals(
                200,
                sendHttp(port, "GET", "/v1/models", headers = mapOf("Authorization" to "Bearer $secretKey")).status,
            )
            assertEquals(
                200,
                sendHttp(
                    port,
                    "POST",
                    "/v1/images/generations",
                    """{"prompt":"cat"}""",
                    headers = mapOf("Authorization" to "Bearer $secretKey"),
                ).status,
            )
        }
    }

    @Test
    fun singleFlightMutexRejectsConcurrentGenerationWith503AndRetryAfter() {
        val entered = CountDownLatch(1)
        val release = CountDownLatch(1)
        val backend = FakeBackend(
            onGenerate = { req ->
                entered.countDown()
                assertTrue(release.await(5, TimeUnit.SECONDS))
                ImageLocalApiServer.GenerationResult(
                    pngBytes = SAMPLE_PNG_BYTES,
                    seedUsed = 7L,
                    modelId = req.modelId,
                    width = req.width,
                    height = req.height,
                )
            }
        )
        val pool = Executors.newSingleThreadExecutor()
        try {
            ImageLocalApiServer(
                bindHost = "127.0.0.1",
                requestedPort = 0,
                backend = backend,
            ).use { server ->
                val port = server.start()

                val firstFuture = pool.submit<HttpReply> {
                    sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"first"}""")
                }
                assertTrue("First request did not enter backend", entered.await(5, TimeUnit.SECONDS))

                // /health reports busy=true concurrently while worker 1 is generating.
                val health = sendHttp(port, "GET", "/health")
                assertEquals(200, health.status)
                val healthJson = LocalServerChatClient.MinimalJson.parse(health.body) as Map<*, *>
                assertEquals(true, healthJson["busy"])

                // Concurrent second POST immediately returns 503 + Retry-After header.
                val second = sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"second"}""")
                assertEquals(503, second.status)
                assertEquals("5", second.headers["Retry-After"]?.firstOrNull())
                val errJson = LocalServerChatClient.MinimalJson.parse(second.body) as Map<*, *>
                val errObj = errJson["error"] as Map<*, *>
                assertEquals("engine_busy", errObj["code"])

                release.countDown()
                val first = firstFuture.get(5, TimeUnit.SECONDS)
                assertEquals(200, first.status)

                // After completion, mutex is released and next request succeeds.
                val healthAfter = sendHttp(port, "GET", "/health")
                val afterJson = LocalServerChatClient.MinimalJson.parse(healthAfter.body) as Map<*, *>
                assertEquals(false, afterJson["busy"])
            }
        } finally {
            release.countDown()
            pool.shutdownNow()
        }
    }

    @Test
    fun oversizedRequestBodyReturns413PayloadTooLarge() {
        val backend = FakeBackend()
        ImageLocalApiServer(
            bindHost = "127.0.0.1",
            requestedPort = 0,
            backend = backend,
        ).use { server ->
            val port = server.start()
            val oversizedLen = ImageLocalApiServer.MAX_REQUEST_BODY_BYTES + 1024
            Socket("127.0.0.1", port).use { sock ->
                sock.soTimeout = 5_000
                val out = sock.getOutputStream()
                val req = "POST /v1/images/generations HTTP/1.1\r\n" +
                    "Host: 127.0.0.1:$port\r\n" +
                    "Content-Type: application/json\r\n" +
                    "Content-Length: $oversizedLen\r\n" +
                    "Connection: close\r\n\r\n"
                out.write(req.toByteArray(StandardCharsets.ISO_8859_1))
                out.flush()
                val rawResp = sock.getInputStream().readBytes().toString(StandardCharsets.UTF_8)
                assertTrue("Expected 413 response, got: $rawResp", rawResp.startsWith("HTTP/1.1 413"))
            }
        }
    }

    @Test
    fun memoryCoexistenceGuardRespects5Point5GiBThresholdAndLlmBusyState() {
        val threshold = ImageApiMemoryGuard.MIN_MEM_AVAILABLE_WITH_LLM_BYTES
        assertEquals(5632L * 1024L * 1024L, threshold)

        // No LLM loaded & idle -> always proceed regardless of free RAM.
        assertEquals(
            ImageApiMemoryGuard.Action.PROCEED,
            ImageApiMemoryGuard.decide(2L * 1024L * 1024L * 1024L, llamaLoaded = false, llamaBusy = false),
        )
        // Idle dense LLM with >= 5.5 GiB available -> keep dense LLM resident.
        assertEquals(
            ImageApiMemoryGuard.Action.PROCEED,
            ImageApiMemoryGuard.decide(threshold, llamaLoaded = true, llamaBusy = false),
        )
        // Busy LLM MUST ALWAYS be rejected regardless of MemAvailable (zero HTP0 overlap).
        assertEquals(
            ImageApiMemoryGuard.Action.REJECT_LLM_BUSY,
            ImageApiMemoryGuard.decide(threshold + 16L * 1024L * 1024L * 1024L, llamaLoaded = true, llamaBusy = true),
        )
        assertEquals(
            ImageApiMemoryGuard.Action.REJECT_LLM_BUSY,
            ImageApiMemoryGuard.decide(threshold - 1L, llamaLoaded = true, llamaBusy = true),
        )
        // Idle Hexagon MoE LLM MUST ALWAYS be unloaded regardless of MemAvailable.
        assertEquals(
            ImageApiMemoryGuard.Action.UNLOAD_LLM_FIRST,
            ImageApiMemoryGuard.decide(
                24L * 1024L * 1024L * 1024L,
                llamaLoaded = true,
                llamaBusy = false,
                llamaIsMoe = true,
            ),
        )
        // Idle LLM with external :8080 Local API exposed MUST be unloaded so async C++ HTTP
        // requests cannot race into HTP0 mid-draw.
        assertEquals(
            ImageApiMemoryGuard.Action.UNLOAD_LLM_FIRST,
            ImageApiMemoryGuard.decide(
                24L * 1024L * 1024L * 1024L,
                llamaLoaded = true,
                llamaBusy = false,
                llmExternalApiExposed = true,
            ),
        )
        // Idle dense LLM with < max(5.5 GiB, requiredBytes) -> gracefully unload LLM first.
        assertEquals(
            ImageApiMemoryGuard.Action.UNLOAD_LLM_FIRST,
            ImageApiMemoryGuard.decide(threshold - 1L, llamaLoaded = true, llamaBusy = false),
        )
        val largeImageNeed = 13L * 1024L * 1024L * 1024L
        assertEquals(
            ImageApiMemoryGuard.Action.UNLOAD_LLM_FIRST,
            ImageApiMemoryGuard.decide(
                largeImageNeed - 1L,
                llamaLoaded = true,
                llamaBusy = false,
                requiredBytes = largeImageNeed,
            ),
        )
        assertEquals(
            ImageApiMemoryGuard.Action.PROCEED,
            ImageApiMemoryGuard.decide(
                largeImageNeed,
                llamaLoaded = true,
                llamaBusy = false,
                requiredBytes = largeImageNeed,
            ),
        )

        // /proc/meminfo parsing.
        val sampleMeminfo = """
            MemTotal:       15600000 kB
            MemFree:          400000 kB
            MemAvailable:    6291456 kB
            Buffers:           12345 kB
        """.trimIndent()
        assertEquals(6291456L * 1024L, ImageApiMemoryGuard.parseProcMemAvailableBytes(sampleMeminfo))
        assertNull(ImageApiMemoryGuard.parseProcMemAvailableBytes("MemTotal: 1000 kB\n"))
    }

    @Test
    fun imageApiSnippetBuilderFormatsCurlSafelyWithAndWithoutAuth() {
        val noAuth = ImageApiSnippetBuilder.buildCurlCommand(
            ImageApiSnippetBuilder.Spec(
                baseUrl = "http://127.0.0.1:8081/v1",
                modelId = "sd-moss-image-q4",
                size = "512x512",
                authEnabled = false,
            )
        )
        assertTrue(noAuth.contains("'http://127.0.0.1:8081/v1/images/generations'"))
        assertTrue(noAuth.contains("\"model\":\"sd-moss-image-q4\""))
        assertFalse(noAuth.contains("Authorization:"))

        val sampleToken = ImageLocalApiServer.generateSecureApiKey()
        val maskedAuth = ImageApiSnippetBuilder.buildCurlCommand(
            ImageApiSnippetBuilder.Spec(
                baseUrl = "http://192.0.2.10:8081/v1",
                modelId = "sd-moss-image-q4",
                authEnabled = true,
                apiKey = sampleToken,
                includeRealApiKey = false,
            )
        )
        assertTrue(maskedAuth.contains("Authorization: Bearer YOUR_API_KEY"))
        assertFalse(maskedAuth.contains(sampleToken))

        val realAuth = ImageApiSnippetBuilder.buildCurlCommand(
            ImageApiSnippetBuilder.Spec(
                baseUrl = "http://192.0.2.10:8081/v1",
                modelId = "sd-moss-image-q4",
                authEnabled = true,
                apiKey = sampleToken,
                includeRealApiKey = true,
            )
        )
        assertTrue(realAuth.contains("Authorization: Bearer $sampleToken"))
    }

    @Test
    fun imageApiSnippetLetsServerChooseWhenNoCheckpointIsKnown() {
        val curl = ImageApiSnippetBuilder.buildCurlCommand(
            ImageApiSnippetBuilder.Spec(
                baseUrl = "http://127.0.0.1:8081/v1",
                modelId = null,
            )
        )
        assertFalse(curl.contains("\"model\":"))
        assertTrue(curl.contains("\"prompt\":"))
    }

    @Test
    fun foregroundServiceHelpersParseActionsAndFormatNotificationText() {
        assertEquals(
            ImageApiForegroundService.ServiceAction.START,
            ImageApiForegroundService.parseAction(null),
        )
        assertEquals(
            ImageApiForegroundService.ServiceAction.START,
            ImageApiForegroundService.parseAction(ImageApiForegroundService.ACTION_START),
        )
        assertEquals(
            ImageApiForegroundService.ServiceAction.STOP,
            ImageApiForegroundService.parseAction(ImageApiForegroundService.ACTION_STOP),
        )
        assertEquals(
            ImageApiForegroundService.ServiceAction.UNKNOWN,
            ImageApiForegroundService.parseAction("com.example.OTHER"),
        )
        assertEquals(
            "MobiInfer Image API · http://127.0.0.1:8081/v1",
            ImageApiForegroundService.buildNotificationTitle("MobiInfer Image API", "http://127.0.0.1:8081/v1"),
        )
        assertEquals(
            "MOSS-Image Q4 · Loopback",
            ImageApiForegroundService.buildNotificationText("MOSS-Image Q4", "Loopback"),
        )
        // Distinct notification ID & channel from LLM LocalApiForegroundService.
        assertFalse(ImageApiForegroundService.NOTIFICATION_ID == LocalApiForegroundService.NOTIFICATION_ID)
        assertFalse(ImageApiForegroundService.CHANNEL_ID == LocalApiForegroundService.CHANNEL_ID)
    }

    @Test
    fun pureKotlinBase64EncoderMatchesJavaBase64AcrossLengths() {
        for (len in 0..67) {
            val bytes = ByteArray(len) { idx -> ((idx * 37 + 13) and 0xFF).toByte() }
            assertEquals(
                Base64.getEncoder().encodeToString(bytes),
                ImageLocalApiServer.encodeBase64(bytes),
            )
        }
    }

    private fun sendRawHttp(port: Int, rawRequest: String): String {
        Socket("127.0.0.1", port).use { sock ->
            sock.soTimeout = 5_000
            val out = sock.getOutputStream()
            out.write(rawRequest.toByteArray(StandardCharsets.ISO_8859_1))
            out.flush()
            return sock.getInputStream().readBytes().toString(StandardCharsets.UTF_8)
        }
    }

    @Test
    fun chunkedIntOverflowReturns413WithoutOomAndTrailersAreCapped() {
        val backend = FakeBackend()
        ImageLocalApiServer(
            bindHost = "127.0.0.1",
            requestedPort = 0,
            backend = backend,
        ).use { server ->
            val port = server.start()

            // P0 regression: 1-byte chunk followed by 0x7fffffff must NOT overflow Int or OOM.
            val overflowReq = "POST /v1/images/generations HTTP/1.1\r\n" +
                "Host: 127.0.0.1:$port\r\n" +
                "Transfer-Encoding: chunked\r\n" +
                "Connection: close\r\n\r\n" +
                "1\r\n" +
                "{\r\n" +
                "7fffffff\r\n"
            val overflowResp = sendRawHttp(port, overflowReq)
            assertTrue("Expected 413 for chunked 0x7fffffff overflow, got: $overflowResp", overflowResp.startsWith("HTTP/1.1 413"))

            // Unbounded trailer loop protection (> MAX_HEADER_COUNT trailers rejected with 431).
            val trailers = buildString {
                for (i in 1..(ImageLocalApiServer.MAX_HEADER_COUNT + 5)) {
                    append("X-Trailer-").append(i).append(": value\r\n")
                }
            }
            val trailerReq = "POST /v1/images/generations HTTP/1.1\r\n" +
                "Host: 127.0.0.1:$port\r\n" +
                "Transfer-Encoding: chunked\r\n" +
                "Connection: close\r\n\r\n" +
                "2\r\n{}\r\n" +
                "0\r\n" +
                trailers +
                "\r\n"
            val trailerResp = sendRawHttp(port, trailerReq)
            assertTrue("Expected 431 for excessive chunked trailers, got: $trailerResp", trailerResp.startsWith("HTTP/1.1 431"))

            // Valid chunked request still succeeds cleanly.
            val chunkPayload = """{"prompt":"chunked teapot"}"""
            val hexLen = chunkPayload.toByteArray(StandardCharsets.UTF_8).size.toString(16)
            val validChunked = "POST /v1/images/generations HTTP/1.1\r\n" +
                "Host: 127.0.0.1:$port\r\n" +
                "Transfer-Encoding: chunked\r\n" +
                "Connection: close\r\n\r\n" +
                "$hexLen\r\n$chunkPayload\r\n0\r\n\r\n"
            val validResp = sendRawHttp(port, validChunked)
            assertTrue("Expected 200 for valid chunked request, got: $validResp", validResp.startsWith("HTTP/1.1 200"))
        }
    }

    @Test
    fun framingSmugglingDuplicateContentLengthAndUnsupportedTransferEncodingRejected() {
        val backend = FakeBackend()
        ImageLocalApiServer(
            bindHost = "127.0.0.1",
            requestedPort = 0,
            backend = backend,
        ).use { server ->
            val port = server.start()

            // Duplicate Content-Length -> 400
            val dupCl = "POST /v1/images/generations HTTP/1.1\r\n" +
                "Host: 127.0.0.1:$port\r\n" +
                "Content-Length: 10\r\n" +
                "Content-Length: 20\r\n" +
                "Connection: close\r\n\r\n"
            assertTrue(sendRawHttp(port, dupCl).startsWith("HTTP/1.1 400"))

            // Both Transfer-Encoding and Content-Length -> 400
            val bothTeCl = "POST /v1/images/generations HTTP/1.1\r\n" +
                "Host: 127.0.0.1:$port\r\n" +
                "Transfer-Encoding: chunked\r\n" +
                "Content-Length: 5\r\n" +
                "Connection: close\r\n\r\n"
            assertTrue(sendRawHttp(port, bothTeCl).startsWith("HTTP/1.1 400"))

            // Unsupported Transfer-Encoding: gzip -> 501
            val gzipTe = "POST /v1/images/generations HTTP/1.1\r\n" +
                "Host: 127.0.0.1:$port\r\n" +
                "Transfer-Encoding: gzip\r\n" +
                "Connection: close\r\n\r\n"
            assertTrue(sendRawHttp(port, gzipTe).startsWith("HTTP/1.1 501"))

            // Oversized negative_prompt -> 400
            val longNeg = "x".repeat(ImageLocalApiServer.MAX_PROMPT_CHARS + 1)
            val negResp = sendHttp(
                port,
                "POST",
                "/v1/images/generations",
                """{"prompt":"cat","negative_prompt":"$longNeg"}""",
            )
            assertEquals(400, negResp.status)
        }
    }

    @Test
    fun slowlorisOverallReadDeadlineReturns408() {
        val backend = FakeBackend()
        ImageLocalApiServer(
            bindHost = "127.0.0.1",
            requestedPort = 0,
            backend = backend,
            requestReadTimeoutMs = 250L,
        ).use { server ->
            val port = server.start()
            Socket("127.0.0.1", port).use { sock ->
                sock.soTimeout = 3_000
                val out = sock.getOutputStream()
                // Trickle 1 byte every 60ms so per-read timeout wouldn't fire, only wall-clock deadline does.
                val partial = "POST /v1/images/generations HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                try {
                    for (ch in partial) {
                        out.write(ch.code)
                        out.flush()
                        Thread.sleep(60)
                    }
                } catch (_: Exception) {
                    // Server closed socket after sending 408.
                }
                val resp = sock.getInputStream().readBytes().toString(StandardCharsets.UTF_8)
                assertTrue("Expected 408 Slowloris timeout response, got: $resp", resp.startsWith("HTTP/1.1 408"))
            }
        }
    }

    @Test
    fun externallyBusyReturns503AndHealthBusyWithoutLatchingApiStatsBusy() {
        val backend = FakeBackend(externallyBusy = true)
        val latestStats = AtomicReference<ImageLocalApiServer.Stats?>(null)
        ImageLocalApiServer(
            bindHost = "127.0.0.1",
            requestedPort = 0,
            backend = backend,
            onStatsChanged = { latestStats.set(it) },
        ).use { server ->
            val port = server.start()

            // /health reflects external interactive draw so external callers know the engine is busy.
            val health = sendHttp(port, "GET", "/health")
            assertEquals(200, health.status)
            val healthJson = LocalServerChatClient.MinimalJson.parse(health.body) as Map<*, *>
            assertEquals(true, healthJson["busy"])

            // POST /v1/images/generations returns 503 + Retry-After, while Stats.busy stays false
            // (so interactive UI busy cannot latch API busy and cause a permanent self-lockout).
            val post = sendHttp(port, "POST", "/v1/images/generations", """{"prompt":"teapot"}""")
            assertEquals(503, post.status)
            assertEquals("5", post.headers["Retry-After"]?.firstOrNull())
            assertFalse(server.isApiGenerating)
            val stats = latestStats.get()
            assertNotNull(stats)
            assertFalse("Stats.busy must reflect API-owned generation only", stats!!.busy)
            assertEquals(503, stats.lastStatusCode)
        }
    }

    companion object {
        // Minimal valid 1x1 PNG bytes for HTTP transport & base64 round-trip testing.
        private val SAMPLE_PNG_BYTES: ByteArray = Base64.getDecoder().decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        )
    }
}
