package com.mobiinfer.demo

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
import java.net.Socket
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
    ) : ImageLocalApiServer.Backend {
        override fun listInstalledModels(): List<ImageLocalApiServer.InstalledImageModel> = models
        override fun defaultModelId(): String? = defaultId
        override fun loadedModelId(): String? = loadedId
        override fun isExternallyBusy(): Boolean = externallyBusy
        override fun generate(request: ImageLocalApiServer.GenerationRequest): ImageLocalApiServer.GenerationResult {
            onGenerate?.let { return it(request) }
            loadedId = request.modelId
            return ImageLocalApiServer.GenerationResult(
                pngBytes = SAMPLE_PNG_BYTES,
                seedUsed = if (request.seed >= 0L) request.seed else 1234L,
                modelId = request.modelId,
                width = request.width,
                height = request.height,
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

        // No LLM loaded -> always proceed regardless of free RAM.
        assertEquals(
            ImageApiMemoryGuard.Action.PROCEED,
            ImageApiMemoryGuard.decide(2L * 1024L * 1024L * 1024L, llamaLoaded = false, llamaBusy = false),
        )
        // LLM loaded with >= 5.5 GiB available -> keep LLM resident.
        assertEquals(
            ImageApiMemoryGuard.Action.PROCEED,
            ImageApiMemoryGuard.decide(threshold, llamaLoaded = true, llamaBusy = false),
        )
        assertEquals(
            ImageApiMemoryGuard.Action.PROCEED,
            ImageApiMemoryGuard.decide(threshold + 1024L, llamaLoaded = true, llamaBusy = true),
        )
        // LLM loaded & idle with < 5.5 GiB -> gracefully unload LLM first.
        assertEquals(
            ImageApiMemoryGuard.Action.UNLOAD_LLM_FIRST,
            ImageApiMemoryGuard.decide(threshold - 1L, llamaLoaded = true, llamaBusy = false),
        )
        // LLM loaded & busy with < 5.5 GiB -> reject with 503.
        assertEquals(
            ImageApiMemoryGuard.Action.REJECT_LLM_BUSY,
            ImageApiMemoryGuard.decide(threshold - 1L, llamaLoaded = true, llamaBusy = true),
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

    companion object {
        // Minimal valid 1x1 PNG bytes for HTTP transport & base64 round-trip testing.
        private val SAMPLE_PNG_BYTES: ByteArray = Base64.getDecoder().decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
        )
    }
}
