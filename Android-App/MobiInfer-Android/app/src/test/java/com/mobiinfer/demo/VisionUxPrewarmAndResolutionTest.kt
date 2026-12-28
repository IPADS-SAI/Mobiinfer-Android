package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class VisionUxPrewarmAndResolutionTest {

    @Test
    fun visionResolutionPresetParsesKnownValuesAndDefaultsSafely() {
        assertEquals(VisionResolutionPreset.FAST, VisionResolutionPreset.fromMaxTokens(256))
        assertEquals(VisionResolutionPreset.BALANCED, VisionResolutionPreset.fromMaxTokens(512))
        assertEquals(VisionResolutionPreset.HIGH_RES, VisionResolutionPreset.fromMaxTokens(1024))
        assertEquals(VisionResolutionPreset.HIGH_RES, VisionResolutionPreset.fromMaxTokens(-1))
        assertEquals(VisionResolutionPreset.HIGH_RES, VisionResolutionPreset.fromMaxTokens(0))
        assertEquals(VisionResolutionPreset.HIGH_RES, VisionResolutionPreset.fromMaxTokens(2048))
    }

    @Test
    fun visionResolutionResolvesLimitsForQwen4Qwen35DenseAndLowVmem() {
        val qwen4 = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-iq2-nl-g16", RuntimeBackend.NPU_HEXAGON))
        assertEquals(64 to 1024, VisionResolutionPreset.resolveTokenLimits(qwen4, VisionResolutionPreset.HIGH_RES))
        assertEquals(64 to 512, VisionResolutionPreset.resolveTokenLimits(qwen4, VisionResolutionPreset.BALANCED))
        assertEquals(64 to 256, VisionResolutionPreset.resolveTokenLimits(qwen4, VisionResolutionPreset.FAST))

        // Qwen3.5 keeps its 1024..1024 default at HIGH_RES while allowing dynamic 64..512 / 64..256.
        val qwen35 = requireNotNull(ModelInfo.findModelFor("qwen35-35b-a3b-q2k", RuntimeBackend.NPU_HEXAGON))
        assertEquals(1024 to 1024, VisionResolutionPreset.resolveTokenLimits(qwen35, VisionResolutionPreset.HIGH_RES))
        assertEquals(64 to 512, VisionResolutionPreset.resolveTokenLimits(qwen35, VisionResolutionPreset.BALANCED))
        assertEquals(64 to 256, VisionResolutionPreset.resolveTokenLimits(qwen35, VisionResolutionPreset.FAST))

        // Dense VLM without model-level token overrides keeps (-1, -1) at default HIGH_RES,
        // caps to TIGHT_VMEM_MAX_TOKENS on low-VMEM, and respects explicit 512/256 speed presets.
        val qwen3vl = requireNotNull(ModelInfo.findModelFor("qwen3-vl-4b-instruct", RuntimeBackend.NPU_HEXAGON))
        assertEquals(-1 to -1, VisionResolutionPreset.resolveTokenLimits(qwen3vl, VisionResolutionPreset.HIGH_RES, lowVmem = false))
        assertEquals(-1 to 1024, VisionResolutionPreset.resolveTokenLimits(qwen3vl, VisionResolutionPreset.HIGH_RES, lowVmem = true))
        assertEquals(64 to 512, VisionResolutionPreset.resolveTokenLimits(qwen3vl, VisionResolutionPreset.BALANCED, lowVmem = true))
        assertEquals(64 to 256, VisionResolutionPreset.resolveTokenLimits(qwen3vl, VisionResolutionPreset.FAST, lowVmem = true))
    }

    @Test
    fun visionResolutionFormatsValueLabelsAndHintIds() {
        assertEquals(
            "256 tok · Fast",
            VisionResolutionPreset.formatValueLabel(VisionResolutionPreset.FAST, "Fast", "Balanced", "High-Res OCR")
        )
        assertEquals(
            "512 tok · Balanced",
            VisionResolutionPreset.formatValueLabel(VisionResolutionPreset.BALANCED, "Fast", "Balanced", "High-Res OCR")
        )
        assertEquals(
            "1024 tok · High-Res OCR",
            VisionResolutionPreset.formatValueLabel(VisionResolutionPreset.HIGH_RES, "Fast", "Balanced", "High-Res OCR")
        )
        assertEquals(R.string.vision_res_hint_fast, VisionResolutionPreset.hintResId(VisionResolutionPreset.FAST))
        assertEquals(R.string.vision_res_hint_balanced, VisionResolutionPreset.hintResId(VisionResolutionPreset.BALANCED))
        assertEquals(R.string.vision_res_hint_high, VisionResolutionPreset.hintResId(VisionResolutionPreset.HIGH_RES))
    }

    @Test
    fun prewarmPolicyProceedsOnlyWhenAllSafetyAndIdleGuardsPass() {
        fun eval(
            isHexagonNpuMoe: Boolean = true,
            hasDeferredVision: Boolean = true,
            visionAlreadyLoaded: Boolean = false,
            inFlight: Boolean = false,
            engineReady: Boolean = true,
            isCallerBusy: Boolean = false,
            isImageMode: Boolean = false,
            loopbackPort: Int = 8080,
            internalToken: String = "secret-internal-token",
            availMemBytes: Long = 2L * 1024L * 1024L * 1024L,
            lowMemory: Boolean = false,
        ) = VisionPrewarmPolicy.evaluate(
            isHexagonNpuMoe = isHexagonNpuMoe,
            hasDeferredVision = hasDeferredVision,
            visionAlreadyLoaded = visionAlreadyLoaded,
            inFlight = inFlight,
            engineReady = engineReady,
            isCallerBusy = isCallerBusy,
            isImageMode = isImageMode,
            loopbackPort = loopbackPort,
            internalToken = internalToken,
            availMemBytes = availMemBytes,
            lowMemory = lowMemory,
        )

        assertEquals(VisionPrewarmPolicy.Decision.Proceed, eval())
        // The worker applies the projector-specific watermark after this coarse check.
        assertEquals(1024L shl 20, VisionPrewarmPolicy.MIN_AVAIL_MEM_BYTES)
        assertEquals(VisionPrewarmPolicy.Decision.Proceed, eval(availMemBytes = VisionPrewarmPolicy.MIN_AVAIL_MEM_BYTES))
        assertEquals(VisionPrewarmPolicy.Decision.Skip("unknown_avail_ram"), eval(availMemBytes = -1L))
        assertEquals(VisionPrewarmPolicy.Decision.Proceed, eval(availMemBytes = 1272L shl 20))

        assertEquals(VisionPrewarmPolicy.Decision.Skip("not_npu_moe"), eval(isHexagonNpuMoe = false))
        assertEquals(VisionPrewarmPolicy.Decision.Skip("image_gen_mode"), eval(isImageMode = true))
        assertEquals(VisionPrewarmPolicy.Decision.Skip("no_deferred_vision"), eval(hasDeferredVision = false))
        assertEquals(VisionPrewarmPolicy.Decision.Skip("already_loaded"), eval(visionAlreadyLoaded = true))
        assertEquals(VisionPrewarmPolicy.Decision.Skip("in_flight"), eval(inFlight = true))
        assertEquals(VisionPrewarmPolicy.Decision.Skip("engine_not_ready"), eval(engineReady = false))
        assertEquals(VisionPrewarmPolicy.Decision.Skip("caller_busy"), eval(isCallerBusy = true))
        assertEquals(VisionPrewarmPolicy.Decision.Skip("loopback_unavailable"), eval(loopbackPort = 0))
        assertEquals(VisionPrewarmPolicy.Decision.Skip("missing_internal_token"), eval(internalToken = "   "))
        assertEquals(VisionPrewarmPolicy.Decision.Skip("os_low_memory"), eval(lowMemory = true))
        assertEquals(
            VisionPrewarmPolicy.Decision.Skip("low_avail_ram"),
            eval(availMemBytes = VisionPrewarmPolicy.MIN_AVAIL_MEM_BYTES - 1L)
        )
    }

    @Test
    fun parseVisionPrewarmResultHandlesAllStatusPayloadsAndMalformedJson() {
        val loaded = LocalServerChatClient.parseVisionPrewarmResult(
            """{"status":"loaded","prewarmed":true,"elapsed_ms":812,"vision_htp":true}"""
        )
        assertNotNull(loaded)
        assertEquals("loaded", loaded!!.status)
        assertTrue(loaded.prewarmed)
        assertTrue(loaded.isReady)
        assertEquals(812L, loaded.elapsedMs)
        assertEquals("", loaded.reason)

        val already = LocalServerChatClient.parseVisionPrewarmResult(
            """{"status":"already_loaded","prewarmed":false,"elapsed_ms":0}"""
        )
        assertNotNull(already)
        assertTrue(already!!.isReady)
        assertFalse(already.prewarmed)

        for (reason in listOf("low_ram", "unknown_ram", "insufficient_headroom", "cached_prompt")) {
            val skipped = LocalServerChatClient.parseVisionPrewarmResult(
                """{"status":"skipped","reason":"$reason","prewarmed":false,"elapsed_ms":0}"""
            )
            assertNotNull(skipped)
            assertFalse(skipped!!.isReady)
            assertEquals(reason, skipped.reason)
        }

        val inFlight = LocalServerChatClient.parseVisionPrewarmResult(
            """{"status":"in_flight","prewarmed":false,"elapsed_ms":0}"""
        )
        assertNotNull(inFlight)
        assertFalse(inFlight!!.isReady)
        assertEquals("in_flight", inFlight.status)

        assertNull(LocalServerChatClient.parseVisionPrewarmResult("not-json"))
        assertNull(LocalServerChatClient.parseVisionPrewarmResult("""{"prewarmed":true}"""))
    }

    @Test
    fun prewarmVisionAlwaysSendsBearerInternalTokenAndHandles401OnSpoofedHeader() {
        val expectedToken = "internal-prewarm-secret-42"
        val receivedAuth = java.util.concurrent.atomic.AtomicReference<String?>(null)
        val server = java.net.ServerSocket(0, 4, java.net.InetAddress.getByName("127.0.0.1"))
        val worker = Thread {
            try {
                // Handle 2 sequential requests: (1) valid bearer token -> 200, (2) missing/wrong token -> 401.
                repeat(2) {
                    server.accept().use { sock ->
                        val reader = java.io.BufferedReader(java.io.InputStreamReader(sock.getInputStream()))
                        val headers = mutableMapOf<String, String>()
                        reader.readLine() // request line
                        while (true) {
                            val line = reader.readLine() ?: break
                            if (line.isEmpty()) break
                            val idx = line.indexOf(':')
                            if (idx > 0) {
                                headers[line.substring(0, idx).trim().lowercase()] = line.substring(idx + 1).trim()
                            }
                        }
                        val auth = headers["authorization"]
                        if (receivedAuth.get() == null) {
                            receivedAuth.set(auth)
                        }
                        val ok = auth == "Bearer $expectedToken"
                        val respBody = if (ok) {
                            """{"status":"loaded","prewarmed":true,"elapsed_ms":321}"""
                        } else {
                            """{"error":{"message":"Invalid API Key","code":401}}"""
                        }
                        val statusLine = if (ok) "HTTP/1.1 200 OK" else "HTTP/1.1 401 Unauthorized"
                        val out = sock.getOutputStream()
                        out.write(
                            ("$statusLine\r\nContent-Type: application/json\r\n" +
                                "Content-Length: ${respBody.toByteArray().size}\r\nConnection: close\r\n\r\n$respBody")
                                .toByteArray(Charsets.UTF_8)
                        )
                        out.flush()
                    }
                }
            } catch (_: Throwable) {
            }
        }
        worker.isDaemon = true
        worker.start()

        try {
            val port = server.localPort
            val okRes = kotlinx.coroutines.runBlocking {
                LocalServerChatClient.prewarmVision(port = port, internalToken = expectedToken)
            }
            assertEquals("Bearer $expectedToken", receivedAuth.get())
            assertNotNull(okRes)
            assertTrue(okRes!!.isReady)
            assertEquals("loaded", okRes.status)
            assertEquals(321L, okRes.elapsedMs)

            // Spoofed/missing token gets 401 -> fail-soft null (never marks vision ready).
            val unauthRes = kotlinx.coroutines.runBlocking {
                LocalServerChatClient.prewarmVision(port = port, internalToken = "")
            }
            assertNull(unauthRes)
        } finally {
            server.close()
            worker.join(2000)
        }
    }
}
