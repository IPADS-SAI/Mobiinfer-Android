package com.mobiinfer.demo

import com.sun.net.httpserver.HttpServer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.net.InetSocketAddress
import java.util.concurrent.atomic.AtomicReference
import java.util.zip.GZIPInputStream

class CrashReportUploaderTest {

    @Test
    fun legacyParserOutputRemovedBeforePreviewAndUpload() {
        val marker = "Failed to parse input at pos 42"
        val unsafe = sampleReport().copy(
            summary = "$marker: synthetic-secret",
            reportText = "prefix $marker: synthetic-secret\nsecond-secret\n    at fake.frame",
        )
        val preview = requireNotNull(CrashReportStore.deserializePending(CrashReportStore.serializePending(unsafe)))
        assertEquals("$marker [REDACTED]", preview.summary)
        assertEquals("prefix $marker [REDACTED]", preview.reportText)
        val payload = CrashReportUploader.buildPayloadJson(unsafe)
        assertFalse(payload.contains("secret"))
        assertTrue(payload.contains(marker))
        val safe = "$marker\n    at real.frame"
        assertEquals(safe, RuntimeLogBuffer.redactSensitive(safe))
        assertEquals(listOf("before"), RuntimeLogBuffer.filterAndRedactLogcatLines(
            sequenceOf("before", unsafe.summary, "second-secret"), 1
        ))
    }

    @Test
    fun legacyParserTailNeverSurvivesSerializationOrUploadAtSizeBoundaries() {
        val token = "SYNTHETIC_PRIVATE_TAIL"
        val sizes = listOf(0, 1, 219, 220, 239, 240, 23999, 24000, 32000, 48000)
        val separators = listOf("\n", "\\n", "\r\n", "\u0000", "🧪", "\n    at fake.frame\n")
        for ((index, size) in sizes.withIndex()) {
            val safe = "Failed to parse input at pos $size"
            val tail = separators[index % separators.size] + token
            val raw = sampleReport().copy(
                summary = "$safe:$tail",
                reportText = "$safe: " + "x".repeat(size) + tail,
            )
            val preview = requireNotNull(CrashReportStore.deserializePending(CrashReportStore.serializePending(raw)))
            for (text in listOf(preview.summary, preview.reportText, CrashReportUploader.buildPayloadJson(raw))) {
                assertTrue("lost offset at size=$size", text.contains(safe))
                assertFalse("leaked tail at size=$size", text.contains(token))
            }
        }
    }

    private fun sampleReport() = CrashReportStore.PendingCrashReport(
        clientReportId = "abcdef0123456789abcdef0123456789",
        crashType = CrashReportStore.TYPE_NATIVE_EXIT,
        exitTimestampMs = 1_700_000_000_000L,
        appVersion = "0.5.9",
        versionCode = 27L,
        androidRelease = "16",
        sdkInt = 36,
        deviceManufacturer = "TestOEM",
        deviceModel = "TestPhone",
        socModel = "SM8975",
        abi = "arm64-v8a",
        summary = "CRASH_NATIVE (status=6)",
        reportText = "# MobiInfer Crash Report\nBearer leaked-key-999\nstack trace line 1",
    )

    @Test
    fun uploadSendsGzippedSanitizedJsonAndParsesCreatedResponse() {
        val capturedEncoding = AtomicReference<String?>()
        val capturedJson = AtomicReference<String?>()
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/v1/crash-reports") { exchange ->
            capturedEncoding.set(exchange.requestHeaders.getFirst("Content-Encoding"))
            val rawBytes = exchange.requestBody.readBytes()
            val body = GZIPInputStream(ByteArrayInputStream(rawBytes)).bufferedReader(Charsets.UTF_8).readText()
            capturedJson.set(body)
            val resp = """{"ok":true,"report_id":"srv1234567890abc","received_at":"2026-12-21T08:00:00Z","deduplicated":false}"""
                .toByteArray(Charsets.UTF_8)
            exchange.responseHeaders.add("Content-Type", "application/json")
            exchange.sendResponseHeaders(201, resp.size.toLong())
            exchange.responseBody.use { it.write(resp) }
        }
        server.start()
        try {
            val url = "http://127.0.0.1:${server.address.port}/api/v1/crash-reports"
            val result = CrashReportUploader.uploadBlocking(
                report = sampleReport(),
                userNote = "Happened on launch",
                endpointUrl = url,
            )
            assertTrue(result is CrashReportUploader.UploadResult.Success)
            val ok = result as CrashReportUploader.UploadResult.Success
            assertEquals("srv1234567890abc", ok.reportId)
            assertFalse(ok.deduplicated)
            assertEquals("gzip", capturedEncoding.get())

            val json = capturedJson.get().orEmpty()
            assertTrue(json.contains("\"crash_type\":\"native_exit\""))
            assertTrue(json.contains("\"user_note\":\"Happened on launch\""))
            assertFalse("API keys must be redacted before upload", json.contains("leaked-key-999"))
        } finally {
            server.stop(0)
        }
    }

    @Test
    fun uploadReturnsStructuredFailureOnServerError() {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/api/v1/crash-reports") { exchange ->
            exchange.requestBody.readBytes()
            val resp = """{"ok":false,"error":"rate_limited"}""".toByteArray(Charsets.UTF_8)
            exchange.sendResponseHeaders(429, resp.size.toLong())
            exchange.responseBody.use { it.write(resp) }
        }
        server.start()
        try {
            val url = "http://127.0.0.1:${server.address.port}/api/v1/crash-reports"
            val result = CrashReportUploader.uploadBlocking(sampleReport(), endpointUrl = url)
            assertTrue(result is CrashReportUploader.UploadResult.Failure)
            val fail = result as CrashReportUploader.UploadResult.Failure
            assertEquals(429, fail.httpCode)
            assertEquals("rate_limited", fail.message)
        } finally {
            server.stop(0)
        }
    }
}
