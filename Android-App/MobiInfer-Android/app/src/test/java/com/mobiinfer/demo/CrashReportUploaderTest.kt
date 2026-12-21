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
