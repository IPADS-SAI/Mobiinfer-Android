package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.zip.GZIPOutputStream

/**
 * Opt-in HTTPS uploader for sanitized crash and diagnostic reports.
 *
 * Never called automatically — only invoked after explicit user consent.
 * Sends a gzip-compressed JSON payload via [HttpURLConnection] with bounded
 * timeouts and returns a structured [UploadResult].
 */
object CrashReportUploader {

    const val DEFAULT_UPLOAD_URL = "https://mobiinfer.yiguzhaojin.cn/api/v1/crash-reports"
    private const val CONNECT_TIMEOUT_MS = 10_000
    private const val READ_TIMEOUT_MS = 15_000
    private const val MAX_RESPONSE_BYTES = 16 * 1024

    fun displayHost(endpointUrl: String = DEFAULT_UPLOAD_URL): String =
        runCatching { URL(endpointUrl).host }.getOrDefault("").ifBlank { "MobiInfer" }

    sealed interface UploadResult {
        data class Success(val reportId: String, val deduplicated: Boolean) : UploadResult
        data class Failure(val httpCode: Int?, val message: String) : UploadResult
    }

    suspend fun upload(
        report: CrashReportStore.PendingCrashReport,
        userNote: String = "",
        endpointUrl: String = DEFAULT_UPLOAD_URL,
    ): UploadResult = withContext(Dispatchers.IO) {
        uploadBlocking(report, userNote, endpointUrl)
    }

    internal fun buildPayloadJson(
        report: CrashReportStore.PendingCrashReport,
        userNote: String = "",
    ): String {
        val sanitizedText = DiagnosticReportBuilder.sanitizeDiagnosticText(report.reportText)
            .take(CrashReportStore.MAX_REPORT_TEXT_CHARS)
        val sanitizedSummary = DiagnosticReportBuilder.sanitizeDiagnosticText(report.summary).take(240)
        val sanitizedNote = DiagnosticReportBuilder.sanitizeDiagnosticText(userNote).take(1000)

        val sb = StringBuilder(sanitizedText.length + 512)
        sb.append('{')
        sb.append("\"client_report_id\":").append(LocalApiSnippetBuilder.jsonString(report.clientReportId))
        sb.append(",\"crash_type\":").append(LocalApiSnippetBuilder.jsonString(report.crashType))
        sb.append(",\"app_version\":").append(LocalApiSnippetBuilder.jsonString(report.appVersion))
        sb.append(",\"version_code\":").append(report.versionCode)
        sb.append(",\"android_release\":").append(LocalApiSnippetBuilder.jsonString(report.androidRelease))
        sb.append(",\"sdk_int\":").append(report.sdkInt)
        sb.append(",\"device_manufacturer\":").append(LocalApiSnippetBuilder.jsonString(report.deviceManufacturer))
        sb.append(",\"device_model\":").append(LocalApiSnippetBuilder.jsonString(report.deviceModel))
        sb.append(",\"soc_model\":").append(LocalApiSnippetBuilder.jsonString(report.socModel))
        sb.append(",\"abi\":").append(LocalApiSnippetBuilder.jsonString(report.abi))
        sb.append(",\"summary\":").append(LocalApiSnippetBuilder.jsonString(sanitizedSummary))
        if (sanitizedNote.isNotBlank()) {
            sb.append(",\"user_note\":").append(LocalApiSnippetBuilder.jsonString(sanitizedNote))
        }
        sb.append(",\"report_text\":").append(LocalApiSnippetBuilder.jsonString(sanitizedText))
        sb.append('}')
        return sb.toString()
    }

    internal fun gzipUtf8(text: String): ByteArray {
        val out = ByteArrayOutputStream()
        GZIPOutputStream(out).use { gz ->
            gz.write(text.toByteArray(Charsets.UTF_8))
        }
        return out.toByteArray()
    }

    internal fun uploadBlocking(
        report: CrashReportStore.PendingCrashReport,
        userNote: String = "",
        endpointUrl: String = DEFAULT_UPLOAD_URL,
    ): UploadResult {
        var conn: HttpURLConnection? = null
        return try {
            val compressed = gzipUtf8(buildPayloadJson(report, userNote))
            val url = URL(endpointUrl)
            conn = (url.openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                connectTimeout = CONNECT_TIMEOUT_MS
                readTimeout = READ_TIMEOUT_MS
                doOutput = true
                useCaches = false
                setRequestProperty("Content-Type", "application/json; charset=utf-8")
                setRequestProperty("Content-Encoding", "gzip")
                setRequestProperty("Accept", "application/json")
                setRequestProperty("User-Agent", "MobiInfer-Android/${report.appVersion}")
                setFixedLengthStreamingMode(compressed.size)
            }
            conn.outputStream.use { os ->
                os.write(compressed)
                os.flush()
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.use { input ->
                val buf = ByteArray(MAX_RESPONSE_BYTES)
                var total = 0
                while (total < buf.size) {
                    val n = input.read(buf, total, buf.size - total)
                    if (n <= 0) break
                    total += n
                }
                String(buf, 0, total, Charsets.UTF_8)
            }.orEmpty()

            if (code in 200..299) {
                val parsed = try {
                    LocalServerChatClient.MinimalJson.parse(body) as? Map<*, *>
                } catch (_: Exception) {
                    null
                }
                val reportId = (parsed?.get("report_id") as? String)?.takeIf { it.isNotBlank() }
                    ?: report.clientReportId.take(12)
                val dedup = parsed?.get("deduplicated") == true
                UploadResult.Success(reportId = reportId, deduplicated = dedup)
            } else {
                val parsedErr = try {
                    (LocalServerChatClient.MinimalJson.parse(body) as? Map<*, *>)?.get("error") as? String
                } catch (_: Exception) {
                    null
                }
                UploadResult.Failure(
                    httpCode = code,
                    message = parsedErr?.ifBlank { "HTTP $code" } ?: "HTTP $code",
                )
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            UploadResult.Failure(
                httpCode = null,
                message = e.message?.ifBlank { e.javaClass.simpleName } ?: e.javaClass.simpleName,
            )
        } finally {
            conn?.disconnect()
        }
    }
}
