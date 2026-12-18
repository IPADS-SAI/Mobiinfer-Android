package com.mobiinfer.demo

import android.content.Context
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URI
import java.net.URL
import java.security.MessageDigest
import java.util.Locale
import java.util.TimeZone
import kotlin.coroutines.EmptyCoroutineContext

/**
 * Manages the optional 1.3 MB Qwen4 runtime residual projection adapter
 * (`edit.safetensors`):
 * - Shared across all Qwen4 NPU MoE tiers (`q2k`, `q3k-compact`, `q4_0`, `q4_k`)
 *   under `<filesDir>/models/shared/qwen4-residual-adapter/edit.safetensors`.
 * - Downloaded on demand ONLY when the user opts in via the Settings switch.
 * - Mirror ordering respects domestic vs overseas locale/timezone preference
 *   with automatic failover between ModelScope and HuggingFace.
 * - Verified by exact byte length (`1,297,912` B) and streaming `SHA-256`
 *   into a unique `.tmp` file before atomic rename (`minSdk 24` compatible).
 */
object ResidualAdapterManager {

    const val SHARED_RELATIVE_DIR = "models/shared/qwen4-residual-adapter"
    const val ADAPTER_FILE_NAME = "edit.safetensors"

    const val EXPECTED_SIZE_BYTES = 1_297_912L
    const val MAX_DOWNLOAD_BYTES = 2L * 1024L * 1024L
    const val EXPECTED_SHA256 = "e21d8173df3f732ae308ce8fbcee6bdf97f51701817b956d5c45ad21a009ce91"

    const val MODELSCOPE_URL =
        "https://modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-residual-adapter/resolve/master/edit.safetensors"
    const val HUGGINGFACE_URL =
        "https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/resolve/main/edit.safetensors"

    const val DEFAULT_SCALE = 1.0f
    const val DISABLED_SCALE = 0.0f

    private const val CONNECT_TIMEOUT_MS = 10_000
    private const val READ_TIMEOUT_MS = 20_000
    private const val MAX_REDIRECT_HOPS = 5
    private const val IO_BUFFER_BYTES = 16 * 1024
    private const val USER_AGENT = "MobiInfer-Android"

    /**
     * Returns `true` ONLY for Qwen4 model IDs (`qwen4-*`).
     * Never matches MiniCPM, Qwen3.5, Qwen3-VL, Gemma, or image models.
     */
    fun isApplicableModelId(modelId: String?): Boolean {
        if (modelId.isNullOrBlank()) return false
        return modelId.startsWith("qwen4-", ignoreCase = false)
    }

    /**
     * Returns `true` ONLY for Qwen4 Hexagon NPU MoE models.
     */
    fun isApplicableModel(model: ModelInfo?, backend: RuntimeBackend? = null): Boolean {
        if (model == null) return false
        if (model.expertsDirectory.isNullOrBlank()) return false
        if (backend != null && !backend.isHexagonNpu) return false
        return isApplicableModelId(model.id)
    }

    /**
     * Returns `true` ONLY when [modelId] is a Qwen4 model running on Hexagon NPU
     * (or when [backend] is omitted for ID-only checks).
     */
    fun isApplicableLoadedModel(modelId: String?, backend: RuntimeBackend?, isMoe: Boolean): Boolean {
        if (!isMoe) return false
        if (backend != null && !backend.isHexagonNpu) return false
        return isApplicableModelId(modelId)
    }

    /** Shared adapter path under the app's private files directory. */
    fun adapterFile(filesDir: File): File =
        File(File(filesDir, SHARED_RELATIVE_DIR), ADAPTER_FILE_NAME)

    /**
     * Builds ordered, validated HTTPS mirror candidates:
     * - [preferGlobal] == `true`: HuggingFace first, ModelScope fallback
     * - [preferGlobal] == `false`: ModelScope first, HuggingFace fallback
     */
    fun buildOrderedSources(preferGlobal: Boolean): List<RemoteMirrorSource> {
        val raw = if (preferGlobal) {
            listOf(
                RemoteMirrorSource(ModelDownloadMirrors.LABEL_HUGGINGFACE, HUGGINGFACE_URL),
                RemoteMirrorSource(ModelDownloadMirrors.LABEL_MODELSCOPE, MODELSCOPE_URL),
            )
        } else {
            listOf(
                RemoteMirrorSource(ModelDownloadMirrors.LABEL_MODELSCOPE, MODELSCOPE_URL),
                RemoteMirrorSource(ModelDownloadMirrors.LABEL_HUGGINGFACE, HUGGINGFACE_URL),
            )
        }
        val seen = LinkedHashSet<String>()
        return raw.filter { ApkMirrorSelector.isSafeHttpsUrl(it.url) && seen.add(it.url) }
    }

    fun shouldPreferGlobal(context: Context): Boolean =
        ModelDownloadMirrors.shouldPreferGlobal(
            languageTag = LocaleManager.currentLanguage(context).tag,
            timeZoneId = TimeZone.getDefault().id,
        )

    /**
     * Verifies that [file] exists, has exact byte length [expectedSizeBytes],
     * and matches [expectedSha256] (lowercase hex).
     */
    fun isVerifiedOnDisk(
        file: File,
        expectedSizeBytes: Long = EXPECTED_SIZE_BYTES,
        expectedSha256: String = EXPECTED_SHA256,
    ): Boolean {
        if (!file.isFile) return false
        if (file.length() != expectedSizeBytes) return false
        val actual = try {
            computeSha256Hex(file)
        } catch (_: IOException) {
            return false
        }
        return ApkMirrorSelector.matchesSha256(actual, expectedSha256)
    }

    /**
     * Returns the absolute path of the shared adapter file if and only if it is
     * already present and passes exact size + SHA-256 verification.
     */
    fun verifiedPathOrNull(filesDir: File): String? {
        val file = adapterFile(filesDir)
        return if (isVerifiedOnDisk(file)) file.absolutePath else null
    }

    /**
     * Ensures the shared Qwen4 residual adapter is downloaded and verified on
     * disk, returning its [File]. Runs strictly on [Dispatchers.IO].
     */
    suspend fun ensureDownloaded(context: Context): File =
        ensureDownloaded(
            filesDir = context.filesDir,
            sources = buildOrderedSources(shouldPreferGlobal(context)),
        )

    /**
     * Testable download entry point supporting custom mirrors, expected
     * size/SHA-256, and loopback HTTP test servers.
     */
    internal suspend fun ensureDownloaded(
        filesDir: File,
        sources: List<RemoteMirrorSource>,
        expectedSizeBytes: Long = EXPECTED_SIZE_BYTES,
        maxDownloadBytes: Long = MAX_DOWNLOAD_BYTES,
        expectedSha256: String = EXPECTED_SHA256,
        allowLoopbackHttpForTest: Boolean = false,
    ): File = withContext(Dispatchers.IO) {
        val dest = adapterFile(filesDir)
        if (isVerifiedOnDisk(dest, expectedSizeBytes, expectedSha256)) {
            return@withContext dest
        }

        val parentDir = dest.parentFile
            ?: throw IOException("Adapter path has no parent directory: ${dest.absolutePath}")
        if (!parentDir.exists() && !parentDir.mkdirs()) {
            throw IOException("Failed to create adapter directory: ${parentDir.absolutePath}")
        }
        if (sources.isEmpty()) {
            throw IOException("No valid download mirrors configured for residual adapter")
        }

        var lastError: Exception? = null
        for (source in sources) {
            currentCoroutineContext().ensureActive()
            if (!isAllowedUrl(source.url, allowLoopbackHttpForTest)) {
                lastError = IOException("Rejected unsafe adapter URL (${source.label})")
                continue
            }
            val tmp = File(parentDir, "$ADAPTER_FILE_NAME.${System.nanoTime()}.tmp")
            var moved = false
            try {
                downloadAndVerifyToTemp(
                    initialUrl = source.url,
                    tmpFile = tmp,
                    expectedSizeBytes = expectedSizeBytes,
                    maxDownloadBytes = maxDownloadBytes,
                    expectedSha256 = expectedSha256,
                    allowLoopbackHttpForTest = allowLoopbackHttpForTest,
                )
                atomicMoveCompat(tmp, dest)
                moved = true
                return@withContext dest
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                currentCoroutineContext().ensureActive()
                lastError = e
            } finally {
                if (!moved && tmp.exists()) {
                    tmp.delete()
                }
            }
        }
        throw IOException(
            "Failed to download verified residual adapter: ${lastError?.message ?: "all mirrors failed"}",
            lastError,
        )
    }

    internal fun isAllowedUrl(url: String, allowLoopbackHttpForTest: Boolean): Boolean {
        if (ApkMirrorSelector.isSafeHttpsUrl(url)) return true
        if (!allowLoopbackHttpForTest) return false
        val uri = try {
            URI(url)
        } catch (_: Exception) {
            return false
        }
        return uri.scheme.equals("http", ignoreCase = true) &&
            uri.rawUserInfo == null &&
            (uri.host == "127.0.0.1" || uri.host == "localhost")
    }

    private suspend fun downloadAndVerifyToTemp(
        initialUrl: String,
        tmpFile: File,
        expectedSizeBytes: Long,
        maxDownloadBytes: Long,
        expectedSha256: String,
        allowLoopbackHttpForTest: Boolean,
    ) {
        var currentUrl = initialUrl
        var conn: HttpURLConnection? = null
        var cancelHandle: kotlinx.coroutines.DisposableHandle? = null
        try {
            var hop = 0
            while (true) {
                currentCoroutineContext().ensureActive()
                if (!isAllowedUrl(currentUrl, allowLoopbackHttpForTest)) {
                    throw IOException("Blocked unsafe redirect URL")
                }
                val nextConn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                    requestMethod = "GET"
                    instanceFollowRedirects = false
                    connectTimeout = CONNECT_TIMEOUT_MS
                    readTimeout = READ_TIMEOUT_MS
                    setRequestProperty("User-Agent", USER_AGENT)
                    setRequestProperty("Accept", "application/octet-stream")
                }
                conn = nextConn
                cancelHandle?.dispose()
                cancelHandle = currentCoroutineContext()[Job]?.invokeOnCompletion { cause ->
                    if (cause != null) {
                        Dispatchers.IO.dispatch(EmptyCoroutineContext) {
                            try {
                                nextConn.disconnect()
                            } catch (_: Exception) {
                                // Best-effort socket abort on cancellation.
                            }
                        }
                    }
                }

                val code = nextConn.responseCode
                if (ApkMirrorSelector.isRedirectStatus(code)) {
                    if (hop >= MAX_REDIRECT_HOPS) {
                        throw IOException("Too many redirects (>$MAX_REDIRECT_HOPS)")
                    }
                    val location = nextConn.getHeaderField("Location")
                        ?: throw IOException("Redirect HTTP $code missing Location header")
                    currentUrl = URI(currentUrl).resolve(location).toString()
                    cancelHandle?.dispose()
                    cancelHandle = null
                    nextConn.disconnect()
                    conn = null
                    hop++
                    continue
                }
                if (code != HttpURLConnection.HTTP_OK) {
                    throw IOException("HTTP $code")
                }

                val declaredLength = parseContentLengthHeader(nextConn.getHeaderField("Content-Length"))
                if (declaredLength != null) {
                    if (declaredLength > maxDownloadBytes) {
                        throw IOException("Declared size $declaredLength exceeds cap $maxDownloadBytes")
                    }
                    if (declaredLength != expectedSizeBytes) {
                        throw IOException("Declared size $declaredLength != expected $expectedSizeBytes")
                    }
                }

                val digest = MessageDigest.getInstance("SHA-256")
                val buf = ByteArray(IO_BUFFER_BYTES)
                var totalRead = 0L
                nextConn.inputStream.use { input ->
                    FileOutputStream(tmpFile).use { output ->
                        while (true) {
                            currentCoroutineContext().ensureActive()
                            val n = input.read(buf)
                            if (n < 0) break
                            if (n == 0) continue
                            totalRead += n
                            if (totalRead > maxDownloadBytes) {
                                throw IOException("Download exceeded max cap ($maxDownloadBytes bytes)")
                            }
                            digest.update(buf, 0, n)
                            output.write(buf, 0, n)
                        }
                        output.fd.sync()
                    }
                }
                currentCoroutineContext().ensureActive()

                if (totalRead != expectedSizeBytes) {
                    throw IOException("Downloaded size $totalRead != expected $expectedSizeBytes")
                }
                val actualSha256 = toHexLower(digest.digest())
                if (!ApkMirrorSelector.matchesSha256(actualSha256, expectedSha256)) {
                    throw IOException("SHA-256 mismatch (got $actualSha256)")
                }
                return
            }
        } finally {
            cancelHandle?.dispose()
            try {
                conn?.disconnect()
            } catch (_: Exception) {
                // Best-effort cleanup.
            }
        }
    }

    private fun parseContentLengthHeader(raw: String?): Long? {
        val trimmed = raw?.trim() ?: return null
        if (trimmed.isEmpty()) return null
        val parsed = trimmed.toLongOrNull() ?: return null
        return if (parsed >= 0L) parsed else null
    }

    private fun atomicMoveCompat(src: File, dst: File) {
        if (src.renameTo(dst)) return
        if (dst.exists() && dst.delete() && src.renameTo(dst)) return
        throw IOException("Failed to move verified adapter into place: ${dst.absolutePath}")
    }

    internal fun computeSha256Hex(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(IO_BUFFER_BYTES)
        FileInputStream(file).use { fis ->
            while (true) {
                val n = fis.read(buf)
                if (n < 0) break
                if (n > 0) digest.update(buf, 0, n)
            }
        }
        return toHexLower(digest.digest())
    }

    internal fun toHexLower(bytes: ByteArray): String {
        val sb = StringBuilder(bytes.size * 2)
        for (b in bytes) {
            val v = b.toInt() and 0xFF
            sb.append(String.format(Locale.ROOT, "%02x", v))
        }
        return sb.toString()
    }
}
