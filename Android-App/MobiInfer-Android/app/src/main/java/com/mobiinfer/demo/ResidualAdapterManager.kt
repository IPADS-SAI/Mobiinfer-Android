package com.mobiinfer.demo

import android.content.Context
import com.mobiinfer.demo.model.ModelCatalog
import com.mobiinfer.demo.model.definitions.miniCpm5Family
import com.mobiinfer.demo.model.definitions.miniCpmV47Family
import com.mobiinfer.demo.model.definitions.qwen35Family
import com.mobiinfer.demo.model.definitions.qwen4Family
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
 * Manages optional lightweight runtime residual projection adapters
 * (`edit.safetensors`) for supported Hexagon NPU MoE model families:
 * - Qwen4-35B-A3B (`qwen4-*`, shared across q2k / q3k-compact / q4_0 / q4_k)
 * - Qwen3.5-35B-A3B (`qwen35-35b-a3b*`)
 * - MiniCPM5-15B-A2.5B (`minicpm5-15b-a2.5b-*`)
 * - MiniCPM-V-4.7-35B-A3B (`minicpm-v-4_7`, `q2k-full`)
 *
 * Each adapter lives under its own `<filesDir>/models/shared/<key>-residual-adapter/edit.safetensors`,
 * is downloaded on demand ONLY when the user opts in via the Settings switch, and is verified by
 * exact byte length plus streaming SHA-256 before atomic rename. Mirror ordering respects
 * domestic vs overseas locale/timezone preference with automatic failover.
 */
object ResidualAdapterManager {

    data class AdapterSpec(
        val key: String,
        val displayName: String,
        val relativeDir: String,
        val expectedSizeBytes: Long,
        val expectedSha256: String,
        val modelscopeRepo: String,
        val huggingFaceUrl: String? = null,
        val defaultScale: Float = 1.0f,
    ) {
        val modelscopeUrl: String
            get() = "https://modelscope.cn/models/$modelscopeRepo/resolve/master/edit.safetensors"
    }

    const val ADAPTER_FILE_NAME = "edit.safetensors"
    const val MAX_DOWNLOAD_BYTES = 2L * 1024L * 1024L
    const val DISABLED_SCALE = 0.0f

    private const val CONNECT_TIMEOUT_MS = 10_000
    private const val READ_TIMEOUT_MS = 20_000
    private const val MAX_REDIRECT_HOPS = 5
    private const val IO_BUFFER_BYTES = 16 * 1024
    private const val USER_AGENT = "MobiInfer-Android"

    // Legacy Qwen4 constants retained for existing call sites and downloaded cache.
    const val SHARED_RELATIVE_DIR = "models/shared/qwen4-residual-adapter"
    const val EXPECTED_SIZE_BYTES = 1_297_912L
    const val EXPECTED_SHA256 = "e21d8173df3f732ae308ce8fbcee6bdf97f51701817b956d5c45ad21a009ce91"
    const val MODELSCOPE_URL =
        "https://modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-residual-adapter/resolve/master/edit.safetensors"
    const val HUGGINGFACE_URL =
        "https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored/resolve/main/edit.safetensors"
    const val DEFAULT_SCALE = 1.0f

    val QWEN4 = AdapterSpec(
        key = "qwen4",
        displayName = qwen4Family.title,
        relativeDir = SHARED_RELATIVE_DIR,
        expectedSizeBytes = EXPECTED_SIZE_BYTES,
        expectedSha256 = EXPECTED_SHA256,
        modelscopeRepo = "fengerhu1/Qwen4-35B-A3B-residual-adapter",
        huggingFaceUrl = HUGGINGFACE_URL,
        defaultScale = DEFAULT_SCALE,
    )

    val MINICPM5 = AdapterSpec(
        key = "minicpm5",
        displayName = "MiniCPM5-15B-A2.5B",
        relativeDir = "models/shared/minicpm5-residual-adapter",
        expectedSizeBytes = 453_952L,
        expectedSha256 = "9c9e343af044737fd521924010a5bab314bef6942c62bff2603fb539e42a83dd",
        modelscopeRepo = "fengerhu1/MiniCPM5-15B-A2.5B-residual-adapter",
        huggingFaceUrl = null,
        defaultScale = 1.0f,
    )

    val MINICPM_V47 = AdapterSpec(
        key = "minicpm-v-4_7",
        displayName = "MiniCPM-V-4.7-35B-A3B",
        relativeDir = "models/shared/minicpm-v-4_7-residual-adapter",
        expectedSizeBytes = 605_232L,
        expectedSha256 = "466fb0efe496eb3ba1249629eca6576f9843f9363be6ee0abbdc31abead1f742",
        modelscopeRepo = "fengerhu1/MiniCPM-V-4.7-35B-A3B-residual-adapter",
        huggingFaceUrl = null,
        defaultScale = 1.5f,
    )

    val QWEN35 = AdapterSpec(
        key = "qwen35",
        displayName = "Qwen3.5-35B-A3B",
        relativeDir = "models/shared/qwen35-residual-adapter",
        expectedSizeBytes = 605_224L,
        expectedSha256 = "998406535865b98ef6734d498c588886455bf9ac6fd57a2ab50b7f0b4d490409",
        modelscopeRepo = "fengerhu1/Qwen3.5-35B-A3B-residual-adapter",
        huggingFaceUrl = null,
        defaultScale = 1.5f,
    )

    val ALL_SPECS = listOf(QWEN4, MINICPM5, MINICPM_V47, QWEN35)

    /**
     * Resolves the adapter configured for a model ID, or null when the family
     * has no residual adapter (e.g. Sage-A1.5, Qwen3-30B, Qwen3-VL, image models).
     */
    fun adapterForModelId(modelId: String?): AdapterSpec? {
        if (modelId.isNullOrBlank()) return null
        return when (ModelCatalog[modelId]?.family) {
            qwen4Family -> QWEN4
            miniCpm5Family -> MINICPM5
            miniCpmV47Family -> MINICPM_V47
            qwen35Family -> QWEN35
            else -> null
        }
    }

    /**
     * Returns `true` only for model IDs that have a configured residual adapter.
     */
    fun isApplicableModelId(modelId: String?): Boolean = adapterForModelId(modelId) != null

    /**
     * Returns `true` only for supported Hexagon NPU MoE models.
     */
    fun isApplicableModel(model: ModelInfo?, backend: RuntimeBackend? = null): Boolean {
        if (model == null) return false
        if (model.expertsDirectory.isNullOrBlank()) return false
        if (backend != null && !backend.isHexagonNpu) return false
        return isApplicableModelId(model.id)
    }

    /**
     * Returns `true` only when [modelId] is supported and running as a MoE model on Hexagon NPU
     * (or when [backend] is omitted for ID-only checks).
     */
    fun isApplicableLoadedModel(modelId: String?, backend: RuntimeBackend?, isMoe: Boolean): Boolean {
        if (!isMoe) return false
        if (backend != null && !backend.isHexagonNpu) return false
        return isApplicableModelId(modelId)
    }

    internal enum class LoadedModelAction { SAVE_ONLY, APPLY_LIVE, DEFERRED_RELOAD }

    internal fun loadedModelAction(
        targetModelId: String?,
        loadedModelId: String?,
        loadedBackend: RuntimeBackend?,
        loadedIsMoe: Boolean,
        allowLiveApply: Boolean,
    ): LoadedModelAction {
        val targetSpec = adapterForModelId(targetModelId) ?: return LoadedModelAction.SAVE_ONLY
        if (adapterForModelId(loadedModelId)?.key != targetSpec.key ||
            !isApplicableLoadedModel(loadedModelId, loadedBackend, loadedIsMoe)
        ) return LoadedModelAction.SAVE_ONLY

        return if (allowLiveApply) LoadedModelAction.APPLY_LIVE else LoadedModelAction.DEFERRED_RELOAD
    }

    fun shouldApplyLiveToLoadedModel(
        targetModelId: String?,
        loadedModelId: String?,
        loadedBackend: RuntimeBackend?,
        loadedIsMoe: Boolean,
        allowLiveApply: Boolean = true,
    ): Boolean = loadedModelAction(
        targetModelId, loadedModelId, loadedBackend, loadedIsMoe, allowLiveApply,
    ) == LoadedModelAction.APPLY_LIVE

    /**
     * Returns `true` iff [modelId] belongs to a supported residual adapter family,
     * [prefEnabled] is enabled for that family, AND its verified `edit.safetensors`
     * file is present on disk under [filesDir].
     */
    fun isEffectiveUiSwitchChecked(
        filesDir: File,
        modelId: String?,
        prefEnabled: Boolean,
    ): Boolean {
        if (!prefEnabled) return false
        val spec = adapterForModelId(modelId) ?: return false
        return isEffectiveUiSwitchChecked(
            file = adapterFile(filesDir, spec),
            expectedSizeBytes = spec.expectedSizeBytes,
            expectedSha256 = spec.expectedSha256,
            prefEnabled = true,
        )
    }

    internal fun isEffectiveUiSwitchChecked(
        file: File,
        expectedSizeBytes: Long,
        expectedSha256: String,
        prefEnabled: Boolean,
    ): Boolean = prefEnabled && isVerifiedOnDisk(file, expectedSizeBytes, expectedSha256)

    private fun adapterInRoot(root: File, spec: AdapterSpec): File? =
        ModelStorage.resolveLocalScannedFile(root, "${spec.relativeDir.removePrefix("models/")}/$ADAPTER_FILE_NAME")

    fun verifiedPathOrNull(context: Context, spec: AdapterSpec): String? =
        ModelStoragePathResolver.find(
            ModelStorage.roots(context), { adapterInRoot(it, spec) },
            { it != null && isVerifiedOnDisk(it, spec.expectedSizeBytes, spec.expectedSha256) },
        )?.absolutePath

    /** Shared adapter path under the original model directory. */
    fun adapterFile(filesDir: File, spec: AdapterSpec = QWEN4): File =
        File(File(filesDir, spec.relativeDir), ADAPTER_FILE_NAME)

    /**
     * Builds ordered, validated HTTPS mirror candidates for [spec]:
     * - [hfMirrorUrl] set to a custom HTTPS mirror: HuggingFace (via mirror) first, ModelScope fallback
     * - [preferGlobal] == `true`: HuggingFace first (if present), ModelScope fallback
     * - [preferGlobal] == `false`: ModelScope first, HuggingFace fallback (if present)
     */
    fun buildOrderedSources(
        preferGlobal: Boolean,
        spec: AdapterSpec = QWEN4,
        hfMirrorUrl: String? = null,
    ): List<RemoteMirrorSource> {
        val raw = mutableListOf<RemoteMirrorSource>()
        val customMirror = ModelDownloadMirrors.sanitizeHfMirrorUrl(hfMirrorUrl)
        val ms = RemoteMirrorSource(ModelDownloadMirrors.LABEL_MODELSCOPE, spec.modelscopeUrl)
        val hf = spec.huggingFaceUrl
            ?.let { ModelDownloadMirrors.rewriteHfUrlOrigin(it, customMirror) }
            ?.let { RemoteMirrorSource(ModelDownloadMirrors.LABEL_HUGGINGFACE, it) }
        if (preferGlobal || customMirror.isNotEmpty()) {
            if (hf != null) raw.add(hf)
            raw.add(ms)
        } else {
            raw.add(ms)
            if (hf != null) raw.add(hf)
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
    fun verifiedPathOrNull(filesDir: File, spec: AdapterSpec = QWEN4): String? {
        val file = adapterFile(filesDir, spec)
        return if (isVerifiedOnDisk(file, spec.expectedSizeBytes, spec.expectedSha256)) file.absolutePath else null
    }

    /**
     * Ensures the residual adapter for [modelId] is downloaded and verified on
     * disk, returning its [File]. Runs strictly on [Dispatchers.IO].
     */
    suspend fun ensureDownloaded(context: Context, modelId: String? = null): File {
        val spec = adapterForModelId(modelId)
            ?: throw IOException("Residual adapter is not configured for model: ${modelId ?: "<none>"}")
        val dest = withContext(Dispatchers.IO) {
            verifiedPathOrNull(context, spec)?.let(::File)
                ?: requireNotNull(adapterInRoot(ModelStorage.activeRoot(context), spec))
        }
        return ensureDownloaded(
            filesDir = context.filesDir,
            sources = buildOrderedSources(
                shouldPreferGlobal(context),
                spec,
                ModelPrefsStore.getHfMirrorUrl(context),
            ),
            expectedSizeBytes = spec.expectedSizeBytes,
            maxDownloadBytes = MAX_DOWNLOAD_BYTES,
            expectedSha256 = spec.expectedSha256,
            destFile = dest,
        )
    }

    internal suspend fun ensureDownloaded(
        filesDir: File,
        sources: List<RemoteMirrorSource>,
        expectedSizeBytes: Long = EXPECTED_SIZE_BYTES,
        maxDownloadBytes: Long = MAX_DOWNLOAD_BYTES,
        expectedSha256: String = EXPECTED_SHA256,
        allowLoopbackHttpForTest: Boolean = false,
        destFile: File = adapterFile(filesDir),
    ): File = withContext(Dispatchers.IO) {
        val dest = destFile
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
