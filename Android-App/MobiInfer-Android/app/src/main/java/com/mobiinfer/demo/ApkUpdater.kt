package com.mobiinfer.demo

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.StatFs
import android.provider.Settings
import android.util.Log
import androidx.core.content.FileProvider
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.coroutines.EmptyCoroutineContext
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

/**
 * Downloads an update APK from the mirror list in update.json and installs it
 * through the system package installer.
 *
 * Security & integrity gates:
 *  1. Manifest SHA-256 must be a valid 64-hex digest and every mirror/redirect hop
 *     must remain strictly HTTPS (no `http://` downgrade or redirect loop).
 *  2. Preflight storage check ensures enough free cache space before downloading.
 *  3. Downloaded bytes must match the manifest SHA-256 and declared size.
 *  4. The APK signer must equal the installed app's signer — this is the real
 *     security boundary that makes third-party mirrors safe to use.
 */
object ApkUpdater {
    private const val TAG = "ApkUpdater"
    private const val BUFFER_SIZE = 64 * 1024
    private const val PROBE_CONNECT_TIMEOUT_MS = 3_000
    private const val PROBE_READ_TIMEOUT_MS = 3_000
    internal const val PROBE_BUDGET_MS = 3_500L
    private val downloadInProgress = AtomicBoolean(false)

    val isDownloading: Boolean
        get() = downloadInProgress.get()

    /** Same path as the cache-path declared in res/xml/file_paths.xml. */
    fun apkFile(context: Context): File = File(context.cacheDir, "updates/update.apk")

    /** Removes stale `.apk`, `.mpatch`, and `.part` files inside `cacheDir/updates`. */
    fun cleanStaleCache(context: Context) {
        val dir = apkFile(context).parentFile ?: return
        if (!dir.isDirectory) return
        dir.listFiles()?.forEach { file ->
            if (file.isFile && (file.name.endsWith(".apk") || file.name.endsWith(".mpatch") ||
                    file.name.endsWith(".part") || file.name.endsWith(".tmp"))
            ) {
                file.delete()
            }
        }
    }

    /**
     * Tries each validated HTTPS mirror in order. Returns the verified APK, or null
     * when every mirror failed or storage/manifest validation rejected the download.
     * [onProgress] is called from an IO thread with 0..100.
     */
    suspend fun download(
        context: Context,
        info: UpdateInfo,
        onProgress: (Int) -> Unit,
    ): File? = withContext(Dispatchers.IO) {
        if (!ApkMirrorSelector.isValidSha256Hex(info.sha256)) {
            Log.w(TAG, "rejected manifest: invalid sha256")
            return@withContext null
        }
        val mirrors = ApkMirrorSelector.normalizeMirrorUrls(info.apkUrls)
        if (mirrors.isEmpty()) {
            Log.w(TAG, "rejected manifest: no valid HTTPS mirrors")
            return@withContext null
        }

        if (!downloadInProgress.compareAndSet(false, true)) return@withContext null
        try {
            val out = apkFile(context)
            val updatesDir = out.parentFile
            updatesDir?.mkdirs()
            cleanStaleCache(context)

            if (info.sizeBytes > 0L && updatesDir != null) {
                val avail = try {
                    StatFs(updatesDir.absolutePath).availableBytes
                } catch (_: Exception) {
                    -1L
                }
                val decision = StoragePreflight.decideDownloadSpace(
                    requiredBytes = info.sizeBytes,
                    availableBytes = avail,
                    safetyMarginBytes = ApkMirrorSelector.DEFAULT_APK_SAFETY_MARGIN_BYTES
                )
                if (!decision.hasEnoughSpace) {
                    Log.w(TAG, "insufficient cache space for OTA APK: need=${decision.requiredBytesWithMargin} avail=${decision.availableBytes}")
                    return@withContext null
                }
            }

            // Fast-path binary delta update: if the installed base.apk matches
            // a published patch entry (versionCode + exact SHA-256), download
            // the small .mpatch and reconstruct the full signed APK locally.
            // Any failure falls through cleanly to the full-APK mirror loop.
            val matchedPatch = findMatchingPatch(context, info)
            if (matchedPatch != null) {
                if (tryDownloadAndApplyPatch(context, matchedPatch, info, out, onProgress)) {
                    return@withContext out
                }
                Log.w(TAG, "delta patch path failed; falling back to full APK mirrors")
                out.delete()
            }

            val rankedMirrors = if (mirrors.size > 1) {
                probeAndRankMirrors(mirrors)
            } else {
                mirrors
            }

            for (url in rankedMirrors) {
                ensureActive()
                try {
                    if (fetch(url, out, info, onProgress) && isInstallable(context, out)) {
                        return@withContext out
                    }
                    Log.w(TAG, "rejected $url")
                } catch (e: CancellationException) {
                    File(out.parentFile, "update.apk.part").delete()
                    throw e
                } catch (t: Throwable) {
                    Log.w(TAG, "failed $url: ${t.javaClass.simpleName}")
                } finally {
                    File(out.parentFile, "update.apk.part").delete()
                }
            }
            out.delete()
            null
        } finally {
            downloadInProgress.set(false)
        }
    }

    internal fun findMatchingPatch(context: Context, info: UpdateInfo): UpdatePatchInfo? {
        if (info.patches.isEmpty()) return null
        val installedCode = UpdateChecker.installedVersionCode(context)
        if (installedCode <= 0L) return null
        val candidates = info.patches.filter {
            it.fromVersionCode == installedCode &&
                (info.sizeBytes <= 0L || it.patchSizeBytes < info.sizeBytes)
        }
        if (candidates.isEmpty()) return null
        val sourceDir = context.applicationInfo.sourceDir?.takeIf { it.isNotBlank() } ?: return null
        val baseApk = File(sourceDir)
        val baseSha = ApkDeltaPatcher.sha256Hex(baseApk) ?: return null
        return candidates.firstOrNull { ApkMirrorSelector.matchesSha256(baseSha, it.fromSha256) }
    }

    private suspend fun tryDownloadAndApplyPatch(
        context: Context,
        patch: UpdatePatchInfo,
        info: UpdateInfo,
        outApk: File,
        onProgress: (Int) -> Unit,
    ): Boolean {
        val sourceDir = context.applicationInfo.sourceDir?.takeIf { it.isNotBlank() } ?: return false
        val baseApk = File(sourceDir)
        if (!baseApk.isFile || !baseApk.canRead()) return false
        val patchMirrors = ApkMirrorSelector.normalizeMirrorUrls(patch.patchUrls)
        if (patchMirrors.isEmpty()) return false
        val rankedPatchMirrors = if (patchMirrors.size > 1) {
            probeAndRankMirrors(patchMirrors)
        } else {
            patchMirrors
        }
        val patchFile = File(outApk.parentFile, "update.mpatch")
        val patchPart = File(outApk.parentFile, "update.mpatch.part")
        try {
            var downloaded = false
            for (url in rankedPatchMirrors) {
                currentCoroutineContext().ensureActive()
                try {
                    if (fetchVerifiedFile(
                            url = url,
                            out = patchFile,
                            tmp = patchPart,
                            expectedSha256 = patch.patchSha256,
                            expectedSizeBytes = patch.patchSizeBytes,
                            onProgress = { pct -> onProgress((pct * 85) / 100) },
                        )
                    ) {
                        downloaded = true
                        break
                    }
                    Log.w(TAG, "rejected delta patch mirror $url")
                } catch (e: CancellationException) {
                    patchPart.delete()
                    throw e
                } catch (t: Throwable) {
                    Log.w(TAG, "delta patch mirror failed $url: ${t.javaClass.simpleName}")
                } finally {
                    patchPart.delete()
                }
            }
            if (!downloaded) return false
            currentCoroutineContext().ensureActive()
            val applied = ApkDeltaPatcher.apply(
                baseApk = baseApk,
                patchFile = patchFile,
                outputApk = outApk,
                expectedSha256 = info.sha256,
                expectedSizeBytes = info.sizeBytes,
                onProgress = { pct -> onProgress(85 + (pct * 15) / 100) },
            )
            if (!applied) {
                Log.w(TAG, "delta patch apply failed checksum/size verification")
                outApk.delete()
                return false
            }
            if (!isInstallable(context, outApk)) {
                Log.w(TAG, "delta-reconstructed APK failed installability/signer check")
                outApk.delete()
                return false
            }
            Log.i(TAG, "delta OTA update succeeded (${patch.patchSizeBytes} B patch -> ${outApk.length()} B APK)")
            return true
        } finally {
            patchFile.delete()
            patchPart.delete()
        }
    }

    /**
     * Concurrently probes all validated HTTPS mirrors with lightweight `HEAD`
     * requests within [budgetMs], then ranks fastest reachable mirrors first
     * while preserving all failed/timed-out/`405` mirrors in original order as
     * full-`GET` fallbacks.
     */
    internal suspend fun probeAndRankMirrors(
        mirrors: List<String>,
        budgetMs: Long = PROBE_BUDGET_MS,
        probe: suspend (String) -> MirrorProbeResult = { url -> probeMirrorHead(url, budgetMs) },
    ): List<String> {
        val normalized = ApkMirrorSelector.normalizeMirrorUrls(mirrors)
        if (normalized.size <= 1) return normalized

        val results = ConcurrentHashMap<String, MirrorProbeResult>()
        withTimeoutOrNull(budgetMs) {
            normalized.map { url ->
                async {
                    val outcome = try {
                        probe(url)
                    } catch (e: CancellationException) {
                        throw e
                    } catch (_: Exception) {
                        currentCoroutineContext().ensureActive()
                        MirrorProbeResult(url = url, reachable = false)
                    }
                    results[url] = outcome
                }
            }.awaitAll()
        }
        currentCoroutineContext().ensureActive()
        return ApkMirrorSelector.rankMirrorsByProbe(normalized, results)
    }

    private suspend fun probeMirrorHead(startUrl: String, deadlineBudgetMs: Long): MirrorProbeResult {
        val startNanos = System.nanoTime()
        val deadlineNanos = startNanos + deadlineBudgetMs * 1_000_000L
        var current = startUrl
        for (hop in 0..ApkMirrorSelector.MAX_REDIRECT_HOPS) {
            currentCoroutineContext().ensureActive()
            if (!ApkMirrorSelector.isSafeHttpsUrl(current)) {
                return MirrorProbeResult(url = startUrl, reachable = false)
            }
            val remainingMs = ((deadlineNanos - System.nanoTime()) / 1_000_000L).toInt()
            if (remainingMs <= 0) {
                return MirrorProbeResult(url = startUrl, reachable = false)
            }
            val connectMs = minOf(PROBE_CONNECT_TIMEOUT_MS, remainingMs).coerceAtLeast(1)
            val readMs = minOf(PROBE_READ_TIMEOUT_MS, remainingMs).coerceAtLeast(1)
            val conn = (URL(current).openConnection() as HttpURLConnection).apply {
                requestMethod = "HEAD"
                connectTimeout = connectMs
                readTimeout = readMs
                instanceFollowRedirects = false
                setRequestProperty("Accept", "application/octet-stream")
            }
            try {
                val code = awaitResponseCode(conn)
                if (ApkMirrorSelector.isRedirectStatus(code)) {
                    val location = conn.getHeaderField("Location")
                    val next = ApkMirrorSelector.resolveSafeRedirect(current, location, hop)
                    if (next == null) {
                        Log.w(TAG, "probe blocked unsafe or excessive redirect from $current")
                        return MirrorProbeResult(url = startUrl, reachable = false, httpStatus = code)
                    }
                    current = next
                    continue
                }
                val rttMs = ((System.nanoTime() - startNanos) / 1_000_000L).coerceAtLeast(0L)
                return MirrorProbeResult(
                    url = startUrl,
                    reachable = ApkMirrorSelector.isReachableProbeStatus(code),
                    rttMs = rttMs,
                    httpStatus = code,
                )
            } finally {
                disconnectQuietly(conn)
            }
        }
        return MirrorProbeResult(url = startUrl, reachable = false)
    }

    /**
     * Reads [HttpURLConnection.getResponseCode] in a cancellation-responsive
     * manner: on coroutine timeout or caller cancellation, immediately schedules
     * [HttpURLConnection.disconnect] on [Dispatchers.IO] (never on the main
     * thread) and aborts without waiting for a stalled socket/DNS call.
     */
    internal suspend fun awaitResponseCode(conn: HttpURLConnection): Int =
        suspendCancellableCoroutine { cont ->
            cont.invokeOnCancellation {
                Dispatchers.IO.dispatch(EmptyCoroutineContext) {
                    disconnectQuietly(conn)
                }
            }
            Dispatchers.IO.dispatch(EmptyCoroutineContext) {
                try {
                    val code = conn.responseCode
                    if (cont.isActive) {
                        cont.resume(code)
                    } else {
                        disconnectQuietly(conn)
                    }
                } catch (t: Throwable) {
                    if (cont.isActive) {
                        cont.resumeWithException(t)
                    } else {
                        disconnectQuietly(conn)
                    }
                }
            }
        }

    private fun disconnectQuietly(conn: HttpURLConnection) {
        try {
            conn.disconnect()
        } catch (_: Exception) {
        }
    }

    private fun openHttpsFollowingSafeRedirects(startUrl: String): HttpURLConnection? {
        var current = startUrl
        for (hop in 0..ApkMirrorSelector.MAX_REDIRECT_HOPS) {
            if (!ApkMirrorSelector.isSafeHttpsUrl(current)) return null
            val conn = (URL(current).openConnection() as HttpURLConnection).apply {
                connectTimeout = 10_000
                readTimeout = 15_000
                instanceFollowRedirects = false
                setRequestProperty("Accept", "application/octet-stream")
            }
            val code = try {
                conn.responseCode
            } catch (e: Throwable) {
                conn.disconnect()
                throw e
            }
            if (ApkMirrorSelector.isRedirectStatus(code)) {
                val location = conn.getHeaderField("Location")
                conn.disconnect()
                val next = ApkMirrorSelector.resolveSafeRedirect(current, location, hop)
                if (next == null) {
                    Log.w(TAG, "blocked unsafe or excessive redirect from $current")
                    return null
                }
                current = next
                continue
            }
            return conn
        }
        return null
    }

    private fun fetch(url: String, out: File, info: UpdateInfo, onProgress: (Int) -> Unit): Boolean =
        fetchVerifiedFile(
            url = url,
            out = out,
            tmp = File(out.parentFile, "update.apk.part"),
            expectedSha256 = info.sha256,
            expectedSizeBytes = info.sizeBytes,
            onProgress = onProgress,
        )

    private fun fetchVerifiedFile(
        url: String,
        out: File,
        tmp: File,
        expectedSha256: String,
        expectedSizeBytes: Long,
        onProgress: (Int) -> Unit,
    ): Boolean {
        tmp.delete()

        val conn = openHttpsFollowingSafeRedirects(url) ?: return false
        try {
            if (conn.responseCode != HttpURLConnection.HTTP_OK) {
                Log.w(TAG, "HTTP ${conn.responseCode} for $url")
                return false
            }
            val total = conn.contentLengthLong.takeIf { it > 0 } ?: expectedSizeBytes
            val digest = MessageDigest.getInstance("SHA-256")
            var read = 0L
            var lastPercent = -1

            conn.inputStream.use { input ->
                tmp.outputStream().use { output ->
                    val buffer = ByteArray(BUFFER_SIZE)
                    while (true) {
                        val n = input.read(buffer)
                        if (n < 0) break
                        read += n
                        if (expectedSizeBytes > 0 && read > expectedSizeBytes) {
                            Log.w(TAG, "body exceeds declared size for $url")
                            tmp.delete()
                            return false
                        }
                        output.write(buffer, 0, n)
                        digest.update(buffer, 0, n)
                        if (total > 0) {
                            val percent = (read * 100 / total).toInt()
                            if (percent != lastPercent && percent % 2 == 0) {
                                lastPercent = percent
                                onProgress(percent)
                            }
                        }
                    }
                }
            }

            val sha256 = digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
            if (!ApkMirrorSelector.matchesSha256(sha256, expectedSha256)) {
                Log.w(TAG, "sha256 mismatch for $url")
                tmp.delete()
                return false
            }
            if (expectedSizeBytes > 0 && read != expectedSizeBytes) {
                Log.w(TAG, "size mismatch for $url: $read != $expectedSizeBytes")
                tmp.delete()
                return false
            }
            out.delete()
            if (!tmp.renameTo(out)) {
                tmp.delete()
                return false
            }
            return true
        } finally {
            conn.disconnect()
        }
    }

    /** Package name, version and signer must all match what is installed. */
    fun isInstallable(context: Context, apk: File): Boolean {
        val pm = context.packageManager
        return try {
            val archive = pm.getPackageArchiveInfo(apk.absolutePath, signerFlags()) ?: return false
            if (archive.packageName != context.packageName) return false

            val archiveCode = if (Build.VERSION.SDK_INT >= 28) {
                archive.longVersionCode
            } else {
                @Suppress("DEPRECATION")
                archive.versionCode.toLong()
            }
            if (archiveCode < UpdateChecker.installedVersionCode(context)) return false

            val mine = signerDigest(context, null) ?: return false
            val theirs = signerDigest(context, apk) ?: return false
            mine.contentEquals(theirs)
        } catch (t: Throwable) {
            Log.w(TAG, "installability check failed: ${t.javaClass.simpleName}")
            false
        }
    }

    /**
     * Android 9/10 only collect certificates for an *archive* when GET_SIGNATURES
     * is set: with GET_SIGNING_CERTIFICATES alone getPackageArchiveInfo() returns a
     * PackageInfo whose signingInfo is null, which made every download fail the
     * signer check on those releases. Ask for both and read whichever is filled.
     */
    private fun signerFlags(): Int {
        @Suppress("DEPRECATION")
        val legacy = PackageManager.GET_SIGNATURES
        return if (Build.VERSION.SDK_INT >= 28) {
            legacy or PackageManager.GET_SIGNING_CERTIFICATES
        } else {
            legacy
        }
    }

    private fun signerDigest(context: Context, apk: File?): ByteArray? {
        val pm = context.packageManager
        val info = if (apk == null) {
            pm.getPackageInfo(context.packageName, signerFlags())
        } else {
            pm.getPackageArchiveInfo(apk.absolutePath, signerFlags()) ?: return null
        }
        val currentSigner = if (Build.VERSION.SDK_INT >= 28) {
            info.signingInfo?.apkContentsSigners?.singleOrNull()
        } else {
            null
        }
        @Suppress("DEPRECATION")
        val signer = currentSigner ?: info.signatures?.singleOrNull() ?: return null
        return MessageDigest.getInstance("SHA-256").digest(signer.toByteArray())
    }

    /** Android 8+ needs per-app consent before an app may prompt the installer. */
    fun canInstall(context: Context): Boolean =
        Build.VERSION.SDK_INT < 26 || context.packageManager.canRequestPackageInstalls()

    /** Settings page for "install unknown apps"; null when the OS has no such flow. */
    fun installPermissionIntent(context: Context): Intent? =
        if (Build.VERSION.SDK_INT < 26) {
            null
        } else {
            Intent(
                Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                Uri.parse("package:${context.packageName}")
            )
        }

    /**
     * Hands the APK to the system installer. The app process is killed once the
     * install completes, so callers must not run this while a model is generating.
     */
    fun install(activity: Activity, apk: File): Boolean {
        if (!apk.exists()) {
            Log.w(TAG, "cached APK is gone: $apk")
            return false
        }
        return runCatching {
            val uri = FileProvider.getUriForFile(activity, "${activity.packageName}.fileprovider", apk)
            activity.startActivity(
                Intent(Intent.ACTION_VIEW).apply {
                    setDataAndType(uri, "application/vnd.android.package-archive")
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                }
            )
        }.onFailure { Log.w(TAG, "no package installer available", it) }.isSuccess
    }
}
