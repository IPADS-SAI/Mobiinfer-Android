package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.io.IOException
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.Properties

/** The APK pins the exact upstream minirootfs, including the allowed length and SHA-256. */
internal class LinuxShellImage(properties: InputStream) {
    private val config = Properties().apply { properties.use { load(it) } }
    val version: String = config.getProperty("version")
    private val bytes = config.getProperty("bytes").toInt()
    private val digest = config.getProperty("sha256")
    private val mirrors = listOf("mirror1", "mirror2").map { config.getProperty(it) }
    private val origin: String = config.getProperty("origin")

    init {
        require(version.matches(Regex("alpine-[0-9.]+-[0-9]+")))
        require(bytes in 1..8 * 1024 * 1024)
        require(ApkMirrorSelector.isValidSha256Hex(digest))
        require(ApkMirrorSelector.normalizeMirrorUrls(mirrors, origin).size == 3)
    }

    suspend fun download(
        domestic: Boolean,
        progress: (Int) -> Unit,
        rank: suspend (List<String>) -> List<String> = { ApkUpdater.probeAndRankMirrors(it) },
        open: (String) -> HttpURLConnection = { URL(it).openConnection() as HttpURLConnection },
    ): ByteArray = withContext(Dispatchers.IO) {
        // Probe in parallel, then transfer just one body. Global devices use the CDN directly.
        val sources = if (domestic) rank(mirrors) + origin else listOf(origin)
        for (url in sources) {
            ensureActive()
            progress(0)
            try {
                val image = withTimeoutOrNull(30_000) { fetch(url, open, progress) }
                if (image != null) return@withContext image
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (_: IOException) {
                ensureActive()
            }
        }
        throw IOException("No verified Alpine image")
    }

    private suspend fun fetch(
        initial: String,
        open: (String) -> HttpURLConnection,
        progress: (Int) -> Unit,
    ): ByteArray = coroutineScope {
        var url = initial
        for (hop in 0..ApkMirrorSelector.MAX_REDIRECT_HOPS) {
            ensureActive()
            if (!ApkMirrorSelector.isSafeHttpsUrl(url)) break
            val conn = open(url)
            // Cancelling the switch must also close a blocked response, even before the first byte.
            val cleanup = launch(Dispatchers.IO, start = CoroutineStart.UNDISPATCHED) {
                try {
                    awaitCancellation()
                } finally {
                    conn.disconnect()
                }
            }
            try {
                conn.instanceFollowRedirects = false
                conn.connectTimeout = 6_000
                conn.readTimeout = 8_000
                conn.setRequestProperty("Accept-Encoding", "identity")
                val code = conn.responseCode
                if (ApkMirrorSelector.isRedirectStatus(code)) {
                    url = ApkMirrorSelector.resolveSafeRedirect(url, conn.getHeaderField("Location"), hop)
                        ?: break
                    continue
                }
                if (code != HttpURLConnection.HTTP_OK) break
                val size = conn.getHeaderField("Content-Length")?.toLongOrNull()
                if (size != null && size != bytes.toLong()) break
                return@coroutineScope conn.inputStream.use { verified(it, progress) }
            } finally {
                cleanup.cancel()
            }
        }
        throw IOException("Unexpected image response")
    }

    /** No partially downloaded file is persisted or passed to the installer. */
    suspend fun verified(stream: InputStream, progress: (Int) -> Unit = {}): ByteArray {
        val buffer = ByteArray(bytes)
        var offset = 0
        var last = 0
        while (offset < bytes) {
            currentCoroutineContext().ensureActive()
            val count = stream.read(buffer, offset, minOf(64 * 1024, bytes - offset))
            if (count <= 0) throw IOException("Incomplete image")
            offset += count
            val percent = offset * 100 / bytes
            if (percent != last) progress(percent)
            last = percent
        }
        if (stream.read() != -1) throw IOException("Unexpected image length")
        val actual = MessageDigest.getInstance("SHA-256").digest(buffer)
            .joinToString("") { "%02x".format(it.toInt() and 0xff) }
        if (!ApkMirrorSelector.matchesSha256(actual, digest)) throw IOException("Image checksum mismatch")
        return buffer
    }
}
