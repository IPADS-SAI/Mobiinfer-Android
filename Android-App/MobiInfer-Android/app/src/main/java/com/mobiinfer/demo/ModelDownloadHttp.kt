package com.mobiinfer.demo

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.supervisorScope
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import okhttp3.Call
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.net.URL
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import kotlin.coroutines.coroutineContext

internal class ModelDownloadHttp(
    private val client: OkHttpClient = defaultClient,
    private val secondaryMirrorDelayMs: Long = DEFAULT_SECONDARY_MIRROR_DELAY_MS,
) {
    data class Source(val label: String, val url: URL)

    private data class BodyPlan(val start: Long, val length: Long?, val total: Long?)
    private data class Candidate(val index: Int, val response: Response, val plan: BodyPlan?)

    private class RetryFromZero(message: String) : IOException(message)

    internal class Session {
        private val calls = mutableSetOf<Call>()
        private var stopped = false

        @Synchronized
        fun register(call: Call) {
            calls.add(call)
            if (stopped) call.cancel()
        }

        @Synchronized
        fun remove(call: Call) {
            calls.remove(call)
        }

        @Synchronized
        fun cancel() {
            stopped = true
            calls.forEach(Call::cancel)
        }
    }

    // Await from outside the blocking worker so cancelling the caller closes
    // sockets before waiting for that worker to exit. Its failure travels
    // through await so a socket error during cancellation cannot escape the job.
    suspend fun <T> withSession(block: suspend (Session) -> T): T = supervisorScope {
        val session = Session()
        val worker = async(Dispatchers.IO) { block(session) }
        try {
            worker.await()
        } finally {
            session.cancel()
            worker.cancel()
        }
    }

    suspend fun fetchManifest(session: Session, url: URL): List<Pair<String, String>> {
        val call = manifestClient.newCall(request(url, 0L))
        return session.execute(call) { response ->
            if (response.code != 200) throw IOException("Checksum manifest HTTP ${response.code}")
            requireNotNull(response.body).charStream().buffered().useLines(ModelDownloadMirrors::parseChecksumManifest)
        }
    }

    suspend fun transfer(
        session: Session,
        sources: List<Source>,
        temp: File,
        expectedBytes: Long?,
        onSource: (String) -> Unit = {},
        onProgress: (Long) -> Unit = {},
        onDiskDelta: (Long) -> Unit = {},
        beforeWrite: (Long) -> Unit = {},
    ) {
        val expected = expectedBytes?.takeIf { it > 0 }
        val offset = temp.length()
        try {
            val start = if (DownloadCleanupHelper.shouldResetStaleTmpBeforeResume(offset, expected)) 0L else offset
            transferFrom(session, sources, temp, start, expected, onSource, onProgress, onDiskDelta, beforeWrite)
        } catch (error: RetryFromZero) {
            // Leave the previous prefix intact until a full response passes validation.
            if (offset == 0L) throw error
            transferFrom(session, sources, temp, 0L, expected, onSource, onProgress, onDiskDelta, beforeWrite)
        }
    }

    private suspend fun transferFrom(
        session: Session,
        sources: List<Source>,
        temp: File,
        offset: Long,
        expected: Long?,
        onSource: (String) -> Unit,
        onProgress: (Long) -> Unit,
        onDiskDelta: (Long) -> Unit,
        beforeWrite: (Long) -> Unit,
    ) = coroutineScope {
        require(sources.isNotEmpty())
        val calls = sources.map { client.newCall(request(it.url, offset)) }
        val winner = CompletableDeferred<Candidate>()
        val consumed = CompletableDeferred<Unit>()
        val primaryFallbackReady = CompletableDeferred<Unit>()
        val nonPreferred = AtomicInteger()
        val fullResponse = AtomicReference<Candidate>()
        val retry = AtomicReference<RetryFromZero>()
        val transferContext = coroutineContext
        calls.forEachIndexed { index, call ->
            launch(Dispatchers.IO) {
                if (index > 0 && secondaryMirrorDelayMs > 0L) {
                    // Happy Eyeballs head-start: give the region-preferred primary
                    // mirror (e.g. ModelScope in China) a brief window to connect
                    // before starting secondary mirrors so a fast-TTFB/slow-throughput
                    // proxy to HuggingFace cannot cancel a high-speed domestic CDN.
                    // Wakes immediately if the primary fails or declines resume.
                    withTimeoutOrNull(secondaryMirrorDelayMs) { primaryFallbackReady.await() }
                    if (winner.isCompleted) return@launch
                }
                try {
                    session.execute(call) { response ->
                        val plan = validateResponse(response, offset, expected)
                        val candidate = Candidate(index, response, plan)
                        if (offset > 0 && response.code == 200) {
                            if (index == 0) primaryFallbackReady.complete(Unit)
                            // Keep one full response open until every mirror has declined resume.
                            val retained = fullResponse.compareAndSet(null, candidate)
                            if (nonPreferred.incrementAndGet() == calls.size) {
                                winner.complete(checkNotNull(fullResponse.get()))
                            }
                            if (!retained) return@execute
                        } else if (!winner.complete(candidate)) {
                            return@execute
                        } else {
                            if (index == 0) primaryFallbackReady.complete(Unit)
                        }
                        // The transfer owns the body until its read has unwound.
                        // Session cancellation closes the socket to unblock that read.
                        withContext(NonCancellable) { consumed.await() }
                    }
                } catch (error: IOException) {
                    coroutineContext.ensureActive()
                    if (index == 0) primaryFallbackReady.complete(Unit)
                    if (error is RetryFromZero) retry.compareAndSet(null, error)
                    if (nonPreferred.incrementAndGet() == calls.size) {
                        val fallback = fullResponse.get()
                        if (fallback != null) winner.complete(fallback)
                        else winner.completeExceptionally(retry.get() ?: error)
                    }
                }
            }
        }

        try {
            val accepted = winner.await()
            calls.forEachIndexed { index, call -> if (index != accepted.index) call.cancel() }
            onSource(sources[accepted.index].label)
            accepted.plan?.let { plan ->
                copyBody(accepted.response, temp, plan, transferContext::ensureActive, onProgress, onDiskDelta, beforeWrite)
            }
        } finally {
            calls.forEach(Call::cancel)
            consumed.complete(Unit)
        }
    }

    private suspend fun <T> Session.execute(call: Call, block: suspend (Response) -> T): T {
        register(call)
        try {
            coroutineContext.ensureActive()
            return call.execute().use { block(it) }
        } finally {
            remove(call)
        }
    }

    // A null plan means a strictly validated HTTP 416 with a complete local file.
    private fun validateResponse(response: Response, offset: Long, expected: Long?): BodyPlan? {
        val ranges = response.headers.values("Content-Range")
        if (response.code == 416 && offset > 0) {
            val total = ranges.singleOrNull()?.let(unsatisfiedRange::matchEntire)?.groupValues?.get(1)?.toLongOrNull()
            if (DownloadCleanupHelper.decideHttp416Action(offset, total, expected) ==
                DownloadCleanupHelper.Range416Action.COMPLETE_AS_IS
            ) return null
            throw RetryFromZero("HTTP 416 does not match the local download prefix")
        }
        if (response.code != 200 && response.code != 206) throw IOException("Download HTTP ${response.code}")
        if (response.headers.values("Content-Encoding").any { !it.equals("identity", ignoreCase = true) }) {
            throw IOException("Unexpected download Content-Encoding")
        }

        val lengths = response.headers.values("Content-Length")
        val length = lengths.singleOrNull()?.takeIf(decimal::matches)?.toLongOrNull()
        if (response.code == 206) {
            val range = ranges.singleOrNull()?.let(contentRange::matchEntire)
            val start = range?.groupValues?.get(1)?.toLongOrNull()
            val end = range?.groupValues?.get(2)?.toLongOrNull()
            val total = range?.groupValues?.get(3)?.toLongOrNull()
            if (offset == 0L || start == null || end == null || total == null || start != offset ||
                end < start || end >= total || (expected != null && total != expected)
            ) throw RetryFromZero("Invalid HTTP 206 Content-Range for offset $offset")
            val span = end - start + 1L
            if (lengths.isNotEmpty() && length != span) {
                throw RetryFromZero("HTTP 206 Content-Length does not match Content-Range")
            }
            return BodyPlan(start, span, total)
        }
        if (ranges.isNotEmpty() || (lengths.isNotEmpty() && length == null) ||
            (expected != null && length != null && length != expected)
        ) throw IOException("Invalid HTTP 200 response length or Content-Range")
        return BodyPlan(0L, length ?: expected, length ?: expected)
    }

    private fun copyBody(
        response: Response,
        temp: File,
        plan: BodyPlan,
        checkCancelled: () -> Unit,
        onProgress: (Long) -> Unit,
        onDiskDelta: (Long) -> Unit,
        beforeWrite: (Long) -> Unit,
    ) {
        checkCancelled()
        // A full response can reuse the blocks occupied by the old partial file.
        plan.total?.let { beforeWrite((it - temp.length()).coerceAtLeast(0L)) }
        val input = requireNotNull(response.body).byteStream()
        onProgress(plan.start)
        RandomAccessFile(temp, "rw").use { output ->
            if (plan.start == 0L) truncate(output, 0L, onDiskDelta)
            else check(output.length() == plan.start) { "Download prefix changed during resume" }
            output.seek(plan.start)
            val buffer = ByteArray(64 * 1024)
            var written = 0L
            try {
                while (true) {
                    checkCancelled()
                    val count = input.read(buffer)
                    if (count == -1) break
                    checkCancelled()
                    if (plan.length != null && count > plan.length - written) {
                        // An overlong body violated its framing. Roll back this response.
                        truncate(output, plan.start, onDiskDelta)
                        throw IOException("Download exceeded its declared response length")
                    }
                    if (plan.total == null) beforeWrite(count.toLong())
                    output.write(buffer, 0, count)
                    written += count
                    onDiskDelta(count.toLong())
                    onProgress(plan.start + written)
                }
                if ((plan.length != null && written != plan.length) ||
                    (plan.total != null && plan.start + written != plan.total)
                ) throw IOException("Incomplete download at byte ${plan.start + written}")
            } finally {
                // A read failure or cancellation still leaves the written prefix resumable.
                runCatching { output.fd.sync() }
            }
        }
    }

    private fun truncate(output: RandomAccessFile, size: Long, onDiskDelta: (Long) -> Unit) {
        val removed = output.length() - size
        if (removed <= 0L) return
        onDiskDelta(-removed)
        output.setLength(size)
    }

    private fun request(url: URL, offset: Long): Request = Request.Builder()
        .url(url)
        .header("User-Agent", "MiniCPMV-demo/1.0")
        .header("Accept-Encoding", "identity")
        .apply { if (offset > 0) header("Range", "bytes=$offset-") }
        .build()

    private val manifestClient = client.newBuilder().readTimeout(30, TimeUnit.SECONDS).build()

    internal companion object {
        internal const val DEFAULT_SECONDARY_MIRROR_DELAY_MS = 1_200L
        val defaultClient = OkHttpClient.Builder()
            .connectTimeout(10, TimeUnit.SECONDS)
            .readTimeout(120, TimeUnit.SECONDS)
            .build()
        val decimal = Regex("[0-9]+")
        val contentRange = Regex("bytes ([0-9]+)-([0-9]+)/([0-9]+)", RegexOption.IGNORE_CASE)
        val unsatisfiedRange = Regex("bytes \\*/([0-9]+)", RegexOption.IGNORE_CASE)
    }
}
