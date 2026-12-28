package com.mobiinfer.demo

import android.content.Context
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.nio.channels.FileLock
import java.util.TimeZone
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Multi-source model & bundle downloader extracted from [LlamaEngine.Companion].
 *
 * Handles HTTP Range resume, multi-mirror racing (HuggingFace + ModelScope +
 * optional direct URL), bundle checksum manifest failover, shared accessory
 * file adoption/claiming, and cross-process `.download.lock` coordination.
 */
object ModelDownloader {
    private const val TAG = "LlamaEngine"

    // Per-file source descriptor used by [downloadFileMultiSource] / racing.
    private data class FileSource(val label: String, val url: URL)

    /**
     * Accumulates byte counts across the files of one download so each
     * tick reports a single overall fraction: [completedBytes] holds the
     * finalized files, and [overall] adds the bytes read so far in the
     * file currently streaming.
     */
    private class ProgressSink(
        private val context: Context,
        private val grandTotal: Long,
        private val job: Job?,
        private val emit: (LlamaEngine.Companion.DownloadProgress) -> Unit,
    ) {
        fun checkCancelled() {
            if (job?.isActive == false) throw CancellationException("Download cancelled")
        }

        private var completedBytes = 0L
        private var lastSampleTime = 0L
        private var lastSampleBytes = 0L
        private var smoothedBytesPerSec = 0.0

        /**
         * Seeds the bar with bytes that are already on disk for this model.
         * It does not touch the speed sampler, so reused bytes never look
         * like a burst of throughput.
         */
        fun preset(doneBytes: Long) {
            if (doneBytes <= 0L) return
            completedBytes += doneBytes
            lastSampleTime = 0L
            overall(0L)
        }

        /** Emit an informational message at the current overall offset. */
        fun message(text: String) = emit(LlamaEngine.Companion.DownloadProgress(text, completedBytes, grandTotal))

        /** A file was already complete on disk: add it to progress, not to network speed. */
        fun fileSkipped(bytes: Long) {
            completedBytes += bytes
            lastSampleTime = 0L
            overall(0L)
        }

        /** We are resuming an on-disk `.tmp`: exclude its prefix from network speed. */
        fun resuming(resumeFrom: Long) {
            lastSampleTime = 0L
            overall(resumeFrom)
        }

        /** Emit ongoing progress: [downloadedInFile] bytes into the current file. */
        fun overall(downloadedInFile: Long) {
            val done = completedBytes + downloadedInFile
            val now = System.currentTimeMillis()
            if (lastSampleTime > 0L) {
                val dtMs = now - lastSampleTime
                if (dtMs > 0L) {
                    val inst = (done - lastSampleBytes).toDouble() * 1000.0 / dtMs
                    if (inst >= 0.0) {
                        smoothedBytesPerSec =
                            if (smoothedBytesPerSec <= 0.0) inst else smoothedBytesPerSec * 0.7 + inst * 0.3
                    }
                }
            }
            lastSampleTime = now
            lastSampleBytes = done

            val pct = if (grandTotal > 0L) {
                ((done * 100L) / grandTotal).toInt().coerceIn(0, 100)
            } else 0
            val mbPerSec = smoothedBytesPerSec / (1024.0 * 1024.0)
            val remaining = (grandTotal - done).coerceAtLeast(0L)
            val etaText = if (smoothedBytesPerSec > 1024.0) {
                formatEta((remaining / smoothedBytesPerSec).toLong())
            } else {
                context.getString(R.string.eta_unknown)
            }
            emit(
                LlamaEngine.Companion.DownloadProgress(
                    context.getString(R.string.download_overall_progress, pct, mbPerSec, etaText),
                    done,
                    grandTotal,
                )
            )
        }

        private fun formatEta(totalSec: Long): String {
            val h = totalSec / 3600
            val m = (totalSec % 3600) / 60
            val sec = totalSec % 60
            return when {
                h > 0 -> context.getString(R.string.eta_hours_minutes, h, m)
                m > 0 -> context.getString(R.string.eta_minutes_seconds, m, sec)
                else -> context.getString(R.string.eta_seconds, sec)
            }
        }

        /** Record a file that finished (or was already present) on disk. */
        fun fileFinished(actualBytes: Long) {
            completedBytes += actualBytes
            // Re-baseline the speed sampler so a skipped/completed file's
            // instantaneous byte jump isn't read as a burst of throughput.
            lastSampleTime = 0L
            overall(0L)
        }
    }

    // Racing winner state passed from header-probe goroutines to the
    // body-streaming logic. [conn] is the still-open HttpURLConnection
    // whose response headers we accepted; the loser connections are
    // disconnected before [body] is reached.
    private data class RaceWinner(
        val index: Int,
        val source: String,
        val conn: HttpURLConnection,
        val responseCode: Int,
        val contentLength: Long,
    )

    // Models the user paused/cancelled. A background download loop that
    // outlived its service (see flagDownloadStop) must never restart by
    // itself; only an explicit user "resume/start" of *that* model clears
    // its entry via resumeRequested(modelId).
    //
    // It is a set, not a single id: pausing model A and immediately
    // starting model B must not erase A's marker, otherwise A's loop keeps
    // running and the pause looks ignored.
    private val stopRequestedModels = java.util.Collections.synchronizedSet(mutableSetOf<String>())

    /** Clears the pause marker of [modelId]; call on an explicit user start. */
    fun resumeRequested(modelId: String) {
        stopRequestedModels.remove(modelId)
    }

    /**
     * Records that [modelId] was paused/cancelled by the user. The
     * download loop notices the marker between files (and during the body
     * copy) and stops instead of resuming on its own.
     */
    fun flagDownloadStop(modelId: String) {
        stopRequestedModels.add(modelId)
    }

    private fun stopRequested(modelId: String): Boolean = stopRequestedModels.contains(modelId)

    private class DownloadStoppedException(val modelId: String) :
        CancellationException("Download of $modelId stopped by the user")

    private class DownloadInterruptedException(val fileName: String) :
        java.io.InterruptedIOException("Download of $fileName interrupted by the user")

    suspend fun downloadModels(
        context: Context,
        model: ModelInfo,
        onProgress: (LlamaEngine.Companion.DownloadProgress) -> Unit,
    ) = withContext(Dispatchers.IO) {
        if (model.retired) {
            throw IllegalStateException("Retired model '${model.id}' cannot be downloaded")
        }
        try {
            downloadModelsInner(context, model, onProgress)
        } catch (e: DownloadInterruptedException) {
            // The session was cancelled (paused / model deleted). Swallow
            // it so the loop unwinds as a plain "paused" instead of an
            // error; the `.tmp` files are kept so a resume continues from
            // where it stopped.
            Log.i(TAG, "Download intercepted ${e.message}; leaving .tmp for resume")
            throw CancellationException("Download of ${e.fileName} interrupted")
        }
    }

    private suspend fun downloadModelsInner(
        context: Context,
        model: ModelInfo,
        onProgress: (LlamaEngine.Companion.DownloadProgress) -> Unit,
    ) = withContext(Dispatchers.IO) {
        val dir = File(ModelStorage.modelDirFor(context, model))
        if (!dir.exists()) dir.mkdirs()
        val sharedExtra = ModelStorage.sharedExtraBytes(context, model)
        // The denominator has to cover the bytes the bar is seeded with.
        // downloadBytes(sharedExtra) already removes the shared encoder/VAE/
        // tokenizer because they are not fetched again, but preset() puts
        // those very bytes back on the numerator - so for a second
        // checkpoint that reuses them the ratio started above 100% and the
        // bar sat at full while the model was still downloading. Count the
        // reused bytes on both sides.
        val reused = ModelStorage.installedReusedBytes(context, model, sharedExtra)
        val sink = ProgressSink(
            context, model.downloadBytes(sharedExtra) + reused,
            coroutineContext[Job], onProgress,
        )
        // Reused files contribute to both the numerator and denominator.
        sink.preset(reused)
        sink.checkCancelled()

        // Cross-process guard: two app processes (e.g. after the service is
        // restarted while a background download is still running) must never
        // write the same per-model directory concurrently - they would each
        // delete the other's `.tmp` and corrupt/reset the download. An OS
        // file lock on `<dir>/.download.lock` makes that exclusive.
        //
        // Within this process an abandoned-but-not-yet-unwound session
        // (paused mid socket read) holds the in-process session lock, so a
        // resume waits for it to drain instead of failing on the FileLock.
        val sessionLock = dirSessionLock(dir)
        sessionLock.lockInterruptibly()
        try {
            val lock = acquireDownloadLock(dir)
            if (lock == null) {
                Log.w(TAG, "Download already in progress for ${model.id} in another process; refusing to start")
                throw AppErrorException(AppError.DownloadLockedByOtherProcess)
            }
            try {
                val preferGlobalMirrors = ModelDownloadMirrors.shouldPreferGlobal(
                    languageTag = LocaleManager.currentLanguage(context).tag,
                    timeZoneId = TimeZone.getDefault().id,
                )

                // Bundle models (e.g. the 4.7 / Qwen4 Hexagon packages) are more than
                // a single gguf/mmproj pair: a hosted checksum manifest enumerates
                // every payload file. Supports ModelScope-only, HuggingFace-only, or
                // dual-source (HF + ModelScope raced via downloadFileMultiSource).
                val bundleManifest = model.bundleManifestFile
                if (bundleManifest != null) {
                    val manifestSources = ModelDownloadMirrors.buildModelFileSources(
                        model = model,
                        relativePath = bundleManifest,
                        preferGlobal = preferGlobalMirrors,
                    )
                    if (manifestSources.isEmpty()) {
                        throw RuntimeException("Model ${model.id} has no remote repo for its bundle manifest")
                    }
                    val manifestRelativePath = model.expertsDirectory?.let { "$it/manifest.json" }
                    val clearingLegacyManifest = ModelStorage.hasExpertsManifestUpdate(context, model)
                    downloadBundle(
                        context, dir, model, bundleManifest, preferGlobalMirrors, sink,
                        deferManifestPath = manifestRelativePath,
                        clearLegacyManifest = clearingLegacyManifest,
                    )
                    model.supplementalDraftSha256?.let { checksum ->
                        val draftRelPath = requireNotNull(model.draftFileName)
                        val draft = File(dir, draftRelPath)
                        val parent = requireNotNull(draft.parentFile)
                        parent.mkdirs()
                        val draftSources = ModelDownloadMirrors.buildModelFileSources(
                            model = model,
                            relativePath = draftRelPath,
                            preferGlobal = preferGlobalMirrors,
                        ).map { FileSource(it.label, URL(it.url)) }
                        if (draftSources.isEmpty()) {
                            throw RuntimeException("Model ${model.id} has no remote repo for draft $draftRelPath")
                        }
                        sink.message(draft.name)
                        downloadFileMultiSource(context, parent, draft.name, draftSources, null, sink, checksum)
                    }
                    sink.message(context.getString(R.string.download_all_complete))
                    return@withContext
                }

                // Per file, build the *full* candidate-source list. HF + MS run
                // in parallel; directGgufUrl/directMmprojUrl, if present, are
                // registered as a third candidate. The first source to deliver
                // valid response headers wins, the others get disconnected.
                // Mirrors iOS opt-r1's MBModelDownloadHelperV2.downloadV2.
                data class FileSpec(
                    val name: String,
                    val sources: List<FileSource>,
                    val md5: String?,
                    val bytes: Long?,
                    /** Save into `<models>/shared/` instead of the per-model directory. */
                    val shared: Boolean = false,
                )

                val ggufSources = mutableListOf<FileSource>()
                val mmprojSources = mutableListOf<FileSource>()
                val acousticSources = mutableListOf<FileSource>()

                if (model.hasRemoteSources) {
                    // HF and MS are registered independently so a model can be
                    // served by just one of them (e.g. Qwen3-VL is ModelScope-only).
                    // A single source is passed to downloadFileMultiSource, which
                    // bypasses the race plumbing and streams directly.
                    fun addRemoteSources(target: MutableList<FileSource>, remotePath: String) {
                        ModelDownloadMirrors.buildModelFileSources(
                            model = model,
                            relativePath = remotePath,
                            preferGlobal = preferGlobalMirrors,
                        ).forEach { target.add(FileSource(it.label, URL(it.url))) }
                    }

                    addRemoteSources(ggufSources, model.ggufRemotePath)
                    if (model.isTts) {
                        model.acousticRemotePath?.let { addRemoteSources(acousticSources, it) }
                    } else if (!model.isTextOnly) {
                        model.mmprojRemotePath?.let { addRemoteSources(mmprojSources, it) }
                    }
                }
                if (!model.directGgufUrl.isNullOrBlank()) {
                    ggufSources.add(FileSource(context.getString(R.string.source_direct), URL(model.directGgufUrl)))
                }
                if (model.isTts && !model.directAcousticUrl.isNullOrBlank()) {
                    acousticSources.add(FileSource(context.getString(R.string.source_direct), URL(model.directAcousticUrl)))
                }
                if (!model.isTextOnly && !model.isTts && !model.directMmprojUrl.isNullOrBlank()) {
                    mmprojSources.add(FileSource(context.getString(R.string.source_direct), URL(model.directMmprojUrl)))
                }

                if (ggufSources.isEmpty()) {
                    throw RuntimeException("Model ${model.id} has no GGUF download source configured")
                }
                if (model.isTts && acousticSources.isEmpty()) {
                    throw RuntimeException("Model ${model.id} has no acoustic GGUF download source configured")
                }
                if (!model.isTextOnly && !model.isTts && mmprojSources.isEmpty()) {
                    throw RuntimeException("Model ${model.id} has no mmproj download source configured")
                }

                val files = mutableListOf(
                    FileSpec(model.ggufFileName, ggufSources, model.ggufMd5, model.ggufBytes),
                )
                if (model.isTts && model.acousticFileName != null) {
                    files.add(FileSpec(model.acousticFileName, acousticSources, model.acousticMd5, model.acousticBytes))
                }
                if (!model.isTextOnly && !model.isTts && model.mmprojFileName != null) {
                    files.add(FileSpec(model.mmprojFileName, mmprojSources, model.mmprojMd5, model.mmprojBytes))
                }
                // Extra accessory files (e.g. MOSS-Image TE / VAE / tokenizer),
                // fetched across all configured remote repos (HF + ModelScope raced
                // when both exist, or single-repo fallback otherwise). They are
                // identical across checkpoints of the same family, so they go to
                // `<models>/shared/` and are fetched once: a file already installed
                // by any model is skipped here, and one left in this model's own
                // directory by an older build is adopted instead of downloaded again.
                //
                // Deferred to the end of [files]: the DiT is what the user is
                // actually waiting for, so it goes first instead of sitting behind
                // a 6 GB text encoder.
                if (model.extraFiles.isNotEmpty()) {
                    for (name in model.extraFiles) {
                        if (ModelStorage.hasExtraFile(context, name)) {
                            ModelPrefsStore.claimExtraFile(context, model, name)
                            // Already on disk: it is part of grandTotal minus
                            // sharedExtraBytes, so it adds nothing to the bar; only
                            // say so, or the user wonders where the 6 GB went.
                            sink.message(context.getString(R.string.download_file_ready, name))
                            Log.i(TAG, "$name already installed in shared/, skipping download")
                            continue
                        }
                        if (ModelStorage.adoptLegacyExtraFile(context, model, name)) {
                            sink.message(context.getString(R.string.download_file_ready, name))
                            continue
                        }
                        val srcOverride = model.extraFileSources[name]
                        val extraSources = if (srcOverride != null) {
                            ModelDownloadMirrors.buildFileSources(
                                msRepo = srcOverride.msRepo,
                                msBranch = srcOverride.msBranch,
                                hfRepo = srcOverride.hfRepo,
                                hfBranch = srcOverride.hfBranch,
                                relativePath = srcOverride.remotePath,
                                preferGlobal = preferGlobalMirrors,
                            )
                        } else {
                            ModelDownloadMirrors.buildModelFileSources(
                                model = model,
                                relativePath = name,
                                preferGlobal = preferGlobalMirrors,
                                localName = name,
                            )
                        }.map { FileSource(it.label, URL(it.url)) }.toMutableList().apply {
                            model.extraFileDirectUrls[name]?.takeIf { it.isNotBlank() }?.let {
                                add(FileSource(context.getString(R.string.source_direct), URL(it)))
                            }
                        }
                        if (extraSources.isEmpty()) {
                            throw RuntimeException("Model ${model.id} has extraFile $name but no valid remote repo")
                        }
                        files.add(
                            FileSpec(
                                name,
                                extraSources,
                                null,
                                model.extraFileBytes[name],
                                shared = true,
                            )
                        )
                    }
                }

                // Files that have to come over the wire, DiT first.
                files.sortByDescending { it.shared }

                val racedLabel = files.first().sources.joinToString("+") { it.label }
                sink.message(context.getString(R.string.download_race_start, racedLabel))

                for (file in files) {
                    // Between files is the cheapest place to honour a pause: the
                    // current file is finished, the rest is left untouched.
                    sink.checkCancelled()
                    if (stopRequested(model.id)) throw DownloadStoppedException(model.id)
                    if (!file.shared) {
                        downloadFileMultiSource(
                            context, dir, file.name, file.sources, file.md5, sink, expectedBytes = file.bytes,
                        )
                        continue
                    }
                    ModelStorage.markLiveSharedDownload(file.name, model.id)
                    ModelPrefsStore.setSharedExtraTmpOwner(context, file.name, model.id)
                    try {
                        downloadFileMultiSource(
                            context, ModelStorage.sharedExtraDir(context), file.name, file.sources, file.md5, sink,
                            expectedBytes = file.bytes,
                        )
                        ModelPrefsStore.claimExtraFile(context, model, file.name)
                        ModelPrefsStore.clearSharedExtraTmpOwner(context, file.name, expectedModelId = model.id)
                    } finally {
                        ModelStorage.unmarkLiveSharedDownload(file.name, model.id)
                    }
                }

                sink.message(context.getString(R.string.download_all_complete))
            } finally {
                releaseDownloadLock(lock)
            }
        } finally {
            // The directory lock file survives a FileLock release, so hand
            // the in-process monitor back once no session wants it.
            sessionLock.unlock()
            if (!sessionLock.hasQueuedThreads() && !sessionLock.isLocked) {
                dirSessionLocks.remove(dir.absolutePath, sessionLock)
            }
        }
    }

    // Cross-process download lock, keyed on the per-model directory.
    // A held lock keeps its RandomAccessFile open; we store it by path so
    // release can both drop the FileLock and close the RAF (closing alone
    // would release the OS lock, but we close explicitly for tidiness).
    private val downloadLocks = ConcurrentHashMap<String, RandomAccessFile>()

    // Per-directory lock held for the lifetime of one download session.
    //
    // java.nio FileLock is per *process*: a second FileLock on the same
    // file from this process fails (OverlappingFileLockException) instead
    // of blocking, and it was caught and reported as "another process is
    // downloading". That is wrong for a session the user just paused: the
    // old loop may still be sitting in a socket read for a moment while a
    // resume starts, and the resume must wait for it rather than fail.
    // This monitor serialises sessions of this process; the file lock
    // still guards against a genuinely different process.
    private val dirSessionLocks = ConcurrentHashMap<String, java.util.concurrent.locks.ReentrantLock>()

    private fun dirSessionLock(dir: File): java.util.concurrent.locks.ReentrantLock =
        dirSessionLocks.getOrPut(dir.absolutePath) { java.util.concurrent.locks.ReentrantLock() }

    private fun acquireDownloadLock(dir: File): FileLock? {
        val key = dir.absolutePath
        val raf = try {
            RandomAccessFile(File(dir, ".download.lock"), "rw")
        } catch (e: Exception) {
            Log.w(TAG, "acquireDownloadLock: cannot open lock file: ${e.message}")
            return null
        }
        return try {
            val l = raf.channel.tryLock()
            if (l == null) {
                raf.close()
                null
            } else {
                downloadLocks[key] = raf
                l
            }
        } catch (e: Exception) {
            Log.w(TAG, "acquireDownloadLock: tryLock failed: ${e.message}")
            try { raf.close() } catch (_: Exception) {}
            null
        }
    }

    private fun releaseDownloadLock(lock: FileLock) {
        try { if (lock.isValid) lock.release() } catch (_: Exception) {}
        // Close and forget every RAF whose channel no longer holds a lock.
        val it = downloadLocks.entries.iterator()
        while (it.hasNext()) {
            val (_, raf) = it.next()
            try {
                val held = raf.channel.tryLock()
                if (held != null) {
                    held.release()
                    raf.close()
                    it.remove()
                }
            } catch (_: Exception) {
                try { raf.close() } catch (_: Exception) {}
                it.remove()
            }
        }
    }

    /**
     * Multi-source racing download.
     *
     * Launches one HttpURLConnection GET per [sources] entry in parallel.
     * The first connection whose response headers indicate success
     * (HTTP 200/206 with positive Content-Length, or 416 with a valid
     * Content-Range matching the local `.tmp`) wins; the others are
     * disconnected immediately. The winner's body is streamed to disk
     * exactly the same way [downloadFile] does it for the single-source
     * path, including resume semantics, MD5 verification, and progress
     * reporting tagged with the winning source label.
     *
     * If every source fails before any of them produces headers, the
     * race surfaces a single combined RuntimeException to the caller.
     *
     * Mirrors iOS opt-r1's MBModelDownloadHelperV2.downloadV2 (race the
     * URLSessionDownloadTask `didReceiveResponse` callbacks). Implementing
     * this on Android uses `HttpURLConnection.responseCode` as the
     * synchronous header gate — it blocks the worker dispatcher thread
     * until the server sends the first byte of the status line, which is
     * the exact moment we want to compare for a winner.
     */
    private suspend fun downloadFileMultiSource(
        context: Context,
        dir: File,
        fileName: String,
        sources: List<FileSource>,
        expectedMd5: String?,
        sink: ProgressSink,
        expectedSha256: String? = null,
        expectedBytes: Long? = null,
    ) {
        require(sources.isNotEmpty()) { "downloadFileMultiSource: empty sources" }

        // Single source -> bypass race plumbing entirely.
        if (sources.size == 1) {
            val (label, url) = sources.first()
            downloadFile(context, dir, fileName, url, label, expectedMd5, sink, expectedSha256, expectedBytes)
            return
        }

        val targetFile = File(dir, fileName)
        val tmpFile = File(dir, "$fileName.tmp")

        // Fast path: same as downloadFile - if target already exists and
        // matches its expectation, treat as done.
        if (targetFile.exists() &&
            (expectedMd5 != null || expectedSha256 != null || expectedBytes != null)
        ) {
            sink.message(context.getString(R.string.download_verifying_existing, fileName))
            if (matchesExpectation(context, targetFile, expectedMd5, expectedSha256, expectedBytes)) {
                sink.fileSkipped(targetFile.length())
                sink.message(context.getString(R.string.download_file_ready, fileName))
                Log.i(TAG, "$fileName already present and matches expectation, skipping download")
                if (tmpFile.exists()) tmpFile.delete()
                return
            }
            Log.w(TAG, "$fileName already present but does not match expectation; re-downloading")
            targetFile.delete()
            if (tmpFile.exists()) tmpFile.delete()
        }

        if (tmpFile.exists() &&
            DownloadCleanupHelper.shouldResetStaleTmpBeforeResume(tmpFile.length(), expectedBytes)
        ) {
            Log.w(TAG, "$fileName: stale .tmp (${tmpFile.length()} > expected $expectedBytes); resetting before resume")
            tmpFile.delete()
        }
        val resumeFrom = if (tmpFile.exists()) tmpFile.length() else 0L
        if (resumeFrom > 0) {
            sink.message(context.getString(R.string.download_resuming, fileName, (resumeFrom / (1024 * 1024)).toInt()))
            Log.i(TAG, "Resuming $fileName from $resumeFrom bytes via ${sources.size}-way race")
        } else {
            sink.message(context.getString(R.string.download_race_fetching, sources.joinToString("+") { it.label }, fileName))
            Log.i(TAG, "Race-downloading $fileName from ${sources.size} sources")
        }

        coroutineScope {
            val winnerSlot = CompletableDeferred<RaceWinner>()
            val failedCount = AtomicInteger(0)
            val saw416Reset = AtomicBoolean(false)
            val totalSources = sources.size
            val openConns = ConcurrentHashMap<Int, HttpURLConnection>()

            val jobs = sources.mapIndexed { idx, src ->
                launch(Dispatchers.IO) {
                    var conn: HttpURLConnection? = null
                    try {
                        conn = (src.url.openConnection() as HttpURLConnection).apply {
                            connectTimeout = 10_000
                            readTimeout = 120_000
                            requestMethod = "GET"
                            instanceFollowRedirects = true
                            setRequestProperty("User-Agent", "MiniCPMV-demo/1.0")
                            if (resumeFrom > 0) {
                                setRequestProperty("Range", "bytes=$resumeFrom-")
                            }
                        }
                        openConns[idx] = conn
                        Log.i(TAG, "race[$idx] ${src.label} -> ${src.url} start")

                        val code = conn.responseCode

                        // 416 == server thinks we already have everything.
                        // Treat as a valid winner with len=-1 so the body
                        // loop short-circuits and just finalises .tmp; otherwise
                        // delete stale/oversized .tmp so retries recover cleanly.
                        if (code == 416) {
                            val totalLen = parseContentRangeTotal(conn.getHeaderField("Content-Range"))
                            when (DownloadCleanupHelper.decideHttp416Action(tmpFile.length(), totalLen, expectedBytes)) {
                                DownloadCleanupHelper.Range416Action.COMPLETE_AS_IS -> {
                                    if (winnerSlot.complete(RaceWinner(idx, src.label, conn!!, 416, -1L))) return@launch
                                    conn.disconnect()
                                    return@launch
                                }
                                DownloadCleanupHelper.Range416Action.RESET_AND_RETRY -> {
                                    val localLen = tmpFile.length()
                                    Log.w(TAG, "race[$idx] ${src.label}: HTTP 416 mismatch (local=$localLen server=$totalLen)")
                                    saw416Reset.set(true)
                                    throw RuntimeException("${src.label}: HTTP 416 mismatch (local=$localLen != server=$totalLen)")
                                }
                            }
                        }

                        if (code !in 200..206) {
                            throw RuntimeException("${src.label}: HTTP $code")
                        }
                        val contentLen = conn.contentLengthLong
                        if (contentLen <= 0L) {
                            // Some mirrors return chunked-encoded responses
                            // without Content-Length. Still acceptable, the
                            // streaming loop just won't show a percentage.
                            Log.w(TAG, "race[$idx] ${src.label}: headers OK but no Content-Length")
                        }
                        Log.i(TAG, "race[$idx] ${src.label} headers OK: code=$code len=$contentLen")

                        if (!winnerSlot.complete(RaceWinner(idx, src.label, conn!!, code, contentLen))) {
                            // Lost the race - drop the connection so the
                            // server-side socket is closed promptly.
                            conn.disconnect()
                        }
                    } catch (e: CancellationException) {
                        conn?.disconnect()
                        throw e
                    } catch (e: Throwable) {
                        try { conn?.disconnect() } catch (_: Throwable) {}
                        val fc = failedCount.incrementAndGet()
                        Log.w(TAG, "race[$idx] ${src.label} failed (${fc}/${totalSources}): ${e.message}")
                        if (fc >= totalSources && !winnerSlot.isCompleted) {
                            winnerSlot.completeExceptionally(
                                RuntimeException("$fileName: all $totalSources sources failed")
                            )
                        }
                    }
                }
            }

            val winner = try {
                winnerSlot.await()
            } catch (e: Throwable) {
                jobs.forEach { it.cancel() }
                openConns.values.forEach { runCatchingNonCancellation { it.disconnect() } }
                if (e !is CancellationException && saw416Reset.get()) {
                    withContext(NonCancellable) {
                        jobs.forEach { it.join() }
                    }
                    Log.w(TAG, "$fileName: all sources failed with HTTP 416 mismatch; resetting stale .tmp")
                    tmpFile.delete()
                }
                throw e
            }
            sink.message(context.getString(R.string.download_race_winner, winner.source, fileName))
            Log.i(TAG, "race winner for $fileName: idx=${winner.index} source=${winner.source} code=${winner.responseCode}")

            // Cancel everyone else first so their sockets stop pulling
            // bytes before we start streaming the winner.
            jobs.forEachIndexed { idx, job ->
                if (idx != winner.index) {
                    openConns[idx]?.disconnect()
                    job.cancel()
                }
            }

            streamWinnerToDisk(context, winner, tmpFile, targetFile, fileName, expectedMd5, resumeFrom, sink, expectedSha256)
        }
    }

    /**
     * Streams a successful [winner] connection body into [tmpFile], then
     * promotes to [targetFile] and verifies MD5. Carries the resume
     * semantics from [downloadFile] (206 -> append, 200 -> truncate, 416
     * -> finalise as-is) so race winners are observationally equivalent
     * to single-source downloads.
     */
    private fun streamWinnerToDisk(
        context: Context,
        winner: RaceWinner,
        tmpFile: File,
        targetFile: File,
        fileName: String,
        expectedMd5: String?,
        resumeFrom: Long,
        sink: ProgressSink,
        expectedSha256: String? = null,
    ) {
        val source = winner.source
        val conn = winner.conn
        try {
            if (winner.responseCode == 416) {
                Log.i(TAG, "$fileName: server reports complete (HTTP 416 via race)")
            } else {
                val acceptedResume = winner.responseCode == HttpURLConnection.HTTP_PARTIAL // 206
                val effectiveStart = if (acceptedResume) resumeFrom else 0L
                val totalSize = if (winner.contentLength > 0) winner.contentLength + effectiveStart else -1L

                if (winner.responseCode == HttpURLConnection.HTTP_OK && resumeFrom > 0) {
                    Log.w(TAG, "$fileName: server returned 200 instead of 206; restarting from 0")
                    if (tmpFile.exists()) tmpFile.delete()
                }
                sink.resuming(effectiveStart)

                conn.inputStream.use { input ->
                    FileOutputStream(tmpFile, acceptedResume && resumeFrom > 0).use { output ->
                        val buffer = ByteArray(64 * 1024)
                        var totalRead = effectiveStart
                        var lastProgressTime = 0L
                        while (true) {
                            sink.checkCancelled()
                            val read = input.read(buffer)
                            if (read == -1) break
                            sink.checkCancelled()
                            output.write(buffer, 0, read)
                            totalRead += read
                            val now = System.currentTimeMillis()
                            if (now - lastProgressTime > 500) {
                                lastProgressTime = now
                                if (totalSize > 0) {
                                    Log.i(TAG, "$fileName: ${totalRead * 100 / totalSize}% ($source)")
                                }
                                sink.overall(totalRead)
                            }
                        }
                        output.flush()
                        try {
                            output.fd.sync()
                        } catch (e: Throwable) {
                            Log.w(TAG, "fsync failed for $fileName (continuing): ${e.message}")
                        }
                    }
                }
            }

            sink.checkCancelled()
            if (targetFile.exists()) targetFile.delete()
            if (!tmpFile.renameTo(targetFile)) {
                tmpFile.copyTo(targetFile, overwrite = true)
                tmpFile.delete()
            }

            verifyOrThrow(context, targetFile, source, expectedMd5, expectedSha256, sink, tmpFile)

            sink.fileFinished(targetFile.length())
            sink.message(context.getString(R.string.download_file_complete, fileName, (targetFile.length() / (1024 * 1024)).toInt()))
            Log.i(TAG, "$fileName saved to ${targetFile.absolutePath} (winner=$source)")
        } catch (e: CancellationException) {
            // Paused while copying: .tmp keeps the bytes, but the session is
            // over - surface an interrupt so the loop stops instead of
            // claiming the file is complete.
            throw DownloadInterruptedException(fileName)
        } finally {
            try { conn.disconnect() } catch (_: Throwable) {}
        }
    }

    // Downloads a single file with HTTP Range-based resume. The on-disk
    // staging file is `<fileName>.tmp`; if it already exists from a prior
    // (interrupted) attempt we re-issue the request with `Range: bytes=N-`
    // so the server only sends the missing tail. The .tmp file is
    // deliberately preserved across cancellations / process death so the
    // user can resume seamlessly the next time `downloadModels` runs.
    //
    // Server response handling:
    //   - 200 OK  : server ignored Range (or .tmp was empty) -> overwrite from 0
    //   - 206 Partial Content : append missing tail to existing .tmp
    //   - 416 Range Not Satisfiable : .tmp is already the full file -> finalize
    private fun downloadFile(
        context: Context,
        dir: File,
        fileName: String,
        url: URL,
        source: String,
        expectedMd5: String?,
        sink: ProgressSink,
        expectedSha256: String? = null,
        expectedBytes: Long? = null,
    ) {
        val targetFile = File(dir, fileName)
        val tmpFile = File(dir, "$fileName.tmp")

        // Fast path: if the file is already on disk and matches its
        // expectation (hash preferred, size otherwise), skip re-downloading.
        // Saves 500MB-1GB on app reinstall / dev iteration, and prevents a
        // partial re-download from re-fetching files that are already
        // complete (e.g. Qwen3-VL has no pinned hash, only a size).
        if (targetFile.exists() &&
            (expectedMd5 != null || expectedSha256 != null || expectedBytes != null)
        ) {
            sink.message(context.getString(R.string.download_verifying_existing_src, source, fileName))
            if (matchesExpectation(context, targetFile, expectedMd5, expectedSha256, expectedBytes)) {
                sink.fileSkipped(targetFile.length())
                sink.message(context.getString(R.string.download_file_ready, fileName))
                Log.i(TAG, "$fileName already present and matches expectation, skipping download")
                // Stale .tmp from an even older interrupted attempt - drop it.
                if (tmpFile.exists()) tmpFile.delete()
                return
            }
            Log.w(TAG, "$fileName already present but does not match expectation; re-downloading")
            targetFile.delete()
            // The cached .tmp (if any) belonged to a previous, mismatching
            // version; better to start clean.
            if (tmpFile.exists()) tmpFile.delete()
        }

        if (tmpFile.exists() &&
            DownloadCleanupHelper.shouldResetStaleTmpBeforeResume(tmpFile.length(), expectedBytes)
        ) {
            Log.w(TAG, "$fileName: stale .tmp (${tmpFile.length()} > expected $expectedBytes); resetting before resume")
            tmpFile.delete()
        }
        val resumeFrom = if (tmpFile.exists()) tmpFile.length() else 0L
        Log.i(TAG, "$fileName: start, tmpExists=${tmpFile.exists()} resumeFrom=$resumeFrom targetExists=${targetFile.exists()}")
        if (resumeFrom > 0) {
            val mb = resumeFrom / (1024 * 1024)
            sink.message(context.getString(R.string.download_resuming_src, source, fileName, mb.toInt()))
            Log.i(TAG, "Resuming $fileName from $resumeFrom bytes ($source: $url)")
        } else {
            sink.message(context.getString(R.string.download_fetching_file, source, fileName))
            Log.i(TAG, "Downloading $fileName from $source: $url")
        }

        val conn = (url.openConnection() as HttpURLConnection).apply {
            connectTimeout = 10000
            readTimeout = 120000
            requestMethod = "GET"
            instanceFollowRedirects = true
            setRequestProperty("User-Agent", "MiniCPMV-demo/1.0")
            if (resumeFrom > 0) {
                setRequestProperty("Range", "bytes=$resumeFrom-")
            }
        }

        try {
            val responseCode = conn.responseCode

            // 416: server thinks we already have everything. Verify size
            // matches Content-Range total before treating .tmp as complete.
            if (responseCode == 416 /* RANGE_NOT_SATISFIABLE */) {
                val totalLen = parseContentRangeTotal(conn.getHeaderField("Content-Range"))
                if (DownloadCleanupHelper.decideHttp416Action(tmpFile.length(), totalLen, expectedBytes) ==
                    DownloadCleanupHelper.Range416Action.COMPLETE_AS_IS
                ) {
                    Log.i(TAG, "$fileName: server reports complete (HTTP 416, size=$totalLen)")
                } else {
                    // .tmp is somehow larger than server's file (different
                    // mirror? truncated download earlier?). Reset.
                    Log.w(TAG, "$fileName: HTTP 416 but local size ${tmpFile.length()} != server $totalLen; restarting")
                    tmpFile.delete()
                    throw RuntimeException(context.getString(R.string.download_416_mismatch, source))
                }
            } else {
                val acceptedResume = responseCode == HttpURLConnection.HTTP_PARTIAL // 206
                val isOk = responseCode == HttpURLConnection.HTTP_OK // 200
                if (!acceptedResume && !isOk) {
                    throw RuntimeException("$source returned $responseCode for $fileName")
                }

                // 200 means the server didn't honor Range - either we asked
                // for bytes=0- (then 200/206 are equivalent), or the server
                // doesn't support ranges. Either way, restart from 0.
                if (isOk && resumeFrom > 0) {
                    Log.w(TAG, "$fileName: server returned 200 instead of 206; restarting from 0")
                    if (tmpFile.exists()) tmpFile.delete()
                }

                val effectiveStart = if (acceptedResume) resumeFrom else 0L
                sink.resuming(effectiveStart)
                val remaining = conn.contentLengthLong // -1 if unknown
                val totalSize = if (remaining > 0) remaining + effectiveStart else -1L

                conn.inputStream.use { input ->
                    // append=true only when we actually got 206 and are
                    // continuing the existing .tmp; otherwise truncate.
                    FileOutputStream(tmpFile, acceptedResume && resumeFrom > 0).use { output ->
                        val buffer = ByteArray(64 * 1024)
                        var totalRead = effectiveStart
                        var lastProgressTime = 0L

                        while (true) {
                            sink.checkCancelled()
                            val read = input.read(buffer)
                            if (read == -1) break
                            sink.checkCancelled()
                            output.write(buffer, 0, read)
                            totalRead += read

                            val now = System.currentTimeMillis()
                            if (now - lastProgressTime > 500) {
                                lastProgressTime = now
                                if (totalSize > 0) {
                                    Log.i(TAG, "$fileName: ${totalRead * 100 / totalSize}%")
                                }
                                sink.overall(totalRead)
                            }
                        }
                        output.flush()
                        // fd.sync() ensures bytes hit the storage device
                        // before we trust the .tmp size for the next
                        // resume attempt. It's cheap relative to a 1GB
                        // download but, on some Android devices/FS
                        // combinations, can throw SyncFailedException -
                        // wrap it so a fsync hiccup doesn't fail an
                        // otherwise-fine download.
                        try {
                            output.fd.sync()
                        } catch (e: Throwable) {
                            Log.w(TAG, "fsync failed for $fileName (continuing): ${e.message}")
                        }
                    }
                }
            }

            // Promote .tmp -> final. Be defensive: another process, an OS
            // cleanup, or a 200-restart may have removed the .tmp between
            // the write and here. Never let a missing .tmp throw
            // NoSuchFileException - fall back to an already-complete target
            // if one exists, else fail with a clear message.
            sink.checkCancelled()
            if (targetFile.exists()) targetFile.delete()
            if (tmpFile.exists()) {
                if (!tmpFile.renameTo(targetFile)) {
                    tmpFile.copyTo(targetFile, overwrite = true)
                    tmpFile.delete()
                }
            } else if (!targetFile.exists()) {
                // Neither .tmp nor final is present. If the server told us
                // this was already complete (416) we cannot recover here;
                // otherwise it's a genuine failure.
                Log.e(TAG, "$fileName: .tmp vanished before finalize (and no final file)")
                throw java.io.IOException("$fileName: temporary file disappeared before it could be finalized; will retry from scratch")
            } else {
                Log.w(TAG, "$fileName: .tmp missing but final file already present; using it")
            }

            verifyOrThrow(context, targetFile, source, expectedMd5, expectedSha256, sink, tmpFile)

            sink.fileFinished(targetFile.length())
            sink.message(context.getString(R.string.download_file_complete, fileName, (targetFile.length() / (1024 * 1024)).toInt()))
            Log.i(TAG, "$fileName saved to ${targetFile.absolutePath}")
        } catch (e: CancellationException) {
            // Paused mid-file: keep the `.tmp` for a Range resume, but end
            // this session so the loop cannot promote a truncated file or
            // move on to the next one.
            throw DownloadInterruptedException(fileName)
        } finally {
            conn.disconnect()
            // Note: we deliberately do NOT delete tmpFile in catch-all -
            // a transient network error / process kill should leave the
            // partial bytes on disk so the next call can resume.
        }
    }

    // Parse the "*/<total>" suffix out of a Content-Range header.
    // Returns null if header is missing or malformed.
    private fun parseContentRangeTotal(header: String?): Long? {
        if (header.isNullOrEmpty()) return null
        val slash = header.lastIndexOf('/')
        if (slash < 0 || slash == header.length - 1) return null
        return header.substring(slash + 1).trim().toLongOrNull()
    }

    // Whether [file] matches the first non-null expectation. Callers only
    // invoke this with at least one expectation set. Hash beats size:
    // SHA-256 > MD5 > exact byte length.
    private fun matchesExpectation(
        context: Context,
        file: File,
        expectedMd5: String?,
        expectedSha256: String?,
        expectedBytes: Long?,
    ): Boolean = when {
        expectedSha256 != null -> {
            val actual = ModelStorage.computeDigest(file, "SHA-256")
            val ok = actual.equals(expectedSha256, ignoreCase = true)
            if (ok) ModelStorage.recordVerifiedSha256(context, file, actual)
            ok
        }
        expectedMd5 != null -> ModelStorage.computeMd5(file).equals(expectedMd5, ignoreCase = true)
        expectedBytes != null -> file.length() == expectedBytes
        else -> true
    }

    // Verifies [file] against whichever hash is pinned (SHA-256 preferred,
    // MD5 fallback). Deletes the file and throws on mismatch. A no-op when
    // neither hash is set.
    private fun verifyOrThrow(
        context: Context,
        file: File,
        source: String,
        expectedMd5: String?,
        expectedSha256: String?,
        sink: ProgressSink,
        tmpFile: File? = null,
    ) {
        when {
            expectedSha256 != null -> {
                sink.message(context.getString(R.string.download_verifying_sha256, source, file.name))
                val actual = ModelStorage.computeDigest(file, "SHA-256")
                if (!actual.equals(expectedSha256, ignoreCase = true)) {
                    Log.e(TAG, "${file.name} SHA-256 mismatch: expected $expectedSha256, got $actual")
                    file.delete()
                    tmpFile?.let { if (it.exists()) it.delete() }
                    throw RuntimeException(
                        context.getString(R.string.download_sha256_failed, file.name, expectedSha256, actual)
                    )
                }
                ModelStorage.recordVerifiedSha256(context, file, actual)
                Log.i(TAG, "${file.name} SHA-256 OK ($actual)")
            }
            expectedMd5 != null -> {
                sink.message(context.getString(R.string.download_verifying_md5, source, file.name))
                val actual = ModelStorage.computeMd5(file)
                if (!actual.equals(expectedMd5, ignoreCase = true)) {
                    Log.e(TAG, "${file.name} MD5 mismatch: expected $expectedMd5, got $actual")
                    file.delete()
                    tmpFile?.let { if (it.exists()) it.delete() }
                    throw RuntimeException(
                        context.getString(R.string.download_md5_failed, file.name, expectedMd5, actual)
                    )
                }
                Log.i(TAG, "${file.name} MD5 OK ($actual)")
            }
        }
    }

    // Fetches a checksum manifest across configured remote repos (with
    // failover) and downloads every entry into the model directory via
    // multi-source racing, verifying each SHA-256. Used for multi-file
    // bundles (see [ModelInfo.bundleManifestFile]).
    private suspend fun downloadBundle(
        context: Context,
        dir: File,
        model: ModelInfo,
        manifestName: String,
        preferGlobalMirrors: Boolean,
        sink: ProgressSink,
        deferManifestPath: String? = null,
        clearLegacyManifest: Boolean = false,
    ) {
        val manifestSources = ModelDownloadMirrors.buildModelFileSources(
            model = model,
            relativePath = manifestName,
            preferGlobal = preferGlobalMirrors,
        )
        if (manifestSources.isEmpty()) {
            throw RuntimeException("Model ${model.id} has no remote repo for bundle manifest $manifestName")
        }
        val (winningSource, rawEntries) = ModelDownloadMirrors.fetchWithFailover(
            sources = manifestSources,
            fetcher = { source ->
                sink.checkCancelled()
                if (stopRequested(model.id)) throw DownloadStoppedException(model.id)
                Log.i(TAG, "Fetching bundle manifest [${source.label}]: ${source.url}")
                fetchChecksumManifest(URL(source.url))
            },
            onMirrorFailure = { source, err ->
                Log.w(TAG, "Bundle manifest mirror ${source.label} failed (${err.javaClass.simpleName}): ${err.message}")
            },
        )
        Log.i(TAG, "Loaded bundle manifest (${rawEntries.size} entries) from ${winningSource.label}")
        // Always commit `<expertsDir>/manifest.json` last so a paused
        // mid-update download never leaves a mixed expert directory marked
        // ready. Delete the legacy manifest only after the remote manifest
        // fetch succeeded, so an offline Update tap preserves a runnable
        // legacy bundle.
        val entries = if (deferManifestPath != null) {
            rawEntries.filterNot { it.second == deferManifestPath } +
                rawEntries.filter { it.second == deferManifestPath }
        } else {
            rawEntries
        }
        if (clearLegacyManifest && deferManifestPath != null) {
            val oldManifest = File(dir, deferManifestPath)
            if (oldManifest.exists() && oldManifest.delete()) {
                ModelStorage.invalidateDigestCacheUnder(context, oldManifest)
                Log.i(TAG, "Cleared legacy $deferManifestPath before in-place bundle update")
            }
        }
        sink.message(context.getString(R.string.download_bundle_start, entries.size, manifestName))
        entries.forEachIndexed { index, (sha256, relativePath) ->
            sink.checkCancelled()
            if (stopRequested(model.id)) throw DownloadStoppedException(model.id)
            val target = File(dir, relativePath)
            require(target.canonicalPath.startsWith(dir.canonicalPath + File.separator)) {
                "Invalid bundle path: $relativePath"
            }
            target.parentFile?.let { if (!it.exists()) it.mkdirs() }
            val entrySources = ModelDownloadMirrors.buildModelFileSources(
                model = model,
                relativePath = relativePath,
                preferGlobal = preferGlobalMirrors,
            ).map { FileSource(it.label, URL(it.url)) }
            if (entrySources.isEmpty()) {
                throw RuntimeException("Invalid or unresolvable bundle entry path: $relativePath")
            }
            sink.message(context.getString(R.string.download_bundle_progress, index + 1, entries.size, relativePath))
            downloadFileMultiSource(
                context,
                target.parentFile ?: dir,
                target.name,
                entrySources,
                null,
                sink,
                sha256,
            )
        }
    }

    // Fetches and parses a `sha256  <path>` checksum manifest. Blank lines
    // are skipped; the hash field must be 64 hex chars so a path containing
    // spaces is preserved. Returns (lowercased-hash, path) pairs.
    private fun fetchChecksumManifest(url: URL): List<Pair<String, String>> {
        val conn = (url.openConnection() as HttpURLConnection).apply {
            connectTimeout = 10_000
            readTimeout = 30_000
            requestMethod = "GET"
            instanceFollowRedirects = true
            setRequestProperty("User-Agent", "MiniCPMV-demo/1.0")
        }
        try {
            val code = conn.responseCode
            if (code != HttpURLConnection.HTTP_OK) {
                throw RuntimeException("Checksum manifest HTTP $code: $url")
            }
            val entries = mutableListOf<Pair<String, String>>()
            conn.inputStream.bufferedReader().useLines { lines ->
                lines.forEach { raw ->
                    val line = raw.trim()
                    if (line.isEmpty()) return@forEach
                    val parts = line.split(Regex("""\s+"""), limit = 2)
                    require(parts.size == 2 && parts[0].matches(Regex("[0-9a-fA-F]{64}"))) {
                        "Invalid checksum manifest entry"
                    }
                    val relativePath = parts[1].removePrefix("*")
                    require(relativePath.isNotBlank() && !File(relativePath).isAbsolute) {
                        "Invalid bundle path: $relativePath"
                    }
                    entries.add(parts[0].lowercase() to relativePath)
                }
            }
            return entries
        } finally {
            conn.disconnect()
        }
    }
}
