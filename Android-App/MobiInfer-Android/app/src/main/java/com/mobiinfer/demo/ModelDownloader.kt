package com.mobiinfer.demo

import android.content.Context
import android.system.ErrnoException
import android.system.Os
import android.system.OsConstants
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.Closeable
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.nio.channels.FileLock
import java.util.TimeZone
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.coroutines.coroutineContext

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
        private var grandTotal: Long,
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

        /** Emit an informational message at the current overall offset. */
        fun message(text: String) = emit(LlamaEngine.Companion.DownloadProgress(text, completedBytes, grandTotal))

        fun verifying(text: String, verifiedBytes: Long, localBytes: Long) {
            emit(LlamaEngine.Companion.DownloadProgress(text, verifiedBytes, localBytes))
        }

        fun startRemainingDownload(remainingBytes: Long) {
            grandTotal = remainingBytes.coerceAtLeast(0L)
            completedBytes = 0L
            lastSampleTime = 0L
            lastSampleBytes = 0L
            smoothedBytesPerSec = 0.0
            overall(0L)
        }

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
        beforeInstall: suspend () -> Unit = {},
        onProgress: (LlamaEngine.Companion.DownloadProgress) -> Unit,
    ) = withContext(Dispatchers.IO) {
        require(!model.isLocal) { "Local models have no download source" }
        if (model.retired) {
            throw IllegalStateException("Retired model '${model.id}' cannot be downloaded")
        }
        try {
            downloadModelsInner(context, model, beforeInstall, onProgress)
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
        beforeInstall: suspend () -> Unit,
        onProgress: (LlamaEngine.Companion.DownloadProgress) -> Unit,
    ) = withModelLock(context, model) { transaction ->
        ModelStorage.ensureDigestCacheLoaded(context)
        recoverSharedPublication(context, model, transaction)
        val sink = ProgressSink(
            context, model.downloadBytes(0L),
            coroutineContext[Job], onProgress,
        )
        transaction.prepare(sink::checkCancelled)
        val dir = transaction.payload
        sink.checkCancelled()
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
            val manifestRelativePath = model.expertsDirectory?.let { "$it/manifest.json" }
            downloadBundle(
                context, dir, model, bundleManifest, preferGlobalMirrors, sink,
                deferManifestPath = manifestRelativePath,
            )
            commitDownload(context, model, transaction, sink, beforeInstall)
            return@withModelLock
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
                    )
                }.map { FileSource(it.label, URL(it.url)) }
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
            stageSharedFile(context, model, transaction, file.name, file.sources, file.bytes, sink)
        }
        commitDownload(context, model, transaction, sink, beforeInstall)
    }

    private suspend fun stageSharedFile(
        context: Context,
        model: ModelInfo,
        transaction: ModelDownloadTransaction,
        name: String,
        sources: List<FileSource>,
        expectedBytes: Long?,
        sink: ProgressSink,
    ) {
        val size = expectedBytes ?: ModelStorage.expectedExtraFileBytes(name)
        val stage = File(transaction.shared, name)
        mkdirs(stage.parentFile!!)
        val readyBytes = withSharedLock(context, name) {
            val installed = ModelStorage.extraFilePath(context, name)
            val legacy = File(transaction.payload, name)
            if (ModelStorage.isCompleteExtraFile(installed, size)) {
                if (ModelStorage.isCompleteExtraFile(legacy, size)) removeFile(legacy)
                // Recheck under the shared lock at commit in case another model removes it.
                return@withSharedLock installed.length()
            }
            if (!stage.exists() && ModelStorage.isCompleteExtraFile(legacy, size)) {
                moveFile(legacy, stage)
            }
            if (ModelStorage.isCompleteExtraFile(stage, size)) {
                // Older installs kept a private duplicate. Leave it in the installed
                // model until the complete package is committed.
                if (ModelStorage.isCompleteExtraFile(legacy, size)) removeFile(legacy)
                stage.length()
            } else {
                val temp = File(transaction.shared, "$name.tmp")
                val oldTemp = File(installed.path + ".tmp")
                if (!temp.exists() && oldTemp.exists() &&
                    ModelPrefsStore.getSharedExtraTmpOwner(context, name) == model.id
                ) {
                    moveFile(oldTemp, temp)
                    ModelPrefsStore.clearSharedExtraTmpOwner(context, name, expectedModelId = model.id)
                }
                null
            }
        }
        if (readyBytes != null) {
            sink.fileSkipped(readyBytes)
            sink.message(context.getString(R.string.download_file_ready, name))
        } else {
            check(sources.isNotEmpty()) { "Model ${model.id} has extraFile $name but no valid remote repo" }
            downloadFileMultiSource(context, transaction.shared, name, sources, null, sink, expectedBytes = size)
        }
    }

    private fun transaction(context: Context, model: ModelInfo): ModelDownloadTransaction {
        require(!model.isLocal) { "Local models have no download transaction" }
        val modelRoot = File(ModelStorage.modelDir(context))
        val installed = File(modelRoot, model.effectiveDirName)
        var remainingCopyBudget: Long? = null
        return ModelDownloadTransaction(
            installed = installed,
            root = File(modelRoot, "downloads/${model.effectiveDirName}"),
            move = ::moveFile,
            retain = { from, to, checkCancelled ->
                if (!tryLink(from, to)) {
                    // The filesystem may reject links for an individual file even if the
                    // preflight probe worked. Recheck under the lock before writing data.
                    val needed = remainingCopyBudget ?: StoragePreflight.checkModelDownloadSpace(
                        context, model, assumeCopy = true,
                    ).remainingDownloadBytes
                    val required = maxOf(needed, from.length())
                    val available = StoragePreflight.readAvailableBytes(modelRoot)
                    if (!StoragePreflight.decideDownloadSpace(required, available).hasEnoughSpace) {
                        throw IOException("Not enough space for package update")
                    }
                    ModelDownloadTransaction.copyForDownload(from, to, ::moveFile, checkCancelled)
                    remainingCopyBudget = required - from.length()
                }
            },
            fileIdentity = ::fileIdentity,
        )
    }

    internal fun installedDirectory(context: Context, model: ModelInfo): File {
        val transaction = transaction(context, model)
        if (transaction.visibleInstall == transaction.installed) return transaction.installed

        // Restore the canonical path before new inference handles can retain a backup
        // path. A reader that overlaps the live swap must not interfere with its writer.
        val lockFile = modelLockFile(context, model)
        val mutex = sessionLock(lockFile)
        if (!mutex.tryLock()) return transaction.visibleInstall
        try {
            acquireDownloadLock(lockFile)?.use {
                try {
                    transaction.restoreMissingInstall()
                } catch (error: IOException) {
                    Log.w(TAG, "Could not restore installed path for ${model.id}", error)
                }
            }
        } finally {
            mutex.unlock()
        }
        return transaction.visibleInstall
    }

    internal fun pendingCopyBytes(context: Context, model: ModelInfo, assumeCopy: Boolean): Long {
        val bytes = transaction(context, model).pendingCopyBytes()
        if (bytes == 0L || assumeCopy) return bytes
        // Android shared storage can reject hard links even on the same volume.
        val dir = File(ModelStorage.modelDir(context))
        return try {
            val probe = File.createTempFile(".link-probe", null, dir)
            try {
                val link = File(probe.path + ".link")
                if (tryLink(probe, link)) {
                    link.delete()
                    0L
                } else bytes
            } finally {
                probe.delete()
            }
        } catch (_: IOException) {
            bytes
        }
    }

    internal fun hasStagedDownload(context: Context, model: ModelInfo): Boolean =
        transaction(context, model).hasPendingFiles

    internal fun hasRetainedCopies(context: Context, model: ModelInfo): Boolean =
        transaction(context, model).retainedCopyBytes() > 0L

    internal fun stagedBytes(
        context: Context,
        model: ModelInfo,
        includePayload: (File) -> Boolean = { true },
    ): Long = transaction(context, model).stagedBytes(ModelStorage.sharedExtraDir(context), includePayload)

    internal suspend fun discardDownload(context: Context, model: ModelInfo): Boolean =
        withModelLock(context, model) { transaction ->
            recoverSharedPublication(context, model, transaction)
            withSharedFilesLocked(context, model) {
                var reclaimedBytes = transaction.stagedBytes(ModelStorage.sharedExtraDir(context)) +
                    transaction.retainedCopyBytes()
                for (name in model.extraFiles) {
                    if (ModelPrefsStore.getSharedExtraTmpOwner(context, name) != model.id) continue
                    val target = ModelStorage.extraFilePath(context, name)
                    reclaimedBytes += removeFile(File(target.path + ".tmp"))
                    reclaimedBytes += removeFile(File(target.path + ".part"))
                    ModelPrefsStore.clearSharedExtraTmpOwner(context, name, expectedModelId = model.id)
                }
                reclaimedBytes += transaction.discard()
                ModelStorage.invalidateDigestCacheUnder(context, transaction.payload)
                reclaimedBytes > 0L
            }
        }

    internal fun cleanLegacyDownloadResidue(
        modelsRoot: File,
        dirName: String,
    ): DownloadCleanupHelper.CleanupResult.Cleaned? {
        val lockFile = modelLockFile(modelsRoot, dirName)
        val mutex = sessionLock(lockFile)
        if (!mutex.tryLock()) return null
        try {
            val lockDir = lockFile.parentFile!!
            if (!lockDir.isDirectory && !lockDir.mkdirs()) return null
            return acquireDownloadLock(lockFile)?.use {
                DownloadCleanupHelper.findLegacyModelResidue(modelsRoot, dirName)?.delete()
            }
        } finally {
            mutex.unlock()
        }
    }

    private suspend fun <T> withModelLock(
        context: Context,
        model: ModelInfo,
        block: suspend (ModelDownloadTransaction) -> T,
    ): T = withContext(Dispatchers.IO) {
        val lockFile = modelLockFile(context, model)
        mkdirs(lockFile.parentFile!!)
        sessionLock(lockFile).withLock {
            val lock = acquireDownloadLock(lockFile)
                ?: throw AppErrorException(AppError.DownloadLockedByOtherProcess)
            lock.use { block(transaction(context, model)) }
        }
    }

    private fun modelLockFile(context: Context, model: ModelInfo): File =
        modelLockFile(File(ModelStorage.modelDir(context)), model.effectiveDirName)

    private fun modelLockFile(modelsRoot: File, dirName: String): File =
        File(modelsRoot, "downloads/.$dirName.lock")

    internal suspend fun <T> withSharedLock(context: Context, name: String, block: suspend () -> T): T {
        val lockFile = File(ModelStorage.sharedExtraDir(context), ".$name.download.lock")
        sessionLock(lockFile).withLock {
            val lock = acquireDownloadLock(lockFile)
                ?: throw AppErrorException(AppError.DownloadLockedByOtherProcess)
            lock.use { return block() }
        }
    }

    private suspend fun <T> withSharedFilesLocked(
        context: Context,
        model: ModelInfo,
        block: () -> T,
    ): T {
        val names = model.extraFiles.distinct().sorted()
        suspend fun lockAt(index: Int): T {
            if (index == names.size) return block()
            val name = names[index]
            return withSharedLock(context, name) {
                ModelStorage.markLiveSharedDownload(name, model.id)
                try {
                    lockAt(index + 1)
                } finally {
                    ModelStorage.unmarkLiveSharedDownload(name, model.id)
                }
            }
        }
        return lockAt(0)
    }

    private suspend fun commitDownload(
        context: Context,
        model: ModelInfo,
        transaction: ModelDownloadTransaction,
        sink: ProgressSink,
        beforeInstall: suspend () -> Unit,
    ) {
        sink.checkCancelled()
        if (stopRequested(model.id)) throw DownloadStoppedException(model.id)
        if (!ModelStorage.modelsExistInDir(transaction.payload, model)) {
            throw IOException("Downloaded package is missing required files: ${model.id}")
        }
        beforeInstall()
        withContext(NonCancellable) {
            withSharedFilesLocked(context, model) {
                try {
                    publishSharedFiles(context, model, transaction)
                    transaction.install()
                } catch (failure: IOException) {
                    try {
                        rollbackSharedPublication(context, model, transaction)
                    } catch (rollback: IOException) {
                        failure.addSuppressed(rollback)
                    }
                    throw failure
                }
                model.extraFiles.forEach { ModelPrefsStore.claimExtraFile(context, model, it) }
                ModelStorage.publishStagedSha256(transaction.payload, transaction.installed)
                transaction.finish()
            }
            sink.message(context.getString(R.string.download_all_complete))
        }
    }

    private fun publishSharedFiles(context: Context, model: ModelInfo, transaction: ModelDownloadTransaction) {
        for (name in model.extraFiles) {
            val size = model.extraFileBytes[name] ?: ModelStorage.expectedExtraFileBytes(name)
            val target = ModelStorage.extraFilePath(context, name)
            if (ModelStorage.isCompleteExtraFile(target, size)) continue
            val stage = File(transaction.shared, name)
            if (!ModelStorage.isCompleteExtraFile(stage, size)) throw IOException("Missing staged accessory: $name")
            val legacyPart = File(target.path + ".part")
            if (legacyPart.exists()) {
                if (ModelPrefsStore.getSharedExtraTmpOwner(context, name) != model.id) {
                    throw IOException("Another task owns the partial accessory: $name")
                }
                removeFile(legacyPart)
            }
            transaction.publishSharedFile(name, target)
        }
    }

    private suspend fun recoverSharedPublication(
        context: Context,
        model: ModelInfo,
        transaction: ModelDownloadTransaction,
    ) {
        if (!transaction.hasSharedPublication) return
        withSharedFilesLocked(context, model) {
            if (transaction.payload.exists()) {
                rollbackSharedPublication(context, model, transaction)
            } else {
                // The directory swap was committed before the process died.
                // Preserve its shared files and complete the owner bookkeeping.
                for (name in model.extraFiles) {
                    if (ModelStorage.hasExtraFile(context, name, model.extraFileBytes[name])) {
                        ModelPrefsStore.claimExtraFile(context, model, name)
                    }
                }
                transaction.finish()
            }
        }
    }

    private fun rollbackSharedPublication(context: Context, model: ModelInfo, transaction: ModelDownloadTransaction) {
        for (name in model.extraFiles) {
            val target = ModelStorage.extraFilePath(context, name)
            val claimedByAnotherModel = ModelPrefsStore.extraOwners(context, name).any { it != model.id }
            transaction.rollbackSharedFile(name, target, keepPublished = claimedByAnotherModel)
        }
    }

    private fun moveFile(from: File, to: File) {
        try {
            Os.rename(from.absolutePath, to.absolutePath)
        } catch (error: ErrnoException) {
            throw IOException("Could not move $from to $to", error)
        }
    }

    private fun tryLink(from: File, to: File): Boolean {
        try {
            Os.link(from.absolutePath, to.absolutePath)
            return true
        } catch (error: ErrnoException) {
            when (error.errno) {
                OsConstants.EACCES, OsConstants.EPERM, OsConstants.EXDEV,
                OsConstants.EOPNOTSUPP, OsConstants.ENOSYS, OsConstants.EMLINK -> return false
                else -> throw IOException("Could not retain $from for download", error)
            }
        }
    }

    private fun fileIdentity(file: File): String? = try {
        val stat = Os.stat(file.absolutePath)
        "${stat.st_dev}:${stat.st_ino}:${stat.st_size}:${stat.st_mtime}"
    } catch (_: ErrnoException) {
        null
    }

    private fun mkdirs(dir: File) {
        if (!dir.isDirectory && !dir.mkdirs() && !dir.isDirectory) throw IOException("Could not create $dir")
    }

    private fun removeFile(file: File): Long {
        val bytes = file.length()
        if (file.exists() && !file.delete() && file.exists()) throw IOException("Could not delete $file")
        return bytes
    }

    // A paused coroutine can be suspended on one IO thread and finish on
    // another. Retain one mutex per catalog path so a new session always
    // waits for the previous writer before attempting the cross-process lock.
    private val sessionLocks = ConcurrentHashMap<String, Mutex>()

    private fun sessionLock(lockFile: File): Mutex =
        sessionLocks.getOrPut(lockFile.absolutePath) { Mutex() }

    private class DownloadLock(
        private val file: RandomAccessFile,
        private val lock: FileLock,
    ) : Closeable {
        override fun close() {
            try { lock.release() } catch (_: Exception) {}
            try { file.close() } catch (_: Exception) {}
        }
    }

    private fun acquireDownloadLock(lockFile: File): DownloadLock? {
        val raf = try {
            RandomAccessFile(lockFile, "rw")
        } catch (e: Exception) {
            Log.w(TAG, "acquireDownloadLock: cannot open lock file: ${e.message}")
            return null
        }
        return try {
            val lock = raf.channel.tryLock()
            if (lock == null) {
                raf.close()
                null
            } else {
                DownloadLock(raf, lock)
            }
        } catch (e: Exception) {
            Log.w(TAG, "acquireDownloadLock: tryLock failed: ${e.message}")
            try { raf.close() } catch (_: Exception) {}
            null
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
            if (matchesExpectation(targetFile, expectedMd5, expectedSha256, expectedBytes)) {
                sink.fileSkipped(targetFile.length())
                sink.message(context.getString(R.string.download_file_ready, fileName))
                Log.i(TAG, "$fileName already present and matches expectation, skipping download")
                if (tmpFile.exists()) tmpFile.delete()
                return
            }
            Log.w(TAG, "$fileName already present but does not match expectation; re-downloading")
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

            streamWinnerToDisk(
                context, winner, tmpFile, targetFile, fileName, expectedMd5, resumeFrom, sink,
                expectedSha256, expectedBytes,
            )
        }
    }

    /**
     * Streams a successful [winner] connection body into [tmpFile], then
     * verifies it and promotes it to [targetFile]. Carries the resume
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
        expectedSha256: String?,
        expectedBytes: Long?,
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

            promoteVerifiedDownload(
                context, tmpFile, targetFile, source, expectedMd5, expectedSha256, expectedBytes, sink,
            )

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
        expectedSha256: String?,
        expectedBytes: Long?,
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
            if (matchesExpectation(targetFile, expectedMd5, expectedSha256, expectedBytes)) {
                sink.fileSkipped(targetFile.length())
                sink.message(context.getString(R.string.download_file_ready, fileName))
                Log.i(TAG, "$fileName already present and matches expectation, skipping download")
                // Stale .tmp from an even older interrupted attempt - drop it.
                if (tmpFile.exists()) tmpFile.delete()
                return
            }
            Log.w(TAG, "$fileName already present but does not match expectation; re-downloading")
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

            promoteVerifiedDownload(
                context, tmpFile, targetFile, source, expectedMd5, expectedSha256, expectedBytes, sink,
            )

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
        file: File,
        expectedMd5: String?,
        expectedSha256: String?,
        expectedBytes: Long?,
    ): Boolean = when {
        expectedSha256 != null -> ModelStorage.cachedSha256(file)?.equals(expectedSha256, ignoreCase = true) == true
        expectedMd5 != null -> ModelStorage.computeMd5(file).equals(expectedMd5, ignoreCase = true)
        expectedBytes != null -> file.length() == expectedBytes
        else -> true
    }

    private fun promoteVerifiedDownload(
        context: Context,
        tmpFile: File,
        targetFile: File,
        source: String,
        expectedMd5: String?,
        expectedSha256: String?,
        expectedBytes: Long?,
        sink: ProgressSink,
    ) {
        sink.checkCancelled()
        val name = targetFile.name
        if (!tmpFile.isFile) {
            throw IOException("$name: temporary download disappeared before it could be installed")
        }
        when {
            expectedSha256 != null -> {
                sink.message(context.getString(R.string.download_verifying_sha256, source, name))
                val actual = ModelStorage.computeDigest(tmpFile, "SHA-256")
                if (!actual.equals(expectedSha256, ignoreCase = true)) {
                    Log.e(TAG, "$name SHA-256 mismatch: expected $expectedSha256, got $actual")
                    tmpFile.delete()
                    throw RuntimeException(
                        context.getString(R.string.download_sha256_failed, name, expectedSha256, actual)
                    )
                }
            }
            expectedMd5 != null -> {
                sink.message(context.getString(R.string.download_verifying_md5, source, name))
                val actual = ModelStorage.computeMd5(tmpFile)
                if (!actual.equals(expectedMd5, ignoreCase = true)) {
                    Log.e(TAG, "$name MD5 mismatch: expected $expectedMd5, got $actual")
                    tmpFile.delete()
                    throw RuntimeException(
                        context.getString(R.string.download_md5_failed, name, expectedMd5, actual)
                    )
                }
            }
            expectedBytes != null && expectedBytes > 0 && tmpFile.length() != expectedBytes -> {
                val actual = tmpFile.length()
                // Keep a shorter partial response eligible for Range resume.
                if (actual > expectedBytes) tmpFile.delete()
                throw IOException("$name: downloaded $actual bytes, expected $expectedBytes")
            }
        }

        sink.checkCancelled()
        // Both paths are in the same directory. A failed replacement preserves
        // the verified temporary file and the previous installation.
        try {
            Os.rename(tmpFile.absolutePath, targetFile.absolutePath)
        } catch (error: ErrnoException) {
            throw IOException("Could not install downloaded $name", error)
        }
        if (expectedSha256 != null) {
            ModelStorage.recordVerifiedSha256(context, targetFile, expectedSha256.lowercase())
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
        // Stage the expert manifest after its payload files. The live package is untouched.
        val supplementalDraft = model.supplementalDraftSha256?.let {
            it to requireNotNull(model.draftFileName)
        }
        val orderedEntries = rawEntries.filterNot { it.second == deferManifestPath } +
            rawEntries.filter { it.second == deferManifestPath } + listOfNotNull(supplementalDraft)
        val canonicalRoot = dir.canonicalPath + File.separator
        // Match the final checksum of the sequential download when a
        // manifest repeats a path or the catalog pins a supplemental draft.
        val entries = orderedEntries.asReversed()
            .map { (sha256, relativePath) ->
                val target = File(dir, relativePath).canonicalFile
                require(target.path.startsWith(canonicalRoot)) {
                    "Invalid bundle path: $relativePath"
                }
                Triple(sha256, relativePath, target)
            }
            .distinctBy { it.third }
            .asReversed()
        sink.message(context.getString(R.string.download_bundle_start, entries.size, manifestName))

        fun checkCancelled() {
            sink.checkCancelled()
            if (stopRequested(model.id)) throw DownloadStoppedException(model.id)
        }

        val localBytes = entries.sumOf { (_, _, target) -> if (target.isFile) target.length() else 0L }
        var checkedBytes = 0L
        var reusedBytes = 0L
        val remaining = entries.filterNot { (sha256, _, target) ->
            checkCancelled()
            if (!target.isFile) return@filterNot false
            val fileBytes = target.length()
            val message = context.getString(R.string.download_verifying_existing, target.name)
            var lastReported = 0L
            val digest = ModelStorage.cachedSha256(target) { bytes ->
                checkCancelled()
                if (bytes == 0L || bytes == fileBytes || bytes - lastReported >= 16L * 1024 * 1024) {
                    sink.verifying(message, checkedBytes + bytes, localBytes)
                    lastReported = bytes
                }
            }
            checkedBytes += fileBytes
            val matches = digest.equals(sha256, ignoreCase = true)
            if (matches) {
                reusedBytes += fileBytes
                File(target.path + ".tmp").delete()
            }
            matches
        }
        val onlyRemainingPath = remaining.singleOrNull()?.second
        sink.startRemainingDownload(
            remainingBundleDownloadBytes(
                totalBytes = model.downloadBytes(0L),
                reusedBytes = reusedBytes,
                remainingFiles = remaining.size,
                knownRemainingBytes = when (onlyRemainingPath) {
                    null -> null
                    model.draftFileName -> model.draftBytes
                    model.mmprojFileName -> model.mmprojBytes
                    else -> null
                },
            )
        )
        remaining.forEachIndexed { index, (sha256, relativePath, target) ->
            checkCancelled()
            target.parentFile?.let { if (!it.exists()) it.mkdirs() }
            val entrySources = ModelDownloadMirrors.buildModelFileSources(
                model = model,
                relativePath = relativePath,
                preferGlobal = preferGlobalMirrors,
            ).map { FileSource(it.label, URL(it.url)) }
            if (entrySources.isEmpty()) {
                throw RuntimeException("Invalid or unresolvable bundle entry path: $relativePath")
            }
            sink.message(context.getString(R.string.download_bundle_progress, index + 1, remaining.size, relativePath))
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

    internal fun remainingBundleDownloadBytes(
        totalBytes: Long,
        reusedBytes: Long,
        remainingFiles: Int,
        knownRemainingBytes: Long?,
    ): Long = when {
        remainingFiles == 0 -> 0L
        remainingFiles == 1 && knownRemainingBytes != null -> knownRemainingBytes
        else -> (totalBytes - reusedBytes).coerceAtLeast(1L)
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
