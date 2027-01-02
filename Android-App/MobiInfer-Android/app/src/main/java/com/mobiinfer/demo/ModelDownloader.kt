package com.mobiinfer.demo

import android.content.Context
import android.system.ErrnoException
import android.system.Os
import android.system.OsConstants
import android.util.Log
import com.mobiinfer.demo.model.PackageFile
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.net.URL
import java.nio.channels.FileLock
import java.util.TimeZone
import java.util.concurrent.ConcurrentHashMap
import kotlin.coroutines.coroutineContext
import com.mobiinfer.demo.ModelDownloadHttp.Source as FileSource

/**
 * Multi-source model & bundle downloader extracted from [LlamaEngine.Companion].
 *
 * Handles HTTP Range resume, multi-mirror racing (HuggingFace + ModelScope +
 * optional direct URL), bundle checksum manifest failover, shared accessory
 * file adoption/claiming, and cross-process `.download.lock` coordination.
 */
object ModelDownloader {
    private const val TAG = "LlamaEngine"

    private val http = ModelDownloadHttp()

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
        private val modelId: String,
        val httpSession: ModelDownloadHttp.Session,
        val onDiskDelta: (Long) -> Unit,
        private val emit: (LlamaEngine.Companion.DownloadProgress) -> Unit,
    ) {
        fun checkCancelled() {
            if (stopRequested(modelId)) throw DownloadStoppedException(modelId)
            if (job?.isActive == false) throw CancellationException("Download cancelled")
        }

        private var completedBytes = 0L
        private var lastSampleTime = 0L
        private var lastSampleBytes = 0L
        private var smoothedBytesPerSec = 0.0
        private var activeSourceLabel: String? = null

        fun setSource(label: String?) {
            activeSourceLabel = label?.takeIf { it.isNotBlank() }
        }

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
            activeSourceLabel = null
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
            val baseText = context.getString(R.string.download_overall_progress, pct, mbPerSec, etaText)
            val progressText = activeSourceLabel?.let { "[$it] $baseText" } ?: baseText
            emit(
                LlamaEngine.Companion.DownloadProgress(
                    progressText,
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
            activeSourceLabel = null
            overall(0L)
        }
    }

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

    internal suspend fun downloadModels(
        context: Context,
        model: ModelInfo,
        beforeInstall: suspend () -> Unit = {},
        reservation: StoragePreflight.Reservation? = null,
        onProgress: (LlamaEngine.Companion.DownloadProgress) -> Unit,
    ) = http.withSession { session ->
        require(!model.isLocal) { "Local models have no download source" }
        check(!model.retired) { "Retired model '${model.id}' cannot be downloaded" }
        val space = reservation ?: StoragePreflight.reserveModelDownload(context, model)
        try {
            downloadModelsInner(context, model, session, beforeInstall, space, onProgress)
        } finally {
            if (reservation == null) space.close()
        }
    }

    private suspend fun downloadModelsInner(
        context: Context,
        model: ModelInfo,
        session: ModelDownloadHttp.Session,
        beforeInstall: suspend () -> Unit,
        reservation: StoragePreflight.Reservation,
        onProgress: (LlamaEngine.Companion.DownloadProgress) -> Unit,
    ) = withModelLock(context, model, requireNotNull(reservation.root), reservation) { transaction ->
        ModelStorage.ensureDigestCacheLoaded(context)
        recoverSharedPublication(context, model, transaction)
        val sink = ProgressSink(
            context, model.downloadBytes(0L),
            coroutineContext[Job], model.id, session, reservation::onDiskDelta, onProgress,
        )
        transaction.prepare(sink::checkCancelled)
        val dir = transaction.payload
        sink.checkCancelled()
        val preferGlobalMirrors = ModelDownloadMirrors.shouldPreferGlobal(
            languageTag = LocaleManager.currentLanguage(context).tag,
            timeZoneId = TimeZone.getDefault().id,
        )
        val hfMirrorUrl = ModelPrefsStore.getHfMirrorUrl(context)

        // Bundle models (e.g. the 4.7 / Qwen4 Hexagon packages) are more than
        // a single gguf/mmproj pair: a hosted checksum manifest enumerates
        // every payload file. Supports ModelScope-only, HuggingFace-only, or
        // dual-source (HF + ModelScope raced via downloadFileMultiSource).
        val bundleManifest = model.bundleManifestFile
        if (bundleManifest != null) {
            val manifestRelativePath = model.expertsDirectory?.let { "$it/manifest.json" }
            downloadBundle(
                context, dir, model, bundleManifest, preferGlobalMirrors, sink,
                reservation = reservation, deferManifestPath = manifestRelativePath,
            )
            commitDownload(context, model, transaction, sink, beforeInstall)
            return@withModelLock
        }

        // Race all available mirrors for each file, including any direct URL.
        data class FileSpec(
            val name: String,
            val sources: List<FileSource>,
            val md5: String?,
            val bytes: Long?,
            val sha256: String? = null,
            /** Save into `<models>/shared/` instead of the per-model directory. */
            val shared: Boolean = false,
            val orderedFailover: Boolean = false,
        )

        fun fileSpec(file: PackageFile, kind: String): FileSpec {
            val sources = ModelDownloadMirrors.buildModelFileSources(
                model, file.remotePath, preferGlobalMirrors, hfMirrorUrl,
            ).mapTo(mutableListOf()) { FileSource(it.label, URL(it.url)) }
            if (!file.directUrl.isNullOrBlank()) {
                val directUrl = ModelDownloadMirrors.rewriteHfUrlOrigin(file.directUrl, hfMirrorUrl)
                    ?: file.directUrl
                if (sources.none { it.url.toExternalForm() == directUrl }) {
                    val directSource = FileSource(context.getString(R.string.source_direct), URL(directUrl))
                    val directUsesMirror = ModelDownloadMirrors.shouldPrioritizeMirrorSources(
                        hfMirrorUrl, listOf(directUrl),
                    )
                    val hasMirrorPrimary = ModelDownloadMirrors.shouldPrioritizeMirrorSources(
                        hfMirrorUrl, sources.map { it.url.toExternalForm() },
                    )
                    if (directUsesMirror && !hasMirrorPrimary) {
                        sources.add(0, directSource)
                    } else {
                        sources.add(directSource)
                    }
                }
            }
            if (sources.isEmpty()) {
                throw RuntimeException("Model ${model.id} has no $kind download source configured")
            }
            val orderedFailover = ModelDownloadMirrors.shouldPrioritizeMirrorSources(
                hfMirrorUrl, sources.map { it.url.toExternalForm() },
            )
            return FileSpec(
                file.path,
                sources,
                file.md5,
                file.bytes,
                sha256 = file.sha256,
                orderedFailover = orderedFailover,
            )
        }

        val files = mutableListOf(fileSpec(model.gguf, "GGUF"))
        val acoustic = model.acoustic
        if (acoustic != null) {
            files.add(fileSpec(acoustic, "acoustic GGUF"))
        } else {
            model.projector?.let { files.add(fileSpec(it, "mmproj")) }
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
                        hfMirrorUrl = hfMirrorUrl,
                    )
                } else {
                    ModelDownloadMirrors.buildModelFileSources(
                        model = model,
                        relativePath = name,
                        preferGlobal = preferGlobalMirrors,
                        hfMirrorUrl = hfMirrorUrl,
                    )
                }.map { FileSource(it.label, URL(it.url)) }
                files.add(
                    FileSpec(
                        name,
                        extraSources,
                        null,
                        model.extraFileBytes[name],
                        shared = true,
                        orderedFailover = ModelDownloadMirrors.shouldPrioritizeMirrorSources(
                            hfMirrorUrl, extraSources.map { it.url.toExternalForm() },
                        ),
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
            if (!file.shared) {
                downloadFileMultiSource(
                    context, dir, file.name, file.sources, file.md5, sink,
                    expectedSha256 = file.sha256, expectedBytes = file.bytes,
                    orderedFailover = file.orderedFailover,
                )
                continue
            }
            stageSharedFile(
                context, model, transaction, file.name, file.sources, file.bytes, sink,
                orderedFailover = file.orderedFailover,
            )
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
        orderedFailover: Boolean = false,
    ) {
        val size = expectedBytes ?: ModelStorage.expectedExtraFileBytes(name)
        val stage = File(transaction.shared, name)
        mkdirs(stage.parentFile!!)
        val readyBytes = withSharedLock(context, name) {
            val installed = ModelStorage.findExtraFile(context, name, size)
            val legacy = File(transaction.payload, name)
            if (installed != null) {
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
                if (ModelPrefsStore.getSharedExtraTmpOwner(context, name) == model.id) {
                    val target = sharedTarget(transaction.installed.parentFile!!, name)
                    val oldTemps = listOf(File(target.path + ".tmp"), File(target.path + ".part"))
                        .filter(File::isFile)
                    val oldTemp = oldTemps.firstOrNull()
                    if (!temp.exists() && oldTemp != null) moveFile(oldTemp, temp)
                    oldTemps.filter(File::exists).forEach { removeDownloadPrefix(it, sink) }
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
            downloadFileMultiSource(
                context, transaction.shared, name, sources, null, sink,
                expectedBytes = size, orderedFailover = orderedFailover,
            )
        }
    }

    private fun transaction(
        context: Context,
        model: ModelInfo,
        modelRoot: File,
        reservation: StoragePreflight.Reservation? = null,
    ): ModelDownloadTransaction {
        require(!model.isLocal) { "Local models have no download transaction" }
        val installed = requireNotNull(ModelStorage.resolveLocalScannedFile(modelRoot, model.effectiveDirName))
        val staging = requireNotNull(
            ModelStorage.resolveLocalScannedFile(modelRoot, "downloads/${model.effectiveDirName}/previous"),
        ).parentFile!!
        var remainingCopyBudget: Long? = null
        return ModelDownloadTransaction(
            installed = installed,
            root = staging,
            move = ::moveFile,
            retain = { from, to, checkCancelled ->
                if (!tryLink(from, to)) {
                    // The filesystem may reject links for an individual file even if the
                    // preflight probe worked. Recheck under the lock before writing data.
                    val needed = remainingCopyBudget ?: StoragePreflight.checkModelDownloadSpace(
                        context, model, assumeCopy = true, checkCancelled = checkCancelled, root = modelRoot,
                    ).remainingDownloadBytes
                    val required = maxOf(needed, from.length())
                    val space = requireNotNull(reservation)
                    StoragePreflight.ensureModelCopySpace(modelRoot, space, required)
                    ModelDownloadTransaction.copyForDownload(from, to, ::moveFile, checkCancelled)
                    space.onDiskDelta(from.length())
                    remainingCopyBudget = required - from.length()
                }
            },
            fileIdentity = ::fileIdentity,
        )
    }

    private fun candidateRoots(context: Context, model: ModelInfo): List<File> =
        ModelStorage.roots(context).filter { root ->
            ModelStorage.resolveLocalScannedFile(root, model.effectiveDirName) != null &&
                ModelStorage.resolveLocalScannedFile(root, "downloads/${model.effectiveDirName}/previous") != null
        }

    private fun sharedTarget(root: File, name: String): File =
        requireNotNull(ModelStorage.extraInRoot(root, name)) { "Invalid shared accessory path" }

    internal fun catalogDirectories(context: Context, model: ModelInfo): List<File> =
        candidateRoots(context, model).map { installedDirectory(context, model, it) }.filter(File::isDirectory)

    internal fun installedDirectory(context: Context, model: ModelInfo): File {
        val dirs = catalogDirectories(context, model)
        if (dirs.size == 1) return dirs.single()
        return dirs.firstOrNull { ModelStorage.catalogFilesExist(context, it, model) }
            ?: dirs.firstOrNull { ModelStorage.isCompleteModelFile(File(it, model.ggufFileName)) }
            ?: dirs.firstOrNull()
            ?: File(candidateRoots(context, model).firstOrNull() ?: ModelStorage.defaultRoot(context), model.effectiveDirName)
    }

    internal fun downloadRoot(context: Context, model: ModelInfo): File {
        val roots = candidateRoots(context, model)
        return ModelStoragePathResolver.downloadRoot(
            (listOf(ModelStorage.activeRoot(context)) + roots).distinct(),
            hasPending = pending@ { root ->
                if (root !in roots) return@pending false
                val transaction = transaction(context, model, root)
                transaction.hasPendingFiles || transaction.hasSharedPublication ||
                    (transaction.installed.isDirectory && !ModelStorage.catalogFilesExist(context, transaction.installed, model) &&
                        ModelStorage.resumablePayloadBytes(transaction.installed) > 0L) ||
                    model.extraFiles.any { name ->
                        val file = ModelStorage.extraInRoot(root, name)
                        file != null && ModelPrefsStore.getSharedExtraTmpOwner(context, name) == model.id &&
                            listOf(".tmp", ".part").any { File(file.path + it).isFile }
                    }
            },
            hasInstalled = { root -> root in roots && transaction(context, model, root).visibleInstall.isDirectory },
        )
    }

    internal fun installedDirectory(context: Context, model: ModelInfo, root: File): File {
        val transaction = transaction(context, model, root)
        if (transaction.visibleInstall == transaction.installed) return transaction.installed

        // Restore the canonical path before new inference handles can retain a backup
        // path. A reader that overlaps the live swap must not interfere with its writer.
        val lockFile = ModelStorage.resolveLocalScannedFile(root, "downloads/.${model.effectiveDirName}.lock")
            ?: return transaction.visibleInstall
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

    internal fun pendingCopyBytes(context: Context, model: ModelInfo, assumeCopy: Boolean, root: File): Long {
        val bytes = transaction(context, model, root).pendingCopyBytes()
        if (bytes == 0L || assumeCopy) return bytes
        return if (supportsHardLinks(root)) 0L else bytes
    }

    internal fun reusableOmniDownloadBytes(
        context: Context, model: ModelInfo, root: File, checkCancelled: () -> Unit,
    ): Long {
        if (!ModelStorage.supportsSharedOmniSidecars(model)) return 0L
        if (!supportsHardLinks(root)) return 0L
        val transaction = transaction(context, model, root)
        ModelStorage.ensureDigestCacheLoaded(context)
        return ModelStorage.reusableOmniDownloadBytes(root, model, transaction.visibleInstall, transaction.payload, checkCancelled)
    }

    private fun supportsHardLinks(dir: File): Boolean = try {
        // Android shared storage can reject links even on the same volume.
        val probe = File.createTempFile(".link-probe", null, dir)
        try {
            val link = File(probe.path + ".link")
            try {
                tryLink(probe, link)
            } finally {
                link.delete()
            }
        } finally {
            probe.delete()
        }
    } catch (_: IOException) {
        false
    }

    internal fun hasStagedDownload(context: Context, model: ModelInfo): Boolean =
        candidateRoots(context, model).any { transaction(context, model, it).hasPendingFiles }

    internal fun hasRetainedCopies(context: Context, model: ModelInfo): Boolean =
        transaction(context, model, downloadRoot(context, model)).retainedCopyBytes() > 0L

    internal fun stagedBytes(
        context: Context,
        model: ModelInfo,
        root: File = downloadRoot(context, model),
        includePayload: (File) -> Boolean = { true },
    ): Long = transaction(context, model, root).stagedBytes(File(root, "shared"), includePayload)

    internal suspend fun discardDownload(context: Context, model: ModelInfo): Boolean {
        var removed = false
        for (root in candidateRoots(context, model)) {
            val staged = transaction(context, model, root)
            val ownsLegacyExtra = model.extraFiles.any { name ->
                ModelPrefsStore.getSharedExtraTmpOwner(context, name) == model.id &&
                    ModelStorage.extraInRoot(root, name)?.let { file ->
                        listOf(".tmp", ".part").any { File(file.path + it).isFile }
                    } == true
            }
            if (!staged.stagingExists && !staged.visibleInstall.isDirectory && !ownsLegacyExtra) continue
            withModelLock(context, model, root) { transaction ->
                recoverSharedPublication(context, model, transaction)
                withSharedFilesLocked(context, model) {
                    var reclaimed = transaction.stagedBytes(File(root, "shared")) + transaction.retainedCopyBytes()
                    for (name in model.extraFiles) {
                        if (ModelPrefsStore.getSharedExtraTmpOwner(context, name) != model.id) continue
                        val target = sharedTarget(root, name)
                        reclaimed += removeFile(File(target.path + ".tmp"))
                        reclaimed += removeFile(File(target.path + ".part"))
                    }
                    reclaimed += transaction.discard()
                    ModelStorage.invalidateDigestCacheUnder(context, transaction.payload)
                    removed = removed || reclaimed > 0L
                }
            }
        }
        for (name in model.extraFiles) {
            withSharedLock(context, name) {
                if (ModelStorage.sharedExtraFiles(context, name).none { file ->
                        listOf(".tmp", ".part").any { File(file.path + it).isFile }
                    }
                ) ModelPrefsStore.clearSharedExtraTmpOwner(context, name, expectedModelId = model.id)
            }
        }
        return removed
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
        root: File,
        reservation: StoragePreflight.Reservation? = null,
        block: suspend (ModelDownloadTransaction) -> T,
    ): T = withContext(Dispatchers.IO) {
        val transaction = transaction(context, model, root, reservation)
        val lockFile = requireNotNull(ModelStorage.resolveLocalScannedFile(root, "downloads/.${model.effectiveDirName}.lock"))
        mkdirs(lockFile.parentFile!!)
        sessionLock(lockFile).withLock {
            val lock = acquireDownloadLock(lockFile)
                ?: throw AppErrorException(AppError.DownloadLockedByOtherProcess)
            lock.use {
                transaction.checkStagingPaths()
                block(transaction)
            }
        }
    }

    private fun modelLockFile(modelsRoot: File, dirName: String): File =
        File(modelsRoot, "downloads/.$dirName.lock")

    internal suspend fun <T> withSharedLock(context: Context, name: String, block: suspend () -> T): T {
        val lockFile = File(ModelStorage.defaultRoot(context), "shared/.$name.download.lock")
        mkdirs(lockFile.parentFile!!)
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
        if (!ModelStorage.modelsExistInDir(transaction.payload, model, sink::checkCancelled)) {
            throw IOException("Downloaded package is missing required files: ${model.id}")
        }
        beforeInstall()
        if (model.isOmni) OmniWarmSessions.evictAndAwait()
        withContext(NonCancellable) {
            withSharedFilesLocked(context, model) {
                try {
                    publishSharedFiles(context, model, transaction)
                    if (ModelStorage.supportsSharedOmniSidecars(model)) {
                        synchronized(ModelStorage.omniStorageLock) { transaction.install() }
                    } else {
                        transaction.install()
                    }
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
            if (ModelStorage.findExtraFile(context, name, size) != null) continue
            val target = sharedTarget(transaction.installed.parentFile!!, name)
            mkdirs(target.parentFile!!)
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
            val target = sharedTarget(transaction.installed.parentFile!!, name)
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
        } catch (_: SecurityException) {
            return false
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

    private suspend fun downloadFileMultiSource(
        context: Context,
        dir: File,
        fileName: String,
        sources: List<FileSource>,
        expectedMd5: String?,
        sink: ProgressSink,
        expectedSha256: String? = null,
        expectedBytes: Long? = null,
        beforeWrite: (Long) -> Unit = {},
        orderedFailover: Boolean = false,
    ) {
        sink.checkCancelled()
        if (orderedFailover && sources.size > 1) {
            // Explicit HF mirror enabled: try sources sequentially in priority
            // order (HuggingFace mirror first) instead of racing them, so parallel
            // mirrors do not bypass the configured endpoint. ModelScope/direct
            // sources serve only as failover when earlier sources fail. Pause and
            // cancellation always abort immediately.
            var lastError: Exception? = null
            val priorErrors = mutableListOf<Exception>()
            for (source in sources) {
                sink.checkCancelled()
                try {
                    downloadFileMultiSource(
                        context, dir, fileName, listOf(source), expectedMd5, sink,
                        expectedSha256, expectedBytes, beforeWrite = beforeWrite, orderedFailover = false,
                    )
                    return
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    sink.checkCancelled()
                    sink.setSource(null)
                    Log.w(TAG, "$fileName: source [${source.label}] failed (${e.message}); failing over")
                    lastError?.let { priorErrors += it }
                    lastError = e
                }
            }
            val finalError = lastError ?: RuntimeException("$fileName: all download mirrors failed")
            for (prior in priorErrors) {
                if (prior !== finalError) finalError.addSuppressed(prior)
            }
            throw finalError
        }

        val targetFile = File(dir, fileName)
        val tmpFile = File(dir, "$fileName.tmp")
        val legacyPart = File(dir, "$fileName.part")
        if (targetFile.exists() && (expectedMd5 != null || expectedSha256 != null || expectedBytes != null)) {
            sink.message(context.getString(R.string.download_verifying_existing, fileName))
            if (matchesExpectation(targetFile, expectedMd5, expectedSha256, expectedBytes, sink::checkCancelled)) {
                sink.fileSkipped(targetFile.length())
                sink.message(context.getString(R.string.download_file_ready, fileName))
                removeDownloadPrefix(tmpFile, sink)
                removeDownloadPrefix(legacyPart, sink)
                return
            }
        }

        if (legacyPart.isFile) {
            if (tmpFile.exists()) removeDownloadPrefix(legacyPart, sink)
            else moveFile(legacyPart, tmpFile)
        }
        val resumeFrom = tmpFile.length()
        if (resumeFrom > 0L) {
            sink.message(context.getString(R.string.download_resuming, fileName, (resumeFrom / (1024 * 1024)).toInt()))
        } else {
            sink.message(context.getString(R.string.download_race_fetching, sources.joinToString("+") { it.label }, fileName))
        }

        var source = sources.first().label
        var lastProgressTime = 0L
        http.transfer(
            sink.httpSession, sources, tmpFile, expectedBytes,
            onSource = { label ->
                source = label
                sink.setSource(label)
                sink.message(context.getString(R.string.download_race_winner, label, fileName))
                lastProgressTime = 0L
            },
            onProgress = { bytes ->
                sink.checkCancelled()
                val now = System.currentTimeMillis()
                if (lastProgressTime == 0L) {
                    lastProgressTime = now
                    sink.resuming(bytes)
                } else if (now - lastProgressTime >= 500L) {
                    lastProgressTime = now
                    sink.overall(bytes)
                }
            },
            onDiskDelta = sink.onDiskDelta,
            beforeWrite = beforeWrite,
        )
        promoteVerifiedDownload(
            context, tmpFile, targetFile, source, expectedMd5, expectedSha256, expectedBytes, sink,
        )
        sink.fileFinished(targetFile.length())
        sink.message(context.getString(R.string.download_file_complete, fileName, (targetFile.length() / (1024 * 1024)).toInt()))
    }

    private fun removeDownloadPrefix(file: File, sink: ProgressSink) {
        val size = file.length()
        sink.onDiskDelta(-size)
        removeFile(file)
    }

    // Whether [file] matches the first non-null expectation. Callers only
    // invoke this with at least one expectation set. Hash beats size:
    // SHA-256 > MD5 > exact byte length.
    private fun matchesExpectation(
        file: File,
        expectedMd5: String?,
        expectedSha256: String?,
        expectedBytes: Long?,
        checkCancelled: () -> Unit,
    ): Boolean = when {
        expectedSha256 != null -> ModelStorage.cachedSha256(file) { checkCancelled() }
            ?.equals(expectedSha256, ignoreCase = true) == true
        expectedMd5 != null -> ModelStorage.computeMd5(file, checkCancelled).equals(expectedMd5, ignoreCase = true)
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
                val actual = ModelStorage.computeDigest(tmpFile, "SHA-256") { sink.checkCancelled() }
                if (!actual.equals(expectedSha256, ignoreCase = true)) {
                    Log.e(TAG, "$name SHA-256 mismatch: expected $expectedSha256, got $actual")
                    removeDownloadPrefix(tmpFile, sink)
                    throw RuntimeException(
                        context.getString(R.string.download_sha256_failed, name, expectedSha256, actual)
                    )
                }
            }
            expectedMd5 != null -> {
                sink.message(context.getString(R.string.download_verifying_md5, source, name))
                val actual = ModelStorage.computeMd5(tmpFile, sink::checkCancelled)
                if (!actual.equals(expectedMd5, ignoreCase = true)) {
                    Log.e(TAG, "$name MD5 mismatch: expected $expectedMd5, got $actual")
                    removeDownloadPrefix(tmpFile, sink)
                    throw RuntimeException(
                        context.getString(R.string.download_md5_failed, name, expectedMd5, actual)
                    )
                }
            }
            expectedBytes != null && expectedBytes > 0 && tmpFile.length() != expectedBytes -> {
                val actual = tmpFile.length()
                // Keep a shorter partial response eligible for Range resume.
                if (actual > expectedBytes) removeDownloadPrefix(tmpFile, sink)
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
        reservation: StoragePreflight.Reservation,
        deferManifestPath: String? = null,
    ) {
        val hfMirrorUrl = ModelPrefsStore.getHfMirrorUrl(context)
        val manifestSources = ModelDownloadMirrors.buildModelFileSources(
            model = model,
            relativePath = manifestName,
            preferGlobal = preferGlobalMirrors,
            hfMirrorUrl = hfMirrorUrl,
        )
        if (manifestSources.isEmpty()) {
            throw RuntimeException("Model ${model.id} has no remote repo for bundle manifest $manifestName")
        }
        val (winningSource, rawEntries) = ModelDownloadMirrors.fetchWithFailover(
            sources = manifestSources,
            fetcher = { source ->
                sink.checkCancelled()
                Log.i(TAG, "Fetching bundle manifest [${source.label}]: ${source.url}")
                http.fetchManifest(sink.httpSession, URL(source.url))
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
        val hostedEntries = rawEntries.filterNot { it.second == supplementalDraft?.second }
        val orderedEntries = hostedEntries.filterNot { it.second == deferManifestPath } +
            hostedEntries.filter { it.second == deferManifestPath } + listOfNotNull(supplementalDraft)
        val root = dir.canonicalFile
        val entries = orderedEntries.map { (sha256, relativePath) ->
            val target = MoePackageVerify.resolveContainedChild(root, relativePath)
            require(target != null && target == File(root, relativePath)) { "Invalid bundle path: $relativePath" }
            Triple(sha256, relativePath, target)
        }
        require(entries.map { it.third }.toSet().size == entries.size) { "Duplicate bundle paths" }
        sink.message(context.getString(R.string.download_bundle_start, entries.size, manifestName))

        val localBytes = entries.sumOf { (_, _, target) -> if (target.isFile) target.length() else 0L }
        var checkedBytes = 0L
        var reusedBytes = 0L
        val remaining = entries.filterNot { (sha256, path, target) ->
            sink.checkCancelled()
            if (!ModelStorage.entryExists(target) && ModelStorage.roots(context).any { sourceRoot ->
                    ModelStorage.reuseOmniDownloadSidecar(sourceRoot, model, path, sha256, target, sink::checkCancelled)
                }
            ) {
                reusedBytes += target.length()
                removeDownloadPrefixes(target, sink)
                return@filterNot true
            }
            if (!target.isFile) return@filterNot false
            val fileBytes = target.length()
            val message = context.getString(R.string.download_verifying_existing, target.name)
            var lastReported = 0L
            val digest = ModelStorage.cachedSha256(target) { bytes ->
                sink.checkCancelled()
                if (bytes == 0L || bytes == fileBytes || bytes - lastReported >= 16L * 1024 * 1024) {
                    sink.verifying(message, checkedBytes + bytes, localBytes)
                    lastReported = bytes
                }
            }
            checkedBytes += fileBytes
            val matches = digest.equals(sha256, ignoreCase = true)
            if (matches) {
                reusedBytes += fileBytes
                removeDownloadPrefixes(target, sink)
            }
            matches
        }
        val onlyRemainingPath = remaining.singleOrNull()?.second
        val bytesToFetch = remainingBundleDownloadBytes(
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
        val prefixBytes = remaining.sumOf { (_, _, target) -> bundlePrefixBytes(target) }
        sink.checkCancelled()
        StoragePreflight.reconcileBundleSpace(dir, reservation, (bytesToFetch - prefixBytes).coerceAtLeast(0L))
        sink.startRemainingDownload(bytesToFetch)
        remaining.forEachIndexed { index, (sha256, relativePath, target) ->
            sink.checkCancelled()
            target.parentFile?.let { if (!it.exists()) it.mkdirs() }
            val entrySources = ModelDownloadMirrors.buildModelFileSources(
                model = model,
                relativePath = relativePath,
                preferGlobal = preferGlobalMirrors,
                hfMirrorUrl = hfMirrorUrl,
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
                orderedFailover = ModelDownloadMirrors.shouldPrioritizeMirrorSources(
                    hfMirrorUrl, entrySources.map { it.url.toExternalForm() },
                ),
                beforeWrite = { bytes -> StoragePreflight.coverBundleWrite(dir, reservation, bytes) },
            )
        }
    }

    private fun removeDownloadPrefixes(target: File, sink: ProgressSink) {
        removeDownloadPrefix(File(target.path + ".tmp"), sink)
        removeDownloadPrefix(File(target.path + ".part"), sink)
    }

    internal fun bundlePrefixBytes(target: File): Long {
        val tmp = File(target.path + ".tmp")
        val prefix = if (tmp.exists()) tmp else File(target.path + ".part")
        return if (prefix.isFile) prefix.length() else 0L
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

}
