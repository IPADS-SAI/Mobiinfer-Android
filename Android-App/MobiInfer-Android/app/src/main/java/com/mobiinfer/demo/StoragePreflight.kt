package com.mobiinfer.demo

import android.content.Context
import android.os.StatFs
import android.system.ErrnoException
import android.system.Os
import kotlinx.coroutines.ensureActive
import java.io.Closeable
import java.io.File
import java.io.IOException
import java.util.Locale
import kotlin.coroutines.coroutineContext

/**
 * Preflight free-storage checker executed before starting or resuming a multi-GB
 * model download so users see an actionable dialog immediately instead of failing
 * midway after transferring gigabytes.
 *
 * All sizing and decision rules live in pure-Kotlin functions so they are verified
 * directly by fast JVM unit tests.
 */
object StoragePreflight {

    /** Safety headroom kept free beyond the remaining download payload (256 MiB). */
    const val DEFAULT_SAFETY_MARGIN_BYTES: Long = 256L * 1024L * 1024L

    private const val BYTES_PER_MIB: Double = 1024.0 * 1024.0
    private const val BYTES_PER_GIB: Double = 1024.0 * 1024.0 * 1024.0

    data class SpaceDecision(
        val hasEnoughSpace: Boolean,
        val remainingDownloadBytes: Long,
        val requiredBytesWithMargin: Long,
        val availableBytes: Long,
        val deficitBytes: Long
    )

    private val modelReservations = Reservations()

    internal class Reservation internal constructor(
        private val owner: Reservations,
        internal val volume: String,
        internal var remaining: Long,
        internal val root: File?,
    ) : Closeable {
        /** Positive for bytes written, negative for discarded prefixes. */
        fun onDiskDelta(bytes: Long) = owner.onDiskDelta(this, bytes)

        override fun close() = owner.release(this)
    }

    internal class Reservations {
        private val active = mutableSetOf<Reservation>()

        @Synchronized
        fun reserve(volume: String, required: Long, root: File? = null, available: () -> Long): Reservation? {
            if (!decideDownloadSpace(required, availableFor(volume, available)).hasEnoughSpace) return null
            return Reservation(this, volume, required, root).also { active.add(it) }
        }

        @Synchronized
        fun availableFor(volume: String, available: () -> Long, own: Reservation? = null): Long {
            var unreserved = available()
            if (unreserved < 0L) return unreserved
            for (entry in active) {
                if (entry.volume == volume && entry !== own) {
                    unreserved = (unreserved - entry.remaining.coerceAtLeast(0L)).coerceAtLeast(0L)
                }
            }
            return unreserved
        }

        @Synchronized
        fun ensureRemaining(entry: Reservation, required: Long, available: () -> Long): Boolean {
            check(entry in active)
            val remaining = maxOf(entry.remaining, required)
            if (!decideDownloadSpace(remaining, availableFor(entry.volume, available, entry)).hasEnoughSpace) return false
            entry.remaining = remaining
            return true
        }

        @Synchronized
        fun reconcile(entry: Reservation, required: Long, available: () -> Long): Boolean {
            check(entry in active)
            if (!decideDownloadSpace(required, availableFor(entry.volume, available, entry)).hasEnoughSpace) return false
            entry.remaining = required
            return true
        }

        @Synchronized
        fun coverWrite(entry: Reservation, required: Long, available: () -> Long): Boolean =
            entry.remaining >= required || reconcile(entry, required, available)

        @Synchronized
        fun onDiskDelta(entry: Reservation, bytes: Long) {
            if (entry in active) entry.remaining -= bytes
        }

        @Synchronized
        fun release(entry: Reservation) {
            active.remove(entry)
        }
    }

    private fun volumeKey(dir: File): String {
        val canonical = try {
            dir.canonicalFile
        } catch (_: IOException) {
            dir.absoluteFile
        }
        val existing = generateSequence(canonical, File::getParentFile).firstOrNull(File::exists) ?: canonical
        return try {
            "device:${Os.stat(existing.path).st_dev}"
        } catch (_: ErrnoException) {
            "models:${canonical.path}"
        }
    }

    internal suspend fun reserveModelDownload(context: Context, model: ModelInfo): Reservation {
        val jobContext = coroutineContext
        val root = ModelDownloader.downloadRoot(context, model)
        val required = remainingForModel(context, model, root, assumeCopy = false, checkCancelled = jobContext::ensureActive)
        jobContext.ensureActive()
        return modelReservations.reserve(volumeKey(root), required, root) { readAvailableBytes(root) }
            ?: throw AppErrorException(AppError.DownloadOutOfSpace)
    }

    internal fun ensureModelCopySpace(dir: File, reservation: Reservation, required: Long) {
        if (!modelReservations.ensureRemaining(reservation, required) { readAvailableBytes(dir) }) {
            throw AppErrorException(AppError.DownloadOutOfSpace)
        }
    }

    internal fun reconcileBundleSpace(dir: File, reservation: Reservation, required: Long) {
        if (!modelReservations.reconcile(reservation, required) { readAvailableBytes(dir) }) {
            throw AppErrorException(AppError.DownloadOutOfSpace)
        }
    }

    internal fun coverBundleWrite(dir: File, reservation: Reservation, required: Long) {
        if (!modelReservations.coverWrite(reservation, required) { readAvailableBytes(dir) }) {
            throw AppErrorException(AppError.DownloadOutOfSpace)
        }
    }

    private fun availableForModelDownload(dir: File): Long =
        modelReservations.availableFor(volumeKey(dir), { readAvailableBytes(dir) })

    /**
     * Computes remaining bytes still to download after accounting for files and
     * `.part`/`.tmp` resume artifacts already occupying space on disk.
     *
     * Returns `0L` when [totalDownloadBytes] is unknown (`<= 0L`) or when on-disk
     * bytes already cover the declared total.
     */
    fun computeRemainingDownloadBytes(
        totalDownloadBytes: Long,
        alreadyOnDiskBytes: Long
    ): Long {
        if (totalDownloadBytes <= 0L) return 0L
        val existing = alreadyOnDiskBytes.coerceAtLeast(0L)
        return (totalDownloadBytes - existing).coerceAtLeast(0L)
    }

    /**
     * Evaluates whether [availableBytes] can safely accommodate [requiredBytes]
     * plus [safetyMarginBytes].
     *
     * - When [requiredBytes] is `<= 0L` (unknown size or already downloaded),
     *   returns `hasEnoughSpace = true` so preflight never false-blocks.
     * - When [availableBytes] is `< 0L` (storage query unavailable), fails open
     *   with `hasEnoughSpace = true` so OEM `StatFs` quirks never lock out users;
     *   `availableBytes == 0L` is treated as genuinely full storage and blocks.
     */
    fun decideDownloadSpace(
        requiredBytes: Long,
        availableBytes: Long,
        safetyMarginBytes: Long = DEFAULT_SAFETY_MARGIN_BYTES
    ): SpaceDecision {
        if (requiredBytes <= 0L) {
            return SpaceDecision(
                hasEnoughSpace = true,
                remainingDownloadBytes = 0L,
                requiredBytesWithMargin = 0L,
                availableBytes = availableBytes.coerceAtLeast(0L),
                deficitBytes = 0L
            )
        }
        val margin = safetyMarginBytes.coerceAtLeast(0L)
        val neededWithMargin = if (requiredBytes > Long.MAX_VALUE - margin) {
            Long.MAX_VALUE
        } else {
            requiredBytes + margin
        }
        if (availableBytes < 0L) {
            return SpaceDecision(
                hasEnoughSpace = true,
                remainingDownloadBytes = requiredBytes,
                requiredBytesWithMargin = neededWithMargin,
                availableBytes = 0L,
                deficitBytes = 0L
            )
        }
        val enough = availableBytes >= neededWithMargin
        val deficit = if (enough) 0L else (neededWithMargin - availableBytes)
        return SpaceDecision(
            hasEnoughSpace = enough,
            remainingDownloadBytes = requiredBytes,
            requiredBytesWithMargin = neededWithMargin,
            availableBytes = availableBytes,
            deficitBytes = deficit
        )
    }

    /**
     * Formats byte counts cleanly for preflight storage dialogs (e.g., `12.4 GB`,
     * `384 MB`, `0 MB`). Uses binary GiB/MiB units matching Android storage UI.
     */
    fun formatStorageSize(bytes: Long): String {
        val safe = bytes.coerceAtLeast(0L)
        return when {
            safe == 0L -> "0 MB"
            safe >= (1024L * 1024L * 1024L) ->
                String.format(Locale.US, "%.1f GB", safe / BYTES_PER_GIB)
            safe < (1024L * 1024L) -> "<1 MB"
            else ->
                String.format(Locale.US, "%.0f MB", safe / BYTES_PER_MIB)
        }
    }

    /**
     * Checks available disk space under the app's model storage directory for
     * starting or resuming [model]. Call on `Dispatchers.IO`.
     */
    fun checkModelDownloadSpace(
        context: Context,
        model: ModelInfo,
        safetyMarginBytes: Long = DEFAULT_SAFETY_MARGIN_BYTES,
        assumeCopy: Boolean = false,
        checkCancelled: () -> Unit = {},
        root: File = ModelDownloader.downloadRoot(context, model),
    ): SpaceDecision {
        val remaining = remainingForModel(context, model, root, assumeCopy, checkCancelled)
        return decideDownloadSpace(
            requiredBytes = remaining,
            availableBytes = availableForModelDownload(root),
            safetyMarginBytes = safetyMarginBytes,
        )
    }

    private fun remainingForModel(
        context: Context, model: ModelInfo, root: File, assumeCopy: Boolean, checkCancelled: () -> Unit = {},
    ): Long {
        checkCancelled()
        val directory = ModelDownloader.installedDirectory(context, model, root)
        val installed = ModelStorage.catalogFilesExist(context, directory, model, checkCancelled)
        val fullDownload = ModelStorage.downloadBytes(context, model)
        val update = if (installed && model.bundleManifestFile != null) {
            ModelStorage.ensureDigestCacheLoaded(context)
            ModelStorage.inspectBundleUpdateInDir(directory, model, checkCancelled)
        } else null
        val reusable = if (!installed && !assumeCopy) {
            ModelDownloader.reusableOmniDownloadBytes(context, model, root, checkCancelled)
        } else 0L
        val totalToFetch = update?.estimatedDownloadBytes ?: (fullDownload - reusable).coerceAtLeast(0L)
        val legacyPartial = if (installed) 0L else ModelStorage.resumablePayloadBytes(directory) +
            partialUninstalledExtraBytes(context, model, root)
        return remainingModelDownloadBytes(
            totalToFetch = totalToFetch,
            stagedBytes = ModelDownloader.stagedBytes(context, model, root) { file ->
                if (update?.estimatedDownloadBytes == null) {
                    ModelStorage.isResumableModelPayload(file)
                } else {
                    val name = file.name.removeSuffix(".tmp").removeSuffix(".part")
                    (update.hasDraftUpdate && name == model.draftFileName?.substringAfterLast('/')) ||
                        (update.hasMmprojUpdate && name == model.mmprojFileName?.substringAfterLast('/'))
                }
            },
            legacyPartialBytes = legacyPartial,
            hasInstalledModel = installed,
            pendingCopyBytes = ModelDownloader.pendingCopyBytes(context, model, assumeCopy, root),
        )
    }

    internal fun remainingModelDownloadBytes(
        totalToFetch: Long,
        stagedBytes: Long,
        legacyPartialBytes: Long,
        hasInstalledModel: Boolean,
        pendingCopyBytes: Long = 0L,
    ): Long {
        val existing = if (hasInstalledModel) stagedBytes else maxOf(stagedBytes, legacyPartialBytes)
        val remaining = computeRemainingDownloadBytes(totalToFetch, existing)
        return remaining + pendingCopyBytes.coerceIn(0L, Long.MAX_VALUE - remaining)
    }

    /**
     * Clamps the observed `.part` + `.tmp` size for a single extra file against
     * its expected [expectedFileBytes] when known so one corrupted/oversized
     * temporary file cannot mask missing bytes of sibling files.
     */
    fun clampPartialExtraBytes(
        partBytes: Long,
        tmpBytes: Long,
        expectedFileBytes: Long?
    ): Long {
        val safePart = partBytes.coerceAtLeast(0L)
        val safeTmp = tmpBytes.coerceAtLeast(0L)
        val combined = if (safePart > Long.MAX_VALUE - safeTmp) Long.MAX_VALUE else safePart + safeTmp
        return if (expectedFileBytes != null && expectedFileBytes > 0L) {
            combined.coerceAtMost(expectedFileBytes)
        } else {
            combined
        }
    }

    private fun partialUninstalledExtraBytes(context: Context, model: ModelInfo, root: File): Long {
        if (model.extraFiles.isEmpty()) return 0L
        var sum = 0L
        for (name in model.extraFiles) {
            if (ModelStorage.hasExtraFile(context, name, model.extraFileBytes[name]) ||
                ModelPrefsStore.getSharedExtraTmpOwner(context, name) != model.id
            ) continue
            val base = ModelStorage.extraInRoot(root, name) ?: continue
            val part = File(base.path + ".part")
            val tmp = File(base.path + ".tmp")
            val partLen = if (part.isFile) part.length() else 0L
            val tmpLen = if (tmp.isFile) tmp.length() else 0L
            sum += clampPartialExtraBytes(partLen, tmpLen, model.extraFileBytes[name])
        }
        return sum
    }

    internal fun readAvailableBytes(dir: File): Long {
        return try {
            if (!dir.exists()) dir.mkdirs()
            val target = if (dir.exists()) dir else dir.parentFile ?: return -1L
            StatFs(target.absolutePath).availableBytes
        } catch (_: Exception) {
            -1L
        }
    }
}
