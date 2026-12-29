package com.mobiinfer.demo

import java.io.File
import java.io.IOException
import java.util.Locale

/**
 * Pure-Kotlin helper for download resiliency (HTTP 416 / stale `.tmp` detection,
 * out-of-space error recognition) and safe cleanup of orphaned `.tmp`/`.part`
 * download staging files without ever touching completed installed models or
 * active downloads.
 */
object DownloadCleanupHelper {
    internal data class FailureText(val notification: String, val detail: String)

    // The terminal notification can appear on the lock screen. Never interpolate
    // exception messages there. Even in the app, extract only known diagnostics
    // because transport exceptions can contain signed URLs and local paths.
    internal fun failureText(error: Exception, notification: String, outOfSpace: String): FailureText {
        val message = error.message.orEmpty()
        val status = Regex("""\b(?:HTTP|returned)\s+([4-5][0-9]{2})\b""", RegexOption.IGNORE_CASE).find(message)
        val detail = when {
            isOutOfSpaceError(error) -> outOfSpace
            status != null -> "HTTP ${status.groupValues[1]}"
            message.contains("SHA-256", ignoreCase = true) -> "SHA-256"
            message.contains("MD5", ignoreCase = true) -> "MD5"
            else -> error.javaClass.simpleName.ifBlank { "Exception" }
        }
        return FailureText(notification, detail)
    }

    enum class Range416Action {
        /** Local `.tmp` exactly matches server total size; safe to finalize and verify checksum. */
        COMPLETE_AS_IS,
        /** Local `.tmp` is stale, oversized, or server total is unknown; delete `.tmp` and retry from 0. */
        RESET_AND_RETRY
    }

    data class IncompleteDownloadStats(
        val fileCount: Int,
        val totalBytes: Long,
        val directoryCount: Int = 0,
    ) {
        val entryCount: Int
            get() = fileCount + directoryCount
    }

    sealed class CleanupResult {
        data object BlockedDownloadActive : CleanupResult()
        data class Cleaned(
            val deletedFiles: Int,
            val reclaimedBytes: Long,
            val deletedDirectories: Int = 0,
        ) : CleanupResult() {
            val deletedEntries: Int
                get() = deletedFiles + deletedDirectories
        }
    }

    internal class LegacyModelResidue(private val files: List<File>, private val directories: List<File>) {
        val stats: IncompleteDownloadStats
            get() = IncompleteDownloadStats(files.size, files.sumOf(File::length), directories.size)

        fun delete(): CleanupResult.Cleaned {
            var count = 0
            var bytes = 0L
            for (file in files) {
                val size = file.length()
                if (file.delete()) {
                    count++
                    bytes += size
                }
            }
            // Children precede parents. File.delete only removes empty directories.
            return CleanupResult.Cleaned(count, bytes, directories.count(File::delete))
        }
    }

    /**
     * Recognize old catalog paths containing only documentation, an empty legacy lock,
     * or empty directories. Any other content or a staged transaction keeps the whole
     * directory eligible for reuse, including receipt files and resumable weights.
     */
    internal fun findLegacyModelResidue(modelsRoot: File, dirName: String): LegacyModelResidue? {
        if (dirName.isBlank() || dirName == "." || dirName == ".." || File(dirName).name != dirName) return null
        return try {
            val root = modelsRoot.canonicalFile
            val downloads = File(root, "downloads")
            val directory = File(root, dirName)
            if (downloads.canonicalFile != downloads || File(downloads, dirName).exists()) return null
            val files = mutableListOf<File>()
            val directories = mutableListOf<File>()
            if (collectLegacyResidue(directory, files, directories, depth = 0)) {
                LegacyModelResidue(files, directories)
            } else null
        } catch (_: IOException) {
            null
        }
    }

    internal fun isLegacyModelMetadata(file: File): Boolean =
        file.name == "README.md" || (file.name == ".download.lock" && file.length() == 0L)

    private fun collectLegacyResidue(
        directory: File,
        files: MutableList<File>,
        directories: MutableList<File>,
        depth: Int,
    ): Boolean {
        if (depth > 8 || !directory.isDirectory || directory.canonicalFile != directory) return false
        val children = directory.listFiles() ?: return false
        for (child in children) {
            if (child.canonicalFile != child) return false
            if (child.isDirectory) {
                if (!collectLegacyResidue(child, files, directories, depth + 1)) return false
            } else {
                if (!child.isFile || !isLegacyModelMetadata(child)) return false
                files += child
            }
        }
        directories += directory
        return true
    }

    /**
     * Decides how to handle HTTP `416 Range Not Satisfiable` during a resumed download.
     */
    fun decideHttp416Action(
        localTmpBytes: Long,
        serverContentRangeTotal: Long?,
        expectedBytes: Long? = null
    ): Range416Action {
        if (localTmpBytes <= 0L) return Range416Action.RESET_AND_RETRY
        if (serverContentRangeTotal == null || serverContentRangeTotal <= 0L) {
            return Range416Action.RESET_AND_RETRY
        }
        if (localTmpBytes != serverContentRangeTotal) {
            return Range416Action.RESET_AND_RETRY
        }
        if (expectedBytes != null && expectedBytes > 0L && localTmpBytes != expectedBytes) {
            return Range416Action.RESET_AND_RETRY
        }
        return Range416Action.COMPLETE_AS_IS
    }

    /**
     * Returns `true` when an existing `.tmp` file is already strictly larger than
     * the known [expectedBytes] and must be deleted before issuing an HTTP `Range` request.
     */
    fun shouldResetStaleTmpBeforeResume(localTmpBytes: Long, expectedBytes: Long?): Boolean {
        if (expectedBytes == null || expectedBytes <= 0L) return false
        return localTmpBytes > expectedBytes
    }

    /**
     * Detects out-of-storage (`ENOSPC`) failures across wrapped `IOException` / `ErrnoException` causes.
     */
    fun isOutOfSpaceError(throwable: Throwable?): Boolean {
        var current = throwable
        var depth = 0
        while (current != null && depth < 12) {
            if ((current as? AppErrorException)?.error == AppError.DownloadOutOfSpace) return true
            val msg = current.message?.lowercase(Locale.ROOT).orEmpty()
            if (msg.contains("enospc") ||
                msg.contains("no space left") ||
                msg.contains("not enough space") ||
                msg.contains("disk full")
            ) {
                return true
            }
            current = current.cause
            depth++
        }
        return false
    }

    /**
     * Returns `true` ONLY for incomplete download staging artifacts (`.tmp` or `.part`).
     * Completed models (`.gguf`, `.bin`), checksum manifests (`SHA256SUMS`, `manifest.json`),
     * and config files ALWAYS return `false`.
     */
    fun isIncompleteDownloadFile(file: File): Boolean {
        val lower = file.name.lowercase(Locale.ROOT)
        return lower.endsWith(".tmp") || lower.endsWith(".part")
    }

    /**
     * Scans [roots] for orphaned `.tmp`/`.part` files strictly contained under each
     * root's canonical directory (ignoring symlinks that escape the root).
     */
    fun scanIncompleteFiles(roots: List<File>): IncompleteDownloadStats {
        val matches = collectSafeIncompleteFiles(roots)
        var total = 0L
        for (f in matches) {
            total += f.length().coerceAtLeast(0L)
        }
        return IncompleteDownloadStats(fileCount = matches.size, totalBytes = total)
    }

    /**
     * Deletes orphaned `.tmp`/`.part` files under [roots] ONLY when [isDownloadActive]
     * is `false`. Never touches completed model files or files outside each root's
     * canonical directory.
     */
    fun cleanIncompleteFiles(
        roots: List<File>,
        isDownloadActive: Boolean
    ): CleanupResult {
        if (isDownloadActive) return CleanupResult.BlockedDownloadActive
        val matches = collectSafeIncompleteFiles(roots)
        var deleted = 0
        var reclaimed = 0L
        for (f in matches) {
            val len = f.length().coerceAtLeast(0L)
            if (f.delete()) {
                deleted++
                reclaimed += len
            }
        }
        return CleanupResult.Cleaned(deletedFiles = deleted, reclaimedBytes = reclaimed)
    }

    private fun collectSafeIncompleteFiles(roots: List<File>): List<File> {
        val results = mutableListOf<File>()
        val seenCanonical = HashSet<String>()
        for (root in roots) {
            if (!root.isDirectory) continue
            val rootCanonical = try {
                root.canonicalPath
            } catch (_: Throwable) {
                continue
            }
            val rootPrefix = if (rootCanonical.endsWith(File.separator)) {
                rootCanonical
            } else {
                rootCanonical + File.separator
            }
            collectRecursive(root, rootCanonical, rootPrefix, depth = 0, seenCanonical, results)
        }
        return results
    }

    private fun collectRecursive(
        dir: File,
        rootCanonical: String,
        rootPrefix: String,
        depth: Int,
        seenCanonical: MutableSet<String>,
        out: MutableList<File>
    ) {
        if (depth > 8) return
        val dirCanonical = try {
            dir.canonicalPath
        } catch (_: Throwable) {
            return
        }
        if (dirCanonical != rootCanonical && !dirCanonical.startsWith(rootPrefix)) return
        val children = dir.listFiles() ?: return
        for (child in children) {
            val childCanonical = try {
                child.canonicalPath
            } catch (_: Throwable) {
                continue
            }
            if (!childCanonical.startsWith(rootPrefix)) continue
            if (child.isDirectory) {
                collectRecursive(child, rootCanonical, rootPrefix, depth + 1, seenCanonical, out)
            } else if (child.isFile && isIncompleteDownloadFile(child)) {
                if (seenCanonical.add(childCanonical)) {
                    out += child
                }
            }
        }
    }
}
