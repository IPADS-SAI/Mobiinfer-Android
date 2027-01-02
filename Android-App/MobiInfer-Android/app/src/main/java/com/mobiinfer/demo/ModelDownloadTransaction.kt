package com.mobiinfer.demo

import java.io.File
import java.io.IOException

/** An isolated working copy of one model package, guarded by its download lock. */
internal class ModelDownloadTransaction(
    val installed: File,
    private val root: File,
    private val move: (File, File) -> Unit,
    private val retain: (File, File, () -> Unit) -> Unit,
    private val fileIdentity: (File) -> String?,
) {
    val payload = File(root, "payload")
    val shared = File(root, "shared")
    private val publishedShared = File(root, "published-shared")
    private val previousShared = File(root, "previous-shared")
    private val sharedPublication = File(root, "shared-publication")
    private val backup = File(root, "previous")
    private val retained = File(root, "retained")
    private val retaining = File(root, "retaining")
    private var preparedFiles: Map<String, String>? = null

    /** If a process died between the two install renames, the old package is still readable. */
    val visibleInstall: File
        get() = if (installed.exists() || !backup.isDirectory) installed else backup

    val stagingExists: Boolean get() = root.isDirectory

    val hasPendingFiles: Boolean
        get() = payload.isDirectory

    val hasSharedPublication: Boolean
        get() = sharedPublication.exists() || publishedShared.exists() || previousShared.exists()

    /** Shared storage may contain externally created entries. Refuse aliased staging paths. */
    fun checkStagingPaths() {
        for (entry in root.walkTopDown()) {
            if (entry.canonicalFile != entry.absoluteFile) throw IOException("Linked staging path: $entry")
        }
    }

    fun restoreMissingInstall() {
        if (!installed.exists() && backup.isDirectory) move(backup, installed)
    }

    fun recover() {
        if (!backup.exists()) return
        if (installed.exists()) remove(backup) else restoreMissingInstall()
    }

    private fun installedFiles(directory: File): Map<String, String> {
        if (!directory.isDirectory) return emptyMap()
        return directory.walkTopDown()
            .onFail { _, error -> throw error }
            .filter {
                // Skipping an alias here would still let a later directory swap remove it.
                if (it.canonicalFile != it.absoluteFile) throw IOException("Linked model path: $it")
                it.isFile && !(it.name == ".download.lock" && it.length() == 0L)
            }
            .filterNot(DownloadCleanupHelper::isIncompleteDownloadFile)
            .associate { it.relativeTo(directory).path to identity(it) }
    }

    private fun shouldRetain(directory: File, files: Map<String, String>): Boolean =
        files.keys.any { !DownloadCleanupHelper.isLegacyModelMetadata(File(directory, it)) } ||
            ModelStorage.resumablePayloadBytes(directory) > 0L

    private fun hasPartial(target: File): Boolean =
        File(target.path + ".tmp").exists() || File(target.path + ".part").exists()

    private fun identity(file: File) = fileIdentity(file) ?: throw IOException("File changed: $file")

    /** An immutable copy costs storage, but never represents downloaded bytes. */
    fun pendingCopyBytes(): Long {
        val directory = visibleInstall.canonicalFile
        val files = installedFiles(directory)
        if (!shouldRetain(directory, files)) return 0L
        val bytes = files.entries.sumOf { (path, sourceId) ->
            val target = File(payload, path)
            val record = File(retained, path)
            if (!target.exists() || (record.isFile && record.readText().substringBefore('\n') != sourceId)) {
                File(directory, path).length()
            } else 0L
        }
        // An interrupted copy will be unlinked under the model lock before retrying.
        return (bytes - retaining.length() - copyTemp(retaining).length()).coerceAtLeast(0L)
    }

    fun prepare(checkCancelled: () -> Unit = {}) {
        recover()
        makeDirectory(payload)
        remove(retaining)
        remove(copyTemp(retaining))
        val directory = canonicalInstalledDir()
        val files = installedFiles(directory)
        // A paused download can outlive an external replacement or removal. Only
        // refresh untouched clones. A conflict with new download data must stop.
        retained.walkTopDown().filter(File::isFile).forEach { record ->
            val path = record.relativeTo(retained).path
            val saved = record.readText()
            if (files[path] != saved.substringBefore('\n')) {
                val target = File(payload, path)
                val replaced = target.exists() && identity(target) != saved.substringAfter('\n') &&
                    !sameFile(target, File(directory, path))
                if (replaced || hasPartial(target)) {
                    throw IOException("Installed file changed during download: $path")
                }
                remove(target)
                remove(record)
            }
        }
        if (shouldRetain(directory, files)) {
            // A first download has no retained record. If a new local file now
            // collides with staged data, neither version is safe to overwrite.
            for (path in files.keys) {
                if (File(retained, path).isFile) continue
                val target = File(payload, path)
                if ((target.exists() || hasPartial(target)) && !sameFile(target, File(directory, path))) {
                    throw IOException("New local file conflicts with download: $path")
                }
            }
            cloneInstalledTree(directory, payload, checkCancelled)
        }
        preparedFiles = files
    }

    private fun cloneInstalledTree(source: File, destination: File, checkCancelled: () -> Unit) {
        val children = source.listFiles() ?: throw IOException("Could not read $source")
        for (child in children) {
            checkCancelled()
            if (child.name == ".download.lock" && child.length() == 0L) continue
            if (child.canonicalFile != child.absoluteFile) throw IOException("Linked model path: $child")
            val target = File(destination, child.name)
            if (child.isDirectory) {
                makeDirectory(target)
                cloneInstalledTree(child, target, checkCancelled)
            } else if (child.isFile && !target.exists()) {
                // A resume appends to a partial file, so it must not alias its former path.
                if (DownloadCleanupHelper.isIncompleteDownloadFile(child)) {
                    move(child, target)
                } else {
                    // Record both identities before publishing a link or a copy.
                    // A later verified download replaces the target by rename.
                    val record = File(retained, target.relativeTo(payload).path)
                    makeDirectory(record.parentFile!!)
                    val sourceId = identity(child)
                    retain(child, retaining, checkCancelled)
                    record.writeText("$sourceId\n${identity(retaining)}")
                    move(retaining, target)
                    ModelStorage.reuseLinkedSha256(child, target)
                }
            }
        }
    }

    /** Journal the new inode before renaming any file. All paths are on model storage. */
    fun publishSharedFile(name: String, target: File) {
        val stage = File(shared, name)
        val identity = fileIdentity(stage) ?: throw IOException("Missing staged accessory: $name")
        val record = File(sharedPublication, name)
        makeDirectory(record.parentFile!!)
        val pending = File(record.path + ".pending")
        pending.writeText(identity)
        move(pending, record)
        if (target.exists()) {
            val previous = File(previousShared, name)
            makeDirectory(previous.parentFile!!)
            move(target, previous)
        }
        move(stage, target)
    }

    fun rollbackSharedFile(name: String, target: File, keepPublished: Boolean) {
        val record = File(sharedPublication, name)
        val previous = File(previousShared, name)
        val legacyLink = File(publishedShared, name)
        if (record.isFile) {
            if (!keepPublished && fileIdentity(target) == record.readText()) {
                val stage = File(shared, name)
                makeDirectory(stage.parentFile!!)
                move(target, stage)
            }
            if (!target.exists() && previous.exists()) move(previous, target)
        } else if (!keepPublished && sameFile(target, legacyLink)) {
            // Older builds kept a hard link to the published file.
            if (previous.exists()) move(previous, target) else remove(target)
        }
        remove(File(record.path + ".pending"))
        remove(File(publishedShared, ".$name.install"))
        remove(legacyLink)
        remove(previous)
        remove(record)
    }

    fun install() {
        check(payload.isDirectory)
        check(!backup.exists())
        removeTemporaries(payload.canonicalFile)
        if (preparedFiles != installedFiles(canonicalInstalledDir())) {
            throw IOException("Installed package changed during download: $installed")
        }
        if (installed.exists()) move(installed, backup)
        try {
            move(payload, installed)
        } catch (failure: IOException) {
            try {
                recover()
            } catch (recoveryFailure: IOException) {
                failure.addSuppressed(recoveryFailure)
            }
            throw failure
        }
    }

    fun finish() {
        if (backup.exists()) remove(backup)
        remove(root)
    }

    fun discard(): Long {
        recover()
        remove(root)
        return removeTemporaries(canonicalInstalledDir())
    }

    private fun canonicalInstalledDir(): File {
        val directory = installed.canonicalFile
        val parent = installed.parentFile!!.canonicalFile
        if (directory != File(parent, installed.name)) throw IOException("Invalid model directory: $installed")
        return directory
    }

    private fun removeTemporaries(directory: File): Long {
        if (!directory.isDirectory) return 0L
        return directory.walkTopDown()
            .onEnter { it.canonicalFile == it.absoluteFile }
            .filter {
                it.isFile && it.canonicalFile == it.absoluteFile && DownloadCleanupHelper.isIncompleteDownloadFile(it)
            }
            .sumOf { temp ->
                val size = temp.length()
                remove(temp)
                size
            }
    }

    /** A copy-only pause still needs a discard action, even with zero bytes downloaded. */
    fun retainedCopyBytes(): Long {
        val original = visibleInstall
        return retaining.length() + copyTemp(retaining).length() +
            retained.walkTopDown().filter(File::isFile).sumOf { record ->
                val path = record.relativeTo(retained).path
                val target = File(payload, path)
                if (isRetained(target, record) && !sameFile(target, File(original, path))) target.length() else 0L
            }
    }

    private fun isRetained(file: File, record: File): Boolean = try {
        record.isFile && fileIdentity(file) == record.readText().substringAfter('\n')
    } catch (_: java.io.FileNotFoundException) {
        // A read-only UI scan may race the completion of the transaction.
        false
    }

    /** Progress excludes both forms of an unchanged file, even after a process restart. */
    fun stagedBytes(sharedDir: File, includePayload: (File) -> Boolean = { true }): Long {
        if (!hasPendingFiles) return 0L
        val original = visibleInstall
        return changedBytes(payload, original, includeFile = includePayload) + changedBytes(shared, sharedDir, original)
    }

    private fun changedBytes(
        directory: File,
        original: File,
        legacy: File? = null,
        includeFile: (File) -> Boolean = { true },
    ): Long = directory.walkTopDown()
        .filter { it.isFile && !it.name.endsWith(RETAIN_TEMP_SUFFIX) && includeFile(it) }
        .filterNot { candidate ->
            val path = candidate.relativeTo(directory).path
            val record = File(retained, path)
            (directory == payload && isRetained(candidate, record)) ||
                sameFile(candidate, File(original, path)) ||
                (legacy != null && sameFile(candidate, File(legacy, path)))
        }
        .sumOf(File::length)

    private fun sameFile(first: File, second: File): Boolean =
        fileIdentity(first)?.let { it == fileIdentity(second) } == true

    companion object {
        private const val RETAIN_TEMP_SUFFIX = ".retain.tmp"

        private fun copyTemp(target: File) = File(target.parentFile, ".${target.name}$RETAIN_TEMP_SUFFIX")

        /** Keep the installed source readable if the filesystem cannot hard-link it. */
        internal fun copyForDownload(source: File, target: File, move: (File, File) -> Unit, checkCancelled: () -> Unit) {
            val temp = copyTemp(target)
            try {
                source.inputStream().use { input ->
                    temp.outputStream().use { output ->
                        val buffer = ByteArray(1024 * 1024)
                        while (true) {
                            checkCancelled()
                            val count = input.read(buffer)
                            if (count < 0) break
                            output.write(buffer, 0, count)
                        }
                    }
                }
                move(temp, target)
            } finally {
                temp.delete()
            }
        }
    }

    private fun makeDirectory(directory: File) {
        if (!directory.isDirectory && !directory.mkdirs() && !directory.isDirectory) {
            throw IOException("Could not create $directory")
        }
    }

    private fun remove(file: File) {
        if (file.exists() && !file.deleteRecursively() && file.exists()) {
            throw IOException("Could not remove $file")
        }
    }
}
