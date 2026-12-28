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

    /** If a process died between the two install renames, the old package is still readable. */
    val visibleInstall: File
        get() = if (installed.exists() || !backup.isDirectory) installed else backup

    val hasPendingFiles: Boolean
        get() = payload.isDirectory

    val hasSharedPublication: Boolean
        get() = sharedPublication.exists() || publishedShared.exists() || previousShared.exists()

    fun restoreMissingInstall() {
        if (!installed.exists() && backup.isDirectory) move(backup, installed)
    }

    fun recover() {
        if (!backup.exists()) return
        if (installed.exists()) remove(backup) else restoreMissingInstall()
    }

    fun prepare(checkCancelled: () -> Unit = {}) {
        recover()
        makeDirectory(payload)
        if (!installed.isDirectory) return
        val canonicalRoot = canonicalInstalledDir()
        // Metadata left by a discarded legacy download can be fetched with the new package.
        if (ModelStorage.resumablePayloadBytes(canonicalRoot) > 0L) {
            cloneInstalledTree(canonicalRoot, payload, checkCancelled)
        }
    }

    private fun cloneInstalledTree(source: File, destination: File, checkCancelled: () -> Unit) {
        val children = source.listFiles() ?: throw IOException("Could not read $source")
        for (child in children) {
            checkCancelled()
            if (child.name == ".download.lock" || child.canonicalFile != child.absoluteFile) continue
            val target = File(destination, child.name)
            if (child.isDirectory) {
                makeDirectory(target)
                cloneInstalledTree(child, target, checkCancelled)
            } else if (child.isFile && !target.exists()) {
                // A resume appends to a partial file, so it must not alias its former path.
                // Immutable installed files are replaced by rename, making hard links safe.
                if (DownloadCleanupHelper.isIncompleteDownloadFile(child)) {
                    move(child, target)
                } else {
                    retain(child, target, checkCancelled)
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
        canonicalInstalledDir()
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

    /** Counts owned staging bytes only. Reused hard links already occupied storage before this attempt. */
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
            sameFile(candidate, File(original, path)) ||
                (legacy != null && sameFile(candidate, File(legacy, path)))
        }
        .sumOf(File::length)

    private fun sameFile(first: File, second: File): Boolean =
        fileIdentity(first)?.let { it == fileIdentity(second) } == true

    companion object {
        private const val RETAIN_TEMP_SUFFIX = ".retain.tmp"

        /** Keep the installed source readable if the filesystem cannot hard-link it. */
        internal fun copyForDownload(source: File, target: File, move: (File, File) -> Unit, checkCancelled: () -> Unit) {
            val temp = File(target.parentFile, ".${target.name}$RETAIN_TEMP_SUFFIX")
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
