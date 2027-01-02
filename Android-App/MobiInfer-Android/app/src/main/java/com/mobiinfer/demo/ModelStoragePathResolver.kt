package com.mobiinfer.demo

import java.io.File
import java.io.IOException
import java.net.URI

/** Translates folder selections into filesystem locations usable by native engines. */
internal object ModelStoragePathResolver {
    enum class Error { UNSUPPORTED_PROVIDER, INVALID_PATH, VOLUME_UNAVAILABLE, NOT_DIRECTORY, NOT_WRITABLE }

    sealed interface Result {
        data class Directory(val file: File) : Result
        data class Rejected(val error: Error) : Result
    }

    fun fromTreeUri(
        uri: String,
        primaryRoot: File = File("/storage/emulated/0"),
        secondaryRoot: (String) -> File? = { id -> File("/storage", id).takeIf(File::isDirectory) },
    ): Result {
        val parsed = runCatching { URI(uri) }.getOrNull() ?: return reject(Error.INVALID_PATH)
        if (parsed.scheme != "content" || parsed.rawAuthority != "com.android.externalstorage.documents") {
            return reject(Error.UNSUPPORTED_PROVIDER)
        }
        val encodedId = parsed.rawPath.orEmpty().trimEnd('/').removePrefix("/tree/")
        if (!parsed.rawPath.orEmpty().startsWith("/tree/") || '/' in encodedId ||
            parsed.rawQuery != null || parsed.rawFragment != null
        ) return reject(Error.INVALID_PATH)

        // Decode the document ID once. URI decoding preserves literal '+' characters.
        val id = URI("/" + encodedId).path.removePrefix("/")
        val separator = id.indexOf(':')
        if (separator <= 0) return reject(Error.INVALID_PATH)
        val volume = id.substring(0, separator)
        val relative = id.substring(separator + 1)
        if (relative.startsWith('/') || unsafe(relative)) return reject(Error.INVALID_PATH)
        val root = if (volume == "primary") primaryRoot else {
            if (!volume.matches(Regex("[A-Za-z0-9][A-Za-z0-9._-]*"))) return reject(Error.INVALID_PATH)
            secondaryRoot(volume) ?: return reject(Error.VOLUME_UNAVAILABLE)
        }
        val result = fromPosixPath(File(root, relative).path)
        if (result !is Result.Directory) return result
        val canonicalRoot = fromPosixPath(root.path)
        if (canonicalRoot !is Result.Directory) return canonicalRoot
        return if (contains(canonicalRoot.file, result.file)) result else reject(Error.INVALID_PATH)
    }

    fun fromPosixPath(path: String): Result {
        if (!path.startsWith('/') || unsafe(path)) return reject(Error.INVALID_PATH)
        return try {
            Result.Directory(File(path).canonicalFile)
        } catch (_: IOException) {
            reject(Error.INVALID_PATH)
        } catch (_: SecurityException) {
            reject(Error.NOT_WRITABLE)
        }
    }

    private fun unsafe(path: String): Boolean =
        '\u0000' in path || path.split('/').any { it == ".." }

    fun requiresAllFilesAccess(directory: File, privateRoots: List<File>, sdk: Int): Boolean =
        sdk >= 30 && privateRoots.none { contains(it.canonicalFile, directory) }

    private fun contains(root: File, directory: File): Boolean =
        root == directory || directory.path.startsWith(root.path.trimEnd('/') + "/")

    fun probe(directory: File): Result = try {
        when {
            directory.exists() && !directory.isDirectory -> reject(Error.NOT_DIRECTORY)
            !directory.isDirectory && !directory.mkdirs() && !directory.isDirectory -> reject(Error.NOT_WRITABLE)
            else -> {
                val probe = File.createTempFile(".model-storage-", ".probe", directory)
                try {
                    probe.outputStream().use { it.write(1) }
                } finally {
                    if (!probe.delete()) throw IOException("Could not remove storage probe")
                }
                Result.Directory(directory)
            }
        }
    } catch (_: IOException) {
        reject(Error.NOT_WRITABLE)
    } catch (_: SecurityException) {
        reject(Error.NOT_WRITABLE)
    }

    fun roots(active: File, legacy: File, history: List<File>): List<File> =
        (listOf(active, legacy) + history).distinctBy { runCatching { it.canonicalPath }.getOrDefault(it.path) }

    fun <T> find(roots: List<File>, path: (File) -> T, complete: (T) -> Boolean): T? =
        roots.asSequence().map(path).firstOrNull(complete)

    fun downloadRoot(roots: List<File>, hasPending: (File) -> Boolean, hasInstalled: (File) -> Boolean): File =
        roots.firstOrNull(hasPending) ?: roots.firstOrNull(hasInstalled) ?: roots.first()

    private fun reject(error: Error) = Result.Rejected(error)
}
