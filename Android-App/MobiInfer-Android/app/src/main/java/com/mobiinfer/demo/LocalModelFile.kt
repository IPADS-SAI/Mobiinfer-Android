package com.mobiinfer.demo

import android.os.Build
import android.system.ErrnoException
import android.system.Os
import java.io.File
import java.util.Locale

/** A version of one model component, including companions and every split. */
data class LocalModelFile(
    val path: String,
    val size: Long,
    val modified: Long,
    val inode: Long,
) {
    internal fun matches(root: File): Boolean {
        val file = ModelStorage.resolveLocalScannedFile(root, path) ?: return false
        return ModelStorage.isCompleteModelFile(file) && file.length() == size &&
            file.lastModified() == modified && fileInode(file) == inode
    }

    internal companion object {
        fun capture(root: File, file: File): LocalModelFile =
            LocalModelFile(file.relativeTo(root).invariantSeparatorsPath, file.length(), file.lastModified(), fileInode(file))

        fun fileInode(file: File): Long = try {
            if (Build.VERSION.SDK_INT >= 24) Os.stat(file.absolutePath).st_ino else 0L
        } catch (_: ErrnoException) {
            -1L
        }
    }
}

/** llama.cpp opens the first GGUF split and derives all remaining names from it. */
internal object LocalGgufParts {
    private val splitName = Regex("(.+)-([0-9]{5})-of-([0-9]{5})[.]gguf")

    fun files(
        first: File,
        metadata: GgufMetadataReader.Metadata,
        read: (File) -> GgufMetadataReader.Metadata?,
    ): List<File>? {
        val name = splitName.matchEntire(first.name)
        val count = metadata.splitCount ?: 1
        if (count !in 1..4096 || (metadata.splitIndex ?: 0) != 0) return null
        // gguf-split names a one-shard output `-00001-of-00001.gguf`.
        if (count == 1) {
            return if (name == null || (name.groupValues[2] == "00001" && name.groupValues[3] == "00001")) listOf(first) else null
        }
        if ((metadata.totalTensors ?: 0L) <= 0L || metadata.splitIndex != 0 || name == null || name.groupValues[2] != "00001" ||
            name.groupValues[3].toInt() != count
        ) return null
        val result = mutableListOf(first)
        var tensors = metadata.tensorCount
        for (index in 1 until count) {
            val filename = "%s-%05d-of-%05d.gguf".format(Locale.ROOT, name.groupValues[1], index + 1, count)
            val file = ModelStorage.resolveLocalScannedFile(first.parentFile ?: return null, filename) ?: return null
            val part = read(file) ?: return null
            if (part.splitIndex != index || part.splitCount != count ||
                (part.architecture != null && part.architecture != metadata.architecture) ||
                (part.totalTensors != null && part.totalTensors != metadata.totalTensors)
            ) return null
            if (part.tensorCount > Long.MAX_VALUE - tensors) return null
            tensors += part.tensorCount
            result += file
        }
        if (tensors > 0L && metadata.totalTensors != null && tensors != metadata.totalTensors) return null
        return result
    }
}
