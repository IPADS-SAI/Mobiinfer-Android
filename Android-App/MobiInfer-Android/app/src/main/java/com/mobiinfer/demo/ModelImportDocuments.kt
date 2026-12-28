package com.mobiinfer.demo

import android.content.ContentResolver
import android.net.Uri
import android.os.CancellationSignal
import android.os.Environment
import android.provider.DocumentsContract
import android.provider.DocumentsContract.Document
import android.provider.OpenableColumns
import android.system.ErrnoException
import android.system.Os
import java.io.File
import java.io.IOException

/** Read only the document or tree granted by the picker. Never derive a path from a document ID. */
internal class ModelImportDocuments(
    private val resolver: ContentResolver,
    private val signal: CancellationSignal,
) {
    fun inspect(uri: Uri, directory: Boolean): LocalModelImport.Plan {
        require(uri.scheme == ContentResolver.SCHEME_CONTENT && !uri.authority.isNullOrBlank())
        if (directory) {
            val entries = mutableListOf<LocalModelImport.Entry>()
            val seen = mutableSetOf<String>()
            fun visit(id: String, prefix: String, depth: Int) {
                val children = DocumentsContract.buildChildDocumentsUriUsingTree(uri, id)
                val columns = arrayOf(
                    Document.COLUMN_DOCUMENT_ID, Document.COLUMN_DISPLAY_NAME,
                    Document.COLUMN_MIME_TYPE, Document.COLUMN_SIZE,
                )
                resolver.query(children, columns, null, null, null, signal)?.use { cursor ->
                    while (cursor.moveToNext()) {
                        signal.throwIfCanceled()
                        val childId = requireNotNull(cursor.getString(0))
                        val name = cursor.getString(1) ?: continue
                        if (!LocalModelImport.safeName(name)) continue
                        require(seen.add(childId) && seen.size <= 4096)
                        val path = prefix + name
                        if (cursor.getString(2) == Document.MIME_TYPE_DIR) {
                            if (depth < ScannedModelRegistry.MAX_SCAN_DEPTH) visit(childId, "$path/", depth + 1)
                        } else if (LocalModelImport.isSupportedPath(path)) {
                            val child = DocumentsContract.buildDocumentUriUsingTree(uri, childId)
                            entries += entry(child, path, if (cursor.isNull(3)) null else cursor.getLong(3))
                        }
                    }
                } ?: throw IOException("Cannot list model folder")
            }
            val root = DocumentsContract.getTreeDocumentId(uri)
            seen += root
            visit(root, "", 1)
            return LocalModelImport.Plan(entries.first { it.path.endsWith(".gguf", true) }.path, entries)
        }
        val columns = arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE)
        val document = resolver.query(uri, columns, null, null, null, signal)?.use { cursor ->
            require(cursor.moveToFirst())
            val name = requireNotNull(cursor.getString(0))
            require(LocalModelImport.safeName(name) && name.endsWith(".gguf", true))
            val index = cursor.getColumnIndex(OpenableColumns.SIZE)
            entry(uri, name, if (index < 0 || cursor.isNull(index)) null else cursor.getLong(index))
        } ?: throw IOException("Cannot inspect model file")
        return LocalModelImport.Plan(document.path, listOf(document), readableFile(uri, document))
    }

    private fun entry(uri: Uri, path: String, size: Long?): LocalModelImport.Entry {
        val bytes = size?.takeIf { it > 0L }
            ?: resolver.openAssetFileDescriptor(uri, "r", signal)?.use { it.length }
            ?: throw IOException("Unknown document size")
        return LocalModelImport.Entry(path, bytes) {
            val descriptor = resolver.openAssetFileDescriptor(uri, "r", signal)
                ?: throw IOException("Cannot read document")
            try {
                descriptor.createInputStream()
            } catch (e: IOException) {
                descriptor.close()
                throw e
            }
        }
    }

    // A grant to a stream does not grant path access. Use an existing path only if it
    // is independently readable, public, and backed by the very same full regular file.
    private fun readableFile(uri: Uri, entry: LocalModelImport.Entry): File? = try {
        resolver.openAssetFileDescriptor(uri, "r", signal)?.use { descriptor ->
            if (descriptor.startOffset != 0L || descriptor.length != entry.bytes) return@use null
            val path = File(Os.readlink("/proc/self/fd/${descriptor.parcelFileDescriptor.fd}"))
            val root = Environment.getExternalStorageDirectory().canonicalFile
            if (!path.startsWith(root) || path.canonicalFile != path || path.name != entry.path ||
                !path.isFile || path.length() != entry.bytes
            ) return@use null
            val segments = path.relativeTo(root).invariantSeparatorsPath.split('/')
            if (segments.first().equals("Android", true) || segments.any { !LocalModelImport.safeName(it) }) {
                return@use null
            }
            val selected = Os.fstat(descriptor.fileDescriptor)
            path.inputStream().use { stream ->
                val direct = Os.fstat(stream.fd)
                path.takeIf { selected.st_dev == direct.st_dev && selected.st_ino == direct.st_ino }
            }
        }
    } catch (_: IOException) {
        null
    } catch (_: ErrnoException) {
        null
    } catch (_: SecurityException) {
        null
    }
}
