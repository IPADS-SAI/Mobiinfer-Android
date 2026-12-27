package com.mobiinfer.demo

import android.content.Context
import android.net.Uri
import android.provider.DocumentsContract
import android.webkit.MimeTypeMap
import java.io.File
import java.io.OutputStream

internal object SafStore {

    fun mimeOf(name: String): String {
        val ext = name.substringAfterLast('.', "").lowercase()
        if (ext.isEmpty()) return "application/octet-stream"
        return MimeTypeMap.getSingleton().getMimeTypeFromExtension(ext) ?: "application/octet-stream"
    }

    fun findChild(ctx: Context, parent: Uri, name: String): Uri? = runCatching {
        val parentId = DocumentsContract.getDocumentId(parent)
        val children = DocumentsContract.buildChildDocumentsUriUsingTree(parent, parentId)
        ctx.contentResolver.query(
            children,
            arrayOf(
                DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                DocumentsContract.Document.COLUMN_DISPLAY_NAME
            ),
            null, null, null
        )?.use { c ->
            while (c.moveToNext()) {
                if (c.getString(1) == name) {
                    return@use DocumentsContract.buildDocumentUriUsingTree(parent, c.getString(0))
                }
            }
            null
        }
    }.getOrNull()

    private fun isDir(ctx: Context, uri: Uri): Boolean = runCatching {
        ctx.contentResolver.query(
            uri, arrayOf(DocumentsContract.Document.COLUMN_MIME_TYPE), null, null, null
        )?.use { c ->
            c.moveToFirst() && c.getString(0) == DocumentsContract.Document.MIME_TYPE_DIR
        } ?: false
    }.getOrDefault(false)

    fun ensureDir(ctx: Context, parent: Uri, name: String): Uri? {
        val clean = sanitize(name, allowFallback = false)
        if (clean.isEmpty()) return parent
        findChild(ctx, parent, clean)?.let { if (isDir(ctx, it)) return it }
        return runCatching {
            DocumentsContract.createDocument(
                ctx.contentResolver, parent, DocumentsContract.Document.MIME_TYPE_DIR, clean
            )
        }.getOrNull()
    }

    fun ensurePath(ctx: Context, root: Uri, segments: List<String>): Uri? {
        var cur: Uri = root
        for (s in segments) {
            val next = ensureDir(ctx, cur, s) ?: return null
            cur = next
        }
        return cur
    }

    fun createFile(ctx: Context, parent: Uri, name: String, mime: String): Uri? = runCatching {
        val clean = sanitize(name, allowFallback = true)
        DocumentsContract.createDocument(ctx.contentResolver, parent, mime, clean)
    }.getOrNull()

    fun openOut(ctx: Context, doc: Uri): OutputStream? =
        runCatching { ctx.contentResolver.openOutputStream(doc, "w") }.getOrNull()

    fun sizeOf(ctx: Context, doc: Uri): Long = runCatching {
        ctx.contentResolver.query(
            doc, arrayOf(DocumentsContract.Document.COLUMN_SIZE), null, null, null
        )?.use { c -> if (c.moveToFirst() && !c.isNull(0)) c.getLong(0) else -1L } ?: -1L
    }.getOrDefault(-1L)

    fun delete(ctx: Context, doc: Uri): Boolean =
        runCatching { DocumentsContract.deleteDocument(ctx.contentResolver, doc) }.getOrDefault(false)

    private fun sanitize(name: String, allowFallback: Boolean): String {
        var s = name.trim()
            .replace('/', '_').replace('\\', '_')
            .replace('\u0000', '_')
            .replace(Regex("[:*?\"<>|\\r\\n\\t]"), "_")
        if (s.length > 100) s = s.substring(0, 100)
        s = s.trim('.', ' ')
        if (s.isEmpty()) s = if (allowFallback) "file_" + System.currentTimeMillis() else ""
        return s
    }
}