package com.mobiinfer.demo

import androidx.lifecycle.ViewModel
import java.io.File
import java.io.IOException
import java.io.OutputStream

/** Only one document picker can own a reply. No activity, conversation or Bundle data. */
internal class PendingReplySave : ViewModel() {
    private var pending: String? = null

    fun begin(markdown: String, launch: () -> Unit): Boolean {
        if (pending != null) return false
        pending = markdown
        try {
            launch()
        } catch (e: RuntimeException) {
            pending = null
            throw e
        }
        return true
    }

    fun take(): String? = pending.also { pending = null }
}

/** Single-reply Markdown has no title, diagnostics, transcript wrapper or character limit. */
internal object ReplyFileExport {
    const val MIME = "text/markdown"
    const val FILE_NAME = "MobiInfer-reply.md"
    private const val PREFIX = "mobiinfer-reply-"
    private const val KEEP_MS = 24 * 60 * 60 * 1000L

    // MainActivity itself accepts text/*. It must not count as a share target.
    fun hasOtherReceiver(ownPackage: String, receivers: List<String>): Boolean =
        receivers.any { it.isNotBlank() && it != ownPackage }

    fun write(markdown: String, stream: OutputStream?) {
        if (stream == null) throw IOException("Cannot open document")
        // Hold the stream separately: encoder flush can fail before it closes the provider.
        stream.use { output ->
            output.bufferedWriter(Charsets.UTF_8).use { writer ->
                var offset = 0
                while (offset < markdown.length) {
                    val count = minOf(DEFAULT_BUFFER_SIZE, markdown.length - offset)
                    writer.write(markdown, offset, count)
                    offset += count
                }
            }
        }
    }

    fun stage(cacheDir: File, markdown: String): File {
        val dir = File(cacheDir, "chat_exports").apply { mkdirs() }
        val cutoff = System.currentTimeMillis() - KEEP_MS
        dir.listFiles()?.forEach { old ->
            if (old.isFile && old.name.startsWith(PREFIX) && old.extension == "md" && old.lastModified() < cutoff) {
                old.delete()
            }
        }
        // Never overwrite a still-readable shared reply, even within one millisecond.
        val file = File.createTempFile(PREFIX, ".md", dir)
        var complete = false
        try {
            write(markdown, file.outputStream())
            complete = true
            return file
        } finally {
            if (!complete) file.delete()
        }
    }
}
