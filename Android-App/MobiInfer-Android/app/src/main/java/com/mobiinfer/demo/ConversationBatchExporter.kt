package com.mobiinfer.demo

import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.OutputStream
import java.util.Locale
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * Builds a zip archive containing one Markdown export per selected conversation.
 *
 * Entry content and file names are written as UTF-8. Entry names are derived
 * from each export title, stripped of path separators and characters that are
 * unsafe on common filesystems, and deduplicated case-insensitively.
 */
object ConversationBatchExporter {

    private const val MAX_FILE_NAME_BASE_CHARS = 80
    private const val FALLBACK_FILE_NAME = "chat"
    private val ILLEGAL_FILE_NAME_CHARS = Regex("[\\\\/:*?\"<>|]")
    private val WHITESPACE = Regex("\\s+")
    private val WINDOWS_RESERVED_NAMES = Regex("^(?i)(con|prn|aux|nul|com[1-9]|lpt[1-9])$")

    data class ConversationExportInput(
        val id: String,
        val title: String?,
        val messages: List<ChatMessage>,
    )

    data class BatchEntry(
        val fileName: String,
        val markdown: String,
    )

    data class BatchExportResult(
        val entries: List<BatchEntry>,
        val skippedIds: List<String>,
    )

    /**
     * Exports each non-empty conversation with [ConversationMarkdownExporter]
     * and assigns each entry a unique `.md` name. Inputs without exportable
     * dialogue are skipped and reported through [BatchExportResult.skippedIds].
     */
    fun buildEntries(
        inputs: List<ConversationExportInput>,
        modelName: String,
        exportedAt: String,
        labels: ConversationMarkdownExporter.ExportLabels,
        defaultFileTitle: String,
        maxChars: Int = ConversationMarkdownExporter.MAX_EXPORT_CHARS,
    ): BatchExportResult {
        val exported = mutableListOf<Pair<String, String>>()
        val skipped = mutableListOf<String>()
        for (input in inputs) {
            val result = ConversationMarkdownExporter.export(
                turns = ConversationMarkdownExporter.fromChatMessages(input.messages),
                modelName = modelName,
                exportedAt = exportedAt,
                conversationTitle = input.title,
                labels = labels,
                maxChars = maxChars,
            )
            if (result == null) {
                skipped += input.id
            } else {
                exported += result.title to result.markdown
            }
        }
        val fileNames = uniqueFileNames(exported.map { it.first }, defaultFileTitle)
        val entries = exported.mapIndexed { index, (_, markdown) ->
            BatchEntry(fileName = fileNames[index], markdown = markdown)
        }
        return BatchExportResult(entries = entries, skippedIds = skipped)
    }

    /** Produces unique `.md` entry names for the supplied export titles. */
    fun uniqueFileNames(titles: List<String>, fallbackTitle: String): List<String> {
        val used = HashSet<String>(titles.size * 2)
        val names = ArrayList<String>(titles.size)
        for (title in titles) {
            val base = sanitizeFileNameBase(title, fallbackTitle)
            var candidate = "$base.md"
            var suffix = 2
            while (!used.add(candidate.lowercase(Locale.ROOT))) {
                candidate = "$base-$suffix.md"
                suffix++
            }
            names += candidate
        }
        return names
    }

    internal fun sanitizeFileNameBase(rawTitle: String?, fallbackTitle: String): String {
        val cleaned = sanitize(rawTitle)
        if (cleaned.isNotEmpty()) return cleaned
        val fallback = sanitize(fallbackTitle)
        return fallback.ifEmpty { FALLBACK_FILE_NAME }
    }

    private fun sanitize(raw: String?): String {
        if (raw.isNullOrEmpty()) return ""
        val filtered = buildString(raw.length) {
            for (ch in raw) {
                when {
                    ch.code < 0x20 || ch.code == 0x7F -> append(' ')
                    else -> append(ch)
                }
            }
        }
        var base = filtered
            .replace(ILLEGAL_FILE_NAME_CHARS, " ")
            .replace(WHITESPACE, " ")
            .trim('.', ' ')
            .let { truncateSurrogateSafe(it, MAX_FILE_NAME_BASE_CHARS) }
            .trim('.', ' ')
        if (base.isNotEmpty() && WINDOWS_RESERVED_NAMES.matches(base)) {
            base = "_$base"
        }
        return base
    }

    private fun truncateSurrogateSafe(text: String, maxChars: Int): String {
        if (text.length <= maxChars) return text
        if (maxChars <= 0) return ""
        val end = if (Character.isHighSurrogate(text[maxChars - 1])) maxChars - 1 else maxChars
        return text.substring(0, end)
    }

    /** Writes a UTF-8 zip archive atomically to [file]. */
    fun writeZip(file: File, entries: List<BatchEntry>) {
        val parent = file.absoluteFile.parentFile
        if (parent != null && !parent.isDirectory && !parent.mkdirs()) {
            throw IOException("Cannot create export directory")
        }
        val temp = File(parent, "${file.name}.tmp")
        try {
            FileOutputStream(temp).use { output ->
                writeZip(output, entries)
            }
            if (file.exists() && !file.delete()) {
                throw IOException("Cannot replace existing export archive")
            }
            if (!temp.renameTo(file)) {
                temp.copyTo(file, overwrite = true)
                temp.delete()
            }
        } finally {
            if (temp.exists()) temp.delete()
        }
    }

    /** Writes a UTF-8 zip archive with the supplied entries to [output]. */
    fun writeZip(output: OutputStream, entries: List<BatchEntry>) {
        ZipOutputStream(BufferedOutputStream(output), Charsets.UTF_8).use { zip ->
            for (entry in entries) {
                zip.putNextEntry(ZipEntry(entry.fileName))
                zip.write(entry.markdown.toByteArray(Charsets.UTF_8))
                zip.closeEntry()
            }
        }
    }
}
