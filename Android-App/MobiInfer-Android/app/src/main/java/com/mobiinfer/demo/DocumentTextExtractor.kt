package com.mobiinfer.demo

import org.xml.sax.Attributes
import org.xml.sax.InputSource
import org.xml.sax.helpers.DefaultHandler
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.io.StringReader
import java.nio.ByteBuffer
import java.nio.charset.CharacterCodingException
import java.nio.charset.Charset
import java.nio.charset.CodingErrorAction
import java.util.Locale
import java.util.zip.DataFormatException
import java.util.zip.Inflater
import java.util.zip.ZipInputStream
import javax.xml.parsers.SAXParserFactory
import kotlin.math.abs

/**
 * Pure-Kotlin, zero-dependency local document text extractor for on-device Q&A.
 *
 * Supports:
 * - Plain text / code / markup (`.txt`, `.md`, `.csv`, `.json`, `.xml`, `.log`,
 *   `.kt`, `.java`, `.py`, `.c`, `.cpp`, `.h`, `.js`, `.ts`, `.html`, etc.) with
 *   UTF-8/UTF-16 BOM handling and GB18030/GBK fallback for Chinese text files.
 * - Word OpenXML (`.docx`) via bounded [ZipInputStream] + XXE-hardened SAX XML
 *   parsing of `word/document.xml` (paragraphs, line breaks, tabs, and tables).
 * - PDF (`.pdf`) via pure-Kotlin object/stream/page-tree parsing, uncompressed +
 *   `FlateDecode` (including PNG predictors) + `ASCIIHexDecode` + `ASCII85Decode`,
 *   PDF 1.5+ `/ObjStm` unpacking, `/ToUnicode` CMap decoding (bfchar/bfrange for
 *   CJK & Unicode), `BT ... ET` text operators (`Tj`, `TJ`, `'`, `"`), and clear
 *   diagnostics for encrypted or scanned image-only PDFs.
 *
 * Intentionally avoids Android framework APIs so every parser path is covered
 * directly by fast JVM unit tests.
 */
object DocumentTextExtractor {

    const val MAX_RAW_FILE_BYTES: Long = 20L * 1024L * 1024L
    const val MAX_FULL_EXTRACT_CHARS: Int = 1_500_000
    const val MAX_DOCX_XML_BYTES: Int = 16 * 1024 * 1024
    const val MAX_ZIP_TOTAL_DECOMPRESSED_BYTES: Long = 32L * 1024L * 1024L
    const val MAX_ZIP_ENTRIES: Int = 1024
    const val MAX_PDF_STREAM_BYTES: Int = 8 * 1024 * 1024
    const val MAX_PDF_TOTAL_DECOMPRESSED_BYTES: Int = 24 * 1024 * 1024
    const val MAX_PDF_STREAMS: Int = 4096
    private const val MAX_PDF_XOBJECT_DEPTH: Int = 8
    private const val MAX_PDF_PAGE_TREE_DEPTH: Int = 64
    private const val MAX_PDF_ARRAY_DEPTH: Int = 32
    private const val MAX_CMAP_RANGE_SPAN: Int = 65_536

    /**
     * Permissive SAF picker MIME filter so OEM file managers never grey out
     * `.md`, `.csv`, `.log`, `.kt`, or `.docx` files stored with generic MIME
     * types; actual format validation happens in [extract].
     */
    val PICKER_MIME_TYPES: Array<String> = arrayOf("*/*")

    private val PLAIN_TEXT_EXTENSIONS = setOf(
        "txt", "log", "csv", "tsv", "ini", "cfg", "conf", "properties", "env", "rst", "tex"
    )
    private val MARKDOWN_EXTENSIONS = setOf("md", "markdown", "mdx")
    private val CODE_EXTENSIONS = setOf(
        "json", "jsonl", "xml", "yaml", "yml", "toml",
        "kt", "kts", "java", "py", "c", "cc", "cpp", "cxx", "h", "hh", "hpp", "hxx",
        "js", "mjs", "cjs", "ts", "tsx", "jsx", "html", "htm", "css", "scss",
        "sql", "sh", "bash", "zsh", "rs", "go", "rb", "php", "swift", "gradle", "cmake"
    )

    internal fun isSupportedExtension(ext: String): Boolean {
        val normalized = ext.trim().lowercase(Locale.ROOT).removePrefix(".")
        if (normalized.isEmpty()) return false
        return normalized == "pdf" ||
            normalized == "docx" ||
            normalized in PLAIN_TEXT_EXTENSIONS ||
            normalized in MARKDOWN_EXTENSIONS ||
            normalized in CODE_EXTENSIONS
    }

    enum class DocumentFormat(val label: String) {
        TEXT("TXT"),
        MARKDOWN("MD"),
        CODE("CODE"),
        DOCX("DOCX"),
        PDF("PDF")
    }

    enum class ExtractionErrorCode {
        UNSUPPORTED_FORMAT,
        FILE_TOO_LARGE,
        ENCRYPTED_OR_PROTECTED,
        PDF_SCANNED_OR_IMAGE_ONLY,
        EMPTY_CONTENT,
        CORRUPTED_FILE
    }

    data class ExtractedDocument(
        val fileName: String,
        val format: DocumentFormat,
        val rawBytes: Long,
        val fullText: String,
        val text: String,
        val originalCharCount: Int,
        val extractedCharCount: Int,
        val estimatedOriginalTokens: Int,
        val estimatedTokens: Int,
        val pageCount: Int? = null,
        val wasTruncated: Boolean = false,
        val recommendedContextSize: Int? = null
    ) {
        /**
         * Re-fits [fullText] to a new configured context window without needing
         * to re-read or re-parse the original file.
         */
        fun refitToContext(
            contextSizeTokens: Int,
            maxModelContextSize: Int = contextSizeTokens,
            maxCharsOverride: Int? = null
        ): ExtractedDocument {
            val tokenBudget = documentTokenBudget(contextSizeTokens)
            val charCap = maxCharsOverride?.coerceAtLeast(1) ?: MAX_FULL_EXTRACT_CHARS
            val fitted = fitTextToBudget(fullText, tokenBudget, charCap)
            val truncated = fitted.length < originalCharCount
            val estTokens = estimateTokens(fitted)
            val recommended = if (truncated) {
                recommendContextSize(estimatedOriginalTokens, contextSizeTokens, maxModelContextSize)
            } else {
                null
            }
            return copy(
                text = fitted,
                extractedCharCount = fitted.length,
                estimatedTokens = estTokens,
                wasTruncated = truncated,
                recommendedContextSize = recommended
            )
        }
    }

    sealed class ExtractionResult {
        data class Success(val document: ExtractedDocument) : ExtractionResult()
        data class Failure(val code: ExtractionErrorCode, val detail: String? = null) : ExtractionResult()
    }

    /**
     * Reads [inputStream] with strict memory bounds and extracts text for Q&A.
     */
    fun extract(
        inputStream: InputStream,
        fileName: String,
        mimeType: String? = null,
        rawSizeHint: Long = -1L,
        contextSizeTokens: Int = ModelPrefsStore.DEFAULT_CONTEXT_SIZE,
        maxModelContextSize: Int = contextSizeTokens,
        maxCharsOverride: Int? = null
    ): ExtractionResult {
        if (rawSizeHint > MAX_RAW_FILE_BYTES) {
            return ExtractionResult.Failure(
                ExtractionErrorCode.FILE_TOO_LARGE,
                "File size ${formatFileSize(rawSizeHint)} exceeds ${formatFileSize(MAX_RAW_FILE_BYTES)}"
            )
        }
        val bytes = try {
            readBoundedBytes(inputStream, MAX_RAW_FILE_BYTES)
        } catch (e: TooLargeException) {
            return ExtractionResult.Failure(ExtractionErrorCode.FILE_TOO_LARGE, e.message)
        } catch (e: Exception) {
            return ExtractionResult.Failure(ExtractionErrorCode.CORRUPTED_FILE, e.message)
        }
        return extractFromBytes(
            bytes = bytes,
            fileName = fileName,
            mimeType = mimeType,
            contextSizeTokens = contextSizeTokens,
            maxModelContextSize = maxModelContextSize,
            maxCharsOverride = maxCharsOverride
        )
    }

    /**
     * Extracts text directly from an in-memory [ByteArray].
     */
    fun extractFromBytes(
        bytes: ByteArray,
        fileName: String,
        mimeType: String? = null,
        contextSizeTokens: Int = ModelPrefsStore.DEFAULT_CONTEXT_SIZE,
        maxModelContextSize: Int = contextSizeTokens,
        maxCharsOverride: Int? = null
    ): ExtractionResult {
        if (bytes.size.toLong() > MAX_RAW_FILE_BYTES) {
            return ExtractionResult.Failure(
                ExtractionErrorCode.FILE_TOO_LARGE,
                "File size ${formatFileSize(bytes.size.toLong())} exceeds ${formatFileSize(MAX_RAW_FILE_BYTES)}"
            )
        }
        if (bytes.isEmpty()) {
            return ExtractionResult.Failure(ExtractionErrorCode.EMPTY_CONTENT, "Empty file")
        }

        val safeName = fileName.trim().ifEmpty { "document" }
        val ext = fileExtension(safeName)
        val mime = mimeType?.trim()?.lowercase(Locale.ROOT).orEmpty()

        // Explicit rejection for legacy binary .doc or encrypted OLE2 Office wrappers
        if (isOle2Magic(bytes)) {
            return if (ext == "docx" || mime.contains("wordprocessingml")) {
                ExtractionResult.Failure(
                    ExtractionErrorCode.ENCRYPTED_OR_PROTECTED,
                    "Encrypted Office document"
                )
            } else {
                ExtractionResult.Failure(
                    ExtractionErrorCode.UNSUPPORTED_FORMAT,
                    "Legacy binary Office format (.doc) is not supported; convert to .docx or .txt"
                )
            }
        }

        val format = detectFormat(ext, mime, bytes)
            ?: return ExtractionResult.Failure(
                ExtractionErrorCode.UNSUPPORTED_FORMAT,
                ext.ifEmpty { mime.ifEmpty { "unknown" } }
            )

        return when (format) {
            DocumentFormat.PDF -> extractPdf(
                bytes, safeName, contextSizeTokens, maxModelContextSize, maxCharsOverride
            )
            DocumentFormat.DOCX -> extractDocx(
                bytes, safeName, contextSizeTokens, maxModelContextSize, maxCharsOverride
            )
            DocumentFormat.TEXT, DocumentFormat.MARKDOWN, DocumentFormat.CODE -> extractPlainText(
                bytes, safeName, format, contextSizeTokens, maxModelContextSize, maxCharsOverride
            )
        }
    }

    /**
     * Wraps [document] and [userQuestion] in a clean XML-delimited prompt block.
     * Falls back to [defaultQuestion] when [userQuestion] is blank.
     */
    fun buildPrompt(
        document: ExtractedDocument,
        userQuestion: String,
        defaultQuestion: String
    ): String {
        val cleanName = document.fileName
            .replace(Regex("[\\r\\n\\t\"<>]"), "_")
            .trim()
            .ifEmpty { "document" }
        val question = userQuestion.trim().ifEmpty { defaultQuestion.trim() }
        val body = buildString(document.text.length + 128) {
            append("<document name=\"")
            append(cleanName)
            append("\">\n")
            append(document.text)
            if (document.wasTruncated) {
                if (!document.text.endsWith('\n')) append('\n')
                append("[... document truncated to fit current context window ...]")
            }
            append("\n</document>\n\n")
            append(question)
        }
        return body
    }

    /**
     * Mixed CJK + ASCII token count estimator tuned for Qwen / Llama BPE tokenizers.
     * CJK characters average ~0.75–0.85 tokens each; other text averages ~0.28 tokens/char.
     * Qwen splits ASCII digits individually, so numeric data needs one token per digit.
     */
    fun estimateTokens(text: String): Int {
        if (text.isBlank()) return 0
        var hundredths = 0L
        for (ch in text) {
            hundredths += tokenWeightHundredths(ch)
        }
        return ((hundredths + 99) / 100).toInt().coerceAtLeast(1)
    }

    // Share exact weights with prefix fitting and tool-result trimming so both respect their budget.
    internal fun tokenWeightHundredths(ch: Char): Int = when {
        ch in '0'..'9' -> 100
        ch.code >= 0x2E80 -> 85
        else -> 28
    }

    /**
     * Safe document token budget for a configured [contextSizeTokens], reserving
     * headroom for the system prompt, user question, and assistant reply.
     */
    fun documentTokenBudget(contextSizeTokens: Int): Int {
        val safeCtx = contextSizeTokens.coerceAtLeast(ModelPrefsStore.MIN_CONTEXT_SIZE)
        val replyAndPromptReserve = when {
            safeCtx <= 4096 -> 1024
            safeCtx <= 8192 -> 1536
            safeCtx <= 16384 -> 2560
            safeCtx <= 32768 -> 4096
            safeCtx <= 65536 -> 7168
            safeCtx <= 131072 -> 11072
            else -> (safeCtx / 16).coerceAtMost(65_536)
        }
        return (safeCtx - replyAndPromptReserve).coerceAtLeast(512)
    }

    /**
     * Returns the smallest supported context preset above [currentContextSize]
     * (capped at [maxModelContextSize]) that can fit [estimatedDocTokens], or
     * null if no larger preset is available.
     */
    fun recommendContextSize(
        estimatedDocTokens: Int,
        currentContextSize: Int,
        maxModelContextSize: Int
    ): Int? {
        if (maxModelContextSize <= currentContextSize) return null
        val presets = PrefillProgress.contextPresetsFor(maxModelContextSize)
            .filter { it > currentContextSize }
        if (presets.isEmpty()) return null
        return presets.firstOrNull { documentTokenBudget(it) >= estimatedDocTokens }
            ?: presets.last()
    }

    fun formatTokenCount(tokens: Int): String = when {
        tokens >= 1_000_000 -> String.format(Locale.US, "%.1fM", tokens / 1_000_000.0).replace(".0M", "M")
        tokens >= 10_000 -> "${(tokens + 500) / 1000}K"
        tokens >= 1_000 -> String.format(Locale.US, "%.1fK", tokens / 1000.0).replace(".0K", "K")
        else -> tokens.toString()
    }

    fun formatContextPreset(tokens: Int): String = when {
        tokens >= 1_048_576 -> "${tokens / 1_048_576}M"
        tokens >= 1024 -> "${tokens / 1024}K"
        else -> tokens.toString()
    }

    fun formatFileSize(bytes: Long): String = when {
        bytes >= 1024L * 1024L -> String.format(Locale.US, "%.1f MB", bytes / (1024.0 * 1024.0))
        bytes >= 1024L -> String.format(Locale.US, "%.1f KB", bytes / 1024.0)
        else -> "$bytes B"
    }

    // ------------------------------------------------------------------ format detection

    private fun fileExtension(fileName: String): String {
        val dot = fileName.lastIndexOf('.')
        if (dot < 0 || dot == fileName.length - 1) return ""
        return fileName.substring(dot + 1).lowercase(Locale.ROOT)
    }

    private fun startsWithPdfHeader(bytes: ByteArray): Boolean =
        bytes.size >= 5 && String(bytes, 0, 5, Charsets.ISO_8859_1) == "%PDF-"

    private fun isPdfMagic(bytes: ByteArray): Boolean {
        val limit = minOf(bytes.size, 1024) - 5
        for (i in 0..limit) {
            if (bytes[i] == '%'.code.toByte() &&
                bytes[i + 1] == 'P'.code.toByte() &&
                bytes[i + 2] == 'D'.code.toByte() &&
                bytes[i + 3] == 'F'.code.toByte() &&
                bytes[i + 4] == '-'.code.toByte()
            ) {
                return true
            }
        }
        return false
    }

    private fun isZipMagic(bytes: ByteArray): Boolean =
        bytes.size >= 4 &&
            bytes[0] == 0x50.toByte() &&
            bytes[1] == 0x4B.toByte() &&
            (bytes[2] == 0x03.toByte() || bytes[2] == 0x05.toByte()) &&
            (bytes[3] == 0x04.toByte() || bytes[3] == 0x06.toByte())

    private fun isOle2Magic(bytes: ByteArray): Boolean =
        bytes.size >= 8 &&
            bytes[0] == 0xD0.toByte() &&
            bytes[1] == 0xCF.toByte() &&
            bytes[2] == 0x11.toByte() &&
            bytes[3] == 0xE0.toByte()

    private fun detectFormat(ext: String, mime: String, bytes: ByteArray): DocumentFormat? {
        // A file that starts with the PDF header is a PDF whatever its name. A later
        // header is only sniffed once no text format is declared: text and code files
        // may mention "%PDF-".
        if (ext == "pdf" || mime == "application/pdf" || startsWithPdfHeader(bytes)) {
            return DocumentFormat.PDF
        }
        if (ext == "docx" ||
            mime == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ) {
            return DocumentFormat.DOCX
        }
        if (ext in MARKDOWN_EXTENSIONS || mime == "text/markdown") return DocumentFormat.MARKDOWN
        if (ext in CODE_EXTENSIONS ||
            mime == "application/json" ||
            mime == "application/xml" ||
            mime == "application/javascript" ||
            mime == "application/x-javascript"
        ) {
            return DocumentFormat.CODE
        }
        if (ext in PLAIN_TEXT_EXTENSIONS || mime.startsWith("text/")) return DocumentFormat.TEXT

        if (isPdfMagic(bytes)) return DocumentFormat.PDF

        // Unknown extension / octet-stream: sniff DOCX zip vs plain text
        if (isZipMagic(bytes) && zipContainsWordDocument(bytes)) {
            return DocumentFormat.DOCX
        }
        if (ext.isEmpty() && looksLikePlainText(bytes)) {
            return DocumentFormat.TEXT
        }
        return null
    }

    private fun zipContainsWordDocument(bytes: ByteArray): Boolean {
        return runCatching {
            val remainingBudget = longArrayOf(MAX_ZIP_TOTAL_DECOMPRESSED_BYTES)
            ZipInputStream(ByteArrayInputStream(bytes)).use { zis ->
                var entries = 0
                while (entries < 64) {
                    val entry = zis.nextEntry ?: break
                    entries++
                    if (entry.name.equals("word/document.xml", ignoreCase = true)) return true
                    if (!entry.isDirectory) {
                        drainZipEntryBounded(zis, entry.size, remainingBudget)
                    }
                }
            }
            false
        }.getOrDefault(false)
    }

    private fun looksLikePlainText(bytes: ByteArray): Boolean {
        if (hasUtf16Bom(bytes)) return true
        val sample = minOf(bytes.size, 4096)
        var controlCount = 0
        for (i in 0 until sample) {
            val b = bytes[i].toInt() and 0xFF
            if (b == 0) return false
            if (b < 0x09 || (b in 0x0E..0x1F)) controlCount++
        }
        return controlCount * 20 <= sample
    }

    private fun hasUtf16Bom(bytes: ByteArray): Boolean =
        bytes.size >= 2 && (
            (bytes[0] == 0xFF.toByte() && bytes[1] == 0xFE.toByte()) ||
                (bytes[0] == 0xFE.toByte() && bytes[1] == 0xFF.toByte())
            )

    // ------------------------------------------------------------------ plain text

    private fun extractPlainText(
        bytes: ByteArray,
        fileName: String,
        format: DocumentFormat,
        contextSizeTokens: Int,
        maxModelContextSize: Int,
        maxCharsOverride: Int?
    ): ExtractionResult {
        if (!hasUtf16Bom(bytes) && isLikelyBinary(bytes)) {
            return ExtractionResult.Failure(
                ExtractionErrorCode.UNSUPPORTED_FORMAT,
                "Binary file content is not readable as text"
            )
        }
        val decoded = decodeTextWithFallback(bytes)
        val normalized = normalizeText(decoded)
        if (normalized.isBlank()) {
            return ExtractionResult.Failure(ExtractionErrorCode.EMPTY_CONTENT, "Document contains no text")
        }
        return buildSuccess(
            fileName = fileName,
            format = format,
            rawBytes = bytes.size.toLong(),
            normalizedFullText = normalized,
            pageCount = null,
            contextSizeTokens = contextSizeTokens,
            maxModelContextSize = maxModelContextSize,
            maxCharsOverride = maxCharsOverride
        )
    }

    private fun isLikelyBinary(bytes: ByteArray): Boolean {
        val sample = minOf(bytes.size, 8192)
        var nulCount = 0
        for (i in 0 until sample) {
            if (bytes[i].toInt() == 0) nulCount++
        }
        return nulCount > 0 && nulCount * 100 >= sample
    }

    internal fun decodeTextWithFallback(bytes: ByteArray): String {
        // UTF-8 BOM
        if (bytes.size >= 3 &&
            bytes[0] == 0xEF.toByte() &&
            bytes[1] == 0xBB.toByte() &&
            bytes[2] == 0xBF.toByte()
        ) {
            return String(bytes, 3, bytes.size - 3, Charsets.UTF_8)
        }
        // UTF-16 LE BOM
        if (bytes.size >= 2 && bytes[0] == 0xFF.toByte() && bytes[1] == 0xFE.toByte()) {
            return String(bytes, 2, bytes.size - 2, Charsets.UTF_16LE)
        }
        // UTF-16 BE BOM
        if (bytes.size >= 2 && bytes[0] == 0xFE.toByte() && bytes[1] == 0xFF.toByte()) {
            return String(bytes, 2, bytes.size - 2, Charsets.UTF_16BE)
        }
        // Strict UTF-8 first
        try {
            val decoder = Charsets.UTF_8.newDecoder()
                .onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT)
            return decoder.decode(ByteBuffer.wrap(bytes)).toString()
        } catch (_: CharacterCodingException) {
            // Fall through to GB18030 / GBK for Chinese Windows plain-text files
        }
        for (charsetName in listOf("GB18030", "GBK")) {
            val cs = runCatching { Charset.forName(charsetName) }.getOrNull() ?: continue
            val decoded = runCatching {
                cs.newDecoder()
                    .onMalformedInput(CodingErrorAction.REPORT)
                    .onUnmappableCharacter(CodingErrorAction.REPORT)
                    .decode(ByteBuffer.wrap(bytes))
                    .toString()
            }.getOrNull()
            if (decoded != null) return decoded
        }
        return String(bytes, Charsets.UTF_8)
    }

    // ------------------------------------------------------------------ DOCX

    private fun extractDocx(
        bytes: ByteArray,
        fileName: String,
        contextSizeTokens: Int,
        maxModelContextSize: Int,
        maxCharsOverride: Int?
    ): ExtractionResult {
        if (!isZipMagic(bytes)) {
            return ExtractionResult.Failure(
                ExtractionErrorCode.CORRUPTED_FILE,
                "Invalid DOCX archive header"
            )
        }
        var documentXmlBytes: ByteArray? = null
        try {
            val remainingZipBudget = longArrayOf(MAX_ZIP_TOTAL_DECOMPRESSED_BYTES)
            ZipInputStream(ByteArrayInputStream(bytes)).use { zis ->
                var entryCount = 0
                while (true) {
                    val entry = zis.nextEntry ?: break
                    entryCount++
                    if (entryCount > MAX_ZIP_ENTRIES) {
                        return ExtractionResult.Failure(
                            ExtractionErrorCode.CORRUPTED_FILE,
                            "Archive contains too many entries"
                        )
                    }
                    val name = entry.name
                    if (name.equals("EncryptionInfo", ignoreCase = true) ||
                        name.equals("EncryptedPackage", ignoreCase = true)
                    ) {
                        return ExtractionResult.Failure(
                            ExtractionErrorCode.ENCRYPTED_OR_PROTECTED,
                            "Encrypted DOCX archive"
                        )
                    }
                    if (!entry.isDirectory && name.equals("word/document.xml", ignoreCase = true)) {
                        val xmlLimit = minOf(MAX_DOCX_XML_BYTES.toLong(), remainingZipBudget[0])
                        if (entry.size > xmlLimit) {
                            throw TooLargeException("DOCX XML entry size exceeds limit")
                        }
                        val xml = readBoundedBytes(zis, xmlLimit)
                        remainingZipBudget[0] -= xml.size.toLong()
                        documentXmlBytes = xml
                        break
                    } else if (!entry.isDirectory) {
                        drainZipEntryBounded(zis, entry.size, remainingZipBudget)
                    }
                }
            }
        } catch (e: TooLargeException) {
            return ExtractionResult.Failure(
                ExtractionErrorCode.FILE_TOO_LARGE,
                "DOCX archive exceeded decompressed safety limit"
            )
        } catch (e: Exception) {
            return ExtractionResult.Failure(
                ExtractionErrorCode.CORRUPTED_FILE,
                e.message ?: "Failed to read DOCX archive"
            )
        }

        val xmlBytes = documentXmlBytes
            ?: return ExtractionResult.Failure(
                ExtractionErrorCode.CORRUPTED_FILE,
                "Missing word/document.xml"
            )

        val extracted = try {
            parseDocxXml(xmlBytes)
        } catch (e: Exception) {
            return ExtractionResult.Failure(
                ExtractionErrorCode.CORRUPTED_FILE,
                e.message ?: "Malformed word/document.xml"
            )
        }

        val normalized = normalizeText(extracted)
        if (normalized.isBlank()) {
            return ExtractionResult.Failure(
                ExtractionErrorCode.EMPTY_CONTENT,
                "DOCX contains no extractable text"
            )
        }
        return buildSuccess(
            fileName = fileName,
            format = DocumentFormat.DOCX,
            rawBytes = bytes.size.toLong(),
            normalizedFullText = normalized,
            pageCount = null,
            contextSizeTokens = contextSizeTokens,
            maxModelContextSize = maxModelContextSize,
            maxCharsOverride = maxCharsOverride
        )
    }

    private class ExtractCharLimitReached : org.xml.sax.SAXException("Maximum extracted character count reached")

    private fun containsXmlDoctypeOrEntity(xmlBytes: ByteArray): Boolean {
        val decoded = decodeTextWithFallback(xmlBytes)
        return Regex("<!\\s*(DOCTYPE|ENTITY)\\b", RegexOption.IGNORE_CASE).containsMatchIn(decoded)
    }

    private fun parseDocxXml(xmlBytes: ByteArray): String {
        // Android's ExpatReader does not recognize Apache Xerces's disallow-doctype-decl
        // feature, so reject DOCTYPE/ENTITY declarations explicitly before SAX parsing to
        // block Billion Laughs / XXE expansion on both Android and JVM.
        if (containsXmlDoctypeOrEntity(xmlBytes)) {
            throw SecurityException("DOCTYPE and ENTITY declarations are not permitted in DOCX XML")
        }

        val factory = SAXParserFactory.newInstance().apply {
            isNamespaceAware = true
            runCatching { setFeature("http://apache.org/xml/features/disallow-doctype-decl", true) }
            runCatching { setFeature("http://xml.org/sax/features/external-general-entities", false) }
            runCatching { setFeature("http://xml.org/sax/features/external-parameter-entities", false) }
        }
        val parser = factory.newSAXParser()
        val out = StringBuilder()

        val handler = object : DefaultHandler() {
            private var inText = false
            private var inTabStops = false
            private var deletionDepth = 0
            private var tableDepth = 0
            private var inCell = false
            private var cellIndexInRow = 0
            private var paragraphsInCell = 0
            private var currentParagraphHasText = false

            override fun resolveEntity(publicId: String?, systemId: String?): InputSource {
                return InputSource(StringReader(""))
            }

            override fun startElement(
                uri: String?,
                localName: String?,
                qName: String?,
                attributes: Attributes?
            ) {
                if (out.length >= MAX_FULL_EXTRACT_CHARS) throw ExtractCharLimitReached()
                val tag = localTag(localName, qName)
                when (tag) {
                    "del" -> deletionDepth++
                    "tbl" -> tableDepth++
                    "tr" -> cellIndexInRow = 0
                    "tc" -> {
                        if (cellIndexInRow > 0 && out.isNotEmpty() && !out.endsWith('\n')) {
                            out.append('\t')
                        }
                        inCell = true
                        paragraphsInCell = 0
                    }
                    "p" -> {
                        if (inCell && paragraphsInCell > 0 && out.isNotEmpty() &&
                            !out.endsWith('\t') && !out.endsWith('\n') && !out.endsWith(' ')
                        ) {
                            out.append(' ')
                        }
                        currentParagraphHasText = false
                    }
                    "t", "delText" -> {
                        if (tag == "t") inText = true
                    }
                    "tabs" -> inTabStops = true
                    "tab" -> if (!inTabStops) {
                        out.append('\t')
                        currentParagraphHasText = true
                    }
                    "noBreakHyphen" -> if (deletionDepth == 0) {
                        out.append('\u2011')
                        currentParagraphHasText = true
                    }
                    "br", "cr" -> {
                        out.append('\n')
                    }
                }
            }

            override fun characters(ch: CharArray, start: Int, length: Int) {
                if (!inText) return
                if (out.length >= MAX_FULL_EXTRACT_CHARS) throw ExtractCharLimitReached()
                val allowed = minOf(length, MAX_FULL_EXTRACT_CHARS - out.length)
                if (allowed > 0) {
                    out.append(ch, start, allowed)
                    currentParagraphHasText = true
                }
                if (out.length >= MAX_FULL_EXTRACT_CHARS) throw ExtractCharLimitReached()
            }

            override fun endElement(uri: String?, localName: String?, qName: String?) {
                val tag = localTag(localName, qName)
                when (tag) {
                    "del" -> deletionDepth--
                    "t" -> inText = false
                    "tabs" -> inTabStops = false
                    "p" -> {
                        if (inCell) {
                            if (currentParagraphHasText) paragraphsInCell++
                        } else if (out.isNotEmpty() && !out.endsWith('\n')) {
                            out.append('\n')
                        }
                    }
                    "tc" -> {
                        inCell = false
                        cellIndexInRow++
                    }
                    "tr" -> {
                        if (out.isNotEmpty() && !out.endsWith('\n')) {
                            out.append('\n')
                        }
                    }
                    "tbl" -> {
                        tableDepth = (tableDepth - 1).coerceAtLeast(0)
                        if (tableDepth == 0 && out.isNotEmpty() && !out.endsWith("\n\n")) {
                            out.append('\n')
                        }
                    }
                }
            }

            private fun localTag(localName: String?, qName: String?): String {
                if (!localName.isNullOrEmpty()) return localName
                val raw = qName.orEmpty()
                val colon = raw.indexOf(':')
                return if (colon >= 0) raw.substring(colon + 1) else raw
            }
        }

        try {
            parser.parse(ByteArrayInputStream(xmlBytes), handler)
        } catch (_: ExtractCharLimitReached) {
            // Stopped early once MAX_FULL_EXTRACT_CHARS was collected.
        }
        return out.toString()
    }

    // ------------------------------------------------------------------ Pure-Kotlin PDF Extractor

    private data class PdfObject(
        val objNum: Int,
        val dictText: String,
        val streamStart: Int, // -1 if no stream
        val streamEnd: Int
    ) {
        val hasStream: Boolean get() = streamStart >= 0 && streamEnd >= streamStart
    }

    internal data class PdfCMap(
        val singleByte: Map<Int, String>,
        val doubleByte: Map<Int, String>
    ) {
        val hasSingleByte: Boolean get() = singleByte.isNotEmpty()
        val hasDoubleByte: Boolean get() = doubleByte.isNotEmpty()
    }

    private data class PdfFont(
        val cmap: PdfCMap? = null,
        val isIdentity2Byte: Boolean = false,
        val isMacRoman: Boolean = false,
        val differences: Map<Int, String> = emptyMap()
    )

    internal const val MAX_PDF_OPERANDS = 64
    internal const val MAX_PDF_GRAPHICS_DEPTH = 64

    /** Pending operand count and saved graphics-state depth after running [streams] on one page state. */
    internal fun pdfTextStateSizesAfter(streams: List<ByteArray>): Pair<Int, Int> {
        val state = PdfTextState(PdfFont())
        for (stream in streams) {
            parseContentStreamText(stream, emptyMap(), state.activeFont, StringBuilder(), state) {}
        }
        return state.operands.size to state.savedFonts.size
    }

    internal fun extractPdf(
        bytes: ByteArray,
        fileName: String,
        contextSizeTokens: Int,
        maxModelContextSize: Int,
        maxCharsOverride: Int?,
        // Per-call observation of retained ordered-page text; no shared test state.
        onPageTextRetained: ((Int) -> Unit)? = null
    ): ExtractionResult {
        if (!isPdfMagic(bytes)) {
            return ExtractionResult.Failure(
                ExtractionErrorCode.CORRUPTED_FILE,
                "Missing %PDF- header"
            )
        }

        val rawText = String(bytes, Charsets.ISO_8859_1)
        val parsed = parsePdfObjects(rawText, bytes)

        if (parsed.isEncrypted) {
            return ExtractionResult.Failure(
                ExtractionErrorCode.ENCRYPTED_OR_PROTECTED,
                "PDF is encrypted or password-protected"
            )
        }

        val decompressedBudget = IntArray(1) { 0 }
        val decodedStreamCache = HashMap<Int, ByteArray?>()

        fun decodeObjectStream(obj: PdfObject): ByteArray? {
            if (!obj.hasStream) return null
            if (decodedStreamCache.containsKey(obj.objNum)) {
                return decodedStreamCache[obj.objNum]
            }
            if (decodedStreamCache.size >= MAX_PDF_STREAMS) return null
            if (isImageObjectDict(obj.dictText)) {
                decodedStreamCache[obj.objNum] = null
                return null
            }
            val decoded = decodePdfStream(bytes, obj, decompressedBudget)
            decodedStreamCache[obj.objNum] = decoded
            return decoded
        }

        // Unpack PDF 1.5+ /ObjStm compressed object streams so fonts, pages, and catalogs are visible.
        val objects = HashMap(parsed.objects)
        val objStmCandidates = objects.values.filter {
            it.hasStream && containsNameToken(it.dictText, "/ObjStm")
        }
        for (stmObj in objStmCandidates) {
            val streamBytes = decodeObjectStream(stmObj) ?: continue
            unpackObjectStream(stmObj.dictText, streamBytes, objects)
        }

        // Also check any XRef stream dictionary for /Encrypt and standalone encryption dicts
        // (e.g., linearized or incremental-update PDFs where /Encrypt lives in a secondary dict).
        for (obj in objects.values) {
            if ((containsNameToken(obj.dictText, "/XRef") && hasEncryptEntry(obj.dictText)) ||
                isStandardEncryptDict(obj.dictText)
            ) {
                return ExtractionResult.Failure(
                    ExtractionErrorCode.ENCRYPTED_OR_PROTECTED,
                    "PDF is encrypted or password-protected"
                )
            }
        }

        val imageStreamCount = objects.values.count { isImageObjectDict(it.dictText) }

        // Resolve fonts & /ToUnicode CMaps across the document
        val fontCache = HashMap<Int, PdfFont>()
        val cmapCache = HashMap<Int, PdfCMap>()

        fun getCMap(objNum: Int): PdfCMap? {
            cmapCache[objNum]?.let { return it }
            val obj = objects[objNum] ?: return null
            val streamBytes = decodeObjectStream(obj) ?: return null
            val parsedCMap = parseToUnicodeCMap(String(streamBytes, Charsets.ISO_8859_1))
            if (parsedCMap != null) cmapCache[objNum] = parsedCMap
            return parsedCMap
        }

        fun parseFontDict(dictText: String): PdfFont {
            val toUnicodeRef = extractIndirectRef(dictText, "/ToUnicode")
            val cmap = toUnicodeRef?.let { getCMap(it) }
            val encodingName = extractNameValue(dictText, "/Encoding")
            val encodingRef = extractIndirectRef(dictText, "/Encoding")
            var isMacRoman = encodingName == "/MacRomanEncoding"
            val differences = HashMap<Int, String>()

            val encDictText = when {
                encodingRef != null -> objects[encodingRef]?.dictText
                else -> extractSubDict(dictText, "/Encoding")
            }
            if (encDictText != null) {
                if (extractNameValue(encDictText, "/BaseEncoding") == "/MacRomanEncoding") {
                    isMacRoman = true
                }
                parseEncodingDifferences(encDictText, differences)
            }

            val isIdentity2Byte = encodingName == "/Identity-H" || encodingName == "/Identity-V"
            if (cmap != null || differences.isNotEmpty() || isIdentity2Byte || isMacRoman) {
                return PdfFont(cmap, isIdentity2Byte, isMacRoman, differences)
            }

            // Check /DescendantFonts for Type0 CID fonts
            val descRefs = extractIndirectRefsInValue(dictText, "/DescendantFonts")
            for (descRef in descRefs) {
                val descDict = objects[descRef]?.dictText ?: continue
                val descCMap = extractIndirectRef(descDict, "/ToUnicode")?.let { getCMap(it) }
                if (descCMap != null) {
                    return PdfFont(descCMap, isIdentity2Byte = true)
                }
            }
            return PdfFont()
        }

        fun getFont(objNum: Int): PdfFont {
            fontCache[objNum]?.let { return it }
            val obj = objects[objNum] ?: return PdfFont()
            val font = parseFontDict(obj.dictText)
            fontCache[objNum] = font
            return font
        }

        // Build a global fallback CMap in case a content stream uses a font alias
        // whose resource dictionary was indirect or detached in a minimal PDF.
        val mergedSingle = HashMap<Int, String>()
        val mergedDouble = HashMap<Int, String>()
        for (obj in objects.values) {
            if (containsNameToken(obj.dictText, "/Font")) {
                val font = getFont(obj.objNum)
                font.cmap?.let { cm ->
                    for ((k, v) in cm.singleByte) mergedSingle.putIfAbsent(k, v)
                    for ((k, v) in cm.doubleByte) mergedDouble.putIfAbsent(k, v)
                }
            } else if (obj.hasStream && !isImageObjectDict(obj.dictText)) {
                val toUniRef = extractIndirectRef(obj.dictText, "/ToUnicode")
                if (toUniRef != null) {
                    getCMap(toUniRef)?.let { cm ->
                        for ((k, v) in cm.singleByte) mergedSingle.putIfAbsent(k, v)
                        for ((k, v) in cm.doubleByte) mergedDouble.putIfAbsent(k, v)
                    }
                }
            }
        }
        val fallbackFont = if (mergedSingle.isNotEmpty() || mergedDouble.isNotEmpty()) {
            PdfFont(cmap = PdfCMap(mergedSingle, mergedDouble))
        } else {
            PdfFont()
        }

        fun resolveResources(dictText: String): Pair<Map<String, PdfFont>, Map<String, Int>> {
            val resDict = extractIndirectRef(dictText, "/Resources")?.let { objects[it]?.dictText }
                ?: extractSubDict(dictText, "/Resources")
                ?: return emptyMap<String, PdfFont>() to emptyMap()

            val fontMap = HashMap<String, PdfFont>()
            val fontSubDict = extractIndirectRef(resDict, "/Font")?.let { objects[it]?.dictText }
                ?: extractSubDict(resDict, "/Font")
            if (fontSubDict != null) {
                for ((alias, ref) in extractNameToRefEntries(fontSubDict)) {
                    fontMap[alias] = getFont(ref)
                }
                for ((alias, inlineDict) in extractNameToInlineDictEntries(fontSubDict)) {
                    fontMap.putIfAbsent(alias, parseFontDict(inlineDict))
                }
            }

            val xobjMap = HashMap<String, Int>()
            val xobjSubDict = extractIndirectRef(resDict, "/XObject")?.let { objects[it]?.dictText }
                ?: extractSubDict(resDict, "/XObject")
            if (xobjSubDict != null) {
                for ((alias, ref) in extractNameToRefEntries(xobjSubDict)) {
                    xobjMap[alias] = ref
                }
            }
            return fontMap to xobjMap
        }

        fun extractContentStream(
            streamBytes: ByteArray,
            fonts: Map<String, PdfFont>,
            xobjects: Map<String, Int>,
            depth: Int,
            visitedXObjects: MutableSet<Int>,
            sink: StringBuilder,
            textState: PdfTextState = PdfTextState(fallbackFont)
        ) {
            if (sink.length >= MAX_FULL_EXTRACT_CHARS) return
            parseContentStreamText(
                streamBytes = streamBytes,
                fonts = fonts,
                fallbackFont = fallbackFont,
                sink = sink,
                state = textState,
                onInvokeXObject = { name ->
                    if (depth >= MAX_PDF_XOBJECT_DEPTH) return@parseContentStreamText
                    val ref = xobjects[name] ?: return@parseContentStreamText
                    if (!visitedXObjects.add(ref)) return@parseContentStreamText
                    val xobj = objects[ref] ?: return@parseContentStreamText
                    if (containsNameToken(xobj.dictText, "/Form") && xobj.hasStream) {
                        val formBytes = decodeObjectStream(xobj) ?: return@parseContentStreamText
                        val (formFonts, formXObjs) = resolveResources(xobj.dictText)
                        val mergedFonts = if (formFonts.isEmpty()) fonts else fonts + formFonts
                        val mergedXObjs = if (formXObjs.isEmpty()) xobjects else xobjects + formXObjs
                        if (sink.isNotEmpty() && !sink.endsWith('\n')) sink.append('\n')
                        extractContentStream(
                            formBytes, mergedFonts, mergedXObjs, depth + 1, visitedXObjects, sink
                        )
                    }
                }
            )
        }

        // Collect pages in reading order via /Root -> /Pages tree (inheriting /Resources)
        val pageTexts = ArrayList<Pair<Int, String>>()
        val pages = collectOrderedPages(objects, parsed.rootRef, ::resolveResources)

        if (pages.isNotEmpty()) {
            var collectedChars = 0
            for ((pageIndex, pageInfo) in pages.withIndex()) {
                // The final normalization retains only this prefix. Keep up to a second
                // nonempty page so the existing single-page/header formatting is preserved.
                if (collectedChars >= MAX_FULL_EXTRACT_CHARS && pageTexts.size >= 2) break
                val pageObj = objects[pageInfo.objNum] ?: continue
                val (ownFonts, ownXObjs) = resolveResources(pageObj.dictText)
                val fonts = pageInfo.inheritedFonts + ownFonts
                val xobjs = pageInfo.inheritedXObjects + ownXObjs
                val contentsObj = extractIndirectRef(pageObj.dictText, "/Contents")?.let { objects[it] }
                val contentsDict = if (contentsObj != null && contentsObj.dictText.startsWith("[")) {
                    // An indirect /Contents value may be an array, not only a stream.
                    "/Contents ${contentsObj.dictText}"
                } else {
                    pageObj.dictText
                }
                val contentRefs = extractIndirectRefsInValue(contentsDict, "/Contents")
                val pageSb = StringBuilder()
                val visited = HashSet<Int>()
                val textState = PdfTextState(fallbackFont)
                for (cRef in contentRefs) {
                    val cObj = objects[cRef] ?: continue
                    val streamBytes = decodeObjectStream(cObj) ?: continue
                    extractContentStream(streamBytes, fonts, xobjs, 0, visited, pageSb, textState)
                }
                val cleaned = normalizeText(pageSb.toString())
                if (cleaned.isNotEmpty()) {
                    pageTexts.add((pageIndex + 1) to cleaned)
                    collectedChars += cleaned.length
                    onPageTextRetained?.invoke(collectedChars)
                }
            }
        }

        // Fallback for minimal / damaged PDFs without a resolvable /Pages tree:
        // scan non-image, non-CMap, non-ObjStm streams in object order.
        if (pageTexts.isEmpty()) {
            val fallbackSb = StringBuilder()
            val sortedObjs = objects.values.sortedBy { it.objNum }
            val allFonts = HashMap<String, PdfFont>()
            for (obj in sortedObjs) {
                val (f, _) = resolveResources(obj.dictText)
                allFonts.putAll(f)
            }
            for (obj in sortedObjs) {
                if (!obj.hasStream) continue
                if (isImageObjectDict(obj.dictText) ||
                    containsNameToken(obj.dictText, "/ObjStm") ||
                    containsNameToken(obj.dictText, "/XRef") ||
                    containsNameToken(obj.dictText, "/Metadata")
                ) {
                    continue
                }
                val streamBytes = decodeObjectStream(obj) ?: continue
                val preview = String(streamBytes, 0, minOf(streamBytes.size, 4096), Charsets.ISO_8859_1)
                if (preview.contains("begincmap") || preview.contains("beginbfchar")) continue
                if (!preview.contains("Tj") && !preview.contains("TJ") && !preview.contains("BT")) continue
                val sb = StringBuilder()
                parseContentStreamText(streamBytes, allFonts, fallbackFont, sb) {}
                val cleaned = normalizeText(sb.toString())
                if (cleaned.isNotEmpty()) {
                    if (fallbackSb.isNotEmpty()) fallbackSb.append("\n\n")
                    fallbackSb.append(cleaned)
                }
            }
            val fallbackCleaned = normalizeText(fallbackSb.toString())
            if (fallbackCleaned.isNotEmpty()) {
                pageTexts.add(1 to fallbackCleaned)
            }
        }

        val resolvedPageCount = maxOf(pages.size, pageTexts.size).takeIf { it > 0 }
        val combined = when {
            pageTexts.isEmpty() -> ""
            pageTexts.size == 1 -> pageTexts[0].second
            else -> buildString {
                pageTexts.forEachIndexed { idx, (pageNumber, text) ->
                    if (idx > 0) append("\n\n")
                    append("--- Page ")
                    append(pageNumber)
                    append(" ---\n")
                    append(text)
                }
            }
        }

        val normalized = normalizeText(combined)
        if (normalized.isBlank() || !hasReadableContent(normalized)) {
            return if (imageStreamCount > 0 || pages.isNotEmpty()) {
                ExtractionResult.Failure(
                    ExtractionErrorCode.PDF_SCANNED_OR_IMAGE_ONLY,
                    "PDF has ${pages.size} page(s) and $imageStreamCount image stream(s) with no extractable text"
                )
            } else {
                ExtractionResult.Failure(
                    ExtractionErrorCode.EMPTY_CONTENT,
                    "No extractable text found in PDF"
                )
            }
        }

        return buildSuccess(
            fileName = fileName,
            format = DocumentFormat.PDF,
            rawBytes = bytes.size.toLong(),
            normalizedFullText = normalized,
            pageCount = resolvedPageCount,
            contextSizeTokens = contextSizeTokens,
            maxModelContextSize = maxModelContextSize,
            maxCharsOverride = maxCharsOverride
        )
    }

    private data class ParsedPdfStructure(
        val objects: Map<Int, PdfObject>,
        val rootRef: Int?,
        val isEncrypted: Boolean
    )

    private fun parsePdfObjects(rawText: String, bytes: ByteArray): ParsedPdfStructure {
        val objects = LinkedHashMap<Int, PdfObject>()
        var isEncrypted = false
        var rootRef: Int? = null
        val len = rawText.length
        var i = 0

        while (i < len) {
            val c = rawText[i]
            if (c == '%') {
                i = skipLine(rawText, i)
                continue
            }
            // Check for trailer << ... >>
            if (c == 't' && matchesKeyword(rawText, i, "trailer")) {
                val dictStart = rawText.indexOf("<<", i + 7)
                if (dictStart >= 0 && dictStart - i < 128) {
                    val dictEnd = findMatchingDictEnd(rawText, dictStart)
                    if (dictEnd > dictStart) {
                        val trailerDict = rawText.substring(dictStart, dictEnd)
                        if (hasEncryptEntry(trailerDict)) isEncrypted = true
                        extractIndirectRef(trailerDict, "/Root")?.let { rootRef = it }
                        i = dictEnd
                        continue
                    }
                }
            }
            // Match indirect object header: <objNum> <genNum> obj
            if (c in '0'..'9' && (i == 0 || isPdfDelimiterOrWs(rawText[i - 1]))) {
                val objHeader = tryReadObjHeader(rawText, i)
                if (objHeader != null) {
                    val (objNum, bodyStart) = objHeader
                    val parsedObj = readPdfObjectBody(rawText, bytes, objNum, bodyStart)
                    objects[objNum] = parsedObj.first
                    if (rootRef == null && containsNameToken(parsedObj.first.dictText, "/Catalog")) {
                        rootRef = objNum
                    }
                    if (containsNameToken(parsedObj.first.dictText, "/XRef")) {
                        if (hasEncryptEntry(parsedObj.first.dictText)) isEncrypted = true
                        extractIndirectRef(parsedObj.first.dictText, "/Root")?.let { rootRef = it }
                    }
                    i = parsedObj.second
                    continue
                }
            }
            i++
        }

        return ParsedPdfStructure(objects, rootRef, isEncrypted)
    }

    private fun tryReadObjHeader(s: String, start: Int): Pair<Int, Int>? {
        val len = s.length
        var p = start
        while (p < len && s[p] in '0'..'9') p++
        if (p == start || p - start > 9) return null
        val objNum = s.substring(start, p).toIntOrNull() ?: return null
        val ws1 = p
        while (p < len && isPdfWhitespace(s[p])) p++
        if (p == ws1) return null
        val genStart = p
        while (p < len && s[p] in '0'..'9') p++
        if (p == genStart || p - genStart > 5) return null
        val ws2 = p
        while (p < len && isPdfWhitespace(s[p])) p++
        if (p == ws2) return null
        if (!matchesKeyword(s, p, "obj")) return null
        return objNum to (p + 3)
    }

    private fun readPdfObjectBody(
        rawText: String,
        bytes: ByteArray,
        objNum: Int,
        bodyStart: Int
    ): Pair<PdfObject, Int> {
        val len = rawText.length
        var p = bodyStart
        var dictEndPos = -1
        var streamKeywordPos = -1

        // Scan until `stream` or `endobj` while skipping nested dicts/strings/comments
        var dictDepth = 0
        while (p < len) {
            val ch = rawText[p]
            when {
                ch == '%' -> p = skipLine(rawText, p)
                ch == '(' -> p = skipLiteralString(rawText, p)
                ch == '<' && p + 1 < len && rawText[p + 1] == '<' -> {
                    dictDepth++
                    p += 2
                }
                ch == '>' && p + 1 < len && rawText[p + 1] == '>' -> {
                    dictDepth = (dictDepth - 1).coerceAtLeast(0)
                    p += 2
                    if (dictDepth == 0) dictEndPos = p
                }
                dictDepth == 0 && ch == 's' && matchesKeyword(rawText, p, "stream") -> {
                    streamKeywordPos = p
                    break
                }
                dictDepth == 0 && ch == 'e' && matchesKeyword(rawText, p, "endobj") -> {
                    val dictText = rawText.substring(bodyStart, p).trim()
                    return PdfObject(objNum, dictText, -1, -1) to (p + 6)
                }
                else -> p++
            }
        }

        if (streamKeywordPos < 0) {
            val dictText = rawText.substring(bodyStart, minOf(len, bodyStart + 4096)).trim()
            return PdfObject(objNum, dictText, -1, -1) to len
        }

        val dictText = rawText.substring(
            bodyStart,
            if (dictEndPos in bodyStart..streamKeywordPos) dictEndPos else streamKeywordPos
        ).trim()

        // Advance past `stream` + EOL (\r\n or \n or \r)
        var dataStart = streamKeywordPos + 6
        if (dataStart < len && rawText[dataStart] == '\r') {
            dataStart++
            if (dataStart < len && rawText[dataStart] == '\n') dataStart++
        } else if (dataStart < len && rawText[dataStart] == '\n') {
            dataStart++
        }

        // Use direct /Length when valid and followed closely by `endstream`
        val declaredLen = extractDirectInt(dictText, "/Length")
        var dataEnd = -1
        if (declaredLen != null && declaredLen >= 0 && dataStart + declaredLen <= bytes.size) {
            val probe = dataStart + declaredLen
            val endStreamCheck = skipWhitespace(rawText, probe)
            if (matchesKeyword(rawText, endStreamCheck, "endstream")) {
                dataEnd = probe
            }
        }
        if (dataEnd < 0) {
            val found = rawText.indexOf("endstream", dataStart)
            dataEnd = if (found >= dataStart) {
                var e = found
                if (e > dataStart && rawText[e - 1] == '\n') e--
                if (e > dataStart && rawText[e - 1] == '\r') e--
                e
            } else {
                len
            }
        }

        val afterStream = rawText.indexOf("endstream", dataEnd).let {
            if (it >= 0) it + 9 else len
        }
        val endObjPos = rawText.indexOf("endobj", afterStream)
        val nextPos = if (endObjPos >= 0) endObjPos + 6 else afterStream
        return PdfObject(objNum, dictText, dataStart, dataEnd) to nextPos
    }

    private fun decodePdfStream(
        bytes: ByteArray,
        obj: PdfObject,
        totalBudget: IntArray
    ): ByteArray? {
        if (!obj.hasStream || obj.streamStart < 0 || obj.streamEnd > bytes.size) return null
        val sliceLen = obj.streamEnd - obj.streamStart
        if (sliceLen <= 0) return ByteArray(0)

        val filters = extractFilters(obj.dictText)
        for (f in filters) {
            if (f == "/DCTDecode" || f == "/JPXDecode" || f == "/JBIG2Decode" || f == "/CCITTFaxDecode") {
                return null
            }
        }

        var current = bytes.copyOfRange(obj.streamStart, obj.streamEnd)
        for (filter in filters) {
            val remaining = minOf(
                MAX_PDF_STREAM_BYTES,
                MAX_PDF_TOTAL_DECOMPRESSED_BYTES - totalBudget[0]
            )
            if (remaining <= 0) return null
            current = when (filter) {
                "/FlateDecode", "/Fl" -> {
                    val inflated = inflateBounded(current, remaining) ?: return null
                    totalBudget[0] += inflated.size
                    applyDecodePredictorIfNeeded(inflated, obj.dictText)
                }
                "/ASCIIHexDecode", "/AHx" -> {
                    val decoded = decodeAsciiHex(current, remaining) ?: return null
                    totalBudget[0] += decoded.size
                    decoded
                }
                "/ASCII85Decode", "/A85" -> {
                    val decoded = decodeAscii85(current, remaining) ?: return null
                    totalBudget[0] += decoded.size
                    decoded
                }
                else -> return null
            }
        }
        if (filters.isEmpty()) {
            totalBudget[0] += current.size
            if (totalBudget[0] > MAX_PDF_TOTAL_DECOMPRESSED_BYTES) return null
        }
        return current
    }

    private fun inflateBounded(compressed: ByteArray, maxOutBytes: Int): ByteArray? {
        if (maxOutBytes <= 0) return null
        return inflateOnce(compressed, maxOutBytes, nowrap = false)
            ?: inflateOnce(compressed, maxOutBytes, nowrap = true)
    }

    private fun inflateOnce(compressed: ByteArray, maxOutBytes: Int, nowrap: Boolean): ByteArray? {
        val inflater = Inflater(nowrap)
        return try {
            inflater.setInput(compressed)
            val baos = ByteArrayOutputStream(minOf(compressed.size * 2, 65_536).coerceAtLeast(256))
            val buf = ByteArray(16_384)
            while (!inflater.finished()) {
                val n = inflater.inflate(buf)
                if (n > 0) {
                    if (baos.size() + n > maxOutBytes) return null
                    baos.write(buf, 0, n)
                } else {
                    if (inflater.needsInput() || inflater.needsDictionary()) break
                }
            }
            baos.toByteArray()
        } catch (_: DataFormatException) {
            null
        } finally {
            inflater.end()
        }
    }

    private fun applyDecodePredictorIfNeeded(data: ByteArray, dictText: String): ByteArray {
        val parms = extractSubDict(dictText, "/DecodeParms") ?: return data
        val predictor = extractDirectInt(parms, "/Predictor") ?: return data
        if (predictor <= 1) return data
        val columns = (extractDirectInt(parms, "/Columns") ?: 1).coerceAtLeast(1)
        val colors = (extractDirectInt(parms, "/Colors") ?: 1).coerceIn(1, 4)
        val bpc = (extractDirectInt(parms, "/BitsPerComponent") ?: 8).coerceIn(1, 16)
        val bytesPerPixel = ((colors * bpc + 7) / 8).coerceAtLeast(1)
        val rowBytes = ((columns * colors * bpc + 7) / 8).coerceAtLeast(1)

        if (predictor in 10..15) {
            val stride = rowBytes + 1
            if (data.size < stride) return data
            val rows = data.size / stride
            val out = ByteArray(rows * rowBytes)
            for (r in 0 until rows) {
                val srcOff = r * stride
                val dstOff = r * rowBytes
                val filterType = data[srcOff].toInt() and 0xFF
                for (x in 0 until rowBytes) {
                    val raw = data[srcOff + 1 + x].toInt() and 0xFF
                    val left = if (x >= bytesPerPixel) out[dstOff + x - bytesPerPixel].toInt() and 0xFF else 0
                    val up = if (r > 0) out[dstOff - rowBytes + x].toInt() and 0xFF else 0
                    val upLeft = if (r > 0 && x >= bytesPerPixel) {
                        out[dstOff - rowBytes + x - bytesPerPixel].toInt() and 0xFF
                    } else {
                        0
                    }
                    val recon = when (filterType) {
                        0 -> raw
                        1 -> (raw + left) and 0xFF
                        2 -> (raw + up) and 0xFF
                        3 -> (raw + ((left + up) ushr 1)) and 0xFF
                        4 -> (raw + paethPredictor(left, up, upLeft)) and 0xFF
                        else -> raw
                    }
                    out[dstOff + x] = recon.toByte()
                }
            }
            return out
        }
        return data
    }

    private fun paethPredictor(a: Int, b: Int, c: Int): Int {
        val p = a + b - c
        val pa = abs(p - a)
        val pb = abs(p - b)
        val pc = abs(p - c)
        return when {
            pa <= pb && pa <= pc -> a
            pb <= pc -> b
            else -> c
        }
    }

    private fun decodeAsciiHex(data: ByteArray, maxOutBytes: Int): ByteArray? {
        if (maxOutBytes <= 0) return null
        val out = ByteArrayOutputStream(minOf(data.size / 2, maxOutBytes).coerceAtLeast(16))
        var hi = -1
        for (b in data) {
            val c = b.toInt().toChar()
            if (c == '>') break
            val v = hexValue(c)
            if (v < 0) continue
            if (hi < 0) {
                hi = v
            } else {
                if (out.size() >= maxOutBytes) return null
                out.write((hi shl 4) or v)
                hi = -1
            }
        }
        if (hi >= 0) {
            if (out.size() >= maxOutBytes) return null
            out.write(hi shl 4)
        }
        return out.toByteArray()
    }

    private fun decodeAscii85(data: ByteArray, maxOutBytes: Int): ByteArray? {
        if (maxOutBytes <= 0) return null
        val out = ByteArrayOutputStream(minOf(data.size, maxOutBytes).coerceAtLeast(16))
        val tuple = IntArray(5)
        var count = 0
        var i = 0
        while (i < data.size) {
            val c = data[i].toInt() and 0xFF
            i++
            if (c == '~'.code) break
            if (c <= 32) continue
            if (c == 'z'.code && count == 0) {
                if (out.size() + 4 > maxOutBytes) return null
                out.write(0); out.write(0); out.write(0); out.write(0)
                continue
            }
            if (c !in 33..117) continue
            tuple[count++] = c - 33
            if (count == 5) {
                if (out.size() + 4 > maxOutBytes) return null
                var v = 0L
                for (k in 0 until 5) v = v * 85L + tuple[k]
                out.write(((v shr 24) and 0xFF).toInt())
                out.write(((v shr 16) and 0xFF).toInt())
                out.write(((v shr 8) and 0xFF).toInt())
                out.write((v and 0xFF).toInt())
                count = 0
            }
        }
        if (count > 1) {
            if (out.size() + (count - 1) > maxOutBytes) return null
            for (k in count until 5) tuple[k] = 84
            var v = 0L
            for (k in 0 until 5) v = v * 85L + tuple[k]
            for (k in 0 until count - 1) {
                out.write(((v shr (24 - k * 8)) and 0xFF).toInt())
            }
        }
        return out.toByteArray()
    }

    private fun unpackObjectStream(
        dictText: String,
        streamBytes: ByteArray,
        objects: MutableMap<Int, PdfObject>
    ) {
        val n = extractDirectInt(dictText, "/N") ?: return
        val first = extractDirectInt(dictText, "/First") ?: return
        if (n <= 0 || first < 0 || first > streamBytes.size) return
        val headerStr = String(streamBytes, 0, first, Charsets.ISO_8859_1)
        val nums = Regex("\\d+").findAll(headerStr).mapNotNull { it.value.toIntOrNull() }.toList()
        val count = minOf(n, nums.size / 2)
        val bodyStr = String(streamBytes, first, streamBytes.size - first, Charsets.ISO_8859_1)
        for (idx in 0 until count) {
            val objNum = nums[idx * 2]
            val relStart = nums[idx * 2 + 1]
            val relEnd = if (idx + 1 < count) nums[(idx + 1) * 2 + 1] else bodyStr.length
            if (relStart in 0..bodyStr.length && relEnd in relStart..bodyStr.length) {
                if (!objects.containsKey(objNum)) {
                    objects[objNum] = PdfObject(
                        objNum = objNum,
                        dictText = bodyStr.substring(relStart, relEnd).trim(),
                        streamStart = -1,
                        streamEnd = -1
                    )
                }
            }
        }
    }

    private data class PageEntry(
        val objNum: Int,
        val inheritedFonts: Map<String, PdfFont>,
        val inheritedXObjects: Map<String, Int>
    )

    private fun collectOrderedPages(
        objects: Map<Int, PdfObject>,
        rootRef: Int?,
        resolveResources: (String) -> Pair<Map<String, PdfFont>, Map<String, Int>>
    ): List<PageEntry> {
        val catalogObj = rootRef?.let { objects[it] }
            ?: objects.values.firstOrNull { containsNameToken(it.dictText, "/Catalog") }
        val pagesRootRef = catalogObj?.let { extractIndirectRef(it.dictText, "/Pages") }
            ?: objects.values.firstOrNull { containsNameToken(it.dictText, "/Pages") }?.objNum
            ?: return emptyList()

        val result = ArrayList<PageEntry>()
        val visited = HashSet<Int>()

        fun walk(
            nodeRef: Int,
            inheritedFonts: Map<String, PdfFont>,
            inheritedXObjects: Map<String, Int>,
            depth: Int
        ) {
            if (depth > MAX_PDF_PAGE_TREE_DEPTH || result.size >= 4096 || !visited.add(nodeRef)) return
            val obj = objects[nodeRef] ?: return
            val (nodeFonts, nodeXObjs) = resolveResources(obj.dictText)
            val mergedFonts = if (nodeFonts.isEmpty()) inheritedFonts else inheritedFonts + nodeFonts
            val mergedXObjs = if (nodeXObjs.isEmpty()) inheritedXObjects else inheritedXObjects + nodeXObjs
            val kids = extractIndirectRefsInValue(obj.dictText, "/Kids")
            if (kids.isNotEmpty() && containsNameToken(obj.dictText, "/Pages")) {
                for (kid in kids) walk(kid, mergedFonts, mergedXObjs, depth + 1)
            } else if (containsNameToken(obj.dictText, "/Page") && !containsNameToken(obj.dictText, "/Pages")) {
                result.add(PageEntry(nodeRef, inheritedFonts, inheritedXObjects))
            } else if (kids.isNotEmpty()) {
                for (kid in kids) walk(kid, mergedFonts, mergedXObjs, depth + 1)
            }
        }

        walk(pagesRootRef, emptyMap(), emptyMap(), 0)
        return result
    }

    // ------------------------------------------------------------------ /ToUnicode CMap

    internal fun parseToUnicodeCMap(cmapText: String): PdfCMap? {
        val singleByte = HashMap<Int, String>()
        val doubleByte = HashMap<Int, String>()

        // Parse beginbfchar ... endbfchar
        val bfCharRegex = Regex("beginbfchar\\s*(.*?)\\s*endbfchar", RegexOption.DOT_MATCHES_ALL)
        val hexTokenRegex = Regex("<([0-9A-Fa-f\\s]+)>")
        for (match in bfCharRegex.findAll(cmapText)) {
            val hexes = hexTokenRegex.findAll(match.groupValues[1])
                .map { it.groupValues[1].replace(Regex("\\s+"), "") }
                .toList()
            var idx = 0
            while (idx + 1 < hexes.size) {
                val srcHex = hexes[idx]
                val dstHex = hexes[idx + 1]
                val srcCode = srcHex.toIntOrNull(16)
                val unicode = decodeUtf16BeHex(dstHex)
                if (srcCode != null && unicode.isNotEmpty()) {
                    if (srcHex.length <= 2) {
                        singleByte[srcCode] = unicode
                    } else {
                        doubleByte[srcCode] = unicode
                    }
                }
                idx += 2
            }
        }

        // Parse beginbfrange ... endbfrange
        val bfRangeRegex = Regex("beginbfrange\\s*(.*?)\\s*endbfrange", RegexOption.DOT_MATCHES_ALL)
        val rangeEntryRegex = Regex("<([0-9A-Fa-f\\s]+)>\\s*<([0-9A-Fa-f\\s]+)>\\s*(?:<([0-9A-Fa-f\\s]+)>|\\[([^\\]]*)\\])")
        for (block in bfRangeRegex.findAll(cmapText)) {
            for (entry in rangeEntryRegex.findAll(block.groupValues[1])) {
                val startHex = entry.groupValues[1].replace(Regex("\\s+"), "")
                val endHex = entry.groupValues[2].replace(Regex("\\s+"), "")
                val startCode = startHex.toIntOrNull(16) ?: continue
                val endCode = endHex.toIntOrNull(16) ?: continue
                if (endCode < startCode || endCode - startCode > MAX_CMAP_RANGE_SPAN) continue
                val targetMap = if (startHex.length <= 2 && endHex.length <= 2) singleByte else doubleByte
                val singleDst = entry.groupValues[3].replace(Regex("\\s+"), "")
                val arrayDst = entry.groupValues[4]
                if (singleDst.isNotEmpty()) {
                    val baseUnits = hexToUtf16Units(singleDst)
                    if (baseUnits.isEmpty()) continue
                    for (code in startCode..endCode) {
                        val delta = code - startCode
                        val units = baseUnits.copyOf()
                        units[units.lastIndex] = (units[units.lastIndex] + delta).toChar()
                        targetMap[code] = String(units)
                    }
                } else if (arrayDst.isNotEmpty()) {
                    val items = hexTokenRegex.findAll(arrayDst)
                        .map { it.groupValues[1].replace(Regex("\\s+"), "") }
                        .toList()
                    for (i in items.indices) {
                        val code = startCode + i
                        if (code > endCode) break
                        val unicode = decodeUtf16BeHex(items[i])
                        if (unicode.isNotEmpty()) targetMap[code] = unicode
                    }
                }
            }
        }

        return if (singleByte.isEmpty() && doubleByte.isEmpty()) null else PdfCMap(singleByte, doubleByte)
    }

    private fun hexToUtf16Units(hexRaw: String): CharArray {
        val hex = if (hexRaw.length % 2 == 1) "${hexRaw}0" else hexRaw
        if (hex.length == 2) {
            val v = hex.toIntOrNull(16) ?: return CharArray(0)
            return charArrayOf(v.toChar())
        }
        val unitCount = hex.length / 4
        if (unitCount == 0) return CharArray(0)
        val out = CharArray(unitCount)
        for (i in 0 until unitCount) {
            val v = hex.substring(i * 4, i * 4 + 4).toIntOrNull(16) ?: return CharArray(0)
            out[i] = v.toChar()
        }
        return out
    }

    private fun decodeUtf16BeHex(hexRaw: String): String {
        val units = hexToUtf16Units(hexRaw)
        return if (units.isEmpty()) "" else String(units)
    }

    // ------------------------------------------------------------------ PDF Content Stream Interpreter

    private sealed class PdfToken {
        data class Str(val bytes: ByteArray) : PdfToken()
        data class Num(val value: Double) : PdfToken()
        data class Name(val value: String) : PdfToken()
        data class Arr(val items: List<PdfToken>) : PdfToken()
        data class Op(val name: String) : PdfToken()
    }

    // /Contents streams on the same page share text state and graphics state.
    // Both stacks are capped: operators read only their last few operands, and real
    // documents nest q/Q far less deeply (PDF guidance is 28 levels).
    private class PdfTextState(var activeFont: PdfFont) {
        val operands = ArrayList<PdfToken>(16)
        val savedFonts = ArrayList<PdfFont>()
        var unsavedDepth = 0
        var inText = false
        var lastY: Double? = null
        var curY = 0.0
        var curX = 0.0
    }

    private fun parseContentStreamText(
        streamBytes: ByteArray,
        fonts: Map<String, PdfFont>,
        fallbackFont: PdfFont,
        sink: StringBuilder,
        state: PdfTextState = PdfTextState(fallbackFont),
        onInvokeXObject: (String) -> Unit
    ) = with(state) {
        // Operands do not carry over between content streams, so earlier streams'
        // payloads are not retained; fonts, text position and q/Q state do.
        operands.clear()
        val tokens = tokenizeContentStream(streamBytes)

        fun ensureNewline() {
            if (sink.isNotEmpty() && !sink.endsWith('\n')) {
                sink.append('\n')
            }
        }

        fun ensureSpace() {
            if (sink.isNotEmpty()) {
                val last = sink[sink.length - 1]
                if (!last.isWhitespace()) sink.append(' ')
            }
        }

        for (tok in tokens) {
            if (sink.length >= MAX_FULL_EXTRACT_CHARS) break
            if (tok !is PdfToken.Op) {
                if (operands.size == MAX_PDF_OPERANDS) operands.removeAt(0)
                operands.add(tok)
                continue
            }
            when (tok.name) {
                "q" -> if (savedFonts.size < MAX_PDF_GRAPHICS_DEPTH) savedFonts.add(activeFont) else unsavedDepth++
                "Q" -> if (unsavedDepth > 0) {
                    unsavedDepth--
                } else if (savedFonts.isNotEmpty()) {
                    activeFont = savedFonts.removeAt(savedFonts.lastIndex)
                }
                "BT" -> {
                    inText = true
                    curX = 0.0
                    curY = 0.0
                    lastY = null
                }
                "ET" -> {
                    if (inText) ensureNewline()
                    inText = false
                    lastY = null
                }
                "Tf" -> {
                    val fontName = (operands.firstOrNull { it is PdfToken.Name } as? PdfToken.Name)?.value
                    if (fontName != null) {
                        activeFont = fonts[fontName] ?: fallbackFont
                    }
                }
                "Td", "TD" -> {
                    if (operands.size >= 2) {
                        val tx = (operands[operands.size - 2] as? PdfToken.Num)?.value ?: 0.0
                        val ty = (operands[operands.size - 1] as? PdfToken.Num)?.value ?: 0.0
                        curX += tx
                        curY += ty
                        if (abs(ty) > 0.5) {
                            ensureNewline()
                        } else if (tx > 4.0) {
                            ensureSpace()
                        }
                        lastY = curY
                    }
                }
                "Tm" -> {
                    if (operands.size >= 6) {
                        val newX = (operands[operands.size - 2] as? PdfToken.Num)?.value ?: curX
                        val newY = (operands[operands.size - 1] as? PdfToken.Num)?.value ?: curY
                        val prevY = lastY
                        if (prevY != null && abs(newY - prevY) > 2.0) {
                            ensureNewline()
                        } else if (prevY != null && newX - curX > 4.0) {
                            ensureSpace()
                        }
                        curX = newX
                        curY = newY
                        lastY = newY
                    }
                }
                "T*" -> ensureNewline()
                "Tj" -> {
                    val str = operands.lastOrNull() as? PdfToken.Str
                    if (str != null) {
                        sink.append(decodePdfString(str.bytes, activeFont))
                    }
                }
                "'" -> {
                    ensureNewline()
                    val str = operands.lastOrNull() as? PdfToken.Str
                    if (str != null) {
                        sink.append(decodePdfString(str.bytes, activeFont))
                    }
                }
                "\"" -> {
                    ensureNewline()
                    val str = operands.lastOrNull() as? PdfToken.Str
                    if (str != null) {
                        sink.append(decodePdfString(str.bytes, activeFont))
                    }
                }
                "TJ" -> {
                    val arr = operands.lastOrNull() as? PdfToken.Arr
                    if (arr != null) {
                        for (item in arr.items) {
                            when (item) {
                                is PdfToken.Str -> sink.append(decodePdfString(item.bytes, activeFont))
                                is PdfToken.Num -> {
                                    // Negative adjustment shifts right in PDF text space.
                                    val prevIsCjk = sink.isNotEmpty() && sink[sink.length - 1].code >= 0x2E80
                                    val threshold = if (prevIsCjk) -300.0 else -150.0
                                    if (item.value < threshold) ensureSpace()
                                }
                                else -> Unit
                            }
                        }
                    }
                }
                "Do" -> {
                    val name = (operands.lastOrNull() as? PdfToken.Name)?.value
                    if (name != null) onInvokeXObject(name)
                }
            }
            operands.clear()
        }
    }

    private fun tokenizeContentStream(bytes: ByteArray): List<PdfToken> {
        val tokens = ArrayList<PdfToken>(256)
        val n = bytes.size
        var i = 0

        fun readToken(arrayDepth: Int = 0): PdfToken? {
            while (i < n) {
                while (i < n) {
                    val b = bytes[i].toInt() and 0xFF
                    if (b <= 32) {
                        i++
                        continue
                    }
                    if (b == '%'.code) {
                        while (i < n && bytes[i] != '\n'.code.toByte() && bytes[i] != '\r'.code.toByte()) i++
                        continue
                    }
                    break
                }
                if (i >= n) return null

                val b = bytes[i].toInt() and 0xFF
                when (b) {
                    '('.code -> {
                        val out = ByteArrayOutputStream()
                        i++ // skip '('
                        var depth = 1
                        while (i < n && depth > 0) {
                            val c = bytes[i].toInt() and 0xFF
                            i++
                            when (c) {
                                '\\'.code -> {
                                    if (i >= n) break
                                    val esc = bytes[i].toInt() and 0xFF
                                    i++
                                    when (esc) {
                                        'n'.code -> out.write('\n'.code)
                                        'r'.code -> out.write('\r'.code)
                                        't'.code -> out.write('\t'.code)
                                        'b'.code -> out.write('\b'.code)
                                        'f'.code -> out.write(0x0C)
                                        '('.code, ')'.code, '\\'.code -> out.write(esc)
                                        '\r'.code -> {
                                            if (i < n && bytes[i] == '\n'.code.toByte()) i++
                                        }
                                        '\n'.code -> Unit
                                        in '0'.code..'7'.code -> {
                                            var oct = esc - '0'.code
                                            repeat(2) {
                                                if (i < n) {
                                                    val d = bytes[i].toInt() and 0xFF
                                                    if (d in '0'.code..'7'.code) {
                                                        oct = (oct shl 3) or (d - '0'.code)
                                                        i++
                                                    }
                                                }
                                            }
                                            out.write(oct and 0xFF)
                                        }
                                        else -> out.write(esc)
                                    }
                                }
                                '('.code -> {
                                    depth++
                                    out.write('('.code)
                                }
                                ')'.code -> {
                                    depth--
                                    if (depth > 0) out.write(')'.code)
                                }
                                else -> out.write(c)
                            }
                        }
                        return PdfToken.Str(out.toByteArray())
                    }
                    '<'.code -> {
                        if (i + 1 < n && bytes[i + 1] == '<'.code.toByte()) {
                            // Inline dictionary << ... >> inside content stream: skip iteratively
                            i += 2
                            var depth = 1
                            while (i + 1 < n && depth > 0) {
                                if (bytes[i] == '<'.code.toByte() && bytes[i + 1] == '<'.code.toByte()) {
                                    depth++; i += 2
                                } else if (bytes[i] == '>'.code.toByte() && bytes[i + 1] == '>'.code.toByte()) {
                                    depth--; i += 2
                                } else {
                                    i++
                                }
                            }
                            if (depth > 0) i = n
                            continue
                        } else {
                            i++ // skip '<'
                            val out = ByteArrayOutputStream()
                            var hi = -1
                            while (i < n) {
                                val c = (bytes[i].toInt() and 0xFF).toChar()
                                i++
                                if (c == '>') break
                                val v = hexValue(c)
                                if (v < 0) continue
                                if (hi < 0) hi = v else {
                                    out.write((hi shl 4) or v)
                                    hi = -1
                                }
                            }
                            if (hi >= 0) out.write(hi shl 4)
                            return PdfToken.Str(out.toByteArray())
                        }
                    }
                    '['.code -> {
                        i++
                        if (arrayDepth >= MAX_PDF_ARRAY_DEPTH) {
                            // Deeply nested array: skip balanced brackets iteratively to prevent StackOverflowError
                            var depth = 1
                            while (i < n && depth > 0) {
                                when (bytes[i].toInt() and 0xFF) {
                                    '['.code -> { depth++; i++ }
                                    ']'.code -> { depth--; i++ }
                                    '('.code -> {
                                        i++
                                        var pDepth = 1
                                        while (i < n && pDepth > 0) {
                                            when (bytes[i].toInt() and 0xFF) {
                                                '\\'.code -> i = minOf(n, i + 2)
                                                '('.code -> { pDepth++; i++ }
                                                ')'.code -> { pDepth--; i++ }
                                                else -> i++
                                            }
                                        }
                                    }
                                    else -> i++
                                }
                            }
                            continue
                        }
                        val items = ArrayList<PdfToken>()
                        while (i < n) {
                            while (i < n && (bytes[i].toInt() and 0xFF) <= 32) i++
                            if (i >= n) break
                            if (bytes[i] == ']'.code.toByte()) {
                                i++
                                break
                            }
                            val sub = readToken(arrayDepth + 1)
                            if (sub == null) {
                                if (i < n && bytes[i] == ']'.code.toByte()) i++
                                break
                            }
                            items.add(sub)
                        }
                        return PdfToken.Arr(items)
                    }
                    ']'.code -> {
                        if (arrayDepth > 0) return null
                        i++
                        continue
                    }
                    '/'.code -> {
                        val start = i
                        i++
                        while (i < n && !isPdfDelimiterOrWs((bytes[i].toInt() and 0xFF).toChar())) i++
                        return PdfToken.Name(String(bytes, start, i - start, Charsets.ISO_8859_1))
                    }
                    else -> {
                        val start = i
                        while (i < n && !isPdfDelimiterOrWs((bytes[i].toInt() and 0xFF).toChar())) i++
                        val word = String(bytes, start, i - start, Charsets.ISO_8859_1)
                        if (word.isEmpty()) {
                            i++
                            continue
                        } else {
                            val num = word.toDoubleOrNull()
                            return if (num != null) PdfToken.Num(num) else PdfToken.Op(word)
                        }
                    }
                }
            }
            return null
        }

        while (i < n) {
            val tok = readToken(0) ?: break
            tokens.add(tok)
        }
        return tokens
    }

    private fun decodePdfString(bytes: ByteArray, font: PdfFont): String {
        if (bytes.isEmpty()) return ""
        // Explicit UTF-16BE BOM inside PDF string
        if (bytes.size >= 2 && bytes[0] == 0xFE.toByte() && bytes[1] == 0xFF.toByte()) {
            return String(bytes, 2, bytes.size - 2, Charsets.UTF_16BE)
        }

        val cmap = font.cmap
        val sb = StringBuilder(bytes.size)
        var i = 0
        while (i < bytes.size) {
            val b0 = bytes[i].toInt() and 0xFF
            if (cmap != null) {
                if (cmap.hasDoubleByte && i + 1 < bytes.size) {
                    val code2 = (b0 shl 8) or (bytes[i + 1].toInt() and 0xFF)
                    val mapped2 = cmap.doubleByte[code2]
                    if (mapped2 != null) {
                        sb.append(mapped2)
                        i += 2
                        continue
                    }
                }
                if (cmap.hasSingleByte) {
                    val mapped1 = cmap.singleByte[b0]
                    if (mapped1 != null) {
                        sb.append(mapped1)
                        i++
                        continue
                    }
                }
                if (cmap.hasDoubleByte && !cmap.hasSingleByte && i + 1 < bytes.size) {
                    val code2 = (b0 shl 8) or (bytes[i + 1].toInt() and 0xFF)
                    if (code2 in 0x20..0xFFFD) sb.append(code2.toChar())
                    i += 2
                    continue
                }
            }

            if (font.isIdentity2Byte && i + 1 < bytes.size) {
                val code2 = (b0 shl 8) or (bytes[i + 1].toInt() and 0xFF)
                if (code2 in 0x20..0xFFFD) sb.append(code2.toChar())
                i += 2
                continue
            }

            val diff = font.differences[b0]
            if (diff != null) {
                sb.append(diff)
            } else {
                sb.append(decodeSingleByte(b0, font.isMacRoman))
            }
            i++
        }
        return sb.toString()
    }

    private fun decodeSingleByte(code: Int, macRoman: Boolean): Char {
        if (code in 0x20..0x7E) return code.toChar()
        if (macRoman && code in 0x80..0xFF) return MAC_ROMAN_80_FF[code - 0x80]
        if (!macRoman && code in 0x80..0x9F) {
            return WIN_ANSI_80_9F[code - 0x80]
        }
        if (code == 0x09 || code == 0x0A || code == 0x0D) return code.toChar()
        return if (code in 0xA0..0xFF) code.toChar() else ' '
    }

    private val WIN_ANSI_80_9F = charArrayOf(
        '\u20AC', ' ', '\u201A', '\u0192', '\u201E', '\u2026', '\u2020', '\u2021',
        '\u02C6', '\u2030', '\u0160', '\u2039', '\u0152', ' ', '\u017D', ' ',
        ' ', '\u2018', '\u2019', '\u201C', '\u201D', '\u2022', '\u2013', '\u2014',
        '\u02DC', '\u2122', '\u0161', '\u203A', '\u0153', ' ', '\u017E', '\u0178'
    )

    // Extended Mac OS Roman fallback, including codes undefined by PDF MacRomanEncoding.
    // Preserve legacy glyph mappings for Omega (U+2126), space and currency.
    private const val MAC_ROMAN_80_FF =
        "\u00C4\u00C5\u00C7\u00C9\u00D1\u00D6\u00DC\u00E1\u00E0\u00E2\u00E4\u00E3\u00E5\u00E7\u00E9\u00E8" +
        "\u00EA\u00EB\u00ED\u00EC\u00EE\u00EF\u00F1\u00F3\u00F2\u00F4\u00F6\u00F5\u00FA\u00F9\u00FB\u00FC" +
        "\u2020\u00B0\u00A2\u00A3\u00A7\u2022\u00B6\u00DF\u00AE\u00A9\u2122\u00B4\u00A8\u2260\u00C6\u00D8" +
        "\u221E\u00B1\u2264\u2265\u00A5\u00B5\u2202\u2211\u220F\u03C0\u222B\u00AA\u00BA\u2126\u00E6\u00F8" +
        "\u00BF\u00A1\u00AC\u221A\u0192\u2248\u2206\u00AB\u00BB\u2026\u0020\u00C0\u00C3\u00D5\u0152\u0153" +
        "\u2013\u2014\u201C\u201D\u2018\u2019\u00F7\u25CA\u00FF\u0178\u2044\u00A4\u2039\u203A\uFB01\uFB02" +
        "\u2021\u00B7\u201A\u201E\u2030\u00C2\u00CA\u00C1\u00CB\u00C8\u00CD\u00CE\u00CF\u00CC\u00D3\u00D4" +
        "\uF8FF\u00D2\u00DA\u00DB\u00D9\u0131\u02C6\u02DC\u00AF\u02D8\u02D9\u02DA\u00B8\u02DD\u02DB\u02C7"

    // ------------------------------------------------------------------ PDF Dict Helpers

    private fun isImageObjectDict(dictText: String): Boolean =
        (containsNameToken(dictText, "/Image") && containsNameToken(dictText, "/Subtype")) ||
            containsNameToken(dictText, "/DCTDecode") ||
            containsNameToken(dictText, "/JPXDecode") ||
            containsNameToken(dictText, "/CCITTFaxDecode") ||
            containsNameToken(dictText, "/JBIG2Decode")

    private fun hasEncryptEntry(dictText: String): Boolean {
        var idx = dictText.indexOf("/Encrypt")
        while (idx >= 0) {
            val afterKey = idx + "/Encrypt".length
            if (afterKey == dictText.length || isPdfDelimiterOrWs(dictText[afterKey])) {
                var pos = afterKey
                while (pos < dictText.length && dictText[pos].isWhitespace()) pos++
                if (pos >= dictText.length) return false
                // `/Encrypt null` means unencrypted; any ref, inline `<<...>>` dict, or name means encrypted.
                val rest = dictText.substring(pos)
                if (!rest.startsWith("null", ignoreCase = true) ||
                    (rest.length > 4 && !isPdfDelimiterOrWs(rest[4]))
                ) {
                    return true
                }
            }
            idx = dictText.indexOf("/Encrypt", afterKey)
        }
        return false
    }

    private fun isStandardEncryptDict(dictText: String): Boolean =
        containsNameToken(dictText, "/Standard") &&
            containsNameToken(dictText, "/Filter") &&
            containsNameToken(dictText, "/O") &&
            containsNameToken(dictText, "/U")

    private fun containsNameToken(dictText: String, name: String): Boolean {
        var idx = dictText.indexOf(name)
        while (idx >= 0) {
            val end = idx + name.length
            if (end == dictText.length || isPdfDelimiterOrWs(dictText[end])) return true
            idx = dictText.indexOf(name, idx + 1)
        }
        return false
    }

    private fun extractDirectInt(dictText: String, key: String): Int? {
        val m = Regex("${Regex.escape(key)}\\b\\s+(\\d+)(?!\\s+\\d+\\s+R\\b)").find(dictText)
            ?: return null
        return m.groupValues[1].toIntOrNull()
    }

    private fun extractIndirectRef(dictText: String, key: String): Int? {
        val m = Regex("${Regex.escape(key)}\\b\\s+(\\d+)\\s+\\d+\\s+R\\b").find(dictText)
            ?: return null
        return m.groupValues[1].toIntOrNull()
    }

    private fun extractNameValue(dictText: String, key: String): String? {
        val m = Regex("${Regex.escape(key)}\\b\\s+(/[A-Za-z0-9_+\\-.]+)").find(dictText)
            ?: return null
        return m.groupValues[1]
    }

    private fun extractFilters(dictText: String): List<String> {
        val single = extractNameValue(dictText, "/Filter")
        if (single != null) return listOf(single)
        val arrMatch = Regex("/Filter\\b\\s*\\[([^\\]]*)\\]").find(dictText) ?: return emptyList()
        return Regex("/[A-Za-z0-9_+\\-.]+").findAll(arrMatch.groupValues[1]).map { it.value }.toList()
    }

    private fun extractIndirectRefsInValue(dictText: String, key: String): List<Int> {
        val single = extractIndirectRef(dictText, key)
        if (single != null) return listOf(single)
        val arrMatch = Regex("${Regex.escape(key)}\\b\\s*\\[([^\\]]*)\\]", RegexOption.DOT_MATCHES_ALL)
            .find(dictText) ?: return emptyList()
        return Regex("(\\d+)\\s+\\d+\\s+R\\b")
            .findAll(arrMatch.groupValues[1])
            .mapNotNull { it.groupValues[1].toIntOrNull() }
            .toList()
    }

    private fun extractSubDict(dictText: String, key: String): String? {
        val keyMatch = Regex("${Regex.escape(key)}\\b\\s*<<").find(dictText) ?: return null
        val start = keyMatch.range.last - 1
        val end = findMatchingDictEnd(dictText, start)
        return if (end > start) dictText.substring(start, end) else null
    }

    private fun extractNameToRefEntries(dictText: String): Map<String, Int> {
        val result = LinkedHashMap<String, Int>()
        val m = Regex("(/[A-Za-z0-9_+\\-.]+)\\s+(\\d+)\\s+\\d+\\s+R\\b")
        for (hit in m.findAll(dictText)) {
            hit.groupValues[2].toIntOrNull()?.let { result[hit.groupValues[1]] = it }
        }
        return result
    }

    private fun extractNameToInlineDictEntries(dictText: String): Map<String, String> {
        val result = LinkedHashMap<String, String>()
        val m = Regex("(/[A-Za-z0-9_+\\-.]+)\\s*<<")
        for (hit in m.findAll(dictText)) {
            val start = hit.range.last - 1
            val end = findMatchingDictEnd(dictText, start)
            if (end > start) result[hit.groupValues[1]] = dictText.substring(start, end)
        }
        return result
    }

    private fun parseEncodingDifferences(dictText: String, out: MutableMap<Int, String>) {
        val match = Regex("/Differences\\b\\s*\\[([^\\]]*)\\]", RegexOption.DOT_MATCHES_ALL)
            .find(dictText) ?: return
        var code = 0
        val tokenRegex = Regex("(\\d+)|/([A-Za-z0-9_+\\-.]+)")
        for (hit in tokenRegex.findAll(match.groupValues[1])) {
            if (hit.groupValues[1].isNotEmpty()) {
                code = hit.groupValues[1].toIntOrNull() ?: code
            } else {
                val glyph = hit.groupValues[2]
                glyphNameToString(glyph)?.let { out[code] = it }
                code++
            }
        }
    }

    private fun glyphNameToString(name: String): String? {
        if (name.length == 1) return name
        if (name.startsWith("uni") && name.length >= 7) {
            val cp = name.substring(3, 7).toIntOrNull(16)
            if (cp != null) return cp.toChar().toString()
        }
        return GLYPH_NAMES[name]
    }

    private val GLYPH_NAMES = mapOf(
        "space" to " ",
        "exclam" to "!",
        "quotedbl" to "\"",
        "numbersign" to "#",
        "dollar" to "$",
        "percent" to "%",
        "ampersand" to "&",
        "quotesingle" to "'",
        "parenleft" to "(",
        "parenright" to ")",
        "asterisk" to "*",
        "plus" to "+",
        "comma" to ",",
        "hyphen" to "-",
        "minus" to "-",
        "period" to ".",
        "slash" to "/",
        "zero" to "0", "one" to "1", "two" to "2", "three" to "3", "four" to "4",
        "five" to "5", "six" to "6", "seven" to "7", "eight" to "8", "nine" to "9",
        "colon" to ":",
        "semicolon" to ";",
        "less" to "<",
        "equal" to "=",
        "greater" to ">",
        "question" to "?",
        "at" to "@",
        "bracketleft" to "[",
        "backslash" to "\\",
        "bracketright" to "]",
        "underscore" to "_",
        "quoteleft" to "\u2018",
        "quoteright" to "\u2019",
        "quotedblleft" to "\u201C",
        "quotedblright" to "\u201D",
        "endash" to "\u2013",
        "emdash" to "\u2014",
        "bullet" to "\u2022",
        "ellipsis" to "\u2026",
        "fi" to "fi",
        "fl" to "fl",
        "ff" to "ff",
        "ffi" to "ffi",
        "ffl" to "ffl"
    )

    private fun findMatchingDictEnd(s: String, start: Int): Int {
        if (start + 1 >= s.length || s[start] != '<' || s[start + 1] != '<') return -1
        var depth = 0
        var i = start
        while (i < s.length) {
            val c = s[i]
            when {
                c == '(' -> i = skipLiteralString(s, i)
                c == '%' -> i = skipLine(s, i)
                c == '<' && i + 1 < s.length && s[i + 1] == '<' -> {
                    depth++; i += 2
                }
                c == '>' && i + 1 < s.length && s[i + 1] == '>' -> {
                    depth--; i += 2
                    if (depth == 0) return i
                }
                else -> i++
            }
        }
        return -1
    }

    private fun skipLiteralString(s: String, start: Int): Int {
        var i = start + 1
        var depth = 1
        while (i < s.length && depth > 0) {
            when (s[i]) {
                '\\' -> i += 2
                '(' -> { depth++; i++ }
                ')' -> { depth--; i++ }
                else -> i++
            }
        }
        return i
    }

    private fun skipLine(s: String, start: Int): Int {
        var i = start
        while (i < s.length && s[i] != '\n' && s[i] != '\r') i++
        while (i < s.length && (s[i] == '\n' || s[i] == '\r')) i++
        return i
    }

    private fun skipWhitespace(s: String, start: Int): Int {
        var i = start
        while (i < s.length && isPdfWhitespace(s[i])) i++
        return i
    }

    private fun matchesKeyword(s: String, pos: Int, keyword: String): Boolean {
        val end = pos + keyword.length
        if (pos < 0 || end > s.length) return false
        if (pos > 0 && !isPdfDelimiterOrWs(s[pos - 1])) return false
        if (!s.regionMatches(pos, keyword, 0, keyword.length)) return false
        return end == s.length || isPdfDelimiterOrWs(s[end])
    }

    private fun isPdfWhitespace(c: Char): Boolean =
        c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\u000C' || c == '\u0000'

    private fun isPdfDelimiterOrWs(c: Char): Boolean =
        isPdfWhitespace(c) || c == '(' || c == ')' || c == '<' || c == '>' ||
            c == '[' || c == ']' || c == '{' || c == '}' || c == '/' || c == '%'

    private fun hexValue(c: Char): Int = when (c) {
        in '0'..'9' -> c - '0'
        in 'a'..'f' -> c - 'a' + 10
        in 'A'..'F' -> c - 'A' + 10
        else -> -1
    }

    private fun hasReadableContent(text: String): Boolean {
        var readable = 0
        for (ch in text) {
            if (ch.isLetterOrDigit()) {
                readable++
                if (readable >= 2) return true
            }
        }
        return readable > 0
    }

    // ------------------------------------------------------------------ Normalization & Budgeting

    private fun buildSuccess(
        fileName: String,
        format: DocumentFormat,
        rawBytes: Long,
        normalizedFullText: String,
        pageCount: Int?,
        contextSizeTokens: Int,
        maxModelContextSize: Int,
        maxCharsOverride: Int?
    ): ExtractionResult.Success {
        val boundedFull = if (normalizedFullText.length > MAX_FULL_EXTRACT_CHARS) {
            normalizedFullText.substring(0, MAX_FULL_EXTRACT_CHARS)
        } else {
            normalizedFullText
        }
        val originalChars = normalizedFullText.length
        val originalTokens = estimateTokens(normalizedFullText)
        val tokenBudget = documentTokenBudget(contextSizeTokens)
        val charCap = maxCharsOverride?.coerceAtLeast(1) ?: MAX_FULL_EXTRACT_CHARS
        val fitted = fitTextToBudget(boundedFull, tokenBudget, charCap)
        val wasTruncated = fitted.length < originalChars
        val estTokens = estimateTokens(fitted)
        val recommended = if (wasTruncated) {
            recommendContextSize(originalTokens, contextSizeTokens, maxModelContextSize)
        } else {
            null
        }
        return ExtractionResult.Success(
            ExtractedDocument(
                fileName = fileName,
                format = format,
                rawBytes = rawBytes,
                fullText = boundedFull,
                text = fitted,
                originalCharCount = originalChars,
                extractedCharCount = fitted.length,
                estimatedOriginalTokens = originalTokens,
                estimatedTokens = estTokens,
                pageCount = pageCount,
                wasTruncated = wasTruncated,
                recommendedContextSize = recommended
            )
        )
    }

    internal fun fitTextToBudget(text: String, maxTokens: Int, maxChars: Int): String {
        val charLimited = if (text.length > maxChars) text.substring(0, maxChars) else text
        if (estimateTokens(charLimited) <= maxTokens) {
            return if (charLimited.length < text.length) trimToCleanBoundary(charLimited) else charLimited
        }
        // Scan prefix accumulating token weight cleanly so mixed CJK/ASCII never overshoots.
        var acc = 0L
        val budgetHundredths = maxTokens.toLong() * 100
        var cut = charLimited.length
        for (i in 0 until charLimited.length) {
            acc += tokenWeightHundredths(charLimited[i])
            if (acc > budgetHundredths) {
                cut = i
                break
            }
        }
        if (cut <= 0) return charLimited.take(1)
        return trimToCleanBoundary(charLimited.substring(0, cut))
    }

    private fun trimToCleanBoundary(rawSlice: String): String {
        // A UTF-16 prefix may end between the two halves of a supplementary character.
        val slice = if (rawSlice.lastOrNull()?.isHighSurrogate() == true) rawSlice.dropLast(1) else rawSlice
        if (slice.length < 32) return slice.trimEnd()
        val floor = (slice.length * 85) / 100
        val lastNl = slice.lastIndexOf('\n')
        if (lastNl >= floor) return slice.substring(0, lastNl).trimEnd()
        val lastSpace = slice.lastIndexOf(' ')
        if (lastSpace >= floor) return slice.substring(0, lastSpace).trimEnd()
        return slice.trimEnd()
    }

    internal fun normalizeText(raw: String): String {
        val sb = StringBuilder(minOf(raw.length, MAX_FULL_EXTRACT_CHARS))
        var consecutiveNewlines = 0
        var i = 0
        while (i < raw.length && sb.length < MAX_FULL_EXTRACT_CHARS) {
            val ch = raw[i]
            when {
                ch == '\r' -> {
                    if (i + 1 < raw.length && raw[i + 1] == '\n') i++
                    if (consecutiveNewlines < 2) {
                        sb.append('\n')
                        consecutiveNewlines++
                    }
                }
                ch == '\n' -> {
                    if (consecutiveNewlines < 2) {
                        sb.append('\n')
                        consecutiveNewlines++
                    }
                }
                ch == '\u0000' -> Unit
                ch < ' ' && ch != '\t' -> Unit
                else -> {
                    sb.append(ch)
                    consecutiveNewlines = 0
                }
            }
            i++
        }
        // The character cap (or DOCX SAX cap before normalization) may split a pair.
        if (sb.lastOrNull()?.isHighSurrogate() == true) sb.setLength(sb.length - 1)
        return sb.toString().trim()
    }

    private class TooLargeException(message: String) : Exception(message)

    private fun drainZipEntryBounded(
        zis: ZipInputStream,
        declaredSize: Long,
        remainingBudget: LongArray
    ) {
        if (declaredSize > remainingBudget[0]) {
            throw TooLargeException("Skipped ZIP entry exceeds total decompressed budget")
        }
        val buf = ByteArray(8_192)
        while (true) {
            val n = zis.read(buf)
            if (n < 0) break
            remainingBudget[0] -= n.toLong()
            if (remainingBudget[0] < 0L) {
                throw TooLargeException("Skipped ZIP entries exceeded total decompressed budget")
            }
        }
    }

    private fun readBoundedBytes(input: InputStream, maxBytes: Long): ByteArray {
        val baos = ByteArrayOutputStream()
        val buf = ByteArray(16_384)
        var total = 0L
        while (true) {
            val n = input.read(buf)
            if (n < 0) break
            total += n
            if (total > maxBytes) {
                throw TooLargeException("Input exceeded safety cap of $maxBytes bytes")
            }
            baos.write(buf, 0, n)
        }
        return baos.toByteArray()
    }
}
