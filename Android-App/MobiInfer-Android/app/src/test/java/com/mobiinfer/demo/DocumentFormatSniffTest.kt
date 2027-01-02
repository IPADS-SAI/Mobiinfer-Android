package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream

class DocumentFormatSniffTest {
    @Test
    fun pdfHeaderMentionKeepsExplicitPlainTextFormat() {
        assertTextFormat("notes.txt", DocumentTextExtractor.DocumentFormat.TEXT)
    }

    @Test
    fun pdfHeaderMentionKeepsExplicitMarkdownFormat() {
        assertTextFormat("README.md", DocumentTextExtractor.DocumentFormat.MARKDOWN)
    }

    @Test
    fun pdfHeaderMentionKeepsExplicitCodeFormat() {
        assertTextFormat("inspect.py", DocumentTextExtractor.DocumentFormat.CODE)
    }

    @Test
    fun pdfHeaderMentionKeepsExplicitCsvFormat() {
        assertTextFormat("data.csv", DocumentTextExtractor.DocumentFormat.TEXT)
    }

    @Test
    fun pdfHeaderMentionKeepsExplicitTextMimeType() {
        for (mime in listOf("text/plain", "text/csv")) {
            assertTextFormat("attachment.bin", DocumentTextExtractor.DocumentFormat.TEXT, mime)
        }
    }

    @Test
    fun pdfHeaderMentionKeepsExplicitMarkdownMimeType() {
        assertTextFormat("attachment.bin", DocumentTextExtractor.DocumentFormat.MARKDOWN, "text/markdown")
    }

    @Test
    fun pdfHeaderMentionKeepsExplicitCodeMimeType() {
        for (mime in listOf("application/json", "application/xml", "application/javascript", "application/x-javascript")) {
            assertTextFormat("attachment.bin", DocumentTextExtractor.DocumentFormat.CODE, mime)
        }
    }

    @Test
    fun realPdfWithUnknownExtensionIsStillSniffed() {
        val doc = success(DocumentTextExtractor.extractFromBytes(pdfBytes(), "attachment.bin", "application/octet-stream"))
        assertEquals(DocumentTextExtractor.DocumentFormat.PDF, doc.format)
        assertEquals("PDF CONTENT", doc.text)
        assertEquals(1, doc.pageCount)
        assertFalse(doc.wasTruncated)
    }

    @Test
    fun explicitPdfExtensionAndMimeKeepTheirPrecedence() {
        for ((name, mime) in listOf("attachment.pdf" to "text/plain", "attachment.txt" to "application/pdf")) {
            val doc = success(DocumentTextExtractor.extractFromBytes(pdfBytes(), name, mime))
            assertEquals(DocumentTextExtractor.DocumentFormat.PDF, doc.format)
            assertEquals("PDF CONTENT", doc.text)
        }
    }

    @Test
    fun realPdfDeclaredAsTextIsStillExtracted() {
        for ((name, mime) in listOf("attachment.txt" to "text/plain", "attachment.bin" to "text/plain", "notes.md" to "")) {
            val doc = success(DocumentTextExtractor.extractFromBytes(pdfBytes(), name, mime))
            assertEquals(DocumentTextExtractor.DocumentFormat.PDF, doc.format)
            assertEquals("PDF CONTENT", doc.text)
        }
    }

    @Test
    fun pdfSniffingStillPrecedesConflictingDocxDeclaration() {
        for ((name, mime) in listOf(
            "attachment.docx" to "application/octet-stream",
            "attachment.bin" to "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )) {
            val doc = success(DocumentTextExtractor.extractFromBytes(pdfBytes(), name, mime))
            assertEquals(DocumentTextExtractor.DocumentFormat.PDF, doc.format)
            assertEquals("PDF CONTENT", doc.text)
        }
    }

    private fun assertTextFormat(
        fileName: String,
        format: DocumentTextExtractor.DocumentFormat,
        mimeType: String? = null
    ) {
        for (source in listOf(
            "The PDF header is %PDF-1.7.\nThis is documentation, not PDF data.",
            "Example:\n%PDF-1.7\nKeep this text verbatim.",
            // A file that starts with "%PDF-" is treated as a PDF whatever its name.
        )) {
            val doc = success(DocumentTextExtractor.extractFromBytes(source.toByteArray(), fileName, mimeType))
            assertEquals(format, doc.format)
            assertEquals(source, doc.text)
            assertEquals(source, doc.fullText)
            assertFalse(doc.wasTruncated)
        }
    }

    private fun success(result: DocumentTextExtractor.ExtractionResult): DocumentTextExtractor.ExtractedDocument {
        assertTrue("Expected extraction success: $result", result is DocumentTextExtractor.ExtractionResult.Success)
        return (result as DocumentTextExtractor.ExtractionResult.Success).document
    }

    private fun pdfBytes(): ByteArray {
        val content = "BT /F1 12 Tf 50 700 Td (PDF CONTENT) Tj ET"
        val objects = listOf(
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Count 1 /Kids [3 0 R] /MediaBox [0 0 612 792] >>",
            "<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
            "<< /Length ${content.length} >>\nstream\n$content\nendstream",
        )
        val out = ByteArrayOutputStream()
        fun write(value: String) = out.write(value.toByteArray(Charsets.ISO_8859_1))
        write("%PDF-1.4\n")
        val offsets = objects.mapIndexed { index, value ->
            val offset = out.size()
            write("${index + 1} 0 obj\n$value\nendobj\n")
            offset
        }
        val xref = out.size()
        val size = objects.size + 1
        write("xref\n0 $size\n0000000000 65535 f \n")
        for (offset in offsets) write("${offset.toString().padStart(10, '0')} 00000 n \n")
        write("trailer\n<< /Root 1 0 R /Size $size >>\nstartxref\n$xref\n%%EOF\n")
        return out.toByteArray()
    }
}
