package com.mobiinfer.demo

import org.junit.Assert.*
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.nio.CharBuffer
import java.nio.charset.CodingErrorAction
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class DocumentTextIntegrityTest {
    @Test
    fun docxPreservesNonBreakingHyphenInPartNumber() {
        val doc = extractDocx("<w:p><w:r><w:t>Part AC</w:t><w:noBreakHyphen/><w:t>123</w:t></w:r></w:p>")
        assertEquals("Part AC\u2011123", doc.text)
        assertFalse(doc.wasTruncated)
        assertTrue(DocumentTextExtractor.buildPrompt(doc, "Which part?", "Summarize").contains(doc.text))
    }

    @Test
    fun docxNonBreakingHyphenIsTextWithinTableParagraph() {
        val doc = extractDocx("<w:tbl><w:tr><w:tc><w:p><w:r><w:noBreakHyphen/></w:r></w:p><w:p><w:r><w:t>Next</w:t></w:r></w:p></w:tc></w:tr></w:tbl>")
        assertEquals("\u2011 Next", doc.text)
    }

    @Test
    fun docxDoesNotRestoreNonBreakingHyphenInDeletedRun() {
        val doc = extractDocx("""
            <w:p><w:del w:id="1" w:author="Reviewer" w:date="2027-01-01T00:00:00Z">
              <w:r><w:delText>AC</w:delText><w:noBreakHyphen/><w:delText>123</w:delText></w:r>
            </w:del><w:r><w:t>Replacement</w:t></w:r></w:p>
        """.trimIndent())
        assertEquals("Replacement", doc.text)
    }

    @Test
    fun docxTabStopDefinitionsDoNotInsertTextTabs() {
        val doc = extractDocx("""
            <w:p><w:r><w:t>Header</w:t></w:r></w:p>
            <w:p><w:pPr><w:tabs><w:tab w:val="left" w:pos="720"/><w:tab w:val="right" w:pos="9000"/></w:tabs></w:pPr>
              <w:r><w:t>Item</w:t><w:tab/><w:t>Value</w:t></w:r></w:p>
        """.trimIndent())
        assertEquals("Header\nItem\tValue", doc.text)
    }

    @Test
    fun docxTabStopOnlyParagraphDoesNotAddCellContent() {
        val doc = extractDocx("""
            <w:tbl><w:tr><w:tc>
              <w:p><w:r><w:t>First</w:t></w:r></w:p>
              <w:p><w:pPr><w:tabs><w:tab w:val="clear" w:pos="720"/></w:tabs></w:pPr></w:p>
              <w:p><w:r><w:t>Last</w:t></w:r></w:p>
            </w:tc></w:tr></w:tbl>
        """.trimIndent())
        assertEquals("First Last", doc.text)
    }

    @Test
    fun defaultContextTruncationPreservesUnicodeInTextAndDocx() {
        val source = "A" + "\uD840\uDC00".repeat(20_000)
        for (doc in listOf(extractText(source), extractDocx("<w:p><w:r><w:t>$source</w:t></w:r></w:p>"))) {
            assertTrue(doc.wasTruncated)
            assertEquals(source, doc.fullText)
            assertValidUnicode(doc.text)
            assertTrue(source.startsWith(doc.text))
            assertEquals(doc.text.length, doc.extractedCharCount)
            assertTrue(doc.estimatedTokens <= DocumentTextExtractor.documentTokenBudget(ModelPrefsStore.DEFAULT_CONTEXT_SIZE))
            assertValidUnicode(DocumentTextExtractor.buildPrompt(doc, "Summarize", "Summarize"))
        }
    }

    @Test
    fun contextRefitPreservesUnicode() {
        val source = "A" + "\uD840\uDC00".repeat(20_000)
        val original = extractText(source)
        for (context in listOf(4096, 8192, 16384, 32768)) {
            val refitted = original.refitToContext(context)
            assertValidUnicode(refitted.text)
            assertTrue(source.startsWith(refitted.text))
            assertEquals(refitted.text.length, refitted.extractedCharCount)
        }
    }

    @Test
    fun characterLimitPreservesUnicodeForShortAndLongPrefixes() {
        for (prefix in listOf("A", "A".repeat(40))) {
            val source = prefix + "\uD83D\uDE00" + "tail"
            val doc = success(DocumentTextExtractor.extractFromBytes(source.toByteArray(), "text.txt", maxCharsOverride = prefix.length + 1))
            assertEquals(prefix, doc.text)
            assertTrue(doc.wasTruncated)
            assertValidUnicode(doc.text)
        }
    }

    @Test
    fun fullTextCapPreservesUnicodeInPlainText() {
        val prefix = "A".repeat(DocumentTextExtractor.MAX_FULL_EXTRACT_CHARS - 1)
        val doc = extractText(prefix + "\uD840\uDC00TAIL")
        assertEquals(prefix, doc.fullText)
        assertValidUnicode(doc.fullText)
        assertTrue(doc.wasTruncated)
    }

    @Test
    fun fullTextCapPreservesUnicodeInDocxSaxOutput() {
        val prefix = "A".repeat(DocumentTextExtractor.MAX_FULL_EXTRACT_CHARS - 1)
        val doc = extractDocx("<w:p><w:r><w:t>$prefix\uD840\uDC00TAIL</w:t></w:r></w:p>")
        assertEquals(prefix, doc.fullText)
        assertValidUnicode(doc.fullText)
        assertTrue(doc.wasTruncated)
    }

    @Test
    fun completeSupplementaryCharacterAtCapIsRetained() {
        val text = "A".repeat(DocumentTextExtractor.MAX_FULL_EXTRACT_CHARS - 2) + "\uD840\uDC00"
        assertEquals(text, DocumentTextExtractor.normalizeText(text + "TAIL"))
        val short = "A\uD83D\uDE00"
        assertEquals(short, success(DocumentTextExtractor.extractFromBytes((short + "tail").toByteArray(), "text.txt", maxCharsOverride = short.length)).text)
        assertEquals(short, extractText(short).text)
    }

    private fun extractText(text: String) = success(DocumentTextExtractor.extractFromBytes(text.toByteArray(), "text.txt"))

    private fun extractDocx(body: String): DocumentTextExtractor.ExtractedDocument {
        val entries = linkedMapOf(
            "[Content_Types].xml" to """<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>""",
            "_rels/.rels" to """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>""",
            "word/document.xml" to """<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>$body<w:sectPr/></w:body></w:document>""",
        )
        val bytes = ByteArrayOutputStream()
        ZipOutputStream(bytes).use { zip ->
            for ((name, contents) in entries) {
                zip.putNextEntry(ZipEntry(name))
                zip.write(contents.toByteArray())
                zip.closeEntry()
            }
        }
        return success(DocumentTextExtractor.extractFromBytes(bytes.toByteArray(), "document.docx"))
    }

    private fun success(result: DocumentTextExtractor.ExtractionResult): DocumentTextExtractor.ExtractedDocument {
        assertTrue("Expected extraction success: $result", result is DocumentTextExtractor.ExtractionResult.Success)
        return (result as DocumentTextExtractor.ExtractionResult.Success).document
    }

    private fun assertValidUnicode(text: String) {
        Charsets.UTF_8.newEncoder()
            .onMalformedInput(CodingErrorAction.REPORT)
            .onUnmappableCharacter(CodingErrorAction.REPORT)
            .encode(CharBuffer.wrap(text))
    }
}
