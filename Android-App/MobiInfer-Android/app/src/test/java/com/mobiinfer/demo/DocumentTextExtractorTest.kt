package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.nio.charset.Charset
import java.util.zip.Deflater
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class DocumentTextExtractorTest {

    // ------------------------------------------------------------------ Plain text & encodings

    @Test
    fun extractsUtf8WithBomAndCodeFiles() {
        val text = "Hello MobiInfer!\r\n第二行中文内容。\r\n\r\n\r\nThird line."
        val bom = byteArrayOf(0xEF.toByte(), 0xBB.toByte(), 0xBF.toByte())
        val bytes = bom + text.toByteArray(Charsets.UTF_8)

        val result = DocumentTextExtractor.extractFromBytes(bytes, "notes.txt")
        assertTrue(result is DocumentTextExtractor.ExtractionResult.Success)
        val doc = (result as DocumentTextExtractor.ExtractionResult.Success).document
        assertEquals(DocumentTextExtractor.DocumentFormat.TEXT, doc.format)
        assertEquals("Hello MobiInfer!\n第二行中文内容。\n\nThird line.", doc.text)
        assertFalse(doc.wasTruncated)
        assertNull(doc.pageCount)
        assertTrue(doc.estimatedTokens > 0)

        val ktRes = DocumentTextExtractor.extractFromBytes(
            "fun main() = println(\"hi\")".toByteArray(Charsets.UTF_8),
            "Main.kt"
        )
        assertTrue(ktRes is DocumentTextExtractor.ExtractionResult.Success)
        assertEquals(
            DocumentTextExtractor.DocumentFormat.CODE,
            (ktRes as DocumentTextExtractor.ExtractionResult.Success).document.format
        )
    }

    @Test
    fun fallsBackToGbkForChinesePlainText() {
        val chinese = "端侧大模型离线文档问答测试：支持 GBK 编码文本文件。"
        val gbkBytes = chinese.toByteArray(Charset.forName("GB18030"))

        val result = DocumentTextExtractor.extractFromBytes(gbkBytes, "report.txt")
        assertTrue("Expected GBK fallback success, got $result", result is DocumentTextExtractor.ExtractionResult.Success)
        val doc = (result as DocumentTextExtractor.ExtractionResult.Success).document
        assertEquals(chinese, doc.text)
    }

    @Test
    fun decodesUtf16LeWithBom() {
        val sample = "UTF-16 测试文档"
        val bom = byteArrayOf(0xFF.toByte(), 0xFE.toByte())
        val bytes = bom + sample.toByteArray(Charsets.UTF_16LE)

        val result = DocumentTextExtractor.extractFromBytes(bytes, "memo.md")
        assertTrue(result is DocumentTextExtractor.ExtractionResult.Success)
        val doc = (result as DocumentTextExtractor.ExtractionResult.Success).document
        assertEquals(DocumentTextExtractor.DocumentFormat.MARKDOWN, doc.format)
        assertEquals(sample, doc.text)
    }

    @Test
    fun rejectsBinaryAndUnsupportedFormats() {
        val bin = ByteArray(256) { if (it % 4 == 0) 0 else it.toByte() }
        val res1 = DocumentTextExtractor.extractFromBytes(bin, "archive.bin")
        assertTrue(res1 is DocumentTextExtractor.ExtractionResult.Failure)
        assertEquals(
            DocumentTextExtractor.ExtractionErrorCode.UNSUPPORTED_FORMAT,
            (res1 as DocumentTextExtractor.ExtractionResult.Failure).code
        )

        val res2 = DocumentTextExtractor.extractFromBytes(bin, "fake.txt")
        assertTrue(res2 is DocumentTextExtractor.ExtractionResult.Failure)
        assertEquals(
            DocumentTextExtractor.ExtractionErrorCode.UNSUPPORTED_FORMAT,
            (res2 as DocumentTextExtractor.ExtractionResult.Failure).code
        )

        // Legacy binary .doc OLE2 header
        val ole2 = byteArrayOf(
            0xD0.toByte(), 0xCF.toByte(), 0x11.toByte(), 0xE0.toByte(),
            0xA1.toByte(), 0xB1.toByte(), 0x1A.toByte(), 0xE1.toByte()
        )
        val legacyDoc = DocumentTextExtractor.extractFromBytes(ole2, "old.doc")
        assertEquals(
            DocumentTextExtractor.ExtractionErrorCode.UNSUPPORTED_FORMAT,
            (legacyDoc as DocumentTextExtractor.ExtractionResult.Failure).code
        )
        val encryptedDocx = DocumentTextExtractor.extractFromBytes(ole2, "secret.docx")
        assertEquals(
            DocumentTextExtractor.ExtractionErrorCode.ENCRYPTED_OR_PROTECTED,
            (encryptedDocx as DocumentTextExtractor.ExtractionResult.Failure).code
        )
    }

    // ------------------------------------------------------------------ DOCX

    @Test
    fun extractsDocxParagraphsTabsBreaksAndTables() {
        val xml = """
            <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
            <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
              <w:body>
                <w:p><w:r><w:t>季度总结报告</w:t></w:r></w:p>
                <w:p>
                  <w:r><w:t>项目</w:t><w:tab/><w:t>MobiInfer</w:t><w:br/><w:t>状态：正常</w:t></w:r>
                </w:p>
                <w:tbl>
                  <w:tr>
                    <w:tc><w:p><w:r><w:t>指标</w:t></w:r></w:p></w:tc>
                    <w:tc><w:p><w:r><w:t>数值</w:t></w:r></w:p></w:tc>
                  </w:tr>
                  <w:tr>
                    <w:tc><w:p><w:r><w:t>Prefill</w:t></w:r></w:p></w:tc>
                    <w:tc><w:p><w:r><w:t>520 tok/s</w:t></w:r></w:p></w:tc>
                  </w:tr>
                </w:tbl>
              </w:body>
            </w:document>
        """.trimIndent()
        val docxBytes = buildZip(mapOf("word/document.xml" to xml.toByteArray(Charsets.UTF_8)))

        val result = DocumentTextExtractor.extractFromBytes(docxBytes, "summary.docx")
        assertTrue("Expected DOCX success, got $result", result is DocumentTextExtractor.ExtractionResult.Success)
        val doc = (result as DocumentTextExtractor.ExtractionResult.Success).document
        assertEquals(DocumentTextExtractor.DocumentFormat.DOCX, doc.format)
        assertTrue(doc.text.contains("季度总结报告"))
        assertTrue(doc.text.contains("项目\tMobiInfer\n状态：正常"))
        assertTrue(doc.text.contains("指标\t数值"))
        assertTrue(doc.text.contains("Prefill\t520 tok/s"))
    }

    @Test
    fun rejectsDocxZipBombWithoutOom() {
        // Compress > 16 MiB of repetitive XML bytes into a tiny ~20 KB zip payload
        val bombChunk = "<w:p><w:r><w:t>${"A".repeat(1024)}</w:t></w:r></w:p>".toByteArray(Charsets.UTF_8)
        val baos = ByteArrayOutputStream()
        ZipOutputStream(baos).use { zos ->
            zos.putNextEntry(ZipEntry("word/document.xml"))
            zos.write("<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:body>".toByteArray())
            var written = 0
            while (written <= DocumentTextExtractor.MAX_DOCX_XML_BYTES + 65_536) {
                zos.write(bombChunk)
                written += bombChunk.size
            }
            zos.write("</w:body></w:document>".toByteArray())
            zos.closeEntry()
        }
        val zipBytes = baos.toByteArray()
        assertTrue("Zip bomb payload should be tiny on disk", zipBytes.size < 256 * 1024)

        val result = DocumentTextExtractor.extractFromBytes(zipBytes, "bomb.docx")
        assertTrue(result is DocumentTextExtractor.ExtractionResult.Failure)
        assertEquals(
            DocumentTextExtractor.ExtractionErrorCode.FILE_TOO_LARGE,
            (result as DocumentTextExtractor.ExtractionResult.Failure).code
        )
    }

    // ------------------------------------------------------------------ PDF

    @Test
    fun extractsUncompressedMultiPagePdfWithTextOperators() {
        val page1Stream = """
            BT
            /F1 12 Tf
            72 720 Td
            (Hello \(PDF\) World!) Tj
            0 -16 Td
            [(On-device) -220 (Q&A) -220 (works!)] TJ
            (Second line via quote) '
            ET
        """.trimIndent()
        val page2Stream = """
            BT
            /F1 12 Tf
            1 0 0 1 72 720 Tm
            (Page two summary \101\102\103) Tj
            ET
        """.trimIndent()

        val pdfBytes = buildSyntheticPdf(
            listOf(
                1 to "<< /Type /Catalog /Pages 2 0 R >>",
                2 to "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 /Resources << /Font << /F1 5 0 R >> >> >>",
                3 to "<< /Type /Page /Parent 2 0 R /Contents 6 0 R >>",
                4 to "<< /Type /Page /Parent 2 0 R /Contents 7 0 R >>",
                5 to "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
            ),
            streams = listOf(
                Triple(6, "<< >>", page1Stream.toByteArray(Charsets.ISO_8859_1)),
                Triple(7, "<< >>", page2Stream.toByteArray(Charsets.ISO_8859_1))
            )
        )

        val result = DocumentTextExtractor.extractFromBytes(pdfBytes, "handbook.pdf")
        assertTrue("Expected PDF success, got $result", result is DocumentTextExtractor.ExtractionResult.Success)
        val doc = (result as DocumentTextExtractor.ExtractionResult.Success).document
        assertEquals(DocumentTextExtractor.DocumentFormat.PDF, doc.format)
        assertEquals(2, doc.pageCount)
        assertTrue(doc.text.contains("Hello (PDF) World!"))
        assertTrue(doc.text.contains("On-device Q&A works!"))
        assertTrue(doc.text.contains("Second line via quote"))
        assertTrue(doc.text.contains("--- Page 2 ---"))
        assertTrue(doc.text.contains("Page two summary ABC"))
    }

    @Test
    fun extractsFlateDecodedPdfWithChineseToUnicodeCMap() {
        val cmap = """
            /CIDInit /ProcSet findresource begin
            12 dict begin
            begincmap
            1 begincodespacerange
            <0000> <FFFF>
            endcodespacerange
            4 beginbfchar
            <0001> <4E2D>
            <0002> <6587>
            <0003> <6D4B>
            <0004> <8BD5>
            endbfchar
            2 beginbfrange
            <0010> <0012> <0041>
            <0020> <0021> [<00660069> <0066006C>]
            endbfrange
            endcmap
            end
            end
        """.trimIndent()
        val content = """
            BT
            /F1 12 Tf
            72 720 Td
            <0001000200030004> Tj
            0 -18 Td
            [<001000110012> -250 <00200021>] TJ
            ET
        """.trimIndent()

        val compressedCMap = deflate(cmap.toByteArray(Charsets.ISO_8859_1))
        val compressedContent = deflate(content.toByteArray(Charsets.ISO_8859_1))

        val pdfBytes = buildSyntheticPdf(
            listOf(
                1 to "<< /Type /Catalog /Pages 2 0 R >>",
                2 to "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                3 to "<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /Contents 6 0 R >>",
                4 to "<< /Type /Font /Subtype /Type0 /Encoding /Identity-H /ToUnicode 5 0 R >>"
            ),
            streams = listOf(
                Triple(5, "<< /Filter /FlateDecode >>", compressedCMap),
                Triple(6, "<< /Filter /FlateDecode >>", compressedContent)
            )
        )

        val result = DocumentTextExtractor.extractFromBytes(pdfBytes, "chinese_report.pdf")
        assertTrue("Expected Chinese Flate PDF success, got $result", result is DocumentTextExtractor.ExtractionResult.Success)
        val doc = (result as DocumentTextExtractor.ExtractionResult.Success).document
        assertEquals(1, doc.pageCount)
        assertTrue("Expected 中文测试 in: ${doc.text}", doc.text.contains("中文测试"))
        assertTrue("Expected ABC fifl in: ${doc.text}", doc.text.contains("ABC fifl"))
    }

    @Test
    fun extractsPdf15ObjectStreamPackedPagesAndFonts() {
        val obj3Body = "<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        val obj4Body = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
        val header = "3 0 4 ${obj3Body.length + 1} "
        val objStmPayload = (header + obj3Body + " " + obj4Body).toByteArray(Charsets.ISO_8859_1)
        val content = "BT /F1 12 Tf 72 700 Td (From PDF 1.5 ObjStm!) Tj ET".toByteArray(Charsets.ISO_8859_1)

        val pdfBytes = buildSyntheticPdf(
            listOf(
                1 to "<< /Type /Catalog /Pages 2 0 R >>",
                2 to "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"
            ),
            streams = listOf(
                Triple(5, "<< /Filter /FlateDecode >>", deflate(content)),
                Triple(
                    10,
                    "<< /Type /ObjStm /N 2 /First ${header.length} /Filter /FlateDecode >>",
                    deflate(objStmPayload)
                )
            )
        )

        val result = DocumentTextExtractor.extractFromBytes(pdfBytes, "modern.pdf")
        assertTrue("Expected ObjStm PDF success, got $result", result is DocumentTextExtractor.ExtractionResult.Success)
        val doc = (result as DocumentTextExtractor.ExtractionResult.Success).document
        assertTrue(doc.text.contains("From PDF 1.5 ObjStm!"))
    }

    @Test
    fun detectsEncryptedAndScannedImageOnlyPdfsGracefully() {
        val encryptedPdf = buildSyntheticPdf(
            listOf(
                1 to "<< /Type /Catalog /Pages 2 0 R >>",
                2 to "<< /Type /Pages /Kids [] /Count 0 >>",
                9 to "<< /Filter /Standard /V 2 /R 3 >>"
            ),
            streams = emptyList(),
            trailerExtra = "/Encrypt 9 0 R"
        )
        val encRes = DocumentTextExtractor.extractFromBytes(encryptedPdf, "locked.pdf")
        assertTrue(encRes is DocumentTextExtractor.ExtractionResult.Failure)
        assertEquals(
            DocumentTextExtractor.ExtractionErrorCode.ENCRYPTED_OR_PROTECTED,
            (encRes as DocumentTextExtractor.ExtractionResult.Failure).code
        )

        val scannedPdf = buildSyntheticPdf(
            listOf(
                1 to "<< /Type /Catalog /Pages 2 0 R >>",
                2 to "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                3 to "<< /Type /Page /Parent 2 0 R /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>"
            ),
            streams = listOf(
                Triple(4, "<< /Type /XObject /Subtype /Image /Width 100 /Height 100 /Filter /DCTDecode >>", byteArrayOf(0xFF.toByte(), 0xD8.toByte(), 0xFF.toByte())),
                Triple(5, "<< >>", "q 100 0 0 100 0 0 cm /Im0 Do Q".toByteArray(Charsets.ISO_8859_1))
            )
        )
        val scanRes = DocumentTextExtractor.extractFromBytes(scannedPdf, "scan.pdf")
        assertTrue(scanRes is DocumentTextExtractor.ExtractionResult.Failure)
        assertEquals(
            DocumentTextExtractor.ExtractionErrorCode.PDF_SCANNED_OR_IMAGE_ONLY,
            (scanRes as DocumentTextExtractor.ExtractionResult.Failure).code
        )
    }

    // ------------------------------------------------------------------ Sizing, Truncation & Prompt Builder

    @Test
    fun rejectsOversizedFileHintAndStream() {
        val overHint = DocumentTextExtractor.extract(
            inputStream = ByteArrayInputStream("small".toByteArray()),
            fileName = "huge.txt",
            rawSizeHint = DocumentTextExtractor.MAX_RAW_FILE_BYTES + 1L
        )
        assertEquals(
            DocumentTextExtractor.ExtractionErrorCode.FILE_TOO_LARGE,
            (overHint as DocumentTextExtractor.ExtractionResult.Failure).code
        )
    }

    @Test
    fun truncatesToContextWindowRecommendsLargerContextAndRefitsCleanly() {
        // ~20,000 Chinese chars -> ~17,000 estimated tokens -> exceeds 4K (3,072 budget), fits in 32K (28,672 budget)
        val paragraph = "这是一段用于测试超长上下文截断与推荐逻辑的中文文档正文内容。\n"
        val bigText = paragraph.repeat(700)
        val result = DocumentTextExtractor.extractFromBytes(
            bytes = bigText.toByteArray(Charsets.UTF_8),
            fileName = "long_paper.txt",
            contextSizeTokens = 4096,
            maxModelContextSize = 131072
        )
        assertTrue(result is DocumentTextExtractor.ExtractionResult.Success)
        val doc4k = (result as DocumentTextExtractor.ExtractionResult.Success).document
        assertTrue(doc4k.wasTruncated)
        assertTrue(doc4k.extractedCharCount < doc4k.originalCharCount)
        assertTrue(doc4k.estimatedTokens <= DocumentTextExtractor.documentTokenBudget(4096))
        assertEquals(32768, doc4k.recommendedContextSize)

        // When user raises context window to 32K and returns, refit restores the full text cleanly!
        val doc32k = doc4k.refitToContext(contextSizeTokens = 32768, maxModelContextSize = 131072)
        assertFalse(doc32k.wasTruncated)
        assertEquals(doc32k.originalCharCount, doc32k.extractedCharCount)
        assertNull(doc32k.recommendedContextSize)
    }

    @Test
    fun buildsCleanWrappedPromptAndDefaultQuestionAndReplaysInHistory() {
        val res = DocumentTextExtractor.extractFromBytes(
            bytes = "Key finding: Q8_0 KV cuts memory by 50%.".toByteArray(Charsets.UTF_8),
            fileName = "paper \"v1\".txt",
            contextSizeTokens = 4096
        ) as DocumentTextExtractor.ExtractionResult.Success
        val doc = res.document

        val promptWithQuestion = DocumentTextExtractor.buildPrompt(
            document = doc,
            userQuestion = "What is the key finding?",
            defaultQuestion = "请总结这份文档的核心内容"
        )
        assertTrue(promptWithQuestion.startsWith("<document name=\"paper _v1_.txt\">\n"))
        assertTrue(promptWithQuestion.contains("Key finding: Q8_0 KV cuts memory by 50%."))
        assertTrue(promptWithQuestion.endsWith("</document>\n\nWhat is the key finding?"))

        val promptDefault = DocumentTextExtractor.buildPrompt(
            document = doc,
            userQuestion = "   ",
            defaultQuestion = "请总结这份文档的核心内容"
        )
        assertTrue(promptDefault.endsWith("</document>\n\n请总结这份文档的核心内容"))

        // ConversationStore replays promptText while keeping autoTitle concise
        val userMsg = ChatMessage.UserMessage(
            id = 1L,
            text = "What is the key finding?",
            documentName = "paper.txt",
            documentMeta = "TXT · 39 B · ~12 tokens",
            promptText = promptWithQuestion
        )
        val turns = ConversationStore.toHistoryTurns(listOf(userMsg))
        assertEquals(1, turns.size)
        assertEquals(promptWithQuestion, turns[0].text)
        assertEquals("What is the key finding?", ConversationStore.autoTitle(listOf(userMsg)))
    }

    @Test
    fun extractsPdfFormXObjectAndAsciiHexAndDoubleQuoteOperator() {
        val formStream = "BT /F1 12 Tf 10 20 Td (Inside Form XObject) Tj ET".toByteArray(Charsets.ISO_8859_1)
        val hexEncodedForm = formStream.joinToString("") { "%02X".format(it.toInt() and 0xFF) } + ">"
        val mainStream = "BT /F1 12 Tf 72 720 Td (Header) Tj 0 0 (Quoted line) \" ET /Fm1 Do"
            .toByteArray(Charsets.ISO_8859_1)

        val pdfBytes = buildSyntheticPdf(
            listOf(
                1 to "<< /Type /Catalog /Pages 2 0 R >>",
                2 to "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                3 to "<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> /XObject << /Fm1 5 0 R >> >> /Contents 6 0 R >>",
                4 to "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
            ),
            streams = listOf(
                Triple(5, "<< /Type /XObject /Subtype /Form /Filter /ASCIIHexDecode >>", hexEncodedForm.toByteArray(Charsets.ISO_8859_1)),
                Triple(6, "<< >>", mainStream)
            )
        )

        val res = DocumentTextExtractor.extractFromBytes(pdfBytes, "xobj.pdf")
        assertTrue("Expected Form XObject PDF success, got $res", res is DocumentTextExtractor.ExtractionResult.Success)
        val doc = (res as DocumentTextExtractor.ExtractionResult.Success).document
        assertTrue(doc.text.contains("Header"))
        assertTrue(doc.text.contains("Quoted line"))
        assertTrue(doc.text.contains("Inside Form XObject"))
    }

    @Test
    fun rejectsEmptyFilesAndHandlesDocxXxeSafely() {
        val emptyTxt = DocumentTextExtractor.extractFromBytes("   \n\t  ".toByteArray(), "blank.txt")
        assertEquals(
            DocumentTextExtractor.ExtractionErrorCode.EMPTY_CONTENT,
            (emptyTxt as DocumentTextExtractor.ExtractionResult.Failure).code
        )

        val xxeXml = """
            <?xml version="1.0" encoding="UTF-8"?>
            <!DOCTYPE foo [ <!ENTITY xxe SYSTEM "file:///etc/passwd"> ]>
            <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
              <w:body><w:p><w:r><w:t>&xxe;</w:t></w:r></w:p></w:body>
            </w:document>
        """.trimIndent()
        val xxeDocx = buildZip(mapOf("word/document.xml" to xxeXml.toByteArray(Charsets.UTF_8)))
        val res = DocumentTextExtractor.extractFromBytes(xxeDocx, "xxe.docx")
        assertTrue("XXE payload must never expand external entities", res is DocumentTextExtractor.ExtractionResult.Failure)

        // Billion Laughs (UTF-8 and UTF-16LE) rejected before SAX parsing
        val billionLaughs = """
            <?xml version="1.0"?>
            <!DOCTYPE lolz [
              <!ENTITY lol "lol">
              <!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">
            ]>
            <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
              <w:body><w:p><w:r><w:t>&lol2;</w:t></w:r></w:p></w:body>
            </w:document>
        """.trimIndent()
        val blUtf8 = buildZip(mapOf("word/document.xml" to billionLaughs.toByteArray(Charsets.UTF_8)))
        assertEquals(
            DocumentTextExtractor.ExtractionErrorCode.CORRUPTED_FILE,
            (DocumentTextExtractor.extractFromBytes(blUtf8, "lol.docx") as DocumentTextExtractor.ExtractionResult.Failure).code
        )
        val blUtf16 = buildZip(
            mapOf(
                "word/document.xml" to (byteArrayOf(0xFF.toByte(), 0xFE.toByte()) + billionLaughs.toByteArray(Charsets.UTF_16LE))
            )
        )
        assertEquals(
            DocumentTextExtractor.ExtractionErrorCode.CORRUPTED_FILE,
            (DocumentTextExtractor.extractFromBytes(blUtf16, "lol16.docx") as DocumentTextExtractor.ExtractionResult.Failure).code
        )
    }

    @Test
    fun rejectsDocxSkippedEntryZipBomb() {
        val baos = ByteArrayOutputStream()
        ZipOutputStream(baos).use { zos ->
            // Place a >32 MiB highly-compressible dummy entry BEFORE word/document.xml
            zos.putNextEntry(ZipEntry("word/media/bomb.bin"))
            val zeros = ByteArray(65_536)
            var written = 0L
            while (written <= DocumentTextExtractor.MAX_ZIP_TOTAL_DECOMPRESSED_BYTES + 131_072L) {
                zos.write(zeros)
                written += zeros.size
            }
            zos.closeEntry()
            zos.putNextEntry(ZipEntry("word/document.xml"))
            zos.write(
                "<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:body><w:p><w:r><w:t>Hidden</w:t></w:r></w:p></w:body></w:document>"
                    .toByteArray(Charsets.UTF_8)
            )
            zos.closeEntry()
        }
        val payload = baos.toByteArray()
        assertTrue("Skipped-entry bomb should be tiny compressed", payload.size < 256 * 1024)

        val res = DocumentTextExtractor.extractFromBytes(payload, "skipped_bomb.docx")
        assertTrue(res is DocumentTextExtractor.ExtractionResult.Failure)
        assertEquals(
            DocumentTextExtractor.ExtractionErrorCode.FILE_TOO_LARGE,
            (res as DocumentTextExtractor.ExtractionResult.Failure).code
        )
    }

    @Test
    fun blocksPdfFlateAndAscii85Bombs() {
        // 1) FlateDecode bomb (> 8 MiB uncompressed from ~10 KB compressed)
        val bigRaw = ByteArray(DocumentTextExtractor.MAX_PDF_STREAM_BYTES + 131_072) { 'A'.code.toByte() }
        val compressedBomb = deflate(bigRaw)
        assertTrue(compressedBomb.size < 128 * 1024)
        val flateBombPdf = buildSyntheticPdf(
            listOf(
                1 to "<< /Type /Catalog /Pages 2 0 R >>",
                2 to "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                3 to "<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>"
            ),
            streams = listOf(Triple(4, "<< /Filter /FlateDecode >>", compressedBomb))
        )
        val flateRes = DocumentTextExtractor.extractFromBytes(flateBombPdf, "flate_bomb.pdf")
        assertTrue("Flate bomb must fail cleanly without OOM", flateRes is DocumentTextExtractor.ExtractionResult.Failure)

        // 2) ASCII85Decode 'z'-bomb (each 'z' expands 1 byte -> 4 zero bytes; 2.2M 'z' -> 8.8 MiB > 8 MiB cap)
        val zCount = (DocumentTextExtractor.MAX_PDF_STREAM_BYTES / 4) + 1024
        val zBomb = ByteArray(zCount + 2) { 'z'.code.toByte() }.apply {
            this[zCount] = '~'.code.toByte()
            this[zCount + 1] = '>'.code.toByte()
        }
        val a85BombPdf = buildSyntheticPdf(
            listOf(
                1 to "<< /Type /Catalog /Pages 2 0 R >>",
                2 to "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                3 to "<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>"
            ),
            streams = listOf(Triple(4, "<< /Filter /ASCII85Decode >>", zBomb))
        )
        val a85Res = DocumentTextExtractor.extractFromBytes(a85BombPdf, "a85_bomb.pdf")
        assertTrue("ASCII85 z-bomb must fail cleanly without OOM", a85Res is DocumentTextExtractor.ExtractionResult.Failure)
    }

    @Test
    fun survivesDeepNestedPdfArraysAndDeepPagesChainWithoutStackOverflow() {
        // Deeply nested '[' + stray ']' + inline dicts followed by valid text
        val nestedContent = (
            "[".repeat(5000) + "]".repeat(5000) +
                "]".repeat(5000) +
                "<<>>".repeat(2000) +
                "\nBT /F1 12 Tf 72 700 Td (Survived deep tokens!) Tj ET"
            ).toByteArray(Charsets.ISO_8859_1)

        val deepArrayPdf = buildSyntheticPdf(
            listOf(
                1 to "<< /Type /Catalog /Pages 2 0 R >>",
                2 to "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                3 to "<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>"
            ),
            streams = listOf(Triple(4, "<< >>", nestedContent))
        )
        val arrRes = DocumentTextExtractor.extractFromBytes(deepArrayPdf, "deep_arrays.pdf")
        assertTrue("Expected safe parse after deep brackets, got $arrRes", arrRes is DocumentTextExtractor.ExtractionResult.Success)
        assertTrue((arrRes as DocumentTextExtractor.ExtractionResult.Success).document.text.contains("Survived deep tokens!"))

        // Deep /Pages tree chain (> 64 levels, 200 levels) must terminate without StackOverflowError
        val objects = mutableListOf<Pair<Int, String>>()
        objects.add(1 to "<< /Type /Catalog /Pages 2 0 R >>")
        val depth = 200
        for (node in 2 until 2 + depth) {
            objects.add(node to "<< /Type /Pages /Kids [${node + 1} 0 R] /Count 1 >>")
        }
        val leafPage = 2 + depth
        val contentObj = leafPage + 1
        objects.add(leafPage to "<< /Type /Page /Parent ${leafPage - 1} 0 R /Contents $contentObj 0 R >>")

        val deepPagesPdf = buildSyntheticPdf(
            objects = objects,
            streams = listOf(
                Triple(contentObj, "<< >>", "BT (Fallback stream text) Tj ET".toByteArray(Charsets.ISO_8859_1))
            )
        )
        // Must not throw StackOverflowError; fallback stream scan still extracts cleanly
        val pagesRes = DocumentTextExtractor.extractFromBytes(deepPagesPdf, "deep_pages.pdf")
        assertTrue("Expected non-crashing result on deep /Pages chain, got $pagesRes", pagesRes is DocumentTextExtractor.ExtractionResult.Success)
    }

    @Test
    fun chatAdapterDiffDetectsDocumentBadgeChanges() {
        val diff = ChatAdapter.DiffCallback()
        val base = ChatMessage.UserMessage(
            id = 42L,
            text = "Summarize this",
            documentName = "a.pdf",
            documentMeta = "PDF · 10 KB · ~1K tokens"
        )
        assertTrue(diff.areContentsTheSame(base, base.copy()))
        assertFalse(diff.areContentsTheSame(base, base.copy(documentName = "b.pdf")))
        assertFalse(diff.areContentsTheSame(base, base.copy(documentMeta = "PDF · 10 KB · ~2K tokens")))
        assertFalse(diff.areContentsTheSame(base, base.copy(documentName = null)))
    }

    @Test
    fun detectsInlineAndStandaloneEncryptedPdfsAndScannedPagesWithoutText() {
        // 1) Inline /Encrypt<<...>> dictionary without whitespace in trailer
        val inlineEncPdf = buildSyntheticPdf(
            listOf(
                1 to "<< /Type /Catalog /Pages 2 0 R >>",
                2 to "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                3 to "<< /Type /Page /Parent 2 0 R >>"
            ),
            streams = emptyList(),
            trailerExtra = "/Encrypt<< /Filter /Standard /V 4 >>"
        )
        val inlineEncRes = DocumentTextExtractor.extractFromBytes(inlineEncPdf, "inline_enc.pdf")
        assertTrue(inlineEncRes is DocumentTextExtractor.ExtractionResult.Failure)
        assertEquals(
            DocumentTextExtractor.ExtractionErrorCode.ENCRYPTED_OR_PROTECTED,
            (inlineEncRes as DocumentTextExtractor.ExtractionResult.Failure).code
        )

        // 2) Standalone Standard encryption dictionary object (incremental/linearized PDF)
        val standaloneEncPdf = buildSyntheticPdf(
            listOf(
                1 to "<< /Type /Catalog /Pages 2 0 R >>",
                2 to "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                3 to "<< /Type /Page /Parent 2 0 R >>",
                4 to "<< /Filter /Standard /V 4 /R 4 /O <AABB> /U <CCDD> >>"
            ),
            streams = emptyList()
        )
        val standaloneEncRes = DocumentTextExtractor.extractFromBytes(standaloneEncPdf, "standalone_enc.pdf")
        assertTrue(standaloneEncRes is DocumentTextExtractor.ExtractionResult.Failure)
        assertEquals(
            DocumentTextExtractor.ExtractionErrorCode.ENCRYPTED_OR_PROTECTED,
            (standaloneEncRes as DocumentTextExtractor.ExtractionResult.Failure).code
        )

        // 3) Scanned multi-page PDF with pages & /DCTDecode (or inline BI/EI image) and 0 extractable text
        val scannedPagesPdf = buildSyntheticPdf(
            listOf(
                1 to "<< /Type /Catalog /Pages 2 0 R >>",
                2 to "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
                3 to "<< /Type /Page /Parent 2 0 R /Contents 5 0 R >>",
                4 to "<< /Type /Page /Parent 2 0 R /Contents 5 0 R >>"
            ),
            streams = listOf(
                Triple(5, "<< >>", "q 600 0 0 800 0 0 cm BI /W 1 /H 1 /CS /G /BPC 8 ID \u0000 EI Q".toByteArray(Charsets.ISO_8859_1))
            )
        )
        val scannedRes = DocumentTextExtractor.extractFromBytes(scannedPagesPdf, "scanned_inline.pdf")
        assertTrue(scannedRes is DocumentTextExtractor.ExtractionResult.Failure)
        assertEquals(
            DocumentTextExtractor.ExtractionErrorCode.PDF_SCANNED_OR_IMAGE_ONLY,
            (scannedRes as DocumentTextExtractor.ExtractionResult.Failure).code
        )

        // 4) Explicit `/Encrypt null` is unencrypted and extracts normally
        val nullEncPdf = buildSyntheticPdf(
            listOf(
                1 to "<< /Type /Catalog /Pages 2 0 R >>",
                2 to "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                3 to "<< /Type /Page /Parent 2 0 R /Contents 4 0 R >>"
            ),
            streams = listOf(
                Triple(4, "<< >>", "BT (Plain unencrypted PDF) Tj ET".toByteArray(Charsets.ISO_8859_1))
            ),
            trailerExtra = "/Encrypt null"
        )
        val nullEncRes = DocumentTextExtractor.extractFromBytes(nullEncPdf, "unencrypted.pdf")
        assertTrue("Expected /Encrypt null PDF to succeed, got $nullEncRes", nullEncRes is DocumentTextExtractor.ExtractionResult.Success)
        assertEquals(1, (nullEncRes as DocumentTextExtractor.ExtractionResult.Success).document.pageCount)
    }

    // ------------------------------------------------------------------ Helpers

    private fun buildZip(entries: Map<String, ByteArray>): ByteArray {
        val baos = ByteArrayOutputStream()
        ZipOutputStream(baos).use { zos ->
            for ((name, data) in entries) {
                zos.putNextEntry(ZipEntry(name))
                zos.write(data)
                zos.closeEntry()
            }
        }
        return baos.toByteArray()
    }

    private fun deflate(input: ByteArray): ByteArray {
        val deflater = Deflater()
        deflater.setInput(input)
        deflater.finish()
        val out = ByteArrayOutputStream(input.size)
        val buf = ByteArray(4096)
        while (!deflater.finished()) {
            val n = deflater.deflate(buf)
            if (n > 0) out.write(buf, 0, n)
        }
        deflater.end()
        return out.toByteArray()
    }

    private fun buildSyntheticPdf(
        objects: List<Pair<Int, String>>,
        streams: List<Triple<Int, String, ByteArray>>,
        trailerExtra: String = ""
    ): ByteArray {
        val out = ByteArrayOutputStream()
        fun writeAscii(s: String) = out.write(s.toByteArray(Charsets.ISO_8859_1))

        writeAscii("%PDF-1.5\n%\u00E2\u00E3\u00CF\u00D3\n")
        for ((num, body) in objects) {
            writeAscii("$num 0 obj\n$body\nendobj\n")
        }
        for ((num, dictRaw, data) in streams) {
            val trimmed = dictRaw.trim()
            val inner = if (trimmed.startsWith("<<") && trimmed.endsWith(">>")) {
                trimmed.substring(2, trimmed.length - 2).trim()
            } else {
                trimmed
            }
            val dict = "<< $inner /Length ${data.size} >>"
            writeAscii("$num 0 obj\n$dict\nstream\n")
            out.write(data)
            writeAscii("\nendstream\nendobj\n")
        }
        writeAscii("trailer\n<< /Root 1 0 R $trailerExtra >>\n%%EOF\n")
        return out.toByteArray()
    }
}
