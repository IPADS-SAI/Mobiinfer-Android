package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream

class DocumentPdfExtractionTest {
    @Test
    fun manyPagePdfDoesNotAccumulateTextPastTheGlobalLimit() {
        val pageIds = 10 until 2058
        val line = "Record abcdefghijklmnopqrstuvwxyz ".repeat(7).take(200)
        val contents = "BT /F1 6 Tf 7 TL 50 1500 Td\n" +
            List(200) { "($line) Tj T*" }.joinToString("\n") + "\nET"
        var retainedChars = 0
        val doc = extractPdf(mapOf(
            2 to pages(pageIds.joinToString(" ") { "$it 0 R" }, pageIds.count()).replace("612 792", "1600 1600"),
            5 to stream(contents),
        ) + pageIds.associateWith { page("5 0 R") }) { chars ->
            retainedChars = chars
            // One final page may cross the cap; a second nonempty page preserves headers.
            assertTrue("Retained $chars page characters", chars <= 2 * DocumentTextExtractor.MAX_FULL_EXTRACT_CHARS)
        }
        assertTrue(retainedChars >= DocumentTextExtractor.MAX_FULL_EXTRACT_CHARS)
        assertEquals(2048, doc.pageCount)
        assertTrue(doc.fullText.startsWith("--- Page 1 ---\nRecord"))
        assertTrue(doc.fullText.length <= DocumentTextExtractor.MAX_FULL_EXTRACT_CHARS)
        assertTrue(doc.fullText.length >= DocumentTextExtractor.MAX_FULL_EXTRACT_CHARS - 100)
        assertTrue(doc.wasTruncated)
    }

    @Test
    fun fullFirstPageKeepsExistingSinglePageAndMultiPageHeaderBehavior() {
        val first = "X".repeat(DocumentTextExtractor.MAX_FULL_EXTRACT_CHARS)
        for (lastPage in listOf("", text("SECOND PAGE"))) {
            val doc = extractPdf(mapOf(
                2 to pages("3 0 R 6 0 R", 2),
                5 to stream(text(first)),
                6 to page("7 0 R"),
                7 to stream(lastPage),
            ))
            assertEquals(2, doc.pageCount)
            assertEquals(DocumentTextExtractor.MAX_FULL_EXTRACT_CHARS, doc.fullText.length)
            if (lastPage.isEmpty()) assertTrue(doc.fullText.startsWith("XXXX"))
            else assertTrue(doc.fullText.startsWith("--- Page 1 ---\nXXXX"))
        }
    }

    @Test
    fun resolvesIndirectContentsArrayInPageOrder() {
        val doc = extractPdf(mapOf(
            2 to pages("3 0 R 7 0 R", 2),
            3 to page("5 0 R"),
            5 to "[8 0 R 6 0 R]",
            6 to stream(text("SECOND PART", 680)),
            7 to page("9 0 R"),
            8 to stream(text("FIRST PART")),
            9 to stream(text("LAST PAGE")),
        ))
        assertEquals("--- Page 1 ---\nFIRST PART\nSECOND PART\n\n--- Page 2 ---\nLAST PAGE", doc.text)
        assertEquals(2, doc.pageCount)
        assertFalse(doc.wasTruncated)
    }

    @Test
    fun contentsArrayPreservesSelectedFontBetweenStreams() {
        val doc = extractPdf(mapOf(
            3 to page("[5 0 R 7 0 R]", "/Font << /F1 4 0 R /F2 6 0 R >>"),
            5 to stream("BT /F2 12 Tf 50 700 Td (A) Tj ET"),
            6 to fontB,
            7 to stream("BT 50 680 Td (A) Tj ET"),
        ))
        assertEquals("B\nB", doc.text)
    }

    @Test
    fun contentsArrayDoesNotInsertNewlinesInsideText() {
        val doc = extractPdf(mapOf(
            3 to page("[5 0 R 6 0 R]"),
            5 to stream("BT /F1 12 Tf 50 700 Td (INV-) Tj "),
            6 to stream("(123) Tj ET"),
        ))
        assertEquals("INV-123", doc.text)
    }

    @Test
    fun restoresSelectedFontAfterGraphicsStateRestore() {
        val doc = extractPdf(mapOf(
            3 to page("5 0 R", "/Font << /F1 4 0 R /F2 6 0 R >>"),
            5 to stream("BT /F1 12 Tf 50 700 Td (A) Tj ET q BT /F2 12 Tf 50 680 Td (A) Tj ET Q BT 50 660 Td (A) Tj ET"),
            6 to fontB,
        ))
        assertEquals("A\nB\nA", doc.text)
    }

    @Test
    fun pageStateStacksStayBoundedAcrossTextlessStreams() {
        // Shared per-page state must not grow with hostile textless content.
        val saves = "q ".repeat(20_000).toByteArray()
        val numbers = "1 ".repeat(20_000).toByteArray()
        val (pending, depth) = DocumentTextExtractor.pdfTextStateSizesAfter(List(200) { saves } + List(200) { numbers })
        assertTrue("operands=$pending", pending <= DocumentTextExtractor.MAX_PDF_OPERANDS)
        assertEquals(DocumentTextExtractor.MAX_PDF_GRAPHICS_DEPTH, depth)
    }

    @Test
    fun pendingOperandsDoNotCarryIntoTheNextContentStream() {
        val (pending, _) = DocumentTextExtractor.pdfTextStateSizesAfter(
            listOf("1 2 3 4 5 ".toByteArray(), "6 ".toByteArray()))
        assertEquals(1, pending)
    }

    @Test
    fun graphicsStateDeeperThanTheCapStaysBalanced() {
        val depth = DocumentTextExtractor.MAX_PDF_GRAPHICS_DEPTH + 36
        val doc = extractPdf(mapOf(
            3 to page("5 0 R", "/Font << /F1 4 0 R /F2 6 0 R >>"),
            5 to stream("/F1 12 Tf " + "q /F2 12 Tf ".repeat(depth) + "Q ".repeat(depth) +
                "BT 50 700 Td (A) Tj ET"),
            6 to fontB,
        ))
        assertEquals("A", doc.text)
    }

    @Test
    fun nestedGraphicsStateRestoresFontsInStackOrder() {
        val doc = extractPdf(mapOf(
            3 to page("5 0 R", "/Font << /F1 4 0 R /F2 6 0 R >>"),
            5 to stream("/F1 12 Tf q /F2 12 Tf q /F1 12 Tf Q BT 50 700 Td (A) Tj ET Q BT 50 680 Td (A) Tj ET"),
            6 to fontB,
        ))
        assertEquals("B\nA", doc.text)
    }

    @Test
    fun unmatchedGraphicsStateRestoreKeepsSelectedFont() {
        val doc = extractPdf(mapOf(
            3 to page("5 0 R", "/Font << /F1 4 0 R /F2 6 0 R >>"),
            5 to stream("/F2 12 Tf Q Q BT (A) Tj ET"),
            6 to fontB,
        ))
        assertEquals("B", doc.text)
    }

    @Test
    fun contentsArrayPreservesGraphicsStackBetweenStreams() {
        val doc = extractPdf(mapOf(
            3 to page("[5 0 R 7 0 R]", "/Font << /F1 4 0 R /F2 6 0 R >>"),
            5 to stream("/F1 12 Tf q /F2 12 Tf BT (A) Tj ET"),
            6 to fontB,
            7 to stream("BT (A) Tj ET Q BT (A) Tj ET"),
        ))
        assertEquals("B\nB\nA", doc.text)
    }

    @Test
    fun contentsArrayPreservesTextPositionBetweenStreams() {
        val doc = extractPdf(mapOf(
            3 to page("[5 0 R 6 0 R]"),
            5 to stream("BT /F1 12 Tf 1 0 0 1 50 700 Tm (FIRST) Tj "),
            6 to stream("1 0 0 1 100 700 Tm (SECOND) Tj ET"),
        ))
        assertEquals("FIRST SECOND", doc.text)
    }

    @Test
    fun fontAndGraphicsStackDoNotLeakBetweenPages() {
        val doc = extractPdf(mapOf(
            2 to pages("3 0 R 7 0 R", 2),
            3 to page("5 0 R", "/Font << /F1 4 0 R /F2 6 0 R >>"),
            5 to stream("/F2 12 Tf q BT (A) Tj ET"),
            6 to fontB,
            7 to page("8 0 R"),
            8 to stream("Q BT (A) Tj ET"),
        ))
        assertEquals("--- Page 1 ---\nB\n\n--- Page 2 ---\nA", doc.text)
    }

    @Test
    fun formFontAndGraphicsStackDoNotLeakIntoPage() {
        val doc = extractPdf(mapOf(
            3 to page("5 0 R", "/Font << /F1 4 0 R >> /XObject << /Stamp 6 0 R >>"),
            5 to stream("/F1 12 Tf BT (A) Tj ET /Stamp Do Q BT (A) Tj ET"),
            6 to stream("/F2 12 Tf q BT (A) Tj ET", formResources.replace("/F1 4 0 R", "/F2 7 0 R")),
            7 to fontB,
        ))
        assertEquals("A\nB\nA", doc.text)
    }

    @Test
    fun formGraphicsStackCannotPopPageState() {
        val doc = extractPdf(mapOf(
            3 to page("5 0 R", "/Font << /F1 4 0 R /F2 7 0 R >> /XObject << /Stamp 6 0 R >>"),
            5 to stream("/F1 12 Tf q /F2 12 Tf /Stamp Do BT (A) Tj ET Q BT (A) Tj ET"),
            6 to stream("Q BT /F1 12 Tf (FORM) Tj ET", formResources),
            7 to fontB,
        ))
        assertEquals("FORM\nB\nA", doc.text)
    }

    @Test
    fun manyContentStreamsShareStateWithoutAddingSeparators() {
        val streamIds = 10 until 2058
        val doc = extractPdf(mapOf(
            3 to page("[5 0 R ${streamIds.joinToString(" ") { "$it 0 R" }} 6 0 R]"),
            5 to stream("BT /F1 12 Tf "),
            6 to stream("ET"),
        ) + streamIds.associateWith { stream("(x) Tj ") })
        assertEquals("x".repeat(streamIds.count()), doc.text)
        assertFalse(doc.wasTruncated)
    }

    @Test
    fun decodesMacRomanFontAccents() {
        val doc = extractPdf(mapOf(
            4 to font.replace("WinAnsiEncoding", "MacRomanEncoding"),
            5 to stream(text("caf\\216 d\\216j\\210 vu")),
        ))
        assertEquals("café déjà vu", doc.text)
    }

    @Test
    fun decodesExtendedMacRomanHighBytesIncludingEncodingDictionary() {
        val bytes = ByteArray(128) { (it + 128).toByte() }
        // Fixed extended Mac OS Roman fallback vector, not an exact PDF encoding table.
        // Includes OS-only codes (such as Omega); no optional JVM charset is required.
        val expected = "ÄÅÇÉÑÖÜáàâäãåçéè" +
            "êëíìîïñóòôöõúùûü" +
            "†°¢£§•¶ß®©™´¨≠ÆØ" +
            "∞±≤≥¥µ∂∑∏π∫ªºΩæø" +
            "¿¡¬√ƒ≈∆«»… ÀÃÕŒœ" +
            "–—“”‘’÷◊ÿŸ⁄¤‹›ﬁﬂ" +
            "‡·‚„‰ÂÊÁËÈÍÎÏÌÓÔ" +
            "\uF8FFÒÚÛÙıˆ˜¯˘˙˚¸˝˛ˇ"
        val doc = extractPdf(mapOf(
            4 to font.replace("/WinAnsiEncoding", "<< /BaseEncoding /MacRomanEncoding >>"),
            5 to stream(text(String(bytes, Charsets.ISO_8859_1))),
        ))
        assertEquals(expected, doc.text)
    }

    @Test
    fun explicitEncodingDifferencesOverrideMacRoman() {
        val doc = extractPdf(mapOf(
            4 to font.replace("/WinAnsiEncoding", "<< /BaseEncoding /MacRomanEncoding /Differences [142 /X] >>"),
            5 to stream(text("caf\\216")),
        ))
        assertEquals("cafX", doc.text)
    }

    @Test
    fun blankPdfPagesDoNotRenumberLaterPageLabels() {
        val doc = extractPdf(mapOf(
            2 to pages("3 0 R 6 0 R 7 0 R", 3),
            3 to page("5 0 R"),
            5 to stream(text("FIRST PAGE")),
            6 to page("8 0 R"),
            7 to page("9 0 R"),
            8 to stream(""),
            9 to stream(text("THIRD PAGE")),
        ))
        assertEquals("--- Page 1 ---\nFIRST PAGE\n\n--- Page 3 ---\nTHIRD PAGE", doc.text)
        assertEquals(3, doc.pageCount)
    }

    @Test
    fun leadingBlankPageKeepsOriginalPageNumbers() {
        val doc = extractPdf(mapOf(
            2 to pages("3 0 R 6 0 R 7 0 R", 3),
            5 to stream(""),
            6 to page("8 0 R"),
            7 to page("9 0 R"),
            8 to stream(text("SECOND PAGE")),
            9 to stream(text("THIRD PAGE")),
        ))
        assertEquals("--- Page 2 ---\nSECOND PAGE\n\n--- Page 3 ---\nTHIRD PAGE", doc.text)
        assertEquals(3, doc.pageCount)
    }

    @Test
    fun onlyNonemptyPageKeepsExistingHeaderlessFormat() {
        val doc = extractPdf(mapOf(
            2 to pages("3 0 R 6 0 R 7 0 R", 3),
            5 to stream(""),
            6 to page("8 0 R"),
            7 to page("9 0 R"),
            8 to stream(text("SECOND PAGE")),
            9 to stream(""),
        ))
        assertEquals("SECOND PAGE", doc.text)
        assertEquals(3, doc.pageCount)
    }

    private fun success(result: DocumentTextExtractor.ExtractionResult): DocumentTextExtractor.ExtractedDocument {
        assertTrue("Expected extraction success: $result", result is DocumentTextExtractor.ExtractionResult.Success)
        return (result as DocumentTextExtractor.ExtractionResult.Success).document
    }

    private val font = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
    private val fontB = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding << /Type /Encoding /BaseEncoding /WinAnsiEncoding /Differences [65 /B] >> >>"
    private val formResources = "/Type /XObject /Subtype /Form /BBox [0 0 100 30] /Resources << /Font << /F1 4 0 R >> >>"
    private fun pages(kids: String = "3 0 R", count: Int = 1) =
        "<< /Type /Pages /Count $count /Kids [$kids] /MediaBox [0 0 612 792] >>"
    private fun page(contents: String, resources: String = "/Font << /F1 4 0 R >>") =
        "<< /Type /Page /Parent 2 0 R /Resources << $resources >> /Contents $contents >>"
    private fun text(value: String, y: Int = 700) = "BT /F1 12 Tf 1 0 0 1 50 $y Tm ($value) Tj ET"
    private fun stream(value: String, extras: String = "") = "<< /Length ${value.length} $extras >>\nstream\n$value\nendstream"

    /** Complete xref/trailer, so fixtures can also be checked by independent PDF readers. */
    private fun extractPdf(
        overrides: Map<Int, String>,
        fileName: String = "fixture.pdf",
        onPageTextRetained: ((Int) -> Unit)? = null
    ): DocumentTextExtractor.ExtractedDocument {
        val objects = mapOf(1 to "<< /Type /Catalog /Pages 2 0 R >>", 2 to pages(), 3 to page("5 0 R"), 4 to font) + overrides
        val out = ByteArrayOutputStream()
        fun write(value: String) = out.write(value.toByteArray(Charsets.ISO_8859_1))
        write("%PDF-1.4\n")
        val offsets = mutableMapOf<Int, Int>()
        for ((num, value) in objects.toSortedMap()) {
            offsets[num] = out.size()
            write("$num 0 obj\n$value\nendobj\n")
        }
        val xref = out.size()
        val size = objects.keys.max() + 1
        write("xref\n0 $size\n0000000000 65535 f \n")
        for (num in 1 until size) {
            val offset = offsets[num]
            write(if (offset == null) "0000000000 00000 f \n" else "${offset.toString().padStart(10, '0')} 00000 n \n")
        }
        write("trailer\n<< /Root 1 0 R /Size $size >>\nstartxref\n$xref\n%%EOF\n")
        return success(if (onPageTextRetained == null) {
            DocumentTextExtractor.extractFromBytes(out.toByteArray(), fileName)
        } else {
            DocumentTextExtractor.extractPdf(
                out.toByteArray(), fileName, ModelPrefsStore.DEFAULT_CONTEXT_SIZE,
                ModelPrefsStore.DEFAULT_CONTEXT_SIZE, null, onPageTextRetained
            )
        })
    }
}
