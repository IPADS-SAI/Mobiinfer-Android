package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream

class MediaAttachmentHelperTest {

    private fun buildTiffWithOrientation(
        orientation: Int?,
        littleEndian: Boolean,
        entryCountOverride: Int? = null,
    ): ByteArray {
        val out = ByteArrayOutputStream()
        fun writeU16(v: Int) {
            if (littleEndian) {
                out.write(v and 0xFF)
                out.write((v ushr 8) and 0xFF)
            } else {
                out.write((v ushr 8) and 0xFF)
                out.write(v and 0xFF)
            }
        }
        fun writeU32(v: Int) {
            if (littleEndian) {
                out.write(v and 0xFF)
                out.write((v ushr 8) and 0xFF)
                out.write((v ushr 16) and 0xFF)
                out.write((v ushr 24) and 0xFF)
            } else {
                out.write((v ushr 24) and 0xFF)
                out.write((v ushr 16) and 0xFF)
                out.write((v ushr 8) and 0xFF)
                out.write(v and 0xFF)
            }
        }
        if (littleEndian) {
            out.write('I'.code)
            out.write('I'.code)
        } else {
            out.write('M'.code)
            out.write('M'.code)
        }
        writeU16(0x002A)
        writeU32(8) // IFD0 offset
        val count = entryCountOverride ?: 1
        writeU16(count)
        if (entryCountOverride != null && entryCountOverride > 1) {
            // Fill dummy non-orientation tags up to entryCountOverride - 1, then optional orientation at the end
            for (i in 0 until entryCountOverride - 1) {
                writeU16(0x010F)
                writeU16(2)
                writeU32(1)
                writeU32(0)
            }
            if (orientation != null) {
                writeU16(0x0112)
                writeU16(3)
                writeU32(1)
                writeU16(orientation)
                writeU16(0)
            } else {
                writeU16(0x010F)
                writeU16(2)
                writeU32(1)
                writeU32(0)
            }
        } else if (orientation != null) {
            writeU16(0x0112) // Orientation tag
            writeU16(3) // SHORT
            writeU32(1) // count=1
            writeU16(orientation)
            writeU16(0)
        } else {
            writeU16(0x010F) // Make tag
            writeU16(2) // ASCII
            writeU32(1)
            writeU32(0)
        }
        writeU32(0) // next IFD
        return out.toByteArray()
    }

    private fun buildSyntheticJpeg(
        sofMarker: Int = 0xC0,
        precision: Int = 8,
        width: Int = 1920,
        height: Int = 1080,
        components: Int = 3,
        samplingFactors: IntArray? = null,
        quantTables: IntArray? = null,
        extraSofTailBytes: Int = 0,
        exifOrientation: Int? = null,
        exifLittleEndian: Boolean = true,
        exifEntryCountOverride: Int? = null,
        corruptExif: Boolean = false,
        extraApp0Segments: Int = 0,
        includeSos: Boolean = true,
        padBytes: Int = 0,
    ): ByteArray {
        val out = ByteArrayOutputStream()
        out.write(0xFF)
        out.write(0xD8) // SOI

        repeat(extraApp0Segments) {
            out.write(0xFF)
            out.write(0xE0)
            out.write(0x00)
            out.write(0x04)
            out.write(0x00)
            out.write(0x00)
        }

        if (corruptExif) {
            val payload = byteArrayOf('E'.code.toByte(), 'x'.code.toByte(), 'i'.code.toByte(), 'f'.code.toByte(), 0, 0, 0x12, 0x34)
            val segLen = payload.size + 2
            out.write(0xFF)
            out.write(0xE1)
            out.write((segLen ushr 8) and 0xFF)
            out.write(segLen and 0xFF)
            out.write(payload)
        } else if (exifOrientation != null || exifEntryCountOverride != null) {
            val tiff = buildTiffWithOrientation(exifOrientation, exifLittleEndian, exifEntryCountOverride)
            val segLen = 2 + 6 + tiff.size
            out.write(0xFF)
            out.write(0xE1) // APP1
            out.write((segLen ushr 8) and 0xFF)
            out.write(segLen and 0xFF)
            out.write(byteArrayOf('E'.code.toByte(), 'x'.code.toByte(), 'i'.code.toByte(), 'f'.code.toByte(), 0, 0))
            out.write(tiff)
        }

        // SOF segment
        val sofPayloadLen = 6 + components * 3 + extraSofTailBytes
        val sofSegLen = sofPayloadLen + 2
        out.write(0xFF)
        out.write(sofMarker)
        out.write((sofSegLen ushr 8) and 0xFF)
        out.write(sofSegLen and 0xFF)
        out.write(precision)
        out.write((height ushr 8) and 0xFF)
        out.write(height and 0xFF)
        out.write((width ushr 8) and 0xFF)
        out.write(width and 0xFF)
        out.write(components)
        repeat(components) { idx ->
            out.write(idx + 1)
            out.write(samplingFactors?.getOrNull(idx) ?: 0x11)
            out.write(quantTables?.getOrNull(idx) ?: 0)
        }
        if (extraSofTailBytes > 0) {
            out.write(ByteArray(extraSofTailBytes))
        }

        if (includeSos) {
            out.write(0xFF)
            out.write(0xDA)
            out.write(0x00)
            out.write(0x04)
            out.write(0x00)
            out.write(0x00)
            if (padBytes > 0) {
                out.write(ByteArray(padBytes))
            }
            out.write(0xFF)
            out.write(0xD9)
        }
        return out.toByteArray()
    }

    private fun buildSyntheticPng(
        width: Int = 1920,
        height: Int = 1080,
        bitDepth: Int = 8,
        colorType: Int = 2,
        compression: Int = 0,
        filter: Int = 0,
        exifOrientation: Int? = null,
        exifAfterIdat: Boolean = false,
        littleEndian: Boolean = false,
        prependCgbiChunk: Boolean = false,
        idatCount: Int = 1,
        includeIend: Boolean = true,
    ): ByteArray {
        val out = ByteArrayOutputStream()
        out.write(byteArrayOf(0x89.toByte(), 'P'.code.toByte(), 'N'.code.toByte(), 'G'.code.toByte(), 0x0D, 0x0A, 0x1A, 0x0A))
        fun writeChunk(type: String, data: ByteArray) {
            val len = data.size
            out.write((len ushr 24) and 0xFF)
            out.write((len ushr 16) and 0xFF)
            out.write((len ushr 8) and 0xFF)
            out.write(len and 0xFF)
            out.write(type.toByteArray(Charsets.US_ASCII))
            out.write(data)
            out.write(ByteArray(4)) // dummy CRC
        }
        if (prependCgbiChunk) {
            writeChunk("CgBI", byteArrayOf(0x30, 0x00, 0x20, 0x06))
        }
        val ihdr = ByteArray(13).apply {
            this[0] = ((width ushr 24) and 0xFF).toByte()
            this[1] = ((width ushr 16) and 0xFF).toByte()
            this[2] = ((width ushr 8) and 0xFF).toByte()
            this[3] = (width and 0xFF).toByte()
            this[4] = ((height ushr 24) and 0xFF).toByte()
            this[5] = ((height ushr 16) and 0xFF).toByte()
            this[6] = ((height ushr 8) and 0xFF).toByte()
            this[7] = (height and 0xFF).toByte()
            this[8] = bitDepth.toByte()
            this[9] = colorType.toByte()
            this[10] = compression.toByte()
            this[11] = filter.toByte()
            this[12] = 0
        }
        writeChunk("IHDR", ihdr)
        if (exifOrientation != null && !exifAfterIdat) {
            writeChunk("eXIf", buildTiffWithOrientation(exifOrientation, littleEndian))
        }
        repeat(idatCount) {
            writeChunk("IDAT", byteArrayOf(0x78, 0x9C.toByte()))
        }
        if (exifOrientation != null && exifAfterIdat) {
            writeChunk("eXIf", buildTiffWithOrientation(exifOrientation, littleEndian))
        }
        if (includeIend) {
            writeChunk("IEND", ByteArray(0))
        }
        return out.toByteArray()
    }

    @Test
    fun passthroughBaselineAndProgressiveJpegWithoutRotation() {
        val baselineJpeg = buildSyntheticJpeg(sofMarker = 0xC0, exifOrientation = null)
        val plan1 = MediaAttachmentHelper.decideImageEncodePlan(
            rawBytes = baselineJpeg,
            sampleSize = 1,
            decodedWidth = 1920,
            decodedHeight = 1080,
            scaledWidth = 1920,
            scaledHeight = 1080,
        )
        assertEquals(MediaAttachmentHelper.ImageEncodeAction.PASSTHROUGH_RAW, plan1.action)
        assertFalse(plan1.needsTransform)
        assertEquals(MediaAttachmentHelper.EXIF_ORIENTATION_NORMAL, plan1.exifOrientation)

        val progressiveNormalExif = buildSyntheticJpeg(
            sofMarker = 0xC2,
            exifOrientation = MediaAttachmentHelper.EXIF_ORIENTATION_NORMAL,
            exifLittleEndian = false,
            samplingFactors = intArrayOf(0x22, 0x11, 0x11), // 4:2:0 subsampling (valid)
        )
        val plan2 = MediaAttachmentHelper.decideImageEncodePlan(
            rawBytes = progressiveNormalExif,
            sampleSize = 1,
            decodedWidth = 1920,
            decodedHeight = 1080,
            scaledWidth = 1920,
            scaledHeight = 1080,
        )
        assertEquals(MediaAttachmentHelper.ImageEncodeAction.PASSTHROUGH_RAW, plan2.action)
        assertFalse(plan2.needsTransform)
    }

    @Test
    fun passthroughPngWithoutRotationAndDetectExifBeforeAndAfterIdat() {
        val plainPng = buildSyntheticPng(idatCount = 300) // >256 IDAT chunks must still passthrough
        val planPlain = MediaAttachmentHelper.decideImageEncodePlan(
            rawBytes = plainPng,
            sampleSize = 1,
            decodedWidth = 1280,
            decodedHeight = 720,
            scaledWidth = 1280,
            scaledHeight = 720,
        )
        assertEquals(MediaAttachmentHelper.ImageEncodeAction.PASSTHROUGH_RAW, planPlain.action)
        assertFalse(planPlain.needsTransform)

        val rotatedBeforeIdat = buildSyntheticPng(
            exifOrientation = MediaAttachmentHelper.EXIF_ORIENTATION_ROTATE_90,
            exifAfterIdat = false,
        )
        val planBefore = MediaAttachmentHelper.decideImageEncodePlan(
            rawBytes = rotatedBeforeIdat,
            sampleSize = 1,
            decodedWidth = 1280,
            decodedHeight = 720,
            scaledWidth = 1280,
            scaledHeight = 720,
        )
        assertEquals(MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG, planBefore.action)
        assertTrue(planBefore.needsTransform)
        assertEquals(MediaAttachmentHelper.EXIF_ORIENTATION_ROTATE_90, planBefore.exifOrientation)

        // Trailing eXIf chunk placed AFTER multiple IDAT chunks must still be detected!
        val rotatedAfterIdat = buildSyntheticPng(
            exifOrientation = MediaAttachmentHelper.EXIF_ORIENTATION_ROTATE_270,
            exifAfterIdat = true,
            idatCount = 300,
        )
        val planAfter = MediaAttachmentHelper.decideImageEncodePlan(
            rawBytes = rotatedAfterIdat,
            sampleSize = 1,
            decodedWidth = 1280,
            decodedHeight = 720,
            scaledWidth = 1280,
            scaledHeight = 720,
        )
        assertEquals(MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG, planAfter.action)
        assertEquals(MediaAttachmentHelper.JPEG_REENCODE_QUALITY, planAfter.jpegQuality)
        assertTrue(planAfter.needsTransform)
        assertEquals(MediaAttachmentHelper.EXIF_ORIENTATION_ROTATE_270, planAfter.exifOrientation)
    }

    @Test
    fun pngFailClosedGuardsRejectCgbiInvalidIhdrPairsAndMissingIend() {
        val cgbiPng = buildSyntheticPng(prependCgbiChunk = true)
        val planCgbi = MediaAttachmentHelper.decideImageEncodePlan(
            rawBytes = cgbiPng,
            sampleSize = 1,
            decodedWidth = 1920,
            decodedHeight = 1080,
            scaledWidth = 1920,
            scaledHeight = 1080,
        )
        assertEquals(MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG, planCgbi.action)
        assertEquals("unsupported-subformat", planCgbi.reason)

        // Indexed PNG (colorType=3) with bitDepth=16 is invalid per PNG spec
        val badIndexed = buildSyntheticPng(colorType = 3, bitDepth = 16)
        assertEquals(
            MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG,
            MediaAttachmentHelper.decideImageEncodePlan(badIndexed, 1, 1920, 1080, 1920, 1080).action,
        )

        // RGB PNG (colorType=2) with bitDepth=4 is invalid per PNG spec
        val badRgb = buildSyntheticPng(colorType = 2, bitDepth = 4)
        assertEquals(
            MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG,
            MediaAttachmentHelper.decideImageEncodePlan(badRgb, 1, 1920, 1080, 1920, 1080).action,
        )

        // Non-zero compression/filter or zero dimensions rejected
        val badComp = buildSyntheticPng(compression = 1)
        assertEquals(
            MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG,
            MediaAttachmentHelper.decideImageEncodePlan(badComp, 1, 1920, 1080, 1920, 1080).action,
        )
        val zeroHeight = buildSyntheticPng(height = 0)
        assertEquals(
            MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG,
            MediaAttachmentHelper.decideImageEncodePlan(zeroHeight, 1, 1920, 1080, 1920, 1080).action,
        )

        // Truncated PNG missing IEND fails closed
        val missingIend = buildSyntheticPng(includeIend = false)
        val planMissingIend = MediaAttachmentHelper.decideImageEncodePlan(
            rawBytes = missingIend,
            sampleSize = 1,
            decodedWidth = 1920,
            decodedHeight = 1080,
            scaledWidth = 1920,
            scaledHeight = 1080,
        )
        assertEquals(MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG, planMissingIend.action)
        assertEquals("exif-parse-fallback", planMissingIend.reason)
    }

    @Test
    fun exifRotatedJpegForcesTransformAndJpeg92Reencode() {
        for (ori in listOf(2, 3, 4, 5, 6, 7, 8)) {
            for (le in listOf(true, false)) {
                val jpeg = buildSyntheticJpeg(exifOrientation = ori, exifLittleEndian = le)
                val plan = MediaAttachmentHelper.decideImageEncodePlan(
                    rawBytes = jpeg,
                    sampleSize = 1,
                    decodedWidth = 1920,
                    decodedHeight = 1080,
                    scaledWidth = 1920,
                    scaledHeight = 1080,
                )
                assertEquals("ori=$ori le=$le must re-encode", MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG, plan.action)
                assertEquals(MediaAttachmentHelper.JPEG_REENCODE_QUALITY, plan.jpegQuality)
                assertTrue("ori=$ori le=$le must transform", plan.needsTransform)
                assertEquals(ori, plan.exifOrientation)
            }
        }
    }

    @Test
    fun jpegFailClosedGuardsRejectDnlBadSofSamplingExcessEntriesAndSegmentCap() {
        // DNL JPEG (sofHeight == 0)
        val dnlJpeg = buildSyntheticJpeg(height = 0)
        assertEquals(
            MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG,
            MediaAttachmentHelper.decideImageEncodePlan(dnlJpeg, 1, 1920, 1080, 1920, 1080).action,
        )

        // SOF with mismatched segment length
        val badSofLen = buildSyntheticJpeg(extraSofTailBytes = 2)
        assertEquals(
            MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG,
            MediaAttachmentHelper.decideImageEncodePlan(badSofLen, 1, 1920, 1080, 1920, 1080).action,
        )

        // Non-divisible sampling factors (hMax=3, comp1 h=2 -> 3 % 2 != 0)
        val badSampling = buildSyntheticJpeg(samplingFactors = intArrayOf(0x31, 0x21, 0x11))
        assertEquals(
            MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG,
            MediaAttachmentHelper.decideImageEncodePlan(badSampling, 1, 1920, 1080, 1920, 1080).action,
        )

        // Out-of-range sampling factor (h=5) or quant table id (tq=4)
        val badH = buildSyntheticJpeg(samplingFactors = intArrayOf(0x51, 0x11, 0x11))
        assertEquals(
            MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG,
            MediaAttachmentHelper.decideImageEncodePlan(badH, 1, 1920, 1080, 1920, 1080).action,
        )
        val badTq = buildSyntheticJpeg(quantTables = intArrayOf(0, 4, 1))
        assertEquals(
            MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG,
            MediaAttachmentHelper.decideImageEncodePlan(badTq, 1, 1920, 1080, 1920, 1080).action,
        )

        // TIFF IFD with >256 entries fails closed (exifParseFailed = true)
        val tooManyIfdEntries = buildSyntheticJpeg(exifOrientation = 6, exifEntryCountOverride = 260)
        val planIfd = MediaAttachmentHelper.decideImageEncodePlan(tooManyIfdEntries, 1, 1920, 1080, 1920, 1080)
        assertEquals(MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG, planIfd.action)
        assertEquals("exif-parse-fallback", planIfd.reason)

        // JPEG hitting 256-segment cap before SOS fails closed
        val tooManySegments = buildSyntheticJpeg(extraApp0Segments = 260)
        val planSegCap = MediaAttachmentHelper.decideImageEncodePlan(tooManySegments, 1, 1920, 1080, 1920, 1080)
        assertEquals(MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG, planSegCap.action)
        assertEquals("exif-parse-fallback", planSegCap.reason)

        // Truncated JPEG missing SOS fails closed
        val missingSos = buildSyntheticJpeg(includeSos = false)
        val planMissingSos = MediaAttachmentHelper.decideImageEncodePlan(missingSos, 1, 1920, 1080, 1920, 1080)
        assertEquals(MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG, planMissingSos.action)
        assertEquals("exif-parse-fallback", planMissingSos.reason)
    }

    @Test
    fun corruptExifOrUnsupportedJpegSubformatFallsBackToJpeg92() {
        val corruptExifJpeg = buildSyntheticJpeg(corruptExif = true)
        val planCorrupt = MediaAttachmentHelper.decideImageEncodePlan(
            rawBytes = corruptExifJpeg,
            sampleSize = 1,
            decodedWidth = 1920,
            decodedHeight = 1080,
            scaledWidth = 1920,
            scaledHeight = 1080,
        )
        assertEquals(MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG, planCorrupt.action)
        assertEquals("exif-parse-fallback", planCorrupt.reason)

        val cmykJpeg = buildSyntheticJpeg(components = 4)
        val planCmyk = MediaAttachmentHelper.decideImageEncodePlan(
            rawBytes = cmykJpeg,
            sampleSize = 1,
            decodedWidth = 1920,
            decodedHeight = 1080,
            scaledWidth = 1920,
            scaledHeight = 1080,
        )
        assertEquals(MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG, planCmyk.action)
        assertEquals("unsupported-subformat", planCmyk.reason)

        val arithmeticJpeg = buildSyntheticJpeg(sofMarker = 0xC9)
        val planArith = MediaAttachmentHelper.decideImageEncodePlan(
            rawBytes = arithmeticJpeg,
            sampleSize = 1,
            decodedWidth = 1920,
            decodedHeight = 1080,
            scaledWidth = 1920,
            scaledHeight = 1080,
        )
        assertEquals(MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG, planArith.action)
        assertEquals("unsupported-subformat", planArith.reason)

        val twelveBitJpeg = buildSyntheticJpeg(precision = 12)
        val plan12 = MediaAttachmentHelper.decideImageEncodePlan(
            rawBytes = twelveBitJpeg,
            sampleSize = 1,
            decodedWidth = 1920,
            decodedHeight = 1080,
            scaledWidth = 1920,
            scaledHeight = 1080,
        )
        assertEquals(MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG, plan12.action)
    }

    @Test
    fun resizedSubsampledOversizedAndOtherContainersUseJpeg92() {
        val jpeg = buildSyntheticJpeg()

        val planResized = MediaAttachmentHelper.decideImageEncodePlan(
            rawBytes = jpeg,
            sampleSize = 1,
            decodedWidth = 1920,
            decodedHeight = 1080,
            scaledWidth = 960,
            scaledHeight = 540,
        )
        assertEquals(MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG, planResized.action)
        assertEquals(92, planResized.jpegQuality)
        assertEquals("resized", planResized.reason)

        val planSubsampled = MediaAttachmentHelper.decideImageEncodePlan(
            rawBytes = jpeg,
            sampleSize = 2,
            decodedWidth = 4096,
            decodedHeight = 3072,
            scaledWidth = 4096,
            scaledHeight = 3072,
        )
        assertEquals(MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG, planSubsampled.action)
        assertEquals("subsampled", planSubsampled.reason)

        val planOversized = MediaAttachmentHelper.decideImageEncodePlan(
            rawBytes = buildSyntheticJpeg(padBytes = 2048),
            sampleSize = 1,
            decodedWidth = 1920,
            decodedHeight = 1080,
            scaledWidth = 1920,
            scaledHeight = 1080,
            maxPassthroughBytes = 1024L,
        )
        assertEquals(MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG, planOversized.action)
        assertEquals("oversized-raw", planOversized.reason)

        val webpHeader = "RIFF\u0020\u0000\u0000\u0000WEBPVP8 ".toByteArray(Charsets.US_ASCII)
        val planWebp = MediaAttachmentHelper.decideImageEncodePlan(
            rawBytes = webpHeader,
            sampleSize = 1,
            decodedWidth = 1024,
            decodedHeight = 1024,
            scaledWidth = 1024,
            scaledHeight = 1024,
        )
        assertEquals(MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG, planWebp.action)
        assertEquals("convert-format", planWebp.reason)

        val heicHeader = byteArrayOf(0, 0, 0, 24, 'f'.code.toByte(), 't'.code.toByte(), 'y'.code.toByte(), 'p'.code.toByte(), 'h'.code.toByte(), 'e'.code.toByte(), 'i'.code.toByte(), 'c'.code.toByte())
        val planHeicRotated = MediaAttachmentHelper.decideImageEncodePlan(
            rawBytes = heicHeader,
            sampleSize = 1,
            decodedWidth = 1920,
            decodedHeight = 1080,
            scaledWidth = 1920,
            scaledHeight = 1080,
            exifOrientationOverride = MediaAttachmentHelper.EXIF_ORIENTATION_ROTATE_270,
        )
        assertEquals(MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG, planHeicRotated.action)
        assertTrue(planHeicRotated.needsTransform)
        assertEquals(MediaAttachmentHelper.EXIF_ORIENTATION_ROTATE_270, planHeicRotated.exifOrientation)
    }

    @Test
    fun packArgbToRgbPreservesExactChannelOrderAndDropsAlpha() {
        val pixels = intArrayOf(
            0xFF112233.toInt(),
            0x00445566,
            0x80AABBCC.toInt(),
            0x7F01FE80,
            0xFF000000.toInt(),
            0xFFFFFFFF.toInt(),
        )
        val rgb = MediaAttachmentHelper.packArgbToRgb(pixels, width = 3, height = 2)
        val expected = byteArrayOf(
            0x11, 0x22, 0x33,
            0x44, 0x55, 0x66,
            0xAA.toByte(), 0xBB.toByte(), 0xCC.toByte(),
            0x01, 0xFE.toByte(), 0x80.toByte(),
            0x00, 0x00, 0x00,
            0xFF.toByte(), 0xFF.toByte(), 0xFF.toByte(),
        )
        assertEquals(expected.size, rgb.size)
        for (i in expected.indices) {
            assertEquals("RGB byte mismatch at index $i", expected[i], rgb[i])
        }

        // Strip-wise packing matches single-shot packing byte-for-byte.
        val striped = ByteArray(expected.size)
        MediaAttachmentHelper.packArgbRowSliceToRgb(pixels.copyOfRange(0, 3), 3, striped, 0)
        MediaAttachmentHelper.packArgbRowSliceToRgb(pixels.copyOfRange(3, 6), 3, striped, 9)
        for (i in expected.indices) {
            assertEquals("Striped RGB mismatch at index $i", expected[i], striped[i])
        }
    }

    @Test
    fun directRgbPolicyActivatesOnlyForReencodeWithDirectPreference() {
        assertTrue(
            MediaAttachmentHelper.shouldExtractDirectRgb(
                MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG,
                preferRawRgb = true,
            ),
        )
        assertFalse(
            MediaAttachmentHelper.shouldExtractDirectRgb(
                MediaAttachmentHelper.ImageEncodeAction.REENCODE_JPEG,
                preferRawRgb = false,
            ),
        )
        assertFalse(
            MediaAttachmentHelper.shouldExtractDirectRgb(
                MediaAttachmentHelper.ImageEncodeAction.PASSTHROUGH_RAW,
                preferRawRgb = true,
            ),
        )
        assertFalse(
            MediaAttachmentHelper.shouldExtractDirectRgb(
                MediaAttachmentHelper.ImageEncodeAction.PASSTHROUGH_RAW,
                preferRawRgb = false,
            ),
        )
    }
}
