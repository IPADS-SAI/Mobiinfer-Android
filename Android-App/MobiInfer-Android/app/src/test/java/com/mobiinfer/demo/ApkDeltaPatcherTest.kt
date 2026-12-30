package com.mobiinfer.demo

import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayOutputStream
import java.io.DataOutputStream
import java.io.File
import java.io.FileOutputStream
import java.security.MessageDigest
import java.util.zip.GZIPOutputStream

class ApkDeltaPatcherTest {
    @get:Rule val folder = TemporaryFolder()

    private fun sha256(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it.toInt() and 0xff) }

    private var patchSeq = 0

    private fun writeGzipPatch(block: (DataOutputStream) -> Unit): File {
        val patch = folder.newFile("delta-${++patchSeq}.mpatch")
        val raw = ByteArrayOutputStream()
        DataOutputStream(raw).use(block)
        GZIPOutputStream(FileOutputStream(patch)).use { gz ->
            gz.write(raw.toByteArray())
        }
        return patch
    }

    @Test
    fun appliesCopyAndLiteralOpsBitExactAndVerifiesSha256() {
        val baseBytes = ByteArray(16_384) { (it * 31 + 7).toByte() }
        val head = "NEW-HEADER-".toByteArray()
        val mid = "PATCHED-MIDDLE".toByteArray()
        val tail = "-NEW-SIGNING-BLOCK".toByteArray()

        // Reconstruct: head + base[1024..9216) + mid + base[0..4096) + tail
        val expected = ByteArrayOutputStream().apply {
            write(head)
            write(baseBytes, 1024, 8192)
            write(mid)
            write(baseBytes, 0, 4096)
            write(tail)
        }.toByteArray()

        val baseFile = folder.newFile("base.apk").apply { writeBytes(baseBytes) }
        val outFile = File(folder.root, "out/update.apk")
        val patch = writeGzipPatch { out ->
            out.write(ApkDeltaPatcher.MAGIC)
            out.writeLong(expected.size.toLong())
            out.writeByte(ApkDeltaPatcher.OP_LITERAL)
            out.writeInt(head.size)
            out.write(head)
            out.writeByte(ApkDeltaPatcher.OP_COPY)
            out.writeLong(1024L)
            out.writeInt(8192)
            out.writeByte(ApkDeltaPatcher.OP_LITERAL)
            out.writeInt(mid.size)
            out.write(mid)
            out.writeByte(ApkDeltaPatcher.OP_COPY)
            out.writeLong(0L)
            out.writeInt(4096)
            out.writeByte(ApkDeltaPatcher.OP_LITERAL)
            out.writeInt(tail.size)
            out.write(tail)
            out.writeByte(ApkDeltaPatcher.OP_EOF)
        }

        val progress = mutableListOf<Int>()
        val ok = ApkDeltaPatcher.apply(
            baseApk = baseFile,
            patchFile = patch,
            outputApk = outFile,
            expectedSha256 = sha256(expected),
            expectedSizeBytes = expected.size.toLong(),
            onProgress = { progress.add(it) },
        )
        assertTrue(ok)
        assertArrayEquals(expected, outFile.readBytes())
        assertEquals(sha256(expected), ApkDeltaPatcher.sha256Hex(outFile))
        assertTrue(progress.isNotEmpty())
        assertEquals(100, progress.last())
    }

    @Test
    fun rejectsBadMagicOobCopyWrongShaAndTrailingGarbage() {
        val baseBytes = ByteArray(4096) { it.toByte() }
        val baseFile = folder.newFile("base2.apk").apply { writeBytes(baseBytes) }
        val outFile = File(folder.root, "bad-out.apk")
        val expectedSha = sha256(baseBytes)

        // 1. Bad magic
        val badMagic = writeGzipPatch { out ->
            out.write("NOTAPATCH!".toByteArray())
            out.writeLong(baseBytes.size.toLong())
            out.writeByte(ApkDeltaPatcher.OP_EOF)
        }
        assertFalse(ApkDeltaPatcher.apply(baseFile, badMagic, outFile, expectedSha, baseBytes.size.toLong()))
        assertFalse(outFile.exists())

        // 2. Out-of-bounds OP_COPY
        val oobCopy = writeGzipPatch { out ->
            out.write(ApkDeltaPatcher.MAGIC)
            out.writeLong(baseBytes.size.toLong())
            out.writeByte(ApkDeltaPatcher.OP_COPY)
            out.writeLong(2048L)
            out.writeInt(4096)
            out.writeByte(ApkDeltaPatcher.OP_EOF)
        }
        assertFalse(ApkDeltaPatcher.apply(baseFile, oobCopy, outFile, expectedSha, baseBytes.size.toLong()))
        assertFalse(outFile.exists())

        // 3. Wrong SHA-256
        val validPatch = writeGzipPatch { out ->
            out.write(ApkDeltaPatcher.MAGIC)
            out.writeLong(baseBytes.size.toLong())
            out.writeByte(ApkDeltaPatcher.OP_COPY)
            out.writeLong(0L)
            out.writeInt(baseBytes.size)
            out.writeByte(ApkDeltaPatcher.OP_EOF)
        }
        assertFalse(ApkDeltaPatcher.apply(baseFile, validPatch, outFile, "0".repeat(64), baseBytes.size.toLong()))
        assertFalse(outFile.exists())

        // 4. Trailing garbage after OP_EOF
        val trailing = writeGzipPatch { out ->
            out.write(ApkDeltaPatcher.MAGIC)
            out.writeLong(baseBytes.size.toLong())
            out.writeByte(ApkDeltaPatcher.OP_COPY)
            out.writeLong(0L)
            out.writeInt(baseBytes.size)
            out.writeByte(ApkDeltaPatcher.OP_EOF)
            out.writeByte(0x42)
        }
        assertFalse(ApkDeltaPatcher.apply(baseFile, trailing, outFile, expectedSha, baseBytes.size.toLong()))
        assertFalse(outFile.exists())
    }

    @Test
    fun parsesValidPatchesAndSkipsMalformedEntries() {
        val fromSha = "a".repeat(64)
        val patchSha = "b".repeat(64)
        val json = JSONObject(
            """
            {
              "patches": [
                {
                  "fromVersionCode": 36,
                  "fromSha256": "$fromSha",
                  "patchSha256": "$patchSha",
                  "patchSizeBytes": 2097152,
                  "patchUrls": [
                    "https://gitcode.com/YYDH2121/MobiInfer-Android/releases/download/v0.5.16.1/MobiInfer-Android-v0.5.16.1-from-36.mpatch",
                    "https://github.com/IPADS-SAI/Mobiinfer-Android/releases/download/v0.5.16.1/MobiInfer-Android-v0.5.16.1-from-36.mpatch"
                  ]
                },
                {
                  "fromVersionCode": 35,
                  "fromSha256": "not-a-sha",
                  "patchSha256": "$patchSha",
                  "patchSizeBytes": 1234,
                  "patchUrls": ["https://github.com/example/a.mpatch"]
                },
                {
                  "fromVersionCode": 34,
                  "fromSha256": "$fromSha",
                  "patchSha256": "$patchSha",
                  "patchSizeBytes": 1234,
                  "patchUrls": ["http://insecure.example.com/a.mpatch"]
                }
              ]
            }
            """.trimIndent(),
        )
        val parsed = UpdateChecker.parsePatches(json)
        assertEquals(1, parsed.size)
        assertEquals(36L, parsed[0].fromVersionCode)
        assertEquals(fromSha, parsed[0].fromSha256)
        assertEquals(patchSha, parsed[0].patchSha256)
        assertEquals(2097152L, parsed[0].patchSizeBytes)
        assertEquals(2, parsed[0].patchUrls.size)
    }
}
