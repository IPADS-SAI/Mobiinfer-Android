package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.IOException
import java.nio.file.Files

class DownloadCleanupHelperTest {

    @Test
    fun failureNotificationUsesOnlyLocalizedCopyAndDetailsExcludeSensitiveInput() {
        val generic = "下载失败，请稍后重试"
        val secret = "https://example.invalid/model?token=private /data/user/0/local Authorization: Bearer secret"
        val cases = listOf(
            IOException("HTTP 403 $secret") to "HTTP 403",
            RuntimeException("mirror returned 403 for $secret") to "HTTP 403",
            RuntimeException("mirror returned 200 for $secret") to "RuntimeException",
            IOException("ENOSPC $secret") to "Storage full",
            IOException("MD5 $secret") to "MD5",
            IOException("SHA-256 $secret") to "SHA-256",
            IOException(secret) to "IOException",
        )
        for ((error, expected) in cases) {
            val failure = DownloadCleanupHelper.failureText(error, generic, "Storage full")
            assertEquals(generic, failure.notification)
            assertEquals(expected, failure.detail)
        }
    }

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun handlesHttp416AndStaleOversizedTmpResumeDecisions() {
        assertEquals(
            DownloadCleanupHelper.Range416Action.COMPLETE_AS_IS,
            DownloadCleanupHelper.decideHttp416Action(
                localTmpBytes = 1024L,
                serverContentRangeTotal = 1024L,
                expectedBytes = 1024L
            )
        )
        assertEquals(
            DownloadCleanupHelper.Range416Action.RESET_AND_RETRY,
            DownloadCleanupHelper.decideHttp416Action(
                localTmpBytes = 2048L,
                serverContentRangeTotal = 1024L,
                expectedBytes = 1024L
            )
        )
        assertEquals(
            DownloadCleanupHelper.Range416Action.RESET_AND_RETRY,
            DownloadCleanupHelper.decideHttp416Action(
                localTmpBytes = 1024L,
                serverContentRangeTotal = null,
                expectedBytes = 1024L
            )
        )
        assertEquals(
            DownloadCleanupHelper.Range416Action.RESET_AND_RETRY,
            DownloadCleanupHelper.decideHttp416Action(
                localTmpBytes = 0L,
                serverContentRangeTotal = 0L
            )
        )
        assertEquals(
            DownloadCleanupHelper.Range416Action.RESET_AND_RETRY,
            DownloadCleanupHelper.decideHttp416Action(
                localTmpBytes = 1024L,
                serverContentRangeTotal = 1024L,
                expectedBytes = 2048L
            )
        )

        assertTrue(DownloadCleanupHelper.shouldResetStaleTmpBeforeResume(5000L, 4096L))
        assertFalse(DownloadCleanupHelper.shouldResetStaleTmpBeforeResume(4096L, 4096L))
        assertFalse(DownloadCleanupHelper.shouldResetStaleTmpBeforeResume(1024L, 4096L))
        assertFalse(DownloadCleanupHelper.shouldResetStaleTmpBeforeResume(5000L, null))
    }

    @Test
    fun recognizesOutOfSpaceErrorsAcrossWrappedCauses() {
        assertTrue(DownloadCleanupHelper.isOutOfSpaceError(IOException("write failed: ENOSPC (No space left on device)")))
        assertTrue(
            DownloadCleanupHelper.isOutOfSpaceError(
                RuntimeException("stream failed", IOException("No space left on device"))
            )
        )
        assertFalse(DownloadCleanupHelper.isOutOfSpaceError(IOException("Connection timed out")))
        assertFalse(DownloadCleanupHelper.isOutOfSpaceError(null))
    }

    @Test
    fun cleansOnlyOrphanedTmpAndPartFilesWhenIdleAndProtectsInstalledModelsAndSymlinks() {
        val modelsRoot = tempFolder.newFolder("models")
        val updatesRoot = tempFolder.newFolder("updates")
        val outsideDir = tempFolder.newFolder("outside")

        val qwenDir = File(modelsRoot, "qwen4/models").apply { mkdirs() }
        val installedGguf = File(qwenDir, "qwen4.gguf").apply { writeBytes(ByteArray(128)) }
        val manifest = File(qwenDir, "SHA256SUMS").apply { writeText("abc  qwen4.gguf\n") }
        val orphanTmp = File(qwenDir, "layer_000.bin.tmp").apply { writeBytes(ByteArray(512)) }
        val orphanPart = File(updatesRoot, "update.apk.part").apply { writeBytes(ByteArray(256)) }
        val outsideTarget = File(outsideDir, "important.tmp").apply { writeBytes(ByteArray(100)) }

        try {
            Files.createSymbolicLink(File(qwenDir, "escape.tmp").toPath(), outsideTarget.toPath())
        } catch (_: UnsupportedOperationException) {
            Assume.assumeTrue("Symlinks unsupported", false)
        } catch (_: SecurityException) {
            Assume.assumeTrue("Symlinks denied", false)
        }

        val roots = listOf(modelsRoot, updatesRoot)
        val before = DownloadCleanupHelper.scanIncompleteFiles(roots)
        assertEquals(2, before.fileCount)
        assertEquals(768L, before.totalBytes)

        // While a download is active, cleanup MUST refuse to delete anything.
        val blocked = DownloadCleanupHelper.cleanIncompleteFiles(roots, isDownloadActive = true)
        assertEquals(DownloadCleanupHelper.CleanupResult.BlockedDownloadActive, blocked)
        assertTrue(orphanTmp.exists())
        assertTrue(orphanPart.exists())

        // Once idle, only in-root .tmp/.part files are removed.
        val cleaned = DownloadCleanupHelper.cleanIncompleteFiles(roots, isDownloadActive = false)
            as DownloadCleanupHelper.CleanupResult.Cleaned
        assertEquals(2, cleaned.deletedFiles)
        assertEquals(768L, cleaned.reclaimedBytes)
        assertFalse(orphanTmp.exists())
        assertFalse(orphanPart.exists())

        // Installed model files, SHA256SUMS, and outside symlink target MUST remain intact.
        assertTrue(installedGguf.exists())
        assertTrue(manifest.exists())
        assertTrue(outsideTarget.exists())

        val after = DownloadCleanupHelper.scanIncompleteFiles(roots)
        assertEquals(0, after.entryCount)
        assertEquals(0, after.fileCount)
        assertEquals(0L, after.totalBytes)
    }

    @Test
    fun cleansLegacyReadmeEmptyLockAndEmptyDirectories() {
        val models = tempFolder.newFolder("models")
        val old = File(models, "mix23")
        File(old, "experts-htp-tiled/empty").mkdirs()
        File(old, "README.md").writeBytes(ByteArray(5250))
        File(old, ".download.lock").createNewFile()

        val residue = checkNotNull(DownloadCleanupHelper.findLegacyModelResidue(models, old.name))
        assertEquals(DownloadCleanupHelper.IncompleteDownloadStats(2, 5250L, 3), residue.stats)
        assertEquals(DownloadCleanupHelper.CleanupResult.Cleaned(2, 5250L, 3), residue.delete())
        assertFalse(old.exists())

        val empty = File(models, "empty").apply { mkdir() }
        val emptyResidue = checkNotNull(DownloadCleanupHelper.findLegacyModelResidue(models, empty.name))
        assertEquals(1, emptyResidue.stats.entryCount)
        assertEquals(1, emptyResidue.delete().deletedDirectories)
        assertFalse(empty.exists())
    }

    @Test
    fun preservesModelDirectoriesWithInstalledWeightsResumableFilesOrUnknownContent() {
        val models = tempFolder.newFolder("models")
        val protectedNames = listOf("model.gguf", "layer.bin.tmp", "weights.safetensors.part", "manifest.json", ".download.lock")
        for ((index, fileName) in protectedNames.withIndex()) {
            val model = File(models, "model-$index").apply { mkdir() }
            val payload = File(model, fileName).apply { writeText("keep") }
            val readme = File(model, "README.md").apply { writeText("documentation") }
            assertNull(DownloadCleanupHelper.findLegacyModelResidue(models, model.name))
            assertEquals("keep", payload.readText())
            assertTrue(readme.exists())
        }
    }

    @Test
    fun preservesDownloadTransactionsAndSymlinkedDirectoryContents() {
        val models = tempFolder.newFolder("models")
        val model = File(models, "mix23").apply { mkdir() }
        val readme = File(model, "README.md").apply { writeText("keep") }
        val staged = File(models, "downloads/mix23/payload").apply { mkdirs() }
        val payload = File(staged, "layer.bin.tmp").apply { writeText("resume") }
        assertNull(DownloadCleanupHelper.findLegacyModelResidue(models, model.name))
        assertTrue(readme.exists())
        assertEquals("resume", payload.readText())

        val outside = tempFolder.newFolder("outside")
        val outsideReadme = File(outside, "README.md").apply { writeText("outside") }
        val linkedModel = File(models, "linked-model").apply { mkdir() }
        Files.createSymbolicLink(File(linkedModel, "README.md").toPath(), outsideReadme.toPath())
        assertNull(DownloadCleanupHelper.findLegacyModelResidue(models, linkedModel.name))
        assertEquals("outside", outsideReadme.readText())
    }
}
