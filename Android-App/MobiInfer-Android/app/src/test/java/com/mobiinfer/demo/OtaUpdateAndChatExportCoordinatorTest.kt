package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.Locale

class OtaUpdateAndChatExportCoordinatorTest {

    @get:Rule val tempDir = TemporaryFolder()

    @Test
    fun otaCoordinatorEvaluatesCheckThrottleMandatoryFloorAndDialogMessage() {
        assertTrue(OtaUpdateCoordinator.shouldRunCheck(false, false, checkInProgress = false, downloadInProgress = false))
        assertFalse(OtaUpdateCoordinator.shouldRunCheck(false, true, checkInProgress = false, downloadInProgress = false))
        assertTrue(OtaUpdateCoordinator.shouldRunCheck(true, true, checkInProgress = false, downloadInProgress = false))

        assertTrue(OtaUpdateCoordinator.isMandatoryUpdate(installedVersionCode = 20L, minSupportedVersionCode = 25L))
        assertFalse(OtaUpdateCoordinator.isMandatoryUpdate(installedVersionCode = 25L, minSupportedVersionCode = 25L))
        assertFalse(OtaUpdateCoordinator.isMandatoryUpdate(installedVersionCode = 26L, minSupportedVersionCode = 0L))

        val formatted = OtaUpdateCoordinator.formatUpdateMessage(
            notes = "  Release highlights  ",
            sizeBytes = 50L * 1024L * 1024L,
            formatSizeMb = { mb -> String.format(Locale.US, "Size: %.1f MB", mb) },
        )
        assertEquals("Release highlights\n\nSize: 50.0 MB", formatted)

        val sizeOnly = OtaUpdateCoordinator.formatUpdateMessage(
            notes = "   ",
            sizeBytes = 10L * 1024L * 1024L,
            formatSizeMb = { mb -> String.format(Locale.US, "Size: %.1f MB", mb) },
        )
        assertEquals("Size: 10.0 MB", sizeOnly)

        val notesOnly = OtaUpdateCoordinator.formatUpdateMessage(
            notes = "Hotfix",
            sizeBytes = 0L,
            formatSizeMb = { "unused" },
        )
        assertEquals("Hotfix", notesOnly)
    }

    @Test
    fun otaCoordinatorSuppressesAutomaticAndManualChecksWhileCheckingOrDownloading() {
        for (manual in listOf(false, true)) {
            assertFalse(OtaUpdateCoordinator.shouldRunCheck(
                manual, alreadyStarted = false, checkInProgress = true, downloadInProgress = false,
            ))
            assertFalse(OtaUpdateCoordinator.shouldRunCheck(
                manual, alreadyStarted = false, checkInProgress = false, downloadInProgress = true,
            ))
        }
    }

    @Test
    fun otaCoordinatorBlocksDuplicatePromptsAndDownloads() {
        val idle = OtaUpdateCoordinator.isDownloadInProgress(progressShowing = false, downloading = false)
        assertFalse(idle)
        assertTrue(OtaUpdateCoordinator.canShowUpdateDialog(promptShowing = false, downloadInProgress = idle))
        assertFalse(OtaUpdateCoordinator.canShowUpdateDialog(promptShowing = true, downloadInProgress = idle))

        for ((progressShowing, downloading) in listOf(true to false, false to true, true to true)) {
            val busy = OtaUpdateCoordinator.isDownloadInProgress(progressShowing, downloading)
            assertTrue(busy)
            assertFalse(OtaUpdateCoordinator.canShowUpdateDialog(promptShowing = false, downloadInProgress = busy))
        }
    }

    @Test
    fun chatExportStageFilePrunesPriorExportsAndPreservesUnrelatedFiles() {
        val cacheDir = tempDir.newFolder("cache")
        val exportDir = File(cacheDir, "chat_exports").apply { mkdirs() }
        val staleExport = File(exportDir, "mobiinfer-chat-20260101-0000.md").apply { writeText("old") }
        val unrelated = File(exportDir, "keep-me.txt").apply { writeText("keep") }

        val staged = ChatExportCoordinator.stageExportFile(
            cacheDir = cacheDir,
            exportedAt = "2026-12-17 17:00",
            markdown = "# Title\n\nHello UTF-8 世界",
        )

        assertFalse("Prior staged export should be deleted", staleExport.exists())
        assertTrue("Unrelated file must remain untouched", unrelated.exists())
        assertTrue(staged.exists())
        assertTrue(staged.name.startsWith("mobiinfer-chat-"))
        assertEquals("# Title\n\nHello UTF-8 世界", staged.readText(Charsets.UTF_8))
    }

    @Test
    fun chatExportResolvesClipboardToastForSuccessClampAndFailure() {
        assertEquals(
            1,
            ChatExportCoordinator.resolveClipboardToastRes(
                copied = true,
                clamped = false,
                defaultToastRes = 1,
                tooLargeToastRes = 2,
                failedToastRes = 3,
            ),
        )
        assertEquals(
            2,
            ChatExportCoordinator.resolveClipboardToastRes(
                copied = true,
                clamped = true,
                defaultToastRes = 1,
                tooLargeToastRes = 2,
                failedToastRes = 3,
            ),
        )
        assertEquals(
            3,
            ChatExportCoordinator.resolveClipboardToastRes(
                copied = false,
                clamped = true,
                defaultToastRes = 1,
                tooLargeToastRes = 2,
                failedToastRes = 3,
            ),
        )
    }
}
