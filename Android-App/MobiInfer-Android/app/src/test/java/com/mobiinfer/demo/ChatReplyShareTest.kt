package com.mobiinfer.demo

import java.io.File
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ChatReplyShareTest {
    @get:Rule val temp = TemporaryFolder()

    private fun listStagedFiles(cacheDir: File): List<File> =
        File(cacheDir, "chat_exports").listFiles()?.toList().orEmpty()

    @Test
    fun shareDoesNotStageTempFileWhenNoExternalReceiverExists() = runBlocking {
        for (receivers in listOf(emptyList(), listOf("com.mobiinfer.demo"))) {
            val cacheDir = temp.newFolder()
            var built = false
            var launched = false
            val result = ChatExportCoordinator.shareReplyWith(
                cacheDir = cacheDir,
                markdown = "# answer",
                ownPackage = "com.mobiinfer.demo",
                queryReceivers = { receivers },
                buildPayload = {
                    built = true
                    it
                },
                isAlive = { true },
                launchChooser = { launched = true },
            )
            assertEquals(false, result)
            assertFalse(built)
            assertFalse(launched)
            assertFalse(File(cacheDir, "chat_exports").exists())
            assertTrue(listStagedFiles(cacheDir).isEmpty())
        }
    }

    @Test
    fun shareDeletesStagedFileWhenStartActivityFailsOrPayloadFailsOrActivityDies() = runBlocking {
        // 1. startActivity / launchChooser throws
        val failedLaunchCache = temp.newFolder()
        val failedLaunchResult = ChatExportCoordinator.shareReplyWith(
            cacheDir = failedLaunchCache,
            markdown = "# answer",
            ownPackage = "com.mobiinfer.demo",
            queryReceivers = { listOf("com.mobiinfer.demo", "com.example.notes") },
            buildPayload = { it },
            isAlive = { true },
            launchChooser = { throw IllegalStateException("no chooser") },
        )
        assertEquals(false, failedLaunchResult)
        assertTrue(listStagedFiles(failedLaunchCache).isEmpty())

        // 2. buildPayload (FileProvider URI construction) throws after staging
        val failedUriCache = temp.newFolder()
        var launchedAfterUriFailure = false
        val failedUriResult = ChatExportCoordinator.shareReplyWith<File>(
            cacheDir = failedUriCache,
            markdown = "# answer",
            ownPackage = "com.mobiinfer.demo",
            queryReceivers = { listOf("com.example.notes") },
            buildPayload = { throw IllegalArgumentException("unconfigured root") },
            isAlive = { true },
            launchChooser = { launchedAfterUriFailure = true },
        )
        assertEquals(false, failedUriResult)
        assertFalse(launchedAfterUriFailure)
        assertTrue(listStagedFiles(failedUriCache).isEmpty())

        // 3. Activity destroyed before launchChooser
        val deadActivityCache = temp.newFolder()
        var launchedWhileDead = false
        val deadActivityResult = ChatExportCoordinator.shareReplyWith(
            cacheDir = deadActivityCache,
            markdown = "# answer",
            ownPackage = "com.mobiinfer.demo",
            queryReceivers = { listOf("com.example.notes") },
            buildPayload = { it },
            isAlive = { false },
            launchChooser = { launchedWhileDead = true },
        )
        assertNull(deadActivityResult)
        assertFalse(launchedWhileDead)
        assertTrue(listStagedFiles(deadActivityCache).isEmpty())
    }

    @Test
    fun shareDeletesFileWhenCancelledAfterStaging() = runBlocking {
        val cacheDir = temp.newFolder()
        try {
            ChatExportCoordinator.shareReplyWith(
                cacheDir = cacheDir,
                markdown = "# answer",
                ownPackage = "com.mobiinfer.demo",
                queryReceivers = { listOf("com.example.notes") },
                buildPayload = { it },
                isAlive = { true },
                launchChooser = { error("Cancelled shares must not launch") },
                runIo = { stage ->
                    assertTrue(requireNotNull(stage()).exists())
                    throw CancellationException("Activity destroyed")
                },
            )
            throw AssertionError("Expected cancellation")
        } catch (_: CancellationException) {
            assertTrue(listStagedFiles(cacheDir).isEmpty())
        }
    }

    @Test
    fun shareKeepsStagedFileWhenExternalReceiverExistsAndLaunchSucceeds() = runBlocking {
        val cacheDir = temp.newFolder()
        var launchedFile: File? = null
        val result = ChatExportCoordinator.shareReplyWith(
            cacheDir = cacheDir,
            markdown = "# answer\n\nhello",
            ownPackage = "com.mobiinfer.demo",
            queryReceivers = { listOf("com.mobiinfer.demo", "com.example.notes") },
            buildPayload = { it },
            isAlive = { true },
            launchChooser = { launchedFile = it },
        )
        assertEquals(true, result)
        val staged = launchedFile!!
        assertTrue(staged.exists())
        assertEquals("# answer\n\nhello", staged.readText(Charsets.UTF_8))
        assertEquals(listOf(staged), listStagedFiles(cacheDir))
    }
}
