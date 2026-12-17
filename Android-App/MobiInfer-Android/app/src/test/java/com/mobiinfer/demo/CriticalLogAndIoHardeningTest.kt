package com.mobiinfer.demo

import kotlinx.coroutines.async
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.UUID
import java.util.concurrent.Callable
import java.util.concurrent.Executors

class CriticalLogAndIoHardeningTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun formatTimestamp_isThreadSafeAcrossConcurrentCallers() {
        val pool = Executors.newFixedThreadPool(8)
        val pattern = Regex("""^\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}$""")
        try {
            val tasks = (0 until 8).map { worker ->
                Callable {
                    val base = 1_700_000_000_000L + worker * 1_000L
                    for (i in 0 until 200) {
                        val formatted = CriticalLog.formatTimestamp(base + i * 17L)
                        assertTrue(
                            "Unexpected timestamp format: $formatted",
                            pattern.matches(formatted)
                        )
                    }
                    true
                }
            }
            val futures = pool.invokeAll(tasks)
            futures.forEach { assertTrue(it.get()) }
        } finally {
            pool.shutdownNow()
        }
    }

    @Test
    fun appendLineToFile_createsParentDirAndRotatesWhenOverCap() {
        val logFile = File(tempFolder.root, "nested/pipeline.log")
        for (i in 1..10) {
            CriticalLog.appendLineToFile(
                file = logFile,
                line = "line-$i-${"x".repeat(20)}",
                maxBytes = 120L,
                keepLines = 3
            )
        }
        assertTrue(logFile.isFile)
        val lines = logFile.readLines()
        // Every rotation retains at most 3 prior lines plus the newly appended line,
        // and subsequent appends stay bounded below maxBytes until the next rotation.
        assertTrue("Expected tail to contain final line", lines.last().startsWith("line-10-"))
        assertTrue("Expected early lines to be rotated out", lines.none { it.startsWith("line-1-") })
        assertTrue("Expected bounded line count after rotation", lines.size <= 6)
    }

    @Test
    fun appendLineToFile_handlesZeroKeepLinesCleanly() {
        val logFile = File(tempFolder.root, "zero_keep.log")
        logFile.writeText("old-1\nold-2\nold-3\n")
        CriticalLog.appendLineToFile(
            file = logFile,
            line = "fresh-line",
            maxBytes = 5L,
            keepLines = 0
        )
        assertEquals(listOf("fresh-line"), logFile.readLines())
    }

    @Test
    fun conversationStoreNewDraftId_generatesUniqueUuidsWithoutIo() {
        val ids = (0 until 32).map { ConversationStore.newDraftId() }
        assertEquals(32, ids.toSet().size)
        ids.forEach { id ->
            assertNotEquals("", id)
            // Must parse as a standard UUID.
            assertEquals(id, UUID.fromString(id).toString())
        }
    }

    @Test
    fun conversationStoreIoDispatcher_enforcesStrictFifoSaveDeleteList() = runBlocking {
        val root = tempFolder.newFolder("fifo-store")
        for (round in 0 until 25) {
            val id = "conv-$round"
            val dir = File(root, id)
            val trace = mutableListOf<String>()
            // Simulate a slow save() queued right before delete() + list():
            // single-lane FIFO must guarantee delete() runs AFTER save(), so
            // the deleted conversation can never be resurrected on disk.
            val saveJob = ConversationStore.writeScope.launch {
                dir.mkdirs()
                File(dir, "messages.json").writeText("""[{"id":1,"text":"hello-$round"}]""")
                Thread.sleep(2)
                trace += "save"
            }
            val deleteAndList = async(ConversationStore.ioDispatcher) {
                dir.deleteRecursively()
                trace += "delete"
                val remaining = root.listFiles()?.map { it.name }.orEmpty()
                trace += "list"
                remaining
            }
            saveJob.join()
            val remaining = deleteAndList.await()
            assertEquals(listOf("save", "delete", "list"), trace)
            assertFalse("Deleted conversation $id was resurrected", dir.exists())
            assertFalse("Deleted conversation $id appeared in list()", id in remaining)
        }
    }
}
