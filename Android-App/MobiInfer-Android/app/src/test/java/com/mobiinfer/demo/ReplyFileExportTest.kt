package com.mobiinfer.demo

import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.ViewModelStore
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.io.OutputStream
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ReplyFileExportTest {
    @get:Rule val temp = TemporaryFolder()

    @Test fun stagedFilesAndDocumentsAreByteIdenticalForLargeMultilingualReplies() {
        for (length in listOf(4, 180_001, 500_001)) {
            val text = "x".repeat(8191) + "😀简体中文繁體中文 Deutsch English\n" + "y".repeat(length)
            val bytes = ByteArrayOutputStream()
            ReplyFileExport.write(text, bytes)
            val staged = ReplyFileExport.stage(temp.root, text)
            assertArrayEquals(text.toByteArray(Charsets.UTF_8), bytes.toByteArray())
            assertArrayEquals(bytes.toByteArray(), staged.readBytes())
        }
    }

    @Test fun replyTextCannotInfluenceTheExportPathOrFilename() {
        val markdown = "# ../../outside.md\n\n# \\another:filename?.html"
        val staged = ReplyFileExport.stage(temp.root, markdown)
        assertEquals(File(temp.root, "chat_exports").canonicalFile, staged.canonicalFile.parentFile)
        assertTrue(staged.name.matches(Regex("mobiinfer-reply-[0-9]+[.]md")))
        assertEquals("MobiInfer-reply.md", ReplyFileExport.FILE_NAME)
        assertEquals(markdown, staged.readText())
    }

    @Test fun eachTransferOwnsOnlyItsOwnFileAndAgedReplyFilesArePruned() {
        val first = ReplyFileExport.stage(temp.root, "first")
        val older = File(first.parentFile, "mobiinfer-chat-date.md").apply { writeText("conversation") }
        val other = File(first.parentFile, "mobiinfer-reply-other.log").apply { writeText("diagnostic") }
        val second = ReplyFileExport.stage(temp.root, "second")
        assertNotEquals(first, second)
        assertEquals("first", first.readText())
        assertEquals("second", second.readText())
        assertEquals("md", second.extension)
        for (file in listOf(first, older, other)) assertTrue(file.setLastModified(1000L))
        ReplyFileExport.stage(temp.root, "third")
        assertFalse(first.exists())
        assertTrue(second.exists())
        assertEquals("conversation", older.readText())
        assertEquals("diagnostic", other.readText())
    }

    @Test fun nullWriteAndCloseFailuresAreReportedAndCannotSelectAnOldFile() {
        assertThrows(IOException::class.java) { ReplyFileExport.write("abc", null) }
        var closed = false
        val failing = object : OutputStream() {
            override fun write(value: Int) { throw IOException("full") }
            override fun close() { closed = true }
        }
        assertThrows(IOException::class.java) { ReplyFileExport.write("abc", failing) }
        assertTrue(closed)
        val closeFailure = object : ByteArrayOutputStream() {
            override fun close() { throw IOException("cannot close") }
        }
        assertThrows(IOException::class.java) { ReplyFileExport.write("abc", closeFailure) }
        val notDirectory = temp.newFile("blocked")
        assertThrows(IOException::class.java) { ReplyFileExport.stage(notDirectory, "abc") }
    }

    @Test fun oneRetainedPickerConsumesOnlyItsOriginalSnapshotEvenAfterRecreation() {
        val store = ViewModelStore()
        fun recreated() = ViewModelProvider(store, ViewModelProvider.NewInstanceFactory())[PendingReplySave::class.java]
        val retained = recreated()
        var count = 0
        assertTrue(retained.begin("original") { count++ })
        assertFalse(retained.begin("different") { count++ })
        // A recreated Activity receives the same ViewModel and a process restart does not.
        assertNull(PendingReplySave().take())
        assertSame(retained, recreated())
        assertEquals("original", recreated().take())
        assertNull(retained.take())
        assertEquals(1, count)
        assertTrue(retained.begin("cancelled") { count++ })
        retained.take()
        assertNull(retained.take())
        assertThrows(IllegalStateException::class.java) { retained.begin("cannot launch") { error("no target") } }
        assertNull(retained.take())
        assertTrue(retained.begin("fresh") { count++ })
        assertEquals("fresh", retained.take())
        store.clear()
        assertNotSame(retained, recreated())
    }

    @Test fun ourOwnShareReceiverCannotMakeAnEmptyChooserLookUsable() {
        assertFalse(ReplyFileExport.hasOtherReceiver("demo", emptyList()))
        assertFalse(ReplyFileExport.hasOtherReceiver("demo", listOf("demo", "demo")))
        assertTrue(ReplyFileExport.hasOtherReceiver("demo", listOf("demo", "other")))
    }
}
