package com.mobiinfer.demo

import android.content.ContextWrapper
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.util.UUID

@RunWith(AndroidJUnit4::class)
class ConversationReadFailureTest {
    @Test
    fun batchDeleteRemovesSelectedChatsAndKeepsAnyThatCouldNotBeDeleted() {
        val app = InstrumentationRegistry.getInstrumentation().targetContext
        val root = File(app.cacheDir, "conversation-delete-${UUID.randomUUID()}")
        val isolated = object : ContextWrapper(app) {
            override fun getFilesDir(): File = root
        }
        ConversationStore.invalidateIndexCacheForTest()
        try {
            assertTrue(root.mkdirs())
            for (id in listOf("active", "temporary", "blocked", "keep")) {
                ConversationStore.save(isolated, id, listOf(ChatMessage.UserMessage(1, id)))
            }
            ConversationStore.setCurrentId(isolated, "active")
            File(root, "conversations/blocked/unrelated.txt").writeText("Keep this file")

            val failed = ConversationStore.deleteAll(isolated, setOf("active", "temporary", "blocked"))
            assertEquals(setOf("blocked"), failed)
            assertEquals(setOf("blocked", "keep"), ConversationStore.list(isolated).map { it.id }.toSet())
            assertTrue(ConversationStore.currentId(isolated) in setOf("blocked", "keep"))
            assertFalse(File(root, "conversations/active").exists())
            assertFalse(File(root, "conversations/temporary").exists())
            assertEquals("Keep this file", File(root, "conversations/blocked/unrelated.txt").readText())
        } finally {
            ConversationStore.invalidateIndexCacheForTest()
            root.deleteRecursively()
        }
    }

    @Test
    fun damagedMiddleTurnCannotBecomeAPartialCheckpoint() {
        val app = InstrumentationRegistry.getInstrumentation().targetContext
        val root = File(app.cacheDir, "conversation-read-${UUID.randomUUID()}")
        val isolated = object : ContextWrapper(app) {
            override fun getFilesDir(): File = root
        }
        val file = File(root, "conversations/test/messages.json")
        try {
            assertTrue(file.parentFile!!.mkdirs())
            file.writeText("[]")
            assertTrue(ConversationStore.loadOrNull(isolated, "test")?.isEmpty() == true)
            val first = """{"type":"user","id":1,"text":"first"}"""
            val last = """{"type":"user","id":3,"text":"last"}"""
            file.writeText("[$first,$last]")
            assertEquals(2, ConversationStore.loadOrNull(isolated, "test")?.size)
            for (bad in listOf("""{"type":"ai","text":"missing id"}""", """{"type":"unknown","id":2}""", "null")) {
                val raw = "[$first,$bad,$last]"
                file.writeText(raw)
                assertNull(ConversationStore.loadOrNull(isolated, "test"))
                assertTrue(ConversationStore.load(isolated, "test").isEmpty())
                assertEquals(raw, file.readText())
            }
        } finally {
            root.deleteRecursively()
        }
    }
}
