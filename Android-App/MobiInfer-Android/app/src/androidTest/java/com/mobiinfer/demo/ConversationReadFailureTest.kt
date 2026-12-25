package com.mobiinfer.demo

import android.content.ContextWrapper
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.util.UUID

@RunWith(AndroidJUnit4::class)
class ConversationReadFailureTest {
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
