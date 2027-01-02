package com.mobiinfer.demo

import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.util.zip.ZipFile
import java.util.zip.ZipInputStream
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ConversationBatchExporterTest {

    @get:Rule val tempDir = TemporaryFolder()

    private val labels = ConversationMarkdownExporter.ExportLabels(
        defaultTitle = "MobiInfer Chat Export",
        modelLabel = "Model",
        exportedAtLabel = "Exported",
        userLabel = "User",
        assistantLabel = "Assistant",
        thinkingSummaryLabel = "Thinking",
        documentAttachmentLabel = "Document",
        imageAttachmentLabel = "Image attached",
        videoAttachmentLabel = "Video attached",
        generatedImageLabel = "Generated image",
        truncatedNotice = "... (Export truncated due to length limit)",
    )

    private val firstConversation = listOf(
        ChatMessage.UserMessage(id = 1L, text = "First question"),
        ChatMessage.AiMessage(id = 2L, text = "First answer"),
    )

    private val chineseConversation = listOf(
        ChatMessage.UserMessage(id = 3L, text = "请总结季度报告"),
        ChatMessage.AiMessage(id = 4L, text = "简报：收入增长 18%。"),
    )

    @Test
    fun buildEntriesReusesSingleConversationMarkdownFormatAndSkipsEmptyInputs() {
        val inputs = listOf(
            ConversationBatchExporter.ConversationExportInput(
                id = "a",
                title = "First Chat",
                messages = firstConversation,
            ),
            ConversationBatchExporter.ConversationExportInput(
                id = "empty",
                title = "Empty Chat",
                messages = listOf(ChatMessage.WelcomeCard()),
            ),
            ConversationBatchExporter.ConversationExportInput(
                id = "zh",
                title = "季度报告",
                messages = chineseConversation,
            ),
            ConversationBatchExporter.ConversationExportInput(
                id = "derived",
                title = null,
                messages = listOf(
                    ChatMessage.UserMessage(id = 5L, text = "Derived title question"),
                    ChatMessage.AiMessage(id = 6L, text = "Derived answer"),
                ),
            ),
        )

        val result = ConversationBatchExporter.buildEntries(
            inputs = inputs,
            modelName = "Qwen4-35B-A3B",
            exportedAt = "2027-01-01 12:34",
            labels = labels,
            defaultFileTitle = "MobiInfer Chat Export",
        )

        assertEquals(listOf("empty"), result.skippedIds)
        assertEquals(
            listOf("First Chat.md", "季度报告.md", "Derived title question.md"),
            result.entries.map { it.fileName },
        )

        val expectedFirst = ConversationMarkdownExporter.export(
            turns = ConversationMarkdownExporter.fromChatMessages(firstConversation),
            modelName = "Qwen4-35B-A3B",
            exportedAt = "2027-01-01 12:34",
            conversationTitle = "First Chat",
            labels = labels,
        )
        assertEquals(expectedFirst?.markdown, result.entries[0].markdown)

        val chineseEntry = result.entries[1]
        assertTrue(chineseEntry.markdown.startsWith("# 季度报告\n"))
        assertTrue(chineseEntry.markdown.contains("请总结季度报告"))
        assertTrue(chineseEntry.markdown.contains("简报：收入增长 18%。"))

        val derivedEntry = result.entries[2]
        assertTrue(derivedEntry.markdown.startsWith("# Derived title question\n"))
        assertTrue(derivedEntry.markdown.contains("Derived answer"))
    }

    @Test
    fun buildEntriesHonorsLengthLimitAndKeepsUtf8Content() {
        val longMessages = listOf(
            ChatMessage.UserMessage(id = 1L, text = "长问题".repeat(80)),
            ChatMessage.AiMessage(id = 2L, text = "A".repeat(400)),
        )
        val result = ConversationBatchExporter.buildEntries(
            inputs = listOf(
                ConversationBatchExporter.ConversationExportInput(
                    id = "long",
                    title = "长对话",
                    messages = longMessages,
                )
            ),
            modelName = "Model",
            exportedAt = "2027-01-01 12:34",
            labels = labels,
            defaultFileTitle = "Fallback",
            maxChars = 300,
        )
        assertEquals(1, result.entries.size)
        assertTrue(result.entries.single().markdown.length <= 300)
        assertTrue(result.entries.single().markdown.contains(labels.truncatedNotice))
    }

    @Test
    fun sanitizesUnsafeReservedAndBlankFileNames() {
        assertEquals(
            "evil title",
            ConversationBatchExporter.sanitizeFileNameBase("../evil/title", "Fallback"),
        )
        assertEquals(
            "a b c d e f g h i",
            ConversationBatchExporter.sanitizeFileNameBase("a\\b:c*d?e\"f<g>h|i", "Fallback"),
        )
        assertEquals("_CON", ConversationBatchExporter.sanitizeFileNameBase("CON", "Fallback"))
        assertEquals("_lpt1", ConversationBatchExporter.sanitizeFileNameBase("lpt1", "Fallback"))
        assertEquals("name", ConversationBatchExporter.sanitizeFileNameBase("  name...  ", "Fallback"))
        assertEquals("new line", ConversationBatchExporter.sanitizeFileNameBase("new\nline\t", "Fallback"))
        assertEquals("Fallback", ConversationBatchExporter.sanitizeFileNameBase("   ", "Fallback"))
        assertEquals("Fallback", ConversationBatchExporter.sanitizeFileNameBase(null, "Fallback"))
        assertEquals("chat", ConversationBatchExporter.sanitizeFileNameBase("...", "   "))

        val emojiTitle = "a" + "\uD83D\uDE80".repeat(100)
        val truncated = ConversationBatchExporter.sanitizeFileNameBase(emojiTitle, "Fallback")
        assertTrue(truncated.length <= 80)
        assertFalse(Character.isHighSurrogate(truncated.last()))

        val names = ConversationBatchExporter.uniqueFileNames(
            titles = listOf("Same", "same", "SAME", "", "Notes"),
            fallbackTitle = "Fallback",
        )
        assertEquals(
            listOf("Same.md", "same-2.md", "SAME-3.md", "Fallback.md", "Notes.md"),
            names,
        )
        assertEquals(names.size, names.map { it.lowercase() }.toSet().size)
    }

    @Test
    fun writeZipStoresUtf8EntryNamesContentAndDeduplicates() {
        val zipFile = File(tempDir.root, "export.zip")
        val entries = listOf(
            ConversationBatchExporter.BatchEntry(
                fileName = "季度报告.md",
                markdown = "# 季度报告\n\n收入增长 18%。",
            ),
            ConversationBatchExporter.BatchEntry(
                fileName = "Notes.md",
                markdown = "# Notes\n\nPlain ASCII content",
            ),
        )

        ConversationBatchExporter.writeZip(zipFile, entries)

        assertTrue(zipFile.isFile)
        assertFalse(File(tempDir.root, "export.zip.tmp").exists())
        ZipFile(zipFile, Charsets.UTF_8).use { zip ->
            assertEquals(entries.map { it.fileName }.toSet(), zip.entries().toList().map { it.name }.toSet())
            for (entry in entries) {
                val zipEntry = zip.getEntry(entry.fileName)
                assertNotNull(zipEntry)
                val content = zip.getInputStream(zipEntry).use { it.readBytes().toString(Charsets.UTF_8) }
                assertEquals(entry.markdown, content)
            }
        }
        ZipInputStream(BufferedInputStream(FileInputStream(zipFile)), Charsets.UTF_8).use { input ->
            val seen = mutableListOf<String>()
            var entry = input.nextEntry
            while (entry != null) {
                seen += entry.name
                input.closeEntry()
                entry = input.nextEntry
            }
            assertEquals(entries.map { it.fileName }, seen)
        }

        // The first entry has a non-ASCII name, so its local header must set the UTF-8 flag.
        val bytes = zipFile.readBytes()
        val generalPurposeFlag = (bytes[6].toInt() and 0xFF) or ((bytes[7].toInt() and 0xFF) shl 8)
        assertTrue("ZIP entry must advertise UTF-8 names", generalPurposeFlag and 0x0800 != 0)
        assertNull(
            "Entry names must never contain path separators",
            entries.firstOrNull { entry ->
                entry.fileName.contains('/') || entry.fileName.contains('\\') || entry.fileName.contains("..")
            },
        )
    }

    @Test
    fun stageBatchZipPrunesPriorExportsAndKeepsUnrelatedFiles() {
        val cacheDir = tempDir.newFolder("cache")
        val exportDir = File(cacheDir, "chat_exports").apply { mkdirs() }
        val staleMarkdown = File(exportDir, "mobiinfer-chat-20260101-0000.md").apply { writeText("old") }
        val staleZip = File(exportDir, "mobiinfer-chat-batch-20260101-0000.zip").apply { writeText("old") }
        val unrelated = File(exportDir, "keep-me.txt").apply { writeText("keep") }

        val entries = listOf(
            ConversationBatchExporter.BatchEntry(
                fileName = "Chat.md",
                markdown = "# Chat\n\nHello UTF-8 世界",
            )
        )
        val staged = ChatExportCoordinator.stageBatchZipFile(
            cacheDir = cacheDir,
            exportedAt = "2027-01-01 12:34",
            entries = entries,
        )

        assertEquals("mobiinfer-chat-batch-202701011234.zip", staged.name)
        assertFalse(staleMarkdown.exists())
        assertFalse(staleZip.exists())
        assertTrue(unrelated.exists())
        assertTrue(staged.isFile)
        ZipFile(staged, Charsets.UTF_8).use { zip ->
            val entry = zip.getEntry("Chat.md")
            assertNotNull(entry)
            val content = zip.getInputStream(entry).use { it.readBytes().toString(Charsets.UTF_8) }
            assertEquals("# Chat\n\nHello UTF-8 世界", content)
        }
    }

    @Test
    fun safeBatchZipFileNameUsesOnlyTimestampDigits() {
        assertEquals(
            "mobiinfer-chat-batch-202701011234.zip",
            ChatExportCoordinator.buildSafeBatchExportFileName("2027-01-01 12:34"),
        )
        assertEquals(
            "mobiinfer-chat-batch-export.zip",
            ChatExportCoordinator.buildSafeBatchExportFileName("../evil/../../"),
        )
    }
}
