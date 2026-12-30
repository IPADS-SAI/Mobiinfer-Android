package com.mobiinfer.demo

import android.text.Spanned
import android.view.ContextThemeWrapper
import android.widget.TextView
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.mobiinfer.demo.ui.home.HomeChatListState
import io.noties.markwon.ext.tables.TableRowSpan
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class ChatResponseCopyTest {
    @Test
    fun replyFileActionsRespectCompletionAndRebinding() {
        val item = ChatMessage.AiMessage(
            id = 1L,
            text = "<think>private</think>\n```kt\n1\n```\n\n```kt\n2\n```",
            replyComplete = true,
        )
        val expectedMarkdown = "```kt\n1\n```\n\n```kt\n2\n```"
        assertEquals(expectedMarkdown, ReplyMarkdown.extract(item))

        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val state = HomeChatListState()
        instrumentation.runOnMainSync {
            state.setConversationListToken("load-a")
            state.submitList(listOf(item))
        }
        assertTrue(state.isCurrentInstance(item))

        val target = ReplyFileTarget(item, "conv-a", 1L, expectedMarkdown)
        assertEquals(expectedMarkdown, target.snapshot("conv-a", 1L, listOf(item)))
        assertNull(target.snapshot("conv-b", 1L, listOf(item)))
        assertNull(target.snapshot("conv-a", 2L, listOf(item)))

        val fresh = item.copy()
        instrumentation.runOnMainSync { state.submitList(listOf(fresh)) }
        assertTrue(state.isCurrentInstance(fresh))
        assertFalse(state.isCurrentInstance(item))
        assertNull(target.snapshot("conv-a", 1L, listOf(fresh)))

        for (invalid in listOf(
            item.copy(replyComplete = false),
            item.copy(status = "Stopped"),
            item.copy(isGenerating = true),
            item.copy(isLoadingPlaceholder = true),
            item.copy(waitingForImage = true),
            item.copy(text = ""),
        )) {
            assertNull(ReplyMarkdown.extract(invalid))
        }

        val epochBefore = state.conversationEpoch
        instrumentation.runOnMainSync { state.setConversationListToken("load-b") }
        assertTrue(state.conversationEpoch > epochBefore)
    }

    @Test
    fun replyShareIntentGrantsOneReadOnlyFileAndDoesNotContainTheBody() {
        val app = InstrumentationRegistry.getInstrumentation().targetContext
        val dir = java.io.File(app.cacheDir, "chat_exports/tests-" + java.util.UUID.randomUUID())
        try {
            val body = "markdown-😀".repeat(70_000)
            val file = ReplyFileExport.stage(dir, body)
            val intent = ChatExportCoordinator.replyShareIntent(app, file)
            val uri = requireNotNull(intent.clipData?.getItemAt(0)?.uri)
            val displayName = android.provider.OpenableColumns.DISPLAY_NAME
            app.contentResolver.query(uri, arrayOf(displayName), null, null, null)?.use { cursor ->
                assertTrue(cursor.moveToFirst())
                assertEquals("MobiInfer-reply.md", cursor.getString(0))
            } ?: error("Missing metadata for the Markdown file")
            assertEquals(android.content.Intent.ACTION_SEND, intent.action)
            assertEquals("text/markdown", intent.type)
            assertEquals(android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION, intent.flags)
            assertEquals(setOf(android.content.Intent.EXTRA_STREAM), intent.extras?.keySet())
            assertEquals(uri, androidx.core.content.IntentCompat.getParcelableExtra(
                intent, android.content.Intent.EXTRA_STREAM, android.net.Uri::class.java,
            ))
            assertEquals(1, intent.clipData?.itemCount)
            assertEquals(uri, intent.clipData?.getItemAt(0)?.uri)
            assertEquals(body, app.contentResolver.openInputStream(uri)?.bufferedReader()?.use { it.readText() })
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun restoredAnswersCopyMarkdownAndForgetReplacedRows() {
        val markdown = "| A | B |\n|---|---|\n| 1 | 2 |\n\n```py\nprint(1)\n```"
        val parsed = AssistantReply.parse("<think>hidden</think>\n$markdown")
        assertEquals(markdown, MarkdownEscape.normalizeResponseText(parsed.answer))
        val blocks = MarkdownCodeBlockExtractor.extract(markdown)
        assertEquals(1, blocks.size)
        assertEquals("py", blocks.single().language)
        assertEquals("print(1)", blocks.single().code)

        assertEquals("普通历史回答", AssistantReply.parse("普通历史回答").answer)
        assertTrue(MarkdownCodeBlockExtractor.extract("普通历史回答").isEmpty())

        val closingOnly = AssistantReply.parse("4\n</think>\n\n4")
        assertEquals("4", MarkdownEscape.normalizeResponseText(closingOnly.answer).trim())
        assertTrue(AssistantReply.parse("<think>hidden</think>").answer.isBlank())

        val streaming = ChatMessage.AiMessage(1, "<think>hidden</think>\n$markdown", isGenerating = true)
        assertNull(ReplyMarkdown.extract(streaming))
        val completed = ChatMessage.AiMessage(1, "<think>hidden</think>\n$markdown", replyComplete = true)
        assertEquals(markdown, ReplyMarkdown.extract(completed))

        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val state = HomeChatListState()
        instrumentation.runOnMainSync {
            state.submitList(listOf(completed))
            assertTrue(state.isCurrentInstance(completed))
            state.setActiveAiMessage(4L)
            assertEquals(4L, state.activeAiId)
            state.onListDetached()
            assertEquals(-1L, state.activeAiId)
            val replacement = completed.copy(text = "once")
            state.submitList(listOf(replacement))
            assertFalse(state.isCurrentInstance(completed))
            assertTrue(state.isCurrentInstance(replacement))
        }
    }

    @Test
    fun liveThinkingSurvivesStreamingAndTablesFormatOnCompletion() {
        val live = AssistantReply.parse("<think>First thought", isGenerating = true)
        assertTrue(live.isThinking)
        assertEquals("First thought", live.thinking)
        assertEquals("", live.answer)

        val late = AssistantReply.parse("<think>First thought", isGenerating = false)
        assertFalse(late.isThinking)
        assertEquals("First thought", late.thinking)
        assertEquals("", late.answer)

        val table = "| A | B |\n|---|---|\n| 1 | 2 |"
        val streamingPlan = StreamingTableMarkdown.plan(table, isGenerating = true)
        assertTrue(streamingPlan.useTablePlugin)
        assertEquals("| A | B |\n|---|---|", streamingPlan.committedText)
        assertEquals("| 1 | 2 |", streamingPlan.pendingTailText)
        val completedPlan = StreamingTableMarkdown.plan(table, isGenerating = false)
        assertTrue(completedPlan.useTablePlugin)
        assertEquals(table, completedPlan.committedText)
        assertNull(completedPlan.pendingTailText)

        val instrumentation = InstrumentationRegistry.getInstrumentation()
        instrumentation.runOnMainSync {
            val context = ContextThemeWrapper(instrumentation.targetContext, R.style.Theme_MiniCPMVdemo)
            val fullView = TextView(context)
            MarkdownRenderer.create(context).setMarkdown(fullView, table)
            val fullText = fullView.text as Spanned
            assertTrue(fullText.getSpans(0, fullText.length, TableRowSpan::class.java).isNotEmpty())
            val streamingView = TextView(context)
            MarkdownRenderer.createStreaming(context).setMarkdown(streamingView, table)
            val streamingText = streamingView.text as? Spanned
            assertTrue(
                streamingText == null ||
                    streamingText.getSpans(0, streamingText.length, TableRowSpan::class.java).isEmpty()
            )
        }
    }
}
