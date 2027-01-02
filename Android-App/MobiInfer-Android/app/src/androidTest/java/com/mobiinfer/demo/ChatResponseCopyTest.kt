package com.mobiinfer.demo

import android.text.Spanned
import android.view.ContextThemeWrapper
import android.view.LayoutInflater
import android.view.View
import android.widget.FrameLayout
import android.widget.TextView
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import io.noties.markwon.ext.tables.TableRowSpan
import kotlin.math.roundToInt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class ChatResponseCopyTest {
    @Test
    fun replyFileActionsRespectCompletionRebindingAndSmallScreenLargeText() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        instrumentation.runOnMainSync {
            val base = instrumentation.targetContext
            val config = android.content.res.Configuration(base.resources.configuration).apply {
                setLocale(java.util.Locale.GERMAN)
                fontScale = 1.4f
            }
            val context = ContextThemeWrapper(base.createConfigurationContext(config), R.style.Theme_MiniCPMVdemo)
            val adapter = ChatAdapter(MarkdownRenderer.create(context))
            val row = LayoutInflater.from(context).inflate(R.layout.item_ai_message, null)
            val holder = adapter.AiMessageViewHolder(row)
            val files = row.findViewById<View>(R.id.btn_reply_file)
            val speak = row.findViewById<View>(R.id.btn_speak_response)
            val copy = row.findViewById<View>(R.id.btn_copy_response)
            val code = row.findViewById<View>(R.id.btn_copy_code)
            val item = ChatMessage.AiMessage(
                id = 1L, text = "<think>private</think>\n```kt\n1\n```\n\n```kt\n2\n```", replyComplete = true,
            )
            val selected = mutableListOf<Pair<ChatMessage.AiMessage, String>>()
            fun hidden() {
                assertEquals(View.GONE, files.visibility)
                assertFalse(files.hasOnClickListeners())
                assertTrue(files.tag == null)
            }
            holder.bind(item)
            hidden()
            adapter.onReplyFile = { _, reply, markdown -> selected.add(reply to markdown) }
            val spoken = mutableListOf<Long>()
            adapter.onSpeakClick = { spoken += it.id }
            holder.bind(item)
            val width = (320 * context.resources.displayMetrics.density).toInt()
            row.measure(
                View.MeasureSpec.makeMeasureSpec(width, View.MeasureSpec.EXACTLY),
                View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED),
            )
            row.layout(0, 0, width, row.measuredHeight)
            for (button in listOf(copy, code, files, speak)) {
                assertEquals(View.VISIBLE, button.visibility)
                assertTrue(button.width > 0)
                assertTrue(button.left >= 0 && button.right <= (button.parent as View).width)
            }
            assertTrue(files.contentDescription.isNotBlank())
            assertTrue(files.performClick())
            assertTrue(selected.single().first === item)
            assertEquals("```kt\n1\n```\n\n```kt\n2\n```", selected.single().second)
            val minimum = (48 * context.resources.displayMetrics.density).roundToInt()
            assertTrue(files.width >= minimum && files.height >= minimum)
            assertTrue(speak.width >= minimum && speak.height >= minimum)
            assertEquals(context.getString(R.string.read_aloud_action), speak.contentDescription)
            assertTrue(speak.performClick())
            assertEquals(listOf(item.id), spoken)
            adapter.setSpeakingMessage(item.id)
            holder.bind(item)
            assertEquals(context.getString(R.string.read_aloud_stop), speak.contentDescription)
            holder.showPending(waiting = true)
            hidden()
            assertEquals(View.GONE, speak.visibility)
            assertFalse(speak.hasOnClickListeners())
            holder.bind(item)
            holder.updateText("partial")
            hidden()
            for (invalid in listOf(
                item.copy(replyComplete = false), item.copy(status = "Stopped"), item.copy(isGenerating = true),
                item.copy(isLoadingPlaceholder = true), item.copy(waitingForImage = true), item.copy(text = ""),
            )) {
                holder.bind(invalid)
                hidden()
            }
            val fresh = item.copy()
            holder.bind(fresh)
            assertTrue(files.performClick())
            assertTrue(selected.last().first === fresh)
            holder.onRecycled()
            hidden()
        }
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
    fun restoredAnswersCopyMarkdownAndRecycledRowsForgetTheirListeners() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        instrumentation.runOnMainSync {
            val context = ContextThemeWrapper(instrumentation.targetContext, R.style.Theme_MiniCPMVdemo)
            val adapter = ChatAdapter(MarkdownRenderer.create(context))
            val copied = mutableListOf<String>()
            adapter.setOnCopyResponse { copied.add(it) }
            val row = LayoutInflater.from(context).inflate(R.layout.item_ai_message, null)
            val holder = adapter.AiMessageViewHolder(row)
            val actions = row.findViewById<View>(R.id.layout_ai_actions)
            val copy = row.findViewById<View>(R.id.btn_copy_response)
            val code = row.findViewById<View>(R.id.btn_copy_code)
            val markdown = "| A | B |\n|---|---|\n| 1 | 2 |\n\n```py\nprint(1)\n```"
            holder.bind(ChatMessage.AiMessage(1, "<think>private</think>\n$markdown"))
            assertEquals(View.VISIBLE, actions.visibility)
            assertEquals(View.VISIBLE, code.visibility)
            assertTrue(copy.performClick())
            holder.bind(ChatMessage.AiMessage(2, "普通历史回答"))
            assertEquals(View.VISIBLE, actions.visibility)
            assertEquals(View.GONE, code.visibility)
            assertTrue(row.findViewById<TextView>(R.id.tv_ai_text).isTextSelectable)
            assertTrue(copy.performClick())
            assertEquals(listOf(markdown, "普通历史回答"), copied)
            holder.bind(ChatMessage.AiMessage(5, "4\n</think>\n\n4"))
            assertEquals("4", row.findViewById<TextView>(R.id.tv_ai_text).text.toString().trim())
            assertTrue(copy.performClick())
            assertEquals("4", copied.last())
            holder.updateText("in progress")
            assertEquals(View.GONE, actions.visibility)
            assertFalse(copy.hasOnClickListeners())
            holder.bind(ChatMessage.AiMessage(3, "<think>hidden</think>"))
            assertEquals(View.GONE, actions.visibility)
            holder.bind(ChatMessage.AiMessage(4, "once"))
            holder.onRecycled()
            assertFalse(copy.hasOnClickListeners())
        }
    }

    @Test
    fun liveThinkingSurvivesLateBindingAndTablesAreFormattedOnCompletion() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        instrumentation.runOnMainSync {
            val context = ContextThemeWrapper(instrumentation.targetContext, R.style.Theme_MiniCPMVdemo)
            val adapter = ChatAdapter(MarkdownRenderer.create(context))
            val parent = FrameLayout(context)
            val item = ChatMessage.AiMessage(1, "", isGenerating = true)
            adapter.setActiveAiMessage(item.id)
            adapter.submitList(listOf(item))
            adapter.updateStreamingText(item.id, "<think>First thought")
            val holder = adapter.onCreateViewHolder(parent, adapter.getItemViewType(0)) as ChatAdapter.AiMessageViewHolder
            adapter.onBindViewHolder(holder, 0)
            val row = holder.itemView
            val thinking = row.findViewById<TextView>(R.id.tv_thinking_text)
            val answer = row.findViewById<TextView>(R.id.tv_ai_text)
            assertEquals(View.VISIBLE, thinking.visibility)
            assertEquals("First thought", thinking.text.toString())

            holder.bind(item.copy(text = "<think>First thought", isGenerating = false))
            assertEquals("First thought", thinking.text.toString())
            assertEquals(View.GONE, answer.visibility)

            val table = "| A | B |\n|---|---|\n| 1 | 2 |"
            holder.bind(item.copy(id = 2, text = table))
            assertEquals(table, answer.text.toString())
            val streamingSpans = (answer.text as? Spanned)?.getSpans(0, answer.length(), TableRowSpan::class.java)
            assertTrue(streamingSpans.isNullOrEmpty())
            holder.bind(item.copy(id = 2, text = table, isGenerating = false))
            assertTrue((answer.text as Spanned).getSpans(0, answer.length(), TableRowSpan::class.java).isNotEmpty())
        }
    }
}
