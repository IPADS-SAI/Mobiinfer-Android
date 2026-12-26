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
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class ChatResponseCopyTest {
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
