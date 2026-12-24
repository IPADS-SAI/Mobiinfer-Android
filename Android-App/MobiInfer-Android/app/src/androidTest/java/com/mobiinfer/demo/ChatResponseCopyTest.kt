package com.mobiinfer.demo

import android.view.ContextThemeWrapper
import android.view.LayoutInflater
import android.view.View
import android.widget.TextView
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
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
            val adapter = ChatAdapter(MarkdownRenderer.create(context), MarkdownRenderer.createStreaming(context))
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
}
