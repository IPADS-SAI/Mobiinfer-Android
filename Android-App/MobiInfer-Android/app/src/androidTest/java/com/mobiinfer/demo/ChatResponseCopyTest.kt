package com.mobiinfer.demo

import android.app.Activity
import android.content.ClipboardManager
import android.content.res.Configuration
import android.text.Spanned
import android.view.ContextThemeWrapper
import android.widget.TextView
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.ComposeView
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.testTagsAsResourceId
import androidx.compose.ui.unit.Density
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.mobiinfer.demo.ui.home.HomeChatList
import com.mobiinfer.demo.ui.home.HomeChatListCallbacks
import com.mobiinfer.demo.ui.home.HomeChatListState
import com.mobiinfer.demo.ui.home.HomeMarkdownRenderers
import com.mobiinfer.demo.ui.home.HomeTheme
import io.noties.markwon.ext.tables.TableRowSpan
import java.util.Locale
import kotlin.math.roundToInt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class ChatResponseCopyTest {
    @Test
    fun germanResponseActionsFitAndWorkAt320DpWithLargeText() {
        val state = HomeChatListState()
        val item = ChatMessage.AiMessage(
            id = 1L,
            text = "<think>private</think>\n```kt\n1\n```",
            replyComplete = true,
        )
        val markdown = "```kt\n1\n```"
        val copied = mutableListOf<String>()
        val exported = mutableListOf<Pair<ChatMessage.AiMessage, String>>()
        val spoken = mutableListOf<Long>()
        val ui = HomeAccessibility()
        var readAloudActionLabel = ""
        var readAloudStopLabel = ""
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                val germanConfig = Configuration().apply { setLocale(Locale.GERMAN) }
                val localized = activity.createConfigurationContext(germanConfig)
                readAloudActionLabel = localized.getString(R.string.read_aloud_action)
                readAloudStopLabel = localized.getString(R.string.read_aloud_stop)
                state.submitList(listOf(item))
                activity.renderGermanChat(
                    state,
                    HomeChatListCallbacks(
                        onCopyResponse = { copied.add(it) },
                        onReplyFile = { view, reply, text ->
                            assertTrue(view.isAttachedToWindow)
                            assertTrue(view.tag === reply)
                            exported.add(reply to text)
                        },
                        onSpeakClick = { spoken.add(it.id) },
                    ),
                )
            }
            val copy = ui.node("btn_copy_response") { it.isClickable && it.text.toString().contains("kopieren") }
            val code = ui.node("btn_copy_code") { it.isClickable && it.text.toString().contains("kopieren") }
            val files = ui.node("btn_reply_file") { it.isClickable && it.isEnabled }
            val speak = ui.node("btn_speak_response") { it.isClickable && it.isEnabled }
            val list = ui.node("recycler_chat").screenBounds()
            val minimum = (list.width() * 48f / 320f).roundToInt()
            for (button in listOf(copy, code, files, speak)) {
                val bounds = button.screenBounds()
                assertTrue(bounds.width() > 0 && list.contains(bounds))
            }
            assertTrue(files.screenBounds().width() >= minimum)
            assertTrue(files.screenBounds().height() >= minimum)
            assertTrue(!files.contentDescription.isNullOrEmpty())
            assertTrue(speak.screenBounds().width() >= minimum)
            assertTrue(speak.screenBounds().height() >= minimum)
            assertEquals(readAloudActionLabel, speak.contentDescription?.toString())
            ui.click("btn_copy_response")
            ui.click("btn_copy_code")
            ui.click("btn_reply_file")
            ui.click("btn_speak_response")
            scenario.onActivity { activity ->
                assertEquals(listOf(markdown), copied)
                assertTrue(exported.single().first === item)
                assertEquals(markdown, exported.single().second)
                assertEquals(listOf(item.id), spoken)
                val clipboard = activity.getSystemService(ClipboardManager::class.java)
                assertEquals("1", clipboard.primaryClip?.getItemAt(0)?.coerceToText(activity).toString())
                state.setSpeakingMessage(item.id)
            }
            ui.node("btn_speak_response") { it.contentDescription?.toString() == readAloudStopLabel }
            scenario.onActivity { state.setSpeakingMessage(null) }

            for (invalid in listOf(
                item.copy(replyComplete = false), item.copy(status = "Stopped"),
                item.copy(isGenerating = true), item.copy(isLoadingPlaceholder = true),
                item.copy(waitingForImage = true), item.copy(text = ""),
            )) {
                scenario.onActivity { state.submitList(listOf(invalid)) }
                ui.assertAbsent("btn_reply_file")
                if (invalid.isGenerating || invalid.isLoadingPlaceholder ||
                    invalid.waitingForImage || invalid.text.isEmpty()
                ) {
                    ui.assertAbsent("btn_speak_response")
                }
            }
            val fresh = item.copy()
            scenario.onActivity { state.submitList(listOf(fresh)) }
            ui.click("btn_reply_file")
            scenario.onActivity {
                assertTrue(exported.last().first === fresh)
                state.submitList(emptyList())
            }
            ui.assertAbsent("btn_reply_file")
            ui.assertAbsent("btn_speak_response")
        }
    }

    @OptIn(ExperimentalComposeUiApi::class)
    private fun Activity.renderGermanChat(state: HomeChatListState, callbacks: HomeChatListCallbacks) {
        val config = Configuration().apply {
            setLocale(Locale.GERMAN)
            fontScale = 1.4f
        }
        val localized = ContextThemeWrapper(this, R.style.Theme_MiniCPMVdemo).apply {
            applyOverrideConfiguration(config)
        }
        val renderers = HomeMarkdownRenderers(
            MarkdownRenderer.create(localized), MarkdownRenderer.createStreaming(localized),
        )
        setContentView(ComposeView(localized).apply {
            setContent {
                BoxWithConstraints(Modifier.fillMaxSize().semantics { testTagsAsResourceId = true }) {
                    CompositionLocalProvider(
                        LocalContext provides localized,
                        LocalConfiguration provides localized.resources.configuration,
                        LocalDensity provides Density(constraints.maxWidth / 320f, fontScale = 1.4f),
                    ) {
                        HomeTheme {
                            HomeChatList(state, renderers, callbacks, Modifier.fillMaxSize())
                        }
                    }
                }
            }
        })
    }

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

        val state = HomeChatListState()
        val ui = HomeAccessibility()
        val copied = mutableListOf<String>()
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity {
                state.submitList(listOf(completed))
                it.renderGermanChat(state, HomeChatListCallbacks(onCopyResponse = { text -> copied.add(text) }))
            }
            ui.click("btn_copy_response")
            ui.node("btn_copy_code")
            scenario.onActivity {
                assertEquals(listOf(markdown), copied)
                state.submitList(listOf(ChatMessage.AiMessage(2L, "普通历史回答")))
            }
            ui.assertAbsent("btn_copy_code")
            ui.node("tv_ai_text") { it.text?.toString() == "普通历史回答" }
            ui.click("btn_copy_response")
            scenario.onActivity {
                assertTrue(it.findViewById<TextView>(R.id.tv_ai_text).isTextSelectable)
                assertEquals(listOf(markdown, "普通历史回答"), copied)
                state.submitList(listOf(ChatMessage.AiMessage(5L, "4\n</think>\n\n4")))
            }
            ui.node("tv_ai_text") { it.text?.toString()?.trim() == "4" }
            ui.click("btn_copy_response")
            scenario.onActivity {
                assertEquals("4", copied.last())
                state.submitList(listOf(streaming.copy(text = "in progress")))
            }
            ui.assertAbsent("btn_copy_response")
            scenario.onActivity {
                state.submitList(listOf(ChatMessage.AiMessage(3L, "<think>hidden</think>")))
            }
            ui.assertAbsent("tv_ai_text")
            ui.assertAbsent("btn_copy_response")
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

        val state = HomeChatListState()
        val ui = HomeAccessibility()
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            val generating = ChatMessage.AiMessage(1L, "", isGenerating = true)
            scenario.onActivity {
                state.setActiveAiMessage(generating.id)
                state.submitList(listOf(generating))
                state.updateStreamingText(generating.id, "<think>First thought")
                it.renderGermanChat(state, HomeChatListCallbacks())
            }
            ui.node("tv_thinking_text") { it.text?.toString() == "First thought" }
            ui.assertAbsent("tv_ai_text")
            scenario.onActivity {
                state.clearActiveAiMessage()
                state.submitList(listOf(generating.copy(text = "<think>First thought", isGenerating = false)))
            }
            ui.node("tv_thinking_text") { it.text?.toString() == "First thought" }
            ui.assertAbsent("tv_ai_text")

            val tableReply = ChatMessage.AiMessage(2L, table)
            scenario.onActivity { state.submitList(listOf(tableReply)) }
            ui.node("tv_ai_text")
            scenario.onActivity {
                val answer = it.findViewById<TextView>(R.id.tv_ai_text)
                val text = answer.text as Spanned
                assertTrue(text.getSpans(0, text.length, TableRowSpan::class.java).isNotEmpty())
                assertTrue(answer.isTextSelectable)
            }
        }
    }
}
