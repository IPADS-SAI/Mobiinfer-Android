package com.mobiinfer.demo

import android.os.SystemClock
import android.view.inspector.WindowInspector
import android.widget.Button
import android.widget.EditText
import androidx.recyclerview.widget.RecyclerView
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.filters.SdkSuppress
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.Job
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Run on an empty, unlocked test install with -e isolatedChatTest true.
 * The active-chat delete dialog selects the most recent remaining chat, so
 * never run this fixture against a user's conversation list.
 */
@RunWith(AndroidJUnit4::class)
@SdkSuppress(minSdkVersion = 29)
class ConversationInlineSendTest {
    private val app = InstrumentationRegistry.getInstrumentation().targetContext.applicationContext
    private val a = ConversationStore.newDraftId()
    private val b = ConversationStore.newDraftId()
    private val kept = (1L..4L).map { ChatMessage.UserMessage(it, "B $it") }

    @Test
    fun deletingDuringModelLoadCannotRemoveTheNextChatsMessage() = withChats { scenario ->
        // Hold the real refresh join after the UI inserts A's placeholder.
        // Its ID is also the ID of a real, unrelated message in B.
        val gate = Job()
        try {
            scenario.onActivity {
                field("contextRefreshJob").set(it, gate)
                field("pendingPrompt").set(it, "Pending send from A")
                it.loadModelThenSend()
            }
            scenario.await("loading placeholder in A") {
                it.messages().any { m -> m is ChatMessage.AiMessage && m.isLoadingPlaceholder && m.id == 3L }
            }
            scenario.onActivity { it.call("confirmDeleteConversations", setOf(a)) }
            scenario.await("confirm delete") { activity ->
                WindowInspector.getGlobalWindowViews()
                    .mapNotNull { it.findViewById<Button>(android.R.id.button1) }
                    .firstOrNull { it.isShown && it.text.toString() == activity.getString(R.string.delete) }
                    ?.performClick() == true
            }
            scenario.awaitChat(b)
            gate.complete()
            scenario.await("load detached") { !field("isInlineModelLoad").getBoolean(it) }
            assertFalse(ConversationStore.list(app).any { it.id == a })
        } finally {
            gate.complete()
        }
    }

    @Test
    fun switchingChatsDetachesTheDownloadCardAndItsPendingSend() = withChats { scenario ->
        lateinit var cancel: Button
        scenario.onActivity {
            field("pendingPrompt").set(it, "Pending download in A")
            it.inlineDownloadCoordinator.showDownloadPrompt(LlamaEngine.getSelectedModel(app))
            cancel = it.bindCancelButton(expectedId = 2L)
            it.call("openConversation", b, false, false)
        }
        scenario.awaitChat(b)
        scenario.onActivity {
            assertNull(field("pendingPrompt").get(it))
            // A stale cancel action must never use card 2 to remove B's message 2
            // or disturb a subsequent send in B.
            field("pendingPrompt").set(it, "Pending send from B")
            assertTrue(cancel.performClick())
            assertEquals("Pending send from B", field("pendingPrompt").get(it))
            field("pendingPrompt").set(it, null)
        }
    }

    @Test
    fun staleCancelCannotDismissAnotherChatsIdenticalDownloadCard() = withChats(aSize = kept.size) { scenario ->
        val model = LlamaEngine.getSelectedModel(app)
        lateinit var cancelA: Button
        scenario.onActivity {
            field("pendingPrompt").set(it, "Pending download in A")
            it.inlineDownloadCoordinator.showDownloadPrompt(model)
            cancelA = it.bindCancelButton(expectedId = 5L)
            it.call("openConversation", b, false, false)
        }
        scenario.awaitChat(b)
        scenario.onActivity {
            field("pendingPrompt").set(it, "Draft in B")
            it.inlineDownloadCoordinator.showDownloadPrompt(model)
            val cancelB = it.bindCancelButton(expectedId = 5L)
            assertTrue(cancelA.performClick())
            assertTrue("B's card was removed by A", it.inlineDownloadCoordinator.hasActiveCard)
            assertEquals("Draft in B", field("pendingPrompt").get(it))
            assertTrue(cancelB.performClick())
            assertFalse(it.inlineDownloadCoordinator.hasActiveCard)
            assertEquals("Draft in B", it.findViewById<EditText>(R.id.et_input).text.toString())
        }
    }

    // Keep the actual bound callback alive across list updates, independent of holder recycling.
    private fun MainActivity.bindCancelButton(expectedId: Long): Button {
        val card = messages().filterIsInstance<ChatMessage.ModelDownloadPrompt>().single()
        assertEquals(expectedId, card.id)
        val list = findViewById<RecyclerView>(R.id.recycler_chat)
        val adapter = list.adapter as ChatAdapter
        val row = layoutInflater.inflate(R.layout.item_download_prompt, list, false)
        adapter.DownloadPromptViewHolder(row).bind(card)
        return row.findViewById(R.id.btn_download_cancel)
    }

    private fun withChats(aSize: Int = 1, exercise: (ActivityScenario<MainActivity>) -> Unit) {
        assumeTrue(InstrumentationRegistry.getArguments().getString("isolatedChatTest") == "true")
        assumeTrue(ConversationStore.list(app).isEmpty())
        LlamaEngine.getInstance(app)
        runBlocking { withTimeout(30_000) { LlamaEngine.awaitBackendProbed() } }
        val model = LlamaEngine.getSelectedModel(app)
        assumeTrue(!model.isImage && !model.isTts)
        try {
            ConversationStore.save(app, b, kept)
            ConversationStore.save(app, a, (1..aSize).map { ChatMessage.UserMessage(it.toLong(), "A $it") })
            ActivityScenario.launch(MainActivity::class.java).use { scenario ->
                scenario.onActivity { it.call("openConversation", a, false, false) }
                scenario.awaitChat(a)
                exercise(scenario)
                scenario.onActivity {
                    assertNull(field("pendingPrompt").get(it))
                    assertEquals(kept, it.messages())
                    it.call("persistCurrentConversation")
                }
                drainWrites()
                assertEquals(kept, ConversationStore.load(app, b))
                scenario.onActivity { it.call("openConversation", b, false, false) }
                scenario.awaitChat(b)
                scenario.onActivity { assertEquals(kept, it.messages()) }
            }
        } finally {
            drainWrites()
            val remaining = ConversationStore.list(app).map { it.id }
            if (a in remaining) ConversationStore.delete(app, a)
            if (b in remaining) ConversationStore.delete(app, b)
        }
    }

    private fun drainWrites() = runBlocking { withContext(ConversationStore.ioDispatcher) {} }

    private fun field(name: String) =
        MainActivity::class.java.getDeclaredField(name).apply { isAccessible = true }

    private fun MainActivity.messages() = field("messages").get(this) as List<*>

    private fun MainActivity.call(name: String, vararg args: Any?) {
        val method = MainActivity::class.java.declaredMethods.single {
            it.name == name && it.parameterCount == args.size
        }
        method.isAccessible = true
        method.invoke(this, *args)
    }

    private fun ActivityScenario<MainActivity>.awaitChat(id: String) = await("chat $id") {
        field("currentConversationId").get(it) == id && !field("isLoadingConversation").getBoolean(it)
    }

    private fun ActivityScenario<MainActivity>.await(step: String, ready: (MainActivity) -> Boolean) {
        val end = SystemClock.elapsedRealtime() + 15_000
        while (SystemClock.elapsedRealtime() < end) {
            var done = false
            onActivity { done = ready(it) }
            if (done) return
            SystemClock.sleep(50)
        }
        error("Timed out waiting for $step")
    }
}
