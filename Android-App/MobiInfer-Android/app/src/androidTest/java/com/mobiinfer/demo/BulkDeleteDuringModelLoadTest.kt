package com.mobiinfer.demo

import android.os.SystemClock
import android.view.accessibility.AccessibilityNodeInfo
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.mobiinfer.demo.ui.home.HomeUiStateHolder
import java.util.UUID
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class BulkDeleteDuringModelLoadTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val app = instrumentation.targetContext

    @Before
    fun requireIsolatedInstall() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("isolatedChatTest") == "true")
        assumeTrue(ConversationStore.list(app).isEmpty())
    }

    @Test
    fun drawerSelectAllCanBeCancelledThenConfirmedWithoutRevivingTheActiveChat() {
        val ids = List(3) { UUID.randomUUID().toString() }.toSet()
        try {
            ids.forEach { ConversationStore.save(app, it, listOf(ChatMessage.UserMessage(1L, "Chat $it"))) }
            ActivityScenario.launch(MainActivity::class.java).use { scenario ->
                scenario.onActivity { it.openChat(ids.first()) }
                await(scenario, "all three chats in the drawer") {
                    currentId() == ids.first() &&
                        homeUi().drawerContent.conversations.size == ids.size &&
                        homeUi().drawerContent.selection.selectModeEnabled
                }
                val ui = HomeAccessibility()
                ui.click("btn_menu")
                ui.click("btn_drawer_select")
                assertFalse(ui.node("btn_drawer_delete").isEnabled)
                ui.click("btn_conv_select_all")
                ui.node("btn_drawer_delete") { it.isEnabled }
                ui.click("btn_conv_select_all")
                ui.node("btn_drawer_delete") { !it.isEnabled }
                ui.click("btn_conv_select_all")
                ui.click("btn_drawer_delete")
                pressDialogButton("button2")
                await(scenario, "the cancelled dialog to close") { hasWindowFocus() }
                assertEquals(ids, ConversationStore.list(app).map { it.id }.toSet())
                ui.click("btn_drawer_delete")
                pressDialogButton("button1")
                await(scenario, "a new empty draft after confirmation") {
                    currentId() != null && currentId() !in ids &&
                        homeUi().drawerContent.conversations.isEmpty() &&
                        !homeUi().drawerContent.selection.selectModeEnabled
                }
            }
            runBlocking {
                withContext(ConversationStore.ioDispatcher) { assertTrue(ConversationStore.list(app).isEmpty()) }
            }
        } finally {
            runBlocking { withContext(ConversationStore.ioDispatcher) { ConversationStore.deleteAll(app, ids) } }
        }
    }

    @Test
    fun delayedSuccessDoesNotSendIntoOrRemoveMessagesFromAnotherChat() {
        verifyDelayedLoad { }
    }

    @Test
    fun delayedFailureDoesNotRestoreComposerOrRemoveMessagesFromAnotherChat() {
        verifyDelayedLoad { error("Synthetic model load failure") }
    }

    private fun verifyDelayedLoad(finishLoad: () -> Unit) {
        val prefix = UUID.randomUUID().toString()
        val a = "$prefix-a"
        val b = "$prefix-b"
        val c = "$prefix-c"
        val bMessages = listOf(
            ChatMessage.UserMessage(1L, "B question 1"),
            ChatMessage.AiMessage(2L, "B answer 1"),
            ChatMessage.UserMessage(3L, "B question 2"),
            ChatMessage.AiMessage(4L, "B answer 2"),
        )
        val previousConversation = ConversationStore.currentId(app)
        val loadEntered = CompletableDeferred<Unit>()
        val releaseLoad = CompletableDeferred<Unit>()
        try {
            ConversationStore.save(app, a, listOf(ChatMessage.UserMessage(1L, "A first message")))
            ConversationStore.save(app, c, listOf(ChatMessage.UserMessage(1L, "C first message")))
            ConversationStore.save(app, b, bMessages)
            ActivityScenario.launch(MainActivity::class.java).use { scenario ->
                scenario.onActivity { it.openChat(a) }
                await(scenario, "A to open") { currentId() == a && chatMessages().map { it.id } == listOf(1L) }

                val model = LlamaEngine.getSelectedModel(app)
                assertFalse(
                    "Use a test app with no weights for the selected chat model",
                    model.isImage || LlamaEngine.modelsExist(app, model),
                )
                val ui = HomeAccessibility()
                ui.setText("Pending text from A")
                ui.click("btn_send")
                ui.node("btn_download_cancel")
                scenario.onActivity { activity ->
                    // Resume at the same entry point as a completed model download.
                    assertTrue(activity.inlineDownloadCoordinator.hasActiveCard)
                    activity.inlineDownloadCoordinator.removeDownloadPrompt()
                }
                var loadJob: Job? = null
                var preparedPrompt = false
                var deliveredLoadResult = false
                scenario.onActivity { activity ->
                    loadJob = activity.loadModelThenSend(
                        loadWeights = { _, _ ->
                            withContext(NonCancellable) {
                                loadEntered.complete(Unit)
                                releaseLoad.await()
                                deliveredLoadResult = true
                                finishLoad()
                            }
                        },
                        preparePrompt = { preparedPrompt = true },
                    )
                }
                runBlocking { withTimeout(10_000) { loadEntered.await() } }
                scenario.onActivity { activity ->
                    val placeholder = activity.chatMessages().filterIsInstance<ChatMessage.AiMessage>()
                        .single { it.isLoadingPlaceholder }
                    assertTrue(
                        "A's temporary message ID must collide with B's stored ID",
                        bMessages.any { it.id == placeholder.id },
                    )
                }
                ui.click("btn_menu")
                ui.click("btn_drawer_select")
                for (title in listOf("A first message", "C first message")) {
                    ui.click("cb_conv_select") { it.contentDescription?.toString() == title }
                }
                ui.click("btn_drawer_delete")
                pressDialogButton("button1")
                await(scenario, "the unselected chat B to open") {
                    currentId() == b && chatMessages() == bMessages
                }
                ui.setText("Unsent text in B")
                releaseLoad.complete(Unit)
                runBlocking { withTimeout(10_000) { checkNotNull(loadJob).join() } }
                assertTrue("The detached load must finish after the deletion", deliveredLoadResult)
                ui.node("et_input") { it.text?.toString() == "Unsent text in B" }

                scenario.onActivity { activity ->
                    assertFalse("The stale load must not prepare a system prompt", preparedPrompt)
                    assertEquals(b, activity.currentId())
                    assertEquals(bMessages, activity.chatMessages())
                    assertEquals("Unsent text in B", activity.homeUi().inputText())
                    activity.call("persistCurrentConversation")
                }
                runBlocking {
                    withContext(ConversationStore.ioDispatcher) {
                        assertEquals(bMessages, ConversationStore.load(app, b))
                        assertFalse(ConversationStore.list(app).any { it.id == a || it.id == c })
                    }
                }
                scenario.onActivity { it.openChat(b) }
                await(scenario, "B to reopen from disk") { currentId() == b && chatMessages() == bMessages }
            }
        } finally {
            releaseLoad.complete(Unit)
            runBlocking {
                withContext(ConversationStore.ioDispatcher) {
                    ConversationStore.deleteAll(app, setOf(a, b, c))
                    previousConversation?.let { ConversationStore.setCurrentId(app, it) }
                }
            }
        }
    }

    private fun pressDialogButton(id: String) {
        val automation = instrumentation.uiAutomation
        val deadline = SystemClock.uptimeMillis() + 5_000
        do {
            val button = automation.rootInActiveWindow
                ?.findAccessibilityNodeInfosByViewId("android:id/$id")
                ?.firstOrNull()
            if (button?.performAction(AccessibilityNodeInfo.ACTION_CLICK) == true) return
            SystemClock.sleep(50)
        } while (SystemClock.uptimeMillis() < deadline)
        throw AssertionError("Bulk delete confirmation did not open")
    }

    private fun await(
        scenario: ActivityScenario<MainActivity>,
        description: String,
        condition: MainActivity.() -> Boolean,
    ) {
        val deadline = SystemClock.uptimeMillis() + 10_000
        do {
            var ready = false
            scenario.onActivity { ready = it.condition() }
            if (ready) return
            SystemClock.sleep(50)
        } while (SystemClock.uptimeMillis() < deadline)
        throw AssertionError("Timed out waiting for $description")
    }

    private fun MainActivity.openChat(id: String) = call(
        "openConversation",
        arrayOf(String::class.java, Boolean::class.javaPrimitiveType!!, Boolean::class.javaPrimitiveType!!),
        id, true, false,
    )

    private fun MainActivity.currentId(): String? = field("currentConversationId") as String?

    private fun MainActivity.chatMessages(): List<ChatMessage> =
        (field("messages") as List<*>).filterIsInstance<ChatMessage>()

    private fun MainActivity.homeUi(): HomeUiStateHolder = field("homeUi") as HomeUiStateHolder

    private fun MainActivity.field(name: String): Any? =
        javaClass.getDeclaredField(name).apply { isAccessible = true }.get(this)

    private fun MainActivity.call(name: String, types: Array<Class<*>> = emptyArray(), vararg args: Any?) {
        javaClass.getDeclaredMethod(name, *types).apply { isAccessible = true }.invoke(this, *args)
    }
}
