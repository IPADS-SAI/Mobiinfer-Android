package com.mobiinfer.demo

import android.graphics.Bitmap
import android.os.SystemClock
import android.view.accessibility.AccessibilityNodeInfo
import androidx.lifecycle.Lifecycle
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.UUID
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class ImageCompletionRecreationTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val app = instrumentation.targetContext

    @Test
    fun completedStandaloneDrawDoesNotRecreateDeletedConversation() {
        verifyDeletedConversation(failDraw = false)
    }

    @Test
    fun failedDrawDoesNotRecreateDeletedConversation() {
        verifyDeletedConversation(failDraw = true)
    }

    @Test
    fun standaloneResultSurvivesBackgroundingTheRecreatedChat() {
        verifyActiveConversation(requestedByModel = false)
    }

    @Test
    fun toolResultSurvivesBackgroundingAndNewTextInTheRecreatedChat() {
        verifyActiveConversation(requestedByModel = true)
    }

    private fun verifyActiveConversation(requestedByModel: Boolean) {
        withRecreatedDraw(requestedByModel = requestedByModel) { scenario, fixture, draw ->
            val expected = mutableListOf<ChatMessage>(fixture.firstMessage)
            if (requestedByModel) {
                // The replacement Activity can allocate the old placeholder ID before the result arrives.
                val text = ChatMessage.UserMessage(draw.id, "New text from the recreated chat")
                expected.add(text)
                scenario.onActivity { activity ->
                    activity.chatMessages().add(text)
                    activity.call("persistCurrentConversation")
                }
            }
            draw.finish()
            fun assertSaved() = onDisk {
                val saved = ConversationStore.load(app, fixture.a)
                assertEquals(expected, saved.dropLast(1))
                fixture.assertCompletedImage(saved.last(), requestedByModel)
                assertEquals((1L..saved.size.toLong()).toList(), saved.map { it.id })
            }
            assertSaved()
            scenario.moveToState(Lifecycle.State.CREATED)
            assertSaved()
            scenario.moveToState(Lifecycle.State.RESUMED)
            scenario.onActivity { activity ->
                val shown = activity.chatMessages()
                assertEquals(expected, shown.dropLast(1))
                fixture.assertCompletedImage(shown.last(), requestedByModel)
                assertEquals(shown.last().id + 1, activity.field("messageIdCounter"))
            }
        }
    }

    @Test
    fun detachedToolResultAllocatesNewIdAndKeepsExistingTextAndSelection() {
        withRecreatedDraw(requestedByModel = true) { scenario, fixture, draw ->
            val text = ChatMessage.UserMessage(draw.id, "Text written after recreation")
            scenario.onActivity { activity ->
                assertEquals(draw.id, activity.field("messageIdCounter"))
                activity.chatMessages().add(text)
                activity.call("persistCurrentConversation")
            }
            onDisk { assertEquals(listOf(fixture.firstMessage, text), ConversationStore.load(app, fixture.a)) }
            scenario.onActivity { it.openChat(fixture.b) }
            await(scenario, "B to open") { currentId() == fixture.b && chatMessages() == fixture.bMessages }
            val previousIndex = indexFile().readText()

            draw.finish()

            onDisk {
                val saved = ConversationStore.load(app, fixture.a)
                assertEquals(listOf(fixture.firstMessage, text), saved.take(2))
                assertEquals(listOf(1L, draw.id, draw.id + 1), saved.map { it.id })
                fixture.assertCompletedImage(saved.last(), requestedByModel = true)
                assertEquals(fixture.bMessages, ConversationStore.load(app, fixture.b))
                assertEquals(previousIndex, indexFile().readText())
            }
            scenario.onActivity { it.openChat(fixture.a) }
            await(scenario, "A to reopen with the original text and the completed image") {
                currentId() == fixture.a && chatMessages().map { it.id } == listOf(1L, draw.id, draw.id + 1)
            }
        }
    }

    @Test
    fun detachedToolResultPrecedesItsPersistedAssistantReply() {
        val reply = ChatMessage.AiMessage(3L, "Your picture is ready")
        withRecreatedDraw(requestedByModel = true, beforeAiId = reply.id) { scenario, fixture, draw ->
            scenario.onActivity { activity ->
                activity.chatMessages().add(reply)
                activity.call("persistCurrentConversation")
            }
            onDisk { assertEquals(listOf(fixture.firstMessage, reply), ConversationStore.load(app, fixture.a)) }
            draw.finish()
            fun verify(rows: List<ChatMessage>) {
                assertEquals(listOf(1L, draw.id, reply.id), rows.map { it.id })
                fixture.assertCompletedImage(rows[1], requestedByModel = true)
                assertEquals(reply, rows.last())
            }
            onDisk { verify(ConversationStore.load(app, fixture.a)) }
            scenario.onActivity { verify(it.chatMessages()) }
        }
    }

    private fun verifyDeletedConversation(failDraw: Boolean) {
        withRecreatedDraw(failDraw = failDraw) { scenario, fixture, draw ->
            scenario.onActivity { it.call("confirmDeleteConversations", arrayOf(Set::class.java), setOf(fixture.a, fixture.c)) }
            confirmDeleteDialog()
            await(scenario, "B to open after deleting A and C") {
                currentId() == fixture.b && chatMessages() == fixture.bMessages
            }
            onDisk { assertNull(ConversationStore.loadOrNull(app, fixture.a)) }
            val previousIndex = indexFile().readText()

            draw.finish()

            onDisk {
                assertNull(ConversationStore.loadOrNull(app, fixture.a))
                assertNull(ConversationStore.loadOrNull(app, fixture.c))
                assertEquals(fixture.bMessages, ConversationStore.load(app, fixture.b))
                assertEquals(previousIndex, indexFile().readText())
            }
        }
    }

    private data class Fixture(
        val a: String,
        val b: String,
        val c: String,
        val png: File,
    ) {
        val firstMessage = ChatMessage.UserMessage(1L, "Image requested in A")
        val model = ModelInfo.AVAILABLE_MODELS.single { it.id == ModelInfo.DEFAULT_IMAGE_MODEL_ID }

        fun assertCompletedImage(row: ChatMessage, requestedByModel: Boolean) {
            val result = row as ChatMessage.ImageResult
            assertEquals(png.absolutePath, result.pngPath)
            assertEquals(requestedByModel, result.requestedByModel)
            assertEquals(0L, result.seedUsed)
            assertEquals(model.id, result.imageModelId)
            assertEquals(model.displayName, result.imageModelName)
        }

        val bMessages = listOf(
            ChatMessage.UserMessage(1L, "B question 1"),
            ChatMessage.AiMessage(2L, "B answer 1"),
            ChatMessage.UserMessage(3L, "B question 2"),
            ChatMessage.AiMessage(4L, "B answer 2"),
        )
    }

    private class GatedDraw(
        val id: Long,
        private val release: CompletableDeferred<Unit>,
        private val finished: CompletableDeferred<Result<Unit>>,
    ) {
        fun finish() = runBlocking {
            release.complete(Unit)
            withTimeout(10_000) { finished.await().getOrThrow() }
        }
    }

    private fun withRecreatedDraw(
        requestedByModel: Boolean = false,
        beforeAiId: Long? = null,
        failDraw: Boolean = false,
        verify: (ActivityScenario<MainActivity>, Fixture, GatedDraw) -> Unit,
    ) {
        assumeTrue(InstrumentationRegistry.getArguments().getString("isolatedChatTest") == "true")
        assumeTrue(ConversationStore.list(app).isEmpty())
        val prefix = UUID.randomUUID().toString()
        val png = File.createTempFile("late-draw-", ".png", app.cacheDir)
        val fixture = Fixture("$prefix-a", "$prefix-b", "$prefix-c", png)
        val previousConversation = ConversationStore.currentId(app)
        val release = CompletableDeferred<Unit>()
        val finished = CompletableDeferred<Result<Unit>>()
        try {
            val bitmap = Bitmap.createBitmap(2, 2, Bitmap.Config.ARGB_8888)
            try {
                png.outputStream().use { assertTrue(bitmap.compress(Bitmap.CompressFormat.PNG, 100, it)) }
            } finally {
                bitmap.recycle()
            }
            onDisk {
                ConversationStore.save(app, fixture.a, listOf(fixture.firstMessage))
                ConversationStore.save(app, fixture.c, listOf(ChatMessage.UserMessage(1L, "C first message")))
                ConversationStore.save(app, fixture.b, fixture.bMessages)
            }
            ActivityScenario.launch(MainActivity::class.java).use { scenario ->
                scenario.onActivity { it.openChat(fixture.a) }
                await(scenario, "A to open") { currentId() == fixture.a && chatMessages() == listOf(fixture.firstMessage) }
                lateinit var oldActivity: MainActivity
                lateinit var draw: GatedDraw
                scenario.onActivity { activity ->
                    oldActivity = activity
                    draw = activity.startGatedDraw(fixture, requestedByModel, beforeAiId, failDraw, release, finished)
                }
                scenario.recreate()
                assertTrue(oldActivity.isDestroyed)
                await(scenario, "A to reload without its in-progress placeholder") {
                    currentId() == fixture.a && chatMessages() == listOf(fixture.firstMessage)
                }
                verify(scenario, fixture, draw)
            }
        } finally {
            release.cancel()
            onDisk {
                ConversationStore.deleteAll(app, setOf(fixture.a, fixture.b, fixture.c))
                previousConversation?.let { ConversationStore.setCurrentId(app, it) }
            }
            png.delete()
        }
    }

    private fun MainActivity.startGatedDraw(
        fixture: Fixture,
        requestedByModel: Boolean,
        beforeAiId: Long?,
        failDraw: Boolean,
        release: CompletableDeferred<Unit>,
        finished: CompletableDeferred<Result<Unit>>,
    ): GatedDraw {
        val coordinator = field("imageToolCoordinatorDelegate").let { (it as Lazy<*>).value as ImageToolCoordinator }
        val work = checkNotNull(coordinator.startImageWork())
        val request = ImageRequest("Test draw", 16, 16, 1, 1f, "", 42L, fixture.model)
        val id = coordinator.addImageResultPlaceholder(request, requestedByModel, beforeId = beforeAiId)
        val pending = chatMessages().single { it.id == id } as ChatMessage.ImageResult
        assertTrue(pending.isGenerating)
        assertEquals(requestedByModel, pending.requestedByModel)
        assertEquals(fixture.model.id, pending.imageModelId)
        assertEquals(fixture.model.displayName, pending.imageModelName)

        // Leave the actual Activity's image job alive across recreation,
        // substituting a test PNG only for the native draw.
        coordinator.launchImageJob {
            release.await()
            finished.complete(runCatching {
                if (failDraw) {
                    coordinator.failImageResult(work, id, "Synthetic draw failure")
                } else {
                    coordinator.finishImageResult(
                        work, id, fixture.png.absolutePath, request, seed = 0L, elapsedMs = 150L,
                        requestedByModel = requestedByModel, beforeAiId = beforeAiId,
                    )
                }
                Unit
            })
        }
        return GatedDraw(id, release, finished)
    }

    private fun <T> onDisk(block: () -> T): T = runBlocking { withContext(ConversationStore.ioDispatcher) { block() } }

    private fun indexFile() = File(app.filesDir, "conversations/index.json")

    private fun confirmDeleteDialog() {
        val automation = instrumentation.uiAutomation
        val deadline = SystemClock.uptimeMillis() + 5_000
        do {
            val button = automation.rootInActiveWindow
                ?.findAccessibilityNodeInfosByViewId("android:id/button1")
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

    @Suppress("UNCHECKED_CAST")
    private fun MainActivity.chatMessages(): MutableList<ChatMessage> = field("messages") as MutableList<ChatMessage>

    private fun MainActivity.field(name: String): Any? =
        javaClass.getDeclaredField(name).apply { isAccessible = true }.get(this)

    private fun MainActivity.call(name: String, types: Array<Class<*>> = emptyArray(), vararg args: Any?): Any? =
        javaClass.getDeclaredMethod(name, *types).apply { isAccessible = true }.invoke(this, *args)
}
