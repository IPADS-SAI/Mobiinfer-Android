package com.mobiinfer.demo

import android.graphics.Bitmap
import android.net.Uri
import android.os.SystemClock
import android.view.inspector.WindowInspector
import android.widget.Button
import android.widget.ListPopupWindow
import androidx.lifecycle.Lifecycle
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.filters.SdkSuppress
import androidx.test.platform.app.InstrumentationRegistry
import com.mobiinfer.demo.ui.home.HomeChatListCallbacks
import com.mobiinfer.demo.ui.home.HomeScreenCallbacks
import com.mobiinfer.demo.ui.home.HomeUiStateHolder
import java.io.File
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Job
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.flow.MutableStateFlow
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
    fun switchingToOnlyExcludedMessagesClearsResidentContext() = checkChatSwitch(Destination.EXCLUDED)

    @Test
    fun freshDraftClearsLateImageAfterCancelledPrefill() = checkChatSwitch(Destination.DRAFT)

    @Test
    fun returningToResidentModelAfterChatSwitchResetsItsContext() =
        checkChatSwitch(Destination.EXCLUDED, switchModel = true)

    @Test
    fun returningToResidentModelInNewDraftResetsItsContext() =
        checkChatSwitch(Destination.DRAFT, switchModel = true)

    @Test
    fun returningToResidentModelRestoresTheNewChatsTurns() =
        checkChatSwitch(Destination.SAVED, switchModel = true)

    private enum class Destination { DRAFT, EXCLUDED, SAVED }

    private fun ActivityScenario<MainActivity>.selectFromToolbar(id: String) {
        val popupField = ChatModelSessionCoordinator::class.java.getDeclaredField("activeModelSelectorPopup")
            .apply { isAccessible = true }
        fun popup(activity: MainActivity) = popupField.get(activity.modelSessionCoordinator) as? ListPopupWindow
        onActivity { it.homeCallbacks().topChrome.onModelSelectClick() }
        await("toolbar model selector") { popup(it)?.isShowing == true }
        onActivity {
            val menu = requireNotNull(popup(it))
            val adapter = requireNotNull(menu.listView?.adapter)
            val position = (0 until adapter.count).first { row ->
                (adapter.getItem(row) as ChatModelChoice).model.id == id
            }
            assertTrue(menu.performItemClick(position))
            assertEquals(id, LlamaEngine.getSelectedModel(app).id)
        }
    }

    // The model must be staged in the isolated install. Pause the inline send
    // after replay, with real A history but no active inference on the engine.
    private fun checkChatSwitch(destination: Destination, switchModel: Boolean = false) = withChats { scenario ->
        val fresh = destination == Destination.DRAFT
        val model = LlamaEngine.getSelectedModel(app)
        assumeTrue(LlamaEngine.modelsExist(app, model))
        val other = ModelInfo.availableModelsFor(LlamaEngine.getActiveBackend()).firstOrNull {
            it.id != model.id && !it.isImage && !it.isTts
        }
        assumeTrue(!switchModel || other != null)
        val engine = LlamaEngine.getInstance(app)
        val bridge = LlamaEngine::class.java.getDeclaredField("serverFirstBridge")
            .apply { isAccessible = true }.get(engine) as ServerFirstChatBridge
        val restored = CompletableDeferred<Unit>()
        val destinationId = ConversationStore.newDraftId()
        try {
            if (destination == Destination.SAVED) {
                val turns = listOf(ChatMessage.UserMessage(1L, "Other chat"), ChatMessage.AiMessage(2L, "Noted"))
                ConversationStore.save(app, destinationId, turns)
            } else if (destination == Destination.EXCLUDED) {
                val excluded = ChatMessage.UserMessage(1L, "Never sent", excludeFromHistory = true)
                ConversationStore.save(app, destinationId, listOf(excluded))
                val loaded = ConversationStore.load(app, destinationId)
                assertEquals(listOf(excluded), loaded)
                assertTrue(ConversationStore.toHistoryTurns(loaded).isEmpty())
            }
            scenario.onActivity { activity ->
                activity.modelSessionCoordinator.pendingPrompt = "Next turn"
                activity.modelSessionCoordinator.loadModelThenSend(
                    replayHistory = { turns ->
                        engine.restoreConversation(turns)
                        restored.complete(Unit)
                        awaitCancellation()
                    },
                )
            }
            runBlocking { withTimeout(120_000) { restored.await() } }
            assertTrue(bridge.hasCommittedTurns())
            if (switchModel) scenario.selectFromToolbar(requireNotNull(other).id)
            scenario.onActivity { activity ->
                if (switchModel) {
                    activity.call("openConversation", destinationId, !fresh, fresh)
                } else if (fresh) {
                    // Simulate the native completion during one main-loop iteration.
                    // StateFlow observers may see only ModelReady.
                    @Suppress("UNCHECKED_CAST")
                    val state = LlamaEngine::class.java.getDeclaredField("_state")
                        .apply { isAccessible = true }.get(engine) as MutableStateFlow<LlamaState>
                    assertTrue(engine.isReady)
                    state.value = LlamaState.PrefillingImage
                    try {
                        activity.call("openConversation", destinationId, false, true)
                        bridge.addPendingImage(byteArrayOf(1, 2, 3))
                    } finally {
                        state.value = LlamaState.ModelReady
                    }
                } else {
                    bridge.addPendingImage(byteArrayOf(1, 2, 3))
                    activity.call("openConversation", destinationId, true, false)
                }
            }
            scenario.awaitChat(destinationId)
            if (switchModel) {
                scenario.await("conversation drawer") {
                    (field("conversationLoadJob").get(it) as? Job)?.isActive != true
                }
                assertTrue(bridge.hasCommittedTurns())
                scenario.selectFromToolbar(model.id)
            }
            scenario.await("destination history sync") {
                (field("conversationLoadJob").get(it) as? Job)?.isActive != true &&
                    field("contextRefreshJob").get(it) == null && engine.isReady &&
                    it.inputEnabled()
            }
            if (destination == Destination.SAVED) {
                val replayed = bridge.snapshotTextTurnsForNativeSync().filterNot { it.first == "system" }
                assertEquals(listOf("user" to "Other chat", "assistant" to "Noted"), replayed)
            } else {
                assertFalse(bridge.hasCommittedTurns())
            }
            assertFalse(bridge.hasPendingImages())
        } finally {
            if (switchModel) LlamaEngine.setSelectedModel(app, model.id)
            scenario.onActivity { it.call("openConversation", b, false, false) }
            scenario.awaitChat(b)
            drainWrites()
            if (!fresh) ConversationStore.delete(app, destinationId)
        }
    }

    @Test
    fun backgroundCheckpointDoesNotReplayPendingTurn() = checkHistoryReplay(checkpoint = true)

    @Test
    fun clearingUiForModelSwitchDoesNotReuseSavedUserId() =
        checkHistoryReplay(checkpoint = false, modelSwitch = true)

    @Test
    fun lazySwitchThenBackgroundCheckpointPreservesEarlierHistory() =
        checkHistoryReplay(checkpoint = true, modelSwitch = true)

    private fun checkHistoryReplay(checkpoint: Boolean, modelSwitch: Boolean = false) = withChats { scenario ->
        // Repeat the previous text intentionally. Only the new turn must be excluded.
        val prompt = "A 1"
        val entered = CompletableDeferred<Unit>()
        val resume = CompletableDeferred<Unit>()
        val replay = CompletableDeferred<List<ChatHistoryTurn>>()
        try {
            if (modelSwitch) {
                // Returning from the model manager consumes this flag in onResume.
                scenario.moveToState(Lifecycle.State.STARTED)
                LlamaEngine.markModelSwitched(app)
                scenario.moveToState(Lifecycle.State.RESUMED)
                scenario.onActivity { activity ->
                    assertTrue(activity.messages().single() is ChatMessage.WelcomeCard)
                    // Checkpointing just the welcome card must keep the earlier turns too.
                    activity.call("persistCurrentConversation")
                }
                drainWrites()
                assertEquals(listOf(1L), ConversationStore.load(app, a).map { it.id })
            }
            scenario.onActivity { activity ->
                activity.modelSessionCoordinator.pendingPrompt = prompt
                activity.modelSessionCoordinator.loadModelThenSend(
                    loadWeights = { _, _ ->
                        entered.complete(Unit)
                        resume.await()
                    },
                    preparePrompt = {},
                    replayHistory = { turns ->
                        replay.complete(turns)
                        awaitCancellation() // Opening B detaches this send before inference.
                    },
                )
            }
            runBlocking { withTimeout(10_000) { entered.await() } }
            if (checkpoint) {
                scenario.moveToState(Lifecycle.State.CREATED)
                drainWrites()
                scenario.moveToState(Lifecycle.State.RESUMED)
                assertEquals(listOf(1L, 2L), ConversationStore.load(app, a).map { it.id })
            } else {
                assertEquals(listOf(1L), ConversationStore.load(app, a).map { it.id })
                scenario.onActivity { activity ->
                    assertEquals(2L, activity.messages().filterIsInstance<ChatMessage.UserMessage>().single().id)
                }
            }
            resume.complete(Unit)
            val turns = runBlocking { withTimeout(10_000) { replay.await() } }
            val bridge = ServerFirstChatBridge()
            bridge.restoreTurns(turns.map { it to emptyList<ByteArray>() })
            val request = bridge.buildTurnRequest("test", prompt, 16, false, 0f).first
            val users = request.messages.filterIsInstance<LocalServerChatClient.ChatMessage.User>()
            assertEquals(listOf(prompt, prompt), users.map { it.text })
            scenario.onActivity { it.call("openConversation", b, false, false) }
            scenario.awaitChat(b)
            drainWrites()
            assertEquals(listOf(1L, 2L), ConversationStore.load(app, a).map { it.id })
        } finally {
            resume.complete(Unit)
        }
    }

    private fun MainActivity.media() =
        (field("chatMediaCoordinatorDelegate").get(this) as Lazy<*>).value as ChatMediaCoordinator

    @Test
    fun cancellingImageBeforeHandoffKeepsItOutOfReplay() = withChats { scenario ->
        val file = File.createTempFile("cancel-image", ".png", app.cacheDir)
        val bitmap = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
        try {
            file.outputStream().use { check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, it)) }
            val uri = Uri.fromFile(file)
            val image = MediaAttachmentHelper.prepareImage(app, uri, "Cancelled image")
            scenario.onActivity {
                val media = it.media()
                val id = media.addImageUserMessage(uri, image)
                media.handleSelectedImage(uri, image.prompt, image, id, persistUriPermission = false)
                // Cancel in the same UI dispatch, before an IO completion can send the prompt.
                media.cancelActiveImagePrefill()
                val cancelled = it.messages().filterIsInstance<ChatMessage.UserMessage>().last()
                assertEquals(id, cancelled.id)
                assertFalse(cancelled.isPrefilling)
                assertTrue(cancelled.excludeFromHistory)
                it.call("openConversation", b, false, false)
            }
            scenario.awaitChat(b)
            drainWrites()
            assertEquals(listOf("A 1"), ConversationStore.toHistoryTurns(ConversationStore.load(app, a)).map { it.text })
        } finally {
            bitmap.recycle()
            file.delete()
        }
    }

    @Test
    fun savedImageFromFailedLoadIsNotReplayed() = checkPendingImage(failLoad = true)

    @Test
    fun imageUnsupportedAfterLoadStaysOutOfHistory() = checkPendingImage(failLoad = false)

    private fun checkPendingImage(failLoad: Boolean) = withChats { scenario ->
        val prompt = "What is in the picture?"
        val file = File.createTempFile("pending-image", ".png", app.cacheDir)
        val bitmap = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
        val entered = CompletableDeferred<Unit>()
        val resume = CompletableDeferred<Unit>()
        var inline: Job? = null
        try {
            file.outputStream().use { check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, it)) }
            scenario.onActivity { activity ->
                activity.media().pendingImageSubmission = PendingImageSubmission(
                    uri = Uri.fromFile(file),
                    prompt = prompt,
                    fromShare = false,
                    rawUserInput = prompt,
                    stagedPreview = null,
                )
                inline = activity.modelSessionCoordinator.loadModelThenSend(
                    loadWeights = { _, _ ->
                        entered.complete(Unit)
                        resume.await()
                        if (failLoad) error("Simulated load failure")
                    },
                    preparePrompt = {},
                    replayHistory = {},
                )
            }
            runBlocking { withTimeout(10_000) { entered.await() } }
            scenario.moveToState(Lifecycle.State.CREATED)
            drainWrites()
            val saved = ConversationStore.load(app, a)
            assertEquals(listOf(1L, 2L), saved.map { it.id })
            scenario.moveToState(Lifecycle.State.RESUMED)
            resume.complete(Unit)
            runBlocking { withTimeout(10_000) { requireNotNull(inline).join() } }
            assertEquals(listOf("A 1"), ConversationStore.toHistoryTurns(saved).map { it.text })
            scenario.onActivity {
                if (failLoad) {
                    assertEquals(prompt, it.inputText())
                } else {
                    val image = it.messages().filterIsInstance<ChatMessage.UserMessage>().last()
                    assertEquals(prompt, image.text)
                    assertFalse(image.isPrefilling)
                    assertTrue(image.excludeFromHistory)
                }
                it.call("openConversation", b, false, false)
            }
            scenario.awaitChat(b)
            drainWrites()
            assertEquals(listOf("A 1"), ConversationStore.toHistoryTurns(ConversationStore.load(app, a)).map { it.text })
        } finally {
            resume.complete(Unit)
            bitmap.recycle()
            file.delete()
        }
    }

    @Test
    fun retryAfterFailedLoadDoesNotReplayTheFailedQuestion() = withChats { scenario ->
        // The user deliberately repeats an earlier question. Only the original
        // belongs to the model's history when the next attempt starts.
        val prompt = "A 1"
        val entered = CompletableDeferred<Unit>()
        val fail = CompletableDeferred<Unit>()
        var first: Job? = null
        try {
            scenario.onActivity { activity ->
                activity.modelSessionCoordinator.pendingPrompt = prompt
                first = activity.modelSessionCoordinator.loadModelThenSend(
                    loadWeights = { _, _ ->
                        entered.complete(Unit)
                        fail.await()
                        error("Simulated load failure")
                    },
                    preparePrompt = {},
                )
            }
            runBlocking { withTimeout(10_000) { entered.await() } }
            scenario.moveToState(Lifecycle.State.CREATED)
            drainWrites()
            scenario.moveToState(Lifecycle.State.RESUMED)
        } finally {
            fail.complete(Unit)
        }
        runBlocking { withTimeout(10_000) { requireNotNull(first).join() } }
        scenario.onActivity {
            assertEquals(prompt, it.inputText())
        }
        val replay = CompletableDeferred<List<ChatHistoryTurn>>()
        scenario.onActivity { activity ->
            activity.modelSessionCoordinator.pendingPrompt = prompt
            activity.modelSessionCoordinator.loadModelThenSend(
                loadWeights = { _, _ -> },
                preparePrompt = {},
                replayHistory = { turns ->
                    replay.complete(turns)
                    awaitCancellation()
                },
            )
        }
        val turns = runBlocking { withTimeout(10_000) { replay.await() } }
        scenario.onActivity { it.call("openConversation", b, false, false) }
        scenario.awaitChat(b)
        assertEquals(listOf(prompt), turns.map { it.text })
    }

    @Test
    fun welcomeCardAfterModelSwitchRestoresSameChatOnRecreation() =
        checkWelcomeRecreation(WelcomeAction.KEEP)

    @Test
    fun explicitClearDoesNotRestoreHiddenHistory() =
        checkWelcomeRecreation(WelcomeAction.CLEAR)

    @Test
    fun newDraftDoesNotInheritHiddenHistory() =
        checkWelcomeRecreation(WelcomeAction.NEW_DRAFT)

    private enum class WelcomeAction { KEEP, CLEAR, NEW_DRAFT }

    private fun checkWelcomeRecreation(action: WelcomeAction) = withChats { scenario ->
        scenario.moveToState(Lifecycle.State.STARTED)
        LlamaEngine.markModelSwitched(app)
        scenario.moveToState(Lifecycle.State.RESUMED)
        scenario.onActivity { activity ->
            assertTrue(activity.messages().single() is ChatMessage.WelcomeCard)
            when (action) {
                WelcomeAction.KEEP -> Unit
                // Exercise the UI step after a successful engine clear without loading weights.
                WelcomeAction.CLEAR -> activity.call("clearChatUI", false)
                WelcomeAction.NEW_DRAFT -> activity.call("startNewConversation")
            }
        }
        scenario.recreate()
        scenario.await("conversation recreation") { !field("isLoadingConversation").getBoolean(it) }
        scenario.onActivity { activity ->
            val current = field("currentConversationId").get(activity)
            if (action == WelcomeAction.KEEP) {
                assertEquals(a, current)
                assertEquals(listOf(ChatMessage.UserMessage(1L, "A 1")), activity.messages())
            } else {
                assertTrue(current != null && current != a && current != b)
                assertTrue(activity.messages().single() is ChatMessage.WelcomeCard)
            }
            activity.call("openConversation", b, false, false)
        }
        scenario.awaitChat(b)
        drainWrites()
        assertEquals(setOf(a, b), ConversationStore.list(app).map { it.id }.toSet())
    }

    @Test
    fun deletingDuringModelLoadCannotRemoveTheNextChatsMessage() = withChats { scenario ->
        // Hold the real refresh join after the UI inserts A's placeholder.
        // Its ID is also the ID of a real, unrelated message in B.
        val gate = Job()
        try {
            scenario.onActivity {
                field("contextRefreshJob").set(it, gate)
                it.modelSessionCoordinator.pendingPrompt = "Pending send from A"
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
            scenario.await("load detached") { !it.modelSessionCoordinator.isInlineModelLoad }
            assertFalse(ConversationStore.list(app).any { it.id == a })
        } finally {
            gate.complete()
        }
    }

    @Test
    fun switchingChatsDetachesTheDownloadCardAndItsPendingSend() = withChats { scenario ->
        lateinit var cancel: () -> Unit
        scenario.onActivity {
            it.modelSessionCoordinator.pendingPrompt = "Pending download in A"
            it.inlineDownloadCoordinator.showDownloadPrompt(LlamaEngine.getSelectedModel(app))
            cancel = it.bindCancelAction(expectedId = 2L)
            it.call("openConversation", b, false, false)
        }
        scenario.awaitChat(b)
        scenario.onActivity {
            assertNull(it.modelSessionCoordinator.pendingPrompt)
            // A stale cancel action must never use card 2 to remove B's message 2
            // or disturb a subsequent send in B.
            it.modelSessionCoordinator.pendingPrompt = "Pending send from B"
            cancel()
            assertEquals("Pending send from B", it.modelSessionCoordinator.pendingPrompt)
            it.modelSessionCoordinator.pendingPrompt = null
        }
    }

    @Test
    fun staleCancelCannotDismissAnotherChatsIdenticalDownloadCard() = withChats(aSize = kept.size) { scenario ->
        val model = LlamaEngine.getSelectedModel(app)
        lateinit var cancelA: () -> Unit
        scenario.onActivity {
            it.modelSessionCoordinator.pendingPrompt = "Pending download in A"
            it.inlineDownloadCoordinator.showDownloadPrompt(model)
            cancelA = it.bindCancelAction(expectedId = 5L)
            it.call("openConversation", b, false, false)
        }
        scenario.awaitChat(b)
        scenario.onActivity {
            it.modelSessionCoordinator.pendingPrompt = "Draft in B"
            it.inlineDownloadCoordinator.showDownloadPrompt(model)
            val cancelB = it.bindCancelAction(expectedId = 5L)
            cancelA()
            assertTrue("B's card was removed by A", it.inlineDownloadCoordinator.hasActiveCard)
            assertEquals("Draft in B", it.modelSessionCoordinator.pendingPrompt)
            cancelB()
            assertFalse(it.inlineDownloadCoordinator.hasActiveCard)
            assertEquals("Draft in B", it.inputText())
        }
    }

    // Keep the actual bound callback alive across list updates, independent of row recycling.
    private fun MainActivity.bindCancelAction(expectedId: Long): () -> Unit {
        val card = messages().filterIsInstance<ChatMessage.ModelDownloadPrompt>().single()
        assertEquals(expectedId, card.id)
        val callbacks = field("homeChatListCallbacks").get(this) as HomeChatListCallbacks
        val onDownloadAction = requireNotNull(callbacks.onDownloadAction)
        return { onDownloadAction(card, DownloadAction.CANCEL) }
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
                    assertNull(it.modelSessionCoordinator.pendingPrompt)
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

    private fun MainActivity.homeUi(): HomeUiStateHolder =
        field("homeUi").get(this) as HomeUiStateHolder

    private fun MainActivity.homeCallbacks(): HomeScreenCallbacks =
        field("homeCallbacks").get(this) as HomeScreenCallbacks

    private fun MainActivity.inputText(): String = homeUi().inputText()

    private fun MainActivity.inputEnabled(): Boolean = homeUi().inputBar.input.enabled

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
