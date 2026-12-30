package com.mobiinfer.demo

import android.content.res.Configuration
import android.os.SystemClock
import androidx.lifecycle.Lifecycle
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.mobiinfer.demo.ui.home.HomeScreenCallbacks
import com.mobiinfer.demo.ui.home.HomeUiStateHolder
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.onCompletion
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/**
 * Device coverage for C13/C17 chat lifecycle:
 * - streaming generation cancelled by Activity background must unwind once,
 * - returning to foreground allows a clean resubmit without stale tokens or overlap,
 * - the split-screen callback is the control and must not cancel the stream,
 * - activity recreation restores the interrupted and completed replies exactly once,
 * - repeated cancel/destroy calls must remain no-ops.
 *
 * The streaming case needs an awake, unlocked display and installed app model weights.
 * Missing model weights skip the device case. Pressure queue lifecycle behavior
 * is covered separately by the JVM tests.
 */
@RunWith(AndroidJUnit4::class)
class ChatBackgroundCancelTest {

    @Test
    fun deviceBackgroundCancelAndResumeAreSingleShot() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        val engine = LlamaEngine.getInstance(context)
        runBlocking {
            withTimeout(30_000L) {
                LlamaEngine.awaitBackendProbed()
                engine.state.first { it !is LlamaState.Uninitialized && it !is LlamaState.Initializing }
            }
        }
        val initState = engine.state.value
        assertFalse("native engine failed to initialize: $initState", initState is LlamaState.Error)
        LlamaEngine.applyDefaultModelIfNeeded(context)
        val selected = LlamaEngine.getSelectedModel(context)
        val gguf = File(LlamaEngine.modelPath(context, selected))
        val mmproj = ModelStorage.mmprojPath(context, selected)?.let(::File)
        assumeTrue(
            "selected model ${selected.id} is not a chat checkpoint",
            !selected.isTts && !selected.isImage
        )
        assumeTrue(
            "installed test weights for ${selected.id} are missing; skipping device streaming case",
            LlamaEngine.modelsExist(context, selected) &&
                gguf.isFile && gguf.canRead() &&
                (selected.isTextOnly || (mmproj != null && mmproj.isFile && mmproj.canRead()))
        )

        if (!engine.isReady || LlamaEngine.loadedModelId != selected.id) {
            if (engine.state.value is LlamaState.ModelReady) {
                runBlocking { engine.unloadModel() }
            }
            if (engine.state.value is LlamaState.Error) {
                fail("engine entered Error before loading selected model: ${engine.state.value}")
            }
            runBlocking {
                engine.loadModel(gguf.absolutePath, mmproj?.takeIf { it.isFile }?.absolutePath)
            }
        }
        assertTrue("model must be ready before streaming", engine.isReady)
        assertEquals(selected.id, LlamaEngine.loadedModelId)

        val stateScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val originalId = ConversationStore.currentId(context)
        val existingIds = ConversationStore.list(context).map { it.id }.toSet()
        var testConversationId: String? = null
        var scenario: ActivityScenario<MainActivity>? = null
        try {
            // 1) Direct engine flow: cancellation callback and release fence each run once.
            val callbacks = AtomicInteger(0)
            val releaseFences = AtomicInteger(0)
            val cancelCause = AtomicReference<Throwable?>()
            val firstToken = CountDownLatch(1)
            val directTokens = AtomicInteger(0)
            val directJob = stateScope.launch(Dispatchers.Default) {
                try {
                    engine.sendUserPrompt(
                        "Write the integers from 1 to 1000 separated by single spaces. Do not stop early.",
                        predictLength = 1024
                    )
                        .onCompletion { cause ->
                            callbacks.incrementAndGet()
                            cancelCause.set(cause)
                        }
                        .collect { token ->
                            if (token.isNotEmpty()) {
                                directTokens.incrementAndGet()
                                firstToken.countDown()
                            }
                        }
                } finally {
                    releaseFences.incrementAndGet()
                }
            }
            assertTrue("first streamed token within timeout", firstToken.await(90, TimeUnit.SECONDS))
            directJob.cancel()
            runBlocking { directJob.join() }
            assertEquals("cancellation callback must run exactly once", 1, callbacks.get())
            assertEquals("release fence must run exactly once", 1, releaseFences.get())
            assertTrue("stream must terminate by cancellation", cancelCause.get() is CancellationException)
            assertTrue("at least one token should be observed", directTokens.get() >= 1)
            runBlocking {
                withTimeout(15_000L) {
                    engine.state.first { it is LlamaState.ModelReady }
                }
            }

            // Negative: duplicate cancel while idle must not change state or re-enter release.
            engine.cancelGeneration()
            engine.cancelGeneration()
            assertEquals(LlamaState.ModelReady, engine.state.value)

            // 2) Activity-driven stream: split-screen control, background cancel, foreground resubmit.
            scenario = ActivityScenario.launch(MainActivity::class.java)
            waitFor(30_000L, "MainActivity resumed with a loaded engine on an awake, unlocked device") {
                scenario!!.state == Lifecycle.State.RESUMED &&
                    scenario!!.withActivity { activity ->
                        engine.isReady && homeUi(activity).inputBar.input.enabled
                    }
            }
            // The fresh draft lives in the activity until the first message.
            // The persisted index may still refer to an unrelated older chat.
            val newId = scenario!!.withActivity { activity ->
                checkNotNull(readField(activity, "currentConversationId") as? String)
            }
            check(ConversationStore.isValidConversationId(newId) && newId !in existingIds && newId != originalId) {
                "Expected a new draft owned by this test"
            }
            testConversationId = newId
            assertEquals("Empty draft must not replace history", originalId, ConversationStore.currentId(context))
            assertTrue("Empty draft must not enter history", ConversationStore.list(context).none { it.id == newId })
            val aiBaseCount = aiMessages(scenario!!).size
            sendUiPrompt(
                scenario!!,
                "Write the integers from 1 to 1000 separated by single spaces. Do not stop early."
            )
            waitFor(90_000L, "first UI token while Generating") {
                val ai = aiMessages(scenario!!)
                engine.state.value is LlamaState.Generating &&
                    ai.size == aiBaseCount + 1 &&
                    ai.last().text.isNotEmpty()
            }
            val firstId = aiMessages(scenario!!).last().id

            // Negative: a second tap while busy must not start a concurrent stream.
            val aiCountBeforeBusyTap = aiMessages(scenario!!).size
            scenario!!.withActivity { activity ->
                homeUi(activity).setInputText("second concurrent prompt must be rejected")
                sendFromUi(activity)
            }
            assertEquals("busy send must not add a message", aiCountBeforeBusyTap, aiMessages(scenario!!).size)

            // Control: split-screen callback must not cancel the active chat stream.
            val textBeforeSplit = aiTextById(scenario!!, firstId)
            scenario!!.withActivity { activity ->
                activity.onMultiWindowModeChanged(true, Configuration(activity.resources.configuration))
            }
            waitFor(20_000L, "stream continues during split-screen") {
                aiTextById(scenario!!, firstId).length > textBeforeSplit.length
            }
            assertTrue(engine.state.value is LlamaState.Generating)
            scenario!!.withActivity { activity ->
                activity.onMultiWindowModeChanged(false, Configuration(activity.resources.configuration))
            }

            // Observe background cancellation through engine and message state.
            assertTrue("Background transition must interrupt an active stream", engine.state.value is LlamaState.Generating)
            scenario!!.moveToState(Lifecycle.State.CREATED)
            waitFor(30_000L, "background cancellation to complete") {
                engine.state.value is LlamaState.ModelReady &&
                    !aiMessages(scenario!!).single { it.id == firstId }.isGenerating
            }
            // onStop queues a save. Read on the same dispatcher after it, then
            // verify the interrupted turn belongs to this draft.
            runBlocking(ConversationStore.ioDispatcher) {
                assertEquals(newId, ConversationStore.currentId(context))
                assertTrue(ConversationStore.load(context, newId).isNotEmpty())
            }
            val aiAfterCancel = aiMessages(scenario!!)
            assertEquals("background cancel must not add messages", aiBaseCount + 1, aiAfterCancel.size)
            val firstAfterCancel = aiAfterCancel.first { it.id == firstId }
            assertFalse(firstAfterCancel.isGenerating)
            assertTrue(
                "onCompletion must re-enable input",
                scenario!!.withActivity { homeUi(it).inputBar.input.enabled }
            )
            val textAfterCancel = firstAfterCancel.text

            // Foreground resume + resubmit: no old tokens, no overlap, no duplicate destroy.
            scenario!!.moveToState(Lifecycle.State.RESUMED)
            waitFor(15_000L, "foreground input restored") {
                engine.state.value is LlamaState.ModelReady &&
                    scenario!!.withActivity { homeUi(it).inputBar.input.enabled }
            }
            val secondBaseCount = aiMessages(scenario!!).size
            sendUiPrompt(scenario!!, "Reply with exactly one short word: READY")
            waitFor(30_000L, "second submission queued after resume") {
                aiMessages(scenario!!).size == secondBaseCount + 1
            }
            val secondId = aiMessages(scenario!!).last().id
            waitFor(90_000L, "second generation completes") {
                val state = engine.state.value
                if (state is LlamaState.Error) fail("second generation failed: ${state.exception}")
                val second = aiMessages(scenario!!).firstOrNull { it.id == secondId }
                state is LlamaState.ModelReady &&
                    second != null && second.text.isNotEmpty() && !second.isGenerating
            }
            val firstAfterResume = aiMessages(scenario!!).first { it.id == firstId }
            assertEquals(
                "old stream must not append stale tokens after resume",
                textAfterCancel,
                firstAfterResume.text
            )
            assertFalse(firstAfterResume.isGenerating)
            val second = aiMessages(scenario!!).first { it.id == secondId }
            assertTrue("resubmitted stream should produce output", second.text.isNotBlank())
            assertFalse("resubmitted stream should finish", second.isGenerating)
            assertTrue("engine should be ready after resubmit", engine.state.value is LlamaState.ModelReady)

            // Negative: duplicate idle cancel must not re-enter release.
            engine.cancelGeneration()
            engine.cancelGeneration()
            assertEquals(LlamaState.ModelReady, engine.state.value)

            // Destroy once via Activity.onDestroy; repeated destroy must be a no-op.
            // A configuration change must restore the same conversation, with
            // neither a duplicate assistant row nor a stale generation job.
            scenario!!.recreate()
            waitFor(30_000L, "both replies restored after activity recreation") {
                scenario!!.state == Lifecycle.State.RESUMED && engine.isReady &&
                    aiMessages(scenario!!).size == secondBaseCount + 1 &&
                    scenario!!.withActivity { homeUi(it).inputBar.input.enabled }
            }
            val restored = aiMessages(scenario!!)
            assertEquals(newId, scenario!!.withActivity { readField(it, "currentConversationId") })
            assertEquals(listOf(firstId, secondId), restored.map { it.id })
            assertEquals(listOf(textAfterCancel, second.text), restored.map { it.text })
            assertFalse(restored.any { it.isGenerating })
            assertEquals("Restored history must keep the model usable", LlamaState.ModelReady, engine.state.value)

            scenario!!.withActivity { it.finish() }
            scenario!!.close()
            scenario = null
            waitFor(15_000L, "engine destroyed with finishing activity") {
                engine.state.value is LlamaState.Uninitialized
            }
            engine.destroy()
            engine.destroy()
            assertEquals(LlamaState.Uninitialized, engine.state.value)
        } finally {
            scenario?.let { runCatching { it.close() } }
            stateScope.cancel()
            testConversationId?.let { id ->
                // Finish pending writes before deletion so a late onStop save
                // cannot recreate the test conversation after cleanup.
                runBlocking(ConversationStore.ioDispatcher) {
                    ConversationStore.delete(context, id)
                    originalId?.let { ConversationStore.setCurrentId(context, it) }
                }
            }
        }
    }

    // UI_HIDDEN actionability and stale pressure requests are covered by the
    // JVM MoePressureLifecycleTest and MoePressureSessionHandoffTest.

    private fun <T> ActivityScenario<MainActivity>.withActivity(block: (MainActivity) -> T): T {
        val result = AtomicReference<T>()
        onActivity { activity -> result.set(block(activity)) }
        @Suppress("UNCHECKED_CAST")
        return result.get() as T
    }

    private fun readField(owner: Any, name: String): Any? {
        var type: Class<*>? = owner.javaClass
        while (type != null) {
            try {
                val field = type.getDeclaredField(name)
                field.isAccessible = true
                return field.get(owner)
            } catch (_: NoSuchFieldException) {
                type = type.superclass
            }
        }
        error("Field $name not found on ${owner.javaClass.name}")
    }

    private fun aiMessages(scenario: ActivityScenario<MainActivity>): List<ChatMessage.AiMessage> =
        scenario.withActivity { activity ->
            @Suppress("UNCHECKED_CAST")
            val messages = readField(activity, "messages") as List<ChatMessage>
            messages.filterIsInstance<ChatMessage.AiMessage>().toList()
        }

    private fun aiTextById(scenario: ActivityScenario<MainActivity>, id: Long): String =
        aiMessages(scenario).firstOrNull { it.id == id }?.text ?: error("AI message $id missing")

    private fun sendUiPrompt(scenario: ActivityScenario<MainActivity>, prompt: String) {
        scenario.withActivity { activity ->
            val ui = homeUi(activity)
            assertTrue("input must be enabled before sending", ui.inputBar.input.enabled)
            assertTrue("send button must be enabled", ui.inputBar.sendButton.enabled)
            ui.setInputText(prompt)
            sendFromUi(activity)
        }
    }

    private fun sendFromUi(activity: MainActivity) {
        homeCallbacks(activity).input.onSendClick.invoke()
    }

    private fun homeUi(activity: MainActivity): HomeUiStateHolder =
        readField(activity, "homeUi") as HomeUiStateHolder

    private fun homeCallbacks(activity: MainActivity): HomeScreenCallbacks =
        readField(activity, "homeCallbacks") as HomeScreenCallbacks

    private fun waitFor(timeoutMs: Long, what: String, condition: () -> Boolean) {
        val deadline = SystemClock.uptimeMillis() + timeoutMs
        while (!condition()) {
            if (SystemClock.uptimeMillis() >= deadline) {
                fail("Timed out after ${timeoutMs}ms waiting for: $what")
            }
            SystemClock.sleep(10L)
        }
    }
}
