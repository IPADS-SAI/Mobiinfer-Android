package com.mobiinfer.demo

import android.content.res.Configuration
import android.os.SystemClock
import android.view.View
import android.widget.EditText
import androidx.lifecycle.Lifecycle
import androidx.recyclerview.widget.RecyclerView
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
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
 * Device coverage for background streaming, persisted replies, explicit Stop,
 * and cancellation when the Activity finishes.
 *
 * The streaming case needs an awake, unlocked display and installed app model weights.
 * Missing model weights skip the device case. Pressure queue lifecycle behavior
 * is covered separately by the JVM tests.
 */
@RunWith(AndroidJUnit4::class)
class ChatBackgroundCancelTest {

    @Test
    fun deviceGenerationContinuesInBackgroundAndStopUnwindsOnce() {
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

            // 2) Activity-driven stream: split-screen control and background completion.
            scenario = ActivityScenario.launch(MainActivity::class.java)
            waitFor(30_000L, "MainActivity resumed with a loaded engine on an awake, unlocked device") {
                scenario!!.state == Lifecycle.State.RESUMED &&
                    scenario!!.withActivity { activity ->
                        engine.isReady && activity.findViewById<View>(R.id.et_input).isEnabled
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
                activity.findViewById<EditText>(R.id.et_input).setText("second concurrent prompt must be rejected")
                activity.findViewById<View>(R.id.btn_send).performClick()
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

            val textBeforeBackground = aiTextById(scenario!!, firstId)
            assertTrue(engine.state.value is LlamaState.Generating)
            assertTrue(GenerationForegroundService.isActive())
            scenario!!.moveToState(Lifecycle.State.CREATED)
            waitFor(180_000L, "generation to finish while stopped") {
                val reply = aiMessages(scenario!!).single { it.id == firstId }
                !reply.isGenerating && !GenerationForegroundService.isActive()
            }
            val backgroundReply = aiMessages(scenario!!).single { it.id == firstId }
            assertTrue("Tokens must arrive after onStop", backgroundReply.text.length > textBeforeBackground.length)
            assertEquals(LlamaState.ModelReady, engine.state.value)
            waitFor(15_000L, "final reply persisted while Activity is stopped") {
                runBlocking(ConversationStore.ioDispatcher) {
                    ConversationStore.currentId(context) == newId &&
                        ConversationStore.load(context, newId).filterIsInstance<ChatMessage.AiMessage>()
                            .any { it.id == firstId && it.text == backgroundReply.text && !it.isGenerating }
                }
            }

            scenario!!.moveToState(Lifecycle.State.RESUMED)
            waitFor(15_000L, "foreground shows the completed reply and enables input") {
                scenario!!.withActivity { activity ->
                    val adapter = readField(activity, "chatAdapter") as ChatAdapter
                    adapter.currentList.filterIsInstance<ChatMessage.AiMessage>()
                        .any { it.id == firstId && it.text == backgroundReply.text && !it.isGenerating } &&
                        activity.findViewById<View>(R.id.et_input).isEnabled
                }
            }
            val secondBaseCount = aiMessages(scenario!!).size
            val longPrompt = "Write a 1000-word story about a train journey. Do not stop early."
            sendUiPrompt(scenario!!, longPrompt)
            waitFor(90_000L, "second stream actively producing output") {
                val replies = aiMessages(scenario!!)
                replies.size == secondBaseCount + 1 && replies.last().isGenerating &&
                    replies.last().text.isNotEmpty() && engine.state.value is LlamaState.Generating &&
                    scenario!!.withActivity { activity ->
                        val adapter = readField(activity, "chatAdapter") as ChatAdapter
                        adapter.currentList.any { it.id == replies.last().id }
                    }
            }
            val secondId = aiMessages(scenario!!).last().id
            val stopCompletions = AtomicInteger()
            scenario!!.withActivity { activity ->
                generationJob(activity).invokeOnCompletion { stopCompletions.incrementAndGet() }
                val adapter = readField(activity, "chatAdapter") as ChatAdapter
                val list = readField(activity, "recyclerChat") as RecyclerView
                val position = adapter.currentList.indexOfFirst { it.id == secondId }
                check(position >= 0)
                val holder = adapter.createViewHolder(list, adapter.getItemViewType(position))
                adapter.bindViewHolder(holder, position)
                val stop = holder.itemView.findViewById<View>(R.id.btn_stop_generating)
                assertTrue(stop.performClick())
                stop.performClick()
            }
            waitFor(30_000L, "explicit Stop to unwind") {
                stopCompletions.get() == 1 && engine.state.value is LlamaState.ModelReady &&
                    !aiMessages(scenario!!).single { it.id == secondId }.isGenerating &&
                    !GenerationForegroundService.isActive()
            }
            val second = aiMessages(scenario!!).single { it.id == secondId }
            assertEquals(context.getString(R.string.reply_stopped), second.status)
            assertEquals(backgroundReply.text, aiTextById(scenario!!, firstId))

            // Destroy once via Activity.onDestroy; repeated destroy must be a no-op.
            // A configuration change must restore the same conversation, with
            // neither a duplicate assistant row nor a stale generation job.
            scenario!!.recreate()
            waitFor(30_000L, "both replies restored after activity recreation") {
                scenario!!.state == Lifecycle.State.RESUMED && engine.isReady &&
                    aiMessages(scenario!!).size == secondBaseCount + 1 &&
                    scenario!!.withActivity { it.findViewById<View>(R.id.et_input).isEnabled }
            }
            val restored = aiMessages(scenario!!)
            assertEquals(newId, scenario!!.withActivity { readField(it, "currentConversationId") })
            assertEquals(listOf(firstId, secondId), restored.map { it.id })
            assertEquals(listOf(backgroundReply.text, second.text), restored.map { it.text })
            assertFalse(restored.any { it.isGenerating })
            assertEquals("Restored history must keep the model usable", LlamaState.ModelReady, engine.state.value)

            sendUiPrompt(scenario!!, longPrompt)
            waitFor(90_000L, "third stream active before finishing") {
                engine.state.value is LlamaState.Generating && GenerationForegroundService.isActive()
            }
            val destroyCompletions = AtomicInteger()
            scenario!!.withActivity {
                generationJob(it).invokeOnCompletion { destroyCompletions.incrementAndGet() }
                it.finish()
            }
            scenario!!.close()
            scenario = null
            waitFor(15_000L, "engine destroyed with finishing activity") {
                engine.state.value is LlamaState.Uninitialized && !GenerationForegroundService.isActive()
            }
            assertEquals(1, destroyCompletions.get())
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

    private fun generationJob(activity: MainActivity): Job {
        val delegate = readField(activity, "promptExecutionCoordinatorDelegate") as Lazy<*>
        val coordinator = delegate.value as ChatPromptExecutionCoordinator
        return checkNotNull(coordinator.generationJob)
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
            val input = activity.findViewById<EditText>(R.id.et_input)
            val send = activity.findViewById<View>(R.id.btn_send)
            assertTrue("input must be enabled before sending", input.isEnabled)
            assertTrue("send button must be enabled", send.isEnabled)
            input.setText(prompt)
            assertTrue("send click must be consumed", send.performClick())
        }
    }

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
