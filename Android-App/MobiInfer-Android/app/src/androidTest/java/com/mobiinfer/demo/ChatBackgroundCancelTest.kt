package com.mobiinfer.demo

import android.content.ComponentCallbacks2
import android.content.res.Configuration
import android.os.SystemClock
import android.view.View
import android.widget.EditText
import androidx.lifecycle.Lifecycle
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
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
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/**
 * Device coverage for C13/C17 chat lifecycle:
 * - streaming generation cancelled by Activity background must unwind once,
 * - returning to foreground allows a clean resubmit without stale tokens or overlap,
 * - the split-screen callback is the control and must not cancel the stream,
 * - repeated cancel/destroy calls must remain no-ops rather than duplicate teardown.
 *
 * The streaming case needs an awake, unlocked display and installed app model weights.
 * When weights are absent,
 * the device case is explicitly skipped with a JUnit assumption; the pressure-hint
 * fallback below still runs without any model files or native generation.
 */
@RunWith(AndroidJUnit4::class)
class ChatBackgroundCancelTest {

    private class RecordingOwner : MoeMemoryPressure.Owner {
        val requests = CopyOnWriteArrayList<MoePressureRequest>()

        override fun onPressureRequested(request: MoePressureRequest) {
            requests += request
        }
    }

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
        val states = CopyOnWriteArrayList<LlamaState>()
        val stateJob = stateScope.launch(start = CoroutineStart.UNDISPATCHED) {
            engine.state.collect { states += it }
        }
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
            assertFalse("inference ownership must be released after cancel", engineInferenceActive(engine))

            // Negative: duplicate cancel while idle must not change state or re-enter release.
            val idleMark = states.size
            engine.cancelGeneration()
            engine.cancelGeneration()
            assertEquals(LlamaState.ModelReady, engine.state.value)
            assertEquals(0, states.drop(idleMark).count { it is LlamaState.ModelReady })

            // 2) Activity-driven stream: split-screen control, background cancel, foreground resubmit.
            scenario = ActivityScenario.launch(MainActivity::class.java)
            waitFor(30_000L, "MainActivity ready with loaded engine") {
                scenario!!.withActivity { activity ->
                    (readField(activity, "isModelReady") as Boolean) &&
                        activity.findViewById<View>(R.id.et_input).isEnabled
                }
            }
            assertEquals(
                "Wake and unlock the test device before starting the background cancellation case",
                Lifecycle.State.RESUMED,
                scenario!!.state,
            )
            val newId = scenario!!.withActivity { readField(it, "currentConversationId") as String }
            check(newId !in existingIds && newId != originalId && ConversationStore.load(context, newId).isEmpty()) {
                "Expected an empty, newly created test conversation"
            }
            testConversationId = newId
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
            val jobBefore = scenario!!.withActivity { readField(it, "generationJob") as Job? }
            assertNotNull("MainActivity must own the generation job", jobBefore)
            assertTrue("generation job must be active during stream", jobBefore!!.isActive)
            assertTrue("inference ownership must be held while streaming", engineInferenceActive(engine))

            // Negative: a second tap while busy must not start a concurrent stream.
            val aiCountBeforeBusyTap = aiMessages(scenario!!).size
            scenario!!.withActivity { activity ->
                activity.findViewById<EditText>(R.id.et_input).setText("second concurrent prompt must be rejected")
                activity.findViewById<View>(R.id.btn_send).performClick()
            }
            assertEquals("busy send must not add a message", aiCountBeforeBusyTap, aiMessages(scenario!!).size)
            assertSame(
                "busy send must keep the original generation job",
                jobBefore,
                scenario!!.withActivity { readField(it, "generationJob") as Job? }
            )

            // Control: split-screen callback must not cancel the active chat stream.
            val textBeforeSplit = aiTextById(scenario!!, firstId)
            scenario!!.withActivity { activity ->
                activity.onMultiWindowModeChanged(true, Configuration(activity.resources.configuration))
            }
            waitFor(20_000L, "stream continues during split-screen") {
                aiTextById(scenario!!, firstId).length > textBeforeSplit.length
            }
            assertSame(
                jobBefore,
                scenario!!.withActivity { readField(it, "generationJob") as Job? }
            )
            assertTrue("split-screen must not cancel generation", jobBefore.isActive)
            assertTrue(engine.state.value is LlamaState.Generating)
            scenario!!.withActivity { activity ->
                activity.onMultiWindowModeChanged(false, Configuration(activity.resources.configuration))
            }
            assertTrue("leaving split-screen must not cancel generation", jobBefore.isActive)
            assertTrue(engine.state.value is LlamaState.Generating)

            // Background: Activity.onStop cancels generationJob exactly once.
            val completionCalls = AtomicInteger(0)
            val completionCause = AtomicReference<Throwable?>()
            jobBefore.invokeOnCompletion { cause ->
                completionCalls.incrementAndGet()
                completionCause.set(cause)
            }
            val cancelMark = states.size
            scenario!!.moveToState(Lifecycle.State.CREATED)
            waitFor(30_000L, "background generation job to finish") { jobBefore.isCompleted }
            waitFor(5_000L, "background completion callback") { completionCalls.get() > 0 }
            val postCancel = aiMessages(scenario!!).single { it.id == firstId }
            val release = "state=${engine.state.value}, inferenceActive=${engineInferenceActive(engine)}, " +
                "isGenerating=${postCancel.isGenerating}, cause=${completionCause.get()?.javaClass?.simpleName}"
            assertTrue("Engine still busy after cancellation: $release", engine.state.value is LlamaState.ModelReady)
            assertFalse("Pressure owner still busy after cancellation: $release", engineInferenceActive(engine))
            assertFalse("Message still generating after cancellation: $release", postCancel.isGenerating)
            assertEquals("generation job completion callback must run once", 1, completionCalls.get())
            assertTrue("job completion must be cancellation", completionCause.get() is CancellationException)
            waitFor(5_000L, "single ModelReady transition after cancel") {
                states.drop(cancelMark).any { it is LlamaState.ModelReady }
            }
            assertEquals(
                "cancellation must restore ModelReady exactly once",
                1,
                states.drop(cancelMark).count { it is LlamaState.ModelReady }
            )
            val aiAfterCancel = aiMessages(scenario!!)
            assertEquals("background cancel must not add messages", aiBaseCount + 1, aiAfterCancel.size)
            val firstAfterCancel = aiAfterCancel.first { it.id == firstId }
            assertFalse(firstAfterCancel.isGenerating)
            assertTrue(
                "onCompletion must re-enable input",
                scenario!!.withActivity { it.findViewById<View>(R.id.et_input).isEnabled }
            )
            val textAfterCancel = firstAfterCancel.text

            // Foreground resume + resubmit: no old tokens, no overlap, no duplicate destroy.
            scenario!!.moveToState(Lifecycle.State.RESUMED)
            waitFor(15_000L, "foreground input restored") {
                engine.state.value is LlamaState.ModelReady &&
                    scenario!!.withActivity { it.findViewById<View>(R.id.et_input).isEnabled }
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
                val job = scenario!!.withActivity { readField(it, "generationJob") as Job? }
                val second = aiMessages(scenario!!).firstOrNull { it.id == secondId }
                state is LlamaState.ModelReady &&
                    job != null && job !== jobBefore && !job.isActive &&
                    second != null && second.text.isNotEmpty()
            }
            assertEquals("old stream completion callback must not fire again", 1, completionCalls.get())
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
            assertFalse("inference ownership must be released after resubmit", engineInferenceActive(engine))

            // Negative: duplicate idle cancel must not re-enter release.
            val idleSecondMark = states.size
            engine.cancelGeneration()
            engine.cancelGeneration()
            assertEquals(LlamaState.ModelReady, engine.state.value)
            assertFalse(engineInferenceActive(engine))
            assertEquals(0, states.drop(idleSecondMark).count { it is LlamaState.ModelReady })

            // Destroy once via Activity.onDestroy; repeated destroy must be a no-op.
            val destroyMark = states.size
            scenario!!.withActivity { it.finish() }
            scenario!!.close()
            scenario = null
            waitFor(15_000L, "engine destroyed with finishing activity") {
                engine.state.value is LlamaState.Uninitialized
            }
            waitFor(5_000L, "Uninitialized transition observed") {
                states.drop(destroyMark).any { it is LlamaState.Uninitialized }
            }
            engine.destroy()
            engine.destroy()
            assertEquals(LlamaState.Uninitialized, engine.state.value)
            assertEquals(
                "duplicate destroy must not emit extra lifecycle transitions",
                1,
                states.drop(destroyMark).count { it is LlamaState.Uninitialized }
            )
        } finally {
            scenario?.let { runCatching { it.close() } }
            stateJob.cancel()
            stateScope.cancel()
            testConversationId?.let { id ->
                ConversationStore.delete(context, id)
                originalId?.let { ConversationStore.setCurrentId(context, it) }
            }
        }
    }

    @Test
    fun uiHiddenPressureHintStaysNonActionableAndStaleAfterOwnerReload() {
        val owners = mutableListOf<RecordingOwner>()
        try {
            val oldOwner = RecordingOwner().also { owners += it }
            val oldEpoch = MoeMemoryPressure.attach(oldOwner)
            val hintsBefore = MoeMemoryPressure.backgroundHintCount()
            MoeMemoryPressure.onTrimMemory(ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN)
            val hint = oldOwner.requests.lastOrNull()
            assertNotNull("UI_HIDDEN should be delivered as a hint", hint)
            assertEquals(MoePressureReason.UI_HIDDEN, hint!!.reason)
            assertFalse("UI_HIDDEN must not request reclamation", hint.reason.actionable)
            assertEquals(oldEpoch, hint.epoch)
            assertEquals(hintsBefore + 1, MoeMemoryPressure.backgroundHintCount())

            MoeMemoryPressure.onTrimMemory(ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW)
            val low = MoeMemoryPressure.snapshot().pending
            assertNotNull("RUNNING_LOW must be queued as actionable pressure", low)
            assertEquals(MoePressureReason.RUNNING_LOW, low!!.reason)
            assertTrue(low.reason.actionable)

            MoeMemoryPressure.detach(oldOwner)
            assertNull("detach must drop pending pressure for old owner", MoeMemoryPressure.snapshot().pending)
            val newOwner = RecordingOwner().also { owners += it }
            val newEpoch = MoeMemoryPressure.attach(newOwner)
            assertTrue("reload must advance owner epoch", newEpoch > oldEpoch)
            val droppedBefore = MoeMemoryPressure.snapshot().staleDropped
            MoeMemoryPressure.requeue(low)
            assertNull(
                "old-epoch requeue must never execute on new owner",
                MoeMemoryPressure.takeIfCurrent(newEpoch)
            )
            assertEquals(droppedBefore + 1, MoeMemoryPressure.snapshot().staleDropped)
            assertTrue("new owner must not receive stale old-epoch work", newOwner.requests.isEmpty())
        } finally {
            owners.forEach { owner -> runCatching { MoeMemoryPressure.detach(owner) } }
        }
    }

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

    /** Reads the production controller's inference ownership flag without changing it. */
    private fun engineInferenceActive(engine: LlamaEngine): Boolean {
        val delegate = engine.javaClass.declaredFields
            .firstOrNull { it.name.contains("pressureController") }
            ?.also { it.isAccessible = true }
            ?.get(engine)
            ?: error("pressureController field not found on LlamaEngine")
        val controller = if (delegate is Lazy<*>) checkNotNull(delegate.value) else delegate
        val field = controller.javaClass.declaredFields
            .firstOrNull { it.name == "inferenceActive" }
            ?: error("inferenceActive field not found on pressure controller")
        field.isAccessible = true
        return field.getBoolean(controller)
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
