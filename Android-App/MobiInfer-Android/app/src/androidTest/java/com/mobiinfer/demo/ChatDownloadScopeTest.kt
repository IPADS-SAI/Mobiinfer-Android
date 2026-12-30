package com.mobiinfer.demo

import android.content.Intent
import android.os.SystemClock
import androidx.lifecycle.Lifecycle
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.mobiinfer.demo.ui.home.HomeChatListState
import kotlinx.coroutines.Job
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class ChatDownloadScopeTest {
    @Test
    fun openingModelManagerKeepsChatJobUntilAppLeavesForeground() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val generation = Job()
        val managerMonitor = instrumentation.addMonitor(ModelManagerActivity::class.java.name, null, false)
        var manager: ModelManagerActivity? = null
        try {
            ActivityScenario.launch(MainActivity::class.java).use { scenario ->
                scenario.onActivity { activity ->
                    val delegate = MainActivity::class.java.getDeclaredField("promptExecutionCoordinatorDelegate")
                        .apply { isAccessible = true }
                        .get(activity) as Lazy<*>
                    val coordinator = delegate.value as ChatPromptExecutionCoordinator
                    coordinator.generationJob = generation
                    activity.startActivity(Intent(activity, ModelManagerActivity::class.java))
                }
                manager = managerMonitor.waitForActivityWithTimeout(10_000) as ModelManagerActivity
                await("chat to be covered by Model Manager") { scenario.state == Lifecycle.State.CREATED }
                assertTrue(generation.isActive)

                instrumentation.uiAutomation.executeShellCommand("input keyevent KEYCODE_HOME").close()
                await("chat job to stop when app backgrounds") { generation.isCancelled }
            }
        } finally {
            instrumentation.removeMonitor(managerMonitor)
            instrumentation.runOnMainSync { manager?.finish() }
            generation.cancel()
        }
    }

    @Test
    fun onlyConfirmedMatchingTransferUpdatesChatCard() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val app = instrumentation.targetContext.applicationContext
        LlamaEngine.getInstance(app)
        runBlocking { withTimeout(30_000) { LlamaEngine.awaitBackendProbed() } }
        val model = LlamaEngine.getSelectedModel(app)
        assumeTrue(!model.isImage && !model.isTts && !ModelDownloadController.isRunning)
        val otherModelId = "chat-download-scope-test"
        try {
            ActivityScenario.launch(MainActivity::class.java).use { scenario ->
                scenario.onActivity {
                    it.inlineDownloadCoordinator.showDownloadPrompt(model)
                    ModelDownloadController.markStarted(otherModelId)
                    ModelDownloadController.publishProgress(otherModelId, "Other model", 0.7f)
                    ModelDownloadController.markStarted(model.id)
                    ModelDownloadController.publishProgress(model.id, "Matching model", 0.3f)
                }
                scenario.awaitCard { !it.downloading }

                scenario.onActivity {
                    val coordinator = it.inlineDownloadCoordinator
                    val prompt = downloadCard(it)
                    assertFalse(coordinator.isDownloading)
                    assertFalse(prompt.downloading)
                    coordinator.onAction(prompt, DownloadAction.START)
                }
                scenario.awaitCard { it.downloading }

                scenario.onActivity {
                    val prompt = downloadCard(it)
                    assertTrue(it.inlineDownloadCoordinator.isDownloading)
                    assertTrue(prompt.downloading)
                    assertEquals(0.3f, prompt.fraction, 0f)
                    assertTrue(prompt.canStop)
                    assertFalse(prompt.paused)
                    ModelDownloadController.publishProgress(model.id, "Matching model", 0.4f)
                    ModelDownloadController.publishProgress(otherModelId, "Other model", 0.8f)
                }
                await("matching transfer progress on the active card") {
                    var matched = false
                    scenario.onActivity { activity ->
                        val state = activity.chatListState()
                        val card = state.currentList
                            .filterIsInstance<ChatMessage.ModelDownloadPrompt>()
                            .single()
                        val progress = state.latestDownloadProgress
                        matched = state.activeDownloadId == card.id &&
                            card.downloading && !card.paused &&
                            progress != null &&
                            progress.first == 0.4f &&
                            progress.second == "Matching model"
                    }
                    matched
                }

                scenario.onActivity { activity ->
                    val state = activity.chatListState()
                    val prompt = downloadCard(activity)
                    val fraction = state.latestDownloadProgress?.first ?: prompt.fraction
                    assertEquals(40, (fraction * 100f).toInt().coerceIn(0, 100))
                    assertTrue(prompt.canStop && !prompt.paused)
                    activity.inlineDownloadCoordinator.onAction(prompt, DownloadAction.CANCEL)
                    assertTrue(ModelDownloadController.isRunning(model.id))
                }
            }
        } finally {
            for (id in listOf(model.id, otherModelId)) {
                if (ModelDownloadController.isRunning(id)) ModelDownloadController.markCancelled(id)
                ModelDownloadController.clearTerminal(id)
            }
        }
    }

    private fun MainActivity.chatListState(): HomeChatListState =
        javaClass.getDeclaredField("homeChatListState").apply { isAccessible = true }.get(this)
            as HomeChatListState

    private fun downloadCard(activity: MainActivity): ChatMessage.ModelDownloadPrompt =
        activity.chatListState().currentList.filterIsInstance<ChatMessage.ModelDownloadPrompt>().single()

    private fun ActivityScenario<MainActivity>.awaitCard(ready: (ChatMessage.ModelDownloadPrompt) -> Boolean) {
        await("download card") {
            var done = false
            onActivity { activity ->
                val card = activity.chatListState().currentList
                    .filterIsInstance<ChatMessage.ModelDownloadPrompt>()
                    .singleOrNull()
                done = card != null && ready(card)
            }
            done
        }
    }

    private fun await(description: String, ready: () -> Boolean) {
        val deadline = SystemClock.elapsedRealtime() + 10_000
        while (SystemClock.elapsedRealtime() < deadline) {
            if (ready()) return
            SystemClock.sleep(50)
        }
        error("Timed out waiting for $description")
    }
}
