package com.mobiinfer.demo

import android.content.ComponentName
import android.content.pm.ActivityInfo
import android.graphics.Rect
import android.os.SystemClock
import android.view.ContextThemeWrapper
import android.view.LayoutInflater
import android.view.View
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.AndroidUiDispatcher
import androidx.compose.ui.platform.ComposeView
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.Density
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import androidx.test.platform.app.InstrumentationRegistry
import com.mobiinfer.demo.ui.home.HomeChatListState
import com.mobiinfer.demo.ui.home.HomeInputBarCallbacks
import com.mobiinfer.demo.ui.home.HomeMarkdownRenderers
import com.mobiinfer.demo.ui.home.HomeScreen
import com.mobiinfer.demo.ui.home.HomeScreenCallbacks
import com.mobiinfer.demo.ui.home.HomeUiStateHolder
import kotlin.math.roundToInt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class AdaptiveColumnTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()

    @Test
    fun phoneOrientationRemainsPortrait() {
        val context = instrumentation.targetContext
        for (activity in listOf(MainActivity::class.java, ModelManagerActivity::class.java,
                                TtsActivity::class.java, ImageViewerActivity::class.java)) {
            val info = context.packageManager.getActivityInfo(ComponentName(context, activity), 0)
            assertEquals(activity.name, ActivityInfo.SCREEN_ORIENTATION_PORTRAIT, info.screenOrientation)
        }
    }

    @Test
    fun resizeResetsSettingsColumn() {
        instrumentation.runOnMainSync {
            val context = ContextThemeWrapper(instrumentation.targetContext, R.style.Theme_MiniCPMVdemo)
            val inflater = LayoutInflater.from(context)
            val settings = inflater.inflate(R.layout.activity_model_manager, null)
            val manager = settings.findViewById<AdaptiveColumnLayout>(R.id.model_manager_column)
            manager.maxWidthDp = 720
            val density = context.resources.displayMetrics.density
            fun px(dp: Int) = (dp * density).roundToInt()
            fun exact(value: Int) = View.MeasureSpec.makeMeasureSpec(value, View.MeasureSpec.EXACTLY)
            for ((w, h) in listOf(360 to 800, 960 to 680, 760 to 520, 320 to 480, 412 to 820)) {
                val width = px(w)
                settings.measure(exact(width), exact(px(h)))
                settings.layout(0, 0, width, px(h))
                val expected = ((width - px(720)) / 2).coerceAtLeast(0)
                assertEquals(expected, manager.paddingLeft)
                assertEquals(expected, manager.paddingRight)
                assertEquals(width, settings.width)
            }
        }
    }

    @Test
    fun renderedHomeCapsItsWidthAndKeepsTheComposerDraftOnResize() {
        val ui = HomeAccessibility()
        val viewportDp = mutableIntStateOf(320)
        val measuredComposer = AtomicReference<Rect>()
        lateinit var host: ComposeView
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                val holder = HomeUiStateHolder("").apply {
                    updateInput { it.copy(input = it.input.copy(enabled = true)) }
                }
                val callbacks = MainActivity::class.java.getDeclaredField("homeCallbacks")
                    .apply { isAccessible = true }.get(activity) as HomeScreenCallbacks
                val renderers = HomeMarkdownRenderers(MarkdownRenderer.create(activity))
                val list = HomeChatListState().apply {
                    submitList(listOf(ChatMessage.UserMessage(1L, "Previous message")))
                }
                val testCallbacks = HomeScreenCallbacks(
                    topChrome = callbacks.topChrome,
                    drawer = callbacks.drawer,
                    input = HomeInputBarCallbacks(
                        onInputValueChange = holder::updateInputValue,
                        onBarBoundsChanged = { measuredComposer.set(it) },
                    ),
                )
                host = ComposeView(activity).apply {
                    setContent {
                        BoxWithConstraints(Modifier.fillMaxSize()) {
                            val viewportDensity = constraints.maxWidth.toFloat() / viewportDp.intValue
                            CompositionLocalProvider(LocalDensity provides Density(viewportDensity)) {
                                HomeScreen(
                                    homeUi = holder,
                                    callbacks = testCallbacks,
                                    chatListState = list,
                                    markdownRenderers = renderers,
                                )
                            }
                        }
                    }
                }
                activity.setContentView(host)
            }
            ui.setText("unsent")
            for (width in listOf(320, 960, 760, 360)) {
                scenario.onActivity { viewportDp.intValue = width }
                instrumentation.waitForIdleSync()
                val hostBounds = Rect()
                val windowOffset = IntArray(2)
                scenario.onActivity {
                    val screenPosition = IntArray(2)
                    val windowPosition = IntArray(2)
                    host.getLocationOnScreen(screenPosition)
                    host.getLocationInWindow(windowPosition)
                    windowOffset[0] = screenPosition[0] - windowPosition[0]
                    windowOffset[1] = screenPosition[1] - windowPosition[1]
                    hostBounds.set(
                        screenPosition[0], screenPosition[1],
                        screenPosition[0] + host.width, screenPosition[1] + host.height,
                    )
                }
                val expected = (hostBounds.width().toFloat() * minOf(width, 640) / width).roundToInt()
                val list = ui.node("recycler_chat") {
                    kotlin.math.abs(it.screenBounds().width() - expected) <= 1
                }.screenBounds()
                val composer = Rect(requireNotNull(measuredComposer.get())).apply {
                    offset(windowOffset[0], windowOffset[1])
                }
                assertTrue(kotlin.math.abs(composer.width() - expected) <= 1)
                assertTrue(kotlin.math.abs(list.left - composer.left) <= 1)
                assertTrue(kotlin.math.abs(composer.centerX() - hostBounds.centerX()) <= 1)
                assertTrue(hostBounds.contains(composer))
                val editor = ui.node("et_input") { it.text?.toString() == "unsent" }.screenBounds()
                assertTrue(composer.contains(editor))
            }
        }
    }

    @Test
    fun recreateRestoresScrolledChatPositionWithoutFrameClockOrReentrancyCrash() {
        val context = instrumentation.targetContext
        val originalId = runBlocking(ConversationStore.ioDispatcher) {
            ConversationStore.currentId(context)
        }
        val testMeta = runBlocking(ConversationStore.ioDispatcher) {
            val created = ConversationStore.create(context)
            val rows = buildList {
                var id = 1L
                for (turn in 1..14) {
                    add(ChatMessage.UserMessage(id++, "Scroll test user turn $turn\nline 2\nline 3"))
                    add(
                        ChatMessage.AiMessage(
                            id = id++,
                            text = "Scroll test assistant reply $turn.\n\nParagraph A for vertical height.\n\nParagraph B for vertical height.",
                            replyComplete = true,
                        )
                    )
                }
            }
            ConversationStore.save(context, created.id, rows)
            ConversationStore.setCurrentId(context, created.id)
            created
        }

        fun readListState(activity: MainActivity): LazyListState =
            MainActivity::class.java.getDeclaredField("homeListState")
                .apply { isAccessible = true }
                .get(activity) as LazyListState

        fun readRestoreJob(activity: MainActivity): Job? =
            MainActivity::class.java.getDeclaredField("restoreScrollJob")
                .apply { isAccessible = true }
                .get(activity) as Job?

        fun awaitUntil(timeoutMs: Long, description: String, condition: () -> Boolean) {
            val deadline = SystemClock.uptimeMillis() + timeoutMs
            while (!condition()) {
                if (SystemClock.uptimeMillis() >= deadline) {
                    throw AssertionError("Timed out after ${timeoutMs}ms waiting for: $description")
                }
                SystemClock.sleep(50L)
            }
        }

        try {
            ActivityScenario.launch(MainActivity::class.java).use { scenario ->
                scenario.onActivity { activity ->
                    val openConversation = MainActivity::class.java.getDeclaredMethod(
                        "openConversation",
                        String::class.java,
                        Boolean::class.javaPrimitiveType,
                        Boolean::class.javaPrimitiveType,
                    ).apply { isAccessible = true }
                    openConversation.invoke(activity, testMeta.id, false, false)
                }
                awaitUntil(10_000L, "initial conversation items laid out") {
                    var count = 0
                    scenario.onActivity { count = readListState(it).layoutInfo.totalItemsCount }
                    count >= 28
                }
                val savedIndex = AtomicInteger(0)
                scenario.onActivity { activity ->
                    val listState = readListState(activity)
                    activity.lifecycleScope.launch(AndroidUiDispatcher.Main) {
                        listState.scrollToItem(10, 24)
                    }
                }
                awaitUntil(5_000L, "list scrolled past index 0 before recreate") {
                    var idx = 0
                    scenario.onActivity { idx = readListState(it).firstVisibleItemIndex }
                    if (idx > 0) savedIndex.set(idx)
                    idx > 0
                }

                scenario.recreate()

                val restoredIndex = AtomicInteger(-1)
                awaitUntil(10_000L, "scroll position restored cleanly after recreate") {
                    var ready = false
                    if (scenario.state == Lifecycle.State.RESUMED) {
                        scenario.onActivity { activity ->
                            val listState = readListState(activity)
                            val job = readRestoreJob(activity)
                            val idx = listState.firstVisibleItemIndex
                            if (listState.layoutInfo.totalItemsCount >= 28 &&
                                (job == null || !job.isActive) &&
                                idx > 0
                            ) {
                                restoredIndex.set(idx)
                                ready = true
                            }
                        }
                    }
                    ready
                }
                assertTrue(
                    "Expected restored firstVisibleItemIndex > 0 (saved=${savedIndex.get()}, restored=${restoredIndex.get()})",
                    restoredIndex.get() > 0,
                )
            }
        } finally {
            runBlocking(ConversationStore.ioDispatcher) {
                if (ConversationStore.list(context).any { it.id == testMeta.id }) {
                    ConversationStore.delete(context, testMeta.id)
                }
                originalId?.let { ConversationStore.setCurrentId(context, it) }
            }
        }
    }
}
