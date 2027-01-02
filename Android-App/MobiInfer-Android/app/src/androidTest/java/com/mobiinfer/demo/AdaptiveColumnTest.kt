package com.mobiinfer.demo

import android.content.ComponentName
import android.content.pm.ActivityInfo
import android.graphics.Rect
import android.view.ContextThemeWrapper
import android.view.LayoutInflater
import android.view.View
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.ComposeView
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.Density
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import java.util.concurrent.atomic.AtomicReference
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
}
