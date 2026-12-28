package com.mobiinfer.demo

import android.content.res.Configuration
import android.view.ContextThemeWrapper
import android.view.LayoutInflater
import android.view.View
import android.widget.TextView
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.util.Locale
import java.util.concurrent.FutureTask
import kotlin.math.roundToInt
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class SettingsControlProbeTest {
    @Test
    fun mixedWidthAndLanguageTouchTargets() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val task = FutureTask<List<String>> {
            val failures = mutableListOf<String>()
            val base = instrumentation.targetContext
            for ((language, scale) in listOf("zh" to 1f, "en" to 1f, "de" to 1.3f, "de" to 2f)) {
                for (night in listOf(Configuration.UI_MODE_NIGHT_NO, Configuration.UI_MODE_NIGHT_YES)) {
                    val config = Configuration(base.resources.configuration).apply {
                        setLocale(Locale.forLanguageTag(language))
                        fontScale = scale
                        uiMode = (uiMode and Configuration.UI_MODE_NIGHT_MASK.inv()) or night
                    }
                    val context = ContextThemeWrapper(base.createConfigurationContext(config), R.style.Theme_MiniCPMVdemo)
                    val inflater = LayoutInflater.from(context)
                    val card = inflater.inflate(R.layout.item_mcp_server, null)
                    val monitor = LocalApiMonitorSheet.inflateContent(inflater)
                    val endpoint = card.findViewById<TextView>(R.id.tv_mcp_server_url)
                    endpoint.text = "https://example.org/" + "very-long-endpoint/".repeat(32)
                    val density = context.resources.displayMetrics.density
                    fun px(dp: Int) = (dp * density).roundToInt()
                    for (width in listOf(360, 720, 320, 412)) {
                        val label = "$language scale=$scale night=$night width=$width"
                        fun check(root: View, availableDp: Int, vararg controls: Int) {
                            root.measure(
                                View.MeasureSpec.makeMeasureSpec(px(availableDp), View.MeasureSpec.EXACTLY),
                                View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED),
                            )
                            root.layout(0, 0, root.measuredWidth, root.measuredHeight)
                            for (id in controls) {
                                val view = root.findViewById<View>(id)
                                val name = root.resources.getResourceEntryName(id)
                                if (view.width < px(48) || view.height < px(48) ||
                                    view.left < 0 || view.right > (view.parent as View).width) {
                                    failures += "$label $name has ${view.width}x${view.height}px, min ${px(48)}"
                                }
                            }
                        }
                        // Model manager scroll and settings panel each inset both sides by 16dp.
                        check(card, width - 64, R.id.btn_mcp_discover, R.id.btn_mcp_edit,
                            R.id.btn_mcp_remove, R.id.switch_mcp_server_enabled)
                        val layout = endpoint.layout
                        if (layout == null || (0 until layout.lineCount).none { layout.getEllipsisCount(it) > 0 }) {
                            failures += "$label MCP endpoint lacks visible ellipsis"
                        }
                        check(monitor, width, R.id.btn_monitor_copy_config, R.id.btn_monitor_clear, R.id.btn_monitor_stop)
                        monitor.measure(
                            View.MeasureSpec.makeMeasureSpec(px(width), View.MeasureSpec.EXACTLY),
                            View.MeasureSpec.makeMeasureSpec(px(320), View.MeasureSpec.AT_MOST),
                        )
                        monitor.layout(0, 0, monitor.measuredWidth, monitor.measuredHeight)
                        monitor.scrollTo(0, monitor.getChildAt(0).height)
                        val stop = monitor.findViewById<View>(R.id.btn_monitor_stop)
                        val bounds = android.graphics.Rect()
                        stop.getDrawingRect(bounds)
                        monitor.offsetDescendantRectToMyCoords(stop, bounds)
                        if (bounds.top < monitor.scrollY || bounds.bottom > monitor.scrollY + monitor.height) {
                            failures += "$label stop button unreachable on short screen"
                        }
                    }
                }
            }
            failures
        }
        instrumentation.runOnMainSync(task)
        val failures = task.get()
        assertTrue(failures.joinToString("\n"), failures.isEmpty())
    }
}
