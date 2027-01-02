package com.mobiinfer.demo

import android.graphics.Rect
import android.os.SystemClock
import android.view.accessibility.AccessibilityNodeInfo
import androidx.test.platform.app.InstrumentationRegistry

/** Finds and clicks buttons inside Compose dialogs through the accessibility tree. */
internal object ComposeDialogTestSupport {
    private fun collectNodes(): List<AccessibilityNodeInfo> {
        val automation = InstrumentationRegistry.getInstrumentation().uiAutomation
        val roots = buildList {
            automation.rootInActiveWindow?.let(::add)
            automation.windows.forEach { window -> window.root?.let(::add) }
        }
        val result = mutableListOf<AccessibilityNodeInfo>()
        fun visit(node: AccessibilityNodeInfo?) {
            if (node == null) return
            result.add(node)
            for (i in 0 until node.childCount) visit(node.getChild(i))
        }
        roots.forEach(::visit)
        return result
    }

    fun clickButton(label: String, timeoutMs: Long = 5_000) {
        val deadline = SystemClock.uptimeMillis() + timeoutMs
        do {
            val nodes = collectNodes()
            val textNode = nodes.firstOrNull { it.text?.toString() == label }
            if (textNode != null) {
                val textBounds = Rect().also(textNode::getBoundsInScreen)
                val clickable = nodes
                    .filter { it.isClickable && it.isEnabled }
                    .map { node -> node to Rect().also(node::getBoundsInScreen) }
                    .filter { (_, bounds) -> bounds.contains(textBounds) }
                    .minByOrNull { (_, bounds) -> bounds.width() * bounds.height() }
                    ?.first
                    ?: textNode.takeIf { it.isClickable && it.isEnabled }
                if (clickable?.performAction(AccessibilityNodeInfo.ACTION_CLICK) == true) return
            }
            SystemClock.sleep(50)
        } while (SystemClock.uptimeMillis() < deadline)
        throw AssertionError("Confirmation dialog button '$label' did not open")
    }
}
