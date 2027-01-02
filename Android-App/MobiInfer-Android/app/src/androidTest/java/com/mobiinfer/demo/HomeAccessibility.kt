package com.mobiinfer.demo

import android.app.UiAutomation
import android.accessibilityservice.AccessibilityServiceInfo
import android.graphics.Rect
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.view.accessibility.AccessibilityNodeInfo
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertTrue

internal class HomeAccessibility {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val automation: UiAutomation = instrumentation.uiAutomation
    private val packageName = instrumentation.targetContext.packageName

    init {
        automation.serviceInfo = automation.serviceInfo.apply {
            flags = flags or AccessibilityServiceInfo.FLAG_REPORT_VIEW_IDS
        }
    }

    private fun activeRoot(): AccessibilityNodeInfo? {
        // Compose's accessibility delegate only emits window-content-changed events when
        // getEnabledAccessibilityServiceList(-1) is non-empty. Under UiAutomation alone,
        // Android's AccessibilityCache would otherwise serve stale Compose subtrees after
        // state changes (e.g. ACTION_SET_TEXT, download progress updates, or resizes).
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            automation.clearCache()
        }
        return automation.rootInActiveWindow?.also { root ->
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) {
                root.refresh()
            }
        }
    }

    fun find(id: String, matches: (AccessibilityNodeInfo) -> Boolean = { true }): AccessibilityNodeInfo? {
        val root = activeRoot() ?: return null
        val fullId = "$packageName:id/$id"
        // Platform findAccessibilityNodeInfosByViewId resolves R.id via Resources.getIdentifier
        // and only scans physical android.view.View instances, missing Compose virtual nodes
        // exposed via semantics { testTagsAsResourceId = true }.
        root.findAccessibilityNodeInfosByViewId(fullId)
            ?.firstOrNull { it.isVisibleToUser && matches(it) }
            ?.let { return it }
        return findInTree(root, fullId, requireVisible = true, matches = matches)
    }

    private fun findInTree(
        root: AccessibilityNodeInfo?,
        fullId: String,
        requireVisible: Boolean,
        matches: (AccessibilityNodeInfo) -> Boolean,
    ): AccessibilityNodeInfo? {
        if (root == null) return null
        val refreshChildren = Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU
        val queue = ArrayDeque<AccessibilityNodeInfo>()
        val visited = HashSet<AccessibilityNodeInfo>()
        queue.add(root)
        visited.add(root)
        while (queue.isNotEmpty()) {
            val current = queue.removeFirst()
            if (current.viewIdResourceName == fullId &&
                (!requireVisible || current.isVisibleToUser) &&
                matches(current)
            ) {
                return current
            }
            val childCount = current.childCount
            for (i in 0 until childCount) {
                val child = current.getChild(i) ?: continue
                if (refreshChildren) child.refresh()
                if (visited.add(child)) {
                    queue.add(child)
                }
            }
        }
        return null
    }

    fun node(id: String, matches: (AccessibilityNodeInfo) -> Boolean = { true }): AccessibilityNodeInfo {
        val deadline = SystemClock.uptimeMillis() + 5_000L
        do {
            find(id, matches)?.let { return it }
            SystemClock.sleep(50)
        } while (SystemClock.uptimeMillis() < deadline)
        val fullId = "$packageName:id/$id"
        val anyMatch = findInTree(activeRoot(), fullId, requireVisible = false) { true }
        val detail = anyMatch?.let {
            " (found visible=${it.isVisibleToUser} clickable=${it.isClickable}" +
                " enabled=${it.isEnabled} editable=${it.isEditable}" +
                " text=${it.text} range=${it.rangeInfo?.current})"
        } ?: ""
        throw AssertionError("No visible $id matching the expected state$detail")
    }

    fun click(id: String, matches: (AccessibilityNodeInfo) -> Boolean = { true }) {
        val button = node(id) { it.isClickable && it.isEnabled && matches(it) }
        assertTrue("$id did not accept click", button.performAction(AccessibilityNodeInfo.ACTION_CLICK))
    }

    fun setText(text: String) {
        val editor = node("et_input") { it.isEnabled && it.isEditable }
        val arguments = Bundle().apply {
            putString(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text)
        }
        assertTrue("Composer did not accept text", editor.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, arguments))
        node("et_input") { it.text?.toString() == text }
    }

    fun assertAbsent(id: String) {
        instrumentation.waitForIdleSync()
        val deadline = SystemClock.uptimeMillis() + 5_000L
        do {
            if (find(id) == null) return
            SystemClock.sleep(50)
        } while (SystemClock.uptimeMillis() < deadline)
        throw AssertionError("$id remained visible")
    }
}

internal fun AccessibilityNodeInfo.screenBounds(): Rect = Rect().also(::getBoundsInScreen)
