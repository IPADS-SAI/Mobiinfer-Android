package com.mobiinfer.demo

import android.app.UiAutomation
import android.accessibilityservice.AccessibilityServiceInfo
import android.graphics.Rect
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

    fun find(id: String, matches: (AccessibilityNodeInfo) -> Boolean = { true }): AccessibilityNodeInfo? =
        automation.rootInActiveWindow
            ?.findAccessibilityNodeInfosByViewId("$packageName:id/$id")
            ?.firstOrNull { it.isVisibleToUser && matches(it) }

    fun node(id: String, matches: (AccessibilityNodeInfo) -> Boolean = { true }): AccessibilityNodeInfo {
        val deadline = SystemClock.uptimeMillis() + 5_000L
        do {
            find(id, matches)?.let { return it }
            SystemClock.sleep(50)
        } while (SystemClock.uptimeMillis() < deadline)
        throw AssertionError("No visible $id matching the expected state")
    }

    fun click(id: String, matches: (AccessibilityNodeInfo) -> Boolean = { true }) {
        val button = node(id) { it.isClickable && it.isEnabled && matches(it) }
        assertTrue("$id did not accept click", button.performAction(AccessibilityNodeInfo.ACTION_CLICK))
    }

    fun setText(text: String) {
        val editor = node("et_input") { it.isEnabled && it.isEditable }
        val arguments = Bundle().apply {
            putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text)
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
