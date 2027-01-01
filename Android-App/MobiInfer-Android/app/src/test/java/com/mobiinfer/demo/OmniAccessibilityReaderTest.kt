package com.mobiinfer.demo

import com.mobiinfer.demo.AccessibilityTreeFormatter.Bounds
import com.mobiinfer.demo.AccessibilityTreeFormatter.Content
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class OmniAccessibilityReaderTest {

    @Test
    fun visiblePasswordAndSensitiveAutofillMetadataAreRedacted() {
        val text = android.text.InputType.TYPE_CLASS_TEXT
        val hidden = listOf(
            isSensitiveAccessibilityInput(text or android.text.InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD, emptyList()),
            isSensitiveAccessibilityInput(text, listOf("smsOTPCode")),
            isSensitiveAccessibilityInput(text, listOf("creditCardNumber")),
            isSensitiveAccessibilityInput(text, listOf("creditCardSecurityCode")),
        )
        val root = FakeNode(children = hidden.mapIndexed { index, password ->
            FakeNode(text = "secret-$index", password = password)
        } + FakeNode(text = "Pay"))
        assertEquals("package: com.example\n- Pay @ [0,0,1000,1000]", AccessibilityTreeFormatter.format(root))
        assertFalse(isSensitiveAccessibilityInput(text, listOf("username")))
    }

    @Test
    fun readerChecksOptInBeforeTreeAccessAndAgainBeforeReturning() {
        val denied = ScreenReadResult.Unavailable(OmniAccessibilityStatus.OPT_IN_REQUIRED)
        assertEquals(denied, readScreenWithConsent({ OmniAccessibilityStatus.OPT_IN_REQUIRED }) {
            error("A revoked opt-in must prevent tree access")
        })
        var optedIn = true
        val result = readScreenWithConsent({ if (optedIn) null else OmniAccessibilityStatus.OPT_IN_REQUIRED }) {
            optedIn = false
            ScreenReadResult.Success("sensitive")
        }
        assertEquals(denied, result)
    }

    @Test
    fun passwordNodeAndItsChildrenAreSkippedBeforeReadingAnyContent() {
        val nested = FakeNode(text = "nested secret")
        val password = FakeNode(password = true, children = listOf(nested))
        val safe = FakeNode(text = "Login")
        val root = FakeNode(children = listOf(password, safe))

        assertEquals("package: com.example\n- Login @ [0,0,1000,1000]", AccessibilityTreeFormatter.format(root))
        assertEquals(1, password.closed)
        assertEquals(0, password.childLookups)
        assertEquals(0, nested.closed)
        assertEquals(1, safe.closed)
        assertEquals(1, root.closed)
    }

    @Test
    fun nodeBudgetStopsFetchingChildrenAndCountsBlankNodes() {
        val first = FakeNode()
        val second = FakeNode(text = "Second")
        val third = FakeNode(text = "Third")
        val root = FakeNode(children = listOf(first, second, third))

        assertEquals(
            "package: com.example\n- Second @ [0,0,1000,1000]",
            AccessibilityTreeFormatter.format(root, maxNodes = 3),
        )
        assertEquals(2, root.childLookups)
        assertEquals(1, first.closed)
        assertEquals(1, second.closed)
        assertEquals(0, third.closed)
    }

    @Test
    fun depthLimitIncludesNodesAtTheLimitAndDoesNotFetchTheirChildren() {
        val grandchild = FakeNode(text = "Grandchild")
        val child = FakeNode(text = "Child", children = listOf(grandchild))
        val root = FakeNode(text = "Root", children = listOf(child))

        assertEquals(
            "package: com.example\n- Root @ [0,0,1000,1000]\n- Child @ [0,0,1000,1000]",
            AccessibilityTreeFormatter.format(root, maxDepth = 1),
        )
        assertEquals(0, child.childLookups)
        assertEquals(0, grandchild.closed)
    }

    @Test
    fun characterLimitTruncatesAndStopsTraversalWithoutSplittingSurrogates() {
        val child = FakeNode(text = "Not visited")
        val root = FakeNode(text = "abcdefghij", children = listOf(child))

        assertEquals("package: com.example\n- abc", AccessibilityTreeFormatter.format(root, maxChars = 26))
        assertEquals(0, root.childLookups)
        assertEquals(1, root.closed)
        assertEquals(
            "package: com.example\n- a",
            AccessibilityTreeFormatter.format(FakeNode(text = "a\uD841\uDF0E"), maxChars = 25),
        )
    }

    @Test
    fun emptiesAndInvisibleTextAreOmittedAndVisibleMetadataIsNormalized() {
        val whitespace = FakeNode(text = " \n\t ", description = " \u00a0 ", clickable = true)
        assertEquals("", AccessibilityTreeFormatter.format(whitespace))

        val visible = FakeNode(
            text = "  Open\n  account ",
            description = " Account  options ",
            clickable = true,
            editable = true,
            bounds = Bounds(25, 20, 75, 110),
        )
        val hidden = FakeNode(text = "Hidden", visible = false, children = listOf(visible))
        val root = FakeNode(children = listOf(hidden))

        assertEquals(
            "package: com.example\n- [clickable] [editable] Open account / Account options @ [250,200,750,1000]",
            AccessibilityTreeFormatter.format(root),
        )
    }

    @Test
    fun sensitiveFieldIdsAndHintsAreExcludedFromScreenText() {
        val tokens = listOf(
            "PIN", "verifyPinInput", "passcode", "PASSWORD", "CardNumber", "card_number",
            "SMSCode", "sms_code", "OTP", "CVV", "secret", "Token", "auth_code",
        )
        val text = android.text.InputType.TYPE_CLASS_TEXT
        val nodes = tokens.map { token ->
            val sensitive = isSensitiveAccessibilityInput(text, listOf("field_$token"))
            assertTrue("Expected redaction for $token", sensitive)
            FakeNode(text = "sensitive value", password = sensitive)
        }
        assertFalse(isSensitiveAccessibilityInput(text, listOf("shippingAddress")))
        assertEquals(
            "package: com.example\n- Shipping address @ [0,0,1000,1000]",
            AccessibilityTreeFormatter.format(FakeNode(children = nodes + FakeNode(text = "Shipping address"))),
        )
    }

    @Test
    fun absentPreferencesDisableReadingAndGesturesEvenWhenServiceIsConnected() {
        val absent: (String, Boolean) -> Boolean = { _, default -> default }
        val reader = OmniAccessibilityService.readerOptIn(absent)
        val gestures = OmniAccessibilityService.gestureOptIn(absent)
        assertFalse(reader)
        assertFalse(gestures)
        assertEquals(
            OmniAccessibilityStatus.OPT_IN_REQUIRED,
            OmniAccessibilityService.accessStatus(reader, connected = true),
        )
        assertEquals(
            OmniAccessibilityStatus.OPT_IN_REQUIRED,
            OmniAccessibilityService.accessStatus(reader, connected = true, gestureOptedIn = true),
        )
        assertEquals(
            OmniAccessibilityStatus.GESTURE_OPT_IN_REQUIRED,
            OmniAccessibilityService.accessStatus(optedIn = true, connected = true, gestureOptedIn = gestures),
        )
        assertEquals(
            OmniAccessibilityStatus.SERVICE_NOT_CONNECTED,
            OmniAccessibilityService.accessStatus(optedIn = true, connected = false),
        )
        assertNull(OmniAccessibilityService.accessStatus(optedIn = true, connected = true))
    }

    @Test
    fun secureSettingsParserAcceptsExactComponentInShortAndFullForms() {
        val packageName = "com.mobiinfer.demo"
        val serviceName = "$packageName.OmniAccessibilityService"
        fun matches(value: String?) =
            OmniAccessibilitySetupHelper.serviceListContains(value, packageName, serviceName)

        assertEquals(true, matches("xyz/.Service:$packageName/.OmniAccessibilityService:xyz/.Other"))
        assertEquals(true, matches("$packageName/$serviceName"))
        assertFalse(matches(null))
        assertFalse(matches(""))
        assertFalse(matches(serviceName))
        assertFalse(matches("different.package/$serviceName"))
        assertFalse(matches("$packageName/.OmniAccessibilityServiceOther"))
        assertFalse(matches("$packageName/.OmniAccessibilityService/extra"))
    }

    private class FakeNode(
        private val text: CharSequence? = null,
        private val description: CharSequence? = null,
        private val password: Boolean = false,
        private val visible: Boolean = true,
        private val clickable: Boolean = false,
        private val editable: Boolean = false,
        private val children: List<FakeNode> = emptyList(),
        override val bounds: Bounds = Bounds(0, 0, 100, 100),
    ) : AccessibilityTreeFormatter.Node {
        var childLookups = 0
            private set

        var closed = 0
            private set

        override val isPassword get() = password
        override val isVisible get() = visible
        override val packageName = "com.example"
        override val childCount get() = children.size

        override fun content(): Content {
            check(!password && visible) { "Sensitive or invisible content was read" }
            return Content(text, description, clickable, editable)
        }

        override fun childAt(index: Int): FakeNode {
            childLookups++
            return children[index]
        }

        override fun close() {
            closed++
        }
    }
}
