package com.mobiinfer.demo

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class OmniDuplexTorchTest {
    @Test
    fun fencedFullWidthJsonAndTrailingCommasProduceACanonicalBoolean() {
        val raw = """
            好的。<tool_call>
            ```json
            {“name”：“toggle_flashlight”，“arguments”：{“enabled”：“开”，}，}
            ```
            </tool_call>
        """.trimIndent()
        val parsed = OmniDuplexToolBridge.extractCompleteCalls(raw).single()
        assertEquals("""{"enabled":true}""", parsed.argumentsJson)
        assertEquals("好的。", OmniDuplexToolBridge.stripToolCallsForDisplay(raw))
    }

    @Test
    fun mixedClosedFormatsPreserveOrderAndIncompleteCallsAreIgnored() {
        val raw = """
            <|tool_call_start|>[toggle_flashlight(enabled=1)]<|tool_call_end|>
            <tool_call>{"name":"toggle_flashlight","arguments":{"enabled":"off"}}</tool_call>
            <tool_call><function name="toggle_flashlight"><param name="enabled">on</param></function></tool_call>
            <function name="toggle_flashlight"><param name="enabled">false</param></function>
            <|tool_call_start|>[toggle_flashlight(enabled=true)]
        """.trimIndent()
        val calls = OmniDuplexToolBridge.extractCompleteCalls(raw)
        assertEquals(listOf(true, false, true, false), calls.map { JSONObject(it.argumentsJson).opt("enabled") })
        assertEquals(calls[0].signature, calls[2].signature)
        assertEquals(calls[1].signature, calls[3].signature)
    }

    @Test
    fun punctuationRepairPreservesQuotedContentAndDoesNotExtractNestedMentions() {
        val raw = """
            <tool_call>{"name":"save_chat_note"，"arguments"：{"content":"Write “Hi”，then <function name=\"toggle_flashlight\">true</function>."，}}</tool_call>
        """.trimIndent()
        val call = OmniDuplexToolBridge.extractCompleteCalls(raw).single()
        assertEquals(
            """Write “Hi”，then <function name="toggle_flashlight">true</function>.""",
            JSONObject(call.argumentsJson).getString("content"),
        )
    }

    @Test
    fun torchReportsOnlyAcceptedStateChangesIncludingRelease() {
        var allowOff = false
        val changes = mutableListOf<Boolean>()
        val controller = DuplexHardwareActionController(
            applyCamera2Torch = { enabled -> enabled || allowOff },
            findStandaloneTorch = { { } },
        )
        controller.onTorchStateChanged = { changes.add(it) }

        assertTrue(controller.hasRearFlash())
        assertFalse(DuplexHardwareActionController(findStandaloneTorch = { null }).hasRearFlash())
        assertEquals(DuplexHardwareActionController.FlashlightResult.OK, controller.setFlashlight(true))
        assertEquals(DuplexHardwareActionController.FlashlightResult.OK, controller.setFlashlight(true))
        assertEquals(DuplexHardwareActionController.FlashlightResult.TORCH_REQUEST_FAILED, controller.setFlashlight(false))
        assertEquals(listOf(true), changes)
        allowOff = true
        assertEquals(DuplexHardwareActionController.FlashlightResult.OK, controller.release())
        assertEquals(DuplexHardwareActionController.FlashlightResult.OK, controller.release())
        assertEquals(listOf(true, false), changes)
    }

    @Test
    fun standaloneSystemChangesUpdateTheDockAndCanBeToggledExplicitly() {
        val requests = mutableListOf<Boolean>()
        val changes = mutableListOf<Boolean>()
        val controller = DuplexHardwareActionController(
            findStandaloneTorch = { { enabled -> requests.add(enabled) } },
        )
        controller.onTorchStateChanged = { changes.add(it) }

        controller.updateStandaloneTorch(enabled = true, unavailable = false)
        controller.updateStandaloneTorch(enabled = true, unavailable = false)
        assertTrue(controller.isTorchEnabled)
        controller.turnOffFlashlightSafely()
        assertTrue(requests.isEmpty())

        controller.setFlashlight(false)
        controller.updateStandaloneTorch(enabled = false, unavailable = false)
        assertEquals(listOf(false), requests)
        assertEquals(listOf(true, false), changes)
    }

    @Test
    fun cameraPreviewLossForcesTheNextEnableToReachCameraHardware() {
        var cameraAvailable = true
        val requests = mutableListOf<Boolean>()
        val controller = DuplexHardwareActionController(
            applyCamera2Torch = { enabled ->
                requests.add(enabled)
                cameraAvailable
            },
            findStandaloneTorch = { null },
        )
        val changes = mutableListOf<Boolean>()
        controller.onTorchStateChanged = { changes.add(it) }
        assertEquals(DuplexHardwareActionController.FlashlightResult.OK, controller.setFlashlight(true))

        cameraAvailable = false
        controller.onCameraPreviewClosed()
        assertFalse(controller.isTorchEnabled)
        assertEquals(DuplexHardwareActionController.FlashlightResult.TORCH_REQUEST_FAILED, controller.setFlashlight(true))

        cameraAvailable = true
        assertEquals(DuplexHardwareActionController.FlashlightResult.OK, controller.setFlashlight(true))
        assertEquals(listOf(true, true, true), requests)
        assertEquals(listOf(true, false, true), changes)
    }

    @Test
    fun spokenHardwareFallbackAcceptsChineseConfirmationsAndRejectsQuestionsAndNegations() {
        val onConfirmations = listOf(
            "好的，这就帮你把手电筒打开。",
            "已经打开了手电筒。",
        )
        for (text in onConfirmations) {
            val parsed = OmniDuplexToolBridge.inferSpokenHardwareFallback(text)
            assertEquals(text, DuplexHardwareActionController.TOOL_TOGGLE_FLASHLIGHT, parsed?.name)
            assertEquals(text, """{"enabled":true}""", parsed?.argumentsJson)
        }

        val offConfirmations = listOf(
            "好的，已帮你把手电筒关掉。",
            "已经关掉了手电筒。",
        )
        for (text in offConfirmations) {
            val parsed = OmniDuplexToolBridge.inferSpokenHardwareFallback(text)
            assertEquals(text, DuplexHardwareActionController.TOOL_TOGGLE_FLASHLIGHT, parsed?.name)
            assertEquals(text, """{"enabled":false}""", parsed?.argumentsJson)
        }

        val rejectedQuestionsAndSuggestions = listOf(
            "要打开手电筒吗",
            "打开手电筒？",
            "Turn on the flashlight?",
            "要不要帮你打开手电筒。",
            "需要我帮你打开手电筒。",
            "我可以打开手电筒。",
            "Would you like me to turn on the flashlight.",
            "Do you want me to turn off the flashlight.",
            "Should I turn on the flashlight.",
            "Shall I turn off the flashlight.",
        )
        for (text in rejectedQuestionsAndSuggestions) {
            assertNull("Expected null for question/suggestion: $text", OmniDuplexToolBridge.inferSpokenHardwareFallback(text))
        }

        val rejectedNegations = listOf(
            "不要打开手电筒。",
            "别关掉手电筒。",
            "不用打开手电筒。",
            "不需要打开手电筒。",
            "我没开手电筒，只是说了打开手电筒。",
            "I won't turn on the flashlight.",
            "I don't turn off the flashlight.",
            "I'm not turning on the flashlight.",
        )
        for (text in rejectedNegations) {
            assertNull("Expected null for negation: $text", OmniDuplexToolBridge.inferSpokenHardwareFallback(text))
        }
    }
}
