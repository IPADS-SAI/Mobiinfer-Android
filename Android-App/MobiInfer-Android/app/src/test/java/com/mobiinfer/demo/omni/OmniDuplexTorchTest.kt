package com.mobiinfer.demo

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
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
}
