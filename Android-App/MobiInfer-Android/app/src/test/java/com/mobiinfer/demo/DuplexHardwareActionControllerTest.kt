package com.mobiinfer.demo

import android.hardware.camera2.CameraAccessException
import com.mobiinfer.demo.DuplexHardwareActionController.FlashlightResult
import com.mobiinfer.demo.DuplexHardwareActionController.VibrationPattern
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class DuplexHardwareActionControllerTest {
    @Test
    fun rearPreviewUsesRepeatingRequestAndTurnsOffOnlyOnce() {
        val requests = mutableListOf<Boolean>()
        val controller = DuplexHardwareActionController(
            applyCamera2Torch = { requests.add(it) },
            findStandaloneTorch = { error("Rear preview must own torch requests") },
        )

        assertEquals(FlashlightResult.OK, controller.setFlashlight(true))
        assertTrue(controller.isTorchEnabled)
        assertEquals(FlashlightResult.OK, controller.setFlashlight(true))
        assertEquals(FlashlightResult.OK, controller.release())
        assertEquals(FlashlightResult.OK, controller.release())
        assertEquals(FlashlightResult.OK, controller.turnOffFlashlightSafely())
        assertEquals(FlashlightResult.RELEASED, controller.setFlashlight(true))
        assertEquals(listOf(true, false), requests)
        assertFalse(controller.isTorchEnabled)
    }

    @Test
    fun frontPreviewRejectsTorchWithoutTouchingEitherBackend() {
        val controller = DuplexHardwareActionController(
            isFrontCameraActive = { true },
            applyCamera2Torch = { error("Front preview must reject torch") },
            findStandaloneTorch = { error("Front preview must reject torch") },
        )

        assertEquals(FlashlightResult.FRONT_CAMERA_NO_FLASH, controller.setFlashlight(true))
        assertEquals(FlashlightResult.OK, controller.setFlashlight(false))
        assertFalse(controller.isTorchEnabled)
    }

    @Test
    fun audioOnlyUsesStandaloneTorchAndReleasesTheSameCamera() {
        val requests = mutableListOf<Boolean>()
        var rearPreviewActive = false
        var lookups = 0
        val setTorchMode: (Boolean) -> Unit = { requests.add(it) }
        val controller = DuplexHardwareActionController(
            isRearCameraActive = { rearPreviewActive },
            applyCamera2Torch = { error("Only the standalone torch should receive requests") },
            findStandaloneTorch = {
                lookups++
                setTorchMode
            },
        )

        assertEquals(FlashlightResult.OK, controller.setFlashlight(true))
        assertTrue(controller.isTorchEnabled)
        rearPreviewActive = true
        assertEquals(FlashlightResult.OK, controller.release())
        assertFalse(controller.isTorchEnabled)
        assertEquals(1, lookups)
        assertEquals(listOf(true, false), requests)
    }

    @Test
    fun noRearFlashReturnsStructuredFailure() {
        val controller = DuplexHardwareActionController(findStandaloneTorch = { null })

        assertEquals(FlashlightResult.NO_FLASH_UNIT, controller.setFlashlight(true))
        assertFalse(controller.isTorchEnabled)
    }

    @Test
    fun cameraAccessExceptionsBecomeStructuredFailures() {
        val cases = mapOf(
            CameraAccessException.CAMERA_IN_USE to FlashlightResult.CAMERA_IN_USE,
            CameraAccessException.MAX_CAMERAS_IN_USE to FlashlightResult.CAMERA_IN_USE,
            CameraAccessException.CAMERA_DISCONNECTED to FlashlightResult.CAMERA_UNAVAILABLE,
        )
        for ((reason, expected) in cases) {
            val error = CameraAccessException(reason)
            val controller = DuplexHardwareActionController(
                findStandaloneTorch = { { throw error } },
                // The local-test Android jar stubs the final getReason() method.
                cameraAccessReason = {
                    assertEquals(error, it)
                    reason
                },
            )

            assertEquals(expected, controller.setFlashlight(true))
            assertFalse(controller.isTorchEnabled)
        }
    }

    @Test
    fun securityExceptionDuringCameraDiscoveryBecomesPermissionDenied() {
        val controller = DuplexHardwareActionController(
            findStandaloneTorch = { throw SecurityException("Camera access denied") },
        )

        assertEquals(FlashlightResult.PERMISSION_DENIED, controller.setFlashlight(true))
        assertFalse(controller.isTorchEnabled)
    }

    @Test
    fun previewFailureDoesNotFallBackToCameraManager() {
        val controller = DuplexHardwareActionController(
            applyCamera2Torch = { false },
            findStandaloneTorch = { error("Preview failure must stay on the preview path") },
        )

        assertEquals(FlashlightResult.TORCH_REQUEST_FAILED, controller.setFlashlight(true))
        assertFalse(controller.isTorchEnabled)
    }

    @Test
    fun releaseRetriesFailedOffRequestOnOriginalBackend() {
        val requests = mutableListOf<Boolean>()
        var offAvailable = false
        val controller = DuplexHardwareActionController(
            applyCamera2Torch = { enabled ->
                requests.add(enabled)
                enabled || offAvailable
            },
            findStandaloneTorch = { error("Preview still owns teardown") },
        )

        assertEquals(FlashlightResult.OK, controller.setFlashlight(true))
        assertEquals(FlashlightResult.TORCH_REQUEST_FAILED, controller.release())
        assertTrue(controller.isTorchEnabled)
        assertEquals(FlashlightResult.RELEASED, controller.setFlashlight(true))
        offAvailable = true
        assertEquals(FlashlightResult.OK, controller.release())
        assertFalse(controller.isTorchEnabled)
        assertEquals(listOf(true, false, false), requests)
    }

    @Test
    fun vibrationPatternsHaveBoundedAlternatingWaveforms() {
        val expectedTimings = mapOf(
            VibrationPattern.GENTLE to longArrayOf(0, 35),
            VibrationPattern.ALERT to longArrayOf(0, 120, 80, 140),
            VibrationPattern.URGENT to longArrayOf(0, 180, 90, 180, 90, 220),
        )
        for ((pattern, expected) in expectedTimings) {
            val timings = pattern.timingsMs
            val amplitudes = pattern.waveformAmplitudes
            assertArrayEquals(expected, timings)
            assertEquals(timings.size, amplitudes.size)
            assertTrue(timings.drop(1).all { it > 0L })
            assertTrue(timings.sum() <= 760)
            for (index in amplitudes.indices) {
                if (index % 2 == 0) assertEquals(0, amplitudes[index])
                else assertTrue(amplitudes[index] in 1..255)
            }
            timings[1] = 0
            amplitudes[1] = 0
            assertArrayEquals(expected, pattern.timingsMs)
            assertTrue(pattern.waveformAmplitudes[1] in 1..255)
        }
    }

    @Test
    fun vibrationDispatchForwardsPatternAndReasonAndStopsAfterRelease() {
        val requests = mutableListOf<Pair<VibrationPattern, String>>()
        val controller = DuplexHardwareActionController(
            findStandaloneTorch = { null },
            dispatchVibration = { pattern, reason -> requests.add(pattern to reason) },
        )

        assertTrue(controller.vibrate(VibrationPattern.GENTLE))
        assertTrue(controller.vibrate(VibrationPattern.URGENT, "Timer elapsed"))
        controller.release()
        assertFalse(controller.vibrate(VibrationPattern.ALERT))
        assertEquals(
            listOf(VibrationPattern.GENTLE to "", VibrationPattern.URGENT to "Timer elapsed"),
            requests,
        )
    }

    @Test
    fun vibrationHandlesUnavailableHardwareAndMissingPermission() {
        val unavailable = DuplexHardwareActionController(findStandaloneTorch = { null })
        val denied = DuplexHardwareActionController(
            findStandaloneTorch = { null },
            dispatchVibration = { _, _ -> throw SecurityException("Missing VIBRATE permission") },
        )

        assertFalse(unavailable.vibrate(VibrationPattern.ALERT))
        assertFalse(denied.vibrate(VibrationPattern.ALERT))
    }

    @Test
    fun flashlightSchemaAndParserRequireABoolean() {
        val schema = JSONObject(DuplexHardwareActionController.TOGGLE_FLASHLIGHT_PARAMETERS_JSON)
        assertEquals("enabled", schema.getJSONArray("required").getString(0))
        assertEquals("boolean", schema.getJSONObject("properties").getJSONObject("enabled").getString("type"))

        with(DuplexHardwareActionController) {
            assertEquals(true, parseToggleFlashlightArguments(JSONObject("""{"enabled":true}""")))
            assertEquals(false, parseToggleFlashlightArguments(JSONObject("""{"enabled":false}""")))
            assertNull(parseToggleFlashlightArguments(JSONObject()))
            assertNull(parseToggleFlashlightArguments(JSONObject("""{"enabled":"true"}""")))
        }
    }

    @Test
    fun vibrationSchemaAndParserAgreeOnDefaultsAndSupportedPatterns() {
        val schema = JSONObject(DuplexHardwareActionController.VIBRATE_ALERT_PARAMETERS_JSON)
        val properties = schema.getJSONObject("properties")
        val pattern = properties.getJSONObject("pattern")
        assertEquals("alert", pattern.getString("default"))
        assertEquals("", properties.getJSONObject("reason").getString("default"))
        val values = pattern.getJSONArray("enum")
        assertEquals(
            listOf(VibrationPattern.GENTLE, VibrationPattern.ALERT, VibrationPattern.URGENT),
            (0 until values.length()).map { VibrationPattern.parse(values.getString(it)) },
        )

        with(DuplexHardwareActionController) {
            val defaults = checkNotNull(parseVibrateAlertArguments(JSONObject()))
            assertEquals(VibrationPattern.ALERT, defaults.pattern)
            assertEquals("", defaults.reason)
            val args = checkNotNull(parseVibrateAlertArguments(JSONObject("""{"pattern":" UrGeNt ","reason":"Timer"}""")))
            assertEquals(VibrationPattern.URGENT, args.pattern)
            assertEquals("Timer", args.reason)
            assertNull(parseVibrateAlertArguments(JSONObject("""{"pattern":"other"}""")))
            assertNull(parseVibrateAlertArguments(JSONObject("""{"pattern":null}""")))
            assertNull(parseVibrateAlertArguments(JSONObject("""{"reason":42}""")))
        }
    }
}
