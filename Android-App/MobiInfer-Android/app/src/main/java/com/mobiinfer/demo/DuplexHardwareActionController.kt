package com.mobiinfer.demo

import android.annotation.SuppressLint
import android.content.Context
import android.hardware.camera2.CameraAccessException
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import org.json.JSONObject

/**
 * Owns flashlight requests for one duplex call. Turn the torch off before changing camera
 * mode or closing the preview. Release while the preview can still accept its off request.
 *
 * Camera callbacks run synchronously on the caller's thread. The preview callback must
 * return true once its active repeating request has accepted FLASH_MODE_TORCH or
 * FLASH_MODE_OFF. The camera owner should serialize camera transitions with these actions.
 */
internal class DuplexHardwareActionController(
    private val isFrontCameraActive: () -> Boolean = { false },
    private val applyCamera2Torch: ((Boolean) -> Boolean)? = null,
    private val isRearCameraActive: () -> Boolean = { applyCamera2Torch != null },
    private val findStandaloneTorch: () -> ((Boolean) -> Unit)?,
    private val dispatchVibration: (VibrationPattern, String) -> Boolean = { _, _ -> false },
    private val cameraAccessReason: (CameraAccessException) -> Int = { it.reason },
) {
    constructor(
        context: Context,
        isFrontCameraActive: () -> Boolean = { false },
        applyCamera2Torch: ((Boolean) -> Boolean)? = null,
        isRearCameraActive: () -> Boolean = { applyCamera2Torch != null },
    ) : this(
        isFrontCameraActive = isFrontCameraActive,
        applyCamera2Torch = applyCamera2Torch,
        isRearCameraActive = isRearCameraActive,
        findStandaloneTorch = standaloneTorchLookup(context.applicationContext),
        dispatchVibration = vibrationDispatcher(context.applicationContext),
    ) {
        val manager = context.getSystemService(CameraManager::class.java)
        val cameraId = runCatching { manager?.let(::rearFlashId) }.getOrNull()
        rearFlashAvailable = cameraId != null
        if (manager != null && cameraId != null) {
            val callback = object : CameraManager.TorchCallback() {
                override fun onTorchModeChanged(id: String, enabled: Boolean) {
                    if (id == cameraId) updateStandaloneTorch(enabled, unavailable = false)
                }

                override fun onTorchModeUnavailable(id: String) {
                    if (id == cameraId) updateStandaloneTorch(enabled = false, unavailable = true)
                }
            }
            runCatching { manager.registerTorchCallback(callback, Handler(Looper.getMainLooper())) }
                .onSuccess { unregisterTorchCallback = { manager.unregisterTorchCallback(callback) } }
        }
    }

    enum class FlashlightResult(val errorMessageResId: Int? = null) {
        OK,
        FRONT_CAMERA_NO_FLASH(R.string.duplex_hardware_flashlight_front_camera),
        NO_FLASH_UNIT(R.string.duplex_hardware_flashlight_no_flash),
        CAMERA_IN_USE(R.string.duplex_hardware_flashlight_camera_in_use),
        CAMERA_UNAVAILABLE(R.string.duplex_hardware_flashlight_camera_unavailable),
        PERMISSION_DENIED(R.string.duplex_hardware_flashlight_permission_denied),
        TORCH_REQUEST_FAILED(R.string.duplex_hardware_flashlight_request_failed),
        RELEASED(R.string.duplex_hardware_call_ended),
    }

    enum class VibrationPattern(private val timings: LongArray, private val amplitudes: IntArray) {
        GENTLE(longArrayOf(0, 35), intArrayOf(0, 100)),
        ALERT(longArrayOf(0, 120, 80, 140), intArrayOf(0, 180, 0, 210)),
        URGENT(longArrayOf(0, 180, 90, 180, 90, 220), intArrayOf(0, 230, 0, 230, 0, 255));

        val timingsMs: LongArray get() = timings.copyOf()
        val waveformAmplitudes: IntArray get() = amplitudes.copyOf()

        companion object {
            fun parse(value: String): VibrationPattern? {
                val name = value.trim()
                return entries.firstOrNull { it.name.equals(name, ignoreCase = true) }
            }
        }
    }

    data class VibrationArguments(val pattern: VibrationPattern, val reason: String)

    private var disableTorch: (() -> Boolean)? = null
    private var rearFlashAvailable: Boolean? = null
    private var released = false
    private var unregisterTorchCallback: (() -> Unit)? = null
    private var standaloneRequested = false
    private var standaloneConfirmed = false

    @Volatile var onTorchStateChanged: ((Boolean) -> Unit)? = null

    @Synchronized
    fun hasRearFlash(): Boolean =
        rearFlashAvailable ?: (runCatching { findStandaloneTorch() }.getOrNull() != null)

    @Synchronized
    internal fun updateStandaloneTorch(enabled: Boolean, unavailable: Boolean) {
        if (released) return
        val wasEnabled = isTorchEnabled
        if (standaloneRequested && (unavailable || (!enabled && standaloneConfirmed))) {
            standaloneRequested = false
            disableTorch = null
        }
        standaloneConfirmed = enabled && !unavailable
        notifyTorchChange(wasEnabled)
    }

    /** The preview may close before its repeating request accepts FLASH_MODE_OFF. */
    @Synchronized
    fun onCameraPreviewClosed() {
        if (standaloneRequested || disableTorch == null) return
        val wasEnabled = isTorchEnabled
        disableTorch = null
        notifyTorchChange(wasEnabled)
    }

    @get:Synchronized
    val isTorchEnabled: Boolean get() = disableTorch != null || standaloneConfirmed

    @Synchronized
    fun setFlashlight(enabled: Boolean): FlashlightResult = flashlightRequest {
        when {
            !enabled -> turnOffTorch(includeExternal = true)
            released -> FlashlightResult.RELEASED
            isFrontCameraActive() -> FlashlightResult.FRONT_CAMERA_NO_FLASH
            isTorchEnabled -> FlashlightResult.OK
            else -> turnOnTorch()
        }
    }

    @Synchronized
    fun turnOffFlashlightSafely(): FlashlightResult = flashlightRequest { turnOffTorch() }

    /** Prevents new actions. An unsuccessful off request can be retried. */
    @Synchronized
    fun release(): FlashlightResult {
        released = true
        return try {
            turnOffFlashlightSafely()
        } finally {
            unregisterTorchCallback?.let { runCatching(it) }
            unregisterTorchCallback = null
        }
    }

    @Synchronized
    fun vibrate(pattern: VibrationPattern, reason: String = ""): Boolean =
        !released && runCatching { dispatchVibration(pattern, reason) }.getOrDefault(false)

    private fun turnOnTorch(): FlashlightResult {
        val wasEnabled = isTorchEnabled
        if (isRearCameraActive()) {
            val apply = applyCamera2Torch ?: return FlashlightResult.CAMERA_UNAVAILABLE
            if (!apply(true)) return FlashlightResult.TORCH_REQUEST_FAILED
            disableTorch = { apply(false) }
        } else {
            val apply = findStandaloneTorch() ?: return FlashlightResult.NO_FLASH_UNIT
            apply(true)
            standaloneRequested = true
            standaloneConfirmed = false
            disableTorch = {
                apply(false)
                true
            }
        }
        notifyTorchChange(wasEnabled)
        return FlashlightResult.OK
    }

    private fun turnOffTorch(includeExternal: Boolean = false): FlashlightResult {
        val wasEnabled = isTorchEnabled
        val disable = disableTorch
        if (disable != null) {
            if (!disable()) return FlashlightResult.TORCH_REQUEST_FAILED
        } else if (includeExternal && standaloneConfirmed) {
            val apply = findStandaloneTorch() ?: return FlashlightResult.NO_FLASH_UNIT
            apply(false)
        } else {
            return FlashlightResult.OK
        }
        disableTorch = null
        standaloneRequested = false
        standaloneConfirmed = false
        notifyTorchChange(wasEnabled)
        return FlashlightResult.OK
    }

    private fun notifyTorchChange(wasEnabled: Boolean) {
        val enabled = isTorchEnabled
        if (enabled != wasEnabled) onTorchStateChanged?.invoke(enabled)
    }

    private inline fun flashlightRequest(request: () -> FlashlightResult): FlashlightResult = try {
        request()
    } catch (error: CameraAccessException) {
        when (cameraAccessReason(error)) {
            CameraAccessException.CAMERA_IN_USE,
            CameraAccessException.MAX_CAMERAS_IN_USE -> FlashlightResult.CAMERA_IN_USE
            else -> FlashlightResult.CAMERA_UNAVAILABLE
        }
    } catch (_: SecurityException) {
        FlashlightResult.PERMISSION_DENIED
    } catch (_: IllegalArgumentException) {
        FlashlightResult.TORCH_REQUEST_FAILED
    } catch (_: IllegalStateException) {
        FlashlightResult.TORCH_REQUEST_FAILED
    }

    companion object {
        const val TOOL_TOGGLE_FLASHLIGHT = "toggle_flashlight"
        const val TOOL_VIBRATE_ALERT = "vibrate_alert"

        const val TOGGLE_FLASHLIGHT_PARAMETERS_JSON = """
{
  "type": "object",
  "properties": {
    "enabled": {"type": "boolean", "description": "Turn the rear flashlight on or off."}
  },
  "required": ["enabled"]
}
"""

        const val VIBRATE_ALERT_PARAMETERS_JSON = """
{
  "type": "object",
  "properties": {
    "pattern": {"type": "string", "enum": ["gentle", "alert", "urgent"], "default": "alert"},
    "reason": {"type": "string", "default": "", "description": "Brief reason for the vibration."}
  }
}
"""

        /** Returns null if the required boolean is missing or invalid. */
        fun parseToggleFlashlightArguments(arguments: JSONObject): Boolean? =
            arguments.opt("enabled") as? Boolean

        /** Returns null for invalid arguments. Defaults apply only to omitted fields. */
        fun parseVibrateAlertArguments(arguments: JSONObject): VibrationArguments? {
            val pattern = if (arguments.has("pattern")) {
                val value = arguments.opt("pattern") as? String ?: return null
                VibrationPattern.parse(value) ?: return null
            } else {
                VibrationPattern.ALERT
            }
            val reason = if (arguments.has("reason")) {
                arguments.opt("reason") as? String ?: return null
            } else {
                ""
            }
            return VibrationArguments(pattern, reason)
        }

        private fun rearFlashId(manager: CameraManager): String? = manager.cameraIdList.firstOrNull { id ->
            val characteristics = manager.getCameraCharacteristics(id)
            characteristics.get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK &&
                characteristics.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true
        }

        private fun standaloneTorchLookup(context: Context): () -> ((Boolean) -> Unit)? = lookup@{
            val manager = context.getSystemService(CameraManager::class.java) ?: return@lookup null
            val cameraId = rearFlashId(manager) ?: return@lookup null
            return@lookup { enabled -> manager.setTorchMode(cameraId, enabled) }
        }

        @Suppress("DEPRECATION")
        @SuppressLint("MissingPermission")
        private fun vibrationDispatcher(context: Context): (VibrationPattern, String) -> Boolean =
            dispatch@{ pattern, _ ->
                val vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    context.getSystemService(VibratorManager::class.java)?.defaultVibrator
                } else {
                    context.getSystemService(Vibrator::class.java)
                } ?: return@dispatch false
                if (!vibrator.hasVibrator()) return@dispatch false

                val timings = pattern.timingsMs
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    val effect = if (vibrator.hasAmplitudeControl()) {
                        VibrationEffect.createWaveform(timings, pattern.waveformAmplitudes, -1)
                    } else {
                        VibrationEffect.createWaveform(timings, -1)
                    }
                    vibrator.vibrate(effect)
                } else {
                    vibrator.vibrate(timings, -1)
                }
                true
            }
    }
}
