package com.mobiinfer.demo

import android.os.Build
import androidx.annotation.StringRes
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity

/**
 * Coordinates one-time device compatibility notices (legacy Snapdragon NPU
 * limitations, non-Snapdragon NPU fallback notice, and Xiaomi NPU mmap notice)
 * for [MainActivity].
 */
internal class DeviceCompatibilityNoticeController(
    private val activity: AppCompatActivity,
) {
    private var legacySnapdragonNoticeDialog: AlertDialog? = null
    private var nonNpuNoticeDialog: AlertDialog? = null
    private var xiaomiNpuNoticeDialog: AlertDialog? = null

    fun maybeShowNotices() {
        if (!maybeShowLegacySnapdragonNotice() && !maybeShowNonNpuDeviceNotice()) {
            maybeShowXiaomiNpuMmapNotice()
        }
    }

    fun dismiss() {
        xiaomiNpuNoticeDialog?.dismiss()
        xiaomiNpuNoticeDialog = null
        nonNpuNoticeDialog?.dismiss()
        nonNpuNoticeDialog = null
        legacySnapdragonNoticeDialog?.dismiss()
        legacySnapdragonNoticeDialog = null
    }

    private fun maybeShowLegacySnapdragonNotice(): Boolean {
        if (activity.isFinishing || activity.isDestroyed) return false
        if (!ModelPrefsStore.shouldShowLegacySnapdragonNotice(activity)) return false
        val chip = ModelPrefsStore.detectLegacySnapdragonChip() ?: return false
        if (legacySnapdragonNoticeDialog?.isShowing == true) return true
        val chipLabel = activity.getString(legacySnapdragonChipNameRes(chip))
        val deviceModel = Build.MODEL.orEmpty().trim()
        val deviceLabel = if (deviceModel.isNotEmpty()) {
            activity.getString(R.string.legacy_snapdragon_device_with_model, deviceModel, chipLabel)
        } else {
            chipLabel
        }
        val dialog = AlertDialog.Builder(activity)
            .setTitle(R.string.legacy_snapdragon_notice_title)
            .setMessage(activity.getString(R.string.legacy_snapdragon_notice_message, deviceLabel))
            .setPositiveButton(R.string.legacy_snapdragon_notice_ok) { _, _ ->
                ModelPrefsStore.markLegacySnapdragonNoticeShown(activity)
            }
            .setOnCancelListener {
                ModelPrefsStore.markLegacySnapdragonNoticeShown(activity)
            }
            .setOnDismissListener {
                legacySnapdragonNoticeDialog = null
                if (!activity.isFinishing && !activity.isDestroyed) {
                    maybeShowXiaomiNpuMmapNotice()
                }
            }
            .create()
        legacySnapdragonNoticeDialog = dialog
        dialog.show()
        return true
    }

    private fun maybeShowNonNpuDeviceNotice(): Boolean {
        if (activity.isFinishing || activity.isDestroyed) return false
        if (!ModelPrefsStore.shouldShowNonNpuDeviceNotice(activity)) return false
        if (nonNpuNoticeDialog?.isShowing == true) return true
        val socLabel = ModelPrefsStore.currentSocModel().trim()
        val deviceModel = Build.MODEL.orEmpty().trim()
        val deviceLabel = when {
            deviceModel.isNotEmpty() && socLabel.isNotEmpty() ->
                activity.getString(R.string.legacy_snapdragon_device_with_model, deviceModel, socLabel)
            socLabel.isNotEmpty() -> socLabel
            deviceModel.isNotEmpty() -> deviceModel
            else -> Build.HARDWARE.orEmpty().trim().ifEmpty { "Unknown" }
        }
        val dialog = AlertDialog.Builder(activity)
            .setTitle(R.string.non_npu_device_notice_title)
            .setMessage(activity.getString(R.string.non_npu_device_notice_message, deviceLabel))
            .setPositiveButton(R.string.non_npu_device_notice_ok) { _, _ ->
                ModelPrefsStore.markNonNpuDeviceNoticeShown(activity)
            }
            .setOnCancelListener {
                ModelPrefsStore.markNonNpuDeviceNoticeShown(activity)
            }
            .setOnDismissListener {
                nonNpuNoticeDialog = null
            }
            .create()
        nonNpuNoticeDialog = dialog
        dialog.show()
        return true
    }

    private fun maybeShowXiaomiNpuMmapNotice() {
        if (activity.isFinishing || activity.isDestroyed) return
        if (LlamaEngine.isBackendProbed() && !LlamaEngine.getActiveBackend().isHexagonNpu) return
        if (!ModelPrefsStore.shouldShowXiaomiNpuMmapNotice(activity)) return
        if (xiaomiNpuNoticeDialog?.isShowing == true) return
        val dialog = AlertDialog.Builder(activity)
            .setTitle(R.string.xiaomi_npu_mmap_notice_title)
            .setMessage(R.string.xiaomi_npu_mmap_notice_message)
            .setPositiveButton(R.string.xiaomi_npu_mmap_notice_ok) { _, _ ->
                ModelPrefsStore.markXiaomiNpuMmapNoticeShown(activity)
            }
            .setOnCancelListener {
                ModelPrefsStore.markXiaomiNpuMmapNoticeShown(activity)
            }
            .setOnDismissListener {
                xiaomiNpuNoticeDialog = null
            }
            .create()
        xiaomiNpuNoticeDialog = dialog
        dialog.show()
    }

    companion object {
        @StringRes
        internal fun legacySnapdragonChipNameRes(chip: ModelPrefsStore.LegacySnapdragonChip): Int =
            when (chip) {
                ModelPrefsStore.LegacySnapdragonChip.SD_8_GEN_1 -> R.string.legacy_snapdragon_chip_8_gen_1
                ModelPrefsStore.LegacySnapdragonChip.SD_8_PLUS_GEN_1 -> R.string.legacy_snapdragon_chip_8_plus_gen_1
                ModelPrefsStore.LegacySnapdragonChip.SD_8_GEN_2 -> R.string.legacy_snapdragon_chip_8_gen_2
                ModelPrefsStore.LegacySnapdragonChip.SD_8S_GEN_3 -> R.string.legacy_snapdragon_chip_8s_gen_3
                ModelPrefsStore.LegacySnapdragonChip.SD_8_GEN_3 -> R.string.legacy_snapdragon_chip_8_gen_3
            }
    }
}
