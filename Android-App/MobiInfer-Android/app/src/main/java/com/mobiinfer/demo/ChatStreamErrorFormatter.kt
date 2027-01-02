package com.mobiinfer.demo

import android.content.Context
import android.content.Intent
import android.widget.Toast
import androidx.annotation.StringRes
import androidx.appcompat.app.AlertDialog

/**
 * Pure classification and Android string formatting for chat streaming errors,
 * context/output truncation notices, model load failures, and missing-file
 * download prompts extracted from [MainActivity].
 */
internal object ChatStreamErrorFormatter {

    sealed class StreamErrorKind {
        data class DualStackBusy(val imageApiBusy: Boolean) : StreamErrorKind()
        data class MoePrefillMemoryLimit(
            val availableMiB: Int,
            val reserveMiB: Int,
            val chunkMiB: Int,
            val layer: Int,
            val group: Int,
            val requiredSlots: Int,
        ) : StreamErrorKind()
        data class MoePrefillAllocation(
            val layer: Int,
            val group: Int,
            val requiredSlots: Int,
        ) : StreamErrorKind()
        data class ContextOverflow(
            val promptTokens: Int,
            val effectiveLimit: Int,
        ) : StreamErrorKind()
        data class Generic(val rawMessage: String?) : StreamErrorKind()
    }

    sealed class TruncationDisplay {
        data object None : TruncationDisplay()
        data class ContextLimitWithUsage(val usedTokens: Int, val contextLimit: Int) : TruncationDisplay()
        data class ContextLimitWithLimit(val contextLimit: Int) : TruncationDisplay()
        data object ContextLimitGeneric : TruncationDisplay()
        data object OutputTokenLimit : TruncationDisplay()
    }

    fun classifyStreamError(
        error: Throwable,
        imageApiBusy: Boolean,
        loadedContextSize: Int?,
    ): StreamErrorKind {
        if (error is DualStackBusyException) {
            return StreamErrorKind.DualStackBusy(imageApiBusy = imageApiBusy)
        }
        ServerFirstChatBridge.parsePrefillAllocationError(error)?.let { alloc ->
            val avail = alloc.availableMiB
            val reserve = alloc.reserveMiB
            val chunk = alloc.chunkMiB
            return if (avail != null && reserve != null && chunk != null) {
                StreamErrorKind.MoePrefillMemoryLimit(
                    availableMiB = avail,
                    reserveMiB = reserve,
                    chunkMiB = chunk,
                    layer = alloc.layer,
                    group = alloc.group,
                    requiredSlots = alloc.requiredSlots,
                )
            } else {
                StreamErrorKind.MoePrefillAllocation(
                    layer = alloc.layer,
                    group = alloc.group,
                    requiredSlots = alloc.requiredSlots,
                )
            }
        }
        if (ServerFirstChatBridge.isContextOverflowError(error)) {
            val details = ServerFirstChatBridge.parseContextOverflowDetails(error)
            val promptTokens = details?.promptTokens ?: 0
            val effectiveLimit = details?.contextLimit?.takeIf { it > 0 }
                ?: loadedContextSize?.takeIf { it > 0 }
                ?: 0
            return StreamErrorKind.ContextOverflow(
                promptTokens = promptTokens,
                effectiveLimit = effectiveLimit,
            )
        }
        return StreamErrorKind.Generic(error.message?.takeIf { it.isNotBlank() })
    }

    fun classifyTruncation(info: ContextTruncationInfo): TruncationDisplay = when (info.reason) {
        TruncationReason.NONE -> TruncationDisplay.None
        TruncationReason.OUTPUT_TOKEN_LIMIT -> TruncationDisplay.OutputTokenLimit
        TruncationReason.CONTEXT_LIMIT -> when {
            info.contextLimit > 0 && info.usedTokens > 0 ->
                TruncationDisplay.ContextLimitWithUsage(info.usedTokens, info.contextLimit)
            info.contextLimit > 0 ->
                TruncationDisplay.ContextLimitWithLimit(info.contextLimit)
            else -> TruncationDisplay.ContextLimitGeneric
        }
    }

    @StringRes
    fun missingModelPromptMessageRes(ggufMissing: Boolean, mmprojMissing: Boolean): Int = when {
        ggufMissing && mmprojMissing -> R.string.download_prompt_all_missing
        mmprojMissing -> R.string.download_prompt_mmproj_missing
        else -> R.string.download_prompt_incomplete
    }

    fun formatStreamErrorMessage(
        context: Context,
        error: Throwable,
        loadedContextSize: Int?,
        imageApiBusy: Boolean = ImageLocalApiController.isBusy,
    ): String = when (val kind = classifyStreamError(error, imageApiBusy, loadedContextSize)) {
        is StreamErrorKind.DualStackBusy -> context.getString(
            if (kind.imageApiBusy) R.string.image_api_busy_interactive_conflict
            else R.string.chat_image_busy_conflict
        )
        is StreamErrorKind.MoePrefillMemoryLimit -> context.getString(
            R.string.moe_prefill_memory_limit,
            kind.availableMiB,
            kind.reserveMiB,
            kind.chunkMiB,
            kind.layer,
            kind.group,
            kind.requiredSlots,
        )
        is StreamErrorKind.MoePrefillAllocation -> context.getString(
            R.string.moe_prefill_allocation_error,
            kind.layer,
            kind.group,
            kind.requiredSlots,
        )
        is StreamErrorKind.ContextOverflow -> when {
            kind.promptTokens > 0 && kind.effectiveLimit > 0 -> context.getString(
                R.string.context_overflow_prompt_with_usage,
                kind.promptTokens,
                kind.effectiveLimit,
            )
            kind.effectiveLimit > 0 -> context.getString(
                R.string.context_overflow_prompt_with_limit,
                kind.effectiveLimit,
            )
            else -> context.getString(R.string.context_overflow_prompt)
        }
        is StreamErrorKind.Generic ->
            kind.rawMessage ?: context.getString(android.R.string.dialog_alert_title)
    }

    /**
     * Returns `(bubbleStatus, toastNotice)` for a completed generation's
     * [ContextTruncationInfo]. Context limit notices appear both on the bubble
     * and as a toast; output token limit notices appear only as a toast.
     */
    fun formatTruncationNotices(
        context: Context,
        info: ContextTruncationInfo,
    ): Pair<String?, String?> = when (val display = classifyTruncation(info)) {
        TruncationDisplay.None -> null to null
        is TruncationDisplay.ContextLimitWithUsage -> {
            val msg = context.getString(
                R.string.context_limit_reached_with_usage,
                display.usedTokens,
                display.contextLimit,
            )
            msg to msg
        }
        is TruncationDisplay.ContextLimitWithLimit -> {
            val msg = context.getString(
                R.string.context_limit_reached_with_limit,
                display.contextLimit,
            )
            msg to msg
        }
        TruncationDisplay.ContextLimitGeneric -> {
            val msg = context.getString(R.string.context_limit_reached)
            msg to msg
        }
        TruncationDisplay.OutputTokenLimit ->
            null to context.getString(R.string.output_limit_reached)
    }

    fun showChatModelLoadError(context: Context, error: Exception) {
        if (error is ModelActivationException) {
            Toast.makeText(context, error.message, Toast.LENGTH_LONG).show()
            return
        }
        HexagonQuarantineGate.resolveBlockedException(error)?.let { blocked ->
            val detail = context.getString(R.string.toast_model_load_failed, blocked.formatDetail())
            AlertDialog.Builder(context)
                .setTitle(R.string.capability_badge_restart_required)
                .setMessage(detail)
                .setPositiveButton(android.R.string.ok, null)
                .show()
            return
        }
        if (error is DualStackBusyException) {
            val msg = if (ImageLocalApiController.isBusy) {
                context.getString(R.string.image_api_busy_interactive_conflict)
            } else {
                context.getString(R.string.chat_image_busy_conflict)
            }
            Toast.makeText(context, msg, Toast.LENGTH_LONG).show()
            return
        }
        val reason = formatFailureDetail(context, error, R.string.error_model_load_generic)
        val detail = context.getString(R.string.toast_model_load_failed, reason)
        if (error is LlamaEngine.HtpLoadException) {
            AlertDialog.Builder(context)
                .setTitle(R.string.htp_load_rejected_title)
                .setMessage(context.getString(R.string.htp_load_rejected_message, detail))
                .setPositiveButton(android.R.string.ok, null)
                .show()
        } else {
            Toast.makeText(context, detail, Toast.LENGTH_LONG).show()
        }
    }

    @StringRes
    internal fun classifyFailureDetailRes(error: Throwable): Int? {
        val causes = generateSequence(error) { it.cause }.take(8).toList()
        val detail = causes.joinToString(" ") { it.message.orEmpty() }.lowercase()
        return when {
            causes.any { it is LlamaEngine.HtpLoadException } -> R.string.error_inference_htp
            causes.any { it is LinkageError } -> R.string.error_native_lib_incompatible
            causes.any { it is OutOfMemoryError } ||
                "out of memory" in detail || "enomem" in detail ||
                "insufficient ram" in detail || "insufficient memory" in detail ||
                "cannot allocate memory" in detail || "failed to allocate" in detail ->
                R.string.error_inference_ram
            causes.any { it is java.io.FileNotFoundException } ||
                "no such file" in detail || "file not found" in detail ||
                "model files are missing" in detail || "missing model file" in detail ->
                R.string.error_inference_missing_file
            "stop the local api" in detail -> R.string.omni_vc_connect_local_api
            "microphone recording" in detail || causes.any { it is SecurityException } ->
                R.string.omni_vc_connect_mic
            "htp0" in detail || "htp error" in detail || "fastrpc" in detail ||
                "ggml-hex" in detail ||
                "hexagon backend" in detail || "hexagon dsp" in detail ||
                "hexagon npu" in detail || "hexagon htp" in detail ->
                R.string.error_inference_htp
            else -> null
        }
    }

    fun formatFailureDetail(context: Context, error: Throwable, @StringRes fallbackRes: Int): String {
        if (error is ModelActivationException && !error.message.isNullOrBlank()) {
            return error.message.orEmpty()
        }
        if (error is DualStackBusyException) {
            return context.getString(
                if (ImageLocalApiController.isBusy) R.string.image_api_busy_interactive_conflict
                else R.string.chat_image_busy_conflict,
            )
        }
        if (error is OmniVoiceSession.OmniInitException && error.underBorrowHeadroom) {
            return context.getString(R.string.error_inference_ram_available, error.availableMiB)
        }
        val res = classifyFailureDetailRes(error)
        return if (res != null) context.getString(res) else {
            // Structured native errors already carry a stable load stage and error code.
            // Map unstructured diagnostics above to avoid displaying paths or request data.
            AppErrorFormatter.formatThrowable(context, error, fallbackRes)
        }
    }

    fun showMissingModelDownloadPrompt(
        context: Context,
        ggufMissing: Boolean,
        mmprojMissing: Boolean,
    ) {
        AlertDialog.Builder(context)
            .setTitle(R.string.download_prompt_title)
            .setMessage(context.getString(missingModelPromptMessageRes(ggufMissing, mmprojMissing)))
            .setCancelable(false)
            .setPositiveButton(R.string.go_download) { _, _ ->
                context.startActivity(Intent(context, ModelManagerActivity::class.java))
            }
            .setNegativeButton(R.string.later) { _, _ ->
                Toast.makeText(context, R.string.download_prompt_hint, Toast.LENGTH_LONG).show()
            }
            .show()
    }
}
