package com.mobiinfer.demo

import android.content.Context
import androidx.annotation.StringRes

/**
 * Structured domain error boundary between native/engine layers and the UI.
 *
 * Engine and JNI layers stay language-agnostic and log English [technicalDetail]
 * strings for diagnostics, while the UI resolves [AppError] into localized copy
 * via [AppErrorFormatter].
 */
sealed class AppError(val technicalDetail: String? = null) {
    data object DownloadLockedByOtherProcess : AppError("download locked by another process")
    data object DownloadOutOfSpace : AppError("out of storage space")
    data class DownloadFailed(val detail: String? = null) : AppError(detail)
    enum class LoadStage { MODEL, VISION, PREPARE }
    data class NativeLoadFailed(val stage: LoadStage, val code: Int) : AppError()
    data object NativeLibraryIncompatible : AppError("native inference library incompatible")
    data object NativeCallTimedOut : AppError("native call timed out")
    data class ImageEngineInitFailed(val detail: String? = null) : AppError(detail)
    data class ImageGenerationFailed(val detail: String? = null) : AppError(detail)
    data object ImageGenerationCancelled : AppError("cancelled")
}

/**
 * Exception carrying a typed [AppError] across suspend/engine boundaries without
 * leaking hardcoded UI prose into lower layers.
 */
class AppErrorException(
    val error: AppError,
    cause: Throwable? = null,
) : RuntimeException(error.technicalDetail ?: error::class.simpleName, cause)

// Keep the native message for engine diagnostics. Only the stage and code enter localized UI.
internal open class NativeLoadException(
    stage: AppError.LoadStage,
    code: Int,
    message: String,
) : RuntimeException(message) {
    val failure = AppError.NativeLoadFailed(stage, code)
}

object AppErrorFormatter {
    @StringRes
    fun messageRes(error: AppError): Int = when (error) {
        AppError.DownloadLockedByOtherProcess -> R.string.error_download_locked_other_process
        AppError.DownloadOutOfSpace -> R.string.download_failed_out_of_space
        is AppError.DownloadFailed -> R.string.download_failed_generic
        is AppError.NativeLoadFailed -> when (error.stage) {
            AppError.LoadStage.MODEL -> R.string.error_native_load_model
            AppError.LoadStage.VISION -> R.string.error_native_load_vision
            AppError.LoadStage.PREPARE -> R.string.error_native_prepare
        }
        AppError.NativeLibraryIncompatible -> R.string.error_native_lib_incompatible
        AppError.NativeCallTimedOut -> R.string.error_native_call_timed_out
        is AppError.ImageEngineInitFailed -> R.string.image_load_failed
        is AppError.ImageGenerationFailed -> R.string.image_generate_failed
        AppError.ImageGenerationCancelled -> R.string.error_image_generation_cancelled
    }

    fun format(context: Context, error: AppError, includeDetail: Boolean = false): String {
        if (error is AppError.NativeLoadFailed) return context.getString(messageRes(error), error.code)
        val base = context.getString(messageRes(error))
        val detail = error.technicalDetail?.trim().orEmpty()
        return if (includeDetail && detail.isNotEmpty() && detail != base) "$base ($detail)" else base
    }

    /**
     * Formats a download failure for Activity toasts and notifications using
     * the caller's live localized [context], avoiding duplicated
     * `"Download failed: Download failed"` phrasing.
     */
    fun formatDownloadFailure(
        context: Context,
        error: AppError?,
        fallbackMessage: String? = null,
    ): String {
        val generic = context.getString(R.string.download_failed_generic)
        if (error != null) {
            return when (error) {
                // Keep unclassified exception details in logs rather than leaking
                // raw URLs, HTTP diagnostics, or stale-locale strings into UI toasts.
                is AppError.DownloadFailed -> generic
                else -> context.getString(R.string.download_failed, format(context, error))
            }
        }
        val raw = fallbackMessage?.trim().orEmpty()
        return if (raw.isEmpty() || raw == generic) {
            generic
        } else {
            context.getString(R.string.download_failed, raw)
        }
    }

    fun formatThrowable(
        context: Context,
        throwable: Throwable?,
        @StringRes fallbackRes: Int,
        includeDetail: Boolean = false,
    ): String {
        val appError = findAppError(throwable)
        if (appError != null) {
            return format(context, appError, includeDetail = includeDetail)
        }
        val msg = throwable?.message?.trim().orEmpty()
        return if (includeDetail && msg.isNotEmpty()) msg else context.getString(fallbackRes)
    }

    internal fun findAppError(throwable: Throwable?): AppError? {
        var curr = throwable
        var depth = 0
        while (curr != null && depth++ < 8) {
            if (curr is AppErrorException) return curr.error
            if (curr is NativeLoadException) return curr.failure
            curr = curr.cause
        }
        return null
    }

    /**
     * Classifies a raw native imagegen error string into a typed [AppError]
     * while preserving the raw string as [AppError.technicalDetail] for logs
     * and the "Copy error" diagnostic action.
     *
     * Cancellation is matched strictly against the exact native sentinel
     * (`"cancelled"`) and never during engine initialization so init diagnostics
     * mentioning "cancel" are not misclassified.
     */
    fun classifyImageGenError(rawError: String?, isInit: Boolean): AppError {
        val trimmed = rawError?.trim()?.takeIf { it.isNotEmpty() }
        if (!isInit && trimmed != null && trimmed.equals("cancelled", ignoreCase = true)) {
            return AppError.ImageGenerationCancelled
        }
        return if (isInit) {
            AppError.ImageEngineInitFailed(trimmed)
        } else {
            AppError.ImageGenerationFailed(trimmed)
        }
    }
}
