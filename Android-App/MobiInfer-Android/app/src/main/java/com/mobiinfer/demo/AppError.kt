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

object AppErrorFormatter {
    @StringRes
    fun messageRes(error: AppError): Int = when (error) {
        AppError.DownloadLockedByOtherProcess -> R.string.error_download_locked_other_process
        AppError.NativeLibraryIncompatible -> R.string.error_native_lib_incompatible
        AppError.NativeCallTimedOut -> R.string.error_native_call_timed_out
        is AppError.ImageEngineInitFailed -> R.string.image_load_failed
        is AppError.ImageGenerationFailed -> R.string.image_generate_failed
        AppError.ImageGenerationCancelled -> R.string.error_image_generation_cancelled
    }

    fun format(context: Context, error: AppError, includeDetail: Boolean = false): String {
        val base = context.getString(messageRes(error))
        val detail = error.technicalDetail?.trim().orEmpty()
        return if (includeDetail && detail.isNotEmpty() && detail != base) "$base ($detail)" else base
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
