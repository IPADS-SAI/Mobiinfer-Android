package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class NativeLoadErrorTest {
    @Test
    fun preserveOnlyTypedStageAndCodeAcrossWrappedFailures() {
        for ((stage, resource) in mapOf(
            AppError.LoadStage.MODEL to R.string.error_native_load_model,
            AppError.LoadStage.VISION to R.string.error_native_load_vision,
            AppError.LoadStage.PREPARE to R.string.error_native_prepare,
        )) {
            val original = NativeLoadException(stage, -7, "private-path (code: 99)")
            val failure = AppErrorFormatter.findAppError(IllegalStateException(original))
            assertEquals(AppError.NativeLoadFailed(stage, -7), failure)
            assertNull(failure?.technicalDetail)
            assertEquals(resource, AppErrorFormatter.messageRes(requireNotNull(failure)))
        }
        assertNull(AppErrorFormatter.findAppError(RuntimeException("untrusted (code: 99)")))
    }
}
