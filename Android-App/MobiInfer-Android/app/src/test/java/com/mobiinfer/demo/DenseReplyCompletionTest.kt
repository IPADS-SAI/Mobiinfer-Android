package com.mobiinfer.demo

import com.mobiinfer.demo.diagnostics.ExecutionPath
import com.mobiinfer.demo.diagnostics.RequestDiagnosticsFormatter
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DenseReplyCompletionTest {
    private fun completed(
        json: String?,
        path: ExecutionPath = ExecutionPath.DENSE_JNI,
        truncated: Boolean = false,
    ) = ReplyCompletion().apply {
        recordNative(path, RequestDiagnosticsFormatter.parseNativeDiagnosticsJson(json), truncated)
    }.confirmed

    @Test fun explicitlyDecodedEogConfirmsDirectReply() {
        assertTrue(completed("""{"dense_eog":true,"predicted_tokens":3}"""))
    }

    @Test fun nullEofCountersAndUnconfirmedNativeStopsStayIncomplete() {
        for (json in listOf(null, "", "{}", "not-json", """{"predicted_tokens":50}""",
                            """{"dense_eog":false}""", """{"dense_eog":"true"}""", """{"dense_eog":1}""")) {
            assertFalse(completed(json))
        }
    }

    @Test fun nativeEogCannotOverrideTruncation() {
        assertFalse(completed("""{"dense_eog":true}""", truncated = true))
        assertFalse(completed("""{"dense_eog":true,"kv_overflow":"context_limit_truncated"}"""))
    }

    @Test fun serverAndOtherPathsCannotUseTheDenseSignal() {
        for (path in listOf(ExecutionPath.SERVER_FIRST, ExecutionPath.LEGACY_MOE_JNI, ExecutionPath.UNKNOWN)) {
            assertFalse(completed("""{"dense_eog":true}""", path))
        }
    }
}
