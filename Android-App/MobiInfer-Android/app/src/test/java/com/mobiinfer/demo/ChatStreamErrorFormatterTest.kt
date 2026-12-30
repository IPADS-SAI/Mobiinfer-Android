package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ChatStreamErrorFormatterTest {
    @Test
    fun hexagonFilenameInGenericPrepareFailureDoesNotMapToHtpInitError() {
        val error = NativeLoadException(
            AppError.LoadStage.PREPARE,
            1,
            "Failed to prepare resources (code: 1): [soc=SM8750, arch=v79, htp=2] " +
                "server_context::load_model failed (model=minicpm-o55-les-hexagon.gguf, " +
                "budget=10240MB, cache=24, vision=HTP, dspark=1, attempts=1, elapsed=2.1s)",
        )
        assertNull(ChatStreamErrorFormatter.classifyFailureDetailRes(error))
    }

    @Test
    fun missingHexagonModelFileMapsToMissingFile() {
        val error = IllegalArgumentException(
            "File not found: /data/user/0/com.mobiinfer.demo/files/models/" +
                "minicpm-o-5_5-iq4-nl/models/minicpm-o55-les-hexagon.gguf",
        )
        assertEquals(
            R.string.error_inference_missing_file,
            ChatStreamErrorFormatter.classifyFailureDetailRes(error),
        )
    }

    @Test
    fun allocationFailureWithHexagonContextMapsToRamError() {
        val error = NativeLoadException(
            AppError.LoadStage.PREPARE,
            1,
            "Failed to prepare resources (code: 1): [soc=SM8750, arch=v79, htp=2] " +
                "server_context::load_model failed (model=minicpm-o55-les-hexagon.gguf, budget=10240MB) | " +
                "ggml-hex: HTP0 failed to allocate device buffer context: out of memory",
        )
        assertEquals(
            R.string.error_inference_ram,
            ChatStreamErrorFormatter.classifyFailureDetailRes(error),
        )
    }

    @Test
    fun linkageErrorMentioningHexagonLibraryMapsToNativeLibIncompatible() {
        val error = UnsatisfiedLinkError("dlopen failed: library \"libggml-hexagon.so\" not found")
        assertEquals(
            R.string.error_native_lib_incompatible,
            ChatStreamErrorFormatter.classifyFailureDetailRes(error),
        )
    }

    @Test
    fun genuineHtpAndHexagonBackendFailuresMapToHtpInitError() {
        val cases = listOf(
            LlamaEngine.HtpLoadException(
                AppError.LoadStage.MODEL,
                1,
                "Failed to load model (code: 1): ggml-hex: failed to open session (0x80000406)",
            ),
            NativeLoadException(
                AppError.LoadStage.MODEL,
                3,
                "Failed to load model (code: 3): [soc=SM8750, arch=unavailable, htp=0] " +
                    "Hexagon backend did not expose HTP0",
            ),
            RuntimeException("FastRPC transport error: 0x80000406"),
            RuntimeException("ggml-hex: buffer mapping failed : domain_id 3 error 0x80000406"),
            RuntimeException("Hexagon DSP permanently quarantined 128.0 MiB"),
        )
        for (error in cases) {
            assertEquals(
                R.string.error_inference_htp,
                ChatStreamErrorFormatter.classifyFailureDetailRes(error),
            )
        }
    }
}
