package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class NativeExitTraceTest {
    private fun varint(n: Int): ByteArray =
        if (n < 128) byteArrayOf(n.toByte()) else byteArrayOf((n or 128).toByte()) + varint(n ushr 7)

    private fun number(field: Int, n: Int) = varint(field * 8) + varint(n)
    private fun bytes(field: Int, payload: ByteArray) = varint(field * 8 + 2) + varint(payload.size) + payload
    private fun text(field: Int, s: String) = bytes(field, s.toByteArray())
    private fun thread(tid: Int, frames: ByteArray) =
        bytes(16, bytes(2, text(2, "private thread") + frames) + number(1, tid))

    private fun read(payload: ByteArray) = NativeExitTrace.read(payload.inputStream())

    @Test
    fun selectsCrashingThreadPast64KiBAndDropsPrivateFields() {
        val frame = number(1, 0x12345) + text(4, "__kmp_aux_affinity_initialize") +
            text(6, "/data/app/private/libomp.so") + text(8, "1234abcd")
        val trace = thread(1, bytes(4, text(6, "libwrong.so")) + bytes(5, ByteArray(70000))) +
            thread(42, bytes(4, frame) + bytes(4, text(4, "private") + text(6, "/sdcard/libprivate.so"))) +
            number(6, 42) + text(14, "private abort message") + text(18, "private log")
        val result = read(trace)
        assertTrue(result.startsWith("native: OpenMP affinity"))
        assertTrue(result.contains("pc 12345 libomp.so __kmp_aux_affinity_initialize build_id=1234abcd"))
        assertFalse(result.contains("private"))
        assertFalse(result.contains("libwrong"))
    }

    @Test
    fun strippedRuntimeFramePrecedesUnrelatedSchedulerSymbol() {
        val frames = bytes(4, text(6, "libc.so")) +
            bytes(4, number(1, 0x123) + text(6, "libomp.so")) +
            bytes(4, text(4, "ggml_backend_sched_graph_compute_async") + text(6, "libggml-base.so"))
        assertEquals("native: libomp.so+0x123", read(number(6, 7) + thread(7, frames)).lines().first())
    }

    @Test
    fun extractsOnlyKnownAbortCodesAndBoundsFrames() {
        val frames = (1..45).fold(ByteArray(0)) { data, i -> data + bytes(4, number(1, i)) }
        val payload = number(6, 3) + thread(3, frames)
        val result = read(payload + text(14, "private dspqueue_read failed: 0x0000002e private"))
        assertEquals("native: dspqueue_read 0x0000002e", result.lines().first())
        assertEquals(33, result.lines().size)
        assertTrue(read(payload + text(14, "dsp-error INVAL-PARAMS")).startsWith("native: INVAL-PARAMS"))
    }

    @Test
    fun preservesKnownErrorBeforeTruncatedThread() {
        val head = number(6, 42) + text(14, "private INVAL-PARAMS")
        for (tail in listOf(byteArrayOf(9), byteArrayOf(13), byteArrayOf(10, 42))) {
            assertEquals("native: INVAL-PARAMS (incomplete) (no crashing-thread frames)", read(head + tail))
        }
    }

    @Test
    fun malformedInputNeverFallsBackToRawBytes() {
        for (bad in listOf(byteArrayOf(), byteArrayOf(0x32, 0x7f), ByteArray(20) { -1 }, "private".toByteArray())) {
            assertTrue(read(bad).startsWith("native trace"))
        }
    }

    @Test
    fun allowsImagegenAndStableDiffusionLibrariesWhileScrubbingUnknown() {
        val frames = bytes(4, text(6, "/system/lib64/libc.so")) +
            bytes(4, number(1, 0x2468) + text(6, "/data/app/pkg/lib/arm64/libimagegen.so")) +
            bytes(4, number(1, 0x1357) + text(6, "/data/app/pkg/lib/arm64/libstable-diffusion.so")) +
            bytes(4, number(1, 0x9999) + text(6, "/data/local/tmp/libsecret.so"))
        val result = read(number(6, 9) + thread(9, frames))
        assertEquals("native: libimagegen.so+0x2468", result.lines().first())
        assertTrue(result.contains("#1 pc 2468 libimagegen.so"))
        assertTrue(result.contains("#2 pc 1357 libstable-diffusion.so"))
        assertTrue(result.contains("#3 pc 9999 unknown"))
        assertFalse(result.contains("libsecret"))
    }

    @Test
    fun extractsAllowlistedUncaughtVulkanAndStdExceptionsWithoutLeakingPrivateText() {
        val frames = bytes(4, number(1, 0xffce8) + text(4, "abort_message") + text(6, "/data/app/libggml-base.so")) +
            bytes(4, number(1, 0x1234) + text(4, "ggml_backend_vk_graph_compute") + text(6, "/data/app/libggml-vulkan.so"))
        val base = number(6, 11) + thread(11, frames)

        val deviceLost = read(
            base + text(14, "terminating due to uncaught exception of type vk::DeviceLostError: vk::Queue::submit: ErrorDeviceLost secret_prompt")
        )
        assertEquals(
            "native: uncaught vk::DeviceLostError (vk::Queue::submit / ErrorDeviceLost)",
            deviceLost.lines().first()
        )
        assertFalse(deviceLost.contains("secret_prompt"))
        assertTrue(deviceLost.contains("libggml-vulkan.so ggml_backend_vk_graph_compute"))

        val oom = read(
            base + text(14, "terminating with uncaught exception of type vk::OutOfDeviceMemoryError: Requested buffer size exceeds device buffer size limit")
        )
        assertEquals(
            "native: uncaught vk::OutOfDeviceMemoryError (Requested buffer size exceeds device buffer size limit)",
            oom.lines().first()
        )

        val ndkStd = read(
            base + text(14, "terminating due to uncaught exception of type std::__ndk1::system_error: VK_ERROR_OUT_OF_POOL_MEMORY /sdcard/user_chat.txt")
        )
        assertEquals(
            "native: uncaught std::system_error (VK_ERROR_OUT_OF_POOL_MEMORY)",
            ndkStd.lines().first()
        )
        assertFalse(ndkStd.contains("user_chat"))

        val shmem = read(
            base + text(14, "terminating due to uncaught exception of type std::runtime_error: Shared memory size too small for matrix multiplication.")
        )
        assertEquals(
            "native: uncaught std::runtime_error (Shared memory size too small)",
            shmem.lines().first()
        )

        val allowlistedTypeWithPrivateMsg = read(
            base + text(14, "terminating due to uncaught exception of type std::runtime_error: private user message 12345")
        )
        assertEquals("native: uncaught std::runtime_error", allowlistedTypeWithPrivateMsg.lines().first())
        assertFalse(allowlistedTypeWithPrivateMsg.contains("private"))
        assertFalse(allowlistedTypeWithPrivateMsg.contains("12345"))

        val unlisted = read(
            base + text(14, "terminating due to uncaught exception of type secret_ns::MyCustomError: user password xyz")
        )
        assertEquals("native: uncaught unlisted", unlisted.lines().first())
        assertFalse(unlisted.contains("secret_ns"))
        assertFalse(unlisted.contains("MyCustomError"))
        assertFalse(unlisted.contains("password"))

        val foreign = read(base + text(14, "terminating due to uncaught foreign exception"))
        assertEquals("native: uncaught foreign exception", foreign.lines().first())
    }

    @Test
    fun skipsAbortMessageFrameForSiteAndPreservesUncaughtExceptionOnTruncation() {
        val frames = bytes(4, number(1, 0xffce8) + text(4, "abort_message") + text(6, "/data/app/libggml-base.so")) +
            bytes(4, number(1, 0x4567) + text(4, "ggml_backend_vk_synchronize") + text(6, "/data/app/libggml-vulkan.so"))
        val noAbortText = read(number(6, 5) + thread(5, frames))
        assertEquals("native: libggml-vulkan.so+ggml_backend_vk_synchronize", noAbortText.lines().first())

        val truncated = number(6, 5) +
            text(14, "terminating due to uncaught exception of type vk::DeviceLostError: ErrorDeviceLost") +
            byteArrayOf(10, 42)
        assertEquals(
            "native: uncaught vk::DeviceLostError (ErrorDeviceLost) (incomplete) (no crashing-thread frames)",
            read(truncated)
        )
    }
}
