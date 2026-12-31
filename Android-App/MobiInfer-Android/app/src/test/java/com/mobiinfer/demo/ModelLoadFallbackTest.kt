package com.mobiinfer.demo

import com.mobiinfer.demo.capability.CapabilityBackend
import com.mobiinfer.demo.capability.CompatibilityStatus
import com.mobiinfer.demo.capability.CompatibilityVerdict
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.cancel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.TimeoutException

class ModelLoadFallbackTest {
    private val gpu = RuntimeBackend.GPU_VULKAN
    private val cpu = RuntimeBackend.CPU
    private val htp = RuntimeBackend.NPU_HEXAGON
    private val model = AppError.LoadStage.MODEL
    private val prepare = AppError.LoadStage.PREPARE

    private fun plan(vararg admitted: RuntimeBackend) = ModelExecutionCandidates.Plan(
        CompatibilityVerdict(
            CompatibilityStatus.RECOMMENDED, CapabilityBackend.fromWire(admitted.first().name),
            hardBlocked = false, overrideAllowed = false,
        ),
        vulkanAdmitted = gpu in admitted,
        admitted = admitted.toList(),
    )

    private val events = mutableListOf<String>()

    @Test fun nativeUnloadReportsWhetherTheCallerMayRetry() {
        val unload = LlamaEngine::class.java.getDeclaredMethod("unload", java.lang.Boolean.TYPE)
        assertTrue(java.lang.reflect.Modifier.isNative(unload.modifiers))
        assertEquals(java.lang.Boolean.TYPE, unload.returnType)
    }

    private suspend fun load(
        candidates: ModelExecutionCandidates.Plan = plan(gpu, cpu),
        release: () -> Boolean = { true },
        allowed: Boolean = true,
        attempt: ModelLoadFallback.Attempt.() -> Unit,
    ) = ModelLoadFallback.run(
        plan = candidates,
        release = { events += "release"; release() },
        stillAdmitted = { events += "check:$it"; allowed },
        onRetry = { error, next -> events += "${error.failure.stage}->$next" },
    ) {
        events += "$backend:${candidates.nativeLoadCode(backend)}"
        attempt()
    }

    @Test fun failedVulkanLoadReleasesBeforeCpuAndPublishesOnce() = runBlocking {
        val chosen = load {
            if (backend == gpu) throw NativeLoadException(model, 1, "VK_ERROR_DEVICE_LOST")
        }
        events += "ready:$chosen"
        assertEquals(
            listOf("GPU_VULKAN:1", "release", "check:CPU", "MODEL->CPU", "CPU:0", "ready:CPU"),
            events,
        )
    }

    @Test fun htpPrepareCanRetryOnlyOnceEvenWithThreeCandidates() = runBlocking {
        val first = LlamaEngine.HtpLoadException(prepare, 1, "HTP rejected the load")
        val second = NativeLoadException(model, 1, "allocation failed")
        val failed = runCatching {
            load(plan(htp, gpu, cpu)) {
                if (backend == htp) throw first
                throw second
            }
        }.exceptionOrNull()
        assertSame(second, failed)
        assertSame(first, failed!!.suppressed.single())
        assertEquals(listOf("NPU_HEXAGON:2", "release", "check:GPU_VULKAN", "PREPARE->GPU_VULKAN", "GPU_VULKAN:1"), events)
    }

    @Test fun disabledVulkanCannotBeReintroducedByHtpRetry() = runBlocking {
        val chosen = load(plan(htp, cpu)) {
            if (backend == htp) throw NativeLoadException(prepare, 1, "llama_init_from_model returned null")
        }
        assertEquals(cpu, chosen)
        assertEquals(listOf("NPU_HEXAGON:3", "release", "check:CPU", "PREPARE->CPU", "CPU:0"), events)
    }

    @Test fun noFallbackOnSuccessOrIfNoSiblingWasAdmitted() = runBlocking {
        assertEquals(gpu, load { })
        val failure = LlamaEngine.HtpLoadException(model, 1, "HTP only")
        assertSame(failure, runCatching { load(plan(htp)) { throw failure } }.exceptionOrNull())
        assertEquals(listOf("GPU_VULKAN:1", "NPU_HEXAGON:3"), events)
    }

    @Test fun nativeCpuFallbackMustNotBeRepeatedByKotlin() = runBlocking {
        for (failure in listOf(
            NativeLoadException(model, 2, "llama_model_load_from_file returned null"),
            NativeLoadException(prepare, 1, "CPU fallback failed to reload mmproj"),
            NativeLoadException(prepare, 1, "llama_init_from_model returned null"),
            NativeLoadException(prepare, 1, "allocation failed"),
        )) {
            events.clear()
            val result = runCatching {
                load {
                    if (failure.message == "allocation failed") loadedOn = cpu
                    throw failure
                }
            }.exceptionOrNull()
            assertSame(failure, result)
            assertEquals(listOf("GPU_VULKAN:1"), events)
        }
    }

    @Test fun invalidInputVisionTimeoutAndCancellationCannotRetry() = runBlocking {
        for (failure in listOf(
            IllegalArgumentException("Missing GGUF"),
            NativeLoadException(model, 1, "Cannot open model file: out of memory.gguf"),
            NativeLoadException(model, 1, "unsupported quantization"),
            NativeLoadException(model, 1, "unknown failure"),
            NativeLoadException(AppError.LoadStage.VISION, 2, "allocation failed"),
            CancellationException("closed"),
            LlamaEngineRuntimeHelpers.NativeCallTimeoutException("timed out", TimeoutException()),
        )) {
            events.clear()
            assertSame(failure, runCatching { load { throw failure } }.exceptionOrNull())
            assertEquals(listOf("GPU_VULKAN:1"), events)
        }
    }

    @Test fun cancellationDuringCleanupStopsBeforeRetry() = runBlocking {
        val result = runCatching {
            coroutineScope {
                load(release = { cancel(); true }) { throw NativeLoadException(prepare, 1, "allocation failed") }
            }
        }.exceptionOrNull()
        assertTrue(result is CancellationException)
        assertEquals(listOf("GPU_VULKAN:1", "release"), events)
    }

    @Test fun deferredOrUnconfirmedNativeReleaseStopsBeforeReadmission() = runBlocking {
        val failure = NativeLoadException(prepare, 1, "allocation failed")
        val result = runCatching { load(release = { false }) { throw failure } }.exceptionOrNull()
        assertSame(failure, result)
        assertEquals(listOf("GPU_VULKAN:1", "release"), events)
    }

    @Test fun permanentDspQuarantineOverridesRecoverableErrorHints() = runBlocking {
        val failure = LlamaEngine.HtpLoadException(model, 5, "backend unavailable, restart required")
        val result = runCatching { load(plan(htp, cpu)) { throw failure } }.exceptionOrNull()
        assertSame(failure, result)
        assertEquals(listOf("NPU_HEXAGON:3"), events)
    }

    @Test fun failedReleaseAndNewlyQuarantinedCandidatesStopRetry() = runBlocking {
        val failure = NativeLoadException(prepare, 1, "std::bad_alloc")
        val cleanup = IllegalStateException("unload failed")
        assertSame(cleanup, runCatching { load(release = { throw cleanup }) { throw failure } }.exceptionOrNull())
        assertEquals(listOf("GPU_VULKAN:1", "release"), events)
        events.clear()
        assertSame(failure, runCatching { load(allowed = false) { throw failure } }.exceptionOrNull())
        assertEquals(listOf("GPU_VULKAN:1", "release", "check:CPU"), events)
    }
}
