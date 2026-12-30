package com.mobiinfer.demo

import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive

/** One extra admitted backend, entirely inside the load transaction, before any chat replay. */
internal object ModelLoadFallback {
    suspend fun run(
        plan: ModelExecutionCandidates.Plan,
        release: () -> Boolean,
        stillAdmitted: (RuntimeBackend) -> Boolean,
        onRetry: (NativeLoadException, RuntimeBackend) -> Unit,
        attempt: Attempt.() -> Unit,
    ): RuntimeBackend {
        val first = Attempt(plan.admitted.first(), plan.admitted.size > 1)
        currentCoroutineContext().ensureActive()
        try {
            first.attempt()
            currentCoroutineContext().ensureActive()
            return first.backend
        } catch (error: NativeLoadException) {
            // Cancellation, native timeouts and preflight failures never enter this handler.
            currentCoroutineContext().ensureActive()
            val next = plan.admitted.getOrNull(1) ?: throw error
            if (!first.canRecover(error)) throw error
            val released = release()
            currentCoroutineContext().ensureActive()
            if (!released || !stillAdmitted(next)) throw error
            onRetry(error, next)
            currentCoroutineContext().ensureActive()
            try {
                Attempt(next, false).attempt()
                currentCoroutineContext().ensureActive()
            } catch (last: NativeLoadException) {
                if (last !== error) last.addSuppressed(error)
                throw last
            }
            return next
        }
    }

    class Attempt(val backend: RuntimeBackend, val hasFallback: Boolean) {
        // nativeGetActiveBackend re-probes after a failed load with no model. Capture it
        // while a real model is resident, before loading its projector or context.
        var loadedOn: RuntimeBackend? = null

        fun canRecover(error: NativeLoadException): Boolean {
            if (!hasFallback || backend == RuntimeBackend.CPU) return false
            if (loadedOn != null && loadedOn != backend) return false
            val (stage, code) = error.failure
            if (stage == AppError.LoadStage.VISION) return false // native mmproj already retries on CPU
            if (stage == AppError.LoadStage.MODEL && code == 5) return false // permanent DSP quarantine
            val detail = error.message.orEmpty().lowercase()
            // The direct Vulkan loader and context builder each own a CPU retry.
            // The embedded server likewise runs its own retry during prepare.
            if (backend == RuntimeBackend.GPU_VULKAN) {
                if (stage == AppError.LoadStage.MODEL && code == 2) return false
                if (stage == AppError.LoadStage.PREPARE &&
                    ("llama_init_from_model returned null" in detail || "cpu fallback" in detail ||
                        "moe runtime startup failed" in detail)
                ) return false
            }
            // File/format errors and unknown native failures are terminal for this package.
            if (listOf("cannot open model", "invalid model", "unsupported", "corrupt", "checksum",
                    "not found", "invalid gguf", "missing tensor", "unexpected eof", "permission denied")
                    .any { it in detail }
            ) return false
            if (error is LlamaEngine.HtpLoadException) return true
            if (backend.isHexagonNpu && (code == 3 || "llama_init_from_model returned null" in detail)) return true
            return listOf(
                "out of memory", "bad_alloc", "failed to allocate", "allocation failed", "cannot allocate",
                "failed to map", "mapping failed", "device lost", "vk_error_", "backend unavailable",
                "failed to initialize backend", "failed to create device",
            ).any { it in detail }
        }
    }
}
