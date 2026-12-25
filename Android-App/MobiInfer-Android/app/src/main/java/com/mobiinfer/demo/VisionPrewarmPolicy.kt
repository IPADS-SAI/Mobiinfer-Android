package com.mobiinfer.demo

/**
 * Pure eligibility & safety policy governing asynchronous `mmproj` prewarming
 * when the user opens the image picker or stages an image attachment.
 *
 * Kept Android-free so JVM unit tests can exhaustively verify every low-RAM,
 * concurrency, deduplication, and model-capability guard.
 */
object VisionPrewarmPolicy {
    /**
     * Minimum host available memory (1024 MiB) required before speculatively
     * prewarming `mmproj` ahead of Send (aligned with native `kVisionPrewarmMinAvailMb`).
     * Below this floor, prewarm is skipped cleanly so we never trigger LMKD or
     * starve MoE prefill delta chunks before the user confirms sending an image.
     */
    const val MIN_AVAIL_MEM_BYTES: Long = 1024L * 1024L * 1024L

    sealed class Decision {
        object Proceed : Decision()
        data class Skip(val reason: String) : Decision()
    }

    /**
     * Evaluates whether an asynchronous `mmproj` prewarm should run now.
     *
     * @param availMemBytes Current available host RAM in bytes, or `< 0` if unknown.
     */
    fun evaluate(
        isHexagonNpuMoe: Boolean,
        hasDeferredVision: Boolean,
        visionAlreadyLoaded: Boolean,
        inFlight: Boolean,
        engineReady: Boolean,
        isCallerBusy: Boolean,
        isImageMode: Boolean,
        loopbackPort: Int,
        internalToken: String,
        availMemBytes: Long,
        lowMemory: Boolean = false,
    ): Decision {
        if (!isHexagonNpuMoe) return Decision.Skip("not_npu_moe")
        if (isImageMode) return Decision.Skip("image_gen_mode")
        if (!hasDeferredVision) return Decision.Skip("no_deferred_vision")
        if (visionAlreadyLoaded) return Decision.Skip("already_loaded")
        if (inFlight) return Decision.Skip("in_flight")
        if (!engineReady) return Decision.Skip("engine_not_ready")
        if (isCallerBusy) return Decision.Skip("caller_busy")
        if (loopbackPort !in LocalServerChatClient.MIN_PORT..LocalServerChatClient.MAX_PORT) {
            return Decision.Skip("loopback_unavailable")
        }
        if (internalToken.isBlank()) return Decision.Skip("missing_internal_token")
        if (lowMemory) return Decision.Skip("os_low_memory")
        if (availMemBytes in 0 until MIN_AVAIL_MEM_BYTES) {
            return Decision.Skip("low_avail_ram")
        }
        return Decision.Proceed
    }
}
