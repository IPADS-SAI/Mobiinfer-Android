package com.mobiinfer.demo

/**
 * Per-call image admission policy. Callers transfer read-only snapshots and supply timestamps
 * from the same monotonic clock. The monitor protects only slot and counter updates.
 */
internal class OmniVideoFrameCoalescer(
    private val maxAgeMs: Long = 2_500L,
    private val maxDeferralMs: Long = 2_500L,
) {
    data class Frame(val image: OmniDuplexImage, val generation: Long, val capturedAtMs: Long)

    data class Snapshot(
        val admitted: Long,
        val coalescedReplaced: Long,
        val deferredUntilIdle: Long,
        val staleDropped: Long,
        val forcedImmediate: Long,
    )

    init {
        require(maxAgeMs > 0 && maxDeferralMs > 0)
    }

    private var generation = 0L
    private var pending: Frame? = null
    private var deferredSinceMs = 0L
    private var newestCaptureMs = Long.MIN_VALUE
    private var admitted = 0L
    private var coalescedReplaced = 0L
    private var deferredUntilIdle = 0L
    private var staleDropped = 0L
    private var forcedImmediate = 0L

    @Synchronized
    fun advanceGeneration(newGeneration: Long) {
        if (newGeneration <= generation) return
        generation = newGeneration
        if (pending != null) staleDropped++
        pending = null
        newestCaptureMs = Long.MIN_VALUE
    }

    @Synchronized
    fun offer(
        frame: Frame,
        nowMs: Long,
        isSpeakingOrDecoding: Boolean,
        forced: Boolean = false,
        hasCapacity: Boolean = true,
    ): Frame? {
        if (frame.generation != generation || isExpired(frame, nowMs) ||
            (!forced && frame.capturedAtMs < newestCaptureMs)
        ) {
            staleDropped++
            return null
        }

        newestCaptureMs = maxOf(newestCaptureMs, frame.capturedAtMs)
        val previous = pending
        val timedOut = previous != null && nowMs - deferredSinceMs >= maxDeferralMs
        // A deadline must not turn a video-only frame into an empty JNI push.
        if (hasCapacity && (forced || timedOut || !isSpeakingOrDecoding)) {
            if (previous != null && previous.capturedAtMs <= frame.capturedAtMs) {
                pending = null
                if (isExpired(previous, nowMs)) staleDropped++ else coalescedReplaced++
            }
            admitted++
            if (forced || (timedOut && isSpeakingOrDecoding)) forcedImmediate++
            return frame
        }

        if (previous == null) deferredSinceMs = nowMs
        else if (isExpired(previous, nowMs)) staleDropped++
        else coalescedReplaced++
        pending = frame
        deferredUntilIdle++
        return null
    }

    /** A listen boundary or completed interruption can take the slot once native work is idle. */
    @Synchronized
    fun drain(nowMs: Long, isSpeakingOrDecoding: Boolean): Frame? {
        val frame = pending ?: return null
        // Keep the deferral window while busy. A fresh replacement may reach its deadline.
        if (isSpeakingOrDecoding) return null
        pending = null
        if (isExpired(frame, nowMs)) {
            staleDropped++
            return null
        }
        admitted++
        return frame
    }

    @Synchronized
    fun snapshot(): Snapshot =
        Snapshot(admitted, coalescedReplaced, deferredUntilIdle, staleDropped, forcedImmediate)

    private fun isExpired(frame: Frame, nowMs: Long): Boolean = nowMs - frame.capturedAtMs > maxAgeMs
}
