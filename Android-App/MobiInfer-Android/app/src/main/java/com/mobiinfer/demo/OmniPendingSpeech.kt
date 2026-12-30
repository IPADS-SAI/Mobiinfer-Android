package com.mobiinfer.demo

/**
 * One capture unit of slack, owned by the call and serialized by replyLock.
 * Capture buffers return to the pool as soon as the producer finishes a unit.
 * Keep the newest correction on sustained overload and bound its age from capture.
 */
internal class OmniPendingSpeech(capacity: Int, private val maxAgeMs: Long = 1_500L) {
    private val pcm = FloatArray(capacity)
    private var size = 0
    private var generation = 0L
    private var capturedAt = 0L
    private var deferred = 0L
    private var submitted = 0L
    private var rejected = 0L
    private var replaced = 0L
    private var discardedSamples = 0L
    private var maxWaitMs = 0L

    val pending: Boolean get() = size > 0

    fun offer(samples: FloatArray, count: Int, capturedAtMs: Long, micGen: Long) {
        require(count in 1..minOf(pcm.size, samples.size))
        if (pending) {
            replaced++
            discardedSamples += size
        }
        samples.copyInto(pcm, endIndex = count)
        size = count
        generation = micGen
        capturedAt = capturedAtMs
        deferred++
    }

    fun clear() {
        discardedSamples += size
        size = 0
    }

    fun trySubmit(
        nowMs: Long,
        micGen: Long,
        muted: Boolean,
        inFlight: Int,
        submit: (FloatArray, Int) -> Boolean,
    ): Boolean {
        if (!pending) return false
        val age = nowMs - capturedAt
        if (muted || micGen != generation || age !in 0L..maxAgeMs) {
            clear()
            return false
        }
        if (inFlight >= 2) return false
        if (!submit(pcm, size)) {
            rejected++
            // No future completion can reopen an idle engine.
            if (inFlight == 0) clear()
            return false
        }
        maxWaitMs = maxOf(maxWaitMs, age)
        submitted++
        size = 0
        return true
    }

    override fun toString(): String =
        "deferred=$deferred submitted=$submitted rejected=$rejected replaced=$replaced " +
            "discardedSamples=$discardedSamples maxWaitMs=$maxWaitMs"
}
