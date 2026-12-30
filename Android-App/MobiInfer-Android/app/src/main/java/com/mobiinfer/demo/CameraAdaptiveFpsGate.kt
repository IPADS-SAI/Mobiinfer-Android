package com.mobiinfer.demo

import kotlin.math.abs

/**
 * Gates vision submissions, not camera sampling. Evaluate every fresh thumbnail, even when
 * submissions are throttled, so the first moving sample can wake the gate immediately.
 * All timestamps come from the same monotonic clock. Duplicate or older samples are ignored.
 */
internal class CameraAdaptiveFpsGate(
    val thumbnailSize: Int = 16,
    private val blockSize: Int = 4,
    private val threshold: Int = 4,
    private val blockThreshold: Int = 12,
    val minIntervalMs: Long = 1_000L,
    val staticIntervalMs: Long = 3_000L,
) {
    init {
        require(thumbnailSize in 1..256)
        require(blockSize in 1..thumbnailSize && thumbnailSize % blockSize == 0)
        require(threshold in 1..255 && blockThreshold in 1..255)
        require(minIntervalMs > 0L && staticIntervalMs >= minIntervalMs)
    }

    private val previous = ByteArray(thumbnailSize * thumbnailSize)
    private val blocksPerSide = thumbnailSize / blockSize
    private val blockMotionLimit = blockThreshold * blockSize * blockSize
    private val frameMotionLimit = threshold * previous.size
    private var lastSampleMs = -1L
    private var lastAcceptedMs = -1L
    private var staticStreak = 0
    private var staticCadence = false
    private var thermalThrottled = false
    private var forcePending = false
    private var forceSamplePending = false
    private var idleListening = false
    private var lastVisionCostMs = 0L
    private var acceptedFrames = 0L
    private var skippedFrames = 0L

    data class Stats(
        val intervalMs: Long,
        val staticStreak: Int,
        val forcePending: Boolean,
        val acceptedFrames: Long,
        val skippedFrames: Long,
    )

    /** Bypasses the sampler cadence once per force request, even if thermal limits defer submission. */
    @Synchronized
    fun isSampleDue(elapsedMs: Long, intervalMs: Long): Boolean =
        forceSamplePending || elapsedMs >= intervalMs

    /**
     * Takes row-major unsigned luma bytes. The caller may reuse its input buffer as soon as
     * this returns. A true result consumes a submission slot at [capturedAtMs].
     */
    @Synchronized
    fun shouldSubmitFrame(luma: ByteArray, capturedAtMs: Long, thermalLevel: Int = 0): Boolean {
        require(luma.size == previous.size)
        require(capturedAtMs >= 0L)
        if (capturedAtMs <= lastSampleMs) return false

        thermalThrottled = thermalLevel >= 4
        val hasPrevious = lastSampleMs >= 0L
        val moving = hasPrevious && hasMotion(luma)
        luma.copyInto(previous)
        lastSampleMs = capturedAtMs

        val wake = forcePending || (!idleListening && staticCadence && moving)
        forceSamplePending = false
        if (wake || moving) {
            staticStreak = 0
            staticCadence = false
        } else if (hasPrevious) {
            staticStreak = minOf(staticStreak + 1, 3)
            val requiredStaticFrames = if (thermalLevel >= 4) 2 else 3
            if (staticStreak >= requiredStaticFrames) staticCadence = true
        }

        if ((wake && !thermalThrottled) || lastAcceptedMs < 0L || capturedAtMs - lastAcceptedMs >= intervalMs()) {
            forcePending = false
            lastAcceptedMs = capturedAtMs
            acceptedFrames++
            return true
        }
        skippedFrames++
        return false
    }

    private fun hasMotion(luma: ByteArray): Boolean {
        var frameDiff = 0
        for (blockY in 0 until blocksPerSide) {
            for (blockX in 0 until blocksPerSide) {
                var blockDiff = 0
                for (row in 0 until blockSize) {
                    val start = (blockY * blockSize + row) * thumbnailSize + blockX * blockSize
                    for (i in start until start + blockSize) {
                        blockDiff += abs((luma[i].toInt() and 0xff) - (previous[i].toInt() and 0xff))
                    }
                }
                frameDiff += blockDiff
                if (blockDiff >= blockMotionLimit || frameDiff >= frameMotionLimit) return true
            }
        }
        return false
    }

    /** Coalesces requests while preserving the next fresh frame for speech or a quick prompt. */
    @Synchronized
    fun forceNextFrame() {
        staticStreak = 0
        staticCadence = false
        forcePending = true
        forceSamplePending = true
    }

    @Synchronized
    fun recordVisionCostMs(costMs: Long) {
        lastVisionCostMs = costMs.coerceAtLeast(0L)
    }

    @Synchronized
    fun setIdleListening(idle: Boolean) {
        idleListening = idle
    }

    @Synchronized
    fun reset() {
        lastSampleMs = -1L
        lastAcceptedMs = -1L
        staticStreak = 0
        staticCadence = false
        forcePending = false
        forceSamplePending = false
        thermalThrottled = false
        lastVisionCostMs = 0L
        acceptedFrames = 0L
        skippedFrames = 0L
    }

    @Synchronized
    fun snapshot(): Stats =
        Stats(intervalMs(), staticStreak, forcePending, acceptedFrames, skippedFrames)

    companion object {
        fun forLiveVideo() = CameraAdaptiveFpsGate(
            threshold = 8,
            blockThreshold = 20,
            staticIntervalMs = 5_000L,
        ).apply { setIdleListening(true) }
    }

    private fun intervalMs(): Long {
        val sceneInterval = when {
            staticCadence -> staticIntervalMs
            idleListening -> maxOf(minIntervalMs, 2_500L, (lastVisionCostMs * 2.5).toLong())
            else -> minIntervalMs
        }
        return if (thermalThrottled) maxOf(sceneInterval, 3_000L) else sceneInterval
    }
}
