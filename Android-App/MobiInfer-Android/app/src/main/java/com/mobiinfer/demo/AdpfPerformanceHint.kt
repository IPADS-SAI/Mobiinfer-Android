package com.mobiinfer.demo

import android.content.Context
import android.os.Build
import android.os.PerformanceHintManager
import android.os.Process
import android.util.Log
import androidx.annotation.RequiresApi
import kotlinx.coroutines.CancellationException
import java.io.Closeable

/**
 * Lightweight Android ADPF ([PerformanceHintManager]) hint-session controller
 * for active inference turns (Issue #379).
 *
 * On OEM power governors that keep DDR bandwidth and big/prime CPU clocks
 * capped while the host waits on Hexagon HTP FastRPC, opening an ADPF hint
 * session for the active inference/dispatch thread(s) with a tight target work
 * duration and reporting actual work duration above target signals a
 * latency-critical workload to the platform Power HAL immediately at turn start.
 *
 * Guarantees:
 * - Zero external dependencies; minSdk 24 safe (strictly gated on API 31+).
 * - Completely crash-proof: every platform call is isolated and NEVER swallows
 *   [CancellationException].
 * - Idempotent lifecycle: repeated [beginInference], [endInference], and [close]
 *   calls are safe and leak-free; after [close], further starts are no-ops.
 */
internal class AdpfPerformanceHint internal constructor(
    private val sdkIntProvider: () -> Int,
    private val backendFactory: () -> HintBackend?,
    private val tidProvider: () -> IntArray,
    private val nanoTimeProvider: () -> Long = System::nanoTime,
    private val targetWorkDurationNanos: Long = DEFAULT_TARGET_WORK_DURATION_NANOS,
    private val initialBoostActualDurationNanos: Long = DEFAULT_INITIAL_BOOST_ACTUAL_DURATION_NANOS,
    private val minReportIntervalNanos: Long = DEFAULT_MIN_REPORT_INTERVAL_NANOS,
    private val logWarn: (String, Throwable?) -> Unit = { msg, t ->
        if (t != null) Log.w(TAG, msg, t) else Log.w(TAG, msg)
    },
) : Closeable {

    internal interface HintSessionHandle : Closeable {
        fun reportActualWorkDuration(actualDurationNanos: Long)
        fun setPreferPowerEfficiency(enabled: Boolean) {}
    }

    internal interface HintBackend {
        val preferredUpdateRateNanos: Long
        fun createSession(tids: IntArray, targetWorkDurationNanos: Long): HintSessionHandle?
    }

    private val lock = Any()
    private var closed = false
    private var backendResolved = false
    private var cachedBackend: HintBackend? = null
    private var activeSession: HintSessionHandle? = null
    private var effectiveReportIntervalNanos: Long = minReportIntervalNanos
    private var lastReportNano: Long = 0L

    /** True while an ADPF hint session is currently active. */
    val isSessionActive: Boolean
        get() = synchronized(lock) { activeSession != null && !closed }

    /**
     * Starts (or keeps active) an ADPF hint session for the current inference turn.
     *
     * Safe to call repeatedly; returns `true` when an active session is held,
     * `false` when unavailable (API < 31, OEM without ADPF, or already closed).
     */
    fun beginInference(tids: IntArray = tidProvider()): Boolean {
        val targetNanos = targetWorkDurationNanos.coerceAtLeast(MIN_VALID_DURATION_NANOS)
        synchronized(lock) {
            if (closed) return false
            if (activeSession != null) return true
        }
        if (sdkIntProvider() < MIN_ADPF_SDK_INT) {
            return false
        }

        val validTids = sanitizeTids(tids)
        if (validTids.isEmpty()) {
            return false
        }

        val backend = resolveBackend() ?: return false
        val session = runSafe("createHintSession") {
            backend.createSession(validTids, targetNanos)
        } ?: return false

        val preferredRate = runSafe("getPreferredUpdateRateNanos") {
            backend.preferredUpdateRateNanos
        }?.coerceIn(0L, MAX_PREFERRED_UPDATE_RATE_NANOS) ?: 0L
        val intervalNanos = maxOf(minReportIntervalNanos, preferredRate)
        val now = nanoTimeProvider()

        val raced = synchronized(lock) {
            if (closed || activeSession != null) {
                true
            } else {
                activeSession = session
                effectiveReportIntervalNanos = intervalNanos
                lastReportNano = now
                false
            }
        }
        if (raced) {
            runSafe("close-raced") { session.close() }
            return synchronized(lock) { !closed && activeSession != null }
        }

        // Disable power-efficiency preference on API 35+ and emit an initial
        // above-target work duration so the Power HAL ramps up immediately.
        runSafe("setPreferPowerEfficiency") {
            session.setPreferPowerEfficiency(false)
        }
        val initialActual = initialBoostActualDurationNanos
            .coerceAtLeast(targetNanos + 1_000_000L)
            .coerceAtMost(MAX_REPORTED_DURATION_NANOS)
        runSafe("reportInitialWorkDuration") {
            session.reportActualWorkDuration(initialActual)
        }
        return true
    }

    /**
     * Reports active inference progress (rate-limited to avoid Binder IPC churn).
     * Safe no-op if no session is active.
     */
    fun onInferenceProgress() {
        val now = nanoTimeProvider()
        val (session, elapsed) = synchronized(lock) {
            val s = activeSession ?: return
            if (closed) return
            val dt = now - lastReportNano
            if (dt < effectiveReportIntervalNanos) return
            lastReportNano = now
            s to dt
        }
        val clamped = elapsed.coerceIn(MIN_VALID_DURATION_NANOS, MAX_REPORTED_DURATION_NANOS)
        runSafe("reportActualWorkDuration") {
            session.reportActualWorkDuration(clamped)
        }
    }

    /**
     * Ends the active inference hint session without permanently closing this
     * controller, so subsequent turns can open a fresh session cleanly.
     */
    fun endInference() {
        val toClose = synchronized(lock) {
            val s = activeSession
            activeSession = null
            lastReportNano = 0L
            s
        } ?: return
        runSafe("close") { toClose.close() }
    }

    /**
     * Permanently closes this controller and any active hint session.
     * Idempotent; subsequent [beginInference] calls become no-ops.
     */
    override fun close() {
        val toClose = synchronized(lock) {
            closed = true
            val s = activeSession
            activeSession = null
            lastReportNano = 0L
            s
        } ?: return
        runSafe("close") { toClose.close() }
    }

    private fun resolveBackend(): HintBackend? {
        synchronized(lock) {
            if (closed) return null
            if (backendResolved) return cachedBackend
        }
        val created = runSafe("resolveBackend") { backendFactory() }
        synchronized(lock) {
            if (!backendResolved) {
                cachedBackend = created
                backendResolved = true
            }
            return if (closed) null else cachedBackend
        }
    }

    private inline fun <T> runSafe(action: String, block: () -> T): T? {
        return try {
            block()
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            logWarn("ADPF $action failed: ${t.message}", t)
            null
        }
    }

    companion object {
        private const val TAG = "AdpfPerformanceHint"
        internal const val MIN_ADPF_SDK_INT = Build.VERSION_CODES.S // API 31
        internal const val DEFAULT_TARGET_WORK_DURATION_NANOS = 16_000_000L // 16 ms
        internal const val DEFAULT_INITIAL_BOOST_ACTUAL_DURATION_NANOS = 32_000_000L // 32 ms (> target)
        internal const val DEFAULT_MIN_REPORT_INTERVAL_NANOS = 16_000_000L // 16 ms
        internal const val MIN_VALID_DURATION_NANOS = 1_000_000L // 1 ms
        internal const val MAX_PREFERRED_UPDATE_RATE_NANOS = 250_000_000L // 250 ms
        internal const val MAX_REPORTED_DURATION_NANOS = 500_000_000L // 500 ms

        fun create(context: Context): AdpfPerformanceHint {
            val appContext = context.applicationContext ?: context
            return AdpfPerformanceHint(
                sdkIntProvider = { Build.VERSION.SDK_INT },
                backendFactory = {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                        AndroidHintBackend.createOrNull(appContext)
                    } else {
                        null
                    }
                },
                tidProvider = { intArrayOf(Process.myTid()) },
            )
        }

        internal fun sanitizeTids(tids: IntArray): IntArray {
            if (tids.isEmpty()) return IntArray(0)
            val seen = LinkedHashSet<Int>(tids.size)
            for (tid in tids) {
                if (tid > 0) seen.add(tid)
            }
            if (seen.isEmpty()) return IntArray(0)
            val out = IntArray(seen.size)
            var i = 0
            for (tid in seen) {
                out[i++] = tid
            }
            return out
        }

        @RequiresApi(Build.VERSION_CODES.S)
        private class AndroidHintBackend(
            private val manager: PerformanceHintManager,
        ) : HintBackend {
            override val preferredUpdateRateNanos: Long
                get() = manager.preferredUpdateRateNanos

            override fun createSession(tids: IntArray, targetWorkDurationNanos: Long): HintSessionHandle? {
                val session = manager.createHintSession(tids, targetWorkDurationNanos) ?: return null
                return AndroidHintSessionHandle(session)
            }

            companion object {
                fun createOrNull(context: Context): AndroidHintBackend? {
                    val manager = context.getSystemService(PerformanceHintManager::class.java) ?: return null
                    return AndroidHintBackend(manager)
                }
            }
        }

        @RequiresApi(Build.VERSION_CODES.S)
        private class AndroidHintSessionHandle(
            private val session: PerformanceHintManager.Session,
        ) : HintSessionHandle {
            override fun reportActualWorkDuration(actualDurationNanos: Long) {
                session.reportActualWorkDuration(actualDurationNanos)
            }

            override fun setPreferPowerEfficiency(enabled: Boolean) {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.VANILLA_ICE_CREAM) {
                    session.setPreferPowerEfficiency(enabled)
                }
            }

            override fun close() {
                session.close()
            }
        }
    }
}
