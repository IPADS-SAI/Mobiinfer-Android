package com.mobiinfer.demo

import android.content.Context
import android.os.Build
import android.os.PerformanceHintManager
import android.os.Process
import android.util.Log
import androidx.annotation.RequiresApi
import kotlinx.coroutines.CancellationException
import java.io.Closeable
import java.io.File

/**
 * Lightweight Android ADPF ([PerformanceHintManager]) hint-session controller
 * for active inference turns (Issue #379).
 *
 * On OEM power governors that keep DDR bandwidth and big/prime CPU clocks
 * capped while the host waits on Hexagon HTP FastRPC, opening an ADPF hint
 * session for the active inference/dispatch thread(s) — including the native
 * `"mobiinfer-infer"` worker thread on Server-First turns — with a tight target
 * work duration and reporting actual work duration above target signals a
 * latency-critical workload to the platform Power HAL immediately at turn start.
 *
 * Guarantees:
 * - Zero external dependencies; minSdk 24 safe (strictly gated on API 31+, with
 *   API 31 and API 35 platform calls isolated in dedicated `@RequiresApi` helpers).
 * - Completely crash-proof: every platform call is isolated and NEVER swallows
 *   [CancellationException].
 * - Native UAF-free concurrency: initial session configuration runs strictly
 *   before publishing the slot, and in-flight `reportActualWorkDuration` calls
 *   are ref-counted so `session.close()` can never overlap or precede a live report.
 * - Idempotent lifecycle: repeated [beginInference], [endInference], and [close]
 *   calls are safe and leak-free; after [close], further starts are no-ops.
 */
internal class AdpfPerformanceHint internal constructor(
    private val sdkIntProvider: () -> Int,
    private val backendFactory: () -> HintBackend?,
    private val tidProvider: () -> IntArray,
    private val fallbackTidProvider: () -> Int = { 0 },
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

    private class SessionSlot(val handle: HintSessionHandle) {
        var inFlightReports: Int = 0
        var pendingClose: Boolean = false
        var closedOnce: Boolean = false
    }

    private val lock = Any()
    private var closed = false
    private var backendResolved = false
    private var cachedBackend: HintBackend? = null
    private var activeSlot: SessionSlot? = null
    private var effectiveReportIntervalNanos: Long = minReportIntervalNanos
    private var lastReportNano: Long = 0L

    /** True while an ADPF hint session is currently active. */
    val isSessionActive: Boolean
        get() = synchronized(lock) { activeSlot != null && !closed }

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
            if (activeSlot != null) return true
        }
        if (sdkIntProvider() < MIN_ADPF_SDK_INT) {
            return false
        }

        val validTids = sanitizeTids(tids, MAX_SESSION_TIDS)
        if (validTids.isEmpty()) {
            return false
        }

        val backend = resolveBackend() ?: return false
        var session = runSafe("createHintSession") {
            backend.createSession(validTids, targetNanos)
        }
        // If multi-TID creation failed (e.g. a discovered worker thread exited mid-scan),
        // retry once with the caller's own TID so the turn still gets ADPF coverage.
        if (session == null && validTids.size > 1) {
            val fallbackTid = runSafe("fallbackTid") { fallbackTidProvider() } ?: 0
            if (fallbackTid > 0) {
                session = runSafe("createHintSession-fallback") {
                    backend.createSession(intArrayOf(fallbackTid), targetNanos)
                }
            }
        }
        if (session == null) return false

        val preferredRate = runSafe("getPreferredUpdateRateNanos") {
            backend.preferredUpdateRateNanos
        }?.coerceIn(0L, MAX_PREFERRED_UPDATE_RATE_NANOS) ?: 0L
        val intervalNanos = maxOf(minReportIntervalNanos, preferredRate)

        // Configure and prime the newly created session BEFORE publishing activeSlot
        // so concurrent endInference()/close() cannot close it underneath these calls.
        val initialActual = initialBoostActualDurationNanos
            .coerceAtLeast(targetNanos + 1_000_000L)
            .coerceAtMost(MAX_REPORTED_DURATION_NANOS)
        try {
            runSafe("setPreferPowerEfficiency") {
                session.setPreferPowerEfficiency(false)
            }
            runSafe("reportInitialWorkDuration") {
                session.reportActualWorkDuration(initialActual)
            }
        } catch (ce: CancellationException) {
            runSafe("close-cancelled") { session.close() }
            throw ce
        }

        val now = nanoTimeProvider()
        val raced = synchronized(lock) {
            if (closed || activeSlot != null) {
                true
            } else {
                activeSlot = SessionSlot(session)
                effectiveReportIntervalNanos = intervalNanos
                lastReportNano = now
                false
            }
        }
        if (raced) {
            runSafe("close-raced") { session.close() }
            return synchronized(lock) { !closed && activeSlot != null }
        }
        return true
    }

    /**
     * Reports active inference progress (rate-limited to avoid Binder IPC churn).
     * Ref-counts in-flight reports so [endInference] / [close] can never close the
     * native session while [HintSessionHandle.reportActualWorkDuration] is running.
     * Safe no-op if no session is active.
     */
    fun onInferenceProgress() {
        val now = nanoTimeProvider()
        val (slot, elapsed) = synchronized(lock) {
            val s = activeSlot ?: return
            if (closed || s.pendingClose) return
            val dt = now - lastReportNano
            if (dt < effectiveReportIntervalNanos) return
            lastReportNano = now
            s.inFlightReports++
            s to dt
        }
        try {
            val clamped = elapsed.coerceIn(MIN_VALID_DURATION_NANOS, MAX_REPORTED_DURATION_NANOS)
            runSafe("reportActualWorkDuration") {
                slot.handle.reportActualWorkDuration(clamped)
            }
        } finally {
            val shouldClose = synchronized(lock) {
                slot.inFlightReports--
                if (slot.pendingClose && slot.inFlightReports == 0 && !slot.closedOnce) {
                    slot.closedOnce = true
                    true
                } else {
                    false
                }
            }
            if (shouldClose) {
                runSafe("close") { slot.handle.close() }
            }
        }
    }

    /**
     * Ends the active inference hint session without permanently closing this
     * controller, so subsequent turns can open a fresh session cleanly.
     */
    fun endInference() {
        val toClose = synchronized(lock) {
            val s = activeSlot ?: return
            activeSlot = null
            lastReportNano = 0L
            s.pendingClose = true
            if (s.inFlightReports == 0 && !s.closedOnce) {
                s.closedOnce = true
                s.handle
            } else {
                null
            }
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
            val s = activeSlot
            activeSlot = null
            lastReportNano = 0L
            if (s != null) {
                s.pendingClose = true
                if (s.inFlightReports == 0 && !s.closedOnce) {
                    s.closedOnce = true
                    s.handle
                } else {
                    null
                }
            } else {
                null
            }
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
        internal const val DEFAULT_INFERENCE_THREAD_NAME = "mobiinfer-infer"
        internal const val MAX_SESSION_TIDS = 8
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
                tidProvider = { discoverInferenceTids(Process.myTid()) },
                fallbackTidProvider = { Process.myTid() },
            )
        }

        /**
         * Collects [callerTid] plus any same-process thread IDs under [taskDir]
         * (default `/proc/self/task`) whose trimmed `comm` matches [targetThreadName]
         * (`"mobiinfer-infer"`), capped to [maxTids]. Falls back cleanly to
         * `[callerTid]` if `/proc` is unavailable or unreadable.
         */
        internal fun discoverInferenceTids(
            callerTid: Int,
            taskDir: File = File("/proc/self/task"),
            targetThreadName: String = DEFAULT_INFERENCE_THREAD_NAME,
            maxTids: Int = MAX_SESSION_TIDS,
        ): IntArray {
            val cap = maxTids.coerceAtLeast(1)
            val discovered = LinkedHashSet<Int>(cap)
            if (callerTid > 0) {
                discovered.add(callerTid)
            }
            if (discovered.size < cap && targetThreadName.isNotEmpty()) {
                try {
                    val entries = taskDir.listFiles()
                    if (entries != null) {
                        for (entry in entries) {
                            if (discovered.size >= cap) break
                            val tid = entry.name.toIntOrNull() ?: continue
                            if (tid <= 0 || tid in discovered) continue
                            val comm = try {
                                File(entry, "comm").readText(Charsets.UTF_8).trim()
                            } catch (ce: CancellationException) {
                                throw ce
                            } catch (_: Throwable) {
                                continue
                            }
                            if (comm == targetThreadName) {
                                discovered.add(tid)
                            }
                        }
                    }
                } catch (ce: CancellationException) {
                    throw ce
                } catch (_: Throwable) {
                    // Best-effort /proc scan; keep callerTid fallback.
                }
            }
            if (discovered.isEmpty()) return IntArray(0)
            val out = IntArray(discovered.size)
            var idx = 0
            for (tid in discovered) {
                out[idx++] = tid
            }
            return out
        }

        internal fun sanitizeTids(tids: IntArray, maxTids: Int = MAX_SESSION_TIDS): IntArray {
            if (tids.isEmpty() || maxTids <= 0) return IntArray(0)
            val seen = LinkedHashSet<Int>(minOf(tids.size, maxTids))
            for (tid in tids) {
                if (tid > 0) {
                    seen.add(tid)
                    if (seen.size >= maxTids) break
                }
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
                fun createOrNull(context: Context): HintBackend? {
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
                    Api35Impl.setPreferPowerEfficiency(session, enabled)
                }
            }

            override fun close() {
                session.close()
            }
        }

        @RequiresApi(Build.VERSION_CODES.VANILLA_ICE_CREAM)
        private object Api35Impl {
            fun setPreferPowerEfficiency(session: PerformanceHintManager.Session, enabled: Boolean) {
                session.setPreferPowerEfficiency(enabled)
            }
        }
    }
}
