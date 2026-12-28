package com.mobiinfer.demo

import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.BufferedReader
import java.io.FileReader
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Coordinates Android memory-pressure callbacks, the co-resident `/proc/meminfo`
 * watcher, and bounded multi-step elastic / KV-offload recovery loops.
 *
 * Concurrency guarantees:
 * - All native pressure steps run exclusively on [ownerDispatcher] (via
 *   [ownerScope] / `withContext(ownerDispatcher)`), serialized with inference
 *   and model lifecycle operations.
 * - Background co-resident polling runs inside a dedicated lifecycle-bound
 *   [watchScope] (`SupervisorJob + watchDispatcher`) cancelled in [shutdown],
 *   never in an untracked orphan `CoroutineScope`.
 * - The multi-step recovery loop in [triggerElasticCheck] stores its [Job]
 *   handle and is cancelled immediately on [onInferenceStarted], [detach],
 *   [shutdown], or a superseding check.
 * - Pressure monitoring activates whenever either Elastic Resize or Paged KV
 *   is active (`isElasticResizeEnabled() || isKvPagedActive()`), matching the
 *   native `moe_runtime.cpp` hook condition (`elastic_active || kv_paged_active`).
 */
internal class MemoryPressureController(
    private val ownerDispatcher: CoroutineDispatcher,
    private val ownerScope: CoroutineScope,
    private val isNativeLoaded: () -> Boolean,
    private val isModelReadyState: () -> Boolean,
    private val isElasticResizeEnabled: () -> Boolean,
    private val isKvPagedActive: () -> Boolean,
    private val loadedContextSize: () -> Int = { 0 },
    private val nativePressureStep: (lowMb: Int, highMb: Int, needMb: Int, cooldownMs: Int, requestedAtMs: Long) -> LongArray,
    private val nativePressureNotify: (requestedAtMs: Long) -> Unit,
    private val nativeSetElasticCoResident: (coResident: Boolean) -> Unit,
    private val nativePressureHandledAtMs: () -> Long,
    private val nativePressureCancel: () -> Unit,
    private val nativeMoeStats: () -> String,
    private val pressureOwner: MoeMemoryPressure.Owner? = null,
    private val watchDispatcher: CoroutineDispatcher = Dispatchers.IO,
    private val readMemAvailableMb: () -> Int = ::readProcMemAvailableMb,
    private val clockMs: () -> Long = { System.nanoTime() / 1_000_000L },
    private val watchPollIntervalMs: Long = 100L,
    private val stepCooldownMs: Int = LlamaEngine.PRESSURE_COOLDOWN_MS,
    private val retryExtraDelayMs: Long = 100L,
    private val bgIdleKvOffloadDebounceMs: Long = BG_IDLE_KV_OFFLOAD_DEBOUNCE_MS,
    private val logInfo: (String) -> Unit = { msg -> Log.i(TAG, msg) },
    private val logWarn: (String, Throwable?) -> Unit = { msg, t ->
        if (t != null) Log.w(TAG, msg, t) else Log.w(TAG, msg)
    },
    private val logError: (String, Throwable?) -> Unit = { msg, t ->
        if (t != null) Log.e(TAG, msg, t) else Log.e(TAG, msg)
    },
) : MoeMemoryPressure.Owner {

    companion object {
        private const val TAG = "MemoryPressureCtrl"
        internal const val BG_IDLE_KV_OFFLOAD_DEBOUNCE_MS = 5_000L
        internal const val BG_IDLE_KV_MIN_CONTEXT_SIZE = 16_384
        private val KV_PAGED_ACTIVE_REGEX = Regex(""""kv_paged_active"\s*:\s*(true|false)""")
        private val MMPROJ_LOADED_REGEX = Regex(""""mmproj_loaded"\s*:\s*(true|false)""")
        private val CONTEXT_SIZE_REGEX = Regex(""""context_size"\s*:\s*(\d+)""")
        private val STARTUP_BUDGET_REGEX = Regex(""""startup_budget_mb"\s*:\s*([1-9]\d*)\s*[,}]""")
        private val ACTIVE_DRAFT_FAMILY_REGEX = Regex(""""active_draft_family"\s*:\s*"([a-z0-9-]+)"""")

        internal fun parseStartupBudgetMb(statsJson: String?): Int? =
            statsJson?.let { STARTUP_BUDGET_REGEX.find(it)?.groupValues?.get(1)?.toIntOrNull() }

        internal fun parseActiveDraftFamily(statsJson: String?): String? =
            statsJson?.let { ACTIVE_DRAFT_FAMILY_REGEX.find(it)?.groupValues?.get(1) }


        /**
         * Extracts the authoritative native `kv_paged_active` flag from the JSON
         * returned by `nativeMoeStats()`, falling back to [fallback] only when
         * the field is absent or unreadable.
         */
        internal fun parseKvPagedActiveFromStats(statsJson: String?, fallback: Boolean): Boolean {
            if (statsJson.isNullOrBlank()) return fallback
            val match = KV_PAGED_ACTIVE_REGEX.find(statsJson) ?: return fallback
            return match.groupValues[1] == "true"
        }

        /**
         * Extracts the authoritative native `mmproj_loaded` flag from the JSON
         * returned by `nativeMoeStats()`, returning `null` when absent (e.g. Dense JNI path).
         */
        internal fun parseMmprojLoadedFromStats(statsJson: String?): Boolean? {
            if (statsJson.isNullOrBlank()) return null
            val match = MMPROJ_LOADED_REGEX.find(statsJson) ?: return null
            return match.groupValues[1] == "true"
        }

        /**
         * Extracts the authoritative native effective `n_ctx` (`context_size`)
         * from the JSON returned by `nativeMoeStats()`, falling back to [fallback]
         * only when the field is absent, non-positive, or unreadable.
         */
        internal fun parseContextSizeFromStats(statsJson: String?, fallback: Int): Int {
            if (statsJson.isNullOrBlank()) return fallback
            val match = CONTEXT_SIZE_REGEX.find(statsJson) ?: return fallback
            val parsed = match.groupValues[1].toIntOrNull() ?: return fallback
            return if (parsed > 0) parsed else fallback
        }

        internal fun readProcMemAvailableMb(): Int {
            return try {
                BufferedReader(FileReader("/proc/meminfo")).use { br ->
                    repeat(8) {
                        val line = br.readLine() ?: return -1
                        if (line.startsWith("MemAvailable:")) {
                            val parts = line.trim().split(Regex("\\s+"))
                            val kb = parts.getOrNull(1)?.toLongOrNull() ?: return -1
                            return (kb / 1024L).toInt()
                        }
                    }
                    -1
                }
            } catch (_: Throwable) {
                -1
            }
        }
    }

    private val watchScope = CoroutineScope(watchDispatcher + SupervisorJob())
    private val jobLock = Any()
    private val pressureScheduled = AtomicBoolean(false)

    private val pressureEpoch: Long get() = MoeMemoryPressure.epochOf(pressureOwner ?: this)

    @Volatile
    private var inferenceActive = false

    @Volatile
    private var nativeModelReady = false

    @Volatile
    private var elasticCoResident = false

    @Volatile
    private var inBackgroundUiHidden = false

    @Volatile
    private var bgIdleKvOffloaded = false

    @Volatile
    private var coResidentWatchJob: Job? = null

    @Volatile
    private var elasticCheckJob: Job? = null

    @Volatile
    private var bgIdleKvOffloadJob: Job? = null

    internal val isWatcherActive: Boolean
        get() = coResidentWatchJob?.isActive == true

    internal val isElasticCheckActive: Boolean
        get() = elasticCheckJob?.isActive == true

    internal val isBgIdleKvOffloadPending: Boolean
        get() = bgIdleKvOffloadJob?.isActive == true

    internal val wasBgIdleKvOffloaded: Boolean
        get() = bgIdleKvOffloaded

    internal val isWatchScopeActive: Boolean
        get() = watchScope.isActive

    internal fun isPressureMonitoringEnabled(): Boolean =
        isElasticResizeEnabled() || isKvPagedActive()

    internal fun isBackgroundIdleKvOffloadEligible(): Boolean =
        isKvPagedActive() || loadedContextSize() >= BG_IDLE_KV_MIN_CONTEXT_SIZE

    private inline fun <T> runCatchingNonCancellation(op: String, block: () -> T): T? =
        try {
            block()
        } catch (e: CancellationException) {
            throw e
        } catch (t: Throwable) {
            logWarn("$op failed", t)
            null
        }

    override fun onPressureRequested(request: MoePressureRequest) {
        if (!nativeModelReady || request.epoch != pressureEpoch) return
        if (request.reason == MoePressureReason.UI_HIDDEN) {
            inBackgroundUiHidden = true
        }
        if (request.reason.actionable) {
            runCatchingNonCancellation("nativePressureNotify") {
                nativePressureNotify(request.requestedAtMs)
            }
        }
        schedulePendingPressure()
    }

    private fun schedulePendingPressure() {
        if (!pressureScheduled.compareAndSet(false, true)) return
        ownerScope.launch {
            val offered = MoeMemoryPressure.snapshot().offered
            try {
                consumePendingPressure()
            } finally {
                pressureScheduled.set(false)
            }
            // An event arriving during consumption can miss the scheduling CAS.
            // A busy retry alone must wait for the next safe point. Replaying it
            // as a fresh notification keeps an idle owner spinning indefinitely.
            val current = MoeMemoryPressure.snapshot()
            if (current.offered != offered && current.pending?.epoch == pressureEpoch &&
                nativeModelReady && !inferenceActive
            ) {
                schedulePendingPressure()
            }
        }
    }

    fun onForeground() {
        inBackgroundUiHidden = false
        val cancelledPending = cancelBackgroundIdleKvOffload()
        val wasOffloaded = bgIdleKvOffloaded
        bgIdleKvOffloaded = false
        if (cancelledPending) {
            logInfo("Background UI_HIDDEN idle KV offload cancelled on foreground resume")
        } else if (wasOffloaded) {
            logInfo("Foreground resumed after background idle KV offload; KV will auto-restore on demand")
        }
    }

    fun onInferenceStarted() {
        inferenceActive = true
        inBackgroundUiHidden = false
        bgIdleKvOffloaded = false
        cancelElasticCheck()
        if (cancelBackgroundIdleKvOffload()) {
            logInfo("Background UI_HIDDEN idle KV offload cancelled on inference start")
        }
    }

    suspend fun onInferenceFinished() {
        inferenceActive = false
        try {
            consumePendingPressure()
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            logWarn("consumePendingPressure failed after inference", e)
        }
        if (nativeModelReady && inBackgroundUiHidden && !bgIdleKvOffloaded &&
            !isBgIdleKvOffloadPending && isBackgroundIdleKvOffloadEligible()
        ) {
            scheduleBackgroundIdleKvOffload(request = null)
        }
        if (nativeModelReady && isPressureMonitoringEnabled()) {
            triggerElasticCheck(elasticCoResident, "post_generate")
        }
    }

    suspend fun consumePendingPressure() {
        if (!nativeModelReady || inferenceActive) return
        if (!isModelReadyState()) return
        val epoch = pressureEpoch
        if (epoch <= 0L) return
        val request = MoeMemoryPressure.takeIfCurrent(epoch) ?: return
        if (request.reason == MoePressureReason.UI_HIDDEN) {
            if (!inBackgroundUiHidden) {
                logInfo(
                    "MoE UI_HIDDEN hint skipped (already returned to foreground): " +
                        "id=${request.id} epoch=${request.epoch}"
                )
                return
            }
            if (isBackgroundIdleKvOffloadEligible()) {
                scheduleBackgroundIdleKvOffload(request)
            } else {
                logInfo(
                    "MoE pressure hint consumed without budget action: " +
                        "id=${request.id} reason=${request.reason} epoch=${request.epoch}"
                )
            }
            return
        }
        if (!request.reason.actionable) {
            logInfo(
                "MoE pressure hint consumed without budget action: " +
                    "id=${request.id} reason=${request.reason} epoch=${request.epoch}"
            )
            return
        }
        if (!nativeModelReady || inferenceActive) {
            MoeMemoryPressure.requeue(request)
            return
        }
        val handled = runCatchingNonCancellation("nativePressureHandledAtMs") {
            nativePressureHandledAtMs()
        } ?: 0L
        if (handled >= request.requestedAtMs) {
            logInfo(
                "MoE pressure request id=${request.id} already handled on the " +
                    "decode-owner thread (handled_ms=$handled, requested_ms=${request.requestedAtMs})"
            )
            return
        }
        executePressureStep(request)
    }

    private fun executePressureStep(request: MoePressureRequest) {
        val queuedMs = clockMs() - request.requestedAtMs
        val coResident = elasticCoResident
        val lowMb = if (coResident) LlamaEngine.PRESSURE_CO_RESIDENT_LOW_MB else LlamaEngine.PRESSURE_LOW_MB
        val highMb = if (coResident) LlamaEngine.PRESSURE_CO_RESIDENT_HIGH_MB else LlamaEngine.PRESSURE_HIGH_MB
        val result = try {
            nativePressureStep(
                lowMb,
                highMb,
                LlamaEngine.PRESSURE_NEED_MB,
                stepCooldownMs,
                request.requestedAtMs,
            )
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            logError("MoE pressure step failed (id=${request.id})", e)
            return
        }
        if (result.size < 7) {
            logWarn("MoE pressure step returned malformed result size=${result.size}", null)
            return
        }
        val executed = result[0] == 1L
        val busy = result[1] == 1L
        val deltaBytes = result[2]
        val windowBytes = result[3]
        val poolBytes = result[4]
        val fullBytes = result[5]
        val generation = result[6]
        val kvTrimmedBytes = if (result.size >= 10) result[7] else 0L
        val kvOffloadedBytes = if (result.size >= 10) result[8] else 0L
        val pressureTier = if (result.size >= 10) result[9] else 0L
        logInfo(
            "MoE pressure step id=${request.id} epoch=${request.epoch} " +
                "reason=${request.reason} attempts=${request.attempts} queued_ms=$queuedMs " +
                "executed=$executed busy=$busy tier=$pressureTier delta_bytes=$deltaBytes " +
                "kv_trimmed_bytes=$kvTrimmedBytes kv_offloaded_bytes=$kvOffloadedBytes " +
                "window_bytes=$windowBytes pool_bytes=$poolBytes full_bytes=$fullBytes generation=$generation"
        )
        if (executed) {
            RuntimeLogBuffer.log(
                "pressure",
                "tier=$pressureTier reason=${request.reason} delta=${deltaBytes / (1024 * 1024)}MB " +
                    "kv_trim=${kvTrimmedBytes / (1024 * 1024)}MB kv_offload=${kvOffloadedBytes / (1024 * 1024)}MB"
            )
        }
        if (busy) {
            MoeMemoryPressure.requeue(request)
        }
    }

    private fun scheduleBackgroundIdleKvOffload(request: MoePressureRequest?) {
        if (!nativeModelReady || inferenceActive || !inBackgroundUiHidden ||
            bgIdleKvOffloaded || !isBackgroundIdleKvOffloadEligible()
        ) {
            return
        }
        val scheduledEpoch = pressureEpoch
        if (scheduledEpoch <= 0L) return
        synchronized(jobLock) {
            if (!watchScope.isActive) return
            bgIdleKvOffloadJob?.cancel()
            bgIdleKvOffloadJob = watchScope.launch {
                val selfJob = coroutineContext[Job]
                try {
                    logInfo(
                        "Background UI_HIDDEN idle KV offload scheduled " +
                            "(debounce_ms=$bgIdleKvOffloadDebounceMs, epoch=$scheduledEpoch, " +
                            "id=${request?.id ?: -1L})"
                    )
                    if (bgIdleKvOffloadDebounceMs > 0L) {
                        delay(bgIdleKvOffloadDebounceMs)
                    }
                    if (!nativeModelReady || inferenceActive || !inBackgroundUiHidden ||
                        bgIdleKvOffloaded || pressureEpoch != scheduledEpoch ||
                        !isBackgroundIdleKvOffloadEligible()
                    ) {
                        return@launch
                    }
                    withContext(ownerDispatcher) {
                        if (!nativeModelReady || inferenceActive || !inBackgroundUiHidden ||
                            bgIdleKvOffloaded || !isModelReadyState() ||
                            pressureEpoch != scheduledEpoch || !isBackgroundIdleKvOffloadEligible()
                        ) {
                            return@withContext
                        }
                        executeBackgroundIdleKvOffload(request)
                    }
                } finally {
                    synchronized(jobLock) {
                        if (bgIdleKvOffloadJob === selfJob) {
                            bgIdleKvOffloadJob = null
                        }
                    }
                }
            }
        }
    }

    private fun executeBackgroundIdleKvOffload(request: MoePressureRequest?) {
        val result = try {
            nativePressureStep(
                LlamaEngine.PRESSURE_BG_IDLE_KV_OFFLOAD_LOW_MB,
                LlamaEngine.PRESSURE_BG_IDLE_KV_OFFLOAD_HIGH_MB,
                0,
                0,
                clockMs(),
            )
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            logError("Background idle KV offload failed (id=${request?.id ?: -1L})", e)
            return
        }
        if (result.size < 7) {
            logWarn("Background idle KV offload returned malformed result size=${result.size}", null)
            return
        }
        val executed = result[0] == 1L
        val busy = result[1] == 1L
        val deltaBytes = result[2]
        val kvTrimmedBytes = if (result.size >= 10) result[7] else 0L
        val kvOffloadedBytes = if (result.size >= 10) result[8] else 0L
        val pressureTier = if (result.size >= 10) result[9] else 0L
        if (executed && (kvOffloadedBytes > 0L || deltaBytes > 0L)) {
            bgIdleKvOffloaded = true
        }
        logInfo(
            "Background UI_HIDDEN idle KV offload done id=${request?.id ?: -1L} " +
                "executed=$executed busy=$busy tier=$pressureTier delta_bytes=$deltaBytes " +
                "kv_trimmed_bytes=$kvTrimmedBytes kv_offloaded_bytes=$kvOffloadedBytes"
        )
    }

    private fun cancelBackgroundIdleKvOffload(): Boolean {
        synchronized(jobLock) {
            val job = bgIdleKvOffloadJob
            val wasActive = job?.isActive == true
            job?.cancel()
            bgIdleKvOffloadJob = null
            return wasActive
        }
    }

    private fun logMoeStats(prefix: String) {
        val stats = try {
            nativeMoeStats()
        } catch (e: Throwable) {
            logWarn("$prefix: nativeMoeStats failed", e)
            return
        }
        logInfo("$prefix: $stats")
    }

    private fun stopWatcher() {
        synchronized(jobLock) {
            coResidentWatchJob?.cancel()
            coResidentWatchJob = null
        }
    }

    private fun cancelElasticCheck() {
        synchronized(jobLock) {
            elasticCheckJob?.cancel()
            elasticCheckJob = null
        }
    }

    private fun startOrStopCoResidentWatcher() {
        val shouldWatch = nativeModelReady && elasticCoResident && isPressureMonitoringEnabled()
        if (!shouldWatch) {
            stopWatcher()
            return
        }
        synchronized(jobLock) {
            if (coResidentWatchJob?.isActive == true) return
            if (!watchScope.isActive) return
            coResidentWatchJob = watchScope.launch {
                val selfJob = coroutineContext[Job]
                try {
                    runCoResidentWatchLoop()
                } finally {
                    synchronized(jobLock) {
                        if (coResidentWatchJob === selfJob) {
                            coResidentWatchJob = null
                        }
                    }
                }
            }
        }
    }

    private suspend fun runCoResidentWatchLoop() {
        val initialElastic = isElasticResizeEnabled()
        var lastWindowBytes = if (initialElastic) -1L else 0L
        var lastFullBytes = if (initialElastic) -1L else 0L
        var lastKvOffloadedBytes = if (initialElastic) -1L else 0L
        var lastPressureTier = 0L
        var sawInferenceActive = false
        var shrinkExhausted = false
        var shrinkBackoffMs = 0L
        var shrinkBackoffUntilMs = 0L
        var growBackoffUntilMs = 0L

        while (kotlinx.coroutines.currentCoroutineContext().isActive &&
            nativeModelReady &&
            elasticCoResident &&
            isPressureMonitoringEnabled()
        ) {
            delay(watchPollIntervalMs)
            if (inferenceActive) {
                sawInferenceActive = true
                continue
            }
            val elasticEnabled = isElasticResizeEnabled()
            val kvPagedEnabled = isKvPagedActive()
            if (sawInferenceActive) {
                // Refresh snapshot after decode finishes so idle regrowth can see
                // cache reductions or KV offload performed on the decode worker thread.
                sawInferenceActive = false
                lastWindowBytes = if (elasticEnabled) -1L else 0L
                lastFullBytes = if (elasticEnabled) -1L else 0L
                lastKvOffloadedBytes = -1L
                shrinkExhausted = false
                shrinkBackoffMs = 0L
                shrinkBackoffUntilMs = 0L
                growBackoffUntilMs = 0L
            }
            val availMb = readMemAvailableMb()
            if (availMb < 0) continue
            val nowMs = clockMs()
            if (availMb >= LlamaEngine.PRESSURE_CO_RESIDENT_LOW_MB) {
                shrinkExhausted = false
                shrinkBackoffMs = 0L
                shrinkBackoffUntilMs = 0L
            }
            if (availMb < LlamaEngine.PRESSURE_CO_RESIDENT_HIGH_MB + LlamaEngine.PRESSURE_NEED_MB) {
                growBackoffUntilMs = 0L
            }
            val needShrink = availMb < LlamaEngine.PRESSURE_CO_RESIDENT_LOW_MB &&
                !shrinkExhausted &&
                nowMs >= shrinkBackoffUntilMs &&
                (lastWindowBytes != 0L || lastPressureTier < 2L)
            val hasElasticWindowToGrow = elasticEnabled &&
                (lastFullBytes <= 0L || lastWindowBytes in 0L until lastFullBytes)
            val needGrow = !(inBackgroundUiHidden && bgIdleKvOffloaded) &&
                availMb >= LlamaEngine.PRESSURE_CO_RESIDENT_HIGH_MB + LlamaEngine.PRESSURE_NEED_MB &&
                nowMs >= growBackoffUntilMs &&
                (lastKvOffloadedBytes != 0L || hasElasticWindowToGrow)
            if (!needShrink && !needGrow) continue
            val res = withContext(ownerDispatcher) {
                if (!nativeModelReady || inferenceActive || !elasticCoResident) return@withContext null
                runCatchingNonCancellation("coResident nativePressureStep") {
                    nativePressureStep(
                        LlamaEngine.PRESSURE_CO_RESIDENT_LOW_MB,
                        LlamaEngine.PRESSURE_CO_RESIDENT_HIGH_MB,
                        LlamaEngine.PRESSURE_NEED_MB,
                        stepCooldownMs,
                        nowMs,
                    )
                }
            } ?: continue
            if (res.size >= 7) {
                if (res[0] != 0L) {
                    val prevTier = lastPressureTier
                    lastWindowBytes = res[3]
                    lastFullBytes = res[5]
                    if (res.size >= 10) {
                        lastKvOffloadedBytes = res[8]
                        lastPressureTier = res[9]
                    } else {
                        lastKvOffloadedBytes = 0L
                    }
                    if (res[2] != 0L) {
                        val kvTrim = if (res.size >= 10) res[7] else 0L
                        val kvOff = if (res.size >= 10) res[8] else 0L
                        val tier = if (res.size >= 10) res[9] else 0L
                        logInfo(
                            "MoE co-resident ${watchPollIntervalMs}ms watcher: avail_mb=$availMb tier=$tier " +
                                "delta_bytes=${res[2]} kv_trim=$kvTrim kv_offload=$kvOff " +
                                "window_bytes=${res[3]} full_bytes=${res[5]} gen=${res[6]}"
                        )
                    }
                    if (needShrink) {
                        if (res[2] == 0L && lastPressureTier <= prevTier) {
                            shrinkBackoffMs = if (shrinkBackoffMs <= 0L) 2000L else minOf(5000L, shrinkBackoffMs * 2L)
                            shrinkBackoffUntilMs = nowMs + shrinkBackoffMs
                            if (shrinkBackoffMs >= 5000L) {
                                shrinkExhausted = true
                            }
                        } else {
                            shrinkBackoffMs = 0L
                            shrinkBackoffUntilMs = 0L
                            shrinkExhausted = false
                        }
                    } else if (needGrow) {
                        growBackoffUntilMs = if (res[2] == 0L) {
                            nowMs + stepCooldownMs + retryExtraDelayMs
                        } else {
                            0L
                        }
                    }
                    if (res[5] <= 0L && lastKvOffloadedBytes <= 0L && !kvPagedEnabled) {
                        // full_bytes <= 0 and no offloaded KV with paged KV off means
                        // no elastic MoE window or Flash KV offload is active.
                        break
                    }
                } else if (res[1] == 0L) {
                    if (!kvPagedEnabled) {
                        // executed=false && busy=false without paged KV means the loaded
                        // runtime does not support elastic resize (e.g. qwen3moe); stop polling.
                        break
                    }
                    // Under paged KV (without elastic resize), a no-op probe reports
                    // executed=false && busy=false when no bytes moved; keep watching for
                    // future pressure changes with standard backoff.
                    if (needGrow) {
                        lastKvOffloadedBytes = 0L
                        growBackoffUntilMs = nowMs + stepCooldownMs + retryExtraDelayMs
                    } else if (needShrink) {
                        shrinkBackoffMs = if (shrinkBackoffMs <= 0L) 2000L else minOf(5000L, shrinkBackoffMs * 2L)
                        shrinkBackoffUntilMs = nowMs + shrinkBackoffMs
                        if (shrinkBackoffMs >= 5000L) {
                            shrinkExhausted = true
                        }
                    }
                }
            }
        }
    }

    fun updateElasticCoResidency(coResident: Boolean) {
        val changed = elasticCoResident != coResident
        elasticCoResident = coResident
        if (!coResident) {
            onForeground()
        }
        if (isNativeLoaded()) {
            runCatchingNonCancellation("nativeSetElasticCoResident($coResident)") {
                nativeSetElasticCoResident(coResident)
            }
        }
        startOrStopCoResidentWatcher()
        if (!nativeModelReady || !isPressureMonitoringEnabled()) return
        if (changed || coResident) {
            triggerElasticCheck(coResident, if (coResident) "co_resident" else "foreground_resume")
        }
    }

    internal fun triggerElasticCheck(coResident: Boolean, tag: String) {
        if (!nativeModelReady || !isPressureMonitoringEnabled()) return
        val nowMs = clockMs()
        if (inferenceActive) {
            // Active decode/prefill: notify the decode-owner worker safe point.
            if (coResident) {
                runCatchingNonCancellation("nativePressureNotify($tag)") {
                    nativePressureNotify(nowMs)
                }
            }
            return
        }
        synchronized(jobLock) {
            elasticCheckJob?.cancel()
            elasticCheckJob = ownerScope.launch {
                val selfJob = coroutineContext[Job]
                try {
                    runElasticCheckSteps(coResident, tag, nowMs)
                } finally {
                    synchronized(jobLock) {
                        if (elasticCheckJob === selfJob) {
                            elasticCheckJob = null
                        }
                    }
                }
            }
        }
    }

    private suspend fun runElasticCheckSteps(coResident: Boolean, tag: String, nowMs: Long) {
        if (!nativeModelReady || inferenceActive || !isPressureMonitoringEnabled()) return
        val lowMb = if (coResident) LlamaEngine.PRESSURE_CO_RESIDENT_LOW_MB else LlamaEngine.PRESSURE_STANDALONE_LOW_MB
        val highMb = if (coResident) LlamaEngine.PRESSURE_CO_RESIDENT_HIGH_MB else LlamaEngine.PRESSURE_STANDALONE_HIGH_MB
        val needMb = if (coResident) LlamaEngine.PRESSURE_NEED_MB else LlamaEngine.PRESSURE_STANDALONE_NEED_MB
        var result = runCatchingNonCancellation("elasticCheck($tag) nativePressureStep") {
            nativePressureStep(lowMb, highMb, needMb, stepCooldownMs, nowMs)
        } ?: return
        val logResult: (LongArray) -> Unit = { r ->
            if (r.size >= 7 && r[2] != 0L) {
                val kvTrim = if (r.size >= 10) r[7] else 0L
                val kvOff = if (r.size >= 10) r[8] else 0L
                val tier = if (r.size >= 10) r[9] else 0L
                logInfo(
                    "MoE elastic check ($tag, coResident=$coResident): tier=$tier " +
                        "delta_bytes=${r[2]} kv_trim=$kvTrim kv_offload=$kvOff " +
                        "window_bytes=${r[3]} full_bytes=${r[5]} gen=${r[6]}"
                )
            }
        }
        logResult(result)
        // On foreground resume / post-generate / post-load, multi-stage reverse
        // restore (MoE chunks first, then Flash KV back to RAM) AND multi-step
        // standalone shrink (when MemAvailable sits below the native watermark
        // after a heavy load or prefill) need bounded follow-up steps separated
        // by stepCooldownMs so equilibrium is reached cleanly while idle.
        if (!coResident && result.size >= 7) {
            var zeroDeltaStreak = if (result[2] == 0L) 1 else 0
            val maxSteps = 8
            for (step in 1..maxSteps) {
                val moeShrunk = result[5] > 0L && result[3] < result[5]
                val hasOffloadedKv = result.size >= 10 && result[8] > 0L
                val activelyShrinking = result[2] > 0L
                if (!moeShrunk && !hasOffloadedKv && !activelyShrinking) {
                    break
                }
                if (zeroDeltaStreak >= 2) {
                    break
                }
                delay(stepCooldownMs.toLong() + retryExtraDelayMs)
                if (!nativeModelReady || inferenceActive || elasticCoResident || !isPressureMonitoringEnabled()) {
                    return
                }
                val retryMs = clockMs()
                result = runCatchingNonCancellation("elasticCheck($tag, step=$step) nativePressureStep") {
                    nativePressureStep(lowMb, highMb, needMb, stepCooldownMs, retryMs)
                } ?: return
                if (result.size < 7) break
                logResult(result)
                zeroDeltaStreak = if (result[2] == 0L) zeroDeltaStreak + 1 else 0
            }
        }
    }

    fun attach() {
        nativeModelReady = true
        MoeMemoryPressure.attach(pressureOwner ?: this)
        runCatchingNonCancellation("attach nativeSetElasticCoResident($elasticCoResident)") {
            nativeSetElasticCoResident(elasticCoResident)
        }
        logInfo("MoE pressure owner attached epoch=$pressureEpoch coResident=$elasticCoResident")
        logMoeStats("MoE window stats after load")
        startOrStopCoResidentWatcher()
        if (isPressureMonitoringEnabled()) {
            if (elasticCoResident) {
                triggerElasticCheck(true, "post_load_co_resident")
            } else if (isElasticResizeEnabled()) {
                val availMb = readMemAvailableMb()
                if (availMb in 0 until LlamaEngine.PRESSURE_POST_LOAD_CHECK_MB) {
                    triggerElasticCheck(false, "post_load_standalone")
                }
            }
        }
    }

    fun detach() {
        if (nativeModelReady || pressureEpoch != 0L) {
            logInfo("MoE pressure owner detach; snapshot=${MoeMemoryPressure.snapshot()}")
        }
        nativeModelReady = false
        inBackgroundUiHidden = false
        bgIdleKvOffloaded = false
        cancelBackgroundIdleKvOffload()
        cancelElasticCheck()
        stopWatcher()
        MoeMemoryPressure.detach(pressureOwner ?: this) {
            if (isNativeLoaded()) {
                runCatchingNonCancellation("detach nativePressureCancel") {
                    nativePressureCancel()
                }
            }
        }
    }

    fun shutdown() {
        detach()
        watchScope.cancel()
    }
}
