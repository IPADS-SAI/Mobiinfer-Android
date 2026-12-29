package com.mobiinfer.demo

import android.app.ActivityManager
import android.content.Context
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/**
 * Coordinates opportunistic background prewarming of deferred vision (`mmproj`)
 * weights on Hexagon NPU MoE models for [LlamaEngine].
 *
 * Isolates the IO coroutine scope, deduplication flag, memory-availability probe,
 * and dual-stack lease handoff from [LlamaEngine].
 */
internal class LlamaVisionPrewarmCoordinator(
    private val context: Context,
    private val isDestroyed: () -> Boolean,
    private val isNativeLoaded: () -> Boolean,
    private val isNativeCallTimedOut: () -> Boolean,
    private val isHexagonNpuMoe: () -> Boolean,
    private val isLoadedModelMoe: () -> Boolean,
    private val isLocalApiUserExposed: () -> Boolean,
    private val hasDeferredVisionOnServer: () -> Boolean,
    private val isVisionLoadedOnServer: () -> Boolean,
    private val markVisionLoadedOnServer: () -> Unit,
    private val isEngineReady: () -> Boolean,
    private val prewarmTarget: () -> ModelInfo?,
    private val loopbackPort: () -> Int,
    private val loopbackToken: () -> String,
    private val withLlmLease: suspend (isTargetMoe: Boolean, exposingExternalApi: Boolean, block: suspend () -> Unit) -> Unit,
    private val syncVisionTokenLimits: suspend () -> Unit,
    private val prewarmRequest: suspend (port: Int, token: String) -> LocalServerChatClient.VisionPrewarmResult? =
        { port, token -> LocalServerChatClient.prewarmVision(port = port, internalToken = token) },
    private val isImageStackActiveOrResident: () -> Boolean = {
        DualStackArbitrator.isProcessImageBusy() || DualStackArbitrator.isProcessImageLoaded()
    },
    private val readMemoryAvailability: () -> Pair<Long, Boolean> = {
        val memInfo = ActivityManager.MemoryInfo()
        val hasMemInfo = try {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
            if (am != null) {
                am.getMemoryInfo(memInfo)
                true
            } else {
                false
            }
        } catch (_: Throwable) {
            false
        }
        (if (hasMemInfo) memInfo.availMem else -1L) to (hasMemInfo && memInfo.lowMemory)
    },
    dispatcher: CoroutineDispatcher = Dispatchers.IO,
    private val logDebug: (String) -> Unit = { Log.d(TAG, it) },
    private val logInfo: (String) -> Unit = { Log.i(TAG, it) },
    private val logWarn: (String, Throwable) -> Unit = { msg, err -> Log.w(TAG, msg, err) },
    private val logRuntime: (String) -> Unit = { RuntimeLogBuffer.log("vision", it) },
    private val runtimeCapabilitiesProvider: () -> RuntimeCapabilities? = { LlamaEngine.runtimeCapabilities },
    private val isBackendProbed: () -> Boolean = { LlamaEngine.isBackendProbed() || isNativeLoaded() },
    private val quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
    private val isTtsStackResident: () -> Boolean = {
        TtsEngine.isLoadedProcessWide() || TtsEngine.isBusyProcessWide()
    },
) {
    private val scope = CoroutineScope(dispatcher + SupervisorJob())
    private val activeJob = AtomicReference<Job?>(null)
    private val inFlight = AtomicBoolean(false)

    fun isInFlight(): Boolean = inFlight.get()

    fun prewarmAsync(
        reason: String,
        isCallerBusy: Boolean = false,
        isImageMode: Boolean = false,
    ) {
        if (isDestroyed() || !isNativeLoaded() || isNativeCallTimedOut()) return
        val expected = prewarmTarget() ?: return
        if (isImageStackActiveOrResident()) {
            logDebug("Vision mmproj prewarm skipped ($reason): image stack active or resident")
            return
        }
        val (availMemBytes, lowMemory) = readMemoryAvailability()
        val port = loopbackPort()
        val token = loopbackToken()
        val decision = VisionPrewarmPolicy.evaluate(
            isHexagonNpuMoe = isHexagonNpuMoe(),
            hasDeferredVision = hasDeferredVisionOnServer(),
            visionAlreadyLoaded = isVisionLoadedOnServer(),
            inFlight = inFlight.get(),
            engineReady = isEngineReady(),
            isCallerBusy = isCallerBusy,
            isImageMode = isImageMode,
            loopbackPort = port,
            internalToken = token,
            availMemBytes = availMemBytes,
            lowMemory = lowMemory,
        )
        if (decision is VisionPrewarmPolicy.Decision.Skip) {
            logDebug("Vision mmproj prewarm skipped ($reason): ${decision.reason}")
            return
        }
        val arbDecision = evaluateArbitration(availMemBytes, lowMemory)
        if (!arbDecision.isPermitted) {
            logDebug("Vision mmproj prewarm skipped ($reason): ${arbDecision.formatDiagnosticSummary()}")
            return
        }
        if (!inFlight.compareAndSet(false, true)) {
            logDebug("Vision mmproj prewarm skipped ($reason): in_flight")
            return
        }
        // A lazy switch can leave the last model and server resident. Neither
        // an old id nor a reused loopback port is enough to authorize prewarm.
        fun stillCurrent(): Boolean {
            if (!isEngineReady() || prewarmTarget() !== expected ||
                loopbackPort() != port || loopbackToken() != token
            ) return false
            val (curAvail, curLow) = readMemoryAvailability()
            return evaluateArbitration(curAvail, curLow).isPermitted
        }
        val job = scope.launch(start = CoroutineStart.LAZY) {
            val startMs = System.currentTimeMillis()
            try {
                // Opportunistic background optimization: never evict a warm ImageEngine,
                // and hold an LLM lease across syncVisionTokenLimits + ENSURE_MMPROJ so
                // neither :8081 Image API nor interactive draws can race onto HTP0.
                if (isImageStackActiveOrResident()) {
                    logDebug("Vision mmproj prewarm ($reason) skipped: image stack active or resident")
                    return@launch
                }
                if (!stillCurrent()) return@launch
                withLlmLease(isLoadedModelMoe(), isLocalApiUserExposed()) {
                    if (!stillCurrent()) return@withLlmLease
                    syncVisionTokenLimits()
                    if (!stillCurrent()) return@withLlmLease
                    val result = prewarmRequest(port, token)
                    val wallMs = (System.currentTimeMillis() - startMs).coerceAtLeast(0L)
                    if (result?.isReady == true &&
                        stillCurrent() &&
                        hasDeferredVisionOnServer()
                    ) {
                        markVisionLoadedOnServer()
                    }
                    val statusLabel = result?.status ?: "error"
                    val reasonSuffix = result?.reason?.takeIf { it.isNotEmpty() }?.let { " reason=$it" }.orEmpty()
                    logInfo(
                        "Vision mmproj prewarm ($reason): status=$statusLabel prewarmed=${result?.prewarmed ?: false} " +
                            "nativeMs=${result?.elapsedMs ?: 0L} wallMs=${wallMs}$reasonSuffix"
                    )
                    logRuntime(
                        "Prewarm ($reason): status=$statusLabel nativeMs=${result?.elapsedMs ?: 0L} wallMs=${wallMs}$reasonSuffix"
                    )
                }
            } catch (e: CancellationException) {
                logDebug("Vision mmproj prewarm ($reason) cancelled")
                throw e
            } catch (e: DualStackBusyException) {
                logDebug("Vision mmproj prewarm ($reason) skipped: ${e.message}")
            } catch (t: Throwable) {
                logWarn("Vision mmproj prewarm ($reason) failed cleanly", t)
            }
        }
        job.invokeOnCompletion {
            activeJob.compareAndSet(job, null)
            inFlight.set(false)
        }
        activeJob.set(job)
        if (isDestroyed()) {
            cancel()
            return
        }
        job.start()
    }

    private fun evaluateArbitration(
        availMemBytes: Long,
        lowMemory: Boolean,
    ): EngineCapabilityArbitrator.ArbitrationDecision {
        val imageResident = isImageStackActiveOrResident()
        val ttsResident = isTtsStackResident()
        return EngineCapabilityArbitrator.evaluateVisionPrewarm(
            runtime = runtimeCapabilitiesProvider(),
            probed = isBackendProbed(),
            memory = EngineCapabilityArbitrator.LiveMemorySignal(
                availableRamBytes = availMemBytes,
                lowMemory = lowMemory,
            ),
            stacks = EngineCapabilityArbitrator.ActiveStacksSnapshot(
                imageLoaded = imageResident,
                imageBusy = imageResident,
                ttsLoaded = ttsResident,
                ttsBusy = ttsResident,
            ),
            quarantine = quarantine,
        )
    }

    fun cancel() {
        activeJob.getAndSet(null)?.cancel()
    }

    fun shutdown() {
        cancel()
        scope.cancel()
    }

    companion object {
        private const val TAG = "LlamaVisionPrewarm"
    }
}
