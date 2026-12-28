package com.mobiinfer.demo

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.PowerManager
import android.os.Process
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.withContext
import java.io.File

/**
 * Pure-Kotlin reproducible in-app performance self-test using the currently
 * loaded [LlamaEngine] model without modifying any JNI signatures or
 * persisted user preferences.
 */
object BenchmarkRunner {

    const val TARGET_DECODE_TOKENS = 64

    // Fixed ~220-token deterministic prompt asking for concise numbered technical
    // points so models consistently decode through TARGET_DECODE_TOKENS without
    // early EOS, exercising both cold prefill and steady-state decode.
    val BENCHMARK_PROMPT: String = """
        You are running an on-device mobile inference benchmark. Read the following technical overview and then follow the output instruction exactly.

        Modern mobile neural processors (NPUs) accelerate large language model inference by offloading matrix multiplications, quantized linear projections, attention kernels, and mixture-of-experts routing from general-purpose CPU cores to dedicated vector and tensor execution units. During the prefill stage, the runtime processes all input prompt tokens in parallel batches to populate the key-value cache across transformer layers. Throughput during prefill is primarily compute-bound and benefits from high vector utilization, fast on-chip scratchpad memory, and fused dequantization kernels. During the autoregressive decode stage, the model generates one token at a time while reading active weights and key-value cache entries from unified LPDDR memory. Decode latency is primarily memory-bandwidth-bound, making low-bit weight quantization, sparse expert activation, paged KV memory management, and asynchronous DMA prefetching essential for sustaining smooth interactive speeds on smartphones.

        Output instruction: Write a numbered list from 1 to 12 summarizing key factors that improve on-device LLM prefill and decode speed, keeping each item to one concise sentence.
    """.trimIndent()

    sealed class Progress {
        object Preparing : Progress()
        object Prefilling : Progress()
        data class Decoding(
            val emittedChunks: Int,
            val targetTokens: Int,
            val ttftMs: Long,
        ) : Progress()
    }

    internal interface BenchmarkEngine {
        val isModelLoaded: Boolean
        val loadedModel: LlamaEngine.LoadedModelDiagnostics?
        suspend fun clearContext()
        suspend fun setEnableThinkingTransient(enable: Boolean)
        suspend fun resetPerformanceStats()
        fun sendUserPrompt(message: String, predictLength: Int): Flow<String>
        suspend fun readPerformanceStatsSnapshot(): LlamaEngine.NativePerformanceStats
        fun markSettingsChatSetupPending()
    }

    internal data class RunMetadata(
        val deviceLabel: String,
        val savedThinking: Boolean,
        val readPeakRamMb: () -> Int? = { null },
        val readThermalStatus: () -> String? = { null },
        val nanoTime: () -> Long = { System.nanoTime() },
    )

    private class LlamaEngineAdapter(private val engine: LlamaEngine) : BenchmarkEngine {
        override val isModelLoaded: Boolean get() = engine.isModelLoaded
        override val loadedModel: LlamaEngine.LoadedModelDiagnostics? get() = engine.loadedModelDiagnostics
        override suspend fun clearContext() = engine.clearContext()
        override suspend fun setEnableThinkingTransient(enable: Boolean) =
            engine.setEnableThinkingTransient(enable)
        override suspend fun resetPerformanceStats() = engine.resetPerformanceStats()
        override fun sendUserPrompt(message: String, predictLength: Int): Flow<String> =
            engine.sendUserPrompt(message, predictLength)
        override suspend fun readPerformanceStatsSnapshot(): LlamaEngine.NativePerformanceStats =
            engine.readPerformanceStatsSnapshot()
        override fun markSettingsChatSetupPending() = engine.markSettingsChatSetupPending()
    }

    /**
     * Executes a single clean benchmark pass against the currently loaded model
     * on [Dispatchers.IO], restoring thinking mode and clearing the temporary
     * benchmark KV state in `finally`.
     */
    suspend fun run(
        context: Context,
        engine: LlamaEngine,
        onProgress: (Progress) -> Unit = {},
    ): BenchmarkReport {
        val appCtx = context.applicationContext
        val deviceLabel = "${Build.MANUFACTURER} ${Build.MODEL} (Android ${Build.VERSION.RELEASE} / SDK ${Build.VERSION.SDK_INT})"
        val metadata = RunMetadata(
            deviceLabel = deviceLabel,
            savedThinking = LlamaEngine.getEnableThinking(appCtx),
            readPeakRamMb = { readProcessPeakRamMb(appCtx) },
            readThermalStatus = { readThermalStatusLabel(appCtx) },
        )
        return runWithEngine(LlamaEngineAdapter(engine), metadata, onProgress)
    }

    internal suspend fun runWithEngine(
        engine: BenchmarkEngine,
        metadata: RunMetadata,
        onProgress: (Progress) -> Unit = {},
    ): BenchmarkReport = withContext(Dispatchers.IO) {
        val loaded = checkNotNull(engine.loadedModel?.takeIf { engine.isModelLoaded }) {
            "Model must be loaded and idle before running benchmark"
        }
        val thermalBefore = runSafe { metadata.readThermalStatus() }
        var peakRamMb = runSafe { metadata.readPeakRamMb() } ?: 0

        // Ensure returning to MainActivity cleanly restores the user's chat
        // system prompt and conversation history after this self-test.
        engine.markSettingsChatSetupPending()
        RuntimeLogBuffer.log(
            "benchmark",
            "Starting self-test (model=${loaded.model.id}, backend=${loaded.backendLabel}, max_tokens=$TARGET_DECODE_TOKENS)"
        )

        try {
            onProgress(Progress.Preparing)
            engine.clearContext()
            engine.setEnableThinkingTransient(false)
            engine.resetPerformanceStats()

            onProgress(Progress.Prefilling)
            val startNs = metadata.nanoTime()
            var firstTokenNs = 0L
            var emittedChunks = 0

            engine.sendUserPrompt(BENCHMARK_PROMPT, predictLength = TARGET_DECODE_TOKENS).collect { chunk ->
                if (chunk.isNotEmpty()) {
                    if (firstTokenNs == 0L) {
                        firstTokenNs = metadata.nanoTime()
                    }
                    emittedChunks++
                    val ttftMs = ((firstTokenNs - startNs) / 1_000_000L).coerceAtLeast(1L)
                    onProgress(Progress.Decoding(emittedChunks, TARGET_DECODE_TOKENS, ttftMs))
                }
            }

            val endNs = metadata.nanoTime()
            val totalMs = ((endNs - startNs) / 1_000_000L).coerceAtLeast(1L)
            val ttftMs = if (firstTokenNs > 0L) {
                ((firstTokenNs - startNs) / 1_000_000L).coerceAtLeast(1L)
            } else {
                totalMs
            }

            val postRamMb = runSafe { metadata.readPeakRamMb() } ?: 0
            peakRamMb = maxOf(peakRamMb, postRamMb)
            val thermalAfter = runSafe { metadata.readThermalStatus() }

            val stats = engine.readPerformanceStatsSnapshot()
            if (!engine.isModelLoaded || engine.loadedModel !== loaded) {
                throw CancellationException("Model changed during benchmark")
            }
            val report = BenchmarkReport.fromStats(
                modelName = loaded.model.displayName,
                modelId = loaded.model.id,
                backendLabel = loaded.backendLabel,
                deviceLabel = metadata.deviceLabel,
                contextSizeTokens = loaded.contextSizeTokens,
                memoryBudgetMb = loaded.requestedBudgetMb,
                startupBudgetMb = loaded.startupBudgetMb,
                nativePrefillMs = stats.prefillMs,
                nativePrefillTokens = stats.prefillTokens,
                nativeDecodeMs = stats.decodeMs,
                nativeDecodeTokens = stats.decodeTokens,
                emittedChunks = emittedChunks,
                ttftMs = ttftMs,
                totalMs = totalMs,
                peakRamMb = peakRamMb.takeIf { it > 0 },
                thermalBefore = thermalBefore,
                thermalAfter = thermalAfter,
                speculativeLabel = resolveSpeculativeLabel(loaded.draftFamily),
            )
            RuntimeLogBuffer.log("benchmark", report.toLogLine())
            report
        } catch (e: CancellationException) {
            RuntimeLogBuffer.log("benchmark", "Cancelled")
            throw e
        } catch (e: Throwable) {
            RuntimeLogBuffer.log("benchmark", "Failed: ${e.message ?: e.javaClass.simpleName}")
            throw e
        } finally {
            withContext(NonCancellable) cleanup@{
                if (engine.loadedModel !== loaded) return@cleanup
                try {
                    engine.setEnableThinkingTransient(metadata.savedThinking)
                } catch (_: Throwable) {
                    // Best-effort restore.
                }
                try {
                    if (engine.isModelLoaded && engine.loadedModel === loaded) {
                        engine.clearContext()
                    }
                } catch (_: Throwable) {
                    // Best-effort cleanup of benchmark KV state.
                }
                if (engine.loadedModel === loaded) engine.markSettingsChatSetupPending()
            }
        }
    }

    internal fun resolveSpeculativeLabel(activeFamily: String?): String? =
        when (activeFamily) {
            "draft-dflashspine" -> "DFlashSpine"
            "draft-dspine" -> "DSpine2"
            "draft-dflash" -> "DFlash2"
            "draft-dspark" -> "DSpark"
            "draft-mtp" -> "MTP"
            "draft-eagle3" -> "EAGLE3"
            "draft-simple" -> "Draft"
            else -> null
        }

    private fun readProcessPeakRamMb(context: Context): Int? {
        val procMb = runSafe { BenchmarkReport.readPeakRamMb() }
        val pssMb = runSafe {
            val am = context.getSystemService(ActivityManager::class.java) ?: return@runSafe null
            val info = am.getProcessMemoryInfo(intArrayOf(Process.myPid())).firstOrNull() ?: return@runSafe null
            val totalPssKb = info.totalPss
            if (totalPssKb > 0) (totalPssKb / 1024).coerceAtLeast(1) else null
        }
        return listOfNotNull(procMb, pssMb).maxOrNull()
    }

    internal fun readThermalStatusLabel(context: Context): String? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return null
        return runSafe {
            val pm = context.getSystemService(PowerManager::class.java) ?: return@runSafe null
            BenchmarkReport.formatThermalStatusCode(pm.currentThermalStatus)
        }
    }

    private inline fun <T> runSafe(block: () -> T): T? =
        try {
            block()
        } catch (_: Throwable) {
            null
        }
}
