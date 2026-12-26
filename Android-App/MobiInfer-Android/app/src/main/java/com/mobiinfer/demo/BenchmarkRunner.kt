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
        val currentLoadedContextSize: Int
        suspend fun clearContext()
        suspend fun setEnableThinkingTransient(enable: Boolean)
        suspend fun resetPerformanceStats()
        fun sendUserPrompt(message: String, predictLength: Int): Flow<String>
        suspend fun readPerformanceStatsSnapshot(): LlamaEngine.NativePerformanceStats
        fun markSettingsChatSetupPending()
    }

    internal data class RunMetadata(
        val modelName: String,
        val modelId: String,
        val backendLabel: String,
        val deviceLabel: String,
        val fallbackContextSize: Int,
        val memoryBudgetMb: Int?,
        val savedThinking: Boolean,
        val speculativeLabel: String?,
        val readPeakRamMb: () -> Int? = { null },
        val readThermalStatus: () -> String? = { null },
        val nanoTime: () -> Long = { System.nanoTime() },
    )

    private class LlamaEngineAdapter(private val engine: LlamaEngine) : BenchmarkEngine {
        override val isModelLoaded: Boolean get() = engine.isModelLoaded
        override val currentLoadedContextSize: Int get() = engine.currentLoadedContextSize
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
        val savedThinking = LlamaEngine.getEnableThinking(appCtx)
        val loadedId = LlamaEngine.loadedModelId ?: LlamaEngine.getSelectedModel(appCtx).id
        val modelInfo = ModelInfo.ALL_KNOWN_MODELS.firstOrNull { it.id == loadedId }
            ?: LlamaEngine.getSelectedModel(appCtx)
        val backendLabel = LlamaEngine.getLoadedBackendDescription()
            .ifBlank { LlamaEngine.getActiveBackendDescription() }
            .ifBlank { LlamaEngine.getActiveBackend().name }
        val deviceLabel = "${Build.MANUFACTURER} ${Build.MODEL} (Android ${Build.VERSION.RELEASE} / SDK ${Build.VERSION.SDK_INT})"
        val memoryBudgetMb = if (modelInfo.expertsDirectory != null) {
            LlamaEngine.getEffectiveMemoryBudgetMb(appCtx)
        } else {
            null
        }
        val speculativeLabel = resolveSpeculativeLabel(appCtx, modelInfo)
        val metadata = RunMetadata(
            modelName = modelInfo.displayName,
            modelId = modelInfo.id,
            backendLabel = backendLabel,
            deviceLabel = deviceLabel,
            fallbackContextSize = LlamaEngine.getContextSize(appCtx),
            memoryBudgetMb = memoryBudgetMb,
            savedThinking = savedThinking,
            speculativeLabel = speculativeLabel,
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
        check(engine.isModelLoaded) { "Model must be loaded and idle before running benchmark" }

        val contextSize = engine.currentLoadedContextSize.takeIf { it > 0 }
            ?: metadata.fallbackContextSize
        val thermalBefore = runSafe { metadata.readThermalStatus() }
        var peakRamMb = runSafe { metadata.readPeakRamMb() } ?: 0

        // Ensure returning to MainActivity cleanly restores the user's chat
        // system prompt and conversation history after this self-test.
        engine.markSettingsChatSetupPending()
        RuntimeLogBuffer.log(
            "benchmark",
            "Starting self-test (model=${metadata.modelId}, backend=${metadata.backendLabel}, max_tokens=$TARGET_DECODE_TOKENS)"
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
            val report = BenchmarkReport.fromStats(
                modelName = metadata.modelName,
                modelId = metadata.modelId,
                backendLabel = metadata.backendLabel,
                deviceLabel = metadata.deviceLabel,
                contextSizeTokens = contextSize,
                memoryBudgetMb = metadata.memoryBudgetMb,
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
                speculativeLabel = metadata.speculativeLabel,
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
            withContext(NonCancellable) {
                try {
                    engine.setEnableThinkingTransient(metadata.savedThinking)
                } catch (_: Throwable) {
                    // Best-effort restore.
                }
                try {
                    if (engine.isModelLoaded) {
                        engine.clearContext()
                    }
                } catch (_: Throwable) {
                    // Best-effort cleanup of benchmark KV state.
                }
                engine.markSettingsChatSetupPending()
            }
        }
    }

    internal fun resolveSpeculativeLabel(context: Context, model: ModelInfo): String? {
        val draftName = model.draftFileName ?: return null
        val draftFile = File(ModelStorage.modelDirFor(context, model), draftName)
        if (!draftFile.isFile || draftFile.length() <= 0L) return null
        return classifySpeculativeLabel(draftName)
    }

    /**
     * Classifies a draft GGUF path/filename into its user-visible speculative
     * decoding label. More specific names (`dflashspine`, `dspine`) must be
     * checked before `dflash` so `DFlashSpine` is not shadowed by `"dflash"`.
     */
    internal fun classifySpeculativeLabel(draftFileName: String): String {
        val lower = draftFileName.lowercase()
        return when {
            lower.contains("dflashspine") -> "DFlashSpine"
            lower.contains("dspine") -> "DSpine2"
            lower.contains("dflash") -> "DFlash2"
            lower.contains("dspark") -> "DSpark"
            else -> "Draft"
        }
    }

    private fun readProcessPeakRamMb(context: Context): Int? {
        val procMb = runSafe {
            val status = File("/proc/self/status").readText()
            BenchmarkReport.parseProcStatusPeakRssMb(status)
        }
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
