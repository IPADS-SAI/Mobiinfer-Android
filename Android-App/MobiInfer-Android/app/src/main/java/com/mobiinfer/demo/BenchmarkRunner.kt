package com.mobiinfer.demo

import android.content.Context
import android.os.Build
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.withContext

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

    /**
     * Executes a single clean benchmark pass against the currently loaded model
     * on [Dispatchers.IO], restoring thinking mode and clearing the temporary
     * benchmark KV state in `finally`.
     */
    suspend fun run(
        context: Context,
        engine: LlamaEngine,
        onProgress: (Progress) -> Unit = {},
    ): BenchmarkReport = withContext(Dispatchers.IO) {
        check(engine.isModelLoaded) { "Model must be loaded and idle before running benchmark" }

        val appCtx = context.applicationContext
        val savedThinking = LlamaEngine.getEnableThinking(appCtx)
        val loadedId = LlamaEngine.loadedModelId ?: LlamaEngine.getSelectedModel(appCtx).id
        val modelInfo = ModelInfo.AVAILABLE_MODELS.firstOrNull { it.id == loadedId }
            ?: LlamaEngine.getSelectedModel(appCtx)
        val backendLabel = LlamaEngine.getLoadedBackendDescription()
            .ifBlank { LlamaEngine.getActiveBackendDescription() }
            .ifBlank { LlamaEngine.getActiveBackend().name }
        val deviceLabel = "${Build.MANUFACTURER} ${Build.MODEL} (Android ${Build.VERSION.RELEASE} / SDK ${Build.VERSION.SDK_INT})"
        val contextSize = engine.currentLoadedContextSize.takeIf { it > 0 }
            ?: LlamaEngine.getContextSize(appCtx)
        val memoryBudgetMb = if (modelInfo.expertsDirectory != null) {
            LlamaEngine.getMemoryBudgetMb(appCtx)
        } else {
            null
        }

        // Ensure returning to MainActivity cleanly restores the user's chat
        // system prompt and conversation history after this self-test.
        engine.markSettingsChatSetupPending()
        RuntimeLogBuffer.log("benchmark", "Starting self-test (model=${modelInfo.id}, backend=$backendLabel, max_tokens=$TARGET_DECODE_TOKENS)")

        try {
            onProgress(Progress.Preparing)
            engine.clearContext()
            engine.setEnableThinkingTransient(false)
            engine.resetPerformanceStats()

            onProgress(Progress.Prefilling)
            val startNs = System.nanoTime()
            var firstTokenNs = 0L
            var emittedChunks = 0

            engine.sendUserPrompt(BENCHMARK_PROMPT, predictLength = TARGET_DECODE_TOKENS).collect { chunk ->
                if (chunk.isNotEmpty()) {
                    if (firstTokenNs == 0L) {
                        firstTokenNs = System.nanoTime()
                    }
                    emittedChunks++
                    val ttftMs = ((firstTokenNs - startNs) / 1_000_000L).coerceAtLeast(1L)
                    onProgress(Progress.Decoding(emittedChunks, TARGET_DECODE_TOKENS, ttftMs))
                }
            }

            val endNs = System.nanoTime()
            val totalMs = ((endNs - startNs) / 1_000_000L).coerceAtLeast(1L)
            val ttftMs = if (firstTokenNs > 0L) {
                ((firstTokenNs - startNs) / 1_000_000L).coerceAtLeast(1L)
            } else {
                totalMs
            }

            val stats = engine.readPerformanceStatsSnapshot()
            val report = BenchmarkReport.fromStats(
                modelName = modelInfo.displayName,
                modelId = modelInfo.id,
                backendLabel = backendLabel,
                deviceLabel = deviceLabel,
                contextSizeTokens = contextSize,
                memoryBudgetMb = memoryBudgetMb,
                nativePrefillMs = stats.prefillMs,
                nativePrefillTokens = stats.prefillTokens,
                nativeDecodeMs = stats.decodeMs,
                nativeDecodeTokens = stats.decodeTokens,
                emittedChunks = emittedChunks,
                ttftMs = ttftMs,
                totalMs = totalMs,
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
                    engine.setEnableThinkingTransient(savedThinking)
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
}
