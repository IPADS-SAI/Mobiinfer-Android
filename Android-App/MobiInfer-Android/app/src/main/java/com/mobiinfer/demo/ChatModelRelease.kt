package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive

/** A completed unload call alone is insufficient: native timeouts can make it a no-op. */
internal object ChatModelRelease {
    suspend fun forImage(llama: LlamaEngine, cancelGenerationFirst: Boolean): Boolean =
        confirm(
            unload = {
                if (cancelGenerationFirst) llama.cancelGeneration()
                llama.unloadModel()
            },
            state = { llama.state.value },
            modelId = { LlamaEngine.loadedModelId },
        )

    internal suspend fun confirm(
        unload: suspend () -> Unit,
        state: () -> LlamaState,
        modelId: () -> String?,
    ): Boolean {
        currentCoroutineContext().ensureActive()
        val released = try {
            unload()
            state() is LlamaState.Initialized && modelId() == null
        } catch (e: CancellationException) {
            throw e
        } catch (_: Exception) {
            false
        }
        // Native unload runs non-cancellably. Never start another load after cancellation.
        currentCoroutineContext().ensureActive()
        return released
    }
}
