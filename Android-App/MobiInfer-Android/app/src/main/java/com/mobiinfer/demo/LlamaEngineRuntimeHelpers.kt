package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.InputStream
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.TimeoutException
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Self-contained pure Kotlin runtime helpers extracted from [LlamaEngine]
 * for bounded stream I/O, guarded cleanup dispatch, KV snapshot fallback
 * cleanup, native error formatting, and conversation history packing.
 */
internal object LlamaEngineRuntimeHelpers {

    class NativeCallTimeoutException(
        message: String,
        cause: Throwable,
    ) : RuntimeException(message, cause)

    /**
     * Guards state transitions emitted by loaded-model coordinators
     * ([LlamaGenerationCoordinator], [LlamaVisionPrefillCoordinator],
     * [LlamaSessionCoordinator]) so a late cancellation/error unwind (such as a
     * loopback SSE stream winding down milliseconds after [LlamaEngine.destroy]
     * or [LlamaEngine.unloadModel]) never overwrites an unloaded or destroyed
     * engine back to [LlamaState.ModelReady] or [LlamaState.Error].
     */
    fun shouldApplyLoadedCoordinatorState(
        destroyed: Boolean,
        nativeLoaded: Boolean,
        currentState: LlamaState,
    ): Boolean {
        if (destroyed || !nativeLoaded) return false
        return when (currentState) {
            is LlamaState.Uninitialized,
            is LlamaState.Initializing,
            is LlamaState.Initialized,
            is LlamaState.UnloadingModel -> false
            else -> true
        }
    }

    /**
     * Runs a blocking native call with a hard wall-clock deadline.
     *
     * A stuck FastRPC ioctl cannot be cancelled, so on timeout [onTimedOut]
     * poisons the engine so no later load/unload races with the stranded worker.
     */
    fun <T> withNativeTimeout(
        what: String,
        timeoutSeconds: Long,
        onTimedOut: () -> Unit,
        block: () -> T,
    ): T {
        val worker = Executors.newSingleThreadExecutor { r ->
            Thread(r, "native-$what").apply { isDaemon = true }
        }
        return try {
            val future = worker.submit<T> { block() }
            try {
                future.get(timeoutSeconds, TimeUnit.SECONDS)
            } catch (e: TimeoutException) {
                future.cancel(true)
                onTimedOut()
                throw NativeCallTimeoutException(
                    "$what timed out after ${timeoutSeconds}s. The Hexagon DSP likely " +
                        "rejected the memory layout (device may need a smaller memory budget " +
                        "or is unsupported). Please restart the app.",
                    e,
                )
            } catch (e: ExecutionException) {
                throw (e.cause as? Exception) ?: e
            }
        } finally {
            worker.shutdown()
        }
    }

    data class HistoryRestorePayload(
        val roles: Array<String>,
        val texts: Array<String>,
        val imageCounts: IntArray,
        val images: Array<ByteArray>,
        val bridgeRestore: List<Pair<ChatHistoryTurn, List<ByteArray>>>,
    )

    /**
     * Reads up to [maxBytes] from [input] in fixed chunks without allocating
     * unbounded memory. Returns `null` as soon as the stream exceeds [maxBytes].
     */
    fun readBoundedStreamBytes(
        input: InputStream,
        maxBytes: Int = LlamaEngine.MAX_URI_READ_BYTES,
    ): ByteArray? {
        if (maxBytes < 0) return null
        val out = ByteArrayOutputStream(minOf(maxBytes, 64 * 1024))
        val buffer = ByteArray(16 * 1024)
        var total = 0
        while (true) {
            val n = input.read(buffer)
            if (n < 0) break
            if (n == 0) continue
            if (total > maxBytes - n) {
                return null
            }
            out.write(buffer, 0, n)
            total += n
        }
        return out.toByteArray()
    }

    /**
     * Executes [performCleanUp] without blocking Android's Main thread (preventing ANR)
     * and with a bounded wait on background threads so callers cannot hang indefinitely
     * if a native inference call is still draining on [dispatcher].
     *
     * Returns `true` if cleanup completed synchronously on the calling thread, or `false`
     * if it was dispatched asynchronously onto [scope].
     */
    fun dispatchCleanUpGuarded(
        isMainThread: Boolean,
        timeoutMs: Long,
        dispatcher: CoroutineDispatcher,
        scope: CoroutineScope,
        onAsyncDispatch: (reason: String) -> Unit,
        performCleanUp: (throwOnInvalidState: Boolean) -> Unit,
    ): Boolean {
        if (isMainThread) {
            onAsyncDispatch("main thread")
            scope.launch(NonCancellable + dispatcher) {
                performCleanUp(false)
            }
            return false
        }
        val cleanupClaimed = AtomicBoolean(false)
        val completed = runBlocking {
            withTimeoutOrNull(timeoutMs) {
                withContext(dispatcher) {
                    if (cleanupClaimed.compareAndSet(false, true)) {
                        performCleanUp(true)
                    }
                    true
                }
            }
        }
        if (completed == null) {
            if (cleanupClaimed.get()) {
                // performCleanUp(true) already entered and ran to completion
                // before withContext returned; never enqueue a duplicate cleanup.
                return true
            }
            onAsyncDispatch("timeout (${timeoutMs} ms)")
            scope.launch(NonCancellable + dispatcher) {
                if (cleanupClaimed.compareAndSet(false, true)) {
                    performCleanUp(false)
                }
            }
            return false
        }
        return true
    }

    fun isKvSnapshotFileInFilesDir(fileName: String): Boolean =
        fileName == "index.bin" || fileName.endsWith(".bin") || fileName.endsWith(".tmp")

    fun isKvSnapshotFileInCacheDir(fileName: String): Boolean =
        fileName.endsWith(".kvsnap") ||
            fileName.endsWith(".kvsnap.dft") ||
            fileName.endsWith(".meta") ||
            fileName.contains(".tmp")

    fun clearKvSnapshotsFallback(filesDir: File, cacheDir: File): Boolean {
        val dir = File(filesDir, "kv_snapshots")
        val sysDir = File(cacheDir, "kvsnap")
        if (!dir.exists() && !sysDir.exists()) return true
        return try {
            if (dir.exists()) {
                dir.listFiles()?.forEach { child ->
                    if (child.isFile && isKvSnapshotFileInFilesDir(child.name)) {
                        child.delete()
                    }
                }
            }
            if (sysDir.exists()) {
                sysDir.listFiles()?.forEach { child ->
                    if (child.isFile && isKvSnapshotFileInCacheDir(child.name)) {
                        child.delete()
                    }
                }
            }
            true
        } catch (e: CancellationException) {
            throw e
        } catch (_: Throwable) {
            false
        }
    }

    fun formatNativeErrorSuffix(rawDetail: String?): String {
        val detail = rawDetail?.trim().orEmpty()
        return if (detail.isNotEmpty()) ": $detail" else ""
    }

    fun prependSystemPromptTurnIfNeeded(
        turns: List<ChatHistoryTurn>,
        systemPrompt: String?,
    ): List<ChatHistoryTurn> =
        if (!systemPrompt.isNullOrBlank() && turns.none { it.role == "system" }) {
            listOf(ChatHistoryTurn(role = "system", text = systemPrompt)) + turns
        } else {
            turns
        }

    fun prepareHistoryRestorePayload(
        turns: List<ChatHistoryTurn>,
        readUriBytes: (String) -> ByteArray?,
        onMissingUri: (String) -> Unit = {},
    ): HistoryRestorePayload {
        val roles = ArrayList<String>(turns.size)
        val texts = ArrayList<String>(turns.size)
        val counts = IntArray(turns.size)
        val images = ArrayList<ByteArray>()
        val bridgeRestore = ArrayList<Pair<ChatHistoryTurn, List<ByteArray>>>(turns.size)
        turns.forEachIndexed { index, turn ->
            if (turn.role == "tool") {
                roles.add("user")
                texts.add(ServerFirstChatBridge.wrapToolContentForLegacyUserTurn(turn.toolName, turn.text))
            } else {
                roles.add(turn.role)
                val reasoning = turn.reasoningContent?.trim()
                if (turn.role == "assistant" && !reasoning.isNullOrEmpty()) {
                    val clean = ServerFirstChatBridge.stripThinkBlock(turn.text)
                    texts.add(ServerFirstChatBridge.formatAssistantTextForNativeRestore(clean, reasoning))
                } else {
                    texts.add(turn.text)
                }
            }
            val turnImages = ArrayList<ByteArray>()
            var attached = 0
            for (uriString in turn.imageUris) {
                val bytes = readUriBytes(uriString)
                if (bytes != null) {
                    images.add(bytes)
                    turnImages.add(bytes)
                    attached++
                } else {
                    onMissingUri(uriString)
                }
            }
            counts[index] = attached
            bridgeRestore.add(turn to turnImages)
        }
        return HistoryRestorePayload(
            roles = roles.toTypedArray(),
            texts = texts.toTypedArray(),
            imageCounts = counts,
            images = images.toTypedArray(),
            bridgeRestore = bridgeRestore,
        )
    }
}
