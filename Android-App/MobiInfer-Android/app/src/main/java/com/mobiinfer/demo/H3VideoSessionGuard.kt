package com.mobiinfer.demo

import androidx.annotation.StringRes
import com.mobiinfer.demo.capability.CompatibilityVerdict
import java.io.File

/**
 * Bounded on-device storage policy for generated MiniMax-H3 video clips under
 * `filesDir/h3_videos/`. Evicts oldest managed `.mp4` files once the directory
 * exceeds either the file-count cap or byte-size budget while always preserving
 * the currently active output file.
 */
internal object H3VideoStoragePolicy {
    const val VIDEO_SUBDIR = "h3_videos"
    const val DEFAULT_MAX_FILES = 10
    const val DEFAULT_MAX_TOTAL_BYTES = 256L * 1024L * 1024L

    data class PruneResult(
        val deletedFiles: Int,
        val deletedBytes: Long,
        val remainingFiles: Int,
        val remainingBytes: Long,
    )

    fun prune(
        dir: File,
        protectedFile: File? = null,
        maxFiles: Int = DEFAULT_MAX_FILES,
        maxTotalBytes: Long = DEFAULT_MAX_TOTAL_BYTES,
    ): PruneResult {
        if (!dir.isDirectory) {
            return PruneResult(0, 0L, 0, 0L)
        }
        val safeMaxFiles = maxFiles.coerceAtLeast(0)
        val safeMaxBytes = maxTotalBytes.coerceAtLeast(0L)
        val canonicalDir = runCatching { dir.canonicalFile }.getOrElse { dir.absoluteFile }
        val protectedCanonical = protectedFile?.let { f ->
            runCatching { f.canonicalFile }.getOrElse { f.absoluteFile }
        }

        val entries = dir.listFiles().orEmpty().mapNotNull { file ->
            if (!file.isFile || !file.name.endsWith(".mp4", ignoreCase = true)) {
                return@mapNotNull null
            }
            val canonical = runCatching { file.canonicalFile }.getOrElse { file.absoluteFile }
            // Ignore symlinks resolving outside h3_videos/.
            if (canonical.parentFile != canonicalDir) {
                return@mapNotNull null
            }
            ManagedClip(
                file = file,
                canonical = canonical,
                bytes = file.length().coerceAtLeast(0L),
                lastModified = file.lastModified(),
            )
        }

        var deletedFiles = 0
        var deletedBytes = 0L
        val live = ArrayList<ManagedClip>(entries.size)

        // First remove empty/stale failed mux outputs (never deleting protectedFile).
        for (entry in entries) {
            val isProtected = protectedCanonical != null && entry.canonical == protectedCanonical
            if (!isProtected && entry.bytes == 0L) {
                if (runCatching { entry.file.delete() }.getOrDefault(false)) {
                    deletedFiles++
                    continue
                }
            }
            live.add(entry)
        }

        var remainingFiles = live.size
        var remainingBytes = live.sumOf { it.bytes }
        if (remainingFiles <= safeMaxFiles && remainingBytes <= safeMaxBytes) {
            return PruneResult(
                deletedFiles = deletedFiles,
                deletedBytes = deletedBytes,
                remainingFiles = remainingFiles,
                remainingBytes = remainingBytes,
            )
        }

        val evictable = live
            .filter { protectedCanonical == null || it.canonical != protectedCanonical }
            .sortedWith(compareBy<ManagedClip>({ it.lastModified }, { it.file.name }))

        for (candidate in evictable) {
            if (remainingFiles <= safeMaxFiles && remainingBytes <= safeMaxBytes) {
                break
            }
            if (runCatching { candidate.file.delete() }.getOrDefault(false)) {
                deletedFiles++
                deletedBytes += candidate.bytes
                remainingFiles--
                remainingBytes = (remainingBytes - candidate.bytes).coerceAtLeast(0L)
            }
        }

        return PruneResult(
            deletedFiles = deletedFiles,
            deletedBytes = deletedBytes,
            remainingFiles = remainingFiles,
            remainingBytes = remainingBytes,
        )
    }

    private data class ManagedClip(
        val file: File,
        val canonical: File,
        val bytes: Long,
        val lastModified: Long,
    )
}

/**
 * Pure JVM-testable admission and lifecycle guards for [H3VideoActivity].
 */
internal object H3VideoSessionGuard {
    enum class BlockReason {
        IMAGE_API_RUNNING_OR_BUSY,
        ENGINE_BUSY,
        LLM_EXTERNAL_API_BUSY,
        CAPABILITY_UNAVAILABLE,
    }

    sealed class StartDecision {
        object Allow : StartDecision()
        data class Blocked(
            val reason: BlockReason,
            @get:StringRes val messageRes: Int,
        ) : StartDecision()
    }

    enum class DestroyAction {
        /** Do not touch the shared ImageEngine singleton or loaded context. */
        NONE,
        /** Register deferred H3 context release until the active native task exits. */
        DEFER_RELEASE_UNTIL_IDLE,
        /** Release only the idle H3 video native context without destroying the singleton. */
        RELEASE_IDLE_VIDEO_CONTEXT,
    }

    fun evaluateStartGate(
        imageApiRunning: Boolean,
        imageApiBusy: Boolean,
        interactiveImageBusy: Boolean,
        imageLeaseActive: Boolean,
        llmExternalApiBusy: Boolean,
        hasImagePolicy: Boolean,
        compatibilityVerdict: CompatibilityVerdict,
    ): StartDecision {
        if (imageApiRunning || imageApiBusy) {
            return StartDecision.Blocked(
                reason = BlockReason.IMAGE_API_RUNNING_OR_BUSY,
                messageRes = R.string.image_api_busy_interactive_conflict,
            )
        }
        if (interactiveImageBusy || imageLeaseActive) {
            return StartDecision.Blocked(
                reason = BlockReason.ENGINE_BUSY,
                messageRes = R.string.image_api_busy_interactive_conflict,
            )
        }
        if (llmExternalApiBusy) {
            return StartDecision.Blocked(
                reason = BlockReason.LLM_EXTERNAL_API_BUSY,
                messageRes = R.string.image_llm_busy_conflict,
            )
        }
        if (!hasImagePolicy || compatibilityVerdict.selectedBackend == null) {
            return StartDecision.Blocked(
                reason = BlockReason.CAPABILITY_UNAVAILABLE,
                messageRes = compatibilityVerdict.notice() ?: R.string.imagegen_backend_unavailable,
            )
        }
        return StartDecision.Allow
    }

    fun decideDestroyAction(
        isChangingConfigurations: Boolean,
        isGenerating: Boolean,
        ownedVideoSession: Boolean,
        imageApiRunning: Boolean,
        imageApiBusy: Boolean,
        hasLoadedH3VideoSession: Boolean = false,
    ): DestroyAction {
        if (isChangingConfigurations) {
            return DestroyAction.NONE
        }
        if (isGenerating) {
            return DestroyAction.DEFER_RELEASE_UNTIL_IDLE
        }
        if (imageApiRunning || imageApiBusy) {
            return DestroyAction.NONE
        }
        if (!ownedVideoSession && !hasLoadedH3VideoSession) {
            return DestroyAction.NONE
        }
        return DestroyAction.RELEASE_IDLE_VIDEO_CONTEXT
    }

    /**
     * Pairs [ImageIdleReleaseController.onDrawStarted] with
     * [ImageIdleReleaseController.onStandaloneDrawFinished] across normal
     * completion, failure, and cancellation so queued low-memory/trim releases
     * and idle TTL timers are never stranded when a loaded H3 context remains.
     */
    fun finalizeIdleReleaseAfterLease(
        drawStarted: Boolean,
        engineLoaded: Boolean,
        engineDestroyed: Boolean,
        onStandaloneDrawFinished: () -> Unit,
    ): Boolean {
        if (!drawStarted || !engineLoaded || engineDestroyed) {
            return false
        }
        onStandaloneDrawFinished()
        return true
    }
}
