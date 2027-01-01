package com.mobiinfer.demo

import com.mobiinfer.demo.model.ExternalMoEPackage
import com.mobiinfer.demo.model.ModelCapabilities
import com.mobiinfer.demo.model.ModelSource
import com.mobiinfer.demo.model.PackageFile
import com.mobiinfer.demo.model.StandardGgufPackage
import com.mobiinfer.demo.model.singleModel

/** Scans and restored snapshots must declare the same packages and backend support. */
internal fun localModelInfo(
    id: String,
    displayName: String,
    ggufFileName: String,
    localRelativePath: String,
    ggufBytes: Long?,
    totalBytes: Long = ggufBytes ?: 0L,
    quant: String,
    architecture: String? = null,
    supportsThinkingFromMetadata: Boolean = false,
    contextLengthFromMetadata: Int? = null,
    acousticFileName: String? = null,
    mmprojFileName: String? = null,
    mmprojOptionalForInference: Boolean = false,
    draftFileName: String? = null,
    draftOptionalForInference: Boolean = false,
    expertsDirectory: String? = null,
    expertsLayerCount: Int = 0,
    localFiles: List<LocalModelFile> = emptyList(),
    localBundleDir: String? = null,
    localSourcePath: String? = null,
): ModelInfo {
    val gguf = PackageFile(ggufFileName, bytes = ggufBytes)
    val projector = mmprojFileName?.let { PackageFile(it, optional = mmprojOptionalForInference) }
    val weights = if (expertsDirectory == null) {
        StandardGgufPackage(
            quant = quant,
            description = ModelDescriptionKey.LOCAL,
            gguf = gguf,
            source = ModelSource(),
            projector = projector,
            acoustic = acousticFileName?.let { PackageFile(it) },
            backends = RuntimeBackend.entries.toSet(),
        )
    } else {
        ExternalMoEPackage(
            quant = quant,
            description = ModelDescriptionKey.LOCAL,
            gguf = gguf,
            source = ModelSource(),
            totalBytes = totalBytes,
            layers = expertsLayerCount,
            expertsDir = expertsDirectory,
            projector = projector,
            draft = draftFileName?.let { PackageFile(it, optional = draftOptionalForInference) },
        )
    }
    val alignedTrainedCtx = contextLengthFromMetadata?.let { raw ->
        val clamped = raw.coerceIn(
            ModelPrefsStore.MIN_CONTEXT_SIZE,
            ModelPrefsStore.MAX_ULTRA_LONG_CONTEXT_SIZE,
        )
        ((clamped / ModelPrefsStore.CONTEXT_SIZE_STEP) * ModelPrefsStore.CONTEXT_SIZE_STEP)
            .coerceAtLeast(ModelPrefsStore.MIN_CONTEXT_SIZE)
    }
    // Do not artificially cap external imported GGUFs at 16K: follow GGUF
    // trained context_length up to 128K (native init_context clamps to
    // llama_model_n_ctx_train, and low-VMEM v73/v75 keeps its hardware cap).
    val contextLimit = alignedTrainedCtx ?: ModelPrefsStore.MAX_ULTRA_LONG_CONTEXT_SIZE
    val capabilities = ModelCapabilities(
        hybridGdn = architecture?.lowercase()?.let { arch ->
            arch.startsWith("qwen35") || arch.startsWith("qwen3.5") ||
                arch.startsWith("qwen3_5") || arch.startsWith("qwen4")
        } == true,
        thinking = supportsThinkingFromMetadata,
        contextLimit = contextLimit,
    )
    return ModelInfo(
        variant = singleModel(id, displayName, weights, capabilities),
        backend = RuntimeBackend.NPU_HEXAGON,
        localRelativePath = localRelativePath,
        localFiles = localFiles,
        localBundleDir = localBundleDir,
        localSourcePath = localSourcePath,
        architecture = architecture,
        supportsThinkingFromMetadata = supportsThinkingFromMetadata,
        contextLengthFromMetadata = contextLengthFromMetadata,
        localTotalBytes = totalBytes,
    )
}
