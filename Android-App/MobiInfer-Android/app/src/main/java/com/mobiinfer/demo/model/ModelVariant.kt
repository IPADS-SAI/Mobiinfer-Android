package com.mobiinfer.demo.model

import com.mobiinfer.demo.ExtraFileSource
import com.mobiinfer.demo.ModelDescriptionKey
import com.mobiinfer.demo.ModelTierLabelKey
import com.mobiinfer.demo.RuntimeBackend

data class ModelCapabilities(
    val hybridGdn: Boolean = false,
    val thinking: Boolean = false,
    val ultraLongContext: Boolean = false,
    val streamingMillionContext: Boolean = false,
    val fixedExpertWindow: Boolean = false,
    val video: Boolean = false,
    val supportsDuplex: Boolean = false,
    val contextLimit: Int? = null,
    val minicpmvVersion: Int = 0,
)

data class ModelFamily(
    val id: String,
    val title: String,
    val capabilities: ModelCapabilities = ModelCapabilities(),
    val imageTokens: IntRange = -1..-1,
    val imageScale: Float = 0.5f,
)

/** The saved selection is stable even when a backend needs a different quantization. */
data class ModelVariant(
    val family: ModelFamily,
    val id: String,
    val packages: List<ModelPackage>,
    val retired: Boolean = false,
    val capabilities: ModelCapabilities = family.capabilities,
) {
    val byBackend: Map<RuntimeBackend, ModelPackage> = buildMap {
        require(packages.isNotEmpty()) { "No packages for $id" }
        for (pkg in packages) {
            require(pkg.backends.isNotEmpty()) { "No target backend for $id (${pkg.quant})" }
            for (backend in pkg.backends) {
                require(put(backend, pkg) == null) { "Ambiguous $backend packages for $id" }
            }
        }
    }
}

internal fun ModelFamily.variant(
    id: String, vararg packages: ModelPackage, capabilities: ModelCapabilities = this.capabilities,
) = ModelVariant(this, id, packages.toList(), capabilities = capabilities)

internal fun singleModel(
    id: String, title: String, weights: ModelPackage,
    capabilities: ModelCapabilities = ModelCapabilities(),
    imageTokens: IntRange = -1..-1, imageScale: Float = 0.5f,
) = ModelFamily(id, title, capabilities, imageTokens, imageScale).variant(id, weights)

data class PackageFile(
    val path: String,
    val sha256: String? = null,
    val optional: Boolean = false,
    val bytes: Long? = null,
    val md5: String? = null,
    val remotePath: String = path,
    val hfPath: String? = null,
    val directUrl: String? = null,
)

data class ModelSource(
    val msRepo: String? = null,
    val hfRepo: String? = null,
    val msBranch: String = "master",
    val hfBranch: String = "main",
    val hfSubdir: String? = null,
)

sealed interface ModelPackage {
    val backends: Set<RuntimeBackend>
    val quant: String
    val label: String get() = quant
    val tier: ModelTierLabelKey? get() = null
    val description: ModelDescriptionKey
    val storageDir: String? get() = null
    val gguf: PackageFile
    val projector: PackageFile? get() = null
    val audioFileName: String? get() = null
    val ttsFileName: String? get() = null
    val projectorFileName: String? get() = null
    val token2wavDir: String? get() = null
    val source: ModelSource
    val totalBytes: Long
}

data class DuplexVisionFiles(val fastQ8: String, val paddedF16: String, val legacyF16: String) {
    val preferred = listOf(fastQ8, paddedF16, legacyF16)
}

/** External experts are Hexagon-tiled. Their GGUF alone is not a portable model. */
data class ExternalMoEPackage(
    override val quant: String,
    override val description: ModelDescriptionKey,
    override val gguf: PackageFile,
    override val source: ModelSource,
    override val totalBytes: Long,
    val layers: Int,
    override val tier: ModelTierLabelKey? = null,
    override val label: String = quant,
    override val projector: PackageFile? = null,
    val draft: PackageFile? = null,
    val expertsSha256: String? = null,
    val expertsDir: String = "experts-htp-tiled",
    val manifest: String = "SHA256SUMS",
    val supplementalDraftSha256: String? = null,
    val bundleSidecars: List<PackageFile> = emptyList(),
    override val audioFileName: String? = null,
    override val ttsFileName: String? = null,
    override val projectorFileName: String? = null,
    override val token2wavDir: String? = null,
    val duplexVisionFiles: DuplexVisionFiles? = null,
) : ModelPackage {
    override val backends = setOf(RuntimeBackend.NPU_HEXAGON)
}

data class StandardGgufPackage(
    override val quant: String,
    override val description: ModelDescriptionKey,
    override val gguf: PackageFile,
    override val source: ModelSource,
    override val tier: ModelTierLabelKey? = null,
    override val storageDir: String? = null,
    override val projector: PackageFile? = null,
    val acoustic: PackageFile? = null,
    override val backends: Set<RuntimeBackend> = setOf(RuntimeBackend.GPU_VULKAN, RuntimeBackend.CPU),
) : ModelPackage {
    override val totalBytes = (gguf.bytes ?: 0L) + (projector?.bytes ?: 0L) + (acoustic?.bytes ?: 0L)
}

data class ImagePackage(
    override val description: ModelDescriptionKey,
    override val gguf: PackageFile,
    override val source: ModelSource,
    val steps: Int,
    val cfg: Float,
    val extraBytes: Map<String, Long>,
    val extraSources: Map<String, ExtraFileSource> = emptyMap(),
    val audioVaeFileName: String? = null,
    val llmVisionFileName: String? = null,
    val weightsOverrideFileName: String? = null,
) : ModelPackage {
    override val backends = setOf(RuntimeBackend.NPU_HEXAGON)
    override val quant = ""
    override val totalBytes = 0L // Size depends on which shared accessories are already installed.
}
