package com.mobiinfer.demo

import android.content.Context
import com.mobiinfer.demo.model.ExternalMoEPackage
import com.mobiinfer.demo.model.ImagePackage
import com.mobiinfer.demo.model.ModelCatalog
import com.mobiinfer.demo.model.ModelResolver
import com.mobiinfer.demo.model.ModelVariant
import com.mobiinfer.demo.model.PackageFile
import com.mobiinfer.demo.model.StandardGgufPackage
import com.mobiinfer.demo.model.definitions.DEFAULT_CHECKPOINT
import com.mobiinfer.demo.model.definitions.PORTABLE_DEFAULT_ID
import com.mobiinfer.demo.model.definitions.QWEN4_DEFAULT_ID
import java.io.File

/** Active inference accelerator selected at native backend init time. */
enum class RuntimeBackend(val badge: String) {
    NPU_HEXAGON("NPU"),
    GPU_VULKAN("GPU"),
    CPU("CPU");

    val isHexagonNpu: Boolean
        get() = this == NPU_HEXAGON

    companion object {
        fun fromNativeCode(code: String?): RuntimeBackend = when (code?.uppercase()) {
            "NPU_HEXAGON" -> NPU_HEXAGON
            "GPU_VULKAN" -> GPU_VULKAN
            else -> CPU
        }
    }
}

data class ExtraFileSource(
    val msRepo: String? = null,
    val hfRepo: String? = null,
    val msBranch: String = "master",
    val hfBranch: String = "main",
    val remotePath: String,
)

internal fun shouldShowChatWebSearchToggle(model: ModelInfo?): Boolean =
    model != null && !model.isImage && !model.isH3Video && !model.isTts

/** One selected tier on one backend. No independent copies of the package metadata. */
data class ModelInfo(
    val variant: ModelVariant,
    val backend: RuntimeBackend,
    val localRelativePath: String? = null,
    val localFiles: List<LocalModelFile> = emptyList(),
    val localSourcePath: String? = null,
    val localBundleDir: String? = null,
    val architecture: String? = null,
    val supportsThinkingFromMetadata: Boolean = false,
    val contextLengthFromMetadata: Int? = null,
    val localTotalBytes: Long? = null,
) {
    val isLocal get() = localRelativePath != null
    val weights = variant.byBackend.getValue(backend)
    val id get() = variant.id
    val family get() = variant.family
    val retired get() = variant.retired
    val capabilities get() = variant.capabilities
    val effectiveDirName get() = weights.storageDir ?: id
    val descriptionResName get() = weights.description.resName
    val backendBadge = when {
        weights is ImagePackage || weights is StandardGgufPackage && backend.isHexagonNpu -> null
        else -> backend.badge
    }
    val displayName = when {
        isLocal && backend.isHexagonNpu -> family.title
        isLocal -> "${family.title.removeSuffix(")")}, $backendBadge)"
        weights is ImagePackage -> family.title
        backendBadge == null -> "${family.title} (${weights.label})"
        else -> "${family.title} (${weights.label}, $backendBadge)"
    }

    fun isSupportedOn(backend: RuntimeBackend): Boolean = backend in variant.byBackend

    /** Only entries with distinct tiled and standard packages have a sibling. */
    val standardVariant: StandardGgufPackage?
        get() = if (variant.byBackend[RuntimeBackend.NPU_HEXAGON] is ExternalMoEPackage)
            variant.byBackend[RuntimeBackend.CPU] as? StandardGgufPackage else null

    fun resolvedForBackend(backend: RuntimeBackend): ModelInfo =
        if (this.backend == backend) this else copy(backend = backend)

    fun getDescription(context: Context): String =
        if (isLocal) {
            listOfNotNull(
                if (expertsDirectory != null) "Hexagon" else "GGUF", architecture, quant.takeIf { it.isNotBlank() },
                draftFileName?.let { "DSpark" }, mmprojFileName?.let { "mmproj" },
                formatApproxStorageSize(installedBytes),
            ).joinToString(" · ")
        } else {
            val description = context.getString(ModelTextCatalog.descriptionRes(weights.description)).replace("%%", "%")
            if (" GB" in description || " MB" in description || totalBytes <= 0L) description
            else listOfNotNull(description, formatApproxStorageSize(totalBytes)).joinToString(" · ")
        }

    val gguf = weights.gguf
    val projector = weights.projector
    val acoustic = (weights as? StandardGgufPackage)?.acoustic
    val ggufFileName = gguf.path
    val ggufRemotePath get() = gguf.remotePath
    val ggufBytes get() = gguf.bytes
    val ggufMd5 get() = gguf.md5
    val mmprojFileName = projector?.path
    val mmprojRemotePath get() = projector?.remotePath
    val mmprojBytes get() = projector?.bytes
    val mmprojSha256 get() = projector?.sha256
    val mmprojOptionalForInference get() = projector?.optional == true
    val acousticFileName = acoustic?.path
    val acousticRemotePath get() = acoustic?.remotePath
    val acousticBytes get() = acoustic?.bytes

    val msRepo get() = weights.source.msRepo
    val hfRepo get() = weights.source.hfRepo
    val msBranch get() = weights.source.msBranch
    val hfBranch get() = weights.source.hfBranch
    val hfSubdir get() = weights.source.hfSubdir
    val hasRemoteSources get() = !hfRepo.isNullOrBlank() || !msRepo.isNullOrBlank()
    val hasDirectUrls: Boolean
        get() = if (isTextOnly) !gguf.directUrl.isNullOrBlank()
        else !gguf.directUrl.isNullOrBlank() && (projector == null || !projector.directUrl.isNullOrBlank())
    val totalBytes get() = localTotalBytes ?: weights.totalBytes

    private val moe = weights as? ExternalMoEPackage
    // Profile matching uses the registered expert quantization. The selected file uses weights.quant.
    val quant = if (isLocal) weights.quant else (variant.byBackend[RuntimeBackend.NPU_HEXAGON] as? ExternalMoEPackage)?.quant.orEmpty()
    val duplexVisionFiles get() = moe?.duplexVisionFiles

    internal fun isFastDuplexVisionPath(path: String): Boolean =
        duplexVisionFiles?.fastQ8?.let { File(it).name.equals(File(path).name, ignoreCase = true) } == true

    val expertsDirectory = moe?.expertsDir
    val expertsLayerCount get() = moe?.layers ?: 0
    val expertsManifestSha256 get() = moe?.expertsSha256
    val bundleManifestFile = if (isLocal) null else moe?.manifest
    val draftBytes get() = moe?.draft?.bytes
    val draftFileName = moe?.draft?.path
    val draftSha256 get() = moe?.draft?.sha256
    val draftOptionalForInference get() = moe?.draft?.optional == true
    val supplementalDraftSha256 get() = moe?.supplementalDraftSha256
    val bundleSidecars: List<PackageFile> get() = moe?.bundleSidecars.orEmpty()

    private val normalizedHfSubdir: String? =
        hfSubdir?.trim()?.trim('/')?.takeIf { it.isNotEmpty() }

    private val hfPathOverrides: Map<String, String> = buildMap {
        fun register(file: PackageFile?) {
            val hf = file?.hfPath ?: return
            put(file.path, hf)
            if (file.remotePath != file.path) put(file.remotePath, hf)
        }
        register(gguf)
        register(projector)
        register(acoustic)
        register(moe?.draft)
        for (sidecar in bundleSidecars) {
            register(sidecar)
        }
    }

    private val hfManifestPathToLocal: Map<String, String> = buildMap {
        fun register(file: PackageFile?) {
            val hf = file?.hfPath ?: return
            put(hf, file.path)
            val subdir = normalizedHfSubdir
            if (subdir != null && hf.startsWith("$subdir/")) {
                put(hf.removePrefix("$subdir/"), file.path)
            }
        }
        register(gguf)
        register(projector)
        register(acoustic)
        register(moe?.draft)
        for (sidecar in bundleSidecars) {
            register(sidecar)
        }
    }

    internal fun hfRemotePathFor(localPath: String): String {
        hfPathOverrides[localPath]?.let { return it }
        val subdir = normalizedHfSubdir ?: return localPath
        val cleanLocal = localPath.trimStart('/')
        return if (cleanLocal.isEmpty()) localPath else "$subdir/$cleanLocal"
    }

    internal fun localPathForHfManifestEntry(manifestPath: String): String =
        hfManifestPathToLocal[manifestPath] ?: manifestPath

    internal fun missingRequiredDraftFile(bundle: File) = moe?.draft?.missingFrom(bundle)
    internal fun missingRequiredMmprojFile(bundle: File): File? {
        val proj = projector ?: return null
        if (proj.optional) return null
        if (isOmni && ModelStorage.resolveEffectiveMmprojPath(bundle, this) != null) return null
        return proj.missingFrom(bundle)
    }

    private fun PackageFile.missingFrom(bundle: File): File? =
        if (optional) null else File(bundle, path).takeUnless { ModelStorage.isCompleteModelFile(it) }

    val audioFileName get() = weights.audioFileName
    val ttsFileName get() = weights.ttsFileName
    val projectorFileName get() = weights.projectorFileName
    val token2wavDir get() = weights.token2wavDir
    val supportsDuplex get() = capabilities.supportsDuplex
    val isOmni get() = audioFileName != null || ttsFileName != null || supportsDuplex
    val isTextOnly get() = projector == null && acoustic == null && !isOmni
    val isTts get() = acoustic != null
    val imageMinTokens get() = family.imageTokens.first
    val imageMaxTokens get() = family.imageTokens.last
    val defaultImageScaleFactor get() = family.imageScale
    val hasFixedExpertWindow get() = capabilities.fixedExpertWindow
    val supportsVideo get() = capabilities.video
    val isHybridGdn get() = capabilities.hybridGdn
    val supportsUltraLongContext get() = capabilities.ultraLongContext
    val supportsThinking get() = capabilities.thinking && !isImage && !isH3Video && !isTts
    val maxContextSize get() = capabilities.contextLimit ?: when {
        supportsUltraLongContext -> LlamaEngine.MAX_ULTRA_LONG_CONTEXT_SIZE
        isHybridGdn -> LlamaEngine.MAX_LONG_CONTEXT_SIZE
        else -> LlamaEngine.MAX_CONTEXT_SIZE
    }

    private val image = weights as? ImagePackage
    val isImage get() = image != null
    val isH3Video get() = image?.audioVaeFileName != null
    val audioVaeFileName = image?.audioVaeFileName
    val llmVisionFileName = image?.llmVisionFileName
    val weightsOverrideFileName = image?.weightsOverrideFileName
    val defaultSteps = image?.steps
    val defaultCfg = image?.cfg
    val extraFileBytes = image?.extraBytes.orEmpty()
    val extraFileSources = image?.extraSources.orEmpty()
    val extraFiles = extraFileBytes.keys.toList()

    // Bundles have a pinned size. Standalone files may share already-installed accessories.
    val installedBytes: Long = if (moe != null || isLocal) totalBytes else
        (ggufBytes ?: 0L) + (mmprojBytes ?: 0L) + (acousticBytes ?: 0L) + extraFileBytes.values.sum()

    fun downloadBytes(sharedExtraBytes: Long): Long =
        if (moe != null) installedBytes else (installedBytes - sharedExtraBytes).coerceAtLeast(0L)

    companion object {
        const val DEFAULT_IMAGE_MODEL_ID = DEFAULT_CHECKPOINT

        // Cache the immutable bindings only. Installation state is queried afresh below.
        private val modelsByBackend = RuntimeBackend.entries.associateWith { backend ->
            ModelCatalog.variants.mapNotNull { ModelResolver.resolve(it, backend) }.associateBy { it.id }
        }

        /** The unfiltered registry uses the Hexagon package when available, preserving saved IDs. */
        val ALL_KNOWN_MODELS = ModelCatalog.variants.map { variant ->
            val primary = RuntimeBackend.NPU_HEXAGON.takeIf { it in variant.byBackend }
                ?: variant.byBackend.keys.first()
            modelsByBackend.getValue(primary).getValue(variant.id)
        }
        val AVAILABLE_MODELS = ALL_KNOWN_MODELS.filterNot { it.retired }
        val RETIRED_MODELS = ALL_KNOWN_MODELS.filter { it.retired }
        val DEFAULT_MODEL = AVAILABLE_MODELS.first { it.id == QWEN4_DEFAULT_ID }

        /** Old tiers remain usable/deletable on upgrade, but are never offered for fresh downloads. */
        fun availableModelsFor(
            backend: RuntimeBackend,
            includeInstalledRetired: ((ModelInfo) -> Boolean)? = null,
        ): List<ModelInfo> = buildList {
            val bound = modelsByBackend.getValue(backend).values
            bound.filterNotTo(this) { it.retired }
            addAll(ScannedModelRegistry.availableModelsFor(backend))
            if (includeInstalledRetired != null) {
                bound.filterTo(this) { it.retired && includeInstalledRetired(it) }
            }
        }

        fun defaultModelFor(backend: RuntimeBackend): ModelInfo {
            val preferred = if (backend.isHexagonNpu) QWEN4_DEFAULT_ID else PORTABLE_DEFAULT_ID
            return findModelFor(preferred, backend) ?: availableModelsFor(backend).first()
        }

        fun findModelFor(
            modelId: String?,
            backend: RuntimeBackend,
            includeRetired: Boolean = false,
        ): ModelInfo? {
            if (modelId.isNullOrBlank()) return null
            if (ModelCatalog[modelId] != null) {
                return modelsByBackend.getValue(backend)[modelId]?.takeIf { includeRetired || !it.retired }
            }
            val local = ScannedModelRegistry.findById(modelId) ?: legacyScannedModelForId(modelId)
            return local?.takeIf { it.isSupportedOn(backend) }?.resolvedForBackend(backend)
        }

        /**
         * Maps the old catalog ids for locally dropped Qwen3.5 GGUFs to the
         * dynamic scanned entry with the same file name, so an existing
         * selection survives the switch to pure directory scanning.
         */
        private fun legacyScannedModelForId(modelId: String): ModelInfo? {
            val fileName = when (modelId) {
                "qwen35-4b" -> "qwen3-5-4B-Q4_K_M.gguf"
                "qwen35-9b" -> "Qwen3.5-9B-UD-Q4_K_XL.gguf"
                else -> return null
            }
            return ScannedModelRegistry.models().firstOrNull {
                it.ggufFileName.equals(fileName, ignoreCase = true)
            }
        }

        /** Protect active packages across backend switches, including CPU/GPU sibling folders. */
        fun knownStorageDirNames(activeBackend: RuntimeBackend? = null): Set<String> = buildSet {
            for (variant in ModelCatalog.variants) {
                if (variant.retired && activeBackend != null && activeBackend !in variant.byBackend) continue
                variant.packages.mapTo(this) { it.storageDir ?: variant.id }
            }
        }

        fun formatApproxStorageSize(bytes: Long): String? {
            if (bytes <= 0L) return null
            return if (bytes >= 1_000_000_000L) {
                String.format(java.util.Locale.US, "~%.1f GB", bytes / 1_000_000_000.0)
            } else {
                val mb = ((bytes + 500_000L) / 1_000_000L).coerceAtLeast(1L)
                "~$mb MB"
            }
        }
    }
}
