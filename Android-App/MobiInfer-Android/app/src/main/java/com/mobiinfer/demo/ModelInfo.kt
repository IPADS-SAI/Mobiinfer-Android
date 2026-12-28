package com.mobiinfer.demo

import android.content.Context
import java.io.File

/** Active inference accelerator selected at native backend init time. */
enum class RuntimeBackend {
    NPU_HEXAGON,
    GPU_VULKAN,
    CPU;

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

/**
 * Un-tiled standard GGUF repository paired with a Hexagon-tiled NPU bundle.
 *
 * On devices without a Qualcomm Snapdragon Hexagon NPU (`HTP0`), [ModelInfo]
 * resolves to this variant so the downloader pulls standard un-tiled weights
 * usable by the mobile Vulkan GPU or ARM CPU backend instead of HTP-tiled
 * expert packs.
 */
data class ExtraFileSource(
    val msRepo: String? = null,
    val hfRepo: String? = null,
    val msBranch: String = "master",
    val hfBranch: String = "main",
    val remotePath: String,
)

data class StandardWeightVariant(
    val msRepo: String,
    val hfRepo: String? = null,
    val msBranch: String = "master",
    val hfBranch: String = "main",
    val ggufFileName: String,
    val ggufBytes: Long? = null,
    val ggufMd5: String? = null,
    val mmprojFileName: String? = null,
    val mmprojBytes: Long? = null,
    val mmprojMd5: String? = null,
    val totalBytes: Long = 0L,
    val bundleManifestFile: String? = null,
    val displayNameGpu: String? = null,
    val displayNameCpu: String? = null,
    val descriptionResName: String? = null,
)

/**
 * Metadata for a downloadable MiniCPM-V variant.
 *
 * Source-of-truth for download URLs: HuggingFace ([hfRepo]) and ModelScope
 * ([msRepo]) are both registered for every model, and `LlamaEngine`'s
 * downloader runs them in a **race**: both GETs are launched in parallel and
 * the first one to deliver HTTP headers wins; the loser's connection is
 * closed immediately. Mirrors iOS opt-r1's `MBModelDownloadHelperV2.downloadV2`
 * so all three demos consume the same upstream artifacts via the same
 * topology (no OBS direct link).
 *
 * The previously used [directGgufUrl] / [directMmprojUrl] knobs are retained
 * as an optional escape hatch — if a model ever needs a temporary mirror
 * during a TestFlight period they can be set and the racer treats them as a
 * third source — but for the current release lineup they stay null.
 *
 * [ggufRemoteName] and [mmprojRemoteName] decouple the on-disk filename from
 * the path segment on HF/MS. MiniCPM-V-4.6 stores mmproj as
 * `mmproj-model-merger-f16.gguf` locally (to avoid colliding with stale
 * pre-release files left in the per-model directory) but the upstream HF/MS
 * object is `mmproj-model-f16.gguf`.
 *
 * When [ggufMd5] / [mmprojMd5] are provided, the downloader verifies the
 * downloaded file's MD5 and deletes + raises on mismatch. Mirrors iOS demo
 * `MBV4ModelDownloadManager` / `MBV46ModelDownloadManager`.
 */
data class ModelInfo(
    val id: String,
    val displayName: String,
    val descriptionResName: String,
    val ggufFileName: String,
    val mmprojFileName: String? = null,
    val acousticFileName: String? = null,
    val hfRepo: String? = null,
    val msRepo: String? = null,
    val hfBranch: String = "main",
    val msBranch: String = "master",
    val ggufRemoteName: String? = null,
    val mmprojRemoteName: String? = null,
    val acousticRemoteName: String? = null,
    val directGgufUrl: String? = null,
    val directMmprojUrl: String? = null,
    val directAcousticUrl: String? = null,
    val ggufMd5: String? = null,
    val mmprojMd5: String? = null,
    val acousticMd5: String? = null,
    /**
     * Exact byte lengths of the individual files. Used as a fallback
     * integrity/skip check when no hash is pinned for a file (e.g. Qwen3-VL
     * relies on ModelScope git-LFS instead of a client-side MD5): on a partial
     * re-download an already-complete file is skipped instead of re-fetched.
     */
    val ggufBytes: Long? = null,
    val mmprojBytes: Long? = null,
    val acousticBytes: Long? = null,
    /**
     * Optional dynamic-resolution limits for the vision encoder. Qwen-VL
     * family mmproj models need at least 1024 image tokens for reliable
     * reading/grounding; -1 keeps the mmproj metadata defaults.
     */
    val imageMinTokens: Int = -1,
    val imageMaxTokens: Int = -1,
    /** Initial image scale before the user overrides it in Model Management. */
    val defaultImageScaleFactor: Float = 0.5f,
    val expertsDirectory: String? = null,
    /** Number of tiled expert layer files (`layer_NNN.bin`) in [expertsDirectory]. */
    val expertsLayerCount: Int = 40,
    /**
     * Optional SHA-256 of `<expertsDirectory>/manifest.json` for bundles whose
     * on-disk expert format changed in place under the same [id] (e.g. Qwen4
     * Q3_K non-compact -> Q3_K Compact). When local files are complete and still
     * runnable, a mismatch flags the row as update-available so existing users
     * can keep running, delete cleanly, or tap Update to overwrite only the
     * changed expert files while reusing matching dense/draft files.
     */
    val expertsManifestSha256: String? = null,
    /**
     * On-disk name of the DSpark draft GGUF inside a bundle, relative to the
     * per-model directory. Bundle payloads are enumerated by [bundleManifestFile],
     * so this is only used to include the draft in the "is the model complete"
     * check ([LlamaEngine.modelsExist]) - without it a missing draft would be
     * silently treated as a complete download.
     *
     * It must also stay in sync with the bundle's checksum manifest: a bundle
     * whose manifest lists a draft the app does not name here would still
     * report "complete" while the engine silently falls back to autoregressive
     * decoding.
     */
    val draftFileName: String? = null,
    /**
     * Optional SHA-256 of [draftFileName] inside a bundle. When an already-
     * downloaded bundle's draft is updated upstream without changing
     * [expertsManifestSha256], a mismatch flags the row as update-available so
     * existing users can tap Update to overwrite only the ~234 MB draft while
     * reusing matching dense weights and expert layers.
     */
    val draftSha256: String? = null,
    /** Lets existing bundles continue running while a replacement draft is downloaded. */
    val draftOptionalForInference: Boolean = false,
    /** Checksum for a draft uploaded separately from the bundle manifest. */
    val supplementalDraftSha256: String? = null,
    /**
     * Optional SHA-256 of [mmprojFileName] inside a bundle. When an already-
     * downloaded text-only bundle gains a vision projector upstream, a mismatch
     * or missing file flags the row as update-available so existing users can
     * tap Update to pull only the projector while reusing dense/expert/draft
     * weights.
     */
    val mmprojSha256: String? = null,
    /** Lets existing bundles continue running text-only until [mmprojFileName] is downloaded. */
    val mmprojOptionalForInference: Boolean = false,
    /**
     * Size in bytes of the payload the downloader cannot count from
     * [ggufBytes] / [mmprojBytes] / [extraFileBytes] (bundle models, whose
     * payloads are enumerated by [bundleManifestFile]). For a plain
     * gguf/mmproj/extra-file model leave this at 0 and use [downloadBytes],
     * which sums only the files that still have to be fetched — accessory
     * files shared with an already-installed model do not inflate the bar.
     * 0 means "unknown" -> the UI keeps the bar indeterminate.
     */
    val totalBytes: Long = 0L,
    /**
     * Name of a `sha256  <relative-path>` manifest inside [msRepo]. When set,
     * the ModelScope downloader treats the model as a multi-file *bundle*:
     * it fetches this manifest and then downloads + SHA-256-verifies every
     * listed entry into the per-model directory at the same relative path.
     * This avoids hard-coding a large, volatile file list (e.g. the 4.7
     * Hexagon bundle's 40 tiled expert layers) in the client.
     */
    val bundleManifestFile: String? = null,
    /**
     * Additional downloadable files (relative to [msRepo]) beyond
     * [ggufFileName], fetched when no bundle manifest is used. Used by
     * text-to-image models (MOSS-Image) which need a text encoder, VAE and
     * tokenizer alongside the diffusion checkpoint.
     *
     * These are stored once per app (see `LlamaEngine.extraFilePath`) and
     * shared by every model that lists the same file name, so switching
     * between MOSS-Image checkpoints does not re-download the text encoder.
     */
    val extraFiles: List<String> = emptyList(),
    /**
     * Exact byte lengths for [extraFiles] (keyed by file name). Pinning the
     * size lets the downloader skip files that are already complete instead of
     * re-fetching them on every run.
     */
    val extraFileBytes: Map<String, Long> = emptyMap(),
    /**
     * Optional per-file remote repo/path overrides for [extraFiles] when an
     * image model pulls its text encoder or VAE from separate upstream repos.
     */
    val extraFileSources: Map<String, ExtraFileSource> = emptyMap(),
    /** Per-file HuggingFace source overrides keyed by on-disk file name ("owner/repo|path"). */
    val extraFileRepos: Map<String, String> = emptyMap(),
    /** Per-file ModelScope source overrides keyed by on-disk file name ("owner/repo|path"). */
    val extraFileMsRepos: Map<String, String> = emptyMap(),
    /** Direct per-file download URLs keyed by on-disk file name. */
    val extraFileDirectUrls: Map<String, String> = emptyMap(),
    /**
     * Default denoising step count for a text-to-image checkpoint, tied to how
     * the diffusion transformer was trained (8 for the turbo build, 4 for the
     * distilled build). Null keeps the app-wide default.
     */
    val defaultSteps: Int? = null,
    /**
     * Default CFG scale for a text-to-image checkpoint. Null keeps the
     * app-wide default.
     */
    val defaultCfg: Float? = null,
    /**
     * Optional standard un-tiled GGUF variant for non-Snapdragon devices
     * (mobile Vulkan GPU / ARM CPU fallback).
     */
    val standardVariant: StandardWeightVariant? = null,
    /**
     * Optional on-disk subdirectory override under `files/models/`. Null uses
     * [id]. Standard un-tiled variants use `${id}-std` so toggling backends on
     * a developer device never collides with an existing HTP-tiled bundle.
     */
    val storageDirName: String? = null,
    /** Registry quantization tag for the verified external-expert bundle (e.g. "Q2_K", "Q3_K", "Q4_0"). */
    val quant: String = "",
    /**
     * True for retired catalog entries retained solely so existing upgraders
     * who already downloaded the weights can continue running them or delete
     * them to reclaim storage. Retired models are hidden unless local files
     * exist on disk and never allow fresh downloads.
     */
    val retired: Boolean = false,
    /**
     * True for image/video checkpoints validated on Hexagon arch <= v73
     * (8s Gen 4 / 8 Gen 2 and older), where FP16 HMX is unusable and only
     * the INT8-HMX (W8A8) / HVX path runs.
     */
    val adaptedForHexV73: Boolean = false,
) {
    /** Effective subdirectory name under `files/models/`. */
    val effectiveDirName: String
        get() = storageDirName ?: id

    /** True when this model can run on [backend] (either natively or via [standardVariant]). */
    fun isSupportedOn(backend: RuntimeBackend): Boolean {
        if (backend.isHexagonNpu) {
            if (!isImage) return true
            return isImageOfferedOnHexArch(deviceHexArchNumber())
        }
        if (isImage) return false
        return expertsDirectory == null || standardVariant != null
    }

    internal fun isImageOfferedOnHexArch(hexArch: Int?): Boolean {
        if (!isImage) return true
        val arch = hexArch ?: return true
        return arch > 73 || adaptedForHexV73
    }

    /**
     * Returns the variant of this model appropriate for [backend].
     *
     * On Snapdragon Hexagon NPU devices (`NPU_HEXAGON`) this returns `this`
     * unchanged. On non-Snapdragon devices (`GPU_VULKAN` / `CPU`), models with
     * a [standardVariant] automatically switch to their un-tiled GGUF repo and
     * drop HTP-only `expertsDirectory` / `draftFileName` requirements.
     */
    fun resolvedForBackend(backend: RuntimeBackend): ModelInfo {
        if (backend.isHexagonNpu) return this
        val std = standardVariant
        if (std != null) {
            val resolvedName = when (backend) {
                RuntimeBackend.GPU_VULKAN -> std.displayNameGpu
                    ?: displayName.replace(", NPU)", ", GPU)")
                RuntimeBackend.CPU -> std.displayNameCpu
                    ?: displayName.replace(", NPU)", ", CPU)")
                RuntimeBackend.NPU_HEXAGON -> displayName
            }
            return copy(
                displayName = resolvedName,
                descriptionResName = std.descriptionResName ?: descriptionResName,
                ggufFileName = std.ggufFileName,
                mmprojFileName = std.mmprojFileName,
                hfRepo = std.hfRepo,
                msRepo = std.msRepo,
                hfBranch = std.hfBranch,
                msBranch = std.msBranch,
                ggufRemoteName = null,
                mmprojRemoteName = null,
                directGgufUrl = null,
                directMmprojUrl = null,
                ggufMd5 = std.ggufMd5,
                mmprojMd5 = std.mmprojMd5,
                ggufBytes = std.ggufBytes,
                mmprojBytes = std.mmprojBytes,
                expertsDirectory = null,
                expertsLayerCount = 0,
                expertsManifestSha256 = null,
                draftFileName = null,
                draftSha256 = null,
                draftOptionalForInference = false,
                supplementalDraftSha256 = null,
                mmprojSha256 = null,
                mmprojOptionalForInference = false,
                totalBytes = if (std.totalBytes > 0L) std.totalBytes else (std.ggufBytes ?: 0L) + (std.mmprojBytes ?: 0L),
                bundleManifestFile = std.bundleManifestFile,
                storageDirName = "${id}-std",
            )
        }
        if (expertsDirectory == null && !isImage) {
            val tag = if (backend == RuntimeBackend.GPU_VULKAN) "GPU" else "CPU"
            val labeledName = when {
                displayName.endsWith(", NPU)") -> displayName.removeSuffix(", NPU)") + ", $tag)"
                displayName.endsWith(")") -> displayName.dropLast(1) + ", $tag)"
                else -> "$displayName ($tag)"
            }
            return copy(displayName = labeledName)
        }
        return this
    }
    internal fun missingRequiredDraftFile(bundle: File): File? {
        val name = draftFileName ?: return null
        if (draftOptionalForInference) return null
        val draft = File(bundle, name)
        return draft.takeUnless { it.isFile && it.canRead() && it.length() > 0 }
    }

    internal fun missingRequiredMmprojFile(bundle: File): File? {
        val name = mmprojFileName ?: return null
        if (mmprojOptionalForInference) return null
        val mmproj = File(bundle, name)
        return mmproj.takeUnless { it.isFile && it.canRead() && it.length() > 0 }
    }

    /** True for text-only models that have no vision projector. */
    val isTextOnly: Boolean
        get() = mmprojFileName == null && acousticFileName == null

    /** True for TTS (text-to-speech) models with acoustic component. */
    val isTts: Boolean
        get() = acousticFileName != null

    /**
     * True for text-to-image models (stable-diffusion.cpp checkpoints).
     * Detected by id so registering an image model only needs a matching id
     * plus its single-file checkpoint in [ggufFileName].
     */
    val isImage: Boolean
        get() = id.startsWith("sd-") || id.contains("stable-diffusion")

    /** Wan text/image-to-video checkpoints handled by the video generation screen. */
    val isVideoModel: Boolean
        get() = id == "sd-wan2.1-t2v-1.3b" || id == "sd-wan2.2-ti2v-5b-turbo"

    // qwen3moe has no elastic window. The native loader backs the selected
    // width in full, so the automatic elastic ceiling cannot be used here.
    val hasFixedExpertWindow: Boolean
        get() = id == "qwen3-30b-a3b"

    /** Only the MiniCPM-V 4.7 bundle has the multi-frame video path. */
    val supportsVideo: Boolean
        get() = id == "minicpm-v-4_7"

    /**
     * True for 75% GDN linear-attention + 25% full-attention hybrid architectures
     * (Qwen4 / Qwen3.5 / Sage / MiniCPM-4.7 Q2_K), which keep recurrent state
     * fixed regardless of context length and only grow KV across 10 layers
     * (~20 KiB/tok F16, ~10.6 KiB/tok Q8_0), making 16K–32K viable on mobile RAM.
     */
    val isHybridGdn: Boolean
        get() = id.startsWith("qwen4-35b-a3b") ||
            id == "qwen35-35b-a3b" ||
            id == "qwen35-35b-a3b-q2k" ||
            id == "qwen35-35b-a3b-q3km" ||
            id == "sage-a1.5" ||
            id == "q2k-full"

    /**
     * True for Qwen4-35B-A3B, Qwen3.5-35B-A3B, and MiniCPM5-15B-A2.5B variants
     * (256K–1M native context), which safely unlock 64K–128K with mandatory
     * on-demand paged KV (~4–8 MiB startup) + Q8_0 KV compression.
     */
    val supportsUltraLongContext: Boolean
        get() = id.startsWith("qwen4-35b-a3b") ||
            id == "qwen35-35b-a3b" ||
            id == "qwen35-35b-a3b-q2k" ||
            id == "qwen35-35b-a3b-q3km" ||
            id == "minicpm5-15b-a2.5b-q3k-compact" ||
            id == "minicpm5-15b-a2.5b-q40"

    /** Maximum context length supported by this model in the Android app. */
    val maxContextSize: Int
        get() = when {
            id == "minicpm-v-4_7" -> 4096
            supportsUltraLongContext -> LlamaEngine.MAX_ULTRA_LONG_CONTEXT_SIZE
            isHybridGdn -> LlamaEngine.MAX_LONG_CONTEXT_SIZE
            else -> LlamaEngine.MAX_CONTEXT_SIZE
        }

    /**
     * Models whose bundled chat template actually consumes `enable_thinking`.
     * Qwen3-VL-4B-Instruct's template does not expose this switch.
     */
    val supportsThinking: Boolean
        get() = id.startsWith("qwen4-35b-a3b") ||
            id == "qwen35-35b-a3b" ||
            id == "qwen35-35b-a3b-q2k" ||
            id == "qwen35-35b-a3b-q3km" ||
            id == "minicpm5-15b-a2.5b-q3k-compact" ||
            id == "minicpm5-15b-a2.5b-q40" ||
            id == "sage-a1.5" ||
            id == "qwen3-30b-a3b" ||
            id == "minicpm-v-4_7"

    fun getDescription(context: Context): String =
        ModelTextCatalog.resolveDescription(context, descriptionResName)

    /** Path segment to request on HF/MS for the gguf, falling back to local name. */
    val ggufRemotePath: String
        get() = ggufRemoteName ?: ggufFileName

    /** Path segment to request on HF/MS for the mmproj, falling back to local name. */
    val mmprojRemotePath: String?
        get() = mmprojFileName?.let { mmprojRemoteName ?: it }

    /** Path segment to request on HF/MS for the acoustic GGUF, falling back to local name. */
    val acousticRemotePath: String?
        get() = acousticFileName?.let { acousticRemoteName ?: it }

    /** Whether the model registers a direct (non-HF/MS) mirror URL for all required files. */
    val hasDirectUrls: Boolean
        get() = if (isTextOnly) !directGgufUrl.isNullOrBlank()
                else !directGgufUrl.isNullOrBlank() && !directMmprojUrl.isNullOrBlank()

    /** Whether the model registers at least one HF / MS repo for racing. */
    val hasRemoteSources: Boolean
        get() = !hfRepo.isNullOrBlank() || !msRepo.isNullOrBlank()

    /**
     * Bytes this model still has to fetch, given the accessory files that are
     * already installed by another model ([sharedExtraBytes] = the summed size
     * of [extraFiles] entries that are already on disk anywhere).
     *
     * Plain multi-file models derive this from the pinned per-file sizes, so
     * the progress bar stays determinate from the first byte without a model
     * hard-coding (and having to maintain) a grand total. Bundle models keep
     * their declared [totalBytes], which is the only source for manifest
     * payloads.
     */
    fun downloadBytes(sharedExtraBytes: Long): Long {
        val payload = if (bundleManifestFile == null) {
            (ggufBytes ?: 0L) + (mmprojBytes ?: 0L) + (acousticBytes ?: 0L) +
                extraFiles.sumOf { extraFileBytes[it] ?: 0L } - sharedExtraBytes
        } else {
            totalBytes
        }
        return payload.coerceAtLeast(0L)
    }

    /** Total bytes this model occupies on disk once every file is present. */
    val installedBytes: Long
        get() = if (bundleManifestFile != null) {
            totalBytes
        } else {
            (ggufBytes ?: 0L) + (mmprojBytes ?: 0L) + (acousticBytes ?: 0L) +
                extraFiles.sumOf { extraFileBytes[it] ?: 0L }
        }

    companion object {
        /**
         * Checkpoint the generate_image tool downloads when no text-to-image
         * model has been picked yet: the smallest MOSS-Image build, so a chat
         * model asking for a picture does not pull ~16 GB over a phone link.
         */
        const val DEFAULT_IMAGE_MODEL_ID = "sd-moss-image-q4"

        internal fun deviceHexArchNumber(): Int? {
            val soc = if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.S) {
                runCatching { android.os.Build.SOC_MODEL }.getOrNull().orEmpty()
            } else {
                ""
            }
            if (soc.isBlank()) return null
            val arch = ImageEngine.resolveHexagonArch(soc).first ?: return null
            return arch.removePrefix("v").toIntOrNull()
        }

        // This NPU branch ships the Qwen3-VL-4B demo model plus the Hexagon
        // MoE bundles (Qwen4-35B-A3B, MiniCPM-V 4.7, Qwen3.5-35B-A3B,
        // Sage-A1.5, Qwen3-30B-A3B). The upstream demo's other variants
        // (V-4, V-4.6, MiniCPM5-1B/2B, VoxCPM2) are intentionally omitted.
        val AVAILABLE_MODELS = listOf(
            // Qwen4-35B-A3B Pure-NPU IQ2_NL_G16 (zero-K-quant Hexagon-native dense
            // backbone + 40-layer IQ2_NL_G16 experts + DFlash2 Q4_0 draft + padded
            // Q8_0 vision projector, ~24.3 GB / 22.59 GiB). Default selection for
            // fresh Snapdragon installs; pairs with standard un-tiled Q2_K GGUF on
            // non-Snapdragon Vulkan GPU / CPU devices.
            ModelInfo(
                id = "qwen4-35b-a3b-iq2-nl-g16",
                displayName = "Qwen4-35B-A3B (HQ2, NPU)",
                descriptionResName = "model_desc_qwen4_iq2_nl_g16",
                ggufFileName = "models/qwen4-les-hexagon.gguf",
                mmprojFileName = "models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf",
                mmprojSha256 = "9fefdcf7665ecb98cb390596b375f3f4ecd32a2da25eabaa3aad08a261ecc50e",
                mmprojOptionalForInference = true,
                quant = "IQ2_NL_G16",
                msRepo = "fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq2-nl-g16",
                bundleManifestFile = "SHA256SUMS",
                draftFileName = "models/Qwen4-35B-A3B-DFlashSpine-IQ2.gguf",
                draftSha256 = "6386972c63de1128ae39216c575173987913d30f9c00b3d8dc57cbda285d5b5e",
                totalBytes = 24_247_988_197L,
                expertsDirectory = "experts-htp-tiled",
                expertsLayerCount = 40,
                expertsManifestSha256 = "d2e12b9fcd24dcad716c278fc46546409b5bf9f489a416c05658b2b9fd816e8e",
                imageMinTokens = 64,
                imageMaxTokens = 1024,
                defaultImageScaleFactor = 1.0f,
                standardVariant = StandardWeightVariant(
                    msRepo = "fengerhu1/Qwen4-35B-A3B-gguf-q2k",
                    ggufFileName = "Qwen4-35B-A3B-Q2_K.gguf",
                    ggufBytes = 23_787_228_384L,
                    ggufMd5 = "fbdb0e4170eaae36177d1a0267c01c13",
                    totalBytes = 23_787_228_384L,
                    displayNameGpu = "Qwen4-35B-A3B (Q2_K, GPU)",
                    displayNameCpu = "Qwen4-35B-A3B (Q2_K, CPU)",
                    descriptionResName = "model_desc_qwen4_q2k_std",
                )
            ),
            // Qwen4-35B-A3B Pure-NPU Mix23 (28x IQ2_NL_G16 + 12 sensitive layers
            // IQ3_NL_G16 + Hexagon-native dense + DFlashSpine v2 IQ2 draft + padded Q8_0
            // vision projector, ~25.5 GB / 23.71 GiB). Downloads from the verified
            // live ModelScope repo slug `...-iq2-iq3-mix12`.
            ModelInfo(
                id = "qwen4-35b-a3b-mix23",
                displayName = "Qwen4-35B-A3B (Mix23 · HQ2+HQ3, NPU)",
                descriptionResName = "model_desc_qwen4_mix23",
                ggufFileName = "models/qwen4-les-hexagon.gguf",
                mmprojFileName = "models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf",
                mmprojSha256 = "9fefdcf7665ecb98cb390596b375f3f4ecd32a2da25eabaa3aad08a261ecc50e",
                mmprojOptionalForInference = true,
                quant = "IQ2_IQ3_MIX23",
                msRepo = "fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq2-iq3-mix12",
                bundleManifestFile = "SHA256SUMS",
                draftFileName = "models/Qwen4-35B-A3B-DFlashSpine-IQ2.gguf",
                draftSha256 = "6386972c63de1128ae39216c575173987913d30f9c00b3d8dc57cbda285d5b5e",
                totalBytes = 25_455_944_230L,
                expertsDirectory = "experts-htp-tiled",
                expertsLayerCount = 40,
                expertsManifestSha256 = "23a68b9c83b6b0c3de21540a21bc24cfaaa8d9adf20c43840e778afa93d6bb89",
                imageMinTokens = 64,
                imageMaxTokens = 1024,
                defaultImageScaleFactor = 1.0f
            ),
            // Qwen4-35B-A3B Pure-NPU IQ3_NL_G16 (zero-K-quant Hexagon-native dense
            // backbone + 40-layer IQ3_NL_G16 experts + DFlashSpine v2 IQ4 draft + padded
            // Q8_0 vision projector, ~28.3 GB / 26.33 GiB).
            ModelInfo(
                id = "qwen4-35b-a3b-iq3-nl-g16",
                displayName = "Qwen4-35B-A3B (HQ3, NPU)",
                descriptionResName = "model_desc_qwen4_iq3_nl_g16",
                ggufFileName = "models/qwen4-les-hexagon.gguf",
                mmprojFileName = "models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf",
                mmprojSha256 = "9fefdcf7665ecb98cb390596b375f3f4ecd32a2da25eabaa3aad08a261ecc50e",
                mmprojOptionalForInference = true,
                quant = "IQ3_NL_G16",
                msRepo = "fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq3-nl-g16",
                bundleManifestFile = "SHA256SUMS",
                draftFileName = "models/Qwen4-35B-A3B-DFlashSpine-IQ4.gguf",
                draftSha256 = "29afa1cea5cc12c3fec1b07140e00b5852dcb348ea8445282fce45d1e99e8467",
                totalBytes = 28_274_519_707L,
                expertsDirectory = "experts-htp-tiled",
                expertsLayerCount = 40,
                expertsManifestSha256 = "89177bad60ff3da5a56e70e2fc9432ac894175dd16023f760a1ef1ada00071c4",
                imageMinTokens = 64,
                imageMaxTokens = 1024,
                defaultImageScaleFactor = 1.0f
            ),
            // Qwen4-35B-A3B Pure-NPU IQ4_NL (zero-K-quant Hexagon-native dense
            // backbone + 40-layer IQ4_NL experts + DFlashSpine v2 IQ4 draft + padded
            // Q8_0 vision projector, ~32.3 GB / 30.08 GiB; recommended for 16 GB+ RAM).
            ModelInfo(
                id = "qwen4-35b-a3b-iq4-nl",
                displayName = "Qwen4-35B-A3B (HQ4, NPU)",
                descriptionResName = "model_desc_qwen4_iq4_nl",
                ggufFileName = "models/qwen4-les-hexagon.gguf",
                mmprojFileName = "models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf",
                mmprojSha256 = "9fefdcf7665ecb98cb390596b375f3f4ecd32a2da25eabaa3aad08a261ecc50e",
                mmprojOptionalForInference = true,
                quant = "IQ4_NL",
                msRepo = "fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq4-nl",
                bundleManifestFile = "SHA256SUMS",
                draftFileName = "models/Qwen4-35B-A3B-DFlashSpine-IQ4.gguf",
                draftSha256 = "29afa1cea5cc12c3fec1b07140e00b5852dcb348ea8445282fce45d1e99e8467",
                totalBytes = 32_301_046_653L,
                expertsDirectory = "experts-htp-tiled",
                expertsLayerCount = 40,
                expertsManifestSha256 = "0cfd2a0307293c9ce229b96b3e660671fe216d64039bb14c916062e76efd4ff2",
                imageMinTokens = 64,
                imageMaxTokens = 1024,
                defaultImageScaleFactor = 1.0f
            ),
            // Qwen4-35B-A3B Pure-NPU IQ5_NL_G16 flagship (IQ5_NL_G16 PLE dense
            // backbone + 40-layer IQ5_NL_G16 experts + DFlashSpine v2 IQ4 draft + padded
            // Q8_0 vision projector, ~38.9 GB / 36.22 GiB; recommended for 16 GB+ RAM).
            ModelInfo(
                id = "qwen4-35b-a3b-iq5-nl-g16",
                displayName = "Qwen4-35B-A3B (HQ5, NPU)",
                descriptionResName = "model_desc_qwen4_iq5_nl_g16",
                ggufFileName = "models/qwen4-les-hexagon.gguf",
                mmprojFileName = "models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf",
                mmprojSha256 = "9fefdcf7665ecb98cb390596b375f3f4ecd32a2da25eabaa3aad08a261ecc50e",
                mmprojOptionalForInference = true,
                quant = "IQ5_NL_G16",
                msRepo = "fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq5-nl-g16",
                bundleManifestFile = "SHA256SUMS",
                draftFileName = "models/Qwen4-35B-A3B-DFlashSpine-IQ4.gguf",
                draftSha256 = "29afa1cea5cc12c3fec1b07140e00b5852dcb348ea8445282fce45d1e99e8467",
                totalBytes = 38_888_282_046L,
                expertsDirectory = "experts-htp-tiled",
                expertsLayerCount = 40,
                expertsManifestSha256 = "70aa258c6791a1d30e99a11470bb6354d761160fa0b8f38f86622546d6914d9e",
                imageMinTokens = 64,
                imageMaxTokens = 1024,
                defaultImageScaleFactor = 1.0f
            ),
            // Qwen3.5-35B-A3B Hexagon bundle at the low-memory tier: Q2_K
            // dense weights and Q2_K/Q3_K experts, imatrix-weighted, paired with
            // the fine-tuned Q4_0 DSpark draft. 41 tiled layers (40 + MTP).
            ModelInfo(
                id = "qwen35-35b-a3b-q2k",
                displayName = "Qwen3.5-35B-A3B (Q2_K, NPU)",
                descriptionResName = "model_desc_qwen35_35b_q2k",
                ggufFileName = "models/qwen35-les-hexagon.gguf",
                quant = "Q2_K",
                mmprojFileName = "models/mmproj-Qwen3.5-35B-A3B-Q8_0.gguf",
                expertsDirectory = "experts-htp-tiled",
                expertsLayerCount = 41,
                draftFileName = "models/dspark-Qwen3.5-35B-A3B-Q4_0.gguf",
                draftSha256 = "cc45c63cc2de3d00a2f787af458ccdbee3fc98f5c8604ac4fda4fdaf0101966f",
                draftOptionalForInference = true,
                msRepo = "fengerhu1/Qwen3.5-35B-A3B-gguf-hexagon-q2k",
                bundleManifestFile = "SHA256SUMS",
                imageMinTokens = 1024,
                imageMaxTokens = 1024,
                defaultImageScaleFactor = 1.0f,
                totalBytes = 14_865_566_116L,
                standardVariant = StandardWeightVariant(
                    msRepo = "fengerhu1/Qwen3.5-35B-A3B-gguf-q2k",
                    ggufFileName = "Qwen3.5-35B-A3B-Q2_K.gguf",
                    ggufBytes = 13_247_182_592L,
                    ggufMd5 = "8b1a05e45e893cd88d66dc43b85fe298",
                    totalBytes = 13_247_182_592L,
                    displayNameGpu = "Qwen3.5-35B-A3B (Q2_K, GPU)",
                    displayNameCpu = "Qwen3.5-35B-A3B (Q2_K, CPU)",
                    descriptionResName = "model_desc_qwen35_35b_q2k_std",
                )
            ),
            // Same Qwen3.5-35B-A3B Hexagon bundle at the mid quality tier: Q3_K_M
            // dense weights and experts, imatrix-weighted, paired with the
            // fine-tuned Q4_0 DSpark draft. 41 tiled layers (40 + MTP).
            ModelInfo(
                id = "qwen35-35b-a3b-q3km",
                displayName = "Qwen3.5-35B-A3B (Q3_K_M, NPU)",
                descriptionResName = "model_desc_qwen35_35b_q3km",
                ggufFileName = "models/qwen35-les-hexagon.gguf",
                quant = "Q3_K_M",
                mmprojFileName = "models/mmproj-Qwen3.5-35B-A3B-Q8_0.gguf",
                expertsDirectory = "experts-htp-tiled",
                expertsLayerCount = 41,
                draftFileName = "models/dspark-Qwen3.5-35B-A3B-Q4_0.gguf",
                draftSha256 = "cc45c63cc2de3d00a2f787af458ccdbee3fc98f5c8604ac4fda4fdaf0101966f",
                draftOptionalForInference = true,
                msRepo = "fengerhu1/Qwen3.5-35B-A3B-gguf-hexagon-q3km",
                bundleManifestFile = "SHA256SUMS",
                imageMinTokens = 1024,
                imageMaxTokens = 1024,
                defaultImageScaleFactor = 1.0f,
                totalBytes = 20_246_758_210L
            ),
            // Qwen3.5-35B-A3B (qwen35moe) Hexagon bundle: vision + text, same
            // tiled-expert layout as the MiniCPM 4.7 bundle. Main GGUF and the
            // fine-tuned Q4_0 DSpark draft (~219 MiB) live under
            // `models/`, experts under `experts-htp-tiled/`; all enumerated by
            // the SHA256SUMS manifest.
            ModelInfo(
                id = "qwen35-35b-a3b",
                displayName = "Qwen3.5-35B-A3B (Q4_K_M, NPU)",
                descriptionResName = "model_desc_qwen35_35b",
                ggufFileName = "models/qwen35-les-hexagon.gguf",
                quant = "Q4_K_M",
                mmprojFileName = "models/mmproj-Qwen3.5-35B-A3B-Q8_0.gguf",
                expertsDirectory = "experts-htp-tiled",
                draftFileName = "models/dspark-Qwen3.5-35B-A3B-Q4_0.gguf",
                draftSha256 = "cc45c63cc2de3d00a2f787af458ccdbee3fc98f5c8604ac4fda4fdaf0101966f",
                draftOptionalForInference = true,
                msRepo = "fengerhu1/Qwen3.5-35B-A3B-gguf-hexagon",
                bundleManifestFile = "SHA256SUMS",
                imageMinTokens = 1024,
                imageMaxTokens = 1024,
                defaultImageScaleFactor = 1.0f,
                totalBytes = 24_873_673_131L
            ),
            // MiniCPM5-15B-A2.5B (Q3_K Compact, NPU): text-only mobile-tuned MoE with Q4_K dense
            // backbone and 27 imatrix Q3_K Compact Hexagon expert layers (layer_001.bin..layer_027.bin)
            // + DSpark Q4_0 draft (~7.1 GB total). Fits 8-16 GB RAM devices.
            ModelInfo(
                id = "minicpm5-15b-a2.5b-q3k-compact",
                displayName = "MiniCPM5-15B-A2.5B (Q3_K Compact, NPU)",
                descriptionResName = "model_desc_minicpm5_q3k",
                ggufFileName = "models/minicpm5-les-hexagon.gguf",
                quant = "Q3_K",
                msRepo = "fengerhu1/MiniCPM5-15B-A2.5B-gguf-hexagon-q3k-compact",
                bundleManifestFile = "SHA256SUMS",
                draftFileName = "models/MiniCPM5-15B-A2.5B-DSpark-Q4_0.gguf",
                draftSha256 = "d47cd770da04163df462b7df816a8104bd594ac6e896ef05c8755a7650a15b9d",
                draftOptionalForInference = true,
                totalBytes = 7_072_318_825L,
                expertsDirectory = "experts-htp-tiled",
                expertsLayerCount = 27,
                expertsManifestSha256 = "eb5663e3e414b495edfbe570f3fff7969f4da447d4ec62403a85a8e40e22e839"
            ),
            // MiniCPM5-15B-A2.5B (Q4_0, NPU): text-only mobile-tuned MoE with Q4_K dense
            // backbone and 27 imatrix Q4_0 Hexagon tiled expert layers (layer_001.bin..layer_027.bin)
            // + DSpark Q4_0 draft (~8.9 GB total). Runs full-resident on 12 GB+ NPU or elastic on 8 GB+;
            // pairs with OpenBMB standard single-file GGUF on Vulkan GPU / CPU.
            ModelInfo(
                id = "minicpm5-15b-a2.5b-q40",
                displayName = "MiniCPM5-15B-A2.5B (Q4_0, NPU)",
                descriptionResName = "model_desc_minicpm5_q40",
                ggufFileName = "models/minicpm5-les-hexagon.gguf",
                quant = "Q4_0",
                msRepo = "fengerhu1/MiniCPM5-15B-A2.5B-gguf-hexagon-q40",
                bundleManifestFile = "SHA256SUMS",
                draftFileName = "models/MiniCPM5-15B-A2.5B-DSpark-Q4_0.gguf",
                draftSha256 = "ffa0c3f52030a1ce8ade3624cef06e06b2139369204cfab62c690289e2309e57",
                draftOptionalForInference = true,
                totalBytes = 8_877_180_247L,
                expertsDirectory = "experts-htp-tiled",
                expertsLayerCount = 27,
                expertsManifestSha256 = "5073aaf8998ee7a9a44c11df236ce092807ae04ebee9e5f7b5b6261d7e213176",
                standardVariant = StandardWeightVariant(
                    msRepo = "OpenBMB/MiniCPM5-15B-A2.5B-GGUF",
                    ggufFileName = "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
                    ggufBytes = 9_115_883_936L,
                    ggufMd5 = "488c46f0bade101980b841b1bddaeaf6",
                    totalBytes = 9_115_883_936L,
                    displayNameGpu = "MiniCPM5-15B-A2.5B (Q4_K_M, GPU)",
                    displayNameCpu = "MiniCPM5-15B-A2.5B (Q4_K_M, CPU)",
                    descriptionResName = "model_desc_minicpm5_q4km_std",
                )
            ),
            // Full Q2_K expert pack uploaded by this project. Text-only bundle:
            // experts/ + dense/ + SHA256SUMS from fengerhu1/MiniCPM-V-4.7-35B-A3B-gguf-hexagon-q2k.
            ModelInfo(
                id = "q2k-full",
                displayName = "MiniCPM-V-4.7 35B-A3B (Q2_K, NPU)",
                descriptionResName = "model_desc_v47_npu",
                ggufFileName = "dense/minicpm47-q2kdense-q1exp-30tps.gguf",
                quant = "Q2_K",
                expertsDirectory = "experts",
                expertsLayerCount = 40,
                // Q4_K_M DSpark draft paired with this Q2_K dense, enumerated by
                // the bundle's SHA256SUMS so the downloader fetches it too.
                // Without it the runtime finds no draft next to the main GGUF
                // and silently decodes autoregressively.
                draftFileName = "dense/dspark-MiniCPM-V-4_7-q2k-q4km.gguf",
                msRepo = "fengerhu1/MiniCPM-V-4.7-35B-A3B-gguf-hexagon-q2k",
                bundleManifestFile = "SHA256SUMS",
                // Same convention as the other bundles: the payload total in
                // decimal GB, excluding the checksum manifest itself.
                totalBytes = 12_085_731_803L
            ),
            // MiniCPM-V 4.7 Q3 multimodal bundle (vision + video + DSpark Q8_0).
            ModelInfo(
                id = "minicpm-v-4_7",
                displayName = "MiniCPM-V-4.7 35B-A3B (Q3, NPU)",
                descriptionResName = "model_desc_v47_npu",
                ggufFileName = "minicpm47-les-hexagon.gguf",
                quant = "Q3",
                mmprojFileName = "mmproj-MiniCPM-V-4_7-real-f16-pad4320.gguf",
                expertsDirectory = "experts-htp-tiled",
                msRepo = "fengerhu1/MiniCPM-V-4.7-35B-A3B-gguf-hexagon",
                bundleManifestFile = "SHA256SUMS",
                draftFileName = "dspark-MiniCPM-V-4_7-q8_0.gguf",
                totalBytes = 19_315_173_512L
            ),
            // Sage-A1.5 35B-A3B (qwen35moe) Hexagon bundle: vision + text
            // agentic MoE with a 41st MTP expert layer and fine-tuned Q4_0
            // DSpark draft (~219 MiB). Same hexagon-tiled-v1 expert
            // layout as the Qwen3.5 bundle.
            ModelInfo(
                id = "sage-a1.5",
                displayName = "Sage-A1.5 35B-A3B (Q4_K_M, NPU)",
                descriptionResName = "model_desc_sage_a1_5",
                ggufFileName = "models/sage-a1.5-les-hexagon.gguf",
                quant = "Q4_K_M",
                mmprojFileName = "models/Sage-A1.5-mmproj.gguf",
                expertsDirectory = "experts-htp-tiled",
                expertsLayerCount = 41,
                draftFileName = "models/dspark-Sage-A1.5-Q4_0.gguf",
                draftSha256 = "18a975aa78b09d7775910d1592519ce466f714f5e0572395d70efdc867b83373",
                draftOptionalForInference = true,
                msRepo = "fengerhu1/Sage-A1.5-gguf-hexagon",
                bundleManifestFile = "SHA256SUMS",
                imageMinTokens = 1024,
                imageMaxTokens = 1024,
                defaultImageScaleFactor = 1.0f,
                totalBytes = 24_862_408_763L
            ),
            // Qwen3-30B-A3B (qwen3moe) Hexagon bundle: text-only MoE, no draft and
            // no mmproj. Same hexagon-tiled-v1 expert layout (48 layers).
            ModelInfo(
                id = "qwen3-30b-a3b",
                displayName = "Qwen3-30B-A3B (Q4_K_M, NPU)",
                descriptionResName = "model_desc_qwen3_30b",
                ggufFileName = "models/qwen3-30b-a3b-les-hexagon.gguf",
                quant = "Q4_K_M",
                expertsDirectory = "experts-htp-tiled",
                expertsLayerCount = 48,
                msRepo = "fengerhu1/Qwen3-30B-A3B-gguf-hexagon",
                bundleManifestFile = "SHA256SUMS",
                totalBytes = 20_331_058_440L
            ),
            // Qwen3-VL-4B-Instruct: vision-language model served from
            // ModelScope only (Qwen/Qwen3-VL-4B-Instruct-GGUF). No HuggingFace
            // mirror is registered, so the downloader falls back to a single
            // non-raced source. No MD5 on purpose: ModelScope serves via
            // git-LFS which already provides hash-based integrity checks.
            ModelInfo(
                id = "qwen3-vl-4b-instruct",
                displayName = "Qwen3-VL-4B (Q4_K_M)",
                descriptionResName = "model_desc_qwen3vl_4b",
                ggufFileName = "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
                mmprojFileName = "mmproj-Qwen3VL-4B-Instruct-F16.gguf",
                msRepo = "Qwen/Qwen3-VL-4B-Instruct-GGUF",
                ggufBytes = 2_497_281_664L,
                mmprojBytes = 836_180_256L,
                totalBytes = 3_333_461_920L
            ),
            // MOSS-Image text-to-image, fp16 4-step distill (best quality).
            // Runs on the Hexagon NPU via stable-diffusion.cpp (libimagegen).
            // ggufFileName is the DiT; extraFiles carry the text encoder, VAE
            // and tokenizer, which are stored once per app and shared with the
            // q4 variant below.
            ModelInfo(
                id = "sd-moss-image-fp16",
                displayName = "MOSS-Image FP16 (4-step distill)",
                descriptionResName = "model_desc_moss_fp16",
                ggufFileName = "moss-4step-distill-f16.gguf",
                msRepo = "fengerhu1/moss-image-hexagon",
                extraFiles = listOf(
                    "qwen3.5-9b-q4km.gguf",
                    "flux2-vae.safetensors",
                    "tokenizer.json"
                ),
                ggufBytes = 10_164_640_640L,
                defaultSteps = 4,
                defaultCfg = 1.0f,
                extraFileBytes = mapOf(
                    "qwen3.5-9b-q4km.gguf" to 5_680_522_464L,
                    "flux2-vae.safetensors" to 336_211_292L,
                    "tokenizer.json" to 19_989_325L
                )
            ),
            // MOSS-Image q4 8-step (smaller, faster). Same TE/VAE/tokenizer
            // as the fp16 variant; only the DiT is quantized.
            ModelInfo(
                id = "sd-moss-image-q4",
                displayName = "MOSS-Image Q4 (8-step)",
                descriptionResName = "model_desc_moss_q4",
                ggufFileName = "moss-turbo8-q4km-f16t.gguf",
                msRepo = "fengerhu1/moss-image-hexagon",
                extraFiles = listOf(
                    "qwen3.5-9b-q4km.gguf",
                    "flux2-vae.safetensors",
                    "tokenizer.json"
                ),
                ggufBytes = 3_600_669_568L,
                defaultSteps = 8,
                defaultCfg = 1.0f,
                adaptedForHexV73 = true,
                extraFileBytes = mapOf(
                    "qwen3.5-9b-q4km.gguf" to 5_680_522_464L,
                    "flux2-vae.safetensors" to 336_211_292L,
                    "tokenizer.json" to 19_989_325L
                )
            ),
            // Krea 2 Turbo Q4_K_M (8-step distilled text-to-image, #366).
            // Built into upstream stable-diffusion.cpp (VERSION_KREA2). Uses
            // Qwen3-VL-4B (built-in tokenizer, no external tokenizer.json) and
            // Wan 2.1 VAE, shared with Krea 2 Raw below.
            ModelInfo(
                id = "sd-krea2-turbo-q4",
                displayName = "Krea 2 Turbo Q4 (8-step)",
                descriptionResName = "model_desc_krea2_turbo_q4",
                ggufFileName = "Krea-2-Turbo-Q4_K_M.gguf",
                ggufRemoteName = "TURBO/Krea-2-Turbo-Q4_K_M.gguf",
                msRepo = "fengerhu1/KREA-2_GGUFs",
                hfRepo = "realrebelai/KREA-2_GGUFs",
                extraFiles = listOf(
                    "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
                    "wan_2.1_vae.safetensors"
                ),
                ggufBytes = 7_216_993_376L,
                defaultSteps = 8,
                defaultCfg = 1.0f,
                extraFileBytes = mapOf(
                    "Qwen3VL-4B-Instruct-Q4_K_M.gguf" to 2_497_281_664L,
                    "wan_2.1_vae.safetensors" to 253_815_318L
                ),
                extraFileSources = mapOf(
                    "Qwen3VL-4B-Instruct-Q4_K_M.gguf" to ExtraFileSource(
                        msRepo = "Qwen/Qwen3-VL-4B-Instruct-GGUF",
                        hfRepo = "Qwen/Qwen3-VL-4B-Instruct-GGUF",
                        remotePath = "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
                    ),
                    "wan_2.1_vae.safetensors" to ExtraFileSource(
                        msRepo = "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
                        hfRepo = "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
                        remotePath = "split_files/vae/wan_2.1_vae.safetensors"
                    )
                )
            ),
            // Krea 2 Raw Q4_K_M (28-step higher quality, #366). Shares the
            // Qwen3-VL-4B text encoder and Wan 2.1 VAE with Krea 2 Turbo.
            ModelInfo(
                id = "sd-krea2-raw-q4",
                displayName = "Krea 2 Raw Q4 (28-step)",
                descriptionResName = "model_desc_krea2_raw_q4",
                ggufFileName = "Krea-2-Base-Q4_K_M.gguf",
                ggufRemoteName = "BASE/Krea-2-Base-Q4_K_M.gguf",
                msRepo = "fengerhu1/KREA-2_GGUFs",
                hfRepo = "realrebelai/KREA-2_GGUFs",
                extraFiles = listOf(
                    "Qwen3VL-4B-Instruct-Q4_K_M.gguf",
                    "wan_2.1_vae.safetensors"
                ),
                ggufBytes = 7_259_460_832L,
                defaultSteps = 28,
                defaultCfg = 4.0f,
                extraFileBytes = mapOf(
                    "Qwen3VL-4B-Instruct-Q4_K_M.gguf" to 2_497_281_664L,
                    "wan_2.1_vae.safetensors" to 253_815_318L
                ),
                extraFileSources = mapOf(
                    "Qwen3VL-4B-Instruct-Q4_K_M.gguf" to ExtraFileSource(
                        msRepo = "Qwen/Qwen3-VL-4B-Instruct-GGUF",
                        hfRepo = "Qwen/Qwen3-VL-4B-Instruct-GGUF",
                        remotePath = "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
                    ),
                    "wan_2.1_vae.safetensors" to ExtraFileSource(
                        msRepo = "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
                        hfRepo = "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
                        remotePath = "split_files/vae/wan_2.1_vae.safetensors"
                    )
                )
            ),
            // MOSS-Image Q4_0 8-step (Hexagon-compatible tensor layout from
            // nightmare-mobile). Q4_0 is the weight type the v73 INT8 HMX
            // (W8A8) matmul path accepts, so this checkpoint can exercise it.
            // There is no ModelScope copy of this exact file yet, so the DiT
            // is fetched from hf-mirror.com (domestic mirror, raced with the
            // HuggingFace URL as fallback); the TE/VAE/tokenizer are the same
            // shared files as the other MOSS entries and come from ModelScope.
            ModelInfo(
                id = "sd-moss-image-q40",
                displayName = "MOSS-Image Q4_0 (8-step)",
                descriptionResName = "model_desc_moss_q40",
                ggufFileName = "moss-image-turbo-q4_0-molbal.gguf",
                ggufRemoteName = "moss-image-turbo-q4_0-molbal.gguf",
                hfRepo = "AbrahamPJ/nightmare-moss-image",
                directGgufUrl = "https://hf-mirror.com/AbrahamPJ/nightmare-moss-image/resolve/main/moss-image-turbo-q4_0-molbal.gguf",
                extraFiles = listOf(
                    "qwen3.5-9b-q4km.gguf",
                    "flux2-vae.safetensors",
                    "tokenizer.json"
                ),
                extraFileMsRepos = mapOf(
                    "qwen3.5-9b-q4km.gguf" to "fengerhu1/moss-image-hexagon|qwen3.5-9b-q4km.gguf",
                    "flux2-vae.safetensors" to "fengerhu1/moss-image-hexagon|flux2-vae.safetensors",
                    "tokenizer.json" to "fengerhu1/moss-image-hexagon|tokenizer.json"
                ),
                ggufBytes = 3_328_170_880L,
                defaultSteps = 8,
                defaultCfg = 1.0f,
                adaptedForHexV73 = true,
                extraFileBytes = mapOf(
                    "qwen3.5-9b-q4km.gguf" to 5_680_522_464L,
                    "flux2-vae.safetensors" to 336_211_292L,
                    "tokenizer.json" to 19_989_325L
                )
            ),
            // DiT edit models ported from Local Dream's DiT stack (same sdcpp
            // model families). Extra files are ordered as
            // [text encoder, VAE, tokenizer, vision tower?]; each one names its
            // own HuggingFace repo/path via extraFileRepos. All are CFG-free
            // distilled checkpoints (cfg 1.0, sampler euler).
            ModelInfo(
                id = "sd-z-image-turbo",
                displayName = "Z-Image Turbo (FP8)",
                descriptionResName = "model_desc_z_image_turbo",
                ggufFileName = "z-image-turbo-fp8.safetensors",
                hfRepo = "Kijai/Z-Image_comfy_fp8_scaled",
                msRepo = "Kijai/Z-Image_comfy_fp8_scaled",
                ggufRemoteName = "z-image-turbo_fp8_scaled_e4m3fn_KJ.safetensors",
                ggufBytes = 6_158_115_074L,
                extraFiles = listOf(
                    "zimage-turbo-te.gguf",
                    "zimage-turbo-vae.safetensors",
                    "zimage-turbo-tokenizer.json"
                ),
                extraFileRepos = mapOf(
                    "zimage-turbo-te.gguf" to "bartowski/Qwen_Qwen3-4B-GGUF|Qwen_Qwen3-4B-Q4_0.gguf",
                    "zimage-turbo-vae.safetensors" to "Comfy-Org/z_image_turbo|split_files/vae/ae.safetensors",
                    "zimage-turbo-tokenizer.json" to "Qwen/Qwen3-4B|tokenizer.json"
                ),
                extraFileMsRepos = mapOf(
                    "zimage-turbo-te.gguf" to "bartowski/Qwen_Qwen3-4B-GGUF|Qwen_Qwen3-4B-Q4_0.gguf",
                    "zimage-turbo-vae.safetensors" to "Comfy-Org/z_image_turbo|split_files/vae/ae.safetensors",
                    "zimage-turbo-tokenizer.json" to "Qwen/Qwen3-4B|tokenizer.json"
                ),
                extraFileBytes = mapOf(
                    "zimage-turbo-te.gguf" to 2_375_773_120L,
                    "zimage-turbo-vae.safetensors" to 335_304_388L,
                    "zimage-turbo-tokenizer.json" to 11_422_654L
                ),
                defaultSteps = 8,
                defaultCfg = 1.0f
            ),
            // Z-Image Turbo Q4_0 GGUF (leejet). Runs on the Hexagon v73 INT8
            // HMX (W8A8) matmul; our fork already carries the Z-Image quantized
            // out_proj 1/16 scale fix (equivalent to nightmare dit/025). The
            // Qwen3-4B text encoder / flux VAE / tokenizer are shared with the
            // hidden FP8 entry above.
            ModelInfo(
                id = "sd-z-image-turbo-q40",
                displayName = "Z-Image Turbo (Q4_0)",
                descriptionResName = "model_desc_z_image_turbo_q40",
                ggufFileName = "z-image-turbo-Q4_0.gguf",
                ggufRemoteName = "z_image_turbo-Q4_0.gguf",
                hfRepo = "leejet/Z-Image-Turbo-GGUF",
                msRepo = "leejet/Z-Image-Turbo-GGUF",
                ggufBytes = 3_683_370_944L,
                extraFiles = listOf(
                    "zimage-turbo-te.gguf",
                    "zimage-turbo-vae.safetensors",
                    "zimage-turbo-tokenizer.json"
                ),
                extraFileRepos = mapOf(
                    "zimage-turbo-te.gguf" to "bartowski/Qwen_Qwen3-4B-GGUF|Qwen_Qwen3-4B-Q4_0.gguf",
                    "zimage-turbo-vae.safetensors" to "Comfy-Org/z_image_turbo|split_files/vae/ae.safetensors",
                    "zimage-turbo-tokenizer.json" to "Qwen/Qwen3-4B|tokenizer.json"
                ),
                extraFileMsRepos = mapOf(
                    "zimage-turbo-te.gguf" to "bartowski/Qwen_Qwen3-4B-GGUF|Qwen_Qwen3-4B-Q4_0.gguf",
                    "zimage-turbo-vae.safetensors" to "Comfy-Org/z_image_turbo|split_files/vae/ae.safetensors",
                    "zimage-turbo-tokenizer.json" to "Qwen/Qwen3-4B|tokenizer.json"
                ),
                extraFileBytes = mapOf(
                    "zimage-turbo-te.gguf" to 2_375_773_120L,
                    "zimage-turbo-vae.safetensors" to 335_304_388L,
                    "zimage-turbo-tokenizer.json" to 11_422_654L
                ),
                defaultSteps = 8,
                defaultCfg = 1.0f,
                adaptedForHexV73 = true
            ),
            // NitroFusion 2 Q4_0 (AbrahamPJ/nightmare-nitrofusion2, 1-2 step
            // Z-Image Turbo distill). Same lumina2/z_image tensor layout as
            // Z-Image Turbo, so the engine loads it as VERSION_Z_IMAGE and it
            // reuses the Z-Image companion files. A single step starts at
            // sigma 1 regardless of flow shift, so 1 step works out of the box
            // with our image path (which doesn't pass a flow shift). Only
            // mirrored on HF, so the DiT goes through hf-mirror.
            ModelInfo(
                id = "sd-nitrofusion-2-q40",
                displayName = "NitroFusion 2 (Q4_0)",
                descriptionResName = "model_desc_nitrofusion_2_q40",
                ggufFileName = "nitrofusion2-Q4_0.gguf",
                ggufRemoteName = "nf2-Q4_0.gguf",
                hfRepo = "AbrahamPJ/nightmare-nitrofusion2",
                directGgufUrl = "https://hf-mirror.com/AbrahamPJ/nightmare-nitrofusion2/resolve/main/nf2-Q4_0.gguf",
                ggufBytes = 3_506_423_872L,
                extraFiles = listOf(
                    "zimage-turbo-te.gguf",
                    "zimage-turbo-vae.safetensors",
                    "zimage-turbo-tokenizer.json"
                ),
                extraFileRepos = mapOf(
                    "zimage-turbo-te.gguf" to "bartowski/Qwen_Qwen3-4B-GGUF|Qwen_Qwen3-4B-Q4_0.gguf",
                    "zimage-turbo-vae.safetensors" to "Comfy-Org/z_image_turbo|split_files/vae/ae.safetensors",
                    "zimage-turbo-tokenizer.json" to "Qwen/Qwen3-4B|tokenizer.json"
                ),
                extraFileMsRepos = mapOf(
                    "zimage-turbo-te.gguf" to "bartowski/Qwen_Qwen3-4B-GGUF|Qwen_Qwen3-4B-Q4_0.gguf",
                    "zimage-turbo-vae.safetensors" to "Comfy-Org/z_image_turbo|split_files/vae/ae.safetensors",
                    "zimage-turbo-tokenizer.json" to "Qwen/Qwen3-4B|tokenizer.json"
                ),
                extraFileBytes = mapOf(
                    "zimage-turbo-te.gguf" to 2_375_773_120L,
                    "zimage-turbo-vae.safetensors" to 335_304_388L,
                    "zimage-turbo-tokenizer.json" to 11_422_654L
                ),
                defaultSteps = 1,
                defaultCfg = 1.0f,
                adaptedForHexV73 = true
            ),
            // FLUX.2 Klein 4B Q4_0 GGUF (leejet). Q4_0 is the weight type the
            // Hexagon arch <= v73 INT8 HMX (W8A8) matmul accepts, and this is
            // the checkpoint nightmare-mobile runs on 8s Gen 4 (v73). The DiT
            // is mirrored on ModelScope (leejet/FLUX.2-klein-4B-GGUF); the text
            // encoder/tokenizer reuse the FP8 entry's Qwen3-4B files, while the
            // VAE shares the already-installed `flux2-vae.safetensors` from the
            // MOSS entries (byte-identical file, sha256 868fe7b3...ce8f3).
            ModelInfo(
                id = "sd-flux2-klein-4b-q40",
                displayName = "FLUX.2 Klein 4B (Q4_0)",
                descriptionResName = "model_desc_flux2_klein_4b_q40",
                ggufFileName = "flux2-klein-4b-Q4_0.gguf",
                ggufRemoteName = "flux-2-klein-4b-Q4_0.gguf",
                hfRepo = "leejet/FLUX.2-klein-4B-GGUF",
                msRepo = "leejet/FLUX.2-klein-4B-GGUF",
                ggufBytes = 2_460_378_560L,
                extraFiles = listOf(
                    "flux2-klein-te.gguf",
                    "flux2-vae.safetensors",
                    "qwen3-4b-tokenizer.json"
                ),
                extraFileRepos = mapOf(
                    "flux2-klein-te.gguf" to "bartowski/Qwen_Qwen3-4B-GGUF|Qwen_Qwen3-4B-Q4_0.gguf",
                    "flux2-vae.safetensors" to "Comfy-Org/flux2-klein-9B|split_files/vae/flux2-vae.safetensors",
                    "qwen3-4b-tokenizer.json" to "Qwen/Qwen3-4B|tokenizer.json"
                ),
                extraFileMsRepos = mapOf(
                    "flux2-klein-te.gguf" to "bartowski/Qwen_Qwen3-4B-GGUF|Qwen_Qwen3-4B-Q4_0.gguf",
                    "flux2-vae.safetensors" to "fengerhu1/moss-image-hexagon|flux2-vae.safetensors",
                    "qwen3-4b-tokenizer.json" to "Qwen/Qwen3-4B|tokenizer.json"
                ),
                extraFileBytes = mapOf(
                    "flux2-klein-te.gguf" to 2_375_773_120L,
                    "flux2-vae.safetensors" to 336_211_292L,
                    "qwen3-4b-tokenizer.json" to 11_422_654L
                ),
                defaultSteps = 4,
                defaultCfg = 1.0f,
                adaptedForHexV73 = true
            ),
            ModelInfo(
                id = "sd-flux2-klein-4b",
                displayName = "FLUX.2 Klein 4B (FP8)",
                descriptionResName = "model_desc_flux2_klein_4b",
                ggufFileName = "flux2-klein-4b-fp8.safetensors",
                hfRepo = "black-forest-labs/FLUX.2-klein-4b-fp8",
                msRepo = "black-forest-labs/FLUX.2-klein-4b-fp8",
                ggufRemoteName = "flux-2-klein-4b-fp8.safetensors",
                ggufBytes = 4_070_624_520L,
                extraFiles = listOf(
                    "flux2-klein-te.gguf",
                    "flux2-klein-vae.safetensors",
                    "qwen3-4b-tokenizer.json"
                ),
                extraFileRepos = mapOf(
                    "flux2-klein-te.gguf" to "bartowski/Qwen_Qwen3-4B-GGUF|Qwen_Qwen3-4B-Q4_0.gguf",
                    "flux2-klein-vae.safetensors" to "Comfy-Org/flux2-klein-9B|split_files/vae/flux2-vae.safetensors",
                    "qwen3-4b-tokenizer.json" to "Qwen/Qwen3-4B|tokenizer.json"
                ),
                extraFileMsRepos = mapOf(
                    "flux2-klein-te.gguf" to "bartowski/Qwen_Qwen3-4B-GGUF|Qwen_Qwen3-4B-Q4_0.gguf",
                    "flux2-klein-vae.safetensors" to "Comfy-Org/flux2-klein-9B|split_files/vae/flux2-vae.safetensors",
                    "qwen3-4b-tokenizer.json" to "Qwen/Qwen3-4B|tokenizer.json"
                ),
                extraFileBytes = mapOf(
                    "flux2-klein-te.gguf" to 2_375_773_120L,
                    "flux2-klein-vae.safetensors" to 336_211_292L,
                    "qwen3-4b-tokenizer.json" to 11_422_654L
                ),
                defaultSteps = 4,
                defaultCfg = 1.0f
            ),
            ModelInfo(
                id = "sd-flux2-klein-9b",
                displayName = "FLUX.2 Klein 9B (Q4_0)",
                descriptionResName = "model_desc_flux2_klein_9b",
                ggufFileName = "flux2-klein-9b-Q4_0.gguf",
                hfRepo = "leejet/FLUX.2-klein-9B-GGUF",
                msRepo = "leejet/FLUX.2-klein-9B-GGUF",
                ggufRemoteName = "flux-2-klein-9b-Q4_0.gguf",
                ggufBytes = 5_616_208_032L,
                extraFiles = listOf(
                    "qwen3-8b-q4_0.gguf",
                    "flux2-klein-vae.safetensors",
                    "qwen3-8b-tokenizer.json"
                ),
                extraFileRepos = mapOf(
                    "qwen3-8b-q4_0.gguf" to "bartowski/Qwen_Qwen3-8B-GGUF|Qwen_Qwen3-8B-Q4_0.gguf",
                    "flux2-klein-vae.safetensors" to "Comfy-Org/flux2-klein-9B|split_files/vae/flux2-vae.safetensors",
                    "qwen3-8b-tokenizer.json" to "Qwen/Qwen3-8B|tokenizer.json"
                ),
                extraFileMsRepos = mapOf(
                    "qwen3-8b-q4_0.gguf" to "bartowski/Qwen_Qwen3-8B-GGUF|Qwen_Qwen3-8B-Q4_0.gguf",
                    "flux2-klein-vae.safetensors" to "Comfy-Org/flux2-klein-9B|split_files/vae/flux2-vae.safetensors",
                    "qwen3-8b-tokenizer.json" to "Qwen/Qwen3-8B|tokenizer.json"
                ),
                extraFileBytes = mapOf(
                    "qwen3-8b-q4_0.gguf" to 4_787_332_640L,
                    "flux2-klein-vae.safetensors" to 336_211_292L,
                    "qwen3-8b-tokenizer.json" to 11_422_654L
                ),
                defaultSteps = 4,
                defaultCfg = 1.0f
            ),
            // FLUX.3 Image Klein Q4_0 GGUF (leejet). Our fork already carries
            // the FLUX.3 Qwen3-VL conditioner (dit/042) and graph-cut support
            // (dit/055); jl.24 also ports nightmare dit/045, the HTP matmul
            // input scale (txt_in / mlp_out × 1/32) that stops FLUX.3's
            // matmul results from overflowing fp16 on the NPU. The VAE shares
            // the already-installed `flux2-vae.safetensors` from the MOSS
            // entries; text encoder/tokenizer are the Qwen3-VL-4B files.
            ModelInfo(
                id = "sd-flux3-image-klein-q40",
                displayName = "FLUX.3 Image Klein (Q4_0)",
                descriptionResName = "model_desc_flux3_image_klein_q40",
                ggufFileName = "flux3-image-klein-Q4_0.gguf",
                ggufRemoteName = "flux3-image-klein-Q4_0.gguf",
                hfRepo = "leejet/flux-3-image-klein-GGUF",
                msRepo = "leejet/flux-3-image-klein-GGUF",
                ggufBytes = 3_514_023_104L,
                extraFiles = listOf(
                    "qwen3-vl-4b-q4_0.gguf",
                    "flux2-vae.safetensors",
                    "qwen3-vl-4b-tokenizer.json"
                ),
                extraFileRepos = mapOf(
                    "qwen3-vl-4b-q4_0.gguf" to "bartowski/Qwen_Qwen3-VL-4B-Instruct-GGUF|Qwen_Qwen3-VL-4B-Instruct-Q4_0.gguf",
                    "flux2-vae.safetensors" to "Comfy-Org/flux2-klein-9B|split_files/vae/flux2-vae.safetensors",
                    "qwen3-vl-4b-tokenizer.json" to "Qwen/Qwen3-VL-4B-Instruct|tokenizer.json"
                ),
                extraFileMsRepos = mapOf(
                    "qwen3-vl-4b-q4_0.gguf" to "bartowski/Qwen_Qwen3-VL-4B-Instruct-GGUF|Qwen_Qwen3-VL-4B-Instruct-Q4_0.gguf",
                    "flux2-vae.safetensors" to "fengerhu1/moss-image-hexagon|flux2-vae.safetensors",
                    "qwen3-vl-4b-tokenizer.json" to "Qwen/Qwen3-VL-4B-Instruct|tokenizer.json"
                ),
                extraFileBytes = mapOf(
                    "qwen3-vl-4b-q4_0.gguf" to 2_375_774_112L,
                    "flux2-vae.safetensors" to 336_211_292L,
                    "qwen3-vl-4b-tokenizer.json" to 7_032_403L
                ),
                defaultSteps = 16,
                defaultCfg = 1.0f,
                adaptedForHexV73 = true
            ),
            ModelInfo(
                id = "sd-flux3-image-klein",
                displayName = "FLUX.3 Image Klein (FP8)",
                descriptionResName = "model_desc_flux3_image_klein",
                ggufFileName = "flux3-image-klein-fp8.safetensors",
                hfRepo = "unsloth/flux-3-image-klein",
                msRepo = "unsloth/flux-3-image-klein",
                ggufRemoteName = "variants/fp8r/model.safetensors",
                ggufBytes = 6_270_949_144L,
                extraFiles = listOf(
                    "qwen3-vl-4b-q4_0.gguf",
                    "flux2-klein-vae.safetensors",
                    "qwen3-vl-4b-tokenizer.json"
                ),
                extraFileRepos = mapOf(
                    "qwen3-vl-4b-q4_0.gguf" to "bartowski/Qwen_Qwen3-VL-4B-Instruct-GGUF|Qwen_Qwen3-VL-4B-Instruct-Q4_0.gguf",
                    "flux2-klein-vae.safetensors" to "Comfy-Org/flux2-klein-9B|split_files/vae/flux2-vae.safetensors",
                    "qwen3-vl-4b-tokenizer.json" to "Qwen/Qwen3-VL-4B-Instruct|tokenizer.json"
                ),
                extraFileMsRepos = mapOf(
                    "qwen3-vl-4b-q4_0.gguf" to "bartowski/Qwen_Qwen3-VL-4B-Instruct-GGUF|Qwen_Qwen3-VL-4B-Instruct-Q4_0.gguf",
                    "flux2-klein-vae.safetensors" to "Comfy-Org/flux2-klein-9B|split_files/vae/flux2-vae.safetensors",
                    "qwen3-vl-4b-tokenizer.json" to "Qwen/Qwen3-VL-4B-Instruct|tokenizer.json"
                ),
                extraFileBytes = mapOf(
                    "qwen3-vl-4b-q4_0.gguf" to 2_375_774_112L,
                    "flux2-klein-vae.safetensors" to 336_211_292L,
                    "qwen3-vl-4b-tokenizer.json" to 7_032_403L
                ),
                defaultSteps = 16,
                defaultCfg = 1.0f
            ),
            ModelInfo(
                id = "sd-qwen-image-2-1",
                displayName = "Qwen-Image 2.1 (FP8)",
                descriptionResName = "model_desc_qwen_image_2_1",
                ggufFileName = "qwen-image-2.1-fp8.safetensors",
                hfRepo = "unsloth/Qwen-Image-2.1-FP8",
                msRepo = "unsloth/Qwen-Image-2.1-FP8",
                ggufRemoteName = "Qwen-Image-2.1-FP8.safetensors",
                ggufBytes = 7_122_877_560L,
                extraFiles = listOf(
                    "qwen3-vl-8b-q4_0.gguf",
                    "qwen-image-2.1-vae.safetensors",
                    "qwen3-vl-8b-tokenizer.json",
                    "qwen3-vl-8b-mmproj-f16.gguf"
                ),
                extraFileRepos = mapOf(
                    "qwen3-vl-8b-q4_0.gguf" to "bartowski/Qwen_Qwen3-VL-8B-Instruct-GGUF|Qwen_Qwen3-VL-8B-Instruct-Q4_0.gguf",
                    "qwen-image-2.1-vae.safetensors" to "Comfy-Org/Qwen-Image-2.1|vae/qwen_image_2.1_vae_bf16.safetensors",
                    "qwen3-vl-8b-tokenizer.json" to "Qwen/Qwen3-VL-8B-Instruct|tokenizer.json",
                    "qwen3-vl-8b-mmproj-f16.gguf" to "bartowski/Qwen_Qwen3-VL-8B-Instruct-GGUF|mmproj-Qwen_Qwen3-VL-8B-Instruct-f16.gguf"
                ),
                extraFileMsRepos = mapOf(
                    "qwen3-vl-8b-q4_0.gguf" to "bartowski/Qwen_Qwen3-VL-8B-Instruct-GGUF|Qwen_Qwen3-VL-8B-Instruct-Q4_0.gguf",
                    "qwen-image-2.1-vae.safetensors" to "Comfy-Org/Qwen-Image-2.1|vae/qwen_image_2.1_vae_bf16.safetensors",
                    "qwen3-vl-8b-tokenizer.json" to "Qwen/Qwen3-VL-8B-Instruct|tokenizer.json",
                    "qwen3-vl-8b-mmproj-f16.gguf" to "bartowski/Qwen_Qwen3-VL-8B-Instruct-GGUF|mmproj-Qwen_Qwen3-VL-8B-Instruct-f16.gguf"
                ),
                extraFileBytes = mapOf(
                    "qwen3-vl-8b-q4_0.gguf" to 4_787_333_600L,
                    "qwen-image-2.1-vae.safetensors" to 675_509_688L,
                    "qwen3-vl-8b-tokenizer.json" to 7_032_403L,
                    "qwen3-vl-8b-mmproj-f16.gguf" to 1_159_029_920L
                ),
                defaultSteps = 20,
                defaultCfg = 1.0f
            ),
            ModelInfo(
                id = "sd-qwen-image-2-1-turbo",
                displayName = "Qwen-Image 2.1 Turbo (FP8)",
                descriptionResName = "model_desc_qwen_image_2_1_turbo",
                ggufFileName = "qwen-image-2.1-turbo-fp8.safetensors",
                hfRepo = "unsloth/Qwen-Image-2.1-Turbo-FP8",
                msRepo = "unsloth/Qwen-Image-2.1-Turbo-FP8",
                ggufRemoteName = "Qwen-Image-2.1-Turbo-FP8.safetensors",
                ggufBytes = 7_122_899_992L,
                extraFiles = listOf(
                    "qwen3-vl-8b-q4_0.gguf",
                    "qwen-image-2.1-vae.safetensors",
                    "qwen3-vl-8b-tokenizer.json",
                    "qwen3-vl-8b-mmproj-f16.gguf"
                ),
                extraFileRepos = mapOf(
                    "qwen3-vl-8b-q4_0.gguf" to "bartowski/Qwen_Qwen3-VL-8B-Instruct-GGUF|Qwen_Qwen3-VL-8B-Instruct-Q4_0.gguf",
                    "qwen-image-2.1-vae.safetensors" to "Comfy-Org/Qwen-Image-2.1|vae/qwen_image_2.1_vae_bf16.safetensors",
                    "qwen3-vl-8b-tokenizer.json" to "Qwen/Qwen3-VL-8B-Instruct|tokenizer.json",
                    "qwen3-vl-8b-mmproj-f16.gguf" to "bartowski/Qwen_Qwen3-VL-8B-Instruct-GGUF|mmproj-Qwen_Qwen3-VL-8B-Instruct-f16.gguf"
                ),
                extraFileMsRepos = mapOf(
                    "qwen3-vl-8b-q4_0.gguf" to "bartowski/Qwen_Qwen3-VL-8B-Instruct-GGUF|Qwen_Qwen3-VL-8B-Instruct-Q4_0.gguf",
                    "qwen-image-2.1-vae.safetensors" to "Comfy-Org/Qwen-Image-2.1|vae/qwen_image_2.1_vae_bf16.safetensors",
                    "qwen3-vl-8b-tokenizer.json" to "Qwen/Qwen3-VL-8B-Instruct|tokenizer.json",
                    "qwen3-vl-8b-mmproj-f16.gguf" to "bartowski/Qwen_Qwen3-VL-8B-Instruct-GGUF|mmproj-Qwen_Qwen3-VL-8B-Instruct-f16.gguf"
                ),
                extraFileBytes = mapOf(
                    "qwen3-vl-8b-q4_0.gguf" to 4_787_333_600L,
                    "qwen-image-2.1-vae.safetensors" to 675_509_688L,
                    "qwen3-vl-8b-tokenizer.json" to 7_032_403L,
                    "qwen3-vl-8b-mmproj-f16.gguf" to 1_159_029_920L
                ),
                defaultSteps = 8,
                defaultCfg = 1.0f
            ),
            // Wan2.1 T2V 1.3B video generation (stable-diffusion.cpp video
            // pipeline). extraFiles = [UMT5 text encoder, Wan2.1 VAE]; the VAE
            // is shared with Krea 2 Turbo under the same on-disk name.
            ModelInfo(
                id = "sd-wan2.1-t2v-1.3b",
                displayName = "Wan2.1 T2V 1.3B (Q4_K_M)",
                descriptionResName = "model_desc_wan21_t2v_1_3b",
                ggufFileName = "wan2.1-t2v-1.3b-q4_k_m.gguf",
                hfRepo = "calcuis/wan-1.3b-gguf",
                msRepo = "calcuis/wan-1.3b-gguf",
                ggufRemoteName = "wan2.1_t2v_1.3b-q4_k_m.gguf",
                ggufBytes = 1_034_031_328L,
                extraFiles = listOf(
                    "umt5-xxl-encoder-q4_k_m.gguf",
                    "wan-2.1-vae.safetensors"
                ),
                extraFileRepos = mapOf(
                    "umt5-xxl-encoder-q4_k_m.gguf" to "city96/umt5-xxl-encoder-gguf|umt5-xxl-encoder-Q4_K_M.gguf",
                    "wan-2.1-vae.safetensors" to "Comfy-Org/Wan_2.1_ComfyUI_repackaged|split_files/vae/wan_2.1_vae.safetensors"
                ),
                extraFileMsRepos = mapOf(
                    "umt5-xxl-encoder-q4_k_m.gguf" to "city96/umt5-xxl-encoder-gguf|umt5-xxl-encoder-Q4_K_M.gguf",
                    "wan-2.1-vae.safetensors" to "Comfy-Org/Wan_2.1_ComfyUI_repackaged|split_files/vae/wan_2.1_vae.safetensors"
                ),
                extraFileBytes = mapOf(
                    "umt5-xxl-encoder-q4_k_m.gguf" to 3_655_145_312L,
                    "wan-2.1-vae.safetensors" to 253_815_318L
                ),
                defaultSteps = 20,
                defaultCfg = 6.0f,
                adaptedForHexV73 = true
            ),
            // Wan2.2 TI2V 5B Turbo video generation (Self-Forcing DMD 4-step
            // build, 24 fps, flow shift 5.0). extraFiles = [UMT5 text encoder,
            // TAEHV lightweight video decoder]; the UMT5 encoder is shared with
            // Wan2.1 under the same on-disk name. The TAEHV decoder is not
            // hosted on ModelScope, so it also races an hf-mirror direct URL.
            ModelInfo(
                id = "sd-wan2.2-ti2v-5b-turbo",
                displayName = "Wan2.2 TI2V 5B Turbo (Q4_0)",
                descriptionResName = "model_desc_wan22_ti2v_5b_turbo",
                ggufFileName = "wan2.2-ti2v-5b-turbo-q4_0.gguf",
                hfRepo = "hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF",
                ggufRemoteName = "Wan2_2-TI2V-5B-Turbo-Q4_0.gguf",
                directGgufUrl = "https://hf-mirror.com/hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF/resolve/main/Wan2_2-TI2V-5B-Turbo-Q4_0.gguf",
                ggufBytes = 3_033_897_696L,
                extraFiles = listOf(
                    "umt5-xxl-encoder-q4_k_m.gguf",
                    "wan-2.2-taehv.safetensors"
                ),
                extraFileRepos = mapOf(
                    "umt5-xxl-encoder-q4_k_m.gguf" to "city96/umt5-xxl-encoder-gguf|umt5-xxl-encoder-Q4_K_M.gguf",
                    "wan-2.2-taehv.safetensors" to "AbrahamPJ/nightmare-dit-engine|taehv/taew2_2.safetensors"
                ),
                extraFileMsRepos = mapOf(
                    "umt5-xxl-encoder-q4_k_m.gguf" to "city96/umt5-xxl-encoder-gguf|umt5-xxl-encoder-Q4_K_M.gguf"
                ),
                extraFileDirectUrls = mapOf(
                    "umt5-xxl-encoder-q4_k_m.gguf" to "https://hf-mirror.com/city96/umt5-xxl-encoder-gguf/resolve/main/umt5-xxl-encoder-Q4_K_M.gguf",
                    "wan-2.2-taehv.safetensors" to "https://hf-mirror.com/AbrahamPJ/nightmare-dit-engine/resolve/main/taehv/taew2_2.safetensors"
                ),
                extraFileBytes = mapOf(
                    "umt5-xxl-encoder-q4_k_m.gguf" to 3_655_145_312L,
                    "wan-2.2-taehv.safetensors" to 22_848_048L
                ),
                defaultSteps = 4,
                defaultCfg = 1.0f,
                adaptedForHexV73 = true
            )
        )

        /**
         * Retired catalog entries kept solely for upgrade continuity: hidden
         * unless local files already exist on disk, runnable when complete,
         * never downloadable, and deletable from Model Manager.
         */
        val RETIRED_MODELS: List<ModelInfo> = listOf(
            ModelInfo(
                id = "qwen4-35b-a3b-q2k",
                displayName = "Qwen4-35B-A3B (Q2_K, NPU)",
                descriptionResName = "model_desc_qwen4_q2k_retired",
                ggufFileName = "models/qwen4-les-hexagon.gguf",
                mmprojFileName = "models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf",
                mmprojOptionalForInference = true,
                quant = "Q2_K",
                bundleManifestFile = "SHA256SUMS",
                draftFileName = "models/Qwen4-35B-A3B-Dflash2-Q4_0.gguf",
                draftOptionalForInference = true,
                totalBytes = 25_504_863_028L,
                expertsDirectory = "experts-htp-tiled",
                expertsLayerCount = 40,
                imageMinTokens = 64,
                imageMaxTokens = 1024,
                defaultImageScaleFactor = 1.0f,
                standardVariant = StandardWeightVariant(
                    msRepo = "",
                    ggufFileName = "Qwen4-35B-A3B-Q2_K.gguf",
                    ggufBytes = 23_787_228_384L,
                    totalBytes = 23_787_228_384L,
                    displayNameGpu = "Qwen4-35B-A3B (Q2_K, GPU)",
                    displayNameCpu = "Qwen4-35B-A3B (Q2_K, CPU)",
                    descriptionResName = "model_desc_qwen4_q2k_retired",
                ),
                retired = true
            ),
            ModelInfo(
                id = "qwen4-35b-a3b",
                displayName = "Qwen4-35B-A3B (Q3_K Compact, NPU)",
                descriptionResName = "model_desc_qwen4_q3k_retired",
                ggufFileName = "models/qwen4-les-hexagon.gguf",
                mmprojFileName = "models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf",
                mmprojOptionalForInference = true,
                quant = "Q3_K",
                bundleManifestFile = "SHA256SUMS",
                draftFileName = "models/Qwen4-35B-A3B-Dflash2-Q4_0.gguf",
                draftOptionalForInference = true,
                totalBytes = 28_936_224_386L,
                expertsDirectory = "experts-htp-tiled",
                expertsLayerCount = 40,
                imageMinTokens = 64,
                imageMaxTokens = 1024,
                defaultImageScaleFactor = 1.0f,
                retired = true
            ),
            ModelInfo(
                id = "qwen4-35b-a3b-q40",
                displayName = "Qwen4-35B-A3B (Q4_0, NPU)",
                descriptionResName = "model_desc_qwen4_q40_retired",
                ggufFileName = "models/qwen4-les-hexagon.gguf",
                mmprojFileName = "models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf",
                mmprojOptionalForInference = true,
                quant = "Q4_0",
                bundleManifestFile = "SHA256SUMS",
                draftFileName = "models/Qwen4-35B-A3B-Dflash2-Q4_0.gguf",
                draftOptionalForInference = true,
                totalBytes = 33_245_277_855L,
                expertsDirectory = "experts-htp-tiled",
                expertsLayerCount = 40,
                imageMinTokens = 64,
                imageMaxTokens = 1024,
                defaultImageScaleFactor = 1.0f,
                retired = true
            ),
            ModelInfo(
                id = "qwen4-35b-a3b-gsq-rco-q3k",
                displayName = "Qwen4-35B-A3B (Max IQ · GSQ-RCO, NPU)",
                descriptionResName = "model_desc_qwen4_gsq_rco_q3k_retired",
                ggufFileName = "models/qwen4-les-hexagon.gguf",
                mmprojFileName = "models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf",
                mmprojOptionalForInference = true,
                quant = "Q3_K",
                bundleManifestFile = "SHA256SUMS",
                draftFileName = "models/Qwen4-35B-A3B-Dflash2-Q4_0.gguf",
                draftOptionalForInference = true,
                totalBytes = 28_986_894_129L,
                expertsDirectory = "experts-htp-tiled",
                expertsLayerCount = 40,
                imageMinTokens = 64,
                imageMaxTokens = 1024,
                defaultImageScaleFactor = 1.0f,
                retired = true
            ),
            ModelInfo(
                id = "qwen4-35b-a3b-q4k",
                displayName = "Qwen4-35B-A3B (Q4_K, NPU)",
                descriptionResName = "model_desc_qwen4_q4k_retired",
                ggufFileName = "models/qwen4-les-hexagon.gguf",
                quant = "Q4_K",
                bundleManifestFile = "SHA256SUMS",
                draftFileName = "models/Qwen4-35B-A3B-Dflash2-Q4_0.gguf",
                draftOptionalForInference = true,
                totalBytes = 34_737_929_722L,
                expertsDirectory = "experts-htp-tiled",
                expertsLayerCount = 40,
                imageMinTokens = 64,
                imageMaxTokens = 1024,
                defaultImageScaleFactor = 1.0f,
                retired = true
            )
        )

        /** All active + retired catalog entries. */
        val ALL_KNOWN_MODELS: List<ModelInfo> = AVAILABLE_MODELS + RETIRED_MODELS

        // The default selection is Qwen4-35B-A3B Pure-NPU IQ2 (first in AVAILABLE_MODELS).
        val DEFAULT_MODEL = AVAILABLE_MODELS.firstOrNull { it.id == "qwen4-35b-a3b-iq2-nl-g16" }
            ?: AVAILABLE_MODELS.first()

        /**
         * Models runnable on [backend], resolved to their backend-appropriate
         * weight repos. When [includeInstalledRetired] is provided, retired
         * models supported on [backend] that still have files on disk are
         * appended so upgrading users can run or delete them.
         */
        fun availableModelsFor(
            backend: RuntimeBackend,
            includeInstalledRetired: ((ModelInfo) -> Boolean)? = null
        ): List<ModelInfo> {
            val active = AVAILABLE_MODELS
                .filter { it.isSupportedOn(backend) }
                .map { it.resolvedForBackend(backend) }
            if (includeInstalledRetired == null) return active
            val installedRetired = RETIRED_MODELS
                .filter { it.isSupportedOn(backend) }
                .map { it.resolvedForBackend(backend) }
                .filter(includeInstalledRetired)
            return if (installedRetired.isEmpty()) active else active + installedRetired
        }

        /** Default model for [backend]. Non-Snapdragon devices start on compact Qwen3-VL-4B. */
        fun defaultModelFor(backend: RuntimeBackend): ModelInfo {
            val models = availableModelsFor(backend)
            if (backend.isHexagonNpu) {
                return models.firstOrNull { it.id == DEFAULT_MODEL.id } ?: models.first()
            }
            return models.firstOrNull { it.id == "qwen3-vl-4b-instruct" }
                ?: models.firstOrNull { it.id == DEFAULT_MODEL.id }
                ?: DEFAULT_MODEL.resolvedForBackend(backend)
        }

        /**
         * Looks up [modelId] resolved for [backend], or null when unsupported on [backend].
         * Set [includeRetired] = true when resolving an already-installed retired model
         * (e.g. for running, benchmarking, or deleting local weights); fresh downloads
         * keep [includeRetired] = false so retired tiers are never re-downloaded.
         */
        fun findModelFor(
            modelId: String?,
            backend: RuntimeBackend,
            includeRetired: Boolean = false
        ): ModelInfo? {
            if (modelId.isNullOrBlank()) return null
            val pool = if (includeRetired) ALL_KNOWN_MODELS else AVAILABLE_MODELS
            val raw = pool.firstOrNull { it.id == modelId } ?: return null
            if (!raw.isSupportedOn(backend)) return null
            return raw.resolvedForBackend(backend)
        }

        /**
         * All known per-model directory names under `files/models/`.
         * Active models (both tiled and `-std` variants) are always included so
         * switching backends or tabs never misclassifies an active model as an
         * orphan. Retired models are included when supported on [activeBackend]
         * (where they already appear as cards in Model Manager), or always when
         * [activeBackend] is null.
         */
        fun knownStorageDirNames(activeBackend: RuntimeBackend? = null): Set<String> {
            val names = LinkedHashSet<String>()
            fun addModelDirs(model: ModelInfo) {
                names += model.effectiveDirName
                if (model.standardVariant != null) {
                    names += "${model.id}-std"
                }
            }
            for (model in AVAILABLE_MODELS) {
                addModelDirs(model)
            }
            for (model in RETIRED_MODELS) {
                if (activeBackend == null || model.isSupportedOn(activeBackend)) {
                    addModelDirs(model)
                }
            }
            return names
        }

        /**
         * Formats an approximate on-disk storage footprint in decimal GB/MB
         * (matching bundle totals in [AVAILABLE_MODELS], e.g. "~25.0 GB" or "~850 MB").
         * Returns null when [bytes] is non-positive.
         */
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