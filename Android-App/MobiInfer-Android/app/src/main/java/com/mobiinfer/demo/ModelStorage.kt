package com.mobiinfer.demo

import android.content.Context
import android.content.SharedPreferences
import android.os.Build
import android.system.ErrnoException
import android.system.Os
import android.system.OsConstants
import android.util.Log
import com.mobiinfer.demo.model.definitions.miniCpmO55Family
import com.mobiinfer.demo.model.definitions.miniCpmO55SharedSidecarSha256
import java.io.File
import java.io.FileInputStream
import java.io.IOException
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger

/**
 * On-disk model storage layout, shared accessory reference counting,
 * completeness verification, cached SHA-256 checks, and legacy directory
 * migration.
 */
object ModelStorage {
    private const val TAG = "ModelStorage"
    const val MODEL_SUBDIR = "models"
    private const val DIGEST_CACHE_PREFS_NAME = "mobiinfer_sha256_cache"
    private const val DIGEST_BUFFER_BYTES = 256 * 1024
    private val SHA256_HEX_REGEX = Regex("^[0-9a-f]{64}$")

    private const val OMNI_AUDIO_Q8_0_REL = "audio/MiniCPM-o-5-audio-Q8_0.gguf"
    private const val OMNI_AUDIO_F16_REL = "audio/MiniCPM-o-5-audio-F16.gguf"
    private const val OMNI_TTS_Q8_0_REL = "tts/MiniCPM-o-5-tts-Q8_0.gguf"
    private const val OMNI_TTS_F16_REL = "tts/MiniCPM-o-5-tts-F16.gguf"

    private val TOKEN2WAV_ENCODER_CANDIDATES = listOf(
        "encoder-F16.gguf",
        "encoder-Q8_0.gguf",
        "encoder.gguf",
        "encoder-F32.gguf",
    )
    private val TOKEN2WAV_FLOW_MATCHING_CANDIDATES = listOf(
        "flow_matching-F16.gguf",
        "flow_matching-Q8_0.gguf",
        "flow_matching.gguf",
        "flow_matching-F32.gguf",
    )
    private val TOKEN2WAV_FLOW_EXTRA_CANDIDATES = listOf(
        "flow_extra-Q8_0.gguf",
        "flow_extra-F16.gguf",
        "flow_extra.gguf",
        "flow_extra-F32.gguf",
    )
    private val TOKEN2WAV_VOCODER_CANDIDATES = listOf(
        "causal_hift-F16.gguf",
        "causal_hift.gguf",
        "causal_hift-F32.gguf",
        "hifigan2.gguf",
    )
    private val TOKEN2WAV_PROMPT_CACHE_CANDIDATES = listOf(
        "prompt_cache-nt3.gguf",
        "prompt_cache-nt4.gguf",
        "prompt_cache-nt6.gguf",
        "prompt_cache.gguf",
        "prompt_bundle_en/prompt_cache.gguf",
    )

    internal interface DigestCachePersistence {
        fun loadAll(): Map<String, String>
        fun put(key: String, value: String)
        fun removeKeys(keys: Collection<String>)
    }

    private class SharedPrefsDigestCachePersistence(
        private val prefs: SharedPreferences
    ) : DigestCachePersistence {
        override fun loadAll(): Map<String, String> {
            val out = HashMap<String, String>()
            for ((k, v) in prefs.all) {
                if (v is String) out[k] = v
            }
            return out
        }

        override fun put(key: String, value: String) {
            prefs.edit().putString(key, value).apply()
        }

        override fun removeKeys(keys: Collection<String>) {
            if (keys.isEmpty()) return
            val editor = prefs.edit()
            for (k in keys) editor.remove(k)
            editor.apply()
        }
    }

    // Shared accessory file names mapped to the model id actively writing them.
    // Deletion checks this so it never unlinks a file mid-transfer, and partial
    // progress checks it so sibling variants never inherit another model's live
    // `.tmp` progress bar.
    private val liveSharedDownloadOwners = ConcurrentHashMap<String, String>()

    internal fun markLiveSharedDownload(name: String, modelId: String) {
        liveSharedDownloadOwners[name] = modelId
    }

    internal fun unmarkLiveSharedDownload(name: String, modelId: String) {
        liveSharedDownloadOwners.remove(name, modelId)
    }

    internal fun isLiveSharedDownload(name: String): Boolean =
        liveSharedDownloadOwners.containsKey(name)

    internal fun liveSharedDownloadOwner(name: String): String? =
        liveSharedDownloadOwners[name]

    internal fun clearLiveSharedDownloadsForTest() {
        liveSharedDownloadOwners.clear()
    }

    // Cache of (file length + mtime) -> SHA-256 plus per-path lock so
    // concurrent UI refreshes coalesce on one hash pass and transient I/O
    // races (concurrent delete/download) never crash the caller.
    private val fileSha256Cache = ConcurrentHashMap<String, Pair<String, String>>()
    private val fileSha256Locks = ConcurrentHashMap<String, Any>()
    private val digestCacheInitLock = Any()
    @Volatile
    private var digestCacheStore: DigestCachePersistence? = null
    internal val sha256ComputeCount = AtomicInteger(0)
    // In-memory cache of whether a model directory currently has local files on disk,
    // updated by off-main scans/deletes so Main-thread getSelectedModel() never does disk I/O.
    private val localFilesPresenceCache = ConcurrentHashMap<String, Boolean>()

    internal fun defaultRoot(context: Context): File = File(context.filesDir, MODEL_SUBDIR)

    internal fun roots(context: Context): List<File> =
        ModelPrefsStore.modelStorageRoots(ModelPrefsStore.prefs(context), defaultRoot(context))

    fun modelDir(context: Context): String = roots(context).first().absolutePath

    internal fun activeRoot(context: Context): File = roots(context).first()

    internal fun extraInRoot(root: File, name: String): File? =
        resolveLocalScannedFile(root, "shared/$name")

    /** Private imports are separate from catalog downloads, migrations and orphan cleanup. */
    internal fun importRoot(context: Context) = File(context.filesDir, "imported-models")

    /** Pure-JVM resolver for a scanned relative file path contained under [modelRootDir]. */
    internal fun resolveLocalScannedFile(modelRootDir: File, relativePath: String?): File? {
        val relative = relativePath
        if (relative.isNullOrEmpty() || ':' in relative || '\\' in relative ||
            relative.split('/').any { it.isEmpty() || it == "." || it == ".." }
        ) {
            return null
        }
        val rootCanonical = try {
            modelRootDir.canonicalFile
        } catch (_: java.io.IOException) {
            return null
        }
        val candidate = File(rootCanonical, relative)
        val canonical = try {
            candidate.canonicalFile
        } catch (_: java.io.IOException) {
            return null
        }
        val rootPrefix = rootCanonical.absolutePath.let {
            if (it.endsWith(File.separator)) it else it + File.separator
        }
        return candidate.takeIf {
            canonical == candidate.absoluteFile && canonical.absolutePath.startsWith(rootPrefix)
        }
    }

    /**
     * Pure-JVM bundle root resolver. [ModelInfo.localBundleDir] may be `"."`
     * (bundle unpacked directly into the active model root) or a relative
     * subdirectory path; escaping / traversal paths return null.
     */
    internal fun localBundleRootDir(modelRootDir: File, model: ModelInfo): File? {
        val raw = model.localBundleDir ?: return null
        if (raw.isEmpty() || raw == ".") return try {
            modelRootDir.canonicalFile
        } catch (_: java.io.IOException) {
            null
        }
        return resolveLocalScannedFile(modelRootDir, raw)
    }

    private fun localRoot(context: Context, model: ModelInfo): File =
        model.localSourcePath?.let { File(it).parentFile } ?: importRoot(context)

    fun modelDirFor(context: Context, model: ModelInfo): String {
        if (!model.isLocal) return ModelDownloader.installedDirectory(context, model).absolutePath
        val root = localRoot(context, model)
        val directory = if (model.localBundleDir != null) {
            localBundleRootDir(root, model)
        } else {
            resolveLocalScannedFile(root, model.localRelativePath)?.parentFile
        }
        return requireNotNull(directory) { "Invalid local model directory" }.absolutePath
    }

    fun modelPath(context: Context, model: ModelInfo): String {
        if (!model.isLocal) return File(modelDirFor(context, model), model.ggufFileName).absolutePath
        return requireNotNull(resolveLocalScannedFile(localRoot(context, model), model.localRelativePath)) {
            "Invalid local model path"
        }.absolutePath
    }

    fun trustedPackageFile(context: Context, model: ModelInfo): File {
        require(!isUnsafeDirName(model.effectiveDirName)) {
            "Unsafe model directory name: ${model.effectiveDirName}"
        }
        return File(File(context.filesDir, MoeProfile.TRUST_DIR), "${model.effectiveDirName}.json")
    }

    fun profileFile(context: Context, model: ModelInfo): File {
        require(!isUnsafeDirName(model.effectiveDirName)) {
            "Unsafe model directory name: ${model.effectiveDirName}"
        }
        return File(File(context.filesDir, MoeProfile.PROFILE_DIR), "${model.effectiveDirName}.json")
    }

    fun mmprojPath(context: Context, model: ModelInfo): String? {
        val mmproj = model.mmprojFileName ?: return null
        return File(modelDirFor(context, model), mmproj).absolutePath
    }

    /**
     * Resolves the effective vision projector (`mmproj`) path for [model]:
     *  1. Returns the catalog-declared [mmprojPath] when present and complete.
     *  2. Otherwise auto-detects a user-sideloaded `mmproj*.gguf` placed in the
     *     model's directory (or `models/` / GGUF parent subdir) so models whose
     *     catalog entry is text-only (such as Qwen4) gain vision immediately when
     *     a local projector is dropped alongside the weights.
     * Returns null for text-to-image / TTS models or when no complete mmproj exists.
     */
    fun resolveEffectiveMmprojPath(context: Context, model: ModelInfo): String? =
        resolveEffectiveMmprojPath(File(modelDirFor(context, model)), model)

    fun resolveEffectiveMmprojPath(modelRootDir: File, model: ModelInfo): String? {
        if (model.isImage || model.isTts) return null
        val catalogName = model.mmprojFileName
        if (catalogName != null) {
            val candidates = model.duplexVisionFiles?.preferred?.takeIf { catalogName in it } ?: listOf(catalogName)
            resolveOmniSidecar(modelRootDir, model, candidates)?.let { return it.absolutePath }
        }
        // Only an explicitly associated projector belongs to a local package.
        if (model.isLocal || supportsSharedOmniSidecars(model)) return null
        return findSideloadedMmproj(modelRootDir, model.ggufFileName)?.absolutePath
    }

    internal fun resolveOmniVideoPath(
        modelRootDir: File,
        model: ModelInfo,
        precision: String? = System.getenv("OMNI_VISION_PRECISION"),
    ): String? {
        val files = model.duplexVisionFiles
        if (files == null || !model.supportsDuplex) {
            return resolveEffectiveMmprojPath(modelRootDir, model)
        }
        val candidates = when (precision) {
            "q8_0" -> listOf(files.fastQ8)
            "f16" -> listOf(files.paddedF16)
            else -> files.preferred
        }
        return resolveOmniSidecar(modelRootDir, model, candidates)?.absolutePath
    }

    /**
     * True when [model] supports image input — either declared multimodal with
     * a required projector, OR (for text-only / optional-projector models such
     * as Qwen4) when a complete `mmproj*.gguf` file is actually present on disk.
     */
    fun hasVisionSupport(context: Context, model: ModelInfo): Boolean =
        hasVisionSupport(File(modelDirFor(context, model)), model)

    internal fun hasVisionSupport(modelRootDir: File, model: ModelInfo): Boolean {
        if (model.isImage || model.isTts) return false
        if (!model.isTextOnly && !model.mmprojOptionalForInference) return true
        return resolveEffectiveMmprojPath(modelRootDir, model) != null
    }

    /**
     * Scans [modelRootDir] (plus `models/` and the parent directory of
     * [ggufRelativePath] if nested) for a complete, non-empty `mmproj*.gguf`
     * file, preferring Hexagon HTP padded (`pad4320`) and high-precision
     * (`q8_0`/`f16`/`bf16`) projectors deterministically.
     */
    internal fun findSideloadedMmproj(
        modelRootDir: File,
        ggufRelativePath: String? = null
    ): File? {
        val rootCanonical = try {
            modelRootDir.canonicalPath
        } catch (_: Throwable) {
            return null
        }
        val rootPrefix = if (rootCanonical.endsWith(File.separator)) {
            rootCanonical
        } else {
            rootCanonical + File.separator
        }
        val searchDirs = linkedSetOf<File>()
        if (modelRootDir.isDirectory) searchDirs += modelRootDir
        val modelsSubdir = File(modelRootDir, "models")
        if (modelsSubdir.isDirectory) searchDirs += modelsSubdir
        if (!ggufRelativePath.isNullOrBlank()) {
            val ggufParent = File(modelRootDir, ggufRelativePath).parentFile
            if (ggufParent != null && ggufParent.isDirectory) {
                searchDirs += ggufParent
            }
        }
        if (searchDirs.isEmpty()) return null

        val candidates = mutableListOf<File>()
        val seenPaths = hashSetOf<String>()
        for (dir in searchDirs) {
            val dirCanonical = try {
                dir.canonicalPath
            } catch (_: Throwable) {
                continue
            }
            if (dirCanonical != rootCanonical && !dirCanonical.startsWith(rootPrefix)) continue
            val files = dir.listFiles() ?: continue
            for (file in files) {
                val lower = file.name.lowercase(Locale.ROOT)
                if (!lower.startsWith("mmproj") || !lower.endsWith(".gguf")) continue
                if (!isCompleteGgufFile(file)) continue
                val canonical = try {
                    file.canonicalPath
                } catch (_: Throwable) {
                    continue
                }
                if (!canonical.startsWith(rootPrefix)) continue
                if (seenPaths.add(canonical)) {
                    candidates += file
                }
            }
        }
        return candidates.minWithOrNull(
            compareBy<File>(
                { mmprojPreferenceRank(it.name) },
                { it.name.lowercase(Locale.ROOT) },
                { it.absolutePath },
            )
        )
    }

    private fun isCompleteGgufFile(file: File): Boolean =
        isCompleteModelFile(file)

    private fun mmprojPreferenceRank(fileName: String): Int {
        val lower = fileName.lowercase(Locale.ROOT)
        return when {
            lower.contains("pad4320") -> 0
            lower.contains("q8_0") || lower.contains("f16") || lower.contains("bf16") -> 1
            else -> 2
        }
    }

    fun acousticPath(context: Context, model: ModelInfo): String? {
        val acoustic = model.acousticFileName ?: return null
        return File(modelDirFor(context, model), acoustic).absolutePath
    }

    fun audioPath(context: Context, model: ModelInfo): String? {
        val audio = model.audioFileName ?: return null
        return File(modelDirFor(context, model), audio).absolutePath
    }

    fun resolveEffectiveOmniAudioPath(context: Context, model: ModelInfo): String? =
        resolveEffectiveOmniAudioPath(File(modelDirFor(context, model)), model)

    fun resolveEffectiveOmniAudioPath(
        modelRootDir: File, model: ModelInfo, checkCancelled: () -> Unit = {},
    ): String? {
        val declared = model.audioFileName ?: return null
        return resolveOmniSidecar(
            modelRootDir, model, listOf(OMNI_AUDIO_Q8_0_REL, declared, OMNI_AUDIO_F16_REL), checkCancelled,
        )?.absolutePath
    }

    fun ttsPath(context: Context, model: ModelInfo): String? {
        val tts = model.ttsFileName ?: return null
        return File(modelDirFor(context, model), tts).absolutePath
    }

    fun resolveEffectiveOmniTtsPath(context: Context, model: ModelInfo): String? =
        resolveEffectiveOmniTtsPath(File(modelDirFor(context, model)), model)

    fun resolveEffectiveOmniTtsPath(
        modelRootDir: File, model: ModelInfo, checkCancelled: () -> Unit = {},
    ): String? {
        val declared = model.ttsFileName ?: return null
        return resolveOmniSidecar(
            modelRootDir, model, listOf(OMNI_TTS_Q8_0_REL, declared, OMNI_TTS_F16_REL), checkCancelled,
        )?.absolutePath
    }

    fun projectorPath(context: Context, model: ModelInfo): String? =
        resolveOmniProjector(File(modelDirFor(context, model)), model)?.absolutePath

    internal fun resolveOmniProjector(
        directory: File, model: ModelInfo, checkCancelled: () -> Unit = {},
    ): File? =
        resolveOmniSidecar(directory, model, listOfNotNull(model.projectorFileName), checkCancelled)

    fun token2wavDirPath(context: Context, model: ModelInfo): String? =
        resolveOmniToken2WavDir(File(modelDirFor(context, model)), model)?.absolutePath

    private const val OMNI_SHARED_PATH = "shared/minicpm-o-5_5"
    private const val OMNI_SHARED_TOKEN2WAV_ROOT = "$OMNI_SHARED_PATH/token2wav-bundle"
    private const val OMNI_DELETE_PREFIX = ".token2wav-delete-"
    private val legacyOmniDeleteStage = Regex(
        """\.token2wav-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}""",
    )
    private const val OMNI_VIEW_PREFIX = "omni-sidecars-"
    private val reapedOmniCaches = mutableSetOf<File>()
    internal val omniStorageLock = Any()

    internal fun supportsSharedOmniSidecars(model: ModelInfo) =
        !model.isLocal && model.family == miniCpmO55Family

    private fun omniSidecarRoots(modelsRoot: File, ownDir: File? = null): List<File> {
        val canonicalOwnDir = ownDir?.let { runCatching { it.canonicalFile }.getOrDefault(it) }
        return (listOf(File(modelsRoot, OMNI_SHARED_TOKEN2WAV_ROOT), File(modelsRoot, OMNI_SHARED_PATH)) + ModelInfo.ALL_KNOWN_MODELS
            .filter(::supportsSharedOmniSidecars)
            .map { File(modelsRoot, it.effectiveDirName) }.distinct().sortedBy { it.name })
            .filter {
                val resolved = resolveLocalScannedFile(modelsRoot, it.relativeTo(modelsRoot).path)
                resolved != null && resolved != canonicalOwnDir
            }
    }

    private fun installedOmniModelsRoot(directory: File, model: ModelInfo): File? =
        directory.parentFile?.takeIf {
            supportsSharedOmniSidecars(model) && directory.name == model.effectiveDirName &&
                !isSymbolicLink(it) && resolveLocalScannedFile(it, directory.name)?.canonicalFile == directory.canonicalFile
        }

    private fun completeOmniFile(root: File, path: String): File? =
        resolveLocalScannedFile(root, path)?.takeIf(::isCompleteModelFile)

    private fun verifiedOmniFile(root: File, path: String, sha256: String, checkCancelled: () -> Unit): File? {
        checkCancelled()
        return completeOmniFile(root, path)?.takeIf { cachedSha256(it) { checkCancelled() } == sha256 }
    }

    internal fun reuseOmniDownloadSidecar(
        modelsRoot: File,
        model: ModelInfo,
        path: String,
        sha256: String,
        target: File,
        checkCancelled: () -> Unit,
    ): Boolean {
        if (!supportsSharedOmniSidecars(model) || isSymbolicLink(modelsRoot) ||
            miniCpmO55SharedSidecarSha256[path] != sha256
        ) return false
        return omniSidecarRoots(modelsRoot, File(modelsRoot, model.effectiveDirName)).any { root ->
            val source = completeOmniFile(root, path) ?: return@any false
            linkVerifiedOmniSidecar(source, target, sha256, checkCancelled = checkCancelled)
        }
    }

    internal fun reusableOmniDownloadBytes(
        modelsRoot: File, model: ModelInfo, installed: File, staged: File, checkCancelled: () -> Unit = {},
    ): Long {
        if (!supportsSharedOmniSidecars(model) || isSymbolicLink(modelsRoot)) return 0L
        val sources = omniSidecarRoots(modelsRoot, installed)
        val candidateSidecars = model.bundleSidecars.takeIf { it.isNotEmpty() }
            ?.mapNotNull { file -> file.sha256?.let { file.path to it } }
            ?.toMap()
            ?: miniCpmO55SharedSidecarSha256
        return candidateSidecars.entries.sumOf { (path, digest) ->
            checkCancelled()
            val alreadyCounted = listOf(installed, staged).any { directory ->
                listOf("", ".part", ".tmp").any { suffix -> entryExists(File(directory, path + suffix)) }
            }
            if (alreadyCounted) 0L else sources.firstNotNullOfOrNull {
                verifiedOmniFile(it, path, digest, checkCancelled)
            }?.length() ?: 0L
        }
    }

    private fun resolveOmniSidecar(
        directory: File, model: ModelInfo, candidates: List<String>, checkCancelled: () -> Unit = {},
    ): File? {
        val modelsRoot = installedOmniModelsRoot(directory, model)
        if (supportsSharedOmniSidecars(model) &&
            (isSymbolicLink(directory) || directory.parentFile?.let(::isSymbolicLink) == true)
        ) return null
        val own = candidates.firstNotNullOfOrNull { path ->
            if (supportsSharedOmniSidecars(model)) completeOmniFile(directory, path)
            else File(directory, path).takeIf(::isCompleteModelFile)
        }
        return own ?: modelsRoot?.let { root ->
            omniSidecarRoots(root, directory).firstNotNullOfOrNull { fallback ->
                candidates.firstNotNullOfOrNull { path ->
                    miniCpmO55SharedSidecarSha256[path]?.let { verifiedOmniFile(fallback, path, it, checkCancelled) }
                }
            }
        }
    }

    internal fun resolveOmniDraftPath(directory: File, model: ModelInfo): File? =
        resolveOmniSidecar(directory, model, listOfNotNull(model.draftFileName))

    internal fun resolveOmniToken2WavDir(
        directory: File, model: ModelInfo, digests: Map<String, String> = miniCpmO55SharedSidecarSha256,
        checkCancelled: () -> Unit = {},
    ): File? {
        val relative = model.token2wavDir ?: return null
        val root = installedOmniModelsRoot(directory, model)
        if (root != null) recoverOmniDonorDeletes(root, relative, digests, checkCancelled)
        val own = if (supportsSharedOmniSidecars(model)) {
            if (isSymbolicLink(directory) || directory.parentFile?.let(::isSymbolicLink) == true) return null
            resolveLocalScannedFile(directory, relative)
        } else {
            File(directory, relative).takeIf {
                runCatching { it.canonicalPath.startsWith(directory.canonicalPath + File.separator) }.getOrDefault(false)
            }
        }
        if (own != null && hasValidToken2WavDir(own)) return own

        if (root == null) return null
        return omniSidecarRoots(root, directory).firstNotNullOfOrNull { fallback ->
            verifiedToken2WavDir(fallback, relative, digests, checkCancelled)
        }
    }

    private fun verifiedToken2WavDir(
        fallback: File, relative: String, digests: Map<String, String>, checkCancelled: () -> Unit = {},
    ): File? {
        val candidate = resolveLocalScannedFile(fallback, relative) ?: return null
        val canonicalFallback = runCatching { fallback.canonicalFile }.getOrDefault(fallback)
        return candidate.takeIf {
            hasValidToken2WavDir(it) && it.walkTopDown().all { entry ->
                val path = entry.relativeTo(canonicalFallback).invariantSeparatorsPath
                resolveLocalScannedFile(fallback, path) != null &&
                    (entry.isDirectory || digests[path]?.let { sha -> verifiedOmniFile(fallback, path, sha, checkCancelled) != null } == true)
            }
        }
    }

    internal fun reapAbandonedOmniSidecarViews(cacheDir: File) {
        synchronized(reapedOmniCaches) {
            if (!reapedOmniCaches.add(cacheDir.canonicalFile)) return
            cacheDir.listFiles().orEmpty().filter { it.name.startsWith(OMNI_VIEW_PREFIX) }.forEach {
                deleteDirectoryTreeSafe(it)
            }
        }
    }

    // Native discovery scans the dense file's directory for DSpark before modelDir.
    // Isolate the dense path if that scan could select an unsafe draft.
    internal fun needsIsolatedOmniDraftSearch(directory: File, model: ModelInfo): Boolean {
        if (!supportsSharedOmniSidecars(model)) return false
        val canonicalDir = runCatching { directory.canonicalFile }.getOrDefault(directory)
        val dense = File(canonicalDir, model.ggufFileName)
        val denseParent = dense.parentFile ?: return false
        val canonicalDenseParent = runCatching { dense.canonicalFile.parentFile }.getOrNull()
        val roots = setOfNotNull(canonicalDir, denseParent, canonicalDenseParent)
        return roots.any { root ->
            root.listFiles().orEmpty().any { file ->
                file.name.startsWith("dspark", ignoreCase = true) && file.extension.equals("gguf", ignoreCase = true) &&
                    (file.relativeToOrNull(canonicalDir)?.let { completeOmniFile(canonicalDir, it.path) } == null)
            }
        }
    }

    // JNI locates the projector next to TTS and Token2Wav next to the TTS directory.
    // Assemble a private view when native discovery needs files from different roots or a filtered layout.
    internal fun prepareOmniSidecarView(
        cacheDir: File,
        directory: File,
        model: ModelInfo,
        tts: File,
        isolateLlm: Boolean = false,
        audio: File? = null,
        vision: File? = null,
        digests: Map<String, String> = miniCpmO55SharedSidecarSha256,
        token2wavSource: File? = null,
        hardLink: (File, File) -> Boolean = ::linkOmniSidecar,
    ): File? {
        if (!supportsSharedOmniSidecars(model)) return null
        val canonicalDir = runCatching { directory.canonicalFile }.getOrDefault(directory)
        val projectorPath = checkNotNull(model.projectorFileName)
        val projector = checkNotNull(resolveOmniProjector(directory, model))
        val token2wav = token2wavSource ?: checkNotNull(resolveOmniToken2WavDir(directory, model, digests))
        val draft = resolveOmniDraftPath(directory, model)
        val tokenPath = checkNotNull(model.token2wavDir)
        val usesOwnDraft = draft == null || draft == File(canonicalDir, requireNotNull(model.draftFileName))
        fun isOwn(file: File) = file.startsWith(canonicalDir) || file.startsWith(directory)
        if ((audio == null || isOwn(audio)) && (vision == null || isOwn(vision)) && !isolateLlm && usesOwnDraft &&
            (tts == File(canonicalDir, "tts/${tts.name}") || tts == File(directory, "tts/${tts.name}")) &&
            projector == File(canonicalDir, projectorPath) && token2wav == File(canonicalDir, tokenPath)
        ) {
            val hasUnsafeToken2WavFiles = token2wav.walkTopDown().onEnter {
                it == token2wav || resolveLocalScannedFile(token2wav, it.relativeTo(token2wav).path) != null
            }.any { entry ->
                if (entry == token2wav) return@any false
                val relative = entry.relativeTo(token2wav).invariantSeparatorsPath
                // Partial downloads and metadata aren't loadable. Check directories before walking
                // into them, and check any weight or prompt payload native code could open.
                when {
                    entry.isDirectory -> resolveLocalScannedFile(token2wav, relative) == null
                    entry.extension.equals("gguf", ignoreCase = true) ||
                        entry.extension.equals("bin", ignoreCase = true) ->
                        completeOmniFile(token2wav, relative) == null
                    else -> false
                }
            }
            if (!hasUnsafeToken2WavFiles) return null
        }

        reapAbandonedOmniSidecarViews(cacheDir)
        val view = File(cacheDir, "$OMNI_VIEW_PREFIX${java.util.UUID.randomUUID()}")
        check(view.mkdir()) { "Could not create Omni sidecar directory" }
        try {
            fun link(file: File, path: String, own: Boolean = isOwn(file)) {
                val target = File(view, path)
                val linked = if (own) {
                    linkOmniSidecarViewEntry(file, target, hardLink)
                } else {
                    digests[path]?.let { digest ->
                        linkVerifiedOmniSidecar(file, target, digest, hardLink = hardLink) ||
                            (linkOmniSidecarViewEntry(file, target) { _, _ -> false } &&
                                computeDigest(target, "SHA-256") == digest)
                    } == true
                }
                check(linked) { "Could not prepare Omni sidecar: $path" }
            }
            if (isolateLlm) link(File(directory, model.ggufFileName).canonicalFile, model.ggufFileName, own = true)
            link(tts, "tts/${tts.name}")
            // The caller redirects these paths into the view using the original directory spelling.
            if (audio != null && !audio.startsWith(directory)) link(audio, "audio/${audio.name}")
            if (vision != null && !vision.startsWith(directory)) link(vision, "vision/${vision.name}")
            link(projector, projectorPath)
            if (draft != null) link(draft, checkNotNull(model.draftFileName))
            token2wav.walkTopDown().onEnter {
                it == token2wav || resolveLocalScannedFile(token2wav, it.relativeTo(token2wav).path) != null
            }.forEach { file ->
                val path = file.relativeTo(token2wav).invariantSeparatorsPath
                if (completeOmniFile(token2wav, path) != null) link(file, "$tokenPath/$path")
            }
            // Only this private view may resolve Token2Wav files through links.
            check(hasValidToken2WavDir(File(view, tokenPath), hasFile = { root, path ->
                val file = File(root, path)
                isCompleteModelFile(file) && (path != "prompt_cache-nt2.gguf" ||
                    (OmniEngine.requestsNt2PromptCache() && GgufMetadataReader.hasNt2PromptCache(file)))
            }))
            return view
        } catch (failure: Throwable) {
            deleteDirectoryTreeSafe(view)
            throw failure
        }
    }

    // Before publication, recover staged renames. After publication, reap the old bundle.
    private fun recoverOmniDonorDeletes(
        modelsRoot: File, tokenPath: String, digests: Map<String, String>, checkCancelled: () -> Unit = {},
    ): Boolean {
        val shared = resolveLocalScannedFile(modelsRoot, OMNI_SHARED_PATH) ?: return false
        return synchronized(omniStorageLock) {
            val entries = shared.listFiles().orEmpty()
            val legacyStages = entries.map { it.name.removeSuffix(".backup") }
                .filter(legacyOmniDeleteStage::matches).distinct()
            if (legacyStages.isEmpty() && entries.none { it.name.startsWith(OMNI_DELETE_PREFIX) }) {
                return@synchronized true
            }
            val bundle = resolveLocalScannedFile(shared, File(OMNI_SHARED_TOKEN2WAV_ROOT).name)
                ?: return@synchronized false
            val donors = ModelInfo.ALL_KNOWN_MODELS.filter(::supportsSharedOmniSidecars)
                .map { it.effectiveDirName }.distinct()
            val donorStages = donors.associateBy { "$OMNI_DELETE_PREFIX$it" }
            for (stageName in donorStages.keys + legacyStages) {
                val staging = resolveLocalScannedFile(shared, stageName) ?: return@synchronized false
                val backup = resolveLocalScannedFile(shared, "$stageName.backup") ?: return@synchronized false
                if (entryExists(backup)) {
                    if (entryExists(bundle)) {
                        if (!deleteDirectoryTreeSafe(backup)) return@synchronized false
                    } else if (!backup.renameTo(bundle)) {
                        return@synchronized false
                    }
                }
                if (!entryExists(staging)) continue
                val stagedPaths = mutableMapOf<String, File>()
                for (path in digests.keys.filter { it.startsWith("$tokenPath/") }) {
                    checkCancelled()
                    val staged = resolveLocalScannedFile(staging, path) ?: return@synchronized false
                    if (entryExists(staged)) {
                        if (verifiedOmniFile(staging, path, digests.getValue(path), checkCancelled) == null) {
                            return@synchronized false
                        }
                        stagedPaths[path] = staged
                    }
                }
                val donorName = donorStages[stageName]
                val completeLegacyStage = donorName == null &&
                    verifiedToken2WavDir(staging, tokenPath, digests, checkCancelled) != null
                val donor = if (donorName != null) {
                    resolveLocalScannedFile(modelsRoot, donorName) ?: return@synchronized false
                } else if (completeLegacyStage) {
                    bundle
                } else {
                    // RC2 did not record the donor. A partial staging tree can
                    // complete a tier whose remaining Token2Wav files still verify.
                    donors.firstNotNullOfOrNull { name ->
                        val root = resolveLocalScannedFile(modelsRoot, name) ?: return@firstNotNullOfOrNull null
                        val tokenDir = resolveLocalScannedFile(root, tokenPath) ?: return@firstNotNullOfOrNull null
                        if (stagedPaths.keys.none { !entryExists(File(root, it)) }) return@firstNotNullOfOrNull null
                        root.takeIf {
                            hasValidToken2WavDir(tokenDir) { dir, file ->
                                val path = File(dir, file).relativeTo(root).invariantSeparatorsPath
                                val digest = digests[path]
                                val candidate = if (entryExists(File(root, path))) {
                                    digest?.let { verifiedOmniFile(root, path, it, checkCancelled) }
                                } else {
                                    stagedPaths[path]
                                }
                                candidate != null && (file != "prompt_cache-nt2.gguf" ||
                                    (OmniEngine.requestsNt2PromptCache() && GgufMetadataReader.hasNt2PromptCache(candidate)))
                            }
                        }
                    } ?: bundle
                }
                for ((path, staged) in stagedPaths) {
                    checkCancelled()
                    val original = resolveLocalScannedFile(donor, path) ?: return@synchronized false
                    val digest = digests.getValue(path)
                    if (verifiedOmniFile(donor, path, digest, checkCancelled) != null) continue
                    original.parentFile?.mkdirs()
                    if (completeLegacyStage) {
                        if (!publishRecoveredOmniSidecar(staging, staged, original, digest, checkCancelled)) {
                            return@synchronized false
                        }
                    } else if (entryExists(original) || !staged.renameTo(original)) {
                        return@synchronized false
                    }
                    invalidateDigestCacheUnder(original)
                }
                if (!deleteDirectoryTreeSafe(staging)) return@synchronized false
                invalidateDigestCacheUnder(staging)
            }
            true
        }
    }

    private fun publishRecoveredOmniSidecar(
        staging: File, staged: File, original: File, digest: String, checkCancelled: () -> Unit,
    ): Boolean {
        // Keep the complete stage available until every replacement is published, so an
        // interrupted recovery can verify the same stage and retry the atomic renames.
        val replacement = File(staging, ".recover-${java.util.UUID.randomUUID()}")
        return try {
            if (!linkOmniSidecar(staged, replacement)) staged.copyTo(replacement)
            val verified = computeDigest(replacement, "SHA-256") { checkCancelled() } == digest
            verified && replacement.renameTo(original)
        } catch (_: IOException) {
            false
        } catch (_: SecurityException) {
            false
        } finally {
            replacement.delete()
        }
    }

    /** Preserve sidecars used by surviving sideloaded tiers before unlinking the donor. */
    internal fun deleteCatalogDirectory(
        directory: File,
        model: ModelInfo,
        digests: Map<String, String> = miniCpmO55SharedSidecarSha256,
        hardLink: (File, File) -> Boolean = ::linkOmniSidecar,
    ): Boolean = synchronized(omniStorageLock) {
        if (!supportsSharedOmniSidecars(model)) return@synchronized deleteDirectoryTreeSafe(directory)
        val modelsRoot = directory.parentFile ?: return@synchronized false
        if (isSymbolicLink(modelsRoot) ||
            !recoverOmniDonorDeletes(modelsRoot, requireNotNull(model.token2wavDir), digests)
        ) return@synchronized false
        val siblings = omniSidecarRoots(modelsRoot, directory).filter {
            it.parentFile == modelsRoot && completeOmniFile(it, model.ggufFileName) != null
        }
        if (siblings.isNotEmpty() && installedOmniModelsRoot(directory, model) != null) {
            val shared = resolveLocalScannedFile(modelsRoot, OMNI_SHARED_PATH) ?: return@synchronized false
            if (!preserveOmniSidecars(directory, siblings, shared, requireNotNull(model.token2wavDir), digests, hardLink)) {
                return@synchronized false
            }
        }
        if (entryExists(directory) && !deleteDirectoryTreeSafe(directory)) return@synchronized false
        if (siblings.isEmpty()) {
            val shared = resolveLocalScannedFile(modelsRoot, OMNI_SHARED_PATH) ?: return@synchronized false
            if (entryExists(shared) && !deleteDirectoryTreeSafe(shared)) return@synchronized false
            invalidateDigestCacheUnder(shared)
        }
        true
    }

    private fun preserveOmniSidecars(
        donor: File,
        siblings: List<File>,
        shared: File,
        tokenPath: String,
        digests: Map<String, String>,
        hardLink: (File, File) -> Boolean,
    ): Boolean {
        val bundle = File(shared, File(OMNI_SHARED_TOKEN2WAV_ROOT).name)
        val stageBundle = siblings.any { !hasValidToken2WavDir(File(it, tokenPath)) } &&
            verifiedToken2WavDir(donor, tokenPath, digests) != null &&
            verifiedToken2WavDir(bundle, tokenPath, digests) == null
        val staging = File(shared, "$OMNI_DELETE_PREFIX${donor.name}")
        val backup = File(shared, "${staging.name}.backup")
        val rollback = ArrayDeque<() -> Boolean>()
        var published = false
        try {
            // Stage the complete voice bundle before publishing any of its files.
            if (stageBundle) {
                if (!staging.mkdirs()) return false
                for ((path, digest) in digests) {
                    if (!path.startsWith("$tokenPath/")) continue
                    val source = completeOmniFile(donor, path) ?: continue
                    if (!preserveOmniSidecar(source, File(staging, path), digest, hardLink, rollback)) return false
                }
                if (!hasValidToken2WavDir(File(staging, tokenPath))) return false
            }
            for ((path, digest) in digests) {
                if (path.startsWith("$tokenPath/") || siblings.all { completeOmniFile(it, path) != null }) continue
                val source = verifiedOmniFile(donor, path, digest) {} ?: continue
                val target = resolveLocalScannedFile(shared, path) ?: return false
                if (verifiedOmniFile(shared, path, digest) {} == null &&
                    !preserveOmniSidecar(source, target, digest, hardLink, rollback)
                ) return false
            }
            if (stageBundle) {
                if (entryExists(bundle)) {
                    if (!bundle.renameTo(backup)) return false
                    rollback.addFirst { backup.renameTo(bundle) }
                }
                if (!staging.renameTo(bundle)) return false
            }
            published = true
            if (stageBundle) {
                publishStagedSha256(staging, bundle)
                deleteDirectoryTreeSafe(backup)
            }
            return true
        } finally {
            // Leave any staging data that could not be restored in place for recovery.
            if (!published) {
                var restored = true
                for (undo in rollback) {
                    if (!undo()) restored = false
                }
                if (restored) deleteDirectoryTreeSafe(staging)
                else Log.e(TAG, "Could not restore all Omni sidecars after deletion failed")
                invalidateDigestCacheUnder(staging)
            }
        }
    }

    private fun preserveOmniSidecar(
        source: File,
        target: File,
        digest: String,
        hardLink: (File, File) -> Boolean,
        rollback: ArrayDeque<() -> Boolean>,
    ): Boolean {
        if (linkVerifiedOmniSidecar(source, target, digest, hardLink = hardLink)) {
            rollback.addFirst {
                invalidateDigestCacheUnder(target)
                target.delete()
            }
            return true
        }
        if (entryExists(target) || entryExists(File(target.path + ".part"))) return false
        target.parentFile?.mkdirs()
        val staging = File(target.parentFile, ".sidecar-${java.util.UUID.randomUUID()}")
        return try {
            // Check the actual source even when its cached fingerprint matched.
            if (computeDigest(source, "SHA-256") != digest) return false
            if (source.renameTo(target)) {
                rollback.addFirst {
                    invalidateDigestCacheUnder(target)
                    target.renameTo(source)
                }
            } else {
                source.copyTo(staging)
                if (computeDigest(staging, "SHA-256") != digest || entryExists(target) ||
                    entryExists(File(target.path + ".part")) || !staging.renameTo(target)
                ) return false
                rollback.addFirst {
                    invalidateDigestCacheUnder(target)
                    target.delete()
                }
            }
            recordVerifiedSha256Internal(target, digest)
            true
        } catch (_: IOException) {
            false
        } catch (_: SecurityException) {
            false
        } finally {
            if (entryExists(staging)) staging.delete()
        }
    }

    internal fun linkVerifiedOmniSidecar(
        source: File,
        staged: File,
        expectedSha256: String,
        hardLink: (File, File) -> Boolean = ::linkOmniSidecar,
        checkCancelled: () -> Unit = {},
    ): Boolean {
        if (!hardLink(source, staged)) return false
        var verified = false
        try {
            if (isSymbolicLink(staged) || !isCompleteModelFile(staged)) return false
            // The source pathname and its cached fingerprint can both change.
            // Hash the staged inode directly, even on a fingerprint cache hit.
            if (computeDigest(staged, "SHA-256") { checkCancelled() } != expectedSha256) return false
            recordVerifiedSha256Internal(staged, expectedSha256)
            verified = true
            return true
        } catch (_: IOException) {
            return false
        } catch (_: SecurityException) {
            return false
        } finally {
            if (!verified) staged.delete()
        }
    }

    private fun linkOmniSidecarViewEntry(source: File, target: File, hardLink: (File, File) -> Boolean): Boolean {
        if (!isCompleteModelFile(source) || isSymbolicLink(source) || entryExists(target)) return false
        if (hardLink(source, target)) return true
        target.parentFile?.mkdirs()
        return try {
            if (Build.VERSION.SDK_INT == 0) {
                java.nio.file.Files.createSymbolicLink(target.toPath(), source.absoluteFile.toPath())
            } else {
                Os.symlink(source.absolutePath, target.absolutePath)
            }
            true
        } catch (_: IOException) {
            false
        } catch (_: ErrnoException) {
            false
        } catch (_: SecurityException) {
            false
        }
    }

    internal fun linkOmniSidecar(source: File, target: File): Boolean {
        if (!isCompleteModelFile(source) || entryExists(target) || entryExists(File(target.path + ".part"))) return false
        target.parentFile?.mkdirs()
        return try {
            if (Build.VERSION.SDK_INT == 0) java.nio.file.Files.createLink(target.toPath(), source.toPath())
            else Os.link(source.absolutePath, target.absolutePath)
            true
        } catch (_: IOException) {
            false
        } catch (_: ErrnoException) {
            false
        } catch (_: SecurityException) {
            false
        }
    }

    fun imageTextEncoderPath(context: Context, model: ModelInfo): String? =
        imageExtraPath(context, model, 0)

    fun imageVaePath(context: Context, model: ModelInfo): String? =
        imageExtraPath(context, model, 1)

    fun imageTokenizerPath(context: Context, model: ModelInfo): String? =
        imageExtraPath(context, model, 2)?.takeIf { it.endsWith(".json", ignoreCase = true) }

    /** MiniMax-H3 audio VAE (explicit name; not part of positional image slots). */
    fun imageAudioVaePath(context: Context, model: ModelInfo): String? =
        model.audioVaeFileName?.let { extraFilePath(context, it, model.extraFileBytes[it]).absolutePath }

    /** MiniMax-H3 Qwen3-VL vision projector. */
    fun imageLlmVisionPath(context: Context, model: ModelInfo): String? =
        model.llmVisionFileName?.let { extraFilePath(context, it, model.extraFileBytes[it]).absolutePath }

    /** MiniMax-H3 pi-H3 adapter full-weight override file. */
    fun imageWeightsOverridePath(context: Context, model: ModelInfo): String? =
        model.weightsOverrideFileName?.let { extraFilePath(context, it, model.extraFileBytes[it]).absolutePath }

    /** Optional LLaDA-Image connectors bundle (extraFiles index 3). */
    fun imageConnectorsPath(context: Context, model: ModelInfo): String? =
        imageExtraPath(context, model, 3)

    /** Optional external MoE expert manifest (extraFiles index 4). */
    fun imageMoeManifestPath(context: Context, model: ModelInfo): String? =
        imageExtraPath(context, model, 4)?.takeIf { it.endsWith(".json", ignoreCase = true) }

    private fun imageExtraPath(context: Context, model: ModelInfo, index: Int): String? {
        val name = model.extraFiles.getOrNull(index) ?: return null
        return extraFilePath(context, name, model.extraFileBytes[name]).absolutePath
    }

    internal fun sharedExtraFiles(context: Context, name: String): List<File> =
        roots(context).mapNotNull { extraInRoot(it, name) }

    /** Resolve a complete accessory across roots before constructing a path for a new file. */
    fun extraFilePath(context: Context, name: String, expectedBytes: Long? = null): File =
        findExtraFile(context, name, expectedBytes)
            ?: File(activeRoot(context), "shared/$name")

    internal fun findExtraFile(context: Context, name: String, expectedBytes: Long?): File? =
        sharedExtraFiles(context, name).firstOrNull {
            isCompleteExtraFile(it, expectedBytes ?: expectedExtraFileBytes(name))
        }

    /** True when [name] is present on disk, not still being written, and matches pinned size when known. */
    fun hasExtraFile(context: Context, name: String): Boolean =
        hasExtraFile(context, name, expectedExtraFileBytes(name))

    /** True when [name] is present on disk, complete, and matches [expectedBytes] when positive. */
    fun hasExtraFile(context: Context, name: String, expectedBytes: Long?): Boolean =
        findExtraFile(context, name, expectedBytes) != null

    /** True when [model] has claimed [name] (downloaded it, or it was adopted) and matches pinned size when known. */
    fun hasExtraFile(context: Context, model: ModelInfo, name: String): Boolean =
        hasExtraFile(context, name, model.extraFileBytes[name] ?: expectedExtraFileBytes(name)) &&
            ModelPrefsStore.isExtraFileOwned(context, model.id, name)

    internal fun expectedExtraFileBytes(name: String): Long? {
        val sizes = ModelInfo.ALL_KNOWN_MODELS
            .mapNotNull { it.extraFileBytes[name] }
            .filter { it > 0L }
            .distinct()
        return sizes.singleOrNull()
    }

    internal fun isCompleteExtraFile(file: File, expectedBytes: Long? = null): Boolean {
        if (!file.isFile || File(file.path + ".part").exists()) return false
        val len = file.length()
        if (len <= 0L) return false
        return expectedBytes == null || expectedBytes <= 0L || len == expectedBytes
    }

    internal fun adoptIfAlreadyInstalled(context: Context, model: ModelInfo, name: String) {
        if (ModelPrefsStore.isExtraFileOwned(context, model.id, name)) return
        if (isLiveSharedDownload(name)) return
        if (!hasExtraFile(context, name, model.extraFileBytes[name] ?: expectedExtraFileBytes(name))) return
        ModelPrefsStore.claimExtraFile(context, model, name)
        Log.i(TAG, "Adopted shared $name for ${model.id}: already installed")
    }

    /**
     * Summed size of [model]'s accessory files that are already installed
     * (by this model or by another one), i.e. bytes it will not fetch again.
     */
    fun sharedExtraBytes(context: Context, model: ModelInfo): Long =
        model.extraFiles.sumOf { name ->
            findExtraFile(context, name, model.extraFileBytes[name])?.length() ?: 0L
        }

    /** Bytes [model] still has to fetch; drives the download progress bar. */
    fun downloadBytes(context: Context, model: ModelInfo): Long =
        model.downloadBytes(sharedExtraBytes(context, model))

    /** Bytes [model] has to fetch for files it owns itself. */
    fun ownNeededBytes(model: ModelInfo): Long =
        model.downloadBytes(0L)

    /**
     * Deletes [model]'s shared accessory files that no other model still claims.
     * Returns true when something was actually removed.
     */
    suspend fun releaseExtraFiles(context: Context, model: ModelInfo): Boolean {
        var removed = false
        for (name in model.extraFiles) {
            ModelDownloader.withSharedLock(context, name) {
                if (ModelPrefsStore.extraOwners(context, name).any { it != model.id }) {
                    ModelPrefsStore.dropExtraOwnership(context, model, name)
                    return@withSharedLock
                }
                val tmpOwner = ModelPrefsStore.getSharedExtraTmpOwner(context, name)
                for (file in sharedExtraFiles(context, name)) {
                    if (tmpOwner == null || tmpOwner == model.id) {
                        for (staged in listOf(File(file.path + ".part"), File(file.path + ".tmp"))) {
                            if (!entryExists(staged)) continue
                            if (!staged.delete()) throw IOException("Could not delete ${staged.name}")
                            removed = true
                        }
                    }
                    if (file.exists()) {
                        if (!file.delete() && file.exists()) throw IOException("Could not delete shared $name")
                        removed = true
                    }
                }
                if (tmpOwner == null || tmpOwner == model.id) {
                    ModelPrefsStore.clearSharedExtraTmpOwner(context, name, expectedModelId = model.id)
                }
                ModelPrefsStore.dropExtraOwnership(context, model, name)
            }
        }
        return removed
    }

    /** Per-model completeness check (any model, not just the selection). */
    fun modelsExist(context: Context, model: ModelInfo, checkCancelled: () -> Unit = {}): Boolean {
        if (model.isLocal) return localModelsExistInRoot(localRoot(context, model), model)
        val dir = File(modelDirFor(context, model))
        if (!catalogFilesExist(context, dir, model, checkCancelled)) return false
        model.extraFiles.forEach { adoptIfAlreadyInstalled(context, model, it) }
        return model.extraFiles.all { hasExtraFile(context, model, it) }
    }

    internal fun catalogFilesExist(
        context: Context, dir: File, model: ModelInfo, checkCancelled: () -> Unit = {},
    ): Boolean {
        if (model.extraFiles.isNotEmpty()) {
            if (missingExpertFile(dir, model) != null) return false
            if (!isCompleteModelFile(File(dir, model.ggufFileName))) return false
            return model.extraFiles.all { findExtraFile(context, it, model.extraFileBytes[it]) != null }
        }
        return modelsExistInDir(dir, model, checkCancelled)
    }

    internal fun localModelsExistInRoot(modelRootDir: File, model: ModelInfo): Boolean {
        val file = resolveLocalScannedFile(modelRootDir, model.localRelativePath) ?: return false
        if (!isCompleteModelFile(file) || file.length() != model.ggufBytes) return false
        if (model.localSourcePath != null && file.absolutePath != model.localSourcePath) return false
        if (model.localFiles.any { !it.matches(modelRootDir) }) return false
        if (model.expertsDirectory == null) return true
        val bundle = localBundleRootDir(modelRootDir, model) ?: return false
        return modelsExistInDir(bundle, model)
    }

    internal fun modelsExistInDir(dir: File, model: ModelInfo, checkCancelled: () -> Unit = {}): Boolean {
        checkCancelled()
        if (missingExpertFile(dir, model) != null) return false
        if (!isCompleteModelFile(File(dir, model.ggufFileName))) return false
        if (model.isTextOnly) return true
        if (model.isTts) {
            val acoustic = model.acousticFileName ?: return true
            return hasNonEmptyFile(dir, acoustic)
        }
        if (model.isOmni) {
            val mmproj = model.mmprojFileName
            if (mmproj != null && !model.mmprojOptionalForInference &&
                resolveEffectiveMmprojPath(dir, model) == null
            ) {
                return false
            }
            if (model.audioFileName != null && resolveEffectiveOmniAudioPath(dir, model, checkCancelled = checkCancelled) == null) {
                return false
            }
            if (model.ttsFileName != null && resolveEffectiveOmniTtsPath(dir, model, checkCancelled = checkCancelled) == null) {
                return false
            }
            val projector = model.projectorFileName
            if (projector != null && resolveOmniProjector(dir, model, checkCancelled = checkCancelled) == null) {
                return false
            }
            val token2wav = model.token2wavDir
            if (token2wav != null && resolveOmniToken2WavDir(dir, model, checkCancelled = checkCancelled) == null) return false
            return true
        }
        val mmproj = model.mmprojFileName ?: return true
        if (model.mmprojOptionalForInference) return true
        return hasNonEmptyFile(dir, mmproj)
    }

    internal fun isCompleteModelFile(file: File): Boolean =
        !file.name.endsWith(".part", ignoreCase = true) && file.isFile && file.canRead() &&
            file.length() > 0L && !entryExists(File(file.path + ".part"))

    internal fun entryExists(file: File): Boolean = file.exists() || isSymbolicLink(file)

    private fun isSymbolicLink(file: File): Boolean =
        if (Build.VERSION.SDK_INT in 1..25) {
            try {
                OsConstants.S_ISLNK(Os.lstat(file.path).st_mode)
            } catch (_: ErrnoException) {
                false
            }
        } else java.nio.file.Files.isSymbolicLink(file.toPath())

    private fun hasNonEmptyFile(dir: File, relPath: String): Boolean =
        isCompleteModelFile(File(dir, relPath))

    internal fun hasRawToken2WavPrompt(dir: File): Boolean =
        hasRawToken2WavPrompt(dir) { root, path -> completeOmniFile(root, path) != null }

    private fun hasRawToken2WavPrompt(dir: File, hasFile: (File, String) -> Boolean): Boolean {
        if (isSymbolicLink(dir) || !hasFile(dir, "spk_f32.bin")) return false
        return (hasFile(dir, "prompt_token_i32.bin") && hasFile(dir, "prompt_feat_f32.bin")) ||
            (hasFile(dir, "prompt_tokens_i32.bin") && hasFile(dir, "prompt_mel_btc_f32.bin"))
    }

    internal fun hasValidToken2WavDir(
        t2wDir: File,
        nt2Requested: () -> Boolean = { OmniEngine.requestsNt2PromptCache() },
    ): Boolean =
        hasValidToken2WavDir(t2wDir) { root, path ->
            val file = completeOmniFile(root, path)
            file != null && (path != "prompt_cache-nt2.gguf" ||
                (nt2Requested() && GgufMetadataReader.hasNt2PromptCache(file)))
        }

    private fun hasValidToken2WavDir(t2wDir: File, hasFile: (File, String) -> Boolean): Boolean {
        if (!t2wDir.isDirectory) return false
        if (TOKEN2WAV_ENCODER_CANDIDATES.none { hasFile(t2wDir, it) }) return false
        if (TOKEN2WAV_FLOW_MATCHING_CANDIDATES.none { hasFile(t2wDir, it) }) return false
        if (TOKEN2WAV_FLOW_EXTRA_CANDIDATES.none { hasFile(t2wDir, it) }) return false
        if (TOKEN2WAV_VOCODER_CANDIDATES.none { hasFile(t2wDir, it) }) return false
        return TOKEN2WAV_PROMPT_CACHE_CANDIDATES.any { hasFile(t2wDir, it) } ||
            hasFile(t2wDir, "prompt_cache-nt2.gguf") ||
            hasRawToken2WavPrompt(t2wDir, hasFile) ||
            hasRawToken2WavPrompt(File(t2wDir, "prompt_bundle_en"), hasFile) ||
            hasRawToken2WavPrompt(File(t2wDir, "prompt_bundle_zh"), hasFile)
    }

    /** Bytes this model owns on its own under its per-model directory. */
    fun ownDownloadedBytes(context: Context, model: ModelInfo): Long {
        if (model.isLocal) return model.localFiles.sumOf { it.size }
        return ModelDownloader.catalogDirectories(context, model).sumOf { dir ->
            modelFiles(dir).sumOf(File::length)
        }
    }

    /** Only reusable weight files and their partial downloads count as model download progress. */
    internal fun resumablePayloadBytes(directory: File): Long =
        modelFiles(directory).filter(::isResumableModelPayload).sumOf(File::length)

    private fun modelFiles(directory: File): Sequence<File> =
        directory.walkTopDown()
            .onEnter { !isSymbolicLink(it) }
            .filter { it.isFile && !isSymbolicLink(it) }

    internal fun isResumableModelPayload(file: File): Boolean {
        val name = file.name.lowercase(Locale.ROOT).removeSuffix(".tmp").removeSuffix(".part")
        return name.endsWith(".gguf") || name.endsWith(".bin") || name.endsWith(".safetensors")
    }

    /**
     * True when [model]'s per-model directory exists on disk and contains at
     * least one regular file (bounded traversal, short-circuits on first file).
     * Updates the in-memory presence cache for lock-free Main-thread reads.
     */
    /** Sums only the bundle payload files (dense, mmproj, draft, expert shards) under [bundleDir]. */
    internal fun bundlePayloadBytes(bundleDir: File, model: ModelInfo): Long {
        val targets = LinkedHashSet<File>()
        val root = try {
            bundleDir.canonicalFile
        } catch (_: java.io.IOException) {
            return 0L
        }
        model.ggufFileName.trim().takeIf { it.isNotEmpty() }?.let { targets += File(root, it) }
        if (model.isOmni) {
            resolveEffectiveMmprojPath(root, model)?.let { targets += File(it) }
                ?: model.mmprojFileName?.let { targets += File(root, it) }
            resolveEffectiveOmniAudioPath(root, model)?.let { targets += File(it) }
                ?: model.audioFileName?.let { targets += File(root, it) }
            resolveEffectiveOmniTtsPath(root, model)?.let { targets += File(it) }
                ?: model.ttsFileName?.let { targets += File(root, it) }
        } else {
            model.mmprojFileName?.let { targets += File(root, it) }
            model.audioFileName?.let { targets += File(root, it) }
            model.ttsFileName?.let { targets += File(root, it) }
        }
        model.projectorFileName?.let { targets += File(root, it) }
        model.token2wavDir?.let { targets += File(root, it) }
        model.draftFileName?.let { targets += File(root, it) }
        model.expertsDirectory?.let { targets += File(root, it) }
        var total = 0L
        val countedFiles = HashSet<String>()
        for (target in targets) {
            val canonical = try {
                target.canonicalFile
            } catch (_: java.io.IOException) {
                continue
            }
            val prefix = root.absolutePath + File.separator
            if (!canonical.absolutePath.startsWith(prefix)) continue
            if (canonical.isFile) {
                if (countedFiles.add(canonical.absolutePath)) total += canonical.length()
            } else if (canonical.isDirectory) {
                canonical.walkTopDown().onEnter { it.canonicalFile == it.absoluteFile }.forEach { file ->
                    val path = try { file.canonicalPath } catch (_: java.io.IOException) { "" }
                    if (file.isFile && path.startsWith(prefix) && path == file.absolutePath && countedFiles.add(path)) total += file.length()
                }
            }
        }
        return total
    }

    fun hasAnyLocalFiles(context: Context, model: ModelInfo): Boolean {
        val present = if (model.isLocal) modelsExist(context, model) else ModelDownloader.catalogDirectories(context, model).any { hasAnyLocalFiles(it) }
        localFilesPresenceCache[model.id] = present
        return present
    }

    /** Pure in-memory lookup populated by off-main scans/deletes; null when unknown. */
    fun cachedHasAnyLocalFiles(modelId: String): Boolean? =
        localFilesPresenceCache[modelId]

    fun markLocalFilesPresence(modelId: String, present: Boolean) {
        localFilesPresenceCache[modelId] = present
    }

    fun invalidateLocalFilesPresence(modelId: String) {
        localFilesPresenceCache.remove(modelId)
    }

    internal fun clearLocalFilesPresenceCache() {
        localFilesPresenceCache.clear()
    }

    internal fun hasAnyLocalFiles(modelDir: File, maxDepth: Int = 4): Boolean {
        if (!modelDir.isDirectory) return false
        val rootCanonical = try {
            modelDir.canonicalPath
        } catch (_: Throwable) {
            return false
        }
        val rootPrefix = if (rootCanonical.endsWith(File.separator)) {
            rootCanonical
        } else {
            rootCanonical + File.separator
        }
        return containsAnyRegularFile(modelDir, rootCanonical, rootPrefix, depth = 0, maxDepth = maxDepth)
    }

    private fun containsAnyRegularFile(
        dir: File,
        expectedDirCanonical: String,
        rootPrefix: String,
        depth: Int,
        maxDepth: Int
    ): Boolean {
        if (depth > maxDepth) return false
        val children = dir.listFiles() ?: return false
        for (child in children) {
            val childCanonical = try {
                child.canonicalPath
            } catch (_: Throwable) {
                continue
            }
            val expectedChild = expectedDirCanonical + File.separator + child.name
            if (childCanonical != expectedChild || !childCanonical.startsWith(rootPrefix)) continue
            if (child.isFile) return true
            if (child.isDirectory && containsAnyRegularFile(child, childCanonical, rootPrefix, depth + 1, maxDepth)) {
                return true
            }
        }
        return false
    }

    data class OrphanedModelDir(
        val dirName: String,
        val sizeBytes: Long,
        val fileCount: Int
    )

    val RESERVED_MODEL_DIR_NAMES: Set<String> = setOf(
        "shared",
        "kv_snapshots",
        "downloads",
        "tmp",
        "cache"
    )

    private const val MAX_ORPHAN_WALK_DEPTH = 16

    /**
     * Scans `files/models/` for unknown/orphaned model subdirectories that are
     * neither in [ModelInfo.knownStorageDirNames] nor [RESERVED_MODEL_DIR_NAMES].
     * Symlinks escaping `files/models/` are strictly ignored.
     */
    fun findOrphanedModelDirs(
        context: Context,
        activeBackend: RuntimeBackend? = null
    ): List<OrphanedModelDir> =
        findOrphanedModelDirs(
            modelsRoot = defaultRoot(context),
            knownDirNames = ModelInfo.knownStorageDirNames(activeBackend)
        )

    internal fun findOrphanedModelDirs(
        modelsRoot: File,
        knownDirNames: Set<String>
    ): List<OrphanedModelDir> {
        if (!modelsRoot.isDirectory) return emptyList()
        val rootCanonical = try {
            modelsRoot.canonicalPath
        } catch (_: Throwable) {
            return emptyList()
        }
        val rootPrefix = if (rootCanonical.endsWith(File.separator)) {
            rootCanonical
        } else {
            rootCanonical + File.separator
        }
        val entries = modelsRoot.listFiles() ?: return emptyList()
        val orphans = mutableListOf<OrphanedModelDir>()
        for (entry in entries) {
            val name = entry.name
            if (isUnsafeDirName(name)) continue
            if (name in knownDirNames || name in RESERVED_MODEL_DIR_NAMES) continue
            if (!entry.isDirectory) continue
            val entryCanonical = try {
                entry.canonicalPath
            } catch (_: Throwable) {
                continue
            }
            // Reject symlinks or path traversal outside modelsRoot.
            if (entryCanonical != rootPrefix + name) continue
            val stats = measureDirectoryTreeSafe(entry, entryCanonical, entryCanonical + File.separator, depth = 0)
            if (stats.first > 0L || stats.second > 0) {
                orphans += OrphanedModelDir(
                    dirName = name,
                    sizeBytes = stats.first,
                    fileCount = stats.second
                )
            }
        }
        return orphans.sortedWith(compareByDescending<OrphanedModelDir> { it.sizeBytes }.thenBy { it.dirName })
    }

    /**
     * Deletes a single orphaned model directory under `files/models/` with
     * strict canonical-root containment and symlink-escape protection.
     *
     * Returns reclaimed bytes (`>= 0L`) on success, or `-1L` when blocked
     * (active download, reserved/known directory, unsafe name, or symlink escape).
     */
    fun deleteOrphanedModelDir(
        context: Context,
        dirName: String,
        activeBackend: RuntimeBackend? = null,
        isDownloadActive: Boolean = isAnyDownloadActive()
    ): Long {
        ensureDigestCacheLoaded(context)
        return deleteOrphanedModelDir(
            modelsRoot = defaultRoot(context),
            dirName = dirName,
            knownDirNames = ModelInfo.knownStorageDirNames(activeBackend),
            isDownloadActive = isDownloadActive
        )
    }

    internal fun deleteOrphanedModelDir(
        modelsRoot: File,
        dirName: String,
        knownDirNames: Set<String>,
        isDownloadActive: Boolean = false
    ): Long {
        if (isDownloadActive) return -1L
        if (isUnsafeDirName(dirName)) return -1L
        if (dirName in knownDirNames || dirName in RESERVED_MODEL_DIR_NAMES) return -1L
        if (!modelsRoot.isDirectory) return -1L
        val rootCanonical = try {
            modelsRoot.canonicalPath
        } catch (_: Throwable) {
            return -1L
        }
        val rootPrefix = if (rootCanonical.endsWith(File.separator)) {
            rootCanonical
        } else {
            rootCanonical + File.separator
        }
        val target = File(modelsRoot, dirName)
        if (!target.exists() || !target.isDirectory) return -1L
        val targetCanonical = try {
            target.canonicalPath
        } catch (_: Throwable) {
            return -1L
        }
        if (targetCanonical != rootPrefix + dirName) return -1L
        val reclaimed = deleteDirectoryTreeSafe(target, targetCanonical, targetCanonical + File.separator, depth = 0)
        invalidateDigestCacheUnder(target)
        if (!target.exists()) {
            localFilesPresenceCache[dirName] = false
        } else {
            localFilesPresenceCache.remove(dirName)
        }
        return reclaimed
    }

    /**
     * Deletes all orphaned directories under `files/models/`.
     * Re-checks [isDownloadActiveProvider] before each directory so a download
     * starting mid-cleanup halts further deletion cleanly.
     * Returns `Pair(deletedDirCount, reclaimedBytes)`, or `Pair(-1, 0L)` if
     * blocked before any directory was deleted.
     */
    fun deleteAllOrphanedModelDirs(
        context: Context,
        activeBackend: RuntimeBackend? = null,
        isDownloadActiveProvider: () -> Boolean = ::isAnyDownloadActive
    ): Pair<Int, Long> {
        ensureDigestCacheLoaded(context)
        return deleteAllOrphanedModelDirs(
            modelsRoot = defaultRoot(context),
            knownDirNames = ModelInfo.knownStorageDirNames(activeBackend),
            isDownloadActiveProvider = isDownloadActiveProvider
        )
    }

    internal fun deleteAllOrphanedModelDirs(
        modelsRoot: File,
        knownDirNames: Set<String>,
        isDownloadActiveProvider: () -> Boolean = { false }
    ): Pair<Int, Long> {
        if (isDownloadActiveProvider()) return -1 to 0L
        val orphans = findOrphanedModelDirs(modelsRoot, knownDirNames)
        var deletedDirs = 0
        var totalReclaimed = 0L
        for (orphan in orphans) {
            if (isDownloadActiveProvider()) {
                return if (deletedDirs > 0) deletedDirs to totalReclaimed else -1 to 0L
            }
            val reclaimed = deleteOrphanedModelDir(
                modelsRoot = modelsRoot,
                dirName = orphan.dirName,
                knownDirNames = knownDirNames,
                isDownloadActive = false
            )
            if (reclaimed >= 0L) {
                deletedDirs++
                totalReclaimed += reclaimed
            }
        }
        return deletedDirs to totalReclaimed
    }

    private fun isUnsafeDirName(name: String): Boolean =
        name.isBlank() ||
            name == "." ||
            name == ".." ||
            name.contains('/') ||
            name.contains('\\') ||
            name.indexOf('\u0000') >= 0

    private fun measureDirectoryTreeSafe(
        dir: File,
        expectedDirCanonical: String,
        rootPrefix: String,
        depth: Int
    ): Pair<Long, Int> {
        if (depth > MAX_ORPHAN_WALK_DEPTH) return 0L to 0
        val children = dir.listFiles() ?: return 0L to 0
        var bytes = 0L
        var files = 0
        for (child in children) {
            val childCanonical = try {
                child.canonicalPath
            } catch (_: Throwable) {
                continue
            }
            val expectedChild = expectedDirCanonical + File.separator + child.name
            if (childCanonical != expectedChild || !childCanonical.startsWith(rootPrefix)) {
                // Skip symlinks pointing outside or elsewhere to prevent double-counting/escape.
                continue
            }
            if (child.isFile) {
                bytes += child.length().coerceAtLeast(0L)
                files++
            } else if (child.isDirectory) {
                val (subBytes, subFiles) = measureDirectoryTreeSafe(
                    child, childCanonical, rootPrefix, depth + 1
                )
                bytes += subBytes
                files += subFiles
            }
        }
        return bytes to files
    }

    internal fun deleteDirectoryTreeSafe(dir: File): Boolean {
        val parent = dir.parentFile ?: return false
        if (isSymbolicLink(dir)) return dir.delete()
        val expected = File(parent.canonicalFile, dir.name).path
        if (!dir.isDirectory || dir.canonicalPath != expected) return false
        deleteDirectoryTreeSafe(dir, expected, expected + File.separator, depth = 0)
        return !dir.exists()
    }

    private fun deleteDirectoryTreeSafe(
        dir: File,
        expectedDirCanonical: String,
        rootPrefix: String,
        depth: Int
    ): Long {
        if (depth > MAX_ORPHAN_WALK_DEPTH) return 0L
        var reclaimed = 0L
        val children = dir.listFiles() ?: emptyArray()
        for (child in children) {
            if (isSymbolicLink(child)) {
                child.delete()
                continue
            }
            val childCanonical = try {
                child.canonicalPath
            } catch (_: Throwable) {
                // Broken symlink — safe to unlink directly without traversing.
                child.delete()
                continue
            }
            val expectedChild = expectedDirCanonical + File.separator + child.name
            if (childCanonical != expectedChild || !childCanonical.startsWith(rootPrefix)) {
                // Symlink inside the orphaned directory: unlink the symlink itself, NEVER recurse.
                child.delete()
                continue
            }
            if (child.isDirectory) {
                reclaimed += deleteDirectoryTreeSafe(child, childCanonical, rootPrefix, depth + 1)
            } else {
                val len = if (child.isFile) child.length().coerceAtLeast(0L) else 0L
                if (child.delete()) {
                    reclaimed += len
                }
            }
        }
        dir.delete()
        return reclaimed
    }

    private fun incompleteApkDownloadRoots(context: Context): List<File> =
        listOf(File(context.cacheDir, "updates"))

    fun hasLiveSharedDownloads(): Boolean = liveSharedDownloadOwners.isNotEmpty()

    fun isAnyDownloadActive(): Boolean =
        ModelDownloadController.isRunning || hasLiveSharedDownloads() || ApkUpdater.isDownloading

    fun scanIncompleteDownloads(context: Context): DownloadCleanupHelper.IncompleteDownloadStats {
        val apk = DownloadCleanupHelper.scanIncompleteFiles(incompleteApkDownloadRoots(context))
        val root = defaultRoot(context)
        val modelResidue = ModelInfo.knownStorageDirNames().mapNotNull { name ->
            DownloadCleanupHelper.findLegacyModelResidue(root, name)?.stats
        }
        return DownloadCleanupHelper.IncompleteDownloadStats(
            fileCount = apk.fileCount + modelResidue.sumOf { it.fileCount },
            totalBytes = apk.totalBytes + modelResidue.sumOf { it.totalBytes },
            directoryCount = modelResidue.sumOf { it.directoryCount },
        )
    }

    fun cleanIncompleteDownloads(context: Context): DownloadCleanupHelper.CleanupResult {
        val apk = DownloadCleanupHelper.cleanIncompleteFiles(
            roots = incompleteApkDownloadRoots(context),
            isDownloadActive = isAnyDownloadActive(),
        )
        if (apk !is DownloadCleanupHelper.CleanupResult.Cleaned) return apk
        var files = apk.deletedFiles
        var bytes = apk.reclaimedBytes
        var directories = 0
        // Legacy residue predates configurable roots. Arbitrary chosen folders may contain
        // unrelated documentation or empty directories that match the legacy cleanup heuristic.
        val root = defaultRoot(context)
        for (name in ModelInfo.knownStorageDirNames()) {
            if (isAnyDownloadActive()) break
            if (DownloadCleanupHelper.findLegacyModelResidue(root, name) == null) continue
            val cleaned = ModelDownloader.cleanLegacyDownloadResidue(root, name) ?: continue
            files += cleaned.deletedFiles
            bytes += cleaned.reclaimedBytes
            directories += cleaned.deletedDirectories
        }
        return DownloadCleanupHelper.CleanupResult.Cleaned(files, bytes, directories)
    }

    /**
     * Returns true when a shared accessory `.tmp` staging file should be
     * attributed to [modelId] in partial-download progress calculations.
     *
     * Rules:
     * 1. If a live in-process download is actively writing the shared file,
     *    only that downloading model counts its `.tmp` bytes.
     * 2. Otherwise, if a persisted `.tmp` owner is recorded (the model that
     *    started downloading that shared file), only that owner counts it.
     * 3. Legacy fallback (for `.tmp` files created before owner tracking):
     *    attribute only to the explicitly paused model if known, or to a
     *    model that already has its own downloaded bytes on disk — never to
     *    an untouched sibling variant with zero own bytes.
     */
    internal fun shouldAttributeSharedTmpToModel(
        modelId: String,
        liveOwnerId: String?,
        persistedTmpOwnerId: String?,
        pausedModelId: String?,
        ownBytes: Long,
    ): Boolean {
        if (liveOwnerId != null) return liveOwnerId == modelId
        if (persistedTmpOwnerId != null) return persistedTmpOwnerId == modelId
        if (pausedModelId != null) return pausedModelId == modelId
        return ownBytes > 0L
    }

    internal fun computePartialDownloadBytes(
        model: ModelInfo,
        ownBytes: Long,
        sharedDir: File,
        isExtraOwnedByModel: (String) -> Boolean,
        persistedTmpOwner: (String) -> String?,
        liveTmpOwner: (String) -> String? = ::liveSharedDownloadOwner,
        pausedModelId: String? = null,
    ): Long = ownBytes + model.extraFiles.sumOf { name ->
        val file = File(sharedDir, name)
        val expected = model.extraFileBytes[name] ?: expectedExtraFileBytes(name)
        when {
            isCompleteExtraFile(file, expected) && isExtraOwnedByModel(name) -> file.length()
            shouldAttributeSharedTmpToModel(
                modelId = model.id,
                liveOwnerId = liveTmpOwner(name),
                persistedTmpOwnerId = persistedTmpOwner(name),
                pausedModelId = pausedModelId,
                ownBytes = ownBytes,
            ) -> File(file.path + ".tmp").length()
            else -> 0L
        }
    }

    internal fun computePartialDisplayBytes(
        model: ModelInfo,
        ownBytes: Long,
        sharedDir: File,
        isExtraOwnedByModel: (String) -> Boolean,
        persistedTmpOwner: (String) -> String?,
        liveTmpOwner: (String) -> String? = ::liveSharedDownloadOwner,
        pausedModelId: String? = null,
    ): Long {
        val partial = computePartialDownloadBytes(
            model = model,
            ownBytes = ownBytes,
            sharedDir = sharedDir,
            isExtraOwnedByModel = isExtraOwnedByModel,
            persistedTmpOwner = persistedTmpOwner,
            liveTmpOwner = liveTmpOwner,
            pausedModelId = pausedModelId,
        )
        if (partial <= 0L) return 0L
        if (!model.isImage) return partial
        return ownBytes + model.extraFiles.sumOf { name ->
            val file = File(sharedDir, name)
            val expected = model.extraFileBytes[name] ?: expectedExtraFileBytes(name)
            when {
                isCompleteExtraFile(file, expected) -> file.length()
                shouldAttributeSharedTmpToModel(
                    modelId = model.id,
                    liveOwnerId = liveTmpOwner(name),
                    persistedTmpOwnerId = persistedTmpOwner(name),
                    pausedModelId = pausedModelId,
                    ownBytes = ownBytes,
                ) -> File(file.path + ".tmp").length()
                else -> 0L
            }
        }
    }

    /** Download state recoverable from disk, including after a process restart. */
    fun partialDownloadProgress(
        context: Context,
        model: ModelInfo
    ): LlamaEngine.Companion.DownloadProgress? {
        if (model.isLocal) return null
        stagedDownloadProgress(context, model)?.let { return it }
        if (modelsExist(context, model)) return null
        return legacyPartialDownloadProgress(context, model)
    }

    internal fun legacyPartialDownloadProgress(
        context: Context,
        model: ModelInfo,
    ): LlamaEngine.Companion.DownloadProgress? {
        if (model.isLocal) return null
        val downloadRoot = ModelDownloader.downloadRoot(context, model)
        val own = resumablePayloadBytes(File(downloadRoot, model.effectiveDirName))
        val pausedId = (ModelDownloadController.statusFor(model.id) as? ModelDownloadController.Status.Paused)?.modelId
        val bytes = computePartialDisplayBytes(
            model = model,
            ownBytes = own,
            sharedDir = File(downloadRoot, "shared"),
            isExtraOwnedByModel = { name -> ModelPrefsStore.isExtraFileOwned(context, model.id, name) },
            persistedTmpOwner = { name -> ModelPrefsStore.getSharedExtraTmpOwner(context, name) },
            liveTmpOwner = ::liveSharedDownloadOwner,
            pausedModelId = pausedId,
        )
        if (bytes <= 0L) return null
        return pausedDownloadProgress(context, bytes, model.installedBytes)
    }

    internal fun stagedDownloadProgress(
        context: Context,
        model: ModelInfo,
    ): LlamaEngine.Companion.DownloadProgress? {
        if (model.isLocal || !ModelDownloader.hasStagedDownload(context, model)) return null
        val bytes = ModelDownloader.stagedBytes(context, model, includePayload = ::isResumableModelPayload)
        if (bytes <= 0L && !ModelDownloader.hasRetainedCopies(context, model)) return null
        return pausedDownloadProgress(context, bytes, model.installedBytes)
    }

    fun pausedDownloadProgress(
        context: Context,
        bytes: Long,
        totalBytes: Long
    ): LlamaEngine.Companion.DownloadProgress =
        LlamaEngine.Companion.DownloadProgress(
            context.getString(
                R.string.model_paused_size,
                android.text.format.Formatter.formatShortFileSize(context, bytes)
            ),
            bytes,
            totalBytes
        )

    internal fun computeDigest(
        file: File,
        algorithm: String,
        onBytesRead: ((Long) -> Unit)? = null,
    ): String {
        val md = MessageDigest.getInstance(algorithm)
        FileInputStream(file).use { input ->
            val buffer = ByteArray(DIGEST_BUFFER_BYTES)
            var bytesRead = 0L
            onBytesRead?.invoke(bytesRead)
            while (true) {
                val read = input.read(buffer)
                if (read <= 0) break
                md.update(buffer, 0, read)
                bytesRead += read
                onBytesRead?.invoke(bytesRead)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    internal fun computeMd5(file: File, checkCancelled: () -> Unit = {}): String =
        computeDigest(file, "MD5") { checkCancelled() }

    private fun digestCacheKey(file: File): String =
        try {
            file.canonicalPath
        } catch (_: Throwable) {
            file.absolutePath
        }

    internal fun encodeDigestCacheEntry(length: Long, lastModified: Long, digestHex: String): String? {
        val normalized = digestHex.lowercase(Locale.ROOT)
        if (length < 0L || !SHA256_HEX_REGEX.matches(normalized)) return null
        return "$length:$lastModified:$normalized"
    }

    internal fun parseDigestCacheEntry(raw: String?): Pair<String, String>? {
        if (raw.isNullOrEmpty()) return null
        val firstColon = raw.indexOf(':')
        if (firstColon <= 0) return null
        val secondColon = raw.indexOf(':', firstColon + 1)
        if (secondColon <= firstColon + 1 || secondColon >= raw.length - 1) return null
        val len = raw.substring(0, firstColon).toLongOrNull() ?: return null
        val mtime = raw.substring(firstColon + 1, secondColon).toLongOrNull() ?: return null
        val digest = raw.substring(secondColon + 1).lowercase(Locale.ROOT)
        if (len < 0L || !SHA256_HEX_REGEX.matches(digest)) return null
        return "$len:$mtime" to digest
    }

    /**
     * Loads the persisted `(length:lastModified -> sha256)` cache into memory
     * once per process so subsequent Settings refreshes do zero disk reads.
     */
    fun ensureDigestCacheLoaded(context: Context) {
        if (digestCacheStore != null) return
        val appContext = context.applicationContext ?: context
        appContext.cacheDir?.let(::reapAbandonedOmniSidecarViews)
        val prefs = appContext.getSharedPreferences(DIGEST_CACHE_PREFS_NAME, Context.MODE_PRIVATE)
        attachDigestCacheStore(SharedPrefsDigestCachePersistence(prefs))
    }

    internal fun attachDigestCacheStore(prefs: SharedPreferences, replaceExisting: Boolean = false) {
        attachDigestCacheStore(SharedPrefsDigestCachePersistence(prefs), replaceExisting = replaceExisting)
    }

    internal fun attachDigestCacheStore(store: DigestCachePersistence, replaceExisting: Boolean = false) {
        synchronized(digestCacheInitLock) {
            if (digestCacheStore != null && !replaceExisting) return
            val entries = try {
                store.loadAll()
            } catch (e: Exception) {
                Log.w(TAG, "Failed to load persisted SHA-256 cache: ${e.message}")
                emptyMap()
            }
            for ((key, raw) in entries) {
                val parsed = parseDigestCacheEntry(raw) ?: continue
                fileSha256Cache.putIfAbsent(key, parsed)
            }
            // Publish the volatile store reference LAST so lock-free fast-path
            // readers observe every pre-loaded cache entry via happens-before.
            digestCacheStore = store
        }
    }

    internal fun resetDigestCacheForTest() {
        synchronized(digestCacheInitLock) {
            digestCacheStore = null
            fileSha256Cache.clear()
            fileSha256Locks.clear()
            sha256ComputeCount.set(0)
        }
    }

    /** Seeds both in-memory and persistent caches immediately after download verification. */
    fun recordVerifiedSha256(context: Context, file: File, digestHex: String) {
        ensureDigestCacheLoaded(context)
        recordVerifiedSha256Internal(file, digestHex)
    }

    internal fun recordVerifiedSha256Internal(file: File, digestHex: String) {
        val normalized = digestHex.lowercase(Locale.ROOT)
        if (!SHA256_HEX_REGEX.matches(normalized)) return
        val key = digestCacheKey(file)
        val lock = fileSha256Locks.computeIfAbsent(key) { Any() }
        synchronized(lock) {
            if (!file.isFile || !file.canRead()) return
            val len = file.length()
            val mtime = file.lastModified()
            val encoded = encodeDigestCacheEntry(len, mtime, normalized) ?: return
            fileSha256Cache[key] = "$len:$mtime" to normalized
            try {
                digestCacheStore?.put(key, encoded)
            } catch (e: Exception) {
                Log.w(TAG, "Failed to persist verified SHA-256 for ${file.name}: ${e.message}")
            }
        }
    }

    /** The downloader uses this after linking an immutable installed file into its staged copy. */
    internal fun reuseLinkedSha256(source: File, link: File) {
        val cached = fileSha256Cache[digestCacheKey(source)] ?: return
        if (cached.first == "${source.length()}:${source.lastModified()}") {
            recordVerifiedSha256Internal(link, cached.second)
        }
    }

    /** Move cached fingerprints to the paths of a fully swapped model directory. */
    internal fun publishStagedSha256(staged: File, installed: File) {
        val prefix = digestCacheKey(staged) + File.separator
        val entries = fileSha256Cache.entries
            .filter { it.key.startsWith(prefix) }
            .associate { it.key.removePrefix(prefix) to it.value }
        invalidateDigestCacheUnder(installed)
        for ((path, cached) in entries) {
            val file = File(installed, path)
            if (file.isFile && cached.first == "${file.length()}:${file.lastModified()}") {
                recordVerifiedSha256Internal(file, cached.second)
            }
        }
        invalidateDigestCacheUnder(staged)
    }

    /** Removes in-memory and persisted SHA-256 entries for [dir] and all files beneath it. */
    fun invalidateDigestCacheUnder(context: Context, dir: File) {
        ensureDigestCacheLoaded(context)
        invalidateDigestCacheUnder(dir)
    }

    internal fun invalidateDigestCacheUnder(dir: File) {
        val base = digestCacheKey(dir)
        val prefix = if (base.endsWith(File.separator)) base else base + File.separator
        val toRemove = LinkedHashSet<String>()
        for (key in fileSha256Cache.keys) {
            if (key == base || key.startsWith(prefix)) {
                toRemove.add(key)
            }
        }
        val store = digestCacheStore
        if (store != null) {
            val persistedKeys = try {
                store.loadAll().keys
            } catch (_: Exception) {
                emptySet()
            }
            for (key in persistedKeys) {
                if (key == base || key.startsWith(prefix)) {
                    toRemove.add(key)
                }
            }
        }
        for (key in toRemove) {
            val lock = fileSha256Locks.computeIfAbsent(key) { Any() }
            synchronized(lock) {
                fileSha256Cache.remove(key)
            }
        }
        if (toRemove.isNotEmpty()) {
            try {
                store?.removeKeys(toRemove)
            } catch (e: Exception) {
                Log.w(TAG, "Failed to prune persisted SHA-256 entries under $base: ${e.message}")
            }
        }
    }

    internal fun cachedSha256(file: File, onBytesRead: ((Long) -> Unit)? = null): String? =
        cachedSha256(file, bypassCache = false, onBytesRead)

    private fun cachedSha256(file: File, bypassCache: Boolean, onBytesRead: ((Long) -> Unit)?): String? {
        val key = digestCacheKey(file)
        val lock = fileSha256Locks.computeIfAbsent(key) { Any() }
        synchronized(lock) {
            if (!file.isFile || !file.canRead()) return null
            val len = file.length()
            val mtime = file.lastModified()
            val fingerprint = "$len:$mtime"
            val cached = fileSha256Cache[key]
            if (!bypassCache && cached != null && cached.first == fingerprint) {
                return cached.second
            }
            sha256ComputeCount.incrementAndGet()
            val digest = try {
                computeDigest(file, "SHA-256", onBytesRead)
            } catch (e: IOException) {
                Log.w(TAG, "Failed to hash ${file.name}: ${e.message}")
                return null
            } catch (e: SecurityException) {
                Log.w(TAG, "Permission error hashing ${file.name}: ${e.message}")
                return null
            }
            fileSha256Cache[key] = fingerprint to digest
            encodeDigestCacheEntry(len, mtime, digest)?.let { encoded ->
                try {
                    digestCacheStore?.put(key, encoded)
                } catch (e: Exception) {
                    Log.w(TAG, "Failed to persist SHA-256 for ${file.name}: ${e.message}")
                }
            }
            return digest
        }
    }

    fun hasExpertsManifestUpdate(context: Context, model: ModelInfo): Boolean {
        ensureDigestCacheLoaded(context)
        if (!modelsExist(context, model)) return false
        return hasExpertsManifestUpdateInDir(File(modelDirFor(context, model)), model)
    }

    internal fun hasExpertsManifestUpdateInDir(
        modelRootDir: File, model: ModelInfo, checkCancelled: () -> Unit = {},
    ): Boolean {
        val expected = model.expertsManifestSha256 ?: return false
        val expertsDir = model.expertsDirectory ?: return false
        val manifest = File(File(modelRootDir, expertsDir), "manifest.json")
        checkCancelled()
        val digest = cachedSha256(manifest) { checkCancelled() } ?: return false
        return !digest.equals(expected, ignoreCase = true)
    }

    fun hasDraftUpdate(context: Context, model: ModelInfo): Boolean {
        ensureDigestCacheLoaded(context)
        if (!modelsExist(context, model)) return false
        return hasDraftUpdateInDir(File(modelDirFor(context, model)), model)
    }

    internal fun hasDraftUpdateInDir(
        modelRootDir: File, model: ModelInfo, checkCancelled: () -> Unit = {},
    ): Boolean {
        val expected = model.draftSha256 ?: return false
        val draftName = model.draftFileName ?: return false
        val draft = File(modelRootDir, draftName)
        checkCancelled()
        val digest = cachedSha256(draft) { checkCancelled() } ?: return model.draftOptionalForInference
        return !digest.equals(expected, ignoreCase = true)
    }

    fun hasMmprojUpdate(context: Context, model: ModelInfo): Boolean {
        ensureDigestCacheLoaded(context)
        if (!modelsExist(context, model)) return false
        return hasMmprojUpdateInDir(File(modelDirFor(context, model)), model)
    }

    internal fun hasMmprojUpdateInDir(
        modelRootDir: File, model: ModelInfo, checkCancelled: () -> Unit = {},
    ): Boolean {
        val expected = model.mmprojSha256 ?: return false
        val mmprojName = model.mmprojFileName ?: return false
        val mmproj = File(modelRootDir, mmprojName)
        checkCancelled()
        val digest = cachedSha256(mmproj) { checkCancelled() } ?: return model.mmprojOptionalForInference
        return !digest.equals(expected, ignoreCase = true)
    }

    data class BundleUpdateInfo(
        val hasDraftUpdate: Boolean = false,
        val hasMmprojUpdate: Boolean = false,
        val hasExpertsUpdate: Boolean = false,
        /** Estimated download bytes for the outdated component(s), or null if unknown. */
        val estimatedDownloadBytes: Long? = null,
    ) {
        val hasAnyUpdate: Boolean
            get() = hasDraftUpdate || hasMmprojUpdate || hasExpertsUpdate
    }

    fun inspectBundleUpdate(
        context: Context, model: ModelInfo, checkCancelled: () -> Unit = {},
    ): BundleUpdateInfo {
        ensureDigestCacheLoaded(context)
        if (!modelsExist(context, model, checkCancelled)) return BundleUpdateInfo()
        return inspectBundleUpdateInDir(File(modelDirFor(context, model)), model, checkCancelled)
    }

    internal fun inspectBundleUpdateInDir(
        modelRootDir: File, model: ModelInfo, checkCancelled: () -> Unit = {},
    ): BundleUpdateInfo {
        val expertsUpdate = hasExpertsManifestUpdateInDir(modelRootDir, model, checkCancelled)
        val draftUpdate = hasDraftUpdateInDir(modelRootDir, model, checkCancelled)
        val mmprojUpdate = hasMmprojUpdateInDir(modelRootDir, model, checkCancelled)
        if (!expertsUpdate && !draftUpdate && !mmprojUpdate) {
            return BundleUpdateInfo()
        }
        val estimatedBytes: Long? = if (expertsUpdate) {
            null
        } else {
            var sum = 0L
            var allKnown = true
            if (draftUpdate) {
                val draftEstimate = model.draftBytes
                    ?: model.draftFileName?.let { File(modelRootDir, it).takeIf { f -> f.isFile }?.length() }
                        ?.takeIf { it > 0L }
                if (draftEstimate != null && draftEstimate > 0L) {
                    sum += draftEstimate
                } else {
                    allKnown = false
                }
            }
            if (mmprojUpdate) {
                val mmprojEstimate = model.mmprojBytes
                    ?: model.mmprojFileName?.let { File(modelRootDir, it).takeIf { f -> f.isFile }?.length() }
                        ?.takeIf { it > 0L }
                if (mmprojEstimate != null && mmprojEstimate > 0L) {
                    sum += mmprojEstimate
                } else {
                    allKnown = false
                }
            }
            if (allKnown && sum > 0L) sum else null
        }
        return BundleUpdateInfo(
            hasDraftUpdate = draftUpdate,
            hasMmprojUpdate = mmprojUpdate,
            hasExpertsUpdate = expertsUpdate,
            estimatedDownloadBytes = estimatedBytes,
        )
    }

    fun hasBundleUpdate(context: Context, model: ModelInfo): Boolean =
        inspectBundleUpdate(context, model).hasAnyUpdate

    internal fun missingExpertFile(context: Context, model: ModelInfo): File? =
        missingExpertFile(File(modelDirFor(context, model)), model)

    internal fun missingExpertFile(modelRootDir: File, model: ModelInfo): File? {
        model.missingRequiredDraftFile(modelRootDir)?.let { return it }
        val name = model.expertsDirectory ?: return null
        val dir = File(modelRootDir, name)
        val manifest = File(dir, "manifest.json")
        if (!isCompleteModelFile(manifest)) {
            return manifest
        }
        // Prefer the authoritative shard list from manifest.json so both 0-based
        // (layer_000..layer_039) and 1-based (layer_001..layer_027 for models with
        // a dense leading block such as MiniCPM5) bundles validate cleanly.
        val manifestShards = MoePackageVerify.extractExpertShardPathsFromDisk(modelRootDir, name)
        if (manifestShards != null) {
            MoePackageVerify.findMissingPackageFile(modelRootDir, manifestShards)?.let { return it }
            val declaredShardCount = manifestShards.size - 1 // exclude manifest.json itself
            if (model.expertsLayerCount > 0 && declaredShardCount < model.expertsLayerCount) {
                return manifest
            }
            return null
        }
        // Fallback for minimal/legacy manifests without an `entries` array:
        // accept either 0-based (0 until N) or 1-based (1..N) contiguous shards.
        val count = model.expertsLayerCount
        if (count <= 0) return null
        val zeroBased = (0 until count).map { File(dir, "layer_%03d.bin".format(Locale.ROOT, it)) }
        val firstMissingZero = zeroBased.firstOrNull { !isCompleteModelFile(it) }
            ?: return null
        val oneBased = (1..count).map { File(dir, "layer_%03d.bin".format(Locale.ROOT, it)) }
        val firstMissingOne = oneBased.firstOrNull { !isCompleteModelFile(it) }
            ?: return null
        val zeroHead = zeroBased.first()
        val oneHead = oneBased.first()
        val oneTail = oneBased.last()
        return if (!zeroHead.exists() && (oneHead.exists() || oneTail.exists())) {
            firstMissingOne
        } else {
            firstMissingZero
        }
    }

    private val LEGACY_FILE_RENAMES: Map<String, List<Pair<String, String>>> = mapOf(
        "minicpm-v-4_6-instruct" to listOf(
            "MiniCPM-V4.6-instruct-Q4_K_M.gguf" to "MiniCPM-V-4_6-Q4_K_M.gguf",
            "minicpmv46-llm-Q4_K_M.gguf" to "MiniCPM-V-4_6-Q4_K_M.gguf"
        ),
        "minicpm5-0.9b" to listOf(
            "MiniCPM5-0.9B-Q4_K_M.gguf" to "MiniCPM5-1B-Q4_K_M.gguf"
        ),
        "voxcpm2" to listOf(
            "VoxCPM2-BaseLM-F16.gguf" to "VoxCPM2-BaseLM-Q4_K_M.gguf"
        )
    )

    private val STALE_MMPROJ_NAMES: Map<String, List<String>> = mapOf(
        "minicpm-v-4_6-instruct" to listOf(
            "mmproj-v46-model-f16.gguf",
            "mmproj-model-merger-f16.gguf"
        )
    )

    fun migrateLegacyLayoutIfNeeded(context: Context) {
        val rootDir = defaultRoot(context)
        if (!rootDir.exists()) return

        for (model in ModelInfo.AVAILABLE_MODELS) {
            val targetDir = File(rootDir, model.id)
            val flatGguf = File(rootDir, model.ggufFileName)
            val mmprojName = model.mmprojFileName
            val flatMmproj = mmprojName?.let { File(rootDir, it) }
            if (flatGguf.exists() || (flatMmproj != null && flatMmproj.exists())) {
                if (!targetDir.exists()) targetDir.mkdirs()
                if (flatGguf.exists()) {
                    val dst = File(targetDir, model.ggufFileName)
                    if (!dst.exists() && flatGguf.renameTo(dst)) {
                        Log.i(TAG, "Migrated legacy ${model.ggufFileName} into ${model.id}/")
                    }
                }
                if (flatMmproj != null && flatMmproj.exists()) {
                    val dst = File(targetDir, flatMmproj.name)
                    if (!dst.exists() && flatMmproj.renameTo(dst)) {
                        Log.i(TAG, "Migrated legacy ${flatMmproj.name} into ${model.id}/")
                    }
                }
            }

            LEGACY_FILE_RENAMES[model.id]?.let { renames ->
                val perModelDir = File(rootDir, model.id)
                if (!perModelDir.exists()) return@let
                for ((oldName, newName) in renames) {
                    val src = File(perModelDir, oldName)
                    val dst = File(perModelDir, newName)
                    if (src.exists() && !dst.exists() && src.renameTo(dst)) {
                        Log.i(TAG, "Renamed legacy ${model.id}/$oldName -> $newName")
                    }
                }
            }

            STALE_MMPROJ_NAMES[model.id]?.let { stale ->
                val perModelDir = File(rootDir, model.id)
                if (!perModelDir.exists()) return@let
                for (name in stale) {
                    val f = File(perModelDir, name)
                    if (f.exists() && f.delete()) {
                        Log.i(TAG, "Purged stale mmproj ${model.id}/$name (incompatible OBS revision)")
                    }
                    val tmp = File(perModelDir, "$name.tmp")
                    if (tmp.exists() && tmp.delete()) {
                        Log.i(TAG, "Purged stale mmproj tmp ${model.id}/$name.tmp")
                    }
                }
            }
        }
    }

    fun inferMinicpmvVersion(model: ModelInfo): Int = when (model.id) {
        "minicpm-v-4_7"          -> 47
        "minicpm-v-4_6-instruct" -> 46
        "minicpm-v-4"            -> 5
        else                    -> model.capabilities.minicpmvVersion
    }
}
