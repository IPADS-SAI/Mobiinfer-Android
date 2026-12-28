package com.mobiinfer.demo

import android.Manifest
import android.content.Context
import android.content.SharedPreferences
import android.content.pm.PackageManager
import android.os.Build
import android.os.Environment
import android.util.Log
import androidx.core.content.ContextCompat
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

    fun internalModelDir(context: Context): File = File(context.filesDir, MODEL_SUBDIR)

    /**
     * Shared public `Download/models` directory (e.g.
     * `/storage/emulated/0/Download/models`). Used only when the user opts in
     * from Model Manager and grants the required storage access.
     */
    @Suppress("DEPRECATION")
    fun downloadsModelDir(): File =
        File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS), MODEL_SUBDIR)

    fun hasDownloadsStorageAccess(context: Context): Boolean {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            return Environment.isExternalStorageManager()
        }
        return ContextCompat.checkSelfPermission(
            context,
            Manifest.permission.WRITE_EXTERNAL_STORAGE
        ) == PackageManager.PERMISSION_GRANTED
    }

    internal fun shouldUseDownloadsDir(
        requestedMode: String,
        accessGranted: Boolean,
        externalStorageMounted: Boolean = true,
    ): Boolean =
        requestedMode == ModelPrefsStore.MODEL_STORAGE_MODE_DOWNLOADS &&
            accessGranted && externalStorageMounted

    private fun isExternalStorageMounted(): Boolean =
        Environment.getExternalStorageState() == Environment.MEDIA_MOUNTED

    /** Storage mode actually in effect after permission / mount fallback. */
    fun effectiveModelStorageMode(context: Context): String =
        if (shouldUseDownloadsDir(
                requestedMode = ModelPrefsStore.getModelStorageMode(context),
                accessGranted = hasDownloadsStorageAccess(context),
                externalStorageMounted = isExternalStorageMounted(),
            )
        ) ModelPrefsStore.MODEL_STORAGE_MODE_DOWNLOADS
        else ModelPrefsStore.MODEL_STORAGE_MODE_INTERNAL

    fun modelDirFile(context: Context): File =
        if (effectiveModelStorageMode(context) == ModelPrefsStore.MODEL_STORAGE_MODE_DOWNLOADS) {
            downloadsModelDir()
        } else {
            internalModelDir(context)
        }

    fun modelDir(context: Context): String = modelDirFile(context).absolutePath

    /**
     * Resolves a scanned local GGUF file path relative to the active model
     * root, rejecting absolute paths, traversal segments, and canonical paths
     * escaping the root.
     */
    private fun localScannedFile(context: Context, model: ModelInfo): File? =
        resolveLocalScannedFile(modelDirFile(context), model.localRelativePath)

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
        } catch (_: Throwable) {
            return null
        }
        val candidate = File(rootCanonical, relative)
        val canonical = try {
            candidate.canonicalFile
        } catch (_: Throwable) {
            return null
        }
        val rootPrefix = rootCanonical.absolutePath.let {
            if (it.endsWith(File.separator)) it else it + File.separator
        }
        return candidate.takeIf {
            canonical == candidate.absoluteFile && canonical.absolutePath.startsWith(rootPrefix)
        }
    }

    private fun localBundleRootDir(context: Context, model: ModelInfo): File? =
        localBundleRootDir(modelDirFile(context), model)

    /**
     * Pure-JVM bundle root resolver. [ModelInfo.localBundleDir] may be `"."`
     * (bundle unpacked directly into the active model root) or a relative
     * subdirectory path; escaping / traversal paths return null.
     */
    internal fun localBundleRootDir(modelRootDir: File, model: ModelInfo): File? {
        val raw = model.localBundleDir ?: return null
        if (raw.isEmpty() || raw == ".") return try {
            modelRootDir.canonicalFile
        } catch (_: Throwable) {
            null
        }
        return resolveLocalScannedFile(modelRootDir, raw)
    }

    fun modelDirFor(context: Context, model: ModelInfo): String {
        if (model.localRelativePath != null) {
            if (model.localBundleDir != null) {
                localBundleRootDir(context, model)?.let { return it.absolutePath }
            }
            val localFile = localScannedFile(context, model)
            val parent = localFile?.parentFile ?: modelDirFile(context)
            return parent.absolutePath
        }
        return File(modelDir(context), model.effectiveDirName).absolutePath
    }

    fun modelPath(context: Context, model: ModelInfo): String {
        if (model.localRelativePath != null) {
            localScannedFile(context, model)?.let { return it.absolutePath }
        }
        return File(modelDirFor(context, model), model.ggufFileName).absolutePath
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

    internal fun resolveEffectiveMmprojPath(modelRootDir: File, model: ModelInfo): String? {
        if (model.isImage || model.isTts) return null
        val catalogName = model.mmprojFileName
        if (catalogName != null) {
            val catalogFile = File(modelRootDir, catalogName)
            if (isCompleteGgufFile(catalogFile)) return catalogFile.absolutePath
        }
        return findSideloadedMmproj(modelRootDir, model.ggufFileName)?.absolutePath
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
        file.isFile && file.length() > 0L && !File(file.path + ".part").exists()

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

    fun imageTextEncoderPath(context: Context, model: ModelInfo): String? =
        imageExtraPath(context, model, 0)

    fun imageVaePath(context: Context, model: ModelInfo): String? =
        imageExtraPath(context, model, 1)

    fun imageTokenizerPath(context: Context, model: ModelInfo): String? =
        imageExtraPath(context, model, 2)

    /** Optional LLaDA-Image connectors bundle (extraFiles index 3). */
    fun imageConnectorsPath(context: Context, model: ModelInfo): String? =
        imageExtraPath(context, model, 3)

    /** Optional external MoE expert manifest (extraFiles index 4). */
    fun imageMoeManifestPath(context: Context, model: ModelInfo): String? =
        imageExtraPath(context, model, 4)

    private fun imageExtraPath(context: Context, model: ModelInfo, index: Int): String? {
        val name = model.extraFiles.getOrNull(index) ?: return null
        return extraFilePath(context, name).absolutePath
    }

    internal fun sharedExtraDir(context: Context): File =
        File(modelDir(context), "shared").apply { mkdirs() }

    /** On-disk location of a shared accessory file, regardless of the model. */
    fun extraFilePath(context: Context, name: String): File =
        File(sharedExtraDir(context), name)

    /** True when [name] is present on disk, not still being written, and matches pinned size when known. */
    fun hasExtraFile(context: Context, name: String): Boolean =
        hasExtraFile(context, name, expectedExtraFileBytes(name))

    /** True when [name] is present on disk, complete, and matches [expectedBytes] when positive. */
    fun hasExtraFile(context: Context, name: String, expectedBytes: Long?): Boolean =
        isCompleteExtraFile(extraFilePath(context, name), expectedBytes)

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
            val f = extraFilePath(context, name)
            val expected = model.extraFileBytes[name] ?: expectedExtraFileBytes(name)
            if (hasExtraFile(context, name, expected)) f.length() else 0L
        }

    /** Bytes [model] still has to fetch; drives the download progress bar. */
    fun downloadBytes(context: Context, model: ModelInfo): Long =
        model.downloadBytes(sharedExtraBytes(context, model))

    /** Bytes [model] has to fetch for files it owns itself. */
    fun ownNeededBytes(model: ModelInfo): Long =
        model.downloadBytes(0L)

    /**
     * Bytes already on disk that count towards [downloadBytes] without
     * being fetched again: shared accessory files plus any payload file
     * that is fully present.
     */
    internal fun installedReusedBytes(context: Context, model: ModelInfo, sharedExtra: Long): Long {
        if (model.bundleManifestFile != null) return 0L
        val dir = File(modelDirFor(context, model))
        fun present(name: String, expected: Long?): Long {
            val f = File(dir, name)
            if (!f.isFile || f.length() == 0L) return 0L
            if (expected != null && f.length() != expected) return 0L
            return f.length()
        }
        return sharedExtra +
            present(model.ggufFileName, model.ggufBytes) +
            (model.mmprojFileName?.let { present(it, model.mmprojBytes) } ?: 0L) +
            (model.acousticFileName?.let { present(it, model.acousticBytes) } ?: 0L)
    }

    /**
     * Deletes [model]'s shared accessory files that no other model still claims.
     * Returns true when something was actually removed.
     */
    fun releaseExtraFiles(context: Context, model: ModelInfo): Boolean {
        if (model.extraFiles.isEmpty()) return false
        var removed = false
        for (name in model.extraFiles) {
            if (isLiveSharedDownload(name)) {
                Log.i(TAG, "Keeping shared $name: a download is still writing it")
                continue
            }
            ModelPrefsStore.dropExtraOwnership(context, model, name)
            if (ModelPrefsStore.extraOwners(context, name).isNotEmpty()) continue
            val file = extraFilePath(context, name)
            val tmpOwner = ModelPrefsStore.getSharedExtraTmpOwner(context, name)
            if (tmpOwner == null || tmpOwner == model.id) {
                File(file.path + ".part").let { if (it.exists()) removed = it.delete() || removed }
                File(file.path + ".tmp").let { if (it.exists()) removed = it.delete() || removed }
                ModelPrefsStore.clearSharedExtraTmpOwner(context, name, expectedModelId = model.id)
            }
            if (!file.exists()) continue
            if (file.delete()) {
                removed = true
                Log.i(TAG, "Released shared $name (last owner ${model.id} deleted)")
            } else {
                Log.w(TAG, "Could not delete shared $name; keeping its ownership record")
                ModelPrefsStore.claimExtraFile(context, model, name)
                removed = true
            }
        }
        return removed
    }

    /**
     * Moves a same-sized copy of [name] from a per-model directory into the
     * shared location. Runs under the cross-process download lock.
     */
    internal fun adoptLegacyExtraFile(context: Context, model: ModelInfo, name: String): Boolean {
        val expected = model.extraFileBytes[name] ?: expectedExtraFileBytes(name)
        val shared = extraFilePath(context, name)
        if (hasExtraFile(context, name, expected)) {
            ModelPrefsStore.claimExtraFile(context, model, name)
            return true
        }
        val legacy = File(modelDirFor(context, model), name)
        if (!legacy.isFile || legacy.length() == 0L) return false
        if (expected != null && legacy.length() != expected) return false
        return try {
            val moved = legacy.renameTo(shared)
            if (moved) {
                Log.i(TAG, "Adopted $name from ${model.id}/ into shared/")
            } else {
                legacy.copyTo(shared, overwrite = true)
                legacy.delete()
                Log.i(TAG, "Copied $name from ${model.id}/ into shared/")
            }
            val ok = hasExtraFile(context, name, expected)
            if (ok) ModelPrefsStore.claimExtraFile(context, model, name)
            ok
        } catch (e: Exception) {
            Log.w(TAG, "Could not adopt $name from ${model.id}/: ${e.message}")
            false
        }
    }

    /** Per-model completeness check (any model, not just the selection). */
    fun modelsExist(context: Context, model: ModelInfo): Boolean {
        if (model.localRelativePath != null) {
            return localModelsExistInRoot(modelDirFile(context), model)
        }
        val dir = File(modelDirFor(context, model))
        if (model.extraFiles.isNotEmpty()) {
            if (missingExpertFile(dir, model) != null) return false
            if (!File(dir, model.ggufFileName).exists()) return false
            return model.extraFiles.all { name ->
                adoptIfAlreadyInstalled(context, model, name)
                hasExtraFile(context, model, name)
            }
        }
        return modelsExistInDir(dir, model)
    }

    /**
     * Pure-JVM completeness check for a locally scanned model (standalone GGUF or
     * multi-file bundle). Bundles verify every expert shard listed by
     * `manifest.json` via [modelsExistInDir] rather than only the dense GGUF.
     */
    internal fun localModelsExistInRoot(modelRootDir: File, model: ModelInfo): Boolean {
        val file = resolveLocalScannedFile(modelRootDir, model.localRelativePath) ?: return false
        if (!file.isFile || file.length() <= 0L) return false
        if (model.expertsDirectory == null) return true
        val bundleRoot = localBundleRootDir(modelRootDir, model) ?: return false
        return modelsExistInDir(bundleRoot, model)
    }

    internal fun modelsExistInDir(dir: File, model: ModelInfo): Boolean {
        if (missingExpertFile(dir, model) != null) return false
        if (!File(dir, model.ggufFileName).exists()) return false
        if (model.isTextOnly) return true
        if (model.isTts) {
            val acoustic = model.acousticFileName ?: return true
            return File(dir, acoustic).exists()
        }
        val mmproj = model.mmprojFileName ?: return true
        if (model.mmprojOptionalForInference) return true
        return File(dir, mmproj).exists()
    }

    /** Bytes this model owns on its own under its per-model directory. */
    fun ownDownloadedBytes(context: Context, model: ModelInfo): Long {
        if (model.localRelativePath != null) {
            if (model.localBundleDir != null) {
                localBundleRootDir(context, model)?.let { return bundlePayloadBytes(it, model) }
            }
            val file = localScannedFile(context, model)
            return if (file != null && file.isFile) file.length() else 0L
        }
        val dir = File(modelDirFor(context, model))
        if (!dir.exists()) return 0L
        var total = 0L
        dir.walkTopDown().forEach { if (it.isFile) total += it.length() }
        return total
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
        } catch (_: Throwable) {
            return 0L
        }
        model.ggufFileName.trim().takeIf { it.isNotEmpty() }?.let { targets += File(root, it) }
        model.mmprojFileName?.let { targets += File(root, it) }
        model.draftFileName?.let { targets += File(root, it) }
        model.expertsDirectory?.let { targets += File(root, it) }
        var total = 0L
        val countedFiles = HashSet<String>()
        for (target in targets) {
            val canonical = try {
                target.canonicalFile
            } catch (_: Throwable) {
                continue
            }
            val prefix = root.absolutePath + File.separator
            if (!canonical.absolutePath.startsWith(prefix)) continue
            if (canonical.isFile) {
                if (countedFiles.add(canonical.absolutePath)) total += canonical.length()
            } else if (canonical.isDirectory) {
                canonical.walkTopDown().forEach { file ->
                    val path = try { file.canonicalPath } catch (_: Throwable) { "" }
                    if (file.isFile && path.isNotEmpty() && countedFiles.add(path)) total += file.length()
                }
            }
        }
        return total
    }

    fun hasAnyLocalFiles(context: Context, model: ModelInfo): Boolean {
        val present = if (model.localRelativePath != null) {
            val file = localScannedFile(context, model)
            file != null && file.isFile && file.length() > 0L
        } else {
            hasAnyLocalFiles(File(modelDirFor(context, model)))
        }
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
    ): List<OrphanedModelDir> {
        // Public Download/models is user-managed; never offer to clean unknown
        // directories there, otherwise unrelated user files could be removed.
        if (effectiveModelStorageMode(context) == ModelPrefsStore.MODEL_STORAGE_MODE_DOWNLOADS) {
            return emptyList()
        }
        return findOrphanedModelDirs(
            modelsRoot = File(modelDir(context)),
            knownDirNames = ModelInfo.knownStorageDirNames(activeBackend) + ScannedModelRegistry.localStorageDirNames()
        )
    }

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
        if (effectiveModelStorageMode(context) == ModelPrefsStore.MODEL_STORAGE_MODE_DOWNLOADS) {
            return -1L
        }
        ensureDigestCacheLoaded(context)
        return deleteOrphanedModelDir(
            modelsRoot = File(modelDir(context)),
            dirName = dirName,
            knownDirNames = ModelInfo.knownStorageDirNames(activeBackend) + ScannedModelRegistry.localStorageDirNames(),
            isDownloadActive = isDownloadActive
        )
    }

    private val expertShardName = Regex("layer_\\d+\\.bin", RegexOption.IGNORE_CASE)

    /**
     * Deletes only the files owned by [model] inside its model directory,
     * leaving sibling files intact. Used for the shared public Download/models
     * directory where one folder (e.g. `gguf/`) may hold multiple user files.
     */
    fun deleteModelPayload(context: Context, model: ModelInfo): Boolean {
        val root = modelDirFile(context)
        val relativeDir = when {
            model.localBundleDir != null -> model.localBundleDir
            model.localRelativePath != null -> model.localRelativePath.substringBeforeLast('/', ".")
            else -> model.effectiveDirName
        }
        val dir = if (relativeDir.isEmpty() || relativeDir == ".") root else resolveLocalScannedFile(root, relativeDir) ?: return false
        val files = buildList {
            addAll(listOfNotNull(model.ggufFileName, model.mmprojFileName, model.draftFileName,
                model.acousticFileName, model.bundleManifestFile))
            addAll(model.extraFiles)
            model.expertsDirectory?.let { name ->
                val experts = resolveLocalScannedFile(dir, name)
                if (experts != null) {
                    add("$name/manifest.json")
                    addAll(experts.listFiles().orEmpty().filter { it.name.matches(expertShardName) }
                        .map { "$name/${it.name}" })
                }
            }
        }
        var deleted = false
        val suffixes = if (model.localRelativePath == null) listOf("", ".tmp", ".part") else listOf("")
        for (name in files.distinct()) {
            for (suffix in suffixes) {
                val file = resolveLocalScannedFile(dir, name + suffix) ?: continue
                if (file.isFile && file.delete()) deleted = true
            }
        }
        return deleted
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
        if (effectiveModelStorageMode(context) == ModelPrefsStore.MODEL_STORAGE_MODE_DOWNLOADS) {
            return -1 to 0L
        }
        ensureDigestCacheLoaded(context)
        return deleteAllOrphanedModelDirs(
            modelsRoot = File(modelDir(context)),
            knownDirNames = ModelInfo.knownStorageDirNames(activeBackend) + ScannedModelRegistry.localStorageDirNames(),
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

    /** Directories scanned for orphaned `.tmp`/`.part` incomplete download staging files. */
    fun incompleteDownloadRoots(context: Context): List<File> = listOf(
        internalModelDir(context),
        File(context.cacheDir, "updates")
    )

    fun hasLiveSharedDownloads(): Boolean = liveSharedDownloadOwners.isNotEmpty()

    fun isAnyDownloadActive(): Boolean =
        ModelDownloadController.isRunning || hasLiveSharedDownloads() || ApkUpdater.isDownloading

    fun scanIncompleteDownloads(context: Context): DownloadCleanupHelper.IncompleteDownloadStats =
        DownloadCleanupHelper.scanIncompleteFiles(incompleteDownloadRoots(context))

    fun cleanIncompleteDownloads(
        context: Context,
        isDownloadActive: Boolean = isAnyDownloadActive()
    ): DownloadCleanupHelper.CleanupResult =
        DownloadCleanupHelper.cleanIncompleteFiles(
            roots = incompleteDownloadRoots(context),
            isDownloadActive = isDownloadActive
        )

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
        val own = ownDownloadedBytes(context, model)
        val pausedId = (ModelDownloadController.status.value as? ModelDownloadController.Status.Paused)?.modelId
        val bytes = computePartialDisplayBytes(
            model = model,
            ownBytes = own,
            sharedDir = sharedExtraDir(context),
            isExtraOwnedByModel = { name -> ModelPrefsStore.isExtraFileOwned(context, model.id, name) },
            persistedTmpOwner = { name -> ModelPrefsStore.getSharedExtraTmpOwner(context, name) },
            liveTmpOwner = ::liveSharedDownloadOwner,
            pausedModelId = pausedId,
        )
        if (bytes <= 0L) return null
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

    internal fun computeDigest(file: File, algorithm: String): String {
        val md = MessageDigest.getInstance(algorithm)
        FileInputStream(file).use { input ->
            val buffer = ByteArray(DIGEST_BUFFER_BYTES)
            while (true) {
                val read = input.read(buffer)
                if (read <= 0) break
                md.update(buffer, 0, read)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    internal fun computeMd5(file: File): String = computeDigest(file, "MD5")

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

    internal fun cachedSha256(file: File): String? {
        val key = digestCacheKey(file)
        val lock = fileSha256Locks.computeIfAbsent(key) { Any() }
        synchronized(lock) {
            if (!file.isFile || !file.canRead()) return null
            val len = file.length()
            val mtime = file.lastModified()
            val fingerprint = "$len:$mtime"
            val cached = fileSha256Cache[key]
            if (cached != null && cached.first == fingerprint) {
                return cached.second
            }
            sha256ComputeCount.incrementAndGet()
            val digest = try {
                computeDigest(file, "SHA-256")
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

    internal fun hasExpertsManifestUpdateInDir(modelRootDir: File, model: ModelInfo): Boolean {
        val expected = model.expertsManifestSha256 ?: return false
        val expertsDir = model.expertsDirectory ?: return false
        val manifest = File(File(modelRootDir, expertsDir), "manifest.json")
        val digest = cachedSha256(manifest) ?: return false
        return !digest.equals(expected, ignoreCase = true)
    }

    fun hasDraftUpdate(context: Context, model: ModelInfo): Boolean {
        ensureDigestCacheLoaded(context)
        if (!modelsExist(context, model)) return false
        return hasDraftUpdateInDir(File(modelDirFor(context, model)), model)
    }

    internal fun hasDraftUpdateInDir(modelRootDir: File, model: ModelInfo): Boolean {
        val expected = model.draftSha256 ?: return false
        val draftName = model.draftFileName ?: return false
        val draft = File(modelRootDir, draftName)
        val digest = cachedSha256(draft) ?: return model.draftOptionalForInference
        return !digest.equals(expected, ignoreCase = true)
    }

    fun hasMmprojUpdate(context: Context, model: ModelInfo): Boolean {
        ensureDigestCacheLoaded(context)
        if (!modelsExist(context, model)) return false
        return hasMmprojUpdateInDir(File(modelDirFor(context, model)), model)
    }

    internal fun hasMmprojUpdateInDir(modelRootDir: File, model: ModelInfo): Boolean {
        val expected = model.mmprojSha256 ?: return false
        val mmprojName = model.mmprojFileName ?: return false
        val mmproj = File(modelRootDir, mmprojName)
        val digest = cachedSha256(mmproj) ?: return model.mmprojOptionalForInference
        return !digest.equals(expected, ignoreCase = true)
    }

    fun hasBundleUpdate(context: Context, model: ModelInfo): Boolean {
        ensureDigestCacheLoaded(context)
        return hasExpertsManifestUpdate(context, model) ||
            hasDraftUpdate(context, model) ||
            hasMmprojUpdate(context, model)
    }

    internal fun missingExpertFile(context: Context, model: ModelInfo): File? =
        missingExpertFile(File(modelDirFor(context, model)), model)

    internal fun missingExpertFile(modelRootDir: File, model: ModelInfo): File? {
        model.missingRequiredDraftFile(modelRootDir)?.let { return it }
        val name = model.expertsDirectory ?: return null
        val dir = File(modelRootDir, name)
        val manifest = File(dir, "manifest.json")
        if (!manifest.isFile || !manifest.canRead() || manifest.length() == 0L) {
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
        val firstMissingZero = zeroBased.firstOrNull { !it.isFile || !it.canRead() || it.length() == 0L }
            ?: return null
        val oneBased = (1..count).map { File(dir, "layer_%03d.bin".format(Locale.ROOT, it)) }
        val firstMissingOne = oneBased.firstOrNull { !it.isFile || !it.canRead() || it.length() == 0L }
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
        val rootDir = File(modelDir(context))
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
        else                     -> 0
    }
}
