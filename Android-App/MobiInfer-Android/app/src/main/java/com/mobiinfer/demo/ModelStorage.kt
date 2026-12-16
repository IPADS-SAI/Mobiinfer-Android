package com.mobiinfer.demo

import android.content.Context
import android.util.Log
import java.io.File
import java.io.FileInputStream
import java.security.MessageDigest
import java.util.Collections
import java.util.concurrent.ConcurrentHashMap

/**
 * On-disk model storage layout, shared accessory reference counting,
 * completeness verification, cached SHA-256 checks, and legacy directory
 * migration.
 */
object ModelStorage {
    private const val TAG = "ModelStorage"
    const val MODEL_SUBDIR = "models"

    // Shared accessory file names an in-process download is currently writing.
    // Deletion checks this so it never unlinks a file mid-transfer.
    internal val liveSharedDownloads: MutableSet<String> =
        Collections.synchronizedSet(mutableSetOf())

    // Cache of (file length + mtime) -> SHA-256 plus per-path lock so
    // concurrent UI refreshes coalesce on one hash pass and transient I/O
    // races (concurrent delete/download) never crash the caller.
    private val fileSha256Cache = ConcurrentHashMap<String, Pair<String, String>>()
    private val fileSha256Locks = ConcurrentHashMap<String, Any>()

    fun modelDir(context: Context): String =
        File(context.filesDir, MODEL_SUBDIR).absolutePath

    fun modelDirFor(context: Context, model: ModelInfo): String =
        File(modelDir(context), model.effectiveDirName).absolutePath

    fun modelPath(context: Context, model: ModelInfo): String =
        File(modelDirFor(context, model), model.ggufFileName).absolutePath

    private fun privateStem(raw: String): String =
        raw.replace(Regex("[^A-Za-z0-9._-]"), "_").ifEmpty { "_" }

    internal fun trustedPackageFile(context: Context, model: ModelInfo): File =
        File(File(context.filesDir, MoeProfile.TRUST_DIR), "${privateStem(model.effectiveDirName)}.json")

    internal fun profileFile(context: Context, model: ModelInfo): File =
        File(File(context.filesDir, MoeProfile.PROFILE_DIR), "${privateStem(model.id)}.json")

    internal fun invalidateTrustedPackage(context: Context, model: ModelInfo) {
        try {
            MoeProfile.invalidateTrust(trustedPackageFile(context, model))
        } catch (e: Exception) {
            Log.w(TAG, "Cannot clear prior package identity for ${model.id}", e)
        }
    }

    internal fun recordTrustedPackage(
        context: Context,
        model: ModelInfo,
        manifestName: String,
        manifestEntries: List<Pair<String, String>>,
        extraEntries: List<Pair<String, String>> = emptyList(),
    ): Boolean = try {
        MoeProfile.recordTrust(
            trustedPackageFile(context, model), File(modelDirFor(context, model)),
            model, manifestName, manifestEntries, extraEntries,
        )
    } catch (e: Exception) {
        Log.w(TAG, "Failed to record trusted package for ${model.id}: ${e.message}")
        false
    }

    fun mmprojPath(context: Context, model: ModelInfo): String? {
        val mmproj = model.mmprojFileName ?: return null
        return File(modelDirFor(context, model), mmproj).absolutePath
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

    private fun imageExtraPath(context: Context, model: ModelInfo, index: Int): String? {
        val name = model.extraFiles.getOrNull(index) ?: return null
        return extraFilePath(context, name).absolutePath
    }

    internal fun sharedExtraDir(context: Context): File =
        File(modelDir(context), "shared").apply { mkdirs() }

    /** On-disk location of a shared accessory file, regardless of the model. */
    fun extraFilePath(context: Context, name: String): File =
        File(sharedExtraDir(context), name)

    /** True when [name] is present on disk and not still being written. */
    fun hasExtraFile(context: Context, name: String): Boolean {
        val f = extraFilePath(context, name)
        return f.isFile && f.length() > 0L && !File(f.path + ".part").exists()
    }

    /** True when [model] has claimed [name] (downloaded it, or it was adopted). */
    fun hasExtraFile(context: Context, model: ModelInfo, name: String): Boolean =
        hasExtraFile(context, name) && ModelPrefsStore.isExtraFileOwned(context, model.id, name)

    internal fun adoptIfAlreadyInstalled(context: Context, model: ModelInfo, name: String) {
        if (ModelPrefsStore.isExtraFileOwned(context, model.id, name)) return
        if (liveSharedDownloads.contains(name)) return
        if (!hasExtraFile(context, name)) return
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
            if (hasExtraFile(context, name)) f.length() else 0L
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
            if (liveSharedDownloads.contains(name)) {
                Log.i(TAG, "Keeping shared $name: a download is still writing it")
                continue
            }
            ModelPrefsStore.dropExtraOwnership(context, model, name)
            if (ModelPrefsStore.extraOwners(context, name).isNotEmpty()) continue
            val file = extraFilePath(context, name)
            File(file.path + ".part").let { if (it.exists()) removed = it.delete() || removed }
            File(file.path + ".tmp").let { if (it.exists()) removed = it.delete() || removed }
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
        val shared = extraFilePath(context, name)
        if (hasExtraFile(context, name)) {
            ModelPrefsStore.claimExtraFile(context, model, name)
            return true
        }
        val expected = model.extraFileBytes[name]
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
            val ok = hasExtraFile(context, name)
            if (ok) ModelPrefsStore.claimExtraFile(context, model, name)
            ok
        } catch (e: Exception) {
            Log.w(TAG, "Could not adopt $name from ${model.id}/: ${e.message}")
            false
        }
    }

    /** Per-model completeness check (any model, not just the selection). */
    fun modelsExist(context: Context, model: ModelInfo): Boolean {
        val dir = File(modelDirFor(context, model))
        if (missingExpertFile(context, model) != null) return false
        if (!File(dir, model.ggufFileName).exists()) return false
        if (model.extraFiles.isNotEmpty()) {
            return model.extraFiles.all { name ->
                adoptIfAlreadyInstalled(context, model, name)
                hasExtraFile(context, model, name)
            }
        }
        if (model.isTextOnly) return true
        if (model.isTts) {
            val acoustic = model.acousticFileName ?: return true
            return File(dir, acoustic).exists()
        }
        val mmproj = model.mmprojFileName ?: return true
        return File(dir, mmproj).exists()
    }

    /** Bytes this model owns on its own under its per-model directory. */
    fun ownDownloadedBytes(context: Context, model: ModelInfo): Long {
        val dir = File(modelDirFor(context, model))
        if (!dir.exists()) return 0L
        var total = 0L
        dir.walkTopDown().forEach { if (it.isFile) total += it.length() }
        return total
    }

    private fun partialDownloadBytes(context: Context, model: ModelInfo): Long =
        ownDownloadedBytes(context, model) + model.extraFiles.sumOf { name ->
            val file = extraFilePath(context, name)
            when {
                hasExtraFile(context, model, name) -> file.length()
                else -> File(file.path + ".tmp").length()
            }
        }

    /** Download state recoverable from disk, including after a process restart. */
    fun partialDownloadProgress(
        context: Context,
        model: ModelInfo
    ): LlamaEngine.Companion.DownloadProgress? {
        val partial = partialDownloadBytes(context, model)
        if (partial <= 0L) return null

        val bytes = if (model.isImage) {
            ownDownloadedBytes(context, model) + model.extraFiles.sumOf { name ->
                val file = extraFilePath(context, name)
                if (hasExtraFile(context, name)) file.length() else File(file.path + ".tmp").length()
            }
        } else {
            partial
        }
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
            val buffer = ByteArray(64 * 1024)
            while (true) {
                val read = input.read(buffer)
                if (read <= 0) break
                md.update(buffer, 0, read)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    internal fun computeMd5(file: File): String = computeDigest(file, "MD5")

    internal fun cachedSha256(file: File): String? {
        val key = file.absolutePath
        val lock = fileSha256Locks.computeIfAbsent(key) { Any() }
        synchronized(lock) {
            if (!file.isFile || !file.canRead()) return null
            val fingerprint = "${file.length()}:${file.lastModified()}"
            val cached = fileSha256Cache[key]
            if (cached != null && cached.first == fingerprint) {
                return cached.second
            }
            val digest = runCatching { computeDigest(file, "SHA-256") }.getOrNull()
                ?: return null
            fileSha256Cache[key] = fingerprint to digest
            return digest
        }
    }

    fun hasExpertsManifestUpdate(context: Context, model: ModelInfo): Boolean {
        val expected = model.expertsManifestSha256 ?: return false
        val expertsDir = model.expertsDirectory ?: return false
        if (!modelsExist(context, model)) return false
        val manifest = File(File(modelDirFor(context, model), expertsDir), "manifest.json")
        val digest = cachedSha256(manifest) ?: return false
        return !digest.equals(expected, ignoreCase = true)
    }

    fun hasDraftUpdate(context: Context, model: ModelInfo): Boolean {
        val expected = model.draftSha256 ?: return false
        val draftName = model.draftFileName ?: return false
        if (!modelsExist(context, model)) return false
        val draft = File(modelDirFor(context, model), draftName)
        val digest = cachedSha256(draft) ?: return model.draftOptionalForInference
        return !digest.equals(expected, ignoreCase = true)
    }

    fun hasBundleUpdate(context: Context, model: ModelInfo): Boolean =
        hasExpertsManifestUpdate(context, model) || hasDraftUpdate(context, model)

    internal fun missingExpertFile(context: Context, model: ModelInfo): File? {
        val root = File(modelDirFor(context, model))
        model.missingRequiredDraftFile(root)?.let { return it }
        val name = model.expertsDirectory ?: return null
        val paths = MoeProfile.expertPaths(root, model) ?: return File(root, "$name/manifest.json")
        return MoeProfile.missingFile(root, paths)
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
