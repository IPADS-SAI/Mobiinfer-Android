package com.mobiinfer.demo

import android.content.Context
import android.util.Log
import java.io.File
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import org.json.JSONArray
import org.json.JSONObject

/**
 * Scans the currently active model directory for user-supplied GGUF files and
 * exposes them as dynamic [ModelInfo] entries.
 *
 * - Built-in model payload paths are skipped so catalog models are never
 *   duplicated by scan results.
 * - Multi-file Hexagon MoE bundles (`models/` or `dense/` + `experts*` +
 *   `manifest.json`) are grouped into a single bundle [ModelInfo] rooted at
 *   the bundle directory so expert shards, draft GGUF, and mmproj resolve
 *   together; their member GGUFs are not listed as standalone models.
 * - mmproj / projector files, DSpark/DFlash draft GGUFs, hidden directories,
 *   and reserved app folders (`shared`, `tmp`, `cache`) are ignored as
 *   standalone models.
 * - Metadata is cached by (path, size, mtime) and the resulting list is
 *   persisted so a selected scanned model can still be resolved during cold
 *   start before the first asynchronous filesystem scan finishes.
 */
object ScannedModelRegistry {
    private const val TAG = "ScannedModelRegistry"
    private const val PREFS_NAME = "scanned_models"
    private const val KEY_SNAPSHOT_JSON = "snapshot_json"
    private const val KEY_SNAPSHOT_MODE = "snapshot_storage_mode"

    internal const val MAX_SCAN_DEPTH = 4
    private val RESERVED_DIR_NAMES = setOf("shared", "tmp", "cache", ".trash")
    private val DRAFT_ARCHITECTURES = setOf("dspark", "dflash")
    private val LAYER_BIN_REGEX = Regex("(?i)layer_\\d+\\.bin")
    private const val METADATA_CACHE_LIMIT = 512

    private val quantRegex = Regex(
        "(?i)(?:UD[-_])?(?:IQ\\d+_[A-Z0-9_]+|Q\\d+_K(?:_[A-Z0-9]+)?|Q\\d+_\\d+|BF16|F16|F32)"
    )

    /** Friendlier names for well-known local files whose GGUF metadata is sparse. */
    private val preferredDisplayNames = mapOf(
        "qwen3-5-4b-q4_k_m.gguf" to "Qwen3.5-4B",
        "qwen3.5-9b-ud-q4_k_xl.gguf" to "Qwen3.5-9B",
    )

    private data class MetadataCacheEntry(
        val size: Long,
        val lastModified: Long,
        val metadata: GgufMetadataReader.Metadata,
    )

    private val metadataCache = ConcurrentHashMap<String, MetadataCacheEntry>()

    @Volatile
    private var models: List<ModelInfo> = emptyList()

    /** Current scanned snapshot (in-memory, cheap main-thread read). */
    fun models(): List<ModelInfo> = models

    fun findById(modelId: String?): ModelInfo? {
        if (modelId.isNullOrBlank()) return null
        return models.firstOrNull { it.id == modelId }
    }

    fun availableModelsFor(backend: RuntimeBackend): List<ModelInfo> =
        models.filter { it.isSupportedOn(backend) }.map { it.resolvedForBackend(backend) }

    internal fun localStorageDirNames(): Set<String> = models.mapNotNullTo(mutableSetOf()) {
        it.localRelativePath?.substringBefore('/', "")?.takeIf(String::isNotEmpty)
    }

    internal fun replaceModelsForTesting(list: List<ModelInfo>) {
        models = list
    }

    internal fun clearMetadataCacheForTesting() {
        metadataCache.clear()
    }

    /**
     * Loads the persisted scan snapshot written by the previous successful
     * [refresh]. Only applies when it matches the currently effective storage
     * mode so switching between internal and public storage never shows stale
     * entries from the other root.
     */
    fun loadCached(context: Context) {
        val appContext = context.applicationContext
        val prefs = appContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val currentMode = try {
            ModelStorage.effectiveModelStorageMode(appContext)
        } catch (_: Throwable) {
            ModelPrefsStore.MODEL_STORAGE_MODE_INTERNAL
        }
        val savedMode = prefs.getString(KEY_SNAPSHOT_MODE, null)
        if (savedMode == null || savedMode != currentMode) {
            models = emptyList()
            return
        }
        val json = prefs.getString(KEY_SNAPSHOT_JSON, null) ?: run {
            models = emptyList()
            return
        }
        models = try {
            parseSnapshot(json)
        } catch (_: Throwable) {
            emptyList()
        }
    }

    /**
     * Performs a full filesystem scan of the active model directory. Safe to
     * call from a background/IO dispatcher only.
     */
    @Synchronized
    fun refresh(context: Context): List<ModelInfo> {
        val appContext = context.applicationContext
        val mode = ModelStorage.effectiveModelStorageMode(appContext)
        val root = ModelStorage.modelDirFile(appContext)
        val scanned = try {
            scanRoot(root, builtinManagedRelativePaths())
        } catch (t: Throwable) {
            Log.w(TAG, "Failed to scan local models under ${root.absolutePath}: ${t.message}")
            emptyList()
        }
        Log.i(TAG, "Scanned ${scanned.size} local GGUF model(s) under ${root.absolutePath}")
        if (mode != ModelStorage.effectiveModelStorageMode(appContext)) return models
        models = scanned
        persistSnapshot(appContext, mode, scanned)
        return scanned
    }

    /**
     * Pure filesystem scan entry point. Returns dynamic [ModelInfo] entries for
     * every standalone `.gguf` file plus every multi-file Hexagon MoE bundle
     * under [root] (up to [MAX_SCAN_DEPTH]), excluding reserved paths and
     * built-in payload paths.
     */
    internal fun scanRoot(
        root: File,
        reservedRelativePaths: Set<String> = emptySet(),
    ): List<ModelInfo> {
        if (!root.isDirectory) return emptyList()
        val rootCanonical = try {
            root.canonicalFile
        } catch (_: Throwable) {
            return emptyList()
        }
        val rootPrefix = rootCanonical.absolutePath.let {
            if (it.endsWith(File.separator)) it else it + File.separator
        }
        val candidates = ArrayList<Pair<File, String>>()
        val visitedDirs = ArrayList<Pair<File, String>>()

        val visited = HashSet<File>()
        val queue = ArrayDeque<Pair<File, Int>>()
        queue.add(rootCanonical to 0)
        while (queue.isNotEmpty()) {
            val (dir, depth) = queue.removeFirst()
            if (depth > MAX_SCAN_DEPTH) continue
            val children = try {
                dir.listFiles()
            } catch (_: Throwable) {
                null
            } ?: continue
            val dirCanonical = try {
                dir.canonicalFile
            } catch (_: Throwable) {
                continue
            }
            if (dirCanonical != rootCanonical && !dirCanonical.absolutePath.startsWith(rootPrefix)) {
                continue // Ignore symlinked directories escaping the model root.
            }
            if (dirCanonical != dir.absoluteFile || !visited.add(dirCanonical)) continue
            val dirRelative = if (dirCanonical == rootCanonical) {
                ""
            } else {
                dirCanonical.absolutePath.removePrefix(rootPrefix).replace(File.separatorChar, '/')
            }
            visitedDirs.add(dirCanonical to dirRelative)
            for (child in children.sortedBy { it.name }) {
                val name = child.name
                if (name.isBlank() || name.startsWith(".")) continue
                if (child.isDirectory) {
                    if (depth >= MAX_SCAN_DEPTH) continue
                    if (name in RESERVED_DIR_NAMES) continue
                    queue.add(child to depth + 1)
                    continue
                }
                if (!child.isFile) continue
                if (!name.endsWith(".gguf", ignoreCase = true)) continue
                if (name.lowercase(Locale.US).startsWith("mmproj")) continue
                if (isDraftFileName(name)) continue
                if (name.endsWith(".part", ignoreCase = true) || name.endsWith(".tmp", ignoreCase = true)) continue
                if (child.length() <= 0L) continue
                val canonical = try {
                    child.canonicalFile
                } catch (_: Throwable) {
                    continue
                }
                val canonicalPath = canonical.absolutePath
                if (canonicalPath != rootCanonical.absolutePath && !canonicalPath.startsWith(rootPrefix)) continue
                val relative = canonicalPath.removePrefix(rootPrefix).replace(File.separatorChar, '/')
                if (canonical != child.absoluteFile || relative in reservedRelativePaths) continue
                if (readMetadataCached(canonical) == null) continue
                candidates.add(canonical to relative)
            }
        }

        val (bundles, consumedRelPaths) = detectLocalBundles(
            rootCanonical = rootCanonical,
            visitedDirs = visitedDirs,
            candidates = candidates,
            reservedRelativePaths = reservedRelativePaths,
        )
        val standalone = candidates
            .filter { it.second !in consumedRelPaths }
            .mapNotNull { (file, relative) ->
                val model = buildScannedModel(file, relative) ?: return@mapNotNull null
                if (model.architecture in DRAFT_ARCHITECTURES) null else model
            }
        return (bundles + standalone).sortedBy { it.localRelativePath }
    }

    private fun isDraftFileName(name: String): Boolean {
        val lower = name.lowercase(Locale.US)
        return "dspark" in lower || "dflash" in lower
    }

    private fun isDraftGguf(file: File): Boolean {
        if (isDraftFileName(file.name)) return true
        val arch = readMetadataCached(file)?.architecture?.lowercase(Locale.US)
        return arch in DRAFT_ARCHITECTURES
    }

    private fun readMetadataCached(file: File): GgufMetadataReader.Metadata? {
        val size = file.length()
        val modified = file.lastModified()
        val cacheKey = file.absolutePath
        return metadataCache[cacheKey]?.takeIf { it.size == size && it.lastModified == modified }?.metadata
            ?: GgufMetadataReader.read(file)?.also { metadata ->
                if (metadataCache.size >= METADATA_CACHE_LIMIT) metadataCache.clear()
                metadataCache[cacheKey] = MetadataCacheEntry(size, modified, metadata)
            }
    }

    /**
     * Groups copied Hexagon MoE bundles (e.g. `Qwen3.5-35B-A3B-gguf-hexagon/`
     * with `models/<dense>.gguf` and `experts-htp-tiled/manifest.json` + shards) into
     * single bundle [ModelInfo] entries, regardless of the outer folder name.
     */
    private fun detectLocalBundles(
        rootCanonical: File,
        visitedDirs: List<Pair<File, String>>,
        candidates: List<Pair<File, String>>,
        reservedRelativePaths: Set<String>,
    ): Pair<List<ModelInfo>, Set<String>> {
        val bundles = ArrayList<ModelInfo>()
        val consumedRelPaths = HashSet<String>()
        val claimedBundleRoots = ArrayList<File>()

        // Shallowest first so an outer bundle always claims its subtree before inner dirs.
        val orderedDirs = visitedDirs.sortedWith(
            compareBy<Pair<File, String>>(
                { pair -> if (pair.second.isEmpty()) 0 else pair.second.count { it == '/' } + 1 },
                { it.second },
            )
        )
        for ((dir, dirRel) in orderedDirs) {
            val dirPrefix = dir.absolutePath + File.separator
            if (claimedBundleRoots.any { parent -> dir.absolutePath.startsWith(parent.absolutePath + File.separator) }) {
                continue
            }
            val children = try {
                dir.listFiles() ?: continue
            } catch (_: Throwable) {
                continue
            }
            val expertsDirs = children.filter { child ->
                child.isDirectory &&
                    ModelStorage.resolveLocalScannedFile(dir, child.name) != null &&
                    !child.name.startsWith(".") &&
                    child.name.lowercase(Locale.US).let { it == "experts" || it.startsWith("experts-") }
            }.sortedBy { it.name }
            for (expertsDir in expertsDirs) {
                val shardCount = expertsShardCount(dir, expertsDir.name) ?: continue
                val expertsPrefix = try {
                    expertsDir.canonicalFile.absolutePath + File.separator
                } catch (_: Throwable) {
                    continue
                }
                // Main dense GGUF candidates inside this bundle (excluding experts/ and draft/mmproj).
                val mainCandidates = candidates.filter { (file, _) ->
                    val path = file.absolutePath
                    path.startsWith(dirPrefix) && !path.startsWith(expertsPrefix) && !isDraftGguf(file)
                }
                if (mainCandidates.isEmpty()) continue
                val mainPair = mainCandidates.minWithOrNull(
                    compareBy<Pair<File, String>>(
                        { if (it.first.name.lowercase(Locale.US).endsWith("-les-hexagon.gguf")) 0 else 1 },
                        { -it.first.length() },
                        { it.second },
                    )
                ) ?: continue
                val (mainFile, mainRelToRoot) = mainPair
                // A catalog-owned install path (e.g. qwen35-35b-a3b/models/...) is handled by the catalog card.
                if (mainRelToRoot in reservedRelativePaths) continue

                val mainRelToBundle = relativeInside(dir, mainFile) ?: continue
                // Draft must live beside the main GGUF: native speculative loader scans its parent dir.
                val draftFile = findBundleDraft(mainFile.parentFile ?: dir)
                val draftRelToBundle = draftFile?.let { relativeInside(dir, it) }
                val mmprojFile = ModelStorage.findSideloadedMmproj(dir, mainRelToBundle)
                val mmprojRelToBundle = mmprojFile?.let { relativeInside(dir, it) }

                val bundleRelDir = dirRel.ifEmpty { "." }
                val meta = readMetadataCached(mainFile) ?: continue
                val architecture = meta.architecture?.lowercase(Locale.US)
                val quant = extractQuant(mainFile.name).ifEmpty { quantLabelForFileType(meta.fileType) }
                val baseName = preferredDisplayNames[mainFile.name.lowercase(Locale.US)]
                    ?: meta.name
                    ?: meta.basename
                    ?: mainFile.nameWithoutExtension
                val trimmedBase = baseName.trim()
                var displayName = when {
                    quant.isNotEmpty() && !trimmedBase.contains(quant, ignoreCase = true) ->
                        "$trimmedBase ($quant, Local)"
                    else -> "$trimmedBase (Local)"
                }
                if (bundles.any { it.displayName == displayName }) {
                    val folderLabel = dir.name.ifBlank { rootCanonical.name }
                    displayName = displayName.removeSuffix(")") + " · $folderLabel)"
                }

                val expertsTotalBytes = expertsDir.listFiles().orEmpty().sumOf {
                    val file = ModelStorage.resolveLocalScannedFile(expertsDir, it.name)
                    if (file?.isFile == true) file.length() else 0L
                }
                val totalBytes = mainFile.length() + expertsTotalBytes +
                    (draftFile?.length() ?: 0L) + (mmprojFile?.length() ?: 0L)
                val description = buildString {
                    append("Local NPU bundle")
                    append(" · ").append(architecture ?: "unknown")
                    if (quant.isNotEmpty()) append(" · ").append(quant)
                    if (draftFile != null) append(" · DSpark")
                    if (mmprojFile != null) append(" · Vision")
                    append(" · ").append(formatSize(totalBytes))
                }
                val id = "local-" + shortHash(mainRelToRoot)
                bundles += ModelInfo(
                    id = id,
                    displayName = displayName,
                    descriptionResName = description,
                    ggufFileName = mainRelToBundle,
                    mmprojFileName = mmprojRelToBundle,
                    mmprojOptionalForInference = true,
                    ggufBytes = mainFile.length(),
                    totalBytes = totalBytes,
                    expertsDirectory = expertsDir.name,
                    expertsLayerCount = shardCount,
                    draftFileName = draftRelToBundle,
                    draftOptionalForInference = true,
                    storageDirName = id,
                    quant = quant,
                    architecture = architecture,
                    supportsThinkingFromMetadata = meta.supportsThinking,
                    localRelativePath = mainRelToRoot,
                    localBundleDir = bundleRelDir,
                )
                claimedBundleRoots.add(dir)
                // Suppress the main GGUF (represented by this bundle card) plus any sibling
                // weight variants inside the same bundle model dir (e.g. models/).
                // Drafts and mmproj files are already skipped from standalone candidates.
                val mainParentCanonical = try {
                    (mainFile.parentFile ?: dir).canonicalFile
                } catch (_: Throwable) {
                    null
                }
                for ((file, rel) in candidates) {
                    if (file == mainFile ||
                        (mainParentCanonical != null && file.parentFile?.let { parent ->
                            try {
                                parent.canonicalFile == mainParentCanonical
                            } catch (_: Throwable) {
                                false
                            }
                        } == true)
                    ) {
                        consumedRelPaths += rel
                    }
                }
                break // One experts bundle per directory.
            }
        }
        return bundles to consumedRelPaths
    }

    private fun expertsShardCount(bundleDir: File, expertsDirName: String): Int? {
        val manifestShards = MoePackageVerify.extractExpertShardPathsFromDisk(bundleDir, expertsDirName)
        if (manifestShards != null) return (manifestShards.size - 1).coerceAtLeast(1)
        val expertsDir = File(bundleDir, expertsDirName)
        val manifest = File(expertsDir, "manifest.json")
        if (!manifest.isFile || manifest.length() <= 0L) return null
        val layerFiles = expertsDir.listFiles { file ->
            file.isFile && LAYER_BIN_REGEX.matches(file.name) && file.length() > 0L
        }.orEmpty()
        return layerFiles.size.takeIf { it > 0 }
    }

    private fun findBundleDraft(modelDir: File): File? {
        if (!modelDir.isDirectory) return null
        val files = try {
            modelDir.listFiles() ?: return null
        } catch (_: Throwable) {
            return null
        }
        return files.filter { file ->
            file.isFile &&
                !file.name.startsWith(".") &&
                file.name.endsWith(".gguf", ignoreCase = true) &&
                file.length() > 0L &&
                isDraftGguf(file)
        }.minWithOrNull(
            compareBy<File>(
                { if (it.name.lowercase(Locale.US).contains("dspark")) 0 else 1 },
                { -it.length() },
                { it.name },
            )
        )
    }

    private fun relativeInside(baseDir: File, child: File): String? {
        return try {
            val base = baseDir.canonicalFile.absolutePath + File.separator
            val target = child.canonicalFile.absolutePath
            if (!target.startsWith(base)) return null
            target.removePrefix(base).replace(File.separatorChar, '/')
        } catch (_: Throwable) {
            null
        }
    }

    private fun buildScannedModel(file: File, relativePath: String): ModelInfo? {
        val size = file.length()
        val meta = readMetadataCached(file) ?: return null
        val architecture = meta.architecture?.lowercase(Locale.US)
        val quant = extractQuant(file.name).ifEmpty { quantLabelForFileType(meta.fileType) }
        val baseName = preferredDisplayNames[file.name.lowercase(Locale.US)]
            ?: meta.name
            ?: meta.basename
            ?: file.nameWithoutExtension
        val trimmedBase = baseName.trim()
        val displayName = when {
            quant.isNotEmpty() && !trimmedBase.contains(quant, ignoreCase = true) ->
                "$trimmedBase ($quant, Local)"
            else -> "$trimmedBase (Local)"
        }
        val description = buildString {
            append("Local GGUF")
            append(" · ").append(architecture ?: "unknown")
            if (quant.isNotEmpty()) append(" · ").append(quant)
            append(" · ").append(formatSize(size))
        }
        val id = "local-" + shortHash(relativePath)
        return ModelInfo(
            id = id,
            displayName = displayName,
            descriptionResName = description,
            ggufFileName = file.name,
            ggufBytes = size,
            storageDirName = id,
            quant = quant,
            architecture = architecture,
            supportsThinkingFromMetadata = meta.supportsThinking,
            localRelativePath = relativePath,
        )
    }

    internal fun builtinManagedRelativePaths(): Set<String> {
        val names = LinkedHashSet<String>()
        fun addPayload(dirName: String, fileName: String?) {
            val cleaned = fileName?.trim()?.replace('\\', '/')
            if (cleaned.isNullOrEmpty()) return
            names += "$dirName/$cleaned"
        }
        fun addModel(model: ModelInfo) {
            val dir = model.effectiveDirName
            addPayload(dir, model.ggufFileName)
            addPayload(dir, model.mmprojFileName)
            addPayload(dir, model.draftFileName)
            addPayload(dir, model.acousticFileName)
            model.standardVariant?.let { std ->
                val stdDir = "${model.id}-std"
                addPayload(stdDir, std.ggufFileName)
                addPayload(stdDir, std.mmprojFileName)
            }
        }
        for (model in ModelInfo.ALL_KNOWN_MODELS) addModel(model)
        return names
    }

    internal fun extractQuant(fileName: String): String {
        val base = fileName.substringBeforeLast('.', fileName)
        val match = quantRegex.findAll(base).lastOrNull() ?: return ""
        return match.value.uppercase(Locale.US)
    }

    /** Fallback quant label from GGUF `general.file_type` (llama_ftype enum in include/llama.h). */
    internal fun quantLabelForFileType(fileType: Int?): String = when (fileType) {
        1 -> "F16"
        2 -> "Q4_0"
        3 -> "Q4_1"
        7 -> "Q8_0"
        8 -> "Q5_0"
        9 -> "Q5_1"
        10 -> "Q2_K"
        11 -> "Q3_K_S"
        12 -> "Q3_K_M"
        13 -> "Q3_K_L"
        14 -> "Q4_K_S"
        15 -> "Q4_K_M"
        16 -> "Q5_K_S"
        17 -> "Q5_K_M"
        18 -> "Q6_K"
        32 -> "BF16"
        38 -> "MXFP4"
        else -> ""
    }

    internal fun formatSize(bytes: Long): String = when {
        bytes >= 1_000_000_000L -> String.format(Locale.US, "%.2f GB", bytes / 1_000_000_000.0)
        bytes >= 1_000_000L -> String.format(Locale.US, "%.1f MB", bytes / 1_000_000.0)
        bytes >= 1_000L -> String.format(Locale.US, "%.1f KB", bytes / 1_000.0)
        else -> "$bytes B"
    }

    private fun shortHash(value: String): String {
        val digest = try {
            MessageDigest.getInstance("SHA-1").digest(value.toByteArray(Charsets.UTF_8))
        } catch (_: Throwable) {
            return value.hashCode().toUInt().toString(16).padStart(8, '0')
        }
        val hex = StringBuilder(10)
        for (i in 0 until 5) {
            val b = digest[i].toInt() and 0xFF
            hex.append("0123456789abcdef"[b ushr 4])
            hex.append("0123456789abcdef"[b and 0x0F])
        }
        return hex.toString()
    }

    internal fun serializeSnapshot(list: List<ModelInfo>): String {
        val array = JSONArray()
        for (model in list) {
            array.put(JSONObject().apply {
                put("id", model.id)
                put("displayName", model.displayName)
                put("descriptionResName", model.descriptionResName)
                put("ggufFileName", model.ggufFileName)
                put("localRelativePath", model.localRelativePath ?: "")
                put("localBundleDir", model.localBundleDir ?: "")
                put("ggufBytes", model.ggufBytes ?: 0L)
                put("quant", model.quant)
                put("architecture", model.architecture ?: "")
                put("supportsThinking", model.supportsThinkingFromMetadata)
                put("mmprojFileName", model.mmprojFileName ?: "")
                put("mmprojOptionalForInference", model.mmprojOptionalForInference)
                put("draftFileName", model.draftFileName ?: "")
                put("draftOptionalForInference", model.draftOptionalForInference)
                put("expertsDirectory", model.expertsDirectory ?: "")
                put("expertsLayerCount", model.expertsLayerCount)
                put("totalBytes", model.totalBytes)
            })
        }
        return array.toString()
    }

    private fun persistSnapshot(context: Context, mode: String, list: List<ModelInfo>) {
        try {
            val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            val json = serializeSnapshot(list)
            if (prefs.getString(KEY_SNAPSHOT_JSON, null) == json &&
                prefs.getString(KEY_SNAPSHOT_MODE, null) == mode
            ) {
                return
            }
            prefs.edit()
                .putString(KEY_SNAPSHOT_JSON, json)
                .putString(KEY_SNAPSHOT_MODE, mode)
                .apply()
        } catch (_: Throwable) {
            // Snapshot persistence is a cold-start convenience only; scan
            // results remain available in memory even if writing fails.
        }
    }

    internal fun parseSnapshot(json: String): List<ModelInfo> {
        val array = JSONArray(json)
        val result = ArrayList<ModelInfo>(array.length())
        for (i in 0 until array.length()) {
            val obj = array.optJSONObject(i) ?: continue
            val id = obj.optString("id").takeIf { it.isNotBlank() } ?: continue
            val relativePath = obj.optString("localRelativePath").takeIf { it.isNotBlank() } ?: continue
            val fileName = obj.optString("ggufFileName").takeIf { it.isNotBlank() } ?: continue
            val displayName = obj.optString("displayName").takeIf { it.isNotBlank() } ?: fileName
            val description = obj.optString("descriptionResName").takeIf { it.isNotBlank() } ?: displayName
            val bundleDir = obj.optString("localBundleDir").takeIf { it.isNotBlank() }
            result += ModelInfo(
                id = id,
                displayName = displayName,
                descriptionResName = description,
                // For bundles ggufFileName is relative to the bundle root (e.g. models/x.gguf),
                // so only strip directories for standalone entries.
                ggufFileName = if (bundleDir != null) fileName.replace('\\', '/') else File(fileName).name,
                mmprojFileName = obj.optString("mmprojFileName").takeIf { it.isNotBlank() },
                mmprojOptionalForInference = obj.optBoolean("mmprojOptionalForInference", false),
                draftFileName = obj.optString("draftFileName").takeIf { it.isNotBlank() },
                draftOptionalForInference = obj.optBoolean("draftOptionalForInference", false),
                ggufBytes = obj.optLong("ggufBytes", 0L).takeIf { it > 0L },
                totalBytes = obj.optLong("totalBytes", 0L),
                expertsDirectory = obj.optString("expertsDirectory").takeIf { it.isNotBlank() },
                expertsLayerCount = obj.optInt("expertsLayerCount", 40),
                storageDirName = id,
                quant = obj.optString("quant"),
                architecture = obj.optString("architecture").takeIf { it.isNotBlank() },
                supportsThinkingFromMetadata = obj.optBoolean("supportsThinking", false),
                localRelativePath = relativePath,
                localBundleDir = bundleDir,
            )
        }
        return result
    }
}