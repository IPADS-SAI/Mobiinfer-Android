package com.mobiinfer.demo

import android.content.Context
import java.io.File
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap
import org.json.JSONArray
import org.json.JSONObject

/**
 * Scans app-owned imports and individual read-only GGUF references and
 * exposes them as dynamic [ModelInfo] entries.
 *
 * - Built-in model downloads and personal storage are outside the scanned root.
 * - Multi-file Hexagon MoE bundles (`models/` or `dense/` + `experts*` +
 *   `manifest.json`) are grouped into a single bundle [ModelInfo] rooted at
 *   the bundle directory so expert shards, draft GGUF, and mmproj resolve
 *   together; their member GGUFs are not listed as standalone models.
 * - Same-directory VoxCPM BaseLM and acoustic GGUFs form one TTS entry.
 * - mmproj / projector files, DSpark/DFlash draft GGUFs, hidden directories,
 *   and reserved app folders (`shared`, `tmp`, `cache`) are ignored as
 *   standalone models.
 * - Metadata is cached by (path, size, mtime, inode) and the resulting list is
 *   persisted so a selected scanned model can still be resolved during cold
 *   start before the first asynchronous filesystem scan finishes.
 */
object ScannedModelRegistry {
    private const val PREFS_NAME = "scanned_models"
    private const val KEY_SNAPSHOT_JSON = "snapshot_json"
    private const val KEY_REFERENCES = "read_only_sources"

    internal const val MAX_SCAN_DEPTH = 4
    internal val RESERVED_DIR_NAMES = setOf("shared", "tmp", "cache", "downloads", "previous", "payload")
    private val DRAFT_ARCHITECTURES = setOf("dspark", "dflash")
    private val LAYER_BIN_REGEX = Regex("(?i)layer_\\d+\\.bin")
    private const val VOXCPM_ACOUSTIC_ARCHITECTURE = "voxcpm-acoustic"
    private val voxCpmComponent = Regex(
        """(VoxCPM2|VoxCPM-1[.]5|VoxCPM-0[.]5)-(BaseLM|Acoustic)-[A-Z0-9_-]+[.]gguf""",
        RegexOption.IGNORE_CASE,
    )
    private val voxCpmVersions = mapOf("voxcpm2" to 2f, "voxcpm-1.5" to 1.5f, "voxcpm-0.5" to 0.5f)

    internal fun voxCpmVersion(baseName: String): Float =
        voxCpmComponent.matchEntire(baseName)?.groupValues?.get(1)?.lowercase(Locale.ROOT)
            ?.let(voxCpmVersions::get) ?: 0f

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
        val inode: Long,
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

    internal fun replaceModelsForTesting(list: List<ModelInfo>) {
        models = list
    }

    internal fun clearMetadataCacheForTesting() {
        metadataCache.clear()
    }

    /** The snapshot restores selection before the first off-main scan. */
    fun loadCached(context: Context) {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val json = prefs.getString(KEY_SNAPSHOT_JSON, null) ?: return
        models = try {
            parseSnapshot(json)
        } catch (_: org.json.JSONException) {
            emptyList()
        }
    }

    /** Only explicitly selected, independently readable files are registered by reference. */
    @Synchronized
    internal fun setReference(context: Context, file: File, keep: Boolean) {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val paths = prefs.getStringSet(KEY_REFERENCES, emptySet()).orEmpty().toMutableSet()
        if (keep) paths.add(file.absolutePath) else paths.remove(file.absolutePath)
        if (!prefs.edit().putStringSet(KEY_REFERENCES, paths).commit()) {
            throw java.io.IOException("Could not save the local model selection")
        }
    }

    /** Only the dedicated import root is walked. Public directories are never enumerated on startup. */
    @Synchronized
    fun refresh(context: Context): List<ModelInfo> {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val referenced = prefs.getStringSet(KEY_REFERENCES, emptySet()).orEmpty().mapNotNull { path ->
            val previous = models.firstOrNull { it.localSourcePath == path }
            val file = File(path)
            when {
                previous != null && ModelStorage.localModelsExistInRoot(file.parentFile ?: return@mapNotNull null, previous) ->
                    previous
                GgufMetadataReader.hasTensorData(file) -> directModel(file) ?: previous
                else -> previous // Keep unavailable references removable.
            }
        }
        val scanned = scanRoot(ModelStorage.importRoot(context)) + referenced
        val json = serializeSnapshot(scanned)
        if (prefs.getString(KEY_SNAPSHOT_JSON, null) != json) {
            prefs.edit().putString(KEY_SNAPSHOT_JSON, json).apply()
        }
        models = scanned
        return scanned
    }

    internal fun directModel(file: File): ModelInfo? {
        val parent = file.parentFile ?: return null
        if (!file.isFile || !file.canRead() || !file.name.endsWith(".gguf", true) ||
            ModelStorage.resolveLocalScannedFile(parent, file.name) != file
        ) return null
        val metadata = readMetadataCached(file) ?: return null
        if ((metadata.splitCount ?: 1) != 1 || !isMainModel(file, metadata) ||
            LocalGgufParts.files(file, metadata, ::readMetadataCached)?.size != 1
        ) return null
        return buildScannedModel(file, file.name, parent, listOf(file), sourcePath = file.absolutePath)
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
        } catch (_: java.io.IOException) {
            return emptyList()
        }
        val rootPrefix = rootCanonical.absolutePath.let {
            if (it.endsWith(File.separator)) it else it + File.separator
        }
        val candidates = ArrayList<Pair<File, String>>()
        val ttsModels = ArrayList<ModelInfo>()
        val visitedDirs = ArrayList<Pair<File, String>>()
        val parts = mutableMapOf<File, List<File>>()

        val visited = HashSet<File>()
        val queue = ArrayDeque<Pair<File, Int>>()
        queue.add(rootCanonical to 0)
        while (queue.isNotEmpty()) {
            val (dir, depth) = queue.removeFirst()
            if (depth > MAX_SCAN_DEPTH) continue
            val children = try {
                dir.listFiles()
            } catch (_: java.io.IOException) {
                null
            } ?: continue
            val dirCanonical = try {
                dir.canonicalFile
            } catch (_: java.io.IOException) {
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
            val baseCandidates = mutableMapOf<String, MutableList<Pair<File, String>>>()
            val acousticCandidates = mutableMapOf<String, MutableList<File>>()
            for (child in children.sortedBy { it.name }) {
                val name = child.name
                if (name.isBlank() || name.startsWith(".")) continue
                if (child.isDirectory) {
                    if (depth >= MAX_SCAN_DEPTH) continue
                    if (name.lowercase(Locale.ROOT) in RESERVED_DIR_NAMES) continue
                    queue.add(child to depth + 1)
                    continue
                }
                if (!child.isFile) continue
                if (!name.endsWith(".gguf", ignoreCase = true)) continue
                if (name.lowercase(Locale.US).startsWith("mmproj")) continue
                if (isDraftFileName(name)) continue
                if (name.endsWith(".part", ignoreCase = true) || name.endsWith(".tmp", ignoreCase = true)) continue
                val canonical = try {
                    child.canonicalFile
                } catch (_: java.io.IOException) {
                    continue
                }
                val canonicalPath = canonical.absolutePath
                if (canonicalPath != rootCanonical.absolutePath && !canonicalPath.startsWith(rootPrefix)) continue
                val relative = canonicalPath.removePrefix(rootPrefix).replace(File.separatorChar, '/')
                if (canonical != child.absoluteFile || relative in reservedRelativePaths) continue
                // Count named components before validation so a broken duplicate is ambiguous too.
                val speechComponent = voxCpmComponent.matchEntire(name)
                if (speechComponent != null) {
                    val (family, kind) = speechComponent.destructured
                    val key = family.lowercase(Locale.ROOT)
                    if (kind.equals("BaseLM", ignoreCase = true)) {
                        baseCandidates.getOrPut(key) { mutableListOf() }.add(canonical to relative)
                    } else {
                        acousticCandidates.getOrPut(key) { mutableListOf() }.add(canonical)
                    }
                    continue
                }
                if (canonical.length() <= 0L) continue
                val metadata = readMetadataCached(canonical) ?: continue
                if (!isMainModel(canonical, metadata)) continue
                val files = LocalGgufParts.files(canonical, metadata, ::readMetadataCached) ?: continue
                parts[canonical] = files
                candidates.add(canonical to relative)
            }
            for ((family, bases) in baseCandidates) {
                val (base, relative) = bases.singleOrNull() ?: continue
                val acoustic = acousticCandidates[family]?.singleOrNull() ?: continue
                if (!isStandaloneCompanion(base, "minicpm4") || !GgufMetadataReader.hasTensorData(base) ||
                    !isStandaloneCompanion(acoustic, VOXCPM_ACOUSTIC_ARCHITECTURE) ||
                    readMetadataCached(acoustic)?.voxCpmModelVersion != voxCpmVersions.getValue(family) ||
                    !GgufMetadataReader.hasTensorData(acoustic)
                ) continue
                buildScannedModel(base, relative, rootCanonical, listOf(base, acoustic), acoustic = acoustic)
                    ?.let(ttsModels::add)
            }
        }

        val (bundles, consumedRelPaths) = detectLocalBundles(
            rootCanonical = rootCanonical,
            visitedDirs = visitedDirs,
            candidates = candidates,
            parts = parts,
        )
        val standalone = candidates
            .filter { it.second !in consumedRelPaths }
            .mapNotNull { (file, relative) ->
                val projector = if (candidates.count { it.first.parentFile == file.parentFile } == 1) {
                    projectorBeside(file)
                } else null
                val files = parts.getValue(file) + listOfNotNull(projector)
                buildScannedModel(file, relative, rootCanonical, files, projector)
            }
        return (bundles + standalone + ttsModels).sortedBy { it.localRelativePath }
    }

    private fun isMainModel(file: File, metadata: GgufMetadataReader.Metadata): Boolean {
        val architecture = metadata.architecture?.lowercase(Locale.ROOT) ?: return false
        return architecture != "clip" && architecture != VOXCPM_ACOUSTIC_ARCHITECTURE &&
            architecture !in DRAFT_ARCHITECTURES &&
            !voxCpmComponent.matches(file.name) &&
            (metadata.type == null || metadata.type == "model") &&
            !file.name.contains("mmproj", true) && !isDraftFileName(file.name)
    }

    private fun projectorBeside(main: File): File? {
        val parent = main.parentFile ?: return null
        return parent.listFiles().orEmpty().singleOrNull {
            it.isFile && it.name.startsWith("mmproj", true) && it.name.endsWith(".gguf", true) &&
                ModelStorage.resolveLocalScannedFile(parent, it.name) == it &&
                isStandaloneCompanion(it, "clip")
        }
    }

    private fun isDraftFileName(name: String): Boolean {
        val lower = name.lowercase(Locale.US)
        return "dspark" in lower || "dflash" in lower
    }

    // These loaders require a single GGUF with the expected architecture.
    private fun isStandaloneCompanion(file: File, architecture: String): Boolean {
        val meta = readMetadataCached(file) ?: return false
        return meta.architecture == architecture && (meta.splitCount ?: 1) == 1 &&
            LocalGgufParts.files(file, meta, ::readMetadataCached)?.size == 1
    }

    private fun readMetadataCached(file: File): GgufMetadataReader.Metadata? {
        val size = file.length()
        val modified = file.lastModified()
        val cacheKey = file.absolutePath
        val inode = LocalModelFile.fileInode(file)
        return metadataCache[cacheKey]?.takeIf {
            it.size == size && it.lastModified == modified && it.inode == inode
        }?.metadata
            ?: GgufMetadataReader.read(file)?.also { metadata ->
                if (metadataCache.size >= METADATA_CACHE_LIMIT) metadataCache.clear()
                metadataCache[cacheKey] = MetadataCacheEntry(size, modified, inode, metadata)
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
        parts: Map<File, List<File>>,
    ): Pair<List<ModelInfo>, Set<String>> {
        val bundles = ArrayList<ModelInfo>()
        val consumedRelPaths = HashSet<String>()
        for ((dir, dirRel) in visitedDirs) {
            val children = try {
                dir.listFiles() ?: continue
            } catch (_: java.io.IOException) {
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
                // Only the immediate dense/models folder belongs to this expert
                // pack. A larger model elsewhere in the tree is independent.
                val mainCandidates = candidates.filter { (file, _) ->
                    file.parentFile == File(dir, "models") || file.parentFile == File(dir, "dense")
                }
                val (mainFile, mainRelToRoot) = mainCandidates.singleOrNull()
                    ?: mainCandidates.singleOrNull { it.first.name.endsWith("-les-hexagon.gguf", true) }
                    ?: continue
                val mainRelToBundle = relativeInside(dir, mainFile) ?: continue
                // Draft must live beside the main GGUF: native speculative loader scans its parent dir.
                val draftFile = findBundleDraft(mainFile.parentFile ?: dir)
                val draftRelToBundle = draftFile?.let { relativeInside(dir, it) }
                val mmprojFile = if (mainCandidates.size == 1) projectorBeside(mainFile) else null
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

                val expertFiles = expertsDir.listFiles().orEmpty().sortedBy { it.name }.filter {
                    it.isFile && ModelStorage.resolveLocalScannedFile(expertsDir, it.name) == it
                }
                val files = parts.getValue(mainFile) + expertFiles + listOfNotNull(draftFile, mmprojFile)
                val totalBytes = files.sumOf(File::length)
                val id = "local-" + shortHash(mainRelToRoot)
                bundles += localModelInfo(
                    id = id,
                    displayName = displayName,
                    ggufFileName = mainRelToBundle,
                    mmprojFileName = mmprojRelToBundle,
                    mmprojOptionalForInference = true,
                    ggufBytes = mainFile.length(),
                    totalBytes = totalBytes,
                    expertsDirectory = expertsDir.name,
                    expertsLayerCount = shardCount,
                    draftFileName = draftRelToBundle,
                    draftOptionalForInference = true,
                    quant = quant,
                    architecture = architecture,
                    supportsThinkingFromMetadata = meta.supportsThinking,
                    localRelativePath = mainRelToRoot,
                    localFiles = files.map { LocalModelFile.capture(rootCanonical, it) },
                    localBundleDir = bundleRelDir,
                )
                consumedRelPaths += mainRelToRoot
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
        } catch (_: java.io.IOException) {
            return null
        }
        return files.filter { file ->
            file.isFile &&
                !file.name.startsWith(".") &&
                file.name.endsWith(".gguf", ignoreCase = true) &&
                file.length() > 0L &&
                ModelStorage.resolveLocalScannedFile(modelDir, file.name) == file &&
                isStandaloneCompanion(file, "dflash")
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
        } catch (_: java.io.IOException) {
            null
        }
    }

    private fun buildScannedModel(
        file: File,
        relativePath: String,
        root: File,
        files: List<File>,
        projector: File? = null,
        sourcePath: String? = null,
        acoustic: File? = null,
    ): ModelInfo? {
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
        val id = "local-" + shortHash(sourcePath ?: relativePath)
        return localModelInfo(
            id = id,
            displayName = displayName,
            ggufFileName = file.name,
            ggufBytes = size,
            totalBytes = files.sumOf(File::length),
            acousticFileName = acoustic?.name,
            mmprojFileName = projector?.name,
            mmprojOptionalForInference = projector != null,
            localFiles = files.map { LocalModelFile.capture(root, it) },
            localSourcePath = sourcePath,
            quant = quant,
            architecture = architecture,
            supportsThinkingFromMetadata = meta.supportsThinking,
            contextLengthFromMetadata = meta.contextLength,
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
                val stdDir = std.storageDir ?: model.id
                addPayload(stdDir, std.gguf.path)
                addPayload(stdDir, std.projector?.path)
                addPayload(stdDir, std.acoustic?.path)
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

    private fun shortHash(value: String): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(value.toByteArray(Charsets.UTF_8))
        val hex = StringBuilder(24)
        for (i in 0 until 12) {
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
                put("ggufFileName", model.ggufFileName)
                put("localRelativePath", model.localRelativePath ?: "")
                put("sourcePath", model.localSourcePath ?: "")
                put("files", JSONArray().apply {
                    for (file in model.localFiles) {
                        put(JSONArray().put(file.path).put(file.size).put(file.modified).put(file.inode))
                    }
                })
                put("localBundleDir", model.localBundleDir ?: "")
                put("ggufBytes", model.ggufBytes ?: 0L)
                put("quant", model.quant)
                put("architecture", model.architecture ?: "")
                put("supportsThinking", model.supportsThinkingFromMetadata)
                model.contextLengthFromMetadata?.let { put("contextLength", it) }
                put("acousticFileName", model.acousticFileName ?: "")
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

    internal fun parseSnapshot(json: String): List<ModelInfo> {
        val array = JSONArray(json)
        val result = ArrayList<ModelInfo>(array.length())
        for (i in 0 until array.length()) {
            val obj = array.optJSONObject(i) ?: continue
            val id = obj.optString("id").takeIf { it.isNotBlank() } ?: continue
            val relativePath = obj.optString("localRelativePath").takeIf { it.isNotBlank() } ?: continue
            val fileName = obj.optString("ggufFileName").takeIf { it.isNotBlank() } ?: continue
            val displayName = obj.optString("displayName").takeIf { it.isNotBlank() } ?: fileName
            val bundleDir = obj.optString("localBundleDir").takeIf { it.isNotBlank() }
            val files = obj.getJSONArray("files")
            val components = List(files.length()) { index ->
                val file = files.getJSONArray(index)
                LocalModelFile(file.getString(0), file.getLong(1), file.getLong(2), file.getLong(3))
            }
            if (components.firstOrNull()?.path != relativePath) continue
            val architecture = obj.optString("architecture").takeIf { it.isNotBlank() }
            val acoustic = obj.optString("acousticFileName").takeIf { it.isNotBlank() }
            val mainName = File(fileName).name
            // Older snapshots may contain VoxCPM components as standalone models.
            if (architecture.equals(VOXCPM_ACOUSTIC_ARCHITECTURE, ignoreCase = true)) continue
            val mainComponent = voxCpmComponent.matchEntire(mainName)
            if (mainComponent != null) {
                val (family, kind) = mainComponent.destructured
                val companion = acoustic?.let(voxCpmComponent::matchEntire)
                if (!kind.equals("BaseLM", ignoreCase = true) || companion == null ||
                    !companion.groupValues[1].equals(family, ignoreCase = true) ||
                    !companion.groupValues[2].equals("Acoustic", ignoreCase = true) ||
                    components.getOrNull(1)?.path != File(relativePath).resolveSibling(companion.value).invariantSeparatorsPath
                ) continue
            }
            result += localModelInfo(
                id = id,
                displayName = displayName,
                // For bundles ggufFileName is relative to the bundle root (e.g. models/x.gguf),
                // so only strip directories for standalone entries.
                ggufFileName = if (bundleDir != null) fileName.replace('\\', '/') else File(fileName).name,
                acousticFileName = acoustic,
                mmprojFileName = obj.optString("mmprojFileName").takeIf { it.isNotBlank() },
                mmprojOptionalForInference = obj.optBoolean("mmprojOptionalForInference", false),
                draftFileName = obj.optString("draftFileName").takeIf { it.isNotBlank() },
                draftOptionalForInference = obj.optBoolean("draftOptionalForInference", false),
                ggufBytes = obj.optLong("ggufBytes", 0L).takeIf { it > 0L },
                totalBytes = obj.optLong("totalBytes", 0L),
                expertsDirectory = obj.optString("expertsDirectory").takeIf { it.isNotBlank() },
                expertsLayerCount = obj.optInt("expertsLayerCount", 40),
                quant = obj.optString("quant"),
                architecture = architecture,
                supportsThinkingFromMetadata = obj.optBoolean("supportsThinking", false),
                contextLengthFromMetadata = obj.optInt("contextLength", 0).takeIf { it > 0 },
                localRelativePath = relativePath,
                localBundleDir = bundleDir,
                localFiles = components,
                localSourcePath = obj.optString("sourcePath").takeIf { it.isNotBlank() },
            )
        }
        return result
    }
}
