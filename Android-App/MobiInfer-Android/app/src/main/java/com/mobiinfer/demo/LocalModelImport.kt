package com.mobiinfer.demo

import java.io.File
import java.io.IOException
import java.io.InputStream
import java.util.Locale
import java.util.UUID

/** One user-selected document or one complete package. Sources have no write capability. */
internal object LocalModelImport {
    private const val OWNER = ".imported"
    private const val INCOMING = ".incoming-"
    private const val REMOVING = ".removing-"
    private const val HOT_CACHE_SUFFIX = ".moe_hot_experts.v1.prewarm"
    private const val HOT_CACHE_FALLBACK = "moe_hot_experts.v1.prewarm"
    private val generatedName = Regex("[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
    private val hotCacheTempSuffix = Regex("\\.tmp\\.\\d+\\.\\d+")

    data class Entry(val path: String, val bytes: Long, val open: () -> InputStream)

    data class Plan(val label: String, val entries: List<Entry>, val direct: File? = null) {
        val bytes: Long = entries.fold(0L) { total, entry -> Math.addExact(total, entry.bytes) }
        val directVersion = direct?.let { LocalModelFile.capture(requireNotNull(it.parentFile), it) }
        val copyBytes: Long get() = if (direct == null) bytes else 0L

        init {
            require(entries.isNotEmpty() && entries.size <= 4096)
            require(entries.all { it.bytes > 0L && isSupportedPath(it.path) })
            require(entries.distinctBy { it.path.lowercase(Locale.ROOT) }.size == entries.size)
            require(direct == null || (entries.singleOrNull()?.path == direct.name && directVersion?.size == bytes))
        }
    }

    class NoSpace(val decision: StoragePreflight.SpaceDecision) : IOException("Not enough space")

    fun safeName(name: String): Boolean =
        name.isNotBlank() && !name.startsWith('.') && name.none { it.isISOControl() || it in "/\\:" } &&
            name.lowercase(Locale.ROOT) !in ScannedModelRegistry.RESERVED_DIR_NAMES

    fun isSupportedPath(path: String): Boolean {
        val parts = path.split('/')
        if (parts.size > ScannedModelRegistry.MAX_SCAN_DEPTH || parts.any { !safeName(it) }) return false
        if (path.endsWith(".gguf", true)) return true
        val directory = parts.getOrNull(parts.lastIndex - 1) ?: return false
        return (directory == "experts" || directory.startsWith("experts-")) &&
            (parts.last() == "manifest.json" || path.endsWith(".bin", true))
    }

    fun space(root: File, plan: Plan): StoragePreflight.SpaceDecision =
        StoragePreflight.decideDownloadSpace(plan.copyBytes, StoragePreflight.readAvailableBytes(root))

    /** The only visible write is a same-volume rename after all members have been checked. */
    @Synchronized
    fun copy(
        root: File,
        plan: Plan,
        checkCancelled: () -> Unit,
        onProgress: (Long) -> Unit,
        available: () -> Long = { StoragePreflight.readAvailableBytes(root) },
    ): File {
        require(plan.direct == null)
        checkCancelled()
        val decision = StoragePreflight.decideDownloadSpace(plan.bytes, available())
        if (!decision.hasEnoughSpace) throw NoSpace(decision)
        if (!root.isDirectory && !root.mkdirs()) throw IOException("Cannot create import directory")
        val token = UUID.randomUUID().toString()
        val staging = File(root, INCOMING + token)
        val destination = File(root, token)
        if (!staging.mkdir()) throw IOException("Cannot create staging directory")
        try {
            val buffer = ByteArray(1024 * 1024)
            val splitNames = hashSetOf<String>()
            var total = 0L
            for (entry in plan.entries) {
                checkCancelled()
                val file = requireNotNull(ModelStorage.resolveLocalScannedFile(staging, entry.path))
                val parent = requireNotNull(file.parentFile)
                if (!parent.isDirectory && !parent.mkdirs()) throw IOException("Cannot create package directory")
                var written = 0L
                entry.open().use { input ->
                    file.outputStream().use { output ->
                        while (true) {
                            checkCancelled()
                            val count = input.read(buffer)
                            if (count < 0) break
                            if (count == 0 || count > entry.bytes - written) throw IOException("Invalid source size")
                            output.write(buffer, 0, count)
                            written += count
                            total += count
                            onProgress(total)
                        }
                    }
                }
                if (written != entry.bytes) throw IOException("Incomplete model document")
                if (file.name.endsWith(".gguf", true)) {
                    require(GgufMetadataReader.hasTensorData(file, checkCancelled, splitNames))
                }
            }
            checkCancelled()
            val model = requireNotNull(ScannedModelRegistry.scanRoot(staging).singleOrNull())
            require(ModelStorage.localModelsExistInRoot(staging, model))
            model.expertsDirectory?.let { experts ->
                val bundle = requireNotNull(ModelStorage.localBundleRootDir(staging, model))
                // A count of contiguous files cannot establish that an imported
                // expert manifest is well formed or names every required shard.
                requireNotNull(MoePackageVerify.extractExpertShardPathsFromDisk(bundle, experts))
            }
            // Do not silently attach or discard unrelated GGUF files in a folder.
            require(model.localFiles.map { it.path }.toSet() == plan.entries.map { it.path }.toSet())
            File(staging, OWNER).writeText(plan.entries.joinToString("\n") { it.path })
            checkCancelled()
            if (destination.exists() || !staging.renameTo(destination)) throw IOException("Cannot publish model")
            return destination
        } finally {
            if (staging.exists()) staging.deleteRecursively()
        }
    }

    /** Only folders created by this importer may be removed, never a source or catalog path. */
    @Synchronized
    fun removeCopy(root: File, model: ModelInfo): Boolean {
        if (model.localSourcePath != null) return false
        val relative = model.localRelativePath ?: return false
        val id = relative.substringBefore('/')
        if (!generatedName.matches(id)) return false
        val directory = ModelStorage.resolveLocalScannedFile(root, id) ?: return false
        val marker = ModelStorage.resolveLocalScannedFile(directory, OWNER) ?: return false
        if (!marker.isFile) return false
        val members = marker.readLines().toSet()
        if (relative.substringAfter('/') !in members || members.any { !isSupportedPath(it) }) return false
        // MoeRuntime writes logs and hot-expert prewarm cache files beside the main GGUF,
        // including for copied bundles. The import directory is app-private, so these names
        // are reserved app outputs inside runtimeDir (still subject to the symlink guard below).
        val mainModel = File(directory, relative.substringAfter('/'))
        val runtimeDir = mainModel.parentFile
        val hotCacheNames = hotCacheFileNames(mainModel.nameWithoutExtension)
        for (file in directory.walkTopDown()) {
            if (file.canonicalFile != file.absoluteFile) return false
            if (file.isFile && file != marker &&
                !isRuntimeOutputFile(file, runtimeDir, hotCacheNames) &&
                file.relativeTo(directory).invariantSeparatorsPath !in members
            ) return false
        }
        val trash = File(root, REMOVING + id)
        return !trash.exists() && directory.renameTo(trash) && trash.deleteRecursively()
    }

    private fun hotCacheFileNames(mainStem: String): Set<String> = buildSet {
        add(HOT_CACHE_FALLBACK)
        if (mainStem.isNotEmpty() && mainStem != "." && mainStem != "..") {
            add(mainStem + HOT_CACHE_SUFFIX)
        }
    }

    private fun isRuntimeOutputFile(file: File, runtimeDir: File?, hotCacheNames: Set<String>): Boolean {
        if (file.parentFile != runtimeDir) return false
        val name = file.name
        if (name == "runtime.log" || name == "benchmark.jsonl") return true
        return hotCacheNames.any { base ->
            name == base || (name.startsWith(base) && hotCacheTempSuffix.matches(name.removePrefix(base)))
        }
    }

    /** Remove interrupted work only from our private root, serialized against live imports. */
    @Synchronized
    fun cleanInterrupted(root: File) {
        for (file in root.listFiles().orEmpty()) {
            if (!file.name.startsWith(INCOMING) && !file.name.startsWith(REMOVING)) continue
            val id = file.name.removePrefix(INCOMING).removePrefix(REMOVING)
            if (generatedName.matches(id) && file.walkTopDown().all { it.absoluteFile == it.canonicalFile }) {
                file.deleteRecursively()
            }
        }
    }
}
