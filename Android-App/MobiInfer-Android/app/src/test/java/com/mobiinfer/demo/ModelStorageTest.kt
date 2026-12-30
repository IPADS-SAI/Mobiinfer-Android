package com.mobiinfer.demo

import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.file.Files
import java.util.Locale
import java.util.concurrent.ConcurrentHashMap

class ModelStorageTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @After
    fun tearDown() {
        ModelStorage.resetDigestCacheForTest()
    }

    private class FakeDigestPersistence : ModelStorage.DigestCachePersistence {
        val entries = ConcurrentHashMap<String, String>()
        override fun loadAll(): Map<String, String> = HashMap(entries)
        override fun put(key: String, value: String) {
            entries[key] = value
        }
        override fun removeKeys(keys: Collection<String>) {
            for (k in keys) entries.remove(k)
        }
    }

    @Test
    fun checksumVerificationCanBeCancelledAfterReadingStarts() {
        val payload = tempFolder.newFile().apply { writeBytes(ByteArray(5 * 1024 * 1024)) }
        val stopped = kotlinx.coroutines.CancellationException("paused")
        var shaReads = 0
        val shaError = org.junit.Assert.assertThrows(kotlinx.coroutines.CancellationException::class.java) {
            ModelStorage.cachedSha256(payload) { bytes ->
                shaReads++
                if (bytes > 0L) throw stopped
            }
        }
        assertTrue(shaError === stopped)
        assertEquals(2, shaReads)

        var md5Reads = 0
        val md5Error = org.junit.Assert.assertThrows(kotlinx.coroutines.CancellationException::class.java) {
            ModelStorage.computeMd5(payload) {
                if (++md5Reads == 2) throw stopped
            }
        }
        assertTrue(md5Error === stopped)
    }

    @Test
    fun deletingInstalledModelUnlinksExternalSymlinksWithoutDeletingTargets() {
        val installed = tempFolder.newFolder("installed")
        val external = tempFolder.newFolder("external")
        val original = File(external, "weights.gguf").apply { writeText("preserved") }
        Files.createSymbolicLink(File(installed, "external-model").toPath(), external.toPath())
        File(installed, "local.gguf").writeText("removed")
        assertTrue(ModelStorage.deleteDirectoryTreeSafe(installed))
        assertFalse(installed.exists())
        assertEquals("preserved", original.readText())
    }

    @Test
    fun resumablePayloadExcludesLegacyReadmeLogsAndEmptyFiles() {
        val root = tempFolder.newFolder("mix23-without-model-files")
        File(root, "README.md").writeBytes(ByteArray(5250))
        File(root, ".download.lock").createNewFile()
        val models = File(root, "models").apply { mkdir() }
        File(models, "runtime.log").writeText("previous run")
        File(models, "benchmark.jsonl").writeText("{}")
        File(models, "qwen4-les-hexagon.gguf.tmp").createNewFile()
        File(root, "SHA256SUMS").writeText("checksums")
        File(root, "experts-htp-tiled").apply { mkdir() }
            .resolve("manifest.json").writeText("{}")

        assertEquals(0L, ModelStorage.resumablePayloadBytes(root))
    }

    @Test
    fun resumablePayloadCountsFinishedExpertShardsAndPartialGgufFiles() {
        val root = tempFolder.newFolder("mix23-with-model-files")
        val layer = File(root, "experts-htp-tiled").apply { mkdir() }
            .resolve("layer_000.bin").apply { writeBytes(ByteArray(32)) }
        val weight = File(root, "models").apply { mkdir() }
            .resolve("qwen4-les-hexagon.gguf.tmp").apply { writeBytes(ByteArray(18)) }
        File(root, "README.md").writeBytes(ByteArray(5250))

        assertTrue(ModelStorage.isResumableModelPayload(layer))
        assertTrue(ModelStorage.isResumableModelPayload(weight))
        assertEquals(50L, ModelStorage.resumablePayloadBytes(root))
    }

    @Test
    fun oneBasedExpertLayersValidateWithoutLayer000ForMiniCpm5Q3kCompact() {
        val root = tempFolder.newFolder("minicpm5-q3k")
        val model = requireNotNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q3k-compact", RuntimeBackend.NPU_HEXAGON))
        assertEquals(27, model.expertsLayerCount)

        val gguf = File(root, model.ggufFileName).apply {
            parentFile?.mkdirs()
            writeBytes(byteArrayOf(1, 2, 3))
        }
        assertTrue(gguf.exists())

        val expertsDir = File(root, requireNotNull(model.expertsDirectory)).apply { mkdirs() }
        val manifest = File(expertsDir, "manifest.json")
        assertEquals(manifest, ModelStorage.missingExpertFile(root, model))
        assertFalse(ModelStorage.modelsExistInDir(root, model))

        manifest.writeText("{}")
        // Populate 1-based layer_001.bin .. layer_027.bin with NO layer_000.bin.
        for (layer in 1..27) {
            File(expertsDir, "layer_%03d.bin".format(Locale.ROOT, layer)).writeBytes(byteArrayOf(layer.toByte()))
        }
        assertFalse(File(expertsDir, "layer_000.bin").exists())
        assertNull(ModelStorage.missingExpertFile(root, model))
        assertTrue(ModelStorage.modelsExistInDir(root, model))

        // Removing the tail shard (layer_027.bin) must flag layer_027.bin, not layer_000.bin.
        val layer27 = File(expertsDir, "layer_027.bin")
        assertTrue(layer27.delete())
        assertEquals(layer27, ModelStorage.missingExpertFile(root, model))
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        layer27.writeBytes(byteArrayOf(27))

        // Removing the head shard (layer_001.bin) must flag layer_001.bin.
        val layer01 = File(expertsDir, "layer_001.bin")
        assertTrue(layer01.delete())
        assertEquals(layer01, ModelStorage.missingExpertFile(root, model))
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        layer01.writeBytes(byteArrayOf(1))

        // Truncating a middle shard to 0 bytes must flag that exact shard.
        val layer14 = File(expertsDir, "layer_014.bin")
        layer14.writeBytes(ByteArray(0))
        assertEquals(layer14, ModelStorage.missingExpertFile(root, model))
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        layer14.writeBytes(byteArrayOf(14))

        assertNull(ModelStorage.missingExpertFile(root, model))
        assertTrue(ModelStorage.modelsExistInDir(root, model))

        // Manifest shard extraction also handles 1-based layer_001..layer_027 cleanly.
        val entries = (1..27).flatMap { layer ->
            val file = "layer_%03d.bin".format(Locale.ROOT, layer)
            listOf("ffn_gate_exps" to file, "ffn_up_exps" to file, "ffn_down_exps" to file)
        }
        val paths = requireNotNull(MoePackageVerify.extractExpertShardPaths("experts-htp-tiled", entries))
        assertEquals(28, paths.size)
        assertFalse(paths.contains("experts-htp-tiled/layer_000.bin"))
        assertTrue(paths.contains("experts-htp-tiled/layer_001.bin"))
        assertTrue(paths.contains("experts-htp-tiled/layer_027.bin"))
        assertNull(MoePackageVerify.findMissingPackageFile(root, paths))
    }

    @Test
    fun zeroBasedExpertLayersValidateForQwen4PureNpuTiers() {
        val root = tempFolder.newFolder("qwen4-pure-npu-mix23")
        val model = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-mix23", RuntimeBackend.NPU_HEXAGON))
        assertEquals(40, model.expertsLayerCount)

        File(root, model.ggufFileName).apply {
            parentFile?.mkdirs()
            writeBytes(byteArrayOf(1, 2, 3))
        }
        File(root, requireNotNull(model.draftFileName)).apply {
            parentFile?.mkdirs()
            writeBytes(byteArrayOf(4, 5, 6))
        }
        val expertsDir = File(root, requireNotNull(model.expertsDirectory)).apply { mkdirs() }
        File(expertsDir, "manifest.json").writeText("{}")
        for (layer in 0 until 40) {
            File(expertsDir, "layer_%03d.bin".format(Locale.ROOT, layer)).writeBytes(byteArrayOf(1))
        }
        assertNull(ModelStorage.missingExpertFile(root, model))
        assertTrue(ModelStorage.modelsExistInDir(root, model))

        val layer39 = File(expertsDir, "layer_039.bin")
        assertTrue(layer39.delete())
        assertEquals(layer39, ModelStorage.missingExpertFile(root, model))
        assertFalse(ModelStorage.modelsExistInDir(root, model))
    }

    @Test
    fun miniCpm5Q40ValidatesTiledOnNpuAndSingleFileOnGpu() {
        val npuRoot = tempFolder.newFolder("minicpm5-q40-npu")
        val npuModel = requireNotNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q40", RuntimeBackend.NPU_HEXAGON))
        assertEquals("experts-htp-tiled", npuModel.expertsDirectory)
        assertEquals(27, npuModel.expertsLayerCount)
        assertFalse(ModelStorage.modelsExistInDir(npuRoot, npuModel))

        File(npuRoot, npuModel.ggufFileName).apply {
            parentFile?.mkdirs()
            writeBytes(byteArrayOf(1, 2, 3, 4))
        }
        val expertsDir = File(npuRoot, requireNotNull(npuModel.expertsDirectory)).apply { mkdirs() }
        File(expertsDir, "manifest.json").writeText("{}")
        for (layer in 1..27) {
            File(expertsDir, "layer_%03d.bin".format(Locale.ROOT, layer)).writeBytes(byteArrayOf(layer.toByte()))
        }
        assertNull(ModelStorage.missingExpertFile(npuRoot, npuModel))
        assertTrue(ModelStorage.modelsExistInDir(npuRoot, npuModel))

        val gpuRoot = tempFolder.newFolder("minicpm5-q40-std")
        val gpuModel = requireNotNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q40", RuntimeBackend.GPU_VULKAN))
        assertNull(gpuModel.expertsDirectory)
        assertFalse(ModelStorage.modelsExistInDir(gpuRoot, gpuModel))

        val gguf = File(gpuRoot, gpuModel.ggufFileName).apply {
            parentFile?.mkdirs()
            writeBytes(byteArrayOf(1, 2, 3, 4))
        }
        assertNotNull(gguf)
        assertNull(ModelStorage.missingExpertFile(gpuRoot, gpuModel))
        assertTrue(ModelStorage.modelsExistInDir(gpuRoot, gpuModel))
    }

    @Test
    fun persistentSha256CacheSurvivesProcessRestartWithZeroRehash() {
        val store = FakeDigestPersistence()
        ModelStorage.resetDigestCacheForTest()
        ModelStorage.attachDigestCacheStore(store, replaceExisting = true)

        val dir = tempFolder.newFolder("qwen4-restart")
        val draft = File(dir, "draft.gguf").apply { writeBytes(ByteArray(4096) { (it * 7).toByte() }) }

        val first = requireNotNull(ModelStorage.cachedSha256(draft))
        assertEquals(1, ModelStorage.sha256ComputeCount.get())
        assertEquals(1, store.entries.size)

        // Second lookup in same process hits memory cache (0 re-hash).
        assertEquals(first, ModelStorage.cachedSha256(draft))
        assertEquals(1, ModelStorage.sha256ComputeCount.get())

        // Simulate cold process restart: wipe in-memory cache + counter, keep persisted store.
        ModelStorage.resetDigestCacheForTest()
        ModelStorage.attachDigestCacheStore(store, replaceExisting = true)
        assertEquals(0, ModelStorage.sha256ComputeCount.get())

        val afterRestart = requireNotNull(ModelStorage.cachedSha256(draft))
        assertEquals(first, afterRestart)
        assertEquals("Persisted fingerprint match must perform ZERO re-hashing", 0, ModelStorage.sha256ComputeCount.get())
    }

    @Test
    fun stagedSha256CacheReusesHardLinksAndFollowsCommittedDirectory() {
        val store = FakeDigestPersistence()
        ModelStorage.resetDigestCacheForTest()
        ModelStorage.attachDigestCacheStore(store, replaceExisting = true)
        val root = tempFolder.newFolder("staged-digests")
        val installed = File(root, "installed").apply { mkdir() }
        val staged = File(root, "staged").apply { mkdir() }
        val oldWeights = File(installed, "weights.gguf").apply { writeText("unchanged") }
        val oldManifest = File(installed, "manifest.json").apply { writeText("old manifest") }
        val weightsDigest = ModelStorage.cachedSha256(oldWeights)
        val oldManifestDigest = ModelStorage.cachedSha256(oldManifest)

        val stagedWeights = File(staged, oldWeights.name)
        Files.createLink(stagedWeights.toPath(), oldWeights.toPath())
        ModelStorage.reuseLinkedSha256(oldWeights, stagedWeights)
        assertEquals(weightsDigest, ModelStorage.cachedSha256(stagedWeights))
        assertEquals(2, ModelStorage.sha256ComputeCount.get())
        val stagedManifest = File(staged, oldManifest.name).apply { writeText("new manifest") }
        val newManifestDigest = ModelStorage.cachedSha256(stagedManifest)
        assertNotEquals(oldManifestDigest, newManifestDigest)

        Files.move(installed.toPath(), File(root, "backup").toPath())
        Files.move(staged.toPath(), installed.toPath())
        ModelStorage.publishStagedSha256(staged, installed)
        assertFalse(store.entries.keys.any { it.startsWith(staged.canonicalPath + File.separator) })

        ModelStorage.resetDigestCacheForTest()
        ModelStorage.attachDigestCacheStore(store, replaceExisting = true)
        assertEquals(weightsDigest, ModelStorage.cachedSha256(oldWeights))
        assertEquals(newManifestDigest, ModelStorage.cachedSha256(oldManifest))
        assertEquals(0, ModelStorage.sha256ComputeCount.get())
    }

    @Test
    fun uncachedSha256ReportsBytesAndCancellationDoesNotCachePartialDigest() {
        val file = tempFolder.newFile("legacy.gguf").apply {
            writeBytes(ByteArray(1024 * 1024))
        }
        val bytesRead = mutableListOf<Long>()
        org.junit.Assert.assertThrows(java.util.concurrent.CancellationException::class.java) {
            ModelStorage.cachedSha256(file) { bytes ->
                bytesRead += bytes
                if (bytes > 0L) throw java.util.concurrent.CancellationException("Paused")
            }
        }
        assertEquals(0L, bytesRead.first())
        assertTrue(bytesRead.last() in 1L until file.length())

        bytesRead.clear()
        val digest = ModelStorage.cachedSha256(file) { bytesRead += it }
        assertNotNull(digest)
        assertEquals(file.length(), bytesRead.last())
        assertTrue(bytesRead.zipWithNext().all { (previous, next) -> next > previous })
        assertEquals(digest, ModelStorage.cachedSha256(file) { error("Cached file was read again") })
    }

    @Test
    fun persistentSha256CacheInvalidatesOnLengthOrMtimeChange() {
        val store = FakeDigestPersistence()
        ModelStorage.resetDigestCacheForTest()
        ModelStorage.attachDigestCacheStore(store, replaceExisting = true)

        val dir = tempFolder.newFolder("qwen4-mutate")
        val file = File(dir, "mmproj.gguf").apply {
            writeBytes(byteArrayOf(1, 2, 3, 4))
            setLastModified(1_700_000_000_000L)
        }
        val hash1 = requireNotNull(ModelStorage.cachedSha256(file))
        assertEquals(1, ModelStorage.sha256ComputeCount.get())

        // 1. Mutate length -> must recompute and update persisted entry.
        file.writeBytes(byteArrayOf(1, 2, 3, 4, 5, 6))
        file.setLastModified(1_700_000_000_000L)
        val hash2 = requireNotNull(ModelStorage.cachedSha256(file))
        assertNotEquals(hash1, hash2)
        assertEquals(2, ModelStorage.sha256ComputeCount.get())

        // 2. Same length, different content + new mtime -> must recompute.
        file.writeBytes(byteArrayOf(9, 8, 7, 6, 5, 4))
        file.setLastModified(1_700_000_010_000L)
        val hash3 = requireNotNull(ModelStorage.cachedSha256(file))
        assertNotEquals(hash2, hash3)
        assertEquals(3, ModelStorage.sha256ComputeCount.get())

        // Persisted store now carries hash3 and survives restart with 0 re-hash.
        ModelStorage.resetDigestCacheForTest()
        ModelStorage.attachDigestCacheStore(store, replaceExisting = true)
        assertEquals(hash3, ModelStorage.cachedSha256(file))
        assertEquals(0, ModelStorage.sha256ComputeCount.get())
    }

    @Test
    fun corruptPersistedEntriesAreIgnoredAndRecomputedSafely() {
        val dir = tempFolder.newFolder("qwen4-corrupt")
        val file = File(dir, "manifest.json").apply { writeText("{\"entries\":[]}") }
        val expected = ModelStorage.computeDigest(file, "SHA-256")

        assertNull(ModelStorage.parseDigestCacheEntry(null))
        assertNull(ModelStorage.parseDigestCacheEntry(""))
        assertNull(ModelStorage.parseDigestCacheEntry("not-a-valid-entry"))
        assertNull(ModelStorage.parseDigestCacheEntry("-1:100:" + "a".repeat(64)))
        assertNull(ModelStorage.parseDigestCacheEntry("10:100:short"))
        assertNull(ModelStorage.parseDigestCacheEntry("10:100:" + "z".repeat(64)))

        val store = FakeDigestPersistence()
        store.entries[file.canonicalPath] = "${file.length()}:${file.lastModified()}:corrupt_not_64_hex"
        ModelStorage.resetDigestCacheForTest()
        ModelStorage.attachDigestCacheStore(store, replaceExisting = true)

        assertEquals(expected, ModelStorage.cachedSha256(file))
        assertEquals(1, ModelStorage.sha256ComputeCount.get())
        assertEquals("${file.length()}:${file.lastModified()}:$expected", store.entries[file.canonicalPath])
    }

    @Test
    fun recordVerifiedSha256SeedsCacheAndInvalidatePrunesOnlyTargetModelDir() {
        val store = FakeDigestPersistence()
        ModelStorage.resetDigestCacheForTest()
        ModelStorage.attachDigestCacheStore(store, replaceExisting = true)

        val modelsRoot = tempFolder.newFolder("models")
        val modelADir = File(modelsRoot, "qwen4-a").apply { mkdirs() }
        val modelASiblingDir = File(modelsRoot, "qwen4-a-extra").apply { mkdirs() }

        val draftA = File(modelADir, "models/draft.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(byteArrayOf(10, 20, 30))
        }
        val mmprojA = File(modelADir, "models/mmproj.gguf").apply {
            writeBytes(byteArrayOf(40, 50, 60))
        }
        val draftSibling = File(modelASiblingDir, "models/draft.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(byteArrayOf(70, 80, 90))
        }

        val shaDraftA = ModelStorage.computeDigest(draftA, "SHA-256")
        val shaMmprojA = ModelStorage.computeDigest(mmprojA, "SHA-256")
        val shaSibling = ModelStorage.computeDigest(draftSibling, "SHA-256")

        // Seed via download verification hook -> 0 re-hash on subsequent reads.
        ModelStorage.recordVerifiedSha256Internal(draftA, shaDraftA.uppercase(Locale.ROOT))
        ModelStorage.recordVerifiedSha256Internal(mmprojA, shaMmprojA)
        ModelStorage.recordVerifiedSha256Internal(draftSibling, shaSibling)

        assertEquals(shaDraftA, ModelStorage.cachedSha256(draftA))
        assertEquals(shaMmprojA, ModelStorage.cachedSha256(mmprojA))
        assertEquals(shaSibling, ModelStorage.cachedSha256(draftSibling))
        assertEquals(0, ModelStorage.sha256ComputeCount.get())
        assertEquals(3, store.entries.size)

        // Deleting/invalidating qwen4-a must prune BOTH files under qwen4-a but NOT qwen4-a-extra.
        ModelStorage.invalidateDigestCacheUnder(modelADir)
        assertFalse(store.entries.containsKey(draftA.canonicalPath))
        assertFalse(store.entries.containsKey(mmprojA.canonicalPath))
        assertTrue(store.entries.containsKey(draftSibling.canonicalPath))

        // Sibling still hits cache with 0 re-hash; pruned file recomputes cleanly.
        assertEquals(shaSibling, ModelStorage.cachedSha256(draftSibling))
        assertEquals(0, ModelStorage.sha256ComputeCount.get())
        assertEquals(shaDraftA, ModelStorage.cachedSha256(draftA))
        assertEquals(1, ModelStorage.sha256ComputeCount.get())
    }

    @Test
    fun deleteOrphanedModelDirPrunesPersistedDigestEntries() {
        val store = FakeDigestPersistence()
        ModelStorage.resetDigestCacheForTest()
        ModelStorage.attachDigestCacheStore(store, replaceExisting = true)

        val modelsRoot = tempFolder.newFolder("models-orphan")
        val orphanDir = File(modelsRoot, "stale-old-bundle").apply { mkdirs() }
        val activeDir = File(modelsRoot, "qwen4-35b-a3b-q2k").apply { mkdirs() }

        val orphanFile = File(orphanDir, "models/draft.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(byteArrayOf(1, 2, 3, 4))
        }
        val activeFile = File(activeDir, "models/draft.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(byteArrayOf(5, 6, 7, 8))
        }
        val orphanKey = orphanFile.canonicalPath
        val activeKey = activeFile.canonicalPath

        ModelStorage.recordVerifiedSha256Internal(orphanFile, ModelStorage.computeDigest(orphanFile, "SHA-256"))
        ModelStorage.recordVerifiedSha256Internal(activeFile, ModelStorage.computeDigest(activeFile, "SHA-256"))
        assertTrue(store.entries.containsKey(orphanKey))
        assertTrue(store.entries.containsKey(activeKey))

        val reclaimed = ModelStorage.deleteOrphanedModelDir(
            modelsRoot = modelsRoot,
            dirName = "stale-old-bundle",
            knownDirNames = setOf("qwen4-35b-a3b-q2k"),
            isDownloadActive = false,
        )
        assertTrue(reclaimed >= 4L)
        assertFalse(orphanDir.exists())
        assertFalse("Orphan digest entry must be pruned on deletion", store.entries.containsKey(orphanKey))
        assertTrue("Active model digest entry must remain intact", store.entries.containsKey(activeKey))
    }

    @Test
    fun mossImageQ4SharedDownloadDoesNotBleedPartialProgressIntoFp16() {
        val q4 = requireNotNull(ModelInfo.findModelFor("sd-moss-image-q4", RuntimeBackend.NPU_HEXAGON))
        val fp16 = requireNotNull(ModelInfo.findModelFor("sd-moss-image-fp16", RuntimeBackend.NPU_HEXAGON))
        val sharedDir = tempFolder.newFolder("shared-moss")
        val teName = "qwen3.5-9b-q4km.gguf"
        val vaeName = "flux2-vae.safetensors"

        try {
            // Q4 is actively downloading the shared text encoder into shared/<name>.tmp.
            File(sharedDir, "$teName.tmp").writeBytes(ByteArray(8192))
            ModelStorage.markLiveSharedDownload(teName, q4.id)
            val tmpOwners = mutableMapOf(teName to q4.id)
            val owned = mutableSetOf<Pair<String, String>>()

            val fp16DuringLive = ModelStorage.computePartialDisplayBytes(
                model = fp16,
                ownBytes = 0L,
                sharedDir = sharedDir,
                isExtraOwnedByModel = { name -> (fp16.id to name) in owned },
                persistedTmpOwner = { name -> tmpOwners[name] },
            )
            assertEquals("FP16 must show 0 partial bytes while Q4 downloads shared TE", 0L, fp16DuringLive)

            val q4DuringLive = ModelStorage.computePartialDisplayBytes(
                model = q4,
                ownBytes = 0L,
                sharedDir = sharedDir,
                isExtraOwnedByModel = { name -> (q4.id to name) in owned },
                persistedTmpOwner = { name -> tmpOwners[name] },
            )
            assertEquals(8192L, q4DuringLive)

            // Q4 pauses and app restarts (live map cleared, persisted tmpOwner remains).
            ModelStorage.unmarkLiveSharedDownload(teName, q4.id)
            assertFalse(ModelStorage.hasLiveSharedDownloads())

            val fp16AfterRestart = ModelStorage.computePartialDisplayBytes(
                model = fp16,
                ownBytes = 0L,
                sharedDir = sharedDir,
                isExtraOwnedByModel = { name -> (fp16.id to name) in owned },
                persistedTmpOwner = { name -> tmpOwners[name] },
            )
            assertEquals("FP16 must stay 0 after Q4 pauses and process restarts", 0L, fp16AfterRestart)

            val q4AfterRestart = ModelStorage.computePartialDisplayBytes(
                model = q4,
                ownBytes = 0L,
                sharedDir = sharedDir,
                isExtraOwnedByModel = { name -> (q4.id to name) in owned },
                persistedTmpOwner = { name -> tmpOwners[name] },
            )
            assertEquals("Q4 must preserve its paused shared TE progress across restart", 8192L, q4AfterRestart)

            // Legacy unowned .tmp (upgraded from older build): untouched FP16 with 0 own bytes stays 0.
            tmpOwners.clear()
            val fp16LegacyUnowned = ModelStorage.computePartialDisplayBytes(
                model = fp16,
                ownBytes = 0L,
                sharedDir = sharedDir,
                isExtraOwnedByModel = { false },
                persistedTmpOwner = { null },
                pausedModelId = null,
            )
            assertEquals("Legacy unowned shared .tmp must not light up untouched FP16", 0L, fp16LegacyUnowned)

            // If FP16 explicitly takes over downloading the shared file, Q4 drops to 0.
            File(sharedDir, "$vaeName.tmp").writeBytes(ByteArray(4096))
            tmpOwners[teName] = fp16.id
            tmpOwners[vaeName] = fp16.id
            val q4AfterTakeover = ModelStorage.computePartialDisplayBytes(
                model = q4,
                ownBytes = 0L,
                sharedDir = sharedDir,
                isExtraOwnedByModel = { false },
                persistedTmpOwner = { name -> tmpOwners[name] },
            )
            assertEquals(0L, q4AfterTakeover)
            val fp16AfterTakeover = ModelStorage.computePartialDisplayBytes(
                model = fp16,
                ownBytes = 0L,
                sharedDir = sharedDir,
                isExtraOwnedByModel = { false },
                persistedTmpOwner = { name -> tmpOwners[name] },
            )
            assertEquals(8192L + 4096L, fp16AfterTakeover)
        } finally {
            ModelStorage.clearLiveSharedDownloadsForTest()
        }
    }

    @Test
    fun krea2TurboSharedDownloadDoesNotBleedIntoRaw() {
        val turbo = requireNotNull(ModelInfo.findModelFor("sd-krea2-turbo-q4", RuntimeBackend.NPU_HEXAGON))
        val raw = requireNotNull(ModelInfo.findModelFor("sd-krea2-raw-q4", RuntimeBackend.NPU_HEXAGON))
        val sharedDir = tempFolder.newFolder("shared-krea2")
        val teName = "Qwen3VL-4B-Instruct-Q4_K_M.gguf"

        try {
            File(sharedDir, "$teName.tmp").writeBytes(ByteArray(16384))
            ModelStorage.markLiveSharedDownload(teName, turbo.id)

            val rawPartial = ModelStorage.computePartialDisplayBytes(
                model = raw,
                ownBytes = 0L,
                sharedDir = sharedDir,
                isExtraOwnedByModel = { false },
                persistedTmpOwner = { turbo.id },
            )
            assertEquals("Krea 2 Raw must not show Turbo's shared download progress", 0L, rawPartial)

            val turboPartial = ModelStorage.computePartialDisplayBytes(
                model = turbo,
                ownBytes = 0L,
                sharedDir = sharedDir,
                isExtraOwnedByModel = { false },
                persistedTmpOwner = { turbo.id },
            )
            assertEquals(16384L, turboPartial)
        } finally {
            ModelStorage.clearLiveSharedDownloadsForTest()
        }
    }

    @Test
    fun localBundlePathResolversRejectTraversalAndEscapePaths() {
        val root = tempFolder.newFolder("models-root")
        val outside = tempFolder.newFolder("outside-models")
        File(outside, "secret.gguf").writeBytes(byteArrayOf(1, 2, 3))
        val bundleDir = File(root, "my-bundle").apply { mkdirs() }
        val mainGguf = File(bundleDir, "models/qwen35-les-hexagon.gguf")
        mainGguf.parentFile!!.mkdirs()
        mainGguf.writeBytes(byteArrayOf(1, 2, 3))

        val base = localModelInfo(
            id = "local-abc12345",
            displayName = "bundle",
            ggufFileName = "models/qwen35-les-hexagon.gguf",
            ggufBytes = mainGguf.length(),
            quant = "Q3_K",
            localRelativePath = "my-bundle/models/qwen35-les-hexagon.gguf",
            localBundleDir = "my-bundle",
        )
        assertEquals(bundleDir.canonicalFile, ModelStorage.localBundleRootDir(root, base))
        assertEquals(mainGguf.canonicalFile, ModelStorage.resolveLocalScannedFile(root, base.localRelativePath))

        assertNull(ModelStorage.localBundleRootDir(root, base.copy(localBundleDir = "../outside-models")))
        assertNull(ModelStorage.localBundleRootDir(root, base.copy(localBundleDir = outside.absolutePath)))
        assertNull(ModelStorage.localBundleRootDir(root, base.copy(localBundleDir = "C:\\escape")))
        assertNull(ModelStorage.resolveLocalScannedFile(root, "../outside-models/secret.gguf"))
        assertNull(ModelStorage.resolveLocalScannedFile(root, "/data/local/tmp/x.gguf"))
        assertNull(ModelStorage.resolveLocalScannedFile(root, null))

        // Root-level bundle (".") resolves to the model root itself, never a parent.
        assertEquals(root.canonicalFile, ModelStorage.localBundleRootDir(root, base.copy(localBundleDir = ".")))
        assertEquals(root.canonicalFile, ModelStorage.localBundleRootDir(root, base.copy(localBundleDir = "")))
    }

    @Test
    fun bundlePayloadBytesCountsOnlyBundlePayloadAndDeduplicates() {
        val bundleDir = tempFolder.newFolder("payload-bundle")
        val main = File(bundleDir, "models/main.gguf").apply {
            parentFile!!.mkdirs()
            writeBytes(ByteArray(100) { 1 })
        }
        val mmproj = File(bundleDir, "models/mmproj.gguf").apply {
            writeBytes(ByteArray(40) { 2 })
        }
        val shard = File(bundleDir, "experts-htp-tiled/layer_000.bin").apply {
            parentFile!!.mkdirs()
            writeBytes(ByteArray(300) { 3 })
        }
        File(bundleDir, "experts-htp-tiled/manifest.json").writeText("{}")
        File(bundleDir, "SHA256SUMS").writeText("unrelated-checksum-lines")
        File(bundleDir, "README.md").writeText("unrelated-doc")

        val model = localModelInfo(
            id = "local-payload01",
            displayName = "bundle",
            ggufFileName = "models/main.gguf",
            ggufBytes = main.length(),
            quant = "Q3_K",
            mmprojFileName = "models/mmproj.gguf",
            expertsDirectory = "experts-htp-tiled",
            expertsLayerCount = 1,
            localRelativePath = "payload-bundle/models/main.gguf",
            localBundleDir = "payload-bundle",
        )
        val expected = main.length() + mmproj.length() + shard.length() + File(bundleDir, "experts-htp-tiled/manifest.json").length()
        assertEquals(expected, ModelStorage.bundlePayloadBytes(bundleDir, model))
        assertTrue(ModelStorage.bundlePayloadBytes(bundleDir, model) < bundleDir.walkTopDown().filter { it.isFile }.sumOf { it.length() })
    }
}
