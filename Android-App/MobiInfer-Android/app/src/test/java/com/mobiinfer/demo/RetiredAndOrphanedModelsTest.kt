package com.mobiinfer.demo

import android.content.SharedPreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.file.Files

class RetiredAndOrphanedModelsTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private class FakeSharedPreferences : SharedPreferences {
        val data = LinkedHashMap<String, Any?>()

        override fun getAll(): MutableMap<String, *> = LinkedHashMap(data)
        override fun getString(key: String?, defValue: String?): String? =
            if (key != null && data.containsKey(key)) data[key] as? String else defValue
        @Suppress("UNCHECKED_CAST")
        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? =
            if (key != null && data.containsKey(key)) data[key] as? MutableSet<String> else defValues
        override fun getInt(key: String?, defValue: Int): Int =
            if (key != null && data.containsKey(key)) (data[key] as? Int) ?: defValue else defValue
        override fun getLong(key: String?, defValue: Long): Long =
            if (key != null && data.containsKey(key)) (data[key] as? Long) ?: defValue else defValue
        override fun getFloat(key: String?, defValue: Float): Float =
            if (key != null && data.containsKey(key)) (data[key] as? Float) ?: defValue else defValue
        override fun getBoolean(key: String?, defValue: Boolean): Boolean =
            if (key != null && data.containsKey(key)) (data[key] as? Boolean) ?: defValue else defValue
        override fun contains(key: String?): Boolean = key != null && data.containsKey(key)
        override fun edit(): SharedPreferences.Editor = EditorImpl()
        override fun registerOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) {}
        override fun unregisterOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) {}

        private inner class EditorImpl : SharedPreferences.Editor {
            private val updates = LinkedHashMap<String, Any?>()
            private val removals = LinkedHashSet<String>()
            private var clearAll = false

            override fun putString(key: String?, value: String?): SharedPreferences.Editor = apply {
                if (key != null) {
                    if (value == null) removals += key else updates[key] = value
                }
            }
            override fun putStringSet(key: String?, values: MutableSet<String>?): SharedPreferences.Editor = apply {
                if (key != null) {
                    if (values == null) removals += key else updates[key] = LinkedHashSet(values)
                }
            }
            override fun putInt(key: String?, value: Int): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun putLong(key: String?, value: Long): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun putFloat(key: String?, value: Float): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun putBoolean(key: String?, value: Boolean): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun remove(key: String?): SharedPreferences.Editor = apply {
                if (key != null) {
                    removals += key
                    updates.remove(key)
                }
            }
            override fun clear(): SharedPreferences.Editor = apply {
                clearAll = true
                updates.clear()
                removals.clear()
            }
            override fun commit(): Boolean {
                apply()
                return true
            }
            override fun apply() {
                if (clearAll) data.clear()
                for (k in removals) data.remove(k)
                data.putAll(updates)
            }
        }
    }

    @Test
    fun retiredQ4kMetadataIsIntactAndDisabledForFreshDownloads() {
        // Default catalog lookup excludes retired models so new users never see or download Q4_K.
        assertNull(ModelInfo.findModelFor("qwen4-35b-a3b-q4k", RuntimeBackend.NPU_HEXAGON))
        assertFalse(ModelInfo.availableModelsFor(RuntimeBackend.NPU_HEXAGON).any { it.id == "qwen4-35b-a3b-q4k" })

        // Retired-aware lookup recovers exact on-disk layout for upgraders on Hexagon NPU.
        val q4k = requireNotNull(
            ModelInfo.findModelFor("qwen4-35b-a3b-q4k", RuntimeBackend.NPU_HEXAGON, includeRetired = true)
        )
        assertTrue(q4k.retired)
        assertEquals("Qwen4-35B-A3B (Q4_K, NPU)", q4k.displayName)
        assertEquals("model_desc_qwen4_q4k_retired", q4k.descriptionResName)
        assertEquals("models/qwen4-les-hexagon.gguf", q4k.ggufFileName)
        assertEquals("experts-htp-tiled", q4k.expertsDirectory)
        assertEquals(40, q4k.expertsLayerCount)
        assertEquals("models/Qwen4-35B-A3B-Dflash2-Q4_0.gguf", q4k.draftFileName)
        assertTrue(q4k.draftOptionalForInference)
        assertEquals("qwen4-35b-a3b-q4k", q4k.effectiveDirName)
        assertEquals(34_737_929_722L, q4k.totalBytes)
        assertNull(q4k.msRepo)
        assertNull(q4k.hfRepo)
        assertNull(q4k.expertsManifestSha256)
        assertNull(q4k.draftSha256)
        assertTrue(q4k.isHybridGdn)
        assertTrue(q4k.supportsUltraLongContext)
        assertTrue(q4k.supportsThinking)
        assertEquals(64, q4k.imageMinTokens)
        assertEquals(1024, q4k.imageMaxTokens)

        // Unsupported on non-NPU backends even when includeRetired = true.
        assertNull(ModelInfo.findModelFor("qwen4-35b-a3b-q4k", RuntimeBackend.GPU_VULKAN, includeRetired = true))
        assertNull(ModelInfo.findModelFor("qwen4-35b-a3b-q4k", RuntimeBackend.CPU, includeRetired = true))

        // Retired legacy K-quant Qwen4 tiers stay resolvable on NPU (and q2k-std on GPU/CPU) with downloads disabled.
        for (legacyId in listOf("qwen4-35b-a3b-q2k", "qwen4-35b-a3b", "qwen4-35b-a3b-q40", "qwen4-35b-a3b-gsq-rco-q3k")) {
            assertNull(ModelInfo.findModelFor(legacyId, RuntimeBackend.NPU_HEXAGON))
            val retired = requireNotNull(ModelInfo.findModelFor(legacyId, RuntimeBackend.NPU_HEXAGON, includeRetired = true))
            assertTrue(retired.retired)
            assertFalse(retired.hasRemoteSources)
            assertEquals("models/qwen4-les-hexagon.gguf", retired.ggufFileName)
            assertEquals("experts-htp-tiled", retired.expertsDirectory)
            assertEquals(40, retired.expertsLayerCount)
            assertEquals("models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf", retired.mmprojFileName)
            assertTrue(retired.mmprojOptionalForInference)
            assertTrue(retired.draftOptionalForInference)
            assertTrue(retired.isHybridGdn)
            assertTrue(retired.supportsUltraLongContext)
            assertTrue(retired.supportsThinking)
        }
        val retiredQ2kGpu = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-q2k", RuntimeBackend.GPU_VULKAN, includeRetired = true))
        assertTrue(retiredQ2kGpu.retired)
        assertFalse(retiredQ2kGpu.hasRemoteSources)
        assertEquals("qwen4-35b-a3b-q2k-std", retiredQ2kGpu.effectiveDirName)
        assertEquals("Qwen4-35B-A3B-Q2_K.gguf", retiredQ2kGpu.ggufFileName)
    }

    @Test
    fun retiredModelAppearsOnlyWhileLocalFilesExistAndDisappearsAfterDelete() {
        val modelsRoot = tempFolder.newFolder("models")
        val q4kDir = File(modelsRoot, "qwen4-35b-a3b-q4k")

        fun visibleIds(): List<String> = ModelInfo.availableModelsFor(
            backend = RuntimeBackend.NPU_HEXAGON,
            includeInstalledRetired = { retired ->
                ModelStorage.hasAnyLocalFiles(File(modelsRoot, retired.effectiveDirName))
            }
        ).map { it.id }

        // 1. Fresh user: absent on disk -> hidden.
        assertFalse(visibleIds().contains("qwen4-35b-a3b-q4k"))

        // 2. Empty directory (no regular files) -> still hidden.
        File(q4kDir, "experts-htp-tiled").mkdirs()
        assertFalse(ModelStorage.hasAnyLocalFiles(q4kDir))
        assertFalse(visibleIds().contains("qwen4-35b-a3b-q4k"))

        // 3. Upgrader with weights on disk -> visible in catalog.
        val weight = File(q4kDir, "models/qwen4-les-hexagon.gguf")
        weight.parentFile?.mkdirs()
        weight.writeBytes(ByteArray(128))
        assertTrue(ModelStorage.hasAnyLocalFiles(q4kDir))
        assertTrue(visibleIds().contains("qwen4-35b-a3b-q4k"))

        // 4. User deletes model directory -> disappears immediately.
        assertTrue(q4kDir.deleteRecursively())
        assertFalse(ModelStorage.hasAnyLocalFiles(q4kDir))
        assertFalse(visibleIds().contains("qwen4-35b-a3b-q4k"))
    }

    @Test
    fun transientProbeFailurePreservesInstalledHtpSelectionUntilRecovery() {
        val prefs = FakeSharedPreferences()
        val chosen = ModelInfo.DEFAULT_IMAGE_MODEL_ID
        ModelPrefsStore.setSelectedModel(prefs, chosen)
        val failed = DeviceCapabilityProfile(
            cacheFingerprint = "build", sdkInt = 35, abi = "arm64-v8a", socModel = "SM8750", ramBytes = 1L,
        ).withBackends(mapOf(ProbeBackend.HEXAGON to BackendCapability(CapabilityStatus.PENDING)))
        ModelPrefsStore.applyDefaultModelIfNeeded(
            prefs, RuntimeBackend.CPU, CapabilityProbePolicy.temporaryFallback(failed, RuntimeBackend.CPU),
        ) { it.id == chosen }
        assertEquals(ModelInfo.defaultModelFor(RuntimeBackend.CPU).id,
            ModelPrefsStore.getSelectedModel(prefs, RuntimeBackend.CPU).id)
        assertEquals(chosen, prefs.getString(ModelPrefsStore.KEY_SELECTED_MODEL, null))
        assertEquals(chosen, ModelPrefsStore.getSelectedModel(prefs, RuntimeBackend.NPU_HEXAGON) { true }.id)
        val manualChoice = ModelInfo.defaultModelFor(RuntimeBackend.CPU).id
        assertFalse(ModelPrefsStore.confirmFallbackSelection(prefs, false, manualChoice))
        assertEquals(chosen, prefs.getString(ModelPrefsStore.KEY_SELECTED_MODEL, null))
        assertTrue(ModelPrefsStore.confirmFallbackSelection(prefs, true, manualChoice))
        assertFalse(ModelPrefsStore.confirmFallbackSelection(prefs, true, manualChoice))
        assertEquals(manualChoice, ModelPrefsStore.getSelectedModel(prefs, RuntimeBackend.NPU_HEXAGON) { true }.id)

        // An actual architecture below the supported floor can still migrate the old selection.
        val unsupported = failed.withBackends(mapOf(ProbeBackend.HEXAGON to BackendCapability(
            status = CapabilityStatus.UNSUPPORTED, rawArch = 68, reasonCode = "raw_arch_below_supported_floor",
        )))
        ModelPrefsStore.setSelectedModel(prefs, chosen)
        ModelPrefsStore.applyDefaultModelIfNeeded(
            prefs, RuntimeBackend.CPU, CapabilityProbePolicy.temporaryFallback(unsupported, RuntimeBackend.CPU),
        ) { it.id == chosen }
        assertEquals(manualChoice, prefs.getString(ModelPrefsStore.KEY_SELECTED_MODEL, null))
    }

    @Test
    fun prefsPreserveInstalledRetiredSelectionAndFallbackWhenDeleted() {
        val prefs = FakeSharedPreferences()
        ModelPrefsStore.setSelectedModel(prefs, "qwen4-35b-a3b-q4k")

        // Installed on disk -> selection stays on retired Q4_K.
        val installed = ModelPrefsStore.getSelectedModel(
            preferences = prefs,
            activeBackend = RuntimeBackend.NPU_HEXAGON,
            hasLocalFilesCheck = { it.id == "qwen4-35b-a3b-q4k" }
        )
        assertEquals("qwen4-35b-a3b-q4k", installed.id)

        // applyDefaultModelIfNeeded preserves complete retired model.
        ModelPrefsStore.applyDefaultModelIfNeeded(
            preferences = prefs,
            activeBackend = RuntimeBackend.NPU_HEXAGON,
            modelsExistCheck = { it.id == "qwen4-35b-a3b-q4k" }
        )
        assertEquals("qwen4-35b-a3b-q4k", prefs.getString(ModelPrefsStore.KEY_SELECTED_MODEL, null))

        // Deleted from disk -> falls back cleanly to default Pure-NPU IQ2.
        val fallback = ModelPrefsStore.getSelectedModel(
            preferences = prefs,
            activeBackend = RuntimeBackend.NPU_HEXAGON,
            hasLocalFilesCheck = { false }
        )
        assertEquals("qwen4-35b-a3b-iq2-nl-g16", fallback.id)

        // applyDefaultModelIfNeeded rolls incomplete/missing retired selection forward to default.
        ModelPrefsStore.applyDefaultModelIfNeeded(
            preferences = prefs,
            activeBackend = RuntimeBackend.NPU_HEXAGON,
            modelsExistCheck = { false }
        )
        assertEquals("qwen4-35b-a3b-iq2-nl-g16", prefs.getString(ModelPrefsStore.KEY_SELECTED_MODEL, null))

        // Existing upgraders who installed legacy qwen4-35b-a3b-q2k or qwen4-35b-a3b-q40 keep their selection.
        for (legacyId in listOf("qwen4-35b-a3b-q2k", "qwen4-35b-a3b", "qwen4-35b-a3b-q40", "qwen4-35b-a3b-gsq-rco-q3k")) {
            val legacyPrefs = FakeSharedPreferences()
            ModelPrefsStore.setSelectedModel(legacyPrefs, legacyId)
            assertEquals(
                legacyId,
                ModelPrefsStore.getSelectedModel(legacyPrefs, RuntimeBackend.NPU_HEXAGON) { it.id == legacyId }.id
            )
            ModelPrefsStore.applyDefaultModelIfNeeded(legacyPrefs, RuntimeBackend.NPU_HEXAGON) { it.id == legacyId }
            assertEquals(legacyId, legacyPrefs.getString(ModelPrefsStore.KEY_SELECTED_MODEL, null))
        }
    }

    @Test
    fun firstLaunchManualFallbackSurvivesRecoveryAfterInstall() {
        val prefs = FakeSharedPreferences()
        val fallback = ModelPrefsStore.getSelectedModel(prefs, RuntimeBackend.CPU)
        ModelPrefsStore.applyDefaultModelIfNeeded(prefs, RuntimeBackend.CPU, temporaryFallback = true) { false }
        assertNull(prefs.getString(ModelPrefsStore.KEY_SELECTED_MODEL, null))
        assertTrue(ModelPrefsStore.confirmFallbackSelection(prefs, true, fallback.id))
        ModelPrefsStore.applyDefaultModelIfNeeded(prefs, RuntimeBackend.NPU_HEXAGON) { it.id == fallback.id }
        assertEquals(fallback.id, ModelPrefsStore.getSelectedModel(prefs, RuntimeBackend.NPU_HEXAGON).id)
    }

    @Test
    fun transientBackendDoesNotOfferInstalledRetiredModelsForCleanup() {
        val root = tempFolder.newFolder("temporarily-on-gpu")
        val retired = "qwen4-35b-a3b-q4k"
        val weights = File(root, "$retired/models/qwen4-les-hexagon.gguf").apply {
            parentFile!!.mkdirs()
            writeBytes(ByteArray(123))
        }
        val orphan = File(root, "removed-model/file.gguf").apply {
            parentFile!!.mkdirs()
            writeBytes(ByteArray(456))
        }
        val active = RuntimeBackend.GPU_VULKAN
        assertNull(CapabilityProbePolicy.orphanCleanupBackend(false, false, active))
        val cleanup = CapabilityProbePolicy.orphanCleanupBackend(true, true, active)
        val known = ModelInfo.knownStorageDirNames(cleanup)
        val listed = ModelStorage.findOrphanedModelDirs(root, known).map { it.dirName }
        val deleted = ModelStorage.deleteAllOrphanedModelDirs(root, known)
        assertTrue("temporary fallback removed installed HTP weights", weights.isFile)
        assertEquals(listOf("removed-model"), listed)
        assertEquals(1 to 456L, deleted)
        assertFalse(orphan.isFile)
        val recovered = CapabilityProbePolicy.orphanCleanupBackend(true, false, RuntimeBackend.NPU_HEXAGON)
        assertTrue(ModelStorage.findOrphanedModelDirs(root, ModelInfo.knownStorageDirNames(recovered)).isEmpty())
        val permanent = CapabilityProbePolicy.orphanCleanupBackend(true, false, active)
        assertEquals(listOf(retired), ModelStorage.findOrphanedModelDirs(
            root, ModelInfo.knownStorageDirNames(permanent),
        ).map { it.dirName })
    }

    @Test
    fun orphanScannerIgnoresKnownActiveReservedAndShownRetiredDirs() {
        val modelsRoot = tempFolder.newFolder("models")
        // Active Pure-NPU model
        File(modelsRoot, "qwen4-35b-a3b-iq4-nl/models/qwen4-les-hexagon.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(1000))
        }
        // Active standard variant dir
        File(modelsRoot, "qwen4-35b-a3b-iq2-nl-g16-std/Qwen4-35B-A3B-Q2_K.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(900))
        }
        // Retired standard variant dir (preserved for GPU/CPU upgraders)
        File(modelsRoot, "qwen4-35b-a3b-q2k-std/Qwen4-35B-A3B-Q2_K.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(850))
        }
        // Reserved shared accessory dir
        File(modelsRoot, "shared/tokenizer.json").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(500))
        }
        // Retired Q4_K dir (shown as retired card on NPU_HEXAGON -> must NOT be double-counted)
        File(modelsRoot, "qwen4-35b-a3b-q4k/models/qwen4-les-hexagon.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(2000))
        }
        // Genuine orphaned legacy dirs
        File(modelsRoot, "legacy-old-tier/weights.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(4096))
        }
        File(modelsRoot, "legacy-old-tier/experts/layer_000.bin").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(1024))
        }
        File(modelsRoot, "abandoned-v04/model.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(512))
        }

        val knownNpu = ModelInfo.knownStorageDirNames(RuntimeBackend.NPU_HEXAGON)
        val orphansNpu = ModelStorage.findOrphanedModelDirs(modelsRoot, knownNpu)
        assertEquals(2, orphansNpu.size)
        // Sorted by size descending
        assertEquals("legacy-old-tier", orphansNpu[0].dirName)
        assertEquals(5120L, orphansNpu[0].sizeBytes)
        assertEquals(2, orphansNpu[0].fileCount)
        assertEquals("abandoned-v04", orphansNpu[1].dirName)
        assertEquals(512L, orphansNpu[1].sizeBytes)
        assertEquals(1, orphansNpu[1].fileCount)

        // On GPU_VULKAN where NPU-only retired Q4_K cannot run and has no card, it IS reclaimable as orphan,
        // whereas retired q2k-std IS still recognized on GPU_VULKAN.
        val knownGpu = ModelInfo.knownStorageDirNames(RuntimeBackend.GPU_VULKAN)
        val orphansGpu = ModelStorage.findOrphanedModelDirs(modelsRoot, knownGpu)
        assertTrue(orphansGpu.any { it.dirName == "qwen4-35b-a3b-q4k" && it.sizeBytes == 2000L })
        assertFalse(orphansGpu.any { it.dirName == "qwen4-35b-a3b-q2k-std" })
    }

    @Test
    fun deleteOrphanedModelDirReclaimsSpaceAndBlocksUnsafeOrActiveDeletes() {
        val modelsRoot = tempFolder.newFolder("models")
        val outsideDir = tempFolder.newFolder("outside_secret")
        val outsideFile = File(outsideDir, "important.dat").apply { writeBytes(ByteArray(256)) }

        val known = ModelInfo.knownStorageDirNames(RuntimeBackend.NPU_HEXAGON)
        val activeModelFile = File(modelsRoot, "qwen4-35b-a3b-q40/weights.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(300))
        }
        val sharedFile = File(modelsRoot, "shared/tokenizer.json").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(200))
        }
        val orphanDir = File(modelsRoot, "old-removed-model")
        val orphanWeight = File(orphanDir, "weights.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(2048))
        }
        // Nested symlink inside orphan dir pointing outside: must be unlinked without touching outsideFile.
        val nestedSymlink = File(orphanDir, "escape_link")
        Files.createSymbolicLink(nestedSymlink.toPath(), outsideDir.toPath())

        // Top-level symlink inside models/ pointing outside: must be ignored & rejected.
        val topSymlink = File(modelsRoot, "symlink-orphan")
        Files.createSymbolicLink(topSymlink.toPath(), outsideDir.toPath())

        // Scanner ignores top-level symlink and doesn't count nested symlink target bytes.
        val scanned = ModelStorage.findOrphanedModelDirs(modelsRoot, known)
        assertEquals(1, scanned.size)
        assertEquals("old-removed-model", scanned[0].dirName)
        assertEquals(2048L, scanned[0].sizeBytes)

        // Blocked when download is active.
        assertEquals(
            -1L,
            ModelStorage.deleteOrphanedModelDir(modelsRoot, "old-removed-model", known, isDownloadActive = true)
        )
        assertTrue(orphanWeight.exists())

        // Rejects known active model, reserved dir, traversal names, and top-level symlink.
        assertEquals(-1L, ModelStorage.deleteOrphanedModelDir(modelsRoot, "qwen4-35b-a3b-q40", known))
        assertEquals(-1L, ModelStorage.deleteOrphanedModelDir(modelsRoot, "shared", known))
        assertEquals(-1L, ModelStorage.deleteOrphanedModelDir(modelsRoot, "..", known))
        assertEquals(-1L, ModelStorage.deleteOrphanedModelDir(modelsRoot, "../outside_secret", known))
        assertEquals(-1L, ModelStorage.deleteOrphanedModelDir(modelsRoot, "a/b", known))
        assertEquals(-1L, ModelStorage.deleteOrphanedModelDir(modelsRoot, "bad\u0000name", known))
        assertEquals(-1L, ModelStorage.deleteOrphanedModelDir(modelsRoot, "", known))
        assertEquals(-1L, ModelStorage.deleteOrphanedModelDir(modelsRoot, "symlink-orphan", known))
        assertTrue(activeModelFile.exists())
        assertTrue(sharedFile.exists())
        assertTrue(outsideFile.exists())

        // Succeeds on genuine orphan dir, reclaiming exact local bytes while keeping outsideFile untouched!
        val reclaimed = ModelStorage.deleteOrphanedModelDir(modelsRoot, "old-removed-model", known)
        assertEquals(2048L, reclaimed)
        assertFalse(orphanDir.exists())
        assertTrue(outsideFile.exists())
        assertEquals(256L, outsideFile.length())
    }

    @Test
    fun hasAnyLocalFilesIgnoresEscapingSymlink() {
        val modelsRoot = tempFolder.newFolder("models")
        val outsideDir = tempFolder.newFolder("outside")
        File(outsideDir, "secret.gguf").writeBytes(ByteArray(64))

        val q4kDir = File(modelsRoot, "qwen4-35b-a3b-q4k").apply { mkdirs() }
        val symlink = File(q4kDir, "escaped.gguf")
        Files.createSymbolicLink(symlink.toPath(), File(outsideDir, "secret.gguf").toPath())

        assertFalse(ModelStorage.hasAnyLocalFiles(q4kDir))
    }

    @Test
    fun localFilesPresenceCacheUpdatesOnMarkInvalidateAndOrphanDelete() {
        ModelStorage.clearLocalFilesPresenceCache()
        assertNull(ModelStorage.cachedHasAnyLocalFiles("qwen4-35b-a3b-q4k"))

        ModelStorage.markLocalFilesPresence("qwen4-35b-a3b-q4k", true)
        assertEquals(true, ModelStorage.cachedHasAnyLocalFiles("qwen4-35b-a3b-q4k"))

        val modelsRoot = tempFolder.newFolder("models")
        File(modelsRoot, "qwen4-35b-a3b-q4k/weights.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(128))
        }
        val knownGpu = ModelInfo.knownStorageDirNames(RuntimeBackend.GPU_VULKAN)
        val reclaimed = ModelStorage.deleteOrphanedModelDir(modelsRoot, "qwen4-35b-a3b-q4k", knownGpu)
        assertEquals(128L, reclaimed)
        assertEquals(false, ModelStorage.cachedHasAnyLocalFiles("qwen4-35b-a3b-q4k"))

        ModelStorage.invalidateLocalFilesPresence("qwen4-35b-a3b-q4k")
        assertNull(ModelStorage.cachedHasAnyLocalFiles("qwen4-35b-a3b-q4k"))
    }

    @Test
    fun deleteAllOrphanedModelDirsStopsMidLoopWhenDownloadBecomesActive() {
        val modelsRoot = tempFolder.newFolder("models")
        val firstDir = File(modelsRoot, "orphan-big")
        File(firstDir, "a.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(4096))
        }
        val secondDir = File(modelsRoot, "orphan-small")
        File(secondDir, "b.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(512))
        }

        val known = ModelInfo.knownStorageDirNames(RuntimeBackend.NPU_HEXAGON)
        var checks = 0
        // Checks 1 (pre-loop) and 2 (before first dir) return false; check 3 (before second dir) returns true.
        val (deletedDirs, reclaimedBytes) = ModelStorage.deleteAllOrphanedModelDirs(
            modelsRoot = modelsRoot,
            knownDirNames = known,
            isDownloadActiveProvider = {
                checks++
                checks >= 3
            }
        )
        assertEquals(1, deletedDirs)
        assertEquals(4096L, reclaimedBytes)
        assertFalse(firstDir.exists())
        assertTrue(secondDir.exists())
    }
}
