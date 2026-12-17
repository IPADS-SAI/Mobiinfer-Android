package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class MoeProfileTest {
    @get:Rule val bundleDir = TemporaryFolder()

    private val model = ModelInfo(
        id = "manifest-pack",
        displayName = "Manifest pack",
        descriptionResName = "unused",
        ggufFileName = "models/main.gguf",
        expertsDirectory = "experts",
        bundleManifestFile = "SHA256SUMS",
        draftFileName = "models/draft.gguf",
        quant = "Q2_K",
    )

    @Test
    fun interleavedLayersUseManifestFilesAndDetectTrulyMissingShard() {
        val entries = listOf(
            "ffn_gate_exps" to "expert2.bin",
            "ffn_up_exps" to "expert2.bin",
            "ffn_down_exps" to "shards/custom-four.weights",
            "ffn_gate_up_exps" to "expert6.bin",
        )
        val paths = requireNotNull(MoeProfile.expertPaths(model, entries))
        assertEquals(
            listOf(
                "experts/manifest.json",
                "experts/expert2.bin",
                "experts/shards/custom-four.weights",
                "experts/expert6.bin",
            ),
            paths,
        )
        for (path in paths) {
            bundleDir.root.resolve(path).apply { parentFile?.mkdirs(); writeText("verified payload") }
        }
        assertNull(MoeProfile.missingFile(bundleDir.root, paths))
        val missing = bundleDir.root.resolve("experts/shards/custom-four.weights")
        assertTrue(missing.delete())
        assertEquals(missing.canonicalFile, MoeProfile.missingFile(bundleDir.root, paths))
    }

    @Test
    fun existingSequentialPacksDoNotDependOnLayerCountMetadata() {
        for (count in listOf(3, 40, 41, 48)) {
            val entries = (0 until count).map { "ffn_gate_exps" to "layer_%03d.bin".format(it) }
            val paths = requireNotNull(MoeProfile.expertPaths(model, entries))
            assertEquals(count + 1, paths.size)
            assertEquals("experts/layer_%03d.bin".format(count - 1), paths.last())
        }
    }

    @Test
    fun expertPathsRejectMalformedAndEscapingReferences() {
        assertNull(MoeProfile.expertPaths(model, emptyList()))
        assertNull(MoeProfile.expertPaths(model, listOf("ffn_gate_exps" to "../outside.bin")))
        assertNull(MoeProfile.expertPaths(model, listOf("ffn_gate_exps" to "/absolute.bin")))
        assertNull(MoeProfile.expertPaths(model, listOf("ffn_gate_exps" to "")))
        assertNull(MoeProfile.expertPaths(model, listOf("ffn_gate_exps" to "a\\b.bin")))
        assertEquals(
            listOf("experts/manifest.json", "experts/shared.bin"),
            MoeProfile.expertPaths(
                model,
                listOf(
                    "ffn_gate_exps" to "./shared.bin",
                    "ffn_down_exps" to "shared.bin",
                    "ffn_up" to "ignored.bin",
                ),
            ),
        )
    }

    @Test
    fun emptyShardAndDirectoryAreIncomplete() {
        val path = "experts/shared.bin"
        val file = bundleDir.root.resolve(path).apply { parentFile?.mkdirs(); writeText("") }
        assertEquals(file.canonicalFile, MoeProfile.missingFile(bundleDir.root, listOf(path)))
        assertTrue(file.delete())
        assertTrue(file.mkdir())
        assertEquals(file.canonicalFile, MoeProfile.missingFile(bundleDir.root, listOf(path)))
    }

    @Test
    fun revisionSortsPathsAndDeduplicates() {
        val entries = listOf(
            "1".repeat(64) to "models/main.gguf",
            "a".repeat(64) to "experts/layer_000.bin",
            "a".repeat(64) to "experts/layer_000.bin",
        )
        assertEquals(
            "fa1e7d24c66c2d2814722d8ce45a93fdb15e17a0ffd4c8ec2cf143563b5982d0",
            MoeProfile.revision(entries),
        )
        assertNull(MoeProfile.revision(entries + ("b".repeat(64) to "experts/layer_000.bin")))
        assertNull(MoeProfile.revision(listOf("z".repeat(64) to "models/main.gguf")))
        assertNull(MoeProfile.revision(listOf("a".repeat(64) to "../main.gguf")))
    }

    @Test
    fun ramTierRoundsUpAndPathsNormalize() {
        assertEquals(16, MoeProfile.ramTierGib(15L * (1L shl 30) + 1L))
        assertEquals(0, MoeProfile.ramTierGib(0L))
        assertEquals("models/main.gguf", MoeProfile.normalizeRelativePath("./models\\main.gguf"))
        assertNull(MoeProfile.normalizeRelativePath("/models/main.gguf"))
        assertNull(MoeProfile.normalizeRelativePath("models/../main.gguf"))
    }

    @Test
    fun everyExternalExpertBundleDeclaresNonBlankQuant() {
        val moeBundles = ModelInfo.ALL_KNOWN_MODELS.filter {
            it.expertsDirectory != null && it.bundleManifestFile != null
        }
        assertFalse(moeBundles.isEmpty())
        for (bundle in moeBundles) {
            assertTrue("${bundle.id} must declare non-blank quant", bundle.quant.isNotBlank())
        }
    }
}
