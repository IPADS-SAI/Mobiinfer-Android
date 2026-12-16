package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.file.Files

class MoePackageVerifyTest {
    @get:Rule
    val bundleDir = TemporaryFolder()

    @Test
    fun interleavedLayersDeduplicateAndDetectMissingShard() {
        val entries = listOf(
            "ffn_gate_exps" to "expert2.bin",
            "ffn_up_exps" to "expert2.bin",
            "ffn_down_exps" to "shards/custom-four.weights",
            "ffn_gate_up_exps" to "expert6.bin",
            "ffn_norm" to "../ignored.bin",
        )
        val paths = requireNotNull(MoePackageVerify.extractExpertShardPaths("experts", entries))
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
            bundleDir.root.resolve(path).apply {
                parentFile?.mkdirs()
                writeText("verified payload")
            }
        }
        assertNull(MoePackageVerify.findMissingPackageFile(bundleDir.root, paths))

        val missing = bundleDir.root.resolve("experts/shards/custom-four.weights")
        assertTrue(missing.delete())
        assertEquals(
            missing.canonicalFile,
            MoePackageVerify.findMissingPackageFile(bundleDir.root, paths),
        )
    }

    @Test
    fun shardPathValidationRejectsTraversalBackslashEmptyAndDotSegments() {
        val unsafe = listOf(
            "",
            "../outside.bin",
            "/etc/passwd",
            "a\\b.bin",
            "..\\..\\etc\\passwd",
            "a//b.bin",
            "shards/",
            "./layer_000.bin",
            "a/./b.bin",
            "layer_000.bin\u0000x",
        )
        for (bad in unsafe) {
            assertNull("expected rejection for '$bad'", MoePackageVerify.validShardPath(bad))
            assertNull(
                "expected extractExpertShardPaths rejection for '$bad'",
                MoePackageVerify.extractExpertShardPaths("experts", listOf("ffn_gate_exps" to bad)),
            )
        }
        assertNull(MoePackageVerify.extractExpertShardPaths("experts", emptyList()))
        assertNull(MoePackageVerify.extractExpertShardPaths("../experts", listOf("ffn_gate_exps" to "layer_000.bin")))
    }

    @Test
    fun emptyFileDirectoryAndSymlinkEscapeAreRejected() {
        val path = "experts/shared.bin"
        val file = bundleDir.root.resolve(path).apply {
            parentFile?.mkdirs()
            writeText("")
        }
        assertEquals(file.canonicalFile, MoePackageVerify.findMissingPackageFile(bundleDir.root, listOf(path)))

        assertTrue(file.delete())
        assertTrue(file.mkdir())
        assertEquals(file.canonicalFile, MoePackageVerify.findMissingPackageFile(bundleDir.root, listOf(path)))

        // Symlink pointing outside modelRoot into a sibling directory with matching
        // string prefix ("<root>_outside") must be rejected by Path.startsWith().
        assertTrue(file.delete())
        val outsideDir = File(bundleDir.root.parentFile, bundleDir.root.name + "_outside").apply { mkdirs() }
        try {
            val outsideFile = File(outsideDir, "secret.bin").apply { writeText("outside") }
            Files.createSymbolicLink(file.toPath(), outsideFile.toPath())
            assertNull(MoePackageVerify.resolveContainedChild(bundleDir.root, path))
            assertNotNull(MoePackageVerify.findMissingPackageFile(bundleDir.root, listOf(path)))
        } finally {
            outsideDir.deleteRecursively()
        }
    }

    @Test
    fun packageRevisionSortsDeduplicatesAndRejectsConflicts() {
        val entries = listOf(
            "1".repeat(64) to "./models/main.gguf",
            "A".repeat(64) to "experts/layer_000.bin",
            "a".repeat(64) to "experts/layer_000.bin",
        )
        assertEquals(
            "fa1e7d24c66c2d2814722d8ce45a93fdb15e17a0ffd4c8ec2cf143563b5982d0",
            MoePackageVerify.computePackageRevision(entries),
        )
        assertNull(MoePackageVerify.computePackageRevision(emptyList()))
        assertNull(MoePackageVerify.computePackageRevision(entries + ("b".repeat(64) to "experts/layer_000.bin")))
        assertNull(MoePackageVerify.computePackageRevision(listOf("z".repeat(64) to "models/main.gguf")))
        assertNull(MoePackageVerify.computePackageRevision(listOf("a".repeat(64) to "../main.gguf")))
        assertNull(MoePackageVerify.computePackageRevision(listOf("a".repeat(64) to "models\\main.gguf")))
    }

    @Test
    fun ramTierRoundsUpSafely() {
        assertEquals(0, MoePackageVerify.ramTierGib(0L))
        assertEquals(0, MoePackageVerify.ramTierGib(-1L))
        assertEquals(1, MoePackageVerify.ramTierGib(1L))
        assertEquals(16, MoePackageVerify.ramTierGib(16L * (1L shl 30)))
        assertEquals(16, MoePackageVerify.ramTierGib(15L * (1L shl 30) + 1L))
    }
}
