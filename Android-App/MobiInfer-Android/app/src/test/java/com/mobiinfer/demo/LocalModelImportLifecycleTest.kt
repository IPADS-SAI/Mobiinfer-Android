package com.mobiinfer.demo

import java.io.File
import java.nio.file.Files
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class LocalModelImportLifecycleTest {
    @get:Rule val temp = TemporaryFolder()

    private fun importBundle(root: File, prefix: String = ""): File {
        val main = GgufBuilder().addString("general.architecture", "qwen35moe").build("weight")
        val manifest = """{"entries":[{"tensor_family":"ffn_gate_exps","repacked_file":"layer_000.bin"}]}"""
        val entries = listOf(
            "${prefix}models/qwen35-les-hexagon.gguf" to main,
            "${prefix}experts/manifest.json" to manifest.toByteArray(),
            "${prefix}experts/layer_000.bin" to byteArrayOf(1, 2, 3, 4),
        ).map { (path, bytes) -> LocalModelImport.Entry(path, bytes.size.toLong()) { bytes.inputStream() } }
        return LocalModelImport.copy(root, LocalModelImport.Plan("bundle", entries), {}, {}, { Long.MAX_VALUE })
    }

    @Test
    fun copiedMoeBundleCanBeDeletedAfterNativeRuntimeCreatesItsLog() {
        val root = temp.newFolder("imports")
        val installed = importBundle(root)
        val model = ScannedModelRegistry.scanRoot(root).single()
        assertEquals("experts", model.expertsDirectory)
        assertTrue(ModelStorage.localModelsExistInRoot(root, model))

        // MoeRuntime::start opens this beside the main GGUF before loading weights.
        File(installed, "models/runtime.log").writeText("model load\n")
        assertTrue(
            "An app-created runtime log must not prevent deleting the imported weights",
            LocalModelImport.removeCopy(root, model),
        )
        assertFalse(installed.exists())
        assertTrue(ScannedModelRegistry.scanRoot(root).isEmpty())
    }

    @Test
    fun nestedBundleCanBeDeletedWithRuntimeAndCompletedTurnLogs() {
        val root = temp.newFolder("imports")
        val installed = importBundle(root, "bundle/")
        val sibling = importBundle(root)
        File(installed, "bundle/models/runtime.log").writeText("")
        File(installed, "bundle/models/benchmark.jsonl").writeText("{}\n")
        val model = ScannedModelRegistry.scanRoot(root).single { it.localRelativePath!!.startsWith(installed.name) }

        assertTrue(LocalModelImport.removeCopy(root, model))
        assertFalse(installed.exists())
        assertTrue(sibling.isDirectory)
        assertEquals(1, ScannedModelRegistry.scanRoot(root).size)
    }

    @Test
    fun copiedMoeBundleCanBeDeletedWithHotExpertPrewarmAndAtomicTempFiles() {
        val root = temp.newFolder("imports")
        val installed = importBundle(root)
        val model = ScannedModelRegistry.scanRoot(root).single()

        // After >=16 tokens, MoeRuntime persists per-layer hot-expert history via atomic rename.
        File(installed, "models/runtime.log").writeText("model load\n")
        File(installed, "models/benchmark.jsonl").writeText("{}\n")
        File(installed, "models/qwen35-les-hexagon.moe_hot_experts.v1.prewarm")
            .writeText("# mobiinfer-moe-hot v1 n_layer=1 n_expert=8\n0 1 2\n")
        File(installed, "models/moe_hot_experts.v1.prewarm")
            .writeText("# mobiinfer-moe-hot v1 n_layer=1 n_expert=8\n0 1\n")
        File(installed, "models/qwen35-les-hexagon.moe_hot_experts.v1.prewarm.tmp.1234.1")
            .writeText("# interrupted atomic save\n")
        File(installed, "models/moe_hot_experts.v1.prewarm.tmp.1234.2")
            .writeText("# interrupted fallback save\n")

        assertTrue(
            "App-created hot-expert prewarm files and atomic temps must not block deletion",
            LocalModelImport.removeCopy(root, model),
        )
        assertFalse(installed.exists())
        assertTrue(ScannedModelRegistry.scanRoot(root).isEmpty())
    }

    @Test
    fun similarlyNamedUnownedFilesOutsideTheMainDirectoryStillPreventDeletion() {
        val root = temp.newFolder("imports")
        val installed = importBundle(root)
        val model = ScannedModelRegistry.scanRoot(root).single()
        File(installed, "runtime.log").writeText("keep")
        File(installed, "models/runtime.log").writeText("native log")

        assertFalse(LocalModelImport.removeCopy(root, model))
        assertEquals("keep", File(installed, "runtime.log").readText())
        assertTrue(File(installed, "experts/layer_000.bin").isFile)
    }

    @Test
    fun unknownUserFilesAndMismatchedPrewarmFilesInRuntimeDirStillPreventDeletion() {
        val root = temp.newFolder("imports")
        val cases = listOf(
            "models/notes.txt",
            "models/other-model.moe_hot_experts.v1.prewarm",
            "models/qwen35-les-hexagon.moe_hot_experts.v1.prewarm.tmp.bad.1",
            "models/qwen35-les-hexagon.moe_hot_experts.v1.prewarm.bak",
            "qwen35-les-hexagon.moe_hot_experts.v1.prewarm",
        )
        for (unexpected in cases) {
            val installed = importBundle(root)
            val model = ScannedModelRegistry.scanRoot(root).single { it.localRelativePath!!.startsWith(installed.name) }
            val extra = File(installed, unexpected).apply { writeText("keep") }

            assertFalse("Unexpected file $unexpected must block deletion", LocalModelImport.removeCopy(root, model))
            assertEquals("keep", extra.readText())
            assertTrue(File(installed, "experts/layer_000.bin").isFile)

            assertTrue(extra.delete())
            assertTrue(LocalModelImport.removeCopy(root, model))
        }
    }

    @Test
    fun runtimeOutputSymlinksDoNotAuthorizeRemoval() {
        val root = temp.newFolder("imports")
        val symlinkNames = listOf(
            "models/runtime.log",
            "models/qwen35-les-hexagon.moe_hot_experts.v1.prewarm",
            "models/moe_hot_experts.v1.prewarm",
            "models/qwen35-les-hexagon.moe_hot_experts.v1.prewarm.tmp.1234.1",
        )
        val outside = temp.newFile("personal.txt").apply { writeText("keep") }
        for (linkRel in symlinkNames) {
            val installed = importBundle(root)
            val model = ScannedModelRegistry.scanRoot(root).single { it.localRelativePath!!.startsWith(installed.name) }
            val link = File(installed, linkRel)
            Files.createSymbolicLink(link.toPath(), outside.toPath())

            assertFalse("Symlink $linkRel must never authorize deletion", LocalModelImport.removeCopy(root, model))
            assertEquals("keep", outside.readText())
            assertTrue(installed.isDirectory)

            assertTrue(Files.deleteIfExists(link.toPath()))
            assertTrue(LocalModelImport.removeCopy(root, model))
        }
    }
}
