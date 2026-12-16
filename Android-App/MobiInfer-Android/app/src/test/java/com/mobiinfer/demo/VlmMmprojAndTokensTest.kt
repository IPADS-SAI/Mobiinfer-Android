package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class VlmMmprojAndTokensTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun qwen4CatalogEntriesConfigureDynamicVisionTokenRangeWithoutCatalogMmprojUrl() {
        val qwen4Ids = listOf("qwen4-35b-a3b-q2k", "qwen4-35b-a3b", "qwen4-35b-a3b-q40")
        for (id in qwen4Ids) {
            val info = ModelInfo.AVAILABLE_MODELS.first { it.id == id }
            assertEquals("$id imageMinTokens", 64, info.imageMinTokens)
            assertEquals("$id imageMaxTokens", 1024, info.imageMaxTokens)
            assertEquals("$id defaultImageScaleFactor", 1.0f, info.defaultImageScaleFactor, 1e-6f)
            assertNull("$id must not mutate catalog mmprojFileName", info.mmprojFileName)
            assertTrue("$id catalog entry remains text-only by default", info.isTextOnly)
        }
    }

    @Test
    fun findSideloadedMmprojDetectsModelsSubdirAndPrefersPad4320() {
        val root = tempFolder.newFolder("qwen4")
        val modelsDir = File(root, "models").apply { mkdirs() }
        // Main GGUF and draft must never be mistaken for an mmproj.
        File(modelsDir, "qwen4-les-hexagon.gguf").writeBytes(byteArrayOf(1, 2, 3))
        File(modelsDir, "Qwen4-35B-A3B-Dflash2-Q4_0.gguf").writeBytes(byteArrayOf(1, 2, 3))

        assertNull(ModelStorage.findSideloadedMmproj(root, "models/qwen4-les-hexagon.gguf"))

        val unpadded = File(modelsDir, "mmproj-Qwen4-35B-A3B-Q8_0.gguf").apply {
            writeBytes(byteArrayOf(1, 2, 3, 4))
        }
        assertEquals(
            unpadded.canonicalPath,
            ModelStorage.findSideloadedMmproj(root, "models/qwen4-les-hexagon.gguf")?.canonicalPath
        )

        val padded = File(root, "mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf").apply {
            writeBytes(byteArrayOf(1, 2, 3, 4, 5))
        }
        assertEquals(
            "pad4320 HTP projector must be preferred over unpadded mmproj",
            padded.canonicalPath,
            ModelStorage.findSideloadedMmproj(root, "models/qwen4-les-hexagon.gguf")?.canonicalPath
        )
    }

    @Test
    fun findSideloadedMmprojIgnoresPartialAndEmptyFiles() {
        val root = tempFolder.newFolder("qwen4-partial")
        val modelsDir = File(root, "models").apply { mkdirs() }

        // 0-byte placeholder file must be ignored.
        File(modelsDir, "mmproj-empty.gguf").createNewFile()

        // In-progress download with companion .part must be ignored.
        val partial = File(modelsDir, "mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf").apply {
            writeBytes(byteArrayOf(1, 2, 3))
        }
        File(partial.path + ".part").writeBytes(byteArrayOf(9))

        assertNull(ModelStorage.findSideloadedMmproj(root, "models/qwen4-les-hexagon.gguf"))

        // Once the .part marker is removed, detection succeeds immediately.
        File(partial.path + ".part").delete()
        assertEquals(
            partial.canonicalPath,
            ModelStorage.findSideloadedMmproj(root, "models/qwen4-les-hexagon.gguf")?.canonicalPath
        )
    }
}
