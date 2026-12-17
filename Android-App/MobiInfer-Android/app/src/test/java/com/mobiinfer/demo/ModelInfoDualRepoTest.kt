package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ModelInfoDualRepoTest {
    @get:Rule val bundleDir = TemporaryFolder()

    @Test
    fun existingSageAndQwen35BundlesCanLoadBeforeDraftUpgrade() {
        val root = bundleDir.root
        val legacyDraft = root.resolve("models/Qwen3.5-35B-A3B-DFlash-Q8_0.gguf")
        legacyDraft.parentFile?.mkdirs()
        legacyDraft.writeText("legacy draft")
        for (id in listOf("sage-a1.5", "qwen35-35b-a3b", "qwen35-35b-a3b-q2k", "qwen35-35b-a3b-q3km", "qwen4-35b-a3b", "qwen4-35b-a3b-q40")) {
            val model = requireNotNull(ModelInfo.findModelFor(id, RuntimeBackend.NPU_HEXAGON))
            assertFalse(root.resolve(requireNotNull(model.draftFileName)).exists())
            assertNull(model.missingRequiredDraftFile(root))
        }

        val qwen4 = ModelInfo.defaultModelFor(RuntimeBackend.NPU_HEXAGON)
        assertEquals(root.resolve(requireNotNull(qwen4.draftFileName)), qwen4.missingRequiredDraftFile(root))
    }

    @Test
    fun hexagonNpuKeepsTiledReposAndDefaultModel() {
        val def = ModelInfo.defaultModelFor(RuntimeBackend.NPU_HEXAGON)
        assertEquals("qwen4-35b-a3b-q2k", def.id)
        assertEquals("fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q2k", def.msRepo)
        assertEquals("experts-htp-tiled", def.expertsDirectory)
        assertEquals("qwen4-35b-a3b-q2k", def.effectiveDirName)
        assertNotNull(def.bundleManifestFile)
        assertNotNull(def.draftFileName)
        assertEquals("ba43e1c6c960162b23119a2f2d05908bac73a9893eaf15af233469685d2a7fe3", def.draftSha256)
        assertEquals("models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf", def.mmprojFileName)
        assertEquals("9fefdcf7665ecb98cb390596b375f3f4ecd32a2da25eabaa3aad08a261ecc50e", def.mmprojSha256)
        assertTrue(def.mmprojOptionalForInference)
        assertEquals(25_504_863_028L, def.totalBytes)

        val q3k = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b", RuntimeBackend.NPU_HEXAGON))
        assertEquals("fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q3k-compact", q3k.msRepo)
        assertEquals("models/Qwen4-35B-A3B-Dflash2-Q4_0.gguf", q3k.draftFileName)
        assertEquals("ba43e1c6c960162b23119a2f2d05908bac73a9893eaf15af233469685d2a7fe3", q3k.draftSha256)
        assertTrue(q3k.draftOptionalForInference)
        assertEquals("models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf", q3k.mmprojFileName)
        assertEquals("9fefdcf7665ecb98cb390596b375f3f4ecd32a2da25eabaa3aad08a261ecc50e", q3k.mmprojSha256)
        assertTrue(q3k.mmprojOptionalForInference)
        assertEquals(28_936_224_386L, q3k.totalBytes)
        assertEquals("2e1c1fdb8d4669b89460f1fede0e4452d573143ac3cad8787d589a41f522dffc", q3k.expertsManifestSha256)

        val q40 = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-q40", RuntimeBackend.NPU_HEXAGON))
        assertEquals("Qwen4-35B-A3B (Q4_0, NPU)", q40.displayName)
        assertEquals("model_desc_qwen4_q40", q40.descriptionResName)
        assertEquals("models/qwen4-les-hexagon.gguf", q40.ggufFileName)
        assertEquals("fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q4_0", q40.msRepo)
        assertEquals("SHA256SUMS", q40.bundleManifestFile)
        assertEquals("models/Qwen4-35B-A3B-Dflash2-Q4_0.gguf", q40.draftFileName)
        assertEquals("ba43e1c6c960162b23119a2f2d05908bac73a9893eaf15af233469685d2a7fe3", q40.draftSha256)
        assertTrue(q40.draftOptionalForInference)
        assertEquals(33_245_277_855L, q40.totalBytes)
        assertEquals("experts-htp-tiled", q40.expertsDirectory)
        assertEquals(40, q40.expertsLayerCount)
        assertEquals("47746d3dfb6cf06179ffa17b0ab7e513164d628fa35c6396ade571c8780ee937", q40.expertsManifestSha256)
        assertEquals("qwen4-35b-a3b-q40", q40.effectiveDirName)
        assertEquals("models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf", q40.mmprojFileName)
        assertEquals("9fefdcf7665ecb98cb390596b375f3f4ecd32a2da25eabaa3aad08a261ecc50e", q40.mmprojSha256)
        assertTrue(q40.mmprojOptionalForInference)
        assertFalse(q40.isTextOnly)
        assertTrue(q40.isHybridGdn)
        assertTrue(q40.supportsUltraLongContext)
        assertTrue(q40.supportsThinking)

        // Retired Q4_K tier (replaced by Q4_0) returns null so upgrading users fall back to default.
        assertNull(ModelInfo.findModelFor("qwen4-35b-a3b-q4k", RuntimeBackend.NPU_HEXAGON))

        val npuIds = ModelInfo.availableModelsFor(RuntimeBackend.NPU_HEXAGON).map { it.id }
        assertEquals(listOf("qwen4-35b-a3b-q2k", "qwen4-35b-a3b", "qwen4-35b-a3b-q40"), npuIds.take(3))
    }

    @Test
    fun vulkanGpuSwitchesMoeModelsToStandardUntiledRepos() {
        val vkModels = ModelInfo.availableModelsFor(RuntimeBackend.GPU_VULKAN)
        assertFalse(vkModels.any { it.expertsDirectory != null })
        assertFalse(vkModels.any { it.isImage })
        assertEquals("qwen3-vl-4b-instruct", ModelInfo.defaultModelFor(RuntimeBackend.GPU_VULKAN).id)

        val q4 = ModelInfo.findModelFor("qwen4-35b-a3b-q2k", RuntimeBackend.GPU_VULKAN)
        assertNotNull(q4)
        assertEquals("fengerhu1/Qwen4-35B-A3B-gguf-q2k", q4!!.msRepo)
        assertEquals("Qwen4-35B-A3B-Q2_K.gguf", q4.ggufFileName)
        assertEquals("fbdb0e4170eaae36177d1a0267c01c13", q4.ggufMd5)
        assertEquals("qwen4-35b-a3b-q2k-std", q4.effectiveDirName)
        assertEquals("model_desc_qwen4_q2k_std", q4.descriptionResName)
        assertNull(q4.expertsDirectory)
        assertNull(q4.bundleManifestFile)
        assertNull(q4.draftFileName)
        assertNull(q4.mmprojFileName)
        assertNull(q4.mmprojSha256)
        assertFalse(q4.mmprojOptionalForInference)
        assertTrue(q4.displayName.contains("GPU"))

        val q35 = ModelInfo.findModelFor("qwen35-35b-a3b-q2k", RuntimeBackend.GPU_VULKAN)
        assertNotNull(q35)
        assertEquals("fengerhu1/Qwen3.5-35B-A3B-gguf-q2k", q35!!.msRepo)
        assertEquals("Qwen3.5-35B-A3B-Q2_K.gguf", q35.ggufFileName)
        assertEquals("8b1a05e45e893cd88d66dc43b85fe298", q35.ggufMd5)
        assertEquals("qwen35-35b-a3b-q2k-std", q35.effectiveDirName)
        assertEquals("model_desc_qwen35_35b_q2k_std", q35.descriptionResName)
        assertNull(q35.expertsDirectory)
    }

    @Test
    fun cpuFallbackLabelsModelsAndHidesNpuOnlyBundles() {
        val def = ModelInfo.defaultModelFor(RuntimeBackend.CPU)
        assertEquals("qwen3-vl-4b-instruct", def.id)
        assertTrue(def.displayName.contains("CPU"))
        assertEquals("Qwen/Qwen3-VL-4B-Instruct-GGUF", def.msRepo)

        val models = ModelInfo.availableModelsFor(RuntimeBackend.CPU)
        assertTrue(models.any { it.id == "qwen4-35b-a3b-q2k" })
        assertTrue(models.any { it.id == "qwen35-35b-a3b-q2k" })
        assertTrue(models.any { it.id == "qwen3-vl-4b-instruct" })
        assertFalse(models.any { it.expertsDirectory != null })
        assertFalse(models.any { it.isImage })
        assertNull(ModelInfo.findModelFor("qwen4-35b-a3b-q40", RuntimeBackend.GPU_VULKAN))
        assertNull(ModelInfo.findModelFor("qwen4-35b-a3b-q4k", RuntimeBackend.GPU_VULKAN))
        assertNull(ModelInfo.findModelFor("sage-a1.5", RuntimeBackend.CPU))
        assertNull(ModelInfo.findModelFor("qwen4-35b-a3b-q40", RuntimeBackend.CPU))
        assertNull(ModelInfo.findModelFor("qwen4-35b-a3b-q4k", RuntimeBackend.CPU))
    }

    @Test
    fun backendCodeParsingHandlesAllCases() {
        assertEquals(RuntimeBackend.NPU_HEXAGON, RuntimeBackend.fromNativeCode("NPU_HEXAGON"))
        assertEquals(RuntimeBackend.GPU_VULKAN, RuntimeBackend.fromNativeCode("GPU_VULKAN"))
        assertEquals(RuntimeBackend.CPU, RuntimeBackend.fromNativeCode("CPU"))
        assertEquals(RuntimeBackend.CPU, RuntimeBackend.fromNativeCode(null))
        assertEquals(RuntimeBackend.CPU, RuntimeBackend.fromNativeCode("unknown"))
    }

    @Test
    fun everyModelExposesPositiveStorageSizeAndFormatsCleanly() {
        assertNull(ModelInfo.formatApproxStorageSize(0L))
        assertNull(ModelInfo.formatApproxStorageSize(-1L))
        assertEquals("~1 MB", ModelInfo.formatApproxStorageSize(100_000L))
        assertEquals("~850 MB", ModelInfo.formatApproxStorageSize(850_000_000L))
        assertEquals("~3.3 GB", ModelInfo.formatApproxStorageSize(3_333_461_920L))
        assertEquals("~25.0 GB", ModelInfo.formatApproxStorageSize(25_015_114_132L))
        assertEquals("~32.8 GB", ModelInfo.formatApproxStorageSize(32_755_528_959L))

        for (model in ModelInfo.AVAILABLE_MODELS) {
            assertTrue("${model.id} must declare installedBytes > 0", model.installedBytes > 0L)
            assertNotNull("${model.id} must format storage size", ModelInfo.formatApproxStorageSize(model.installedBytes))
        }
        for (backend in RuntimeBackend.values()) {
            for (model in ModelInfo.availableModelsFor(backend)) {
                assertTrue("${model.id} ($backend) must declare installedBytes > 0", model.installedBytes > 0L)
                assertNotNull("${model.id} ($backend) must format storage size", ModelInfo.formatApproxStorageSize(model.installedBytes))
            }
        }
    }

    @Test
    fun llmModelListOrderMatchesQwen4Qwen35MiniCpmSageQwen3() {
        val llmIds = ModelInfo.AVAILABLE_MODELS.filter { !it.isImage }.map { it.id }
        assertEquals(
            listOf(
                "qwen4-35b-a3b-q2k",
                "qwen4-35b-a3b",
                "qwen4-35b-a3b-q40",
                "qwen35-35b-a3b-q2k",
                "qwen35-35b-a3b-q3km",
                "qwen35-35b-a3b",
                "q2k-full",
                "minicpm-v-4_7",
                "sage-a1.5",
                "qwen3-30b-a3b",
                "qwen3-vl-4b-instruct",
            ),
            llmIds
        )
    }
}
