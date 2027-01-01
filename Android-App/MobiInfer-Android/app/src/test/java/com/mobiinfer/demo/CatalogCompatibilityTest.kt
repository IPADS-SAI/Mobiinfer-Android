package com.mobiinfer.demo

import com.mobiinfer.demo.model.ExternalMoEPackage
import com.mobiinfer.demo.model.StandardGgufPackage
import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CatalogCompatibilityTest {
    private fun npu(id: String) = requireNotNull(ModelInfo.findModelFor(id, RuntimeBackend.NPU_HEXAGON))

    @Test
    fun miniMaxH3ResolvesAllSevenDomesticDownloadUrls() {
        val model = npu("sd-minimax-h3-pi15-q4")
        val h3 = "fengerhu1/MiniMax-H3-GGUF"
        val qwen = "Qwen/Qwen3-VL-4B-Instruct-GGUF"
        val expected = mapOf(
            "Qwen3VL-4B-Instruct-Q4_K_M.gguf" to "$qwen/resolve/master/Qwen3VL-4B-Instruct-Q4_K_M.gguf",
            "minimax_h3_video_vae_fp16.safetensors" to "$h3/resolve/master/vae/minimax_h3_video_vae_fp16.safetensors",
            "minimax_h3_audio_vae_fp32.safetensors" to "$h3/resolve/master/vae/minimax_h3_audio_vae_fp32.safetensors",
            "mmh3-4b-ClipProj-v3.1.safetensors" to "$h3/resolve/master/mmh3-4b-ClipProj-v3.1.safetensors",
            "mmproj-Qwen3VL-4B-Instruct-F16.gguf" to "$qwen/resolve/master/mmproj-Qwen3VL-4B-Instruct-F16.gguf",
            "pi_h3_1_5_2step_adapter.safetensors" to
                "$h3/resolve/master/pi_h3_1_5_2step_adapter/diffusion_pytorch_model.safetensors",
        )
        val base = "https://www.modelscope.cn/models/"
        assertEquals("${base}$h3/resolve/master/minimax_h3_fl2va_pruned-Q4_K_M.gguf",
            ModelDownloadMirrors.buildModelFileSources(model, model.ggufFileName, false).first().url)
        assertEquals(expected.keys, model.extraFileSources.keys)
        for ((name, path) in expected) {
            val source = model.extraFileSources.getValue(name)
            assertEquals(base + path, ModelDownloadMirrors.buildFileSources(
                source.msRepo, source.msBranch, source.hfRepo, source.hfBranch, source.remotePath, false,
            ).first().url)
        }
    }


    @Test
    fun everyDeclaredPackageResolvesOnlyOnItsOwnBackends() {
        for (entry in ModelInfo.ALL_KNOWN_MODELS) {
            for (backend in RuntimeBackend.entries) {
                val expected = entry.variant.packages.singleOrNull { backend in it.backends }
                val selected = ModelInfo.findModelFor(entry.id, backend, includeRetired = true)
                assertSame("${entry.id} $backend", expected, selected?.weights)
                if (selected == null) continue
                assertEquals(backend, selected.backend)
                assertEquals(selected.weights is ExternalMoEPackage, selected.expertsDirectory != null)
                if (!backend.isHexagonNpu) assertTrue(selected.weights is StandardGgufPackage)
            }
        }
    }

    @Test
    fun cpuAndVulkanKeepTheSameCatalogOrderAndQwen3VlFiles() {
        val ids = listOf(
            "qwen4-35b-a3b-iq2-nl-g16", "qwen35-35b-a3b-q2k",
            "minicpm5-15b-a2.5b-q40", "qwen3-vl-4b-instruct",
        )
        for (backend in listOf(RuntimeBackend.CPU, RuntimeBackend.GPU_VULKAN)) {
            val models = ModelInfo.availableModelsFor(backend)
            assertEquals(ids, models.map { it.id })
            val vl = models.last()
            assertEquals(vl.id, vl.effectiveDirName)
            assertEquals("mmproj-Qwen3VL-4B-Instruct-F16.gguf", vl.mmprojFileName)
            assertFalse(vl.mmprojOptionalForInference)
            assertEquals(3_333_461_920L, vl.downloadBytes(0L))
            assertNull(vl.hfRepo)
        }
    }

    @Test
    fun qwenAndSageKeepTheirOwnShardCountsAndDrafts() {
        val qwen35 = listOf("qwen35-35b-a3b-q2k", "qwen35-35b-a3b-q3km", "qwen35-35b-a3b").map(::npu)
        assertEquals(listOf(41, 41, 40), qwen35.map { it.expertsLayerCount })
        for (model in qwen35) {
            assertEquals("models/dspark-Qwen3.5-35B-A3B-Q4_0.gguf", model.draftFileName)
            assertEquals("models/mmproj-Qwen3.5-35B-A3B-Q8_0.gguf", model.mmprojFileName)
        }
        val sage = npu("sage-a1.5")
        assertEquals(41, sage.expertsLayerCount)
        assertEquals("models/dspark-Sage-A1.5-Q4_0.gguf", sage.draftFileName)
        val qwen3 = npu("qwen3-30b-a3b")
        assertEquals(48, qwen3.expertsLayerCount)
        assertNull(qwen3.draftFileName)
        assertTrue(qwen3.hasFixedExpertWindow)
    }

    @Test
    fun miniCpm5DraftSizeAppliesOnlyToTiledPackages() {
        for (id in listOf("minicpm5-15b-a2.5b-q3k-compact", "minicpm5-15b-a2.5b-q40")) {
            assertEquals(id, 246_415_360L, npu(id).draftBytes)
        }
        val standard = requireNotNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q40", RuntimeBackend.CPU))
        assertNull(standard.draftBytes)
    }

    @Test
    fun miniCpmV47TiersHaveDistinctLayoutsAndVideoSupport() {
        val text = npu("q2k-full")
        assertEquals("experts", text.expertsDirectory)
        assertEquals("dense/dspark-MiniCPM-V-4_7-q2k-q4km.gguf", text.draftFileName)
        assertTrue(text.isTextOnly)
        assertFalse(text.supportsVideo)
        val video = npu("minicpm-v-4_7")
        assertEquals("experts-htp-tiled", video.expertsDirectory)
        assertEquals("dspark-MiniCPM-V-4_7-q8_0.gguf", video.draftFileName)
        assertEquals("mmproj-MiniCPM-V-4_7-real-f16-pad4320.gguf", video.mmprojFileName)
        assertFalse(video.mmprojOptionalForInference)
        assertTrue(video.supportsVideo)
    }

    @Test
    fun miniCpmO55TiersExposeOmniDuplexFieldsOnlyOnHexagonNpu() {
        val expectedIds = listOf("minicpm-o-5_5-iq3-nl-g16", "minicpm-o-5_5-iq4-nl", "minicpm-o-5_5-q3k", "minicpm-o-5_5-q40")
        for (id in expectedIds) {
            val omni = npu(id)
            assertTrue(id, omni.isOmni)
            assertTrue(id, omni.supportsDuplex)
            assertTrue(id, omni.supportsVideo)
            assertFalse(id, omni.isTextOnly)
            assertEquals(id, id.startsWith("minicpm-o-5_5-iq"), omni.hasRemoteSources)
            assertFalse(id, omni.hasDirectUrls)
            assertEquals(id, "experts", omni.expertsDirectory)
            assertEquals(id, 40, omni.expertsLayerCount)
            assertEquals(id, "tts/projector.gguf", omni.projectorFileName)
            assertEquals(id, "token2wav-gguf", omni.token2wavDir)
            assertNull(id, ModelInfo.findModelFor(id, RuntimeBackend.GPU_VULKAN))
            assertNull(id, ModelInfo.findModelFor(id, RuntimeBackend.CPU))
        }
    }

    @Test
    fun minimaxVideoKeepsTheSharedEncoderAndDedicatedAudioAndVisionFiles() {
        val model = npu("sd-minimax-h3-pi15-q4")
        assertTrue(model.isH3Video)
        assertTrue(model.isImage)
        assertEquals("leejet/MiniMax-H3-GGUF", model.hfRepo)
        assertEquals(2, model.defaultSteps)
        assertEquals(
            listOf(
                "Qwen3VL-4B-Instruct-Q4_K_M.gguf", "minimax_h3_video_vae_fp16.safetensors",
                model.audioVaeFileName, "mmh3-4b-ClipProj-v3.1.safetensors",
                model.llmVisionFileName, model.weightsOverrideFileName,
            ),
            model.extraFiles,
        )
        assertEquals(model.extraFiles.toSet(), model.extraFileSources.keys)
        val adapter = model.extraFileSources.getValue(requireNotNull(model.weightsOverrideFileName))
        assertEquals("Lakonik/pi-H3", adapter.hfRepo)
        assertEquals("pi_h3_1_5_2step_adapter/diffusion_pytorch_model.safetensors", adapter.remotePath)
        assertEquals(11_420_663_904L, model.downloadBytes(model.extraFileBytes.values.sum()))
    }

    @Test
    fun sharedImageFilesReduceDownloadsWithoutChangingInstalledSize() {
        val moss = listOf(npu("sd-moss-image-fp16"), npu("sd-moss-image-q4"))
        val krea = listOf(npu("sd-krea2-turbo-q4"), npu("sd-krea2-raw-q4"))
        assertEquals(listOf(4, 8), moss.map { it.defaultSteps })
        val mossExtras = 5_680_522_464L + 336_211_292L + 19_989_325L
        val kreaExtras = 2_497_281_664L + 253_815_318L
        for (model in moss + krea) {
            val shared = if (model in moss) mossExtras else kreaExtras
            val checkpoint = requireNotNull(model.ggufBytes)
            assertEquals(model.id, checkpoint, model.downloadBytes(shared))
            assertEquals(model.id, checkpoint + shared, model.installedBytes)
        }
    }
}
