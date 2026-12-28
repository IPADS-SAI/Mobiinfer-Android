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
        for (id in listOf(
            "sage-a1.5",
            "qwen35-35b-a3b",
            "qwen35-35b-a3b-q2k",
            "qwen35-35b-a3b-q3km",
            "minicpm5-15b-a2.5b-q3k-compact",
            "minicpm5-15b-a2.5b-q40",
        )) {
            val model = requireNotNull(ModelInfo.findModelFor(id, RuntimeBackend.NPU_HEXAGON))
            assertFalse(root.resolve(requireNotNull(model.draftFileName)).exists())
            assertNull(model.missingRequiredDraftFile(root))
        }

        // Retired legacy Qwen4 bundles keep draftOptionalForInference = true for upgrade continuity.
        for (id in listOf(
            "qwen4-35b-a3b-q2k",
            "qwen4-35b-a3b",
            "qwen4-35b-a3b-q40",
            "qwen4-35b-a3b-gsq-rco-q3k",
            "qwen4-35b-a3b-q4k",
        )) {
            val model = requireNotNull(ModelInfo.findModelFor(id, RuntimeBackend.NPU_HEXAGON, includeRetired = true))
            assertFalse(root.resolve(requireNotNull(model.draftFileName)).exists())
            assertNull(model.missingRequiredDraftFile(root))
        }

        // Fresh Pure-NPU Qwen4 tiers require their bundled DFlashSpine v2 draft for completeness.
        val qwen4 = ModelInfo.defaultModelFor(RuntimeBackend.NPU_HEXAGON)
        assertEquals("qwen4-35b-a3b-iq2-nl-g16", qwen4.id)
        assertEquals(root.resolve(requireNotNull(qwen4.draftFileName)), qwen4.missingRequiredDraftFile(root))
    }

    @Test
    fun hexagonNpuKeepsTiledReposAndDefaultModel() {
        val iq2DraftFile = "models/Qwen4-35B-A3B-DFlashSpine-IQ2.gguf"
        val iq2DraftSha = "6386972c63de1128ae39216c575173987913d30f9c00b3d8dc57cbda285d5b5e"
        val iq4DraftFile = "models/Qwen4-35B-A3B-DFlashSpine-IQ4.gguf"
        val iq4DraftSha = "29afa1cea5cc12c3fec1b07140e00b5852dcb348ea8445282fce45d1e99e8467"

        val def = ModelInfo.defaultModelFor(RuntimeBackend.NPU_HEXAGON)
        assertEquals("qwen4-35b-a3b-iq2-nl-g16", def.id)
        assertEquals("Qwen4-35B-A3B (HQ2, NPU)", def.displayName)
        assertEquals("model_desc_qwen4_iq2_nl_g16", def.descriptionResName)
        assertEquals("fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq2-nl-g16", def.msRepo)
        assertEquals("experts-htp-tiled", def.expertsDirectory)
        assertEquals(40, def.expertsLayerCount)
        assertEquals("qwen4-35b-a3b-iq2-nl-g16", def.effectiveDirName)
        assertEquals("IQ2_NL_G16", def.quant)
        assertEquals("SHA256SUMS", def.bundleManifestFile)
        assertEquals(iq2DraftFile, def.draftFileName)
        assertEquals(iq2DraftSha, def.draftSha256)
        assertEquals("models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf", def.mmprojFileName)
        assertEquals("9fefdcf7665ecb98cb390596b375f3f4ecd32a2da25eabaa3aad08a261ecc50e", def.mmprojSha256)
        assertTrue(def.mmprojOptionalForInference)
        assertEquals(24_247_988_197L, def.totalBytes)
        assertEquals("d2e12b9fcd24dcad716c278fc46546409b5bf9f489a416c05658b2b9fd816e8e", def.expertsManifestSha256)

        val mix23 = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-mix23", RuntimeBackend.NPU_HEXAGON))
        assertEquals("Qwen4-35B-A3B (Mix23 · HQ2+HQ3, NPU)", mix23.displayName)
        assertEquals("model_desc_qwen4_mix23", mix23.descriptionResName)
        assertEquals("models/qwen4-les-hexagon.gguf", mix23.ggufFileName)
        // User-facing name is Mix23 while download slug matches the verified live ModelScope repo.
        assertEquals("fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq2-iq3-mix12", mix23.msRepo)
        assertEquals("SHA256SUMS", mix23.bundleManifestFile)
        assertEquals("IQ2_IQ3_MIX23", mix23.quant)
        assertEquals(iq2DraftFile, mix23.draftFileName)
        assertEquals(iq2DraftSha, mix23.draftSha256)
        assertEquals(25_455_944_230L, mix23.totalBytes)
        assertEquals("experts-htp-tiled", mix23.expertsDirectory)
        assertEquals(40, mix23.expertsLayerCount)
        assertEquals("23a68b9c83b6b0c3de21540a21bc24cfaaa8d9adf20c43840e778afa93d6bb89", mix23.expertsManifestSha256)
        assertEquals("qwen4-35b-a3b-mix23", mix23.effectiveDirName)
        assertEquals("models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf", mix23.mmprojFileName)
        assertEquals("9fefdcf7665ecb98cb390596b375f3f4ecd32a2da25eabaa3aad08a261ecc50e", mix23.mmprojSha256)
        assertTrue(mix23.mmprojOptionalForInference)

        val iq3 = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-iq3-nl-g16", RuntimeBackend.NPU_HEXAGON))
        assertEquals("Qwen4-35B-A3B (HQ3, NPU)", iq3.displayName)
        assertEquals("model_desc_qwen4_iq3_nl_g16", iq3.descriptionResName)
        assertEquals("fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq3-nl-g16", iq3.msRepo)
        assertEquals("IQ3_NL_G16", iq3.quant)
        assertEquals(iq4DraftFile, iq3.draftFileName)
        assertEquals(iq4DraftSha, iq3.draftSha256)
        assertEquals(28_274_519_707L, iq3.totalBytes)
        assertEquals("89177bad60ff3da5a56e70e2fc9432ac894175dd16023f760a1ef1ada00071c4", iq3.expertsManifestSha256)

        val iq4 = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-iq4-nl", RuntimeBackend.NPU_HEXAGON))
        assertEquals("Qwen4-35B-A3B (HQ4, NPU)", iq4.displayName)
        assertEquals("model_desc_qwen4_iq4_nl", iq4.descriptionResName)
        assertEquals("fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq4-nl", iq4.msRepo)
        assertEquals("IQ4_NL", iq4.quant)
        assertEquals(iq4DraftFile, iq4.draftFileName)
        assertEquals(iq4DraftSha, iq4.draftSha256)
        assertEquals(32_301_046_653L, iq4.totalBytes)
        assertEquals("0cfd2a0307293c9ce229b96b3e660671fe216d64039bb14c916062e76efd4ff2", iq4.expertsManifestSha256)

        val iq5 = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-iq5-nl-g16", RuntimeBackend.NPU_HEXAGON))
        assertEquals("Qwen4-35B-A3B (HQ5, NPU)", iq5.displayName)
        assertEquals("model_desc_qwen4_iq5_nl_g16", iq5.descriptionResName)
        assertEquals("fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq5-nl-g16", iq5.msRepo)
        assertEquals("IQ5_NL_G16", iq5.quant)
        assertEquals(iq4DraftFile, iq5.draftFileName)
        assertEquals(iq4DraftSha, iq5.draftSha256)
        assertEquals(38_888_282_046L, iq5.totalBytes)
        assertEquals("70aa258c6791a1d30e99a11470bb6354d761160fa0b8f38f86622546d6914d9e", iq5.expertsManifestSha256)

        val pureNpuTiers = listOf(def, mix23, iq3, iq4, iq5)
        // Monotonic storage footprint across the 5 Pure-NPU tiers and shared Qwen4 capabilities.
        assertEquals(pureNpuTiers.map { it.totalBytes }.sorted(), pureNpuTiers.map { it.totalBytes })
        for (tier in pureNpuTiers) {
            assertEquals("models/qwen4-les-hexagon.gguf", tier.ggufFileName)
            assertEquals("SHA256SUMS", tier.bundleManifestFile)
            assertEquals("experts-htp-tiled", tier.expertsDirectory)
            assertEquals(40, tier.expertsLayerCount)
            val useIq2Draft = tier.id == "qwen4-35b-a3b-iq2-nl-g16" || tier.id == "qwen4-35b-a3b-mix23"
            assertEquals(if (useIq2Draft) iq2DraftFile else iq4DraftFile, tier.draftFileName)
            assertEquals(if (useIq2Draft) iq2DraftSha else iq4DraftSha, tier.draftSha256)
            assertEquals("models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf", tier.mmprojFileName)
            assertEquals("9fefdcf7665ecb98cb390596b375f3f4ecd32a2da25eabaa3aad08a261ecc50e", tier.mmprojSha256)
            assertTrue(tier.mmprojOptionalForInference)
            assertEquals(64, tier.imageMinTokens)
            assertEquals(1024, tier.imageMaxTokens)
            assertEquals(1.0f, tier.defaultImageScaleFactor, 1e-6f)
            assertFalse(tier.isTextOnly)
            assertTrue(tier.isHybridGdn)
            assertTrue(tier.supportsUltraLongContext)
            assertTrue(tier.supportsThinking)
            assertTrue(ModelPrefsStore.supportsStreamingMillionContext(tier))
            assertTrue("${tier.id} msRepo must be valid ModelScope slug", requireNotNull(tier.msRepo).matches(Regex("^fengerhu1/Qwen4-35B-A3B-gguf-hexagon-[a-z0-9-]+$")))
            assertEquals(64, requireNotNull(tier.expertsManifestSha256).length)
        }

        val mc5Q3k = requireNotNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q3k-compact", RuntimeBackend.NPU_HEXAGON))
        assertEquals("MiniCPM5-15B-A2.5B (Q3_K Compact, NPU)", mc5Q3k.displayName)
        assertEquals("model_desc_minicpm5_q3k", mc5Q3k.descriptionResName)
        assertEquals("models/minicpm5-les-hexagon.gguf", mc5Q3k.ggufFileName)
        assertEquals("fengerhu1/MiniCPM5-15B-A2.5B-gguf-hexagon-q3k-compact", mc5Q3k.msRepo)
        assertEquals("SHA256SUMS", mc5Q3k.bundleManifestFile)
        assertNull(mc5Q3k.mmprojFileName)
        assertTrue(mc5Q3k.isTextOnly)
        assertEquals("models/MiniCPM5-15B-A2.5B-DSpark-Q4_0.gguf", mc5Q3k.draftFileName)
        assertEquals("d47cd770da04163df462b7df816a8104bd594ac6e896ef05c8755a7650a15b9d", mc5Q3k.draftSha256)
        assertTrue(mc5Q3k.draftOptionalForInference)
        assertEquals(7_072_318_825L, mc5Q3k.totalBytes)
        assertEquals("Q3_K", mc5Q3k.quant)
        assertEquals("experts-htp-tiled", mc5Q3k.expertsDirectory)
        assertEquals(27, mc5Q3k.expertsLayerCount)
        assertEquals("eb5663e3e414b495edfbe570f3fff7969f4da447d4ec62403a85a8e40e22e839", mc5Q3k.expertsManifestSha256)
        assertFalse(mc5Q3k.isHybridGdn)
        assertTrue(mc5Q3k.supportsUltraLongContext)
        assertEquals(131072, mc5Q3k.maxContextSize)
        assertFalse(ModelPrefsStore.supportsStreamingMillionContext(mc5Q3k))
        assertTrue(mc5Q3k.supportsThinking)

        val mc5Q40 = requireNotNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q40", RuntimeBackend.NPU_HEXAGON))
        assertEquals("MiniCPM5-15B-A2.5B (Q4_0, NPU)", mc5Q40.displayName)
        assertEquals("model_desc_minicpm5_q40", mc5Q40.descriptionResName)
        assertEquals("models/minicpm5-les-hexagon.gguf", mc5Q40.ggufFileName)
        assertEquals("fengerhu1/MiniCPM5-15B-A2.5B-gguf-hexagon-q40", mc5Q40.msRepo)
        assertEquals("SHA256SUMS", mc5Q40.bundleManifestFile)
        assertNull(mc5Q40.mmprojFileName)
        assertTrue(mc5Q40.isTextOnly)
        assertEquals("models/MiniCPM5-15B-A2.5B-DSpark-Q4_0.gguf", mc5Q40.draftFileName)
        assertEquals("ffa0c3f52030a1ce8ade3624cef06e06b2139369204cfab62c690289e2309e57", mc5Q40.draftSha256)
        assertTrue(mc5Q40.draftOptionalForInference)
        assertEquals(8_877_180_247L, mc5Q40.totalBytes)
        assertEquals("Q4_0", mc5Q40.quant)
        assertEquals("experts-htp-tiled", mc5Q40.expertsDirectory)
        assertEquals(27, mc5Q40.expertsLayerCount)
        assertEquals("5073aaf8998ee7a9a44c11df236ce092807ae04ebee9e5f7b5b6261d7e213176", mc5Q40.expertsManifestSha256)
        assertFalse(mc5Q40.isHybridGdn)
        assertTrue(mc5Q40.supportsUltraLongContext)
        assertEquals(131072, mc5Q40.maxContextSize)
        assertFalse(ModelPrefsStore.supportsStreamingMillionContext(mc5Q40))
        assertTrue(mc5Q40.supportsThinking)

        // Retired legacy K-quant tiers return null on default lookup so fresh users download Pure-NPU tiers.
        for (legacyId in listOf(
            "qwen4-35b-a3b-q2k",
            "qwen4-35b-a3b",
            "qwen4-35b-a3b-q40",
            "qwen4-35b-a3b-gsq-rco-q3k",
            "qwen4-35b-a3b-q4k",
        )) {
            assertNull("$legacyId should be retired from default lookup", ModelInfo.findModelFor(legacyId, RuntimeBackend.NPU_HEXAGON))
            assertNotNull("$legacyId must remain resolvable with includeRetired=true", ModelInfo.findModelFor(legacyId, RuntimeBackend.NPU_HEXAGON, includeRetired = true))
        }

        val npuIds = ModelInfo.availableModelsFor(RuntimeBackend.NPU_HEXAGON).map { it.id }
        assertEquals(
            listOf(
                "qwen4-35b-a3b-iq2-nl-g16",
                "qwen4-35b-a3b-mix23",
                "qwen4-35b-a3b-iq3-nl-g16",
                "qwen4-35b-a3b-iq4-nl",
                "qwen4-35b-a3b-iq5-nl-g16",
            ),
            npuIds.take(5)
        )

        // All active + retired catalog IDs and storage directories must be globally unique.
        val allIds = ModelInfo.ALL_KNOWN_MODELS.map { it.id }
        assertEquals(allIds.size, allIds.toSet().size)
        val allDirs = ModelInfo.ALL_KNOWN_MODELS.map { it.effectiveDirName }
        assertEquals(allDirs.size, allDirs.toSet().size)
    }

    @Test
    fun vulkanGpuSwitchesMoeModelsToStandardUntiledRepos() {
        val vkModels = ModelInfo.availableModelsFor(RuntimeBackend.GPU_VULKAN)
        assertFalse(vkModels.any { it.expertsDirectory != null })
        assertFalse(vkModels.any { it.isImage })
        assertEquals("qwen3-vl-4b-instruct", ModelInfo.defaultModelFor(RuntimeBackend.GPU_VULKAN).id)

        val q4 = ModelInfo.findModelFor("qwen4-35b-a3b-iq2-nl-g16", RuntimeBackend.GPU_VULKAN)
        assertNotNull(q4)
        assertEquals("fengerhu1/Qwen4-35B-A3B-gguf-q2k", q4!!.msRepo)
        assertEquals("Qwen4-35B-A3B-Q2_K.gguf", q4.ggufFileName)
        assertEquals("fbdb0e4170eaae36177d1a0267c01c13", q4.ggufMd5)
        assertEquals("qwen4-35b-a3b-iq2-nl-g16-std", q4.effectiveDirName)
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
        assertTrue(models.any { it.id == "qwen4-35b-a3b-iq2-nl-g16" })
        assertTrue(models.any { it.id == "qwen35-35b-a3b-q2k" })
        assertTrue(models.any { it.id == "qwen3-vl-4b-instruct" })
        assertFalse(models.any { it.expertsDirectory != null })
        assertFalse(models.any { it.isImage })
        assertNull(ModelInfo.findModelFor("qwen4-35b-a3b-mix23", RuntimeBackend.GPU_VULKAN))
        assertNull(ModelInfo.findModelFor("qwen4-35b-a3b-iq3-nl-g16", RuntimeBackend.GPU_VULKAN))
        assertNull(ModelInfo.findModelFor("qwen4-35b-a3b-iq4-nl", RuntimeBackend.GPU_VULKAN))
        assertNull(ModelInfo.findModelFor("qwen4-35b-a3b-iq5-nl-g16", RuntimeBackend.GPU_VULKAN))
        assertNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q3k-compact", RuntimeBackend.GPU_VULKAN))
        assertNull(ModelInfo.findModelFor("qwen4-35b-a3b-q4k", RuntimeBackend.GPU_VULKAN))
        assertNull(ModelInfo.findModelFor("sage-a1.5", RuntimeBackend.CPU))
        assertNull(ModelInfo.findModelFor("qwen4-35b-a3b-mix23", RuntimeBackend.CPU))
        assertNull(ModelInfo.findModelFor("qwen4-35b-a3b-iq3-nl-g16", RuntimeBackend.CPU))
        assertNull(ModelInfo.findModelFor("qwen4-35b-a3b-iq4-nl", RuntimeBackend.CPU))
        assertNull(ModelInfo.findModelFor("qwen4-35b-a3b-iq5-nl-g16", RuntimeBackend.CPU))
        assertNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q3k-compact", RuntimeBackend.CPU))
        assertNull(ModelInfo.findModelFor("qwen4-35b-a3b-q4k", RuntimeBackend.CPU))

        // MiniCPM5 Q4_0 resolves to OpenBMB standard single-file Q4_K_M GGUF on GPU_VULKAN and CPU.
        val mc5Gpu = requireNotNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q40", RuntimeBackend.GPU_VULKAN))
        assertEquals("MiniCPM5-15B-A2.5B (Q4_K_M, GPU)", mc5Gpu.displayName)
        assertEquals("OpenBMB/MiniCPM5-15B-A2.5B-GGUF", mc5Gpu.msRepo)
        assertEquals("MiniCPM5-15B-A2.5B-Q4_K_M.gguf", mc5Gpu.ggufFileName)
        assertEquals(9_115_883_936L, mc5Gpu.ggufBytes)
        assertEquals("488c46f0bade101980b841b1bddaeaf6", mc5Gpu.ggufMd5)
        assertEquals("minicpm5-15b-a2.5b-q40-std", mc5Gpu.effectiveDirName)
        assertEquals("model_desc_minicpm5_q4km_std", mc5Gpu.descriptionResName)
        assertNull(mc5Gpu.expertsDirectory)
        assertNull(mc5Gpu.bundleManifestFile)
        assertNull(mc5Gpu.draftFileName)

        val mc5Cpu = requireNotNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q40", RuntimeBackend.CPU))
        assertEquals("MiniCPM5-15B-A2.5B (Q4_K_M, CPU)", mc5Cpu.displayName)
        assertEquals("OpenBMB/MiniCPM5-15B-A2.5B-GGUF", mc5Cpu.msRepo)
        assertNull(mc5Cpu.expertsDirectory)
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
                "qwen4-35b-a3b-iq2-nl-g16",
                "qwen4-35b-a3b-mix23",
                "qwen4-35b-a3b-iq3-nl-g16",
                "qwen4-35b-a3b-iq4-nl",
                "qwen4-35b-a3b-iq5-nl-g16",
                "qwen35-35b-a3b-q2k",
                "qwen35-35b-a3b-q3km",
                "qwen35-35b-a3b",
                "minicpm5-15b-a2.5b-q3k-compact",
                "minicpm5-15b-a2.5b-q40",
                "q2k-full",
                "minicpm-v-4_7",
                "sage-a1.5",
                "qwen3-30b-a3b",
                "deepseek-v2-lite-chat-q2k",
                "qwen3-vl-4b-instruct",
            ),
            llmIds
        )
    }

    @Test
    fun deepseekV2LiteCatalogEntryMatchesHostedLesBundle() {
        val model = ModelInfo.AVAILABLE_MODELS.single { it.id == "deepseek-v2-lite-chat-q2k" }
        assertEquals("DeepSeek-V2-Lite-Chat (Q2_K, NPU)", model.displayName)
        assertEquals("models/DeepSeek-V2-Lite-Chat.Q2_K-les.gguf", model.ggufFileName)
        assertEquals("Q2_K", model.quant)
        assertEquals("experts-htp-tiled", model.expertsDirectory)
        assertEquals(26, model.expertsLayerCount)
        assertEquals(
            "a3d8bbd1226b915d7d9b9c92799a9e068b9ed30d7210adbd423e81ea320b3ea9",
            model.expertsManifestSha256,
        )
        assertEquals("fengerhu1/DeepSeek-V2-Lite-Chat-gguf-hexagon", model.msRepo)
        assertEquals("SHA256SUMS", model.bundleManifestFile)
        assertEquals(6_430_548_461L, model.totalBytes)
        assertTrue(model.isTextOnly)
        assertTrue(model.isSupportedOn(RuntimeBackend.NPU_HEXAGON))
        assertFalse(model.isSupportedOn(RuntimeBackend.CPU))
    }
}
