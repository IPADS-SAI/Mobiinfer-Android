package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ImageModelCatalogTest {

    private val expectedImageIds = listOf(
        "sd-moss-image-fp16",
        "sd-moss-image-q4",
        "sd-krea2-turbo-q4",
        "sd-krea2-raw-q4",
        "sd-moss-image-q40",
        "sd-z-image-turbo",
        "sd-z-image-turbo-q40",
        "sd-nitrofusion-2-q40",
        "sd-flux2-klein-4b-q40",
        "sd-flux2-klein-4b",
        "sd-flux2-klein-9b",
        "sd-flux3-image-klein-q40",
        "sd-flux3-image-klein",
        "sd-qwen-image-2-1",
        "sd-qwen-image-2-1-turbo",
        "sd-wan2.1-t2v-1.3b",
        "sd-wan2.2-ti2v-5b-turbo",
    )

    @Test
    fun imageCatalogListsAllRegisteredModels() {
        val imageModels = ModelInfo.availableModelsFor(RuntimeBackend.NPU_HEXAGON).filter { it.isImage }
        assertEquals(expectedImageIds.toSet(), imageModels.map { it.id }.toSet())
    }

    @Test
    fun ditModelsDeclareCompleteHuggingFaceSourcesAndSizes() {
        val ditModels = ModelInfo.AVAILABLE_MODELS.filter {
            it.isImage && !it.isVideoModel &&
                it.id != "sd-moss-image-fp16" && it.id != "sd-moss-image-q4" && it.id != "sd-moss-image-q40" &&
                it.id != "sd-flux2-klein-4b-q40" && it.id != "sd-z-image-turbo-q40" &&
                it.id != "sd-nitrofusion-2-q40" && it.id != "sd-flux3-image-klein-q40"
        }
        assertEquals(8, ditModels.size)
        for (model in ditModels) {
            assertNotNull("${model.id} needs hfRepo", model.hfRepo)
            assertNotNull("${model.id} needs ggufBytes", model.ggufBytes)
            assertTrue("${model.id} needs a DiT remote path", model.ggufRemotePath != model.ggufFileName)
            assertNotNull("${model.id} needs a description string", model.descriptionResName)
            assertTrue("${model.id} needs steps", (model.defaultSteps ?: 0) > 0)
            assertTrue("${model.id} needs 2 to 4 extra files", model.extraFiles.size in 2..4)
            for (name in model.extraFiles) {
                val src = model.extraFileSources[name]
                assertNotNull(
                    "${model.id} missing repo override for $name",
                    model.extraFileRepos[name] ?: src?.hfRepo,
                )
                assertNotNull("${model.id} missing byte size for $name", model.extraFileBytes[name])
            }
            assertEquals(model.extraFiles.size == 4, model.extraFiles.getOrNull(3) != null)
        }
    }

    @Test
    fun ditModelsDeclareModelScopeMirrorsForMainAndExtraFiles() {
        val ditModels = ModelInfo.AVAILABLE_MODELS.filter {
            it.isImage && !it.isVideoModel &&
                it.id != "sd-moss-image-fp16" && it.id != "sd-moss-image-q4" && it.id != "sd-moss-image-q40" &&
                it.id != "sd-flux2-klein-4b-q40" && it.id != "sd-z-image-turbo-q40" &&
                it.id != "sd-nitrofusion-2-q40" && it.id != "sd-flux3-image-klein-q40"
        }
        assertEquals(8, ditModels.size)
        for (model in ditModels) {
            assertNotNull("${model.id} needs a ModelScope repo", model.msRepo)
            if (!model.id.startsWith("sd-krea2-")) assertEquals("${model.id} needs a matching ModelScope repo", model.hfRepo, model.msRepo)
            for (name in model.extraFiles) {
                val src = model.extraFileSources[name]
                val hfSource = model.extraFileRepos[name] ?: src?.let { "${it.hfRepo}|${it.remotePath}" }
                val msSource = model.extraFileMsRepos[name] ?: src?.let { "${it.msRepo}|${it.remotePath}" }
                assertNotNull("${model.id} missing HF source for $name", hfSource)
                assertNotNull("${model.id} missing ModelScope source for $name", msSource)
                assertEquals("${model.id} HF/MS sources should share path", hfSource, msSource)
                assertTrue("${model.id} needs byte size for $name", (model.extraFileBytes[name] ?: 0L) > 0L)
            }
            val msKeys = if (model.extraFileMsRepos.isNotEmpty()) model.extraFileMsRepos.keys else model.extraFileSources.keys
            assertEquals(
                "${model.id} ModelScope source keys must match extraFiles",
                model.extraFiles.toSet(),
                msKeys,
            )
        }
    }

    @Test
    fun mossQ40UsesDomesticMirrorForDitAndModelScopeForExtras() {
        val model = ModelInfo.AVAILABLE_MODELS.first { it.id == "sd-moss-image-q40" }
        assertEquals("moss-image-turbo-q4_0-molbal.gguf", model.ggufFileName)
        assertEquals("AbrahamPJ/nightmare-moss-image", model.hfRepo)
        assertEquals(
            "https://hf-mirror.com/AbrahamPJ/nightmare-moss-image/resolve/main/moss-image-turbo-q4_0-molbal.gguf",
            model.directGgufUrl,
        )
        assertEquals(3_328_170_880L, model.ggufBytes)
        assertEquals(8, model.defaultSteps)
        for (name in listOf("qwen3.5-9b-q4km.gguf", "flux2-vae.safetensors", "tokenizer.json")) {
            assertTrue(model.extraFiles.contains(name))
            assertEquals("fengerhu1/moss-image-hexagon|$name", model.extraFileMsRepos[name])
            assertTrue((model.extraFileBytes[name] ?: 0L) > 0L)
        }
    }

    @Test
    fun flux2Klein4bQ40UsesModelScopeSourcesAndSharesMosVae() {
        val model = ModelInfo.AVAILABLE_MODELS.first { it.id == "sd-flux2-klein-4b-q40" }
        assertEquals("flux2-klein-4b-Q4_0.gguf", model.ggufFileName)
        assertEquals("flux-2-klein-4b-Q4_0.gguf", model.ggufRemoteName)
        assertEquals("leejet/FLUX.2-klein-4B-GGUF", model.hfRepo)
        assertEquals("leejet/FLUX.2-klein-4B-GGUF", model.msRepo)
        assertEquals(2_460_378_560L, model.ggufBytes)
        assertEquals(4, model.defaultSteps)
        assertEquals(
            listOf("flux2-klein-te.gguf", "flux2-vae.safetensors", "qwen3-4b-tokenizer.json"),
            model.extraFiles,
        )
        assertEquals(
            "fengerhu1/moss-image-hexagon|flux2-vae.safetensors",
            model.extraFileMsRepos["flux2-vae.safetensors"],
        )
        assertEquals(
            "Comfy-Org/flux2-klein-9B|split_files/vae/flux2-vae.safetensors",
            model.extraFileRepos["flux2-vae.safetensors"],
        )
        for (name in model.extraFiles) {
            assertNotNull("HF source missing for $name", model.extraFileRepos[name])
            assertNotNull("ModelScope source missing for $name", model.extraFileMsRepos[name])
            assertTrue((model.extraFileBytes[name] ?: 0L) > 0L)
        }
        assertTrue(model.isImageOfferedOnHexArch(73))
    }

    @Test
    fun zImageNitroFusionAndFlux3Q40AreOfferedOnHex73WithResolvableSources() {
        val models = ModelInfo.AVAILABLE_MODELS.associateBy { it.id }
        val zImage = models.getValue("sd-z-image-turbo-q40")
        assertEquals("z-image-turbo-Q4_0.gguf", zImage.ggufFileName)
        assertEquals("z_image_turbo-Q4_0.gguf", zImage.ggufRemoteName)
        assertEquals("leejet/Z-Image-Turbo-GGUF", zImage.msRepo)
        assertEquals(3_683_370_944L, zImage.ggufBytes)
        assertEquals(8, zImage.defaultSteps)

        val nf2 = models.getValue("sd-nitrofusion-2-q40")
        assertEquals("nitrofusion2-Q4_0.gguf", nf2.ggufFileName)
        assertEquals(
            "https://hf-mirror.com/AbrahamPJ/nightmare-nitrofusion2/resolve/main/nf2-Q4_0.gguf",
            nf2.directGgufUrl,
        )
        assertEquals(3_506_423_872L, nf2.ggufBytes)
        assertEquals(1, nf2.defaultSteps)
        // NitroFusion 2 shares the Z-Image companion files so a Z-Image download covers both.
        assertEquals(zImage.extraFiles, nf2.extraFiles)
        assertEquals(zImage.extraFileRepos, nf2.extraFileRepos)
        assertEquals(zImage.extraFileMsRepos, nf2.extraFileMsRepos)

        val flux3 = models.getValue("sd-flux3-image-klein-q40")
        assertEquals("flux3-image-klein-Q4_0.gguf", flux3.ggufFileName)
        assertEquals("leejet/flux-3-image-klein-GGUF", flux3.hfRepo)
        assertEquals("leejet/flux-3-image-klein-GGUF", flux3.msRepo)
        assertEquals(3_514_023_104L, flux3.ggufBytes)
        assertEquals(16, flux3.defaultSteps)
        assertEquals(
            listOf("qwen3-vl-4b-q4_0.gguf", "flux2-vae.safetensors", "qwen3-vl-4b-tokenizer.json"),
            flux3.extraFiles,
        )
        assertEquals(
            "fengerhu1/moss-image-hexagon|flux2-vae.safetensors",
            flux3.extraFileMsRepos["flux2-vae.safetensors"],
        )

        for (model in listOf(zImage, nf2, flux3)) {
            assertTrue("${model.id} should be offered on hex v73", model.isImageOfferedOnHexArch(73))
            assertTrue("${model.id} needs steps", (model.defaultSteps ?: 0) > 0)
            for (name in model.extraFiles) {
                assertNotNull("${model.id} HF source missing for $name", model.extraFileRepos[name])
                assertNotNull("${model.id} ModelScope source missing for $name", model.extraFileMsRepos[name])
                assertTrue("${model.id} size missing for $name", (model.extraFileBytes[name] ?: 0L) > 0L)
            }
            assertEquals(model.extraFiles.toSet(), model.extraFileMsRepos.keys)
        }
    }

    @Test
    fun lowHexArchOnlyOffersAdaptedImageModels() {
        val imageModels = ModelInfo.AVAILABLE_MODELS.filter { it.isImage }
        val visibleOnV73 = imageModels.filter { it.isImageOfferedOnHexArch(73) }.map { it.id }.toSet()
        assertEquals(
            setOf(
                "sd-moss-image-q4", "sd-moss-image-q40", "sd-flux2-klein-4b-q40",
                "sd-z-image-turbo-q40", "sd-nitrofusion-2-q40", "sd-flux3-image-klein-q40",
                "sd-wan2.1-t2v-1.3b",
                "sd-wan2.2-ti2v-5b-turbo",
            ),
            visibleOnV73,
        )
        val visibleOnV79 = imageModels.filter { it.isImageOfferedOnHexArch(79) }.map { it.id }.toSet()
        assertEquals(imageModels.map { it.id }.toSet(), visibleOnV79)
        // Unknown arch (pure-JVM unit tests) keeps the full catalog.
        assertEquals(imageModels.size, imageModels.count { it.isImageOfferedOnHexArch(null) })
    }

    @Test
    fun wanVideoModelDeclaresHfAndModelScopeSources() {
        val model = ModelInfo.AVAILABLE_MODELS.first { it.id == "sd-wan2.1-t2v-1.3b" }
        assertTrue(model.isVideoModel)
        assertEquals("calcuis/wan-1.3b-gguf", model.hfRepo)
        assertEquals("calcuis/wan-1.3b-gguf", model.msRepo)
        assertEquals(listOf("umt5-xxl-encoder-q4_k_m.gguf", "wan-2.1-vae.safetensors"), model.extraFiles)
        for (name in model.extraFiles) {
            assertNotNull("Wan HF source missing for $name", model.extraFileRepos[name])
            assertEquals(model.extraFileRepos[name], model.extraFileMsRepos[name])
            assertTrue((model.extraFileBytes[name] ?: 0L) > 0L)
        }
    }

    @Test
    fun wan22VideoModelDeclaresHfMirrorSourcesAndTaehv() {
        val model = ModelInfo.AVAILABLE_MODELS.first { it.id == "sd-wan2.2-ti2v-5b-turbo" }
        assertTrue(model.isVideoModel)
        assertEquals("hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF", model.hfRepo)
        assertEquals(
            "https://hf-mirror.com/hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF/resolve/main/Wan2_2-TI2V-5B-Turbo-Q4_0.gguf",
            model.directGgufUrl,
        )
        assertEquals(3_033_897_696L, model.ggufBytes)
        assertEquals(4, model.defaultSteps)
        assertEquals(listOf("umt5-xxl-encoder-q4_k_m.gguf", "wan-2.2-taehv.safetensors"), model.extraFiles)
        assertEquals(
            "AbrahamPJ/nightmare-dit-engine|taehv/taew2_2.safetensors",
            model.extraFileRepos["wan-2.2-taehv.safetensors"],
        )
        assertEquals(
            "https://hf-mirror.com/AbrahamPJ/nightmare-dit-engine/resolve/main/taehv/taew2_2.safetensors",
            model.extraFileDirectUrls["wan-2.2-taehv.safetensors"],
        )
        assertEquals(22_848_048L, model.extraFileBytes["wan-2.2-taehv.safetensors"])
        for (name in model.extraFiles) {
            assertNotNull("Wan2.2 HF source missing for $name", model.extraFileRepos[name])
            assertNotNull("Wan2.2 direct source missing for $name", model.extraFileDirectUrls[name])
            assertTrue((model.extraFileBytes[name] ?: 0L) > 0L)
        }
        assertTrue(model.isImageOfferedOnHexArch(73))
    }
}