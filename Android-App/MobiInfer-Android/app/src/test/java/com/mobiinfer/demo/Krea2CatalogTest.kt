package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class Krea2CatalogTest {

    @Test
    fun krea2EntriesAreRegisteredWithValidSharedExtraSources() {
        val turbo = ModelInfo.AVAILABLE_MODELS.first { it.id == "sd-krea2-turbo-q4" }
        val raw = ModelInfo.AVAILABLE_MODELS.first { it.id == "sd-krea2-raw-q4" }

        assertEquals("sd-moss-image-q4", ModelInfo.DEFAULT_IMAGE_MODEL_ID)

        for (m in listOf(turbo, raw)) {
            assertTrue(m.isImage)
            assertTrue(m.installedBytes > 0L)
            assertEquals(
                listOf("Qwen3VL-4B-Instruct-Q4_K_M.gguf", "wan_2.1_vae.safetensors"),
                m.extraFiles
            )
            assertNull(m.extraFiles.getOrNull(2)) // built-in Qwen3-VL tokenizer
            val ditSources = ModelDownloadMirrors.buildModelFileSources(
                model = m,
                relativePath = m.ggufRemotePath,
                preferGlobal = true,
            )
            assertTrue("${m.id} DiT sources empty", ditSources.isNotEmpty())
            for (extra in m.extraFiles) {
                val ov = m.extraFileSources[extra]
                requireNotNull(ov) { "${m.id} missing extraFileSources for $extra" }
                val sources = ModelDownloadMirrors.buildFileSources(
                    msRepo = ov.msRepo,
                    msBranch = ov.msBranch,
                    hfRepo = ov.hfRepo,
                    hfBranch = ov.hfBranch,
                    relativePath = ov.remotePath,
                    preferGlobal = true,
                )
                assertTrue("${m.id} extra $extra sources empty", sources.isNotEmpty())
                assertTrue((m.extraFileBytes[extra] ?: 0L) > 0L)
            }
        }

        assertEquals(8, turbo.defaultSteps)
        assertEquals(1.0f, turbo.defaultCfg)
        assertEquals(28, raw.defaultSteps)
        assertEquals(4.0f, raw.defaultCfg)
        assertEquals(turbo.extraFiles, raw.extraFiles)
    }
}
