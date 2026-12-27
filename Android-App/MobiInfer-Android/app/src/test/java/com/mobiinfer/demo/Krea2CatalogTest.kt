package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class Krea2CatalogTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun krea2EntriesMatchExactUrlsSizesAndMirrorOrder() {
        val turbo = ModelInfo.AVAILABLE_MODELS.first { it.id == "sd-krea2-turbo-q4" }
        val raw = ModelInfo.AVAILABLE_MODELS.first { it.id == "sd-krea2-raw-q4" }

        assertEquals("sd-moss-image-q4", ModelInfo.DEFAULT_IMAGE_MODEL_ID)

        // DiT local filenames vs remote paths, pinned sizes, and dual mirrors.
        assertEquals("Krea-2-Turbo-Q4_K_M.gguf", turbo.ggufFileName)
        assertEquals("TURBO/Krea-2-Turbo-Q4_K_M.gguf", turbo.ggufRemotePath)
        assertEquals(7_216_993_376L, turbo.ggufBytes)
        assertEquals(
            listOf(
                RemoteMirrorSource(
                    ModelDownloadMirrors.LABEL_HUGGINGFACE,
                    "https://huggingface.co/realrebelai/KREA-2_GGUFs/resolve/main/TURBO/Krea-2-Turbo-Q4_K_M.gguf",
                ),
                RemoteMirrorSource(
                    ModelDownloadMirrors.LABEL_MODELSCOPE,
                    "https://www.modelscope.cn/models/realrebelai/KREA-2_GGUFs/resolve/master/TURBO/Krea-2-Turbo-Q4_K_M.gguf",
                ),
            ),
            ModelDownloadMirrors.buildModelFileSources(turbo, turbo.ggufRemotePath, preferGlobal = true),
        )
        assertEquals(
            listOf(
                RemoteMirrorSource(
                    ModelDownloadMirrors.LABEL_MODELSCOPE,
                    "https://www.modelscope.cn/models/realrebelai/KREA-2_GGUFs/resolve/master/TURBO/Krea-2-Turbo-Q4_K_M.gguf",
                ),
                RemoteMirrorSource(
                    ModelDownloadMirrors.LABEL_HUGGINGFACE,
                    "https://huggingface.co/realrebelai/KREA-2_GGUFs/resolve/main/TURBO/Krea-2-Turbo-Q4_K_M.gguf",
                ),
            ),
            ModelDownloadMirrors.buildModelFileSources(turbo, turbo.ggufRemotePath, preferGlobal = false),
        )

        assertEquals("Krea-2-Base-Q4_K_M.gguf", raw.ggufFileName)
        assertEquals("BASE/Krea-2-Base-Q4_K_M.gguf", raw.ggufRemotePath)
        assertEquals(7_259_460_832L, raw.ggufBytes)
        assertEquals(
            listOf(
                RemoteMirrorSource(
                    ModelDownloadMirrors.LABEL_HUGGINGFACE,
                    "https://huggingface.co/realrebelai/KREA-2_GGUFs/resolve/main/BASE/Krea-2-Base-Q4_K_M.gguf",
                ),
                RemoteMirrorSource(
                    ModelDownloadMirrors.LABEL_MODELSCOPE,
                    "https://www.modelscope.cn/models/realrebelai/KREA-2_GGUFs/resolve/master/BASE/Krea-2-Base-Q4_K_M.gguf",
                ),
            ),
            ModelDownloadMirrors.buildModelFileSources(raw, raw.ggufRemotePath, preferGlobal = true),
        )
        assertEquals(
            listOf(
                RemoteMirrorSource(
                    ModelDownloadMirrors.LABEL_MODELSCOPE,
                    "https://www.modelscope.cn/models/realrebelai/KREA-2_GGUFs/resolve/master/BASE/Krea-2-Base-Q4_K_M.gguf",
                ),
                RemoteMirrorSource(
                    ModelDownloadMirrors.LABEL_HUGGINGFACE,
                    "https://huggingface.co/realrebelai/KREA-2_GGUFs/resolve/main/BASE/Krea-2-Base-Q4_K_M.gguf",
                ),
            ),
            ModelDownloadMirrors.buildModelFileSources(raw, raw.ggufRemotePath, preferGlobal = false),
        )

        assertEquals(8, turbo.defaultSteps)
        assertEquals(1.0f, turbo.defaultCfg)
        assertEquals(28, raw.defaultSteps)
        assertEquals(4.0f, raw.defaultCfg)

        val expectedTeBytes = 2_497_281_664L
        val expectedVaeBytes = 253_815_318L
        assertEquals(turbo.ggufBytes!! + expectedTeBytes + expectedVaeBytes, turbo.installedBytes)
        assertEquals(raw.ggufBytes!! + expectedTeBytes + expectedVaeBytes, raw.installedBytes)
        assertEquals(turbo.extraFiles, raw.extraFiles)

        val expectedTeHf = RemoteMirrorSource(
            ModelDownloadMirrors.LABEL_HUGGINGFACE,
            "https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/Qwen3VL-4B-Instruct-Q4_K_M.gguf",
        )
        val expectedTeMs = RemoteMirrorSource(
            ModelDownloadMirrors.LABEL_MODELSCOPE,
            "https://www.modelscope.cn/models/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/master/Qwen3VL-4B-Instruct-Q4_K_M.gguf",
        )
        val expectedVaeHf = RemoteMirrorSource(
            ModelDownloadMirrors.LABEL_HUGGINGFACE,
            "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors",
        )
        val expectedVaeMs = RemoteMirrorSource(
            ModelDownloadMirrors.LABEL_MODELSCOPE,
            "https://www.modelscope.cn/models/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/master/split_files/vae/wan_2.1_vae.safetensors",
        )

        for (m in listOf(turbo, raw)) {
            assertTrue(m.isImage)
            assertEquals(
                listOf("Qwen3VL-4B-Instruct-Q4_K_M.gguf", "wan_2.1_vae.safetensors"),
                m.extraFiles,
            )
            assertNull(m.extraFiles.getOrNull(2)) // built-in Qwen3-VL tokenizer
            assertEquals(expectedTeBytes, m.extraFileBytes["Qwen3VL-4B-Instruct-Q4_K_M.gguf"])
            assertEquals(expectedVaeBytes, m.extraFileBytes["wan_2.1_vae.safetensors"])

            // Dual-repo extra obeys preferGlobal mirror ordering.
            assertEquals(
                listOf(expectedTeHf, expectedTeMs),
                resolveExtraSources(m, "Qwen3VL-4B-Instruct-Q4_K_M.gguf", preferGlobal = true),
            )
            assertEquals(
                listOf(expectedTeMs, expectedTeHf),
                resolveExtraSources(m, "Qwen3VL-4B-Instruct-Q4_K_M.gguf", preferGlobal = false),
            )

            // Dual-repo VAE override maps the flat local name to its nested remote path.
            assertEquals(
                listOf(expectedVaeHf, expectedVaeMs),
                resolveExtraSources(m, "wan_2.1_vae.safetensors", preferGlobal = true),
            )
            assertEquals(
                listOf(expectedVaeMs, expectedVaeHf),
                resolveExtraSources(m, "wan_2.1_vae.safetensors", preferGlobal = false),
            )
            assertTrue(m.extraFiles.none { it.contains('/') })
        }
    }

    @Test
    fun extraFileSourceSelectionFallsBackToModelRepoWhenNoOverride() {
        val moss = ModelInfo.AVAILABLE_MODELS.first { it.id == "sd-moss-image-q4" }
        assertNull(moss.extraFileSources["tokenizer.json"])
        assertEquals(
            listOf(
                RemoteMirrorSource(
                    ModelDownloadMirrors.LABEL_MODELSCOPE,
                    "https://www.modelscope.cn/models/fengerhu1/moss-image-hexagon/resolve/master/tokenizer.json",
                )
            ),
            resolveExtraSources(moss, "tokenizer.json", preferGlobal = true),
        )
    }

    @Test
    fun pinnedExtraFileCacheRejectsTruncatedWrongSizeAndPartFiles() {
        assertEquals(
            2_497_281_664L,
            ModelStorage.expectedExtraFileBytes("Qwen3VL-4B-Instruct-Q4_K_M.gguf"),
        )
        assertEquals(
            253_815_318L,
            ModelStorage.expectedExtraFileBytes("wan_2.1_vae.safetensors"),
        )
        assertNull(ModelStorage.expectedExtraFileBytes("unpinned-custom-extra.bin"))

        val sharedDir = tempFolder.newFolder("shared")
        val vaeFile = File(sharedDir, "wan_2.1_vae.safetensors")

        // Missing file rejected.
        assertFalse(ModelStorage.isCompleteExtraFile(vaeFile, 64L))

        // Zero-byte file rejected.
        vaeFile.writeBytes(ByteArray(0))
        assertFalse(ModelStorage.isCompleteExtraFile(vaeFile, 64L))
        assertFalse(ModelStorage.isCompleteExtraFile(vaeFile, null))

        // Truncated file rejected against both synthetic and catalog-pinned sizes.
        vaeFile.writeBytes(ByteArray(63))
        assertFalse(ModelStorage.isCompleteExtraFile(vaeFile, 64L))
        assertFalse(
            ModelStorage.isCompleteExtraFile(
                vaeFile,
                ModelStorage.expectedExtraFileBytes(vaeFile.name),
            )
        )

        // Oversized / stale wrong-version file rejected.
        vaeFile.writeBytes(ByteArray(65))
        assertFalse(ModelStorage.isCompleteExtraFile(vaeFile, 64L))

        // Exact-size file accepted unless a .part marker is still present.
        vaeFile.writeBytes(ByteArray(64))
        assertTrue(ModelStorage.isCompleteExtraFile(vaeFile, 64L))
        assertTrue(ModelStorage.isCompleteExtraFile(vaeFile, null))

        val partFile = File(vaeFile.path + ".part")
        partFile.writeBytes(ByteArray(1))
        assertFalse(ModelStorage.isCompleteExtraFile(vaeFile, 64L))
        assertTrue(partFile.delete())
        assertTrue(ModelStorage.isCompleteExtraFile(vaeFile, 64L))
    }

    private fun resolveExtraSources(
        model: ModelInfo,
        localName: String,
        preferGlobal: Boolean,
    ): List<RemoteMirrorSource> {
        val srcOverride = model.extraFileSources[localName]
        return if (srcOverride != null) {
            ModelDownloadMirrors.buildFileSources(
                msRepo = srcOverride.msRepo,
                msBranch = srcOverride.msBranch,
                hfRepo = srcOverride.hfRepo,
                hfBranch = srcOverride.hfBranch,
                relativePath = srcOverride.remotePath,
                preferGlobal = preferGlobal,
            )
        } else {
            ModelDownloadMirrors.buildModelFileSources(
                model = model,
                relativePath = localName,
                preferGlobal = preferGlobal,
            )
        }
    }
}
