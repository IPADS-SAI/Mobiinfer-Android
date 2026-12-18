package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.Locale

class ModelStorageTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun oneBasedExpertLayersValidateWithoutLayer000ForMiniCpm5Q3kCompact() {
        val root = tempFolder.newFolder("minicpm5-q3k")
        val model = requireNotNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q3k-compact", RuntimeBackend.NPU_HEXAGON))
        assertEquals(27, model.expertsLayerCount)

        val gguf = File(root, model.ggufFileName).apply {
            parentFile?.mkdirs()
            writeBytes(byteArrayOf(1, 2, 3))
        }
        assertTrue(gguf.exists())

        val expertsDir = File(root, requireNotNull(model.expertsDirectory)).apply { mkdirs() }
        val manifest = File(expertsDir, "manifest.json")
        assertEquals(manifest, ModelStorage.missingExpertFile(root, model))
        assertFalse(ModelStorage.modelsExistInDir(root, model))

        manifest.writeText("{}")
        // Populate 1-based layer_001.bin .. layer_027.bin with NO layer_000.bin.
        for (layer in 1..27) {
            File(expertsDir, "layer_%03d.bin".format(Locale.ROOT, layer)).writeBytes(byteArrayOf(layer.toByte()))
        }
        assertFalse(File(expertsDir, "layer_000.bin").exists())
        assertNull(ModelStorage.missingExpertFile(root, model))
        assertTrue(ModelStorage.modelsExistInDir(root, model))

        // Removing the tail shard (layer_027.bin) must flag layer_027.bin, not layer_000.bin.
        val layer27 = File(expertsDir, "layer_027.bin")
        assertTrue(layer27.delete())
        assertEquals(layer27, ModelStorage.missingExpertFile(root, model))
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        layer27.writeBytes(byteArrayOf(27))

        // Removing the head shard (layer_001.bin) must flag layer_001.bin.
        val layer01 = File(expertsDir, "layer_001.bin")
        assertTrue(layer01.delete())
        assertEquals(layer01, ModelStorage.missingExpertFile(root, model))
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        layer01.writeBytes(byteArrayOf(1))

        // Truncating a middle shard to 0 bytes must flag that exact shard.
        val layer14 = File(expertsDir, "layer_014.bin")
        layer14.writeBytes(ByteArray(0))
        assertEquals(layer14, ModelStorage.missingExpertFile(root, model))
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        layer14.writeBytes(byteArrayOf(14))

        assertNull(ModelStorage.missingExpertFile(root, model))
        assertTrue(ModelStorage.modelsExistInDir(root, model))

        // Manifest shard extraction also handles 1-based layer_001..layer_027 cleanly.
        val entries = (1..27).flatMap { layer ->
            val file = "layer_%03d.bin".format(Locale.ROOT, layer)
            listOf("ffn_gate_exps" to file, "ffn_up_exps" to file, "ffn_down_exps" to file)
        }
        val paths = requireNotNull(MoePackageVerify.extractExpertShardPaths("experts-htp-tiled", entries))
        assertEquals(28, paths.size)
        assertFalse(paths.contains("experts-htp-tiled/layer_000.bin"))
        assertTrue(paths.contains("experts-htp-tiled/layer_001.bin"))
        assertTrue(paths.contains("experts-htp-tiled/layer_027.bin"))
        assertNull(MoePackageVerify.findMissingPackageFile(root, paths))
    }

    @Test
    fun zeroBasedExpertLayersValidateForQwen4GsqRcoQ3k() {
        val root = tempFolder.newFolder("qwen4-gsq-rco-q3k")
        val model = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-gsq-rco-q3k", RuntimeBackend.NPU_HEXAGON))
        assertEquals(40, model.expertsLayerCount)

        File(root, model.ggufFileName).apply {
            parentFile?.mkdirs()
            writeBytes(byteArrayOf(1, 2, 3))
        }
        val expertsDir = File(root, requireNotNull(model.expertsDirectory)).apply { mkdirs() }
        File(expertsDir, "manifest.json").writeText("{}")
        for (layer in 0 until 40) {
            File(expertsDir, "layer_%03d.bin".format(Locale.ROOT, layer)).writeBytes(byteArrayOf(1))
        }
        assertNull(ModelStorage.missingExpertFile(root, model))
        assertTrue(ModelStorage.modelsExistInDir(root, model))

        val layer39 = File(expertsDir, "layer_039.bin")
        assertTrue(layer39.delete())
        assertEquals(layer39, ModelStorage.missingExpertFile(root, model))
        assertFalse(ModelStorage.modelsExistInDir(root, model))
    }

    @Test
    fun miniCpm5Q4kmValidatesTiledOnNpuAndSingleFileOnGpu() {
        val npuRoot = tempFolder.newFolder("minicpm5-q4km-npu")
        val npuModel = requireNotNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q4km", RuntimeBackend.NPU_HEXAGON))
        assertEquals("experts-htp-tiled", npuModel.expertsDirectory)
        assertEquals(27, npuModel.expertsLayerCount)
        assertFalse(ModelStorage.modelsExistInDir(npuRoot, npuModel))

        File(npuRoot, npuModel.ggufFileName).apply {
            parentFile?.mkdirs()
            writeBytes(byteArrayOf(1, 2, 3, 4))
        }
        val expertsDir = File(npuRoot, requireNotNull(npuModel.expertsDirectory)).apply { mkdirs() }
        File(expertsDir, "manifest.json").writeText("{}")
        for (layer in 1..27) {
            File(expertsDir, "layer_%03d.bin".format(Locale.ROOT, layer)).writeBytes(byteArrayOf(layer.toByte()))
        }
        assertNull(ModelStorage.missingExpertFile(npuRoot, npuModel))
        assertTrue(ModelStorage.modelsExistInDir(npuRoot, npuModel))

        val gpuRoot = tempFolder.newFolder("minicpm5-q4km-std")
        val gpuModel = requireNotNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q4km", RuntimeBackend.GPU_VULKAN))
        assertNull(gpuModel.expertsDirectory)
        assertFalse(ModelStorage.modelsExistInDir(gpuRoot, gpuModel))

        val gguf = File(gpuRoot, gpuModel.ggufFileName).apply {
            parentFile?.mkdirs()
            writeBytes(byteArrayOf(1, 2, 3, 4))
        }
        assertNotNull(gguf)
        assertNull(ModelStorage.missingExpertFile(gpuRoot, gpuModel))
        assertTrue(ModelStorage.modelsExistInDir(gpuRoot, gpuModel))
    }
}
