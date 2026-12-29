package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.file.Files
import java.util.Locale

class MiniCpmO55CatalogTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun populateBaseMoeFiles(root: File, model: ModelInfo): Long {
        val gguf = File(root, model.ggufFileName).apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(128) { 1 })
        }
        val expertsDir = File(root, requireNotNull(model.expertsDirectory)).apply { mkdirs() }
        val manifest = File(expertsDir, "manifest.json").apply { writeText("{}") }
        var expertsBytes = manifest.length()
        for (layer in 0 until model.expertsLayerCount) {
            val f = File(expertsDir, "layer_%03d.bin".format(Locale.ROOT, layer)).apply {
                writeBytes(ByteArray(16) { 2 })
            }
            expertsBytes += f.length()
        }
        val proj = File(root, requireNotNull(model.projectorFileName)).apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(24) { 3 })
        }
        return gguf.length() + expertsBytes + proj.length()
    }

    @Test
    fun pureNpuIq3TierIsFirstDefaultAndStrictlyLocalOnlyWithHq4DsparkDraft() {
        val iq3 = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-iq3-nl-g16", RuntimeBackend.NPU_HEXAGON))
        assertEquals("MiniCPM-o 5.5 35B-A3B (HQ3, NPU)", iq3.displayName)
        assertEquals("model_desc_v47_npu", iq3.descriptionResName)
        assertEquals("models/minicpm-o55-les-hexagon.gguf", iq3.ggufFileName)
        assertEquals("models/dspark-MiniCPM-o-5_5-IQ4_NL.gguf", iq3.draftFileName)
        assertEquals("b2bf233825e05e90294f7fc409a9c495758d6f36661e5d7f0af359dc1856412c", iq3.draftSha256)
        assertTrue(iq3.draftOptionalForInference)
        assertEquals("vision/MiniCPM-o-5-vision-F16-pad4320.gguf", iq3.mmprojFileName)
        assertEquals("IQ3_NL_G16", iq3.quant)
        assertEquals("experts", iq3.expertsDirectory)
        assertEquals(40, iq3.expertsLayerCount)
        assertNull("minicpm-o-5_5-iq3-nl-g16 must stay 100% local-only (msRepo = null)", iq3.msRepo)
        assertNull("minicpm-o-5_5-iq3-nl-g16 must stay 100% local-only (hfRepo = null)", iq3.hfRepo)
        assertFalse(iq3.hasRemoteSources)
        assertFalse(iq3.hasDirectUrls)
        assertFalse(ModelAdapter.canRemoteDownload(iq3))
        assertEquals("SHA256SUMS", iq3.bundleManifestFile)
        assertEquals(19_200_000_000L, iq3.totalBytes)
        assertEquals("audio/MiniCPM-o-5-audio-Q8_0.gguf", iq3.audioFileName)
        assertEquals("tts/MiniCPM-o-5-tts-Q8_0.gguf", iq3.ttsFileName)
        assertEquals("tts/projector.gguf", iq3.projectorFileName)
        assertEquals("token2wav-gguf", iq3.token2wavDir)
        assertTrue(iq3.supportsDuplex)
        assertTrue(iq3.supportsVideo)
        assertTrue(iq3.isOmni)
        assertFalse(iq3.isTts)

        // Q3_K and Q4_0 Omni tiers also upgrade to DSpark IQ4_NL while keeping draftOptionalForInference = true
        for (id in listOf("minicpm-o-5_5-q3k", "minicpm-o-5_5-q40")) {
            val tier = requireNotNull(ModelInfo.findModelFor(id, RuntimeBackend.NPU_HEXAGON))
            assertEquals("models/dspark-MiniCPM-o-5_5-IQ4_NL.gguf", tier.draftFileName)
            assertEquals("b2bf233825e05e90294f7fc409a9c495758d6f36661e5d7f0af359dc1856412c", tier.draftSha256)
            assertTrue(tier.draftOptionalForInference)
            assertNull(tier.msRepo)
        }

        // Family grouping places Pure-NPU IQ3 first as the recommended default tier
        val npuChat = ModelInfo.availableModelsFor(RuntimeBackend.NPU_HEXAGON).filter { !it.isImage }
        val omniGroup = ModelFamilyGroup.group(npuChat).first { it.familyId == "minicpm-o-5.5" }
        assertEquals("MiniCPM-o 5.5 35B-A3B", omniGroup.title)
        assertEquals("NPU", omniGroup.backendBadge)
        assertEquals(
            listOf("minicpm-o-5_5-iq3-nl-g16", "minicpm-o-5_5-q3k", "minicpm-o-5_5-q40"),
            omniGroup.tiers.map { it.id },
        )
        assertEquals(
            listOf(ModelTierLabelKey.IQ3_PURE_NPU, ModelTierLabelKey.Q3K_FAST, ModelTierLabelKey.Q40_HIGH),
            omniGroup.tiers.map { ModelFamilyGroup.tierLabelKeyFor(it) },
        )
        assertEquals(
            "minicpm-o-5_5-iq3-nl-g16",
            ModelFamilyGroup.resolveActiveTier(omniGroup, null, "other-model", emptyMap()).id,
        )
        val existingQ3kReady = mapOf("minicpm-o-5_5-q3k" to ModelRowUi(state = ModelRowState.READY))
        assertEquals(
            "minicpm-o-5_5-q3k",
            ModelFamilyGroup.resolveActiveTier(omniGroup, null, "other-model", existingQ3kReady).id,
        )
    }

    @Test
    fun resolveEffectiveSidecarsPrefersPad4320AndQ80WithCleanWave1F16Fallback() {
        val iq3 = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-iq3-nl-g16", RuntimeBackend.NPU_HEXAGON))
        val q3k = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-q3k", RuntimeBackend.NPU_HEXAGON))
        val textModel = requireNotNull(ModelInfo.findModelFor("qwen3-30b-a3b", RuntimeBackend.NPU_HEXAGON))
        val root = tempFolder.newFolder("omni-sidecars")

        assertNull(ModelStorage.resolveEffectiveOmniAudioPath(root, textModel))
        assertNull(ModelStorage.resolveEffectiveOmniTtsPath(root, textModel))
        assertNull(ModelStorage.resolveEffectiveMmprojPath(root, iq3))
        assertNull(ModelStorage.resolveEffectiveOmniAudioPath(root, iq3))
        assertNull(ModelStorage.resolveEffectiveOmniTtsPath(root, iq3))

        // 1. Legacy Wave-1 F16 sidecars satisfy BOTH q3k and iq3-nl-g16
        val visionF16 = File(root, "vision/MiniCPM-o-5-vision-F16.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(byteArrayOf(1, 2, 3))
        }
        val audioF16 = File(root, "audio/MiniCPM-o-5-audio-F16.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(byteArrayOf(4, 5, 6))
        }
        val ttsF16 = File(root, "tts/MiniCPM-o-5-tts-F16.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(byteArrayOf(7, 8, 9))
        }

        for (model in listOf(iq3, q3k)) {
            assertEquals(visionF16.absolutePath, ModelStorage.resolveEffectiveMmprojPath(root, model))
            assertNull(model.missingRequiredMmprojFile(root))
            assertEquals(audioF16.absolutePath, ModelStorage.resolveEffectiveOmniAudioPath(root, model))
            assertEquals(ttsF16.absolutePath, ModelStorage.resolveEffectiveOmniTtsPath(root, model))
        }

        // 2. Partial (.part) or 0-byte quantized files are ignored and fall back to complete F16
        val visionPad = File(root, "vision/MiniCPM-o-5-vision-F16-pad4320.gguf").apply {
            writeBytes(byteArrayOf(10, 11))
        }
        val visionPadPart = File(visionPad.path + ".part").apply { writeBytes(byteArrayOf(1)) }
        val audioQ8 = File(root, "audio/MiniCPM-o-5-audio-Q8_0.gguf").apply { createNewFile() } // 0-byte
        val ttsQ8 = File(root, "tts/MiniCPM-o-5-tts-Q8_0.gguf").apply { writeBytes(byteArrayOf(12, 13)) }
        val ttsQ8Part = File(ttsQ8.path + ".part").apply { writeBytes(byteArrayOf(1)) }

        for (model in listOf(iq3, q3k)) {
            assertEquals(visionF16.absolutePath, ModelStorage.resolveEffectiveMmprojPath(root, model))
            assertEquals(audioF16.absolutePath, ModelStorage.resolveEffectiveOmniAudioPath(root, model))
            assertEquals(ttsF16.absolutePath, ModelStorage.resolveEffectiveOmniTtsPath(root, model))
        }

        // 3. Once pad4320 and Q8_0 sidecars are complete, BOTH iq3 and q3k auto-prefer them over F16
        assertTrue(visionPadPart.delete())
        audioQ8.writeBytes(byteArrayOf(14, 15, 16))
        assertTrue(ttsQ8Part.delete())

        for (model in listOf(iq3, q3k)) {
            assertEquals(visionPad.absolutePath, ModelStorage.resolveEffectiveMmprojPath(root, model))
            assertEquals(audioQ8.absolutePath, ModelStorage.resolveEffectiveOmniAudioPath(root, model))
            assertEquals(ttsQ8.absolutePath, ModelStorage.resolveEffectiveOmniTtsPath(root, model))
        }

        // 4. Removing F16 leaves pure quantized/pad4320 bundle resolving cleanly for both tiers
        assertTrue(visionF16.delete())
        assertTrue(audioF16.delete())
        assertTrue(ttsF16.delete())
        for (model in listOf(iq3, q3k)) {
            assertEquals(visionPad.absolutePath, ModelStorage.resolveEffectiveMmprojPath(root, model))
            assertEquals(audioQ8.absolutePath, ModelStorage.resolveEffectiveOmniAudioPath(root, model))
            assertEquals(ttsQ8.absolutePath, ModelStorage.resolveEffectiveOmniTtsPath(root, model))
        }
    }

    @Test
    fun modelsExistAndToken2WavAcceptQuantizedNt4Nt6SymlinkedAndLegacyWave1Bundles() {
        val iq3 = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-iq3-nl-g16", RuntimeBackend.NPU_HEXAGON))
        val q3k = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-q3k", RuntimeBackend.NPU_HEXAGON))

        // Case A: Wave-4 Pure-NPU IQ3 bundle with internal symlinks + pad4320 + Q8_0 + nt4/nt6 Token2Wav
        val iq3Root = tempFolder.newFolder("minicpm-o-5_5-iq3-nl-g16")
        val modelsDir = File(iq3Root, "models").apply { mkdirs() }
        val realDense = File(modelsDir, "o5-llm-purenpu-iq3g16-les.gguf").apply {
            writeBytes(ByteArray(128) { 5 })
        }
        val tiledExperts = File(iq3Root, "experts-htp-tiled").apply { mkdirs() }
        val entriesJson = buildString {
            append("""{"entries":[""")
            for (layer in 0 until 40) {
                if (layer > 0) append(',')
                val shard = "layer_%03d.htp".format(Locale.ROOT, layer)
                File(tiledExperts, shard).writeBytes(ByteArray(16) { 6 })
                append("""{"tensor_family":"ffn_gate_exps","repacked_file":"$shard"}""")
            }
            append("]}")
        }
        File(tiledExperts, "manifest.json").writeText(entriesJson)

        var symlinksCreated = true
        try {
            Files.createSymbolicLink(File(modelsDir, "minicpm-o55-les-hexagon.gguf").toPath(), realDense.toPath())
            Files.createSymbolicLink(File(iq3Root, "experts").toPath(), tiledExperts.toPath())
        } catch (_: UnsupportedOperationException) {
            symlinksCreated = false
        } catch (_: SecurityException) {
            symlinksCreated = false
        }
        if (!symlinksCreated) {
            realDense.copyTo(File(modelsDir, "minicpm-o55-les-hexagon.gguf"), overwrite = true)
            tiledExperts.copyRecursively(File(iq3Root, "experts"), overwrite = true)
        }

        File(iq3Root, "vision/MiniCPM-o-5-vision-F16-pad4320.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(64) { 7 })
        }
        File(iq3Root, "audio/MiniCPM-o-5-audio-Q8_0.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(48) { 8 })
        }
        File(iq3Root, "tts/MiniCPM-o-5-tts-Q8_0.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(40) { 9 })
        }
        File(iq3Root, "tts/projector.gguf").writeBytes(ByteArray(16) { 10 })

        val t2w = File(iq3Root, "token2wav-gguf").apply { mkdirs() }
        val encF16 = File(t2w, "encoder-F16.gguf").apply { writeBytes(ByteArray(32) { 1 }) }
        val flowQ8 = File(t2w, "flow_matching-Q8_0.gguf").apply { writeBytes(ByteArray(32) { 2 }) }
        val extraQ8 = File(t2w, "flow_extra-Q8_0.gguf").apply { writeBytes(ByteArray(16) { 3 }) }
        File(t2w, "causal_hift.gguf").writeBytes(ByteArray(24) { 4 })
        val cacheNt4 = File(t2w, "prompt_cache-nt4.gguf").apply { writeBytes(ByteArray(12) { 5 }) }

        assertTrue(ModelStorage.hasValidToken2WavDir(t2w))
        assertTrue(ModelStorage.modelsExistInDir(iq3Root, iq3))
        assertTrue(ModelStorage.modelsExistInDir(iq3Root, q3k))

        // Switch encoder-F16 -> encoder-Q8_0, flow_matching-Q8_0 -> flow_matching-F16, prompt_cache-nt4 -> prompt_cache-nt6
        assertTrue(encF16.delete())
        assertFalse(ModelStorage.hasValidToken2WavDir(t2w))
        File(t2w, "encoder-Q8_0.gguf").writeBytes(ByteArray(32) { 1 })
        assertTrue(ModelStorage.hasValidToken2WavDir(t2w))

        assertTrue(flowQ8.delete())
        assertFalse(ModelStorage.hasValidToken2WavDir(t2w))
        File(t2w, "flow_matching-F16.gguf").writeBytes(ByteArray(32) { 2 })
        assertTrue(ModelStorage.hasValidToken2WavDir(t2w))

        assertTrue(cacheNt4.delete())
        assertFalse(ModelStorage.hasValidToken2WavDir(t2w))
        val cacheNt6 = File(t2w, "prompt_cache-nt6.gguf").apply { writeBytes(ByteArray(12) { 6 }) }
        assertTrue(ModelStorage.hasValidToken2WavDir(t2w))

        // Partial .part marker on only prompt cache must reject incomplete Token2Wav dir
        val nt6Part = File(cacheNt6.path + ".part").apply { writeBytes(byteArrayOf(1)) }
        assertFalse(ModelStorage.hasValidToken2WavDir(t2w))
        assertTrue(nt6Part.delete())
        assertTrue(ModelStorage.hasValidToken2WavDir(t2w))

        assertTrue(extraQ8.delete())
        assertFalse(ModelStorage.hasValidToken2WavDir(t2w))
        File(t2w, "flow_extra.gguf").writeBytes(ByteArray(16) { 3 })
        assertTrue(ModelStorage.hasValidToken2WavDir(t2w))

        // Case B: Existing Wave-1 q3k bundle with ONLY legacy F16 sidecars + legacy Q8_0 DSpark draft
        val legacyRoot = tempFolder.newFolder("minicpm-o-5_5-q3k-legacy")
        val baseBytes = populateBaseMoeFiles(legacyRoot, q3k)
        File(legacyRoot, "models/dspark-MiniCPM-o-5_5-Q8_0.gguf").writeBytes(ByteArray(20) { 11 })
        File(legacyRoot, "vision/MiniCPM-o-5-vision-F16.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(50) { 12 })
        }
        File(legacyRoot, "audio/MiniCPM-o-5-audio-F16.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(40) { 13 })
        }
        File(legacyRoot, "tts/MiniCPM-o-5-tts-F16.gguf").apply {
            parentFile?.mkdirs()
            writeBytes(ByteArray(30) { 14 })
        }
        val legacyT2w = File(legacyRoot, "token2wav-gguf").apply { mkdirs() }
        File(legacyT2w, "encoder.gguf").writeBytes(ByteArray(20) { 1 })
        File(legacyT2w, "flow_matching.gguf").writeBytes(ByteArray(20) { 2 })
        File(legacyT2w, "flow_extra.gguf").writeBytes(ByteArray(10) { 3 })
        File(legacyT2w, "causal_hift.gguf").writeBytes(ByteArray(15) { 4 })
        File(legacyT2w, "prompt_cache.gguf").writeBytes(ByteArray(10) { 5 })

        // Even though catalog draftFileName is now dspark-MiniCPM-o-5_5-IQ4_NL.gguf,
        // draftOptionalForInference = true keeps existing Q8_0-draft Wave-1 installs runnable!
        assertNull(q3k.missingRequiredDraftFile(legacyRoot))
        assertTrue(ModelStorage.modelsExistInDir(legacyRoot, q3k))
        assertTrue(ModelStorage.modelsExistInDir(legacyRoot, iq3))
        assertEquals(
            baseBytes + 50L + 40L + 30L + 20L + 20L + 10L + 15L + 10L,
            ModelStorage.bundlePayloadBytes(legacyRoot, iq3),
        )
        if (symlinksCreated) {
            Assume.assumeTrue(true)
        }
    }
}
