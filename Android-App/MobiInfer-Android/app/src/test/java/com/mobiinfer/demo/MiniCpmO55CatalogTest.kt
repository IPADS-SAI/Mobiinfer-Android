package com.mobiinfer.demo

import com.mobiinfer.demo.model.definitions.miniCpmO55SharedSidecarSha256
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
import java.nio.ByteBuffer
import java.nio.ByteOrder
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
    fun crownTiersUseLiveModelScopeMetadataAndHq3RemainsDefault() {
        val iq3 = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-iq3-nl-g16", RuntimeBackend.NPU_HEXAGON))
        assertEquals("MiniCPM-o 5.5 35B-A3B (HQ3, NPU)", iq3.displayName)
        assertEquals("model_desc_minicpm_o55_hq3", iq3.descriptionResName)
        assertEquals("models/minicpm-o55-les-hexagon.gguf", iq3.ggufFileName)
        assertEquals("models/dspark-MiniCPM-o-5_5-IQ4_NL.gguf", iq3.draftFileName)
        assertEquals("d7ee9317f5038f5575d7f9fd3b0a02aebe737b19b38a5bdc183696171c53f6b3", iq3.draftSha256)
        assertTrue(iq3.draftOptionalForInference)
        assertEquals("vision/MiniCPM-o-5-vision-F16-pad4320.gguf", iq3.mmprojFileName)
        assertEquals("IQ3_NL_G16", iq3.quant)
        assertEquals("experts", iq3.expertsDirectory)
        assertEquals(40, iq3.expertsLayerCount)
        assertEquals("fengerhu1/MiniCPM-o-5_5-35B-A3B-gguf-hq3", iq3.msRepo)
        assertEquals("IPADS-SAI/MiniCPM-o-5.5-MobiInfer", iq3.hfRepo)
        assertEquals("hq3", iq3.hfSubdir)
        assertTrue(iq3.hasRemoteSources)
        assertFalse(iq3.hasDirectUrls)
        assertTrue(ModelAdapter.canRemoteDownload(iq3))
        assertEquals("SHA256SUMS", iq3.bundleManifestFile)
        assertEquals(19_896_700_823L, iq3.totalBytes)
        assertEquals("audio/MiniCPM-o-5-audio-Q8_0.gguf", iq3.audioFileName)
        assertEquals("tts/MiniCPM-o-5-tts-Q8_0.gguf", iq3.ttsFileName)
        assertEquals("tts/projector.gguf", iq3.projectorFileName)
        assertEquals("token2wav-gguf", iq3.token2wavDir)
        assertTrue(iq3.supportsDuplex)
        assertTrue(iq3.supportsVideo)
        assertTrue(iq3.isOmni)
        assertFalse(iq3.isTts)

        val iq4 = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-iq4-nl", RuntimeBackend.NPU_HEXAGON))
        assertEquals("MiniCPM-o 5.5 35B-A3B (HQ4, NPU)", iq4.displayName)
        assertEquals("model_desc_minicpm_o55_hq4", iq4.descriptionResName)
        assertEquals("fengerhu1/MiniCPM-o-5_5-35B-A3B-gguf-hq4", iq4.msRepo)
        assertEquals("IPADS-SAI/MiniCPM-o-5.5-MobiInfer", iq4.hfRepo)
        assertEquals("hq4", iq4.hfSubdir)
        assertEquals("IQ4_NL", iq4.quant)
        assertEquals(23_923_232_251L, iq4.totalBytes)
        assertEquals("f9ea396d78b0fed09bbdab157a2ecf8ad482d0b075dcb5cf49e250ec0fa33d93", iq4.expertsManifestSha256)
        assertEquals("015ee07fe45e77bbba9d680190a9d8383fa80231f54674ba55fd1e53e2438f8d", iq3.expertsManifestSha256)
        assertEquals(iq3.draftSha256, iq4.draftSha256)
        assertEquals(iq3.mmprojFileName, iq4.mmprojFileName)
        assertEquals(iq3.audioFileName, iq4.audioFileName)
        assertEquals(iq3.ttsFileName, iq4.ttsFileName)
        assertTrue(iq4.supportsDuplex)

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
            listOf("minicpm-o-5_5-iq3-nl-g16", "minicpm-o-5_5-iq4-nl", "minicpm-o-5_5-q3k", "minicpm-o-5_5-q40"),
            omniGroup.tiers.map { it.id },
        )
        assertEquals(
            listOf(ModelTierLabelKey.IQ3_PURE_NPU, ModelTierLabelKey.IQ4_PURE_NPU, ModelTierLabelKey.Q3K_FAST, ModelTierLabelKey.Q40_HIGH),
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

    private fun writeSidecar(root: File, path: String, verified: Boolean = true): File =
        File(root, path).apply {
            parentFile?.mkdirs()
            writeText("test payload for $path")
            if (verified) ModelStorage.recordVerifiedSha256Internal(this, miniCpmO55SharedSidecarSha256.getValue(path))
        }

    @Test
    fun sharedAndSiblingSidecarsRequirePinnedDigestsAndPreferCompleteOwnFiles() {
        val models = tempFolder.newFolder("models")
        val hq4 = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-iq4-nl", RuntimeBackend.NPU_HEXAGON))
        val own = File(models, hq4.effectiveDirName).apply { mkdirs() }
        val shared = File(models, "shared/minicpm-o-5_5")
        val sibling = File(models, "minicpm-o-5_5-iq3-nl-g16")
        val vision = requireNotNull(hq4.mmprojFileName)
        val sha = miniCpmO55SharedSidecarSha256.getValue(vision)
        val siblingVision = writeSidecar(sibling, vision)
        val sharedVision = writeSidecar(shared, vision, verified = false)
        assertEquals(siblingVision.absolutePath, OmniVoiceSession.resolveOmniVisionPath(own, hq4))
        assertEquals(siblingVision.absolutePath, ModelStorage.resolveOmniVideoPath(own, hq4, "f16"))
        assertNull(ModelStorage.resolveOmniVideoPath(own, hq4, "q8_0"))
        writeSidecar(shared, vision)
        val staged = File(models, "downloads/payload/$vision")
        assertFalse(ModelStorage.reuseOmniDownloadSidecar(models, hq4, hq4.ggufFileName, sha, staged) {})
        assertFalse(ModelStorage.reuseOmniDownloadSidecar(models, hq4, vision, "0".repeat(64), staged) {})
        // A matching cached digest must not allow either fixture through fresh staging verification.
        assertFalse(ModelStorage.reuseOmniDownloadSidecar(models, hq4, vision, sha, staged) {})
        assertFalse(staged.exists())

        val localVision = writeSidecar(own, vision, verified = false)
        assertEquals(localVision.absolutePath, ModelStorage.resolveEffectiveMmprojPath(own, hq4))
        val part = File(localVision.path + ".part").apply { createNewFile() }
        assertEquals(sharedVision.absolutePath, ModelStorage.resolveEffectiveMmprojPath(own, hq4))
        assertTrue(part.delete())
        localVision.writeText("")
        assertEquals(sharedVision.absolutePath, ModelStorage.resolveEffectiveMmprojPath(own, hq4))

        assertTrue(sharedVision.delete())
        val outside = writeSidecar(tempFolder.newFolder("outside"), vision)
        Files.createSymbolicLink(sharedVision.toPath(), outside.toPath())
        File(siblingVision.path + ".part").createNewFile()
        assertNull(ModelStorage.resolveEffectiveMmprojPath(own, hq4))
    }

    @Test
    fun token2wavNt2OnlyDirectoryRequiresAnOptInAndACompleteTwoStepCache() {
        val directory = tempFolder.newFolder("token2wav")
        listOf("encoder.gguf", "flow_matching.gguf", "flow_extra.gguf", "causal_hift.gguf").forEach {
            File(directory, it).writeText("sidecar")
        }
        val nt2 = File(directory, "prompt_cache-nt2.gguf")
        val nt3 = File(directory, "prompt_cache-nt3.gguf")
        val legacy = File(directory, "prompt_cache.gguf")
        fun ready(nt: String? = "2", override: String? = null) =
            ModelStorage.hasValidToken2WavDir(directory) { OmniEngine.requestsNt2PromptCache(override, nt) }

        assertFalse(ready())
        nt2.writeText("incomplete")
        assertFalse(ready())
        writePromptCache(nt2, 3)
        assertFalse(ready())
        writePromptCache(nt2, 2)
        assertFalse(ready(nt = null))
        assertFalse(ready(override = "nt3"))
        assertTrue(ready())
        assertTrue(ready(nt = null, override = "nt2"))
        val partial = File(directory, nt2.name + ".part").apply { writeText("in progress") }
        assertFalse(ready())
        partial.delete()
        nt2.writeBytes(nt2.readBytes().dropLast(1).toByteArray())
        assertFalse(ready())
        writePromptCache(nt3, 3)
        assertTrue(ready())
        nt3.delete()
        writePromptCache(legacy, 3)
        assertTrue(ready())
    }

    private fun writePromptCache(file: File, timesteps: Int) {
        val tensors = listOf(
            "prompt_cache.spk_cb",
            "prompt_cache.conformer_cnn_cache", "prompt_cache.conformer_att_cache",
            "prompt_cache.estimator_cnn_cache", "prompt_cache.estimator_att_cache",
        )
        val buffer = ByteBuffer.allocate(1024).order(ByteOrder.LITTLE_ENDIAN)
        fun writeString(value: String) {
            val bytes = value.toByteArray()
            buffer.putLong(bytes.size.toLong()).put(bytes)
        }
        buffer.put("GGUF".toByteArray()).putInt(3).putLong(tensors.size.toLong()).putLong(1)
        writeString("mtmd.prompt_cache.n_timesteps")
        buffer.putInt(5).putInt(timesteps)
        tensors.forEachIndexed { i, name ->
            writeString(name)
            buffer.putInt(1).putLong(8).putInt(0).putLong(i * 32L)
        }
        val dataStart = (buffer.position() + 31) and -32
        file.writeBytes(buffer.array().copyOf(dataStart + tensors.size * 32))
    }

    @Test
    fun nativeViewUsesVerifiedSiblingProjectorToken2WavAndDraft() {
        val models = tempFolder.newFolder("models")
        val cache = tempFolder.newFolder("cache")
        val hq4 = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-iq4-nl", RuntimeBackend.NPU_HEXAGON))
        val own = File(models, hq4.effectiveDirName)
        val sibling = File(models, "minicpm-o-5_5-iq3-nl-g16")
        populateBaseMoeFiles(own, hq4)
        assertTrue(File(own, requireNotNull(hq4.projectorFileName)).delete())
        val tts = writeSidecar(own, requireNotNull(hq4.ttsFileName), verified = false)
        val projector = writeSidecar(sibling, requireNotNull(hq4.projectorFileName))
        val draft = writeSidecar(sibling, requireNotNull(hq4.draftFileName))
        val incompleteDraft = writeSidecar(own, requireNotNull(hq4.draftFileName), verified = false)
        File(incompleteDraft.path + ".part").createNewFile()
        val t2wFiles = listOf(
            "encoder-Q8_0.gguf", "flow_matching-Q8_0.gguf", "flow_extra-Q8_0.gguf",
            "causal_hift.gguf", "prompt_cache-nt3.gguf", "prompt_bundle_en/prompt_cache.gguf",
        ).map { writeSidecar(sibling, "token2wav-gguf/$it") }
        assertEquals(projector, ModelStorage.resolveOmniProjector(own, hq4))
        assertTrue(ModelStorage.needsIsolatedOmniDraftSearch(own, hq4))
        val matches = listOf(tts, projector, draft, File(own, hq4.ggufFileName)) + t2wFiles
        val digests = (listOf(projector, draft) + t2wFiles).associate {
            val digest = ModelStorage.computeDigest(it, "SHA-256")
            // Keep the catalog expectation for discovery of the projector and draft.
            if (it in t2wFiles) ModelStorage.recordVerifiedSha256Internal(it, digest)
            it.relativeTo(sibling).path to digest
        }
        val view = requireNotNull(
            ModelStorage.prepareOmniSidecarView(cache, own, hq4, tts, isolateLlm = true, digests = digests),
        )
        for (source in matches) {
            val root = if (source.toPath().startsWith(own.toPath())) own else sibling
            val alias = File(view, source.relativeTo(root).path)
            assertTrue(Files.isSameFile(source.toPath(), alias.toPath()))
        }
        val tokenRoot = requireNotNull(ModelStorage.resolveOmniToken2WavDir(view, hq4, digests))
        assertEquals(
            File(tokenRoot, "prompt_bundle_en/prompt_cache.gguf").absolutePath,
            OmniVoicePresetRegistry.resolveSelectedPromptCachePath(tokenRoot, "en"),
        )
    }

    @Test
    fun aliasedAndroidDataRootResolvesSharedToken2WavAndKeepsSelfContainedTierInPlace() {
        val data = tempFolder.newFolder("data")
        val user0 = File(tempFolder.root, "user0")
        Files.createSymbolicLink(user0.toPath(), data.toPath())
        val models = File(data, "com.mobiinfer.demo/files/models")
        val aliasedModels = File(user0, "com.mobiinfer.demo/files/models")
        val cache = tempFolder.newFolder("cache")
        val model = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-iq4-nl", RuntimeBackend.NPU_HEXAGON))
        val own = File(models, model.effectiveDirName)
        val aliasedOwn = File(aliasedModels, model.effectiveDirName)
        val shared = File(models, "shared/minicpm-o-5_5")
        val tokenPath = requireNotNull(model.token2wavDir)
        val tokenFiles = listOf(
            "encoder-Q8_0.gguf", "flow_matching-Q8_0.gguf", "flow_extra-Q8_0.gguf",
            "causal_hift.gguf", "prompt_cache-nt3.gguf",
        ).map { "$tokenPath/$it" }
        populateBaseMoeFiles(own, model)
        val digests = tokenFiles.associateWith { path ->
            ModelStorage.computeDigest(writeSidecar(shared, path, verified = false), "SHA-256")
        }
        assertEquals(
            File(shared, tokenPath).canonicalFile,
            ModelStorage.resolveOmniToken2WavDir(aliasedOwn, model, digests),
        )

        tokenFiles.forEach { writeSidecar(own, it, verified = false) }
        writeSidecar(own, requireNotNull(model.draftFileName), verified = false)
        val tts = writeSidecar(own, requireNotNull(model.ttsFileName), verified = false).canonicalFile
        val audio = writeSidecar(own, requireNotNull(model.audioFileName), verified = false).canonicalFile
        val vision = writeSidecar(own, requireNotNull(model.mmprojFileName), verified = false).canonicalFile
        assertFalse(ModelStorage.needsIsolatedOmniDraftSearch(aliasedOwn, model))
        assertNull(ModelStorage.prepareOmniSidecarView(cache, aliasedOwn, model, tts, audio = audio, vision = vision))
    }

    @Test
    fun cacheViewFallsBackToFileSymlinksWithoutDeletingWeights() {
        val models = tempFolder.newFolder("models")
        val cache = tempFolder.newFolder("cache")
        val model = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-iq4-nl", RuntimeBackend.NPU_HEXAGON))
        val root = File(models, model.effectiveDirName)
        populateBaseMoeFiles(root, model)
        val tts = writeSidecar(root, requireNotNull(model.ttsFileName), verified = false)
        val paths = listOf(
            "encoder-Q8_0.gguf", "flow_matching-Q8_0.gguf", "flow_extra-Q8_0.gguf",
            "causal_hift.gguf", "prompt_cache-nt3.gguf", "README.md", "prompt_bundle_zh/prompt_meta.json",
            "prompt_bundle_en/prompt_cache.gguf",
        )
        paths.forEach { writeSidecar(root, "token2wav-gguf/$it", verified = false) }
        val denyHardLinks: (File, File) -> Boolean = { _, _ -> false }
        assertNull(ModelStorage.prepareOmniSidecarView(cache, root, model, tts, hardLink = denyHardLinks))

        val originals = root.walkTopDown().filter(File::isFile).associateWith { it.readBytes().toList() }
        val view = requireNotNull(
            ModelStorage.prepareOmniSidecarView(cache, root, model, tts, isolateLlm = true, hardLink = denyHardLinks),
        )
        val linkedPaths = paths.map { "token2wav-gguf/$it" } +
            listOf(model.ggufFileName, requireNotNull(model.projectorFileName), requireNotNull(model.ttsFileName))
        for (path in linkedPaths) {
            val alias = File(view, path)
            assertTrue(Files.isSymbolicLink(alias.toPath()))
            assertEquals(originals.getValue(File(root, path)), alias.readBytes().toList())
        }
        val sourceToken2Wav = File(root, "token2wav-gguf")
        val stagedToken2Wav = File(view, "token2wav-gguf")
        val selected = requireNotNull(OmniVoicePresetRegistry.resolveSelectedPromptCachePath(sourceToken2Wav, "en"))
        val stagedPreset = OmniVoicePresetRegistry.stagePromptCache(sourceToken2Wav, stagedToken2Wav, File(selected))
        assertEquals(File(stagedToken2Wav, "prompt_bundle_en/prompt_cache.gguf"), stagedPreset)
        assertTrue(Files.isSymbolicLink(stagedPreset.toPath()))
        assertTrue(Files.isSameFile(File(selected).toPath(), stagedPreset.toPath()))
        Files.createSymbolicLink(File(view, "unexpected-dir-link").toPath(), root.toPath())
        assertTrue(ModelStorage.deleteDirectoryTreeSafe(view))
        originals.forEach { (file, expected) -> assertEquals(expected, file.readBytes().toList()) }
    }

    @Test
    fun stagedSidecarRejectsStaleDonorDigest() {
        val root = tempFolder.newFolder()
        val source = File(root, "source").apply { writeText("good") }
        val digest = requireNotNull(ModelStorage.cachedSha256(source))
        val timestamp = source.lastModified()
        source.writeText("evil")
        assertTrue(source.setLastModified(timestamp))
        assertEquals(digest, ModelStorage.cachedSha256(source))
        val staged = File(root, "staged")
        assertFalse(ModelStorage.linkVerifiedOmniSidecar(source, staged, digest) {})
        assertFalse(staged.exists())
    }

    @Test
    fun token2wavScanRecoversDonorRenamesAfterProcessDeath() {
        checkToken2wavScanRecoversRenames(false)
    }

    @Test
    fun token2wavScanRecoversLegacyUuidStagingAfterProcessDeath() {
        checkToken2wavScanRecoversRenames(true)
    }

    @Test
    fun token2wavScanReplacesConflictingLegacyBackupWithVerifiedStage() {
        val models = tempFolder.newFolder("models")
        val model = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-iq4-nl", RuntimeBackend.NPU_HEXAGON))
        val modelDir = File(models, model.effectiveDirName)
        val tokenDir = requireNotNull(model.token2wavDir)
        val paths = listOf("encoder-Q8_0.gguf", "flow_matching-Q8_0.gguf", "flow_extra-Q8_0.gguf",
            "causal_hift.gguf", "prompt_cache-nt3.gguf").map { "$tokenDir/$it" }
        val shared = File(models, "shared/minicpm-o-5_5")
        val stage = File(shared, ".token2wav-12345678-1234-4321-9876-123456789abc")
        val backup = File(shared, "${stage.name}.backup")
        val bundle = File(shared, "token2wav-bundle")
        paths.forEach { writeSidecar(stage, it, verified = false) }
        val digests = paths.associateWith { ModelStorage.computeDigest(File(stage, it), "SHA-256") }
        File(backup, paths.first()).apply {
            parentFile?.mkdirs()
            writeText("invalid encoder")
        }
        File(backup, "existing").writeText("backup")

        repeat(2) {
            assertEquals(File(bundle, tokenDir), ModelStorage.resolveOmniToken2WavDir(modelDir, model, digests))
            for ((path, digest) in digests) {
                assertEquals(digest, ModelStorage.computeDigest(File(bundle, path), "SHA-256"))
            }
            assertEquals("backup", File(bundle, "existing").readText())
            assertFalse(stage.exists())
            assertFalse(backup.exists())
        }
    }

    private fun checkToken2wavScanRecoversRenames(legacy: Boolean) {
        val models = tempFolder.newFolder("models")
        val donorModel = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-iq3-nl-g16", RuntimeBackend.NPU_HEXAGON))
        val siblingModel = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-iq4-nl", RuntimeBackend.NPU_HEXAGON))
        val donor = File(models, donorModel.effectiveDirName)
        val sibling = File(models, siblingModel.effectiveDirName)
        val tokenDir = requireNotNull(donorModel.token2wavDir)
        val paths = listOf("encoder-Q8_0.gguf", "flow_matching-Q8_0.gguf", "flow_extra-Q8_0.gguf",
            "causal_hift.gguf", "prompt_cache-nt3.gguf").map { "$tokenDir/$it" }
        paths.forEach { writeSidecar(donor, it, verified = false) }
        val digests = paths.associateWith { ModelStorage.computeDigest(File(donor, it), "SHA-256") }
        val shared = File(models, "shared/minicpm-o-5_5")
        val stageName = if (legacy) ".token2wav-12345678-1234-4321-9876-123456789abc"
            else ".token2wav-delete-${donor.name}"
        val staging = File(shared, stageName)
        val backup = File(shared, "${staging.name}.backup").apply {
            mkdirs()
            File(this, "existing").writeText("backup")
        }
        val original = File(donor, paths.first())
        val staged = File(staging, paths.first()).apply { parentFile?.mkdirs() }
        assertTrue(original.renameTo(staged))
        assertFalse(original.exists())

        repeat(2) {
            assertEquals(File(donor, tokenDir), ModelStorage.resolveOmniToken2WavDir(sibling, siblingModel, digests))
            assertEquals(digests.getValue(paths.first()), ModelStorage.computeDigest(original, "SHA-256"))
            assertEquals("backup", File(shared, "token2wav-bundle/existing").readText())
            assertFalse(staging.exists())
            assertFalse(backup.exists())
        }
    }

    @Test
    fun deletingOneTierMovesVerifiedAssetsAndRollsBackWhenHardLinksAreDenied() {
        val models = tempFolder.newFolder("models")
        val hq3 = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-iq3-nl-g16", RuntimeBackend.NPU_HEXAGON))
        val hq4 = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-iq4-nl", RuntimeBackend.NPU_HEXAGON))
        val donor = File(models, hq3.effectiveDirName)
        val sibling = File(models, hq4.effectiveDirName)
        populateBaseMoeFiles(sibling, hq4)
        val paths = listOf(
            requireNotNull(hq4.mmprojFileName), requireNotNull(hq4.audioFileName), requireNotNull(hq4.ttsFileName),
            requireNotNull(hq4.draftFileName), "token2wav-gguf/encoder-Q8_0.gguf",
            "token2wav-gguf/flow_matching-Q8_0.gguf", "token2wav-gguf/flow_extra-Q8_0.gguf",
            "token2wav-gguf/causal_hift.gguf", "token2wav-gguf/prompt_cache-nt3.gguf",
        )
        paths.forEach { writeSidecar(donor, it) }
        assertEquals(File(donor, "token2wav-gguf"), ModelStorage.resolveOmniToken2WavDir(sibling, hq4))
        assertEquals(File(donor, hq4.draftFileName!!), ModelStorage.resolveOmniDraftPath(sibling, hq4))
        val audio = requireNotNull(hq4.audioFileName)
        val reused = File(sibling, audio)
        assertTrue(ModelStorage.linkOmniSidecar(File(donor, audio), reused))
        assertTrue(Files.isSameFile(File(donor, audio).toPath(), reused.toPath()))

        val blockedPath = "token2wav-gguf/flow_matching-Q8_0.gguf"
        val partial = File(sibling, "$blockedPath.part").apply {
            parentFile?.mkdirs()
            writeText("unfinished")
        }
        val digests = paths.associateWith { path ->
            ModelStorage.computeDigest(File(donor, path), "SHA-256").also {
                ModelStorage.recordVerifiedSha256Internal(File(donor, path), it)
            }
        }
        val tokenPath = requireNotNull(hq4.token2wavDir)
        val shared = File(models, "shared/minicpm-o-5_5")
        val bundle = File(shared, "token2wav-bundle/$tokenPath")
        val donorFlow = File(donor, blockedPath)
        val originalFlow = donorFlow.readText()
        val originalMtime = donorFlow.lastModified()
        donorFlow.writeText("!".repeat(originalFlow.length))
        assertTrue(donorFlow.setLastModified(originalMtime))
        val denyHardLinks: (File, File) -> Boolean = { _, _ -> false }
        val donorEncoder = File(donor, "$tokenPath/encoder-Q8_0.gguf")
        val encoderInode = Files.readAttributes(
            donorEncoder.toPath(), java.nio.file.attribute.BasicFileAttributes::class.java,
        ).fileKey()
        assertNotNull(encoderInode)
        assertFalse(ModelStorage.deleteCatalogDirectory(donor, hq3, digests, denyHardLinks))
        assertTrue(donorEncoder.isFile)
        assertTrue(donorFlow.exists())
        assertFalse(bundle.exists())
        assertTrue(shared.listFiles().isNullOrEmpty())
        donorFlow.writeText(originalFlow)
        assertTrue(donorFlow.setLastModified(originalMtime))

        assertTrue(ModelStorage.deleteCatalogDirectory(donor, hq3, digests, denyHardLinks))
        assertFalse(donor.exists())
        assertEquals(
            encoderInode,
            Files.readAttributes(
                File(bundle, donorEncoder.name).toPath(), java.nio.file.attribute.BasicFileAttributes::class.java,
            ).fileKey(),
        )
        assertEquals("unfinished", partial.readText())
        assertEquals(bundle, ModelStorage.resolveOmniToken2WavDir(sibling, hq4, digests))
        assertTrue(paths.filter { it.startsWith("$tokenPath/") }.all { File(bundle.parentFile, it).length() > 0L })
        assertFalse(File(sibling, "$tokenPath/encoder-Q8_0.gguf").exists())
        assertTrue(File(shared, hq4.draftFileName!!).isFile)
        assertTrue(ModelStorage.deleteCatalogDirectory(sibling, hq4, digests))
        assertFalse(shared.exists())
    }
    @Test
    fun stagedSidecarPinsTheInodeAndRejectsTheReplacementDespiteTheDonorCache() {
        val root = tempFolder.newFolder("weights")
        val source = File(root, "source.gguf").apply { writeText("good") }
        val good = ModelStorage.computeDigest(source, "SHA-256")
        val staged = File(root, "stage/linked.gguf")
        val replacement = File(root, "replacement.gguf").apply { writeText("evil") }
        val originalMtime = source.lastModified()
        assertTrue(replacement.setLastModified(originalMtime))
        ModelStorage.recordVerifiedSha256Internal(source, good)

        var swapped = false
        assertTrue(ModelStorage.linkVerifiedOmniSidecar(source, staged, good) {
            if (!swapped) {
                assertTrue(replacement.renameTo(source))
                swapped = true
            }
        })
        assertEquals("good", staged.readText())
        assertEquals("evil", source.readText())
        assertEquals(good, ModelStorage.cachedSha256(source))
        val rejected = File(root, "stage/rejected.gguf")
        assertFalse(ModelStorage.linkVerifiedOmniSidecar(source, rejected, good))
        assertFalse(rejected.exists())
    }

    @Test
    fun startupReapsAbandonedOmniViewsOnceWithoutFollowingSymlinks() {
        val cache = tempFolder.newFolder("cache")
        val model = tempFolder.newFile("weights.gguf").apply { writeText("weights") }
        val abandoned = File(cache, "omni-sidecars-abandoned").apply { mkdir() }
        Files.createLink(File(abandoned, "link.gguf").toPath(), model.toPath())
        val outside = tempFolder.newFolder("outside")
        val protected = File(outside, "file").apply { writeText("protected") }
        Files.createSymbolicLink(File(cache, "omni-sidecars-unsafe").toPath(), outside.toPath())
        val other = File(cache, "other").apply { mkdir() }

        ModelStorage.reapAbandonedOmniSidecarViews(cache)
        assertFalse(abandoned.exists())
        assertFalse(File(cache, "omni-sidecars-unsafe").exists())
        assertEquals("weights", model.readText())
        assertEquals("protected", protected.readText())
        assertTrue(other.exists())
        val live = File(cache, "omni-sidecars-live").apply { mkdir() }
        ModelStorage.reapAbandonedOmniSidecarViews(cache)
        assertTrue(live.exists())
    }

}
