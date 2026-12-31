package com.mobiinfer.demo

import com.mobiinfer.demo.model.ModelSource
import com.mobiinfer.demo.model.PackageFile
import com.mobiinfer.demo.model.StandardGgufPackage
import com.mobiinfer.demo.model.singleModel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.lang.reflect.Modifier
import java.util.Locale

class OmniModelCatalogTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun miniCpmO55VariantsAreRegisteredWithExpectedOmniAndDuplexMetadata() {
        val expectedIds = listOf("minicpm-o-5_5-iq3-nl-g16", "minicpm-o-5_5-iq4-nl", "minicpm-o-5_5-q3k", "minicpm-o-5_5-q40")
        for (id in expectedIds) {
            val raw = ModelInfo.AVAILABLE_MODELS.firstOrNull { it.id == id }
            assertNotNull("$id must be registered in AVAILABLE_MODELS", raw)

            val npu = ModelInfo.findModelFor(id, RuntimeBackend.NPU_HEXAGON)
            assertNotNull("$id must be supported on NPU_HEXAGON", npu)
            requireNotNull(npu)

            assertTrue("$id must have isOmni == true", npu.isOmni)
            assertFalse("$id must NOT be routed as VoxCPM2 isTts", npu.isTts)
            assertFalse("$id must have isTextOnly == false", npu.isTextOnly)
            assertFalse("$id must have isImage == false", npu.isImage)
            assertTrue("$id must have supportsVideo == true", npu.supportsVideo)
            assertTrue("$id must have supportsDuplex == true", npu.supportsDuplex)
            assertTrue("$id must have supportsThinking == true", npu.supportsThinking)
            assertEquals(32768, npu.maxContextSize)

            assertEquals("models/minicpm-o55-les-hexagon.gguf", npu.ggufFileName)
            assertEquals("models/dspark-MiniCPM-o-5_5-IQ4_NL.gguf", npu.draftFileName)
            val crown = id.startsWith("minicpm-o-5_5-iq")
            val draftSha = if (crown) "d7ee9317f5038f5575d7f9fd3b0a02aebe737b19b38a5bdc183696171c53f6b3"
                else "b2bf233825e05e90294f7fc409a9c495758d6f36661e5d7f0af359dc1856412c"
            assertEquals(draftSha, npu.draftSha256)
            assertTrue(npu.draftOptionalForInference)
            assertEquals("experts", npu.expertsDirectory)
            assertEquals(40, npu.expertsLayerCount)
            if (crown) {
                assertEquals("vision/MiniCPM-o-5-vision-F16-pad4320.gguf", npu.mmprojFileName)
                assertEquals("audio/MiniCPM-o-5-audio-Q8_0.gguf", npu.audioFileName)
                assertEquals("tts/MiniCPM-o-5-tts-Q8_0.gguf", npu.ttsFileName)
            } else {
                assertEquals("vision/MiniCPM-o-5-vision-F16.gguf", npu.mmprojFileName)
                assertEquals("audio/MiniCPM-o-5-audio-F16.gguf", npu.audioFileName)
                assertEquals("tts/MiniCPM-o-5-tts-F16.gguf", npu.ttsFileName)
            }
            assertEquals("tts/projector.gguf", npu.projectorFileName)
            assertEquals("token2wav-gguf", npu.token2wavDir)
            assertNull("$id must leave acousticFileName null to avoid VoxCPM2 collision", npu.acousticFileName)
            assertEquals(55, ModelStorage.inferMinicpmvVersion(npu))
            assertTrue("$id must declare positive installedBytes", npu.installedBytes > 0L)
            assertNotNull(
                "$id descriptionResName must map to a valid ModelDescriptionKey",
                ModelDescriptionKey.fromResName(npu.descriptionResName),
            )

            assertEquals(crown, npu.hasRemoteSources)
            assertFalse("$id must have hasDirectUrls == false", npu.hasDirectUrls)
            assertEquals(crown, ModelAdapter.canRemoteDownload(npu))
            assertEquals(crown, ModelAdapter.shouldCommitSelectionOnClick(npu, ModelRowState.NOT_DOWNLOADED))
            assertTrue(
                "$id must commit selection when READY on disk",
                ModelAdapter.shouldCommitSelectionOnClick(npu, ModelRowState.READY),
            )

            // Hexagon-only NPU bundles stay hidden on Vulkan GPU / CPU.
            assertNull(ModelInfo.findModelFor(id, RuntimeBackend.GPU_VULKAN))
            assertNull(ModelInfo.findModelFor(id, RuntimeBackend.CPU))
        }
    }

    @Test
    fun miniCpmO55GroupsIntoMultiTierFamilyCard() {
        val npuChat = ModelInfo.availableModelsFor(RuntimeBackend.NPU_HEXAGON)
            .filter { !it.isImage }
        val groups = ModelFamilyGroup.group(npuChat)
        val omniGroup = groups.firstOrNull { it.familyId == "minicpm-o-5.5" }
        assertNotNull("Expected minicpm-o-5.5 family card", omniGroup)
        requireNotNull(omniGroup)

        assertEquals("MiniCPM-o 5.5 35B-A3B", omniGroup.title)
        assertEquals("NPU", omniGroup.backendBadge)
        assertTrue(omniGroup.isMultiTier)
        assertEquals(
            listOf("minicpm-o-5_5-iq3-nl-g16", "minicpm-o-5_5-iq4-nl", "minicpm-o-5_5-q3k", "minicpm-o-5_5-q40"),
            omniGroup.tiers.map { it.id },
        )
        for (tier in omniGroup.tiers) {
            assertNotNull(
                "Missing tier label resource for ${tier.id}",
                ModelFamilyGroup.tierLabelResNameFor(tier),
            )
        }
    }

    @Test
    fun chatModelChoicesKeepsOmniDistinctFromTtsAndExposesDuplexBadge() {
        val omni = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-q3k", RuntimeBackend.NPU_HEXAGON))
        val voxTts = ModelInfo(
            singleModel(
                "voxcpm2-test",
                "VoxCPM2",
                StandardGgufPackage(
                    quant = "F16",
                    description = ModelDescriptionKey.V47_NPU,
                    gguf = PackageFile("base.gguf"),
                    source = ModelSource(),
                    acoustic = PackageFile("acoustic.gguf"),
                ),
            ),
            RuntimeBackend.CPU,
        )
        val choices = chatModelChoices(
            models = listOf(omni, voxTts),
            isInstalled = { true },
            hasDiskVision = { it.id == omni.id },
        )

        val omniChoice = choices.first { it.model.id == omni.id }
        val ttsChoice = choices.first { it.model.id == voxTts.id }

        assertEquals(R.string.model_option_vision, omniChoice.modality)
        assertEquals(R.string.model_option_video, omniChoice.video)
        assertTrue(omniChoice.isOmni)
        assertTrue(omniChoice.supportsDuplex)
        assertEquals("Omni · Full-Duplex", omniChoice.omniBadgeLabel())

        assertEquals(R.string.model_option_speech, ttsChoice.modality)
        assertNull(ttsChoice.video)
        assertFalse(ttsChoice.isOmni)
        assertFalse(ttsChoice.supportsDuplex)
        assertNull(ttsChoice.omniBadgeLabel())
    }

    @Test
    fun modelStorageValidatesOmniCompletenessAndCountsPayloadBytes() {
        val model = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-q3k", RuntimeBackend.NPU_HEXAGON))
        val root = tempFolder.newFolder("minicpm-o-5_5-q3k")

        fun writeFile(relPath: String, size: Int): File {
            val f = File(root, relPath)
            f.parentFile?.mkdirs()
            f.writeBytes(ByteArray(size) { 1 })
            return f
        }

        // Populate dense GGUF + 40 expert layers + manifest
        writeFile(model.ggufFileName, 100)
        writeFile("${model.expertsDirectory}/manifest.json", 16)
        for (i in 0 until model.expertsLayerCount) {
            writeFile("${model.expertsDirectory}/layer_%03d.bin".format(Locale.ROOT, i), 10)
        }
        // Missing Omni components -> incomplete
        assertFalse(ModelStorage.modelsExistInDir(root, model))

        val visionFile = writeFile(requireNotNull(model.mmprojFileName), 50)
        assertFalse(ModelStorage.modelsExistInDir(root, model))

        val audioFile = writeFile(requireNotNull(model.audioFileName), 40)
        assertFalse(ModelStorage.modelsExistInDir(root, model))

        val ttsFile = writeFile(requireNotNull(model.ttsFileName), 30)
        assertFalse(ModelStorage.modelsExistInDir(root, model))

        val projFile = writeFile(requireNotNull(model.projectorFileName), 20)
        assertFalse(ModelStorage.modelsExistInDir(root, model))

        // Partial token2wav-gguf directory (encoder only) must still be rejected
        val t2wEncoder = writeFile("${model.token2wavDir}/encoder.gguf", 60)
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        val t2wFlowMatching = writeFile("${model.token2wavDir}/flow_matching.gguf", 70)
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        val t2wFlowExtra = writeFile("${model.token2wavDir}/flow_extra.gguf", 25)
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        val t2wVocoder = writeFile("${model.token2wavDir}/causal_hift.gguf", 35)
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        val t2wPromptCache = writeFile("${model.token2wavDir}/prompt_cache.gguf", 15)
        assertTrue(ModelStorage.modelsExistInDir(root, model))

        for (component in listOf(audioFile, ttsFile, t2wEncoder, t2wPromptCache)) {
            val partial = File(component.path + ".part")
            assertTrue(component.renameTo(partial))
            assertFalse("Partial file must never satisfy ${component.name}", ModelStorage.modelsExistInDir(root, model))
            assertTrue(partial.renameTo(component))
            partial.writeText("download in progress")
            assertFalse("Partial sibling must block ${component.name}", ModelStorage.modelsExistInDir(root, model))
            assertTrue(partial.delete())
            assertTrue(ModelStorage.modelsExistInDir(root, model))
        }

        val expectedPayload =
            100L + 16L + (40L * 10L) + 50L + 40L + 30L + 20L + 60L + 70L + 25L + 35L + 15L
        assertEquals(expectedPayload, ModelStorage.bundlePayloadBytes(root, model))

        val draft = writeFile(requireNotNull(model.draftFileName), 12)
        assertTrue(ModelStorage.modelsExistInDir(root, model))
        assertEquals(expectedPayload + 12, ModelStorage.bundlePayloadBytes(root, model))
        assertTrue(draft.delete())

        // Vocoder fallback: hifigan2.gguf satisfies vocoder requirement when causal_hift.gguf is absent
        assertTrue(t2wVocoder.delete())
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        val t2wHifigan = writeFile("${model.token2wavDir}/hifigan2.gguf", 35)
        assertTrue(ModelStorage.modelsExistInDir(root, model))

        // The raw fallback needs a non-empty speaker embedding, token file, and feature file.
        assertTrue(t2wPromptCache.delete())
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        val t2wSpkBin = writeFile("${model.token2wavDir}/spk_f32.bin", 15)
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        val t2wTokens = writeFile("${model.token2wavDir}/prompt_token_i32.bin", 12)
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        writeFile("${model.token2wavDir}/prompt_feat_f32.bin", 0)
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        val t2wFeatures = writeFile("${model.token2wavDir}/prompt_feat_f32.bin", 16)
        assertTrue(ModelStorage.modelsExistInDir(root, model))

        // Removing any required Omni or Token2Wav component marks the bundle incomplete
        assertTrue(t2wFlowMatching.delete())
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        writeFile("${model.token2wavDir}/flow_matching.gguf", 70)
        assertTrue(ModelStorage.modelsExistInDir(root, model))

        assertTrue(t2wFlowExtra.delete())
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        writeFile("${model.token2wavDir}/flow_extra.gguf", 25)
        assertTrue(ModelStorage.modelsExistInDir(root, model))

        assertTrue(t2wHifigan.delete())
        assertTrue(t2wSpkBin.delete())
        assertTrue(t2wTokens.delete())
        assertTrue(t2wFeatures.delete())
        writeFile("${model.token2wavDir}/causal_hift.gguf", 35)
        val nestedPromptCache = writeFile("${model.token2wavDir}/prompt_bundle_en/prompt_cache.gguf", 15)
        assertTrue(ModelStorage.modelsExistInDir(root, model))
        assertTrue(nestedPromptCache.delete())
        assertFalse(ModelStorage.modelsExistInDir(root, model))

        val legacyDir = "${model.token2wavDir}/prompt_bundle_zh"
        val legacySpeaker = writeFile("$legacyDir/spk_f32.bin", 15)
        val legacyTokens = writeFile("$legacyDir/prompt_tokens_i32.bin", 12)
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        val legacyMel = writeFile("$legacyDir/prompt_mel_btc_f32.bin", 16)
        assertTrue(ModelStorage.modelsExistInDir(root, model))
        assertTrue(legacySpeaker.delete())
        assertTrue(legacyTokens.delete())
        assertTrue(legacyMel.delete())

        writeFile("${model.token2wavDir}/prompt_cache.gguf", 15)
        assertTrue(ModelStorage.modelsExistInDir(root, model))

        assertTrue(audioFile.delete())
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        writeFile(requireNotNull(model.audioFileName), 40)
        assertTrue(ModelStorage.modelsExistInDir(root, model))

        assertTrue(ttsFile.delete())
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        writeFile(requireNotNull(model.ttsFileName), 30)
        assertTrue(ModelStorage.modelsExistInDir(root, model))

        assertTrue(projFile.delete())
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        writeFile(requireNotNull(model.projectorFileName), 20)
        assertTrue(ModelStorage.modelsExistInDir(root, model))

        assertTrue(t2wEncoder.delete())
        assertFalse(ModelStorage.modelsExistInDir(root, model))
        writeFile("${model.token2wavDir}/encoder.gguf", 60)
        assertTrue(ModelStorage.modelsExistInDir(root, model))

        assertTrue(visionFile.delete())
        assertFalse(ModelStorage.modelsExistInDir(root, model))
    }

    @Test
    fun omniEngineJniExternalMethodsAndKeepCallbackHaveUnmangledSignatures() {
        val cls = OmniEngine::class.java

        val perfStats = cls.getDeclaredMethod("nativeGetSessionPerfStats", Long::class.javaPrimitiveType)
        assertTrue(Modifier.isNative(perfStats.modifiers))
        assertEquals(String::class.java, perfStats.returnType)

        val nativeInit = cls.getDeclaredMethod(
            "nativeInit",
            String::class.java,
            String::class.java,
            String::class.java,
            String::class.java,
            String::class.java,
            String::class.java,
            Boolean::class.javaPrimitiveType,
            Boolean::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            String::class.java,
            Boolean::class.javaPrimitiveType,
            String::class.java,
            Boolean::class.javaPrimitiveType,
        )
        assertTrue("nativeInit must be native", Modifier.isNative(nativeInit.modifiers))
        assertEquals(Long::class.javaPrimitiveType, nativeInit.returnType)

        val nativeInitSystemPrompt = cls.getDeclaredMethod(
            "nativeInitSystemPrompt",
            Long::class.javaPrimitiveType,
            String::class.java,
            String::class.java,
        )
        assertTrue(Modifier.isNative(nativeInitSystemPrompt.modifiers))
        assertEquals(Boolean::class.javaPrimitiveType, nativeInitSystemPrompt.returnType)

        val nativePrefillUnit = cls.getDeclaredMethod(
            "nativePrefillUnit",
            Long::class.javaPrimitiveType,
            FloatArray::class.java,
            ByteArray::class.java,
            String::class.java,
            Int::class.javaPrimitiveType,
            Boolean::class.javaPrimitiveType,
        )
        assertTrue(Modifier.isNative(nativePrefillUnit.modifiers))
        assertEquals(Boolean::class.javaPrimitiveType, nativePrefillUnit.returnType)

        val nativeDecodeUnit = cls.getDeclaredMethod(
            "nativeDecodeUnit",
            Long::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            Boolean::class.javaPrimitiveType,
            Boolean::class.javaPrimitiveType,
        )
        assertTrue(Modifier.isNative(nativeDecodeUnit.modifiers))
        assertEquals(String::class.java, nativeDecodeUnit.returnType)

        val nativeRequestStop = cls.getDeclaredMethod("nativeRequestStop", Long::class.javaPrimitiveType)
        assertTrue(Modifier.isNative(nativeRequestStop.modifiers))
        assertEquals(Void.TYPE, nativeRequestStop.returnType)

        val nativeReset = cls.getDeclaredMethod(
            "nativeReset",
            Long::class.javaPrimitiveType,
        )
        assertTrue(Modifier.isNative(nativeReset.modifiers))
        assertEquals(Boolean::class.javaPrimitiveType, nativeReset.returnType)

        val nativeFree = cls.getDeclaredMethod(
            "nativeFree",
            Long::class.javaPrimitiveType,
        )
        assertTrue(Modifier.isNative(nativeFree.modifiers))
        assertEquals(Void.TYPE, nativeFree.returnType)

        val bargeIn = cls.getDeclaredMethod("nativeDuplexBargeIn", Long::class.javaPrimitiveType)
        assertTrue(Modifier.isNative(bargeIn.modifiers))
        assertEquals(Long::class.javaPrimitiveType, bargeIn.returnType)

        // Verify unmangled JNI callback name (never `internal`, which would mangle to `$app_debug`).
        val audioCb = cls.getDeclaredMethod(
            "onAudioChunkFromNative",
            FloatArray::class.java,
            Int::class.javaPrimitiveType,
            Boolean::class.javaPrimitiveType,
            Long::class.javaPrimitiveType,
        )
        assertEquals("onAudioChunkFromNative", audioCb.name)
        assertEquals(Void.TYPE, audioCb.returnType)
        assertFalse("JNI callback must not be synthetic", audioCb.isSynthetic)
        assertTrue("JNI callback should stay private + @Keep", Modifier.isPrivate(audioCb.modifiers))

        // Verify JSON result parsing handles normal and malformed payloads safely.
        val parsed = OmniEngine.parseUnitResultJson(
            """{"ok":true,"text":"hello omni","is_listen":false,"end_of_turn":true,"audio_samples":4800}"""
        )
        assertEquals(OmniUnitResult("hello omni", isListen = false, endOfTurn = true, audioSampleCount = 4800, ok = true), parsed)

        val listen = OmniEngine.parseUnitResultJson(
            """{"ok":true,"text":"","is_listen":true,"end_of_turn":false,"audio_samples":0}"""
        )
        assertEquals(OmniUnitResult("", isListen = true, endOfTurn = false, audioSampleCount = 0, ok = true), listen)

        val malformed = OmniEngine.parseUnitResultJson("not-json")
        assertFalse(malformed.ok)
        assertTrue(malformed.endOfTurn)
        assertEquals(0, malformed.audioSampleCount)
    }
}
