package com.mobiinfer.demo

import com.mobiinfer.demo.model.definitions.MINICPM_O55_OFFICIAL_HF_REPO
import com.mobiinfer.demo.model.definitions.QWEN4_OFFICIAL_HF_REPO
import com.mobiinfer.demo.model.definitions.miniCpmO55SharedSidecarSha256
import com.mobiinfer.demo.model.definitions.miniCpmO55SlimBundleSidecars
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.Locale

class OfficialHfCatalogRoutingTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun qwen4AllFiveHexagonTiersGenerateExactHfAndModelScopeUrlsAndMirrorRewrites() {
        val tiers = listOf(
            Triple("qwen4-35b-a3b-iq2-nl-g16", "hq2", "fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq2-nl-g16"),
            Triple("qwen4-35b-a3b-mix23", "mix23", "fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq2-iq3-mix12"),
            Triple("qwen4-35b-a3b-iq3-nl-g16", "hq3", "fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq3-nl-g16"),
            Triple("qwen4-35b-a3b-iq4-nl", "hq4", "fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq4-nl"),
            Triple("qwen4-35b-a3b-iq5-nl-g16", "hq5", "fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq5-nl-g16"),
        )

        for ((id, hfTier, msRepo) in tiers) {
            val model = requireNotNull(ModelInfo.findModelFor(id, RuntimeBackend.NPU_HEXAGON))
            assertEquals(QWEN4_OFFICIAL_HF_REPO, model.hfRepo)
            assertEquals(hfTier, model.hfSubdir)
            assertEquals(msRepo, model.msRepo)

            val expectedDraftLocal = if (hfTier == "hq2" || hfTier == "mix23") {
                "models/Qwen4-35B-A3B-DFlashSpine-IQ2.gguf"
            } else {
                "models/Qwen4-35B-A3B-DFlashSpine-IQ4.gguf"
            }
            assertEquals(expectedDraftLocal, model.draftFileName)
            assertEquals("models/qwen4-les-hexagon.gguf", model.ggufFileName)

            val expectations = listOf(
                "SHA256SUMS" to "$hfTier/SHA256SUMS",
                "models/qwen4-les-hexagon.gguf" to "$hfTier/qwen4-35b-a3b-trunk.gguf",
                "experts-htp-tiled/manifest.json" to "$hfTier/experts-htp-tiled/manifest.json",
                "experts-htp-tiled/layer_000.bin" to "$hfTier/experts-htp-tiled/layer_000.bin",
                "experts-htp-tiled/layer_039.bin" to "$hfTier/experts-htp-tiled/layer_039.bin",
                expectedDraftLocal to "shared/Qwen4-35B-A3B-DFlashSpine-v36.gguf",
                "models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf" to "shared/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf",
            )

            for ((localPath, expectedHfRel) in expectations) {
                assertFalse("HF remote path must not contain legacy 'les': $expectedHfRel", expectedHfRel.contains("les", ignoreCase = true))

                // Global ordering: HF first, ModelScope second (unchanged MS URL).
                val global = ModelDownloadMirrors.buildModelFileSources(model, localPath, preferGlobal = true)
                assertEquals(
                    listOf(
                        RemoteMirrorSource(
                            ModelDownloadMirrors.LABEL_HUGGINGFACE,
                            "https://huggingface.co/$QWEN4_OFFICIAL_HF_REPO/resolve/main/$expectedHfRel",
                        ),
                        RemoteMirrorSource(
                            ModelDownloadMirrors.LABEL_MODELSCOPE,
                            "https://www.modelscope.cn/models/$msRepo/resolve/master/$localPath",
                        ),
                    ),
                    global,
                )

                // Domestic ordering without mirror: ModelScope first, HF second.
                val china = ModelDownloadMirrors.buildModelFileSources(model, localPath, preferGlobal = false)
                assertEquals(listOf(global[1], global[0]), china)

                // Custom HF mirror: rewrites HF origin and prioritizes HF mirror first.
                val mirrored = ModelDownloadMirrors.buildModelFileSources(
                    model,
                    localPath,
                    preferGlobal = false,
                    hfMirrorUrl = "https://hf-mirror.com/",
                )
                assertEquals(
                    "https://hf-mirror.com/$QWEN4_OFFICIAL_HF_REPO/resolve/main/$expectedHfRel",
                    mirrored.first().url,
                )
                assertEquals(ModelDownloadMirrors.LABEL_HUGGINGFACE, mirrored.first().label)
                assertEquals(global[1], mirrored[1])
                assertTrue(
                    ModelDownloadMirrors.shouldPrioritizeMirrorSources(
                        "https://hf-mirror.com",
                        mirrored.map { it.url },
                    )
                )
            }
        }
    }

    @Test
    fun qwen4ResolveBundleEntriesMatchesIdenticallyBetweenHfAndModelScopeManifests() {
        val model = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-iq2-nl-g16", RuntimeBackend.NPU_HEXAGON))
        val trunkSha = "8ca5655f81363aa4fa3fc9b010f9a3ee8042a30ef9f3163a769dc41116ed1a49"
        val layer0Sha = "e976f7aefbdbda01578628ba89260b647cc0fdeb0022ef6da08ef7a1ca440f5e"
        val manifestSha = "d2e12b9fcd24dcad716c278fc46546409b5bf9f489a416c05658b2b9fd816e8e"
        val draftSha = "2c257e824c745217f60f652a453d5ec7073419f1b02eeecf5c45eca819919793"
        val mmprojSha = "9fefdcf7665ecb98cb390596b375f3f4ecd32a2da25eabaa3aad08a261ecc50e"
        val readmeSha = "78d318801bd0d4be5d841285ec5ac9dbe1cd7accbaae8414b6ff5b25359c9117"

        val hfRaw = listOf(
            layer0Sha to "experts-htp-tiled/layer_000.bin",
            manifestSha to "experts-htp-tiled/manifest.json",
            trunkSha to "qwen4-35b-a3b-trunk.gguf",
        )
        val msRaw = listOf(
            readmeSha to "README.md",
            layer0Sha to "experts-htp-tiled/layer_000.bin",
            manifestSha to "experts-htp-tiled/manifest.json",
            draftSha to "models/Qwen4-35B-A3B-DFlashSpine-IQ2.gguf",
            mmprojSha to "models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf",
            trunkSha to "models/qwen4-les-hexagon.gguf",
        )

        val fromHf = ModelDownloadMirrors.resolveBundleEntries(model, hfRaw, ModelDownloadMirrors.LABEL_HUGGINGFACE)
        val fromMs = ModelDownloadMirrors.resolveBundleEntries(model, msRaw, ModelDownloadMirrors.LABEL_MODELSCOPE)

        val expected = listOf(
            layer0Sha to "experts-htp-tiled/layer_000.bin",
            trunkSha to "models/qwen4-les-hexagon.gguf",
            draftSha to "models/Qwen4-35B-A3B-DFlashSpine-IQ2.gguf",
            mmprojSha to "models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf",
            manifestSha to "experts-htp-tiled/manifest.json",
        )
        assertEquals(expected, fromHf)
        assertEquals(expected, fromMs)
        assertFalse(fromMs.any { it.second == "README.md" })
    }

    @Test
    fun miniCpmO55CrownTiersGenerateExactHfAndModelScopeUrlsAndMirrorRewrites() {
        val tiers = listOf(
            Triple("minicpm-o-5_5-iq3-nl-g16", "hq3", "fengerhu1/MiniCPM-o-5_5-35B-A3B-gguf-hq3"),
            Triple("minicpm-o-5_5-iq4-nl", "hq4", "fengerhu1/MiniCPM-o-5_5-35B-A3B-gguf-hq4"),
        )

        for ((id, hfTier, msRepo) in tiers) {
            val model = requireNotNull(ModelInfo.findModelFor(id, RuntimeBackend.NPU_HEXAGON))
            assertEquals(MINICPM_O55_OFFICIAL_HF_REPO, model.hfRepo)
            assertEquals(hfTier, model.hfSubdir)
            assertEquals(msRepo, model.msRepo)
            assertEquals("models/minicpm-o55-les-hexagon.gguf", model.ggufFileName)

            val expectations = listOf(
                "SHA256SUMS" to "$hfTier/SHA256SUMS",
                "models/minicpm-o55-les-hexagon.gguf" to "$hfTier/minicpm-o-5.5-trunk.gguf",
                "experts/manifest.json" to "$hfTier/experts/manifest.json",
                "experts/layer_000.bin" to "$hfTier/experts/layer_000.bin",
                "experts/layer_039.bin" to "$hfTier/experts/layer_039.bin",
                "models/dspark-MiniCPM-o-5_5-IQ4_NL.gguf" to "shared/dspark-MiniCPM-o-5_5-IQ4_NL.gguf",
                "vision/MiniCPM-o-5-vision-Q8_0-pad4320.gguf" to "shared/vision/MiniCPM-o-5-vision-Q8_0-pad4320.gguf",
                "vision/MiniCPM-o-5-vision-F16-pad4320.gguf" to "shared/vision/MiniCPM-o-5-vision-F16-pad4320.gguf",
                "audio/MiniCPM-o-5-audio-Q8_0.gguf" to "shared/audio/MiniCPM-o-5-audio-Q8_0.gguf",
                "tts/MiniCPM-o-5-tts-Q8_0.gguf" to "shared/tts/MiniCPM-o-5-tts-Q8_0.gguf",
                "tts/projector.gguf" to "shared/tts/projector.gguf",
                "token2wav-gguf/encoder-Q8_0.gguf" to "shared/token2wav-gguf/encoder-Q8_0.gguf",
                "token2wav-gguf/flow_matching-Q8_0.gguf" to "shared/token2wav-gguf/flow_matching-Q8_0.gguf",
                "token2wav-gguf/flow_extra-Q8_0.gguf" to "shared/token2wav-gguf/flow_extra-Q8_0.gguf",
                "token2wav-gguf/causal_hift-F16.gguf" to "shared/token2wav-gguf/causal_hift-F16.gguf",
                "token2wav-gguf/prompt_cache-nt4.gguf" to "shared/token2wav-gguf/prompt_cache-nt4.gguf",
                "token2wav-gguf/prompt_bundle_en/prompt_cache.gguf" to "shared/token2wav-gguf/prompt_bundle_en/prompt_cache.gguf",
                "token2wav-gguf/prompt_bundle_zh/prompt_mel_btc_f32.bin" to "shared/token2wav-gguf/prompt_bundle_zh/prompt_mel_btc_f32.bin",
                "token2wav-gguf/prompt_bundle_zh/prompt_meta.json" to "shared/token2wav-gguf/prompt_bundle_zh/prompt_meta.json",
                "token2wav-gguf/prompt_bundle_zh/prompt_tokens_i32.bin" to "shared/token2wav-gguf/prompt_bundle_zh/prompt_tokens_i32.bin",
                "token2wav-gguf/prompt_bundle_zh/spk_f32.bin" to "shared/token2wav-gguf/prompt_bundle_zh/spk_f32.bin",
            )

            for ((localPath, expectedHfRel) in expectations) {
                assertFalse("HF remote path must not contain legacy 'les': $expectedHfRel", expectedHfRel.contains("les", ignoreCase = true))

                val global = ModelDownloadMirrors.buildModelFileSources(model, localPath, preferGlobal = true)
                assertEquals(
                    listOf(
                        RemoteMirrorSource(
                            ModelDownloadMirrors.LABEL_HUGGINGFACE,
                            "https://huggingface.co/$MINICPM_O55_OFFICIAL_HF_REPO/resolve/main/$expectedHfRel",
                        ),
                        RemoteMirrorSource(
                            ModelDownloadMirrors.LABEL_MODELSCOPE,
                            "https://www.modelscope.cn/models/$msRepo/resolve/master/$localPath",
                        ),
                    ),
                    global,
                )

                val customMirror = ModelDownloadMirrors.buildModelFileSources(
                    model,
                    localPath,
                    preferGlobal = false,
                    hfMirrorUrl = "https://mirror.example.com:8443/hf/",
                )
                assertEquals(
                    "https://mirror.example.com:8443/hf/$MINICPM_O55_OFFICIAL_HF_REPO/resolve/main/$expectedHfRel",
                    customMirror.first().url,
                )
                assertEquals(global[1], customMirror[1])
            }
        }

        // Non-Crown MiniCPM-o 5.5 tiers stay local-only without remote repos.
        for (localOnlyId in listOf("minicpm-o-5_5-q3k", "minicpm-o-5_5-q40")) {
            val model = requireNotNull(ModelInfo.findModelFor(localOnlyId, RuntimeBackend.NPU_HEXAGON))
            assertNull(model.hfRepo)
            assertNull(model.msRepo)
            assertTrue(model.bundleSidecars.isEmpty())
        }
    }

    @Test
    fun miniCpmO55SlimManifestExcludesRedundantBackupsAndSatisfiesOnDiskValidation() {
        val hq3 = requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-iq3-nl-g16", RuntimeBackend.NPU_HEXAGON))
        val trunkSha = "cdd2dc4725005cbd057756e4bcccc3501966e4f022e6eae1cd10da2d5a37c686"
        val layer0Sha = "42ebc0b0b768af38768258b13a4755be6c15f42c830a18cedb52ac71ea793640"
        val manifestSha = "015ee07fe45e77bbba9d680190a9d8383fa80231f54674ba55fd1e53e2438f8d"

        // Simulate HF hq3/SHA256SUMS (only tier files) vs ModelScope SHA256SUMS (all 40 shared files + README + root manifest).
        val hfRaw = listOf(
            layer0Sha to "experts/layer_000.bin",
            manifestSha to "experts/manifest.json",
            trunkSha to "minicpm-o-5.5-trunk.gguf",
        )
        val msRaw = buildList {
            add("a671648b6e0f7a546a1b7b73d150d5c1cf42803a7c56a617d1b6a07f333b51c7" to "README.md")
            add("997873d5f553a8867e8225a0ed963f12c64a83de05bdf49db707b95ba6237e9b" to "manifest.json")
            add(layer0Sha to "experts/layer_000.bin")
            add(manifestSha to "experts/manifest.json")
            add(trunkSha to "models/minicpm-o55-les-hexagon.gguf")
            for ((path, sha) in miniCpmO55SharedSidecarSha256) {
                add(sha to path)
            }
        }

        val fromHf = ModelDownloadMirrors.resolveBundleEntries(hq3, hfRaw, ModelDownloadMirrors.LABEL_HUGGINGFACE)
        val fromMs = ModelDownloadMirrors.resolveBundleEntries(hq3, msRaw, ModelDownloadMirrors.LABEL_MODELSCOPE)
        assertEquals(fromHf, fromMs)

        val resolvedPaths = fromHf.map { it.second }.toSet()
        assertEquals(2 + miniCpmO55SlimBundleSidecars.size + 1, fromHf.size)
        assertEquals("experts/manifest.json", fromHf.last().second)

        // Confirm excluded redundant F32 backups, hifigan2, F16 audio/tts, 4x/legacy vision, and extra prompt caches.
        val excluded = listOf(
            "README.md",
            "manifest.json",
            "audio/MiniCPM-o-5-audio-F16.gguf",
            "tts/MiniCPM-o-5-tts-F16.gguf",
            "vision/MiniCPM-o-5-vision-F16.gguf",
            "vision/MiniCPM-o-5-vision-4x-F16.gguf",
            "vision/MiniCPM-o-5-vision-4x-F16-pad4320.gguf",
            "vision/MiniCPM-o-5-vision-4x-Q8_0-pad4320.gguf",
            "token2wav-gguf/causal_hift.gguf",
            "token2wav-gguf/encoder.gguf",
            "token2wav-gguf/encoder-F16.gguf",
            "token2wav-gguf/flow_extra.gguf",
            "token2wav-gguf/flow_matching.gguf",
            "token2wav-gguf/flow_matching-F16.gguf",
            "token2wav-gguf/hifigan2.gguf",
            "token2wav-gguf/prompt_cache.gguf",
            "token2wav-gguf/prompt_cache-nt2.gguf",
            "token2wav-gguf/prompt_cache-nt3.gguf",
            "token2wav-gguf/prompt_cache-nt6.gguf",
            "token2wav-gguf/prompt_bundle_en/prompt_mel_btc_f32.bin",
        )
        for (path in excluded) {
            assertFalse("Slim download list must exclude redundant file: $path", path in resolvedPaths)
        }
        assertTrue(
            "Slim download list must retain Natural English voice preset cache",
            "token2wav-gguf/prompt_bundle_en/prompt_cache.gguf" in resolvedPaths,
        )

        // Materialize ONLY the slim bundle on disk and verify full runtime completeness.
        val root = tempFolder.newFolder("minicpm-o-5_5-iq3-nl-g16")
        File(root, hq3.ggufFileName).apply { parentFile?.mkdirs(); writeBytes(ByteArray(128) { 1 }) }
        val expertsDir = File(root, requireNotNull(hq3.expertsDirectory)).apply { mkdirs() }
        File(expertsDir, "manifest.json").writeText("{}")
        for (layer in 0 until hq3.expertsLayerCount) {
            File(expertsDir, "layer_%03d.bin".format(Locale.ROOT, layer)).writeBytes(ByteArray(16) { 2 })
        }
        for (sidecar in miniCpmO55SlimBundleSidecars) {
            File(root, sidecar.path).apply {
                parentFile?.mkdirs()
                writeBytes(ByteArray(128) { 3 })
            }
        }
        assertTrue("Slim bundle must satisfy ModelStorage.modelsExistInDir", ModelStorage.modelsExistInDir(root, hq3))
        assertEquals(
            File(root, "vision/MiniCPM-o-5-vision-Q8_0-pad4320.gguf").absolutePath,
            ModelStorage.resolveEffectiveMmprojPath(root, hq3),
        )
        assertEquals(
            File(root, "audio/MiniCPM-o-5-audio-Q8_0.gguf").absolutePath,
            ModelStorage.resolveEffectiveOmniAudioPath(root, hq3),
        )
        assertEquals(
            File(root, "tts/MiniCPM-o-5-tts-Q8_0.gguf").absolutePath,
            ModelStorage.resolveEffectiveOmniTtsPath(root, hq3),
        )
        assertEquals(
            File(root, "token2wav-gguf/prompt_cache-nt4.gguf").absolutePath,
            OmniVoicePresetRegistry.resolveSelectedPromptCachePath(File(root, "token2wav-gguf"), "default"),
        )
        assertEquals(
            File(root, "token2wav-gguf/prompt_bundle_en/prompt_cache.gguf").absolutePath,
            OmniVoicePresetRegistry.resolveSelectedPromptCachePath(File(root, "token2wav-gguf"), "en"),
        )
    }

    @Test
    fun resolveBundleEntriesRejectsMalformedOrIncompleteManifestsAndTriggersMirrorFailover() = runBlocking {
        val qwen4 = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-iq2-nl-g16", RuntimeBackend.NPU_HEXAGON))
        val trunkSha = "8ca5655f81363aa4fa3fc9b010f9a3ee8042a30ef9f3163a769dc41116ed1a49"
        val layer0Sha = "e976f7aefbdbda01578628ba89260b647cc0fdeb0022ef6da08ef7a1ca440f5e"
        val manifestSha = "d2e12b9fcd24dcad716c278fc46546409b5bf9f489a416c05658b2b9fd816e8e"

        // Missing trunk GGUF must fail fast.
        assertThrows(IllegalArgumentException::class.java) {
            ModelDownloadMirrors.resolveBundleEntries(
                model = qwen4,
                rawEntries = listOf(
                    layer0Sha to "experts-htp-tiled/layer_000.bin",
                    manifestSha to "experts-htp-tiled/manifest.json",
                ),
                winningSourceLabel = ModelDownloadMirrors.LABEL_HUGGINGFACE,
            )
        }

        // Missing experts manifest.json must fail fast.
        assertThrows(IllegalArgumentException::class.java) {
            ModelDownloadMirrors.resolveBundleEntries(
                model = qwen4,
                rawEntries = listOf(
                    layer0Sha to "experts-htp-tiled/layer_000.bin",
                    trunkSha to "qwen4-35b-a3b-trunk.gguf",
                ),
                winningSourceLabel = ModelDownloadMirrors.LABEL_HUGGINGFACE,
            )
        }

        // Invoking resolveBundleEntries inside fetchWithFailover automatically fails over
        // from a drifted/trunk-missing primary mirror to a valid secondary mirror.
        val sources = ModelDownloadMirrors.buildModelFileSources(qwen4, "SHA256SUMS", preferGlobal = true)
        assertEquals(listOf(ModelDownloadMirrors.LABEL_HUGGINGFACE, ModelDownloadMirrors.LABEL_MODELSCOPE), sources.map { it.label })

        val visited = mutableListOf<String>()
        val (winner, entries) = ModelDownloadMirrors.fetchWithFailover(
            sources = sources,
            fetcher = { source ->
                visited += source.label
                val raw = if (source.label == ModelDownloadMirrors.LABEL_HUGGINGFACE) {
                    // Simulated drifted HF manifest missing the trunk entry.
                    listOf(
                        layer0Sha to "experts-htp-tiled/layer_000.bin",
                        manifestSha to "experts-htp-tiled/manifest.json",
                    )
                } else {
                    listOf(
                        layer0Sha to "experts-htp-tiled/layer_000.bin",
                        manifestSha to "experts-htp-tiled/manifest.json",
                        trunkSha to "models/qwen4-les-hexagon.gguf",
                    )
                }
                ModelDownloadMirrors.resolveBundleEntries(qwen4, raw, source.label)
            },
        )
        assertEquals(listOf(ModelDownloadMirrors.LABEL_HUGGINGFACE, ModelDownloadMirrors.LABEL_MODELSCOPE), visited)
        assertEquals(ModelDownloadMirrors.LABEL_MODELSCOPE, winner.label)
        assertTrue(entries.any { it.second == "models/qwen4-les-hexagon.gguf" })
        assertEquals("experts-htp-tiled/manifest.json", entries.last().second)
    }

    @Test
    fun legacyModelsRemainBackwardCompatibleWithModelScopeOnlyUrls() {
        val retiredQ4k = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-q4k", RuntimeBackend.NPU_HEXAGON, includeRetired = true))
        assertNull(retiredQ4k.hfRepo)
        assertNull(retiredQ4k.hfSubdir)
        assertTrue(retiredQ4k.bundleSidecars.isEmpty())

        val mc5 = requireNotNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q3k-compact", RuntimeBackend.NPU_HEXAGON))
        assertNull(mc5.hfRepo)
        val mc5Sources = ModelDownloadMirrors.buildModelFileSources(mc5, "SHA256SUMS", preferGlobal = true)
        assertEquals(
            listOf(
                RemoteMirrorSource(
                    ModelDownloadMirrors.LABEL_MODELSCOPE,
                    "https://www.modelscope.cn/models/fengerhu1/MiniCPM5-15B-A2.5B-gguf-hexagon-q3k-compact/resolve/master/SHA256SUMS",
                )
            ),
            mc5Sources,
        )
    }
}
