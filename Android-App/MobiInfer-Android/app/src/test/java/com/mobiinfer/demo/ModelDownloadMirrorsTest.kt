package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.IOException

class ModelDownloadMirrorsTest {

    @Test
    fun buildsSingleRepoSourcesForMsOnlyAndHfOnlyModels() {
        // ModelScope-only bundle (e.g., existing Qwen4 Hexagon packs) stays 100% identical.
        val msOnly = ModelDownloadMirrors.buildFileSources(
            msRepo = "fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q2k",
            msBranch = "master",
            hfRepo = null,
            hfBranch = "main",
            relativePath = "SHA256SUMS",
            preferGlobal = true,
        )
        assertEquals(
            listOf(
                RemoteMirrorSource(
                    label = ModelDownloadMirrors.LABEL_MODELSCOPE,
                    url = "https://www.modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q2k/resolve/master/SHA256SUMS",
                )
            ),
            msOnly,
        )

        // HuggingFace-only bundle or extraFiles resolves cleanly without requiring msRepo.
        val hfOnly = ModelDownloadMirrors.buildFileSources(
            msRepo = "   ",
            msBranch = "master",
            hfRepo = "IPADS-SAI/Qwen4-Hexagon-Q2K",
            hfBranch = "main",
            relativePath = "experts-htp-tiled/layer_00.bin",
            preferGlobal = false,
        )
        assertEquals(
            listOf(
                RemoteMirrorSource(
                    label = ModelDownloadMirrors.LABEL_HUGGINGFACE,
                    url = "https://huggingface.co/IPADS-SAI/Qwen4-Hexagon-Q2K/resolve/main/experts-htp-tiled/layer_00.bin",
                )
            ),
            hfOnly,
        )
    }

    @Test
    fun ordersDualRepoSourcesByOverseasVsChinaPreferenceForBundlesDraftsAndExtraFiles() {
        val sampleModel = ModelInfo(
            id = "sample-dual-bundle",
            displayName = "Sample Dual Bundle",
            descriptionResName = "model_desc_v47_npu",
            ggufFileName = "models/main.gguf",
            hfRepo = "org/sample-bundle",
            msRepo = "org/sample-bundle",
            hfBranch = "main",
            msBranch = "master",
            bundleManifestFile = "SHA256SUMS",
            draftFileName = "models/draft-q4_0.gguf",
            extraFiles = listOf("shared/text_encoder.gguf"),
        )

        // Overseas (preferGlobal = true): HuggingFace first, ModelScope second.
        val overseasManifest = ModelDownloadMirrors.buildModelFileSources(
            model = sampleModel,
            relativePath = "SHA256SUMS",
            preferGlobal = true,
        )
        assertEquals(
            listOf(
                RemoteMirrorSource(
                    ModelDownloadMirrors.LABEL_HUGGINGFACE,
                    "https://huggingface.co/org/sample-bundle/resolve/main/SHA256SUMS",
                ),
                RemoteMirrorSource(
                    ModelDownloadMirrors.LABEL_MODELSCOPE,
                    "https://www.modelscope.cn/models/org/sample-bundle/resolve/master/SHA256SUMS",
                ),
            ),
            overseasManifest,
        )

        // China (preferGlobal = false): ModelScope first, HuggingFace second.
        val chinaShard = ModelDownloadMirrors.buildModelFileSources(
            model = sampleModel,
            relativePath = "experts-htp-tiled/manifest.json",
            preferGlobal = false,
        )
        assertEquals(
            listOf(
                RemoteMirrorSource(
                    ModelDownloadMirrors.LABEL_MODELSCOPE,
                    "https://www.modelscope.cn/models/org/sample-bundle/resolve/master/experts-htp-tiled/manifest.json",
                ),
                RemoteMirrorSource(
                    ModelDownloadMirrors.LABEL_HUGGINGFACE,
                    "https://huggingface.co/org/sample-bundle/resolve/main/experts-htp-tiled/manifest.json",
                ),
            ),
            chinaShard,
        )

        // Supplemental draft and extraFiles both produce dual sources with zero duplicates.
        val draftSources = ModelDownloadMirrors.buildModelFileSources(
            model = sampleModel,
            relativePath = requireNotNull(sampleModel.draftFileName),
            preferGlobal = true,
        )
        assertEquals(2, draftSources.size)
        assertEquals(draftSources.map { it.url }.toSet().size, draftSources.size)
        assertTrue(draftSources.all { ApkMirrorSelector.isSafeHttpsUrl(it.url) })

        val extraSources = ModelDownloadMirrors.buildModelFileSources(
            model = sampleModel,
            relativePath = sampleModel.extraFiles.first(),
            preferGlobal = true,
        )
        assertEquals(
            listOf(
                "https://huggingface.co/org/sample-bundle/resolve/main/shared/text_encoder.gguf",
                "https://www.modelscope.cn/models/org/sample-bundle/resolve/master/shared/text_encoder.gguf",
            ),
            extraSources.map { it.url },
        )
    }

    @Test
    fun extraFileReposOverrideRepoAndPathPerFile() {
        val model = ModelInfo(
            id = "sd-sample",
            displayName = "Sample Image",
            descriptionResName = "model_desc_moss_q4",
            ggufFileName = "sample.safetensors",
            hfRepo = "org/dit-repo",
            ggufRemoteName = "sub/dit.safetensors",
            extraFiles = listOf("te.gguf"),
            extraFileRepos = mapOf("te.gguf" to "other-org/te-repo|weights/llm.gguf"),
        )
        val dit = ModelDownloadMirrors.buildModelFileSources(
            model = model,
            relativePath = model.ggufRemotePath,
            preferGlobal = true,
        )
        assertEquals(
            listOf("https://huggingface.co/org/dit-repo/resolve/main/sub/dit.safetensors"),
            dit.map { it.url },
        )
        val te = ModelDownloadMirrors.buildModelFileSources(
            model = model,
            relativePath = model.extraFiles.first(),
            preferGlobal = true,
            localName = model.extraFiles.first(),
        )
        assertEquals(
            listOf("https://huggingface.co/other-org/te-repo/resolve/main/weights/llm.gguf"),
            te.map { it.url },
        )
    }

    @Test
    fun extraFileMsReposSupportsIndependentModelScopeRepoAndPath() {
        val model = ModelInfo(
            id = "sd-sample",
            displayName = "Sample Image",
            descriptionResName = "model_desc_moss_q4",
            ggufFileName = "sample.safetensors",
            hfRepo = "org/dit-repo",
            msRepo = "org/ms-dit-repo",
            ggufRemoteName = "sub/dit.safetensors",
            extraFiles = listOf("te.gguf", "vae.safetensors"),
            extraFileRepos = mapOf(
                "te.gguf" to "hf-org/te-repo|weights/llm.gguf",
                "vae.safetensors" to "hf-org/vae-repo|vae.safetensors",
            ),
            extraFileMsRepos = mapOf(
                "te.gguf" to "ms-org/te-repo|ms-weights/llm.gguf",
                "vae.safetensors" to "hf-org/vae-repo|vae.safetensors",
            ),
        )
        val extraSources = ModelDownloadMirrors.buildModelFileSources(
            model = model,
            relativePath = model.extraFiles.first(),
            preferGlobal = true,
            localName = model.extraFiles.first(),
        )
        assertEquals(
            listOf(
                "https://huggingface.co/hf-org/te-repo/resolve/main/weights/llm.gguf",
                "https://www.modelscope.cn/models/ms-org/te-repo/resolve/master/ms-weights/llm.gguf",
            ),
            extraSources.map { it.url },
        )

        val localFirst = ModelDownloadMirrors.buildModelFileSources(
            model = model,
            relativePath = model.extraFiles.first(),
            preferGlobal = false,
            localName = model.extraFiles.first(),
        )
        assertEquals(
            listOf(
                "https://www.modelscope.cn/models/ms-org/te-repo/resolve/master/ms-weights/llm.gguf",
                "https://huggingface.co/hf-org/te-repo/resolve/main/weights/llm.gguf",
            ),
            localFirst.map { it.url },
        )

        val dit = ModelDownloadMirrors.buildModelFileSources(
            model = model,
            relativePath = model.ggufRemotePath,
            preferGlobal = true,
        )
        assertEquals(
            listOf(
                "https://huggingface.co/org/dit-repo/resolve/main/sub/dit.safetensors",
                "https://www.modelscope.cn/models/org/ms-dit-repo/resolve/master/sub/dit.safetensors",
            ),
            dit.map { it.url },
        )
    }

    @Test
    fun encodesPathSegmentsSafelyAndRejectsTraversalOrInvalidRepos() {
        val encoded = ModelDownloadMirrors.buildFileSources(
            msRepo = "/owner/repo name/",
            msBranch = "release/v1.0",
            hfRepo = "owner/repo name",
            hfBranch = "release/v1.0",
            relativePath = "/sub dir/file #1.gguf",
            preferGlobal = true,
        )
        assertEquals(
            listOf(
                "https://huggingface.co/owner/repo%20name/resolve/release/v1.0/sub%20dir/file%20%231.gguf",
                "https://www.modelscope.cn/models/owner/repo%20name/resolve/release/v1.0/sub%20dir/file%20%231.gguf",
            ),
            encoded.map { it.url },
        )

        // Traversal, blank, control chars, or single-segment invalid repos are rejected cleanly.
        assertTrue(
            ModelDownloadMirrors.buildFileSources(
                msRepo = "org/repo",
                hfRepo = "org/repo",
                relativePath = "../secret.bin",
                preferGlobal = true,
            ).isEmpty()
        )
        assertTrue(
            ModelDownloadMirrors.buildFileSources(
                msRepo = "org/repo",
                hfRepo = "org/repo",
                relativePath = "a/./b.bin",
                preferGlobal = true,
            ).isEmpty()
        )
        assertTrue(
            ModelDownloadMirrors.buildFileSources(
                msRepo = "not-a-valid-repo",
                hfRepo = "bad\r\nrepo/name",
                relativePath = "SHA256SUMS",
                preferGlobal = true,
            ).isEmpty()
        )
    }

    @Test
    fun shouldPreferGlobalMatchesOverseasVsChinaLocaleAndTimezone() {
        assertTrue(ModelDownloadMirrors.shouldPreferGlobal("en", "America/Los_Angeles"))
        assertTrue(ModelDownloadMirrors.shouldPreferGlobal("en", "Europe/Berlin"))
        assertTrue(ModelDownloadMirrors.shouldPreferGlobal("en", "Asia/Tokyo"))
        assertFalse(ModelDownloadMirrors.shouldPreferGlobal("zh", "America/Los_Angeles"))
        assertFalse(ModelDownloadMirrors.shouldPreferGlobal("en", "Asia/Shanghai"))
        assertFalse(ModelDownloadMirrors.shouldPreferGlobal("zh-CN", "Asia/Shanghai"))
    }

    @Test
    fun fetchWithFailoverFallsOverOnErrorAndPropagatesCancellationImmediately() = runBlocking {
        val hf = RemoteMirrorSource(
            ModelDownloadMirrors.LABEL_HUGGINGFACE,
            "https://huggingface.co/org/repo/resolve/main/SHA256SUMS",
        )
        val ms = RemoteMirrorSource(
            ModelDownloadMirrors.LABEL_MODELSCOPE,
            "https://www.modelscope.cn/models/org/repo/resolve/master/SHA256SUMS",
        )

        // Primary fails (timeout/404/empty) -> cleanly falls over to secondary.
        val visited = mutableListOf<String>()
        val (winner, entries) = ModelDownloadMirrors.fetchWithFailover(
            sources = listOf(hf, ms),
            fetcher = { src ->
                visited += src.label
                if (src == hf) throw IOException("timeout")
                listOf("a".repeat(64) to "models/main.gguf")
            },
        )
        assertEquals(listOf("HuggingFace", "ModelScope"), visited)
        assertEquals(ms, winner)
        assertEquals(1, entries.size)

        // All mirrors fail -> throws last error with prior suppressed.
        try {
            ModelDownloadMirrors.fetchWithFailover<Pair<String, String>>(
                sources = listOf(hf, ms),
                fetcher = { src -> throw IOException("failed ${src.label}") },
            )
            fail("Expected IOException when all mirrors fail")
        } catch (e: IOException) {
            assertEquals("failed ModelScope", e.message)
            assertEquals(1, e.suppressed.size)
            assertEquals("failed HuggingFace", e.suppressed[0].message)
        }

        // CancellationException propagates immediately without trying secondary mirror.
        var attempts = 0
        try {
            ModelDownloadMirrors.fetchWithFailover<Pair<String, String>>(
                sources = listOf(hf, ms),
                fetcher = {
                    attempts++
                    throw CancellationException("user paused")
                },
            )
            fail("Expected CancellationException to propagate")
        } catch (_: CancellationException) {
            assertEquals(1, attempts)
        }
    }
}
