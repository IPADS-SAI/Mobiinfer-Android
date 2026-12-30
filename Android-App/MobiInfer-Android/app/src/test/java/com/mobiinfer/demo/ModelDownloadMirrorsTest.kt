package com.mobiinfer.demo

import com.mobiinfer.demo.model.ExternalMoEPackage
import com.mobiinfer.demo.model.ImagePackage
import com.mobiinfer.demo.model.ModelSource
import com.mobiinfer.demo.model.PackageFile
import com.mobiinfer.demo.model.singleModel
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.assertThrows
import org.junit.Assert.fail
import org.junit.Test
import java.io.IOException

class ModelDownloadMirrorsTest {

    @Test
    fun manifestNormalizesDotSlashAndDeduplicatesIdenticalDigests() {
        val digest = "a".repeat(64)
        val entries = ModelDownloadMirrors.parseChecksumManifest(sequenceOf(
            "${digest.uppercase()} *./experts/layer 01.bin",
            "$digest  experts/layer 01.bin",
        ))
        assertEquals(listOf(digest to "experts/layer 01.bin"), entries)
    }

    @Test
    fun manifestRejectsInvalidNormalizedPaths() {
        val digest = "a".repeat(64)
        for (path in listOf("./", "*", "/shard", "./../shard", "./dir//shard", "./dir\\shard")) {
            assertThrows(IllegalArgumentException::class.java) {
                ModelDownloadMirrors.parseChecksumManifest(sequenceOf("$digest  $path"))
            }
        }
    }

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
        val source = ModelSource(msRepo = "org/sample-bundle", hfRepo = "org/sample-bundle")
        val bundle = ExternalMoEPackage(
            quant = "Q2_K", description = ModelDescriptionKey.V47_NPU,
            gguf = PackageFile("models/main.gguf"), source = source,
            totalBytes = 1024L, layers = 40, draft = PackageFile("models/draft-q4_0.gguf"),
        )
        val sampleModel = ModelInfo(singleModel("sample-dual-bundle", "Sample Dual Bundle", bundle), RuntimeBackend.NPU_HEXAGON)

        // Overseas (preferGlobal = true): HuggingFace first, ModelScope second.
        val overseasManifest = ModelDownloadMirrors.buildModelFileSources(
            model = sampleModel,
            relativePath = requireNotNull(sampleModel.bundleManifestFile),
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

        val image = ImagePackage(
            description = ModelDescriptionKey.MOSS_Q4,
            gguf = PackageFile("dit.gguf"), source = source, steps = 8, cfg = 1f,
            extraBytes = mapOf("shared/text_encoder.gguf" to 512L),
        )
        val imageModel = ModelInfo(singleModel("sample-image", "Sample Image", image), RuntimeBackend.NPU_HEXAGON)
        val extraSources = ModelDownloadMirrors.buildModelFileSources(
            model = imageModel,
            relativePath = imageModel.extraFiles.single(),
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
