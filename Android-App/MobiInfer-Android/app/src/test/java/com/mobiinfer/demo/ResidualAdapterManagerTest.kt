package com.mobiinfer.demo

import android.content.SharedPreferences
import com.sun.net.httpserver.HttpServer
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.IOException
import java.net.InetSocketAddress
import java.security.MessageDigest
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

class ResidualAdapterManagerTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun mirrorOrderingRespectsChinaVsOverseasPreference() {
        val cnSources = ResidualAdapterManager.buildOrderedSources(preferGlobal = false)
        assertEquals(2, cnSources.size)
        assertEquals(ModelDownloadMirrors.LABEL_MODELSCOPE, cnSources[0].label)
        assertEquals(ResidualAdapterManager.MODELSCOPE_URL, cnSources[0].url)
        assertEquals(ModelDownloadMirrors.LABEL_HUGGINGFACE, cnSources[1].label)
        assertEquals(ResidualAdapterManager.HUGGINGFACE_URL, cnSources[1].url)

        val globalSources = ResidualAdapterManager.buildOrderedSources(preferGlobal = true)
        assertEquals(2, globalSources.size)
        assertEquals(ModelDownloadMirrors.LABEL_HUGGINGFACE, globalSources[0].label)
        assertEquals(ResidualAdapterManager.HUGGINGFACE_URL, globalSources[0].url)
        assertEquals(ModelDownloadMirrors.LABEL_MODELSCOPE, globalSources[1].label)
        assertEquals(ResidualAdapterManager.MODELSCOPE_URL, globalSources[1].url)
    }

    @Test
    fun applicabilityMatchesSupportedHexagonMoeFamiliesOnly() {
        val supportedFamilies = listOf(
            "qwen4-35b-a3b-iq2-nl-g16",
            "qwen4-35b-a3b-mix23",
            "qwen4-35b-a3b-iq3-nl-g16",
            "qwen4-35b-a3b-iq4-nl",
            "qwen4-35b-a3b-iq5-nl-g16",
            "qwen35-35b-a3b-q2k",
            "qwen35-35b-a3b-q3km",
            "qwen35-35b-a3b",
            "minicpm5-15b-a2.5b-q3k-compact",
            "minicpm5-15b-a2.5b-q40",
            "minicpm-v-4_7",
            "q2k-full",
        )
        for (id in supportedFamilies) {
            val model = requireNotNull(ModelInfo.findModelFor(id, RuntimeBackend.NPU_HEXAGON)) { "missing model $id" }
            assertTrue(
                "Supported NPU MoE $id should be applicable",
                ResidualAdapterManager.isApplicableModel(model, RuntimeBackend.NPU_HEXAGON)
            )
            assertFalse(
                "$id on Vulkan must not apply HTP residual adapter",
                ResidualAdapterManager.isApplicableModel(model, RuntimeBackend.GPU_VULKAN)
            )
            assertFalse(
                "$id on CPU must not apply HTP residual adapter",
                ResidualAdapterManager.isApplicableModel(model, RuntimeBackend.CPU)
            )
        }

        val unsupported = ModelInfo.ALL_KNOWN_MODELS.filter { model ->
            !ResidualAdapterManager.isApplicableModelId(model.id)
        }
        assertTrue("Catalog should still contain models without adapters", unsupported.isNotEmpty())
        for (model in unsupported) {
            assertFalse(
                "Unsupported model ${model.id} must NEVER receive a residual adapter",
                ResidualAdapterManager.isApplicableModel(model, RuntimeBackend.NPU_HEXAGON)
            )
        }
        val unsupportedIds = listOf("sage-a1.5", "qwen3-30b-a3b", "qwen3-vl-4b-instruct")
        for (id in unsupportedIds) {
            assertFalse("$id has no residual adapter", ResidualAdapterManager.isApplicableModelId(id))
        }

        assertFalse(ResidualAdapterManager.isApplicableModelId(null))
        assertFalse(ResidualAdapterManager.isApplicableModelId(""))
        assertTrue(ResidualAdapterManager.isApplicableModelId("qwen4-35b-a3b-gsq-rco-q3k"))
        assertTrue(ResidualAdapterManager.isApplicableModelId("qwen35-35b-a3b-q2k"))
        assertTrue(ResidualAdapterManager.isApplicableModelId("qwen35-35b-a3b"))
        assertTrue(ResidualAdapterManager.isApplicableModelId("minicpm-v-4_7"))
        assertTrue(ResidualAdapterManager.isApplicableModelId("q2k-full"))
        assertTrue(ResidualAdapterManager.isApplicableModelId("minicpm5-15b-a2.5b-q3k-compact"))
        assertTrue(ResidualAdapterManager.isApplicableModelId("minicpm5-15b-a2.5b-q40"))
        assertFalse(ResidualAdapterManager.isApplicableLoadedModel("qwen4-35b-a3b-q2k", RuntimeBackend.NPU_HEXAGON, isMoe = false))
        assertTrue(ResidualAdapterManager.isApplicableLoadedModel("qwen4-35b-a3b-q2k", RuntimeBackend.NPU_HEXAGON, isMoe = true))
        assertTrue(ResidualAdapterManager.isApplicableLoadedModel("qwen4-35b-a3b-gsq-rco-q3k", RuntimeBackend.NPU_HEXAGON, isMoe = true))
        assertTrue(ResidualAdapterManager.isApplicableLoadedModel("qwen35-35b-a3b-q2k", RuntimeBackend.NPU_HEXAGON, isMoe = true))
        assertTrue(ResidualAdapterManager.isApplicableLoadedModel("minicpm5-15b-a2.5b-q40", RuntimeBackend.NPU_HEXAGON, isMoe = true))
        assertTrue(ResidualAdapterManager.isApplicableLoadedModel("minicpm-v-4_7", RuntimeBackend.NPU_HEXAGON, isMoe = true))
        assertFalse(ResidualAdapterManager.isApplicableLoadedModel("minicpm-v-4_7", RuntimeBackend.GPU_VULKAN, isMoe = true))
        assertFalse(ResidualAdapterManager.isApplicableLoadedModel("minicpm-v-4_7", RuntimeBackend.NPU_HEXAGON, isMoe = false))
    }

    @Test
    fun eachSupportedFamilyHasDistinctAdapterPathMetadataAndMirrors() {
        val filesDir = tempFolder.newFolder("shared_files")
        val cases = listOf(
            Triple("qwen4-35b-a3b-q2k", ResidualAdapterManager.QWEN4, 1_297_912L),
            Triple("minicpm5-15b-a2.5b-q3k-compact", ResidualAdapterManager.MINICPM5, 453_952L),
            Triple("minicpm5-15b-a2.5b-q40", ResidualAdapterManager.MINICPM5, 453_952L),
            Triple("minicpm-v-4_7", ResidualAdapterManager.MINICPM_V47, 605_232L),
            Triple("q2k-full", ResidualAdapterManager.MINICPM_V47, 605_232L),
            Triple("qwen35-35b-a3b-q2k", ResidualAdapterManager.QWEN35, 605_224L),
            Triple("qwen35-35b-a3b-q3km", ResidualAdapterManager.QWEN35, 605_224L),
            Triple("qwen35-35b-a3b", ResidualAdapterManager.QWEN35, 605_224L),
        )
        for ((modelId, expectedSpec, expectedSize) in cases) {
            val spec = requireNotNull(ResidualAdapterManager.adapterForModelId(modelId))
            assertEquals(expectedSpec, spec)
            assertEquals(expectedSize, spec.expectedSizeBytes)
            assertTrue(spec.expectedSha256.length == 64)
            assertTrue(spec.modelscopeUrl.endsWith("/${spec.modelscopeRepo}/resolve/master/edit.safetensors"))
            val dest = ResidualAdapterManager.adapterFile(filesDir, spec)
            assertEquals(ResidualAdapterManager.ADAPTER_FILE_NAME, dest.name)
            assertEquals(filesDir, dest.parentFile!!.parentFile!!.parentFile!!.parentFile)
        }
        assertEquals(4, ResidualAdapterManager.ALL_SPECS.map { it.relativeDir }.toSet().size)
        assertEquals(1.5f, ResidualAdapterManager.MINICPM_V47.defaultScale, 0.0f)
        assertEquals(1.0f, ResidualAdapterManager.MINICPM5.defaultScale, 0.0f)
        assertEquals(1.5f, ResidualAdapterManager.QWEN35.defaultScale, 0.0f)

        // New adapters are ModelScope-only; Qwen4 keeps HF + ModelScope failover.
        for (preferGlobal in listOf(false, true)) {
            val msOnly = ResidualAdapterManager.buildOrderedSources(preferGlobal, ResidualAdapterManager.MINICPM5)
            assertEquals(1, msOnly.size)
            assertEquals(ModelDownloadMirrors.LABEL_MODELSCOPE, msOnly[0].label)
            assertEquals(ResidualAdapterManager.MINICPM5.modelscopeUrl, msOnly[0].url)
            val qwen35Sources = ResidualAdapterManager.buildOrderedSources(preferGlobal, ResidualAdapterManager.QWEN35)
            assertEquals(1, qwen35Sources.size)
            assertEquals(ResidualAdapterManager.QWEN35.modelscopeUrl, qwen35Sources[0].url)
            val mcV47Sources = ResidualAdapterManager.buildOrderedSources(preferGlobal, ResidualAdapterManager.MINICPM_V47)
            assertEquals(1, mcV47Sources.size)
            assertEquals(ResidualAdapterManager.MINICPM_V47.modelscopeUrl, mcV47Sources[0].url)
        }
        assertTrue(ResidualAdapterManager.adapterFile(filesDir, ResidualAdapterManager.QWEN4) !=
            ResidualAdapterManager.adapterFile(filesDir, ResidualAdapterManager.MINICPM5))
        assertTrue(ResidualAdapterManager.adapterFile(filesDir, ResidualAdapterManager.MINICPM5) !=
            ResidualAdapterManager.adapterFile(filesDir, ResidualAdapterManager.MINICPM_V47))
        assertTrue(ResidualAdapterManager.adapterFile(filesDir, ResidualAdapterManager.MINICPM_V47) !=
            ResidualAdapterManager.adapterFile(filesDir, ResidualAdapterManager.QWEN35))
    }

    @Test
    fun downloadVerifiesExactSizeAndSha256AndCachesOnDisk() = runBlocking {
        val payload = ByteArray(4096) { i -> ((i * 31 + 7) and 0xFF).toByte() }
        val expectedSha = sha256Hex(payload)
        val hits = AtomicInteger(0)

        withLoopbackServer { server ->
            server.createContext("/edit.safetensors") { ex ->
                hits.incrementAndGet()
                ex.responseHeaders.add("Content-Type", "application/octet-stream")
                ex.sendResponseHeaders(200, payload.size.toLong())
                ex.responseBody.use { it.write(payload) }
            }
            val url = "http://127.0.0.1:${server.address.port}/edit.safetensors"
            val filesDir = tempFolder.newFolder("app_files")

            val first = ResidualAdapterManager.ensureDownloaded(
                filesDir = filesDir,
                sources = listOf(RemoteMirrorSource("Test", url)),
                expectedSizeBytes = payload.size.toLong(),
                maxDownloadBytes = 16_384L,
                expectedSha256 = expectedSha,
                allowLoopbackHttpForTest = true,
            )
            assertEquals(ResidualAdapterManager.adapterFile(filesDir), first)
            assertArrayEquals(payload, first.readBytes())
            assertEquals(1, hits.get())
            assertEquals(
                emptyList<String>(),
                first.parentFile!!.list()?.filter { it.endsWith(".tmp") }.orEmpty()
            )
            assertTrue(
                "Residual adapter temp files must be recognized by DownloadCleanupHelper",
                DownloadCleanupHelper.isIncompleteDownloadFile(
                    File("${ResidualAdapterManager.ADAPTER_FILE_NAME}.12345.tmp")
                )
            )

            // Second call must hit verified cache with zero network requests.
            val second = ResidualAdapterManager.ensureDownloaded(
                filesDir = filesDir,
                sources = listOf(RemoteMirrorSource("Test", url)),
                expectedSizeBytes = payload.size.toLong(),
                maxDownloadBytes = 16_384L,
                expectedSha256 = expectedSha,
                allowLoopbackHttpForTest = true,
            )
            assertEquals(first, second)
            assertEquals(1, hits.get())
        }
    }

    @Test
    fun downloadWritesToPerFamilyDestinationWithoutTouchingOtherAdapters() = runBlocking {
        val payload = ByteArray(1536) { i -> ((i * 13 + 5) and 0xFF).toByte() }
        val expectedSha = sha256Hex(payload)
        withLoopbackServer { server ->
            server.createContext("/edit.safetensors") { ex ->
                ex.sendResponseHeaders(200, payload.size.toLong())
                ex.responseBody.use { it.write(payload) }
            }
            val url = "http://127.0.0.1:${server.address.port}/edit.safetensors"
            val filesDir = tempFolder.newFolder("per_family_files")
            val dest = ResidualAdapterManager.adapterFile(filesDir, ResidualAdapterManager.MINICPM5)
            val result = ResidualAdapterManager.ensureDownloaded(
                filesDir = filesDir,
                sources = listOf(RemoteMirrorSource("Test", url)),
                expectedSizeBytes = payload.size.toLong(),
                maxDownloadBytes = 8192L,
                expectedSha256 = expectedSha,
                allowLoopbackHttpForTest = true,
                destFile = dest,
            )
            assertEquals(dest, result)
            assertArrayEquals(payload, result.readBytes())
            assertFalse(ResidualAdapterManager.adapterFile(filesDir, ResidualAdapterManager.QWEN4).exists())
            assertFalse(ResidualAdapterManager.adapterFile(filesDir, ResidualAdapterManager.QWEN35).exists())
            assertNull(ResidualAdapterManager.verifiedPathOrNull(filesDir))
        }
    }

    @Test
    fun corruptPrimaryFailsOverToRedirectedFallbackAndCleansTempFiles() = runBlocking {
        val validPayload = ByteArray(2048) { i -> ((i * 17 + 3) and 0xFF).toByte() }
        val corruptPayload = validPayload.copyOf().also { it[0] = (it[0].toInt() xor 0xFF).toByte() }
        val expectedSha = sha256Hex(validPayload)

        withLoopbackServer { server ->
            server.createContext("/corrupt") { ex ->
                ex.sendResponseHeaders(200, corruptPayload.size.toLong())
                ex.responseBody.use { it.write(corruptPayload) }
            }
            server.createContext("/redirect") { ex ->
                ex.responseHeaders.add("Location", "/valid")
                ex.sendResponseHeaders(302, -1)
                ex.close()
            }
            server.createContext("/valid") { ex ->
                ex.sendResponseHeaders(200, validPayload.size.toLong())
                ex.responseBody.use { it.write(validPayload) }
            }

            val base = "http://127.0.0.1:${server.address.port}"
            val filesDir = tempFolder.newFolder("failover_files")
            val result = ResidualAdapterManager.ensureDownloaded(
                filesDir = filesDir,
                sources = listOf(
                    RemoteMirrorSource("CorruptPrimary", "$base/corrupt"),
                    RemoteMirrorSource("RedirectFallback", "$base/redirect"),
                ),
                expectedSizeBytes = validPayload.size.toLong(),
                maxDownloadBytes = 8192L,
                expectedSha256 = expectedSha,
                allowLoopbackHttpForTest = true,
            )
            assertArrayEquals(validPayload, result.readBytes())
            val leftovers = result.parentFile!!.list()?.filter { it.endsWith(".tmp") }.orEmpty()
            assertTrue("No .tmp files should remain, found: $leftovers", leftovers.isEmpty())
        }
    }

    @Test
    fun oversizedAndCorruptResponsesAreRejectedWithoutLeavingDestinationOrTemp() = runBlocking {
        val expectedPayload = ByteArray(1024) { 0x5A }
        val oversizedPayload = ByteArray(4096) { 0x5A }
        val expectedSha = sha256Hex(expectedPayload)

        withLoopbackServer { server ->
            server.createContext("/oversized") { ex ->
                // Chunked transfer (0) bypasses Content-Length header to test streaming cap.
                ex.sendResponseHeaders(200, 0)
                ex.responseBody.use { it.write(oversizedPayload) }
            }
            server.createContext("/bad_hash") { ex ->
                val bad = ByteArray(1024) { 0x11 }
                ex.sendResponseHeaders(200, bad.size.toLong())
                ex.responseBody.use { it.write(bad) }
            }
            val base = "http://127.0.0.1:${server.address.port}"
            val filesDir = tempFolder.newFolder("reject_files")
            try {
                ResidualAdapterManager.ensureDownloaded(
                    filesDir = filesDir,
                    sources = listOf(
                        RemoteMirrorSource("Oversized", "$base/oversized"),
                        RemoteMirrorSource("BadHash", "$base/bad_hash"),
                    ),
                    expectedSizeBytes = expectedPayload.size.toLong(),
                    maxDownloadBytes = 2048L,
                    expectedSha256 = expectedSha,
                    allowLoopbackHttpForTest = true,
                )
                fail("Expected IOException for oversized + corrupt mirrors")
            } catch (_: IOException) {
                // Expected.
            }
            val dest = ResidualAdapterManager.adapterFile(filesDir)
            assertFalse("Destination must not exist after failed downloads", dest.exists())
            assertNull(ResidualAdapterManager.verifiedPathOrNull(filesDir))
            val leftovers = dest.parentFile?.list()?.filter { it.endsWith(".tmp") }.orEmpty()
            assertTrue("No .tmp files should remain after error, found: $leftovers", leftovers.isEmpty())
        }
    }

    @Test
    fun rejectsNonHttpsUrlsInProductionMode() {
        assertFalse(ResidualAdapterManager.isAllowedUrl("http://127.0.0.1:8080/edit.safetensors", allowLoopbackHttpForTest = false))
        assertFalse(ResidualAdapterManager.isAllowedUrl("http://modelscope.cn/edit.safetensors", allowLoopbackHttpForTest = false))
        assertFalse(ResidualAdapterManager.isAllowedUrl("https://user:pass@modelscope.cn/edit.safetensors", allowLoopbackHttpForTest = false))
        assertTrue(ResidualAdapterManager.isAllowedUrl(ResidualAdapterManager.MODELSCOPE_URL, allowLoopbackHttpForTest = false))
        assertTrue(ResidualAdapterManager.isAllowedUrl(ResidualAdapterManager.HUGGINGFACE_URL, allowLoopbackHttpForTest = false))
    }

    @Test
    fun cancellationAbortsDownloadPromptlyAndCleansTempFile() = runBlocking {
        val started = CountDownLatch(1)
        val release = CountDownLatch(1)
        withLoopbackServer { server ->
            server.createContext("/slow") { ex ->
                ex.sendResponseHeaders(200, 1024L)
                ex.responseBody.use { out ->
                    out.write(ByteArray(64) { 1 })
                    out.flush()
                    started.countDown()
                    release.await(5, TimeUnit.SECONDS)
                }
            }
            val url = "http://127.0.0.1:${server.address.port}/slow"
            val filesDir = tempFolder.newFolder("cancel_files")
            val job = async(Dispatchers.IO) {
                ResidualAdapterManager.ensureDownloaded(
                    filesDir = filesDir,
                    sources = listOf(RemoteMirrorSource("Slow", url)),
                    expectedSizeBytes = 1024L,
                    maxDownloadBytes = 4096L,
                    expectedSha256 = "0".repeat(64),
                    allowLoopbackHttpForTest = true,
                )
            }
            assertTrue("Server should receive request", started.await(3, TimeUnit.SECONDS))
            delay(50)
            job.cancel()
            try {
                job.await()
                fail("Expected CancellationException")
            } catch (_: CancellationException) {
                // Expected.
            } finally {
                release.countDown()
            }
            val dest = ResidualAdapterManager.adapterFile(filesDir)
            assertFalse(dest.exists())
            val leftovers = dest.parentFile?.list()?.filter { it.endsWith(".tmp") }.orEmpty()
            assertTrue("Temp file must be removed on cancel, found: $leftovers", leftovers.isEmpty())
        }
    }

    @Test
    fun prefsDefaultFalseAndToggleTransitionsPersistCleanly() {
        val prefs = InMemorySharedPreferences()
        assertFalse(ModelPrefsStore.isResidualAdapterEnabled(prefs))
        ModelPrefsStore.setResidualAdapterEnabled(prefs, true)
        assertTrue(ModelPrefsStore.isResidualAdapterEnabled(prefs))
        ModelPrefsStore.setResidualAdapterEnabled(prefs, false)
        assertFalse(ModelPrefsStore.isResidualAdapterEnabled(prefs))
    }

    @Test
    fun perFamilyPrefsAreIsolatedAndPreserveLegacyQwen4Key() {
        val prefs = InMemorySharedPreferences()

        // Enabling legacy Qwen4 key turns on all Qwen4 tiers ONLY — never bleeds into other families.
        ModelPrefsStore.setResidualAdapterEnabled(prefs, true)
        assertTrue(ModelPrefsStore.isResidualAdapterEnabled(prefs, "qwen4-35b-a3b-q2k"))
        assertTrue(ModelPrefsStore.isResidualAdapterEnabled(prefs, "qwen4-35b-a3b-q40"))
        assertTrue(ModelPrefsStore.isResidualAdapterEnabled(prefs, "qwen4-35b-a3b-gsq-rco-q3k"))
        assertFalse(ModelPrefsStore.isResidualAdapterEnabled(prefs, "minicpm5-15b-a2.5b-q3k-compact"))
        assertFalse(ModelPrefsStore.isResidualAdapterEnabled(prefs, "minicpm5-15b-a2.5b-q40"))
        assertFalse(ModelPrefsStore.isResidualAdapterEnabled(prefs, "minicpm-v-4_7"))
        assertFalse(ModelPrefsStore.isResidualAdapterEnabled(prefs, "q2k-full"))
        assertFalse(ModelPrefsStore.isResidualAdapterEnabled(prefs, "qwen35-35b-a3b-q2k"))

        // Enabling MiniCPM5 shares across MiniCPM5 tiers only and uses its own key.
        ModelPrefsStore.setResidualAdapterEnabled(prefs, "minicpm5-15b-a2.5b-q3k-compact", true)
        assertTrue(ModelPrefsStore.isResidualAdapterEnabled(prefs, "minicpm5-15b-a2.5b-q3k-compact"))
        assertTrue(ModelPrefsStore.isResidualAdapterEnabled(prefs, "minicpm5-15b-a2.5b-q40"))
        assertFalse(ModelPrefsStore.isResidualAdapterEnabled(prefs, "minicpm-v-4_7"))
        assertFalse(ModelPrefsStore.isResidualAdapterEnabled(prefs, "qwen35-35b-a3b"))

        // Disabling Qwen4 via per-model overload leaves MiniCPM5 enabled and updates legacy key.
        ModelPrefsStore.setResidualAdapterEnabled(prefs, "qwen4-35b-a3b-q40", false)
        assertFalse(ModelPrefsStore.isResidualAdapterEnabled(prefs))
        assertFalse(ModelPrefsStore.isResidualAdapterEnabled(prefs, "qwen4-35b-a3b-q2k"))
        assertTrue(ModelPrefsStore.isResidualAdapterEnabled(prefs, "minicpm5-15b-a2.5b-q40"))

        // Unsupported model IDs never persist and always read false.
        ModelPrefsStore.setResidualAdapterEnabled(prefs, "sage-a1.5", true)
        assertFalse(ModelPrefsStore.isResidualAdapterEnabled(prefs, "sage-a1.5"))
        assertFalse(ModelPrefsStore.isResidualAdapterEnabled(prefs, null))
    }

    @Test
    fun liveApplyGateAllowsSameFamilyOnlyAndBlocksCrossFamilyMismatch() {
        // Same family (even different quant tier) -> apply live with zero reload.
        assertTrue(
            ResidualAdapterManager.shouldApplyLiveToLoadedModel(
                targetModelId = "qwen4-35b-a3b-q40",
                loadedModelId = "qwen4-35b-a3b-q2k",
                loadedBackend = RuntimeBackend.NPU_HEXAGON,
                loadedIsMoe = true,
                allowLiveApply = true,
            )
        )
        assertTrue(
            ResidualAdapterManager.shouldApplyLiveToLoadedModel(
                targetModelId = "minicpm5-15b-a2.5b-q40",
                loadedModelId = "minicpm5-15b-a2.5b-q3k-compact",
                loadedBackend = RuntimeBackend.NPU_HEXAGON,
                loadedIsMoe = true,
            )
        )
        assertTrue(
            ResidualAdapterManager.shouldApplyLiveToLoadedModel(
                targetModelId = "q2k-full",
                loadedModelId = "minicpm-v-4_7",
                loadedBackend = RuntimeBackend.NPU_HEXAGON,
                loadedIsMoe = true,
            )
        )

        // Cross-family mismatch -> MUST NOT push target adapter onto loaded other-family model!
        assertFalse(
            ResidualAdapterManager.shouldApplyLiveToLoadedModel(
                targetModelId = "minicpm5-15b-a2.5b-q3k-compact",
                loadedModelId = "qwen4-35b-a3b-q2k",
                loadedBackend = RuntimeBackend.NPU_HEXAGON,
                loadedIsMoe = true,
            )
        )
        assertFalse(
            ResidualAdapterManager.shouldApplyLiveToLoadedModel(
                targetModelId = "qwen35-35b-a3b-q2k",
                loadedModelId = "minicpm-v-4_7",
                loadedBackend = RuntimeBackend.NPU_HEXAGON,
                loadedIsMoe = true,
            )
        )

        // No loaded model, non-NPU backend, non-MoE, or unsupported model -> do not push live.
        assertFalse(
            ResidualAdapterManager.shouldApplyLiveToLoadedModel(
                targetModelId = "qwen4-35b-a3b-q2k",
                loadedModelId = null,
                loadedBackend = RuntimeBackend.NPU_HEXAGON,
                loadedIsMoe = false,
            )
        )
        assertFalse(
            ResidualAdapterManager.shouldApplyLiveToLoadedModel(
                targetModelId = "qwen4-35b-a3b-q2k",
                loadedModelId = "qwen4-35b-a3b-q2k",
                loadedBackend = RuntimeBackend.GPU_VULKAN,
                loadedIsMoe = true,
            )
        )
        assertFalse(
            ResidualAdapterManager.shouldApplyLiveToLoadedModel(
                targetModelId = "qwen4-35b-a3b-q2k",
                loadedModelId = "qwen4-35b-a3b-q2k",
                loadedBackend = RuntimeBackend.NPU_HEXAGON,
                loadedIsMoe = false,
            )
        )
        assertFalse(
            ResidualAdapterManager.shouldApplyLiveToLoadedModel(
                targetModelId = "sage-a1.5",
                loadedModelId = "qwen4-35b-a3b-q2k",
                loadedBackend = RuntimeBackend.NPU_HEXAGON,
                loadedIsMoe = true,
            )
        )
    }

    @Test
    fun xiaomiDefersBothEnableAndDisableForTheLoadedFamily() {
        val prefs = InMemorySharedPreferences()
        val target = "qwen4-35b-a3b-q40"
        val loaded = "qwen4-35b-a3b-q2k"

        for (enabled in listOf(true, false)) {
            ModelPrefsStore.setResidualAdapterEnabled(prefs, target, enabled)
            assertEquals(enabled, ModelPrefsStore.isResidualAdapterEnabled(prefs, loaded))
            assertEquals(
                ResidualAdapterManager.LoadedModelAction.DEFERRED_RELOAD,
                ResidualAdapterManager.loadedModelAction(
                    target, loaded, RuntimeBackend.NPU_HEXAGON, loadedIsMoe = true, allowLiveApply = false,
                ),
            )
            assertFalse(
                ResidualAdapterManager.shouldApplyLiveToLoadedModel(
                    target, loaded, RuntimeBackend.NPU_HEXAGON, loadedIsMoe = true, allowLiveApply = false,
                ),
            )
        }
    }

    @Test
    fun xiaomiSavesOtherOrUnloadedFamilyWithoutRequestingReload() {
        val prefs = InMemorySharedPreferences()
        val target = "qwen4-35b-a3b-q40"
        ModelPrefsStore.setResidualAdapterEnabled(prefs, target, true)

        for (loaded in listOf(null, "minicpm-v-4_7")) {
            assertEquals(
                ResidualAdapterManager.LoadedModelAction.SAVE_ONLY,
                ResidualAdapterManager.loadedModelAction(
                    target, loaded, RuntimeBackend.NPU_HEXAGON, loadedIsMoe = loaded != null, allowLiveApply = false,
                ),
            )
        }
        assertTrue(ModelPrefsStore.isResidualAdapterEnabled(prefs, target))
        assertFalse(ModelPrefsStore.isResidualAdapterEnabled(prefs, "minicpm-v-4_7"))
    }

    @Test
    fun effectiveUiSwitchCheckedRequiresBothPrefAndVerifiedFileOnDisk() {
        val filesDir = tempFolder.newFolder("ui_checked_files")

        // Pref true but file missing -> MUST show unchecked (never false-positive green toggle).
        assertFalse(
            ResidualAdapterManager.isEffectiveUiSwitchChecked(
                filesDir = filesDir,
                modelId = "minicpm5-15b-a2.5b-q3k-compact",
                prefEnabled = true,
            )
        )
        // Corrupt / wrong-size file at the expected location -> still unchecked.
        val mcFile = ResidualAdapterManager.adapterFile(filesDir, ResidualAdapterManager.MINICPM5)
        mcFile.parentFile!!.mkdirs()
        mcFile.writeBytes(ByteArray(128) { 0x42 })
        assertFalse(
            ResidualAdapterManager.isEffectiveUiSwitchChecked(
                filesDir = filesDir,
                modelId = "minicpm5-15b-a2.5b-q3k-compact",
                prefEnabled = true,
            )
        )
        // Unsupported model -> always unchecked.
        assertFalse(
            ResidualAdapterManager.isEffectiveUiSwitchChecked(
                filesDir = filesDir,
                modelId = "sage-a1.5",
                prefEnabled = true,
            )
        )

        // Exact verified payload on disk: checked iff prefEnabled == true.
        val validPayload = ByteArray(1024) { i -> ((i * 29 + 11) and 0xFF).toByte() }
        val validSha = sha256Hex(validPayload)
        val verifiedFile = File(filesDir, "verified_edit.safetensors").apply { writeBytes(validPayload) }
        assertTrue(
            ResidualAdapterManager.isEffectiveUiSwitchChecked(
                file = verifiedFile,
                expectedSizeBytes = validPayload.size.toLong(),
                expectedSha256 = validSha,
                prefEnabled = true,
            )
        )
        assertFalse(
            ResidualAdapterManager.isEffectiveUiSwitchChecked(
                file = verifiedFile,
                expectedSizeBytes = validPayload.size.toLong(),
                expectedSha256 = validSha,
                prefEnabled = false,
            )
        )
        // Flipping 1 byte corrupts SHA-256 -> drops back to unchecked.
        val corrupted = validPayload.copyOf().also { it[0] = (it[0].toInt() xor 0x01).toByte() }
        verifiedFile.writeBytes(corrupted)
        assertFalse(
            ResidualAdapterManager.isEffectiveUiSwitchChecked(
                file = verifiedFile,
                expectedSizeBytes = validPayload.size.toLong(),
                expectedSha256 = validSha,
                prefEnabled = true,
            )
        )
    }

    private suspend fun withLoopbackServer(block: suspend (HttpServer) -> Unit) {
        val server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.start()
        try {
            block(server)
        } finally {
            server.stop(0)
        }
    }

    private fun sha256Hex(bytes: ByteArray): String =
        ResidualAdapterManager.toHexLower(MessageDigest.getInstance("SHA-256").digest(bytes))

    private class InMemorySharedPreferences : SharedPreferences {
        private val map = LinkedHashMap<String, Any?>()

        override fun getAll(): MutableMap<String, *> = LinkedHashMap(map)
        override fun getString(key: String?, defValue: String?): String? = map[key] as? String ?: defValue
        @Suppress("UNCHECKED_CAST")
        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? =
            map[key] as? MutableSet<String> ?: defValues
        override fun getInt(key: String?, defValue: Int): Int = map[key] as? Int ?: defValue
        override fun getLong(key: String?, defValue: Long): Long = map[key] as? Long ?: defValue
        override fun getFloat(key: String?, defValue: Float): Float = map[key] as? Float ?: defValue
        override fun getBoolean(key: String?, defValue: Boolean): Boolean = map[key] as? Boolean ?: defValue
        override fun contains(key: String?): Boolean = map.containsKey(key)
        override fun registerOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) {}
        override fun unregisterOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) {}

        override fun edit(): SharedPreferences.Editor = object : SharedPreferences.Editor {
            private val pending = LinkedHashMap<String, Any?>()
            private var clearAll = false

            override fun putString(key: String?, value: String?) = apply { if (key != null) pending[key] = value }
            override fun putStringSet(key: String?, values: MutableSet<String>?) = apply { if (key != null) pending[key] = values }
            override fun putInt(key: String?, value: Int) = apply { if (key != null) pending[key] = value }
            override fun putLong(key: String?, value: Long) = apply { if (key != null) pending[key] = value }
            override fun putFloat(key: String?, value: Float) = apply { if (key != null) pending[key] = value }
            override fun putBoolean(key: String?, value: Boolean) = apply { if (key != null) pending[key] = value }
            override fun remove(key: String?) = apply { if (key != null) pending[key] = null }
            override fun clear() = apply { clearAll = true }
            override fun commit(): Boolean {
                apply()
                return true
            }
            override fun apply() {
                if (clearAll) map.clear()
                for ((k, v) in pending) {
                    if (v == null) map.remove(k) else map[k] = v
                }
            }
        }
    }
}
