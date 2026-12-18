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
    fun applicabilityMatchesOnlyQwen4HexagonMoeModels() {
        val qwen4Models = ModelInfo.ALL_KNOWN_MODELS.filter { it.id.startsWith("qwen4-") }
        assertTrue("Catalog must contain Qwen4 tiers", qwen4Models.size >= 4)
        for (model in qwen4Models) {
            assertTrue(
                "Qwen4 NPU MoE ${model.id} should be applicable",
                ResidualAdapterManager.isApplicableModel(model, RuntimeBackend.NPU_HEXAGON)
            )
            assertFalse(
                "Qwen4 on Vulkan must not apply HTP residual adapter",
                ResidualAdapterManager.isApplicableModel(model, RuntimeBackend.GPU_VULKAN)
            )
            assertFalse(
                "Qwen4 on CPU must not apply HTP residual adapter",
                ResidualAdapterManager.isApplicableModel(model, RuntimeBackend.CPU)
            )
        }

        val gsqRco = requireNotNull(ModelInfo.findModelFor("qwen4-35b-a3b-gsq-rco-q3k", RuntimeBackend.NPU_HEXAGON))
        assertTrue(ResidualAdapterManager.isApplicableModel(gsqRco, RuntimeBackend.NPU_HEXAGON))
        assertFalse(ResidualAdapterManager.isApplicableModel(gsqRco, RuntimeBackend.GPU_VULKAN))

        val mc5Q3k = requireNotNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q3k-compact", RuntimeBackend.NPU_HEXAGON))
        val mc5Q4km = requireNotNull(ModelInfo.findModelFor("minicpm5-15b-a2.5b-q4km", RuntimeBackend.NPU_HEXAGON))
        assertFalse(ResidualAdapterManager.isApplicableModel(mc5Q3k, RuntimeBackend.NPU_HEXAGON))
        assertFalse(ResidualAdapterManager.isApplicableModel(mc5Q4km, RuntimeBackend.NPU_HEXAGON))

        val nonQwen4Models = ModelInfo.ALL_KNOWN_MODELS.filterNot { it.id.startsWith("qwen4-") }
        assertTrue(nonQwen4Models.isNotEmpty())
        for (model in nonQwen4Models) {
            assertFalse(
                "Non-Qwen4 model ${model.id} must NEVER receive Qwen4 residual adapter",
                ResidualAdapterManager.isApplicableModel(model, RuntimeBackend.NPU_HEXAGON)
            )
        }

        assertFalse(ResidualAdapterManager.isApplicableModelId(null))
        assertFalse(ResidualAdapterManager.isApplicableModelId(""))
        assertFalse(ResidualAdapterManager.isApplicableModelId("qwen35-35b-a3b-q2k"))
        assertFalse(ResidualAdapterManager.isApplicableModelId("minicpm-v-4_7"))
        assertFalse(ResidualAdapterManager.isApplicableModelId("minicpm5-15b-a2.5b-q3k-compact"))
        assertFalse(ResidualAdapterManager.isApplicableModelId("minicpm5-15b-a2.5b-q4km"))
        assertTrue(ResidualAdapterManager.isApplicableModelId("qwen4-35b-a3b-gsq-rco-q3k"))
        assertFalse(ResidualAdapterManager.isApplicableLoadedModel("qwen4-35b-a3b-q2k", RuntimeBackend.NPU_HEXAGON, isMoe = false))
        assertTrue(ResidualAdapterManager.isApplicableLoadedModel("qwen4-35b-a3b-q2k", RuntimeBackend.NPU_HEXAGON, isMoe = true))
        assertTrue(ResidualAdapterManager.isApplicableLoadedModel("qwen4-35b-a3b-gsq-rco-q3k", RuntimeBackend.NPU_HEXAGON, isMoe = true))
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
