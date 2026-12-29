package com.mobiinfer.demo

import com.mobiinfer.demo.model.ExternalMoEPackage
import com.mobiinfer.demo.model.ModelSource
import com.mobiinfer.demo.model.PackageFile
import com.mobiinfer.demo.model.singleModel
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelUpdateInfoTest {

    private fun sha256Hex(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    @Test
    fun resolveToolPromptReloadReasonDistinguishesImageToolFromAgentTools() {
        assertEquals(
            ChatModelSessionCoordinator.ToolPromptReloadReason.NONE,
            ChatModelSessionCoordinator.resolveToolPromptReloadReason(
                includeToolPromptCheck = true,
                appliedImageTool = false,
                currentImageTool = false,
                appliedAgentFingerprint = "",
                currentAgentFingerprint = "",
            ),
        )
        assertEquals(
            ChatModelSessionCoordinator.ToolPromptReloadReason.IMAGE_TOOL_ONLY,
            ChatModelSessionCoordinator.resolveToolPromptReloadReason(
                includeToolPromptCheck = true,
                appliedImageTool = false,
                currentImageTool = true,
                appliedAgentFingerprint = "",
                currentAgentFingerprint = "",
            ),
        )
        assertEquals(
            ChatModelSessionCoordinator.ToolPromptReloadReason.AGENT_TOOLS,
            ChatModelSessionCoordinator.resolveToolPromptReloadReason(
                includeToolPromptCheck = true,
                appliedImageTool = false,
                currentImageTool = false,
                appliedAgentFingerprint = "",
                currentAgentFingerprint = "web_search=1",
            ),
        )
        assertEquals(
            ChatModelSessionCoordinator.ToolPromptReloadReason.AGENT_TOOLS,
            ChatModelSessionCoordinator.resolveToolPromptReloadReason(
                includeToolPromptCheck = true,
                appliedImageTool = false,
                currentImageTool = true,
                appliedAgentFingerprint = "",
                currentAgentFingerprint = "web_search=1",
            ),
        )
        assertEquals(
            ChatModelSessionCoordinator.ToolPromptReloadReason.NONE,
            ChatModelSessionCoordinator.resolveToolPromptReloadReason(
                includeToolPromptCheck = false,
                appliedImageTool = false,
                currentImageTool = true,
                appliedAgentFingerprint = "",
                currentAgentFingerprint = "web_search=1",
            ),
        )
    }

    @Test
    fun inspectBundleUpdateInDirIdentifiesOutdatedDraftMmprojAndExperts() {
        val root = Files.createTempDirectory("bundle_update_test").toFile()
        try {
            val modelsDir = File(root, "models").apply { mkdirs() }
            val expertsDir = File(root, "experts-htp-tiled").apply { mkdirs() }

            val draftBytes = "old-draft-payload".toByteArray()
            val mmprojBytes = "matching-mmproj".toByteArray()
            val manifestBytes = """{"entries":[]}""".toByteArray()

            File(modelsDir, "draft.gguf").writeBytes(draftBytes)
            File(modelsDir, "mmproj.gguf").writeBytes(mmprojBytes)
            File(expertsDir, "manifest.json").writeBytes(manifestBytes)

            val matchingMmprojSha = sha256Hex(mmprojBytes)
            val matchingManifestSha = sha256Hex(manifestBytes)
            val newDraftSha = sha256Hex("new-draft-payload".toByteArray())

            fun bundle(
                draftSha256: String = newDraftSha,
                mmprojSha256: String = matchingMmprojSha,
                expertsManifestSha256: String = matchingManifestSha,
            ): ModelInfo {
                val weights = ExternalMoEPackage(
                    quant = "Q2_K",
                    description = ModelDescriptionKey.QWEN4,
                    gguf = PackageFile("models/main.gguf"),
                    source = ModelSource(),
                    totalBytes = 0L,
                    layers = 40,
                    projector = PackageFile("models/mmproj.gguf", sha256 = mmprojSha256, bytes = 489_748_896L),
                    draft = PackageFile("models/draft.gguf", sha256 = draftSha256, bytes = 317_882_528L),
                    expertsSha256 = expertsManifestSha256,
                )
                return ModelInfo(singleModel("test-moe", "Test MoE", weights), RuntimeBackend.NPU_HEXAGON)
            }

            // 1. Draft-only update: reports draft + exact draftBytes (~303 MiB).
            val draftOnly = ModelStorage.inspectBundleUpdateInDir(root, bundle())
            assertTrue(draftOnly.hasAnyUpdate)
            assertTrue(draftOnly.hasDraftUpdate)
            assertFalse(draftOnly.hasMmprojUpdate)
            assertFalse(draftOnly.hasExpertsUpdate)
            assertEquals(317_882_528L, draftOnly.estimatedDownloadBytes)

            // 2. Draft + mmproj update: sums both component sizes.
            val both = ModelStorage.inspectBundleUpdateInDir(
                root,
                bundle(mmprojSha256 = sha256Hex("new-mmproj".toByteArray())),
            )
            assertTrue(both.hasDraftUpdate)
            assertTrue(both.hasMmprojUpdate)
            assertFalse(both.hasExpertsUpdate)
            assertEquals(317_882_528L + 489_748_896L, both.estimatedDownloadBytes)

            // 3. Experts update: size omitted (null) because per-layer delta varies.
            val withExperts = ModelStorage.inspectBundleUpdateInDir(
                root,
                bundle(expertsManifestSha256 = sha256Hex("new-manifest".toByteArray())),
            )
            assertTrue(withExperts.hasExpertsUpdate)
            assertNull(withExperts.estimatedDownloadBytes)

            // 4. All digests match -> no update.
            val upToDate = ModelStorage.inspectBundleUpdateInDir(
                root,
                bundle(draftSha256 = sha256Hex(draftBytes)),
            )
            assertFalse(upToDate.hasAnyUpdate)
            assertNull(upToDate.estimatedDownloadBytes)
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun formatCompactDownloadSizeFormatsMbAndGbCleanly() {
        assertNull(ModelAdapter.formatCompactDownloadSize(null))
        assertNull(ModelAdapter.formatCompactDownloadSize(0L))
        assertEquals("1 MB", ModelAdapter.formatCompactDownloadSize(512L))
        assertEquals("303 MB", ModelAdapter.formatCompactDownloadSize(317_882_528L))
        assertEquals("467 MB", ModelAdapter.formatCompactDownloadSize(489_748_896L))
        assertEquals("1.5 GB", ModelAdapter.formatCompactDownloadSize((1.5 * 1024 * 1024 * 1024).toLong()))
    }

    @Test
    fun parseNativeStatsPopulatesTokenCountsAndContextOccupancy() {
        val serverMetrics = ServerFirstChatBridge.TurnPerformanceMetrics(
            prefillMs = 400.0,
            prefillTokens = 128,
            decodeMs = 5000.0,
            decodeTokens = 256,
            visionEncodeMs = null,
            totalContextTokens = 1024,
            contextLimit = 16384,
        )
        val fromServer = LlamaPerformanceStatsParser.parseNativeStats(serverMetrics, null, loadedContextSize = 8192)
        assertEquals(128, fromServer.prefillTokens)
        assertEquals(256, fromServer.decodeTokens)
        assertEquals(1024, fromServer.contextUsedTokens)
        assertEquals(16384, fromServer.contextLimitTokens)

        val fromNative = LlamaPerformanceStatsParser.parseNativeStats(
            null,
            doubleArrayOf(250.0, 96.0, 2000.0, 144.0),
            loadedContextSize = 4096,
        )
        assertEquals(96, fromNative.prefillTokens)
        assertEquals(144, fromNative.decodeTokens)
        assertEquals(240, fromNative.contextUsedTokens)
        assertEquals(4096, fromNative.contextLimitTokens)
    }

    @Test
    fun contextFolderProgressivelyShrinksRecentTurnsAndCountsToolSchemasToPrevent4kOverflow() {
        // Reproduces live 4K context overflow where 3 recent long turns + active tool
        // schemas exceed n_ctx=4096 unless ContextFolder steps down recentTurns and
        // accounts for toolSchemasJson overhead.
        val longReply = "这是一段非常详细的端侧推理分析与实验数据总结，包含大量技术细节与基准测试说明。".repeat(45)
        val longToolOutput = "<untrusted_data source=\"web_search:exa\" nonce=\"abc123\">" +
            "Title: Long Web Search Result\nURL: https://example.com/article\n" +
            "Detailed web search snippet with benchmark numbers and architecture notes. ".repeat(60) +
            "</untrusted_data>"
        val history = listOf(
            LocalServerChatClient.ChatMessage.User("问题1：介绍端侧量化"),
            LocalServerChatClient.ChatMessage.Assistant(longReply),
            LocalServerChatClient.ChatMessage.User("问题2：对比不同KV缓存方案"),
            LocalServerChatClient.ChatMessage.Assistant(longReply),
            LocalServerChatClient.ChatMessage.User("问题3：联网查一下最新进展"),
            LocalServerChatClient.ChatMessage.Tool(toolCallId = "c1", name = "web_search", content = longToolOutput),
            LocalServerChatClient.ChatMessage.Assistant(longReply),
            LocalServerChatClient.ChatMessage.User("问题4：继续详细展开分析"),
            LocalServerChatClient.ChatMessage.Assistant(longReply),
        )
        val fakeToolSchemas = """[{"type":"function","function":{"name":"web_search","description":"${"x".repeat(900)}"}}]"""

        val res = ContextFolder.fold(
            systemPrompt = "你是 MobiInfer，一个运行在手机本地的 AI 助手。",
            history = history,
            currentUserMessage = LocalServerChatClient.ChatMessage.User("问题5：给出最终结论"),
            contextSize = 4096,
            policy = ContextCompressionPolicy.DEFAULT,
            toolSchemasJson = fakeToolSchemas,
        )

        assertTrue("Expected folding to activate", res.stats.didFold)
        assertTrue(
            "Expected progressive folding to fit strictly under 80% of 4096 (<=3276), got ${res.stats.foldedEstTokens}",
            res.stats.foldedEstTokens <= 3276,
        )
        assertTrue(
            "Expected recentTurns to step down below default 3, kept=${res.stats.preservedRecentTurns}",
            res.stats.preservedRecentTurns < ContextCompressionPolicy.DEFAULT_RECENT_TURNS,
        )
        assertTrue("Expected bulky recent tool output to be folded", res.stats.foldedToolMessages >= 1)
    }
}
