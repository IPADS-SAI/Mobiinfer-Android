package com.mobiinfer.demo

import com.mobiinfer.demo.imagegen.ImageTool
import com.mobiinfer.demo.imagegen.SystemPrompts
import java.nio.file.Files
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class TextIsolationAndHintsTest {

    @Test
    fun conversationTitleKeepsOnlyWholeSurrogatePairsAtLimit() {
        fun title(text: String) = ConversationStore.autoTitle(listOf(ChatMessage.UserMessage(1L, text)))
        val prefix = "a".repeat(23)
        assertEquals(prefix + "…", title(prefix + "😳💕"))
        val exact = "a".repeat(22) + "😳"
        assertEquals(exact, title(exact))
        assertEquals(exact + "…", title(exact + "💕"))
    }

    @Test
    fun blankDraftDoesNotRequireAConversationFileForRestore() {
        assertFalse(ConversationStore.hasPersistableContent(emptyList()))
        assertFalse(ConversationStore.hasPersistableContent(listOf(ChatMessage.WelcomeCard())))
        assertTrue(ConversationStore.hasPersistableContent(listOf(ChatMessage.UserMessage(1L, "hello"))))
    }

    @Test
    fun negativePromptHintReflectsCfgThreshold() {
        assertEquals(
            SettingsHintPolicy.NegativePromptHint.INACTIVE_AT_CFG_ONE,
            SettingsHintPolicy.resolveNegativePromptHint(1.0f),
        )
        assertEquals(
            SettingsHintPolicy.NegativePromptHint.INACTIVE_AT_CFG_ONE,
            SettingsHintPolicy.resolveNegativePromptHint(1.0f + 1e-6f),
        )
        assertEquals(
            SettingsHintPolicy.NegativePromptHint.ACTIVE_WITH_CFG,
            SettingsHintPolicy.resolveNegativePromptHint(1.1f),
        )
        assertEquals(
            SettingsHintPolicy.NegativePromptHint.ACTIVE_WITH_CFG,
            SettingsHintPolicy.resolveNegativePromptHint(3.0f),
        )
        assertEquals(
            SettingsHintPolicy.NegativePromptHint.ACTIVE_WITH_CFG,
            SettingsHintPolicy.resolveNegativePromptHint(4.0f),
        )
    }

    @Test
    fun imageCanvasImageToolAndLocalApiLanHintsResolveCleanly() {
        assertEquals(
            SettingsHintPolicy.ImageCanvasHint.STANDARD,
            SettingsHintPolicy.resolveImageCanvasHint(512, 512),
        )
        assertEquals(
            SettingsHintPolicy.ImageCanvasHint.STANDARD,
            SettingsHintPolicy.resolveImageCanvasHint(512, 768),
        )
        assertEquals(
            SettingsHintPolicy.ImageCanvasHint.LARGE_AREA,
            SettingsHintPolicy.resolveImageCanvasHint(768, 768),
        )
        assertEquals(
            SettingsHintPolicy.ImageCanvasHint.LARGE_AREA,
            SettingsHintPolicy.resolveImageCanvasHint(1024, 1024),
        )

        assertEquals(
            SettingsHintPolicy.ImageToolHint.AVAILABLE_NPU,
            SettingsHintPolicy.resolveImageToolHint(isHexagonNpu = true),
        )
        assertEquals(
            SettingsHintPolicy.ImageToolHint.UNSUPPORTED_NON_NPU,
            SettingsHintPolicy.resolveImageToolHint(isHexagonNpu = false),
        )

        assertEquals(
            SettingsHintPolicy.LocalApiLanWarningHint.NO_AUTH_KEY,
            SettingsHintPolicy.resolveLocalApiLanWarning(null),
        )
        assertEquals(
            SettingsHintPolicy.LocalApiLanWarningHint.NO_AUTH_KEY,
            SettingsHintPolicy.resolveLocalApiLanWarning("   "),
        )
        assertEquals(
            SettingsHintPolicy.LocalApiLanWarningHint.KEY_PROTECTED,
            SettingsHintPolicy.resolveLocalApiLanWarning("sk-local-test"),
        )
        assertEquals(
            SettingsHintPolicy.LocalApiLanWarningHint.KEY_PROTECTED,
            SettingsHintPolicy.resolveLocalApiLanWarning("", hasConfiguredKey = true),
        )
    }

    @Test
    fun appErrorClassifiesStrictlyAndUnwrapsNestedCauses() {
        assertEquals(
            AppError.ImageGenerationCancelled,
            AppErrorFormatter.classifyImageGenError("cancelled", isInit = false),
        )
        // Init diagnostics mentioning "cancel" must NOT be misclassified as cancellation.
        assertEquals(
            AppError.ImageEngineInitFailed("init canceled by watchdog"),
            AppErrorFormatter.classifyImageGenError("init canceled by watchdog", isInit = true),
        )
        assertEquals(
            AppError.ImageGenerationFailed("OOM while cancelling batch"),
            AppErrorFormatter.classifyImageGenError("OOM while cancelling batch", isInit = false),
        )
        assertEquals(
            AppError.ImageEngineInitFailed("new_sd_ctx failed"),
            AppErrorFormatter.classifyImageGenError("new_sd_ctx failed", isInit = true),
        )
        assertEquals(
            R.string.error_native_call_timed_out,
            AppErrorFormatter.messageRes(AppError.NativeCallTimedOut),
        )

        val root = AppErrorException(AppError.NativeLibraryIncompatible)
        val wrapped = IllegalStateException("Backend init failed", root)
        assertEquals(AppError.NativeLibraryIncompatible, AppErrorFormatter.findAppError(wrapped))
        assertNull(AppErrorFormatter.findAppError(IllegalStateException("unrelated")))
    }

    @Test
    fun conversationIdValidationRejectsPathTraversal() {
        assertTrue(ConversationStore.isValidConversationId("550e8400-e29b-41d4-a716-446655440000"))
        assertTrue(ConversationStore.isValidConversationId("conv_123.draft"))
        assertFalse(ConversationStore.isValidConversationId(null))
        assertFalse(ConversationStore.isValidConversationId(""))
        assertFalse(ConversationStore.isValidConversationId("."))
        assertFalse(ConversationStore.isValidConversationId(".."))
        assertFalse(ConversationStore.isValidConversationId("../shared_prefs"))
        assertFalse(ConversationStore.isValidConversationId("a/b"))
        assertFalse(ConversationStore.isValidConversationId("a\\b"))
    }

    @Test
    fun conversationRecoveryAndDeletionRejectAliasesAndUnexpectedChildren() {
        val tmp = Files.createTempDirectory("conversation-store").toFile().canonicalFile
        val links = mutableListOf<java.nio.file.Path>()
        try {
            val base = tmp.resolve("conversations").apply { mkdir() }
            fun create(dir: java.io.File) = dir.apply { mkdir() }.resolve("messages.json").apply { writeText("[]") }
            fun link(name: String, target: java.io.File) {
                links.add(Files.createSymbolicLink(base.resolve(name).toPath(), target.toPath()))
            }
            val valid = create(base.resolve("valid"))
            val outside = create(tmp.resolve("outside"))
            val invalid = create(base.resolve("bad id"))
            create(base.resolve("index.json"))
            link("alias", valid.parentFile!!)
            link("external", outside.parentFile!!)
            link("dangling", tmp.resolve("missing"))
            base.resolve("linked-file").mkdir()
            link("linked-file/messages.json", outside)
            for (id in listOf("bad id", "../outside", "index.json", "alias", "external", "dangling", "linked-file")) {
                assertNull(id, ConversationStore.storedMessages(base, id))
                assertFalse(id, ConversationStore.deleteDirectory(base, id))
            }
            assertEquals(listOf(valid), ConversationStore.unindexedMessages(base, emptySet()))
            assertTrue(ConversationStore.unindexedMessages(base, setOf("valid")).isEmpty())
            link("valid/nested", outside.parentFile!!)
            assertFalse(ConversationStore.deleteDirectory(base, "valid"))
            assertTrue(valid.isFile && outside.isFile && invalid.isFile)
            Files.delete(links.removeAt(links.lastIndex))
            assertTrue(ConversationStore.deleteDirectory(base, "valid"))
            assertFalse(valid.exists())
            assertTrue(outside.isFile)
        } finally {
            for (path in links) Files.deleteIfExists(path)
            tmp.deleteRecursively()
        }
    }

    @Test
    fun conversationTitlePreservesLegacyRenamesAndAutoDerivedChineseText() {
        val untitledBlank = ConversationMeta("1", "", 0L, 0L, ConversationTitleSource.UNTITLED)
        val legacyUntitled = ConversationMeta(
            "2",
            "",
            0L,
            0L,
            ConversationStore.parseStoredTitleSource(null, "\u65B0\u5BF9\u8BDD", false),
        )
        val legacyManual = ConversationMeta(
            "3",
            "Project X",
            0L,
            0L,
            ConversationStore.parseStoredTitleSource(null, "Project X", false),
        )
        val customSameText = ConversationMeta("4", "\u65B0\u5BF9\u8BDD", 0L, 0L, ConversationTitleSource.CUSTOM)
        val customRenamed = ConversationMeta("5", "My Custom Chat", 0L, 0L, ConversationTitleSource.CUSTOM)

        assertTrue(ConversationStore.isUntitled(untitledBlank))
        assertTrue(ConversationStore.isUntitled(legacyUntitled))
        assertEquals(ConversationTitleSource.LEGACY, legacyManual.titleSource)
        assertFalse(ConversationStore.isUntitled(legacyManual))
        assertFalse(ConversationStore.isUntitled(customSameText))
        assertFalse(ConversationStore.isUntitled(customRenamed))

        assertEquals("New chat", ConversationStore.displayTitle(untitledBlank, "New chat"))
        assertEquals("Neuer Chat", ConversationStore.displayTitle(legacyUntitled, "Neuer Chat"))
        assertEquals("Project X", ConversationStore.displayTitle(legacyManual, "New chat"))
        assertEquals("\u65B0\u5BF9\u8BDD", ConversationStore.displayTitle(customSameText, "New chat"))
        assertEquals("My Custom Chat", ConversationStore.displayTitle(customRenamed, "New chat"))

        // Appending new user messages must NOT overwrite a legacy or custom title.
        val msgs = listOf(ChatMessage.UserMessage(id = 1L, text = "Hello"))
        val (preservedLegacy, legacySrc) = ConversationStore.resolveTitleOnSave(legacyManual, msgs)
        assertEquals("Project X", preservedLegacy)
        assertEquals(ConversationTitleSource.LEGACY, legacySrc)

        val (preservedCustom, customSrc) = ConversationStore.resolveTitleOnSave(customRenamed, msgs)
        assertEquals("My Custom Chat", preservedCustom)
        assertEquals(ConversationTitleSource.CUSTOM, customSrc)

        // A legitimate first user message equal to "新对话" is promoted to AUTO and NOT treated as untitled!
        val chineseFirstMsg = listOf(ChatMessage.UserMessage(id = 2L, text = "\u65B0\u5BF9\u8BDD"))
        val (derivedTitle, derivedSrc) = ConversationStore.resolveTitleOnSave(untitledBlank, chineseFirstMsg)
        assertEquals("\u65B0\u5BF9\u8BDD", derivedTitle)
        assertEquals(ConversationTitleSource.AUTO, derivedSrc)
        val autoMeta = ConversationMeta("6", derivedTitle, 0L, 0L, derivedSrc)
        assertFalse(ConversationStore.isUntitled(autoMeta))
        assertEquals("\u65B0\u5BF9\u8BDD", ConversationStore.displayTitle(autoMeta, "New chat"))
    }

    @Test
    fun systemPromptsAndProductionChatPolicyCoverAllAppLanguages() {
        val zh = SystemPrompts.base(LocaleManager.AppLanguage.ZH)
        val en = SystemPrompts.base(LocaleManager.AppLanguage.EN)
        val de = SystemPrompts.base(LocaleManager.AppLanguage.DE)
        assertEquals(3, setOf(zh, en, de).size)

        // Production policy returns empty string when image tool is disabled.
        for (lang in LocaleManager.AppLanguage.entries) {
            assertEquals(
                "",
                SystemPrompts.chatSystemMessage(lang, false, 512, 512, 8, 1.0f),
            )
            val enabled = SystemPrompts.chatSystemMessage(lang, true, 512, 512, 8, 1.0f)
            assertTrue(enabled.startsWith(SystemPrompts.base(lang)))
            assertTrue(enabled.contains(ImageTool.NAME))
        }
    }

    @Test
    fun updateCheckerNotesHonorGermanWithFallbackChain() {
        assertEquals(
            "Deutsch Hinweise",
            UpdateChecker.pickNotesText(
                zhNotes = "中文说明",
                enNotes = "English notes",
                deNotes = "Deutsch Hinweise",
                language = LocaleManager.AppLanguage.DE,
            ),
        )
        assertEquals(
            "English notes",
            UpdateChecker.pickNotesText(
                zhNotes = "中文说明",
                enNotes = "English notes",
                deNotes = "",
                language = LocaleManager.AppLanguage.DE,
            ),
        )
        assertEquals(
            "中文说明",
            UpdateChecker.pickNotesText(
                zhNotes = "中文说明",
                enNotes = "",
                deNotes = null,
                language = LocaleManager.AppLanguage.DE,
            ),
        )
    }
}
