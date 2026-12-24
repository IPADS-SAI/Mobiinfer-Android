package com.mobiinfer.demo

import com.mobiinfer.demo.imagegen.ImageTool
import com.mobiinfer.demo.imagegen.SystemPrompts
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class TextIsolationAndHintsTest {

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
    }

    @Test
    fun appErrorClassifiesImageGenErrorsAndUnwrapsNestedCauses() {
        assertEquals(
            AppError.ImageGenerationCancelled,
            AppErrorFormatter.classifyImageGenError("generation cancelled by user", isInit = false),
        )
        assertEquals(
            AppError.ImageEngineInitFailed("new_sd_ctx failed"),
            AppErrorFormatter.classifyImageGenError("new_sd_ctx failed", isInit = true),
        )
        assertEquals(
            AppError.ImageGenerationFailed("OOM"),
            AppErrorFormatter.classifyImageGenError("OOM", isInit = false),
        )

        val root = AppErrorException(AppError.NativeLibraryIncompatible)
        val wrapped = IllegalStateException("Backend init failed", root)
        assertEquals(AppError.NativeLibraryIncompatible, AppErrorFormatter.findAppError(wrapped))
        assertNull(AppErrorFormatter.findAppError(IllegalStateException("unrelated")))
    }

    @Test
    fun conversationDisplayTitleLocalizesUntitledAndLegacyChineseDefault() {
        assertEquals("New chat", ConversationStore.displayTitle("", "New chat"))
        assertEquals("Neuer Chat", ConversationStore.displayTitle("   ", "Neuer Chat"))
        assertEquals("New chat", ConversationStore.displayTitle("\u65B0\u5BF9\u8BDD", "New chat"))
        assertEquals("Custom title", ConversationStore.displayTitle("Custom title", "New chat"))
    }

    @Test
    fun systemPromptsCoverAllAppLanguagesDistinctly() {
        val zh = SystemPrompts.base(LocaleManager.AppLanguage.ZH)
        val en = SystemPrompts.base(LocaleManager.AppLanguage.EN)
        val de = SystemPrompts.base(LocaleManager.AppLanguage.DE)
        assertEquals(3, setOf(zh, en, de).size)

        val deWithTool = SystemPrompts.systemMessage(
            language = LocaleManager.AppLanguage.DE,
            toolEnabled = true,
            defaultWidth = 512,
            defaultHeight = 512,
            defaultSteps = 8,
            defaultCfg = 1.0f,
        )
        assertTrue(deWithTool.startsWith(de))
        assertTrue(deWithTool.contains(ImageTool.NAME))

        val deWithoutTool = SystemPrompts.systemMessage(
            language = LocaleManager.AppLanguage.DE,
            toolEnabled = false,
            defaultWidth = 512,
            defaultHeight = 512,
            defaultSteps = 8,
            defaultCfg = 1.0f,
        )
        assertEquals(de, deWithoutTool)
        assertFalse(deWithoutTool.contains(ImageTool.NAME))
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
