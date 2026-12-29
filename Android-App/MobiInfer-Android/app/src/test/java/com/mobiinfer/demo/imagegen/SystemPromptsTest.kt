package com.mobiinfer.demo.imagegen

import com.mobiinfer.demo.ChatModelSessionCoordinator
import com.mobiinfer.demo.LocaleManager
import com.mobiinfer.demo.RolePresetStore
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SystemPromptsTest {

    @After
    fun resetTemplateState() {
        ChatModelSessionCoordinator.recordLoadedModelTemplateSupport(null, false)
    }

    @Test
    fun nativeToolPromptHintIsConciseAndFreeOfJsonOrRenderDefaults() {
        val hint = ImageTool.nativeToolPromptHint()
        assertTrue("expected ~100-140 chars, got ${hint.length}: $hint", hint.length in 100..145)
        assertTrue(hint.contains(ImageTool.NAME))
        assertTrue(hint.contains("prompt", ignoreCase = true))
        assertFalse(hint.contains(ImageTool.OPEN))
        assertFalse(hint.contains(ImageTool.CLOSE))
        assertFalse(hint.contains("{"))
        assertFalse(hint.contains("}"))
        assertFalse(hint.contains("512"))
        assertFalse(hint.contains("CFG", ignoreCase = true))
        assertFalse(hint.contains("steps", ignoreCase = true))
    }

    @Test
    fun chatSystemMessageSelectsSlimHintOrLegacySectionByTemplateSupport() {
        for (lang in LocaleManager.AppLanguage.entries) {
            assertEquals(
                "",
                SystemPrompts.chatSystemMessage(
                    language = lang,
                    toolEnabled = false,
                    defaultWidth = 512,
                    defaultHeight = 512,
                    defaultSteps = 8,
                    defaultCfg = 1.0f,
                    templateKnowsTools = true,
                ),
            )

            val slim = SystemPrompts.chatSystemMessage(
                language = lang,
                toolEnabled = true,
                defaultWidth = 512,
                defaultHeight = 512,
                defaultSteps = 8,
                defaultCfg = 1.0f,
                templateKnowsTools = true,
            )
            assertEquals("${SystemPrompts.base(lang)}\n\n${ImageTool.nativeToolPromptHint()}", slim)
            assertFalse(slim.contains(ImageTool.OPEN))
            assertFalse(slim.contains("512x512"))

            val legacy = SystemPrompts.chatSystemMessage(
                language = lang,
                toolEnabled = true,
                defaultWidth = 512,
                defaultHeight = 512,
                defaultSteps = 8,
                defaultCfg = 1.0f,
                templateKnowsTools = false,
            )
            assertTrue(legacy.startsWith(SystemPrompts.base(lang)))
            assertTrue(legacy.contains(ImageTool.OPEN))
            assertTrue(legacy.contains("512x512"))
            assertTrue("slim prompt must save >600 chars vs legacy 819-char section", legacy.length - slim.length > 600)
        }
    }

    @Test
    fun rolePresetComposeBaseSystemPromptHonorsTemplateKnowsTools() {
        val role = "You are a concise robotics mentor."
        val slimRole = RolePresetStore.composeBaseSystemPrompt(
            roleSystemPrompt = role,
            language = LocaleManager.AppLanguage.EN,
            imageToolEnabled = true,
            defaultWidth = 768,
            defaultHeight = 768,
            defaultSteps = 12,
            defaultCfg = 2.5f,
            templateKnowsTools = true,
        )
        assertEquals("$role\n\n${ImageTool.nativeToolPromptHint()}", slimRole)
        assertFalse(slimRole.contains(ImageTool.OPEN))
        assertFalse(slimRole.contains("768x768"))

        val legacyRole = RolePresetStore.composeBaseSystemPrompt(
            roleSystemPrompt = role,
            language = LocaleManager.AppLanguage.EN,
            imageToolEnabled = true,
            defaultWidth = 768,
            defaultHeight = 768,
            defaultSteps = 12,
            defaultCfg = 2.5f,
            templateKnowsTools = false,
        )
        assertTrue(legacyRole.startsWith(role))
        assertTrue(legacyRole.contains(ImageTool.OPEN))
        assertTrue(legacyRole.contains("768x768"))
    }

    @Test
    fun coordinatorLoadedTemplateSupportTracksActiveLoadedModelAcrossLifecycle() {
        assertFalse(ChatModelSessionCoordinator.currentLoadedTemplateKnowsTools(null))
        assertFalse(ChatModelSessionCoordinator.currentLoadedTemplateKnowsTools("qwen4-35b"))

        ChatModelSessionCoordinator.recordLoadedModelTemplateSupport("qwen4-35b", true)
        assertTrue(ChatModelSessionCoordinator.currentLoadedTemplateKnowsTools("qwen4-35b"))
        assertFalse("unloaded model must reset effective flag", ChatModelSessionCoordinator.currentLoadedTemplateKnowsTools(null))
        assertFalse("different model must not inherit previous model flag", ChatModelSessionCoordinator.currentLoadedTemplateKnowsTools("legacy-chatml"))

        ChatModelSessionCoordinator.recordLoadedModelTemplateSupport("legacy-chatml", false)
        assertFalse(ChatModelSessionCoordinator.currentLoadedTemplateKnowsTools("legacy-chatml"))
    }
}
