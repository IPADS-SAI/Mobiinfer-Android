package com.mobiinfer.demo

import com.mobiinfer.demo.MeetingMinutesExporter.CallMode
import com.mobiinfer.demo.MeetingMinutesExporter.Session
import com.mobiinfer.demo.MeetingMinutesExporter.Turn
import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class OmniVoicePresetAndMinutesTest {
    @get:Rule val temporaryFolder = TemporaryFolder()

    @Test
    fun meetingMinutesLocalizeExportAndPrompt() {
        val session = Session(CallMode.SCREEN_SHARE, 1_000L, 0L, emptyList())
        val locales = mapOf(
            "en" to ("Live Call Minutes" to "## Action Items"),
            "zh-CN" to ("实时通话纪要" to "## 行动项"),
            "de-DE" to ("Live-Anrufprotokoll" to "## Aufgaben"),
            "zh-TW" to ("即時通話紀要" to "## 行動項目"),
            "zh-Hant" to ("即時通話紀要" to "## 行動項目"),
        )
        for ((tag, expected) in locales) {
            val locale = java.util.Locale.forLanguageTag(tag)
            assertTrue(MeetingMinutesExporter.buildMarkdown(session, locale).startsWith("# ${expected.first}\n"))
            val prompt = MeetingMinutesExporter.buildLlmMinutesPrompt(session, locale)
            assertTrue(prompt.contains(expected.second))
            assertTrue(prompt.contains("> # ${expected.first}"))
        }
    }

    @Test
    fun discoversStandaloneAndBundlePresetsAndIgnoresIncompleteDownloads() {
        val dir = temporaryFolder.newFolder("token2wav-gguf")
        val default = dir.writeCache("prompt_cache-nt3.gguf")
        val male = dir.writeCache("prompt_cache-nt3-male.gguf")
        val zh = dir.writeCache("prompt_bundle_zh/prompt_cache.gguf")
        val en = dir.writeCache("prompt_bundle_en/prompt_cache-nt3.gguf")
        val custom = dir.writeCache("prompt_bundle_News_Reader/prompt_cache-custom.gguf")
        dir.writeCache("prompt_cache-nt3-warm.gguf.part")
        dir.writeCache("prompt_cache-nt3-empty.gguf", bytes = 0)
        dir.writeCache("prompt_cache-nt3-too-small.gguf", bytes = 64)
        dir.writeCache("prompt_bundle_assistant/prompt_cache-nt3.gguf.part")
        dir.writeCache("prompt_bundle_assistant/prompt_cache.gguf", bytes = 64)
        dir.writeCache("prompt_bundle_zh/other.gguf")

        val registry = OmniVoicePresetRegistry
        val discovered = registry.discoverPresets(dir)
        assertEquals(listOf("default", "en", "male", "news-reader", "zh"), discovered.map { it.id })
        assertEquals(listOf(default, en, male, custom, zh), discovered.map { it.promptCache })
        assertEquals(custom.absolutePath, registry.resolveSelectedPromptCachePath(dir, "News_Reader"))
    }

    @Test
    fun deduplicatesNamedPresetsAndUsesPreferredFileInsideBundle() {
        val dir = temporaryFolder.newFolder("token2wav-gguf")
        val standalone = dir.writeCache("prompt_cache-nt3-studio_voice.gguf")
        val bundle = dir.writeCache("prompt_bundle_STUDIO-VOICE/prompt_cache-nt3.gguf")
        dir.writeCache("prompt_bundle_STUDIO-VOICE/prompt_cache.gguf")
        dir.writeCache("prompt_bundle_STUDIO-VOICE/prompt_cache-other.gguf")

        val registry = OmniVoicePresetRegistry
        assertEquals(listOf(OmniVoicePresetRegistry.Preset("studio-voice", standalone)), registry.discoverPresets(dir))
        assertTrue(standalone.delete())
        assertEquals(bundle.absolutePath, registry.resolveSelectedPromptCachePath(dir, "studio-voice"))
    }

    @Test
    fun fallsBackToDefaultInPriorityOrderWhenSelectionIsDeleted() {
        val dir = temporaryFolder.newFolder("token2wav-gguf")
        val defaults = listOf("prompt_cache-nt4.gguf", "prompt_cache-nt3.gguf", "prompt_cache-nt6.gguf", "prompt_cache.gguf")
            .map { dir.writeCache(it) }
        val choice = dir.writeCache("prompt_cache-nt3-female.gguf")
        val registry = OmniVoicePresetRegistry
        assertEquals(choice.absolutePath, registry.resolveSelectedPromptCachePath(dir, "female"))
        assertTrue(choice.delete())

        for (cache in defaults) {
            assertEquals(cache.absolutePath, registry.resolveSelectedPromptCachePath(dir, "female"))
            assertTrue(cache.delete())
        }
        dir.writeCache("prompt_cache-nt3-male.gguf")
        assertNull(registry.resolveSelectedPromptCachePath(dir, "female"))
        assertTrue(registry.discoverPresets(File(dir, "missing")).isEmpty())
    }

    @Test
    fun pickerDiscoversPresetsFromAllInstalledDuplexTiers() {
        val models = ModelInfo.AVAILABLE_MODELS
        val hq3 = models.first { it.id == "minicpm-o-5_5-iq3-nl-g16" }
        val hq4 = models.first { it.id == "minicpm-o-5_5-iq4-nl" }
        val selectedChat = ModelInfo.DEFAULT_MODEL
        assertFalse(selectedChat.supportsDuplex)
        val hq3Dir = temporaryFolder.newFolder("hq3")
        val hq4Dir = temporaryFolder.newFolder("hq4")
        for (dir in listOf(hq3Dir, hq4Dir)) {
            dir.writeCache("prompt_cache-nt3.gguf")
            dir.writeCache("prompt_bundle_en/prompt_cache.gguf")
        }
        hq3Dir.writeCache("prompt_cache-nt3-warm.gguf")
        hq4Dir.writeCache("prompt_cache-nt3-assistant.gguf")
        val directories = mapOf(hq3 to hq3Dir, hq4 to hq4Dir)

        val options = OmniVoicePresetRegistry.discoverInstalledOptions(
            models = listOf(selectedChat, hq3, hq4),
            isInstalled = { true },
            token2wavDir = { directories.getValue(it) },
        )
        assertEquals(listOf("default", "assistant", "en", "warm"), options.map { it.id })
        assertEquals(R.string.omni_voice_preset_default_zh, options.first().labelRes)

        val onlyHq4 = OmniVoicePresetRegistry.discoverInstalledOptions(
            models = listOf(selectedChat, hq3, hq4),
            isInstalled = { it != hq3 },
            token2wavDir = { directories.getValue(it) },
        )
        assertEquals(listOf("default", "assistant", "en"), onlyHq4.map { it.id })
    }

    @Test
    fun pickerLabelsChineseRawBundleWhenItSuppliesTheDefault() {
        val dir = temporaryFolder.newFolder("token2wav")
        val model = ModelInfo.AVAILABLE_MODELS.first { it.supportsDuplex }
        dir.writeCache("prompt_bundle_zh/spk_f32.bin")
        dir.writeCache("prompt_bundle_zh/prompt_tokens_i32.bin")
        dir.writeCache("prompt_bundle_zh/prompt_mel_btc_f32.bin")
        fun label() = OmniVoicePresetRegistry.discoverInstalledOptions(
            models = listOf(model),
            isInstalled = { true },
            token2wavDir = { dir },
        ).first().labelRes

        assertEquals(R.string.omni_voice_preset_default_zh, label())
        dir.writeCache("prompt_bundle_en/prompt_cache.gguf")
        assertEquals(R.string.omni_voice_preset_default, label())
        dir.writeCache("prompt_cache-nt3.gguf")
        assertEquals(R.string.omni_voice_preset_default_zh, label())
        dir.writeCache("prompt_cache-nt4.gguf")
        assertEquals(R.string.omni_voice_preset_default_zh, label())
    }

    @Test
    fun chineseMarkdownIncludesCallMetadataNotesAndEscapedTranscript() {
        val markdown = MeetingMinutesExporter.buildMarkdown(
            Session(
                mode = CallMode.VIDEO,
                durationMillis = 3_723_000,
                timestampMillis = 1_700_000_000_000L,
                turns = listOf(
                    Turn("确认发布计划\r\n    # 随手标题", "周五发布", listOf("日历：周五\r\n## 附加信息")),
                    Turn(aiText = "保存行动项"),
                ),
            ),
        )

        assertTrue(markdown.startsWith("# 实时通话纪要\n"))
        assertTrue(Regex("""(?m)^- 开始时间：\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} [+-]\d{4}$""").containsMatchIn(markdown))
        assertTrue(markdown.contains("- 通话模式：视频通话\n- 通话时长：01:02:03"))
        assertTrue(markdown.contains("## 关键笔记与工具结果\n\n- **第 1 轮**\n  日历：周五\n  \\#\\# 附加信息"))
        assertTrue(markdown.contains("## 对话记录\n\n### 第 1 轮"))
        assertTrue(markdown.contains("**用户**\n\n确认发布计划\n\\# 随手标题"))
        assertTrue(markdown.contains("**AI**\n\n周五发布"))
        assertTrue(markdown.contains("### 第 2 轮\n\n**AI**\n\n保存行动项"))
        assertNoEmoji(markdown)
    }

    @Test
    fun englishMarkdownHandlesEmptyToolsAndEmptyTranscript() {
        val session = Session(CallMode.VOICE, 65_000, 0, listOf(Turn("Hello", "Hi", listOf(" "))))
        val markdown = MeetingMinutesExporter.buildMarkdown(session, locale = java.util.Locale.ENGLISH)

        assertTrue(markdown.startsWith("# Live Call Minutes\n"))
        assertTrue(markdown.contains("- Mode: Voice\n- Duration: 00:01:05"))
        assertTrue(markdown.contains("## Key Notes and Tool Results\n\nNo tool results."))
        assertTrue(markdown.contains("## Transcript\n\n### Turn 1\n\n**User**\n\nHello"))
        assertNoEmoji(markdown)

        val empty = MeetingMinutesExporter.buildMarkdown(
            session.copy(mode = CallMode.SCREEN_SHARE, durationMillis = -1, turns = emptyList()),
            locale = java.util.Locale.ENGLISH,
        )
        assertTrue(empty.contains("- Mode: Screen share\n- Duration: 00:00:00"))
        assertTrue(empty.contains("## Transcript\n\nNo transcript available."))
        assertNoEmoji(empty)
    }

    @Test
    fun llmPromptRequestsLocalizedSectionsAndQuotesSourceMaterial() {
        val session = Session(
            CallMode.SCREEN_SHARE, 2000, 0,
            listOf(Turn("Review the plan", "Lee will update it on Friday", listOf("Calendar checked"))),
        )
        val chinese = MeetingMinutesExporter.buildLlmMinutesPrompt(session, locale = java.util.Locale.SIMPLIFIED_CHINESE)
        val english = MeetingMinutesExporter.buildLlmMinutesPrompt(session, locale = java.util.Locale.ENGLISH)

        assertTrue(chinese.contains("## 主题\n## 核心结论\n## 行动项\n"))
        assertTrue(chinese.contains("> - 通话模式：屏幕共享"))
        assertTrue(chinese.contains("> Lee will update it on Friday"))
        assertTrue(english.contains("## Topic\n## Key Conclusions\n## Action Items\n"))
        assertTrue(english.contains("Include owners and deadlines when explicitly stated."))
        assertTrue(english.contains(">   Calendar checked"))
        assertTrue(english.contains("> Review the plan"))
        assertFalse(english.lineSequence().any { it.startsWith("# Live Call Minutes") })
        assertNoEmoji(chinese)
        assertNoEmoji(english)
    }

    private fun File.writeCache(relativePath: String, bytes: Int = 65): File =
        File(this, relativePath).apply {
            parentFile!!.mkdirs()
            writeBytes(ByteArray(bytes))
        }

    private fun assertNoEmoji(text: String) {
        val emoji = Regex("""[\x{1F000}-\x{1FAFF}\u2600-\u27BF\uFE0F\u20E3]""")
        assertFalse(emoji.containsMatchIn(text))
    }
}
