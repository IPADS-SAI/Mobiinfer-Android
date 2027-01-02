package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Test
import java.util.Locale

class ReadAloudSpeechLocaleTest {
    @Test
    fun japaneseWithKanjiIsNotReadWithChineseVoice() {
        assertEquals("ja", readAloudSpeechLocale("今日はいい天気ですね。", Locale.ENGLISH).language)
        assertEquals("ja", readAloudSpeechLocale("カタカナだけ。", Locale.SIMPLIFIED_CHINESE).language)
    }

    @Test
    fun koreanIsNotReadWithEnglishVoice() {
        assertEquals("ko", readAloudSpeechLocale("안녕하세요. 무엇을 도와드릴까요?", Locale.ENGLISH).language)
        assertEquals("ko", readAloudSpeechLocale("안녕하세요.", Locale.SIMPLIFIED_CHINESE).language)
    }

    @Test
    fun existingChineseGermanEnglishRoutingIsUnchanged() {
        assertEquals(Locale.TRADITIONAL_CHINESE, readAloudSpeechLocale("你好。", Locale.TRADITIONAL_CHINESE))
        assertEquals(Locale.SIMPLIFIED_CHINESE, readAloudSpeechLocale("你好。", Locale.GERMAN))
        assertEquals(Locale.GERMAN, readAloudSpeechLocale("Das ist gut.", Locale.ENGLISH))
        assertEquals(Locale.ENGLISH, readAloudSpeechLocale("This is fine.", Locale.SIMPLIFIED_CHINESE))
    }
}
