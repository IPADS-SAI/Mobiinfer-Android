package com.mobiinfer.demo

import android.content.res.Configuration
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith
import java.util.Locale

@RunWith(AndroidJUnit4::class)
class LocaleResourceTest {
    @Test
    fun localizedResourcesPreserveScriptAndFallbackWithoutChangingDeviceLanguage() {
        val app = InstrumentationRegistry.getInstrumentation().targetContext
        val failure = NativeLoadException(AppError.LoadStage.VISION, -7, "synthetic private path")
        for ((tag, title, detail) in listOf(
            Triple("zh-CN", "选择语言", "视觉权重（错误码 -7）"),
            Triple("zh-TW", "選擇語言", "視覺權重（錯誤碼 -7）"),
            Triple("zh-Hant-HK", "選擇語言", "視覺權重（錯誤碼 -7）"),
            Triple("de-DE", "Sprache wählen", "Bildmodellgewichte (Fehlercode -7)"),
            Triple("en-US", "Choose Language", "Vision weights (code -7)"),
            Triple("fr-FR", "Choose Language", "Vision weights (code -7)"),
        )) {
            val config = Configuration(app.resources.configuration).apply {
                setLocale(Locale.forLanguageTag(tag))
            }
            val localized = app.createConfigurationContext(config)
            assertEquals(tag, title, localized.getString(R.string.language_picker_title))
            assertEquals(tag, detail,
                AppErrorFormatter.formatThrowable(localized, failure, R.string.error_model_load_generic))
        }
    }
}
