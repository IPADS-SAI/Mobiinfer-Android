package com.mobiinfer.demo

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.content.res.Resources
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.os.LocaleListCompat
import java.util.Locale

object LocaleManager {

    internal const val PREFS_NAME = "minicpm_locale"
    internal const val KEY_APP_LANGUAGE = "app_language"

    enum class AppLanguage(val tag: String, val displayName: String) {
        ZH("zh", "中文"),
        EN("en", "English"),
        DE("de", "Deutsch");

        companion object {
            fun fromTag(tag: String?): AppLanguage? =
                tag?.trim()?.lowercase(Locale.ROOT)?.let { normalized ->
                    entries.firstOrNull { it.tag == normalized }
                }
        }
    }

    /**
     * Resolves the default app language from the OS locale when the user has
     * never picked an explicit in-app language override: any Chinese locale
     * (`zh`, `zh-CN`, `zh-TW`, `zh-HK`, `zh-Hans`, `zh-Hant`) maps to [AppLanguage.ZH],
     * any German locale (`de`, `de-DE`, `de-AT`, `de-CH`) maps to [AppLanguage.DE],
     * and all other locales default to [AppLanguage.EN].
     */
    fun resolveDefaultLanguage(systemLocale: Locale): AppLanguage {
        return when (systemLocale.language.trim().lowercase(Locale.ROOT)) {
            "zh" -> AppLanguage.ZH
            "de" -> AppLanguage.DE
            else -> AppLanguage.EN
        }
    }

    /**
     * Resolves the active app language, honoring a valid saved override first
     * and otherwise falling back to [resolveDefaultLanguage].
     */
    fun resolveLanguage(savedTag: String?, systemLocale: Locale): AppLanguage =
        AppLanguage.fromTag(savedTag) ?: resolveDefaultLanguage(systemLocale)

    fun currentLanguage(context: Context): AppLanguage {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        return resolveLanguage(prefs.getString(KEY_APP_LANGUAGE, null), systemLocale())
    }

    fun applyOnAppStart(context: Context) {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        applyOnAppStart(prefs, systemLocale(), ::applyLocale)
    }

    internal fun applyOnAppStart(
        prefs: SharedPreferences,
        systemLocale: Locale,
        applier: (AppLanguage) -> Unit,
    ) {
        // Apply the resolved locale without persisting a default when the user
        // has never manually overridden it, so future OS language changes are
        // followed seamlessly while explicit user overrides remain sticky.
        val lang = resolveLanguage(prefs.getString(KEY_APP_LANGUAGE, null), systemLocale)
        applier(lang)
    }

    /**
     * Switch language and seamlessly restart the calling Activity.
     * Because both Activities declare configChanges="locale|layoutDirection",
     * the system won't auto-recreate them. We manually finish+start so we
     * have full control over the transition animation (no black flash).
     */
    fun setLanguageAndRestart(activity: Activity, lang: AppLanguage) {
        persist(activity, lang)
        applyLocale(lang)
        activity.finish()
        activity.startActivity(Intent(activity, activity::class.java))
        @Suppress("DEPRECATION")
        activity.overridePendingTransition(0, 0)
    }

    /**
     * Seamlessly restart an Activity to pick up a locale change that
     * happened elsewhere (e.g. user switched language in the model
     * manager or changed the OS language without a saved override,
     * now returning to the main chat screen).
     */
    fun recreateSeamlessly(activity: Activity) {
        applyLocale(currentLanguage(activity))
        activity.finish()
        activity.startActivity(Intent(activity, activity::class.java))
        @Suppress("DEPRECATION")
        activity.overridePendingTransition(0, 0)
    }

    private fun systemLocale(): Locale {
        val osLocale = try {
            val locales = Resources.getSystem()?.configuration?.locales
            if (locales != null && !locales.isEmpty) locales[0] else null
        } catch (_: Throwable) {
            null
        }
        return osLocale ?: Locale.getDefault()
    }

    private fun persist(context: Context, lang: AppLanguage) {
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putString(KEY_APP_LANGUAGE, lang.tag)
            .apply()
    }

    private fun applyLocale(lang: AppLanguage) {
        val target = LocaleListCompat.forLanguageTags(lang.tag)
        if (AppCompatDelegate.getApplicationLocales().toLanguageTags() != target.toLanguageTags()) {
            AppCompatDelegate.setApplicationLocales(target)
        }
    }
}
