package com.mobiinfer.demo

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.content.res.Resources
import android.os.Build
import android.os.LocaleList
import androidx.annotation.RequiresApi
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.os.LocaleListCompat
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

object LocaleManager {

    internal const val PREFS_NAME = "minicpm_locale"
    internal const val KEY_APP_LANGUAGE = "app_language"
    internal const val KEY_LAST_APPLIED_OS_TAG = "last_applied_os_language"

    /**
     * One-shot flag set when [applyOnAppStart] / [syncOsLocaleIfNeeded] actually
     * mutates the Android 13+ platform `LocaleManager`. On cold start, Android
     * may already have queued `LaunchActivityItem(MainActivity)` with the
     * pre-override `Configuration` before `Application.onCreate()` runs; because
     * `MainActivity` / `TtsActivity` declare `configChanges="locale|layoutDirection"`,
     * consuming this flag once in `onResume()` triggers a single seamless recreate
     * so first launch renders in the newly applied locale without ever looping.
     */
    private val pendingColdStartRecreate = AtomicBoolean(false)

    internal enum class PlatformWriteResult {
        ALREADY_MATCHED,
        UPDATED,
        FAILED,
    }

    enum class AppLanguage(val tag: String, val displayName: String) {
        ZH("zh", "中文"),
        EN("en", "English"),
        DE("de", "Deutsch");

        companion object {
            fun fromTag(tag: String?): AppLanguage? =
                tag?.trim()?.lowercase(Locale.ROOT)?.let { normalized ->
                    entries.firstOrNull { it.tag == normalized }
                }

            fun fromLocale(locale: Locale?): AppLanguage? {
                val lang = locale?.language?.trim()?.lowercase(Locale.ROOT) ?: return null
                return entries.firstOrNull { it.tag == lang }
            }
        }
    }

    /**
     * Pure reconciliation outcome between app SharedPreferences, the Android 13+
     * platform `LocaleManager` per-app locale, and the current OS system locale.
     *
     * @property activeLanguage Effective app language to expose to UI/prompts.
     * @property updatedSavedTag Next value for [KEY_APP_LANGUAGE] (`null` removes it).
     * @property updatedLastAppliedOsTag Next value for [KEY_LAST_APPLIED_OS_TAG] (`null` removes it).
     * @property targetOsTagToApply Language tag to apply (`""` clears to OS System default;
     *   `null` means the platform locale store already matches and no write is needed).
     */
    internal data class ReconcileDecision(
        val activeLanguage: AppLanguage,
        val updatedSavedTag: String?,
        val updatedLastAppliedOsTag: String?,
        val targetOsTagToApply: String?,
    )

    /**
     * Returns `true` when Android's native resource resolution for [systemLocale]
     * already selects the matching `res/values*` directory (`values/` for `zh`,
     * `values-en/` for `en`, `values-de/` for `de`) without needing an explicit
     * per-app locale override. Other OS locales (e.g. `fr`, `ja`, `es`) would
     * otherwise fall back to `values/` (Chinese) instead of English.
     */
    internal fun isNativeResourceLocale(systemLocale: Locale): Boolean {
        val lang = systemLocale.language.trim().lowercase(Locale.ROOT)
        return lang == "zh" || lang == "en" || lang == "de"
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

    /**
     * Reconciles saved in-app preferences against the Android 13+ platform
     * per-app locale (`android.app.LocaleManager.applicationLocales`).
     *
     * Handles:
     * - External changes made in OS Settings → Apps → Languages or via
     *   `adb shell cmd locale set-app-locale` (takes precedence over stale prefs).
     * - External resets to "System default" in OS Settings (clears saved override).
     * - Upgrades from pre-`localeConfig` builds that saved an in-app override in
     *   prefs while the OS per-app locale remained empty (migrates it to OS).
     * - Following OS system-language changes seamlessly when no explicit user
     *   override is set, while still mapping unsupported OS locales (`fr`, `ja`, ...)
     *   to English instead of falling back to Chinese `values/`.
     */
    internal fun reconcile(
        savedTag: String?,
        lastAppliedOsTag: String?,
        osAppLocale: AppLanguage?,
        systemLocale: Locale,
        isApi33Plus: Boolean,
    ): ReconcileDecision {
        val saved = AppLanguage.fromTag(savedTag)
        val defaultLang = resolveDefaultLanguage(systemLocale)

        if (!isApi33Plus) {
            val active = saved ?: defaultLang
            return ReconcileDecision(
                activeLanguage = active,
                updatedSavedTag = saved?.tag,
                updatedLastAppliedOsTag = lastAppliedOsTag,
                targetOsTagToApply = active.tag,
            )
        }

        val lastApplied = AppLanguage.fromTag(lastAppliedOsTag)

        // 1. External OS per-app locale set in System Settings or `cmd locale`.
        if (osAppLocale != null && osAppLocale != lastApplied) {
            return ReconcileDecision(
                activeLanguage = osAppLocale,
                updatedSavedTag = osAppLocale.tag,
                updatedLastAppliedOsTag = osAppLocale.tag,
                targetOsTagToApply = null,
            )
        }

        // 2. External reset to "System default" in OS Settings (we previously wrote a
        //    per-app locale, and the OS store is now empty).
        if (osAppLocale == null && lastApplied != null) {
            return if (isNativeResourceLocale(systemLocale)) {
                ReconcileDecision(
                    activeLanguage = defaultLang,
                    updatedSavedTag = null,
                    updatedLastAppliedOsTag = null,
                    targetOsTagToApply = null,
                )
            } else {
                ReconcileDecision(
                    activeLanguage = defaultLang,
                    updatedSavedTag = null,
                    updatedLastAppliedOsTag = defaultLang.tag,
                    targetOsTagToApply = defaultLang.tag,
                )
            }
        }

        // 3. Fresh launch or upgrade from an older build where OS per-app locale was never set.
        if (osAppLocale == null && lastApplied == null) {
            if (saved != null) {
                return ReconcileDecision(
                    activeLanguage = saved,
                    updatedSavedTag = saved.tag,
                    updatedLastAppliedOsTag = saved.tag,
                    targetOsTagToApply = saved.tag,
                )
            }
            return if (isNativeResourceLocale(systemLocale)) {
                ReconcileDecision(
                    activeLanguage = defaultLang,
                    updatedSavedTag = null,
                    updatedLastAppliedOsTag = null,
                    targetOsTagToApply = null,
                )
            } else {
                ReconcileDecision(
                    activeLanguage = defaultLang,
                    updatedSavedTag = null,
                    updatedLastAppliedOsTag = defaultLang.tag,
                    targetOsTagToApply = defaultLang.tag,
                )
            }
        }

        // 4. osAppLocale != null && osAppLocale == lastApplied (no external OS change).
        if (saved != null) {
            return ReconcileDecision(
                activeLanguage = saved,
                updatedSavedTag = saved.tag,
                updatedLastAppliedOsTag = saved.tag,
                targetOsTagToApply = if (osAppLocale == saved) null else saved.tag,
            )
        }

        // No explicit user override: follow current OS system locale seamlessly.
        return if (isNativeResourceLocale(systemLocale)) {
            ReconcileDecision(
                activeLanguage = defaultLang,
                updatedSavedTag = null,
                updatedLastAppliedOsTag = null,
                targetOsTagToApply = "",
            )
        } else {
            ReconcileDecision(
                activeLanguage = defaultLang,
                updatedSavedTag = null,
                updatedLastAppliedOsTag = defaultLang.tag,
                targetOsTagToApply = if (osAppLocale == defaultLang) null else defaultLang.tag,
            )
        }
    }

    fun currentLanguage(context: Context): AppLanguage {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val decision = reconcile(
            savedTag = prefs.getString(KEY_APP_LANGUAGE, null),
            lastAppliedOsTag = prefs.getString(KEY_LAST_APPLIED_OS_TAG, null),
            osAppLocale = readOsAppLocale(context),
            systemLocale = systemLocale(),
            isApi33Plus = Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU,
        )
        return decision.activeLanguage
    }

    fun applyOnAppStart(context: Context) {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        applyOnAppStart(
            prefs = prefs,
            systemLocale = systemLocale(),
            osAppLocale = readOsAppLocale(context),
            isApi33Plus = Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU,
            applier = { tag -> applyLocale(context, tag) },
        )
    }

    /**
     * Reconciles and re-syncs the platform per-app locale on Activity resume
     * (e.g. if the user changed or reset the language in OS Settings while
     * backgrounded). Fast no-op when already in sync.
     */
    fun syncOsLocaleIfNeeded(context: Context) {
        applyOnAppStart(context)
    }

    /**
     * Atomically consumes the one-shot cold-start / OS-resync recreate flag.
     * Returns `true` at most once per real Android 13+ platform locale mutation.
     */
    fun consumePendingColdStartRecreate(): Boolean =
        pendingColdStartRecreate.getAndSet(false)

    internal fun resetPendingColdStartRecreateForTest() {
        pendingColdStartRecreate.set(false)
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

    internal fun applyOnAppStart(
        prefs: SharedPreferences,
        systemLocale: Locale,
        osAppLocale: AppLanguage?,
        isApi33Plus: Boolean,
        applier: (String) -> PlatformWriteResult,
    ): AppLanguage {
        val oldSaved = prefs.getString(KEY_APP_LANGUAGE, null)
        val oldLastApplied = prefs.getString(KEY_LAST_APPLIED_OS_TAG, null)
        val decision = reconcile(
            savedTag = oldSaved,
            lastAppliedOsTag = oldLastApplied,
            osAppLocale = osAppLocale,
            systemLocale = systemLocale,
            isApi33Plus = isApi33Plus,
        )

        var writeResult: PlatformWriteResult? = null
        if (decision.targetOsTagToApply != null) {
            writeResult = applier(decision.targetOsTagToApply)
            if (isApi33Plus && writeResult == PlatformWriteResult.UPDATED) {
                pendingColdStartRecreate.set(true)
            }
        }

        // Only advance KEY_LAST_APPLIED_OS_TAG when no platform write was needed or
        // the platform write actually succeeded; if a platform write failed, keep
        // oldLastApplied untouched so a later launch won't misinterpret an empty OS
        // store as a user "System default" reset and erase KEY_APP_LANGUAGE.
        val effectiveLastApplied = if (isApi33Plus && writeResult == PlatformWriteResult.FAILED) {
            oldLastApplied
        } else {
            decision.updatedLastAppliedOsTag
        }

        if (decision.updatedSavedTag != oldSaved || effectiveLastApplied != oldLastApplied) {
            prefs.edit().apply {
                if (decision.updatedSavedTag != null) {
                    putString(KEY_APP_LANGUAGE, decision.updatedSavedTag)
                } else {
                    remove(KEY_APP_LANGUAGE)
                }
                if (effectiveLastApplied != null) {
                    putString(KEY_LAST_APPLIED_OS_TAG, effectiveLastApplied)
                } else {
                    remove(KEY_LAST_APPLIED_OS_TAG)
                }
            }.apply()
        }
        return decision.activeLanguage
    }

    /**
     * Switch language and seamlessly restart the calling Activity.
     * Because Activities declare configChanges="locale|layoutDirection",
     * the system won't auto-recreate them. We manually finish+start so we
     * have full control over the transition animation (no black flash).
     */
    fun setLanguageAndRestart(activity: Activity, lang: AppLanguage) {
        val osWriteSucceeded = applyLocale(activity, lang.tag) != PlatformWriteResult.FAILED
        persist(activity, lang, osWriteSucceeded = osWriteSucceeded)
        pendingColdStartRecreate.set(false)
        activity.finish()
        activity.startActivity(Intent(activity, activity::class.java))
        @Suppress("DEPRECATION")
        activity.overridePendingTransition(0, 0)
    }

    /**
     * Seamlessly restart an Activity to pick up a locale change that
     * happened elsewhere (e.g. user switched language in OS Settings,
     * another Activity, or changed the OS language without a saved
     * override, now returning to the main chat screen).
     */
    fun recreateSeamlessly(activity: Activity) {
        applyOnAppStart(activity)
        pendingColdStartRecreate.set(false)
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

    private fun readOsAppLocale(context: Context): AppLanguage? {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) {
            return null
        }
        val locales = Api33Impl.getApplicationLocales(context)
        if (locales != null && !locales.isEmpty) {
            return AppLanguage.fromLocale(locales[0])
        }
        return null
    }

    private fun persist(context: Context, lang: AppLanguage, osWriteSucceeded: Boolean) {
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putString(KEY_APP_LANGUAGE, lang.tag)
            .apply {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && osWriteSucceeded) {
                    putString(KEY_LAST_APPLIED_OS_TAG, lang.tag)
                }
            }
            .apply()
    }

    private fun applyLocale(context: Context, languageTag: String): PlatformWriteResult {
        // On Android 13+ (API 33+), AppCompatDelegate.setApplicationLocales() in
        // appcompat 1.6.1 looks up android.app.LocaleManager via registered Activity
        // delegates, making calls from Application.onCreate() a silent no-op before
        // any Activity exists. Writing android.app.LocaleManager directly via
        // Api33Impl works in both Application.onCreate() and Activities.
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            val result = Api33Impl.setApplicationLocales(context, languageTag)
            if (result != PlatformWriteResult.FAILED) {
                return result
            }
        }
        val target = if (languageTag.isEmpty()) {
            LocaleListCompat.getEmptyLocaleList()
        } else {
            LocaleListCompat.forLanguageTags(languageTag)
        }
        return try {
            if (AppCompatDelegate.getApplicationLocales().toLanguageTags() != target.toLanguageTags()) {
                AppCompatDelegate.setApplicationLocales(target)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    PlatformWriteResult.FAILED
                } else {
                    PlatformWriteResult.UPDATED
                }
            } else {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    PlatformWriteResult.FAILED
                } else {
                    PlatformWriteResult.ALREADY_MATCHED
                }
            }
        } catch (_: Throwable) {
            PlatformWriteResult.FAILED
        }
    }

    @RequiresApi(Build.VERSION_CODES.TIRAMISU)
    private object Api33Impl {
        fun getApplicationLocales(context: Context): LocaleList? =
            try {
                context.getSystemService(android.app.LocaleManager::class.java)?.applicationLocales
            } catch (_: Throwable) {
                null
            }

        fun setApplicationLocales(context: Context, languageTag: String): PlatformWriteResult =
            try {
                val lm = context.getSystemService(android.app.LocaleManager::class.java)
                if (lm == null) {
                    PlatformWriteResult.FAILED
                } else {
                    val targetList = if (languageTag.isEmpty()) {
                        LocaleList.getEmptyLocaleList()
                    } else {
                        LocaleList.forLanguageTags(languageTag)
                    }
                    if (lm.applicationLocales.toLanguageTags() != targetList.toLanguageTags()) {
                        lm.applicationLocales = targetList
                        PlatformWriteResult.UPDATED
                    } else {
                        PlatformWriteResult.ALREADY_MATCHED
                    }
                }
            } catch (_: Throwable) {
                PlatformWriteResult.FAILED
            }
    }
}
