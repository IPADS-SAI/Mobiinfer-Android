package com.mobiinfer.demo

import android.app.Activity
import android.content.Intent

/**
 * Shared lifecycle helper for Activities that declare
 * `android:configChanges="locale|layoutDirection"`.
 *
 * Keeps locale tracking, OS Settings resync, live `onConfigurationChanged`
 * handling (e.g. multi-window / `cmd locale`), and seamless restart identical
 * across `MainActivity`, `ModelManagerActivity`, and `TtsActivity`.
 */
internal class LocaleSyncDelegate(
    private val buildRestartIntent: ((Activity) -> Intent)? = null,
) {
    private var createdWithTag: String? = null

    /** True once a locale-driven restart has been initiated for this Activity instance. */
    var isLocaleRestart: Boolean = false
        private set

    fun onCreate(activity: Activity) {
        createdWithTag = LocaleManager.currentResourceLocale(activity).toLanguageTag()
    }

    /**
     * Checks whether a cold-start platform locale write requires restarting
     * [activity] before consuming one-shot launch payloads (such as incoming
     * `ACTION_SEND` shares).
     *
     * @return `true` if [activity] is restarting and the caller should return early.
     */
    fun recreateIfColdStartPending(
        activity: Activity,
        preserveIncomingIntent: Boolean = false,
    ): Boolean {
        if (isLocaleRestart) return true
        if (!LocaleManager.consumePendingColdStartRecreate()) return false
        isLocaleRestart = true
        val restartIntent = if (preserveIncomingIntent && activity.intent != null) {
            Intent(activity.intent).setClass(activity, activity::class.java)
        } else {
            buildRestartIntent?.invoke(activity)
        }
        LocaleManager.recreateSeamlessly(activity, restartIntent)
        return true
    }

    /**
     * Reconciles OS per-app locale changes and seamlessly restarts [activity]
     * if the effective locale changed since [onCreate] or a cold-start platform
     * write armed a one-shot recreate.
     *
     * @return `true` if [activity] is restarting and the caller should return early.
     */
    fun syncOnResume(activity: Activity): Boolean = syncIfChanged(activity)

    /**
     * Handles live locale configuration changes while [activity] stays resumed
     * (e.g. split-screen / multi-window OS language switch).
     *
     * @return `true` if [activity] is restarting.
     */
    fun onConfigurationChanged(activity: Activity): Boolean = syncIfChanged(activity)

    private fun syncIfChanged(activity: Activity): Boolean {
        if (isLocaleRestart) return true
        LocaleManager.syncOsLocaleIfNeeded(activity)
        val currentTag = LocaleManager.currentResourceLocale(activity).toLanguageTag()
        val needsRecreate = shouldRecreate(
            createdWithTag = createdWithTag,
            currentTag = currentTag,
            pendingColdStartRecreate = LocaleManager.consumePendingColdStartRecreate(),
        )
        if (needsRecreate) {
            isLocaleRestart = true
            LocaleManager.recreateSeamlessly(activity, buildRestartIntent?.invoke(activity))
            return true
        }
        return false
    }

    /** Switches app language from an in-app picker and restarts [activity]. */
    fun switchLanguage(activity: Activity, target: LocaleManager.AppLanguage): Boolean {
        if (isLocaleRestart || target == LocaleManager.currentLanguage(activity)) return false
        isLocaleRestart = true
        LocaleManager.setLanguageAndRestart(activity, target, buildRestartIntent?.invoke(activity))
        return true
    }

    companion object {
        internal fun shouldRecreate(
            createdWithTag: String?,
            currentTag: String,
            pendingColdStartRecreate: Boolean,
        ): Boolean =
            pendingColdStartRecreate || (createdWithTag != null && createdWithTag != currentTag)
    }
}
