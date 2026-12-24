package com.mobiinfer.demo

import android.app.Activity

/**
 * Shared lifecycle helper for Activities that declare
 * `android:configChanges="locale|layoutDirection"`.
 *
 * Keeps locale tracking, OS Settings resync, and seamless restart identical
 * across `MainActivity`, `ModelManagerActivity`, and `TtsActivity` so no
 * Activity can drift or silently stay in a stale locale.
 */
internal class LocaleSyncDelegate {
    private var createdWithTag: String? = null

    /** True once a locale-driven restart has been initiated for this Activity instance. */
    var isLocaleRestart: Boolean = false
        private set

    fun onCreate(activity: Activity) {
        createdWithTag = LocaleManager.currentLanguage(activity).tag
    }

    /**
     * Reconciles OS per-app locale changes and seamlessly restarts [activity]
     * if the effective locale changed since [onCreate] or a cold-start platform
     * write armed a one-shot recreate.
     *
     * @return `true` if [activity] is restarting and the caller should return early.
     */
    fun syncOnResume(activity: Activity): Boolean {
        LocaleManager.syncOsLocaleIfNeeded(activity)
        val currentTag = LocaleManager.currentLanguage(activity).tag
        val needsRecreate = shouldRecreate(
            createdWithTag = createdWithTag,
            currentTag = currentTag,
            pendingColdStartRecreate = LocaleManager.consumePendingColdStartRecreate(),
        )
        if (needsRecreate) {
            isLocaleRestart = true
            LocaleManager.recreateSeamlessly(activity)
            return true
        }
        return false
    }

    /** Switches app language from an in-app picker and restarts [activity]. */
    fun switchLanguage(activity: Activity, target: LocaleManager.AppLanguage): Boolean {
        if (target == LocaleManager.currentLanguage(activity)) return false
        isLocaleRestart = true
        LocaleManager.setLanguageAndRestart(activity, target)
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
