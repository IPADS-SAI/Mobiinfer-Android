package com.mobiinfer.demo

/**
 * Pure lifecycle decision helpers for guarding shared native engine singletons
 * (`LlamaEngine` / `TtsEngine`) across Activity recreations and locale switches.
 *
 * Extracted as pure Kotlin (no Android framework dependencies) for direct JVM
 * unit testing.
 */
object MainActivityLifecycleGuard {

    /**
     * Returns `true` ONLY when the destroying Activity is the final live
     * instance (`activeInstancesAfterDecrement == 0`), is genuinely finishing
     * (user/system exit rather than a config-change recreation), and is NOT
     * restarting for an in-app locale change.
     *
     * On Android 13+ (API 33+), `AppCompatDelegate.setApplicationLocales()` can
     * trigger an asynchronous Activity relaunch overlapping with
     * `LocaleManager.setLanguageAndRestart()`. Requiring
     * `activeInstancesAfterDecrement == 0` guarantees an outgoing instance can
     * never destroy the shared `LlamaEngine` singleton out from under a newly
     * created replacement instance.
     */
    fun shouldDestroySharedEngineOnMainDestroy(
        activeInstancesAfterDecrement: Int,
        isFinishing: Boolean,
        isChangingConfigurations: Boolean,
        isLocaleRestart: Boolean,
    ): Boolean =
        activeInstancesAfterDecrement <= 0 &&
            isFinishing &&
            !isChangingConfigurations &&
            !isLocaleRestart

    /**
     * Returns `true` only when BOTH the Activity's cached readiness flag AND
     * the live `LlamaEngine` instance agree that a model is loaded and ready
     * to accept a turn without reloading.
     */
    fun isLiveEngineReadyForSend(
        activityModelReady: Boolean,
        engineInitialized: Boolean,
        engineIsReady: Boolean,
        engineState: LlamaState?,
    ): Boolean =
        activityModelReady &&
            engineInitialized &&
            engineIsReady &&
            engineState is LlamaState.ModelReady

    /**
     * Returns `true` when the Activity has not yet acquired a `LlamaEngine`
     * reference or its held reference has been torn down to
     * [LlamaState.Uninitialized] and must be re-acquired via
     * `LlamaEngine.getInstance()`.
     */
    fun needsEngineReacquisition(
        engineInitialized: Boolean,
        engineState: LlamaState?,
    ): Boolean = !engineInitialized || engineState is LlamaState.Uninitialized
}
