package com.mobiinfer.demo

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MainActivityLifecycleGuardTest {

    @Test
    fun shouldDestroySharedEngineOnlyOnFinalUserExit() {
        // True final exit: last instance, finishing, not config change, not locale restart.
        assertTrue(
            MainActivityLifecycleGuard.shouldDestroySharedEngineOnMainDestroy(
                activeInstancesAfterDecrement = 0,
                isFinishing = true,
                isChangingConfigurations = false,
                isLocaleRestart = false,
            )
        )

        // Overlapping locale restart where replacement Activity #B is already created (active=1).
        assertFalse(
            MainActivityLifecycleGuard.shouldDestroySharedEngineOnMainDestroy(
                activeInstancesAfterDecrement = 1,
                isFinishing = true,
                isChangingConfigurations = false,
                isLocaleRestart = false,
            )
        )

        // Configuration change recreation (rotation / multi-window / OS locale relaunch).
        assertFalse(
            MainActivityLifecycleGuard.shouldDestroySharedEngineOnMainDestroy(
                activeInstancesAfterDecrement = 0,
                isFinishing = true,
                isChangingConfigurations = true,
                isLocaleRestart = false,
            )
        )

        // Explicit in-app locale restart.
        assertFalse(
            MainActivityLifecycleGuard.shouldDestroySharedEngineOnMainDestroy(
                activeInstancesAfterDecrement = 0,
                isFinishing = true,
                isChangingConfigurations = false,
                isLocaleRestart = true,
            )
        )

        // Non-finishing background destroy (system reclamation / process recreation).
        assertFalse(
            MainActivityLifecycleGuard.shouldDestroySharedEngineOnMainDestroy(
                activeInstancesAfterDecrement = 0,
                isFinishing = false,
                isChangingConfigurations = false,
                isLocaleRestart = false,
            )
        )
    }

    @Test
    fun isLiveEngineReadyForSendRejectsStaleActivityFlagWhenEngineDestroyedOrNotReady() {
        assertTrue(
            MainActivityLifecycleGuard.isLiveEngineReadyForSend(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = true,
                engineState = LlamaState.ModelReady,
            )
        )

        // Stale isModelReady=true while engine was torn down to Uninitialized -> must NOT send directly.
        assertFalse(
            MainActivityLifecycleGuard.isLiveEngineReadyForSend(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = false,
                engineState = LlamaState.Uninitialized,
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.isLiveEngineReadyForSend(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = true,
                engineState = LlamaState.Uninitialized,
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.isLiveEngineReadyForSend(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = false,
                engineState = LlamaState.Initializing,
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.isLiveEngineReadyForSend(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = false,
                engineState = LlamaState.Initialized,
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.isLiveEngineReadyForSend(
                activityModelReady = true,
                engineInitialized = true,
                engineIsReady = false,
                engineState = LlamaState.Error(RuntimeException("boom")),
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.isLiveEngineReadyForSend(
                activityModelReady = true,
                engineInitialized = false,
                engineIsReady = false,
                engineState = null,
            )
        )
        assertFalse(
            MainActivityLifecycleGuard.isLiveEngineReadyForSend(
                activityModelReady = false,
                engineInitialized = true,
                engineIsReady = true,
                engineState = LlamaState.ModelReady,
            )
        )
    }

    @Test
    fun needsEngineReacquisitionDetectsUninitializedReference() {
        assertTrue(MainActivityLifecycleGuard.needsEngineReacquisition(false, null))
        assertTrue(MainActivityLifecycleGuard.needsEngineReacquisition(true, LlamaState.Uninitialized))
        assertFalse(MainActivityLifecycleGuard.needsEngineReacquisition(true, LlamaState.Initializing))
        assertFalse(MainActivityLifecycleGuard.needsEngineReacquisition(true, LlamaState.Initialized))
        assertFalse(MainActivityLifecycleGuard.needsEngineReacquisition(true, LlamaState.ModelReady))
        assertFalse(MainActivityLifecycleGuard.needsEngineReacquisition(true, LlamaState.Error(RuntimeException("err"))))
    }
}
