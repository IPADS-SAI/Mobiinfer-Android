package com.mobiinfer.demo

import android.content.pm.ServiceInfo
import android.os.Build

/**
 * Pure policy helpers governing [LocalApiForegroundService] start/update/stop
 * transitions, Android SDK foreground service type selection (`specialUse` on
 * API 34+ to avoid Android 15+ `dataSync` 6-hour timeouts and keep the embedded
 * HTTP API server exempt from the cached-apps freezer), and non-blocking
 * Android 13+ notification permission prompting.
 */
internal object LocalApiForegroundPolicy {

    /**
     * Authoritative snapshot of the embedded Local API listener state.
     *
     * [userExposed] is `true` ONLY when the user explicitly started the Local
     * API server — silent internal `127.0.0.1` loopback listeners used for
     * in-app chat always keep [userExposed] = `false` and must never raise a
     * foreground notification.
     */
    data class Snapshot(
        val userExposed: Boolean,
        val port: Int,
        val bindHost: String,
        val endpoint: String,
        val modelId: String,
        val modelName: String,
    )

    sealed class Transition {
        data object Stop : Transition()
        data class StartOrUpdate(
            val port: Int,
            val endpoint: String,
            val modelId: String,
            val modelName: String,
            val lanEnabled: Boolean,
        ) : Transition()
    }

    fun resolveTransition(snapshot: Snapshot): Transition {
        if (!snapshot.userExposed || !ModelPrefsStore.isValidLocalApiPort(snapshot.port)) {
            return Transition.Stop
        }
        val lanEnabled = snapshot.bindHost == ModelPrefsStore.LOCAL_API_BIND_LAN
        val resolvedEndpoint = snapshot.endpoint.trim().ifEmpty {
            LocalNetworkAddress.formatLoopbackEndpoint(snapshot.port)
        }
        return Transition.StartOrUpdate(
            port = snapshot.port,
            endpoint = resolvedEndpoint,
            modelId = snapshot.modelId.trim(),
            modelName = snapshot.modelName.trim(),
            lanEnabled = lanEnabled,
        )
    }

    /**
     * Returns the foreground service type flag to pass to
     * `ServiceCompat.startForeground(...)`:
     * - API 34+ (Android 14+): [ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE],
     *   matching `android:foregroundServiceType="specialUse"` in the manifest.
     * - API < 34: `0` (`FOREGROUND_SERVICE_TYPE_NONE`), since `specialUse` was
     *   introduced in API 34.
     */
    fun foregroundServiceTypeForSdk(sdkInt: Int): Int =
        if (sdkInt >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE
        } else {
            0
        }

    /**
     * On Android 13+ (API 33+), politely prompt once per session for
     * `POST_NOTIFICATIONS` when the user turns on the Local API so the ongoing
     * status notification and 1-tap Stop action are visible. The prompt is
     * strictly non-blocking: the foreground service starts regardless of the
     * user's choice and still protects the process from the cached-apps freezer.
     */
    fun shouldRequestNotificationPermission(
        sdkInt: Int,
        alreadyGranted: Boolean,
        alreadyPromptedThisSession: Boolean,
    ): Boolean = sdkInt >= Build.VERSION_CODES.TIRAMISU && !alreadyGranted && !alreadyPromptedThisSession
}
