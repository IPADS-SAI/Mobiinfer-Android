package com.mobiinfer.demo

import android.content.pm.ServiceInfo
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LocalApiForegroundPolicyTest {

    @Test
    fun excludesSilentInternalLoopbackFromForegroundService() {
        val silentLoopback = LocalApiForegroundPolicy.Snapshot(
            userExposed = false,
            port = 8080,
            bindHost = ModelPrefsStore.LOCAL_API_BIND_LOOPBACK,
            endpoint = "http://127.0.0.1:8080/v1",
            modelId = "qwen4-35b-a3b-q2k",
            modelName = "Qwen4-35B-A3B",
        )
        assertEquals(
            LocalApiForegroundPolicy.Transition.Stop,
            LocalApiForegroundPolicy.resolveTransition(silentLoopback),
        )
    }

    @Test
    fun startsAndUpdatesForegroundServiceWhenUserExposesLoopbackOrLan() {
        val loopback = LocalApiForegroundPolicy.Snapshot(
            userExposed = true,
            port = 8765,
            bindHost = ModelPrefsStore.LOCAL_API_BIND_LOOPBACK,
            endpoint = "http://127.0.0.1:8765/v1",
            modelId = "qwen4-35b-a3b-q2k",
            modelName = "Qwen4-35B-A3B",
        )
        assertEquals(
            LocalApiForegroundPolicy.Transition.StartOrUpdate(
                port = 8765,
                endpoint = "http://127.0.0.1:8765/v1",
                modelId = "qwen4-35b-a3b-q2k",
                modelName = "Qwen4-35B-A3B",
                lanEnabled = false,
            ),
            LocalApiForegroundPolicy.resolveTransition(loopback),
        )

        val lan = LocalApiForegroundPolicy.Snapshot(
            userExposed = true,
            port = 8080,
            bindHost = ModelPrefsStore.LOCAL_API_BIND_LAN,
            endpoint = "http://192.0.2.10:8080/v1",
            modelId = "qwen4-35b-a3b-q2k",
            modelName = "Qwen4-35B-A3B",
        )
        assertEquals(
            LocalApiForegroundPolicy.Transition.StartOrUpdate(
                port = 8080,
                endpoint = "http://192.0.2.10:8080/v1",
                modelId = "qwen4-35b-a3b-q2k",
                modelName = "Qwen4-35B-A3B",
                lanEnabled = true,
            ),
            LocalApiForegroundPolicy.resolveTransition(lan),
        )
    }

    @Test
    fun fallsBackToLoopbackEndpointWhenBlankAndStopsOnInvalidPorts() {
        val blankEndpoint = LocalApiForegroundPolicy.Snapshot(
            userExposed = true,
            port = 8765,
            bindHost = ModelPrefsStore.LOCAL_API_BIND_LOOPBACK,
            endpoint = "   ",
            modelId = " qwen4 ",
            modelName = " Qwen4 ",
        )
        assertEquals(
            LocalApiForegroundPolicy.Transition.StartOrUpdate(
                port = 8765,
                endpoint = "http://127.0.0.1:8765/v1",
                modelId = "qwen4",
                modelName = "Qwen4",
                lanEnabled = false,
            ),
            LocalApiForegroundPolicy.resolveTransition(blankEndpoint),
        )

        for (badPort in listOf(-1, 0, 80, 1023, 65536)) {
            assertEquals(
                "Port $badPort must resolve to Stop",
                LocalApiForegroundPolicy.Transition.Stop,
                LocalApiForegroundPolicy.resolveTransition(blankEndpoint.copy(port = badPort)),
            )
        }
    }

    @Test
    fun selectsSpecialUseFgsTypeOnlyOnAndroid14AndAbove() {
        for (sdk in listOf(24, 28, 29, 31, 33)) {
            assertEquals(
                "SDK $sdk must pass 0 (NONE)",
                0,
                LocalApiForegroundPolicy.foregroundServiceTypeForSdk(sdk),
            )
        }
        for (sdk in listOf(34, 35, 36, 37)) {
            assertEquals(
                "SDK $sdk must pass FOREGROUND_SERVICE_TYPE_SPECIAL_USE",
                ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE,
                LocalApiForegroundPolicy.foregroundServiceTypeForSdk(sdk),
            )
        }
    }

    @Test
    fun promptsNotificationPermissionOnceOnAndroid13PlusWhenUngranted() {
        assertFalse(
            LocalApiForegroundPolicy.shouldRequestNotificationPermission(
                sdkInt = 32,
                alreadyGranted = false,
                alreadyPromptedThisSession = false,
            )
        )
        assertTrue(
            LocalApiForegroundPolicy.shouldRequestNotificationPermission(
                sdkInt = 33,
                alreadyGranted = false,
                alreadyPromptedThisSession = false,
            )
        )
        assertTrue(
            LocalApiForegroundPolicy.shouldRequestNotificationPermission(
                sdkInt = 36,
                alreadyGranted = false,
                alreadyPromptedThisSession = false,
            )
        )
        assertFalse(
            LocalApiForegroundPolicy.shouldRequestNotificationPermission(
                sdkInt = 36,
                alreadyGranted = true,
                alreadyPromptedThisSession = false,
            )
        )
        assertFalse(
            LocalApiForegroundPolicy.shouldRequestNotificationPermission(
                sdkInt = 36,
                alreadyGranted = false,
                alreadyPromptedThisSession = true,
            )
        )
    }
}
