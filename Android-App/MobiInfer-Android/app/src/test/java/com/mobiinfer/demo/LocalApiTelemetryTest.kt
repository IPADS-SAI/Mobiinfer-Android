package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class LocalApiTelemetryTest {

    private val zhCapsuleTemplates = LocalApiTelemetry.CapsuleFormatTemplates(
        idle = { ep -> "API $ep · 空闲" },
        idleWithCount = { ep, count -> "API $ep · 空闲 · $count 次" },
        serving = { active -> "API 推理中 ($active)" },
        servingWithSpeed = { active, speed -> "API 推理中 ($active) · $speed tok/s" },
        recentError = { ep, code -> "API $ep · 最近 $code" },
    )

    private val zhNotifTemplates = LocalApiTelemetry.NotificationFormatTemplates(
        serving = { active, total -> "正在处理外部请求 ($active) · 已完成 $total 次" },
        idleWithCount = { total -> "空闲 · 已完成 $total 次" },
        idleWithSpeed = { total, speed -> "空闲 · 已完成 $total 次 · 最近 $speed tok/s" },
        idleWithError = { total, code -> "空闲 · 已完成 $total 次 · 最近 $code" },
    )

    @Test
    fun parsesCompleteTelemetryJsonAndRecentList() {
        val raw = """
            {
              "ready": true,
              "active_external": 1,
              "active_app": 0,
              "total_requests": 12,
              "total_errors": 1,
              "uptime_sec": 345,
              "last_request_ms": 1766215000000,
              "last_status_code": 200,
              "last_duration_ms": 1820,
              "last_prompt_tokens": 256,
              "last_gen_tokens": 118,
              "last_prefill_tps": 312.4,
              "last_decode_tps": 64.9,
              "moe_slots_cur": 160,
              "moe_slots_max": 160,
              "mem_available_mb": 4210,
              "model_id": "minicpm5-15b-a2.5b-q3k-compact",
              "endpoint": "http://127.0.0.1:8080/v1",
              "lan_enabled": false,
              "recent": [
                {
                  "ts_ms": 1766215000000,
                  "method": "POST",
                  "path": "/v1/chat/completions",
                  "remote_addr": "127.0.0.1",
                  "status": 200,
                  "duration_ms": 1820,
                  "prompt_tokens": 256,
                  "gen_tokens": 118,
                  "prefill_tps": 312.4,
                  "decode_tps": 64.9
                },
                {
                  "ts_ms": 1766214995000,
                  "method": "POST",
                  "path": "/v1/chat/completions",
                  "remote_addr": "192.0.2.50",
                  "status": 401,
                  "duration_ms": 2,
                  "prompt_tokens": 0,
                  "gen_tokens": 0,
                  "prefill_tps": 0.0,
                  "decode_tps": 0.0
                }
              ]
            }
        """.trimIndent()

        val snap = LocalApiTelemetry.parseJson(raw)
        assertTrue(snap.ready)
        assertEquals(1, snap.activeExternal)
        assertEquals(12L, snap.totalRequests)
        assertEquals(1L, snap.totalErrors)
        assertEquals(345L, snap.uptimeSec)
        assertEquals(200, snap.lastStatusCode)
        assertEquals(1820L, snap.lastDurationMs)
        assertEquals(256, snap.lastPromptTokens)
        assertEquals(118, snap.lastGenTokens)
        assertEquals(312.4, snap.lastPrefillTps, 1e-6)
        assertEquals(64.9, snap.lastDecodeTps, 1e-6)
        assertEquals(160, snap.moeSlotsCur)
        assertEquals(160, snap.moeSlotsMax)
        assertEquals(4210L, snap.memAvailableMb)
        assertEquals("minicpm5-15b-a2.5b-q3k-compact", snap.modelId)
        assertEquals("http://127.0.0.1:8080/v1", snap.endpoint)
        assertFalse(snap.lanEnabled)
        assertEquals(2, snap.recent.size)
        assertEquals("POST", snap.recent[0].method)
        assertEquals("/v1/chat/completions", snap.recent[0].path)
        assertEquals(401, snap.recent[1].statusCode)
        assertEquals("192.0.2.50", snap.recent[1].remoteAddr)
    }

    @Test
    fun malformedOrBlankJsonFallsBackToEmptySnapshot() {
        assertEquals(LocalApiTelemetrySnapshot.EMPTY, LocalApiTelemetry.parseJson(null))
        assertEquals(LocalApiTelemetrySnapshot.EMPTY, LocalApiTelemetry.parseJson(""))
        assertEquals(LocalApiTelemetrySnapshot.EMPTY, LocalApiTelemetry.parseJson("{not-json"))
        assertEquals(LocalApiTelemetrySnapshot.EMPTY, LocalApiTelemetry.parseJson("[]"))
    }

    @Test
    fun formatsCapsuleAndDotStatesAcrossIdleServingAndError() {
        // Idle with 0 requests
        val idleZero = LocalApiTelemetrySnapshot(ready = true)
        assertEquals(LocalApiTelemetry.CapsuleDotState.IDLE, LocalApiTelemetry.resolveDotState(idleZero))
        assertEquals(
            "API 127.0.0.1:8080 · 空闲",
            LocalApiTelemetry.formatCapsuleSummary("127.0.0.1:8080", idleZero, zhCapsuleTemplates),
        )

        // Idle with 12 requests
        val idleCount = idleZero.copy(totalRequests = 12, lastStatusCode = 200)
        assertEquals(LocalApiTelemetry.CapsuleDotState.IDLE, LocalApiTelemetry.resolveDotState(idleCount))
        assertEquals(
            "API 127.0.0.1:8080 · 空闲 · 12 次",
            LocalApiTelemetry.formatCapsuleSummary("127.0.0.1:8080", idleCount, zhCapsuleTemplates),
        )

        // Serving with speed (takes priority over prior 401 error!)
        val serving = idleCount.copy(activeExternal = 1, lastStatusCode = 401, lastDecodeTps = 64.9)
        assertEquals(LocalApiTelemetry.CapsuleDotState.SERVING, LocalApiTelemetry.resolveDotState(serving))
        assertEquals(
            "API 推理中 (1) · 64.9 tok/s",
            LocalApiTelemetry.formatCapsuleSummary("127.0.0.1:8080", serving, zhCapsuleTemplates),
        )

        // Serving without prior speed
        val servingNoSpeed = serving.copy(lastDecodeTps = 0.0)
        assertEquals(
            "API 推理中 (1)",
            LocalApiTelemetry.formatCapsuleSummary("127.0.0.1:8080", servingNoSpeed, zhCapsuleTemplates),
        )

        // Idle with recent 401 error
        val recentErr = idleCount.copy(lastStatusCode = 401)
        assertEquals(LocalApiTelemetry.CapsuleDotState.ERROR, LocalApiTelemetry.resolveDotState(recentErr))
        assertEquals(
            "API 127.0.0.1:8080 · 最近 401",
            LocalApiTelemetry.formatCapsuleSummary("127.0.0.1:8080", recentErr, zhCapsuleTemplates),
        )
    }

    @Test
    fun formatsNotificationSummariesAndDetectsSyncKeyChanges() {
        val empty = LocalApiTelemetrySnapshot(ready = true)
        assertEquals("", LocalApiTelemetry.formatNotificationSummary(empty, zhNotifTemplates))

        val serving = empty.copy(activeExternal = 1, totalRequests = 12)
        assertEquals(
            "正在处理外部请求 (1) · 已完成 12 次",
            LocalApiTelemetry.formatNotificationSummary(serving, zhNotifTemplates),
        )

        val idleWithSpeed = empty.copy(totalRequests = 12, lastStatusCode = 200, lastDecodeTps = 68.2)
        assertEquals(
            "空闲 · 已完成 12 次 · 最近 68.2 tok/s",
            LocalApiTelemetry.formatNotificationSummary(idleWithSpeed, zhNotifTemplates),
        )

        val idleWithError = empty.copy(totalRequests = 3, lastStatusCode = 401)
        assertEquals(
            "空闲 · 已完成 3 次 · 最近 401",
            LocalApiTelemetry.formatNotificationSummary(idleWithError, zhNotifTemplates),
        )

        val key1 = LocalApiTelemetry.notificationSyncKey(idleWithSpeed)
        val key2 = LocalApiTelemetry.notificationSyncKey(idleWithSpeed.copy(uptimeSec = 999))
        val key3 = LocalApiTelemetry.notificationSyncKey(idleWithSpeed.copy(totalRequests = 13))
        assertEquals(key1, key2)
        assertNotEquals(key1, key3)
    }

    @Test
    fun formatsUptimeDurationMemoryStatusBadgesAndRequestMetrics() {
        assertEquals("0s", LocalApiTelemetry.formatUptime(0))
        assertEquals("42s", LocalApiTelemetry.formatUptime(42))
        assertEquals("5m 08s", LocalApiTelemetry.formatUptime(308))
        assertEquals("2h 05m", LocalApiTelemetry.formatUptime(7500))

        assertEquals("18 ms", LocalApiTelemetry.formatDuration(18))
        assertEquals("1.82 s", LocalApiTelemetry.formatDuration(1820))

        assertEquals("—", LocalApiTelemetry.formatMemoryMb(-1))
        assertEquals("680 MB", LocalApiTelemetry.formatMemoryMb(680))
        assertEquals("4.1 GB", LocalApiTelemetry.formatMemoryMb(4210))

        assertEquals(LocalApiTelemetry.StatusBadgeKind.OK, LocalApiTelemetry.resolveStatusBadgeKind(200))
        assertEquals(LocalApiTelemetry.StatusBadgeKind.WARN, LocalApiTelemetry.resolveStatusBadgeKind(401))
        assertEquals(LocalApiTelemetry.StatusBadgeKind.ERROR, LocalApiTelemetry.resolveStatusBadgeKind(503))
        assertEquals(LocalApiTelemetry.StatusBadgeKind.NEUTRAL, LocalApiTelemetry.resolveStatusBadgeKind(0))

        val item = LocalApiRequestItem(
            timestampMs = 1766215000000L,
            method = "POST",
            path = "/v1/chat/completions",
            remoteAddr = "127.0.0.1",
            statusCode = 200,
            durationMs = 1820L,
            promptTokens = 256,
            genTokens = 118,
            prefillTps = 312.4,
            decodeTps = 64.9,
        )
        assertEquals("1.82 s · 64.9 tok/s · 256→118 tok", LocalApiTelemetry.formatRequestMetricsLine(item))
    }
}
