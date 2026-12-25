package com.mobiinfer.demo.diagnostics

import com.mobiinfer.demo.TruncationReason
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class RequestDiagnosticsTest {

    @Test
    fun lifecycleTrackerSeparatesInitialLoadFromReloadAndConsumesDeltasAtomically() {
        val tracker = SessionLifecycleTracker()

        // First model load is initial boot, not an inter-request reload.
        tracker.recordModelLoaded("model-a", "load_model")
        val first = tracker.consumeForRequest()
        assertFalse(first.modelReloaded)
        assertFalse(first.contextReset)
        assertFalse(first.sessionRecreated)
        assertFalse(first.pressureEvicted)
        assertEquals(1L, first.modelLoadGen)

        // Second request with no lifecycle events stays completely clean.
        val quiet = tracker.consumeForRequest()
        assertFalse(quiet.modelReloaded)
        assertFalse(quiet.contextReset)
        assertFalse(quiet.sessionRecreated)
        assertFalse(quiet.pressureEvicted)
        assertEquals("none", quiet.lastLifecycleReason)

        // Reload + context reset + session recreate + pressure eviction all surface once.
        tracker.recordModelUnloaded("unload_model")
        tracker.recordModelLoaded("model-b", "switch_model")
        tracker.recordContextReset("clear_context")
        tracker.recordSessionRecreated("new_session")
        tracker.recordPressureEvicted("pressure_evict")
        val dirty = tracker.consumeForRequest()
        assertTrue(dirty.modelReloaded)
        assertTrue(dirty.contextReset)
        assertTrue(dirty.sessionRecreated)
        assertTrue(dirty.pressureEvicted)
        assertEquals("pressure_evict", dirty.lastLifecycleReason)

        // Subsequent request observes clean delta again.
        val after = tracker.consumeForRequest()
        assertFalse(after.modelReloaded)
        assertFalse(after.contextReset)
        assertFalse(after.sessionRecreated)
        assertFalse(after.pressureEvicted)
        assertEquals("none", after.lastLifecycleReason)
    }

    @Test
    fun parsesAndFormatsExactRepeatRamHitShowingWhyPrefillRateDropsOnSingleEvalToken() {
        val rawJson = """
            {
              "prompt_tokens_total": 4096,
              "cached_tokens": 4095,
              "eval_tokens": 1,
              "predicted_tokens": 128,
              "prefill_ms": 225.0,
              "prompt_eval_ms": 225.0,
              "snapshot_restore_ms": 0.0,
              "snapshot_save_ms": 0.0,
              "ttft_ms": 226.4,
              "decode_ms": 28444.4,
              "vision_encode_ms": 0.0,
              "prefix_cache_source": "ram_slot",
              "kv_used_tokens": 4224,
              "kv_capacity_tokens": 16384,
              "kv_overflow": "none",
              "kv_offload_mode": "resident",
              "cache_prompt_requested": true,
              "slot_kv_reused": true,
              "slot_reset_forced": false,
              "slot_reset_reason": "none",
              "kv_snapshot": {
                "enabled": true,
                "propagated": true,
                "min_tokens": 4096,
                "restore_status": "skip_ram_covered",
                "restored_tokens": 0,
                "restore_ms": 0.0,
                "save_status": "already_present",
                "saved_tokens": 0,
                "save_ms": 0.0,
                "invalidation": "none",
                "store_hits": 1,
                "store_misses": 0,
                "store_saves": 1,
                "store_evictions": 0,
                "store_corrupt": 0
              }
            }
        """.trimIndent()

        val parsed = RequestDiagnosticsFormatter.parseNativeDiagnosticsJson(rawJson)
        assertNotNull(parsed)
        assertEquals(4096, parsed!!.promptTokensTotal)
        assertEquals(4095, parsed.cachedTokens)
        assertEquals(1, parsed.evalTokens)
        assertEquals("ram_slot", parsed.prefixCacheSource)
        assertEquals("session_disk", parsed.kvSnapshot.store)
        assertEquals("skip_ram_covered", parsed.kvSnapshot.restoreStatus)

        val diag = RequestDiagnosticsFormatter.assemble(
            requestSeq = 2L,
            path = ExecutionPath.SERVER_FIRST,
            outcome = RequestOutcome.OK,
            modelId = "minicpm5-15b-a2.5b-q3k-compact",
            backend = "hexagon_npu_v73",
            serverDiag = parsed,
            totalMs = 28670.0,
            contextLimit = 16384,
        )

        // UI formula compatibility: 1 * 1000 / 225.0 = 4.44 tok/s (same order as decode_tps)
        assertEquals(1000.0 / 225.0, diag.prefillTokensPerSec!!, 1e-3)
        assertEquals(128.0 * 1000.0 / 28444.4, diag.decodeTokensPerSec!!, 1e-3)

        val reqLine = RequestDiagnosticsFormatter.formatRequestLine(diag)
        val snapLine = RequestDiagnosticsFormatter.formatKvSnapshotLine(diag)
        assertTrue(reqLine.startsWith("[request] seq=2 path=server_first outcome=ok"))
        assertTrue(reqLine.contains("prompt_tokens=4096 cached_tokens=4095 eval_tokens=1"))
        assertTrue(reqLine.contains("prefill_ms=225.0 eval_ms=225.0 restore_ms=0.0 ttft_ms=226.4 prefill_tps=4.4"))
        assertTrue(reqLine.contains("gen_tokens=128 decode_ms=28444.4 decode_tps=4.5"))
        assertTrue(reqLine.contains("kv_used=4224 kv_cap=16384 kv_overflow=none kv_mode=resident"))
        assertTrue(reqLine.contains("prefix_src=ram_slot cache_prompt=1"))
        assertTrue(reqLine.contains("model_reloaded=0 ctx_reset=0 session_recreated=0 pressure_evicted=0 slot_reset=0(none)"))

        assertTrue(snapLine.startsWith("[kv-snapshot] seq=2 enabled=1 propagated=1 store=session_disk min_tokens=4096"))
        assertTrue(snapLine.contains("restore=skip_ram_covered restored_tokens=0 restore_ms=0.0"))
        assertTrue(snapLine.contains("save=already_present saved_tokens=0 save_ms=0.0 invalidation=none"))
        assertTrue(snapLine.contains("stats=h1/m0/s1/e0/c0"))
        assertFalse(snapLine.contains("sysprompt="))
    }

    @Test
    fun parsesCorruptSnapshotInvalidationAndLegacySyspromptStoreAndDenseFallback() {
        // 1. Legacy MoE JNI with both session_disk corrupt invalidation AND sysprompt_kvsnap hit.
        val legacyJson = """
            {
              "prompt_tokens_total": 5120,
              "cached_tokens": 0,
              "eval_tokens": 5120,
              "predicted_tokens": 64,
              "prefill_ms": 1450.0,
              "prompt_eval_ms": 1410.0,
              "snapshot_restore_ms": 40.0,
              "snapshot_save_ms": 180.0,
              "ttft_ms": 1462.0,
              "decode_ms": 1200.0,
              "prefix_cache_source": "none",
              "kv_used_tokens": 5184,
              "kv_capacity_tokens": 32768,
              "kv_overflow": "none",
              "kv_offload_mode": "paged",
              "cache_prompt_requested": false,
              "slot_kv_reused": false,
              "slot_reset_forced": true,
              "slot_reset_reason": "restore_failed",
              "kv_snapshot": {
                "enabled": true,
                "propagated": true,
                "min_tokens": 4096,
                "restore_status": "failed_invalidated",
                "restored_tokens": 0,
                "restore_ms": 40.0,
                "save_status": "saved",
                "saved_tokens": 5120,
                "save_ms": 180.0,
                "invalidation": "restore_corrupt_cleared",
                "store_hits": 2,
                "store_misses": 1,
                "store_saves": 3,
                "store_evictions": 1,
                "store_corrupt": 1
              },
              "sysprompt_kvsnap": {
                "status": "hit",
                "tokens": 512,
                "load_ms": 18.5
              }
            }
        """.trimIndent()

        val legacyParsed = RequestDiagnosticsFormatter.parseNativeDiagnosticsJson(legacyJson)!!
        assertEquals("session_disk+sysprompt", legacyParsed.kvSnapshot.store)
        val legacyDiag = RequestDiagnosticsFormatter.assemble(
            requestSeq = 7L,
            path = ExecutionPath.LEGACY_MOE_JNI,
            outcome = RequestOutcome.OK,
            modelId = "qwen4-35b-a3b",
            backend = "hexagon_npu_v79",
            serverDiag = legacyParsed,
            totalMs = 2660.0,
            lifecycle = LifecycleDelta(contextReset = true, lastLifecycleReason = "restore_turns"),
        )
        val legacyReq = RequestDiagnosticsFormatter.formatRequestLine(legacyDiag)
        val legacySnap = RequestDiagnosticsFormatter.formatKvSnapshotLine(legacyDiag)
        assertTrue(legacyReq.contains("path=legacy_moe_jni"))
        assertTrue(legacyReq.contains("kv_mode=paged"))
        assertTrue(legacyReq.contains("ctx_reset=1"))
        assertTrue(legacyReq.contains("slot_reset=1(restore_failed)"))
        assertTrue(legacyReq.contains("lifecycle_reason=restore_turns"))
        assertTrue(legacySnap.contains("store=session_disk+sysprompt"))
        assertTrue(legacySnap.contains("restore=failed_invalidated"))
        assertTrue(legacySnap.contains("invalidation=restore_corrupt_cleared"))
        assertTrue(legacySnap.contains("stats=h2/m1/s3/e1/c1"))
        assertTrue(legacySnap.contains("sysprompt=hit(512tok/18.5ms)"))

        // 2. Empty / malformed native JSON fails soft to null.
        assertNull(RequestDiagnosticsFormatter.parseNativeDiagnosticsJson(null))
        assertNull(RequestDiagnosticsFormatter.parseNativeDiagnosticsJson(""))
        assertNull(RequestDiagnosticsFormatter.parseNativeDiagnosticsJson("{}"))
        assertNull(RequestDiagnosticsFormatter.parseNativeDiagnosticsJson("{bad json"))

        // 3. Dense Direct-JNI fallback with context overflow + privacy sanitization.
        val denseOverflow = RequestDiagnosticsFormatter.assemble(
            requestSeq = 9L,
            path = ExecutionPath.DENSE_JNI,
            outcome = RequestOutcome.CONTEXT_OVERFLOW,
            modelId = "/data/user/0/com.mobiinfer.demo/files/secret model sk-1234567890",
            backend = "cpu 192.0.2.44",
            serverDiag = null,
            fallbackPromptTotal = 9000,
            fallbackEvalTokens = 0,
            totalMs = 15.0,
            contextLimit = 8192,
            truncationReason = TruncationReason.CONTEXT_LIMIT,
            kvSnapshotEnabledFallback = true,
            lifecycle = LifecycleDelta(pressureEvicted = true, lastLifecycleReason = "pressure_evict"),
        )
        val denseReq = RequestDiagnosticsFormatter.formatRequestLine(denseOverflow)
        val denseSnap = RequestDiagnosticsFormatter.formatKvSnapshotLine(denseOverflow)
        assertTrue(denseReq.contains("path=dense_jni outcome=context_overflow"))
        assertTrue(denseReq.contains("kv_overflow=exceed_context_error"))
        assertTrue(denseReq.contains("pressure_evicted=1"))
        assertFalse("Must redact Android data path", denseReq.contains("/data/user/0"))
        assertFalse("Must redact IP", denseReq.contains("192.0.2.44"))
        assertFalse("Must redact sk- secret", denseReq.contains("sk-1234567890"))
        assertTrue(denseSnap.contains("enabled=1 propagated=0 store=none min_tokens=4096 restore=not_attempted"))
    }
}
