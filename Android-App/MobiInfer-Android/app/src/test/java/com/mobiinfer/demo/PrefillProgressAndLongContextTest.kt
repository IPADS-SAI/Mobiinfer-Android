package com.mobiinfer.demo

import java.util.Locale
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PrefillProgressAndLongContextTest {

    @Test
    fun qwen4AndQwen35Unlock128kWhileOtherHybridGdnStay32kAndLegacyCapped() {
        val modelsById = ModelInfo.AVAILABLE_MODELS.associateBy { it.id }

        val ultraLongIds = listOf(
            "qwen4-35b-a3b-iq2-nl-g16",
            "qwen4-35b-a3b-mix23",
            "qwen4-35b-a3b-iq3-nl-g16",
            "qwen4-35b-a3b-iq4-nl",
            "qwen4-35b-a3b-iq5-nl-g16",
            "qwen35-35b-a3b",
            "qwen35-35b-a3b-q2k",
            "qwen35-35b-a3b-q3km"
        )
        for (id in ultraLongIds) {
            val m = requireNotNull(modelsById[id]) { "Missing model $id" }
            assertTrue("$id should be hybrid GDN", m.isHybridGdn)
            assertTrue("$id should unlock ultra-long 128K context", m.supportsUltraLongContext)
            assertEquals("$id should support 128K context", 131072, m.maxContextSize)
            assertEquals(
                listOf(4096, 8192, 16384, 32768, 65536, 131072),
                PrefillProgress.contextPresetsFor(m.maxContextSize)
            )
        }

        val mc5UltraLongIds = listOf(
            "minicpm5-15b-a2.5b-q3k-compact",
            "minicpm5-15b-a2.5b-q40"
        )
        for (id in mc5UltraLongIds) {
            val m = requireNotNull(modelsById[id]) { "Missing model $id" }
            assertFalse("$id is all-attention, not hybrid GDN", m.isHybridGdn)
            assertTrue("$id should unlock ultra-long 128K context", m.supportsUltraLongContext)
            assertEquals("$id should support 128K context", 131072, m.maxContextSize)
            assertEquals(
                listOf(4096, 8192, 16384, 32768, 65536, 131072),
                PrefillProgress.contextPresetsFor(m.maxContextSize)
            )
        }

        val hybrid32kIds = listOf(
            "sage-a1.5",
            "q2k-full"
        )
        for (id in hybrid32kIds) {
            val m = requireNotNull(modelsById[id]) { "Missing model $id" }
            assertTrue("$id should be hybrid GDN", m.isHybridGdn)
            assertFalse("$id should stay at 32K tier", m.supportsUltraLongContext)
            assertEquals("$id should support 32K context", 32768, m.maxContextSize)
            assertEquals(listOf(4096, 8192, 16384, 32768), PrefillProgress.contextPresetsFor(m.maxContextSize))
        }

        val minicpmQ3 = requireNotNull(modelsById["minicpm-v-4_7"])
        assertEquals(4096, minicpmQ3.maxContextSize)
        assertEquals(listOf(4096), PrefillProgress.contextPresetsFor(minicpmQ3.maxContextSize))

        val qwen30b = requireNotNull(modelsById["qwen3-30b-a3b"])
        assertFalse(qwen30b.isHybridGdn)
        assertFalse(qwen30b.supportsUltraLongContext)
        assertEquals(16384, qwen30b.maxContextSize)
        assertEquals(listOf(4096, 8192, 16384), PrefillProgress.contextPresetsFor(qwen30b.maxContextSize))

        val qwen3vl = requireNotNull(modelsById["qwen3-vl-4b-instruct"])
        assertFalse(qwen3vl.isHybridGdn)
        assertEquals(16384, qwen3vl.maxContextSize)
    }

    @Test
    fun ramTierSafetyGateAndPagedKvHintsMatchNativeThresholds() {
        // RAM-tier cap for Qwen4 128K
        assertEquals(131072, PrefillProgress.effectiveMaxContextSize(131072, 16_000L))
        assertEquals(131072, PrefillProgress.effectiveMaxContextSize(131072, 12_000L))
        assertEquals(65536,  PrefillProgress.effectiveMaxContextSize(131072, 10_000L))
        assertEquals(32768,  PrefillProgress.effectiveMaxContextSize(131072, 8_000L))
        // Non-ultra-long models stay unchanged regardless of RAM
        assertEquals(32768,  PrefillProgress.effectiveMaxContextSize(32768, 16_000L))
        assertEquals(16384,  PrefillProgress.effectiveMaxContextSize(16384, 8_000L))

        // Q8_0 + paged KV thresholds
        assertFalse(PrefillProgress.usesQ8KvCache(1024))
        assertFalse(PrefillProgress.usesQ8KvCache(4096))
        assertFalse(PrefillProgress.usesQ8KvCache(7168))
        assertTrue(PrefillProgress.usesQ8KvCache(8192))
        assertTrue(PrefillProgress.usesQ8KvCache(9216))
        assertTrue(PrefillProgress.usesQ8KvCache(16384))
        assertTrue(PrefillProgress.usesQ8KvCache(32768))
        assertTrue(PrefillProgress.usesQ8KvCache(65536))
        assertTrue(PrefillProgress.usesQ8KvCache(131072))

        assertFalse(PrefillProgress.usesPagedKvCache(4096))
        assertTrue(PrefillProgress.usesPagedKvCache(8192))
        assertTrue(PrefillProgress.usesPagedKvCache(16384))
        assertTrue(PrefillProgress.usesPagedKvCache(131072))

        assertFalse(PrefillProgress.isUltraLongContext(32768))
        assertTrue(PrefillProgress.isUltraLongContext(65536))
        assertTrue(PrefillProgress.isUltraLongContext(131072))

        // P0-2: Non-1024-aligned / out-of-range persisted context sizes snap cleanly onto the Slider step grid
        assertEquals(4096, PrefillProgress.alignContextSize(4096, 2048, 32768, 1024))
        assertEquals(5120, PrefillProgress.alignContextSize(5000, 2048, 32768, 1024))
        assertEquals(3072, PrefillProgress.alignContextSize(3500, 2048, 32768, 1024))
        assertEquals(32768, PrefillProgress.alignContextSize(40000, 2048, 32768, 1024))
        assertEquals(2048, PrefillProgress.alignContextSize(1000, 2048, 32768, 1024))
        assertEquals(131072, PrefillProgress.alignContextSize(200000, 2048, 131072, 1024))
        assertEquals(4096, PrefillProgress.alignContextSize(131072, 2048, 4096, 1024))
        for (raw in listOf(0, 1024, 2049, 3333, 5000, 17000, 33333, 65000, 99999, 131072, 262144)) {
            for (maxSz in listOf(4096, 32768, 65536, 131072)) {
                val aligned = PrefillProgress.alignContextSize(raw, 2048, maxSz, 1024)
                assertTrue("aligned=$aligned must be in [2048, $maxSz]", aligned in 2048..maxSz)
                assertEquals("aligned=$aligned must sit on 1024 step grid", 0, (aligned - 2048) % 1024)
            }
        }

        // Qwen4 peak KV estimate: ~765 MiB @ 64K, ~1530 MiB @ 128K
        val kv64k = PrefillProgress.estimatedQwen4PeakKvMb(65536)
        val kv128k = PrefillProgress.estimatedQwen4PeakKvMb(131072)
        assertTrue("64K Qwen4 KV estimate ($kv64k MiB) should be ~765 MiB", kv64k in 750..780)
        assertTrue("128K Qwen4 KV estimate ($kv128k MiB) should be ~1530 MiB", kv128k in 1510..1550)

        // Qwen3.5 peak KV estimate (no indexer-K): ~680 MiB @ 64K, ~1360 MiB @ 128K
        val q35Kv64k = PrefillProgress.estimatedQwen35PeakKvMb(65536)
        val q35Kv128k = PrefillProgress.estimatedQwen35PeakKvMb(131072)
        assertEquals(680, q35Kv64k)
        assertEquals(1360, q35Kv128k)
        assertEquals(q35Kv64k, PrefillProgress.estimatedUltraLongPeakKvMb(65536, "qwen35-35b-a3b-q2k"))
        assertEquals(q35Kv128k, PrefillProgress.estimatedUltraLongPeakKvMb(131072, "qwen35-35b-a3b"))
        assertEquals(kv64k, PrefillProgress.estimatedUltraLongPeakKvMb(65536, "qwen4-35b-a3b-q2k"))
        assertEquals(kv128k, PrefillProgress.estimatedUltraLongPeakKvMb(131072, "qwen4-35b-a3b"))
        assertEquals(kv128k, PrefillProgress.estimatedUltraLongPeakKvMb(131072, "qwen4-35b-a3b-q40"))

        // MiniCPM5-15B-A2.5B peak KV estimate (28 full-attn layers * 544 B/tok = 15,232 B/tok):
        // ~952 MiB @ 64K, ~1904 MiB @ 128K
        assertEquals(952, PrefillProgress.estimatedMiniCpm5PeakKvMb(65536))
        assertEquals(1904, PrefillProgress.estimatedMiniCpm5PeakKvMb(131072))
        assertEquals(952, PrefillProgress.estimatedUltraLongPeakKvMb(65536, "minicpm5-15b-a2.5b-q3k-compact"))
        assertEquals(1904, PrefillProgress.estimatedUltraLongPeakKvMb(131072, "minicpm5-15b-a2.5b-q40"))
    }

    @Test
    fun qwen4UnlocksExperimental1mStreamingWhileQwen35Stays128kAndRamTiersGateSafely() {
        val modelsById = ModelInfo.AVAILABLE_MODELS.associateBy { it.id }

        val qwen4Ids = listOf(
            "qwen4-35b-a3b-iq2-nl-g16",
            "qwen4-35b-a3b-mix23",
            "qwen4-35b-a3b-iq3-nl-g16",
            "qwen4-35b-a3b-iq4-nl",
            "qwen4-35b-a3b-iq5-nl-g16",
        )
        for (id in qwen4Ids) {
            val m = requireNotNull(modelsById[id]) { "Missing model $id" }
            assertTrue("$id should unlock streaming 1M context", ModelPrefsStore.supportsStreamingMillionContext(m))
            assertEquals(1_048_576, ModelPrefsStore.modelMaxContextSize(m))
            // 16 GB+ device unlocks 256K / 512K / 1M
            assertEquals(1_048_576, ModelPrefsStore.effectiveMaxContextSizeFor(m, 16_000L))
            assertEquals(1_048_576, ModelPrefsStore.effectiveMaxContextSizeFor(m, 14_000L))
            assertEquals(
                listOf(4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576),
                PrefillProgress.contextPresetsFor(ModelPrefsStore.effectiveMaxContextSizeFor(m, 16_000L))
            )
            // 12 GB device unlocks up to 256K (1.13 GiB streaming KV+idx)
            assertEquals(262_144, ModelPrefsStore.effectiveMaxContextSizeFor(m, 12_000L))
            assertEquals(
                listOf(4096, 8192, 16384, 32768, 65536, 131072, 262144),
                PrefillProgress.contextPresetsFor(ModelPrefsStore.effectiveMaxContextSizeFor(m, 12_000L))
            )
            // 10 GB -> 64K, 8 GB -> 32K
            assertEquals(65_536, ModelPrefsStore.effectiveMaxContextSizeFor(m, 10_000L))
            assertEquals(32_768, ModelPrefsStore.effectiveMaxContextSizeFor(m, 8_000L))
        }

        // Qwen3.5 and all non-Qwen4 models remain strictly isolated from 256K-1M
        val nonQwen4Ids = listOf(
            "qwen35-35b-a3b",
            "qwen35-35b-a3b-q2k",
            "qwen35-35b-a3b-q3km",
            "minicpm5-15b-a2.5b-q3k-compact",
            "minicpm5-15b-a2.5b-q40",
            "sage-a1.5",
            "q2k-full",
            "minicpm-v-4_7",
            "qwen3-30b-a3b",
            "qwen3-vl-4b-instruct"
        )
        for (id in nonQwen4Ids) {
            val m = requireNotNull(modelsById[id]) { "Missing model $id" }
            assertFalse("$id must NOT unlock 1M streaming tier", ModelPrefsStore.supportsStreamingMillionContext(m))
            assertEquals(m.maxContextSize, ModelPrefsStore.modelMaxContextSize(m))
            assertTrue(
                "$id effective max on 16GB must stay <= 128K",
                ModelPrefsStore.effectiveMaxContextSizeFor(m, 16_000L) <= 131_072
            )
        }

        // Streaming KV threshold & peak KV math (3/10 FA + 10/10 idx-K = 4,624 B/tok -> 4.52 GiB @ 1M)
        assertFalse(PrefillProgress.usesStreamingKvOffload(131_072))
        assertTrue(PrefillProgress.usesStreamingKvOffload(262_144))
        assertTrue(PrefillProgress.usesStreamingKvOffload(524_288))
        assertTrue(PrefillProgress.usesStreamingKvOffload(1_048_576))
        assertEquals(1156, PrefillProgress.estimatedQwen4PeakKvMb(262_144))
        assertEquals(2312, PrefillProgress.estimatedQwen4PeakKvMb(524_288))
        assertEquals(4624, PrefillProgress.estimatedQwen4PeakKvMb(1_048_576))

        // Slider alignment up to 1M lands cleanly on 1024-token grid
        for (raw in listOf(131_072, 262_144, 524_288, 1_000_000, 1_048_576, 2_000_000)) {
            val aligned = PrefillProgress.alignContextSize(raw, 1024, 1_048_576, 1024)
            assertTrue("aligned=$aligned must be in [1024, 1048576]", aligned in 1024..1_048_576)
            assertEquals(0, (aligned - 1024) % 1024)
        }
        assertEquals(1_048_576, PrefillProgress.alignContextSize(1_048_576, 1024, 1_048_576, 1024))
        assertEquals(131_072, PrefillProgress.alignContextSize(1_048_576, 1024, 131_072, 1024))
    }

    @Test
    fun lowVmemDeviceCapsContextSafelyAndDisablesPagedQ8KvHeuristics() {
        val modelsById = ModelInfo.AVAILABLE_MODELS.associateBy { it.id }

        // Hybrid GDN Qwen4 / Qwen3.5 unlock up to 32K on low_vmem (v73/v75), preventing 128K-1M OOM.
        for (id in listOf(
            "qwen4-35b-a3b-iq2-nl-g16",
            "qwen4-35b-a3b-mix23",
            "qwen4-35b-a3b-iq3-nl-g16",
            "qwen4-35b-a3b-iq4-nl",
            "qwen4-35b-a3b-iq5-nl-g16",
            "qwen35-35b-a3b",
            "qwen35-35b-a3b-q2k",
        )) {
            val m = requireNotNull(modelsById[id]) { "Missing model $id" }
            assertEquals(32_768, ModelPrefsStore.effectiveMaxContextSizeFor(m, 16_000L, lowVmem = true))
            assertEquals(32_768, ModelPrefsStore.effectiveMaxContextSizeFor(m, 12_000L, lowVmem = true))
            assertEquals(32_768, ModelPrefsStore.effectiveMaxContextSizeFor(m, 8_000L, lowVmem = true))
        }

        // All-attention MoE (MiniCPM5, Qwen3-30B) cap at 16K on >= 12 GB and 8K on < 12 GB.
        for (id in listOf("minicpm5-15b-a2.5b-q3k-compact", "minicpm5-15b-a2.5b-q40", "qwen3-30b-a3b")) {
            val m = requireNotNull(modelsById[id]) { "Missing model $id" }
            assertEquals(16_384, ModelPrefsStore.effectiveMaxContextSizeFor(m, 16_000L, lowVmem = true))
            assertEquals(16_384, ModelPrefsStore.effectiveMaxContextSizeFor(m, 12_000L, lowVmem = true))
            assertEquals(8_192, ModelPrefsStore.effectiveMaxContextSizeFor(m, 8_000L, lowVmem = true))
        }

        // MiniCPM-V-4.7 stays capped at 4K; dense models on low_vmem Hexagon cap at 2K (TIGHT_VMEM_CONTEXT_SIZE).
        assertEquals(4_096, ModelPrefsStore.effectiveMaxContextSizeFor(requireNotNull(modelsById["minicpm-v-4_7"]), 16_000L, lowVmem = true))
        assertEquals(2_048, ModelPrefsStore.effectiveMaxContextSizeFor(requireNotNull(modelsById["qwen3-vl-4b-instruct"]), 16_000L, lowVmem = true))
        assertEquals(2_048, PrefillProgress.alignContextSize(ModelPrefsStore.DEFAULT_CONTEXT_SIZE, ModelPrefsStore.MIN_CONTEXT_SIZE, 2_048, ModelPrefsStore.CONTEXT_SIZE_STEP))

        // Low-VMEM never enables paged KV or Q8_0 KV heuristics.
        assertFalse(PrefillProgress.usesPagedKvCache(16_384, lowVmem = true))
        assertFalse(PrefillProgress.usesPagedKvCache(32_768, lowVmem = true))
        assertFalse(PrefillProgress.usesQ8KvCache(8_192, lowVmem = true))
        assertFalse(PrefillProgress.usesQ8KvCache(16_384, lowVmem = true))
        assertFalse(PrefillProgress.usesQ8KvCache(32_768, lowVmem = true))
    }

    @Test
    fun shortFastPromptSuppressesNoisyProgressIndicator() {
        val p = PrefillProgress(processed = 32, total = 64, cached = 0, elapsedMs = 80L)
        assertFalse(p.shouldDisplay())
        val label = p.formatLabel(
            formatWithRate = { cur, tot, rate -> "Reading prompt… $cur / $tot ($rate tok/s)" },
            formatWithoutRate = { cur, tot -> "Reading prompt… $cur / $tot" }
        )
        assertNull(label)
    }

    @Test
    fun slowShortPromptDisplaysOnceElapsedThresholdReached() {
        val p = PrefillProgress(processed = 64, total = 128, cached = 0, elapsedMs = 640L)
        assertTrue(p.shouldDisplay())
        assertEquals(100.0, p.tokensPerSecond)
        val label = p.formatLabel(
            formatWithRate = { cur, tot, rate -> "Reading prompt… $cur / $tot ($rate tok/s)" },
            formatWithoutRate = { cur, tot -> "Reading prompt… $cur / $tot" }
        )
        assertEquals("Reading prompt… 64 / 128 (100.0 tok/s)", label)
    }

    @Test
    fun longPromptFormatsInitialAndMidPrefillProgressWithAccurateRate() {
        val initial = PrefillProgress(processed = 0, total = 3072, cached = 0, elapsedMs = 0L)
        assertTrue(initial.shouldDisplay())
        assertNull(initial.tokensPerSecond)
        assertEquals(
            "Reading prompt… 0 / 3072",
            initial.formatLabel(
                formatWithRate = { cur, tot, rate -> "Reading prompt… $cur / $tot ($rate tok/s)" },
                formatWithoutRate = { cur, tot -> "Reading prompt… $cur / $tot" }
            )
        )

        val mid = PrefillProgress(processed = 2048, total = 3072, cached = 0, elapsedMs = 4267L)
        assertEquals(480.0, requireNotNull(mid.tokensPerSecond), 0.1)
        assertEquals(
            "Reading prompt… 2048 / 3072 (480.0 tok/s)",
            mid.formatLabel(
                formatWithRate = { cur, tot, rate ->
                    String.format(Locale.US, "Reading prompt… %d / %d (%.1f tok/s)", cur, tot, rate)
                },
                formatWithoutRate = { cur, tot -> "Reading prompt… $cur / $tot" }
            )
        )
    }

    @Test
    fun cachedPrefixDoesNotInflatePrefillRate() {
        // Multi-turn follow-up: 2048 tokens reused from KV cache, 1024 new tokens evaluated in 2000 ms -> 512 tok/s
        val p = PrefillProgress(processed = 3072, total = 4096, cached = 2048, elapsedMs = 2000L)
        assertEquals(1024, p.evaluatedNew)
        assertEquals(2048, p.totalNew)
        assertEquals(512.0, p.tokensPerSecond)
        assertEquals(
            "Reading prompt… 3072 / 4096 (512.0 tok/s)",
            p.formatLabel(
                formatWithRate = { cur, tot, rate -> "Reading prompt… $cur / $tot ($rate tok/s)" },
                formatWithoutRate = { cur, tot -> "Reading prompt… $cur / $tot" }
            )
        )
    }

    @Test
    fun rateAppearsAfterUncachedTokensAndKeepsFractionalPrecision() {
        val resumed = PrefillProgress(processed = 240, total = 540, cached = 240, elapsedMs = 500L)
        assertNull(resumed.tokensPerSecond)
        assertEquals(0.8, resumed.copy(processed = 242, elapsedMs = 2500L).tokensPerSecond)
        assertEquals(1.5, resumed.copy(processed = 246, elapsedMs = 4000L).tokensPerSecond)
    }

    @Test
    fun jniPrefillProgressCallbackHasUnmangledSignature() {
        // JNI GetMethodID(..., "onPrefillProgressFromNative", "(IIIJ)V") requires
        // an exact unmangled JVM method name (Kotlin `internal fun` would mangle
        // to `onPrefillProgressFromNative$app` and fail with NoSuchMethodError).
        val method = LlamaEngine::class.java.getDeclaredMethod(
            "onPrefillProgressFromNative",
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
            Long::class.javaPrimitiveType
        )
        assertEquals(Void.TYPE, method.returnType)
    }
}
