package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PrefillProgressAndLongContextTest {

    @Test
    fun hybridGdnModelsUnlock32kContextWhileLegacyAndFullAttnStayCapped() {
        val modelsById = ModelInfo.AVAILABLE_MODELS.associateBy { it.id }

        val hybrid32kIds = listOf(
            "qwen4-35b-a3b-q2k",
            "qwen4-35b-a3b",
            "qwen35-35b-a3b",
            "qwen35-35b-a3b-q2k",
            "qwen35-35b-a3b-q3km",
            "sage-a1.5",
            "q2k-full"
        )
        for (id in hybrid32kIds) {
            val m = requireNotNull(modelsById[id]) { "Missing model $id" }
            assertTrue("$id should be hybrid GDN", m.isHybridGdn)
            assertEquals("$id should support 32K context", 32768, m.maxContextSize)
            assertEquals(listOf(4096, 8192, 16384, 32768), PrefillProgress.contextPresetsFor(m.maxContextSize))
        }

        val minicpmQ3 = requireNotNull(modelsById["minicpm-v-4_7"])
        assertEquals(4096, minicpmQ3.maxContextSize)
        assertEquals(listOf(4096), PrefillProgress.contextPresetsFor(minicpmQ3.maxContextSize))

        val qwen30b = requireNotNull(modelsById["qwen3-30b-a3b"])
        assertFalse(qwen30b.isHybridGdn)
        assertEquals(16384, qwen30b.maxContextSize)
        assertEquals(listOf(4096, 8192, 16384), PrefillProgress.contextPresetsFor(qwen30b.maxContextSize))

        val qwen3vl = requireNotNull(modelsById["qwen3-vl-4b-instruct"])
        assertFalse(qwen3vl.isHybridGdn)
        assertEquals(16384, qwen3vl.maxContextSize)
    }

    @Test
    fun q8KvCompressionMatchesNativeThreshold() {
        assertFalse(PrefillProgress.usesQ8KvCache(1024))
        assertFalse(PrefillProgress.usesQ8KvCache(4096))
        assertFalse(PrefillProgress.usesQ8KvCache(8192))
        assertTrue(PrefillProgress.usesQ8KvCache(9216))
        assertTrue(PrefillProgress.usesQ8KvCache(16384))
        assertTrue(PrefillProgress.usesQ8KvCache(32768))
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
        assertEquals(100, p.tokensPerSecond)
        val label = p.formatLabel(
            formatWithRate = { cur, tot, rate -> "Reading prompt… $cur / $tot ($rate tok/s)" },
            formatWithoutRate = { cur, tot -> "Reading prompt… $cur / $tot" }
        )
        assertEquals("Reading prompt… 64 / 128 (100 tok/s)", label)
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
        assertEquals(480, mid.tokensPerSecond)
        assertEquals(
            "Reading prompt… 2048 / 3072 (480 tok/s)",
            mid.formatLabel(
                formatWithRate = { cur, tot, rate -> "Reading prompt… $cur / $tot ($rate tok/s)" },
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
        assertEquals(512, p.tokensPerSecond)
        assertEquals(
            "Reading prompt… 3072 / 4096 (512 tok/s)",
            p.formatLabel(
                formatWithRate = { cur, tot, rate -> "Reading prompt… $cur / $tot ($rate tok/s)" },
                formatWithoutRate = { cur, tot -> "Reading prompt… $cur / $tot" }
            )
        )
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
