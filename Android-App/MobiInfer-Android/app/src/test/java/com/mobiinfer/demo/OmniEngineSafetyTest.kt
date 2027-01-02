package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

class OmniEngineSafetyTest {

    @Test
    fun omniEnginePassesPromptCacheExplicitlyWithoutTouchingEnv() {
        val capturedPromptCaches = mutableListOf<String>()
        val nextHandle = AtomicInteger(100)
        val bridge = object : OmniEngine.NativeBridge {
            override fun init(
                modelDir: String,
                llmPath: String,
                visionPath: String,
                audioPath: String,
                ttsPath: String,
                expertsDir: String,
                useTts: Boolean,
                duplexMode: Boolean,
                nCtx: Int,
                nThreads: Int,
                cacheDir: String,
                isolateDraftSearch: Boolean,
                promptCache: String,
            ): Long {
                capturedPromptCaches.add(promptCache)
                return if (llmPath == "fail") 0L else nextHandle.incrementAndGet().toLong()
            }
        }
        val engine = OmniEngine(bridge)
        val envBefore = System.getenv("OMNI_T2W_PROMPT_CACHE")

        // 1. Null promptCache -> explicit empty string.
        assertTrue(
            engine.init(
                modelDir = "/models",
                llmPath = "/models/llm.gguf",
                audioPath = "/models/audio.gguf",
                promptCache = null,
            ),
        )
        assertTrue(engine.isInitialized)

        // 2. Non-empty promptCache -> passed directly with zero env mutation.
        assertTrue(
            engine.init(
                modelDir = "/models",
                llmPath = "/models/llm.gguf",
                audioPath = "/models/audio.gguf",
                promptCache = "/cache/prompt_cache-nt3-male.gguf",
            ),
        )

        // 3. Init failure returns false without publishing stale handle; subsequent retry succeeds.
        assertFalse(
            engine.init(
                modelDir = "/models",
                llmPath = "fail",
                audioPath = "/models/audio.gguf",
                promptCache = "/cache/retry.gguf",
            ),
        )
        assertFalse(engine.isInitialized)
        assertTrue(
            engine.init(
                modelDir = "/models",
                llmPath = "/models/llm.gguf",
                audioPath = "/models/audio.gguf",
                promptCache = "",
            ),
        )
        assertTrue(engine.isInitialized)
        engine.close()
        assertFalse(engine.isInitialized)

        assertEquals(
            listOf("", "/cache/prompt_cache-nt3-male.gguf", "/cache/retry.gguf", ""),
            capturedPromptCaches,
        )
        assertEquals(envBefore, System.getenv("OMNI_T2W_PROMPT_CACHE"))
    }

    @Test
    fun omniEngineRwLockSerializesDuplexBargeInAgainstDuplexEndAndRelease() {
        val activeReaders = AtomicInteger(0)
        val activeWriters = AtomicInteger(0)
        val violations = AtomicInteger(0)
        val freedHandles = ConcurrentHashMap.newKeySet<Long>()
        val handleSeq = AtomicInteger(1)

        val bridge = object : OmniEngine.NativeBridge {
            override fun init(
                modelDir: String,
                llmPath: String,
                visionPath: String,
                audioPath: String,
                ttsPath: String,
                expertsDir: String,
                useTts: Boolean,
                duplexMode: Boolean,
                nCtx: Int,
                nThreads: Int,
                cacheDir: String,
                isolateDraftSearch: Boolean,
                promptCache: String,
            ): Long = handleSeq.incrementAndGet().toLong()

            override fun duplexBargeIn(handle: Long): Long {
                if (handle in freedHandles) violations.incrementAndGet()
                activeReaders.incrementAndGet()
                try {
                    if (activeWriters.get() != 0 || handle in freedHandles) {
                        violations.incrementAndGet()
                    }
                    Thread.yield()
                    return handle
                } finally {
                    activeReaders.decrementAndGet()
                }
            }

            override fun duplexEnd(handle: Long): Boolean {
                if (handle in freedHandles) violations.incrementAndGet()
                val w = activeWriters.incrementAndGet()
                try {
                    if (w != 1 || activeReaders.get() != 0 || handle in freedHandles) {
                        violations.incrementAndGet()
                    }
                    Thread.yield()
                    return true
                } finally {
                    activeWriters.decrementAndGet()
                }
            }

            override fun free(handle: Long) {
                val w = activeWriters.incrementAndGet()
                try {
                    if (w != 1 || activeReaders.get() != 0) {
                        violations.incrementAndGet()
                    }
                    freedHandles.add(handle)
                } finally {
                    activeWriters.decrementAndGet()
                }
            }
        }

        val engine = OmniEngine(bridge)
        repeat(60) {
            assertTrue(
                engine.init(
                    modelDir = "/models",
                    llmPath = "/models/llm.gguf",
                    audioPath = "/models/audio.gguf",
                    duplexMode = true,
                ),
            )
            val start = CountDownLatch(1)
            val threads = (0 until 4).map { idx ->
                Thread {
                    start.await(2, TimeUnit.SECONDS)
                    repeat(40) {
                        if (idx < 3) {
                            engine.duplexBargeIn()
                        } else {
                            engine.duplexEnd()
                        }
                    }
                }
            } + Thread {
                start.await(2, TimeUnit.SECONDS)
                Thread.yield()
                engine.release()
            }
            threads.forEach { it.start() }
            start.countDown()
            threads.forEach { it.join(5_000) }
            assertEquals(-1L, engine.duplexBargeIn())
        }
        assertEquals(0, violations.get())
    }

    @Test
    fun omniEngineSourceHasZeroRuntimeOsSetenvOrUnsetenv() {
        val candidates = listOf(
            File("src/main/java/com/mobiinfer/demo/OmniEngine.kt"),
            File("app/src/main/java/com/mobiinfer/demo/OmniEngine.kt"),
            File("Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/OmniEngine.kt"),
        )
        val omniEngineFile = candidates.firstOrNull { it.isFile }
            ?: error("Could not locate OmniEngine.kt from ${File(".").absolutePath}")
        val src = omniEngineFile.readText()
        assertFalse("OmniEngine.kt must not call Os.setenv at runtime", src.contains("Os.setenv("))
        assertFalse("OmniEngine.kt must not call Os.unsetenv at runtime", src.contains("Os.unsetenv("))
    }
}
