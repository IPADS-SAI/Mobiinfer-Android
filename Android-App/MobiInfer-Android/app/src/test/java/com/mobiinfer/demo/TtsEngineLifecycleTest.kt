package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.lang.reflect.Modifier
import java.nio.file.Files
import java.util.concurrent.atomic.AtomicInteger

class TtsEngineLifecycleTest {

    @Test
    fun ttsEnginePreservesExact3NativeJniContractWithoutInternalExternalFun() {
        val nativeMethods = TtsEngine::class.java.declaredMethods.filter { Modifier.isNative(it.modifiers) }
        assertEquals("TtsEngine JNI external fun count must stay exactly 3", 3, nativeMethods.size)
        nativeMethods.forEach { method ->
            assertFalse(
                "JNI native method must not be Kotlin-mangled (internal): ${method.name}",
                method.name.contains('$'),
            )
        }
    }

    @Test
    fun cancelledLoadModelRestoresUninitializedStateAndAllowsRetry() = runBlocking {
        val initCalls = AtomicInteger(0)
        val baseLm = Files.createTempFile("tts-base", ".gguf").toFile()
        val acoustic = Files.createTempFile("tts-acoustic", ".gguf").toFile()
        try {
            val engine = TtsEngine.createForTest(
                initiallyLoaded = false,
                onNativeInitOmni = { _, _ ->
                    if (initCalls.incrementAndGet() == 1) {
                        throw CancellationException("simulated tts init cancel")
                    }
                    true
                },
            )

            try {
                engine.loadModelPaths(baseLm.absolutePath, acoustic.absolutePath)
                fail("Expected CancellationException to propagate from TtsEngine.loadModelPaths")
            } catch (_: CancellationException) {
                // expected
            }

            assertFalse(engine.isLoaded)
            assertSame(
                "Cancelled loadModel must restore Uninitialized state instead of wedging in LoadingModel",
                TtsState.Uninitialized,
                engine.state.value,
            )

            assertTrue(
                "Retry after cancelled loadModel must succeed",
                engine.loadModelPaths(baseLm.absolutePath, acoustic.absolutePath),
            )
            assertTrue(engine.isLoaded)
            assertSame(TtsState.Ready, engine.state.value)
            assertEquals(2, initCalls.get())
        } finally {
            baseLm.delete()
            acoustic.delete()
        }
    }

    @Test
    fun cancelledGenerateRestoresReadyStateAndAllowsSubsequentGenerate() = runBlocking {
        val genCalls = AtomicInteger(0)
        val outWav = Files.createTempFile("tts-out", ".wav").toFile()
        try {
            val engine = TtsEngine.createForTest(
                initiallyLoaded = true,
                onNativeTtsGenerate = { _, _, _, _, _ ->
                    if (genCalls.incrementAndGet() == 1) {
                        throw CancellationException("simulated tts generate cancel")
                    }
                    true
                },
            )

            try {
                engine.generate(text = "hello world", outputPath = outWav.absolutePath)
                fail("Expected CancellationException to propagate from TtsEngine.generate")
            } catch (_: CancellationException) {
                // expected
            }

            assertSame(
                "Cancelled generate must restore Ready state instead of wedging in Generating",
                TtsState.Ready,
                engine.state.value,
            )

            assertTrue(
                "Subsequent generate must succeed once state is restored to Ready",
                engine.generate(text = "hello again", outputPath = outWav.absolutePath),
            )
            assertSame(TtsState.Ready, engine.state.value)
            assertEquals(2, genCalls.get())
        } finally {
            outWav.delete()
        }
    }
}
