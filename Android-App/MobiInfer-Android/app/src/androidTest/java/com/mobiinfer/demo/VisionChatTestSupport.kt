package com.mobiinfer.demo

import com.mobiinfer.demo.diagnostics.ExecutionPath
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals

/** Exercise both routes in isolation, including the legacy JNI fallback. */
internal fun runVisionChatCase(serverFirst: Boolean, block: suspend CoroutineScope.() -> Unit) {
    val original = LlamaEngine.serverFirstChatEnabled
    try {
        LlamaEngine.serverFirstChatEnabled = serverFirst
        runBlocking(block = block)
    } finally {
        LlamaEngine.serverFirstChatEnabled = original
    }
}

internal fun assertVisionChatRoute(engine: LlamaEngine, serverFirst: Boolean) {
    val expected = if (serverFirst) ExecutionPath.SERVER_FIRST else ExecutionPath.LEGACY_MOE_JNI
    assertEquals("Unexpected chat path", expected, engine.lastRequestDiagnostics()?.path)
}
