package com.mobiinfer.demo

import android.content.Context
import java.io.StringReader
import java.lang.reflect.Modifier
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class DebugLogBridgeTest {
    @Test
    fun allDebugStoreEntryPointsCanBeInvokedWithoutAReceiver() {
        val store = DebugLogStore::class.java
        val methods = listOf(
            store.getMethod("install", Context::class.java),
            store.getMethod("isEnabled", Context::class.java),
            store.getMethod("setEnabled", Context::class.java, Boolean::class.javaPrimitiveType!!),
            store.getMethod("dump", String::class.java, String::class.java),
        )
        for (method in methods) {
            assertTrue("DebugLogBridge calls ${method.name} with a null receiver", Modifier.isStatic(method.modifiers))
        }
    }

    @Test
    fun crashTraceReadStopsAtTheLimitAndHandlesShortReads() {
        val first = "a".repeat(128 * 1024)
        val reader = object : StringReader(first + "b") {
            override fun read(buffer: CharArray, offset: Int, length: Int): Int =
                super.read(buffer, offset, minOf(length, 11))
        }
        assertEquals(first, DebugLogStore.readTracePrefix(reader))
        assertEquals('b'.code, reader.read())
        assertEquals("short", DebugLogStore.readTracePrefix(StringReader("short")))
        assertEquals("", DebugLogStore.readTracePrefix(StringReader("")))
    }

    @Test
    fun dumpBeforeInstallationDoesNotUseAndroidLogcat() {
        // The local JVM has neither an Application nor a working android.util.Log.
        DebugLogBridge.dump("bridge-test", "synthetic chat text")
    }
}
