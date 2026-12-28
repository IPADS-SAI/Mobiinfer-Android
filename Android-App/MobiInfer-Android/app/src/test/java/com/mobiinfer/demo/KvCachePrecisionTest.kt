package com.mobiinfer.demo

import android.content.SharedPreferences
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

class KvCachePrecisionTest {

    private class FakePrefs : SharedPreferences {
        private val map = LinkedHashMap<String, Any?>()
        override fun getAll(): MutableMap<String, *> = LinkedHashMap(map)
        override fun getString(key: String?, defValue: String?): String? =
            if (key != null && map.containsKey(key)) map[key] as? String else defValue
        @Suppress("UNCHECKED_CAST")
        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? =
            if (key != null && map.containsKey(key)) map[key] as? MutableSet<String> else defValues
        override fun getInt(key: String?, defValue: Int): Int =
            if (key != null && map.containsKey(key)) (map[key] as? Int) ?: defValue else defValue
        override fun getLong(key: String?, defValue: Long): Long =
            if (key != null && map.containsKey(key)) (map[key] as? Long) ?: defValue else defValue
        override fun getFloat(key: String?, defValue: Float): Float =
            if (key != null && map.containsKey(key)) (map[key] as? Float) ?: defValue else defValue
        override fun getBoolean(key: String?, defValue: Boolean): Boolean =
            if (key != null && map.containsKey(key)) (map[key] as? Boolean) ?: defValue else defValue
        override fun contains(key: String?): Boolean = key != null && map.containsKey(key)
        override fun edit(): SharedPreferences.Editor = object : SharedPreferences.Editor {
            private val updates = LinkedHashMap<String, Any?>()
            private val removals = LinkedHashSet<String>()
            private var cleared = false
            override fun putString(k: String?, v: String?) = apply { if (k != null) { if (v == null) removals += k else updates[k] = v } }
            override fun putStringSet(k: String?, v: MutableSet<String>?) = apply { if (k != null) { if (v == null) removals += k else updates[k] = LinkedHashSet(v) } }
            override fun putInt(k: String?, v: Int) = apply { if (k != null) updates[k] = v }
            override fun putLong(k: String?, v: Long) = apply { if (k != null) updates[k] = v }
            override fun putFloat(k: String?, v: Float) = apply { if (k != null) updates[k] = v }
            override fun putBoolean(k: String?, v: Boolean) = apply { if (k != null) updates[k] = v }
            override fun remove(k: String?) = apply { if (k != null) { removals += k; updates.remove(k) } }
            override fun clear() = apply { cleared = true; updates.clear(); removals.clear() }
            override fun commit(): Boolean { apply(); return true }
            override fun apply() {
                if (cleared) map.clear()
                removals.forEach { map.remove(it) }
                map.putAll(updates)
            }
        }
        override fun registerOnSharedPreferenceChangeListener(l: SharedPreferences.OnSharedPreferenceChangeListener?) {}
        override fun unregisterOnSharedPreferenceChangeListener(l: SharedPreferences.OnSharedPreferenceChangeListener?) {}
    }

    @Test
    fun normalizeAndPersistKvCachePrecisionMarksRuntimeReloadOnChange() {
        val prefs = FakePrefs()
        assertEquals(ModelPrefsStore.KV_PRECISION_AUTO, ModelPrefsStore.getKvCachePrecision(prefs))
        assertEquals(ModelPrefsStore.KV_PRECISION_AUTO, ModelPrefsStore.normalizeKvCachePrecision("unknown"))
        assertEquals(ModelPrefsStore.KV_PRECISION_F16, ModelPrefsStore.normalizeKvCachePrecision(" F16 "))
        assertEquals(ModelPrefsStore.KV_PRECISION_Q8_0, ModelPrefsStore.normalizeKvCachePrecision("Q8_0"))
        assertEquals(ModelPrefsStore.KV_PRECISION_TQ4_0, ModelPrefsStore.normalizeKvCachePrecision("tq4_0"))

        // Re-selecting current default does not trigger reload.
        ModelPrefsStore.setKvCachePrecision(prefs, ModelPrefsStore.KV_PRECISION_AUTO)
        assertFalse(ModelPrefsStore.consumeRuntimeReloadPending(prefs))

        // Changing to TQ4_0 marks reload pending.
        ModelPrefsStore.setKvCachePrecision(prefs, ModelPrefsStore.KV_PRECISION_TQ4_0)
        assertEquals(ModelPrefsStore.KV_PRECISION_TQ4_0, ModelPrefsStore.getKvCachePrecision(prefs))
        assertTrue(ModelPrefsStore.consumeRuntimeReloadPending(prefs))
        assertFalse(ModelPrefsStore.consumeRuntimeReloadPending(prefs))
    }

    @Test
    fun syncKvCachePrecisionPrefFileWritesExplicitModesAndDeletesOnAuto() {
        val tmpDir = Files.createTempDirectory("kv-pref-test").toFile()
        try {
            val prefFile = File(tmpDir, ModelPrefsStore.KV_CACHE_PREF_FILE)
            ModelPrefsStore.syncKvCachePrecisionPrefFile(tmpDir, ModelPrefsStore.KV_PRECISION_TQ4_0)
            assertTrue(prefFile.isFile)
            assertEquals("tq4_0", prefFile.readText(Charsets.UTF_8))

            ModelPrefsStore.syncKvCachePrecisionPrefFile(tmpDir, ModelPrefsStore.KV_PRECISION_Q8_0)
            assertEquals("q8_0", prefFile.readText(Charsets.UTF_8))

            ModelPrefsStore.syncKvCachePrecisionPrefFile(tmpDir, ModelPrefsStore.KV_PRECISION_F16)
            assertEquals("f16", prefFile.readText(Charsets.UTF_8))

            ModelPrefsStore.syncKvCachePrecisionPrefFile(tmpDir, ModelPrefsStore.KV_PRECISION_AUTO)
            assertFalse("Auto mode must remove kv_cache_type.pref", prefFile.exists())
        } finally {
            tmpDir.deleteRecursively()
        }
    }
}
