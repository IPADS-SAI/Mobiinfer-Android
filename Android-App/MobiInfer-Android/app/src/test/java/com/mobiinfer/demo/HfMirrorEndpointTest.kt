package com.mobiinfer.demo

import android.content.SharedPreferences
import com.mobiinfer.demo.model.ExternalMoEPackage
import com.mobiinfer.demo.model.ModelSource
import com.mobiinfer.demo.model.PackageFile
import com.mobiinfer.demo.model.singleModel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class HfMirrorEndpointTest {

    @Test
    fun defaultBlankOfficialOrInvalidMirrorPreservesOfficialBehavior() {
        val baseline = ModelDownloadMirrors.buildFileSources(
            msRepo = "org/repo",
            hfRepo = "org/repo",
            relativePath = "models/main.gguf",
            preferGlobal = false,
        )
        assertEquals(
            listOf(ModelDownloadMirrors.LABEL_MODELSCOPE, ModelDownloadMirrors.LABEL_HUGGINGFACE),
            baseline.map { it.label },
        )

        for (mirror in listOf(
            null,
            "",
            "   ",
            "https://huggingface.co",
            "https://huggingface.co/",
            "http://hf-mirror.com",
            "not-a-url",
        )) {
            assertEquals(
                baseline,
                ModelDownloadMirrors.buildFileSources(
                    msRepo = "org/repo",
                    hfRepo = "org/repo",
                    relativePath = "models/main.gguf",
                    preferGlobal = false,
                    hfMirrorUrl = mirror,
                ),
            )
            assertEquals(
                ModelDownloadMirrors.buildFileSources(
                    msRepo = "org/repo",
                    hfRepo = "org/repo",
                    relativePath = "models/main.gguf",
                    preferGlobal = true,
                ),
                ModelDownloadMirrors.buildFileSources(
                    msRepo = "org/repo",
                    hfRepo = "org/repo",
                    relativePath = "models/main.gguf",
                    preferGlobal = true,
                    hfMirrorUrl = mirror,
                ),
            )
        }
    }

    @Test
    fun presetAndCustomMirrorRewriteHfUrlsAndPrioritizeMirrorFirst() {
        val preset = ModelDownloadMirrors.buildFileSources(
            msRepo = "org/repo",
            msBranch = "master",
            hfRepo = "org/repo",
            hfBranch = "main",
            relativePath = "sub dir/file #1.gguf",
            preferGlobal = false,
            hfMirrorUrl = "https://hf-mirror.com/",
        )
        assertEquals(
            listOf(
                RemoteMirrorSource(
                    ModelDownloadMirrors.LABEL_HUGGINGFACE,
                    "https://hf-mirror.com/org/repo/resolve/main/sub%20dir/file%20%231.gguf",
                ),
                RemoteMirrorSource(
                    ModelDownloadMirrors.LABEL_MODELSCOPE,
                    "https://www.modelscope.cn/models/org/repo/resolve/master/sub%20dir/file%20%231.gguf",
                ),
            ),
            preset,
        )

        val customWithPrefix = ModelDownloadMirrors.buildFileSources(
            msRepo = null,
            hfRepo = "owner/repo name",
            hfBranch = "release/v1.0",
            relativePath = "weights.gguf",
            preferGlobal = false,
            hfMirrorUrl = "https://mirror.example.com:8443/hf-endpoint/",
        )
        assertEquals(
            listOf(
                RemoteMirrorSource(
                    ModelDownloadMirrors.LABEL_HUGGINGFACE,
                    "https://mirror.example.com:8443/hf-endpoint/owner/repo%20name/resolve/release/v1.0/weights.gguf",
                ),
            ),
            customWithPrefix,
        )
        assertTrue(preset.all { ApkMirrorSelector.isSafeHttpsUrl(it.url) })

        val source = ModelSource(msRepo = "org/sample-bundle", hfRepo = "org/sample-bundle")
        val bundle = ExternalMoEPackage(
            quant = "Q4_K_M", description = ModelDescriptionKey.V47_NPU,
            gguf = PackageFile("models/main.gguf"), source = source,
            totalBytes = 1024L, layers = 40,
        )
        val model = ModelInfo(singleModel("sample-hf-mirror-bundle", "Sample", bundle), RuntimeBackend.NPU_HEXAGON)
        val manifestSources = ModelDownloadMirrors.buildModelFileSources(
            model = model,
            relativePath = "SHA256SUMS",
            preferGlobal = false,
            hfMirrorUrl = ModelDownloadMirrors.HF_MIRROR_PRESET_URL,
        )
        assertEquals(
            "https://hf-mirror.com/org/sample-bundle/resolve/main/SHA256SUMS",
            manifestSources.first().url,
        )
        assertTrue(manifestSources.first().url != manifestSources.last().url)
    }

    @Test
    fun customMirrorBaseValidationNormalizesValidUrlsAndRejectsUnsafeOnes() {
        assertEquals("https://hf-mirror.com", ModelDownloadMirrors.normalizeCustomHfBaseUrl("  https://hf-mirror.com/// "))
        assertEquals(
            "https://mirror.example.com:8443/prefix",
            ModelDownloadMirrors.normalizeCustomHfBaseUrl("https://mirror.example.com:8443/prefix/"),
        )
        assertEquals(
            ModelDownloadMirrors.OFFICIAL_HF_BASE_URL,
            ModelDownloadMirrors.normalizeCustomHfBaseUrl("HTTPS://HuggingFace.co/"),
        )
        assertEquals("", ModelDownloadMirrors.sanitizeHfMirrorUrl("https://HUGGINGFACE.co/"))

        val invalid = listOf(
            null,
            "",
            "   ",
            "http://hf-mirror.com",
            "ftp://hf-mirror.com",
            "https://",
            "https://user:pass@hf-mirror.com",
            "https://hf-mirror.com?token=abc",
            "https://hf-mirror.com#frag",
            "https://hf-mirror.com/../escape",
            "https://hf-mirror.com/a/./b",
            "https://hf-mirror.com/%2e%2e/escape",
            "https://hf-mirror.com/.%2E/escape",
            "https://hf-mirror.com//double",
            "https://hf-mirror.com\\@evil.example",
            "https://hf-mirror.com/a b",
            "https://hf-mirror.com/\nfoo",
        )
        for (raw in invalid) {
            assertNull("Expected rejection for <$raw>", ModelDownloadMirrors.normalizeCustomHfBaseUrl(raw))
            assertEquals("", ModelDownloadMirrors.sanitizeHfMirrorUrl(raw))
        }
    }

    @Test
    fun rewriteHfUrlOriginTouchesOnlyOfficialHfUrlsWhenMirrorActive() {
        assertEquals(
            "https://hf-mirror.com/org/repo/resolve/main/a.gguf",
            ModelDownloadMirrors.rewriteHfUrlOrigin(
                "https://huggingface.co/org/repo/resolve/main/a.gguf",
                "https://hf-mirror.com/",
            ),
        )
        val msUrl = "https://www.modelscope.cn/models/org/repo/resolve/master/a.gguf"
        assertEquals(msUrl, ModelDownloadMirrors.rewriteHfUrlOrigin(msUrl, "https://hf-mirror.com"))
        val hfUrl = "https://huggingface.co/org/repo/resolve/main/a.gguf"
        assertEquals(hfUrl, ModelDownloadMirrors.rewriteHfUrlOrigin(hfUrl, null))
        assertEquals(hfUrl, ModelDownloadMirrors.rewriteHfUrlOrigin(hfUrl, "http://insecure.example"))
        assertNull(ModelDownloadMirrors.rewriteHfUrlOrigin(null, "https://hf-mirror.com"))
    }

    @Test
    fun hfMirrorPreferencesRoundTripAndFailSafeOnCorruptedValues() {
        val prefs = FakeSharedPreferences()
        assertEquals("", ModelPrefsStore.getHfMirrorUrl(prefs))

        ModelPrefsStore.setHfMirrorUrl(prefs, "https://hf-mirror.com/")
        assertEquals("https://hf-mirror.com", ModelPrefsStore.getHfMirrorUrl(prefs))
        assertEquals("https://hf-mirror.com", prefs.data[ModelPrefsStore.KEY_HF_MIRROR_URL])

        ModelPrefsStore.setHfMirrorUrl(prefs, ModelDownloadMirrors.OFFICIAL_HF_BASE_URL + "/")
        assertEquals("", ModelPrefsStore.getHfMirrorUrl(prefs))

        ModelPrefsStore.setHfMirrorUrl(prefs, "http://hf-mirror.com")
        assertEquals("", ModelPrefsStore.getHfMirrorUrl(prefs))

        // Simulate corrupted preferences edited outside ModelPrefsStore.
        prefs.data[ModelPrefsStore.KEY_HF_MIRROR_URL] = "https://attacker:secret@mirror.example/path?x=1"
        assertEquals("", ModelPrefsStore.getHfMirrorUrl(prefs))

        prefs.data[ModelPrefsStore.KEY_HF_MIRROR_URL] = "https://mirror.example/hf/"
        assertEquals("https://mirror.example/hf", ModelPrefsStore.getHfMirrorUrl(prefs))
    }

    @Test
    fun residualAdapterMirrorSourcesPreferHfMirrorWhenConfigured() {
        val defaultCn = ResidualAdapterManager.buildOrderedSources(preferGlobal = false)
        assertEquals(ModelDownloadMirrors.LABEL_MODELSCOPE, defaultCn.first().label)

        val mirroredCn = ResidualAdapterManager.buildOrderedSources(
            preferGlobal = false,
            spec = ResidualAdapterManager.QWEN4,
            hfMirrorUrl = "https://hf-mirror.com/",
        )
        assertEquals(
            listOf(ModelDownloadMirrors.LABEL_HUGGINGFACE, ModelDownloadMirrors.LABEL_MODELSCOPE),
            mirroredCn.map { it.label },
        )
        assertEquals(
            "https://hf-mirror.com/OpenUncensored/Qwen4-35B-A3B-Uncensored/resolve/main/edit.safetensors",
            mirroredCn.first().url,
        )
        assertTrue(mirroredCn.all { ApkMirrorSelector.isSafeHttpsUrl(it.url) })

        // Adapter without a Hugging Face URL stays ModelScope-only.
        val msOnly = ResidualAdapterManager.buildOrderedSources(
            preferGlobal = false,
            spec = ResidualAdapterManager.MINICPM5,
            hfMirrorUrl = "https://hf-mirror.com",
        )
        assertEquals(listOf(ModelDownloadMirrors.LABEL_MODELSCOPE), msOnly.map { it.label })
        assertFalse(mirroredCn.any { it.url.contains("http://") })
    }

    @Test
    fun mirrorPriorityDecisionOnlyTriggersForActiveMirrorUrlsAndNeverForMsOnlyModels() {
        val mirrorUrl = "https://hf-mirror.com/org/repo/resolve/main/a.gguf"
        val msUrl = "https://www.modelscope.cn/models/org/repo/resolve/master/a.gguf"

        assertTrue(ModelDownloadMirrors.shouldPrioritizeMirrorSources("https://hf-mirror.com", listOf(msUrl, mirrorUrl)))
        assertFalse(ModelDownloadMirrors.shouldPrioritizeMirrorSources("", listOf(mirrorUrl)))
        assertFalse(ModelDownloadMirrors.shouldPrioritizeMirrorSources(null, listOf(mirrorUrl)))
        assertFalse(
            ModelDownloadMirrors.shouldPrioritizeMirrorSources(
                "http://hf-mirror.com", listOf("http://hf-mirror.com/org/repo/resolve/main/a.gguf"),
            )
        )
        // ModelScope-only models have no mirror URL candidate and keep their existing source list.
        assertFalse(ModelDownloadMirrors.shouldPrioritizeMirrorSources("https://hf-mirror.com", listOf(msUrl)))
        // Lookalike hosts with the mirror name as a subdomain prefix must not match.
        assertFalse(
            ModelDownloadMirrors.shouldPrioritizeMirrorSources(
                "https://hf-mirror.com", listOf("https://hf-mirror.com.evil.example/org/repo/a.gguf"),
            )
        )

        // ModelScope-only models still return a single ModelScope source when a mirror is configured.
        val msOnly = ModelDownloadMirrors.buildFileSources(
            msRepo = "org/repo",
            hfRepo = null,
            relativePath = "a.gguf",
            preferGlobal = false,
            hfMirrorUrl = "https://hf-mirror.com",
        )
        assertEquals(listOf(ModelDownloadMirrors.LABEL_MODELSCOPE), msOnly.map { it.label })
    }

    @Test
    fun hfDirectUrlsAlsoRouteThroughConfiguredMirror() {
        val hfDirect = "https://huggingface.co/owner/direct-model/resolve/main/model.gguf"
        assertEquals(
            "https://hf-mirror.com/owner/direct-model/resolve/main/model.gguf",
            ModelDownloadMirrors.rewriteHfUrlOrigin(hfDirect, "https://hf-mirror.com/"),
        )
        assertFalse(ModelDownloadMirrors.shouldPrioritizeMirrorSources("https://hf-mirror.com", listOf(hfDirect)))
        // After rewriting to the mirror origin, the direct URL participates in mirror-first ordered failover.
        val rewritten = requireNotNull(ModelDownloadMirrors.rewriteHfUrlOrigin(hfDirect, "https://hf-mirror.com"))
        assertTrue(ModelDownloadMirrors.shouldPrioritizeMirrorSources("https://hf-mirror.com", listOf(rewritten)))
    }

    private class FakeSharedPreferences : SharedPreferences {
        val data = LinkedHashMap<String, Any?>()

        override fun getAll(): MutableMap<String, *> = LinkedHashMap(data)
        override fun getString(key: String?, defValue: String?): String? =
            if (key != null && data.containsKey(key)) data[key] as? String else defValue
        @Suppress("UNCHECKED_CAST")
        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? =
            if (key != null && data.containsKey(key)) data[key] as? MutableSet<String> else defValues
        override fun getInt(key: String?, defValue: Int): Int =
            if (key != null && data.containsKey(key)) (data[key] as? Int) ?: defValue else defValue
        override fun getLong(key: String?, defValue: Long): Long =
            if (key != null && data.containsKey(key)) (data[key] as? Long) ?: defValue else defValue
        override fun getFloat(key: String?, defValue: Float): Float =
            if (key != null && data.containsKey(key)) (data[key] as? Float) ?: defValue else defValue
        override fun getBoolean(key: String?, defValue: Boolean): Boolean =
            if (key != null && data.containsKey(key)) (data[key] as? Boolean) ?: defValue else defValue
        override fun contains(key: String?): Boolean = key != null && data.containsKey(key)
        override fun edit(): SharedPreferences.Editor = EditorImpl()
        override fun registerOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) {}
        override fun unregisterOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) {}

        private inner class EditorImpl : SharedPreferences.Editor {
            private val updates = LinkedHashMap<String, Any?>()
            private val removals = LinkedHashSet<String>()
            private var clearAll = false

            override fun putString(key: String?, value: String?): SharedPreferences.Editor = apply {
                if (key != null) {
                    if (value == null) removals += key else updates[key] = value
                }
            }
            override fun putStringSet(key: String?, values: MutableSet<String>?): SharedPreferences.Editor = apply {
                if (key != null) {
                    if (values == null) removals += key else updates[key] = LinkedHashSet(values)
                }
            }
            override fun putInt(key: String?, value: Int): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun putLong(key: String?, value: Long): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun putFloat(key: String?, value: Float): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun putBoolean(key: String?, value: Boolean): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun remove(key: String?): SharedPreferences.Editor = apply {
                if (key != null) {
                    removals += key
                    updates.remove(key)
                }
            }
            override fun clear(): SharedPreferences.Editor = apply {
                clearAll = true
                updates.clear()
                removals.clear()
            }
            override fun commit(): Boolean {
                apply()
                return true
            }
            override fun apply() {
                if (clearAll) data.clear()
                for (k in removals) data.remove(k)
                data.putAll(updates)
            }
        }
    }
}
