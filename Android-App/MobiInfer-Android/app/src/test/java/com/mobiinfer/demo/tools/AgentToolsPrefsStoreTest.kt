package com.mobiinfer.demo.tools

import android.content.SharedPreferences
import com.mobiinfer.demo.ChatModelSessionCoordinator
import com.mobiinfer.demo.WebSearchSettingsSelection
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import javax.xml.parsers.DocumentBuilderFactory

class AgentToolsPrefsStoreTest {

    private class FakeSharedPreferences : SharedPreferences {
        private val map = LinkedHashMap<String, Any?>()
        var writes = 0
            private set

        override fun getAll(): MutableMap<String, *> = LinkedHashMap(map)
        override fun getString(key: String?, defValue: String?): String? =
            (map[key] as? String) ?: defValue
        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? =
            @Suppress("UNCHECKED_CAST") ((map[key] as? MutableSet<String>) ?: defValues)
        override fun getInt(key: String?, defValue: Int): Int = (map[key] as? Int) ?: defValue
        override fun getLong(key: String?, defValue: Long): Long = (map[key] as? Long) ?: defValue
        override fun getFloat(key: String?, defValue: Float): Float = (map[key] as? Float) ?: defValue
        override fun getBoolean(key: String?, defValue: Boolean): Boolean =
            (map[key] as? Boolean) ?: defValue
        override fun contains(key: String?): Boolean = map.containsKey(key)
        override fun edit(): SharedPreferences.Editor = EditorImpl()
        override fun registerOnSharedPreferenceChangeListener(
            listener: SharedPreferences.OnSharedPreferenceChangeListener?,
        ) = Unit
        override fun unregisterOnSharedPreferenceChangeListener(
            listener: SharedPreferences.OnSharedPreferenceChangeListener?,
        ) = Unit

        private inner class EditorImpl : SharedPreferences.Editor {
            private val pending = LinkedHashMap<String, Any?>()
            private val removals = HashSet<String>()
            private var clearAll = false

            override fun putString(key: String?, value: String?): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = value
            }
            override fun putStringSet(
                key: String?,
                values: MutableSet<String>?,
            ): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = values
            }
            override fun putInt(key: String?, value: Int): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = value
            }
            override fun putLong(key: String?, value: Long): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = value
            }
            override fun putFloat(key: String?, value: Float): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = value
            }
            override fun putBoolean(key: String?, value: Boolean): SharedPreferences.Editor = apply {
                if (key != null) pending[key] = value
            }
            override fun remove(key: String?): SharedPreferences.Editor = apply {
                if (key != null) removals.add(key)
            }
            override fun clear(): SharedPreferences.Editor = apply { clearAll = true }
            override fun commit(): Boolean {
                apply()
                return true
            }
            override fun apply() {
                writes++
                if (clearAll) map.clear()
                for (k in removals) map.remove(k)
                map.putAll(pending)
            }
        }
    }

    @Test
    fun defaultsAreStrictlyOff() {
        val prefs = FakeSharedPreferences()
        val cfg = AgentToolsPrefsStore.load(prefs)

        assertFalse(cfg.webFetchEnabled)
        assertFalse(cfg.webSearchEnabled)
        assertEquals(WebSearchProviderType.PARALLEL, cfg.webSearchProvider)
        assertEquals(WebSearchProviderType.PARALLEL.defaultEndpointUrl, cfg.webSearchEndpoint)
        assertEquals("", cfg.webSearchApiKey)
        assertEquals(CustomJsonHttpMethod.GET, cfg.webSearchCustomMethod)
        assertTrue(cfg.mcpServers.isEmpty())
        assertFalse(cfg.hasAnyEnabledTool)
        assertEquals(0, cfg.enabledFeatureCount)
        assertEquals("", cfg.capabilityFingerprint())
    }

    @Test
    fun webSearchToggleMarksAppliedPromptStaleInBothDirections() {
        val prefs = FakeSharedPreferences()
        val disabled = AgentToolsPrefsStore.load(prefs).capabilityFingerprint()
        AgentToolsPrefsStore.setWebSearchEnabled(prefs, true)
        val enabled = AgentToolsPrefsStore.load(prefs).capabilityFingerprint()
        AgentToolsPrefsStore.setWebSearchEnabled(prefs, false)
        val disabledAgain = AgentToolsPrefsStore.load(prefs).capabilityFingerprint()

        assertEquals(disabled, disabledAgain)
        for ((applied, current) in listOf(disabled to enabled, enabled to disabledAgain)) {
            assertEquals(
                ChatModelSessionCoordinator.ToolPromptReloadReason.AGENT_TOOLS,
                ChatModelSessionCoordinator.resolveToolPromptReloadReason(
                    includeToolPromptCheck = true,
                    appliedImageTool = false,
                    currentImageTool = false,
                    appliedAgentFingerprint = applied,
                    currentAgentFingerprint = current,
                ),
            )
        }
    }

    @Test
    fun freeAndDeepSeekProviderTypesParseAndExposeKeyRequirements() {
        assertEquals(WebSearchProviderType.PARALLEL, AgentToolsPrefsStore.parseProviderType(null))
        assertEquals(WebSearchProviderType.PARALLEL, AgentToolsPrefsStore.parseProviderType(""))
        assertEquals(WebSearchProviderType.PARALLEL, AgentToolsPrefsStore.parseProviderType("unknown-provider"))
        assertEquals(WebSearchProviderType.EXA, AgentToolsPrefsStore.parseProviderType("exa"))
        assertEquals(WebSearchProviderType.PARALLEL, AgentToolsPrefsStore.parseProviderType("parallel"))
        assertEquals(WebSearchProviderType.TINYFISH, AgentToolsPrefsStore.parseProviderType("tinyfish"))
        assertEquals(WebSearchProviderType.DEEPSEEK, AgentToolsPrefsStore.parseProviderType("deepseek"))
        assertEquals(WebSearchProviderType.DEEPSEEK, AgentToolsPrefsStore.parseProviderType("DEEPSEEK_WEBSEARCH"))

        assertEquals("https://mcp.exa.ai/mcp", WebSearchProviderType.EXA.defaultEndpointUrl)
        assertEquals("https://search.parallel.ai/mcp", WebSearchProviderType.PARALLEL.defaultEndpointUrl)
        assertEquals("https://agent.tinyfish.ai/mcp", WebSearchProviderType.TINYFISH.defaultEndpointUrl)
        assertEquals("https://api.deepseek.com/v1/tools/search", WebSearchProviderType.DEEPSEEK.defaultEndpointUrl)

        assertFalse(WebSearchProviderType.EXA.requiresApiKey)
        assertFalse(WebSearchProviderType.PARALLEL.requiresApiKey)
        assertFalse(WebSearchProviderType.TINYFISH.requiresApiKey)
        assertTrue(WebSearchProviderType.DEEPSEEK.requiresApiKey)
        assertTrue(WebSearchProviderType.BRAVE.requiresApiKey)
        assertTrue(WebSearchProviderType.TAVILY.requiresApiKey)

        assertFalse(WebSearchProviderType.EXA.supportsApiKey)
        assertFalse(WebSearchProviderType.PARALLEL.supportsApiKey)
        assertFalse(WebSearchProviderType.TINYFISH.supportsApiKey)
        assertTrue(WebSearchProviderType.DEEPSEEK.supportsApiKey)
    }

    @Test
    fun roundTripPersistencePreservesAllFields() {
        val prefs = FakeSharedPreferences()
        val server1 = StoredMcpServer(
            id = "mcp_docs",
            name = "Docs Server",
            url = "https://mcp.example.com/v1",
            enabled = true,
            allowLoopback = false,
            allowWriteTools = false,
            bearerToken = "super-secret-bearer-token-123",
            customHeaders = mapOf("X-Custom" to "secret-hdr-value"),
        )
        val server2 = StoredMcpServer(
            id = "mcp_local",
            name = "Local Notes",
            url = "http://127.0.0.1:9123/mcp",
            enabled = false,
            allowLoopback = true,
            allowWriteTools = true,
            bearerToken = "",
        )
        val original = AgentToolsConfig(
            webFetchEnabled = true,
            webSearchEnabled = true,
            webSearchProvider = WebSearchProviderType.CUSTOM_JSON,
            webSearchEndpoint = "https://search.example.org/api",
            webSearchApiKey = "test-search-key-999",
            webSearchCustomMethod = CustomJsonHttpMethod.POST,
            mcpServers = listOf(server1, server2),
        )

        AgentToolsPrefsStore.save(prefs, original)
        val loaded = AgentToolsPrefsStore.load(prefs)

        assertEquals(original, loaded)
        assertTrue(loaded.hasAnyEnabledTool)
        assertEquals(3, loaded.enabledFeatureCount) // webFetch + webSearch + 1 enabled MCP server
        assertEquals(1, loaded.enabledMcpServers.size)
        assertEquals("mcp_docs", loaded.enabledMcpServers.single().id)
    }

    private fun legacySearch(provider: String?): FakeSharedPreferences = FakeSharedPreferences().also { prefs ->
        prefs.edit()
            .putString(AgentToolsPrefsStore.KEY_WEB_SEARCH_PROVIDER, provider)
            .putString(AgentToolsPrefsStore.KEY_WEB_SEARCH_ENDPOINT, " https://old.example/search ")
            .putString(AgentToolsPrefsStore.KEY_WEB_SEARCH_API_KEY, " old-fixture ")
            .putString(AgentToolsPrefsStore.KEY_WEB_SEARCH_CUSTOM_METHOD, "post")
            .apply()
    }

    @Test
    fun legacySettingsMigrateOnceToTheirOriginalProviderEvenWhenPreviewingAnother() {
        val prefs = legacySearch("DEEPSEEK_WEBSEARCH")
        val preview = AgentToolsPrefsStore.loadWebSearchSettings(prefs, WebSearchProviderType.KEENABLE)
        assertEquals(WebSearchProviderConfig(WebSearchProviderType.KEENABLE), preview)
        val selected = AgentToolsPrefsStore.load(prefs).toWebSearchProviderConfig()
        assertEquals(WebSearchProviderType.DEEPSEEK, selected.type)
        assertEquals("https://old.example/search", selected.endpointUrl)
        assertEquals("old-fixture", selected.apiKey)
        assertEquals(CustomJsonHttpMethod.GET, selected.customHttpMethod)
        assertFalse(prefs.contains(AgentToolsPrefsStore.KEY_WEB_SEARCH_ENDPOINT))
        assertFalse(prefs.contains(AgentToolsPrefsStore.KEY_WEB_SEARCH_API_KEY))
        assertFalse(prefs.contains(AgentToolsPrefsStore.KEY_WEB_SEARCH_CUSTOM_METHOD))
        assertEquals(2, prefs.writes)
    }

    @Test
    fun saveAndUpdatePreserveTheLegacyOwnerInOneWriteBeforeChangingProviders() {
        for (fullSave in listOf(false, true)) {
            val prefs = legacySearch("custom")
            val target = AgentToolsConfig(
                webSearchProvider = WebSearchProviderType.KEENABLE,
                webSearchApiKey = "keenable-fixture",
            )
            if (fullSave) {
                AgentToolsPrefsStore.save(prefs, target)
            } else {
                AgentToolsPrefsStore.updateWebSearchSettings(prefs, target.webSearchProvider, "", target.webSearchApiKey)
            }
            assertEquals(2, prefs.writes)
            assertEquals(target, AgentToolsPrefsStore.load(prefs))
            val old = AgentToolsPrefsStore.loadWebSearchSettings(prefs, WebSearchProviderType.CUSTOM_JSON)
            assertEquals("old-fixture", old.apiKey)
            assertEquals("https://old.example/search", old.endpointUrl)
            assertEquals(CustomJsonHttpMethod.POST, old.customHttpMethod)
            assertEquals(2, prefs.writes)
        }
    }

    @Test
    fun unknownLegacyOwnersCannotRedirectTheDefaultProvider() {
        for (owner in listOf(null, "", "not-a-provider")) {
            val prefs = legacySearch(owner)
            assertEquals(AgentToolsConfig(), AgentToolsPrefsStore.load(prefs))
            assertFalse(prefs.contains(AgentToolsPrefsStore.KEY_WEB_SEARCH_API_KEY))
        }
    }

    @Test
    fun keylessProvidersDiscardHiddenKeysOnMigrationSaveAndRequestConstruction() {
        for (type in WebSearchProviderType.entries.filterNot { it.supportsApiKey }) {
            val prefs = legacySearch(type.wireName)
            val migrated = AgentToolsPrefsStore.load(prefs)
            assertEquals("", migrated.webSearchApiKey)
            val hidden = migrated.copy(webSearchApiKey = "hidden-fixture", webSearchCustomMethod = CustomJsonHttpMethod.POST)
            assertNull(hidden.toWebSearchProviderConfig().apiKey)
            AgentToolsPrefsStore.save(prefs, hidden)
            assertEquals(migrated, AgentToolsPrefsStore.load(prefs))
            assertFalse(prefs.all.keys.any { it.startsWith(AgentToolsPrefsStore.KEY_WEB_SEARCH_API_KEY) })
            val invalidHeader = "hidden\r\nfixture"
            val request = WebSearchProvider.fromConfig(
                WebSearchProviderConfig(type, apiKey = invalidHeader),
            ).buildRequest("hello", 2)
            assertFalse(request.headers.values.any { it.contains("hidden") })
        }
    }

    @Test
    fun switchingProvidersKeepsSavedProfilesIsolatedAndOnlyKeylessSwitchesTakeEffectImmediately() {
        val prefs = FakeSharedPreferences()
        val keyed = WebSearchProviderType.KEENABLE
        val custom = WebSearchProviderType.CUSTOM_JSON
        val free = WebSearchProviderType.PARALLEL
        AgentToolsPrefsStore.updateWebSearchSettings(prefs, free, "https://free.example/mcp", "")
        AgentToolsPrefsStore.updateWebSearchSettings(prefs, custom, "https://custom.example/search", "custom-fixture", CustomJsonHttpMethod.POST)
        fun active() = AgentToolsPrefsStore.load(prefs).toWebSearchProviderConfig()

        val selection = WebSearchSettingsSelection()
        val customProfile = active()
        assertEquals(customProfile, selection.refresh(customProfile))
        assertEquals(CustomJsonHttpMethod.POST, selection.method)
        assertEquals(WebSearchProviderConfig(keyed), selection.select(prefs, keyed))
        assertEquals(CustomJsonHttpMethod.GET, selection.method)
        assertEquals(customProfile, active())
        // An unrelated refresh or selecting the same entry must not rebind either field.
        assertNull(selection.refresh(active()))
        assertNull(selection.select(prefs, keyed))
        assertEquals(keyed, selection.provider)

        AgentToolsPrefsStore.updateWebSearchSettings(prefs, keyed, "", "keenable-fixture")
        val keyedProfile = active()
        assertEquals(keyedProfile, selection.refresh(keyedProfile, afterSave = true))
        val freeProfile = requireNotNull(selection.select(prefs, free))
        assertEquals("https://free.example/mcp", freeProfile.endpointUrl)
        assertNull(freeProfile.apiKey)
        assertEquals(freeProfile, active())
        assertEquals(customProfile, selection.select(prefs, custom))
        selection.method = CustomJsonHttpMethod.GET
        assertNull(selection.select(prefs, custom))
        assertNull(selection.refresh(active()))
        assertEquals(CustomJsonHttpMethod.GET, selection.method)
        assertEquals(keyedProfile, selection.select(prefs, keyed))
        assertEquals(freeProfile, active())
        assertEquals(customProfile, selection.select(prefs, custom))
        assertEquals(CustomJsonHttpMethod.POST, selection.method)
        // A recreated form starts from one complete persisted profile.
        assertEquals(freeProfile, WebSearchSettingsSelection().refresh(active()))
        val request = WebSearchProvider.fromConfig(keyedProfile).buildRequest("query", 3)
        assertEquals(keyed.defaultEndpointUrl, request.url)
        assertEquals("keenable-fixture", request.headers["X-API-Key"])
        assertNull(request.headers["Authorization"])
    }

    @Test
    fun keyedProvidersRestoreOnlyTheirOwnEndpointAndAuthorizationHeader() {
        val prefs = FakeSharedPreferences()
        val keenable = WebSearchProviderType.KEENABLE
        val tavily = WebSearchProviderType.TAVILY
        AgentToolsPrefsStore.updateWebSearchSettings(prefs, keenable, "https://first.example/search", "first-fixture")
        AgentToolsPrefsStore.updateWebSearchSettings(prefs, tavily, "https://second.example/search", "second-fixture")
        val selection = WebSearchSettingsSelection()
        selection.refresh(AgentToolsPrefsStore.load(prefs).toWebSearchProviderConfig())
        val first = WebSearchProvider.fromConfig(requireNotNull(selection.select(prefs, keenable))).buildRequest("q", 2)
        val second = WebSearchProvider.fromConfig(requireNotNull(selection.select(prefs, tavily))).buildRequest("q", 2)
        assertEquals("https://first.example/search", first.url)
        assertEquals("first-fixture", first.headers["X-API-Key"])
        assertNull(first.headers["Authorization"])
        assertEquals("https://second.example/search", second.url)
        assertEquals("Bearer second-fixture", second.headers["Authorization"])
        assertNull(second.headers["X-API-Key"])
        assertEquals(2, prefs.writes)
    }

    @Test
    fun searchFieldsCannotRestoreStaleEditsUnderAnotherProviderAfterRotation() {
        val file = listOf(File("src/main"), File("app/src/main"))
            .map { File(it, "res/layout/settings_agent_tools.xml") }.first { it.isFile }
        val elements = DocumentBuilderFactory.newInstance().newDocumentBuilder().parse(file).getElementsByTagName("*")
        val byId = (0 until elements.length).map { elements.item(it) as org.w3c.dom.Element }
            .associateBy { it.getAttribute("android:id") }
        for (field in listOf("et_agent_search_endpoint", "et_agent_search_api_key", "layout_agent_search_api_key")) {
            assertEquals(field, "false", byId.getValue("@+id/$field").getAttribute("android:saveEnabled"))
        }
    }

    @Test
    fun clearingAnOptionalKeyDoesNotResurrectItOrClearAnotherProvider() {
        val prefs = FakeSharedPreferences()
        val first = WebSearchProviderType.SEARXNG
        val other = WebSearchProviderType.BRAVE
        AgentToolsPrefsStore.updateWebSearchSettings(prefs, first, "https://first.example", "one")
        AgentToolsPrefsStore.updateWebSearchSettings(prefs, other, "", "two")
        AgentToolsPrefsStore.updateWebSearchSettings(prefs, first, "https://first.example", "  ")
        // A stale unscoped key must not override a saved profile with a cleared key.
        prefs.edit().putString(AgentToolsPrefsStore.KEY_WEB_SEARCH_API_KEY, "stale").apply()
        assertNull(AgentToolsPrefsStore.load(prefs).toWebSearchProviderConfig().apiKey)
        assertFalse(prefs.all.values.contains("one"))
        assertFalse(prefs.all.values.contains("stale"))
        assertEquals("two", AgentToolsPrefsStore.loadWebSearchSettings(prefs, other).apiKey)
    }

    @Test
    fun secretsNeverLeakInToStringRedactedUrlOrFingerprint() {
        val secretApiKey = "dummy-search-key-XYZ"
        val secretBearer = "bearer-top-secret-token-ABC"
        val secretHeaderVal = "hdr-secret-987654"
        val secretQueryToken = "querytoken_do_not_leak"

        val server = StoredMcpServer(
            id = "s1",
            name = "Private MCP",
            url = "https://mcp.example.com/endpoint?token=$secretQueryToken",
            enabled = true,
            bearerToken = secretBearer,
            customHeaders = mapOf("X-Api-Key" to secretHeaderVal),
        )
        val cfg = AgentToolsConfig(
            webFetchEnabled = true,
            webSearchEnabled = true,
            webSearchProvider = WebSearchProviderType.TAVILY,
            webSearchEndpoint = "https://api.tavily.com/search?secret=$secretQueryToken",
            webSearchApiKey = secretApiKey,
            mcpServers = listOf(server),
        )

        val dumps = listOf(
            cfg.toString(),
            server.toString(),
            server.redactedUrl(),
            cfg.capabilityFingerprint(listOf("mcp__private_mcp__list")),
            cfg.toWebSearchProviderConfig().toString(),
            server.toMcpServerConfig().toString(),
        )

        for (dump in dumps) {
            assertFalse("API key leaked in: $dump", dump.contains(secretApiKey))
            assertFalse("Bearer token leaked in: $dump", dump.contains(secretBearer))
            assertFalse("Custom header leaked in: $dump", dump.contains(secretHeaderVal))
            assertFalse("Query token leaked in: $dump", dump.contains(secretQueryToken))
        }
    }

    @Test
    fun malformedMcpServersJsonFailsSafeWithoutThrowing() {
        val malformedInputs = listOf(
            null,
            "",
            "   ",
            "{not valid json",
            """{"id":"obj-instead-of-array"}""",
            "12345",
            """[null, "str", {"name":"missing-id-and-url"}, {"id":"only-id"}]""",
        )
        for (raw in malformedInputs) {
            val parsed = AgentToolsPrefsStore.parseMcpServersJson(raw)
            assertTrue("Expected empty list for malformed input: $raw", parsed.isEmpty())
        }

        // Mixed valid + invalid + duplicate IDs: keeps first valid entry per ID safely.
        val mixed = """[
            {"id":"s1","name":"First","url":"https://a.example.com/mcp","enabled":true},
            {"id":"s1","name":"Dup","url":"https://dup.example.com/mcp","enabled":true},
            {"id":"","url":"https://empty-id.example.com/mcp"},
            {"id":"s2","name":"Second","url":"https://b.example.com/mcp","bearer":"tok","allowWriteTools":true}
        ]"""
        val parsedMixed = AgentToolsPrefsStore.parseMcpServersJson(mixed)
        assertEquals(2, parsedMixed.size)
        assertEquals("First", parsedMixed[0].name)
        assertEquals("Second", parsedMixed[1].name)
        assertEquals("tok", parsedMixed[1].bearerToken)
        assertTrue(parsedMixed[1].allowWriteTools)
    }

    @Test
    fun mcpServerListIsCappedAtMaxServers() {
        val many = (1..50).map { i ->
            StoredMcpServer(id = "srv_$i", name = "Server $i", url = "https://s$i.example.com/mcp")
        }
        val json = AgentToolsPrefsStore.serializeMcpServersJson(many)
        val parsed = AgentToolsPrefsStore.parseMcpServersJson(json)
        assertEquals(AgentToolsPrefsStore.MAX_MCP_SERVERS, parsed.size)
    }

    @Test
    fun urlValidationEnforcesHttpsLoopbackAndBlockedPorts() {
        assertEquals(
            AgentToolsPrefsStore.UrlValidationResult.Invalid(AgentToolsPrefsStore.UrlValidationError.EMPTY),
            AgentToolsPrefsStore.validateMcpServerUrl("", allowLoopback = false),
        )
        assertEquals(
            AgentToolsPrefsStore.UrlValidationResult.Invalid(AgentToolsPrefsStore.UrlValidationError.EMBEDDED_CREDENTIALS),
            AgentToolsPrefsStore.validateMcpServerUrl("https://user:pass@example.com/mcp", allowLoopback = false),
        )
        assertEquals(
            AgentToolsPrefsStore.UrlValidationResult.Invalid(AgentToolsPrefsStore.UrlValidationError.HTTPS_REQUIRED),
            AgentToolsPrefsStore.validateMcpServerUrl("http://example.com/mcp", allowLoopback = false),
        )
        assertEquals(
            AgentToolsPrefsStore.UrlValidationResult.Invalid(AgentToolsPrefsStore.UrlValidationError.LOOPBACK_NOT_ALLOWED),
            AgentToolsPrefsStore.validateMcpServerUrl("https://127.0.0.1/mcp", allowLoopback = false),
        )
        assertEquals(
            AgentToolsPrefsStore.UrlValidationResult.Invalid(AgentToolsPrefsStore.UrlValidationError.UNSAFE_PORT),
            AgentToolsPrefsStore.validateMcpServerUrl("https://example.com:8443/mcp", allowLoopback = false),
        )
        assertTrue(
            AgentToolsPrefsStore.validateMcpServerUrl("https://mcp.example.com/v1", allowLoopback = false)
                is AgentToolsPrefsStore.UrlValidationResult.Valid,
        )

        // Loopback mode allows localhost/127.0.0.1/::1 only and blocks 8080/8081 + dynamic ports.
        assertEquals(
            AgentToolsPrefsStore.UrlValidationResult.Invalid(AgentToolsPrefsStore.UrlValidationError.LOOPBACK_REQUIRED),
            AgentToolsPrefsStore.validateMcpServerUrl("https://mcp.example.com/v1", allowLoopback = true),
        )
        assertEquals(
            AgentToolsPrefsStore.UrlValidationResult.Invalid(AgentToolsPrefsStore.UrlValidationError.BLOCKED_LOCAL_PORT),
            AgentToolsPrefsStore.validateMcpServerUrl("http://127.0.0.1:8080/mcp", allowLoopback = true),
        )
        assertEquals(
            AgentToolsPrefsStore.UrlValidationResult.Invalid(AgentToolsPrefsStore.UrlValidationError.BLOCKED_LOCAL_PORT),
            AgentToolsPrefsStore.validateMcpServerUrl("http://127.0.0.1:8081/mcp", allowLoopback = true),
        )
        assertEquals(
            AgentToolsPrefsStore.UrlValidationResult.Invalid(AgentToolsPrefsStore.UrlValidationError.BLOCKED_LOCAL_PORT),
            AgentToolsPrefsStore.validateMcpServerUrl(
                "http://127.0.0.1:19421/mcp",
                allowLoopback = true,
                extraBlockedLocalPorts = setOf(19421),
            ),
        )
        assertTrue(
            AgentToolsPrefsStore.validateMcpServerUrl("http://127.0.0.1:9000/mcp", allowLoopback = true)
                is AgentToolsPrefsStore.UrlValidationResult.Valid,
        )
        // Cleartext HTTP on ::1 is blocked by network_security_config.xml; HTTPS on ::1 is allowed.
        assertEquals(
            AgentToolsPrefsStore.UrlValidationResult.Invalid(AgentToolsPrefsStore.UrlValidationError.HTTPS_REQUIRED),
            AgentToolsPrefsStore.validateMcpServerUrl("http://[::1]:9000/mcp", allowLoopback = true),
        )
        assertTrue(
            AgentToolsPrefsStore.validateMcpServerUrl("https://[::1]:9000/mcp", allowLoopback = true)
                is AgentToolsPrefsStore.UrlValidationResult.Valid,
        )
    }

    @Test
    fun stringsToolsXmlMatchesAllFourLocalesWithoutCjkLeaks() {
        val mainDir = listOf(File("src/main"), File("app/src/main"))
            .firstOrNull { File(it, "res/values/strings_tools.xml").isFile }
            ?: error("Unable to locate res/values/strings_tools.xml")
        val resDir = File(mainDir, "res")
        val locales = listOf(
            "values/strings_tools.xml",
            "values-zh/strings_tools.xml",
            "values-b+zh+Hant/strings_tools.xml",
            "values-de/strings_tools.xml",
        )
        val cjkRegex = Regex("[\u4E00-\u9FFF]")
        val fmtRegex = Regex("%%|%(?:(\\d+)\\$)?[-#+0,(]*\\d*(?:\\.\\d+)?([sdxXfFeEgGcbo])")

        fun parse(file: File): Pair<LinkedHashMap<String, String>, List<String>> {
            val doc = DocumentBuilderFactory.newInstance().newDocumentBuilder().parse(file)
            val nodes = doc.getElementsByTagName("string")
            val map = LinkedHashMap<String, String>()
            val dups = mutableListOf<String>()
            for (i in 0 until nodes.length) {
                val el = nodes.item(i) as org.w3c.dom.Element
                val name = el.getAttribute("name")
                if (map.containsKey(name)) dups += name
                map[name] = el.textContent ?: ""
            }
            return map to dups
        }

        val parsed = LinkedHashMap<String, LinkedHashMap<String, String>>()
        for (rel in locales) {
            val f = File(resDir, rel)
            assertTrue("Missing $rel", f.isFile)
            val (map, dups) = parse(f)
            assertEquals("Duplicate keys in $rel", emptyList<String>(), dups)
            parsed[rel] = map
        }

        val base = parsed.getValue("values/strings_tools.xml")
        assertTrue("Expected strings_tools.xml to define keys", base.isNotEmpty())
        for ((rel, map) in parsed) {
            assertEquals("$rel missing keys", emptySet<String>(), base.keys - map.keys)
            assertEquals("$rel extra keys", emptySet<String>(), map.keys - base.keys)
        }

        for (rel in listOf("values/strings_tools.xml", "values-de/strings_tools.xml")) {
            val leaks = parsed.getValue(rel).entries.filter { cjkRegex.containsMatchIn(it.value) }
            assertEquals("CJK leak in $rel", emptyList<Map.Entry<String, String>>(), leaks)
        }

        for ((key, enVal) in base) {
            val enSpecs = fmtRegex.findAll(enVal).filter { it.value != "%%" }.map { it.value }.toSet()
            for (rel in locales.drop(1)) {
                val locVal = parsed.getValue(rel).getValue(key)
                val locSpecs = fmtRegex.findAll(locVal).filter { it.value != "%%" }.map { it.value }.toSet()
                assertEquals("Format spec mismatch for $key in $rel", enSpecs, locSpecs)
            }
        }
    }
}
