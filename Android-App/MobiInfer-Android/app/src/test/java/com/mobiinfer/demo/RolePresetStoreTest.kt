package com.mobiinfer.demo

import android.content.SharedPreferences
import com.mobiinfer.demo.imagegen.ImageTool
import com.mobiinfer.demo.imagegen.SystemPrompts
import com.mobiinfer.demo.tools.AgentToolsProtocol
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import javax.xml.parsers.DocumentBuilderFactory

class RolePresetStoreTest {

    private class FakeSharedPreferences : SharedPreferences {
        private val map = LinkedHashMap<String, Any?>()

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
                if (clearAll) map.clear()
                for (k in removals) map.remove(k)
                map.putAll(pending)
            }
        }
    }

    @Test
    fun builtInLineupHasFiveCuratedPersonas() {
        val expectedIds = listOf(
            RolePresetStore.PRESET_WHALE_GIRL_ID,
            RolePresetStore.PRESET_CATGIRL_COMPANION_ID,
            RolePresetStore.PRESET_SHARP_FRIEND_ID,
            RolePresetStore.PRESET_WARM_LISTENER_ID,
            RolePresetStore.PRESET_WRITING_EDITOR_ID,
        )

        val presets = RolePresetStore.builtInPresets()
        assertEquals(expectedIds, presets.map { it.id })
        assertFalse(presets.any { it.id == "default" || it.id == "coding_partner" })
        for (preset in presets) {
            assertTrue("Expected builtIn=true for ${preset.id}", preset.builtIn)
            assertTrue("Blank name for ${preset.id}", preset.name.isNotBlank())
            assertTrue("Blank tagline for ${preset.id}", preset.tagline.isNotBlank())
            assertTrue("Blank systemPrompt for ${preset.id}", preset.systemPrompt.isNotBlank())
            assertTrue("Blank greeting for ${preset.id}", preset.greeting.isNotBlank())
        }
    }

    @Test
    fun defaultsToNoActiveRoleAndSupportsToggleAndClear() {
        val prefs = FakeSharedPreferences()
        assertNull(RolePresetStore.getActiveRoleId(prefs))
        assertNull(RolePresetStore.getActiveRole(prefs))

        // Activating a built-in role succeeds.
        val activated = RolePresetStore.toggleActiveRole(prefs, RolePresetStore.PRESET_WHALE_GIRL_ID)
        assertNotNull(activated)
        assertEquals(RolePresetStore.PRESET_WHALE_GIRL_ID, activated?.id)
        assertEquals(RolePresetStore.PRESET_WHALE_GIRL_ID, RolePresetStore.getActiveRole(prefs)?.id)

        // Tapping the already-active role toggles it OFF back to standard/no-role mode.
        val toggledOff = RolePresetStore.toggleActiveRole(prefs, RolePresetStore.PRESET_WHALE_GIRL_ID)
        assertNull(toggledOff)
        assertNull(RolePresetStore.getActiveRoleId(prefs))
        assertNull(RolePresetStore.getActiveRole(prefs))

        // Switching directly between roles works, and explicit clear returns null.
        val catgirl = RolePresetStore.setActiveRole(prefs, RolePresetStore.PRESET_CATGIRL_COMPANION_ID)
        assertEquals(RolePresetStore.PRESET_CATGIRL_COMPANION_ID, catgirl?.id)
        val cleared = RolePresetStore.setActiveRole(prefs, null)
        assertNull(cleared)
        assertNull(RolePresetStore.getActiveRole(prefs))

        // Unknown / stale role ID falls back cleanly to null.
        assertNull(RolePresetStore.setActiveRole(prefs, "does_not_exist"))
        assertNull(RolePresetStore.getActiveRole(prefs))
    }

    @Test
    fun customRoleCrudPersistsUpdatesAndResetsActiveOnDelete() {
        val prefs = FakeSharedPreferences()
        val createResult = RolePresetStore.saveCustomRole(
            prefs,
            RolePreset(
                id = "",
                name = "  Story Coach  ",
                tagline = "Helps outline fiction plots",
                systemPrompt = "You are a concise fiction editor.\r\nKeep feedback actionable.",
                greeting = "Share your premise!",
            ),
            nowMs = 1_700_000_000_000L,
        )
        assertTrue(createResult is RolePresetStore.SaveResult.Success)
        val created = (createResult as RolePresetStore.SaveResult.Success).saved
        assertTrue(created.id.startsWith("custom_"))
        assertEquals("Story Coach", created.name)
        assertEquals("You are a concise fiction editor.\nKeep feedback actionable.", created.systemPrompt)
        assertFalse(created.builtIn)

        val all = RolePresetStore.loadAll(prefs)
        assertEquals(6, all.size)
        assertTrue(all.any { it.id == created.id })

        // Activate custom role, then update it in place.
        assertEquals(created.id, RolePresetStore.setActiveRole(prefs, created.id)?.id)
        val updatedResult = RolePresetStore.saveCustomRole(
            prefs,
            created.copy(name = "Story Coach v2", systemPrompt = "Updated prompt"),
            nowMs = 1_700_000_005_000L,
        )
        assertTrue(updatedResult is RolePresetStore.SaveResult.Success)
        val updated = (updatedResult as RolePresetStore.SaveResult.Success).saved
        assertEquals(created.id, updated.id)
        assertEquals("Story Coach v2", RolePresetStore.getActiveRole(prefs)?.name)
        assertEquals(1, RolePresetStore.loadCustomRoles(prefs).size)

        // Add a second custom role and delete it; active role stays on the first.
        val second = (RolePresetStore.saveCustomRole(
            prefs,
            RolePreset(id = "", name = "Temp", tagline = "", systemPrompt = "Temp prompt"),
        ) as RolePresetStore.SaveResult.Success).saved
        assertTrue(RolePresetStore.deleteCustomRole(prefs, second.id))
        assertEquals(created.id, RolePresetStore.getActiveRole(prefs)?.id)

        // Deleting the currently active custom role automatically resets active role to null.
        assertTrue(RolePresetStore.deleteCustomRole(prefs, created.id))
        assertNull(RolePresetStore.getActiveRoleId(prefs))
        assertNull(RolePresetStore.getActiveRole(prefs))
        assertTrue(RolePresetStore.loadCustomRoles(prefs).isEmpty())
        assertFalse(RolePresetStore.deleteCustomRole(prefs, created.id))
    }

    @Test
    fun builtInRolesAreProtectedFromOverwriteAndDeletion() {
        val prefs = FakeSharedPreferences()
        for (builtInId in RolePresetStore.BUILT_IN_IDS) {
            val saveById = RolePresetStore.saveCustomRole(
                prefs,
                RolePreset(id = builtInId, name = "Hijack", tagline = "", systemPrompt = "evil"),
            )
            assertEquals(
                RolePresetStore.SaveResult.Error(RolePresetStore.SaveError.BUILT_IN_READ_ONLY),
                saveById,
            )
            assertFalse(RolePresetStore.deleteCustomRole(prefs, builtInId))
        }

        val saveBuiltInFlag = RolePresetStore.saveCustomRole(
            prefs,
            RolePreset(id = "custom_flag", name = "Test", tagline = "", systemPrompt = "p", builtIn = true),
        )
        assertEquals(
            RolePresetStore.SaveResult.Error(RolePresetStore.SaveError.BUILT_IN_READ_ONLY),
            saveBuiltInFlag,
        )

        // Duplicating a built-in preset creates an independent editable custom copy.
        val duplicated = RolePresetStore.duplicateAsCustom(
            prefs,
            RolePresetStore.PRESET_WHALE_GIRL_ID,
            builtIns = RolePresetStore.builtInPresets(),
            copySuffix = "Copy",
        )
        assertTrue(duplicated is RolePresetStore.SaveResult.Success)
        val copy = (duplicated as RolePresetStore.SaveResult.Success).saved
        assertFalse(copy.builtIn)
        assertNotEquals(RolePresetStore.PRESET_WHALE_GIRL_ID, copy.id)
        assertTrue(copy.name.endsWith("(Copy)"))
        assertTrue(copy.systemPrompt.contains("white rice"))
    }

    @Test
    fun enforcesValidationBoundsSanitizationAndMaxCustomRoleLimit() {
        val prefs = FakeSharedPreferences()

        // Blank name rejected.
        assertEquals(
            RolePresetStore.SaveResult.Error(RolePresetStore.SaveError.EMPTY_NAME),
            RolePresetStore.saveCustomRole(
                prefs,
                RolePreset(id = "", name = "  \u202E\u0000  ", tagline = "t", systemPrompt = "p"),
            ),
        )

        // BiDi & control chars stripped; lengths bounded.
        val sanitizedResult = RolePresetStore.saveCustomRole(
            prefs,
            RolePreset(
                id = "",
                name = "Hero\u202E\nName\t" + "x".repeat(100),
                tagline = "Line1\nLine2\u2066",
                systemPrompt = "LineA\u0007\r\nLineB\tIndented",
                greeting = "Hi\u200F!\nWelcome",
            ),
        ) as RolePresetStore.SaveResult.Success
        val saved = sanitizedResult.saved
        assertEquals(RolePresetStore.MAX_NAME_CHARS, saved.name.length)
        assertFalse(saved.name.contains('\n'))
        assertFalse(saved.name.contains('\u202E'))
        assertEquals("Line1 Line2", saved.tagline)
        assertEquals("LineA\nLineB\tIndented", saved.systemPrompt)
        assertEquals("Hi!\nWelcome", saved.greeting)

        // Fill up to MAX_CUSTOM_ROLES.
        for (i in 2..RolePresetStore.MAX_CUSTOM_ROLES) {
            val res = RolePresetStore.saveCustomRole(
                prefs,
                RolePreset(id = "", name = "Role $i", tagline = "", systemPrompt = "Prompt $i"),
            )
            assertTrue("Expected success for custom role #$i", res is RolePresetStore.SaveResult.Success)
        }
        assertEquals(RolePresetStore.MAX_CUSTOM_ROLES, RolePresetStore.loadCustomRoles(prefs).size)

        // Adding another new role hits LIMIT_REACHED.
        assertEquals(
            RolePresetStore.SaveResult.Error(RolePresetStore.SaveError.LIMIT_REACHED),
            RolePresetStore.saveCustomRole(
                prefs,
                RolePreset(id = "", name = "Overflow", tagline = "", systemPrompt = "x"),
            ),
        )

        // Updating an existing custom role while at capacity still succeeds.
        val updateAtCap = RolePresetStore.saveCustomRole(
            prefs,
            saved.copy(name = "Hero Updated"),
        )
        assertTrue(updateAtCap is RolePresetStore.SaveResult.Success)
        assertEquals(RolePresetStore.MAX_CUSTOM_ROLES, RolePresetStore.loadCustomRoles(prefs).size)
    }

    @Test
    fun malformedStoredCustomRolesJsonFailsSafely() {
        val badInputs = listOf(
            null,
            "",
            "   ",
            "{broken",
            """{"not":"array"}""",
            "42",
            """[null, 123, {"id":"whale_girl","name":"Collision"}, {"id":"bad id!","name":"BadId"}, {"id":"custom_ok","name":""}]""",
        )
        for (raw in badInputs) {
            assertTrue("Expected empty for: $raw", RolePresetStore.parseCustomRolesJson(raw).isEmpty())
        }

        val mixed = """[
            {"id":"whale_girl","name":"BlockedBuiltIn","systemPrompt":"x"},
            {"id":"custom_a","name":"Valid One","tagline":"Short","systemPrompt":"Prompt 1","greeting":"Hi","updatedAtMs":100},
            {"id":"custom_a","name":"Duplicate","systemPrompt":"Dup"},
            {"id":"custom_b","name":"Valid Two","systemPrompt":"Prompt 2"}
        ]"""
        val parsed = RolePresetStore.parseCustomRolesJson(mixed)
        assertEquals(2, parsed.size)
        assertEquals("custom_a", parsed[0].id)
        assertEquals("Valid One", parsed[0].name)
        assertEquals("custom_b", parsed[1].id)
    }

    @Test
    fun exportAndImportNativeAndSillyTavernCardsRoundTripCleanly() {
        // 1. Native export -> import round-trip.
        val original = RolePreset(
            id = "custom_native_1",
            name = "Science Buddy",
            tagline = "Clear physics analogies",
            systemPrompt = "Explain physics clearly.\nUse \"everyday\" examples and \\ formulas.",
            greeting = "Ask me anything about physics!",
        )
        val exported = RolePresetStore.exportRoleCardJson(original)
        val nativeImported = RolePresetStore.parseImportedRoleCardJson(exported)
        assertTrue(nativeImported is RolePresetStore.ImportResult.Success)
        val nativeSuccess = nativeImported as RolePresetStore.ImportResult.Success
        assertEquals(RolePresetStore.CardFormat.NATIVE, nativeSuccess.format)
        assertEquals(original.name, nativeSuccess.preset.name)
        assertEquals(original.tagline, nativeSuccess.preset.tagline)
        assertEquals(original.systemPrompt, nativeSuccess.preset.systemPrompt)
        assertEquals(original.greeting, nativeSuccess.preset.greeting)
        assertEquals("", nativeSuccess.preset.id)
        assertFalse(nativeSuccess.preset.builtIn)

        // 2. SillyTavern V2 character card JSON.
        val stV2 = """{
            "spec": "chara_card_v2",
            "spec_version": "2.0",
            "data": {
                "name": "Mochi",
                "description": "{{char}} is a cheerful tea-shop apprentice.",
                "personality": "Warm, curious, upbeat",
                "scenario": "A rainy afternoon inside a quiet tea house.",
                "system_prompt": "Stay in character as {{char}} with short natural replies.",
                "first_mes": "Welcome in! {{char}} just brewed fresh oolong tea.",
                "creator_notes": "Cozy slice-of-life tea shop card"
            }
        }"""
        val v2Result = RolePresetStore.parseImportedRoleCardJson(stV2)
        assertTrue(v2Result is RolePresetStore.ImportResult.Success)
        val v2 = v2Result as RolePresetStore.ImportResult.Success
        assertEquals(RolePresetStore.CardFormat.SILLY_TAVERN_V2, v2.format)
        assertEquals("Mochi", v2.preset.name)
        assertEquals("Cozy slice-of-life tea shop card", v2.preset.tagline)
        assertTrue(v2.preset.systemPrompt.contains("Stay in character as Mochi"))
        assertTrue(v2.preset.systemPrompt.contains("Mochi is a cheerful tea-shop apprentice."))
        assertTrue(v2.preset.systemPrompt.contains("Warm, curious, upbeat"))
        assertTrue(v2.preset.systemPrompt.contains("A rainy afternoon inside a quiet tea house."))
        assertEquals("Welcome in! Mochi just brewed fresh oolong tea.", v2.preset.greeting)

        // 3. SillyTavern V1 character card JSON (root-level fields, no explicit system_prompt).
        val stV1 = """{
            "name": "Kuro",
            "description": "A dry-witted detective who loves black coffee.",
            "personality": "Observant and deadpan",
            "first_mes": "Case file is open. What did you find?"
        }"""
        val v1Result = RolePresetStore.parseImportedRoleCardJson(stV1)
        assertTrue(v1Result is RolePresetStore.ImportResult.Success)
        val v1 = v1Result as RolePresetStore.ImportResult.Success
        assertEquals(RolePresetStore.CardFormat.SILLY_TAVERN_V1, v1.format)
        assertEquals("Kuro", v1.preset.name)
        assertEquals("Observant and deadpan", v1.preset.tagline)
        assertTrue(v1.preset.systemPrompt.contains("Roleplay as Kuro"))
        assertTrue(v1.preset.systemPrompt.contains("dry-witted detective"))
        assertEquals("Case file is open. What did you find?", v1.preset.greeting)

        // 4. Import error cases.
        assertEquals(
            RolePresetStore.ImportResult.Failure(RolePresetStore.ImportError.EMPTY),
            RolePresetStore.parseImportedRoleCardJson("   "),
        )
        assertEquals(
            RolePresetStore.ImportResult.Failure(RolePresetStore.ImportError.TOO_LARGE),
            RolePresetStore.parseImportedRoleCardJson("a".repeat(RolePresetStore.MAX_IMPORT_JSON_CHARS + 1)),
        )
        assertEquals(
            RolePresetStore.ImportResult.Failure(RolePresetStore.ImportError.INVALID_JSON),
            RolePresetStore.parseImportedRoleCardJson("{bad json"),
        )
        assertEquals(
            RolePresetStore.ImportResult.Failure(RolePresetStore.ImportError.NOT_AN_OBJECT),
            RolePresetStore.parseImportedRoleCardJson("""["array"]"""),
        )
        assertEquals(
            RolePresetStore.ImportResult.Failure(RolePresetStore.ImportError.MISSING_NAME),
            RolePresetStore.parseImportedRoleCardJson("""{"systemPrompt":"No name"}"""),
        )
    }

    @Test
    fun systemPromptCompositionPreservesDefaultAndToolInstructions() {
        // Standard/no-role mode preserves exact legacy SystemPrompts behavior.
        for (lang in LocaleManager.AppLanguage.entries) {
            assertEquals(
                SystemPrompts.chatSystemMessage(lang, false, 512, 512, 8, 1.0f),
                RolePresetStore.composeBaseSystemPrompt(null, lang, false, 512, 512, 8, 1.0f),
            )
            assertEquals(
                SystemPrompts.chatSystemMessage(lang, true, 512, 512, 8, 1.0f),
                RolePresetStore.composeBaseSystemPrompt("", lang, true, 512, 512, 8, 1.0f),
            )
        }

        val rolePrompt = "You are a witty tsundere whale girl."
        // Role active, all tools OFF -> pure role prompt.
        val plain = RolePresetStore.composeBaseSystemPrompt(
            roleSystemPrompt = rolePrompt,
            language = LocaleManager.AppLanguage.EN,
            imageToolEnabled = false,
            defaultWidth = 512,
            defaultHeight = 512,
            defaultSteps = 8,
            defaultCfg = 1.0f,
        )
        assertEquals(rolePrompt, plain)
        assertEquals(
            rolePrompt,
            AgentToolsProtocol.composeSystemPrompt(
                basePrompt = plain,
                language = LocaleManager.AppLanguage.EN,
                webFetchEnabled = false,
                webSearchEnabled = false,
            ),
        )

        // Role active + Image Tool ON + Agent Web Search ON -> keeps role persona + image tool + search & security rules.
        val withImage = RolePresetStore.composeBaseSystemPrompt(
            roleSystemPrompt = rolePrompt,
            language = LocaleManager.AppLanguage.ZH,
            imageToolEnabled = true,
            defaultWidth = 512,
            defaultHeight = 512,
            defaultSteps = 8,
            defaultCfg = 1.0f,
        )
        assertTrue(withImage.startsWith(rolePrompt))
        assertTrue(withImage.contains(ImageTool.NAME))

        val withAllTools = AgentToolsProtocol.composeSystemPrompt(
            basePrompt = withImage,
            language = LocaleManager.AppLanguage.ZH,
            webFetchEnabled = true,
            webSearchEnabled = true,
        )
        assertTrue(withAllTools.startsWith(rolePrompt))
        assertTrue(withAllTools.contains(ImageTool.NAME))
        assertTrue(withAllTools.contains("web_search"))
        assertTrue(withAllTools.contains("fetch_url"))
        assertTrue(withAllTools.contains("<untrusted_data"))
    }

    @Test
    fun roleStringResourcesMatchAllFourLocalesWithoutCjkLeaks() {
        val mainDir = listOf(File("src/main"), File("app/src/main"))
            .firstOrNull { File(it, "res/values/strings.xml").isFile }
            ?: error("Unable to locate res/values/strings.xml")
        val resDir = File(mainDir, "res")
        val locales = listOf(
            "values/strings.xml",
            "values-zh/strings.xml",
            "values-b+zh+Hant/strings.xml",
            "values-de/strings.xml",
        )
        val cjkRegex = Regex("[\u4E00-\u9FFF]")
        val fmtRegex = Regex("%%|%(?:(\\d+)\\$)?[-#+0,(]*\\d*(?:\\.\\d+)?([sdxXfFeEgGcbo])")

        fun parseRoleStrings(file: File): Pair<LinkedHashMap<String, String>, List<String>> {
            val doc = DocumentBuilderFactory.newInstance().newDocumentBuilder().parse(file)
            val nodes = doc.getElementsByTagName("string")
            val map = LinkedHashMap<String, String>()
            val dups = mutableListOf<String>()
            for (i in 0 until nodes.length) {
                val el = nodes.item(i) as org.w3c.dom.Element
                val name = el.getAttribute("name")
                if (!name.startsWith("role_")) continue
                if (map.containsKey(name)) dups += name
                map[name] = el.textContent ?: ""
            }
            return map to dups
        }

        val parsed = LinkedHashMap<String, LinkedHashMap<String, String>>()
        for (rel in locales) {
            val f = File(resDir, rel)
            assertTrue("Missing $rel", f.isFile)
            val (map, dups) = parseRoleStrings(f)
            assertEquals("Duplicate role_* keys in $rel", emptyList<String>(), dups)
            parsed[rel] = map
        }

        val base = parsed.getValue("values/strings.xml")
        assertTrue("Expected role_* strings in values/strings.xml", base.size >= 60)
        val builtInPrefixes = listOf("whale", "catgirl", "sharp", "warm", "writing")
        val builtInFields = listOf("name", "tagline", "prompt", "greeting")
        for ((rel, map) in parsed) {
            assertEquals("$rel missing role_* keys", emptySet<String>(), base.keys - map.keys)
            assertEquals("$rel extra role_* keys", emptySet<String>(), map.keys - base.keys)
            for (prefix in builtInPrefixes) {
                for (field in builtInFields) {
                    val key = "role_builtin_${prefix}_${field}"
                    assertTrue("Blank $key in $rel", map[key].orEmpty().isNotBlank())
                }
            }
        }

        for (rel in listOf("values/strings.xml", "values-de/strings.xml")) {
            val leaks = parsed.getValue(rel).entries.filter { cjkRegex.containsMatchIn(it.value) }
            assertEquals("CJK leak in $rel role_* strings", emptyList<Map.Entry<String, String>>(), leaks)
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

    @Test
    fun customRoleJsonCacheInvalidatesOnPersistedChangeAndReturnsCopies() {
        val prefs = FakeSharedPreferences()
        val first = RolePresetStore.saveCustomRole(
            prefs,
            RolePreset(id = "", name = "Cache Alpha", tagline = "tag", systemPrompt = "Prompt A"),
        )
        assertTrue(first is RolePresetStore.SaveResult.Success)
        val loadedFirst = RolePresetStore.loadCustomRoles(prefs)
        assertEquals(listOf("Cache Alpha"), loadedFirst.map { it.name })

        // Repeated lookup with unchanged JSON hits the cache but returns a fresh list.
        val again = RolePresetStore.loadCustomRoles(prefs)
        assertEquals(loadedFirst, again)
        assertTrue("cached list must not be exposed directly", loadedFirst !== again)

        val second = RolePresetStore.saveCustomRole(
            prefs,
            RolePreset(id = "", name = "Cache Beta", tagline = "tag", systemPrompt = "Prompt B"),
        )
        assertTrue(second is RolePresetStore.SaveResult.Success)
        assertEquals(
            setOf("Cache Alpha", "Cache Beta"),
            RolePresetStore.loadCustomRoles(prefs).map { it.name }.toSet(),
        )

        // A direct persisted JSON replacement (e.g. import) must miss the cache.
        val gamma = RolePreset(id = "custom_gamma", name = "Cache Gamma", tagline = "", systemPrompt = "Prompt C")
        prefs.edit().putString(
            RolePresetStore.KEY_CUSTOM_ROLES_JSON,
            RolePresetStore.serializeCustomRolesJson(listOf(gamma)),
        ).commit()
        assertEquals(
            listOf("Cache Gamma"),
            RolePresetStore.loadCustomRoles(prefs).map { it.name },
        )
    }
}
