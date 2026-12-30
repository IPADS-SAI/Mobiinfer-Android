package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import javax.xml.parsers.DocumentBuilderFactory

/**
 * Automated guardrails for Android text & i18n isolation:
 * - Enforces English default resource bucket (`values/`) plus `values-zh/`,
 *   `values-b+zh+Hant/` (Traditional Chinese), and `values-de/`.
 * - Enforces 100% key parity and index-to-conversion placeholder parity.
 * - Prevents CJK leaks into non-Chinese resources, layout XMLs, and production Kotlin.
 * - Prevents reintroducing `resources.getIdentifier()` reflection for string lookups.
 * - Verifies `ModelTextCatalog` maps every enum key to the exact `R.string` field.
 */
class I18nGuardrailTest {

    private val cjkRegex = Regex("[\u4E00-\u9FFF]")
    // Matches escaped %% or a real Formatter placeholder (%[index$][flags][width][.prec]conv).
    private val formatTokenRegex = Regex("%%|%(?:(\\d+)\\$)?[-#+0,(]*\\d*(?:\\.\\d+)?([sdxXfFeEgGcbo])")

    private fun mainDir(): File {
        val candidates = listOf(File("src/main"), File("app/src/main"))
        return candidates.firstOrNull { File(it, "res/values/strings.xml").isFile }
            ?: error("Unable to locate app/src/main from ${File(".").absolutePath}")
    }

    private fun parseStringsXml(file: File): Pair<LinkedHashMap<String, String>, List<String>> {
        val factory = DocumentBuilderFactory.newInstance()
        val doc = factory.newDocumentBuilder().parse(file)
        val nodes = doc.getElementsByTagName("string")
        val map = LinkedHashMap<String, String>()
        val duplicates = mutableListOf<String>()
        for (i in 0 until nodes.length) {
            val elem = nodes.item(i) as org.w3c.dom.Element
            val name = elem.getAttribute("name")
            if (map.containsKey(name)) duplicates += name
            map[name] = elem.textContent ?: ""
        }
        return map to duplicates
    }

    private fun parseStringsBucket(bucketDir: File): Pair<LinkedHashMap<String, String>, List<String>> {
        val xmlFiles = bucketDir.listFiles()
            .orEmpty()
            .filter { it.isFile && it.name.startsWith("strings") && it.extension == "xml" }
            .sortedBy { it.name }
        assertTrue("Missing strings*.xml in ${bucketDir.name}", xmlFiles.isNotEmpty())
        val map = LinkedHashMap<String, String>()
        val duplicates = mutableListOf<String>()
        for (file in xmlFiles) {
            val (fileMap, fileDups) = parseStringsXml(file)
            duplicates += fileDups
            for ((k, v) in fileMap) {
                if (map.containsKey(k)) duplicates += k
                map[k] = v
            }
        }
        return map to duplicates
    }

    /**
     * Parses format placeholders into a map of `1-based argument index -> conversion`
     * (normalizing float variants `f`/`e`/`g` as `f` and integer variants as `d`).
     * Also returns whether any multi-argument string used unindexed placeholders.
     */
    private fun extractIndexedPlaceholders(text: String): Pair<Map<Int, Char>, Boolean> {
        val slots = LinkedHashMap<Int, Char>()
        var nextImplicit = 1
        var unindexedCount = 0
        var totalPlaceholders = 0
        for (m in formatTokenRegex.findAll(text)) {
            if (m.value == "%%") continue
            totalPlaceholders++
            val idxStr = m.groupValues[1]
            val idx = if (idxStr.isNotEmpty()) {
                idxStr.toInt()
            } else {
                unindexedCount++
                nextImplicit++
            }
            val rawConv = m.groupValues[2].lowercase().first()
            val normalizedConv = when (rawConv) {
                'd', 'x', 'o' -> 'd'
                'f', 'e', 'g' -> 'f'
                else -> rawConv
            }
            val existing = slots[idx]
            if (existing != null && existing != normalizedConv) {
                error("Conflicting conversions for arg %$idx in '$text': $existing vs $normalizedConv")
            }
            slots[idx] = normalizedConv
        }
        val missingIndicesInMultiArg = totalPlaceholders > 1 && unindexedCount > 0
        return slots to missingIndicesInMultiArg
    }

    @Test
    fun traditionalChineseDoesNotConfuseMemoryOperationsWithUninstalling() {
        val strings = parseStringsBucket(File(mainDir(), "res/values-b+zh+Hant")).first
        for (key in listOf("status_unloading", "tool_unloading_model", "context_size_streaming_experimental_hint")) {
            assertFalse(key, strings.getValue(key).contains("解除安裝"))
        }
        assertFalse(strings.getValue("download_file_ready").contains("校驗透過"))
        assertFalse(strings.getValue("residual_adapter_description").contains("零過載"))
    }

    @Test
    fun defaultBucketIsEnglishAndAllLocaleBucketsHaveExactKeyParity() {
        val resDir = File(mainDir(), "res")
        assertFalse(
            "values-en/ must not exist once values/ is the English default bucket",
            File(resDir, "values-en").exists(),
        )

        val buckets = listOf(
            "values",
            "values-zh",
            "values-b+zh+Hant",
            "values-de",
        )
        val parsed = LinkedHashMap<String, LinkedHashMap<String, String>>()
        for (rel in buckets) {
            val dir = File(resDir, rel)
            assertTrue("Missing $rel", dir.isDirectory)
            val (map, dups) = parseStringsBucket(dir)
            assertEquals("Duplicate keys in $rel", emptyList<String>(), dups)
            parsed[rel] = map
        }

        assertEquals("选择语言", parsed.getValue("values-zh")["language_picker_title"])
        assertEquals("選擇語言", parsed.getValue("values-b+zh+Hant")["language_picker_title"])

        assertEquals("Mix23 Hybrid", parsed.getValue("values")["model_tier_mix23_pure_npu"])
        assertEquals("HQ3 Recommended", parsed.getValue("values")["model_tier_iq3_pure_npu"])
        assertEquals("Mix23 混精", parsed.getValue("values-zh")["model_tier_mix23_pure_npu"])
        assertEquals("HQ3 推荐", parsed.getValue("values-zh")["model_tier_iq3_pure_npu"])
        assertEquals("Mix23 混精", parsed.getValue("values-b+zh+Hant")["model_tier_mix23_pure_npu"])
        assertEquals("HQ3 推薦", parsed.getValue("values-b+zh+Hant")["model_tier_iq3_pure_npu"])
        assertEquals("Mix23 Hybrid", parsed.getValue("values-de")["model_tier_mix23_pure_npu"])
        assertEquals("HQ3 Empfohlen", parsed.getValue("values-de")["model_tier_iq3_pure_npu"])

        val enKeys = parsed.getValue("values").keys
        for ((rel, map) in parsed) {
            if (rel == "values") continue
            assertEquals("$rel missing keys from values/", emptySet<String>(), enKeys - map.keys)
            assertEquals("$rel has extra keys not in values/", emptySet<String>(), map.keys - enKeys)
        }
    }

    @Test
    fun primaryStringsFilesHaveExactKeyAndFormatSpecifierParity() {
        val resDir = File(mainDir(), "res")
        val base = parseStringsXml(File(resDir, "values/strings.xml")).first
        fun specifiers(text: String): List<String> =
            formatTokenRegex.findAll(text).map { it.value }.sorted().toList()

        for (locale in listOf("values-zh", "values-b+zh+Hant", "values-de")) {
            val (translations, duplicates) = parseStringsXml(File(resDir, "$locale/strings.xml"))
            assertEquals("$locale/strings.xml duplicate keys", emptyList<String>(), duplicates)
            assertEquals("$locale/strings.xml missing keys", emptySet<String>(), base.keys - translations.keys)
            assertEquals("$locale/strings.xml extra keys", emptySet<String>(), translations.keys - base.keys)
            val mismatches = base.keys.filter { key ->
                specifiers(base.getValue(key)) != specifiers(translations.getValue(key))
            }
            assertEquals("$locale/strings.xml format specifier mismatches", emptyList<String>(), mismatches)
        }
    }

    @Test
    fun replyMarkdownActionsAndFeedbackAreTranslatedInAllFourLocales() {
        val keys = setOf(
            "reply_file_actions", "reply_share_markdown", "reply_save_markdown", "reply_share_failed",
            "reply_save_failed", "reply_save_expired", "reply_saved",
        )
        val resDir = File(mainDir(), "res")
        val english = parseStringsXml(File(resDir, "values/strings.xml")).first
        for (bucket in listOf("values", "values-zh", "values-b+zh+Hant", "values-de")) {
            val strings = parseStringsXml(File(resDir, "$bucket/strings.xml")).first
            assertEquals(bucket, keys, strings.keys.filter { it in keys }.toSet())
            for (key in keys) {
                val text = strings.getValue(key)
                assertTrue("$bucket/$key is blank", text.isNotBlank())
                if (bucket != "values") {
                    assertFalse("$bucket/$key matches English", text == english.getValue(key))
                }
            }
        }
    }

    @Test
    fun indexedFormatPlaceholdersMatchAcrossAllLocales() {
        val resDir = File(mainDir(), "res")
        val en = parseStringsBucket(File(resDir, "values")).first
        val zh = parseStringsBucket(File(resDir, "values-zh")).first
        val zhHant = parseStringsBucket(File(resDir, "values-b+zh+Hant")).first
        val de = parseStringsBucket(File(resDir, "values-de")).first

        val mismatches = mutableListOf<String>()
        val unindexedMultiArg = mutableListOf<String>()
        for ((key, enVal) in en) {
            val (enSlots, enUnindexed) = extractIndexedPlaceholders(enVal)
            val (zhSlots, zhUnindexed) = extractIndexedPlaceholders(zh.getValue(key))
            val (hantSlots, hantUnindexed) = extractIndexedPlaceholders(zhHant.getValue(key))
            val (deSlots, deUnindexed) = extractIndexedPlaceholders(de.getValue(key))

            if (enUnindexed || zhUnindexed || hantUnindexed || deUnindexed) {
                unindexedMultiArg += key
            }
            if (enSlots != zhSlots || enSlots != hantSlots || enSlots != deSlots) {
                mismatches += "$key: en=$enSlots zh=$zhSlots zh-Hant=$hantSlots de=$deSlots"
            }
        }
        assertEquals(
            "Multi-argument strings must use explicit positional indices (%1\$s, %2\$d, ...)",
            emptyList<String>(),
            unindexedMultiArg,
        )
        assertEquals("Indexed format specifier mismatches across locales", emptyList<String>(), mismatches)
    }

    @Test
    fun nonChineseStringResourcesAndLayoutsContainNoCjkCharacters() {
        val resDir = File(mainDir(), "res")
        for (bucket in listOf("values", "values-de")) {
            val (strings, _) = parseStringsBucket(File(resDir, bucket))
            val leaks = strings.entries
                .filter { (_, v) -> cjkRegex.containsMatchIn(v) }
                .map { (k, v) -> "$k=${v.take(40)}" }
            assertEquals("Unexpected CJK characters in $bucket/", emptyList<String>(), leaks)
        }

        val layoutCjkLeaks = mutableListOf<String>()
        File(resDir, "layout").listFiles().orEmpty()
            .filter { it.isFile && it.extension == "xml" }
            .forEach { file ->
                file.readLines().forEachIndexed { idx, line ->
                    val stripped = line.replace(Regex("<!--.*?-->"), "")
                    if (!stripped.contains("tools:text") && cjkRegex.containsMatchIn(stripped)) {
                        layoutCjkLeaks += "${file.name}:${idx + 1}: ${stripped.trim().take(80)}"
                    }
                }
            }
        assertEquals("Unexpected hardcoded CJK in layout XMLs", emptyList<String>(), layoutCjkLeaks)
    }

    @Test
    fun noUnexpectedHardcodedCjkOrGetIdentifierInProductionKotlin() {
        val javaDir = File(mainDir(), "java")
        // Narrow, line-level allowlist for intentional non-UI Chinese literals.
        fun isAllowedCjkLine(fileName: String, code: String): Boolean = when (fileName) {
            "LocaleManager.kt" -> code.contains("ZH(\"zh\", \"中文\")")
            "SystemPrompts.kt" -> code.startsWith("private const val BASE_ZH =")
            "OmniVoiceSession.kt" -> code.startsWith("private const val TRANSCRIBE_PROMPT_ZH =") ||
                code.startsWith("private const val DUPLEX_LANG_RULE_")
            "OmniDuplexToolBridge.kt" -> code.startsWith("private const val DUPLEX_PROMPT_ZH_") ||
                code.startsWith("private const val SPOKEN_TORCH_")
            "TtsActivity.kt" -> code.contains("\"默认女声.wav\"") || code.contains("\"默认男声.wav\"")
            else -> false
        }

        val cjkViolations = mutableListOf<String>()
        val getIdentifierViolations = mutableListOf<String>()

        javaDir.walkTopDown()
            .filter { it.isFile && it.extension == "kt" }
            .forEach { file ->
                file.readLines().forEachIndexed { idx, raw ->
                    val trimmed = raw.trim()
                    if (trimmed.startsWith("//") || trimmed.startsWith("*") || trimmed.startsWith("/*")) {
                        return@forEachIndexed
                    }
                    // Strip trailing comments only when preceded by whitespace (avoids URLs like https://).
                    val codePart = trimmed.replace(Regex("\\s+//.*$"), "")
                    if (codePart.contains("getIdentifier(")) {
                        getIdentifierViolations += "${file.name}:${idx + 1}: $codePart"
                    }
                    if (!isAllowedCjkLine(file.name, codePart) &&
                        !codePart.contains("Log.") &&
                        !codePart.contains("CriticalLog") &&
                        cjkRegex.containsMatchIn(codePart)
                    ) {
                        cjkViolations += "${file.name}:${idx + 1}: ${codePart.take(100)}"
                    }
                }
            }

        assertEquals(
            "Found unexpected hardcoded CJK in production Kotlin",
            emptyList<String>(),
            cjkViolations,
        )
        assertEquals(
            "Use compile-time ModelTextCatalog instead of resources.getIdentifier()",
            emptyList<String>(),
            getIdentifierViolations,
        )
    }

    @Test
    fun everyCatalogModelAndTierKeyMapsToExactCompileTimeStringResource() {
        val en = parseStringsBucket(File(mainDir(), "res/values")).first
        val rStringClass = R.string::class.java

        for (key in ModelDescriptionKey.entries) {
            assertTrue(
                "ModelDescriptionKey.$key (${key.resName}) missing from values/strings*.xml",
                en.containsKey(key.resName),
            )
            val expectedId = rStringClass.getField(key.resName).getInt(null)
            assertEquals(
                "ModelTextCatalog.descriptionRes($key) must map to R.string.${key.resName}",
                expectedId,
                ModelTextCatalog.descriptionRes(key),
            )
        }
        for (key in ModelTierLabelKey.entries) {
            assertTrue(
                "ModelTierLabelKey.$key (${key.resName}) missing from values/strings*.xml",
                en.containsKey(key.resName),
            )
            val expectedId = rStringClass.getField(key.resName).getInt(null)
            assertEquals(
                "ModelTextCatalog.tierLabelRes($key) must map to R.string.${key.resName}",
                expectedId,
                ModelTextCatalog.tierLabelRes(key),
            )
        }

        for (model in ModelInfo.ALL_KNOWN_MODELS) {
            for (pkg in model.variant.packages) {
                for (backend in pkg.backends) {
                    val resolved = ModelInfo(model.variant, backend)
                    assertEquals(
                        "Description for ${model.id} on $backend",
                        pkg.description,
                        ModelDescriptionKey.fromResName(resolved.descriptionResName),
                    )
                }
            }
        }
    }
}
