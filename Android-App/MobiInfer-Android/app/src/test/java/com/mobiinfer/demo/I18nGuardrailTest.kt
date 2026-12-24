package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import javax.xml.parsers.DocumentBuilderFactory

/**
 * Automated guardrails for Android text & i18n isolation:
 * - Enforces English default resource bucket (`values/`) with `values-zh/` and `values-de/`.
 * - Enforces 100% string key parity and printf-style format specifier parity across locales.
 * - Prevents CJK leaks into non-Chinese XML resources and unexpected hardcoded CJK in Kotlin.
 * - Prevents reintroducing `resources.getIdentifier()` reflection for string lookups.
 * - Verifies every catalog model description and family tier key maps to a real string resource.
 */
class I18nGuardrailTest {

    private val cjkRegex = Regex("[\u4E00-\u9FFF]")
    private val formatSpecifierRegex = Regex("%(?:\\d+\\$)?[-#+0,(]*\\d*(?:\\.\\d+)?[sdxXfFeEgGcbo]")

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

    @Test
    fun defaultBucketIsEnglishAndAllThreeLocalesHaveExactKeyParity() {
        val resDir = File(mainDir(), "res")
        assertFalse(
            "values-en/ must not exist once values/ is the English default bucket",
            File(resDir, "values-en").exists(),
        )

        val enFile = File(resDir, "values/strings.xml")
        val zhFile = File(resDir, "values-zh/strings.xml")
        val deFile = File(resDir, "values-de/strings.xml")
        assertTrue("Missing default English strings.xml", enFile.isFile)
        assertTrue("Missing values-zh/strings.xml", zhFile.isFile)
        assertTrue("Missing values-de/strings.xml", deFile.isFile)

        val (en, enDups) = parseStringsXml(enFile)
        val (zh, zhDups) = parseStringsXml(zhFile)
        val (de, deDups) = parseStringsXml(deFile)

        assertEquals("Duplicate keys in values/strings.xml", emptyList<String>(), enDups)
        assertEquals("Duplicate keys in values-zh/strings.xml", emptyList<String>(), zhDups)
        assertEquals("Duplicate keys in values-de/strings.xml", emptyList<String>(), deDups)

        assertEquals("values-zh missing keys from values/", emptySet<String>(), en.keys - zh.keys)
        assertEquals("values-zh has extra keys not in values/", emptySet<String>(), zh.keys - en.keys)
        assertEquals("values-de missing keys from values/", emptySet<String>(), en.keys - de.keys)
        assertEquals("values-de has extra keys not in values/", emptySet<String>(), de.keys - en.keys)
    }

    @Test
    fun formatSpecifiersMatchAcrossEnglishChineseAndGerman() {
        val resDir = File(mainDir(), "res")
        val (en, _) = parseStringsXml(File(resDir, "values/strings.xml"))
        val (zh, _) = parseStringsXml(File(resDir, "values-zh/strings.xml"))
        val (de, _) = parseStringsXml(File(resDir, "values-de/strings.xml"))

        val mismatches = mutableListOf<String>()
        for ((key, enVal) in en) {
            val enFmt = formatSpecifierRegex.findAll(enVal).map { it.value }.sorted().toList()
            val zhFmt = formatSpecifierRegex.findAll(zh[key].orEmpty()).map { it.value }.sorted().toList()
            val deFmt = formatSpecifierRegex.findAll(de[key].orEmpty()).map { it.value }.sorted().toList()
            if (enFmt != zhFmt || enFmt != deFmt) {
                mismatches += "$key: en=$enFmt zh=$zhFmt de=$deFmt"
            }
        }
        assertEquals("Format specifier mismatches across locales", emptyList<String>(), mismatches)
    }

    @Test
    fun nonChineseStringResourcesContainNoCjkCharacters() {
        val resDir = File(mainDir(), "res")
        for (relPath in listOf("values/strings.xml", "values-de/strings.xml")) {
            val (strings, _) = parseStringsXml(File(resDir, relPath))
            val leaks = strings.entries
                .filter { (_, v) -> cjkRegex.containsMatchIn(v) }
                .map { (k, v) -> "$k=${v.take(40)}" }
            assertEquals("Unexpected CJK characters in $relPath", emptyList<String>(), leaks)
        }
    }

    @Test
    fun noUnexpectedHardcodedCjkOrGetIdentifierInProductionKotlin() {
        val javaDir = File(mainDir(), "java")
        val cjkAllowlist = setOf(
            "LocaleManager.kt", // AppLanguage.ZH displayName ("中文")
            "SystemPrompts.kt", // BASE_ZH LLM system persona
            "TtsActivity.kt", // Legacy bundled WAV asset filenames
        )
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
                    val codePart = trimmed.substringBefore("//")
                    if (codePart.contains("getIdentifier(")) {
                        getIdentifierViolations += "${file.name}:${idx + 1}: $codePart"
                    }
                    if (file.name !in cjkAllowlist &&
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
    fun everyCatalogModelAndTierKeyHasCompileTimeMappingAndStringResource() {
        val (en, _) = parseStringsXml(File(mainDir(), "res/values/strings.xml"))

        for (key in ModelDescriptionKey.entries) {
            assertTrue(
                "ModelDescriptionKey.$key (${key.resName}) missing from values/strings.xml",
                en.containsKey(key.resName),
            )
        }
        for (key in ModelTierLabelKey.entries) {
            assertTrue(
                "ModelTierLabelKey.$key (${key.resName}) missing from values/strings.xml",
                en.containsKey(key.resName),
            )
        }

        val allModels = ModelInfo.AVAILABLE_MODELS + ModelInfo.RETIRED_MODELS
        for (model in allModels) {
            assertNotNull(
                "Model ${model.id} descriptionResName '${model.descriptionResName}' missing from ModelDescriptionKey",
                ModelDescriptionKey.fromResName(model.descriptionResName),
            )
            val stdDesc = model.standardVariant?.descriptionResName
            if (stdDesc != null) {
                assertNotNull(
                    "Model ${model.id} standardVariant descriptionResName '$stdDesc' missing from ModelDescriptionKey",
                    ModelDescriptionKey.fromResName(stdDesc),
                )
            }
        }
    }
}
