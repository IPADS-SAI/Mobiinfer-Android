package com.mobiinfer.demo

import java.io.ByteArrayInputStream
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class MoeProfileTest {
    @get:Rule val bundleDir = TemporaryFolder()

    private val model = ModelInfo(
        id = "manifest-pack",
        displayName = "Manifest pack",
        descriptionResName = "unused",
        ggufFileName = "models/main.gguf",
        expertsDirectory = "experts",
        bundleManifestFile = "SHA256SUMS",
        draftFileName = "models/draft.gguf",
        quant = "Q2_K",
    )

    @Test
    fun interleavedLayersUseManifestFilesAndDetectTrulyMissingShard() {
        val entries = listOf(
            "ffn_gate_exps" to "expert2.bin",
            "ffn_up_exps" to "expert2.bin",
            "ffn_down_exps" to "shards/custom-four.weights",
            "ffn_gate_up_exps" to "expert6.bin",
        )
        val paths = requireNotNull(MoeProfile.expertPaths(model, entries))
        assertEquals(
            listOf(
                "experts/manifest.json",
                "experts/expert2.bin",
                "experts/shards/custom-four.weights",
                "experts/expert6.bin",
            ),
            paths,
        )
        for (path in paths) {
            bundleDir.root.resolve(path).apply { parentFile?.mkdirs(); writeText("verified payload") }
        }
        assertNull(MoeProfile.missingFile(bundleDir.root, paths))
        val missing = bundleDir.root.resolve("experts/shards/custom-four.weights")
        assertTrue(missing.delete())
        assertEquals(missing.canonicalFile, MoeProfile.missingFile(bundleDir.root, paths))
    }

    @Test
    fun existingSequentialPacksDoNotDependOnLayerCountMetadata() {
        for (count in listOf(3, 40, 41, 48)) {
            val entries = (0 until count).map { "ffn_gate_exps" to "layer_%03d.bin".format(it) }
            val paths = requireNotNull(MoeProfile.expertPaths(model, entries))
            assertEquals(count + 1, paths.size)
            assertEquals("experts/layer_%03d.bin".format(count - 1), paths.last())
        }
    }

    @Test
    fun expertPathsRejectMalformedAndEscapingReferences() {
        assertNull(MoeProfile.expertPaths(model, emptyList()))
        assertNull(MoeProfile.expertPaths(model, listOf("ffn_gate_exps" to "../outside.bin")))
        assertNull(MoeProfile.expertPaths(model, listOf("ffn_gate_exps" to "/absolute.bin")))
        assertNull(MoeProfile.expertPaths(model, listOf("ffn_gate_exps" to "")))
        assertNull(MoeProfile.expertPaths(model, listOf("ffn_gate_exps" to "a\\b.bin")))
        assertEquals(
            listOf("experts/manifest.json", "experts/shared.bin"),
            MoeProfile.expertPaths(
                model,
                listOf(
                    "ffn_gate_exps" to "./shared.bin",
                    "ffn_down_exps" to "shared.bin",
                    "ffn_up" to "ignored.bin",
                ),
            ),
        )
    }

    @Test
    fun emptyShardAndDirectoryAreIncomplete() {
        val path = "experts/shared.bin"
        val file = bundleDir.root.resolve(path).apply { parentFile?.mkdirs(); writeText("") }
        assertEquals(file.canonicalFile, MoeProfile.missingFile(bundleDir.root, listOf(path)))
        assertTrue(file.delete())
        assertTrue(file.mkdir())
        assertEquals(file.canonicalFile, MoeProfile.missingFile(bundleDir.root, listOf(path)))
    }

    @Test
    fun revisionSortsPathsAndDeduplicates() {
        val entries = listOf(
            "1".repeat(64) to "models/main.gguf",
            "a".repeat(64) to "experts/layer_000.bin",
            "a".repeat(64) to "experts/layer_000.bin",
        )
        assertEquals(
            "fa1e7d24c66c2d2814722d8ce45a93fdb15e17a0ffd4c8ec2cf143563b5982d0",
            MoeProfile.revision(entries),
        )
        assertNull(MoeProfile.revision(entries + ("b".repeat(64) to "experts/layer_000.bin")))
        assertNull(MoeProfile.revision(listOf("z".repeat(64) to "models/main.gguf")))
        assertNull(MoeProfile.revision(listOf("a".repeat(64) to "../main.gguf")))
    }

    @Test
    fun ramTierRoundsUpAndPathsNormalize() {
        assertEquals(16, MoeProfile.ramTierGib(15L * (1L shl 30) + 1L))
        assertEquals(0, MoeProfile.ramTierGib(0L))
        assertEquals("models/main.gguf", MoeProfile.normalizeRelativePath("./models\\main.gguf"))
        assertNull(MoeProfile.normalizeRelativePath("/models/main.gguf"))
        assertNull(MoeProfile.normalizeRelativePath("models/../main.gguf"))
    }

    @Test
    fun everyExternalExpertBundleDeclaresNonBlankQuant() {
        val moeBundles = ModelInfo.ALL_KNOWN_MODELS.filter {
            it.expertsDirectory != null && it.bundleManifestFile != null
        }
        assertFalse(moeBundles.isEmpty())
        for (bundle in moeBundles) {
            assertTrue("${bundle.id} must declare non-blank quant", bundle.quant.isNotBlank())
        }
    }

    @Test
    fun requestEnvelopeEmitsParsedDocumentObjectAndPreservesNumberTokens() {
        val profileJson =
            """{"moe_profile":{"version":1,"profile_id":"p1","match":{"ram_tier_gib":16},"settings":{"prefetch":4,"spec_io_adaptive":false}}}"""
        val envelope = requireNotNull(
            MoeProfile.formatRequestEnvelopeJson(
                device = "dev\"A",
                soc = "SM8850\\v81",
                ramTierGib = 16,
                modelId = "qwen4-35b-a3b-q2k",
                quant = "Q2_K",
                packageRevision = "a".repeat(64),
                draftFile = "draft.gguf",
                documentJson = "  $profileJson \n",
            )
        )
        assertTrue(envelope.contains("\"document\":$profileJson"))
        assertFalse(envelope.contains("\"document_text\""))
        assertTrue(envelope.contains("\"device\":\"dev\\\"A\""))
        assertTrue(envelope.contains("\"soc\":\"SM8850\\\\v81\""))
        assertTrue(envelope.contains("\"draft_file\":\"draft.gguf\""))

        // Float tokens like 1.0 must NOT be normalized to 1 by Kotlin so C++ strict int checks catch them.
        val floatDoc = """{"moe_profile":{"version":1.0}}"""
        val floatEnvelope = requireNotNull(
            MoeProfile.formatRequestEnvelopeJson(
                device = "dev",
                soc = "SM8850",
                ramTierGib = 16,
                modelId = "m",
                quant = "Q2_K",
                packageRevision = "a".repeat(64),
                draftFile = "",
                documentJson = floatDoc,
            )
        )
        assertTrue(floatEnvelope.contains("\"document\":$floatDoc"))

        // Without private document, envelope omits "document" so C++ can inspect runtime.json.
        val runtimeOnly = requireNotNull(
            MoeProfile.formatRequestEnvelopeJson(
                device = "dev",
                soc = "SM8850",
                ramTierGib = 16,
                modelId = "m",
                quant = "Q2_K",
                packageRevision = "a".repeat(64),
                draftFile = "",
                documentJson = null,
            )
        )
        assertFalse(runtimeOnly.contains("\"document\""))
        assertFalse(runtimeOnly.contains("\"document_text\""))
    }

    @Test
    fun requestEnvelopeRejectsMalformedNonObjectAndDeeplyNestedDocuments() {
        assertNull(MoeProfile.formatRequestEnvelopeJson("d", "s", 16, "m", "Q2_K", "a".repeat(64), "", "[1,2,3]"))
        assertNull(MoeProfile.formatRequestEnvelopeJson("d", "s", 16, "m", "Q2_K", "a".repeat(64), "", "{bad}"))
        assertNull(MoeProfile.formatRequestEnvelopeJson("d", "s", 16, "m", "Q2_K", "a".repeat(64), "", "{\"a\":1} trailing"))
        assertNull(MoeProfile.formatRequestEnvelopeJson("d", "s", 16, "m", "Q2_K", "a".repeat(64), "", "{\"a\":1,}"))
        assertNull(MoeProfile.formatRequestEnvelopeJson("d", "s", 16, "m", "Q2_K", "a".repeat(64), "", "{\"a\":\"\u0007\"}"))

        // Nesting depth > 16 must be rejected cleanly without recursion overflow.
        val deep = "{\"a\":".repeat(17) + "1" + "}".repeat(17)
        assertFalse(MoeProfile.isValidJsonObject(deep))
        assertNull(MoeProfile.formatRequestEnvelopeJson("d", "s", 16, "m", "Q2_K", "a".repeat(64), "", deep))

        val okDepth = "{\"a\":".repeat(4) + "[true,false,null,-1.5e+2,\"\\u0041\"]" + "}".repeat(4)
        assertTrue(MoeProfile.isValidJsonObject(okDepth))
    }

    @Test
    fun boundedStreamingReadEnforcesExactByteCap() {
        val exact = ByteArray(1024) { 'x'.code.toByte() }
        val over = ByteArray(1025) { 'x'.code.toByte() }
        val readExact = MoeProfile.readBoundedBytes(ByteArrayInputStream(exact), 1024)
        assertNotNull(readExact)
        assertEquals(1024, readExact!!.size)
        assertNull(MoeProfile.readBoundedBytes(ByteArrayInputStream(over), 1024))

        val exactFile = bundleDir.root.resolve("exact.json").apply { writeBytes(exact) }
        val overFile = bundleDir.root.resolve("over.json").apply { writeBytes(over) }
        assertEquals(1024, MoeProfile.readText(exactFile, 1024)?.length)
        assertNull(MoeProfile.readText(overFile, 1024))
    }
}
