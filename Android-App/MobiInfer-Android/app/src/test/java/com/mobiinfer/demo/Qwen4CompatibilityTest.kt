package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.Parameterized

@RunWith(Parameterized::class)
class Qwen4CompatibilityTest(private val backend: RuntimeBackend) {
    companion object {
        @JvmStatic
        @Parameterized.Parameters(name = "{0}")
        fun backends() = RuntimeBackend.values().map { arrayOf(it) }
    }

    private val family = "qwen4-35b-a3b"
    private val active = listOf("iq2-nl-g16", "mix23", "iq3-nl-g16", "iq4-nl", "iq5-nl-g16")
        .map { "$family-$it" }
    private val legacy = listOf("$family-q2k", family, "$family-q40", "$family-gsq-rco-q3k", "$family-q4k")
    private val tiled = backend == RuntimeBackend.NPU_HEXAGON
    private val supported = if (tiled) active + legacy else listOf(active.first(), legacy.first())

    @Test
    fun catalogAndDirectLookupAgreeForEveryTier() {
        val models = ModelInfo.availableModelsFor(backend) { true }.filter { it.id in active || it.id in legacy }
        assertEquals(supported, models.map { it.id })
        for (id in active + legacy) {
            val expected = models.singleOrNull { it.id == id }
            assertEquals(id, expected, ModelInfo.findModelFor(id, backend, includeRetired = true))
            assertEquals(id, if (id in active) expected else null, ModelInfo.findModelFor(id, backend))
            if (expected == null) continue
            assertEquals(id, id in legacy, expected.retired)
            assertEquals(id, id in active, expected.hasRemoteSources)
            assertEquals(id, if (tiled) id else "$id-std", expected.effectiveDirName)
            assertEquals(id, tiled && id in legacy, expected.draftOptionalForInference)
            val hasProjector = tiled && id != "$family-q4k"
            assertEquals(id, hasProjector, expected.mmprojOptionalForInference)
            assertEquals(id, !hasProjector, expected.isTextOnly)
            if (tiled && id in active) {
                assertEquals(id, 347_373_728L, expected.draftBytes)
                assertEquals(id, 489_748_896L, expected.mmprojBytes)
            } else {
                assertNull(id, expected.draftBytes)
                assertNull(id, expected.mmprojBytes)
            }
            assertEquals(id, 262_144, ModelPrefsStore.effectiveMaxContextSizeFor(expected, 11_000L))
            if (tiled) {
                val cap = ModelPrefsStore.effectiveMaxContextSizeFor(expected, 14_000L, lowVmem = true)
                assertEquals(id, 32_768, cap)
            }
        }
    }

    @Test
    fun legacyQ2kVisibilityFollowsTheInstalledPackageDirectory() {
        val id = "$family-q2k"
        fun visibleIn(dir: String) = ModelInfo.availableModelsFor(backend) { it.effectiveDirName == dir }
            .singleOrNull { it.id == id }

        assertNull(visibleIn(if (tiled) "$id-std" else id))
        val installed = requireNotNull(visibleIn(if (tiled) id else "$id-std"))
        assertTrue(installed.retired)
        assertEquals(family, ModelFamilyGroup.familyIdFor(installed))
    }
}
