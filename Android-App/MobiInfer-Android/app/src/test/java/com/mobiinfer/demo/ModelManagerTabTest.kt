package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelManagerTabTest {
    @Test
    fun everyCatalogModelMatchesExactlyOneTab() {
        val models = ModelInfo.ALL_KNOWN_MODELS
        val representedTabs = mutableSetOf<ModelManagerTab>()
        for (model in models) {
            val matchingTabs = buildList {
                if (!model.isOmni && !model.isImage && !model.isH3Video) add(ModelManagerTab.LLM)
                if (model.isOmni) add(ModelManagerTab.OMNI)
                if (model.isImage && !model.isH3Video) add(ModelManagerTab.IMAGE)
                if (model.isH3Video) add(ModelManagerTab.VIDEO)
            }
            val actual = ModelManagerTab.forModel(model)
            assertEquals(model.id, listOf(actual), matchingTabs)
            representedTabs.add(actual)
        }
        assertEquals(ModelManagerTab.entries.toSet(), representedTabs)
    }

    @Test
    fun knownFamiliesAppearInTheirExpectedTabs() {
        val expected = mapOf(
            "qwen4-35b-a3b-iq2-nl-g16" to ModelManagerTab.LLM,
            "minicpm-o-5_5-iq3-nl-g16" to ModelManagerTab.OMNI,
            "sd-moss-image-q4" to ModelManagerTab.IMAGE,
            "sd-krea2-turbo-q4" to ModelManagerTab.IMAGE,
            "sd-minimax-h3-pi15-q4" to ModelManagerTab.VIDEO,
        )
        val models = ModelInfo.ALL_KNOWN_MODELS.associateBy { it.id }
        for ((id, tab) in expected) {
            assertEquals(id, tab, ModelManagerTab.forModel(models.getValue(id)))
        }
        assertTrue(models.getValue("sd-minimax-h3-pi15-q4").isImage)
    }

    @Test
    fun tabPreferencesRoundTripByName() {
        for (tab in ModelManagerTab.entries) {
            assertEquals(tab, ModelManagerTab.fromPreference(tab.name))
        }
        assertNull(ModelManagerTab.fromPreference(null))
        assertNull(ModelManagerTab.fromPreference("unknown"))
    }
}
