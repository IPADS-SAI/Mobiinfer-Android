package com.mobiinfer.demo

import com.mobiinfer.demo.model.ImagePackage
import com.mobiinfer.demo.model.ModelCapabilities
import com.mobiinfer.demo.model.ModelPackage
import com.mobiinfer.demo.model.ModelSource
import com.mobiinfer.demo.model.PackageFile
import com.mobiinfer.demo.model.StandardGgufPackage
import com.mobiinfer.demo.model.singleModel
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ChatCapabilityTogglesTest {
    private val chatWeights = StandardGgufPackage(
        quant = "Q4_K_M",
        description = ModelDescriptionKey.MOSS_Q4,
        gguf = PackageFile("chat.gguf"),
        source = ModelSource(),
    )
    private val imageWeights = ImagePackage(
        description = ModelDescriptionKey.MOSS_Q4,
        gguf = PackageFile("image.gguf"),
        source = ModelSource(),
        steps = 8,
        cfg = 1f,
        extraBytes = emptyMap(),
    )
    private val h3VideoWeights = imageWeights.copy(audioVaeFileName = "audio-vae.gguf")
    private val ttsWeights = chatWeights.copy(acoustic = PackageFile("acoustic.gguf"))

    @Test
    fun thinkingFollowsCapabilityForChatModels() {
        assertTrue(model("chat", chatWeights, thinking = true).supportsThinking)
        assertFalse(model("chat", chatWeights, thinking = false).supportsThinking)
    }

    @Test
    fun thinkingIsHiddenForNonChatModelsEvenWithTheCapability() {
        val image = model("image", imageWeights, thinking = true)
        val h3Video = model("video", h3VideoWeights, thinking = true)
        val tts = model("tts", ttsWeights, thinking = true)

        assertTrue(image.isImage)
        assertFalse(image.isH3Video)
        assertTrue(h3Video.isH3Video)
        assertTrue(tts.isTts)
        for (model in listOf(image, h3Video, tts)) {
            assertTrue(model.id, model.capabilities.thinking)
            assertFalse(model.id, model.supportsThinking)
        }
    }

    @Test
    fun webSearchIsVisibleForChatWithOrWithoutThinking() {
        assertTrue(shouldShowChatWebSearchToggle(model("chat", chatWeights, thinking = true)))
        assertTrue(shouldShowChatWebSearchToggle(model("chat", chatWeights, thinking = false)))
    }

    @Test
    fun webSearchIsHiddenForNonChatModelsAndMissingSelection() {
        assertFalse(shouldShowChatWebSearchToggle(model("image", imageWeights, thinking = true)))
        assertFalse(shouldShowChatWebSearchToggle(model("video", h3VideoWeights, thinking = true)))
        assertFalse(shouldShowChatWebSearchToggle(model("tts", ttsWeights, thinking = true)))
        assertFalse(shouldShowChatWebSearchToggle(null))
    }

    private fun model(id: String, weights: ModelPackage, thinking: Boolean): ModelInfo {
        val variant = singleModel(id, id, weights, ModelCapabilities(thinking = thinking))
        return ModelInfo(variant, weights.backends.first())
    }
}
