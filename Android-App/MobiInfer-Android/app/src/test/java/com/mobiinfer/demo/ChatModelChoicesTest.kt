package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ChatModelChoicesTest {
    private fun model(id: String) = ModelInfo(
        id = id,
        displayName = id,
        descriptionResName = "",
        ggufFileName = "weights.gguf",
    )

    @Test
    fun installedModelsComeFirstInCatalogOrderAndIncompleteRetiredModelsAreHidden() {
        val models = listOf(
            model("remote-first"),
            model("installed-first"),
            model("retired-incomplete").copy(retired = true),
            model("installed-second"),
            model("remote-second"),
            model("retired-installed").copy(retired = true),
        )
        val installedIds = setOf("installed-first", "installed-second", "retired-installed")
        val choices = chatModelChoices(models, { it.id in installedIds }, { false })

        assertEquals(
            listOf("installed-first", "installed-second", "retired-installed", "remote-first", "remote-second"),
            choices.map { it.model.id },
        )
        assertEquals(listOf(true, true, true, false, false), choices.map { it.installed })
    }

    @Test
    fun installedOptionalVisionUsesTheProjectorWhileAnUndownloadedPackageShowsItsCapability() {
        val visionModel = model("vision").copy(mmprojFileName = "mmproj.gguf", mmprojOptionalForInference = true)
        val models = listOf(visionModel)
        assertEquals(R.string.model_option_text, chatModelChoices(models, { true }, { false }).single().modality)
        assertEquals(R.string.model_option_vision, chatModelChoices(models, { true }, { true }).single().modality)
        assertEquals(R.string.model_option_vision, chatModelChoices(models, { false }, { false }).single().modality)
    }

    @Test
    fun aDifferentFileWithTheSameIdCannotInheritResidentVisionCapabilities() {
        val old = model("local-model").copy(localRelativePath = "first.gguf", mmprojFileName = "clip.gguf")
        val new = old.copy(localRelativePath = "second.gguf")
        val choice = chatModelChoices(listOf(new), { true }, { false }, old, residentVision = true).single()
        assertEquals(R.string.model_option_text, choice.modality)
    }

    @Test
    fun imageAndSpeechModelsAreDistinctAndVideoRespectsTheRuntimeGate() {
        val image = model("sd-image")
        val speech = model("speech").copy(acousticFileName = "speech.gguf")
        val video = model("minicpm-v-4_7").copy(mmprojFileName = "mmproj.gguf")
        val choices = chatModelChoices(listOf(image, speech, video), { true }, { it == video })

        assertEquals(R.string.model_option_image_generation, choices[0].modality)
        assertNull(choices[0].video)
        assertEquals(R.string.model_option_speech, choices[1].modality)
        assertEquals(R.string.model_option_vision, choices[2].modality)
        assertEquals(R.string.model_option_video_unavailable, choices[2].video)
        assertEquals(
            R.string.model_option_video,
            chatModelChoices(listOf(video), { true }, { false }, video, residentVision = true, residentVideo = true)
                .single().video,
        )
    }
}
