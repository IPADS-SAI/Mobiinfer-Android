package com.mobiinfer.demo

import com.mobiinfer.demo.model.ModelSource
import com.mobiinfer.demo.model.PackageFile
import com.mobiinfer.demo.model.StandardGgufPackage
import com.mobiinfer.demo.model.singleModel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ChatModelChoicesTest {
    private fun model(
        id: String,
        retired: Boolean = false,
        projector: PackageFile? = null,
        acoustic: PackageFile? = null,
    ): ModelInfo {
        val weights = StandardGgufPackage(
            quant = "Q4_K_M",
            description = ModelDescriptionKey.LOCAL,
            gguf = PackageFile("weights.gguf"),
            source = ModelSource(),
            projector = projector,
            acoustic = acoustic,
        )
        return ModelInfo(singleModel(id, id, weights).copy(retired = retired), RuntimeBackend.CPU)
    }

    @Test
    fun installedModelsComeFirstInCatalogOrderAndIncompleteRetiredModelsAreHidden() {
        val models = listOf(
            model("remote-first"),
            model("installed-first"),
            model("retired-incomplete", retired = true),
            model("installed-second"),
            model("remote-second"),
            model("retired-installed", retired = true),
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
        val visionModel = model("vision", projector = PackageFile("mmproj.gguf", optional = true))
        val models = listOf(visionModel)
        assertEquals(R.string.model_option_text, chatModelChoices(models, { true }, { false }).single().modality)
        assertEquals(R.string.model_option_vision, chatModelChoices(models, { true }, { true }).single().modality)
        assertEquals(R.string.model_option_vision, chatModelChoices(models, { false }, { false }).single().modality)
    }

    @Test
    fun aDifferentFileWithTheSameIdCannotInheritResidentVisionCapabilities() {
        val old = model("local-model", projector = PackageFile("clip.gguf")).copy(localRelativePath = "first.gguf")
        val new = old.copy(localRelativePath = "second.gguf")
        val choice = chatModelChoices(listOf(new), { true }, { false }, old, residentVision = true).single()
        assertEquals(R.string.model_option_text, choice.modality)
    }

    @Test
    fun imageAndSpeechModelsAreDistinctAndVideoRespectsTheRuntimeGate() {
        val image = requireNotNull(ModelInfo.findModelFor("sd-moss-image-q4", RuntimeBackend.NPU_HEXAGON))
        val speech = model("speech", acoustic = PackageFile("speech.gguf"))
        val video = requireNotNull(ModelInfo.findModelFor("minicpm-v-4_7", RuntimeBackend.NPU_HEXAGON))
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
