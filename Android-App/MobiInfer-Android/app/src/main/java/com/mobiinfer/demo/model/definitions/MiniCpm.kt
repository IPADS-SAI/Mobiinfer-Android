package com.mobiinfer.demo.model.definitions

import com.mobiinfer.demo.LlamaEngine
import com.mobiinfer.demo.ModelDescriptionKey as Description
import com.mobiinfer.demo.ModelTierLabelKey as Tier
import com.mobiinfer.demo.model.ExternalMoEPackage
import com.mobiinfer.demo.model.ModelCapabilities
import com.mobiinfer.demo.model.ModelFamily
import com.mobiinfer.demo.model.ModelSource
import com.mobiinfer.demo.model.PackageFile
import com.mobiinfer.demo.model.variant

internal val miniCpm5Family = ModelFamily(
    "minicpm5-15b-a2.5b", "MiniCPM5-15B-A2.5B",
    ModelCapabilities(thinking = true, ultraLongContext = true),
)

private fun miniCpm5Bundle(
    quant: String, label: String, tier: Tier, description: Description,
    repo: String, bytes: Long, draftSha: String, expertsSha: String,
) = ExternalMoEPackage(
    quant, description, PackageFile("models/minicpm5-les-hexagon.gguf"),
    ModelSource(repo), bytes, layers = 27, tier = tier, label = label,
    draft = PackageFile(
        "models/MiniCPM5-15B-A2.5B-DSpark-Q4_0.gguf", draftSha, optional = true, bytes = 246_415_360L,
    ),
    expertsSha256 = expertsSha,
)

private const val MINI_Q40 = "minicpm5-15b-a2.5b-q40"
internal val miniCpm5 = listOf(
    miniCpm5Family.variant("minicpm5-15b-a2.5b-q3k-compact",
        miniCpm5Bundle(
            "Q3_K", "Q3_K Compact", Tier.Q3K_FAST, Description.MINICPM5_Q3K,
            "fengerhu1/MiniCPM5-15B-A2.5B-gguf-hexagon-q3k-compact", 7_072_318_825L,
            draftSha = "d47cd770da04163df462b7df816a8104bd594ac6e896ef05c8755a7650a15b9d",
            expertsSha = "eb5663e3e414b495edfbe570f3fff7969f4da447d4ec62403a85a8e40e22e839",
        ),
    ),
    miniCpm5Family.variant(MINI_Q40,
        miniCpm5Bundle(
            "Q4_0", "Q4_0", Tier.Q40_HIGH, Description.MINICPM5_Q40,
            "fengerhu1/MiniCPM5-15B-A2.5B-gguf-hexagon-q40", 8_877_180_247L,
            draftSha = "ffa0c3f52030a1ce8ade3624cef06e06b2139369204cfab62c690289e2309e57",
            expertsSha = "5073aaf8998ee7a9a44c11df236ce092807ae04ebee9e5f7b5b6261d7e213176",
        ),
        standardWeights(MINI_Q40, "Q4_K_M", Tier.Q40_HIGH, Description.MINICPM5_Q4KM_STD,
            "OpenBMB/MiniCPM5-15B-A2.5B-GGUF", "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
            9_115_883_936L, "488c46f0bade101980b841b1bddaeaf6"),
    ),
)

internal val miniCpmV47Family = ModelFamily("minicpm-v-4.7", "MiniCPM-V-4.7 35B-A3B")
internal val miniCpmV47 = listOf(
    miniCpmV47Family.variant("q2k-full",
        ExternalMoEPackage(
            "Q2_K", Description.V47_NPU, PackageFile("dense/minicpm47-q2kdense-q1exp-30tps.gguf"),
            ModelSource("fengerhu1/MiniCPM-V-4.7-35B-A3B-gguf-hexagon-q2k"), 12_085_731_803L,
            layers = 40, tier = Tier.Q2K_FAST, expertsDir = "experts",
            draft = PackageFile("dense/dspark-MiniCPM-V-4_7-q2k-q4km.gguf"),
        ),
        capabilities = ModelCapabilities(hybridGdn = true),
    ),
    miniCpmV47Family.variant("minicpm-v-4_7",
        ExternalMoEPackage(
            "Q3", Description.V47_NPU, PackageFile("minicpm47-les-hexagon.gguf"),
            ModelSource("fengerhu1/MiniCPM-V-4.7-35B-A3B-gguf-hexagon"), 19_315_173_512L,
            layers = 40, tier = Tier.Q3_HIGH,
            projector = PackageFile("mmproj-MiniCPM-V-4_7-real-f16-pad4320.gguf"),
            draft = PackageFile("dspark-MiniCPM-V-4_7-q8_0.gguf"),
        ),
        capabilities = ModelCapabilities(thinking = true, video = true, contextLimit = 4096),
    ),
)

internal val miniCpmO55Family = ModelFamily(
    "minicpm-o-5.5", "MiniCPM-o 5.5 35B-A3B",
    ModelCapabilities(
        thinking = true,
        video = true,
        supportsDuplex = true,
        minicpmvVersion = 55,
        contextLimit = LlamaEngine.MAX_LONG_CONTEXT_SIZE,
    ),
)

private fun miniCpmO55Bundle(
    quant: String,
    label: String,
    tier: Tier,
    bytes: Long,
    visionFile: String,
    audioFile: String,
    ttsFile: String,
) = ExternalMoEPackage(
    quant = quant,
    description = Description.V47_NPU,
    gguf = PackageFile("models/minicpm-o55-les-hexagon.gguf"),
    source = ModelSource(),
    totalBytes = bytes,
    layers = 40,
    tier = tier,
    label = label,
    projector = PackageFile(visionFile),
    draft = PackageFile(
        "models/dspark-MiniCPM-o-5_5-IQ4_NL.gguf",
        "b2bf233825e05e90294f7fc409a9c495758d6f36661e5d7f0af359dc1856412c",
        optional = true,
    ),
    expertsDir = "experts",
    audioFileName = audioFile,
    ttsFileName = ttsFile,
    projectorFileName = "tts/projector.gguf",
    token2wavDir = "token2wav-gguf",
)

internal val miniCpmO55 = listOf(
    miniCpmO55Family.variant(
        "minicpm-o-5_5-iq3-nl-g16",
        miniCpmO55Bundle(
            quant = "IQ3_NL_G16",
            label = "HQ3",
            tier = Tier.IQ3_PURE_NPU,
            bytes = 19_200_000_000L,
            visionFile = "vision/MiniCPM-o-5-vision-F16-pad4320.gguf",
            audioFile = "audio/MiniCPM-o-5-audio-Q8_0.gguf",
            ttsFile = "tts/MiniCPM-o-5-tts-Q8_0.gguf",
        ),
    ),
    miniCpmO55Family.variant(
        "minicpm-o-5_5-q3k",
        miniCpmO55Bundle(
            quant = "Q3_K",
            label = "Q3_K Compact",
            tier = Tier.Q3K_FAST,
            bytes = 21_500_000_000L,
            visionFile = "vision/MiniCPM-o-5-vision-F16.gguf",
            audioFile = "audio/MiniCPM-o-5-audio-F16.gguf",
            ttsFile = "tts/MiniCPM-o-5-tts-F16.gguf",
        ),
    ),
    miniCpmO55Family.variant(
        "minicpm-o-5_5-q40",
        miniCpmO55Bundle(
            quant = "Q4_0",
            label = "Q4_0",
            tier = Tier.Q40_HIGH,
            bytes = 26_500_000_000L,
            visionFile = "vision/MiniCPM-o-5-vision-F16.gguf",
            audioFile = "audio/MiniCPM-o-5-audio-F16.gguf",
            ttsFile = "tts/MiniCPM-o-5-tts-F16.gguf",
        ),
    ),
)
