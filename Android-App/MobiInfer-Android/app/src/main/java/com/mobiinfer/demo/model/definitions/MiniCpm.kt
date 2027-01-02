package com.mobiinfer.demo.model.definitions

import com.mobiinfer.demo.LlamaEngine
import com.mobiinfer.demo.ModelDescriptionKey as Description
import com.mobiinfer.demo.ModelTierLabelKey as Tier
import com.mobiinfer.demo.model.DuplexVisionFiles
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

// The Crown HQ3 and HQ4 SHA256SUMS agree on these paths. The expert shards remain tier-specific.
internal val miniCpmO55SharedSidecarSha256 = mapOf(
    "audio/MiniCPM-o-5-audio-F16.gguf" to "0e2c176c9d5887867c21fdf0a42628d376fbea1be0b76ac6edd60a8ebcf76d91",
    "audio/MiniCPM-o-5-audio-Q8_0.gguf" to "ce07f1bdf02816139c54da7147702d6de7fb1c52cb685fe69ed3e7c9cb86edf7",
    "models/dspark-MiniCPM-o-5_5-IQ4_NL.gguf" to "d7ee9317f5038f5575d7f9fd3b0a02aebe737b19b38a5bdc183696171c53f6b3",
    "token2wav-gguf/causal_hift-F16.gguf" to "f32bfdf0c54aaf79ed79c8cdf1f3ef9c1623c2aae91affa8c405b58e04032d94",
    "token2wav-gguf/causal_hift.gguf" to "565302876f0e48fff3ecb7eaf59e652d653992978141b73d408c467c4cca903f",
    "token2wav-gguf/encoder-F16.gguf" to "4939fec354383bcfc9f82cf3741a7fb8057e122a0aa7edf6c38f88ed0740e300",
    "token2wav-gguf/encoder-Q8_0.gguf" to "29bb95afe111578fe9684be312a5f1a096224bd2d569bae9b2f0c26d0dd3bb96",
    "token2wav-gguf/encoder.gguf" to "3ec527da094c1a4962dd2f0a4b5491ab0cc8b98e435c0064cd1f490a532176cf",
    "token2wav-gguf/flow_extra-Q8_0.gguf" to "76ce93e5bf2db59f3923254c5ef40413db1625adb3f659252b7a355576d82721",
    "token2wav-gguf/flow_extra.gguf" to "a3497cb07a4f867fa9d89a289cb77ecc56589b904e15ea7bdef34630c65089c6",
    "token2wav-gguf/flow_matching-F16.gguf" to "b0099c93c79cd9f3db8a546a7a42ab150a009e63d3759bf72db1f0627f568c2f",
    "token2wav-gguf/flow_matching-Q8_0.gguf" to "b07ea6e10166ba0809209bdccd20b28ad96f0931f57154b30a54c18f6e17613c",
    "token2wav-gguf/flow_matching.gguf" to "d611b3231187a45e616419eb92f0663d35cd705c3e3c2cccb03fd1202398d9b1",
    "token2wav-gguf/hifigan2.gguf" to "0bd284aeef621d7ad94abba9005be8dd232060e1ef830a64fc0edf76a1eb7b85",
    "token2wav-gguf/prompt_bundle_en/prompt_cache.gguf" to "c1cef5f50caeaa8f696f42aa2e5615eff820eb829ab35ed937a291c475ef6780",
    "token2wav-gguf/prompt_bundle_en/prompt_mel_btc_f32.bin" to "e2ba9eb730a01a3953cfbbab13be2c9a93bffbb719344095d4ec2180da72ff2e",
    "token2wav-gguf/prompt_bundle_en/prompt_meta.json" to "7b15e79fbd37684b0410564d4cd75151bc2a0bfcef27f6196baec24ff68b5f8a",
    "token2wav-gguf/prompt_bundle_en/prompt_tokens_i32.bin" to "7fcea41d99dadef8847d266b149bce21832cc370afe80b35cf0822c0e8362b1c",
    "token2wav-gguf/prompt_bundle_en/spk_f32.bin" to "9e3ea57df2144541b0fb6af28732ba1054b5cb5cbe8d56cbb2441e335c3bd922",
    "token2wav-gguf/prompt_bundle_zh/prompt_mel_btc_f32.bin" to "20eedc9803ae93ac0e6d498a78a6f86f11a9c31ab33aae52e5cc7cdb88296b8e",
    "token2wav-gguf/prompt_bundle_zh/prompt_meta.json" to "0a95ff07e0fe9ea7bcc9f42ba897aba3968c018d8731ae10db3c1312b8976953",
    "token2wav-gguf/prompt_bundle_zh/prompt_tokens_i32.bin" to "3f6f4ab073af17618ddc1d166b238565e187b469ac0e37ac87ad6b91df5de94f",
    "token2wav-gguf/prompt_bundle_zh/spk_f32.bin" to "10f01a77f1a17bc69ff674854a86c50b16745fa1e0aa487883168115c1f335d6",
    "token2wav-gguf/prompt_cache-nt2.gguf" to "4dd161545d21fa2b34e34bdf631e342698d45e8d6146f0bb6aa95b48bff14616",
    "token2wav-gguf/prompt_cache-nt3.gguf" to "2f68f93eee83d63b2df6409b9d0c363ebea0d2f41e97bb17919b8ff3a4da492a",
    "token2wav-gguf/prompt_cache-nt4.gguf" to "eef8f3ae4f7f13d15c062066d32a4226076628d427e79ce10e40ee5c91737e82",
    "token2wav-gguf/prompt_cache-nt6.gguf" to "eb12e757992b5a69a68573103727653d0095dd47f26fe02dc36092b61436f20e",
    "token2wav-gguf/prompt_cache.gguf" to "4e7e820320ccd013245b824e7a67477b14788f9bf1e3401e0d0a279bf5c23d1a",
    "token2wav-gguf/prompt_mel_btc_f32.bin" to "20eedc9803ae93ac0e6d498a78a6f86f11a9c31ab33aae52e5cc7cdb88296b8e",
    "token2wav-gguf/prompt_tokens_i32.bin" to "3f6f4ab073af17618ddc1d166b238565e187b469ac0e37ac87ad6b91df5de94f",
    "token2wav-gguf/spk_f32.bin" to "10f01a77f1a17bc69ff674854a86c50b16745fa1e0aa487883168115c1f335d6",
    "tts/MiniCPM-o-5-tts-F16.gguf" to "f5748f3291492b5889be6695597e53b6edc4eb63a4534e2abeef3ac2ae3c34c7",
    "tts/MiniCPM-o-5-tts-Q8_0.gguf" to "7eca7e6c06bb1e799b18970cf7d30430bee7ba166ab84cbcd4e95355e56636fc",
    "tts/projector.gguf" to "dc6b04bd482bdbb0916b5ae095a76badf63d24959d67a654566e8fe0bb448701",
    "vision/MiniCPM-o-5-vision-4x-F16-pad4320.gguf" to "33d3109b8d4787a20ed781db7815bded1a97c11b0214c6070ea67ef0ba8ff744",
    "vision/MiniCPM-o-5-vision-4x-F16.gguf" to "976f0c66df0c9403521ae04bebb05ede80bfb46f7da1fd5c83a12d76b58f5aa9",
    "vision/MiniCPM-o-5-vision-4x-Q8_0-pad4320.gguf" to "484857f50d9354a5c6f5d5d45924a953e8058835dc29fe25d7b379c621b40be1",
    "vision/MiniCPM-o-5-vision-F16-pad4320.gguf" to "9875ba405135b7b98787fde5290008e17e5d8b08ae56bcd88a884487200e6d94",
    "vision/MiniCPM-o-5-vision-F16.gguf" to "6f71732d7d919ec4a9ec1973a9d658e519be80555072771827fc87f45059bd5d",
    "vision/MiniCPM-o-5-vision-Q8_0-pad4320.gguf" to "28689a7736562b1936bf0056432f89f1bb66a469aaac78a5a4361ca3a904e0e2",
)

internal const val MINICPM_O55_OFFICIAL_HF_REPO = "IPADS-SAI/MiniCPM-o-5.5-MobiInfer"

// Slim phone-runtime sidecar set for HQ3/HQ4 downloads (both HF and ModelScope).
// Keeps both Chinese default (prompt_cache-nt4 + prompt_bundle_zh) and Natural English
// (prompt_bundle_en/prompt_cache.gguf) voice presets while excluding redundant F32/F16
// backups, 4x/legacy vision variants, hifigan2.gguf, and unused prompt_cache variants
// (~6.9 GB saved per download). miniCpmO55SharedSidecarSha256 above retains all 40
// hashes for legacy sidecar sharing.
internal val miniCpmO55SlimBundleSidecars: List<PackageFile> = listOf(
    "models/dspark-MiniCPM-o-5_5-IQ4_NL.gguf" to "shared/dspark-MiniCPM-o-5_5-IQ4_NL.gguf",
    "vision/MiniCPM-o-5-vision-Q8_0-pad4320.gguf" to "shared/vision/MiniCPM-o-5-vision-Q8_0-pad4320.gguf",
    "vision/MiniCPM-o-5-vision-F16-pad4320.gguf" to "shared/vision/MiniCPM-o-5-vision-F16-pad4320.gguf",
    "audio/MiniCPM-o-5-audio-Q8_0.gguf" to "shared/audio/MiniCPM-o-5-audio-Q8_0.gguf",
    "tts/MiniCPM-o-5-tts-Q8_0.gguf" to "shared/tts/MiniCPM-o-5-tts-Q8_0.gguf",
    "tts/projector.gguf" to "shared/tts/projector.gguf",
    "token2wav-gguf/encoder-Q8_0.gguf" to "shared/token2wav-gguf/encoder-Q8_0.gguf",
    "token2wav-gguf/flow_matching-Q8_0.gguf" to "shared/token2wav-gguf/flow_matching-Q8_0.gguf",
    "token2wav-gguf/flow_extra-Q8_0.gguf" to "shared/token2wav-gguf/flow_extra-Q8_0.gguf",
    "token2wav-gguf/causal_hift-F16.gguf" to "shared/token2wav-gguf/causal_hift-F16.gguf",
    "token2wav-gguf/prompt_cache-nt4.gguf" to "shared/token2wav-gguf/prompt_cache-nt4.gguf",
    "token2wav-gguf/prompt_bundle_en/prompt_cache.gguf" to "shared/token2wav-gguf/prompt_bundle_en/prompt_cache.gguf",
    "token2wav-gguf/prompt_bundle_zh/prompt_mel_btc_f32.bin" to "shared/token2wav-gguf/prompt_bundle_zh/prompt_mel_btc_f32.bin",
    "token2wav-gguf/prompt_bundle_zh/prompt_meta.json" to "shared/token2wav-gguf/prompt_bundle_zh/prompt_meta.json",
    "token2wav-gguf/prompt_bundle_zh/prompt_tokens_i32.bin" to "shared/token2wav-gguf/prompt_bundle_zh/prompt_tokens_i32.bin",
    "token2wav-gguf/prompt_bundle_zh/spk_f32.bin" to "shared/token2wav-gguf/prompt_bundle_zh/spk_f32.bin",
).map { (localPath, hfPath) ->
    PackageFile(
        path = localPath,
        sha256 = miniCpmO55SharedSidecarSha256.getValue(localPath),
        hfPath = hfPath,
    )
}

private val miniCpmO55DuplexVision = DuplexVisionFiles(
    fastQ8 = "vision/MiniCPM-o-5-vision-Q8_0-pad4320.gguf",
    paddedF16 = "vision/MiniCPM-o-5-vision-F16-pad4320.gguf",
    legacyF16 = "vision/MiniCPM-o-5-vision-F16.gguf",
)

private fun miniCpmO55Bundle(
    quant: String,
    label: String,
    tier: Tier,
    bytes: Long,
    visionFile: String,
    audioFile: String,
    ttsFile: String,
    description: Description = Description.V47_NPU,
    crownRepoTier: String? = null,
    expertsSha: String? = null,
) = ExternalMoEPackage(
    quant = quant,
    description = description,
    gguf = PackageFile(
        "models/minicpm-o55-les-hexagon.gguf",
        crownRepoTier?.let { "cdd2dc4725005cbd057756e4bcccc3501966e4f022e6eae1cd10da2d5a37c686" },
        bytes = crownRepoTier?.let { 1_639_538_688L },
        hfPath = crownRepoTier?.let { "$it/minicpm-o-5.5-trunk.gguf" },
    ),
    source = ModelSource(
        msRepo = crownRepoTier?.let { "fengerhu1/MiniCPM-o-5_5-35B-A3B-gguf-$it" },
        hfRepo = crownRepoTier?.let { MINICPM_O55_OFFICIAL_HF_REPO },
        hfSubdir = crownRepoTier,
    ),
    totalBytes = bytes,
    layers = 40,
    tier = tier,
    label = label,
    projector = PackageFile(
        visionFile, crownRepoTier?.let { miniCpmO55SharedSidecarSha256.getValue(visionFile) },
        bytes = crownRepoTier?.let { 1_121_189_888L },
        hfPath = crownRepoTier?.let { "shared/$visionFile" },
    ),
    draft = PackageFile(
        "models/dspark-MiniCPM-o-5_5-IQ4_NL.gguf",
        if (crownRepoTier == null) "b2bf233825e05e90294f7fc409a9c495758d6f36661e5d7f0af359dc1856412c"
        else miniCpmO55SharedSidecarSha256.getValue("models/dspark-MiniCPM-o-5_5-IQ4_NL.gguf"),
        optional = true,
        bytes = crownRepoTier?.let { 230_027_264L },
        hfPath = crownRepoTier?.let { "shared/dspark-MiniCPM-o-5_5-IQ4_NL.gguf" },
    ),
    expertsDir = "experts",
    expertsSha256 = expertsSha,
    bundleSidecars = if (crownRepoTier != null) miniCpmO55SlimBundleSidecars else emptyList(),
    audioFileName = audioFile,
    ttsFileName = ttsFile,
    projectorFileName = "tts/projector.gguf",
    token2wavDir = "token2wav-gguf",
    duplexVisionFiles = miniCpmO55DuplexVision,
)

internal val miniCpmO55 = listOf(
    miniCpmO55Family.variant(
        "minicpm-o-5_5-iq3-nl-g16",
        miniCpmO55Bundle(
            quant = "IQ3_NL_G16",
            label = "HQ3",
            tier = Tier.IQ3_PURE_NPU,
            bytes = 19_896_700_823L,
            visionFile = "vision/MiniCPM-o-5-vision-F16-pad4320.gguf",
            audioFile = "audio/MiniCPM-o-5-audio-Q8_0.gguf",
            ttsFile = "tts/MiniCPM-o-5-tts-Q8_0.gguf",
            description = Description.MINICPM_O55_HQ3,
            crownRepoTier = "hq3",
            expertsSha = "015ee07fe45e77bbba9d680190a9d8383fa80231f54674ba55fd1e53e2438f8d",
        ),
    ),
    miniCpmO55Family.variant(
        "minicpm-o-5_5-iq4-nl",
        miniCpmO55Bundle(
            quant = "IQ4_NL",
            label = "HQ4",
            tier = Tier.IQ4_PURE_NPU,
            bytes = 23_923_232_251L,
            visionFile = "vision/MiniCPM-o-5-vision-F16-pad4320.gguf",
            audioFile = "audio/MiniCPM-o-5-audio-Q8_0.gguf",
            ttsFile = "tts/MiniCPM-o-5-tts-Q8_0.gguf",
            description = Description.MINICPM_O55_HQ4,
            crownRepoTier = "hq4",
            expertsSha = "f9ea396d78b0fed09bbdab157a2ecf8ad482d0b075dcb5cf49e250ec0fa33d93",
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
