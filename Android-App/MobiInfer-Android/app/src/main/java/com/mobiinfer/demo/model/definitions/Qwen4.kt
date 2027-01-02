package com.mobiinfer.demo.model.definitions

import com.mobiinfer.demo.ModelDescriptionKey
import com.mobiinfer.demo.ModelTierLabelKey
import com.mobiinfer.demo.model.ExternalMoEPackage
import com.mobiinfer.demo.model.ModelCapabilities
import com.mobiinfer.demo.model.ModelFamily
import com.mobiinfer.demo.model.ModelSource
import com.mobiinfer.demo.model.PackageFile
import com.mobiinfer.demo.model.variant

internal val qwen4Family = ModelFamily(
    id = "qwen4-35b-a3b",
    title = "Qwen4-35B-A3B",
    capabilities = ModelCapabilities(
        hybridGdn = true,
        thinking = true,
        ultraLongContext = true,
        streamingMillionContext = true,
    ),
    imageTokens = 64..1024,
    imageScale = 1f,
)

internal const val QWEN4_OFFICIAL_HF_REPO = "IPADS-SAI/Qwen4-35B-A3B-MobiInfer"

// Both ModelScope paths publish the exact same v36 draft as HuggingFace shared/Qwen4-35B-A3B-DFlashSpine-v36.gguf.
private fun dFlashSpine(tier: String) = PackageFile(
    "models/Qwen4-35B-A3B-DFlashSpine-$tier.gguf",
    sha256 = "2c257e824c745217f60f652a453d5ec7073419f1b02eeecf5c45eca819919793",
    bytes = 347_373_728L,
    hfPath = "shared/Qwen4-35B-A3B-DFlashSpine-v36.gguf",
)
private val draftIQ2 = dFlashSpine("IQ2")
private val draftIQ4 = dFlashSpine("IQ4")
internal val qwen4Projector = PackageFile(
    "models/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf",
    "9fefdcf7665ecb98cb390596b375f3f4ecd32a2da25eabaa3aad08a261ecc50e",
    optional = true,
    bytes = 489_748_896L,
    hfPath = "shared/mmproj-Qwen4-35B-A3B-Q8_0-pad4320.gguf",
)

internal fun qwen4Hexagon(
    label: String,
    quant: String,
    tier: ModelTierLabelKey,
    description: ModelDescriptionKey,
    totalBytes: Long,
    draft: PackageFile,
    repo: String?,
    expertsSha256: String?,
    projector: PackageFile? = qwen4Projector,
    hfTier: String? = null,
) = ExternalMoEPackage(
    label = label, quant = quant, tier = tier, description = description,
    totalBytes = totalBytes, draft = draft, projector = projector,
    source = ModelSource(
        msRepo = repo,
        hfRepo = hfTier?.let { QWEN4_OFFICIAL_HF_REPO },
        hfSubdir = hfTier,
    ),
    expertsSha256 = expertsSha256,
    gguf = PackageFile(
        "models/qwen4-les-hexagon.gguf",
        hfPath = hfTier?.let { "$it/qwen4-35b-a3b-trunk.gguf" },
    ),
    layers = 40,
    bundleSidecars = if (hfTier != null) listOfNotNull(draft, projector) else emptyList(),
)

internal fun qwen4Standard(id: String, retired: Boolean) = standardWeights(
    id, "Q2_K",
    if (retired) ModelTierLabelKey.Q2K_RETIRED else ModelTierLabelKey.Q2K_FAST,
    if (retired) ModelDescriptionKey.QWEN4_Q2K_RETIRED else ModelDescriptionKey.QWEN4_Q2K_STD,
    repo = if (retired) "" else "fengerhu1/Qwen4-35B-A3B-gguf-q2k",
    file = "Qwen4-35B-A3B-Q2_K.gguf", bytes = 23_787_228_384L,
    md5 = if (retired) null else "fbdb0e4170eaae36177d1a0267c01c13",
)

internal const val QWEN4_DEFAULT_ID = "qwen4-35b-a3b-iq2-nl-g16"

internal val qwen4 = listOf(
    qwen4Family.variant(QWEN4_DEFAULT_ID,
        qwen4Hexagon(
            "HQ2", "IQ2_NL_G16", ModelTierLabelKey.IQ2_PURE_NPU, ModelDescriptionKey.QWEN4_IQ2_NL_G16,
            24_277_479_397L, draftIQ2,
            repo = "fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq2-nl-g16",
            expertsSha256 = "d2e12b9fcd24dcad716c278fc46546409b5bf9f489a416c05658b2b9fd816e8e",
            hfTier = "hq2",
        ),
        qwen4Standard(QWEN4_DEFAULT_ID, retired = false),
    ),
    qwen4Family.variant("qwen4-35b-a3b-mix23",
        // 12 sensitive layers use IQ3, the other 28 use IQ2. The repo slug is mix12.
        qwen4Hexagon(
            "Mix23 · HQ2+HQ3", "IQ2_IQ3_MIX23", ModelTierLabelKey.MIX23_PURE_NPU, ModelDescriptionKey.QWEN4_MIX23,
            25_485_435_430L, draftIQ2,
            repo = "fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq2-iq3-mix12",
            expertsSha256 = "23a68b9c83b6b0c3de21540a21bc24cfaaa8d9adf20c43840e778afa93d6bb89",
            hfTier = "mix23",
        ),
    ),
    qwen4Family.variant("qwen4-35b-a3b-iq3-nl-g16",
        qwen4Hexagon(
            "HQ3", "IQ3_NL_G16", ModelTierLabelKey.IQ3_PURE_NPU, ModelDescriptionKey.QWEN4_IQ3_NL_G16,
            28_304_010_907L, draftIQ4,
            repo = "fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq3-nl-g16",
            expertsSha256 = "89177bad60ff3da5a56e70e2fc9432ac894175dd16023f760a1ef1ada00071c4",
            hfTier = "hq3",
        ),
    ),
    qwen4Family.variant("qwen4-35b-a3b-iq4-nl",
        qwen4Hexagon(
            "HQ4", "IQ4_NL", ModelTierLabelKey.IQ4_PURE_NPU, ModelDescriptionKey.QWEN4_IQ4_NL,
            32_330_537_853L, draftIQ4,
            repo = "fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq4-nl",
            expertsSha256 = "0cfd2a0307293c9ce229b96b3e660671fe216d64039bb14c916062e76efd4ff2",
            hfTier = "hq4",
        ),
    ),
    qwen4Family.variant("qwen4-35b-a3b-iq5-nl-g16",
        qwen4Hexagon(
            "HQ5", "IQ5_NL_G16", ModelTierLabelKey.IQ5_PURE_NPU, ModelDescriptionKey.QWEN4_IQ5_NL_G16,
            38_917_773_246L, draftIQ4,
            repo = "fengerhu1/Qwen4-35B-A3B-gguf-hexagon-iq5-nl-g16",
            expertsSha256 = "70aa258c6791a1d30e99a11470bb6354d761160fa0b8f38f86622546d6914d9e",
            hfTier = "hq5",
        ),
    ),
)
