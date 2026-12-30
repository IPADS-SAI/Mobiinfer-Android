package com.mobiinfer.demo.model.definitions

import com.mobiinfer.demo.ModelDescriptionKey as Description
import com.mobiinfer.demo.ModelTierLabelKey as Tier
import com.mobiinfer.demo.RuntimeBackend
import com.mobiinfer.demo.model.ExternalMoEPackage
import com.mobiinfer.demo.model.ModelCapabilities
import com.mobiinfer.demo.model.ModelFamily
import com.mobiinfer.demo.model.ModelSource
import com.mobiinfer.demo.model.PackageFile
import com.mobiinfer.demo.model.StandardGgufPackage
import com.mobiinfer.demo.model.singleModel
import com.mobiinfer.demo.model.variant

/** A portable alternative must never share a directory with the tiled NPU bundle. */
internal fun standardWeights(
    id: String, quant: String, tier: Tier, description: Description,
    repo: String, file: String, bytes: Long, md5: String?,
) = StandardGgufPackage(
    quant, description, PackageFile(file, bytes = bytes, md5 = md5),
    ModelSource(repo), tier, storageDir = "$id-std",
)

internal val qwen35Family = ModelFamily(
    "qwen35-35b-a3b", "Qwen3.5-35B-A3B",
    ModelCapabilities(hybridGdn = true, thinking = true, ultraLongContext = true),
    imageTokens = 1024..1024, imageScale = 1f,
)

// The Q2 and Q3 bundles have an additional MTP shard. Q4 has 40 shards.
private fun qwen35Bundle(
    quant: String, tier: Tier, description: Description, repo: String, layers: Int, bytes: Long,
) = ExternalMoEPackage(
    quant, description, PackageFile("models/qwen35-les-hexagon.gguf"),
    ModelSource(repo), bytes, layers, tier,
    projector = PackageFile("models/mmproj-Qwen3.5-35B-A3B-Q8_0.gguf"),
    draft = PackageFile(
        "models/dspark-Qwen3.5-35B-A3B-Q4_0.gguf",
        "cc45c63cc2de3d00a2f787af458ccdbee3fc98f5c8604ac4fda4fdaf0101966f",
        optional = true,
    ),
)

private const val QWEN35_Q2 = "qwen35-35b-a3b-q2k"
internal val qwen35 = listOf(
    qwen35Family.variant(QWEN35_Q2,
        qwen35Bundle("Q2_K", Tier.Q2K_FAST, Description.QWEN35_35B_Q2K,
            "fengerhu1/Qwen3.5-35B-A3B-gguf-hexagon-q2k", 41, 14_865_566_116L),
        standardWeights(QWEN35_Q2, "Q2_K", Tier.Q2K_FAST, Description.QWEN35_35B_Q2K_STD,
            "fengerhu1/Qwen3.5-35B-A3B-gguf-q2k", "Qwen3.5-35B-A3B-Q2_K.gguf",
            13_247_182_592L, "8b1a05e45e893cd88d66dc43b85fe298"),
    ),
    qwen35Family.variant("qwen35-35b-a3b-q3km",
        qwen35Bundle("Q3_K_M", Tier.Q3KM_BALANCED, Description.QWEN35_35B_Q3KM,
            "fengerhu1/Qwen3.5-35B-A3B-gguf-hexagon-q3km", 41, 20_246_758_210L),
    ),
    qwen35Family.variant("qwen35-35b-a3b",
        qwen35Bundle("Q4_K_M", Tier.Q4KM_HIGH, Description.QWEN35_35B,
            "fengerhu1/Qwen3.5-35B-A3B-gguf-hexagon", 40, 24_873_673_131L),
    ),
)

internal const val PORTABLE_DEFAULT_ID = "qwen3-vl-4b-instruct"

internal val singleModels = listOf(
    singleModel("sage-a1.5", "Sage-A1.5 35B-A3B",
        ExternalMoEPackage(
            "Q4_K_M", Description.SAGE_A1_5, PackageFile("models/sage-a1.5-les-hexagon.gguf"),
            ModelSource("fengerhu1/Sage-A1.5-gguf-hexagon"), 24_862_408_763L, layers = 41,
            projector = PackageFile("models/Sage-A1.5-mmproj.gguf"),
            draft = PackageFile(
                "models/dspark-Sage-A1.5-Q4_0.gguf",
                "18a975aa78b09d7775910d1592519ce466f714f5e0572395d70efdc867b83373",
                optional = true,
            ),
        ),
        ModelCapabilities(hybridGdn = true, thinking = true),
        imageTokens = 1024..1024, imageScale = 1f,
    ),
    singleModel("qwen3-30b-a3b", "Qwen3-30B-A3B",
        ExternalMoEPackage(
            "Q4_K_M", Description.QWEN3_30B, PackageFile("models/qwen3-30b-a3b-les-hexagon.gguf"),
            ModelSource("fengerhu1/Qwen3-30B-A3B-gguf-hexagon"), 20_331_058_440L, layers = 48,
        ),
        ModelCapabilities(thinking = true, fixedExpertWindow = true),
    ),
    singleModel(PORTABLE_DEFAULT_ID, "Qwen3-VL-4B",
        StandardGgufPackage(
            "Q4_K_M", Description.QWEN3VL_4B,
            PackageFile("Qwen3VL-4B-Instruct-Q4_K_M.gguf", bytes = 2_497_281_664L),
            ModelSource("Qwen/Qwen3-VL-4B-Instruct-GGUF"),
            projector = PackageFile("mmproj-Qwen3VL-4B-Instruct-F16.gguf", bytes = 836_180_256L),
            backends = setOf(RuntimeBackend.NPU_HEXAGON, RuntimeBackend.GPU_VULKAN, RuntimeBackend.CPU),
        ),
        ModelCapabilities(v75ExtendedContext = true),
    ),
)
