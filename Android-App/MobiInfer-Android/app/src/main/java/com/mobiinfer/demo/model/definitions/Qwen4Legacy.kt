package com.mobiinfer.demo.model.definitions

import com.mobiinfer.demo.ModelDescriptionKey
import com.mobiinfer.demo.ModelTierLabelKey
import com.mobiinfer.demo.model.ModelVariant
import com.mobiinfer.demo.model.PackageFile

// Existing installations only. Old DFlash2 and projector files are optional and unpinned.
private val legacyDraft = PackageFile("models/Qwen4-35B-A3B-Dflash2-Q4_0.gguf", optional = true)
private val legacyProjector = qwen4Projector.copy(sha256 = null, bytes = null)

private fun legacy(
    id: String,
    label: String,
    quant: String,
    tier: ModelTierLabelKey,
    description: ModelDescriptionKey,
    totalBytes: Long,
    projector: PackageFile? = legacyProjector,
    standard: Boolean = false,
) = ModelVariant(
    qwen4Family, id, retired = true,
    packages = buildList {
        add(qwen4Hexagon(
            label, quant, tier, description, totalBytes, legacyDraft,
            repo = null, expertsSha256 = null, projector = projector,
        ))
        if (standard) add(qwen4Standard(id, retired = true))
    },
)

internal val qwen4Legacy = listOf(
    legacy("qwen4-35b-a3b-q2k", "Q2_K", "Q2_K", ModelTierLabelKey.Q2K_RETIRED,
        ModelDescriptionKey.QWEN4_Q2K_RETIRED, 25_504_863_028L, standard = true),
    legacy("qwen4-35b-a3b", "Q3_K Compact", "Q3_K", ModelTierLabelKey.Q3K_RETIRED,
        ModelDescriptionKey.QWEN4_Q3K_RETIRED, 28_936_224_386L),
    legacy("qwen4-35b-a3b-q40", "Q4_0", "Q4_0", ModelTierLabelKey.Q40_RETIRED,
        ModelDescriptionKey.QWEN4_Q40_RETIRED, 33_245_277_855L),
    legacy("qwen4-35b-a3b-gsq-rco-q3k", "Max IQ · GSQ-RCO", "Q3_K", ModelTierLabelKey.GSQ_RCO_RETIRED,
        ModelDescriptionKey.QWEN4_GSQ_RCO_Q3K_RETIRED, 28_986_894_129L),
    legacy("qwen4-35b-a3b-q4k", "Q4_K", "Q4_K", ModelTierLabelKey.Q4K_RETIRED,
        ModelDescriptionKey.QWEN4_Q4K_RETIRED, 34_737_929_722L, projector = null),
)
