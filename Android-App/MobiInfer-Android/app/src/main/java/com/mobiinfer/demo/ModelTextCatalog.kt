package com.mobiinfer.demo

import android.content.Context
import androidx.annotation.StringRes

/**
 * Strongly-typed catalog description keys.
 *
 * Pure Kotlin (no `R.string` reference in the enum itself) so `ModelInfo` stays
 * directly testable on the JVM, while [ModelTextCatalog.descriptionRes] maps
 * every key exhaustively to a compile-time `@StringRes` (no `getIdentifier()`
 * reflection, safe under resource shrinking).
 */
enum class ModelDescriptionKey(val resName: String) {
    LOCAL("local_import_label"),
    QWEN4_IQ2_NL_G16("model_desc_qwen4_iq2_nl_g16"),
    QWEN4_MIX23("model_desc_qwen4_mix23"),
    QWEN4_IQ3_NL_G16("model_desc_qwen4_iq3_nl_g16"),
    QWEN4_IQ4_NL("model_desc_qwen4_iq4_nl"),
    QWEN4_IQ5_NL_G16("model_desc_qwen4_iq5_nl_g16"),
    QWEN4_Q2K("model_desc_qwen4_q2k"),
    QWEN4_Q2K_STD("model_desc_qwen4_q2k_std"),
    QWEN4("model_desc_qwen4"),
    QWEN4_Q40("model_desc_qwen4_q40"),
    QWEN4_GSQ_RCO_Q3K("model_desc_qwen4_gsq_rco_q3k"),
    QWEN35_35B_Q2K("model_desc_qwen35_35b_q2k"),
    QWEN35_35B_Q2K_STD("model_desc_qwen35_35b_q2k_std"),
    QWEN35_35B_Q3KM("model_desc_qwen35_35b_q3km"),
    QWEN35_35B("model_desc_qwen35_35b"),
    MINICPM5_Q3K("model_desc_minicpm5_q3k"),
    MINICPM5_Q40("model_desc_minicpm5_q40"),
    MINICPM5_Q4KM_STD("model_desc_minicpm5_q4km_std"),
    MINICPM_O55_HQ3("model_desc_minicpm_o55_hq3"),
    MINICPM_O55_HQ4("model_desc_minicpm_o55_hq4"),
    V47_NPU("model_desc_v47_npu"),
    SAGE_A1_5("model_desc_sage_a1_5"),
    QWEN3_30B("model_desc_qwen3_30b"),
    QWEN3VL_4B("model_desc_qwen3vl_4b"),
    MOSS_FP16("model_desc_moss_fp16"),
    MOSS_Q4("model_desc_moss_q4"),
    KREA2_TURBO_Q4("model_desc_krea2_turbo_q4"),
    KREA2_RAW_Q4("model_desc_krea2_raw_q4"),
    QWEN4_Q2K_RETIRED("model_desc_qwen4_q2k_retired"),
    QWEN4_Q3K_RETIRED("model_desc_qwen4_q3k_retired"),
    QWEN4_Q40_RETIRED("model_desc_qwen4_q40_retired"),
    QWEN4_GSQ_RCO_Q3K_RETIRED("model_desc_qwen4_gsq_rco_q3k_retired"),
    MINIMAX_H3_PI15_Q4("model_desc_minimax_h3_pi15_q4"),
    QWEN4_Q4K_RETIRED("model_desc_qwen4_q4k_retired");

    companion object {
        private val BY_RES_NAME: Map<String, ModelDescriptionKey> = entries.associateBy { it.resName }

        fun fromResName(resName: String): ModelDescriptionKey? = BY_RES_NAME[resName]
    }
}

/**
 * Strongly-typed quantization tier chip label keys for multi-tier model families.
 */
enum class ModelTierLabelKey(val resName: String) {
    IQ2_PURE_NPU("model_tier_iq2_pure_npu"),
    MIX23_PURE_NPU("model_tier_mix23_pure_npu"),
    IQ3_PURE_NPU("model_tier_iq3_pure_npu"),
    IQ4_PURE_NPU("model_tier_iq4_pure_npu"),
    IQ5_PURE_NPU("model_tier_iq5_pure_npu"),
    Q2K_RETIRED("model_tier_q2k_retired"),
    Q3K_RETIRED("model_tier_q3k_retired"),
    Q40_RETIRED("model_tier_q40_retired"),
    GSQ_RCO_RETIRED("model_tier_gsq_rco_retired"),
    Q4K_RETIRED("model_tier_q4k_retired"),
    Q2K_FAST("model_tier_q2k_fast"),
    Q3K_FAST("model_tier_q3k_fast"),
    Q3K_BALANCED("model_tier_q3k_balanced"),
    Q3KM_BALANCED("model_tier_q3km_balanced"),
    Q3_HIGH("model_tier_q3_high"),
    Q40_HIGH("model_tier_q40_high"),
    Q4KM_HIGH("model_tier_q4km_high"),
    MAX_IQ("model_tier_max_iq");

    companion object {
        private val BY_RES_NAME: Map<String, ModelTierLabelKey> = entries.associateBy { it.resName }

        fun fromResName(resName: String): ModelTierLabelKey? = BY_RES_NAME[resName]
    }
}

/**
 * Compile-time safe resolver mapping domain text keys to `@StringRes` IDs.
 */
object ModelTextCatalog {
    @StringRes
    fun descriptionRes(key: ModelDescriptionKey): Int = when (key) {
        ModelDescriptionKey.LOCAL -> R.string.local_import_label
        ModelDescriptionKey.QWEN4_IQ2_NL_G16 -> R.string.model_desc_qwen4_iq2_nl_g16
        ModelDescriptionKey.QWEN4_MIX23 -> R.string.model_desc_qwen4_mix23
        ModelDescriptionKey.QWEN4_IQ3_NL_G16 -> R.string.model_desc_qwen4_iq3_nl_g16
        ModelDescriptionKey.QWEN4_IQ4_NL -> R.string.model_desc_qwen4_iq4_nl
        ModelDescriptionKey.QWEN4_IQ5_NL_G16 -> R.string.model_desc_qwen4_iq5_nl_g16
        ModelDescriptionKey.QWEN4_Q2K -> R.string.model_desc_qwen4_q2k
        ModelDescriptionKey.QWEN4_Q2K_STD -> R.string.model_desc_qwen4_q2k_std
        ModelDescriptionKey.QWEN4 -> R.string.model_desc_qwen4
        ModelDescriptionKey.QWEN4_Q40 -> R.string.model_desc_qwen4_q40
        ModelDescriptionKey.QWEN4_GSQ_RCO_Q3K -> R.string.model_desc_qwen4_gsq_rco_q3k
        ModelDescriptionKey.QWEN35_35B_Q2K -> R.string.model_desc_qwen35_35b_q2k
        ModelDescriptionKey.QWEN35_35B_Q2K_STD -> R.string.model_desc_qwen35_35b_q2k_std
        ModelDescriptionKey.QWEN35_35B_Q3KM -> R.string.model_desc_qwen35_35b_q3km
        ModelDescriptionKey.QWEN35_35B -> R.string.model_desc_qwen35_35b
        ModelDescriptionKey.MINICPM5_Q3K -> R.string.model_desc_minicpm5_q3k
        ModelDescriptionKey.MINICPM5_Q40 -> R.string.model_desc_minicpm5_q40
        ModelDescriptionKey.MINICPM5_Q4KM_STD -> R.string.model_desc_minicpm5_q4km_std
        ModelDescriptionKey.MINICPM_O55_HQ3 -> R.string.model_desc_minicpm_o55_hq3
        ModelDescriptionKey.MINICPM_O55_HQ4 -> R.string.model_desc_minicpm_o55_hq4
        ModelDescriptionKey.V47_NPU -> R.string.model_desc_v47_npu
        ModelDescriptionKey.SAGE_A1_5 -> R.string.model_desc_sage_a1_5
        ModelDescriptionKey.QWEN3_30B -> R.string.model_desc_qwen3_30b
        ModelDescriptionKey.QWEN3VL_4B -> R.string.model_desc_qwen3vl_4b
        ModelDescriptionKey.MOSS_FP16 -> R.string.model_desc_moss_fp16
        ModelDescriptionKey.MOSS_Q4 -> R.string.model_desc_moss_q4
        ModelDescriptionKey.KREA2_TURBO_Q4 -> R.string.model_desc_krea2_turbo_q4
        ModelDescriptionKey.KREA2_RAW_Q4 -> R.string.model_desc_krea2_raw_q4
        ModelDescriptionKey.QWEN4_Q2K_RETIRED -> R.string.model_desc_qwen4_q2k_retired
        ModelDescriptionKey.QWEN4_Q3K_RETIRED -> R.string.model_desc_qwen4_q3k_retired
        ModelDescriptionKey.QWEN4_Q40_RETIRED -> R.string.model_desc_qwen4_q40_retired
        ModelDescriptionKey.QWEN4_GSQ_RCO_Q3K_RETIRED -> R.string.model_desc_qwen4_gsq_rco_q3k_retired
        ModelDescriptionKey.MINIMAX_H3_PI15_Q4 -> R.string.model_desc_minimax_h3_pi15_q4
        ModelDescriptionKey.QWEN4_Q4K_RETIRED -> R.string.model_desc_qwen4_q4k_retired
    }

    @StringRes
    fun tierLabelRes(key: ModelTierLabelKey): Int = when (key) {
        ModelTierLabelKey.IQ2_PURE_NPU -> R.string.model_tier_iq2_pure_npu
        ModelTierLabelKey.MIX23_PURE_NPU -> R.string.model_tier_mix23_pure_npu
        ModelTierLabelKey.IQ3_PURE_NPU -> R.string.model_tier_iq3_pure_npu
        ModelTierLabelKey.IQ4_PURE_NPU -> R.string.model_tier_iq4_pure_npu
        ModelTierLabelKey.IQ5_PURE_NPU -> R.string.model_tier_iq5_pure_npu
        ModelTierLabelKey.Q2K_RETIRED -> R.string.model_tier_q2k_retired
        ModelTierLabelKey.Q3K_RETIRED -> R.string.model_tier_q3k_retired
        ModelTierLabelKey.Q40_RETIRED -> R.string.model_tier_q40_retired
        ModelTierLabelKey.GSQ_RCO_RETIRED -> R.string.model_tier_gsq_rco_retired
        ModelTierLabelKey.Q4K_RETIRED -> R.string.model_tier_q4k_retired
        ModelTierLabelKey.Q2K_FAST -> R.string.model_tier_q2k_fast
        ModelTierLabelKey.Q3K_FAST -> R.string.model_tier_q3k_fast
        ModelTierLabelKey.Q3K_BALANCED -> R.string.model_tier_q3k_balanced
        ModelTierLabelKey.Q3KM_BALANCED -> R.string.model_tier_q3km_balanced
        ModelTierLabelKey.Q3_HIGH -> R.string.model_tier_q3_high
        ModelTierLabelKey.Q40_HIGH -> R.string.model_tier_q40_high
        ModelTierLabelKey.Q4KM_HIGH -> R.string.model_tier_q4km_high
        ModelTierLabelKey.MAX_IQ -> R.string.model_tier_max_iq
    }

    fun resolveDescription(context: Context, descriptionResName: String): String {
        val key = ModelDescriptionKey.fromResName(descriptionResName)
        return if (key != null) context.getString(descriptionRes(key)) else descriptionResName
    }

    fun resolveTierLabel(context: Context, key: ModelTierLabelKey): String =
        context.getString(tierLabelRes(key))
}
