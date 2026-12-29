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
    QWEN4_Q4K_RETIRED("model_desc_qwen4_q4k_retired"),
    FLUX2_KLEIN_4B("model_desc_flux2_klein_4b"),
    FLUX2_KLEIN_4B_Q40("model_desc_flux2_klein_4b_q40"),
    FLUX2_KLEIN_9B("model_desc_flux2_klein_9b"),
    FLUX3_IMAGE_KLEIN("model_desc_flux3_image_klein"),
    FLUX3_IMAGE_KLEIN_Q40("model_desc_flux3_image_klein_q40"),
    KREA_2_TURBO("model_desc_krea_2_turbo"),
    MINICPM5("model_desc_minicpm5"),
    MINICPM5_2B("model_desc_minicpm5_2b"),
    MOSS_Q40("model_desc_moss_q40"),
    NITROFUSION_2_Q40("model_desc_nitrofusion_2_q40"),
    QWEN_IMAGE_2_1("model_desc_qwen_image_2_1"),
    QWEN_IMAGE_2_1_TURBO("model_desc_qwen_image_2_1_turbo"),
    V4("model_desc_v4"),
    V46("model_desc_v46"),
    VOXCPM2("model_desc_voxcpm2"),
    WAN21_T2V_1_3B("model_desc_wan21_t2v_1_3b"),
    WAN22_TI2V_5B_TURBO("model_desc_wan22_ti2v_5b_turbo"),
    Z_IMAGE_TURBO("model_desc_z_image_turbo"),
    Z_IMAGE_TURBO_Q40("model_desc_z_image_turbo_q40");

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
        ModelDescriptionKey.QWEN4_Q4K_RETIRED -> R.string.model_desc_qwen4_q4k_retired
        ModelDescriptionKey.FLUX2_KLEIN_4B -> R.string.model_desc_flux2_klein_4b
        ModelDescriptionKey.FLUX2_KLEIN_4B_Q40 -> R.string.model_desc_flux2_klein_4b_q40
        ModelDescriptionKey.FLUX2_KLEIN_9B -> R.string.model_desc_flux2_klein_9b
        ModelDescriptionKey.FLUX3_IMAGE_KLEIN -> R.string.model_desc_flux3_image_klein
        ModelDescriptionKey.FLUX3_IMAGE_KLEIN_Q40 -> R.string.model_desc_flux3_image_klein_q40
        ModelDescriptionKey.KREA_2_TURBO -> R.string.model_desc_krea_2_turbo
        ModelDescriptionKey.MINICPM5 -> R.string.model_desc_minicpm5
        ModelDescriptionKey.MINICPM5_2B -> R.string.model_desc_minicpm5_2b
        ModelDescriptionKey.MOSS_Q40 -> R.string.model_desc_moss_q40
        ModelDescriptionKey.NITROFUSION_2_Q40 -> R.string.model_desc_nitrofusion_2_q40
        ModelDescriptionKey.QWEN_IMAGE_2_1 -> R.string.model_desc_qwen_image_2_1
        ModelDescriptionKey.QWEN_IMAGE_2_1_TURBO -> R.string.model_desc_qwen_image_2_1_turbo
        ModelDescriptionKey.V4 -> R.string.model_desc_v4
        ModelDescriptionKey.V46 -> R.string.model_desc_v46
        ModelDescriptionKey.VOXCPM2 -> R.string.model_desc_voxcpm2
        ModelDescriptionKey.WAN21_T2V_1_3B -> R.string.model_desc_wan21_t2v_1_3b
        ModelDescriptionKey.WAN22_TI2V_5B_TURBO -> R.string.model_desc_wan22_ti2v_5b_turbo
        ModelDescriptionKey.Z_IMAGE_TURBO -> R.string.model_desc_z_image_turbo
        ModelDescriptionKey.Z_IMAGE_TURBO_Q40 -> R.string.model_desc_z_image_turbo_q40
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
