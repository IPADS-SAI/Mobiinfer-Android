package com.mobiinfer.demo

import android.app.ActivityManager
import android.content.Context
import android.content.SharedPreferences
import android.os.Build
import android.os.Looper
import java.io.File
import kotlin.math.roundToInt

/**
 * Centralised SharedPreferences store for runtime, model selection, and image
 * generation preferences.
 *
 * All preference file and key names are preserved verbatim for backwards
 * compatibility with existing installations. Pure [SharedPreferences] overloads
 * allow direct JVM unit testing without an Android Context.
 */
object ModelPrefsStore {
    const val PREFS_NAME = "model_prefs"

    private const val KEY_MODEL_STORAGE_ROOT = "model_storage_root"
    private const val KEY_MODEL_STORAGE_CONFIRMED = "model_storage_confirmed"
    private const val KEY_MODEL_STORAGE_ROOT_HISTORY = "model_storage_root_history"

    const val KEY_READ_ALOUD_ENGINE = "read_aloud_engine"
    const val KEY_READ_ALOUD_AUTO_SPEAK = "read_aloud_auto_speak"
    const val KEY_READ_ALOUD_SPEECH_RATE = "read_aloud_speech_rate"

    internal fun isModelStorageConfirmed(context: Context) = isModelStorageConfirmed(prefs(context))

    internal fun isModelStorageConfirmed(prefs: SharedPreferences): Boolean =
        prefs.getBoolean(KEY_MODEL_STORAGE_CONFIRMED, false)

    @Synchronized
    internal fun modelStorageRoots(prefs: SharedPreferences, legacy: File): List<File> {
        val active = prefs.getString(KEY_MODEL_STORAGE_ROOT, null)?.let(::File) ?: legacy
        val history = prefs.getStringSet(KEY_MODEL_STORAGE_ROOT_HISTORY, emptySet()).orEmpty().sorted().map(::File)
        return ModelStoragePathResolver.roots(active, legacy, history)
    }

    @Synchronized
    internal fun confirmModelStorage(prefs: SharedPreferences, directory: File, legacy: File): Boolean {
        val history = ModelStoragePathResolver.roots(directory, legacy, modelStorageRoots(prefs, legacy))
            .filter { it.canonicalFile != directory.canonicalFile && it.canonicalFile != legacy.canonicalFile }
            .mapTo(mutableSetOf()) { it.canonicalPath }
        return prefs.edit()
            .putString(KEY_MODEL_STORAGE_ROOT, directory.canonicalPath.takeUnless { it == legacy.canonicalPath })
            .putStringSet(KEY_MODEL_STORAGE_ROOT_HISTORY, history)
            .putBoolean(KEY_MODEL_STORAGE_CONFIRMED, true)
            .commit()
    }

    const val KEY_SELECTED_MODEL = "selected_model_id"
    // Tracks the built-in default that has already been force-applied so a
    // changed DEFAULT_MODEL rolls the stored selection forward exactly once,
    // instead of on every launch (which would clobber a user's manual choice).
    const val KEY_DEFAULT_MODEL_APPLIED = "default_model_applied_id"
    const val KEY_IMAGE_MAX_SLICE = "image_max_slice_nums"
    const val KEY_IMAGE_SCALE_FACTOR = "image_scale_factor"
    const val KEY_VISION_RESOLUTION_MAX_TOKENS = "vision_resolution_max_tokens"
    // Persisted SharedPreferences keys intentionally keep their legacy "minicpm47_*"
    // prefix so upgrading users never lose their saved memory budget setting.
    const val KEY_MEMORY_BUDGET_MB = "minicpm47_memory_budget_v3_mb"
    const val KEY_MEMORY_BUDGET_V2_MB = "minicpm47_memory_budget_v2_mb"
    const val KEY_RUNTIME_RELOAD = "minicpm47_memory_budget_reload_pending"
    const val KEY_CONTEXT_SIZE = "context_size_tokens"
    const val KEY_ELASTIC_RESIZE = "moe_elastic_resize_enabled"
    // One-time migration flag so Xiaomi/Redmi/POCO/BlackShark users upgrading from
    // releases where elastic resize defaulted to true are switched off once without
    // clobbering a later manual opt-in.
    const val KEY_XIAOMI_ELASTIC_DEFAULT_MIGRATED = "xiaomi_elastic_default_v1_migrated"
    internal const val KEY_SM8750_ELASTIC_DEFAULT_MIGRATED = "sm8750_elastic_default_v1_migrated"
    const val KEY_XIAOMI_NPU_MMAP_NOTICE_SHOWN = "xiaomi_npu_mmap_notice_v2_shown"
    const val KEY_LEGACY_SNAPDRAGON_NOTICE_SHOWN = "legacy_snapdragon_compat_notice_shown"
    const val KEY_NON_NPU_NOTICE_SHOWN = "non_npu_compat_notice_shown"
    const val KEY_DMA_PACING = "htp_dma_pacing_foreground_enabled"
    const val KEY_KV_SNAPSHOT_ENABLED = "kv_snapshot_enabled"
    const val KEY_CONTEXT_FOLDING_ENABLED = "context_folding_enabled"
    const val KEY_OMNI_DUPLEX_MEDIA_AUDIO = "omni_duplex_media_audio"
    const val KEY_OMNI_DUPLEX_BARGE_IN_SENSITIVITY = "omni_duplex_barge_in_sensitivity"
    const val KEY_OMNI_DUPLEX_DEBUG_HUD = "omni_duplex_debug_hud"
    const val KEY_KV_CACHE_PRECISION = "kv_cache_precision"
    const val KV_PRECISION_AUTO = "auto"
    const val KV_PRECISION_F16 = "f16"
    const val KV_PRECISION_Q8_0 = "q8_0"
    const val KV_PRECISION_TQ4_0 = "tq4_0"
    const val KV_CACHE_PREF_FILE = "kv_cache_type.pref"
    const val KEY_INFERENCE_BACKEND_PREFERENCE = "inference_backend_preference"
    const val INFERENCE_BACKEND_PREF_FILE = "inference_backend.pref"
    const val KEY_MODEL_SWITCHED = "model_switched"
    const val KEY_ENABLE_THINKING = "enable_thinking"
    const val KEY_SAMPLING_TEMPERATURE = "sampling_temperature"
    const val KEY_RESIDUAL_ADAPTER_ENABLED = "qwen4_residual_adapter_enabled"
    const val KEY_RESIDUAL_ADAPTER_ENABLED_PREFIX = "residual_adapter_enabled_"
    const val KEY_LOCAL_API_PORT = "local_api_port"
    const val KEY_LOCAL_API_LAN_ENABLED = "local_api_lan_enabled"
    const val KEY_IMAGE_API_PORT = "image_api_port"
    const val KEY_IMAGE_API_LAN_ENABLED = "image_api_lan_enabled"
    // Optional custom HTTPS Hugging Face mirror base URL. Empty string means
    // official https://huggingface.co (default).
    const val KEY_HF_MIRROR_URL = "hf_mirror_url"

    // Text-to-image generation defaults. Kept in prefs (not per-model) so a
    // MOSS fp16 <-> q4 switch keeps the user's size/step choices; the step
    // preference is tracked per checkpoint build (see getImageGenSteps)
    // because the 8-step turbo DiT and the 4-step distill DiT differ.
    const val KEY_IMAGE_WIDTH = "image_gen_width"
    const val KEY_IMAGE_HEIGHT = "image_gen_height"
    const val KEY_IMAGE_STEPS = "image_gen_steps"
    const val KEY_IMAGE_ENCODE_MS = "image_timing_encode_ms"
    const val KEY_IMAGE_PER_STEP_MS = "image_timing_per_step_ms"
    const val KEY_IMAGE_DECODE_MS = "image_timing_decode_ms"
    const val KEY_IMAGE_TIMING_STEPS = "image_timing_steps"
    const val KEY_IMAGE_TIMING_WIDTH = "image_timing_width"
    const val KEY_IMAGE_TIMING_HEIGHT = "image_timing_height"
    const val KEY_IMAGE_TIMING_CFG = "image_timing_cfg"
    const val KEY_IMAGE_TIMING_PROMPT_CHARS = "image_timing_prompt_chars"
    const val KEY_IMAGE_TIMING_MODEL = "image_timing_model"
    const val KEY_IMAGE_CFG = "image_gen_cfg"
    const val KEY_IMAGE_NEGATIVE = "image_gen_negative_prompt"
    const val KEY_IMAGE_SEED = "image_gen_seed"
    const val KEY_IMAGE_LAST_SEED = "image_gen_last_seed"
    const val KEY_IMAGE_CHAT_TOOL = "image_gen_chat_tool"
    // Per (model id, file name) ownership of a shared accessory file.
    const val KEY_SHARED_EXTRA = "image_extra_owner"
    // Owner model id of an in-progress (.tmp) shared accessory download so
    // sibling variants sharing the same extra files never show a phantom
    // paused progress bar while another variant is downloading or paused.
    const val KEY_SHARED_EXTRA_TMP_OWNER = "image_extra_tmp_owner"

    const val MIN_MEMORY_BUDGET_MB = 3800
    const val DEFAULT_MEMORY_BUDGET_MB = 10200
    const val MEMORY_BUDGET_STEP_MB = 100
    private const val MEMORY_RESERVE_MB = 3072

    const val MIN_CONTEXT_SIZE = 1024
    const val DEFAULT_CONTEXT_SIZE = 16_384
    const val MAX_CONTEXT_SIZE = 16384
    const val MAX_LONG_CONTEXT_SIZE = 32768
    const val MAX_ULTRA_LONG_CONTEXT_SIZE = 131072
    const val MAX_STREAMING_CONTEXT_SIZE = 1048576
    const val MAX_LOW_VMEM_HYBRID_CONTEXT_SIZE = 32768
    const val MAX_LOW_VMEM_ATTN_CONTEXT_SIZE = 16384
    const val MAX_LOW_VMEM_ATTN_LOW_RAM_CONTEXT_SIZE = 8192
    const val MAX_LOW_VMEM_DENSE_CONTEXT_SIZE = 2048
    const val CONTEXT_SIZE_STEP = 1024

    const val DEFAULT_SAMPLING_TEMPERATURE = SamplingTemperature.DEFAULT
    const val MIN_SAMPLING_TEMPERATURE = SamplingTemperature.MIN
    const val MAX_SAMPLING_TEMPERATURE = SamplingTemperature.MAX
    const val SAMPLING_TEMPERATURE_STEP = SamplingTemperature.STEP
    const val DEFAULT_RESIDUAL_ADAPTER_ENABLED = false

    const val MIN_IMAGE_GEN_SIDE = 256
    const val MAX_IMAGE_GEN_SIDE = 1024
    const val IMAGE_GEN_SIDE_STEP = 64
    // Below 4 denoising steps the MOSS flow path cannot form an image, so
    // the slider and every stored value are clamped to this floor.
    const val MIN_IMAGE_GEN_STEPS = 4
    const val MAX_IMAGE_GEN_STEPS = 50
    const val DEFAULT_IMAGE_GEN_SIDE = 256
    const val DEFAULT_IMAGE_GEN_STEPS = 8
    // The app has a 1–10 slider. Explicit HTTP generation requests have
    // their own CFG range and do not go through these saved preferences.
    const val MIN_IMAGE_GEN_CFG = 1f
    const val MAX_IMAGE_GEN_CFG = 10f
    const val DEFAULT_IMAGE_GEN_CFG = 1.0f
    const val RANDOM_IMAGE_SEED = -1L
    const val IMAGE_SEED_MAX = 0xffffffffL

    const val MIN_IMAGE_SLICE = 1
    const val MAX_IMAGE_SLICE = 9
    const val DEFAULT_IMAGE_SLICE = MAX_IMAGE_SLICE
    const val MIN_IMAGE_SCALE_FACTOR = 0.1f
    const val MAX_IMAGE_SCALE_FACTOR = 1.0f
    const val DEFAULT_IMAGE_SCALE_FACTOR = 0.5f
    const val DEFAULT_VISION_RESOLUTION_MAX_TOKENS = VisionResolutionPreset.DEFAULT_MAX_TOKENS

    const val MIN_LOCAL_API_PORT = 1024
    const val MAX_LOCAL_API_PORT = 65535
    const val DEFAULT_LOCAL_API_PORT = 8080
    const val DEFAULT_IMAGE_API_PORT = 8081
    const val LOCAL_API_BIND_LOOPBACK = "127.0.0.1"
    const val LOCAL_API_BIND_LAN = "0.0.0.0"

    const val DEFAULT_KV_SNAPSHOT_MAX_BYTES = 2560L * 1024L * 1024L // 2.5 GiB
    const val DEFAULT_KV_SNAPSHOT_MAX_ENTRIES = 8

    data class KvSnapshotStats(
        val totalBytes: Long,
        val maxBytes: Long,
        val entryCount: Int,
        val maxEntries: Int
    ) {
        val hasCachedSnapshots: Boolean
            get() = entryCount > 0 || totalBytes > 0L
    }

    fun formatKvSnapshotBytes(bytes: Long): String {
        val safe = bytes.coerceAtLeast(0L)
        val gib = 1024.0 * 1024.0 * 1024.0
        val mib = 1024.0 * 1024.0
        return when {
            safe >= (1024L * 1024L * 1024L) -> String.format(java.util.Locale.US, "%.1f GB", safe / gib)
            safe == 0L -> "0 MB"
            safe < (1024L * 1024L) -> "<1 MB"
            else -> String.format(java.util.Locale.US, "%.0f MB", safe / mib)
        }
    }

    internal fun prefs(context: Context): SharedPreferences =
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun getReadAloudEngine(context: Context): ChatReadAloudEngine = getReadAloudEngine(prefs(context))

    internal fun getReadAloudEngine(preferences: SharedPreferences): ChatReadAloudEngine {
        val value = preferences.getString(KEY_READ_ALOUD_ENGINE, null)
        return ChatReadAloudEngine.entries.firstOrNull { it.wireValue == value } ?: ChatReadAloudEngine.SYSTEM
    }

    internal fun setReadAloudEngine(preferences: SharedPreferences, engine: ChatReadAloudEngine) {
        preferences.edit().putString(KEY_READ_ALOUD_ENGINE, engine.wireValue).apply()
    }

    fun getReadAloudAutoSpeak(context: Context): Boolean = getReadAloudAutoSpeak(prefs(context))

    internal fun getReadAloudAutoSpeak(preferences: SharedPreferences): Boolean =
        preferences.getBoolean(KEY_READ_ALOUD_AUTO_SPEAK, false)

    internal fun setReadAloudAutoSpeak(preferences: SharedPreferences, enabled: Boolean) {
        preferences.edit().putBoolean(KEY_READ_ALOUD_AUTO_SPEAK, enabled).apply()
    }

    fun getReadAloudSpeechRate(context: Context): Float = getReadAloudSpeechRate(prefs(context))

    internal fun getReadAloudSpeechRate(preferences: SharedPreferences): Float =
        clampReadAloudRate(preferences.getFloat(KEY_READ_ALOUD_SPEECH_RATE, 1f))

    internal fun setReadAloudSpeechRate(preferences: SharedPreferences, rate: Float) {
        preferences.edit().putFloat(KEY_READ_ALOUD_SPEECH_RATE, clampReadAloudRate(rate)).apply()
    }

    private fun clampReadAloudRate(rate: Float): Float = if (rate.isNaN()) 1f else rate.coerceIn(0.6f, 2f)

    internal fun isXiaomiDevice(
        manufacturer: String = Build.MANUFACTURER.orEmpty(),
        brand: String = Build.BRAND.orEmpty(),
    ): Boolean {
        val m = manufacturer.trim().lowercase(java.util.Locale.US)
        val b = brand.trim().lowercase(java.util.Locale.US)
        return m == "xiaomi" || m == "blackshark" ||
            b == "xiaomi" || b == "redmi" || b == "poco" || b == "blackshark"
    }

    internal fun defaultElasticResizeEnabled(
        manufacturer: String = Build.MANUFACTURER.orEmpty(),
        brand: String = Build.BRAND.orEmpty(),
        socModel: String = currentSocModel(),
    ): Boolean = !isXiaomiDevice(manufacturer, brand) &&
        HexagonArch.fromSocModel(socModel) != HexagonArch.V79

    enum class LegacySnapdragonChip(val socCode: String) {
        SD_8_GEN_1("SM8450"),
        SD_8_PLUS_GEN_1("SM8475"),
        SD_8_GEN_2("SM8550"),
        SD_8S_GEN_3("SM8635"),
        SD_8_GEN_3("SM8650"),
    }

    internal fun currentSocModel(): String {
        val buildValue = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MODEL.orEmpty().trim()
        } else {
            ""
        }
        return resolveSocModel(buildValue) {
            runCatching {
                val type = Class.forName("android.os.SystemProperties")
                type.getMethod("get", String::class.java)
                    .invoke(null, "ro.soc.model") as? String
            }.getOrNull()
        }
    }

    internal fun resolveSocModel(buildValue: String?, readProperty: () -> String?): String {
        // Android reports Build.UNKNOWN when the public property is unavailable.
        fun normalized(value: String?) = value.orEmpty().trim().takeUnless { it.equals("unknown", ignoreCase = true) }.orEmpty()
        return normalized(buildValue).ifBlank { normalized(readProperty()) }
    }

    internal fun detectLegacySnapdragonChip(
        socModel: String = currentSocModel(),
    ): LegacySnapdragonChip? = when (HexagonArch.matchBaseSocToken(socModel)) {
        "SM8650" -> LegacySnapdragonChip.SD_8_GEN_3
        "SM8635" -> LegacySnapdragonChip.SD_8S_GEN_3
        "SM8550" -> LegacySnapdragonChip.SD_8_GEN_2
        "SM8475" -> LegacySnapdragonChip.SD_8_PLUS_GEN_1
        "SM8450" -> LegacySnapdragonChip.SD_8_GEN_1
        else -> null
    }

    fun shouldShowLegacySnapdragonNotice(context: Context): Boolean =
        shouldShowLegacySnapdragonNotice(prefs(context))

    internal fun shouldShowLegacySnapdragonNotice(
        preferences: SharedPreferences,
        socModel: String = currentSocModel(),
    ): Boolean =
        detectLegacySnapdragonChip(socModel) != null &&
            !preferences.getBoolean(KEY_LEGACY_SNAPDRAGON_NOTICE_SHOWN, false)

    fun markLegacySnapdragonNoticeShown(context: Context) =
        markLegacySnapdragonNoticeShown(prefs(context))

    internal fun markLegacySnapdragonNoticeShown(preferences: SharedPreferences) {
        preferences.edit().putBoolean(KEY_LEGACY_SNAPDRAGON_NOTICE_SHOWN, true).apply()
    }

    fun shouldShowNonNpuDeviceNotice(context: Context): Boolean =
        shouldShowNonNpuDeviceNotice(
            preferences = prefs(context),
            backendProbed = LlamaEngine.isBackendProbed(),
            activeBackend = LlamaEngine.getActiveBackend(),
            temporaryFallback = LlamaEngine.isTemporaryBackendFallback(),
            unverifiedNpuHardware = LlamaEngine.isUnverifiedNpuHardware(),
        )

    internal fun shouldShowNonNpuDeviceNotice(
        preferences: SharedPreferences,
        backendProbed: Boolean,
        activeBackend: RuntimeBackend,
        socModel: String = currentSocModel(),
        temporaryFallback: Boolean = false,
        userPreference: InferenceBackendPreference = getInferenceBackendPreference(preferences),
        unverifiedNpuHardware: Boolean = false,
    ): Boolean =
        backendProbed && !temporaryFallback &&
            !activeBackend.isHexagonNpu &&
            userPreference != InferenceBackendPreference.VULKAN &&
            !unverifiedNpuHardware &&
            detectLegacySnapdragonChip(socModel) == null &&
            !preferences.getBoolean(KEY_NON_NPU_NOTICE_SHOWN, false)

    fun markNonNpuDeviceNoticeShown(context: Context) =
        markNonNpuDeviceNoticeShown(prefs(context))

    internal fun markNonNpuDeviceNoticeShown(preferences: SharedPreferences) {
        preferences.edit().putBoolean(KEY_NON_NPU_NOTICE_SHOWN, true).apply()
    }

    fun shouldShowXiaomiNpuMmapNotice(context: Context): Boolean =
        shouldShowXiaomiNpuMmapNotice(prefs(context))

    internal fun shouldShowXiaomiNpuMmapNotice(
        preferences: SharedPreferences,
        manufacturer: String = Build.MANUFACTURER.orEmpty(),
        brand: String = Build.BRAND.orEmpty(),
    ): Boolean =
        isXiaomiDevice(manufacturer, brand) &&
            !preferences.getBoolean(KEY_XIAOMI_NPU_MMAP_NOTICE_SHOWN, false)

    fun markXiaomiNpuMmapNoticeShown(context: Context) =
        markXiaomiNpuMmapNoticeShown(prefs(context))

    internal fun markXiaomiNpuMmapNoticeShown(preferences: SharedPreferences) {
        preferences.edit().putBoolean(KEY_XIAOMI_NPU_MMAP_NOTICE_SHOWN, true).apply()
    }

    internal fun migrateXiaomiElasticDefaultIfNeeded(
        preferences: SharedPreferences,
        manufacturer: String = Build.MANUFACTURER.orEmpty(),
        brand: String = Build.BRAND.orEmpty(),
    ) {
        if (!isXiaomiDevice(manufacturer, brand)) return
        if (preferences.getBoolean(KEY_XIAOMI_ELASTIC_DEFAULT_MIGRATED, false)) return
        val editor = preferences.edit()
            .putBoolean(KEY_XIAOMI_ELASTIC_DEFAULT_MIGRATED, true)
        if (preferences.getBoolean(KEY_ELASTIC_RESIZE, false)) {
            editor.putBoolean(KEY_ELASTIC_RESIZE, false)
        }
        editor.apply()
    }

    internal fun migrateSm8750ElasticDefaultIfNeeded(
        preferences: SharedPreferences,
        arch: HexagonArch?,
    ) {
        if (arch != HexagonArch.V79) return
        if (preferences.getBoolean(KEY_SM8750_ELASTIC_DEFAULT_MIGRATED, false)) return
        val editor = preferences.edit()
            .putBoolean(KEY_SM8750_ELASTIC_DEFAULT_MIGRATED, true)
        if (preferences.getBoolean(KEY_ELASTIC_RESIZE, false)) {
            editor.putBoolean(KEY_ELASTIC_RESIZE, false)
        }
        editor.apply()
    }

    internal fun seedDeviceDefaults(context: Context) {
        val prefs = prefs(context)
        val manufacturer = Build.MANUFACTURER.orEmpty()
        val brand = Build.BRAND.orEmpty()
        val soc = currentSocModel()
        val backendDescription = LlamaEngine.getActiveBackendDescription()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && prefs.all.isEmpty()) {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
            val info = ActivityManager.MemoryInfo()
            am.getMemoryInfo(info)
            seedDeviceDefaults(
                prefs = prefs,
                soc = soc,
                totalBytes = info.totalMem,
                manufacturer = manufacturer,
                brand = brand,
                backendDescription = backendDescription,
            )
        }
        migrateXiaomiElasticDefaultIfNeeded(prefs, manufacturer, brand)
        migrateSm8750ElasticDefaultIfNeeded(prefs, HexagonArch.resolve(backendDescription, soc))
    }

    // Match the native 16 GB Hexagon v81 tier. Android reports usable RAM after hardware reservations.
    internal fun seedDeviceDefaults(
        prefs: SharedPreferences,
        soc: String,
        totalBytes: Long,
        manufacturer: String = Build.MANUFACTURER.orEmpty(),
        brand: String = Build.BRAND.orEmpty(),
        backendDescription: String = "",
    ) {
        val arch = HexagonArch.resolve(backendDescription, soc)
        if (prefs.all.isNotEmpty() || arch != HexagonArch.V81 ||
            RamTier.fromBytes(totalBytes) < RamTier.RAM_16G
        ) return
        prefs.edit()
            .putInt(KEY_MEMORY_BUDGET_MB, minOf(11200, computeMaxMemoryBudgetMb(totalBytes)))
            .putBoolean(KEY_ELASTIC_RESIZE, defaultElasticResizeEnabled(manufacturer, brand, soc))
            .apply()
    }

    /**
     * Pre-validated bounds for [com.google.android.material.slider.Slider].
     *
     * Material Slider throws [IllegalStateException] unless `valueFrom < valueTo`,
     * `(valueTo - valueFrom)` is a multiple of `stepSize`, and `value` lands on a
     * step within `[valueFrom, valueTo]`. When a low-RAM device's ceiling equals
     * [MIN_MEMORY_BUDGET_MB], [enabled] is false and [valueToGb] uses a safe
     * one-step synthetic ceiling while [displayBudgetMb] and [maxBudgetMb] stay
     * pinned at [MIN_MEMORY_BUDGET_MB].
     */
    data class MemoryBudgetSliderSpec(
        val valueFromGb: Float,
        val valueToGb: Float,
        val stepSizeGb: Float,
        val valueGb: Float,
        val displayBudgetMb: Int,
        val maxBudgetMb: Int,
        val enabled: Boolean,
    )

    internal fun alignMaxMemoryBudgetMb(maxMb: Int): Int {
        if (maxMb <= MIN_MEMORY_BUDGET_MB) return MIN_MEMORY_BUDGET_MB
        val steps = (maxMb - MIN_MEMORY_BUDGET_MB) / MEMORY_BUDGET_STEP_MB
        return MIN_MEMORY_BUDGET_MB + steps * MEMORY_BUDGET_STEP_MB
    }

    internal fun alignMemoryBudgetMb(rawMb: Int, maxMb: Int): Int {
        val effectiveMax = alignMaxMemoryBudgetMb(maxMb)
        val clamped = rawMb.coerceIn(MIN_MEMORY_BUDGET_MB, effectiveMax)
        val offset = clamped - MIN_MEMORY_BUDGET_MB
        val roundedOffset = ((offset + MEMORY_BUDGET_STEP_MB / 2) / MEMORY_BUDGET_STEP_MB) * MEMORY_BUDGET_STEP_MB
        return (MIN_MEMORY_BUDGET_MB + roundedOffset).coerceIn(MIN_MEMORY_BUDGET_MB, effectiveMax)
    }

    fun computeMemoryBudgetSliderSpec(maxMb: Int, currentBudgetMb: Int): MemoryBudgetSliderSpec {
        val effectiveMaxMb = alignMaxMemoryBudgetMb(maxMb)
        val alignedBudgetMb = alignMemoryBudgetMb(currentBudgetMb, effectiveMaxMb)
        val stepGb = MEMORY_BUDGET_STEP_MB / 1000f
        val valueFromGb = MIN_MEMORY_BUDGET_MB / 1000f
        return if (effectiveMaxMb > MIN_MEMORY_BUDGET_MB) {
            MemoryBudgetSliderSpec(
                valueFromGb = valueFromGb,
                valueToGb = effectiveMaxMb / 1000f,
                stepSizeGb = stepGb,
                valueGb = alignedBudgetMb / 1000f,
                displayBudgetMb = alignedBudgetMb,
                maxBudgetMb = effectiveMaxMb,
                enabled = true,
            )
        } else {
            MemoryBudgetSliderSpec(
                valueFromGb = valueFromGb,
                valueToGb = (MIN_MEMORY_BUDGET_MB + MEMORY_BUDGET_STEP_MB) / 1000f,
                stepSizeGb = stepGb,
                valueGb = valueFromGb,
                displayBudgetMb = MIN_MEMORY_BUDGET_MB,
                maxBudgetMb = MIN_MEMORY_BUDGET_MB,
                enabled = false,
            )
        }
    }

    internal data class ContextSliderSpec(
        val valueFrom: Float,
        val valueTo: Float,
        val stepSize: Float,
        val value: Float,
        val enabled: Boolean,
    )

    internal fun computeContextSliderSpec(maxContext: Int, desiredContext: Int): ContextSliderSpec {
        val alignedMax = PrefillProgress.alignContextSize(
            maxContext, MIN_CONTEXT_SIZE, maxContext, CONTEXT_SIZE_STEP,
        )
        val alignedValue = PrefillProgress.alignContextSize(
            desiredContext, MIN_CONTEXT_SIZE, alignedMax, CONTEXT_SIZE_STEP,
        )
        val enabled = alignedMax > MIN_CONTEXT_SIZE
        return ContextSliderSpec(
            valueFrom = MIN_CONTEXT_SIZE.toFloat(),
            valueTo = (if (enabled) alignedMax else MIN_CONTEXT_SIZE + CONTEXT_SIZE_STEP).toFloat(),
            stepSize = CONTEXT_SIZE_STEP.toFloat(),
            value = alignedValue.toFloat(),
            enabled = enabled,
        )
    }

    fun computeMaxMemoryBudgetMb(totalMemBytes: Long): Int {
        if (totalMemBytes <= 0L) return MIN_MEMORY_BUDGET_MB
        val totalMb = (totalMemBytes / 1_000_000L).coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
        val reserveMb = maxOf(MEMORY_RESERVE_MB, totalMb / 5)
        val usableMb = ((totalMb - reserveMb) / MEMORY_BUDGET_STEP_MB) * MEMORY_BUDGET_STEP_MB
        return usableMb.coerceAtLeast(MIN_MEMORY_BUDGET_MB)
    }

    /**
     * Hardware-safe virtual ceiling used when Elastic Expert Resize is active.
     * Reserves OS headroom via [computeMaxMemoryBudgetMb] while native chunk
     * paging (`try_prealloc_one()` + [MemoryPressureController]) dynamically
     * bounds physical RAM on demand with no manual cap.
     */
    fun computeAutoElasticBudgetMb(totalMemBytes: Long): Int =
        alignMaxMemoryBudgetMb(computeMaxMemoryBudgetMb(totalMemBytes))

    fun getMaxMemoryBudgetMb(context: Context): Int {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val info = ActivityManager.MemoryInfo()
        am.getMemoryInfo(info)
        return computeMaxMemoryBudgetMb(info.totalMem)
    }

    fun getEffectiveMemoryBudgetMb(context: Context, model: ModelInfo): Int =
        getEffectiveMemoryBudgetMb(prefs(context), getMaxMemoryBudgetMb(context), model = model)

    internal fun getEffectiveMemoryBudgetMb(
        preferences: SharedPreferences,
        maxMb: Int,
        manufacturer: String = Build.MANUFACTURER.orEmpty(),
        brand: String = Build.BRAND.orEmpty(),
        model: ModelInfo? = null,
    ): Int =
        if (isElasticResizeEnabled(preferences, manufacturer, brand, model)) {
            alignMaxMemoryBudgetMb(maxMb)
        } else {
            getMemoryBudgetMb(preferences, maxMb)
        }

    fun getMemoryBudgetMb(context: Context): Int =
        getMemoryBudgetMb(prefs(context), getMaxMemoryBudgetMb(context))

    internal fun getMemoryBudgetMb(preferences: SharedPreferences, maxMb: Int): Int {
        val effectiveMax = alignMaxMemoryBudgetMb(maxMb)
        val stored = when {
            // v3 changed the default (8000 -> 10200, which is what unlocks
            // W80/P8). Keep an explicit v2 choice (users may have lowered it
            // to avoid OOM / HTP mapping limits) instead of silently
            // resetting it; only fresh installs get the new default.
            preferences.contains(KEY_MEMORY_BUDGET_MB) ->
                preferences.getInt(KEY_MEMORY_BUDGET_MB, DEFAULT_MEMORY_BUDGET_MB)
            preferences.contains(KEY_MEMORY_BUDGET_V2_MB) ->
                preferences.getInt(KEY_MEMORY_BUDGET_V2_MB, DEFAULT_MEMORY_BUDGET_MB)
            else -> DEFAULT_MEMORY_BUDGET_MB
        }
        val bounded = alignMemoryBudgetMb(stored.takeIf { it > 0 } ?: DEFAULT_MEMORY_BUDGET_MB, effectiveMax)
        if (!preferences.contains(KEY_MEMORY_BUDGET_MB) || stored != bounded) {
            preferences.edit().putInt(KEY_MEMORY_BUDGET_MB, bounded)
                .putBoolean(KEY_RUNTIME_RELOAD, true).apply()
        }
        return bounded
    }

    fun setMemoryBudgetMb(context: Context, value: Int) =
        setMemoryBudgetMb(prefs(context), getMaxMemoryBudgetMb(context), value)

    internal fun setMemoryBudgetMb(preferences: SharedPreferences, maxMb: Int, value: Int) {
        val effectiveMax = alignMaxMemoryBudgetMb(maxMb)
        require(value in MIN_MEMORY_BUDGET_MB..effectiveMax && value % MEMORY_BUDGET_STEP_MB == 0)
        val current = preferences.getInt(KEY_MEMORY_BUDGET_MB, DEFAULT_MEMORY_BUDGET_MB)
        val editor = preferences.edit().putInt(KEY_MEMORY_BUDGET_MB, value)
        // The budget is consumed by the native load path, so the model has
        // to be loaded again before the new value can take effect.
        if (value != current) editor.putBoolean(KEY_RUNTIME_RELOAD, true)
        editor.apply()
    }

    /**
     * True for Qwen4-35B-A3B variants that unlock the experimental 256K–1M
     * streaming Flash KV context tier on high-RAM devices (Qwen3.5 stays at 128K).
     */
    fun supportsStreamingMillionContext(model: ModelInfo): Boolean =
        model.capabilities.streamingMillionContext

    /** Uncapped model-level maximum context size (1M for Qwen4, 128K for Qwen3.5, etc.). */
    fun modelMaxContextSize(model: ModelInfo): Int =
        if (supportsStreamingMillionContext(model)) MAX_STREAMING_CONTEXT_SIZE else model.maxContextSize

    /**
     * Effective maximum context size for [model] on a device with [totalRamMb] decimal MB RAM.
     *
     * When [lowVmem] is true (Hexagon v73/v75 32-bit HAP_mmap window, where KV cache is
     * contiguous F16 without paging or Q8_0 quantization), clamps to the same safe ceilings
     * enforced natively in `moe_clamp_context_size()` and `init_context()`:
     * - Hybrid GDN MoE (Qwen4 / Qwen3.5): 32K
     * - All-attention / other MoE (e.g. MiniCPM5, Qwen3-30B): 16K (>= 12 GB) / 8K (< 12 GB)
     * - Dense models on Hexagon NPU: 2K (`TIGHT_VMEM_CONTEXT_SIZE`)
     */
    @JvmOverloads
    fun effectiveMaxContextSizeFor(
        model: ModelInfo,
        totalRamMb: Long,
        lowVmem: Boolean = false,
    ): Int {
        val modelMax = modelMaxContextSize(model)
        val ramBounded = if (modelMax <= MAX_LONG_CONTEXT_SIZE) {
            modelMax
        } else {
            PrefillProgress.effectiveMaxContextSize(modelMax, totalRamMb)
        }
        if (!lowVmem) return ramBounded
        val lowVmemCap = when {
            model.expertsDirectory == null -> MAX_LOW_VMEM_DENSE_CONTEXT_SIZE
            model.isHybridGdn && model.supportsUltraLongContext -> MAX_LOW_VMEM_HYBRID_CONTEXT_SIZE
            RamTier.fromDecimalMb(totalRamMb) == RamTier.RAM_LE_6G ||
                RamTier.fromDecimalMb(totalRamMb) == RamTier.RAM_8G -> MAX_LOW_VMEM_ATTN_LOW_RAM_CONTEXT_SIZE
            else -> MAX_LOW_VMEM_ATTN_CONTEXT_SIZE
        }
        return minOf(ramBounded, lowVmemCap)
    }

    @JvmOverloads
    fun getMaxContextSize(
        context: Context,
        activeBackend: RuntimeBackend,
        lowVmem: Boolean = false,
    ): Int {
        val model = getSelectedModel(context, activeBackend)
        val modelMax = modelMaxContextSize(model)
        if (!lowVmem && modelMax <= MAX_LONG_CONTEXT_SIZE) return modelMax
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val info = ActivityManager.MemoryInfo()
        am.getMemoryInfo(info)
        val totalRamMb = info.totalMem / 1_000_000L
        return effectiveMaxContextSizeFor(model, totalRamMb, lowVmem)
    }

    @JvmOverloads
    fun getContextSize(
        context: Context,
        activeBackend: RuntimeBackend,
        lowVmem: Boolean = false,
    ): Int =
        getContextSize(prefs(context), getMaxContextSize(context, activeBackend, lowVmem))

    internal fun getContextSize(preferences: SharedPreferences, maxContextSize: Int): Int {
        val stored = preferences.getInt(KEY_CONTEXT_SIZE, DEFAULT_CONTEXT_SIZE)
        if (stored <= 0) preferences.edit().putInt(KEY_CONTEXT_SIZE, DEFAULT_CONTEXT_SIZE).apply()
        return PrefillProgress.alignContextSize(
            rawSize = stored.takeIf { it > 0 } ?: DEFAULT_CONTEXT_SIZE,
            minSize = MIN_CONTEXT_SIZE,
            maxSize = maxContextSize,
            step = CONTEXT_SIZE_STEP
        )
    }

    @JvmOverloads
    fun setContextSize(
        context: Context,
        activeBackend: RuntimeBackend,
        value: Int,
        lowVmem: Boolean = false,
    ) =
        setContextSize(prefs(context), getMaxContextSize(context, activeBackend, lowVmem), value)

    internal fun setContextSize(preferences: SharedPreferences, maxContextSize: Int, value: Int) {
        require(value in MIN_CONTEXT_SIZE..maxContextSize && value % CONTEXT_SIZE_STEP == 0)
        val current = getContextSize(preferences, maxContextSize)
        val editor = preferences.edit().putInt(KEY_CONTEXT_SIZE, value)
        if (value != current) editor.putBoolean(KEY_RUNTIME_RELOAD, true)
        editor.apply()
    }

    // Without a model this reads the saved switch, including while the
    // switch is hidden. Selecting a fixed-window model must not overwrite it.
    fun isElasticResizeEnabled(context: Context, model: ModelInfo? = null): Boolean =
        isElasticResizeEnabled(prefs(context), model = model)

    internal fun isElasticResizeEnabled(
        preferences: SharedPreferences,
        manufacturer: String = Build.MANUFACTURER.orEmpty(),
        brand: String = Build.BRAND.orEmpty(),
        model: ModelInfo? = null,
        socModel: String = currentSocModel(),
    ): Boolean =
        model?.hasFixedExpertWindow != true && preferences.getBoolean(
            KEY_ELASTIC_RESIZE,
            defaultElasticResizeEnabled(manufacturer, brand, socModel),
        )

    fun setElasticResizeEnabled(context: Context, enabled: Boolean) =
        setElasticResizeEnabled(prefs(context), enabled)

    internal fun setElasticResizeEnabled(
        preferences: SharedPreferences,
        enabled: Boolean,
        manufacturer: String = Build.MANUFACTURER.orEmpty(),
        brand: String = Build.BRAND.orEmpty(),
        socModel: String = currentSocModel(),
    ) {
        val current = isElasticResizeEnabled(preferences, manufacturer, brand, socModel = socModel)
        val editor = preferences.edit().putBoolean(KEY_ELASTIC_RESIZE, enabled)
        if (enabled != current) editor.putBoolean(KEY_RUNTIME_RELOAD, true)
        editor.apply()
    }

    fun isForegroundDmaPacingEnabled(context: Context): Boolean =
        isForegroundDmaPacingEnabled(prefs(context))

    internal fun isForegroundDmaPacingEnabled(preferences: SharedPreferences): Boolean =
        preferences.getBoolean(KEY_DMA_PACING, false)

    fun setForegroundDmaPacingEnabled(context: Context, enabled: Boolean) =
        setForegroundDmaPacingEnabled(prefs(context), enabled)

    internal fun setForegroundDmaPacingEnabled(preferences: SharedPreferences, enabled: Boolean) {
        preferences.edit().putBoolean(KEY_DMA_PACING, enabled).apply()
    }

    fun isKvSnapshotEnabled(context: Context): Boolean =
        isKvSnapshotEnabled(prefs(context))

    internal fun isKvSnapshotEnabled(preferences: SharedPreferences): Boolean =
        preferences.getBoolean(KEY_KV_SNAPSHOT_ENABLED, true)

    fun setKvSnapshotEnabled(context: Context, enabled: Boolean) =
        setKvSnapshotEnabled(prefs(context), enabled)

    internal fun setKvSnapshotEnabled(preferences: SharedPreferences, enabled: Boolean) {
        preferences.edit().putBoolean(KEY_KV_SNAPSHOT_ENABLED, enabled).apply()
    }

    /**
     * Multi-turn & tool-output context folding preference (default ON).
     * Applies live on the next turn without forcing a model reload.
     */
    fun isContextFoldingEnabled(context: Context): Boolean =
        isContextFoldingEnabled(prefs(context))

    internal fun isContextFoldingEnabled(preferences: SharedPreferences): Boolean =
        preferences.getBoolean(KEY_CONTEXT_FOLDING_ENABLED, true)

    fun setContextFoldingEnabled(context: Context, enabled: Boolean) =
        setContextFoldingEnabled(prefs(context), enabled)

    internal fun setContextFoldingEnabled(preferences: SharedPreferences, enabled: Boolean) {
        preferences.edit().putBoolean(KEY_CONTEXT_FOLDING_ENABLED, enabled).apply()
    }

    /**
     * Opt-in full-duplex media audio routing (default OFF).
     * When OFF, duplex calls use voice communication routing with hardware AEC.
     * When ON, duplex calls use USAGE_MEDIA + ALLOW_CAPTURE_BY_ALL so system
     * screen recorders can capture AI voice alongside stricter VAD echo guard.
     */
    fun getDuplexMediaAudioEnabled(context: Context): Boolean =
        getDuplexMediaAudioEnabled(prefs(context))

    internal fun getDuplexMediaAudioEnabled(preferences: SharedPreferences): Boolean =
        preferences.getBoolean(KEY_OMNI_DUPLEX_MEDIA_AUDIO, false)

    fun setDuplexMediaAudioEnabled(context: Context, enabled: Boolean) =
        setDuplexMediaAudioEnabled(prefs(context), enabled)

    internal fun setDuplexMediaAudioEnabled(preferences: SharedPreferences, enabled: Boolean) {
        preferences.edit().putBoolean(KEY_OMNI_DUPLEX_MEDIA_AUDIO, enabled).apply()
    }

    /**
     * Full-duplex barge-in VAD sensitivity during AI playback (default [DuplexBargeInSensitivity.BALANCED]).
     * Applies on the next call without triggering a model reload.
     */
    fun getDuplexBargeInSensitivity(context: Context): DuplexBargeInSensitivity =
        getDuplexBargeInSensitivity(prefs(context))

    internal fun getDuplexBargeInSensitivity(preferences: SharedPreferences): DuplexBargeInSensitivity =
        DuplexBargeInSensitivity.fromPrefValue(
            preferences.getString(
                KEY_OMNI_DUPLEX_BARGE_IN_SENSITIVITY,
                DuplexBargeInSensitivity.BALANCED.prefValue,
            )
        )

    fun setDuplexBargeInSensitivity(context: Context, value: DuplexBargeInSensitivity) =
        setDuplexBargeInSensitivity(prefs(context), value)

    internal fun setDuplexBargeInSensitivity(
        preferences: SharedPreferences,
        value: DuplexBargeInSensitivity,
    ) {
        preferences.edit().putString(KEY_OMNI_DUPLEX_BARGE_IN_SENSITIVITY, value.prefValue).apply()
    }

    /**
     * Opt-in engineering debug HUD during live calls (dual-channel meter + vision timing).
     * Default OFF for a clean call stage; also toggleable via long-pressing the call top bar.
     */
    fun getDuplexDebugHudEnabled(context: Context): Boolean =
        getDuplexDebugHudEnabled(prefs(context))

    internal fun getDuplexDebugHudEnabled(preferences: SharedPreferences): Boolean =
        preferences.getBoolean(KEY_OMNI_DUPLEX_DEBUG_HUD, false)

    fun setDuplexDebugHudEnabled(context: Context, enabled: Boolean) =
        setDuplexDebugHudEnabled(prefs(context), enabled)

    internal fun setDuplexDebugHudEnabled(preferences: SharedPreferences, enabled: Boolean) {
        preferences.edit().putBoolean(KEY_OMNI_DUPLEX_DEBUG_HUD, enabled).apply()
    }

    /**
     * Target KV cache quantization mode ("auto", "f16", "q8_0", or experimental "tq4_0").
     * Changing this setting marks [KEY_RUNTIME_RELOAD] so the next chat turn reloads
     * the model with the new KV cache precision.
     */
    fun normalizeKvCachePrecision(raw: String?): String = when (raw?.trim()?.lowercase()) {
        KV_PRECISION_F16 -> KV_PRECISION_F16
        KV_PRECISION_Q8_0 -> KV_PRECISION_Q8_0
        KV_PRECISION_TQ4_0 -> KV_PRECISION_TQ4_0
        else -> KV_PRECISION_AUTO
    }

    internal fun getHfMirrorUrl(preferences: SharedPreferences): String =
        ModelDownloadMirrors.sanitizeHfMirrorUrl(
            preferences.getString(KEY_HF_MIRROR_URL, "")
        )

    fun getHfMirrorUrl(context: Context): String =
        getHfMirrorUrl(prefs(context))

    internal fun setHfMirrorUrl(preferences: SharedPreferences, mirrorUrl: String?) {
        preferences.edit()
            .putString(KEY_HF_MIRROR_URL, ModelDownloadMirrors.sanitizeHfMirrorUrl(mirrorUrl))
            .apply()
    }

    fun setHfMirrorUrl(context: Context, mirrorUrl: String?) {
        setHfMirrorUrl(prefs(context), mirrorUrl)
    }

    fun getKvCachePrecision(context: Context): String =
        getKvCachePrecision(prefs(context))

    internal fun getKvCachePrecision(preferences: SharedPreferences): String =
        normalizeKvCachePrecision(preferences.getString(KEY_KV_CACHE_PRECISION, KV_PRECISION_AUTO))

    fun setKvCachePrecision(context: Context, mode: String) {
        val normalized = normalizeKvCachePrecision(mode)
        setKvCachePrecision(prefs(context), normalized)
        syncKvCachePrecisionPrefFile(context.cacheDir, normalized)
    }

    internal fun setKvCachePrecision(preferences: SharedPreferences, mode: String) {
        val normalized = normalizeKvCachePrecision(mode)
        val previous = getKvCachePrecision(preferences)
        preferences.edit()
            .putString(KEY_KV_CACHE_PRECISION, normalized)
            .apply {
                if (normalized != previous) {
                    putBoolean(KEY_RUNTIME_RELOAD, true)
                }
            }
            .apply()
    }

    fun syncKvCachePrecisionPrefFile(context: Context) {
        syncKvCachePrecisionPrefFile(context.cacheDir, getKvCachePrecision(context))
    }

    fun getInferenceBackendPreference(context: Context): InferenceBackendPreference =
        getInferenceBackendPreference(prefs(context))

    internal fun getInferenceBackendPreference(preferences: SharedPreferences): InferenceBackendPreference =
        InferenceBackendPreference.fromPrefValue(
            preferences.getString(KEY_INFERENCE_BACKEND_PREFERENCE, InferenceBackendPreference.AUTO.prefValue)
        )

    fun setInferenceBackendPreference(context: Context, preference: InferenceBackendPreference) {
        setInferenceBackendPreference(prefs(context), preference)
        syncInferenceBackendPrefFile(context, currentSocModel())
    }

    internal fun setInferenceBackendPreference(
        preferences: SharedPreferences,
        preference: InferenceBackendPreference,
    ) {
        val previous = getInferenceBackendPreference(preferences)
        preferences.edit()
            .putString(KEY_INFERENCE_BACKEND_PREFERENCE, preference.prefValue)
            .apply {
                if (preference != previous) {
                    putBoolean(KEY_RUNTIME_RELOAD, true)
                }
            }
            .apply()
    }

    fun syncInferenceBackendPrefFile(
        context: Context,
        socModel: String = currentSocModel(),
        preference: InferenceBackendPreference = getInferenceBackendPreference(context),
    ) {
        syncInferenceBackendPrefFile(context.cacheDir, preference, socModel)
    }

    internal fun syncInferenceBackendPrefFile(
        cacheDir: File,
        preference: InferenceBackendPreference,
        socModel: String,
    ) {
        val token = InferenceBackendPolicy.resolveNativeBackendPrefToken(preference, socModel)
        val target = File(cacheDir, INFERENCE_BACKEND_PREF_FILE)
        try {
            if (token.isEmpty()) {
                if (target.exists()) target.delete()
                return
            }
            cacheDir.mkdirs()
            val tmp = File(cacheDir, "$INFERENCE_BACKEND_PREF_FILE.tmp")
            tmp.writeText(token, Charsets.UTF_8)
            if (!tmp.renameTo(target)) {
                target.writeText(token, Charsets.UTF_8)
                tmp.delete()
            }
        } catch (_: Exception) {
            // Non-fatal: native backend resolver falls back to built-in default resolution.
        }
    }

    internal fun syncKvCachePrecisionPrefFile(cacheDir: File, mode: String) {
        val normalized = normalizeKvCachePrecision(mode)
        val target = File(cacheDir, KV_CACHE_PREF_FILE)
        try {
            if (normalized == KV_PRECISION_AUTO) {
                if (target.exists()) target.delete()
                return
            }
            cacheDir.mkdirs()
            val tmp = File(cacheDir, "$KV_CACHE_PREF_FILE.tmp")
            tmp.writeText(normalized, Charsets.UTF_8)
            if (!tmp.renameTo(target)) {
                target.writeText(normalized, Charsets.UTF_8)
                tmp.delete()
            }
        } catch (_: Exception) {
            // Non-fatal: runtime falls back to built-in auto KV precision.
        }
    }

    /** Non-consuming peek for whether a load-time setting changed since the last load. */
    fun isRuntimeReloadPending(context: Context): Boolean =
        isRuntimeReloadPending(prefs(context))

    internal fun isRuntimeReloadPending(preferences: SharedPreferences): Boolean =
        preferences.getBoolean(KEY_RUNTIME_RELOAD, false)

    /** Returns true once after a load-time setting changed. */
    fun consumeRuntimeReloadPending(context: Context): Boolean =
        consumeRuntimeReloadPending(prefs(context))

    internal fun consumeRuntimeReloadPending(preferences: SharedPreferences): Boolean {
        val pending = preferences.getBoolean(KEY_RUNTIME_RELOAD, false)
        if (pending) preferences.edit().putBoolean(KEY_RUNTIME_RELOAD, false).apply()
        return pending
    }

    fun getSelectedModel(context: Context, activeBackend: RuntimeBackend): ModelInfo =
        getSelectedModel(prefs(context), activeBackend) { retiredModel ->
            val onMainThread = try {
                Looper.getMainLooper()?.thread == Thread.currentThread()
            } catch (_: Throwable) {
                false
            }
            if (onMainThread) {
                // Never run synchronous directory traversal on the Main thread;
                // use the cache populated by off-main scans/deletes (defaulting
                // to true on cold start until off-main startup verifies disk).
                ModelStorage.cachedHasAnyLocalFiles(retiredModel.id) ?: true
            } else {
                ModelStorage.hasAnyLocalFiles(context, retiredModel)
            }
        }

    internal fun getSelectedModel(
        preferences: SharedPreferences,
        activeBackend: RuntimeBackend,
        hasLocalFilesCheck: (ModelInfo) -> Boolean = { false }
    ): ModelInfo {
        val defaultModel = ModelInfo.defaultModelFor(activeBackend)
        val modelId = preferences.getString(KEY_SELECTED_MODEL, defaultModel.id) ?: defaultModel.id
        val resolved = ModelInfo.findModelFor(modelId, activeBackend, includeRetired = true)
            ?: return defaultModel
        if (resolved.retired && !hasLocalFilesCheck(resolved)) {
            return defaultModel
        }
        return resolved
    }

    fun setSelectedModel(context: Context, modelId: String) =
        setSelectedModel(prefs(context), modelId)

    // An explicit tap on the visible fallback is a new choice even if the
    // model on screen does not change. Merely rendering it must never write.
    internal fun confirmFallbackSelection(
        preferences: SharedPreferences,
        temporaryFallback: Boolean,
        modelId: String,
    ): Boolean {
        if (!temporaryFallback) return false
        if (preferences.getString(KEY_SELECTED_MODEL, null) == modelId) return false
        setSelectedModel(preferences, modelId)
        return true
    }

    internal fun setSelectedModel(preferences: SharedPreferences, modelId: String) {
        // A manual choice must survive the next default-model rollover.
        preferences.edit()
            .putString(KEY_SELECTED_MODEL, modelId)
            .putString(KEY_DEFAULT_MODEL_APPLIED, modelId)
            .apply()
    }

    fun applyDefaultModelIfNeeded(
        context: Context,
        backendProbed: Boolean,
        activeBackend: RuntimeBackend,
        temporaryFallback: Boolean = false,
        modelsExistCheck: (ModelInfo) -> Boolean,
    ) {
        if (!backendProbed) return
        applyDefaultModelIfNeeded(prefs(context), activeBackend, temporaryFallback, modelsExistCheck)
    }

    internal fun applyDefaultModelIfNeeded(
        preferences: SharedPreferences,
        activeBackend: RuntimeBackend,
        temporaryFallback: Boolean = false,
        modelsExistCheck: (ModelInfo) -> Boolean,
    ) {
        // getSelectedModel can use a compatible model for this session without
        // replacing an installed selection after a timeout or driver failure.
        if (temporaryFallback) return
        val targetDefault = ModelInfo.defaultModelFor(activeBackend)
        val current = preferences.getString(KEY_SELECTED_MODEL, null)
        val currentResolved = ModelInfo.findModelFor(current, activeBackend, includeRetired = true)
        val currentSupported = when {
            currentResolved == null -> null
            currentResolved.retired && !modelsExistCheck(currentResolved) -> null
            else -> currentResolved
        }
        if (current != null && currentSupported == null) {
            // Stored selection is unsupported on this device or a retired model
            // without complete local weights; fall back cleanly to default.
            preferences.edit()
                .putString(KEY_SELECTED_MODEL, targetDefault.id)
                .putString(KEY_DEFAULT_MODEL_APPLIED, targetDefault.id)
                .apply()
            return
        }
        val prevApplied = preferences.getString(KEY_DEFAULT_MODEL_APPLIED, null)
        if (prevApplied == targetDefault.id) return
        val editor = preferences.edit().putString(KEY_DEFAULT_MODEL_APPLIED, targetDefault.id)
        val untouchedDefault = current != null &&
            prevApplied != null &&
            current == prevApplied &&
            (currentSupported == null || !modelsExistCheck(currentSupported))
        if (current == null || untouchedDefault) {
            editor.putString(KEY_SELECTED_MODEL, targetDefault.id)
        }
        editor.apply()
    }

    fun markModelSwitched(context: Context) =
        markModelSwitched(prefs(context))

    internal fun markModelSwitched(preferences: SharedPreferences) {
        preferences.edit().putBoolean(KEY_MODEL_SWITCHED, true).apply()
    }

    fun consumeModelSwitched(context: Context): Boolean =
        consumeModelSwitched(prefs(context))

    internal fun consumeModelSwitched(preferences: SharedPreferences): Boolean {
        val switched = preferences.getBoolean(KEY_MODEL_SWITCHED, false)
        if (switched) {
            preferences.edit().putBoolean(KEY_MODEL_SWITCHED, false).apply()
        }
        return switched
    }

    fun getImageMaxSliceNums(context: Context): Int =
        getImageMaxSliceNums(prefs(context))

    internal fun getImageMaxSliceNums(preferences: SharedPreferences): Int =
        preferences.getInt(KEY_IMAGE_MAX_SLICE, DEFAULT_IMAGE_SLICE)
            .coerceIn(MIN_IMAGE_SLICE, MAX_IMAGE_SLICE)

    fun setImageMaxSliceNumsPref(context: Context, n: Int) =
        setImageMaxSliceNumsPref(prefs(context), n)

    internal fun setImageMaxSliceNumsPref(preferences: SharedPreferences, n: Int) {
        val clamped = n.coerceIn(MIN_IMAGE_SLICE, MAX_IMAGE_SLICE)
        preferences.edit().putInt(KEY_IMAGE_MAX_SLICE, clamped).apply()
    }

    fun getImageScaleFactor(context: Context, activeBackend: RuntimeBackend): Float =
        getImageScaleFactor(prefs(context), getSelectedModel(context, activeBackend))

    internal fun getImageScaleFactor(preferences: SharedPreferences, model: ModelInfo): Float =
        preferences.getFloat(KEY_IMAGE_SCALE_FACTOR, model.defaultImageScaleFactor)
            .coerceIn(MIN_IMAGE_SCALE_FACTOR, MAX_IMAGE_SCALE_FACTOR)

    fun setImageScaleFactorPref(context: Context, factor: Float) =
        setImageScaleFactorPref(prefs(context), factor)

    internal fun setImageScaleFactorPref(preferences: SharedPreferences, factor: Float) {
        val clamped = factor.coerceIn(MIN_IMAGE_SCALE_FACTOR, MAX_IMAGE_SCALE_FACTOR)
        val stepped = (clamped * 10).roundToInt() / 10f
        preferences.edit().putFloat(KEY_IMAGE_SCALE_FACTOR, stepped).apply()
    }

    fun getVisionResolutionPreset(context: Context): VisionResolutionPreset =
        getVisionResolutionPreset(prefs(context))

    internal fun getVisionResolutionPreset(preferences: SharedPreferences): VisionResolutionPreset {
        if (!preferences.contains(KEY_VISION_RESOLUTION_MAX_TOKENS)) {
            return VisionResolutionPreset.DEFAULT
        }
        val stored = try {
            preferences.getInt(KEY_VISION_RESOLUTION_MAX_TOKENS, DEFAULT_VISION_RESOLUTION_MAX_TOKENS)
        } catch (_: ClassCastException) {
            DEFAULT_VISION_RESOLUTION_MAX_TOKENS
        }
        return VisionResolutionPreset.fromMaxTokens(stored)
    }

    /**
     * Persists the user's Vision Resolution preset (`256 / 512 / 1024`).
     * Never marks [KEY_RUNTIME_RELOAD] because token-limit updates apply live
     * to both deferred and already-loaded `mmproj` contexts without reloading.
     */
    fun setVisionResolutionPreset(context: Context, preset: VisionResolutionPreset): VisionResolutionPreset =
        setVisionResolutionPreset(prefs(context), preset)

    internal fun setVisionResolutionPreset(
        preferences: SharedPreferences,
        preset: VisionResolutionPreset,
    ): VisionResolutionPreset {
        preferences.edit().putInt(KEY_VISION_RESOLUTION_MAX_TOKENS, preset.maxTokens).apply()
        return preset
    }

    fun getEnableThinking(context: Context): Boolean =
        getEnableThinking(prefs(context))

    internal fun getEnableThinking(preferences: SharedPreferences): Boolean =
        preferences.getBoolean(KEY_ENABLE_THINKING, false)

    fun setEnableThinkingPref(context: Context, enable: Boolean) =
        setEnableThinkingPref(prefs(context), enable)

    internal fun setEnableThinkingPref(preferences: SharedPreferences, enable: Boolean) {
        preferences.edit().putBoolean(KEY_ENABLE_THINKING, enable).apply()
    }

    fun getSamplingTemperature(context: Context): Float =
        getSamplingTemperature(prefs(context))

    internal fun getSamplingTemperature(preferences: SharedPreferences): Float {
        if (!preferences.contains(KEY_SAMPLING_TEMPERATURE)) {
            return DEFAULT_SAMPLING_TEMPERATURE
        }
        val stored = try {
            preferences.getFloat(KEY_SAMPLING_TEMPERATURE, DEFAULT_SAMPLING_TEMPERATURE)
        } catch (_: ClassCastException) {
            DEFAULT_SAMPLING_TEMPERATURE
        }
        return SamplingTemperature.sanitize(stored)
    }

    /**
     * Persists a sanitized sampling temperature (`0.0f..1.5f` on the `0.1f` grid).
     * Never marks [KEY_RUNTIME_RELOAD] because temperature updates apply live
     * on the next turn without reloading the model.
     */
    fun setSamplingTemperature(context: Context, temp: Float): Float =
        setSamplingTemperature(prefs(context), temp)

    internal fun setSamplingTemperature(preferences: SharedPreferences, temp: Float): Float {
        val sanitized = SamplingTemperature.sanitize(temp)
        preferences.edit().putFloat(KEY_SAMPLING_TEMPERATURE, sanitized).apply()
        return sanitized
    }

    /**
     * SharedPreferences key storing the residual-adapter toggle for [spec].
     * Qwen4 retains the legacy `qwen4_residual_adapter_enabled` key for seamless upgrades;
     * every other family uses its own isolated `residual_adapter_enabled_<family>` key.
     */
    fun residualAdapterPrefKey(spec: ResidualAdapterManager.AdapterSpec): String =
        if (spec.key == ResidualAdapterManager.QWEN4.key) {
            KEY_RESIDUAL_ADAPTER_ENABLED
        } else {
            "$KEY_RESIDUAL_ADAPTER_ENABLED_PREFIX${spec.key}"
        }

    fun residualAdapterPrefKeyForModel(modelId: String?): String? =
        ResidualAdapterManager.adapterForModelId(modelId)?.let { residualAdapterPrefKey(it) }

    /** Optional per-family runtime residual projection adapter (default OFF). */
    fun isResidualAdapterEnabled(context: Context, modelId: String?): Boolean =
        isResidualAdapterEnabled(prefs(context), modelId)

    internal fun isResidualAdapterEnabled(preferences: SharedPreferences, modelId: String?): Boolean {
        val key = residualAdapterPrefKeyForModel(modelId) ?: return false
        return preferences.getBoolean(key, DEFAULT_RESIDUAL_ADAPTER_ENABLED)
    }

    fun setResidualAdapterEnabled(context: Context, modelId: String?, enabled: Boolean) =
        setResidualAdapterEnabled(prefs(context), modelId, enabled)

    internal fun setResidualAdapterEnabled(
        preferences: SharedPreferences,
        modelId: String?,
        enabled: Boolean,
    ) {
        val key = residualAdapterPrefKeyForModel(modelId) ?: return
        preferences.edit().putBoolean(key, enabled).apply()
    }

    /** Legacy Qwen4-default overload retained for backwards compatibility. */
    fun isResidualAdapterEnabled(context: Context): Boolean =
        isResidualAdapterEnabled(prefs(context))

    internal fun isResidualAdapterEnabled(preferences: SharedPreferences): Boolean =
        preferences.getBoolean(KEY_RESIDUAL_ADAPTER_ENABLED, DEFAULT_RESIDUAL_ADAPTER_ENABLED)

    /** Legacy Qwen4-default overload retained for backwards compatibility. */
    fun setResidualAdapterEnabled(context: Context, enabled: Boolean) =
        setResidualAdapterEnabled(prefs(context), enabled)

    internal fun setResidualAdapterEnabled(preferences: SharedPreferences, enabled: Boolean) {
        preferences.edit().putBoolean(KEY_RESIDUAL_ADAPTER_ENABLED, enabled).apply()
    }

    // Normalise old preferences as well as new writes. Material validates
    // discrete slider values on draw, including after activity recreation.
    internal fun normalizeImageSide(side: Int): Int {
        val offset = side.coerceIn(MIN_IMAGE_GEN_SIDE, MAX_IMAGE_GEN_SIDE) - MIN_IMAGE_GEN_SIDE
        val steps = (offset + IMAGE_GEN_SIDE_STEP / 2) / IMAGE_GEN_SIDE_STEP
        return MIN_IMAGE_GEN_SIDE + steps * IMAGE_GEN_SIDE_STEP
    }

    fun getImageGenWidth(context: Context): Int =
        getImageGenWidth(prefs(context))

    internal fun getImageGenWidth(preferences: SharedPreferences): Int =
        normalizeImageSide(preferences.getInt(KEY_IMAGE_WIDTH, DEFAULT_IMAGE_GEN_SIDE))

    fun setImageGenWidth(context: Context, width: Int) =
        setImageGenWidth(prefs(context), width)

    internal fun setImageGenWidth(preferences: SharedPreferences, width: Int) {
        preferences.edit().putInt(KEY_IMAGE_WIDTH, normalizeImageSide(width)).apply()
    }

    fun getImageGenHeight(context: Context): Int =
        getImageGenHeight(prefs(context))

    internal fun getImageGenHeight(preferences: SharedPreferences): Int =
        normalizeImageSide(preferences.getInt(KEY_IMAGE_HEIGHT, DEFAULT_IMAGE_GEN_SIDE))

    fun setImageGenHeight(context: Context, height: Int) =
        setImageGenHeight(prefs(context), height)

    internal fun setImageGenHeight(preferences: SharedPreferences, height: Int) {
        preferences.edit().putInt(KEY_IMAGE_HEIGHT, normalizeImageSide(height)).apply()
    }

    fun getImageGenSteps(context: Context, model: ModelInfo): Int =
        getImageGenSteps(prefs(context), model)

    internal fun getImageGenSteps(preferences: SharedPreferences, model: ModelInfo): Int {
        val modelDefault = model.defaultSteps
        val stored = if (modelDefault != null) {
            if (preferences.getBoolean(stepsOverriddenKeyFor(model.id), false)) {
                preferences.getInt(stepsKeyFor(model.id), modelDefault)
            } else {
                modelDefault
            }
        } else {
            preferences.getInt(KEY_IMAGE_STEPS, DEFAULT_IMAGE_GEN_STEPS)
        }
        return stored.coerceIn(MIN_IMAGE_GEN_STEPS, MAX_IMAGE_GEN_STEPS)
    }

    fun setImageGenSteps(context: Context, model: ModelInfo, steps: Int) =
        setImageGenSteps(prefs(context), model, steps)

    internal fun setImageGenSteps(preferences: SharedPreferences, model: ModelInfo, steps: Int) {
        val clamped = steps.coerceIn(MIN_IMAGE_GEN_STEPS, MAX_IMAGE_GEN_STEPS)
        val modelDefault = model.defaultSteps
        if (modelDefault == null) {
            preferences.edit().putInt(KEY_IMAGE_STEPS, clamped).apply()
            return
        }
        preferences.edit()
            .putInt(stepsKeyFor(model.id), clamped)
            .putBoolean(stepsOverriddenKeyFor(model.id), true)
            .apply()
    }

    fun resetImageGenSteps(context: Context, model: ModelInfo) =
        resetImageGenSteps(prefs(context), model)

    internal fun resetImageGenSteps(preferences: SharedPreferences, model: ModelInfo) {
        val editor = preferences.edit()
        if (model.defaultSteps == null) {
            editor.remove(KEY_IMAGE_STEPS)
        } else {
            editor.remove(stepsKeyFor(model.id))
            editor.remove(stepsOverriddenKeyFor(model.id))
        }
        if (model.defaultCfg == null) {
            editor.remove(KEY_IMAGE_CFG)
        } else {
            editor.remove(cfgKeyFor(model.id))
            editor.remove(cfgOverriddenKeyFor(model.id))
        }
        editor.apply()
    }

    private fun stepsKeyFor(modelId: String): String = "$KEY_IMAGE_STEPS.$modelId"

    private fun stepsOverriddenKeyFor(modelId: String): String =
        "$KEY_IMAGE_STEPS.$modelId.custom"

    private fun cfgKeyFor(modelId: String): String = "$KEY_IMAGE_CFG.$modelId"

    private fun cfgOverriddenKeyFor(modelId: String): String =
        "$KEY_IMAGE_CFG.$modelId.custom"

    fun getImageGenCfg(context: Context, model: ModelInfo): Float =
        getImageGenCfg(prefs(context), model)

    internal fun getImageGenCfg(preferences: SharedPreferences, model: ModelInfo): Float {
        val modelDefault = model.defaultCfg
        val stored = if (modelDefault != null) {
            if (preferences.getBoolean(cfgOverriddenKeyFor(model.id), false)) {
                preferences.getFloat(cfgKeyFor(model.id), modelDefault)
            } else {
                modelDefault
            }
        } else {
            preferences.getFloat(KEY_IMAGE_CFG, DEFAULT_IMAGE_GEN_CFG)
        }
        val fallback = modelDefault?.takeIf { it.isFinite() } ?: DEFAULT_IMAGE_GEN_CFG
        return normalizeImageCfg(if (stored.isFinite()) stored else fallback)
    }

    private fun normalizeImageCfg(cfg: Float): Float =
        (cfg.coerceIn(MIN_IMAGE_GEN_CFG, MAX_IMAGE_GEN_CFG) * 10).roundToInt() / 10f

    fun setImageGenCfg(context: Context, model: ModelInfo, cfg: Float) =
        setImageGenCfg(prefs(context), model, cfg)

    internal fun setImageGenCfg(preferences: SharedPreferences, model: ModelInfo, cfg: Float) {
        if (!cfg.isFinite()) return
        val stepped = normalizeImageCfg(cfg)
        if (model.defaultCfg == null) {
            preferences.edit().putFloat(KEY_IMAGE_CFG, stepped).apply()
            return
        }
        preferences.edit()
            .putFloat(cfgKeyFor(model.id), stepped)
            .putBoolean(cfgOverriddenKeyFor(model.id), true)
            .apply()
    }

    fun getLastImageSeed(context: Context): Long =
        getLastImageSeed(prefs(context))

    internal fun getLastImageSeed(preferences: SharedPreferences): Long =
        preferences.getLong(KEY_IMAGE_LAST_SEED, RANDOM_IMAGE_SEED)

    fun setLastImageSeed(context: Context, seed: Long) =
        setLastImageSeed(prefs(context), seed)

    internal fun setLastImageSeed(preferences: SharedPreferences, seed: Long) {
        preferences.edit().putLong(KEY_IMAGE_LAST_SEED, seed).apply()
    }

    fun getImageTiming(context: Context): LlamaEngine.Companion.ImageTiming =
        getImageTiming(prefs(context))

    fun getImageTiming(context: Context, modelId: String): LlamaEngine.Companion.ImageTiming =
        getImageTiming(prefs(context), modelId)

    @Synchronized
    internal fun getImageTiming(
        preferences: SharedPreferences,
        modelId: String = "",
    ): LlamaEngine.Companion.ImageTiming {
        val legacy = readImageTiming(preferences)
        if (modelId.isEmpty()) return legacy
        if (preferences.contains("$KEY_IMAGE_ENCODE_MS.$modelId")) {
            return readImageTiming(preferences, suffix = ".$modelId").copy(modelId = modelId)
        }
        return if (legacy.modelId == modelId) legacy else LlamaEngine.Companion.ImageTiming(0L, 0L, 0L)
    }

    private fun readImageTiming(
        preferences: SharedPreferences,
        suffix: String = "",
    ): LlamaEngine.Companion.ImageTiming = LlamaEngine.Companion.ImageTiming(
        encodeMs = preferences.getLong(KEY_IMAGE_ENCODE_MS + suffix, 0L),
        perStepMs = preferences.getLong(KEY_IMAGE_PER_STEP_MS + suffix, 0L),
        decodeMs = preferences.getLong(KEY_IMAGE_DECODE_MS + suffix, 0L),
        steps = preferences.getInt(KEY_IMAGE_TIMING_STEPS + suffix, 0),
        width = preferences.getInt(KEY_IMAGE_TIMING_WIDTH + suffix, 0),
        height = preferences.getInt(KEY_IMAGE_TIMING_HEIGHT + suffix, 0),
        cfg = preferences.getFloat(KEY_IMAGE_TIMING_CFG + suffix, 0f),
        promptChars = preferences.getInt(KEY_IMAGE_TIMING_PROMPT_CHARS + suffix, 0),
        modelId = if (suffix.isEmpty()) preferences.getString(KEY_IMAGE_TIMING_MODEL, "").orEmpty() else "",
    )

    fun setImageTiming(context: Context, timing: LlamaEngine.Companion.ImageTiming) =
        setImageTiming(prefs(context), timing)

    @Synchronized
    internal fun setImageTiming(preferences: SharedPreferences, timing: LlamaEngine.Companion.ImageTiming) {
        if (timing.encodeMs <= 0 || timing.perStepMs <= 0 || timing.decodeMs <= 0) return
        val legacy = readImageTiming(preferences)
        val editor = preferences.edit()
        // Keep the previous checkpoint's measurement when replacing the legacy slot.
        if (legacy.modelId.isNotEmpty() &&
            legacy.modelId != timing.modelId &&
            legacy.encodeMs > 0L &&
            legacy.perStepMs > 0L &&
            legacy.decodeMs > 0L &&
            !preferences.contains("$KEY_IMAGE_ENCODE_MS.${legacy.modelId}")
        ) {
            editor.putImageTiming(legacy, suffix = ".${legacy.modelId}")
        }
        if (timing.modelId.isNotEmpty()) editor.putImageTiming(timing, suffix = ".${timing.modelId}")
        editor.putImageTiming(timing, suffix = "")
            .putString(KEY_IMAGE_TIMING_MODEL, timing.modelId)
            .apply()
    }

    private fun SharedPreferences.Editor.putImageTiming(
        timing: LlamaEngine.Companion.ImageTiming,
        suffix: String,
    ): SharedPreferences.Editor =
        putLong(KEY_IMAGE_ENCODE_MS + suffix, timing.encodeMs)
            .putLong(KEY_IMAGE_PER_STEP_MS + suffix, timing.perStepMs)
            .putLong(KEY_IMAGE_DECODE_MS + suffix, timing.decodeMs)
            .putInt(KEY_IMAGE_TIMING_STEPS + suffix, timing.steps)
            .putInt(KEY_IMAGE_TIMING_WIDTH + suffix, timing.width)
            .putInt(KEY_IMAGE_TIMING_HEIGHT + suffix, timing.height)
            .putFloat(KEY_IMAGE_TIMING_CFG + suffix, timing.cfg)
            .putInt(KEY_IMAGE_TIMING_PROMPT_CHARS + suffix, timing.promptChars)

    fun getImageGenSeed(context: Context): Long =
        getImageGenSeed(prefs(context))

    internal fun getImageGenSeed(preferences: SharedPreferences): Long =
        preferences.getLong(KEY_IMAGE_SEED, RANDOM_IMAGE_SEED)

    /** Clamps to sdcpp's 32-bit seed range; negative keeps it random. */
    fun setImageGenSeed(context: Context, seed: Long) =
        setImageGenSeed(prefs(context), seed)

    internal fun setImageGenSeed(preferences: SharedPreferences, seed: Long) {
        val stored = if (seed < 0) RANDOM_IMAGE_SEED else seed and 0xffffffffL
        preferences.edit().putLong(KEY_IMAGE_SEED, stored).apply()
    }

    fun isImageToolEnabled(context: Context, activeBackend: RuntimeBackend): Boolean =
        isImageToolEnabled(prefs(context), activeBackend)

    internal fun isImageToolEnabled(preferences: SharedPreferences, activeBackend: RuntimeBackend): Boolean =
        activeBackend.isHexagonNpu && imageToolRequested(preferences)

    internal fun imageToolRequested(preferences: SharedPreferences): Boolean =
        preferences.getBoolean(KEY_IMAGE_CHAT_TOOL, false)

    fun setImageToolEnabled(context: Context, enabled: Boolean) =
        setImageToolEnabled(prefs(context), enabled)

    internal fun setImageToolEnabled(preferences: SharedPreferences, enabled: Boolean) {
        preferences.edit().putBoolean(KEY_IMAGE_CHAT_TOOL, enabled).apply()
    }

    fun getImageNegativePrompt(context: Context): String =
        getImageNegativePrompt(prefs(context))

    internal fun getImageNegativePrompt(preferences: SharedPreferences): String =
        preferences.getString(KEY_IMAGE_NEGATIVE, "") ?: ""

    fun setImageNegativePrompt(context: Context, prompt: String) =
        setImageNegativePrompt(prefs(context), prompt)

    internal fun setImageNegativePrompt(preferences: SharedPreferences, prompt: String) {
        preferences.edit().putString(KEY_IMAGE_NEGATIVE, prompt.trim()).apply()
    }

    /** Directory holding generated PNGs (outside cacheDir so history survives). */
    fun imageOutputDir(context: Context): File =
        File(context.filesDir, "generated_images").apply { mkdirs() }

    internal fun extraOwnerKey(modelId: String, name: String): String =
        "$KEY_SHARED_EXTRA.$modelId.$name"

    internal fun isExtraFileOwned(context: Context, modelId: String, name: String): Boolean =
        prefs(context).getBoolean(extraOwnerKey(modelId, name), false)

    internal fun claimExtraFile(context: Context, model: ModelInfo, name: String) {
        prefs(context).edit().putBoolean(extraOwnerKey(model.id, name), true).apply()
    }

    internal fun dropExtraOwnership(context: Context, model: ModelInfo, name: String) {
        prefs(context).edit().remove(extraOwnerKey(model.id, name)).apply()
    }

    internal fun extraOwners(context: Context, name: String): List<String> {
        val p = prefs(context)
        return ModelInfo.ALL_KNOWN_MODELS
            .filter { it.extraFiles.contains(name) && p.getBoolean(extraOwnerKey(it.id, name), false) }
            .map { it.id }
    }

    internal fun extraTmpOwnerKey(name: String): String =
        "$KEY_SHARED_EXTRA_TMP_OWNER.$name"

    internal fun getSharedExtraTmpOwner(context: Context, name: String): String? =
        getSharedExtraTmpOwner(prefs(context), name)

    internal fun getSharedExtraTmpOwner(preferences: SharedPreferences, name: String): String? =
        preferences.getString(extraTmpOwnerKey(name), null)?.takeIf { it.isNotBlank() }

    internal fun setSharedExtraTmpOwner(context: Context, name: String, modelId: String) =
        setSharedExtraTmpOwner(prefs(context), name, modelId)

    internal fun setSharedExtraTmpOwner(preferences: SharedPreferences, name: String, modelId: String) {
        preferences.edit().putString(extraTmpOwnerKey(name), modelId).apply()
    }

    internal fun clearSharedExtraTmpOwner(
        context: Context,
        name: String,
        expectedModelId: String? = null
    ) = clearSharedExtraTmpOwner(prefs(context), name, expectedModelId)

    internal fun clearSharedExtraTmpOwner(
        preferences: SharedPreferences,
        name: String,
        expectedModelId: String? = null
    ) {
        val key = extraTmpOwnerKey(name)
        if (expectedModelId != null && preferences.getString(key, null) != expectedModelId) {
            return
        }
        preferences.edit().remove(key).apply()
    }

    fun isValidLocalApiPort(port: Int): Boolean =
        port in MIN_LOCAL_API_PORT..MAX_LOCAL_API_PORT

    /**
     * Parses a user-entered port string. An empty/blank string falls back to
     * [DEFAULT_LOCAL_API_PORT]; any non-numeric or out-of-range value returns null.
     */
    fun parseValidLocalApiPort(raw: String): Int? {
        val trimmed = raw.trim()
        if (trimmed.isEmpty()) return DEFAULT_LOCAL_API_PORT
        val parsed = trimmed.toIntOrNull() ?: return null
        return parsed.takeIf { isValidLocalApiPort(it) }
    }

    fun getLocalApiPort(context: Context): Int = getLocalApiPort(prefs(context))

    internal fun getLocalApiPort(preferences: SharedPreferences): Int {
        val stored = preferences.getInt(KEY_LOCAL_API_PORT, DEFAULT_LOCAL_API_PORT)
        return if (isValidLocalApiPort(stored)) stored else DEFAULT_LOCAL_API_PORT
    }

    fun setLocalApiPort(context: Context, port: Int): Boolean =
        setLocalApiPort(prefs(context), port)

    internal fun setLocalApiPort(preferences: SharedPreferences, port: Int): Boolean {
        if (!isValidLocalApiPort(port)) return false
        preferences.edit().putInt(KEY_LOCAL_API_PORT, port).apply()
        return true
    }

    /** Opt-in LAN binding for the Local API server. Strictly defaults to false (127.0.0.1 only). */
    fun isLocalApiLanEnabled(context: Context): Boolean = isLocalApiLanEnabled(prefs(context))

    internal fun isLocalApiLanEnabled(preferences: SharedPreferences): Boolean =
        preferences.getBoolean(KEY_LOCAL_API_LAN_ENABLED, false)

    fun setLocalApiLanEnabled(context: Context, enabled: Boolean) =
        setLocalApiLanEnabled(prefs(context), enabled)

    internal fun setLocalApiLanEnabled(preferences: SharedPreferences, enabled: Boolean) {
        preferences.edit().putBoolean(KEY_LOCAL_API_LAN_ENABLED, enabled).apply()
    }

    fun localApiBindHost(lanEnabled: Boolean): String =
        if (lanEnabled) LOCAL_API_BIND_LAN else LOCAL_API_BIND_LOOPBACK

    enum class ImageApiPortValidation {
        VALID,
        INVALID_RANGE,
        COLLIDES_WITH_LLM,
    }

    data class ImageApiPortCheck(
        val port: Int?,
        val status: ImageApiPortValidation,
    )

    fun isValidImageApiPort(port: Int, llmApiPort: Int = -1): Boolean =
        isValidLocalApiPort(port) && (llmApiPort <= 0 || port != llmApiPort)

    /**
     * Checks whether [candidateLlmPort] collides with the Image Local API port
     * (either the currently running Image API port or the configured port).
     * Returns the conflicting port number, or null if there is no collision.
     */
    fun llmPortConflictsWithImageApi(
        candidateLlmPort: Int,
        configuredImagePort: Int,
        runningImagePort: Int = 0,
    ): Int? {
        if (runningImagePort > 0 && candidateLlmPort == runningImagePort) {
            return runningImagePort
        }
        if (configuredImagePort > 0 && candidateLlmPort == configuredImagePort) {
            return configuredImagePort
        }
        return null
    }

    /**
     * Parses and validates a user-entered Image Local API port string.
     *
     * Blank input defaults to [DEFAULT_IMAGE_API_PORT] (8081) unless that port
     * collides with [llmApiPort], in which case [ImageApiPortValidation.COLLIDES_WITH_LLM]
     * is reported so the caller never silently binds over the LLM API server.
     */
    fun validateImageApiPort(raw: String, llmApiPort: Int = -1): ImageApiPortCheck {
        val trimmed = raw.trim()
        val parsed = if (trimmed.isEmpty()) {
            DEFAULT_IMAGE_API_PORT
        } else {
            trimmed.toIntOrNull()
                ?: return ImageApiPortCheck(null, ImageApiPortValidation.INVALID_RANGE)
        }
        if (!isValidLocalApiPort(parsed)) {
            return ImageApiPortCheck(null, ImageApiPortValidation.INVALID_RANGE)
        }
        if (llmApiPort > 0 && parsed == llmApiPort) {
            return ImageApiPortCheck(null, ImageApiPortValidation.COLLIDES_WITH_LLM)
        }
        return ImageApiPortCheck(parsed, ImageApiPortValidation.VALID)
    }

    fun getImageApiPort(context: Context): Int = getImageApiPort(prefs(context))

    internal fun getImageApiPort(preferences: SharedPreferences): Int {
        val llmPort = getLocalApiPort(preferences)
        val hasStored = preferences.contains(KEY_IMAGE_API_PORT)
        val stored = preferences.getInt(KEY_IMAGE_API_PORT, DEFAULT_IMAGE_API_PORT)
        if (hasStored && isValidImageApiPort(stored, llmPort)) {
            return stored
        }
        val candidate = if (isValidLocalApiPort(stored) && stored != llmPort) {
            stored
        } else {
            DEFAULT_IMAGE_API_PORT
        }
        if (candidate != llmPort) return candidate
        return if (llmPort < MAX_LOCAL_API_PORT) llmPort + 1 else MIN_LOCAL_API_PORT
    }

    fun setImageApiPort(context: Context, port: Int, activeLlmPort: Int = -1): Boolean =
        setImageApiPort(prefs(context), port, activeLlmPort)

    internal fun setImageApiPort(
        preferences: SharedPreferences,
        port: Int,
        activeLlmPort: Int = -1,
    ): Boolean {
        val configuredLlmPort = getLocalApiPort(preferences)
        if (!isValidImageApiPort(port, configuredLlmPort)) return false
        if (activeLlmPort > 0 && port == activeLlmPort) return false
        preferences.edit().putInt(KEY_IMAGE_API_PORT, port).apply()
        return true
    }

    /** Opt-in LAN binding for the Image Local API server. Strictly defaults to false (127.0.0.1 only). */
    fun isImageApiLanEnabled(context: Context): Boolean = isImageApiLanEnabled(prefs(context))

    internal fun isImageApiLanEnabled(preferences: SharedPreferences): Boolean =
        preferences.getBoolean(KEY_IMAGE_API_LAN_ENABLED, false)

    fun setImageApiLanEnabled(context: Context, enabled: Boolean) =
        setImageApiLanEnabled(prefs(context), enabled)

    internal fun setImageApiLanEnabled(preferences: SharedPreferences, enabled: Boolean) {
        preferences.edit().putBoolean(KEY_IMAGE_API_LAN_ENABLED, enabled).apply()
    }
}
