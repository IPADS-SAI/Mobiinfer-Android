package com.mobiinfer.demo.imagegen

import android.app.ActivityManager
import android.content.Context
import com.mobiinfer.demo.ImageApiMemoryGuard
import com.mobiinfer.demo.LocaleManager
import com.mobiinfer.demo.RuntimeBackend
import java.io.File

/**
 * Builds the system message a chat model is loaded with.
 *
 * The base text is per-language ([LocaleManager.AppLanguage]). When the
 * generate_image tool is available it is appended as plain instructions, or -
 * if the model's own chat template already renders `tools` - as a template
 * argument, so the model sees the tool in the exact shape it was trained on.
 * The identity of each call is the same either way: [ImageTool.OPEN]/[ImageTool.CLOSE]
 * wrapped JSON.
 */
object SystemPrompts {

    private const val BASE_ZH = "你是 MobiInfer，一个运行在手机本地的 AI 助手。请使用与用户相同的语言回答，简洁准确。"
    private const val BASE_EN = "You are MobiInfer, a helpful assistant running locally on a phone. Answer in the user's language, concisely and accurately."
    private const val BASE_DE = "Du bist MobiInfer, ein hilfreicher Assistent, der lokal auf dem Smartphone läuft. Antworte präzise und knapp in der Sprache des Nutzers."

    /**
     * The OpenAI-compatible tool array handed to a tool-aware template
     * (`[{"type":"function", ...}]`), or null when the tool is off.
     */
    fun toolSchemasJson(toolEnabled: Boolean): String? =
        if (toolEnabled) "[${toolSchema()}]" else null

    /** The assistant persona without any tool instructions. */
    fun base(language: LocaleManager.AppLanguage): String = when (language) {
        LocaleManager.AppLanguage.ZH -> BASE_ZH
        LocaleManager.AppLanguage.EN -> BASE_EN
        LocaleManager.AppLanguage.DE -> BASE_DE
    }

    /** Convenience overload kept for binary/test compatibility. */
    fun base(isChinese: Boolean): String =
        base(if (isChinese) LocaleManager.AppLanguage.ZH else LocaleManager.AppLanguage.EN)

    /**
     * Production chat-prompt policy used by `MainActivity`: returns an empty
     * string when the image tool is off (leaving the chat model on its own
     * default behavior), and returns the localized persona + tool section
     * when the tool is enabled.
     */
    @JvmOverloads
    fun chatSystemMessage(
        language: LocaleManager.AppLanguage,
        toolEnabled: Boolean,
        defaultWidth: Int,
        defaultHeight: Int,
        defaultSteps: Int,
        defaultCfg: Float,
        templateKnowsTools: Boolean = false,
    ): String {
        if (!toolEnabled) return ""
        return systemMessage(
            language = language,
            toolEnabled = true,
            defaultWidth = defaultWidth,
            defaultHeight = defaultHeight,
            defaultSteps = defaultSteps,
            defaultCfg = defaultCfg,
            templateKnowsTools = templateKnowsTools,
        )
    }

    @JvmOverloads
    fun systemMessage(
        language: LocaleManager.AppLanguage,
        toolEnabled: Boolean,
        defaultWidth: Int,
        defaultHeight: Int,
        defaultSteps: Int,
        defaultCfg: Float,
        templateKnowsTools: Boolean = false,
    ): String {
        if (!toolEnabled) return base(language)
        val section = if (templateKnowsTools) {
            ImageTool.nativeToolPromptHint()
        } else {
            ImageTool.systemPromptSection(
                defaultWidth = defaultWidth,
                defaultHeight = defaultHeight,
                defaultSteps = defaultSteps,
                defaultCfg = defaultCfg,
                lora = null,
            )
        }
        // English tool lines in a non-English prompt are intentional: models
        // follow tool guidance best in English, and the instruction to answer
        // in the user's language is right above it.
        return base(language) + "\n\n" + section
    }

    @JvmOverloads
    fun systemMessage(
        isChinese: Boolean,
        toolEnabled: Boolean,
        defaultWidth: Int,
        defaultHeight: Int,
        defaultSteps: Int,
        defaultCfg: Float,
        templateKnowsTools: Boolean = false,
    ): String = systemMessage(
        language = if (isChinese) LocaleManager.AppLanguage.ZH else LocaleManager.AppLanguage.EN,
        toolEnabled = toolEnabled,
        defaultWidth = defaultWidth,
        defaultHeight = defaultHeight,
        defaultSteps = defaultSteps,
        defaultCfg = defaultCfg,
        templateKnowsTools = templateKnowsTools,
    )

    /**
     * True when the template renders tool definitions, i.e. it is a real
     * function-calling template rather than a plain chatml template.
     */
    fun templateSupportsTools(template: String?): Boolean {
        if (template.isNullOrBlank()) return false
        return template.contains("tools", ignoreCase = true)
    }

    /**
     * Tool schema passed to templates that support it. The regexes mirror the
     * literal protocol the model is also told about in the system text.
     */
    fun toolSchema(): String =
        """{"type":"function","function":{"name":"${ImageTool.NAME}",""" +
            """"description":"Generate an image on this device from a text prompt. Use it whenever the user asks for a picture.",""" +
            """"parameters":{"type":"object","properties":{"prompt":{"type":"string","description":"Detailed English visual description of the image"}},""" +
            """"required":["prompt"]}}}"""
}

/** Memory helpers around the two model stacks. */
object MemoryBudget {

    /**
     * System / UI / bitmap / allocator reserve kept free above the image
     * stack's weights and dynamic DiT/VAE compute buffers so Android lmkd
     * and FastRPC/DMA-BUF mappings stay clear of low-memory exhaustion.
     */
    const val IMAGE_SYSTEM_RESERVE_BYTES: Long = 1536L * 1024L * 1024L

    /**
     * Minimum dynamic runtime compute headroom (DiT activation + VAE scratch)
     * even at small resolutions such as 512x512.
     */
    const val IMAGE_MIN_RUNTIME_COMPUTE_BYTES: Long = 1024L * 1024L * 1024L

    /**
     * Measured untiled 1024x1024 conv2dhmx VAE compute buffer + safety margin
     * (~2.80 GiB, matching `tools/imagegen/image_policy.h::kUntiledComputeBufGiB1024`).
     */
    const val UNTILED_VAE_COMPUTE_AT_1024_BYTES: Long = 2867L * 1024L * 1024L

    /** Upper cap for runtime compute estimation to prevent overflow on extreme dimensions. */
    const val MAX_RUNTIME_COMPUTE_BYTES: Long = 4096L * 1024L * 1024L

    /**
     * Minimum MemAvailable required to keep a warm idle [com.mobiinfer.demo.ImageEngine]
     * resident while a non-MoE dense chat model loads or runs a turn.
     */
    const val MIN_FREE_FOR_DENSE_LLM_WITH_WARM_IMAGE_BYTES: Long = 4096L * 1024L * 1024L

    /**
     * Advisory available physical RAM matching native `image_jni.cpp` and
     * `llama-moe-slot-pf-delta.cpp`: reads `/proc/meminfo` `MemAvailable`
     * first and falls back to [ActivityManager.MemoryInfo.availMem].
     */
    fun availableBytes(context: Context): Long {
        val fromProc = try {
            val file = File("/proc/meminfo")
            if (file.isFile && file.canRead()) {
                ImageApiMemoryGuard.parseProcMemAvailableBytes(file.readText(Charsets.UTF_8))
            } else {
                null
            }
        } catch (_: Exception) {
            null
        }
        if (fromProc != null) return fromProc
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val info = ActivityManager.MemoryInfo()
        am.getMemoryInfo(info)
        return info.availMem
    }

    /** Total physical RAM of the device. */
    fun totalBytes(context: Context): Long {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val info = ActivityManager.MemoryInfo()
        am.getMemoryInfo(info)
        return info.totalMem
    }

    /**
     * Estimates dynamic HTP0/DMA-BUF runtime compute buffer demand for a draw
     * of [width] x [height], scaling linearly from the measured 2.80 GiB
     * 1024x1024 untiled VAE compute buffer with a 1.0 GiB floor.
     */
    fun estimatedImageRuntimeComputeBytes(width: Int, height: Int): Long {
        val safeW = if (width > 0) width.toLong() else 512L
        val safeH = if (height > 0) height.toLong() else 512L
        val pixelRatio = (safeW.toDouble() * safeH.toDouble()) / (1024.0 * 1024.0)
        val scaled = (UNTILED_VAE_COMPUTE_AT_1024_BYTES.toDouble() * pixelRatio).toLong()
        return scaled.coerceIn(IMAGE_MIN_RUNTIME_COMPUTE_BYTES, MAX_RUNTIME_COMPUTE_BYTES)
    }

    /**
     * Total MemAvailable required to cold-load an image stack of
     * [imageFootprintBytes] and execute a [width] x [height] draw without
     * starving the OS or a resident dense chat model.
     */
    fun requiredBytesForImage(
        imageFootprintBytes: Long,
        width: Int = 512,
        height: Int = 512,
    ): Long {
        val weights = imageFootprintBytes.coerceAtLeast(0L)
        val runtimeAndReserve = estimatedImageRuntimeComputeBytes(width, height) + IMAGE_SYSTEM_RESERVE_BYTES
        return if (weights > Long.MAX_VALUE - runtimeAndReserve) {
            Long.MAX_VALUE
        } else {
            weights + runtimeAndReserve
        }
    }

    /**
     * Incremental MemAvailable required to execute a [width] x [height] draw on
     * an already-warm [com.mobiinfer.demo.ImageEngine] whose weights are already
     * accounted for in `MemAvailable`.
     */
    fun requiredBytesForWarmImageDraw(
        width: Int = 512,
        height: Int = 512,
    ): Long = estimatedImageRuntimeComputeBytes(width, height) + IMAGE_SYSTEM_RESERVE_BYTES

    /**
     * Pure JVM-testable coexistence check between the text-to-image stack and a
     * resident language model.
     *
     * Hexagon chat models share DSP resources with ImageGen. Imported models
     * can retain large model and expert buffers on any backend. An exposed
     * LLM Local API can also accept asynchronous turns during a draw.
     * These models must be unloaded first. Other idle chat models may stay
     * resident only when [availableBytes] covers weights (for cold loads),
     * dynamic DiT/VAE compute buffers, and the OS safety reserve.
     */
    fun fitsAlongsideLanguageModel(
        availableBytes: Long,
        imageFootprintBytes: Long,
        width: Int = 512,
        height: Int = 512,
        isLoadedLanguageModelMoe: Boolean = false,
        isLlmExternalApiExposed: Boolean = false,
        imageAlreadyWarm: Boolean = false,
        loadedBackend: RuntimeBackend? = null,
        isLoadedLanguageModelImported: Boolean = false,
    ): Boolean {
        if (requiresLanguageModelUnload(
                isLoadedLanguageModelMoe, loadedBackend, isLoadedLanguageModelImported, isLlmExternalApiExposed,
            )
        ) return false
        if (availableBytes <= 0L) return false
        val need = if (imageAlreadyWarm) {
            requiredBytesForWarmImageDraw(width, height)
        } else {
            requiredBytesForImage(imageFootprintBytes, width, height)
        }
        return availableBytes >= need
    }

    /**
     * Context-backed convenience overload for [fitsAlongsideLanguageModel].
     */
    fun fitsAlongsideLanguageModel(
        context: Context,
        imageFootprintBytes: Long,
        width: Int = 512,
        height: Int = 512,
        isLoadedLanguageModelMoe: Boolean = false,
        isLlmExternalApiExposed: Boolean = false,
        imageAlreadyWarm: Boolean = false,
        loadedBackend: RuntimeBackend? = null,
        isLoadedLanguageModelImported: Boolean = false,
    ): Boolean = fitsAlongsideLanguageModel(
        availableBytes = availableBytes(context),
        imageFootprintBytes = imageFootprintBytes,
        width = width,
        height = height,
        isLoadedLanguageModelMoe = isLoadedLanguageModelMoe,
        isLlmExternalApiExposed = isLlmExternalApiExposed,
        imageAlreadyWarm = imageAlreadyWarm,
        loadedBackend = loadedBackend,
        isLoadedLanguageModelImported = isLoadedLanguageModelImported,
    )

    internal fun requiresLanguageModelUnload(
        isMoe: Boolean,
        loadedBackend: RuntimeBackend?,
        isImported: Boolean,
        isApiExposed: Boolean,
    ): Boolean = isMoe || loadedBackend?.isHexagonNpu == true || isImported || isApiExposed
}
