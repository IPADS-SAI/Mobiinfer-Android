package com.mobiinfer.demo.imagegen

import android.app.ActivityManager
import android.content.Context
import com.mobiinfer.demo.LocaleManager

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
    fun chatSystemMessage(
        language: LocaleManager.AppLanguage,
        toolEnabled: Boolean,
        defaultWidth: Int,
        defaultHeight: Int,
        defaultSteps: Int,
        defaultCfg: Float
    ): String {
        if (!toolEnabled) return ""
        return systemMessage(
            language = language,
            toolEnabled = true,
            defaultWidth = defaultWidth,
            defaultHeight = defaultHeight,
            defaultSteps = defaultSteps,
            defaultCfg = defaultCfg,
        )
    }

    fun systemMessage(
        language: LocaleManager.AppLanguage,
        toolEnabled: Boolean,
        defaultWidth: Int,
        defaultHeight: Int,
        defaultSteps: Int,
        defaultCfg: Float
    ): String {
        if (!toolEnabled) return base(language)
        val section = ImageTool.systemPromptSection(
            defaultWidth = defaultWidth,
            defaultHeight = defaultHeight,
            defaultSteps = defaultSteps,
            defaultCfg = defaultCfg,
            lora = null
        )
        // English tool lines in a non-English prompt are intentional: models
        // follow tool syntax best in English, and the instruction to answer
        // in the user's language is right above it.
        return base(language) + "\n\n" + section
    }

    fun systemMessage(
        isChinese: Boolean,
        toolEnabled: Boolean,
        defaultWidth: Int,
        defaultHeight: Int,
        defaultSteps: Int,
        defaultCfg: Float
    ): String = systemMessage(
        language = if (isChinese) LocaleManager.AppLanguage.ZH else LocaleManager.AppLanguage.EN,
        toolEnabled = toolEnabled,
        defaultWidth = defaultWidth,
        defaultHeight = defaultHeight,
        defaultSteps = defaultSteps,
        defaultCfg = defaultCfg,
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

    /** Advisory heap-ish headroom the system reports as "available". */
    fun availableBytes(context: Context): Long {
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
     * Whether the text-to-image stack of [imageFootprintBytes] can be loaded
     * alongside the resident language model. Uses the user's configured
     * runtime budget as the language model's share instead of guessing it from
     * the GGUF size, because the expert/bundle layouts differ.
     */
    fun fitsAlongsideLanguageModel(
        context: Context,
        imageFootprintBytes: Long
    ): Boolean {
        // Keep a slice for the UI, the result bitmap and the allocator. The
        // footprint passed in is the model files themselves; everything the draw
        // allocates on top of them comes out of this reserve.
        val reserve = 512L * 1024 * 1024
        val need = imageFootprintBytes + reserve
        val free = availableBytes(context)
        // `free` already excludes whatever the language model holds right now,
        // so subtracting its configured budget as well charged it twice - and
        // that budget defaults to 8000 MB to leave room for a 35B checkpoint,
        // while a resident qwen3-vl-4b measures 781 MB. On a device with room for
        // both, that arithmetic came out negative and the chat model was evicted
        // and reloaded on every single draw.
        return free >= need
    }
}
