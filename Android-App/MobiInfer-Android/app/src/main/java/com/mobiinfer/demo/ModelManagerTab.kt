package com.mobiinfer.demo

internal enum class ModelManagerTab {
    LLM,
    OMNI,
    IMAGE,
    VIDEO;

    val requiresNpu: Boolean get() = this == IMAGE || this == VIDEO
    val showsLanguageSettings: Boolean get() = this == LLM || this == OMNI

    companion object {
        fun forModel(model: ModelInfo): ModelManagerTab = when {
            model.isH3Video -> VIDEO
            model.isOmni -> OMNI
            model.isImage -> IMAGE
            else -> LLM
        }

        fun fromPreference(value: String?): ModelManagerTab? = entries.firstOrNull { it.name == value }
    }
}
