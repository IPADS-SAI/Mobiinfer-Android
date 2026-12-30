package com.mobiinfer.demo

import android.content.Context
import android.content.SharedPreferences
import androidx.annotation.StringRes
import androidx.appcompat.app.AlertDialog
import java.io.File
import java.util.Locale

object OmniVoicePresetRegistry {
    const val DEFAULT_PRESET_ID = "default"
    const val PREF_SELECTED_PRESET_ID = "omni_voice_preset_id"

    data class Preset(val id: String, val promptCache: File)

    private val defaultCacheNames = listOf(
        "prompt_cache-nt4.gguf",
        "prompt_cache-nt3.gguf",
        "prompt_cache-nt6.gguf",
        "prompt_cache.gguf",
    )
    private val slugPattern = Regex("[a-z0-9]+(?:[-_][a-z0-9]+)*")
    private const val NAMED_CACHE_PREFIX = "prompt_cache-nt3-"
    private const val BUNDLE_PREFIX = "prompt_bundle_"
    private const val CACHE_EXTENSION = ".gguf"
    private const val MIN_CACHE_BYTES_EXCLUSIVE = 64L

    /**
     * Returns the default first, followed by named presets in ID order. A standalone
     * named nt3 cache takes precedence over a bundle with the same ID. Within a
     * bundle, known cache names use the default priority, then other names sort by filename.
     */
    fun discoverPresets(token2wavDir: File): List<Preset> {
        val root = runCatching { token2wavDir.canonicalFile }.getOrNull() ?: return emptyList()
        val entries = root.listFiles().orEmpty().filter { isContained(root, it) }.sortedBy { it.name }
        val presets = linkedMapOf<String, Preset>()
        preferredCache(entries, allowOtherNames = false)?.let {
            presets[DEFAULT_PRESET_ID] = Preset(DEFAULT_PRESET_ID, it)
        }

        for (entry in entries) {
            val name = entry.name
            if (!name.startsWith(NAMED_CACHE_PREFIX) || !name.endsWith(CACHE_EXTENSION)) continue
            val id = canonicalId(name.removePrefix(NAMED_CACHE_PREFIX).removeSuffix(CACHE_EXTENSION))
            if (id == null || id == DEFAULT_PRESET_ID || !isUsableCache(entry)) continue
            presets.putIfAbsent(id, Preset(id, entry))
        }
        for (entry in entries) {
            if (!entry.name.startsWith(BUNDLE_PREFIX) || !entry.isDirectory) continue
            val id = canonicalId(entry.name.removePrefix(BUNDLE_PREFIX))
            if (id == null || id == DEFAULT_PRESET_ID || id in presets) continue
            val cache = preferredCache(entry.listFiles().orEmpty().filter { isContained(root, it) }, allowOtherNames = true)
                ?: continue
            presets[id] = Preset(id, cache)
        }
        return listOfNotNull(presets.remove(DEFAULT_PRESET_ID)) + presets.values.sortedBy { it.id }
    }

    fun getSelectedPresetId(preferences: SharedPreferences): String =
        preferences.getString(PREF_SELECTED_PRESET_ID, null)?.let(::canonicalId) ?: DEFAULT_PRESET_ID

    fun setSelectedPresetId(preferences: SharedPreferences, selectedId: String) {
        val id = requireNotNull(canonicalId(selectedId)) { "Invalid voice preset ID" }
        preferences.edit().putString(PREF_SELECTED_PRESET_ID, id).apply()
    }

    fun resolveSelectedPromptCachePath(token2wavDir: File, selectedId: String): String? =
        effectivePreset(discoverPresets(token2wavDir), selectedId)?.promptCache?.absolutePath

    internal fun selectedOverride(context: Context, modelRoot: File, model: ModelInfo): String? {
        val selected = getSelectedPresetId(ModelPrefsStore.prefs(context))
        if (selected == DEFAULT_PRESET_ID) return null
        val dir = ModelStorage.resolveOmniToken2WavDir(modelRoot, model) ?: return null
        return discoverPresets(dir).firstOrNull { it.id == selected }?.promptCache?.canonicalPath
    }

    internal fun stagePromptCache(sourceDir: File, stagedDir: File, selectedCache: File): File {
        val source = sourceDir.canonicalFile
        val selected = selectedCache.canonicalFile
        check(selected != source && selected.startsWith(source) && isUsableCache(selected)) {
            "Selected Omni voice preset is outside the validated Token2Wav directory"
        }
        // The private view preserves the layout and may expose verified source files via symlinks.
        val staged = File(stagedDir, selected.relativeTo(source).path)
        check(isUsableCache(staged)) { "Selected Omni voice preset is missing from the sidecar view" }
        return staged
    }

    fun displayName(context: Context, presetId: String): String {
        val id = canonicalId(presetId) ?: DEFAULT_PRESET_ID
        val label = when (id) {
            DEFAULT_PRESET_ID -> R.string.omni_voice_preset_default
            "zh" -> R.string.omni_voice_preset_zh
            "en" -> R.string.omni_voice_preset_en
            "male" -> R.string.omni_voice_preset_male
            "female" -> R.string.omni_voice_preset_female
            "warm" -> R.string.omni_voice_preset_warm
            "assistant" -> R.string.omni_voice_preset_assistant
            else -> return id.split('-').joinToString(" ") { word ->
                word.replaceFirstChar { it.titlecase(Locale.ROOT) }
            }
        }
        return context.getString(label)
    }

    internal data class PickerOption(val id: String, @field:StringRes val labelRes: Int? = null)

    internal fun discoverInstalledOptions(
        models: List<ModelInfo>,
        isInstalled: (ModelInfo) -> Boolean,
        token2wavDir: (ModelInfo) -> File?,
        activeModelId: String? = null,
        nt2Requested: () -> Boolean = { false },
    ): List<PickerOption> {
        val directories = models.asSequence()
            .filter { it.supportsDuplex && isInstalled(it) }
            .mapNotNull(token2wavDir)
            .distinct()
            .toList()
        if (directories.isEmpty()) return emptyList()

        val namedIds = directories.flatMap(::discoverPresets)
            .map { it.id }
            .filter { it != DEFAULT_PRESET_ID }
            .toSortedSet()
        val activeDirectory = models.firstOrNull { it.id == activeModelId && it.supportsDuplex && isInstalled(it) }
            ?.let(token2wavDir)
        val defaults = activeDirectory?.let(::listOf) ?: directories
        val defaultLabel = if (defaults.all { usesChineseDefault(it, nt2Requested()) }) {
            R.string.omni_voice_preset_default_zh
        } else {
            R.string.omni_voice_preset_default
        }
        return listOf(PickerOption(DEFAULT_PRESET_ID, defaultLabel)) + namedIds.map { PickerOption(it) }
    }

    private fun usesChineseDefault(directory: File, nt2Requested: Boolean): Boolean {
        val root = runCatching { directory.canonicalFile }.getOrNull() ?: return false
        // Match the native Duplex order for the packaged Chinese cache and raw fallback.
        val candidates = if (nt2Requested) {
            listOf("prompt_cache-nt2.gguf", "prompt_cache-nt3.gguf", "prompt_cache.gguf") + defaultCacheNames
        } else {
            defaultCacheNames
        }
        val defaultCache = (candidates + "prompt_bundle_en/prompt_cache.gguf").firstOrNull { path ->
            val cache = File(root, path)
            isContained(root, cache) && isUsableCache(cache) &&
                (path != "prompt_cache-nt2.gguf" || GgufMetadataReader.hasNt2PromptCache(cache))
        }
        if (defaultCache != null) {
            return defaultCache == "prompt_cache-nt4.gguf" || defaultCache == "prompt_cache-nt3.gguf"
        }
        return listOf(root, File(root, "prompt_bundle_en"), File(root, "prompt_bundle_zh"))
            .firstOrNull { (it == root || isContained(root, it)) && ModelStorage.hasRawToken2WavPrompt(it) }
            ?.name == "prompt_bundle_zh"
    }

    /** Use an Activity context and the same preferences as the session path resolver. */
    internal fun showVoicePresetPickerDialog(
        context: Context,
        options: List<PickerOption>,
        preferences: SharedPreferences,
    ): AlertDialog {
        val dialog = AlertDialog.Builder(context)
            .setTitle(R.string.omni_voice_preset_picker_title)
        if (options.isEmpty()) {
            return dialog.setMessage(R.string.omni_voice_preset_unavailable)
                .setPositiveButton(android.R.string.ok, null)
                .show()
        }
        val selectedId = getSelectedPresetId(preferences)
        val selected = options.indexOfFirst { it.id == selectedId }.coerceAtLeast(0)
        val labels = options.map { option ->
            option.labelRes?.let(context::getString) ?: displayName(context, option.id)
        }.toTypedArray()
        return dialog.setNegativeButton(android.R.string.cancel, null)
            .setSingleChoiceItems(labels, selected) { picker, index ->
                setSelectedPresetId(preferences, options[index].id)
                picker.dismiss()
            }
            .show()
    }

    private fun effectivePreset(presets: List<Preset>, selectedId: String): Preset? {
        val id = canonicalId(selectedId)
        return presets.firstOrNull { it.id == id }
            ?: presets.firstOrNull { it.id == DEFAULT_PRESET_ID }
    }

    private fun canonicalId(slug: String): String? {
        val normalized = slug.lowercase(Locale.ROOT)
        return normalized.takeIf(slugPattern::matches)?.replace('_', '-')
    }

    private fun preferredCache(entries: List<File>, allowOtherNames: Boolean): File? {
        val caches = entries.filter {
            it.name.startsWith("prompt_cache") && it.name.endsWith(CACHE_EXTENSION) &&
                isUsableCache(it)
        }
        val byName = caches.associateBy { it.name }
        return defaultCacheNames.firstNotNullOfOrNull { byName[it] }
            ?: caches.takeIf { allowOtherNames }?.minByOrNull { it.name }
    }

    private fun isContained(root: File, entry: File): Boolean =
        runCatching { entry.canonicalPath.startsWith(root.path + File.separator) }.getOrDefault(false)

    private fun isUsableCache(file: File): Boolean =
        ModelStorage.isCompleteModelFile(file) && file.length() > MIN_CACHE_BYTES_EXCLUSIVE
}
