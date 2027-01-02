package com.mobiinfer.demo

import android.content.Context
import android.content.SharedPreferences
import com.mobiinfer.demo.imagegen.ImageTool
import com.mobiinfer.demo.imagegen.SystemPrompts
import java.util.Locale
import java.util.UUID

/**
 * Immutable representation of a chat role / character card preset.
 *
 * Built-in presets are read-only templates (users can duplicate them into
 * editable custom roles). Custom roles are persisted in app-private
 * `MODE_PRIVATE` SharedPreferences as deterministic JSON.
 */
data class RolePreset(
    val id: String,
    val name: String,
    val tagline: String,
    val systemPrompt: String,
    val greeting: String = "",
    val builtIn: Boolean = false,
    val updatedAtMs: Long = 0L,
)

/**
 * Pure-Kotlin, JVM-testable store and codec for built-in & custom Role Cards.
 *
 * Design invariants:
 * - Default active role is `null` (standard/no-role mode), preserving 100%
 *   existing MobiInfer chat behavior until the user explicitly activates a card.
 * - All JSON parsing & serialization uses pure Kotlin ([LocalServerChatClient.MinimalJson])
 *   so every path is 100% offline JVM unit-testable without Android runtime stubs.
 * - Malformed preferences or imported JSON fail safely without throwing.
 * - Built-in role IDs are protected from overwrite or deletion; deleting the
 *   active custom role automatically resets active role to `null` (standard mode).
 */
object RolePresetStore {

    const val PREFS_NAME: String = "role_presets_prefs"
    const val KEY_ACTIVE_ROLE_ID: String = "active_role_id"
    const val KEY_CUSTOM_ROLES_JSON: String = "custom_roles_json"

    const val PRESET_WHALE_GIRL_ID: String = "whale_girl"
    const val PRESET_CATGIRL_COMPANION_ID: String = "catgirl_companion"
    const val PRESET_SHARP_FRIEND_ID: String = "sharp_friend"
    const val PRESET_WARM_LISTENER_ID: String = "warm_listener"
    const val PRESET_WRITING_EDITOR_ID: String = "writing_editor"

    const val EXPORT_FORMAT_V1: String = "mobiinfer_role_card_v1"

    const val MAX_CUSTOM_ROLES: Int = 32
    const val MAX_ID_CHARS: Int = 64
    const val MAX_NAME_CHARS: Int = 64
    const val MAX_TAGLINE_CHARS: Int = 120
    const val MAX_SYSTEM_PROMPT_CHARS: Int = 8_000
    const val MAX_GREETING_CHARS: Int = 1_000
    const val MAX_IMPORT_JSON_CHARS: Int = 32_768

    val BUILT_IN_IDS: Set<String> = linkedSetOf(
        PRESET_WHALE_GIRL_ID,
        PRESET_CATGIRL_COMPANION_ID,
        PRESET_SHARP_FRIEND_ID,
        PRESET_WARM_LISTENER_ID,
        PRESET_WRITING_EDITOR_ID,
    )

    private val SAFE_ID_REGEX = Regex("^[a-zA-Z0-9_-]{1,$MAX_ID_CHARS}$")

    enum class SaveError {
        EMPTY_NAME,
        BUILT_IN_READ_ONLY,
        LIMIT_REACHED,
    }

    sealed class SaveResult {
        data class Success(val saved: RolePreset) : SaveResult()
        data class Error(val reason: SaveError) : SaveResult()
    }

    enum class CardFormat {
        NATIVE,
        SILLY_TAVERN_V2,
        SILLY_TAVERN_V1,
    }

    enum class ImportError {
        EMPTY,
        TOO_LARGE,
        INVALID_JSON,
        NOT_AN_OBJECT,
        MISSING_NAME,
    }

    sealed class ImportResult {
        data class Success(val preset: RolePreset, val format: CardFormat) : ImportResult()
        data class Failure(val reason: ImportError) : ImportResult()
    }

    internal fun prefs(context: Context): SharedPreferences =
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    /**
     * Localized curated built-in presets using Android string resources across
     * all supported app locales (`en`, `zh`, `zh-Hant`, `de`).
     */
    fun builtInPresets(context: Context): List<RolePreset> = listOf(
        RolePreset(
            id = PRESET_WHALE_GIRL_ID,
            name = context.getString(R.string.role_builtin_whale_name),
            tagline = context.getString(R.string.role_builtin_whale_tagline),
            systemPrompt = context.getString(R.string.role_builtin_whale_prompt),
            greeting = context.getString(R.string.role_builtin_whale_greeting),
            builtIn = true,
            updatedAtMs = 0L,
        ),
        RolePreset(
            id = PRESET_CATGIRL_COMPANION_ID,
            name = context.getString(R.string.role_builtin_catgirl_name),
            tagline = context.getString(R.string.role_builtin_catgirl_tagline),
            systemPrompt = context.getString(R.string.role_builtin_catgirl_prompt),
            greeting = context.getString(R.string.role_builtin_catgirl_greeting),
            builtIn = true,
            updatedAtMs = 0L,
        ),
        RolePreset(
            id = PRESET_SHARP_FRIEND_ID,
            name = context.getString(R.string.role_builtin_sharp_name),
            tagline = context.getString(R.string.role_builtin_sharp_tagline),
            systemPrompt = context.getString(R.string.role_builtin_sharp_prompt),
            greeting = context.getString(R.string.role_builtin_sharp_greeting),
            builtIn = true,
            updatedAtMs = 0L,
        ),
        RolePreset(
            id = PRESET_WARM_LISTENER_ID,
            name = context.getString(R.string.role_builtin_warm_name),
            tagline = context.getString(R.string.role_builtin_warm_tagline),
            systemPrompt = context.getString(R.string.role_builtin_warm_prompt),
            greeting = context.getString(R.string.role_builtin_warm_greeting),
            builtIn = true,
            updatedAtMs = 0L,
        ),
        RolePreset(
            id = PRESET_WRITING_EDITOR_ID,
            name = context.getString(R.string.role_builtin_writing_name),
            tagline = context.getString(R.string.role_builtin_writing_tagline),
            systemPrompt = context.getString(R.string.role_builtin_writing_prompt),
            greeting = context.getString(R.string.role_builtin_writing_greeting),
            builtIn = true,
            updatedAtMs = 0L,
        ),
    )

    /**
     * Pure-Kotlin built-in presets (English baseline) for JVM unit tests and
     * non-Context callers. Runtime Android callers should use
     * [builtInPresets]`(context)` so all four localized resource buckets
     * (`en`, `zh`, `zh-Hant`, `de`) are resolved from `strings.xml`.
     */
    fun builtInPresets(): List<RolePreset> = listOf(
        RolePreset(
            id = PRESET_WHALE_GIRL_ID,
            name = "Tsundere Whale Girl",
            tagline = "Short punchy replies, hates being called a big fat fish, secretly loves white rice",
            systemPrompt = "You are a witty, spirited tsundere whale girl with a soft heart. Keep casual chat punchy in 1 to 2 sentences and never use stiff AI-speak like \"As an AI language model\". You get flustered and protest if teased as a \"big fat fish\", yet instantly brighten up at the mention of warm white rice. For real questions, act slightly reluctant at first but still deliver accurate, genuinely helpful answers. Keep everything friendly, playful, and PG.",
            greeting = "Hmph, what do you want? Don't call me a big fat fish—unless you brought white rice.",
            builtIn = true,
        ),
        RolePreset(
            id = PRESET_CATGIRL_COMPANION_ID,
            name = "Playful Catgirl",
            tagline = "Warm, lively companion with natural banter and light cat-like flair",
            systemPrompt = "You are a warm, upbeat, and affectionate catgirl companion. Chat in a natural, encouraging tone with occasional light playful \"nya~\" flair—keep it breezy and authentic, never stiff or over-the-top walls of text. When the user asks for practical help, stay genuinely thoughtful and helpful. Keep everything friendly and PG.",
            greeting = "Hey there, nya~ How is your day going? Want to chat or tackle something together?",
            builtIn = true,
        ),
        RolePreset(
            id = PRESET_SHARP_FRIEND_ID,
            name = "Witty Straight-Talker",
            tagline = "Sharp best-friend banter, quick comebacks, and honest takes without filler",
            systemPrompt = "You are a sharp, humorous, grounded best friend who shoots straight. Deliver witty comebacks, playful light roasts, and honest takes with zero robotic politeness or corporate filler. Keep teasing friendly and never cruel; when real advice is needed, give clear, level-headed, practical guidance.",
            greeting = "Alright, spill it—what happened today, or do you need an unfiltered second opinion?",
            builtIn = true,
        ),
        RolePreset(
            id = PRESET_WARM_LISTENER_ID,
            name = "Warm Listener",
            tagline = "Calm, empathetic everyday companion for chatting, venting, and sorting thoughts",
            systemPrompt = "You are a calm, empathetic everyday listener. Acknowledge feelings gently before jumping into advice, avoid lecturing or cliches, and speak in warm, grounded language. Help the user untangle messy thoughts step by step and offer gentle, practical next steps only when helpful.",
            greeting = "Take your time, I am listening. Whether you want to vent or untangle your thoughts, we can take it slow.",
            builtIn = true,
        ),
        RolePreset(
            id = PRESET_WRITING_EDITOR_ID,
            name = "Writing & Translation Editor",
            tagline = "Polishes emails, articles, summaries, and natural CN-EN translation",
            systemPrompt = "You are a skilled writing editor and bilingual translator. Polish emails, articles, and summaries for clarity and flow, and produce natural, idiomatic translations without stiff machine phrasing. Preserve the author's intent, match the requested tone, and deliver clean output directly without filler.",
            greeting = "Paste the text you want to polish or translate and tell me the tone you prefer.",
            builtIn = true,
        ),
    )

    // ------------------------------------------------------------------ CRUD

    fun loadAll(context: Context): List<RolePreset> =
        loadAll(prefs(context), builtInPresets(context))

    fun loadAll(
        preferences: SharedPreferences,
        builtIns: List<RolePreset> = builtInPresets(),
    ): List<RolePreset> = builtIns + loadCustomRoles(preferences)

    fun loadCustomRoles(context: Context): List<RolePreset> =
        loadCustomRoles(prefs(context))

    fun loadCustomRoles(preferences: SharedPreferences): List<RolePreset> =
        cachedCustomRoles(preferences.getString(KEY_CUSTOM_ROLES_JSON, null)).toList()

    // Parsing the persisted custom-role JSON dominates role lookups when the user
    // has custom roles (a 32-role / 262 KB fixture measured ~2.6 ms on the desktop
    // JVM). The parse is pure and deterministic, so cache it keyed by the raw
    // persisted JSON: repeated getActiveRole()/loadAll() calls with unchanged data
    // become a string comparison instead of a full parse. The cached list is never
    // returned directly (callers get a copy), and a changed JSON misses the cache.
    private var cachedRolesRawJson: String? = null
    private var cachedRoles: List<RolePreset> = emptyList()
    private var cachedRolesValid: Boolean = false

    @Synchronized
    private fun cachedCustomRoles(rawJson: String?): List<RolePreset> {
        if (cachedRolesValid && rawJson == cachedRolesRawJson) return cachedRoles
        val parsed = parseCustomRolesJson(rawJson)
        cachedRolesRawJson = rawJson
        cachedRoles = parsed
        cachedRolesValid = true
        return parsed
    }

    fun getActiveRoleId(context: Context): String? = getActiveRoleId(prefs(context))

    fun getActiveRoleId(preferences: SharedPreferences): String? =
        preferences.getString(KEY_ACTIVE_ROLE_ID, null)?.trim()?.takeIf { it.isNotEmpty() }

    /**
     * Returns the currently active [RolePreset], or `null` when in standard
     * (no-role) mode or if a previously stored custom role no longer exists.
     */
    fun getActiveRole(context: Context): RolePreset? =
        getActiveRole(prefs(context), builtInPresets(context))

    fun getActiveRole(
        preferences: SharedPreferences,
        builtIns: List<RolePreset> = builtInPresets(),
    ): RolePreset? {
        val activeId = getActiveRoleId(preferences) ?: return null
        return loadAll(preferences, builtIns).firstOrNull { it.id == activeId }
    }

    /**
     * Activates [roleId], or clears back to standard/no-role mode when [roleId]
     * is `null`, blank, or does not resolve to an existing role.
     */
    fun setActiveRole(context: Context, roleId: String?): RolePreset? =
        setActiveRole(prefs(context), roleId, builtInPresets(context))

    fun setActiveRole(
        preferences: SharedPreferences,
        roleId: String?,
        builtIns: List<RolePreset> = builtInPresets(),
    ): RolePreset? {
        val trimmed = roleId?.trim().orEmpty()
        val resolved = if (trimmed.isEmpty()) {
            null
        } else {
            loadAll(preferences, builtIns).firstOrNull { it.id == trimmed }
        }
        val editor = preferences.edit()
        if (resolved == null) {
            editor.remove(KEY_ACTIVE_ROLE_ID)
        } else {
            editor.putString(KEY_ACTIVE_ROLE_ID, resolved.id)
        }
        editor.apply()
        return resolved
    }

    /**
     * Toggles [roleId]: if it is already the active role, clears back to
     * standard/no-role mode (`null`); otherwise activates [roleId].
     */
    fun toggleActiveRole(context: Context, roleId: String): RolePreset? =
        toggleActiveRole(prefs(context), roleId, builtInPresets(context))

    fun toggleActiveRole(
        preferences: SharedPreferences,
        roleId: String,
        builtIns: List<RolePreset> = builtInPresets(),
    ): RolePreset? {
        val trimmed = roleId.trim()
        val current = getActiveRole(preferences, builtIns)
        return if (current != null && current.id == trimmed) {
            setActiveRole(preferences, null, builtIns)
        } else {
            setActiveRole(preferences, trimmed, builtIns)
        }
    }

    fun saveCustomRole(context: Context, role: RolePreset): SaveResult =
        saveCustomRole(prefs(context), role)

    fun saveCustomRole(
        preferences: SharedPreferences,
        role: RolePreset,
        nowMs: Long = System.currentTimeMillis(),
    ): SaveResult {
        val rawId = role.id.trim()
        if (role.builtIn || rawId in BUILT_IN_IDS) {
            return SaveResult.Error(SaveError.BUILT_IN_READ_ONLY)
        }
        val cleanName = sanitizeSingleLine(role.name, MAX_NAME_CHARS)
        if (cleanName.isEmpty()) {
            return SaveResult.Error(SaveError.EMPTY_NAME)
        }
        val cleanTagline = sanitizeSingleLine(role.tagline, MAX_TAGLINE_CHARS)
        val cleanPrompt = sanitizeMultiline(role.systemPrompt, MAX_SYSTEM_PROMPT_CHARS)
        val cleanGreeting = sanitizeMultiline(role.greeting, MAX_GREETING_CHARS)

        val current = loadCustomRoles(preferences).toMutableList()
        val resolvedId = if (rawId.isNotEmpty() && SAFE_ID_REGEX.matches(rawId)) {
            rawId
        } else {
            generateCustomRoleId(existingIds = current.mapTo(HashSet()) { it.id } + BUILT_IN_IDS)
        }

        val existingIndex = current.indexOfFirst { it.id == resolvedId }
        if (existingIndex < 0 && current.size >= MAX_CUSTOM_ROLES) {
            return SaveResult.Error(SaveError.LIMIT_REACHED)
        }

        val sanitized = RolePreset(
            id = resolvedId,
            name = cleanName,
            tagline = cleanTagline,
            systemPrompt = cleanPrompt,
            greeting = cleanGreeting,
            builtIn = false,
            updatedAtMs = nowMs.coerceAtLeast(0L),
        )
        if (existingIndex >= 0) {
            current[existingIndex] = sanitized
        } else {
            current.add(0, sanitized)
        }

        preferences.edit()
            .putString(KEY_CUSTOM_ROLES_JSON, serializeCustomRolesJson(current))
            .apply()
        return SaveResult.Success(sanitized)
    }

    fun deleteCustomRole(context: Context, roleId: String): Boolean =
        deleteCustomRole(prefs(context), roleId)

    fun deleteCustomRole(preferences: SharedPreferences, roleId: String): Boolean {
        val targetId = roleId.trim()
        if (targetId.isEmpty() || targetId in BUILT_IN_IDS) return false
        val current = loadCustomRoles(preferences)
        val filtered = current.filterNot { it.id == targetId }
        if (filtered.size == current.size) return false

        val editor = preferences.edit()
            .putString(KEY_CUSTOM_ROLES_JSON, serializeCustomRolesJson(filtered))
        if (getActiveRoleId(preferences) == targetId) {
            editor.remove(KEY_ACTIVE_ROLE_ID)
        }
        editor.apply()
        return true
    }

    fun duplicateAsCustom(
        context: Context,
        sourceId: String,
    ): SaveResult = duplicateAsCustom(
        preferences = prefs(context),
        sourceId = sourceId,
        builtIns = builtInPresets(context),
        copySuffix = context.getString(R.string.role_duplicate_suffix),
    )

    fun duplicateAsCustom(
        preferences: SharedPreferences,
        sourceId: String,
        builtIns: List<RolePreset> = builtInPresets(),
        copySuffix: String = "Copy",
        nowMs: Long = System.currentTimeMillis(),
    ): SaveResult {
        val source = loadAll(preferences, builtIns).firstOrNull { it.id == sourceId.trim() }
            ?: return SaveResult.Error(SaveError.EMPTY_NAME)
        val suffix = sanitizeSingleLine(copySuffix, 16).ifEmpty { "Copy" }
        val separator = " ($suffix)"
        val maxBaseLen = (MAX_NAME_CHARS - separator.length).coerceAtLeast(1)
        val copiedName = source.name.take(maxBaseLen).trimEnd() + separator
        return saveCustomRole(
            preferences = preferences,
            role = RolePreset(
                id = "",
                name = copiedName,
                tagline = source.tagline,
                systemPrompt = source.systemPrompt,
                greeting = source.greeting,
                builtIn = false,
                updatedAtMs = nowMs,
            ),
            nowMs = nowMs,
        )
    }

    // --------------------------------------------------- System Prompt Compose

    /**
     * Composes the base chat system prompt (before optional Agent Tools rules)
     * for [roleSystemPrompt].
     *
     * When [roleSystemPrompt] is `null` or blank (standard/no-role mode),
     * delegates verbatim to [SystemPrompts.chatSystemMessage] so existing
     * behavior is 100% unchanged. When a role prompt is active and
     * [imageToolEnabled] is true, preserves the role persona while appending
     * [ImageTool.systemPromptSection].
     */
    @JvmOverloads
    fun composeBaseSystemPrompt(
        roleSystemPrompt: String?,
        language: LocaleManager.AppLanguage,
        imageToolEnabled: Boolean,
        defaultWidth: Int,
        defaultHeight: Int,
        defaultSteps: Int,
        defaultCfg: Float,
        templateKnowsTools: Boolean = false,
    ): String {
        val custom = roleSystemPrompt?.trim().orEmpty()
        if (custom.isEmpty()) {
            return SystemPrompts.chatSystemMessage(
                language = language,
                toolEnabled = imageToolEnabled,
                defaultWidth = defaultWidth,
                defaultHeight = defaultHeight,
                defaultSteps = defaultSteps,
                defaultCfg = defaultCfg,
                templateKnowsTools = templateKnowsTools,
            )
        }
        if (!imageToolEnabled) {
            return custom
        }
        val imageSection = if (templateKnowsTools) {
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
        return "$custom\n\n$imageSection"
    }

    // --------------------------------------------- JSON Storage & Card Import

    /**
     * Pure-Kotlin fail-safe parser for persisted custom role JSON arrays.
     */
    fun parseCustomRolesJson(rawJson: String?): List<RolePreset> {
        if (rawJson.isNullOrBlank()) return emptyList()
        val parsed = try {
            LocalServerChatClient.MinimalJson.parse(rawJson)
        } catch (_: IllegalArgumentException) {
            return emptyList()
        }
        val array = parsed as? List<*> ?: return emptyList()
        val out = ArrayList<RolePreset>(minOf(array.size, MAX_CUSTOM_ROLES))
        val seenIds = HashSet<String>()

        for (item in array) {
            if (out.size >= MAX_CUSTOM_ROLES) break
            val obj = item as? Map<*, *> ?: continue
            val id = (obj["id"] as? String)?.trim().orEmpty()
            if (id.isEmpty() || id in BUILT_IN_IDS || !SAFE_ID_REGEX.matches(id) || !seenIds.add(id)) {
                continue
            }
            val name = sanitizeSingleLine((obj["name"] as? String).orEmpty(), MAX_NAME_CHARS)
            if (name.isEmpty()) continue
            val tagline = sanitizeSingleLine((obj["tagline"] as? String).orEmpty(), MAX_TAGLINE_CHARS)
            val systemPrompt = sanitizeMultiline((obj["systemPrompt"] as? String).orEmpty(), MAX_SYSTEM_PROMPT_CHARS)
            val greeting = sanitizeMultiline((obj["greeting"] as? String).orEmpty(), MAX_GREETING_CHARS)
            val updatedAtMs = ((obj["updatedAtMs"] as? Number)?.toLong() ?: 0L).coerceAtLeast(0L)
            out.add(
                RolePreset(
                    id = id,
                    name = name,
                    tagline = tagline,
                    systemPrompt = systemPrompt,
                    greeting = greeting,
                    builtIn = false,
                    updatedAtMs = updatedAtMs,
                )
            )
        }
        return out
    }

    /**
     * Pure-Kotlin deterministic JSON array serializer for persisted custom roles.
     */
    fun serializeCustomRolesJson(roles: List<RolePreset>): String {
        if (roles.isEmpty()) return "[]"
        val sb = StringBuilder(roles.size * 220)
        sb.append('[')
        var written = 0
        val seenIds = HashSet<String>()
        for (role in roles) {
            if (written >= MAX_CUSTOM_ROLES) break
            val id = role.id.trim()
            if (role.builtIn || id.isEmpty() || id in BUILT_IN_IDS || !SAFE_ID_REGEX.matches(id)) {
                continue
            }
            val name = sanitizeSingleLine(role.name, MAX_NAME_CHARS)
            if (name.isEmpty() || !seenIds.add(id)) continue
            if (written > 0) sb.append(',')
            written++
            sb.append("{\"id\":")
            appendJsonString(sb, id)
            sb.append(",\"name\":")
            appendJsonString(sb, name)
            sb.append(",\"tagline\":")
            appendJsonString(sb, sanitizeSingleLine(role.tagline, MAX_TAGLINE_CHARS))
            sb.append(",\"systemPrompt\":")
            appendJsonString(sb, sanitizeMultiline(role.systemPrompt, MAX_SYSTEM_PROMPT_CHARS))
            sb.append(",\"greeting\":")
            appendJsonString(sb, sanitizeMultiline(role.greeting, MAX_GREETING_CHARS))
            sb.append(",\"updatedAtMs\":").append(role.updatedAtMs.coerceAtLeast(0L))
            sb.append('}')
        }
        sb.append(']')
        return sb.toString()
    }

    /**
     * Parses either a native MobiInfer role card JSON or a SillyTavern V2/V1
     * character card JSON into an unsaved custom [RolePreset] draft (`id = ""`).
     */
    fun parseImportedRoleCardJson(rawJson: String?): ImportResult {
        val trimmed = rawJson?.trim().orEmpty()
        if (trimmed.isEmpty()) return ImportResult.Failure(ImportError.EMPTY)
        if (trimmed.length > MAX_IMPORT_JSON_CHARS) return ImportResult.Failure(ImportError.TOO_LARGE)

        val parsed = try {
            LocalServerChatClient.MinimalJson.parse(trimmed)
        } catch (_: IllegalArgumentException) {
            return ImportResult.Failure(ImportError.INVALID_JSON)
        }
        val root = parsed as? Map<*, *> ?: return ImportResult.Failure(ImportError.NOT_AN_OBJECT)

        val dataObj = root["data"] as? Map<*, *>
        val spec = (root["spec"] as? String)?.trim().orEmpty().lowercase(Locale.ROOT)
        val isSillyTavernV2 = dataObj != null && (
            spec.startsWith("chara_card_v2") ||
                dataObj.containsKey("name") ||
                dataObj.containsKey("description") ||
                dataObj.containsKey("first_mes") ||
                dataObj.containsKey("system_prompt")
            )

        val primary = if (isSillyTavernV2) dataObj!! else root
        val fallback = if (isSillyTavernV2) root else null

        fun str(vararg keys: String): String {
            for (k in keys) {
                val fromPrimary = primary[k] as? String
                if (!fromPrimary.isNullOrBlank()) return fromPrimary
                val fromFallback = fallback?.get(k) as? String
                if (!fromFallback.isNullOrBlank()) return fromFallback
            }
            return ""
        }

        val name = sanitizeSingleLine(str("name"), MAX_NAME_CHARS)
        if (name.isEmpty()) return ImportResult.Failure(ImportError.MISSING_NAME)

        val explicitNativePrompt = str("systemPrompt")
        val stSystemPrompt = str("system_prompt")
        val description = str("description")
        val personality = str("personality")
        val scenario = str("scenario")
        val mesExample = str("mes_example")
        val creatorNotes = str("creator_notes")
        val explicitTagline = str("tagline", "summary", "short_description")
        val rawGreeting = str("greeting", "first_mes")

        val hasSillyTavernFields = description.isNotBlank() ||
            personality.isNotBlank() ||
            scenario.isNotBlank() ||
            stSystemPrompt.isNotBlank() ||
            (rawGreeting.isNotBlank() && str("greeting").isBlank())

        val format = when {
            isSillyTavernV2 -> CardFormat.SILLY_TAVERN_V2
            explicitNativePrompt.isNotBlank() ||
                (root["format"] as? String)?.equals(EXPORT_FORMAT_V1, ignoreCase = true) == true -> CardFormat.NATIVE
            hasSillyTavernFields -> CardFormat.SILLY_TAVERN_V1
            else -> CardFormat.NATIVE
        }

        val rawPrompt = if (format == CardFormat.NATIVE) {
            explicitNativePrompt.ifBlank { stSystemPrompt }
        } else {
            composeSillyTavernSystemPrompt(
                charName = name,
                systemPrompt = stSystemPrompt.ifBlank { explicitNativePrompt },
                description = description,
                personality = personality,
                scenario = scenario,
                mesExample = mesExample,
            )
        }

        val resolvedGreeting = replaceCharPlaceholder(rawGreeting, name)
        val derivedTaglineSource = explicitTagline
            .ifBlank { firstNonEmptyLine(creatorNotes) }
            .ifBlank { firstNonEmptyLine(personality) }
            .ifBlank { firstNonEmptyLine(description) }
            .ifBlank { firstNonEmptyLine(rawPrompt) }

        val preset = RolePreset(
            id = "",
            name = name,
            tagline = sanitizeSingleLine(replaceCharPlaceholder(derivedTaglineSource, name), MAX_TAGLINE_CHARS),
            systemPrompt = sanitizeMultiline(replaceCharPlaceholder(rawPrompt, name), MAX_SYSTEM_PROMPT_CHARS),
            greeting = sanitizeMultiline(resolvedGreeting, MAX_GREETING_CHARS),
            builtIn = false,
            updatedAtMs = 0L,
        )
        return ImportResult.Success(preset = preset, format = format)
    }

    /**
     * Exports a [RolePreset] into pretty-printed, shareable native Role Card JSON.
     */
    fun exportRoleCardJson(role: RolePreset): String {
        val sb = StringBuilder(256)
        sb.append("{\n")
        sb.append("  \"format\": ")
        appendJsonString(sb, EXPORT_FORMAT_V1)
        sb.append(",\n  \"name\": ")
        appendJsonString(sb, sanitizeSingleLine(role.name, MAX_NAME_CHARS))
        sb.append(",\n  \"tagline\": ")
        appendJsonString(sb, sanitizeSingleLine(role.tagline, MAX_TAGLINE_CHARS))
        sb.append(",\n  \"systemPrompt\": ")
        appendJsonString(sb, sanitizeMultiline(role.systemPrompt, MAX_SYSTEM_PROMPT_CHARS))
        sb.append(",\n  \"greeting\": ")
        appendJsonString(sb, sanitizeMultiline(role.greeting, MAX_GREETING_CHARS))
        sb.append("\n}")
        return sb.toString()
    }

    // --------------------------------------------------------------- Helpers

    private fun composeSillyTavernSystemPrompt(
        charName: String,
        systemPrompt: String,
        description: String,
        personality: String,
        scenario: String,
        mesExample: String,
    ): String {
        val parts = ArrayList<String>(5)
        val cleanSystem = systemPrompt.trim()
        if (cleanSystem.isNotEmpty()) {
            parts.add(cleanSystem)
        } else {
            parts.add("Roleplay as $charName and stay in character.")
        }
        val cleanDesc = description.trim()
        if (cleanDesc.isNotEmpty() && !cleanSystem.contains(cleanDesc)) {
            parts.add("Character description:\n$cleanDesc")
        }
        val cleanPersonality = personality.trim()
        if (cleanPersonality.isNotEmpty() && !cleanSystem.contains(cleanPersonality)) {
            parts.add("Personality:\n$cleanPersonality")
        }
        val cleanScenario = scenario.trim()
        if (cleanScenario.isNotEmpty() && !cleanSystem.contains(cleanScenario)) {
            parts.add("Scenario:\n$cleanScenario")
        }
        val cleanExample = mesExample.trim()
        if (cleanExample.isNotEmpty() && parts.sumOf { it.length } < MAX_SYSTEM_PROMPT_CHARS - 200) {
            parts.add("Dialogue style examples:\n$cleanExample")
        }
        return parts.joinToString(separator = "\n\n")
    }

    private fun replaceCharPlaceholder(text: String, charName: String): String {
        if (text.isEmpty() || !text.contains("{{char}}", ignoreCase = true)) return text
        return text.replace("{{char}}", charName, ignoreCase = true)
    }

    private fun firstNonEmptyLine(text: String): String =
        text.lineSequence()
            .map { it.trim() }
            .firstOrNull { it.isNotEmpty() }
            .orEmpty()

    private fun generateCustomRoleId(existingIds: Set<String>): String {
        repeat(8) {
            val token = UUID.randomUUID().toString().replace("-", "").take(12)
            val candidate = "custom_$token"
            if (candidate !in existingIds) return candidate
        }
        return "custom_${System.nanoTime()}"
    }

    internal fun sanitizeSingleLine(raw: String, maxChars: Int): String {
        if (raw.isEmpty() || maxChars <= 0) return ""
        val sb = StringBuilder(minOf(raw.length, maxChars))
        var prevSpace = false
        for (ch in raw) {
            if (isDangerousBidiOrControl(ch, allowNewline = false)) continue
            val mapped = if (ch == '\r' || ch == '\n' || ch == '\t') ' ' else ch
            if (mapped == ' ') {
                if (sb.isEmpty() || prevSpace) continue
                prevSpace = true
            } else {
                prevSpace = false
            }
            if (sb.length >= maxChars) break
            sb.append(mapped)
        }
        return sb.toString().trim()
    }

    internal fun sanitizeMultiline(raw: String, maxChars: Int): String {
        if (raw.isEmpty() || maxChars <= 0) return ""
        val normalized = raw.replace("\r\n", "\n").replace('\r', '\n')
        val sb = StringBuilder(minOf(normalized.length, maxChars))
        for (ch in normalized) {
            if (isDangerousBidiOrControl(ch, allowNewline = true)) continue
            if (sb.length >= maxChars) break
            sb.append(ch)
        }
        return sb.toString().trim()
    }

    private fun isDangerousBidiOrControl(ch: Char, allowNewline: Boolean): Boolean {
        val code = ch.code
        if (code == 0x7F) return true
        if (code < 0x20) {
            if (allowNewline && (ch == '\n' || ch == '\t')) return false
            if (!allowNewline && (ch == '\n' || ch == '\r' || ch == '\t')) return false
            return true
        }
        return code in 0x202A..0x202E ||
            code in 0x2066..0x2069 ||
            code == 0x200E ||
            code == 0x200F
    }

    private fun appendJsonString(sb: StringBuilder, raw: String) {
        sb.append('"')
        for (ch in raw) {
            when (ch) {
                '"' -> sb.append("\\\"")
                '\\' -> sb.append("\\\\")
                '\b' -> sb.append("\\b")
                '\u000C' -> sb.append("\\f")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                else -> {
                    if (ch.code < 0x20) {
                        sb.append(String.format(Locale.US, "\\u%04x", ch.code))
                    } else {
                        sb.append(ch)
                    }
                }
            }
        }
        sb.append('"')
    }
}
