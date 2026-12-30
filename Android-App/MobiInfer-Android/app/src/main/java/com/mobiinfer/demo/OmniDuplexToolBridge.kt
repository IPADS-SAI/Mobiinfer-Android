package com.mobiinfer.demo

import android.content.ActivityNotFoundException
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.os.BatteryManager
import android.provider.AlarmClock
import com.mobiinfer.demo.tools.AgentToolsEngine
import com.mobiinfer.demo.tools.AgentToolsPrefsStore
import com.mobiinfer.demo.tools.AgentToolsProtocol
import com.mobiinfer.demo.tools.ConsentDecision
import com.mobiinfer.demo.tools.McpProtocol
import com.mobiinfer.demo.tools.McpToolClassifier
import com.mobiinfer.demo.tools.SafeMathEvaluator
import com.mobiinfer.demo.tools.ToolCallRequest
import com.mobiinfer.demo.tools.ToolOrchestrator
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.net.URI
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Non-blocking tool dispatcher for MiniCPM-o 5.5 live full-duplex voice & video calls
 * ("speak while working"): parses `<tool_call>...</tool_call>` blocks from duplex model
 * text without speaking raw JSON aloud, runs built-in productivity
 * actions (notes, clipboard, device status, Clock handoff and arithmetic) plus enabled
 * read-only [AgentToolsEngine] tools (`web_search`, `fetch_url`, `mcp__*`), and formats
 * `<tool_response>` events injected asynchronously back into the live duplex session.
 */
internal class OmniDuplexToolBridge(
    private val appContext: Context,
    private val agentToolsEngine: AgentToolsEngine = AgentToolsEngine(
        prefsProvider = {
            appContext.getSharedPreferences(AgentToolsPrefsStore.PREFS_NAME, Context.MODE_PRIVATE)
        },
    ),
    private val onCommitNoteToChat: (title: String, markdownBody: String) -> Unit = { _, _ -> },
    private val hardware: DuplexHardwareActionController? = null,
    private val clockLauncher: (ClockIntent) -> Unit = { appContext.startActivity(it.toAndroidIntent()) },
) {
    /**
     * Share one turn across model and quick-action dispatch. Supply explicit user input
     * directly from the UI for URL provenance.
     */
    class Turn(
        private val isCallActive: () -> Boolean,
        val explicitUserText: String = "",
    ) {
        private val invocationIds = HashSet<String>()
        private val actionKeys = HashSet<String>()

        @Synchronized
        internal fun claim(invocationId: String, actionKey: String) {
            requireActive()
            if (invocationId in invocationIds || actionKey in actionKeys) {
                throw ToolFailure("duplicate_action", R.string.duplex_tools_duplicate)
            }
            invocationIds.add(invocationId)
            actionKeys.add(actionKey)
        }

        internal fun requireActive() {
            if (!isCallActive()) throw ToolFailure("inactive_call", R.string.duplex_tools_inactive)
        }
    }

    /** Android-free launch data so JVM tests can inspect the intent's typed extras. */
    data class ClockIntent(val action: String, val extras: Map<String, Any>) {
        val flags: Int = Intent.FLAG_ACTIVITY_NEW_TASK

        fun toAndroidIntent(): Intent = Intent(action).addFlags(flags).also { intent ->
            for ((key, value) in extras) {
                when (value) {
                    is Int -> intent.putExtra(key, value)
                    is String -> intent.putExtra(key, value)
                    is Boolean -> intent.putExtra(key, value)
                    else -> error("Unsupported Clock extra: $key")
                }
            }
        }

        fun launch(launcher: (ClockIntent) -> Unit) {
            try {
                launcher(this)
            } catch (_: ActivityNotFoundException) {
                throw ToolFailure("clock_unavailable", R.string.duplex_tools_clock_unavailable)
            } catch (_: SecurityException) {
                throw ToolFailure("clock_launch_denied", R.string.duplex_tools_clock_denied)
            }
        }
    }

    internal class ToolFailure(
        val code: String,
        val messageRes: Int,
        val argument: String? = null,
        val requirement: String? = null,
    ) : IllegalArgumentException(code)

    data class ParsedCall(
        val signature: String,
        val name: String,
        val argumentsJson: String,
    )

    data class ExecutionOutcome(
        val toolName: String,
        val displayLabel: String,
        val chatSummary: String,
        val duplexEventPayload: String,
        val preview: String = displayLabel,
        val errorCode: String? = null,
    )

    fun buildDuplexSystemPrompt(): String {
        val cfg = agentToolsEngine.activeConfig()
        val extraWebTools = buildString {
            if (cfg.webSearchEnabled) {
                append("\n- `web_search`: arguments `{\"query\":\"...\"}` — search the live web in the background.")
            }
            if (cfg.webFetchEnabled) {
                append("\n- `fetch_url`: arguments `{\"url\":\"https://...\"}` — fetch a web page only when the exact URL appeared in explicit user text.")
            }
            for (mcp in agentToolsEngine.activeMcpTools(cfg)) {
                if (mcp.risk == McpToolClassifier.ToolRisk.READ_ONLY) {
                    append("\n- `${mcp.namespacedName}`: ${mcp.description.take(120)}")
                }
            }
        }
        return """
Streaming Omni Conversation. You are in a live full-duplex voice/video call with the user.
Keep spoken replies natural, concise, and conversational in the user's language.
You can work in the background WHILE talking! Whenever the user asks you to record a note/todo, copy text/code/OCR to clipboard, check time/battery, set a timer or alarm, turn the flashlight on or off, trigger a vibration alert, calculate, or search/fetch info:
1. First say a brief natural acknowledgement in the user's language (for example: "Sure, I'll handle that in the background while we keep talking") so the user hears immediate voice feedback.
2. Right after your spoken words, emit `<tool_call>{"name":"TOOL_NAME","arguments":{...}}</tool_call>`. Never read JSON aloud.
3. When you later receive `<tool_response>...</tool_response>`, naturally summarize the result by voice.

Available background tools:
- `save_chat_note`: arguments `{"title":"short title","content":"markdown note / todo / summary"}` — saves a structured note or todo card directly into the user's chat history.
- `copy_to_clipboard`: arguments `{"text":"content to copy","label":"optional label"}` — copies text, code, or camera OCR text to the phone clipboard.
- `get_device_status`: arguments `{}` — reads current local date, time, weekday, and phone battery percentage.
- `set_timer`: arguments `{"seconds":300,"label":"optional label"}`. Seconds must be an integer from 1 to 86400. Opens Clock with the timer details.
- `set_alarm`: arguments `{"hour":7,"minute":30,"label":"optional label"}`. Use integer hour 0 to 23 and minute 0 to 59 in local time. Opens Clock with the alarm details.
- `toggle_flashlight`: emit the tool call when asked to change the rear flashlight. Confirm the change only after a successful tool response.
  "$TORCH_PLEASE_TURN_ON_ZH" / "$TORCH_TURN_ON_ZH" / "Turn on the flashlight" → <tool_call>{"name":"toggle_flashlight","arguments":{"enabled":true}}</tool_call>
  "$TORCH_TURN_OFF_ZH" / "Turn off the flashlight" → <tool_call>{"name":"toggle_flashlight","arguments":{"enabled":false}}</tool_call>
- `vibrate_alert`: arguments `{"pattern":"gentle","reason":"optional reason"}`. Patterns: gentle, alert, urgent.
- `calculate`: arguments `{"expression":"(8.50 + 3.25) / 2"}`. Use at most 256 characters with decimals, parentheses, unary minus, and +, -, *, /, or %.$extraWebTools
""".trimIndent()
    }

    /**
     * The caller owns the turn, liveness and identity. Use the same action key for a
     * model action and its fallback, even if their argument text differs.
     */
    suspend fun executeAsync(
        call: ParsedCall,
        turn: Turn? = null,
        invocationId: String = call.signature,
        actionKey: String = call.name,
    ): ExecutionOutcome = withContext(Dispatchers.IO) {
        try {
            turn?.requireActive()
            val args = parseArguments(call.argumentsJson)
            val beforeSideEffect: suspend () -> Unit = {
                currentCoroutineContext().ensureActive()
                turn?.claim(invocationId, actionKey)
                turn?.requireActive()
            }
            execute(call, args, turn, beforeSideEffect)
        } catch (failure: ToolFailure) {
            val summary = if (failure.argument == null) {
                appContext.getString(failure.messageRes)
            } else {
                appContext.getString(failure.messageRes, failure.argument, failure.requirement.orEmpty())
            }
            outcome(
                call.name, summary, error = failure.code,
                details = failure.argument?.let { JSONObject().put("argument", it) },
            )
        }
    }

    private suspend fun execute(
        call: ParsedCall,
        args: JSONObject,
        turn: Turn?,
        beforeSideEffect: suspend () -> Unit,
    ): ExecutionOutcome = when (call.name) {
        TOOL_SAVE_NOTE -> {
            val defaultTitle = appContext.getString(R.string.omni_vc_chip_note)
            val title = optionalString(args, "title").trim().ifEmpty { defaultTitle }
            val content = requiredText(args, "content", "text", trim = true)
            withContext(Dispatchers.Main) {
                beforeSideEffect()
                onCommitNoteToChat(title, content)
            }
            val summary = "**$title**\n$content".trim()
            ExecutionOutcome(
                toolName = call.name,
                displayLabel = title,
                chatSummary = summary,
                preview = notePreview(title, content),
                duplexEventPayload = formatToolResponseJson(call.name, ok = true, result = "Saved note '$title' to chat."),
            )
        }

        TOOL_COPY_CLIPBOARD -> {
            val text = requiredText(args, "text", "content")
            val label = optionalString(args, "label").ifBlank { "MobiInfer" }
            withContext(Dispatchers.Main) {
                val cm = appContext.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
                checkNotNull(cm) { "Clipboard is unavailable" }
                val clip = ClipData.newPlainText(label, text)
                beforeSideEffect()
                cm.setPrimaryClip(clip)
            }
            val preview = if (text.length > 80) text.take(80) + "…" else text
            val copiedLabel = appContext.getString(R.string.image_error_copied)
            ExecutionOutcome(
                toolName = call.name,
                displayLabel = label,
                chatSummary = "$copiedLabel ($label):\n$preview",
                preview = notePreview(label, preview),
                duplexEventPayload = formatToolResponseJson(call.name, ok = true, result = "Copied ${text.length} chars to clipboard."),
            )
        }

        TOOL_DEVICE_STATUS -> {
            val nowStr = SimpleDateFormat("yyyy-MM-dd HH:mm:ss EEEE", Locale.getDefault()).format(Date())
            val bm = appContext.getSystemService(Context.BATTERY_SERVICE) as? BatteryManager
            val pct = bm?.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)?.takeIf { it in 0..100 }
            val statusText = if (pct != null) "$nowStr, battery ${pct}%" else nowStr
            ExecutionOutcome(
                toolName = call.name,
                displayLabel = statusText,
                chatSummary = statusText,
                duplexEventPayload = formatToolResponseJson(call.name, ok = true, result = statusText),
            )
        }

        TOOL_SET_TIMER, TOOL_SET_ALARM -> {
            val intent = createClockIntent(call.name, args)
            val label = intent.extras.getValue(AlarmClock.EXTRA_MESSAGE) as String
            val details = JSONObject().put("label", label).put("status", "clock_opened")
            val summary = if (call.name == TOOL_SET_TIMER) {
                val seconds = intent.extras.getValue(AlarmClock.EXTRA_LENGTH) as Int
                details.put("seconds", seconds)
                appContext.getString(R.string.duplex_tools_timer_opened, seconds)
            } else {
                val hour = intent.extras.getValue(AlarmClock.EXTRA_HOUR) as Int
                val minute = intent.extras.getValue(AlarmClock.EXTRA_MINUTES) as Int
                details.put("hour", hour).put("minute", minute)
                val time = String.format(Locale.ROOT, "%02d:%02d", hour, minute)
                appContext.getString(R.string.duplex_tools_alarm_opened, time)
            }
            withContext(Dispatchers.Main) {
                beforeSideEffect()
                intent.launch(clockLauncher)
            }
            outcome(call.name, if (label.isBlank()) summary else "$summary\n$label", details)
        }

        TOOL_CALCULATE -> {
            val expression = requiredText(args, "expression")
            val value = try {
                SafeMathEvaluator.evaluate(expression)
            } catch (failure: SafeMathEvaluator.EvaluationException) {
                throw when (failure.error) {
                    SafeMathEvaluator.Error.INVALID_EXPRESSION ->
                        ToolFailure("invalid_expression", R.string.duplex_tools_math_invalid)
                    SafeMathEvaluator.Error.TOO_LONG ->
                        ToolFailure("expression_too_long", R.string.duplex_tools_math_length)
                    SafeMathEvaluator.Error.DIVIDE_BY_ZERO ->
                        ToolFailure("divide_by_zero", R.string.duplex_tools_math_zero)
                    SafeMathEvaluator.Error.OVERFLOW ->
                        ToolFailure("arithmetic_overflow", R.string.duplex_tools_math_overflow)
                }
            }
            val summary = appContext.getString(R.string.duplex_tools_calculated, value.toPlainString())
            outcome(call.name, summary, JSONObject().put("expression", expression).put("value", value))
        }

        DuplexHardwareActionController.TOOL_TOGGLE_FLASHLIGHT -> {
            val enabled = parseTorchBoolean(args.opt("enabled"))
                ?: invalidArgument("enabled", "boolean")
            val result = withContext(Dispatchers.Main.immediate) {
                beforeSideEffect()
                hardware?.setFlashlight(enabled) ?: DuplexHardwareActionController.FlashlightResult.NO_FLASH_UNIT
            }
            val label = result.errorMessageResId ?: if (enabled) R.string.duplex_hardware_flashlight_on
                else R.string.duplex_hardware_flashlight_off
            outcome(call.name, appContext.getString(label), error = result.errorMessageResId?.let { result.name })
        }
        DuplexHardwareActionController.TOOL_VIBRATE_ALERT -> {
            val vibration = DuplexHardwareActionController.parseVibrateAlertArguments(args)
                ?: invalidArgument("pattern", "gentle, alert, urgent")
            val sent = withContext(Dispatchers.Main.immediate) {
                beforeSideEffect()
                hardware?.vibrate(vibration.pattern, vibration.reason) == true
            }
            val label = if (sent) R.string.duplex_hardware_vibration_sent else R.string.duplex_hardware_vibration_unavailable
            outcome(call.name, appContext.getString(label), error = if (sent) null else "unavailable")
        }
        else -> {
            val fetchUrl = if (call.name.trim().equals(TOOL_FETCH_URL, ignoreCase = true)) {
                requireExplicitFetchUrl(args, turn?.explicitUserText.orEmpty()).also {
                    args.put("url", it)
                }
            } else {
                if (call.name == "web_search") requiredText(args, "query")
                null
            }
            beforeSideEffect()
            executeAgentTool(call, args, fetchUrl, turn?.explicitUserText.orEmpty())
        }
    }

    private suspend fun executeAgentTool(call: ParsedCall, args: JSONObject, fetchUrl: String?, userText: String): ExecutionOutcome {
        val cfg = agentToolsEngine.activeConfig()
        // Never block a live voice/video call on modal consent dialogs: auto-allow read-only tools,
        // and fail-closed deny mutating tools during live duplex calls.
        val orchestrator = agentToolsEngine.buildOrchestrator(
            config = cfg,
            consentPrompter = { req, _ ->
                if (req.risk == McpToolClassifier.ToolRisk.READ_ONLY && fetchUrl == null) ConsentDecision.ALLOW_ONCE
                else ConsentDecision.DENY
            },
            linuxShell = null,
        )
        val turnState = orchestrator.newTurnState(
            allowedUserPastedHosts = ToolOrchestrator.extractHostsFromUrls(USER_URL.findAll(userText).map { it.value }.toList()),
        )
        val req = ToolCallRequest(
            callId = "duplex_${System.nanoTime()}",
            toolName = if (fetchUrl == null) call.name else TOOL_FETCH_URL,
            argumentsJson = args.toString(),
            risk = if (fetchUrl != null || call.name in ToolOrchestrator.BUILTIN_READ_ONLY_WEB_TOOLS) {
                McpToolClassifier.ToolRisk.READ_ONLY
            } else {
                agentToolsEngine.activeMcpTools(cfg)
                    .firstOrNull { it.namespacedName == call.name }
                    ?.risk ?: McpToolClassifier.ToolRisk.MUTATING_OR_SENSITIVE
            },
            explicitlyUserProvidedUrl = fetchUrl != null,
        )
        val round = orchestrator.executeRound(turnState, listOf(req))
        val res = round.results.firstOrNull()
        val ok = res != null && !res.isError
        val body = (res?.content ?: "Tool '${call.name}' is not enabled in Agent Tools settings.").take(1200)
        val shortPreview = body.lineSequence().firstOrNull { it.isNotBlank() }?.take(90) ?: call.name
        return ExecutionOutcome(
            toolName = call.name,
            displayLabel = shortPreview,
            chatSummary = body.take(400),
            duplexEventPayload = formatToolResponseJson(call.name, ok = ok, result = body),
        )
    }

    private fun outcome(
        toolName: String,
        summary: String,
        details: JSONObject? = null,
        error: String? = null,
    ) = ExecutionOutcome(
        toolName = toolName,
        displayLabel = summary,
        chatSummary = summary,
        duplexEventPayload = formatToolResponseJson(toolName, error == null, summary, details, error),
        errorCode = error,
    )

    companion object {
        const val TOOL_SAVE_NOTE = "save_chat_note"
        const val TOOL_COPY_CLIPBOARD = "copy_to_clipboard"
        const val TOOL_DEVICE_STATUS = "get_device_status"

        const val TOOL_SET_TIMER = "set_timer"
        const val TOOL_SET_ALARM = "set_alarm"
        const val TOOL_CALCULATE = "calculate"
        private const val TOOL_FETCH_URL = "fetch_url"
        private val USER_URL = Regex("""(?i)(?<![\w:/])https?://[^\s<>"']+""")

        // Examples for the model prompt (帮我打开手电筒, 打开手电筒, 关掉手电筒).
        private const val TORCH_PLEASE_TURN_ON_ZH = "\u5e2e\u6211\u6253\u5f00\u624b\u7535\u7b52"
        private const val TORCH_TURN_ON_ZH = "\u6253\u5f00\u624b\u7535\u7b52"
        private const val TORCH_TURN_OFF_ZH = "\u5173\u6389\u624b\u7535\u7b52"

        private const val TOOL_CALL_OPEN_PREFIX = "<tool_call>"
        private const val TOOL_CALL_CLOSE = "</tool_call>"

        private val alternateToolBlock = Regex(
            """<\|tool_call_start\|>[\s\S]*?<\|tool_call_end\|>|<function\s[^>]*>(?:<!\[CDATA\[[\s\S]*?\]\]>|[^<]++|<(?!\!\[CDATA\[|/function>))*+</function>""",
        )

        private class JsonQuotes {
            private var closing: Char? = null
            private var escaped = false
            val inString: Boolean get() = closing != null

            fun needsEscaping(ch: Char): Boolean = !escaped && closing == '”' && ch == '"'

            fun normalize(ch: Char): Char {
                if (inString) {
                    when {
                        escaped -> escaped = false
                        ch == '\\' -> escaped = true
                        ch == closing -> {
                            closing = null
                            return '"'
                        }
                    }
                    return ch
                }
                return when (ch) {
                    '"', '“' -> {
                        closing = if (ch == '“') '”' else '"'
                        '"'
                    }
                    '：' -> ':'
                    '，' -> ','
                    else -> ch
                }
            }
        }

        private data class ToolBlock(val start: Int, val payloadStart: Int, val close: Int)

        private fun toolBlocks(text: String): Sequence<ToolBlock> = sequence {
            var offset = 0
            while (true) {
                val start = text.indexOf(TOOL_CALL_OPEN_PREFIX, offset)
                if (start < 0) break
                val payload = start + TOOL_CALL_OPEN_PREFIX.length
                val quotes = JsonQuotes()
                var end = payload
                while (end < text.length) {
                    if (!quotes.inString && text.startsWith(TOOL_CALL_CLOSE, end)) break
                    quotes.normalize(text[end++])
                }
                val close = if (end == text.length) -1 else end
                yield(ToolBlock(start, payload, close))
                if (close < 0) break
                offset = close + TOOL_CALL_CLOSE.length
            }
        }

        internal fun notePreview(title: String, content: String): String {
            val firstLine = content.lineSequence().map(String::trim).firstOrNull(String::isNotEmpty)
                ?: return title.take(60)
            return title.take(60) + "\n" + firstLine.take(100) + if (firstLine.length > 100) "…" else ""
        }

        /** Extracts only closed tool blocks from accumulated duplex text. */
        fun extractCompleteCalls(rawText: String): List<ParsedCall> {
            val out = ArrayList<ParsedCall>(2)
            fun appendAlternate(start: Int, end: Int) {
                for (match in alternateToolBlock.findAll(rawText.substring(start, end))) {
                    for (call in AgentToolsProtocol.parseAgentToolCalls(match.value)) {
                        out.add(parsedCall(call.toolName, call.argumentsJson))
                    }
                }
            }
            var offset = 0
            for (block in toolBlocks(rawText)) {
                appendAlternate(offset, block.start)
                if (block.close < 0) return out
                val inner = rawText.substring(block.payloadStart, block.close)
                parseStandardCall(inner)?.let(out::add) ?: appendAlternate(block.payloadStart, block.close)
                offset = block.close + TOOL_CALL_CLOSE.length
            }
            appendAlternate(offset, rawText.length)
            return out
        }

        private fun parseStandardCall(inner: String): ParsedCall? {
            val firstBrace = inner.indexOf('{')
            val lastBrace = inner.lastIndexOf('}')
            if (firstBrace < 0 || lastBrace <= firstBrace) return null
            val quotes = JsonQuotes()
            val normalized = buildString(lastBrace - firstBrace + 1) {
                for (i in firstBrace..lastBrace) {
                    val ch = inner[i]
                    if (quotes.needsEscaping(ch)) append('\\')
                    append(quotes.normalize(ch))
                }
            }
            val obj = runCatchingNonCancellation {
                LocalServerChatClient.MinimalJson.parse(AgentToolsProtocol.stripTrailingCommas(normalized)) as? Map<*, *>
            }.getOrNull() ?: return null
            val name = (obj["name"] as? String)?.trim().orEmpty()
            if (name.isEmpty()) return null
            val rawArgs = if (obj.containsKey("arguments")) obj["arguments"] else emptyMap<String, Any>()
            val args = if (rawArgs is String) rawArgs else McpProtocol.toJson(rawArgs)
            return parsedCall(name, args)
        }

        private fun parsedCall(name: String, args: String): ParsedCall {
            val normalized = if (name == DuplexHardwareActionController.TOOL_TOGGLE_FLASHLIGHT) {
                val enabled = runCatchingNonCancellation {
                    parseTorchBoolean(parseArguments(args).opt("enabled"))
                }.getOrNull()
                if (enabled == null) args else """{"enabled":$enabled}"""
            } else args
            return ParsedCall("$name:$normalized", name, normalized)
        }

        private fun parseTorchBoolean(value: Any?): Boolean? = when (value) {
            is Boolean -> value
            is Number -> when (value.toDouble()) {
                1.0 -> true
                0.0 -> false
                else -> null
            }
            is String -> when (value.trim().lowercase(Locale.ROOT)) {
                "true", "on", "1", "\u5f00", "\u958b" -> true
                "false", "off", "0", "\u5173", "\u95dc" -> false
                else -> null
            }
            else -> null
        }

        /** Strips complete and in-progress `<tool_call>` blocks so UI subtitles only show natural speech. */
        fun stripToolCallsForDisplay(rawText: String): String {
            if (!rawText.contains('<')) return rawText.trim()
            var offset = 0
            var cleaned = buildString {
                for (block in toolBlocks(rawText)) {
                    append(rawText, offset, block.start)
                    offset = if (block.close < 0) rawText.length else block.close + TOOL_CALL_CLOSE.length
                }
                append(rawText, offset, rawText.length)
            }
            cleaned = alternateToolBlock.replace(cleaned, "")
            val lastAngle = cleaned.lastIndexOf('<')
            if (lastAngle >= 0 && cleaned.length - lastAngle < TOOL_CALL_OPEN_PREFIX.length) {
                val tail = cleaned.substring(lastAngle)
                if (TOOL_CALL_OPEN_PREFIX.startsWith(tail)) {
                    cleaned = cleaned.substring(0, lastAngle)
                }
            }
            return cleaned.trim()
        }

        fun formatToolResponseJson(
            toolName: String,
            ok: Boolean,
            result: String,
            details: JSONObject? = null,
            error: String? = null,
        ): String {
            val payload = JSONObject()
                .put("tool", toolName)
                .put("ok", ok)
                .put("result", result)
            if (details != null) payload.put("details", details)
            if (error != null) payload.put("error", error)
            return "\n<tool_response>\n$payload\n</tool_response>\n"
        }

        internal fun parseArguments(json: String): JSONObject {
            val args = runCatchingNonCancellation {
                LocalServerChatClient.MinimalJson.parse(json) as? Map<*, *>
            }.getOrNull()
            if (args != null) {
                return JSONObject().apply {
                    for ((key, value) in args) put(key as String, JSONObject.wrap(value))
                }
            }
            throw ToolFailure("invalid_arguments", R.string.duplex_tools_invalid_arguments)
        }

        internal fun createClockIntent(toolName: String, args: JSONObject): ClockIntent {
            val commonExtras = mapOf(
                AlarmClock.EXTRA_MESSAGE to optionalString(args, "label"),
                AlarmClock.EXTRA_SKIP_UI to false,
            )
            return when (toolName) {
                TOOL_SET_TIMER -> ClockIntent(
                    AlarmClock.ACTION_SET_TIMER,
                    commonExtras + (AlarmClock.EXTRA_LENGTH to requiredInt(args, "seconds", 1..86400)),
                )
                TOOL_SET_ALARM -> ClockIntent(
                    AlarmClock.ACTION_SET_ALARM,
                    commonExtras + mapOf(
                        AlarmClock.EXTRA_HOUR to requiredInt(args, "hour", 0..23),
                        AlarmClock.EXTRA_MINUTES to requiredInt(args, "minute", 0..59),
                    ),
                )
                else -> error("Unsupported Clock tool: $toolName")
            }
        }

        internal fun requireExplicitFetchUrl(args: JSONObject, explicitUserText: String): String {
            val url = requiredText(args, "url", trim = true)
            val uri = runCatchingNonCancellation { URI(url) }.getOrNull()
            if (uri == null || uri.scheme?.lowercase(Locale.ROOT) !in setOf("http", "https") ||
                uri.host == null || uri.rawUserInfo != null
            ) {
                invalidArgument("url", "http://, https://")
            }
            if (USER_URL.findAll(explicitUserText).none { it.value == url }) {
                throw ToolFailure("unverified_url", R.string.duplex_tools_unverified_url)
            }
            return url
        }

        private fun optionalString(args: JSONObject, key: String): String {
            val value = args.opt(key) ?: return ""
            return value as? String
                ?: throw ToolFailure("invalid_argument", R.string.duplex_tools_string_argument, key)
        }

        private fun requiredText(
            args: JSONObject,
            key: String,
            alias: String? = null,
            trim: Boolean = false,
        ): String {
            val primary = optionalString(args, key)
            val value = if (primary.isBlank() && alias != null) optionalString(args, alias) else primary
            if (value.isBlank()) {
                throw ToolFailure("invalid_argument", R.string.duplex_tools_text_argument, key)
            }
            return if (trim) value.trim() else value
        }

        private fun requiredInt(args: JSONObject, key: String, bounds: IntRange): Int {
            val value = when (val raw = args.opt(key)) {
                is Int -> raw.toLong()
                is Long -> raw
                else -> null
            }
            if (value == null || value !in bounds.first.toLong()..bounds.last.toLong()) {
                invalidArgument(key, "${bounds.first}..${bounds.last}")
            }
            return value.toInt()
        }

        private fun invalidArgument(key: String, requirement: String): Nothing =
            throw ToolFailure("invalid_argument", R.string.duplex_tools_invalid_argument, key, requirement)
    }
}
