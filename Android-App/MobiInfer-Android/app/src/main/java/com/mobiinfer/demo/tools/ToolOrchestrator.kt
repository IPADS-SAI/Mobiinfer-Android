package com.mobiinfer.demo.tools

import com.mobiinfer.demo.LocalServerChatClient
import com.mobiinfer.demo.runCatchingNonCancellation
import java.net.URI
import java.net.URISyntaxException
import java.util.Locale

/**
 * Citation metadata emitted by web/document retrieval tools so callers can
 * surface verifiable source chips alongside assistant responses.
 */
data class SourceCitation(
    val url: String,
    val title: String?,
    val host: String,
)

/**
 * Model-originated request to execute a single tool call within a turn.
 */
data class ToolCallRequest(
    val callId: String,
    val toolName: String,
    val argumentsJson: String,
    val risk: McpToolClassifier.ToolRisk,
    val targetHost: String? = null,
    val explicitlyUserProvidedUrl: Boolean = false,
)

/**
 * Result of executing (or rejecting) a single tool call.
 */
data class ToolExecutionResult(
    val callId: String,
    val toolName: String,
    val content: String,
    val isError: Boolean = false,
    val taintsTurn: Boolean = false,
    val taintsTurnWithLocalData: Boolean = false,
    val citations: List<SourceCitation> = emptyList(),
    val shellStatus: ShellStatus? = null,
) {
    /** Set only for a command that actually ran. A null code means the timed wait expired. */
    data class ShellStatus(val exitCode: Int?)
}

/**
 * User decision returned by [ToolConsentPrompter] for gated tool calls.
 */
enum class ConsentDecision {
    ALLOW_ONCE,
    DENY,
}

/**
 * Suspends to ask the user for explicit one-shot consent before executing a
 * sensitive, untrusted-tainted, or unpasted-URL tool call.
 */
fun interface ToolConsentPrompter {
    suspend fun requestConsent(request: ToolCallRequest, reason: String): ConsentDecision

    suspend fun requestConsent(
        request: ToolCallRequest,
        reason: String,
        taintedByUntrustedData: Boolean,
    ): ConsentDecision = requestConsent(request, reason)
}

/**
 * Per-invocation execution context supplied by [ToolOrchestrator] to each
 * registered [ToolHandler].
 */
data class ToolExecutionContext(
    val roundIndex: Int,
    val remainingBudgetMs: Long,
    val taintedByUntrustedData: Boolean,
    val allowedUserPastedHosts: Set<String>,
    val turnNonce: String,
)

/**
 * Headless execution contract for any tool managed by [ToolOrchestrator].
 */
fun interface ToolHandler {
    suspend fun execute(
        request: ToolCallRequest,
        context: ToolExecutionContext,
    ): ToolExecutionResult
}

/**
 * Turn-scoped mutable state tracking tool rounds, monotonic untrusted-data
 * taint, immutable user-pasted host allowlist, wall-clock start time, and
 * deduplicated source citations.
 *
 * Designed for sequential execution by a single turn coroutine.
 */
class ToolLoopState(
    allowedUserPastedHosts: Set<String> = emptySet(),
    val turnNonce: String = UntrustedContentEnvelope.generateNonce(),
    val startedAtNanos: Long = System.nanoTime(),
) {
    init {
        require(
            turnNonce.length == 32 &&
                turnNonce.all { it in '0'..'9' || it in 'a'..'f' || it in 'A'..'F' }
        ) {
            "turnNonce must be a 32-character hexadecimal string"
        }
    }

    /**
     * Normalized hosts explicitly pasted by the user in this turn's prompt.
     * Immutable for the lifetime of the turn (never expanded by tool outputs).
     */
    val allowedUserPastedHosts: Set<String> = allowedUserPastedHosts
        .mapNotNull { ToolOrchestrator.normalizeHost(it) }
        .toCollection(LinkedHashSet())
        .let { java.util.Collections.unmodifiableSet(it) }

    private val stateLock = Any()

    private var _roundCount: Int = 0
    val roundCount: Int
        get() = synchronized(stateLock) { _roundCount }

    /**
     * Monotonic sticky latch: once ANY executed tool marks a turn tainted
     * (`taintsTurn == true`), this remains `true` for the rest of the turn.
     */
    private var _taintedByUntrustedData: Boolean = false
    val taintedByUntrustedData: Boolean
        get() = synchronized(stateLock) { _taintedByUntrustedData }

    /**
     * Monotonic sticky latch: once ANY non-local-shell external/peer tool marks
     * a turn tainted (`web_search`, `fetch_url`, `mcp__*`, or custom untrusted
     * handlers), this remains `true` for the rest of the turn and forces
     * interactive confirmation for `linux_shell` even when automatic shell
     * approval is enabled.
     */
    private var _taintedByExternalUntrustedData: Boolean = false
    val taintedByExternalUntrustedData: Boolean
        get() = synchronized(stateLock) { _taintedByExternalUntrustedData }

    /**
     * Monotonic sticky latch: once ANY executed tool accesses local shell/data
     * (`taintsTurnWithLocalData == true` or `linux_shell` executes), this
     * remains `true` for the rest of the turn and revokes silent auto-allow
     * for outbound built-in web tools (`web_search`, `fetch_url`) to prevent
     * silent local-data exfiltration.
     */
    private var _taintedByLocalData: Boolean = false
    val taintedByLocalData: Boolean
        get() = synchronized(stateLock) { _taintedByLocalData }

    private val citationsByUrl = LinkedHashMap<String, SourceCitation>()

    val citations: List<SourceCitation>
        get() = synchronized(stateLock) { citationsByUrl.values.toList() }

    internal fun incrementRound() {
        synchronized(stateLock) {
            _roundCount++
        }
    }

    internal fun markTainted() {
        synchronized(stateLock) {
            _taintedByUntrustedData = true
            _taintedByExternalUntrustedData = true
        }
    }

    internal fun markUntrustedFromLocalShell() {
        synchronized(stateLock) {
            _taintedByUntrustedData = true
        }
    }

    internal fun markLocalDataTainted() {
        synchronized(stateLock) {
            _taintedByLocalData = true
        }
    }

    internal fun addCitations(newCitations: List<SourceCitation>) {
        synchronized(stateLock) {
            for (citation in newCitations) {
                val url = citation.url.trim()
                val host = ToolOrchestrator.normalizeHost(citation.host) ?: continue
                if (url.isEmpty()) continue
                val cleanTitle = citation.title?.trim()?.takeIf { it.isNotEmpty() }
                val existing = citationsByUrl[url]
                if (existing == null) {
                    citationsByUrl[url] = SourceCitation(
                        url = url,
                        title = cleanTitle,
                        host = host,
                    )
                } else if (existing.title.isNullOrBlank() && cleanTitle != null) {
                    citationsByUrl[url] = existing.copy(title = cleanTitle)
                }
            }
        }
    }

    private var _pausedAtNanos: Long? = null
    private var _accumulatedPausedNanos: Long = 0L

    /**
     * Pauses the tool execution wall-clock timer (for example while on-device
     * LLM prefill/decode runs between tool rounds). Idempotent if already paused.
     */
    fun pauseWallClock(nowNanos: Long = System.nanoTime()) {
        synchronized(stateLock) {
            if (_pausedAtNanos == null) {
                _pausedAtNanos = nowNanos
            }
        }
    }

    /**
     * Resumes the tool execution wall-clock timer after [pauseWallClock].
     * Idempotent if not currently paused.
     */
    fun resumeWallClock(nowNanos: Long = System.nanoTime()) {
        synchronized(stateLock) {
            val pausedAt = _pausedAtNanos ?: return
            val delta = (nowNanos - pausedAt).coerceAtLeast(0L)
            _accumulatedPausedNanos += delta
            _pausedAtNanos = null
        }
    }

    fun elapsedMs(nowNanos: Long = System.nanoTime()): Long = synchronized(stateLock) {
        val effectiveNow = _pausedAtNanos ?: nowNanos
        val activeNanos = (effectiveNow - startedAtNanos) - _accumulatedPausedNanos
        if (activeNanos <= 0L) 0L else activeNanos / ToolOrchestrator.NANOS_PER_MS
    }

    fun remainingBudgetMs(
        maxTurnWallMs: Long = ToolOrchestrator.MAX_TURN_TOOL_WALL_MS,
        nowNanos: Long = System.nanoTime(),
    ): Long {
        val elapsed = elapsedMs(nowNanos)
        return (maxTurnWallMs - elapsed).coerceAtLeast(0L)
    }
}

/**
 * Headless turn-scoped tool orchestrator enforcing hard execution caps,
 * monotonic untrusted-data taint containment, and fail-closed consent gating.
 *
 * Security invariants:
 * - Hard caps: at most [MAX_TOOL_ROUNDS_PER_TURN] rounds per turn, at most
 *   [MAX_TOOL_CALLS_PER_ROUND] executed calls per round, and a total wall-clock
 *   budget of [MAX_TURN_TOOL_WALL_MS] ms per turn.
 * - Once [ToolLoopState.roundCount] reaches [Config.maxRoundsPerTurn] or the
 *   wall-clock budget expires, [ToolRoundOutcome.forceFinalSynthesis] is `true`
 *   (signaling the caller to pass `tool_choice = "none"` for final synthesis)
 *   and any further tool calls are rejected without execution.
 * - Monotonic taint latch: as soon as any tool returns `taintsTurn = true`,
 *   [ToolLoopState.taintedByUntrustedData] latches to `true` immediately
 *   (including before subsequent calls in the same round) and never clears.
 * - Strictly fail-closed consent: never silently executes (a) any
 *   [McpToolClassifier.ToolRisk.MUTATING_OR_SENSITIVE] tool, (b) any non-exempt
 *   tool once `taintedByUntrustedData == true`, or (c) any non-exempt
 *   `fetch_url` call that is not both explicitly user-provided AND targeting a
 *   host in [ToolLoopState.allowedUserPastedHosts]. Callers may explicitly opt
 *   built-in read-only web tools ([BUILTIN_READ_ONLY_WEB_TOOLS]) into silent
 *   execution via [Config.autoAllowReadOnlyTools] while preserving monotonic
 *   taint containment for all MCP and mutating tools; once local shell/data
 *   executes in the turn ([ToolLoopState.taintedByLocalData]), that silent
 *   web auto-allow is immediately revoked for the remainder of the turn so
 *   outbound web calls require explicit user confirmation. Missing/throwing/
 *   denying [ToolConsentPrompter] always denies execution.
 * - Structured coroutine cancellation (`CancellationException`) is NEVER
 *   swallowed (`runCatchingNonCancellation`).
 */
class ToolOrchestrator(
    private val handlers: Map<String, ToolHandler>,
    private val consentPrompter: ToolConsentPrompter? = null,
    private val config: Config = Config(),
    private val clockNanos: () -> Long = System::nanoTime,
) {

    companion object {
        const val MAX_TOOL_ROUNDS_PER_TURN: Int = 3
        const val MAX_TOOL_CALLS_PER_ROUND: Int = 3
        const val MAX_TURN_TOOL_WALL_MS: Long = 45_000L
        const val FETCH_URL_TOOL_NAME: String = "fetch_url"
        const val WEB_SEARCH_TOOL_NAME: String = "web_search"
        const val LINUX_SHELL_TOOL_NAME: String = "linux_shell"
        val BUILTIN_READ_ONLY_WEB_TOOLS: Set<String> = java.util.Collections.unmodifiableSet(
            linkedSetOf(WEB_SEARCH_TOOL_NAME, FETCH_URL_TOOL_NAME),
        )
        internal const val UNTRUSTED_DATA_CONSENT_REASON: String =
            "turn is tainted by untrusted external data"

        internal const val NANOS_PER_MS: Long = 1_000_000L

        /**
         * Normalizes a hostname or IP literal for canonical allowlist checks.
         * Returns `null` for empty, whitespace/control/BiDi-containing,
         * `host:port`, authority-delimiter, or malformed dot-delimited hosts.
         */
        fun normalizeHost(rawHost: String?): String? {
            if (rawHost.isNullOrBlank()) return null
            val trimmed = rawHost.trim()
            val unbracketed = if (trimmed.startsWith("[") && trimmed.endsWith("]")) {
                trimmed.substring(1, trimmed.length - 1)
            } else {
                trimmed
            }
            val lowered = unbracketed.trim().lowercase(Locale.ROOT).removeSuffix(".")
            if (lowered.isEmpty() ||
                lowered.startsWith('.') ||
                lowered.endsWith('.') ||
                lowered.contains("..")
            ) {
                return null
            }
            var colonCount = 0
            for (ch in lowered) {
                if (ch.code <= 0x20 || ch.code == 0x7F || UntrustedContentEnvelope.isDangerousControlOrBidi(ch)) {
                    return null
                }
                if (ch == '@' || ch == '/' || ch == '\\' || ch == '?' || ch == '#' || ch == '%' || ch == '[' || ch == ']') {
                    return null
                }
                if (ch == ':') {
                    colonCount++
                }
            }
            if (colonCount > 0) {
                // Reject host:port (single colon) or non-IPv6 colon forms; only valid IPv6 literal chars allowed.
                if (colonCount < 2) return null
                for (ch in lowered) {
                    val isIpv6Char = (ch in '0'..'9') || (ch in 'a'..'f') || ch == ':' || ch == '.'
                    if (!isIpv6Char) return null
                }
            }
            return lowered
        }

        /**
         * Extracts normalized hosts from a collection of user-pasted URLs.
         * Non-HTTP(S) schemes, malformed URLs, or URLs carrying embedded
         * userinfo are ignored.
         */
        fun extractHostsFromUrls(urls: Iterable<String>): Set<String> {
            val hosts = LinkedHashSet<String>()
            for (rawUrl in urls) {
                val host = extractNormalizedHostFromUrl(rawUrl)
                if (host != null) {
                    hosts.add(host)
                }
            }
            return java.util.Collections.unmodifiableSet(hosts)
        }

        internal fun extractNormalizedHostFromUrl(rawUrl: String?): String? {
            if (rawUrl.isNullOrBlank()) return null
            val trimmed = rawUrl.trim()
            for (ch in trimmed) {
                if (ch.code <= 0x20 || ch.code == 0x7F || UntrustedContentEnvelope.isDangerousControlOrBidi(ch)) {
                    return null
                }
            }
            val uri = try {
                URI(trimmed)
            } catch (_: URISyntaxException) {
                return null
            }
            val scheme = uri.scheme?.lowercase(Locale.ROOT)
            if (scheme != "http" && scheme != "https") {
                return null
            }
            val rawAuthority = uri.rawAuthority ?: return null
            if (uri.rawUserInfo != null || uri.userInfo != null || rawAuthority.contains('@')) {
                return null
            }
            if (rawAuthority.contains('\\') || rawAuthority.contains('%')) {
                return null
            }
            return normalizeHost(uri.host)
        }
    }

    data class Config(
        val maxRoundsPerTurn: Int = MAX_TOOL_ROUNDS_PER_TURN,
        val maxCallsPerRound: Int = MAX_TOOL_CALLS_PER_ROUND,
        val maxTurnWallMs: Long = MAX_TURN_TOOL_WALL_MS,
        /**
         * Optional subset of [BUILTIN_READ_ONLY_WEB_TOOLS] (`web_search`,
         * `fetch_url`) permitted to run without interactive consent dialogs
         * when classified as [McpToolClassifier.ToolRisk.READ_ONLY] and the
         * turn has not accessed local shell/data ([ToolLoopState.taintedByLocalData]),
         * even after prior web observations latch [ToolLoopState.taintedByUntrustedData]
         * or when `fetch_url` targets a search-discovered URL.
         *
         * Any tool name outside [BUILTIN_READ_ONLY_WEB_TOOLS] (including all
         * MCP tools) is ignored here so third-party and mutating tools remain
         * strictly fail-closed. Once [ToolLoopState.taintedByLocalData] is
         * latched, this auto-allow is revoked for the rest of the turn.
         */
        val autoAllowReadOnlyTools: Set<String> = emptySet(),
    ) {
        init {
            require(maxRoundsPerTurn >= 1) {
                "maxRoundsPerTurn must be >= 1, got $maxRoundsPerTurn"
            }
            require(maxCallsPerRound >= 1) {
                "maxCallsPerRound must be >= 1, got $maxCallsPerRound"
            }
            require(maxTurnWallMs >= 1L) {
                "maxTurnWallMs must be >= 1 ms, got $maxTurnWallMs"
            }
        }
    }

    enum class StopReason {
        MAX_ROUNDS_EXCEEDED,
        WALL_CLOCK_BUDGET_EXCEEDED,
    }

    data class ToolRoundOutcome(
        val roundIndex: Int,
        val results: List<ToolExecutionResult>,
        val forceFinalSynthesis: Boolean,
        val stopReason: StopReason? = null,
        val taintedByUntrustedData: Boolean,
        val citations: List<SourceCitation>,
        val taintedByLocalData: Boolean = false,
    )

    /**
     * Creates a fresh [ToolLoopState] anchored to this orchestrator's monotonic
     * clock.
     */
    fun newTurnState(
        allowedUserPastedHosts: Set<String> = emptySet(),
        turnNonce: String = UntrustedContentEnvelope.generateNonce(),
    ): ToolLoopState = ToolLoopState(
        allowedUserPastedHosts = allowedUserPastedHosts,
        turnNonce = turnNonce,
        startedAtNanos = clockNanos(),
    )

    /**
     * Executes a single model tool-call round under [state], enforcing round
     * caps, per-round call caps, wall-clock budget, taint latch, and fail-closed
     * consent rules.
     */
    suspend fun executeRound(
        state: ToolLoopState,
        calls: List<ToolCallRequest>,
    ): ToolRoundOutcome {
        val initialRemainingMs = state.remainingBudgetMs(config.maxTurnWallMs, clockNanos())
        if (initialRemainingMs <= 0L) {
            return ToolRoundOutcome(
                roundIndex = state.roundCount,
                results = calls.map { call ->
                    errorResult(
                        request = call,
                        message = "Tool execution stopped: turn wall-clock budget (${config.maxTurnWallMs} ms) exceeded.",
                    )
                },
                forceFinalSynthesis = true,
                stopReason = StopReason.WALL_CLOCK_BUDGET_EXCEEDED,
                taintedByUntrustedData = state.taintedByUntrustedData,
                citations = state.citations,
                taintedByLocalData = state.taintedByLocalData,
            )
        }

        if (state.roundCount >= config.maxRoundsPerTurn) {
            return ToolRoundOutcome(
                roundIndex = state.roundCount,
                results = calls.map { call ->
                    errorResult(
                        request = call,
                        message = "Tool execution stopped: maximum ${config.maxRoundsPerTurn} tool rounds per turn reached.",
                    )
                },
                forceFinalSynthesis = true,
                stopReason = StopReason.MAX_ROUNDS_EXCEEDED,
                taintedByUntrustedData = state.taintedByUntrustedData,
                citations = state.citations,
                taintedByLocalData = state.taintedByLocalData,
            )
        }

        if (calls.isEmpty()) {
            return ToolRoundOutcome(
                roundIndex = state.roundCount,
                results = emptyList(),
                forceFinalSynthesis = false,
                stopReason = null,
                taintedByUntrustedData = state.taintedByUntrustedData,
                citations = state.citations,
                taintedByLocalData = state.taintedByLocalData,
            )
        }

        val currentRoundIndex = state.roundCount
        val roundResults = ArrayList<ToolExecutionResult>(calls.size)
        var budgetExceededMidRound = false

        for ((idx, call) in calls.withIndex()) {
            if (idx >= config.maxCallsPerRound) {
                roundResults.add(
                    errorResult(
                        request = call,
                        message = "Tool call rejected: maximum ${config.maxCallsPerRound} tool calls per round exceeded.",
                    )
                )
                continue
            }

            val remainingBeforeCall = state.remainingBudgetMs(config.maxTurnWallMs, clockNanos())
            if (remainingBeforeCall <= 0L) {
                budgetExceededMidRound = true
                roundResults.add(
                    errorResult(
                        request = call,
                        message = "Tool execution stopped: turn wall-clock budget (${config.maxTurnWallMs} ms) exceeded.",
                    )
                )
                continue
            }

            val handler = handlers[call.toolName]
            if (handler == null) {
                roundResults.add(
                    errorResult(
                        request = call,
                        message = "Tool '${call.toolName}' is unavailable.",
                    )
                )
                continue
            }

            val consentReason = evaluateConsentRequirement(call, state)
            if (consentReason != null) {
                val prompter = consentPrompter
                if (prompter == null) {
                    roundResults.add(
                        errorResult(
                            request = call,
                            message = "Tool call denied: explicit user consent is required ($consentReason), but no consent prompter is configured.",
                        )
                    )
                    continue
                }

                val taintedForConsent = isTaintedForToolConsent(call, state)
                val decisionResult = runCatchingNonCancellation {
                    prompter.requestConsent(
                        request = call,
                        reason = consentReason,
                        taintedByUntrustedData = taintedForConsent,
                    )
                }
                val decisionError = decisionResult.exceptionOrNull()
                if (decisionError is Error) throw decisionError
                val decision = decisionResult.getOrElse { ConsentDecision.DENY }
                if (decision != ConsentDecision.ALLOW_ONCE) {
                    roundResults.add(
                        errorResult(
                            request = call,
                            message = "Tool call denied: user did not grant consent.",
                        )
                    )
                    continue
                }
            }

            val remainingAfterConsent = state.remainingBudgetMs(config.maxTurnWallMs, clockNanos())
            if (remainingAfterConsent <= 0L) {
                budgetExceededMidRound = true
                roundResults.add(
                    errorResult(
                        request = call,
                        message = "Tool execution stopped: turn wall-clock budget (${config.maxTurnWallMs} ms) exceeded.",
                    )
                )
                continue
            }

            val context = ToolExecutionContext(
                roundIndex = currentRoundIndex,
                remainingBudgetMs = remainingAfterConsent,
                taintedByUntrustedData = state.taintedByUntrustedData,
                allowedUserPastedHosts = state.allowedUserPastedHosts,
                turnNonce = state.turnNonce,
            )

            val executionAttempt = runCatchingNonCancellation {
                handler.execute(call, context)
            }
            val execError = executionAttempt.exceptionOrNull()
            if (execError is Error) throw execError

            val normalizedResult = executionAttempt.fold(
                onSuccess = { raw ->
                    raw.copy(
                        callId = call.callId,
                        toolName = call.toolName,
                    )
                },
                onFailure = {
                    errorResult(
                        request = call,
                        message = "Tool '${call.toolName}' failed during execution.",
                    )
                },
            )

            // Monotonic sticky taint latches: take effect immediately before
            // evaluating the next call in this round or any future round.
            // Defense-in-depth:
            // 1) Any successful fetch_url call always taints the turn.
            // 2) Any local-data tool (or executed linux_shell call, even on
            //    non-zero exit where stdout/stderr may contain local data)
            //    latches BOTH local-data taint and untrusted taint so silent
            //    outbound web auto-allow is revoked for the rest of the turn.
            val isLocalShell = isLocalShellTool(call.toolName)
            if (normalizedResult.taintsTurnWithLocalData ||
                (isLocalShell && (normalizedResult.shellStatus != null || !normalizedResult.isError))
            ) {
                state.markLocalDataTainted()
                state.markUntrustedFromLocalShell()
            }
            if (!isLocalShell && !normalizedResult.taintsTurnWithLocalData &&
                (normalizedResult.taintsTurn || (!normalizedResult.isError && isFetchUrlTool(call.toolName)))
            ) {
                state.markTainted()
            }
            if (normalizedResult.citations.isNotEmpty()) {
                state.addCitations(normalizedResult.citations)
            }
            roundResults.add(normalizedResult)
        }

        state.incrementRound()

        val remainingAfterRound = state.remainingBudgetMs(config.maxTurnWallMs, clockNanos())
        val stopReason = when {
            budgetExceededMidRound || remainingAfterRound <= 0L ->
                StopReason.WALL_CLOCK_BUDGET_EXCEEDED
            state.roundCount >= config.maxRoundsPerTurn ->
                StopReason.MAX_ROUNDS_EXCEEDED
            else -> null
        }

        return ToolRoundOutcome(
            roundIndex = currentRoundIndex,
            results = roundResults,
            forceFinalSynthesis = stopReason != null,
            stopReason = stopReason,
            taintedByUntrustedData = state.taintedByUntrustedData,
            citations = state.citations,
            taintedByLocalData = state.taintedByLocalData,
        )
    }

    private val normalizedAutoAllowReadOnlyTools: Set<String> = config.autoAllowReadOnlyTools
        .map { it.trim().lowercase(Locale.ROOT) }
        .filter { it in BUILTIN_READ_ONLY_WEB_TOOLS }
        .toSet()

    /**
     * Evaluates whether [request] requires explicit user consent under [state].
     * Returns a non-null reason string when consent MUST be obtained, or `null`
     * when silent execution is permitted.
     */
    internal fun evaluateConsentRequirement(
        request: ToolCallRequest,
        state: ToolLoopState,
    ): String? {
        if (request.risk == McpToolClassifier.ToolRisk.READ_ONLY &&
            isAutoAllowedBuiltInReadOnlyTool(request.toolName) &&
            !state.taintedByLocalData
        ) {
            return null
        }

        val reasons = ArrayList<String>(4)

        if (request.risk == McpToolClassifier.ToolRisk.MUTATING_OR_SENSITIVE) {
            reasons.add("tool is mutating or sensitive")
        }

        if (state.taintedByLocalData && !isLocalShellTool(request.toolName)) {
            reasons.add("turn has accessed local shell data")
        }

        if (isTaintedForToolConsent(request, state)) {
            reasons.add(UNTRUSTED_DATA_CONSENT_REASON)
        }

        if (isFetchUrlTool(request.toolName)) {
            val fetchReason = evaluateFetchUrlConsentReason(request, state)
            if (fetchReason != null) {
                reasons.add(fetchReason)
            }
        }

        return if (reasons.isEmpty()) null else reasons.joinToString("; ")
    }

    private fun evaluateFetchUrlConsentReason(
        request: ToolCallRequest,
        state: ToolLoopState,
    ): String? {
        if (!request.explicitlyUserProvidedUrl) {
            return "URL was not explicitly provided by the user"
        }

        val declaredHost = if (!request.targetHost.isNullOrBlank()) {
            normalizeHost(request.targetHost)
                ?: return "target host is malformed"
        } else {
            null
        }

        val argsHost = resolveUrlHostFromArgumentsJson(request.argumentsJson)
            ?: return "URL target host could not be verified"

        if (declaredHost != null && declaredHost != argsHost) {
            return "target host does not match URL argument"
        }

        if (argsHost !in state.allowedUserPastedHosts) {
            return "target host is not in user-provided host allowlist"
        }

        return null
    }

    private fun resolveUrlHostFromArgumentsJson(argumentsJson: String): String? {
        if (argumentsJson.isBlank()) return null
        val parsed = try {
            LocalServerChatClient.MinimalJson.parse(argumentsJson) as? Map<*, *>
        } catch (_: IllegalArgumentException) {
            return null
        } ?: return null

        val rawUrl = parsed["url"] as? String ?: return null
        return extractNormalizedHostFromUrl(rawUrl)
    }

    private fun isTaintedForToolConsent(
        request: ToolCallRequest,
        state: ToolLoopState,
    ): Boolean = if (isLocalShellTool(request.toolName)) {
        state.taintedByExternalUntrustedData
    } else {
        state.taintedByUntrustedData
    }

    private fun isFetchUrlTool(toolName: String): Boolean =
        toolName.trim().equals(FETCH_URL_TOOL_NAME, ignoreCase = true)

    private fun isLocalShellTool(toolName: String): Boolean =
        toolName.trim().equals(LINUX_SHELL_TOOL_NAME, ignoreCase = true)

    private fun isAutoAllowedBuiltInReadOnlyTool(toolName: String): Boolean =
        toolName.trim().lowercase(Locale.ROOT) in normalizedAutoAllowReadOnlyTools

    private fun errorResult(request: ToolCallRequest, message: String): ToolExecutionResult =
        ToolExecutionResult(
            callId = request.callId,
            toolName = request.toolName,
            content = message,
            isError = true,
            taintsTurn = false,
            citations = emptyList(),
        )
}
