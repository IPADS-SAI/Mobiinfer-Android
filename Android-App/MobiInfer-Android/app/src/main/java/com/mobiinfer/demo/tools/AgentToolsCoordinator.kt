package com.mobiinfer.demo.tools

import android.content.Context
import android.content.SharedPreferences
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.util.Log
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.Lifecycle
import com.mobiinfer.demo.ImageLocalApiController
import com.mobiinfer.demo.LlamaEngine
import com.mobiinfer.demo.LocalServerChatClient
import com.mobiinfer.demo.LocaleManager
import com.mobiinfer.demo.R
import com.mobiinfer.demo.runCatchingNonCancellation
import com.mobiinfer.demo.trust.AskPeerAgentTool
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import java.lang.ref.WeakReference
import java.util.concurrent.atomic.AtomicReference
import kotlin.coroutines.resume

/**
 * Process-scoped holder sharing the live [McpClientManager] instance between
 * Settings discovery (`ModelManagerActivity`) and active chat tool execution
 * (`MainActivity`) so discovered MCP tools are immediately usable without
 * redundant handshakes.
 */
object AgentToolsRuntime {

    private val dynamicBlockedPortsProvider = AtomicReference<WeakReference<() -> Set<Int>>?>(null)

    val mcpClientManager: McpClientManager = McpClientManager(
        blockedLocalPortsProvider = { currentBlockedLocalPorts() },
    )

    fun registerBlockedLocalPortsProvider(provider: () -> Set<Int>) {
        dynamicBlockedPortsProvider.set(WeakReference(provider))
    }

    fun unregisterBlockedLocalPortsProvider(provider: () -> Set<Int>) {
        val current = dynamicBlockedPortsProvider.get()
        if (current?.get() === provider) {
            dynamicBlockedPortsProvider.compareAndSet(current, null)
        }
    }

    fun currentBlockedLocalPorts(): Set<Int> {
        val provider = dynamicBlockedPortsProvider.get()?.get() ?: return emptySet()
        return runCatching { provider.invoke() }.getOrDefault(emptySet())
    }
}

/**
 * Pure-Kotlin, JVM-testable execution engine wiring [AgentToolsPrefsStore],
 * [WebFetchTool], [WebSearchTool], [McpClientManager], and [ToolOrchestrator]
 * into the multi-round chat tool loop.
 *
 * Security & reliability invariants:
 * - Zero-overhead pass-through when all tools are OFF (`!isAnyToolEnabled()`).
 * - Strictly fail-closed risk classification: unknown or unannotated MCP tools
 *   ALWAYS classify as [McpToolClassifier.ToolRisk.MUTATING_OR_SENSITIVE] and
 *   require explicit user consent before execution.
 * - Built-in read-only web tools (`web_search`, `fetch_url`) execute without
 *   interactive confirmation dialogs once enabled by the user, while SSRF
 *   isolation, `<untrusted_data>` wrapping, and monotonic turn tainting remain
 *   active so any MCP or mutating tool still requires explicit user consent.
 *   Once `linux_shell` runs in a turn, local-data taint revokes silent web
 *   auto-allow for the rest of the turn so outbound web calls require explicit
 *   user confirmation (preventing silent local-data exfiltration).
 * - Preserves [ToolOrchestrator]'s hard caps (`<= 3` rounds/turn, `<= 3`
 *   calls/round, 45 s wall-clock budget), monotonic untrusted-data taint latch,
 *   and `<untrusted_data>` wrapping end-to-end.
 * - Never swallows [CancellationException]; stopping generation or destroying
 *   the host Activity immediately aborts in-flight HTTP/MCP requests.
 */
class AgentToolsEngine(
    private val prefsProvider: () -> SharedPreferences,
    private val mcpClientManager: McpClientManager = AgentToolsRuntime.mcpClientManager,
    private val httpClient: SafeHttpClient = SafeHttpClient(),
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
    private val orchestratorConfig: ToolOrchestrator.Config = ToolOrchestrator.Config(
        autoAllowReadOnlyTools = ToolOrchestrator.BUILTIN_READ_ONLY_WEB_TOOLS,
    ),
    private val blockedLocalPortsProvider: () -> Set<Int> = { AgentToolsRuntime.currentBlockedLocalPorts() },
    private val clockNanos: () -> Long = System::nanoTime,
    private val webFetchHandlerFactory: (SafeHttpClient) -> ToolHandler = { client ->
        WebFetchTool(httpClient = client, ioDispatcher = ioDispatcher)
    },
    private val webSearchHandlerFactory: (WebSearchProviderConfig, SafeHttpClient) -> ToolHandler = { cfg, client ->
        WebSearchTool(providerConfig = cfg, httpClient = client, ioDispatcher = ioDispatcher)
    },
    private val linuxShellProvider: () -> LinuxShellTool? = { null },
    private val shellErrorLabel: (Int?) -> String = { code -> code?.let { "Exit code $it" } ?: "Timed out" },
    private val peerAgentToolProvider: () -> AskPeerAgentTool? = { null },
    private val trustedPeersProvider: () -> List<Pair<String, String>> = { emptyList() },
) {

    data class FollowUpTurnRequest(
        val results: List<ToolExecutionResult>,
        val forceFinalSynthesis: Boolean,
        val legacyFollowUpPrompt: String,
    )

    sealed class LoopOutcome {
        /** All agent tools are disabled; caller must keep exact legacy behavior. */
        data object PassThrough : LoopOutcome()

        /** At least one agent tool is enabled, but the model emitted no agent tool call. */
        data class NoToolCalls(
            val finalRawOutput: String,
        ) : LoopOutcome()

        /** Executed one or more bounded agent tool rounds and finished synthesis. */
        data class Completed(
            val finalRawOutput: String,
            val roundsExecuted: Int,
            val traces: List<AgentToolsProtocol.AgentToolTraceEntry>,
            val citations: List<SourceCitation>,
            val stoppedByCap: Boolean,
        ) : LoopOutcome()
    }

    fun activeConfig(): AgentToolsConfig = AgentToolsPrefsStore.load(prefsProvider())

    fun isAnyToolEnabled(): Boolean =
        activeConfig().hasAnyEnabledTool || linuxShellProvider() != null || peerAgentToolProvider() != null

    /**
     * Secret-free fingerprint of active agent tools + currently registered MCP
     * tools. Returns `""` when all tools are OFF.
     */
    fun promptFingerprint(): String {
        val cfg = activeConfig()
        var fingerprint = if (cfg.hasAnyEnabledTool) {
            cfg.capabilityFingerprint(activeMcpTools(cfg).map { it.namespacedName })
        } else ""
        if (linuxShellProvider() != null) {
            fingerprint = "$fingerprint;${LinuxShellTool.NAME}"
        }
        if (peerAgentToolProvider() != null) {
            val peersTag = AgentToolsProtocol.peerPromptSummary(trustedPeersProvider())
            fingerprint = "$fingerprint;${AskPeerAgentTool.TOOL_NAME}:$peersTag"
        }
        return fingerprint
    }

    /**
     * Returns visible MCP tool descriptors belonging to currently enabled
     * servers only, enforcing each server's persisted `allowWriteTools` policy
     * as defense-in-depth against stale cached discovery snapshots.
     */
    fun activeMcpTools(config: AgentToolsConfig = activeConfig()): List<McpProtocol.McpToolDescriptor> {
        val enabledById = config.enabledMcpServers.associateBy { it.id }
        if (enabledById.isEmpty()) return emptyList()
        return mcpClientManager.getRegisteredTools()
            .filter { registered ->
                val stored = enabledById[registered.serverId] ?: return@filter false
                registered.descriptor.risk == McpToolClassifier.ToolRisk.READ_ONLY || stored.allowWriteTools
            }
            .map { it.descriptor }
    }

    fun composeToolSchemasJson(imageToolEnabled: Boolean): String? =
        selectToolSchemas(imageToolEnabled, contextLength = 0).json

    internal fun selectToolSchemas(
        imageToolEnabled: Boolean,
        contextLength: Int,
    ): AgentToolsProtocol.ToolSchemaSelection {
        val cfg = activeConfig()
        return AgentToolsProtocol.selectToolSchemas(
            imageToolEnabled = imageToolEnabled,
            webFetchEnabled = cfg.webFetchEnabled,
            webSearchEnabled = cfg.webSearchEnabled,
            mcpTools = activeMcpTools(cfg),
            linuxShellEnabled = linuxShellProvider() != null,
            peerAgentEnabled = peerAgentToolProvider() != null,
            contextLength = contextLength,
        )
    }

    fun composeSystemPrompt(
        baseSystemPrompt: String,
        language: LocaleManager.AppLanguage,
    ): String = composeSystemPrompt(baseSystemPrompt, language, selectToolSchemas(false, 0))

    internal fun composeSystemPrompt(
        baseSystemPrompt: String,
        language: LocaleManager.AppLanguage,
        schemas: AgentToolsProtocol.ToolSchemaSelection,
    ): String {
        val peerActive = AskPeerAgentTool.TOOL_NAME in schemas.toolNames
        return AgentToolsProtocol.composeSystemPrompt(
            basePrompt = baseSystemPrompt,
            language = language,
            webFetchEnabled = WebFetchTool.TOOL_NAME in schemas.toolNames,
            webSearchEnabled = WebSearchTool.TOOL_NAME in schemas.toolNames,
            mcpTools = schemas.selectedMcpTools,
            linuxShellEnabled = LinuxShellTool.NAME in schemas.toolNames,
            peerAgentEnabled = peerActive,
            trustedPeers = if (peerActive) trustedPeersProvider() else emptyList(),
        )
    }

    /**
     * Prunes disabled MCP servers from [mcpClientManager] and discovers any
     * enabled server that has not yet been discovered. Bounded and fail-safe:
     * network/discovery errors never crash the chat flow, while coroutine
     * cancellation is strictly propagated.
     */
    suspend fun syncAndDiscoverEnabledMcpServers(
        remainingBudgetMs: Long = 10_000L,
    ) {
        val cfg = activeConfig()
        val enabledServers = cfg.enabledMcpServerConfigs(blockedLocalPortsProvider())
        val enabledIds = enabledServers.mapTo(HashSet()) { it.serverId }
        val registeredServerIds = mcpClientManager.getRegisteredTools().mapTo(HashSet()) { it.serverId }

        for (staleId in registeredServerIds) {
            if (staleId !in enabledIds) {
                mcpClientManager.removeServer(staleId)
            }
        }
        if (enabledServers.isEmpty()) return

        val missingServers = enabledServers.filter { it.serverId !in registeredServerIds }
        if (missingServers.isEmpty()) return

        val attempt = runCatchingNonCancellation {
            mcpClientManager.discoverAllServers(
                serverConfigs = missingServers,
                remainingBudgetMs = remainingBudgetMs,
            )
        }
        val err = attempt.exceptionOrNull()
        if (err is Error) throw err
    }

    /**
     * Builds a fresh [ToolOrchestrator] bound strictly to the currently enabled
     * tools and [consentPrompter].
     */
    fun buildOrchestrator(
        config: AgentToolsConfig = activeConfig(),
        consentPrompter: ToolConsentPrompter? = null,
        linuxShell: LinuxShellTool? = linuxShellProvider(),
        peerAgentTool: AskPeerAgentTool? = peerAgentToolProvider(),
    ): ToolOrchestrator {
        val handlers = LinkedHashMap<String, ToolHandler>()
        if (config.webFetchEnabled) {
            handlers[WebFetchTool.TOOL_NAME] = webFetchHandlerFactory(httpClient)
        }
        if (config.webSearchEnabled) {
            handlers[WebSearchTool.TOOL_NAME] = webSearchHandlerFactory(
                config.toWebSearchProviderConfig(),
                httpClient,
            )
        }
        val enabledById = config.enabledMcpServers.associateBy { it.id }
        if (enabledById.isNotEmpty()) {
            val sharedMcpHandler = mcpClientManager.createToolHandler()
            for (registered in mcpClientManager.getRegisteredTools()) {
                val stored = enabledById[registered.serverId] ?: continue
                if (registered.descriptor.risk == McpToolClassifier.ToolRisk.READ_ONLY || stored.allowWriteTools) {
                    val name = registered.descriptor.namespacedName
                    if (name != LinuxShellTool.NAME && name != AskPeerAgentTool.TOOL_NAME) {
                        handlers[name] = sharedMcpHandler
                    }
                }
            }
        }
        if (linuxShell != null) handlers[LinuxShellTool.NAME] = linuxShell
        if (peerAgentTool != null) handlers[AskPeerAgentTool.TOOL_NAME] = peerAgentTool
        return ToolOrchestrator(
            handlers = handlers,
            consentPrompter = consentPrompter?.let { linuxShell?.consent(it) ?: it },
            config = orchestratorConfig,
            clockNanos = clockNanos,
        )
    }

    /**
     * Runs the bounded multi-round agent tool loop for a single user turn.
     *
     * @param rawUserMessage The user's original message (used only to derive the
     *   immutable user-pasted URL host allowlist for `fetch_url`).
     * @param initialModelOutput The raw response produced by the initial LLM turn.
     * @param consentPrompter Fail-closed prompter for mutating/unknown/tainted/unpasted calls.
     * @param onStatusUpdate Optional UI callback invoked before tool execution.
     * @param onTraceUpdated Optional UI callback invoked after each tool round.
     * @param runFollowUpModelTurn Streams the follow-up LLM turn given the formatted
     *   `<tool_response>` prompt and returns the model's raw output (or `null` if aborted).
     */
    suspend fun runToolLoop(
        rawUserMessage: String,
        initialModelOutput: String,
        consentPrompter: ToolConsentPrompter?,
        onStatusUpdate: suspend (toolNames: List<String>) -> Unit = {},
        onTraceUpdated: suspend (List<AgentToolsProtocol.AgentToolTraceEntry>) -> Unit = {},
        runFollowUpModelTurn: suspend (followUpPrompt: String) -> String?,
    ): LoopOutcome = runStructuredToolLoop(
        rawUserMessage = rawUserMessage,
        initialModelOutput = initialModelOutput,
        consentPrompter = consentPrompter,
        onStatusUpdate = onStatusUpdate,
        onTraceUpdated = onTraceUpdated,
        runFollowUpModelTurn = { req -> runFollowUpModelTurn(req.legacyFollowUpPrompt) },
    )

    /**
     * Runs the bounded multi-round agent tool loop delivering structured
     * [ToolExecutionResult] items, [FollowUpTurnRequest.forceFinalSynthesis]
     * (`tool_choice = "none"`), and a pre-rendered legacy `<tool_response>`
     * fallback prompt for non-Server-First JNI backends.
     */
    suspend fun runStructuredToolLoop(
        rawUserMessage: String,
        initialModelOutput: String,
        consentPrompter: ToolConsentPrompter?,
        onStatusUpdate: suspend (toolNames: List<String>) -> Unit = {},
        onTraceUpdated: suspend (List<AgentToolsProtocol.AgentToolTraceEntry>) -> Unit = {},
        runFollowUpModelTurn: suspend (FollowUpTurnRequest) -> String?,
    ): LoopOutcome {
        val cfg = activeConfig()
        // Bind both policy and handler to the same grant for all rounds of this turn.
        val linuxShell = linuxShellProvider()
        val peerAgentTool = peerAgentToolProvider()
        if (!cfg.hasAnyEnabledTool && linuxShell == null && peerAgentTool == null) {
            return LoopOutcome.PassThrough
        }

        val initialCalls = AgentToolsProtocol.parseAgentToolCalls(initialModelOutput, roundIndex = 0)
        if (initialCalls.isEmpty()) {
            return LoopOutcome.NoToolCalls(finalRawOutput = initialModelOutput)
        }

        currentCoroutineContext().ensureActive()

        val pastedUrls = AgentToolsProtocol.extractUserPastedUrls(rawUserMessage)
        val pastedHosts = ToolOrchestrator.extractHostsFromUrls(pastedUrls)
        val orchestrator = buildOrchestrator(cfg, consentPrompter, linuxShell, peerAgentTool)
        val turnState = orchestrator.newTurnState(allowedUserPastedHosts = pastedHosts)

        val traces = ArrayList<AgentToolsProtocol.AgentToolTraceEntry>()
        var currentOutput = initialModelOutput
        var pendingCalls = initialCalls
        var roundsExecuted = 0
        var stoppedByCap = false

        while (pendingCalls.isNotEmpty()) {
            currentCoroutineContext().ensureActive()
            onStatusUpdate(pendingCalls.map { it.toolName })

            val requests = pendingCalls.map { parsed ->
                buildToolCallRequest(
                    parsed = parsed,
                    userPastedHosts = pastedHosts,
                )
            }

            val roundStartNanos = clockNanos()
            val outcome = orchestrator.executeRound(turnState, requests)
            val roundDurationMs = ((clockNanos() - roundStartNanos).coerceAtLeast(0L)) / 1_000_000L
            roundsExecuted++

            for ((idx, result) in outcome.results.withIndex()) {
                val req = requests.getOrNull(idx)
                val status = when {
                    !result.isError -> AgentToolsProtocol.TraceStatus.SUCCESS
                    result.content.startsWith("Tool call denied:") ->
                        AgentToolsProtocol.TraceStatus.DENIED
                    else -> AgentToolsProtocol.TraceStatus.ERROR
                }
                // Only the local runner can attest to process completion. Keep stdout and
                // stderr inside the untrusted envelope, even if they resemble an exit code.
                val shellStatus = result.shellStatus
                val errorSummary = if (result.toolName == LinuxShellTool.NAME &&
                    status == AgentToolsProtocol.TraceStatus.ERROR && shellStatus != null
                ) {
                    shellErrorLabel(shellStatus.exitCode)
                } else {
                    AgentToolsProtocol.summarizeToolError(result.content, status)
                }
                traces.add(
                    AgentToolsProtocol.AgentToolTraceEntry(
                        roundIndex = outcome.roundIndex,
                        toolName = result.toolName,
                        risk = req?.risk ?: McpToolClassifier.ToolRisk.MUTATING_OR_SENSITIVE,
                        status = status,
                        durationMs = roundDurationMs,
                        citations = result.citations,
                        errorSummary = errorSummary,
                    )
                )
            }
            onTraceUpdated(traces.toList())

            val followUpPrompt = AgentToolsProtocol.formatToolResultsPrompt(
                results = outcome.results,
                forceFinalSynthesis = outcome.forceFinalSynthesis,
            )

            currentCoroutineContext().ensureActive()
            val followUpRequest = FollowUpTurnRequest(
                results = outcome.results,
                forceFinalSynthesis = outcome.forceFinalSynthesis,
                legacyFollowUpPrompt = followUpPrompt,
            )
            // Pause the tool execution wall-clock timer during on-device LLM
            // prefill/decode so slow 35B MoE Thinking inference does not burn
            // the 45s tool budget before Round 2 executes.
            turnState.pauseWallClock(clockNanos())
            val nextOutput = try {
                runFollowUpModelTurn(followUpRequest)
            } finally {
                turnState.resumeWallClock(clockNanos())
            } ?: break
            currentOutput = nextOutput

            if (outcome.forceFinalSynthesis) {
                stoppedByCap = true
                break
            }

            pendingCalls = AgentToolsProtocol.parseAgentToolCalls(
                text = currentOutput,
                roundIndex = roundsExecuted,
            )
        }

        return LoopOutcome.Completed(
            finalRawOutput = currentOutput,
            roundsExecuted = roundsExecuted,
            traces = traces.toList(),
            citations = turnState.citations,
            stoppedByCap = stoppedByCap,
        )
    }

    internal fun buildToolCallRequest(
        parsed: AgentToolsProtocol.ParsedAgentToolCall,
        userPastedHosts: Set<String>,
    ): ToolCallRequest {
        val normalizedName = parsed.toolName.trim()
        if (normalizedName.equals(WebFetchTool.TOOL_NAME, ignoreCase = true)) {
            val extractedHost = extractFetchUrlHost(parsed.argumentsJson)
            val explicitlyUserProvided = extractedHost != null && extractedHost in userPastedHosts
            return ToolCallRequest(
                callId = parsed.callId,
                toolName = WebFetchTool.TOOL_NAME,
                argumentsJson = parsed.argumentsJson,
                risk = McpToolClassifier.ToolRisk.READ_ONLY,
                targetHost = extractedHost,
                explicitlyUserProvidedUrl = explicitlyUserProvided,
            )
        }
        if (normalizedName.equals(WebSearchTool.TOOL_NAME, ignoreCase = true)) {
            return ToolCallRequest(
                callId = parsed.callId,
                toolName = WebSearchTool.TOOL_NAME,
                argumentsJson = parsed.argumentsJson,
                risk = McpToolClassifier.ToolRisk.READ_ONLY,
            )
        }
        if (normalizedName == LinuxShellTool.NAME) {
            return ToolCallRequest(
                callId = parsed.callId,
                toolName = LinuxShellTool.NAME,
                argumentsJson = parsed.argumentsJson,
                risk = McpToolClassifier.ToolRisk.MUTATING_OR_SENSITIVE,
            )
        }
        if (normalizedName.equals(AskPeerAgentTool.TOOL_NAME, ignoreCase = true)) {
            return ToolCallRequest(
                callId = parsed.callId,
                toolName = AskPeerAgentTool.TOOL_NAME,
                argumentsJson = parsed.argumentsJson,
                risk = AskPeerAgentTool.DEFAULT_RISK,
            )
        }
        val registeredMcp = mcpClientManager.findTool(normalizedName)
        // Strictly fail-closed: any unknown or non-READ_ONLY MCP tool is MUTATING_OR_SENSITIVE.
        val risk = registeredMcp?.descriptor?.risk ?: McpToolClassifier.ToolRisk.MUTATING_OR_SENSITIVE
        return ToolCallRequest(
            callId = parsed.callId,
            toolName = normalizedName,
            argumentsJson = parsed.argumentsJson,
            risk = risk,
        )
    }

    private fun extractFetchUrlHost(argumentsJson: String): String? {
        if (argumentsJson.isBlank()) return null
        val parsed = try {
            LocalServerChatClient.MinimalJson.parse(argumentsJson) as? Map<*, *>
        } catch (_: IllegalArgumentException) {
            return null
        } ?: return null
        val rawUrl = parsed["url"] as? String ?: return null
        return ToolOrchestrator.extractNormalizedHostFromUrl(rawUrl)
    }
}

/**
 * Android Activity coordinator bridging [AgentToolsEngine] into `MainActivity`
 * with a fail-closed Material [AlertDialog] consent prompter, active dialog
 * lifecycle cleanup, and MobiInfer self-port SSRF isolation.
 */
internal class AgentToolsCoordinator(
    private val activity: AppCompatActivity,
    private val engineProvider: () -> LlamaEngine?,
) {
    private var lastMcpBudgetNotice: McpBudgetNotice? = null
    private var activeConsentDialog: AlertDialog? = null
    private val blockedLocalPortsCallback: () -> Set<Int> = ::resolveBlockedLocalPorts

    private val appContext: Context = activity.applicationContext

    private val engine: AgentToolsEngine = AgentToolsEngine(
        prefsProvider = { AgentToolsPrefsStore.prefs(appContext) },
        mcpClientManager = AgentToolsRuntime.mcpClientManager,
        httpClient = SafeHttpClient(
            vpnActiveProvider = { isAndroidVpnActive(appContext) },
            systemProxyActiveProvider = { isAndroidSystemProxyActive(appContext) },
        ),
        blockedLocalPortsProvider = blockedLocalPortsCallback,
        linuxShellProvider = { LinuxShellTool.active(appContext) },
        shellErrorLabel = { code ->
            if (code == null) activity.getString(R.string.linux_shell_agent_timeout)
            else activity.getString(R.string.linux_shell_exit, code)
        },
    )

    init {
        AgentToolsRuntime.registerBlockedLocalPortsProvider(blockedLocalPortsCallback)
    }

    fun isAnyToolEnabled(): Boolean = engine.isAnyToolEnabled()

    fun promptFingerprint(): String = engine.promptFingerprint()

    fun composeToolSchemasJson(imageToolEnabled: Boolean, showBudgetNotice: Boolean = true): String? {
        val schemas = selectToolSchemas(imageToolEnabled)
        if (showBudgetNotice) reportBudget(schemas)
        return schemas.json
    }

    fun composeSystemPrompt(
        baseSystemPrompt: String,
        language: LocaleManager.AppLanguage,
        imageToolEnabled: Boolean,
    ): String = engine.composeSystemPrompt(baseSystemPrompt, language, selectToolSchemas(imageToolEnabled))

    private fun selectToolSchemas(imageToolEnabled: Boolean): AgentToolsProtocol.ToolSchemaSelection =
        engine.selectToolSchemas(imageToolEnabled, engineProvider()?.currentLoadedContextSize ?: 0)

    private data class McpBudgetNotice(val included: Int, val omitted: Int, val budget: Int)

    private fun reportBudget(schemas: AgentToolsProtocol.ToolSchemaSelection) {
        val notice = if (schemas.omittedMcpTools > 0) {
            McpBudgetNotice(schemas.includedMcpTools, schemas.omittedMcpTools, schemas.budgetTokens)
        } else {
            null
        }
        activity.runOnUiThread {
            if (activity.isFinishing || activity.isDestroyed || notice == lastMcpBudgetNotice) {
                return@runOnUiThread
            }
            lastMcpBudgetNotice = notice
            if (notice != null) {
                Log.w(
                    TAG,
                    "MCP schema budget: includedMcpTools=${notice.included}, omittedMcpTools=${notice.omitted}, " +
                        "estimatedSchemaTokens=${schemas.estimatedSchemaTokens}, budgetTokens=${notice.budget}",
                )
                Toast.makeText(
                    activity,
                    activity.getString(R.string.mcp_schema_budget_notice, notice.omitted),
                    Toast.LENGTH_SHORT,
                ).show()
            }
        }
    }

    suspend fun syncAndDiscoverEnabledMcpServers() {
        engine.syncAndDiscoverEnabledMcpServers()
    }

    suspend fun runToolLoop(
        rawUserMessage: String,
        initialModelOutput: String,
        onStatusUpdate: suspend (String) -> Unit,
        onTraceUpdated: suspend (summary: String, details: String) -> Unit,
        runFollowUpModelTurn: suspend (followUpPrompt: String) -> String?,
    ): AgentToolsEngine.LoopOutcome = runStructuredToolLoop(
        rawUserMessage = rawUserMessage,
        initialModelOutput = initialModelOutput,
        onStatusUpdate = onStatusUpdate,
        onTraceUpdated = onTraceUpdated,
        runFollowUpModelTurn = { req -> runFollowUpModelTurn(req.legacyFollowUpPrompt) },
    )

    suspend fun runStructuredToolLoop(
        rawUserMessage: String,
        initialModelOutput: String,
        onStatusUpdate: suspend (String) -> Unit,
        onTraceUpdated: suspend (summary: String, details: String) -> Unit,
        runFollowUpModelTurn: suspend (AgentToolsEngine.FollowUpTurnRequest) -> String?,
    ): AgentToolsEngine.LoopOutcome = engine.runStructuredToolLoop(
        rawUserMessage = rawUserMessage,
        initialModelOutput = initialModelOutput,
        consentPrompter = ToolConsentPrompter { request, reason ->
            requestUserConsentDialog(request, reason)
        },
        onStatusUpdate = { toolNames ->
            val label = if (toolNames.size == 1) {
                activity.getString(R.string.agent_tools_running_single, toolNames.first())
            } else {
                activity.getString(R.string.agent_tools_running_multi, toolNames.size)
            }
            onStatusUpdate(label)
        },
        onTraceUpdated = { traces ->
            if (traces.isNotEmpty()) {
                val failedCount = traces.count { it.status != AgentToolsProtocol.TraceStatus.SUCCESS }
                val summary = when {
                    traces.size == 1 && failedCount == 1 -> {
                        val first = traces.first()
                        val reason = first.errorSummary?.takeIf { it.isNotBlank() } ?: first.status.name
                        activity.getString(R.string.agent_tools_chip_single_failed, first.toolName, reason)
                    }
                    traces.size == 1 ->
                        activity.getString(R.string.agent_tools_chip_single, traces.first().toolName)
                    failedCount > 0 ->
                        activity.getString(R.string.agent_tools_chip_multi_with_errors, traces.size, failedCount)
                    else ->
                        activity.getString(R.string.agent_tools_chip_multi, traces.size)
                }
                val details = AgentToolsProtocol.formatTraceDetails(traces)
                onTraceUpdated(summary, details)
            }
        },
        runFollowUpModelTurn = runFollowUpModelTurn,
    )

    fun dismissDialogs() {
        dismissDialogSafely(activeConsentDialog)
        activeConsentDialog = null
    }

    fun onDestroy() {
        dismissDialogs()
        AgentToolsRuntime.unregisterBlockedLocalPortsProvider(blockedLocalPortsCallback)
    }

    private fun dismissDialogSafely(dialog: AlertDialog?) {
        if (dialog == null) return
        try {
            if (dialog.isShowing) {
                dialog.dismiss()
            }
        } catch (_: RuntimeException) {
            // Activity window may already be detached during rapid teardown.
        }
    }

    private fun resolveBlockedLocalPorts(): Set<Int> {
        val ports = LinkedHashSet<Int>(4)
        engineProvider()?.activeLocalServerPorts()?.let { ports.addAll(it) }
        val imgInfo = ImageLocalApiController.runningInfoFlow.value
        if (imgInfo.running && imgInfo.port in 1..65_535) {
            ports.add(imgInfo.port)
        }
        return ports
    }

    private suspend fun requestUserConsentDialog(
        request: ToolCallRequest,
        reason: String,
    ): ConsentDecision = withContext(Dispatchers.Main) {
        if (activity.isFinishing || activity.isDestroyed) {
            return@withContext ConsentDecision.DENY
        }
        val riskLabel = if (request.risk == McpToolClassifier.ToolRisk.MUTATING_OR_SENSITIVE) {
            activity.getString(R.string.agent_tools_badge_mutating)
        } else {
            activity.getString(R.string.agent_tools_badge_read_only)
        }
        val isShell = request.toolName == LinuxShellTool.NAME
        val message = if (isShell) {
            val command = LinuxShellTool.command(request.argumentsJson) ?: return@withContext ConsentDecision.DENY
            activity.getString(R.string.linux_shell_agent_confirm, command)
        } else {
            activity.getString(
                R.string.agent_tools_consent_message,
                request.toolName,
                riskLabel,
                reason,
                AgentToolsProtocol.safeArgumentsPreview(request.argumentsJson),
            )
        }

        suspendCancellableCoroutine { cont ->
            var decided = false
            fun finish(decision: ConsentDecision) {
                if (!decided) {
                    decided = true
                    if (cont.isActive) cont.resume(decision)
                }
            }

            try {
                dismissDialogSafely(activeConsentDialog)
                val dialog = AlertDialog.Builder(activity)
                    .setTitle(R.string.agent_tools_consent_title)
                    .setMessage(message)
                    .setPositiveButton(R.string.agent_tools_consent_allow) { _, _ ->
                        val canApprove = !isShell || activity.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)
                        finish(if (canApprove) ConsentDecision.ALLOW_ONCE else ConsentDecision.DENY)
                    }
                    .setNegativeButton(R.string.agent_tools_consent_deny) { _, _ ->
                        finish(ConsentDecision.DENY)
                    }
                    .setOnCancelListener {
                        finish(ConsentDecision.DENY)
                    }
                    .setOnDismissListener { d ->
                        if (activeConsentDialog === d) activeConsentDialog = null
                        finish(ConsentDecision.DENY)
                    }
                    .create()

                activeConsentDialog = dialog
                cont.invokeOnCancellation {
                    activity.runOnUiThread {
                        if (activeConsentDialog === dialog) activeConsentDialog = null
                        dismissDialogSafely(dialog)
                    }
                }
                dialog.show()
                if (isShell) {
                    dialog.getButton(AlertDialog.BUTTON_POSITIVE).filterTouchesWhenObscured = true
                }
            } catch (e: RuntimeException) {
                Log.w(TAG, "Failed to show tool consent dialog; denying fail-closed", e)
                finish(ConsentDecision.DENY)
            }
        }
    }

    private companion object {
        private const val TAG = "AgentToolsCoordinator"

        private fun isAndroidVpnActive(context: Context): Boolean = runCatching {
            val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
                ?: return false
            val active = cm.activeNetwork ?: return false
            val caps = cm.getNetworkCapabilities(active) ?: return false
            caps.hasTransport(NetworkCapabilities.TRANSPORT_VPN)
        }.getOrDefault(false)

        private fun isAndroidSystemProxyActive(context: Context): Boolean = runCatching {
            val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
            val proxy = cm?.defaultProxy
            if (proxy != null && !proxy.host.isNullOrBlank() && proxy.port > 0) {
                return@runCatching true
            }
            SafeHttpClient.isJvmSystemHttpProxyConfigured()
        }.getOrDefault(false)
    }
}
