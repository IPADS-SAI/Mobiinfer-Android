package com.mobiinfer.demo.tools

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.withContext

/**
 * Headless multi-server Model Context Protocol (MCP) client manager composing
 * [McpHttpTransport], [McpProtocol], [McpToolClassifier], and [ToolHandler].
 *
 * Security & concurrency invariants:
 * - Manages 1..N configured MCP servers with thread-safe, immutable tool
 *   registry snapshots; [registryLock] is NEVER held across any `suspend` call.
 * - Discovery runs `initialize` -> `notifications/initialized` -> paginated
 *   `tools/list` bounded strictly to [MAX_TOOLS_LIST_PAGES] pages and
 *   [McpProtocol.MAX_TOOLS_PER_LIST] tools per server, with cursor-cycle
 *   detection.
 * - Strictly hides [McpToolClassifier.ToolRisk.MUTATING_OR_SENSITIVE] tools
 *   when `serverConfig.allowWriteTools == false` and re-checks
 *   [McpToolClassifier.evaluateCall] on every `tools/call` as defense-in-depth.
 * - Guarantees `taintsTurn = true` ALWAYS on every MCP `tools/call` result
 *   (including error responses) and wraps every server output in
 *   [UntrustedContentEnvelope].
 * - Never leaks bearer tokens, custom headers, raw internal IPs/ports, or
 *   exception stack traces into model-facing error messages.
 * - On coroutine cancellation during `tools/call`, sends a best-effort
 *   `notifications/cancelled` inside [NonCancellable] bounded to
 *   [DEFAULT_CANCEL_NOTIFICATION_TIMEOUT_MS] (1.5 s) before rethrowing
 *   [CancellationException].
 */
class McpClientManager(
    private val config: Config = Config(),
    private val httpClient: SafeHttpClient? = null,
    private val dnsResolver: SsrfGuard.DnsResolver = SsrfGuard.SystemDnsResolver,
    private val connectionOpener: SafeHttpClient.ConnectionOpener = SafeHttpClient.DefaultConnectionOpener,
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
    private val blockedLocalPortsProvider: () -> Set<Int> = { emptySet() },
    private val transportFactory: TransportFactory? = null,
    private val clockNanos: () -> Long = System::nanoTime,
) {

    companion object {
        const val MAX_TOOLS_LIST_PAGES: Int = 4
        const val DEFAULT_MAX_TOOLS_PER_SERVER: Int = McpProtocol.MAX_TOOLS_PER_LIST
        const val DEFAULT_MAX_TOOL_OUTPUT_CHARS: Int = McpProtocol.DEFAULT_MAX_TOOL_OUTPUT_CHARS
        const val DEFAULT_DISCOVERY_BUDGET_MS: Long = 20_000L
        const val DEFAULT_CANCEL_NOTIFICATION_TIMEOUT_MS: Long = 1_500L

        private const val NANOS_PER_MS: Long = 1_000_000L

        /**
         * Returns `true` when two [McpServerConfig] snapshots share the same
         * endpoint, auth, and tool-visibility identity (ignoring dynamic
         * runtime SSRF `blockedLocalPorts`, which [McpHttpTransport] already
         * resolves fresh on every request).
         */
        internal fun isSameDiscoveryIdentity(a: McpServerConfig, b: McpServerConfig): Boolean =
            a.serverId == b.serverId &&
                a.slug == b.slug &&
                a.endpointUrl == b.endpointUrl &&
                a.allowLoopback == b.allowLoopback &&
                a.allowWriteTools == b.allowWriteTools &&
                a.authBearerToken == b.authBearerToken &&
                a.customHeaders == b.customHeaders
    }

    fun interface TransportFactory {
        fun create(serverConfig: McpServerConfig): McpHttpTransport
    }

    data class Config(
        val transportConfig: McpHttpTransport.Config = McpHttpTransport.Config(),
        val maxToolsListPages: Int = MAX_TOOLS_LIST_PAGES,
        val maxToolsPerServer: Int = DEFAULT_MAX_TOOLS_PER_SERVER,
        val maxToolOutputChars: Int = DEFAULT_MAX_TOOL_OUTPUT_CHARS,
        val defaultDiscoveryBudgetMs: Long = DEFAULT_DISCOVERY_BUDGET_MS,
        val cancelNotificationTimeoutMs: Long = DEFAULT_CANCEL_NOTIFICATION_TIMEOUT_MS,
    ) {
        init {
            require(maxToolsListPages in 1..MAX_TOOLS_LIST_PAGES) {
                "maxToolsListPages must be in 1..$MAX_TOOLS_LIST_PAGES, got $maxToolsListPages"
            }
            require(maxToolsPerServer in 1..McpProtocol.MAX_TOOLS_PER_LIST) {
                "maxToolsPerServer must be in 1..${McpProtocol.MAX_TOOLS_PER_LIST}, got $maxToolsPerServer"
            }
            require(maxToolOutputChars >= 1) {
                "maxToolOutputChars must be >= 1, got $maxToolOutputChars"
            }
            require(defaultDiscoveryBudgetMs >= 1L) {
                "defaultDiscoveryBudgetMs must be >= 1 ms, got $defaultDiscoveryBudgetMs"
            }
            require(
                cancelNotificationTimeoutMs in 1L..McpHttpTransport.MAX_CANCEL_NOTIFICATION_TIMEOUT_MS
            ) {
                "cancelNotificationTimeoutMs must be in 1..${McpHttpTransport.MAX_CANCEL_NOTIFICATION_TIMEOUT_MS}"
            }
        }
    }

    data class RegisteredTool(
        val serverId: String,
        val descriptor: McpProtocol.McpToolDescriptor,
    )

    sealed class DiscoveryOutcome {
        data class Success(
            val serverId: String,
            val serverSlug: String,
            val visibleTools: List<McpProtocol.McpToolDescriptor>,
            val hiddenToolCount: Int,
            val truncatedByPagination: Boolean,
            val sessionId: String?,
        ) : DiscoveryOutcome()

        data class Failure(
            val serverId: String,
            val serverSlug: String,
            val code: McpHttpTransport.TransportErrorCode,
            val safeMessage: String,
            val httpStatus: Int? = null,
            val rpcErrorCode: Int? = null,
            val ssrfCode: SsrfGuard.RejectionCode? = null,
        ) : DiscoveryOutcome()
    }

    private data class ServerEntry(
        val serverConfig: McpServerConfig,
        val transport: McpHttpTransport,
        val visibleTools: List<McpProtocol.McpToolDescriptor>,
    )

    private data class BoundTool(
        val serverId: String,
        val serverConfig: McpServerConfig,
        val transport: McpHttpTransport,
        val descriptor: McpProtocol.McpToolDescriptor,
    )

    private val registryLock = Any()
    private val serversById = LinkedHashMap<String, ServerEntry>()
    @Volatile
    private var toolSnapshot: Map<String, BoundTool> = emptyMap()

    /**
     * Runs the full MCP Streamable HTTP handshake (`initialize` ->
     * `notifications/initialized` -> bounded paginated `tools/list`) for
     * [serverConfig], atomically updating this manager's tool registry on
     * success (and clearing stale tools for [serverConfig.serverId] on failure
     * so policy tightening fails closed).
     */
    suspend fun discoverServerTools(
        serverConfig: McpServerConfig,
        remainingBudgetMs: Long = config.defaultDiscoveryBudgetMs,
    ): DiscoveryOutcome {
        if (remainingBudgetMs <= 0L) {
            removeServer(serverConfig.serverId)
            return DiscoveryOutcome.Failure(
                serverId = serverConfig.serverId,
                serverSlug = serverConfig.slug,
                code = McpHttpTransport.TransportErrorCode.TIMEOUT,
                safeMessage = "MCP server discovery failed: request timed out.",
            )
        }

        val deadlineNanos = deadlineFromBudgetMs(remainingBudgetMs)
        val transport = createTransport(serverConfig)

        val initOutcome = transport.initialize(remainingBudgetMs = remainingMsUntil(deadlineNanos))
        if (initOutcome is McpHttpTransport.RpcOutcome.Failure) {
            removeServer(serverConfig.serverId)
            return DiscoveryOutcome.Failure(
                serverId = serverConfig.serverId,
                serverSlug = serverConfig.slug,
                code = initOutcome.code,
                safeMessage = initOutcome.safeMessage,
                httpStatus = initOutcome.httpStatus,
                rpcErrorCode = initOutcome.rpcErrorCode,
                ssrfCode = initOutcome.ssrfCode,
            )
        }

        val initializedOutcome = transport.sendInitializedNotification(
            remainingBudgetMs = remainingMsUntil(deadlineNanos),
        )
        if (initializedOutcome is McpHttpTransport.NotificationOutcome.Failure) {
            removeServer(serverConfig.serverId)
            return DiscoveryOutcome.Failure(
                serverId = serverConfig.serverId,
                serverSlug = serverConfig.slug,
                code = initializedOutcome.code,
                safeMessage = initializedOutcome.safeMessage,
                httpStatus = initializedOutcome.httpStatus,
                ssrfCode = initializedOutcome.ssrfCode,
            )
        }

        val visibleByNamespaced = LinkedHashMap<String, McpProtocol.McpToolDescriptor>()
        val seenRawNames = HashSet<String>()
        val seenCursors = HashSet<String>()
        var hiddenToolCount = 0
        var nextCursor: String? = null
        var truncatedByPagination = false

        for (page in 0 until config.maxToolsListPages) {
            val budgetLeft = remainingMsUntil(deadlineNanos)
            if (budgetLeft <= 0L) {
                removeServer(serverConfig.serverId)
                return DiscoveryOutcome.Failure(
                    serverId = serverConfig.serverId,
                    serverSlug = serverConfig.slug,
                    code = McpHttpTransport.TransportErrorCode.TIMEOUT,
                    safeMessage = "MCP server discovery failed: request timed out.",
                )
            }

            val remainingToolSlots = config.maxToolsPerServer - (visibleByNamespaced.size + hiddenToolCount)
            if (remainingToolSlots <= 0) {
                truncatedByPagination = true
                break
            }

            val listOutcome = transport.listTools(
                cursor = nextCursor,
                remainingBudgetMs = budgetLeft,
            )
            val resultMap = when (listOutcome) {
                is McpHttpTransport.RpcOutcome.Success -> listOutcome.result
                is McpHttpTransport.RpcOutcome.Failure -> {
                    removeServer(serverConfig.serverId)
                    return DiscoveryOutcome.Failure(
                        serverId = serverConfig.serverId,
                        serverSlug = serverConfig.slug,
                        code = listOutcome.code,
                        safeMessage = listOutcome.safeMessage,
                        httpStatus = listOutcome.httpStatus,
                        rpcErrorCode = listOutcome.rpcErrorCode,
                        ssrfCode = listOutcome.ssrfCode,
                    )
                }
            }

            val parsedPage = McpProtocol.parseToolsListResult(
                resultMap = resultMap,
                serverSlug = serverConfig.slug,
                policy = serverConfig.accessPolicy(),
                maxTools = remainingToolSlots,
            ) ?: run {
                removeServer(serverConfig.serverId)
                return DiscoveryOutcome.Failure(
                    serverId = serverConfig.serverId,
                    serverSlug = serverConfig.slug,
                    code = McpHttpTransport.TransportErrorCode.INVALID_RESPONSE,
                    safeMessage = "MCP server returned a malformed tools/list response.",
                )
            }

            hiddenToolCount += parsedPage.hiddenToolCount
            for (descriptor in parsedPage.visibleTools) {
                if (!seenRawNames.add(descriptor.rawName)) continue
                if (!visibleByNamespaced.containsKey(descriptor.namespacedName)) {
                    visibleByNamespaced[descriptor.namespacedName] = descriptor
                }
            }

            val pageCursor = parsedPage.nextCursor
            if (pageCursor == null) {
                break
            }
            if (page == config.maxToolsListPages - 1 || !seenCursors.add(pageCursor)) {
                truncatedByPagination = true
                break
            }
            nextCursor = pageCursor
        }

        val visibleTools = visibleByNamespaced.values.toList()
        val registeredVisibleTools = synchronized(registryLock) {
            val claimedByOtherServers = HashSet<String>()
            for ((existingServerId, entry) in serversById) {
                if (existingServerId == serverConfig.serverId) continue
                for (descriptor in entry.visibleTools) {
                    claimedByOtherServers.add(descriptor.namespacedName)
                }
            }
            val nonCollidingTools = visibleTools.filter { it.namespacedName !in claimedByOtherServers }
            serversById[serverConfig.serverId] = ServerEntry(
                serverConfig = serverConfig,
                transport = transport,
                visibleTools = nonCollidingTools,
            )
            rebuildSnapshotLocked()
            nonCollidingTools
        }

        return DiscoveryOutcome.Success(
            serverId = serverConfig.serverId,
            serverSlug = serverConfig.slug,
            visibleTools = registeredVisibleTools,
            hiddenToolCount = hiddenToolCount,
            truncatedByPagination = truncatedByPagination,
            sessionId = transport.currentSessionId,
        )
    }

    /**
     * Discovers tools sequentially across multiple configured MCP servers while
     * sharing [remainingBudgetMs].
     */
    suspend fun discoverAllServers(
        serverConfigs: List<McpServerConfig>,
        remainingBudgetMs: Long = config.defaultDiscoveryBudgetMs,
    ): Map<String, DiscoveryOutcome> {
        val deadlineNanos = deadlineFromBudgetMs(remainingBudgetMs)
        val outcomes = LinkedHashMap<String, DiscoveryOutcome>(serverConfigs.size)
        for (server in serverConfigs) {
            outcomes[server.serverId] = discoverServerTools(
                serverConfig = server,
                remainingBudgetMs = remainingMsUntil(deadlineNanos),
            )
        }
        return outcomes
    }

    /**
     * Removes a registered server and all of its tools atomically.
     */
    fun removeServer(serverId: String) {
        synchronized(registryLock) {
            if (serversById.remove(serverId) != null) {
                rebuildSnapshotLocked()
            }
        }
    }

    /**
     * Clears all registered servers and tools atomically.
     */
    fun clear() {
        synchronized(registryLock) {
            serversById.clear()
            toolSnapshot = emptyMap()
        }
    }

    /**
     * Returns an immutable snapshot of all currently discovered server IDs
     * mapped to their discovered [McpServerConfig], including servers whose
     * discovery succeeded with zero visible tools (for example, an empty
     * server or one whose write tools are hidden by `allowWriteTools = false`).
     */
    fun getDiscoveredServerConfigs(): Map<String, McpServerConfig> =
        synchronized(registryLock) {
            val map = LinkedHashMap<String, McpServerConfig>(serversById.size)
            for ((serverId, entry) in serversById) {
                map[serverId] = entry.serverConfig
            }
            java.util.Collections.unmodifiableMap(map)
        }

    /**
     * Returns an immutable snapshot of all currently registered visible MCP
     * tool descriptors across all servers.
     */
    fun getRegisteredTools(): List<RegisteredTool> =
        toolSnapshot.values.map { bound ->
            RegisteredTool(
                serverId = bound.serverId,
                descriptor = bound.descriptor,
            )
        }

    /**
     * Looks up a currently registered MCP tool descriptor by its namespaced
     * name (`mcp__<slug>__<tool>`).
     */
    fun findTool(namespacedName: String): RegisteredTool? =
        toolSnapshot[namespacedName]?.let { bound ->
            RegisteredTool(
                serverId = bound.serverId,
                descriptor = bound.descriptor,
            )
        }

    /**
     * Helper to build a [ToolCallRequest] with the server's authoritative
     * fail-closed [McpToolClassifier.ToolRisk] classification.
     */
    fun createToolCallRequest(
        callId: String,
        namespacedToolName: String,
        argumentsJson: String = "{}",
    ): ToolCallRequest {
        val bound = toolSnapshot[namespacedToolName]
        return ToolCallRequest(
            callId = callId,
            toolName = namespacedToolName,
            argumentsJson = argumentsJson,
            risk = bound?.descriptor?.risk ?: McpToolClassifier.ToolRisk.MUTATING_OR_SENSITIVE,
        )
    }

    /**
     * Creates a reusable [ToolHandler] that dispatches any namespaced
     * `mcp__<slug>__<tool>` call to its owning server's `tools/call` endpoint,
     * re-verifies [McpToolClassifier.evaluateCall] as defense-in-depth,
     * forwards [ToolExecutionContext.remainingBudgetMs], sends best-effort
     * `notifications/cancelled` on [CancellationException], and ALWAYS sets
     * `taintsTurn = true` on every returned [ToolExecutionResult].
     */
    fun createToolHandler(
        maxOutputChars: Int = config.maxToolOutputChars,
    ): ToolHandler {
        require(maxOutputChars >= 1) { "maxOutputChars must be >= 1, got $maxOutputChars" }
        return ToolHandler { request, context ->
            executeToolCall(
                request = request,
                context = context,
                maxOutputChars = maxOutputChars,
            )
        }
    }

    /**
     * Builds a `Map<String, ToolHandler>` keyed by every currently registered
     * namespaced MCP tool name for direct wiring into [ToolOrchestrator].
     */
    fun createToolHandlerMap(
        maxOutputChars: Int = config.maxToolOutputChars,
    ): Map<String, ToolHandler> {
        val sharedHandler = createToolHandler(maxOutputChars = maxOutputChars)
        val snapshot = toolSnapshot
        val map = LinkedHashMap<String, ToolHandler>(snapshot.size)
        for (namespacedName in snapshot.keys) {
            map[namespacedName] = sharedHandler
        }
        return map
    }

    internal suspend fun executeToolCall(
        request: ToolCallRequest,
        context: ToolExecutionContext,
        maxOutputChars: Int = config.maxToolOutputChars,
    ): ToolExecutionResult {
        val bound = toolSnapshot[request.toolName]
            ?: return taintedErrorResult(
                request = request,
                message = "MCP tool is not registered or unavailable.",
            )

        // Defense-in-depth: re-evaluate server access policy and risk even if
        // invoked outside ToolOrchestrator or with a stale ToolCallRequest.
        val policyDecision = McpToolClassifier.evaluateCall(
            annotations = bound.descriptor.annotations,
            policy = bound.serverConfig.accessPolicy(),
            taintedByUntrustedData = context.taintedByUntrustedData,
        )
        if (policyDecision == McpToolClassifier.ExecutionDecision.DENY_HIDDEN_BY_POLICY) {
            return taintedErrorResult(
                request = request,
                message = "MCP tool execution denied by server access policy.",
            )
        }
        if (bound.descriptor.risk == McpToolClassifier.ToolRisk.MUTATING_OR_SENSITIVE &&
            request.risk != McpToolClassifier.ToolRisk.MUTATING_OR_SENSITIVE
        ) {
            return taintedErrorResult(
                request = request,
                message = "MCP tool execution denied: tool risk classification mismatch.",
            )
        }

        if (context.remainingBudgetMs <= 0L) {
            return taintedErrorResult(
                request = request,
                message = "MCP tool execution failed: request timed out.",
            )
        }

        val requestId = bound.transport.allocateRequestId()
        val rpcOutcome = try {
            bound.transport.callTool(
                rawToolName = bound.descriptor.rawName,
                argumentsJson = request.argumentsJson,
                requestId = requestId,
                remainingBudgetMs = context.remainingBudgetMs,
            )
        } catch (ce: CancellationException) {
            withContext(NonCancellable) {
                bound.transport.sendCancelledNotification(
                    requestId = requestId,
                    reason = "Tool execution cancelled",
                    timeoutMs = config.cancelNotificationTimeoutMs,
                )
            }
            throw ce
        }

        return when (rpcOutcome) {
            is McpHttpTransport.RpcOutcome.Failure -> {
                val content = if (rpcOutcome.code == McpHttpTransport.TransportErrorCode.JSON_RPC_ERROR) {
                    UntrustedContentEnvelope.wrap(
                        source = "mcp:${bound.descriptor.serverSlug}:${bound.descriptor.rawName}:error",
                        rawContent = rpcOutcome.safeMessage,
                        maxChars = maxOutputChars,
                        nonce = context.turnNonce,
                    )
                } else {
                    rpcOutcome.safeMessage
                }
                taintedErrorResult(
                    request = request,
                    message = content,
                )
            }

            is McpHttpTransport.RpcOutcome.Success -> {
                val parsed = McpProtocol.parseToolCallResult(
                    resultMap = rpcOutcome.result,
                    source = "mcp:${bound.descriptor.serverSlug}:${bound.descriptor.rawName}",
                    maxOutputChars = maxOutputChars,
                    nonce = context.turnNonce,
                )
                parsed.toToolExecutionResult(
                    callId = request.callId,
                    toolName = request.toolName,
                )
            }
        }
    }

    private fun createTransport(serverConfig: McpServerConfig): McpHttpTransport {
        val customFactory = transportFactory
        if (customFactory != null) {
            return customFactory.create(serverConfig)
        }
        return McpHttpTransport(
            serverConfig = serverConfig,
            config = config.transportConfig,
            httpClient = httpClient,
            dnsResolver = dnsResolver,
            connectionOpener = connectionOpener,
            ioDispatcher = ioDispatcher,
            extraBlockedLocalPortsProvider = blockedLocalPortsProvider,
        )
    }

    private fun rebuildSnapshotLocked() {
        val next = LinkedHashMap<String, BoundTool>()
        for ((serverId, entry) in serversById) {
            for (descriptor in entry.visibleTools) {
                // First-registered server wins on cross-server collision so a
                // second server cannot hijack an existing namespaced tool name.
                if (!next.containsKey(descriptor.namespacedName)) {
                    next[descriptor.namespacedName] = BoundTool(
                        serverId = serverId,
                        serverConfig = entry.serverConfig,
                        transport = entry.transport,
                        descriptor = descriptor,
                    )
                }
            }
        }
        toolSnapshot = java.util.Collections.unmodifiableMap(next)
    }

    private fun deadlineFromBudgetMs(remainingBudgetMs: Long): Long {
        val boundedMs = remainingBudgetMs.coerceIn(0L, Long.MAX_VALUE / NANOS_PER_MS)
        return clockNanos() + boundedMs * NANOS_PER_MS
    }

    private fun remainingMsUntil(deadlineNanos: Long): Long {
        val diff = deadlineNanos - clockNanos()
        if (diff <= 0L) return 0L
        return (diff + NANOS_PER_MS - 1L) / NANOS_PER_MS
    }

    private fun taintedErrorResult(
        request: ToolCallRequest,
        message: String,
    ): ToolExecutionResult = ToolExecutionResult(
        callId = request.callId,
        toolName = request.toolName,
        content = message,
        isError = true,
        taintsTurn = true,
        citations = emptyList(),
    )
}
