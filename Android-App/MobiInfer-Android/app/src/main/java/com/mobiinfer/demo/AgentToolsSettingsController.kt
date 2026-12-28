package com.mobiinfer.demo

import android.content.SharedPreferences
import android.content.res.ColorStateList
import android.text.method.PasswordTransformationMethod
import android.view.Gravity
import android.view.LayoutInflater
import android.view.View
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.isVisible
import androidx.lifecycle.lifecycleScope
import com.google.android.material.button.MaterialButton
import com.google.android.material.color.MaterialColors
import com.google.android.material.materialswitch.MaterialSwitch
import com.mobiinfer.demo.tools.AgentToolsConfig
import com.mobiinfer.demo.tools.AgentToolsPrefsStore
import com.mobiinfer.demo.tools.AgentToolsRuntime
import com.mobiinfer.demo.tools.CustomJsonHttpMethod
import com.mobiinfer.demo.tools.LinuxShellTool
import com.mobiinfer.demo.tools.McpClientManager
import com.mobiinfer.demo.tools.McpProtocol
import com.mobiinfer.demo.tools.McpToolClassifier
import com.mobiinfer.demo.tools.StoredMcpServer
import com.mobiinfer.demo.tools.WebSearchProviderConfig
import com.mobiinfer.demo.tools.WebSearchProviderType
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import java.util.UUID

/** Return a complete form to bind, or null to keep the current unsaved edits. */
internal class WebSearchSettingsSelection {
    private var saved: WebSearchProviderConfig? = null
    var provider = WebSearchProviderType.PARALLEL
        private set
    var method = CustomJsonHttpMethod.GET

    fun refresh(active: WebSearchProviderConfig, afterSave: Boolean = false): WebSearchProviderConfig? {
        if (!afterSave && saved == active) return null
        saved = active
        return bind(active)
    }

    fun select(preferences: SharedPreferences, next: WebSearchProviderType): WebSearchProviderConfig? {
        if (next == provider) return null
        val settings = AgentToolsPrefsStore.loadWebSearchSettings(preferences, next)
        if (!next.supportsApiKey && !next.defaultEndpointUrl.isNullOrEmpty()) {
            // Built-in keyless providers take effect immediately. All others
            // remain in the form until the user explicitly saves.
            AgentToolsPrefsStore.updateWebSearchSettings(preferences, next, settings.endpointUrl, "")
            saved = settings
        }
        return bind(settings)
    }

    private fun bind(settings: WebSearchProviderConfig): WebSearchProviderConfig {
        provider = settings.type
        method = settings.customHttpMethod
        return settings
    }
}

/**
 * UI and lifecycle controller for the opt-in Agent Tools (Web Fetch, Web Search,
 * and Streamable HTTP MCP Servers) settings section inside [ModelManagerActivity].
 *
 * Security & Android invariants:
 * - All toggles default OFF (`AgentToolsPrefsStore`).
 * - API keys and MCP bearer tokens are never logged, never shown in toasts, and
 *   stored strictly in app-private `MODE_PRIVATE` SharedPreferences.
 * - Uses a plain `LinearLayout` for the bounded MCP server list (never a
 *   `wrap_content` `RecyclerView` inside `ScrollView`).
 * - Uses [runCatchingNonCancellation] inside all suspend/coroutine blocks and
 *   cancels in-flight MCP discovery jobs in [dismissDialogs] / `onDestroy`.
 */
internal class AgentToolsSettingsController(
    private val activity: AppCompatActivity,
    private val engine: LlamaEngine,
) {
    private var currentConfig: AgentToolsConfig = AgentToolsConfig()
    private val search = WebSearchSettingsSelection()
    private var updatingSwitches: Boolean = false

    private var activeDialog: AlertDialog? = null
    private val discoveryJobs = HashMap<String, Job>()
    private val lastDiscoveryOutcomes = HashMap<String, McpClientManager.DiscoveryOutcome>()

    fun setup() {
        val header = activity.findViewById<View>(R.id.settings_agent_tools)
        val panel = activity.findViewById<View>(R.id.settings_agent_tools_panel)
        val arrow = activity.findViewById<View>(R.id.settings_agent_tools_arrow)
        header.setOnClickListener {
            panel.isVisible = !panel.isVisible
            arrow.rotation = if (panel.isVisible) 180f else 0f
            if (panel.isVisible) {
                refresh()
            }
        }

        val webFetchSwitch = activity.findViewById<MaterialSwitch>(R.id.switch_agent_web_fetch)
        webFetchSwitch.setOnCheckedChangeListener { _, enabled ->
            if (updatingSwitches) return@setOnCheckedChangeListener
            AgentToolsPrefsStore.setWebFetchEnabled(activity.applicationContext, enabled)
            refresh()
        }

        val webSearchSwitch = activity.findViewById<MaterialSwitch>(R.id.switch_agent_web_search)
        webSearchSwitch.setOnCheckedChangeListener { _, enabled ->
            if (updatingSwitches) return@setOnCheckedChangeListener
            AgentToolsPrefsStore.setWebSearchEnabled(activity.applicationContext, enabled)
            refresh()
        }

        activity.findViewById<MaterialButton>(R.id.btn_agent_search_provider).setOnClickListener {
            showSearchProviderPicker()
        }
        activity.findViewById<MaterialButton>(R.id.btn_agent_search_custom_method).setOnClickListener {
            search.method = if (search.method == CustomJsonHttpMethod.GET) {
                CustomJsonHttpMethod.POST
            } else {
                CustomJsonHttpMethod.GET
            }
            renderSearchProviderControls()
        }
        activity.findViewById<MaterialButton>(R.id.btn_agent_search_save).setOnClickListener {
            saveWebSearchSettings()
        }
        activity.findViewById<MaterialButton>(R.id.btn_agent_mcp_add).setOnClickListener {
            if (currentConfig.mcpServers.size >= AgentToolsPrefsStore.MAX_MCP_SERVERS) {
                Toast.makeText(
                    activity,
                    activity.getString(R.string.agent_tools_mcp_limit_reached, AgentToolsPrefsStore.MAX_MCP_SERVERS),
                    Toast.LENGTH_SHORT,
                ).show()
            } else {
                showMcpServerDialog(existing = null)
            }
        }

        refresh()
    }

    fun refresh(afterSearchSave: Boolean = false) {
        if (activity.isDestroyed || activity.isFinishing) return
        currentConfig = AgentToolsPrefsStore.load(activity.applicationContext)

        renderHeaderSummary()

        updatingSwitches = true
        activity.findViewById<MaterialSwitch>(R.id.switch_agent_web_fetch).isChecked =
            currentConfig.webFetchEnabled
        activity.findViewById<MaterialSwitch>(R.id.switch_agent_web_search).isChecked =
            currentConfig.webSearchEnabled
        updatingSwitches = false

        val searchConfigGroup = activity.findViewById<View>(R.id.layout_agent_web_search_config)
        searchConfigGroup.isVisible = currentConfig.webSearchEnabled
        search.refresh(currentConfig.toWebSearchProviderConfig(), afterSearchSave)?.let(::bindSearchFields)

        renderMcpServersList()
    }

    fun dismissDialogs() {
        for (job in discoveryJobs.values) {
            job.cancel()
        }
        discoveryJobs.clear()
        activeDialog?.dismiss()
        activeDialog = null
    }

    private fun renderHeaderSummary() {
        val activeCount = currentConfig.enabledFeatureCount + if (LinuxShellTool.active(activity) != null) 1 else 0
        val dot = activity.findViewById<View>(R.id.settings_agent_tools_dot)
        val dotColor = if (activeCount > 0) {
            activity.getColor(R.color.welcome_chipset_supported)
        } else {
            activity.getColor(R.color.settings_dot_inactive)
        }
        ViewCompat.setBackgroundTintList(dot, ColorStateList.valueOf(dotColor))

        activity.findViewById<TextView>(R.id.settings_agent_tools_state).apply {
            text = if (activeCount > 0) {
                activity.getString(R.string.agent_tools_state_active, activeCount)
            } else {
                activity.getString(R.string.agent_tools_state_off)
            }
            val color = if (activeCount > 0) {
                activity.getColor(R.color.welcome_chipset_supported)
            } else {
                MaterialColors.getColor(this, com.google.android.material.R.attr.colorOnSurfaceVariant)
            }
            setTextColor(color)
        }
    }

    private fun bindSearchFields(settings: WebSearchProviderConfig) {
        // Replace both fields even when one still has focus. A focused value
        // belongs to the old provider and must never be saved under the new one.
        activity.findViewById<EditText>(R.id.et_agent_search_endpoint).setText(settings.endpointUrl)
        activity.findViewById<EditText>(R.id.et_agent_search_api_key).apply {
            transformationMethod = PasswordTransformationMethod.getInstance()
            setText(settings.apiKey.orEmpty())
        }
        activity.findViewById<TextView>(R.id.tv_agent_search_error).isVisible = false
        renderSearchProviderControls()
    }

    private fun renderSearchProviderControls() {
        activity.findViewById<MaterialButton>(R.id.btn_agent_search_provider).text =
            providerLabel(search.provider)
        val isCustom = search.provider == WebSearchProviderType.CUSTOM_JSON
        activity.findViewById<View>(R.id.row_agent_search_custom_method).isVisible = isCustom
        activity.findViewById<MaterialButton>(R.id.btn_agent_search_custom_method).text =
            search.method.wireMethod
        activity.findViewById<View>(R.id.layout_agent_search_api_key).isVisible =
            search.provider.supportsApiKey
    }

    private fun providerLabel(type: WebSearchProviderType): String = when (type) {
        WebSearchProviderType.EXA -> activity.getString(R.string.agent_tools_search_provider_exa)
        WebSearchProviderType.PARALLEL -> activity.getString(R.string.agent_tools_search_provider_parallel)
        WebSearchProviderType.TINYFISH -> activity.getString(R.string.agent_tools_search_provider_tinyfish)
        WebSearchProviderType.DEEPSEEK -> activity.getString(R.string.agent_tools_search_provider_deepseek)
        WebSearchProviderType.BRAVE -> activity.getString(R.string.agent_tools_search_provider_brave)
        WebSearchProviderType.TAVILY -> activity.getString(R.string.agent_tools_search_provider_tavily)
        WebSearchProviderType.KEENABLE -> activity.getString(R.string.agent_tools_search_provider_keenable)
        WebSearchProviderType.SEARXNG -> activity.getString(R.string.agent_tools_search_provider_searxng)
        WebSearchProviderType.CUSTOM_JSON -> activity.getString(R.string.agent_tools_search_provider_custom)
    }

    private fun showSearchProviderPicker() {
        if (activity.isDestroyed || activity.isFinishing) return
        val providers = WebSearchProviderType.entries
        val labels = providers.map(::providerLabel).toTypedArray()
        val checkedIndex = providers.indexOf(search.provider).coerceAtLeast(0)

        activeDialog?.dismiss()
        val dialog = AlertDialog.Builder(activity)
            .setTitle(R.string.agent_tools_search_provider_label)
            .setSingleChoiceItems(labels, checkedIndex) { d, which ->
                d.dismiss()
                val preferences = AgentToolsPrefsStore.prefs(activity.applicationContext)
                search.select(preferences, providers[which])?.let { settings ->
                    bindSearchFields(settings)
                    currentConfig = AgentToolsPrefsStore.load(preferences)
                }
            }
            .setNegativeButton(R.string.cancel, null)
            .create()
        dialog.setOnDismissListener { if (activeDialog === dialog) activeDialog = null }
        activeDialog = dialog
        dialog.show()
    }

    private fun saveWebSearchSettings() {
        val endpoint = activity.findViewById<EditText>(R.id.et_agent_search_endpoint)
            .text?.toString().orEmpty().trim()
        val apiKey = if (search.provider.supportsApiKey) {
            activity.findViewById<EditText>(R.id.et_agent_search_api_key).text?.toString().orEmpty().trim()
        } else {
            ""
        }
        val errorView = activity.findViewById<TextView>(R.id.tv_agent_search_error)

        when (val validation = AgentToolsPrefsStore.validateSearchEndpointUrl(endpoint)) {
            is AgentToolsPrefsStore.UrlValidationResult.Invalid -> {
                errorView.text = urlValidationErrorMessage(validation.error)
                errorView.isVisible = true
                return
            }
            is AgentToolsPrefsStore.UrlValidationResult.Valid -> Unit
        }

        if (search.provider.requiresApiKey && apiKey.isEmpty()) {
            errorView.setText(R.string.agent_tools_search_key_required)
            errorView.isVisible = true
            return
        }

        errorView.isVisible = false
        AgentToolsPrefsStore.updateWebSearchSettings(
            context = activity.applicationContext,
            provider = search.provider,
            endpoint = endpoint,
            apiKey = apiKey,
            customMethod = search.method,
        )
        refresh(afterSearchSave = true)
        Toast.makeText(activity, R.string.agent_tools_search_saved, Toast.LENGTH_SHORT).show()
    }

    private fun renderMcpServersList() {
        val listContainer = activity.findViewById<LinearLayout>(R.id.layout_agent_mcp_servers_list)
        val emptyView = activity.findViewById<View>(R.id.tv_agent_mcp_empty)
        listContainer.removeAllViews()

        val servers = currentConfig.mcpServers
        emptyView.isVisible = servers.isEmpty()
        if (servers.isEmpty()) return

        val inflater = LayoutInflater.from(activity)
        for (server in servers) {
            val row = inflater.inflate(R.layout.item_mcp_server, listContainer, false)
            bindMcpServerRow(row, server)
            listContainer.addView(row)
        }
    }

    private fun bindMcpServerRow(row: View, server: StoredMcpServer) {
        row.findViewById<TextView>(R.id.tv_mcp_server_name).text = server.name
        row.findViewById<TextView>(R.id.tv_mcp_server_url).text = server.redactedUrl()

        val flags = ArrayList<String>(2)
        if (server.allowLoopback) flags.add(activity.getString(R.string.agent_tools_mcp_loopback_tag))
        if (server.allowWriteTools) flags.add(activity.getString(R.string.agent_tools_mcp_write_tag))
        row.findViewById<TextView>(R.id.tv_mcp_server_flags).apply {
            isVisible = flags.isNotEmpty()
            if (isVisible) text = flags.joinToString(" · ")
        }

        val enabledSwitch = row.findViewById<MaterialSwitch>(R.id.switch_mcp_server_enabled)
        enabledSwitch.contentDescription = server.name
        enabledSwitch.isChecked = server.enabled
        enabledSwitch.setOnCheckedChangeListener { _, checked ->
            val updated = currentConfig.mcpServers.map {
                if (it.id == server.id) it.copy(enabled = checked) else it
            }
            AgentToolsPrefsStore.saveMcpServers(activity.applicationContext, updated)
            if (!checked) {
                discoveryJobs.remove(server.id)?.cancel()
                lastDiscoveryOutcomes.remove(server.id)
                AgentToolsRuntime.mcpClientManager.removeServer(server.id)
            }
            refresh()
        }

        val discoverBtn = row.findViewById<MaterialButton>(R.id.btn_mcp_discover)
        val isDiscovering = discoveryJobs[server.id]?.isActive == true
        discoverBtn.isEnabled = !isDiscovering
        discoverBtn.setOnClickListener { runMcpDiscovery(server) }

        row.findViewById<MaterialButton>(R.id.btn_mcp_edit).setOnClickListener {
            showMcpServerDialog(existing = server)
        }
        row.findViewById<MaterialButton>(R.id.btn_mcp_remove).setOnClickListener {
            discoveryJobs.remove(server.id)?.cancel()
            lastDiscoveryOutcomes.remove(server.id)
            AgentToolsRuntime.mcpClientManager.removeServer(server.id)
            val remaining = currentConfig.mcpServers.filterNot { it.id == server.id }
            AgentToolsPrefsStore.saveMcpServers(activity.applicationContext, remaining)
            refresh()
            Toast.makeText(activity, R.string.agent_tools_mcp_removed, Toast.LENGTH_SHORT).show()
        }

        renderDiscoveryArea(row, server, isDiscovering)
    }

    private fun renderDiscoveryArea(row: View, server: StoredMcpServer, isDiscovering: Boolean) {
        val statusView = row.findViewById<TextView>(R.id.tv_mcp_discovery_status)
        val toolsContainer = row.findViewById<LinearLayout>(R.id.layout_mcp_discovered_tools)
        toolsContainer.removeAllViews()

        if (isDiscovering) {
            statusView.isVisible = true
            statusView.setText(R.string.agent_tools_mcp_discovering)
            statusView.setTextColor(activity.getColor(R.color.settings_text_secondary))
            toolsContainer.isVisible = false
            return
        }

        val outcome = lastDiscoveryOutcomes[server.id]
        if (outcome != null) {
            when (outcome) {
                is McpClientManager.DiscoveryOutcome.Failure -> {
                    statusView.isVisible = true
                    statusView.text = activity.getString(
                        R.string.agent_tools_mcp_discover_failed,
                        outcome.safeMessage,
                    )
                    statusView.setTextColor(
                        MaterialColors.getColor(statusView, com.google.android.material.R.attr.colorError)
                    )
                    toolsContainer.isVisible = false
                }
                is McpClientManager.DiscoveryOutcome.Success -> {
                    statusView.isVisible = true
                    statusView.text = when {
                        outcome.visibleTools.isEmpty() && outcome.hiddenToolCount == 0 ->
                            activity.getString(R.string.agent_tools_mcp_discovered_empty)
                        outcome.hiddenToolCount > 0 ->
                            activity.getString(
                                R.string.agent_tools_mcp_discovered_with_hidden,
                                outcome.visibleTools.size,
                                outcome.hiddenToolCount,
                            )
                        else ->
                            activity.getString(
                                R.string.agent_tools_mcp_discovered_summary,
                                outcome.visibleTools.size,
                            )
                    }
                    statusView.setTextColor(activity.getColor(R.color.welcome_chipset_supported))
                    populateDiscoveredToolBadges(toolsContainer, outcome.visibleTools)
                }
            }
            return
        }

        // If tools were already discovered in this process session, show them right away.
        val cached = AgentToolsRuntime.mcpClientManager.getRegisteredTools()
            .filter { it.serverId == server.id }
            .map { it.descriptor }
        if (cached.isNotEmpty()) {
            statusView.isVisible = true
            statusView.text = activity.getString(R.string.agent_tools_mcp_discovered_summary, cached.size)
            statusView.setTextColor(activity.getColor(R.color.welcome_chipset_supported))
            populateDiscoveredToolBadges(toolsContainer, cached)
        } else {
            statusView.isVisible = false
            toolsContainer.isVisible = false
        }
    }

    private fun populateDiscoveredToolBadges(
        container: LinearLayout,
        tools: List<McpProtocol.McpToolDescriptor>,
    ) {
        container.removeAllViews()
        container.isVisible = tools.isNotEmpty()
        if (tools.isEmpty()) return

        val density = activity.resources.displayMetrics.density
        val padH = (6 * density).toInt()
        val padV = (2 * density).toInt()
        val rowPadV = (3 * density).toInt()
        val gap = (8 * density).toInt()

        for (descriptor in tools.take(24)) {
            val itemRow = LinearLayout(activity).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(0, rowPadV, 0, rowPadV)
            }
            val isReadOnly = descriptor.risk == McpToolClassifier.ToolRisk.READ_ONLY
            val badge = TextView(activity).apply {
                setText(
                    if (isReadOnly) R.string.agent_tools_badge_read_only
                    else R.string.agent_tools_badge_mutating
                )
                textSize = 10f
                setPadding(padH, padV, padH, padV)
                setTextColor(
                    activity.getColor(
                        if (isReadOnly) R.color.monitor_badge_ok_text else R.color.monitor_badge_warn_text
                    )
                )
                setBackgroundResource(R.drawable.bg_monitor_status_pill)
                ViewCompat.setBackgroundTintList(
                    this,
                    ColorStateList.valueOf(
                        activity.getColor(
                            if (isReadOnly) R.color.monitor_badge_ok_bg else R.color.monitor_badge_warn_bg
                        )
                    ),
                )
            }
            val nameView = TextView(activity).apply {
                text = descriptor.rawName
                textSize = 12f
                setTextColor(activity.getColor(R.color.settings_text_primary))
                layoutParams = LinearLayout.LayoutParams(
                    0,
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    1f,
                ).apply { marginStart = gap }
            }
            itemRow.addView(badge)
            itemRow.addView(nameView)
            container.addView(itemRow)
        }
    }

    private fun runMcpDiscovery(server: StoredMcpServer) {
        discoveryJobs.remove(server.id)?.cancel()
        val blockedPorts = resolveBlockedLocalPorts()
        val serverConfig = server.toMcpServerConfig(extraBlockedLocalPorts = blockedPorts)

        val job = activity.lifecycleScope.launch {
            val selfJob = coroutineContext[Job]
            try {
                val attempt = runCatchingNonCancellation {
                    AgentToolsRuntime.mcpClientManager.discoverServerTools(serverConfig)
                }
                val err = attempt.exceptionOrNull()
                if (err is Error) throw err
                val outcome = attempt.getOrElse {
                    McpClientManager.DiscoveryOutcome.Failure(
                        serverId = server.id,
                        serverSlug = server.slug(),
                        code = com.mobiinfer.demo.tools.McpHttpTransport.TransportErrorCode.NETWORK_ERROR,
                        safeMessage = "Unexpected discovery error.",
                    )
                }
                // Re-verify persisted server config before committing UI outcome so a
                // concurrent disable/edit-save cannot be resurrected by an in-flight call.
                val latest = AgentToolsPrefsStore.load(activity.applicationContext)
                    .mcpServers
                    .firstOrNull { it.id == server.id }
                if (latest == null || !latest.enabled || latest.allowWriteTools != server.allowWriteTools || latest.url != server.url) {
                    AgentToolsRuntime.mcpClientManager.removeServer(server.id)
                    lastDiscoveryOutcomes.remove(server.id)
                } else {
                    lastDiscoveryOutcomes[server.id] = outcome
                }
            } catch (ce: CancellationException) {
                throw ce
            } finally {
                if (discoveryJobs[server.id] === selfJob) {
                    discoveryJobs.remove(server.id)
                }
                if (!activity.isDestroyed && !activity.isFinishing) {
                    renderMcpServersList()
                }
            }
        }
        discoveryJobs[server.id] = job
        renderMcpServersList()
    }

    private fun showMcpServerDialog(existing: StoredMcpServer?) {
        if (activity.isDestroyed || activity.isFinishing) return
        val content = LayoutInflater.from(activity).inflate(R.layout.dialog_mcp_server, null)
        val nameField = content.findViewById<EditText>(R.id.et_mcp_dialog_name)
        val urlField = content.findViewById<EditText>(R.id.et_mcp_dialog_url)
        val bearerField = content.findViewById<EditText>(R.id.et_mcp_dialog_bearer)
        val loopbackSwitch = content.findViewById<MaterialSwitch>(R.id.switch_mcp_dialog_loopback)
        val writeSwitch = content.findViewById<MaterialSwitch>(R.id.switch_mcp_dialog_write)
        val errorView = content.findViewById<TextView>(R.id.tv_mcp_dialog_error)

        if (existing != null) {
            nameField.setText(existing.name)
            urlField.setText(existing.url)
            bearerField.setText(existing.bearerToken)
            loopbackSwitch.isChecked = existing.allowLoopback
            writeSwitch.isChecked = existing.allowWriteTools
        }

        activeDialog?.dismiss()
        val dialog = AlertDialog.Builder(activity)
            .setTitle(
                if (existing == null) R.string.agent_tools_mcp_dialog_add_title
                else R.string.agent_tools_mcp_dialog_edit_title
            )
            .setView(content)
            .setPositiveButton(R.string.agent_tools_mcp_save, null)
            .setNegativeButton(R.string.cancel, null)
            .create()

        dialog.setOnShowListener {
            dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                val name = nameField.text?.toString().orEmpty().trim()
                val url = urlField.text?.toString().orEmpty().trim()
                val bearer = bearerField.text?.toString().orEmpty().trim()
                val allowLoopback = loopbackSwitch.isChecked
                val allowWrite = writeSwitch.isChecked

                if (name.isEmpty()) {
                    errorView.setText(R.string.agent_tools_mcp_name_required)
                    errorView.isVisible = true
                    return@setOnClickListener
                }
                when (
                    val validation = AgentToolsPrefsStore.validateMcpServerUrl(
                        rawUrl = url,
                        allowLoopback = allowLoopback,
                        extraBlockedLocalPorts = resolveBlockedLocalPorts(),
                    )
                ) {
                    is AgentToolsPrefsStore.UrlValidationResult.Invalid -> {
                        errorView.text = urlValidationErrorMessage(validation.error)
                        errorView.isVisible = true
                        return@setOnClickListener
                    }
                    is AgentToolsPrefsStore.UrlValidationResult.Valid -> Unit
                }

                errorView.isVisible = false
                val updatedEntry = StoredMcpServer(
                    id = existing?.id ?: "mcp_${UUID.randomUUID().toString().take(8)}",
                    name = name,
                    url = url,
                    enabled = existing?.enabled ?: true,
                    allowLoopback = allowLoopback,
                    allowWriteTools = allowWrite,
                    bearerToken = bearer,
                    customHeaders = existing?.customHeaders ?: emptyMap(),
                )
                val nextList = if (existing == null) {
                    currentConfig.mcpServers + updatedEntry
                } else {
                    currentConfig.mcpServers.map { if (it.id == existing.id) updatedEntry else it }
                }
                AgentToolsPrefsStore.saveMcpServers(activity.applicationContext, nextList)
                // Cancel any in-flight discovery and clear stale cached tools so policy
                // tightening (e.g. allowWriteTools=false or URL change) fails closed.
                discoveryJobs.remove(updatedEntry.id)?.cancel()
                lastDiscoveryOutcomes.remove(updatedEntry.id)
                AgentToolsRuntime.mcpClientManager.removeServer(updatedEntry.id)
                dialog.dismiss()
                refresh()
            }
        }
        dialog.setOnDismissListener { if (activeDialog === dialog) activeDialog = null }
        activeDialog = dialog
        dialog.show()
    }

    private fun resolveBlockedLocalPorts(): Set<Int> {
        val ports = LinkedHashSet<Int>(4)
        ports.addAll(engine.activeLocalServerPorts())
        val imgInfo = ImageLocalApiController.runningInfoFlow.value
        if (imgInfo.running && imgInfo.port in 1..65_535) {
            ports.add(imgInfo.port)
        }
        return ports
    }

    private fun urlValidationErrorMessage(error: AgentToolsPrefsStore.UrlValidationError): String =
        activity.getString(
            when (error) {
                AgentToolsPrefsStore.UrlValidationError.EMPTY -> R.string.agent_tools_url_err_empty
                AgentToolsPrefsStore.UrlValidationError.MALFORMED -> R.string.agent_tools_url_err_malformed
                AgentToolsPrefsStore.UrlValidationError.EMBEDDED_CREDENTIALS -> R.string.agent_tools_url_err_credentials
                AgentToolsPrefsStore.UrlValidationError.HTTPS_REQUIRED -> R.string.agent_tools_url_err_https_required
                AgentToolsPrefsStore.UrlValidationError.LOOPBACK_REQUIRED -> R.string.agent_tools_url_err_loopback_required
                AgentToolsPrefsStore.UrlValidationError.LOOPBACK_NOT_ALLOWED -> R.string.agent_tools_url_err_loopback_not_allowed
                AgentToolsPrefsStore.UrlValidationError.BLOCKED_LOCAL_PORT -> R.string.agent_tools_url_err_blocked_port
                AgentToolsPrefsStore.UrlValidationError.UNSAFE_PORT -> R.string.agent_tools_url_err_unsafe_port
            }
        )
}
