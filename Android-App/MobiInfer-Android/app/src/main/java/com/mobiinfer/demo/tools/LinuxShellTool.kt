package com.mobiinfer.demo.tools

import android.content.Context
import android.os.Build
import com.mobiinfer.demo.LinuxShellCommand
import com.mobiinfer.demo.LinuxShellRuntime
import com.mobiinfer.demo.LocalServerChatClient

/** One instance per grant. Only the in-app chat coordinator supplies this capability. */
class LinuxShellTool internal constructor(
    val automatic: Boolean,
    private val runCommand: suspend LinuxShellTool.(String, Long) -> LinuxShellCommand.Result?,
) : ToolHandler {
    companion object {
        const val NAME = "linux_shell"

        fun active(context: Context): LinuxShellTool? =
            if (Build.VERSION.SDK_INT >= 26) LinuxShellRuntime.agentTool(context.applicationContext) else null

        /** Show the exact decoded command for approval. Never run a truncated or redacted preview. */
        internal fun command(argumentsJson: String): String? {
            val args = try {
                LocalServerChatClient.MinimalJson.parse(argumentsJson) as? Map<*, *>
            } catch (_: IllegalArgumentException) {
                null
            } ?: return null
            if (args.size != 1) return null
            val command = args["command"] as? String ?: return null
            if (!LinuxShellCommand.isValid(command)) return null
            if (command.any { it.isISOControl() && it != '\n' && it != '\t' }) return null
            if (command.any { it.category == CharCategory.FORMAT }) return null
            if (command.toByteArray().toString(Charsets.UTF_8) != command) return null
            return command
        }
    }

    /**
     * An explicit grant covers this local tool only, and only while the turn is
     * free of untrusted external web/peer taint. Once untrusted external data
     * taints the turn, interactive user confirmation is always required even
     * when [automatic] is enabled.
     */
    internal fun consent(delegate: ToolConsentPrompter): ToolConsentPrompter =
        object : ToolConsentPrompter {
            override suspend fun requestConsent(
                request: ToolCallRequest,
                reason: String,
            ): ConsentDecision = requestConsent(
                request = request,
                reason = reason,
                taintedByUntrustedData = reason.contains(
                    ToolOrchestrator.UNTRUSTED_DATA_CONSENT_REASON,
                    ignoreCase = true,
                ),
            )

            override suspend fun requestConsent(
                request: ToolCallRequest,
                reason: String,
                taintedByUntrustedData: Boolean,
            ): ConsentDecision = when {
                request.toolName != NAME ->
                    delegate.requestConsent(request, reason, taintedByUntrustedData)
                command(request.argumentsJson) == null -> ConsentDecision.DENY
                taintedByUntrustedData ->
                    delegate.requestConsent(request, reason, taintedByUntrustedData)
                automatic -> ConsentDecision.ALLOW_ONCE
                else -> delegate.requestConsent(request, reason, taintedByUntrustedData)
            }
        }

    override suspend fun execute(request: ToolCallRequest, context: ToolExecutionContext): ToolExecutionResult {
        fun error(message: String) = ToolExecutionResult(request.callId, NAME, message, isError = true)
        if (request.toolName != NAME || request.risk != McpToolClassifier.ToolRisk.MUTATING_OR_SENSITIVE) {
            return error("Tool call denied: invalid terminal request.")
        }
        val command = command(request.argumentsJson) ?: return error("Invalid Linux command.")
        val result = runCommand.invoke(this, command, context.remainingBudgetMs)
            ?: return error("Terminal busy or access revoked. Wait for the user before retrying.")
        val output = UntrustedContentEnvelope.wrapDetailed(
            source = NAME,
            rawContent = result.output.text,
            maxChars = 4000,
            nonce = context.turnNonce,
        )
        val status = result.exitCode?.let { "exit_code=$it" } ?: "timed out"
        val truncated = result.output.truncated || output.wasTruncated
        return ToolExecutionResult(
            callId = request.callId,
            toolName = NAME,
            content = "$status truncated=$truncated\n${output.wrapped}",
            isError = result.exitCode != 0,
            taintsTurn = true,
            taintsTurnWithLocalData = true,
            shellStatus = ToolExecutionResult.ShellStatus(result.exitCode),
        )
    }
}
