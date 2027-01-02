package com.mobiinfer.demo

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.PowerManager
import android.provider.Settings
import android.util.Log
import android.widget.Toast
import androidx.annotation.StringRes
import androidx.core.content.ContextCompat

/**
 * Checks whether MobiInfer is exempted from Android battery optimization (Doze /
 * App Standby) and opens the system battery-optimization settings safely without
 * declaring the restricted `REQUEST_IGNORE_BATTERY_OPTIMIZATIONS` permission.
 */
internal object BatteryOptimizationHelper {

    private const val TAG = "BatteryOptHelper"

    internal const val ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS =
        Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS
    internal const val ACTION_APPLICATION_DETAILS_SETTINGS =
        Settings.ACTION_APPLICATION_DETAILS_SETTINGS

    internal data class IntentSpec(
        val action: String,
        val dataUri: String? = null,
        val needsNewTaskFlag: Boolean = false,
    )

    internal enum class OpenOutcome {
        OPENED_BATTERY_SETTINGS,
        OPENED_APP_DETAILS,
        UNAVAILABLE,
    }

    /**
     * Pure-Kotlin helper checking API-level gating and exception safety around
     * [PowerManager.isIgnoringBatteryOptimizations].
     */
    internal fun isIgnoringBatteryOptimizations(
        sdkInt: Int,
        queryIgnoring: () -> Boolean,
    ): Boolean {
        if (sdkInt < Build.VERSION_CODES.M) return true
        return runCatchingNonCancellation(queryIgnoring).getOrDefault(false)
    }

    /**
     * Returns `true` if this package is currently exempted from battery
     * optimizations (or on API < 23 where Doze restrictions do not exist).
     * Never throws on OEM quirks.
     */
    internal fun isIgnoringBatteryOptimizations(context: Context): Boolean =
        isIgnoringBatteryOptimizations(Build.VERSION.SDK_INT) {
            val pm = ContextCompat.getSystemService(context, PowerManager::class.java)
                ?: return@isIgnoringBatteryOptimizations false
            pm.isIgnoringBatteryOptimizations(context.packageName)
        }

    @StringRes
    internal fun statusTextRes(isIgnoring: Boolean): Int =
        if (isIgnoring) {
            R.string.battery_optimization_status_unrestricted
        } else {
            R.string.battery_optimization_status_restricted
        }

    /**
     * Ordered candidate intents to open system battery settings without using the
     * restricted `ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS` action.
     */
    internal fun candidateIntentSpecs(
        packageName: String,
        isActivityContext: Boolean,
    ): List<IntentSpec> {
        val needsNewTask = !isActivityContext
        val specs = mutableListOf(
            IntentSpec(
                action = ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS,
                dataUri = null,
                needsNewTaskFlag = needsNewTask,
            )
        )
        val cleanPkg = packageName.trim()
        if (cleanPkg.isNotEmpty()) {
            specs += IntentSpec(
                action = ACTION_APPLICATION_DETAILS_SETTINGS,
                dataUri = "package:$cleanPkg",
                needsNewTaskFlag = needsNewTask,
            )
        }
        return specs
    }

    internal fun buildIntent(spec: IntentSpec): Intent =
        Intent(spec.action).apply {
            spec.dataUri?.let { data = Uri.parse(it) }
            if (spec.needsNewTaskFlag) {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
        }

    /**
     * Attempts each candidate intent in order, falling back from battery
     * optimization settings to application details if unresolved or if launching
     * throws, and returning [OpenOutcome.UNAVAILABLE] if no handler succeeds.
     */
    internal fun openSettingsWithFallback(
        packageName: String,
        isActivityContext: Boolean,
        canResolve: ((IntentSpec) -> Boolean)? = null,
        launch: (IntentSpec) -> Unit,
    ): OpenOutcome {
        for (spec in candidateIntentSpecs(packageName, isActivityContext)) {
            if (canResolve != null) {
                val resolvable = runCatchingNonCancellation { canResolve(spec) }.getOrDefault(false)
                if (!resolvable) continue
            }
            val result = runCatchingNonCancellation { launch(spec) }
            if (result.isSuccess) {
                return when (spec.action) {
                    ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS -> OpenOutcome.OPENED_BATTERY_SETTINGS
                    else -> OpenOutcome.OPENED_APP_DETAILS
                }
            }
        }
        return OpenOutcome.UNAVAILABLE
    }

    internal tailrec fun isActivityContext(context: Context): Boolean = when (context) {
        is Activity -> true
        is ContextWrapper -> {
            val base = context.baseContext
            if (base == null || base === context) false else isActivityContext(base)
        }
        else -> false
    }

    /**
     * Opens the system battery-optimization whitelist screen, falling back to
     * app details settings if unavailable. Shows a short toast if neither screen
     * can be opened. Never crashes.
     */
    internal fun openBatteryOptimizationSettings(context: Context): OpenOutcome {
        val outcome = openSettingsWithFallback(
            packageName = context.packageName,
            isActivityContext = isActivityContext(context),
            canResolve = null,
        ) { spec ->
            context.startActivity(buildIntent(spec))
        }
        if (outcome == OpenOutcome.UNAVAILABLE) {
            Log.w(TAG, "No handler available for battery optimization or app details settings")
            runCatchingNonCancellation {
                Toast.makeText(
                    context,
                    R.string.battery_optimization_open_failed,
                    Toast.LENGTH_SHORT,
                ).show()
            }
        }
        return outcome
    }
}
