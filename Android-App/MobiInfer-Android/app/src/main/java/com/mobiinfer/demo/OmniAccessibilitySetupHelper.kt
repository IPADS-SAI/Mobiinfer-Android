package com.mobiinfer.demo

import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.provider.Settings
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.annotation.MainThread
import androidx.lifecycle.DefaultLifecycleObserver
import androidx.lifecycle.LifecycleOwner
import com.google.android.material.dialog.MaterialAlertDialogBuilder

object OmniAccessibilitySetupHelper {

    fun isSystemServiceEnabled(context: Context): Boolean = serviceListContains(
        Settings.Secure.getString(context.contentResolver, Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES),
        context.packageName,
        OmniAccessibilityService::class.java.name,
    )

    fun isReady(context: Context): Boolean =
        OmniAccessibilityService.isOptInEnabled(context) && isSystemServiceEnabled(context)

    internal fun serviceListContains(
        enabledServices: String?,
        packageName: String,
        className: String,
    ): Boolean = enabledServices?.splitToSequence(':')?.any { entry ->
        val component = entry.trim()
        val separator = component.indexOf('/')
        if (separator <= 0 || component.substring(0, separator) != packageName) {
            false
        } else {
            val name = component.substring(separator + 1)
            val expandedName = if (name.startsWith('.')) packageName + name else name
            expandedName == className
        }
    } ?: false

    /**
     * The settings switch owns app consent via setOptInEnabled. onOpenSettings runs once the
     * system page has launched. onStatusChanged reports readiness on return, dismissal, or
     * launch failure.
     */
    @MainThread
    fun showGuidedSetupDialog(
        context: ComponentActivity,
        onOpenSettings: () -> Unit,
        onStatusChanged: (Boolean) -> Unit,
    ) {
        val message = listOf(
            R.string.a11y_guide_intro,
            R.string.a11y_guide_privacy,
            R.string.a11y_guide_screenshot,
            R.string.a11y_guide_steps,
        ).joinToString("\n\n") { context.getString(it) }

        MaterialAlertDialogBuilder(context)
            .setTitle(R.string.a11y_guide_title)
            .setMessage(message)
            .setNegativeButton(R.string.a11y_guide_cancel) { _, _ -> onStatusChanged(isReady(context)) }
            .setOnCancelListener { onStatusChanged(isReady(context)) }
            .setPositiveButton(R.string.a11y_guide_open_settings) { _, _ ->
                val observer = object : DefaultLifecycleObserver {
                    private var leftForSettings = false

                    override fun onPause(owner: LifecycleOwner) {
                        leftForSettings = true
                    }

                    override fun onResume(owner: LifecycleOwner) {
                        if (leftForSettings) {
                            owner.lifecycle.removeObserver(this)
                            onStatusChanged(isReady(context))
                        }
                    }
                }
                context.lifecycle.addObserver(observer)
                if (launchAccessibilitySettings(context)) {
                    onOpenSettings()
                } else {
                    context.lifecycle.removeObserver(observer)
                    Toast.makeText(context, R.string.a11y_guide_settings_unavailable, Toast.LENGTH_SHORT).show()
                    onStatusChanged(isReady(context))
                }
            }
            .show()
    }

    private fun launchAccessibilitySettings(context: Context): Boolean = try {
        context.startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
        true
    } catch (_: ActivityNotFoundException) {
        false
    } catch (_: SecurityException) {
        false
    }
}
