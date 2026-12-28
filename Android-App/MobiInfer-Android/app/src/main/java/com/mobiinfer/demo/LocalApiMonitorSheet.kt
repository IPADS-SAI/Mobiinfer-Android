package com.mobiinfer.demo

import android.content.res.ColorStateList
import android.graphics.Typeface
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.widget.NestedScrollView
import androidx.lifecycle.lifecycleScope
import com.google.android.material.bottomsheet.BottomSheetDialog
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

/**
 * Layer 2 on-demand live monitor BottomSheet for the embedded Local API server.
 *
 * Polls [LlamaEngine.getLocalApiTelemetry] at 1000ms ONLY while the sheet is
 * visible and cancels immediately on dismiss — zero overhead when closed.
 */
internal class LocalApiMonitorSheet(
    private val activity: AppCompatActivity,
    private val engineProvider: () -> LlamaEngine?,
    private val runningInfoProvider: () -> LlamaEngine.LocalApiRunningInfo,
    private val onCopyConfig: () -> Unit,
    private val onStopServer: () -> Unit,
    private val onSnapshotUpdated: (LocalApiTelemetrySnapshot) -> Unit = {},
    private val onDismissed: () -> Unit = {},
) {
    private var dialog: BottomSheetDialog? = null
    private var pollJob: Job? = null
    private var hostResumed: Boolean = true

    val isShowing: Boolean
        get() = dialog?.isShowing == true

    private var pbWorking: View? = null
    private var pbHeaderWorking: View? = null
    private var viewDot: View? = null
    private var tvEndpoint: TextView? = null
    private var tvModel: TextView? = null
    private var tvStatus: TextView? = null
    private var tvUptime: TextView? = null
    private var tvRequests: TextView? = null
    private var tvLastStatus: TextView? = null
    private var tvSpeed: TextView? = null
    private var tvTokens: TextView? = null
    private var tvSlots: TextView? = null
    private var tvMem: TextView? = null
    private var tvEmpty: TextView? = null
    private var scrollRequests: NestedScrollView? = null
    private var containerRequests: LinearLayout? = null

    fun show(initialSnapshot: LocalApiTelemetrySnapshot? = null) {
        if (activity.isDestroyed || activity.isFinishing) return
        if (dialog?.isShowing == true) {
            initialSnapshot?.let { bindSnapshot(it) }
            return
        }

        val sheetDialog = BottomSheetDialog(activity)
        val contentView = inflateContent(LayoutInflater.from(activity))
        sheetDialog.setContentView(contentView)
        // Clear default BottomSheet background so our rounded settings_canvas surface shows cleanly.
        sheetDialog.findViewById<View>(com.google.android.material.R.id.design_bottom_sheet)
            ?.setBackgroundColor(android.graphics.Color.TRANSPARENT)

        pbWorking = contentView.findViewById(R.id.pb_monitor_working)
        pbHeaderWorking = contentView.findViewById(R.id.pb_monitor_header_working)
        viewDot = contentView.findViewById(R.id.view_monitor_dot)
        tvEndpoint = contentView.findViewById(R.id.tv_monitor_endpoint)
        tvModel = contentView.findViewById(R.id.tv_monitor_model)
        tvStatus = contentView.findViewById(R.id.tv_metric_status)
        tvUptime = contentView.findViewById(R.id.tv_metric_uptime)
        tvRequests = contentView.findViewById(R.id.tv_metric_requests)
        tvLastStatus = contentView.findViewById(R.id.tv_metric_last_status)
        tvSpeed = contentView.findViewById(R.id.tv_metric_speed)
        tvTokens = contentView.findViewById(R.id.tv_metric_tokens)
        tvSlots = contentView.findViewById(R.id.tv_metric_slots)
        tvMem = contentView.findViewById(R.id.tv_metric_mem)
        tvEmpty = contentView.findViewById(R.id.tv_monitor_empty)
        scrollRequests = contentView.findViewById(R.id.scroll_monitor_requests)
        containerRequests = contentView.findViewById(R.id.container_monitor_requests)

        contentView.findViewById<View>(R.id.btn_monitor_copy_config).setOnClickListener {
            onCopyConfig()
        }
        contentView.findViewById<View>(R.id.btn_monitor_clear).setOnClickListener {
            clearHistory()
        }
        contentView.findViewById<View>(R.id.btn_monitor_stop).setOnClickListener {
            dismiss()
            onStopServer()
        }

        sheetDialog.setOnDismissListener {
            stopPolling()
            clearViewRefs()
            if (dialog === sheetDialog) {
                dialog = null
            }
            onDismissed()
        }

        dialog = sheetDialog
        bindSnapshot(initialSnapshot ?: LocalApiTelemetrySnapshot.EMPTY)
        sheetDialog.show()
        startPolling()
    }

    fun setHostResumed(resumed: Boolean) {
        hostResumed = resumed
        if (resumed && dialog?.isShowing == true) {
            startPolling()
        } else if (!resumed) {
            stopPolling()
            pbWorking?.visibility = View.INVISIBLE
            pbHeaderWorking?.visibility = View.GONE
            viewDot?.visibility = View.VISIBLE
        }
    }

    fun dismiss() {
        stopPolling()
        val current = dialog
        dialog = null
        clearViewRefs()
        if (current?.isShowing == true) {
            try {
                current.dismiss()
            } catch (_: Exception) {
            }
        }
    }

    private fun startPolling() {
        if (!hostResumed || dialog?.isShowing != true) return
        pollJob?.cancel()
        pollJob = activity.lifecycleScope.launch {
            while (isActive) {
                if (!hostResumed || activity.isDestroyed || activity.isFinishing || dialog?.isShowing != true) {
                    break
                }
                val info = runningInfoProvider()
                if (!info.shouldShowCapsule) {
                    dismiss()
                    break
                }
                val engine = engineProvider()
                if (engine != null) {
                    val snapshot = try {
                        engine.getLocalApiTelemetry()
                    } catch (e: CancellationException) {
                        throw e
                    } catch (_: Exception) {
                        LocalApiTelemetrySnapshot.EMPTY
                    }
                    if (!activity.isDestroyed && !activity.isFinishing && dialog?.isShowing == true) {
                        bindSnapshot(snapshot)
                        onSnapshotUpdated(snapshot)
                    }
                }
                delay(POLL_INTERVAL_MS)
            }
        }
    }

    private fun stopPolling() {
        pollJob?.cancel()
        pollJob = null
    }

    private fun clearHistory() {
        val engine = engineProvider() ?: return
        activity.lifecycleScope.launch {
            try {
                engine.resetLocalApiTelemetry()
                val refreshed = engine.getLocalApiTelemetry()
                if (!activity.isDestroyed && !activity.isFinishing) {
                    if (dialog?.isShowing == true) {
                        bindSnapshot(refreshed)
                    }
                    onSnapshotUpdated(refreshed)
                    Toast.makeText(
                        activity,
                        R.string.local_api_monitor_cleared_toast,
                        Toast.LENGTH_SHORT,
                    ).show()
                }
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
            }
        }
    }

    private fun bindSnapshot(snapshot: LocalApiTelemetrySnapshot) {
        val info = runningInfoProvider()
        val compactEndpoint = LocalApiStatusCapsule.formatCompactEndpoint(
            displayUrl = info.displayUrl.ifBlank { snapshot.endpoint },
            bindHost = info.bindHost,
            port = info.port,
        )
        val model = LlamaEngine.resolveLoadedOrSelectedModel(activity.applicationContext)
        val dotState = LocalApiTelemetry.resolveDotState(snapshot)
        val isServing = snapshot.activeExternal > 0

        val dotColorRes = when (dotState) {
            LocalApiTelemetry.CapsuleDotState.SERVING -> R.color.monitor_dot_serving
            LocalApiTelemetry.CapsuleDotState.ERROR -> R.color.monitor_dot_error
            LocalApiTelemetry.CapsuleDotState.IDLE -> R.color.monitor_dot_idle
        }
        viewDot?.let { dot ->
            ViewCompat.setBackgroundTintList(
                dot,
                ColorStateList.valueOf(ContextCompat.getColor(activity, dotColorRes)),
            )
        }
        val showWorkingAnim = isServing && hostResumed
        pbWorking?.visibility = if (showWorkingAnim) View.VISIBLE else View.INVISIBLE
        pbHeaderWorking?.visibility = if (showWorkingAnim) View.VISIBLE else View.GONE
        viewDot?.visibility = if (showWorkingAnim) View.GONE else View.VISIBLE

        tvEndpoint?.text = compactEndpoint.ifBlank { "—" }
        tvModel?.text = model.displayName

        tvStatus?.let { statusTv ->
            if (isServing) {
                statusTv.text = activity.getString(R.string.local_api_monitor_state_serving, snapshot.activeExternal)
                statusTv.setTextColor(ContextCompat.getColor(activity, R.color.primary))
                statusTv.setTypeface(statusTv.typeface, Typeface.BOLD)
            } else {
                statusTv.text = activity.getString(R.string.local_api_monitor_state_idle)
                statusTv.setTextColor(ContextCompat.getColor(activity, R.color.settings_text_primary))
                statusTv.setTypeface(null, Typeface.NORMAL)
            }
        }
        tvUptime?.text = LocalApiTelemetry.formatUptime(snapshot.uptimeSec)

        tvRequests?.text = activity.getString(
            R.string.local_api_monitor_requests_summary,
            snapshot.totalRequests,
            snapshot.totalErrors,
        )
        tvLastStatus?.text = if (snapshot.lastStatusCode > 0) {
            "HTTP ${snapshot.lastStatusCode} · ${LocalApiTelemetry.formatDuration(snapshot.lastDurationMs)}"
        } else {
            "—"
        }

        tvSpeed?.text = if (snapshot.lastPrefillTps > 0.0 || snapshot.lastDecodeTps > 0.0) {
            activity.getString(
                R.string.local_api_monitor_speed_summary,
                LocalApiTelemetry.formatRate(snapshot.lastPrefillTps),
                LocalApiTelemetry.formatRate(snapshot.lastDecodeTps),
            )
        } else {
            "—"
        }
        tvTokens?.text = if (snapshot.lastPromptTokens > 0 || snapshot.lastGenTokens > 0) {
            "${snapshot.lastPromptTokens} → ${snapshot.lastGenTokens} tok"
        } else {
            "—"
        }

        tvSlots?.text = if (snapshot.moeSlotsMax > 0) {
            activity.getString(
                R.string.local_api_monitor_slots_summary,
                snapshot.moeSlotsCur,
                snapshot.moeSlotsMax,
            )
        } else {
            "—"
        }
        tvMem?.text = "RAM ${LocalApiTelemetry.formatMemoryMb(snapshot.memAvailableMb)}"

        bindRecentRequests(snapshot.recent.take(MAX_DISPLAY_ROWS))
    }

    private fun bindRecentRequests(items: List<LocalApiRequestItem>) {
        val emptyView = tvEmpty ?: return
        val scroll = scrollRequests ?: return
        val container = containerRequests ?: return

        if (items.isEmpty()) {
            emptyView.visibility = View.VISIBLE
            scroll.visibility = View.GONE
            container.removeAllViews()
            return
        }

        emptyView.visibility = View.GONE
        scroll.visibility = View.VISIBLE

        val density = activity.resources.displayMetrics.density
        val targetScrollHeight = if (items.size > 4) {
            (220f * density).toInt()
        } else {
            ViewGroup.LayoutParams.WRAP_CONTENT
        }
        if (scroll.layoutParams.height != targetScrollHeight) {
            scroll.layoutParams = scroll.layoutParams.apply { height = targetScrollHeight }
        }

        val inflater = LayoutInflater.from(activity)
        container.removeAllViews()
        val dividerColor = ContextCompat.getColor(activity, R.color.settings_divider)
        val dividerHeight = (1f * density).toInt().coerceAtLeast(1)

        items.forEachIndexed { idx, item ->
            if (idx > 0) {
                val divider = View(activity).apply {
                    layoutParams = LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT,
                        dividerHeight,
                    ).apply {
                        marginStart = (12f * density).toInt()
                        marginEnd = (12f * density).toInt()
                    }
                    setBackgroundColor(dividerColor)
                }
                container.addView(divider)
            }
            val row = inflater.inflate(R.layout.item_local_api_request, container, false)
            row.findViewById<TextView>(R.id.tv_req_time).text =
                LocalApiTelemetry.formatTimestampHms(item.timestampMs)

            val statusView = row.findViewById<TextView>(R.id.tv_req_status)
            statusView.text = item.statusCode.toString()
            val (bgRes, textRes) = when (LocalApiTelemetry.resolveStatusBadgeKind(item.statusCode)) {
                LocalApiTelemetry.StatusBadgeKind.OK ->
                    R.color.monitor_badge_ok_bg to R.color.monitor_badge_ok_text
                LocalApiTelemetry.StatusBadgeKind.WARN ->
                    R.color.monitor_badge_warn_bg to R.color.monitor_badge_warn_text
                LocalApiTelemetry.StatusBadgeKind.ERROR ->
                    R.color.monitor_badge_err_bg to R.color.monitor_badge_err_text
                LocalApiTelemetry.StatusBadgeKind.NEUTRAL ->
                    R.color.settings_pill_bg to R.color.settings_text_secondary
            }
            ViewCompat.setBackgroundTintList(
                statusView,
                ColorStateList.valueOf(ContextCompat.getColor(activity, bgRes)),
            )
            statusView.setTextColor(ContextCompat.getColor(activity, textRes))

            row.findViewById<TextView>(R.id.tv_req_route).text = "${item.method} ${item.path}"
            row.findViewById<TextView>(R.id.tv_req_metrics).text =
                LocalApiTelemetry.formatRequestMetricsLine(item)
            row.findViewById<TextView>(R.id.tv_req_client).text =
                item.remoteAddr.ifBlank { "127.0.0.1" }
            container.addView(row)
        }
    }

    private fun clearViewRefs() {
        pbWorking = null
        pbHeaderWorking = null
        viewDot = null
        tvEndpoint = null
        tvModel = null
        tvStatus = null
        tvUptime = null
        tvRequests = null
        tvLastStatus = null
        tvSpeed = null
        tvTokens = null
        tvSlots = null
        tvMem = null
        tvEmpty = null
        scrollRequests = null
        containerRequests = null
    }

    companion object {
        // Wrapped actions can extend below a short viewport even with no requests.
        internal fun inflateContent(inflater: LayoutInflater): NestedScrollView =
            NestedScrollView(inflater.context).apply {
                inflater.inflate(R.layout.sheet_local_api_monitor, this, true)
            }

        private const val POLL_INTERVAL_MS = 1000L
        private const val MAX_DISPLAY_ROWS = 15
    }
}
