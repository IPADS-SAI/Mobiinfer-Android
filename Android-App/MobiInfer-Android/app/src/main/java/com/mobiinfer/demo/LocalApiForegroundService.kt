package com.mobiinfer.demo

import android.app.ForegroundServiceStartNotAllowedException
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.net.wifi.WifiManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

/**
 * Foreground keep-alive service for the embedded OpenAI-compatible Local API
 * server. Keeps the process out of the Android cached-apps freezer and
 * responsive when the screen turns off or the user switches to another app by
 * holding:
 *  - a `specialUse` foreground notification with a 1-tap Stop action
 *  - a [PowerManager.PARTIAL_WAKE_LOCK] while serving
 *  - a [WifiManager.WifiLock] (`WIFI_MODE_FULL_LOW_LATENCY` on API 29+,
 *    `WIFI_MODE_FULL_HIGH_PERF` on API 24-28) when LAN access is enabled
 *  - an optional best-effort mDNS (`_openai._tcp.`) advertisement via
 *    [NsdManager] when LAN access is enabled
 *
 * Started ONLY while the user-facing Local API is enabled (never for silent
 * internal loopback chat). Every resource (WakeLock, WifiLock, mDNS
 * registration, notification) is guaranteed to be released on stop or
 * [onDestroy].
 */
class LocalApiForegroundService : Service() {

    private val scope = CoroutineScope(Dispatchers.Main.immediate + SupervisorJob())
    private val mdnsLock = Any()
    private var wakeLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private var mdnsListener: NsdManager.RegistrationListener? = null
    private var mdnsActivePort = 0
    private var mdnsActiveModelId = ""
    private var stoppingFromAction = false
    private var pendingStopStartId = 0
    private var activeConfig: ServiceConfig? = null
    private var telemetryPollJob: Job? = null
    private var pillVisibilityJob: Job? = null
    private var pillGeneration = 0L
    private var pillTelemetry: LocalApiTelemetrySnapshot? = null
    private val floatingPill by lazy {
        OmniFloatingOverlayController(this, object : OmniFloatingOverlayController.Callbacks {
            override fun onSetMuted(sessionGeneration: Long, muted: Boolean) = Unit
            override fun onReturnToCall(sessionGeneration: Long) = Unit
            override fun onHangup(sessionGeneration: Long) = Unit
            override fun onStopShare(sessionGeneration: Long) = Unit
            override fun onReturnToLocalApiServer(sessionGeneration: Long) {
                startActivity(Intent(this@LocalApiForegroundService, ModelManagerActivity::class.java)
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP))
            }
            override fun onStopLocalApiServer(sessionGeneration: Long) {
                handleStopAction(latestStartId)
            }
        })
    }

    private fun updateFloatingPill() {
        val config = activeConfig ?: return
        val exposed = LlamaEngine.getInstanceOrNull()?.isLocalApiUserExposed == true
        val telemetry = pillTelemetry
        floatingPill.showOrUpdate(
            OmniFloatingOverlayState(
                mode = OmniFloatingPillMode.LOCAL_API_SERVER,
                sessionGeneration = pillGeneration,
                localApiPort = config.port,
                isLocalApiBusy = (telemetry?.activeExternal ?: 0) > 0,
            ),
            isOmniFullDuplexActive = false,
            isAppInBackground = (application as MiniCPMApplication).isInBackground.value,
            isSessionEnding = false,
            isLocalApiServerActive = isForegroundActive && !stoppingFromAction,
            localApiUserExposed = exposed,
        )
    }
    private var latestStartId = 0
    private var lastNotificationSyncKey: LocalApiTelemetry.NotificationSyncKey? = null
    private var lastNotificationUpdateMs: Long = 0L

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        ensureNotificationChannel(this)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        latestStartId = startId
        when (parseAction(intent?.action)) {
            ServiceAction.STOP -> {
                handleStopAction(startId)
                return START_NOT_STICKY
            }
            ServiceAction.START -> {
                val port = intent?.getIntExtra(EXTRA_PORT, 0) ?: 0
                if (!ModelPrefsStore.isValidLocalApiPort(port)) {
                    Log.w(TAG, "Ignoring Local API start with invalid port=$port")
                    stopTelemetryPolling()
                    activeConfig = null
                    releaseAllResources()
                    stopForegroundCompat()
                    stopSelf(startId)
                    return START_NOT_STICKY
                }
                stoppingFromAction = false
                val endpoint = intent?.getStringExtra(EXTRA_ENDPOINT)
                    ?.takeIf { it.isNotBlank() }
                    ?: LocalNetworkAddress.formatLoopbackEndpoint(port)
                val modelId = intent?.getStringExtra(EXTRA_MODEL_ID).orEmpty()
                val modelName = intent?.getStringExtra(EXTRA_MODEL_NAME)
                    ?.takeIf { it.isNotBlank() }
                    ?: modelId.ifBlank { getString(R.string.app_name) }
                val lanEnabled = intent?.getBooleanExtra(EXTRA_LAN_ENABLED, false) == true

                val config = ServiceConfig(
                    port = port,
                    endpoint = endpoint,
                    modelId = modelId,
                    modelName = modelName,
                    lanEnabled = lanEnabled,
                )
                activeConfig = config
                lastNotificationSyncKey = null

                val notification = buildNotification(config, telemetry = null)
                if (!startForegroundWithNotification(notification)) {
                    stopTelemetryPolling()
                    activeConfig = null
                    releaseAllResources()
                    stopSelf(startId)
                    return START_NOT_STICKY
                }
                lastNotificationSyncKey = LocalApiTelemetry.NotificationSyncKey(
                    activeExternal = 0,
                    totalRequests = 0L,
                    lastStatusCode = 0,
                )
                lastNotificationUpdateMs = android.os.SystemClock.elapsedRealtime()
                startTelemetryPolling()
                acquireWakeLock()
                if (config.lanEnabled) {
                    acquireWifiLock()
                } else {
                    releaseWifiLock()
                }
                if (shouldRegisterMdns(config)) {
                    registerMdns(config.port, config.modelId)
                } else {
                    unregisterMdns()
                }
                return START_NOT_STICKY
            }
            ServiceAction.UNKNOWN -> {
                Log.w(TAG, "Ignoring unknown action: ${intent?.action}")
                return START_NOT_STICKY
            }
        }
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        Log.w(
            TAG,
            "Foreground service timeout reached (startId=$startId, fgsType=$fgsType); releasing resources and stopping"
        )
        // Defensive fallback in case the OS ever signals an FGS timeout: tear
        // down FGS state synchronously within Android's short grace window.
        stopTelemetryPolling()
        activeConfig = null
        releaseAllResources()
        stopForegroundCompat()
        stopSelf(startId)
        LlamaEngine.getInstanceOrNull()?.let { engine ->
            CoroutineScope(Dispatchers.IO).launch(NonCancellable) {
                try {
                    engine.stopLocalApi()
                } catch (e: Exception) {
                    Log.w(TAG, "Failed to stop Local API on FGS timeout: ${e.message}")
                }
            }
        }
    }

    override fun onDestroy() {
        isForegroundActive = false
        stopTelemetryPolling()
        activeConfig = null
        releaseAllResources()
        scope.coroutineContext[Job]?.cancel()
        super.onDestroy()
    }

    private fun handleStopAction(startId: Int) {
        pendingStopStartId = startId
        if (stoppingFromAction) return
        stoppingFromAction = true
        Log.i(TAG, "Stop requested from Local API notification (startId=$startId)")
        stopTelemetryPolling()
        activeConfig = null
        releaseAllResources()
        stopForegroundCompat()
        scope.launch(NonCancellable) {
            try {
                LlamaEngine.getInstanceOrNull()?.stopLocalApi()
            } catch (e: Exception) {
                Log.w(TAG, "Failed to stop Local API from notification: ${e.message}")
            } finally {
                val latestStopId = pendingStopStartId
                stoppingFromAction = false
                stopSelf(latestStopId)
            }
        }
    }

    private fun releaseAllResources() {
        unregisterMdns()
        releaseWifiLock()
        releaseWakeLock()
    }

    private fun startForegroundWithNotification(notification: Notification): Boolean {
        return try {
            val fgsType = LocalApiForegroundPolicy.foregroundServiceTypeForSdk(Build.VERSION.SDK_INT)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE && fgsType != 0) {
                startForeground(NOTIFICATION_ID, notification, fgsType)
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
            isForegroundActive = true
            true
        } catch (e: Exception) {
            isForegroundActive = false
            // Android 12+ may throw ForegroundServiceStartNotAllowedException or
            // SecurityException if background-restricted; never crash the serving process.
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                e is ForegroundServiceStartNotAllowedException
            ) {
                Log.w(TAG, "startForeground blocked by background restriction for Local API", e)
            } else {
                Log.w(TAG, "startForeground failed for Local API: ${e.javaClass.simpleName}: ${e.message}")
            }
            false
        }
    }

    private fun stopForegroundCompat() {
        isForegroundActive = false
        try {
            ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        } catch (e: Exception) {
            Log.w(TAG, "stopForeground failed: ${e.message}")
        }
    }

    private fun startTelemetryPolling() {
        if (telemetryPollJob?.isActive == true) return
        floatingPill.beginSession(++pillGeneration)
        pillVisibilityJob = scope.launch {
            (application as MiniCPMApplication).isInBackground.collect { updateFloatingPill() }
        }
        telemetryPollJob = scope.launch {
            while (isActive) {
                delay(TELEMETRY_POLL_INTERVAL_MS)
                if (activeConfig == null || stoppingFromAction || !isForegroundActive) break
                val engine = LlamaEngine.getInstanceOrNull() ?: continue
                val snapshot = try {
                    engine.getLocalApiTelemetry()
                } catch (e: CancellationException) {
                    throw e
                } catch (_: Exception) {
                    continue
                }
                val latestCfg = activeConfig ?: break
                if (stoppingFromAction || !isForegroundActive) break
                pillTelemetry = snapshot
                updateFloatingPill()
                val nextKey = LocalApiTelemetry.notificationSyncKey(snapshot)
                val nowMs = android.os.SystemClock.elapsedRealtime()
                val elapsedMs = nowMs - lastNotificationUpdateMs
                if (nextKey != lastNotificationSyncKey && elapsedMs >= NOTIFICATION_UPDATE_MIN_INTERVAL_MS) {
                    lastNotificationSyncKey = nextKey
                    lastNotificationUpdateMs = nowMs
                    try {
                        val nm = ContextCompat.getSystemService(
                            this@LocalApiForegroundService,
                            NotificationManager::class.java,
                        )
                        nm?.notify(NOTIFICATION_ID, buildNotification(latestCfg, snapshot))
                    } catch (e: Exception) {
                        Log.w(TAG, "Failed to update Local API notification telemetry: ${e.message}")
                    }
                }
            }
        }
    }

    private fun stopTelemetryPolling() {
        pillVisibilityJob?.cancel()
        pillVisibilityJob = null
        if (pillGeneration > 0L) floatingPill.endSession(pillGeneration)
        pillTelemetry = null
        telemetryPollJob?.cancel()
        telemetryPollJob = null
        lastNotificationSyncKey = null
    }

    private fun buildNotification(
        config: ServiceConfig,
        telemetry: LocalApiTelemetrySnapshot? = null,
    ): Notification {
        val openIntent = Intent(this, ModelManagerActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP
        }
        val contentPi = PendingIntent.getActivity(
            this,
            REQUEST_CODE_OPEN,
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        val stopIntent = Intent(this, LocalApiForegroundService::class.java).apply {
            action = ACTION_STOP
        }
        val stopPi = PendingIntent.getService(
            this,
            REQUEST_CODE_STOP,
            stopIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        val title = buildNotificationTitle(
            prefix = getString(R.string.local_api_notification_title),
            endpoint = config.endpoint,
        )
        val modeLabel = getString(
            if (config.lanEnabled) {
                R.string.local_api_notification_mode_lan
            } else {
                R.string.local_api_notification_mode_loopback
            }
        )
        val baseBody = buildNotificationText(config.modelName, modeLabel)
        val telemetryLine = LocalApiTelemetry.formatNotificationSummary(
            snapshot = telemetry,
            templates = LocalApiTelemetry.NotificationFormatTemplates(
                serving = { active, total -> getString(R.string.local_api_notif_serving, active, total) },
                idleWithCount = { total -> getString(R.string.local_api_notif_idle_count, total) },
                idleWithSpeed = { total, speed -> getString(R.string.local_api_notif_idle_speed, total, speed) },
                idleWithError = { total, code -> getString(R.string.local_api_notif_idle_error, total, code) },
            ),
        )
        val summaryText = telemetryLine.ifBlank { baseBody }
        val bigText = if (telemetryLine.isNotBlank()) {
            "$telemetryLine\n$baseBody · ${config.endpoint}"
        } else {
            "$baseBody\n${config.endpoint}"
        }

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle(title)
            .setContentText(summaryText)
            .setStyle(NotificationCompat.BigTextStyle().bigText(bigText))
            .setSmallIcon(android.R.drawable.stat_notify_sync)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .setContentIntent(contentPi)
            .addAction(
                android.R.drawable.ic_menu_close_clear_cancel,
                getString(R.string.local_api_stop),
                stopPi,
            )
            .build()
    }

    private fun acquireWakeLock() {
        try {
            val existing = wakeLock
            if (existing != null) {
                if (!existing.isHeld) {
                    existing.acquire(WAKE_LOCK_TIMEOUT_MS)
                }
                return
            }
            val pm = ContextCompat.getSystemService(this, PowerManager::class.java) ?: return
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, WAKE_LOCK_TAG).apply {
                setReferenceCounted(false)
                acquire(WAKE_LOCK_TIMEOUT_MS)
            }
        } catch (e: Exception) {
            Log.w(TAG, "WakeLock acquire failed: ${e.message}")
        }
    }

    private fun releaseWakeLock() {
        try {
            wakeLock?.takeIf { it.isHeld }?.release()
        } catch (e: Exception) {
            Log.w(TAG, "WakeLock release failed: ${e.message}")
        }
        wakeLock = null
    }

    private fun acquireWifiLock() {
        try {
            val existing = wifiLock
            if (existing != null) {
                if (!existing.isHeld) {
                    existing.acquire()
                }
                return
            }
            val wm = applicationContext.getSystemService(Context.WIFI_SERVICE) as? WifiManager
                ?: return
            val mode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                WifiManager.WIFI_MODE_FULL_LOW_LATENCY
            } else {
                @Suppress("DEPRECATION")
                WifiManager.WIFI_MODE_FULL_HIGH_PERF
            }
            wifiLock = wm.createWifiLock(mode, WIFI_LOCK_TAG).apply {
                setReferenceCounted(false)
                acquire()
            }
        } catch (e: Exception) {
            Log.w(TAG, "WifiLock acquire failed: ${e.message}")
        }
    }

    private fun releaseWifiLock() {
        try {
            wifiLock?.takeIf { it.isHeld }?.release()
        } catch (e: Exception) {
            Log.w(TAG, "WifiLock release failed: ${e.message}")
        }
        wifiLock = null
    }

    private fun registerMdns(port: Int, modelId: String) {
        val sanitizedModel = sanitizeMdnsTxtValue(modelId)
        synchronized(mdnsLock) {
            if (mdnsListener != null && mdnsActivePort == port && mdnsActiveModelId == sanitizedModel) {
                return
            }
        }
        unregisterMdns()
        val nsd = try {
            applicationContext.getSystemService(Context.NSD_SERVICE) as? NsdManager
        } catch (e: Exception) {
            Log.w(TAG, "NsdManager unavailable: ${e.message}")
            null
        } ?: return

        val serviceInfo = NsdServiceInfo().apply {
            serviceName = MDNS_SERVICE_NAME
            serviceType = MDNS_SERVICE_TYPE
            setPort(port)
            try {
                setAttribute("path", "/v1")
                if (sanitizedModel.isNotEmpty()) {
                    setAttribute("model", sanitizedModel)
                }
            } catch (e: Exception) {
                Log.w(TAG, "NsdServiceInfo TXT attribute skipped: ${e.message}")
            }
        }

        val listener = object : NsdManager.RegistrationListener {
            override fun onServiceRegistered(info: NsdServiceInfo) {
                val stillActive = synchronized(mdnsLock) { mdnsListener === this }
                if (!stillActive) {
                    try {
                        nsd.unregisterService(this)
                    } catch (_: Exception) {
                    }
                    return
                }
                Log.i(TAG, "mDNS registered: ${info.serviceName} ($MDNS_SERVICE_TYPE) on port $port")
            }

            override fun onRegistrationFailed(info: NsdServiceInfo, errorCode: Int) {
                Log.w(TAG, "mDNS registration failed (code=$errorCode)")
                synchronized(mdnsLock) {
                    if (mdnsListener === this) {
                        mdnsListener = null
                        mdnsActivePort = 0
                        mdnsActiveModelId = ""
                    }
                }
            }

            override fun onServiceUnregistered(info: NsdServiceInfo) {
                Log.i(TAG, "mDNS unregistered: ${info.serviceName}")
                synchronized(mdnsLock) {
                    if (mdnsListener === this) {
                        mdnsListener = null
                        mdnsActivePort = 0
                        mdnsActiveModelId = ""
                    }
                }
            }

            override fun onUnregistrationFailed(info: NsdServiceInfo, errorCode: Int) {
                Log.w(TAG, "mDNS unregistration failed (code=$errorCode)")
            }
        }

        try {
            synchronized(mdnsLock) {
                mdnsListener = listener
                mdnsActivePort = port
                mdnsActiveModelId = sanitizedModel
            }
            nsd.registerService(serviceInfo, NsdManager.PROTOCOL_DNS_SD, listener)
        } catch (e: Exception) {
            synchronized(mdnsLock) {
                if (mdnsListener === listener) {
                    mdnsListener = null
                    mdnsActivePort = 0
                    mdnsActiveModelId = ""
                }
            }
            Log.w(TAG, "mDNS registerService failed: ${e.message}")
        }
    }

    private fun unregisterMdns() {
        val listener = synchronized(mdnsLock) {
            val current = mdnsListener ?: return
            mdnsListener = null
            mdnsActivePort = 0
            mdnsActiveModelId = ""
            current
        }
        try {
            val nsd = applicationContext.getSystemService(Context.NSD_SERVICE) as? NsdManager
            nsd?.unregisterService(listener)
        } catch (e: Exception) {
            Log.w(TAG, "mDNS unregisterService failed: ${e.message}")
        }
    }

    internal enum class ServiceAction {
        START,
        STOP,
        UNKNOWN,
    }

    internal data class ServiceConfig(
        val port: Int,
        val endpoint: String,
        val modelId: String,
        val modelName: String,
        val lanEnabled: Boolean,
    )

    companion object {
        private const val TAG = "LocalApiFgService"
        internal const val CHANNEL_ID = "local_api_server"
        internal const val NOTIFICATION_ID = 0xA9_10
        internal const val REQUEST_CODE_OPEN = 100
        internal const val REQUEST_CODE_STOP = 101

        const val ACTION_START = "com.mobiinfer.demo.action.LOCAL_API_START"
        const val ACTION_STOP = "com.mobiinfer.demo.action.LOCAL_API_STOP"
        const val EXTRA_PORT = "port"
        const val EXTRA_ENDPOINT = "endpoint"
        const val EXTRA_MODEL_ID = "model_id"
        const val EXTRA_MODEL_NAME = "model_name"
        const val EXTRA_LAN_ENABLED = "lan_enabled"

        internal const val WAKE_LOCK_TAG = "MobiInfer:LocalApiWakeLock"
        internal const val WIFI_LOCK_TAG = "MobiInfer:LocalApiWifiLock"
        internal const val MDNS_SERVICE_TYPE = "_openai._tcp."
        internal const val MDNS_SERVICE_NAME = "MobiInfer"
        // Safety cap for PARTIAL_WAKE_LOCK while serving under specialUse FGS
        // (renewed on every ACTION_START / rebind and always released on stop).
        internal const val WAKE_LOCK_TIMEOUT_MS = 24L * 60 * 60 * 1000L
        internal const val TELEMETRY_POLL_INTERVAL_MS = 2500L
        internal const val NOTIFICATION_UPDATE_MIN_INTERVAL_MS = 2000L

        @Volatile
        internal var isForegroundActive: Boolean = false
            private set

        internal fun parseAction(action: String?): ServiceAction = when (action) {
            null, ACTION_START -> ServiceAction.START
            ACTION_STOP -> ServiceAction.STOP
            else -> ServiceAction.UNKNOWN
        }

        internal fun buildNotificationTitle(prefix: String, endpoint: String): String {
            val cleanPrefix = prefix.trim()
            val cleanEndpoint = endpoint.trim()
            return if (cleanEndpoint.isEmpty()) cleanPrefix else "$cleanPrefix · $cleanEndpoint"
        }

        internal fun buildNotificationText(modelName: String, modeLabel: String): String {
            val cleanModel = modelName.trim()
            val cleanMode = modeLabel.trim()
            return when {
                cleanModel.isEmpty() -> cleanMode
                cleanMode.isEmpty() -> cleanModel
                else -> "$cleanModel · $cleanMode"
            }
        }

        internal fun shouldRegisterMdns(config: ServiceConfig): Boolean =
            config.lanEnabled && ModelPrefsStore.isValidLocalApiPort(config.port)

        internal fun sanitizeMdnsTxtValue(raw: String, maxBytes: Int = 64): String {
            val cleaned = raw.trim().filter { it.code in 0x20..0x7E }
            if (cleaned.length <= maxBytes) return cleaned
            return cleaned.substring(0, maxBytes)
        }

        fun start(
            context: Context,
            port: Int,
            endpoint: String,
            modelId: String,
            modelName: String,
            lanEnabled: Boolean,
        ) {
            if (!ModelPrefsStore.isValidLocalApiPort(port)) return
            val appCtx = context.applicationContext
            ensureNotificationChannel(appCtx)
            val intent = Intent(appCtx, LocalApiForegroundService::class.java).apply {
                action = ACTION_START
                putExtra(EXTRA_PORT, port)
                putExtra(EXTRA_ENDPOINT, endpoint)
                putExtra(EXTRA_MODEL_ID, modelId)
                putExtra(EXTRA_MODEL_NAME, modelName)
                putExtra(EXTRA_LAN_ENABLED, lanEnabled)
            }
            try {
                ContextCompat.startForegroundService(appCtx, intent)
            } catch (e: Exception) {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                    e is ForegroundServiceStartNotAllowedException
                ) {
                    Log.w(TAG, "Foreground service start blocked by background restriction; continuing to serve", e)
                } else {
                    Log.w(TAG, "Unable to start Local API foreground service: ${e.javaClass.simpleName}: ${e.message}")
                }
            }
        }

        fun stop(context: Context) {
            val appCtx = context.applicationContext
            try {
                appCtx.stopService(Intent(appCtx, LocalApiForegroundService::class.java))
            } catch (e: Exception) {
                Log.w(TAG, "Unable to stop Local API foreground service: ${e.message}")
            }
        }

        private fun ensureNotificationChannel(context: Context) {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
            val nm = ContextCompat.getSystemService(context, NotificationManager::class.java)
                ?: return
            if (nm.getNotificationChannel(CHANNEL_ID) != null) return
            val channel = NotificationChannel(
                CHANNEL_ID,
                context.getString(R.string.local_api_notification_channel_name),
                NotificationManager.IMPORTANCE_LOW,
            ).apply {
                description = context.getString(R.string.local_api_notification_channel_desc)
                setShowBadge(false)
                enableVibration(false)
                setSound(null, null)
            }
            nm.createNotificationChannel(channel)
        }
    }
}
