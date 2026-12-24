package com.mobiinfer.demo

import android.app.ForegroundServiceStartNotAllowedException
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.net.wifi.WifiManager
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * Dedicated `specialUse` foreground service keeping the standalone Image
 * Generation Local API server responsive in the background or when the screen
 * locks — completely independent of the LLM [LocalApiForegroundService] and
 * functioning even when no chat model is loaded.
 */
class ImageApiForegroundService : Service() {

    private val scope = CoroutineScope(Dispatchers.Main.immediate + SupervisorJob())
    private var wakeLock: PowerManager.WakeLock? = null
    private var wifiLock: WifiManager.WifiLock? = null
    private var stateObserverJob: Job? = null
    private var activeConfig: ServiceConfig? = null
    private var stoppingFromAction = false
    private var pendingStopStartId = 0
    private var lastNotificationUpdateMs: Long = 0L
    private var lastNotifiedBusy: Boolean? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        ensureNotificationChannel(this)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (parseAction(intent?.action)) {
            ServiceAction.STOP -> {
                handleStopAction(startId)
                return START_NOT_STICKY
            }
            ServiceAction.START -> {
                val port = intent?.getIntExtra(EXTRA_PORT, 0) ?: 0
                if (!ModelPrefsStore.isValidLocalApiPort(port)) {
                    Log.w(TAG, "Ignoring Image API start with invalid port=$port")
                    stopObservingState()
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
                val modelName = intent?.getStringExtra(EXTRA_MODEL_NAME)
                    ?.takeIf { it.isNotBlank() }
                    ?: getString(R.string.app_name)
                val lanEnabled = intent?.getBooleanExtra(EXTRA_LAN_ENABLED, false) == true

                val config = ServiceConfig(
                    port = port,
                    endpoint = endpoint,
                    modelName = modelName,
                    lanEnabled = lanEnabled,
                )
                activeConfig = config

                val initialInfo = ImageLocalApiController.runningInfoFlow.value
                val notification = buildNotification(config, initialInfo)
                if (!startForegroundWithNotification(notification)) {
                    stopObservingState()
                    activeConfig = null
                    releaseAllResources()
                    stopSelf(startId)
                    return START_NOT_STICKY
                }
                lastNotificationUpdateMs = android.os.SystemClock.elapsedRealtime()
                lastNotifiedBusy = initialInfo.busy
                acquireWakeLock()
                if (config.lanEnabled) {
                    acquireWifiLock()
                } else {
                    releaseWifiLock()
                }
                startObservingState()
                return START_NOT_STICKY
            }
            ServiceAction.UNKNOWN -> {
                Log.w(TAG, "Ignoring unknown action: ${intent?.action}")
                return START_NOT_STICKY
            }
        }
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        Log.w(TAG, "Foreground service timeout reached (startId=$startId, fgsType=$fgsType); stopping Image API")
        stopObservingState()
        activeConfig = null
        releaseAllResources()
        stopForegroundCompat()
        stopSelf(startId)
        ImageLocalApiController.stopInBackground(applicationContext, releaseEngine = true)
    }

    override fun onDestroy() {
        isForegroundActive = false
        stopObservingState()
        activeConfig = null
        releaseAllResources()
        scope.coroutineContext[Job]?.cancel()
        super.onDestroy()
    }

    private fun handleStopAction(startId: Int) {
        pendingStopStartId = startId
        if (stoppingFromAction) return
        stoppingFromAction = true
        Log.i(TAG, "Stop requested from Image API notification (startId=$startId)")
        stopObservingState()
        activeConfig = null
        releaseAllResources()
        stopForegroundCompat()
        scope.launch(NonCancellable) {
            try {
                withContext(Dispatchers.IO) {
                    ImageLocalApiController.stop(applicationContext, releaseEngine = true)
                }
            } catch (e: Exception) {
                Log.w(TAG, "Failed to stop Image API from notification: ${e.message}")
            } finally {
                val latestStopId = pendingStopStartId
                stoppingFromAction = false
                stopSelf(latestStopId)
            }
        }
    }

    private fun startObservingState() {
        if (stateObserverJob?.isActive == true) return
        stateObserverJob = scope.launch {
            ImageLocalApiController.runningInfoFlow.collect { info ->
                val cfg = activeConfig ?: return@collect
                if (stoppingFromAction || !isForegroundActive) return@collect
                if (!info.running) {
                    Log.i(TAG, "Image API state transitioned to stopped; releasing FGS resources")
                    stopObservingState()
                    activeConfig = null
                    lastNotifiedBusy = null
                    releaseAllResources()
                    stopForegroundCompat()
                    stopSelf()
                    return@collect
                }
                val nowMs = android.os.SystemClock.elapsedRealtime()
                val busyChanged = lastNotifiedBusy != info.busy
                if (!busyChanged && nowMs - lastNotificationUpdateMs < NOTIFICATION_UPDATE_MIN_INTERVAL_MS) {
                    return@collect
                }
                lastNotificationUpdateMs = nowMs
                lastNotifiedBusy = info.busy
                try {
                    val nm = ContextCompat.getSystemService(
                        this@ImageApiForegroundService,
                        NotificationManager::class.java,
                    )
                    nm?.notify(NOTIFICATION_ID, buildNotification(cfg, info))
                } catch (e: Exception) {
                    Log.w(TAG, "Failed to update Image API notification: ${e.message}")
                }
            }
        }
    }

    private fun stopObservingState() {
        stateObserverJob?.cancel()
        stateObserverJob = null
    }

    private fun releaseAllResources() {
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
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                e is ForegroundServiceStartNotAllowedException
            ) {
                Log.w(TAG, "startForeground blocked by background restriction for Image API", e)
            } else {
                Log.w(TAG, "startForeground failed for Image API: ${e.javaClass.simpleName}: ${e.message}")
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

    private fun buildNotification(
        config: ServiceConfig,
        info: ImageLocalApiController.RunningInfo,
    ): Notification {
        val openIntent = Intent(this, ModelManagerActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP
            putExtra(ModelManagerActivity.EXTRA_OPEN_IMAGE_TAB, true)
        }
        val contentPi = PendingIntent.getActivity(
            this,
            REQUEST_CODE_OPEN,
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        val stopIntent = Intent(this, ImageApiForegroundService::class.java).apply {
            action = ACTION_STOP
        }
        val stopPi = PendingIntent.getService(
            this,
            REQUEST_CODE_STOP,
            stopIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        val title = buildNotificationTitle(
            prefix = getString(R.string.image_api_notification_title),
            endpoint = config.endpoint,
        )
        val modeLabel = getString(
            if (config.lanEnabled) {
                R.string.local_api_notification_mode_lan
            } else {
                R.string.local_api_notification_mode_loopback
            }
        )
        val activeModel = info.loadedModelId?.let { id ->
            ModelInfo.AVAILABLE_MODELS.firstOrNull { it.id == id }?.displayName ?: id
        } ?: config.modelName
        val stateLine = when {
            info.busy -> getString(R.string.image_api_notif_generating, info.totalRequests)
            info.totalRequests > 0L -> getString(R.string.image_api_notif_idle_count, info.totalRequests)
            else -> buildNotificationText(activeModel, modeLabel)
        }
        val fullUrl = ImageApiSnippetBuilder.formatGenerationsUrl(config.endpoint)
        val bigText = "$stateLine\n$activeModel · $modeLabel\n$fullUrl"

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle(title)
            .setContentText(stateLine)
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

    internal enum class ServiceAction {
        START,
        STOP,
        UNKNOWN,
    }

    internal data class ServiceConfig(
        val port: Int,
        val endpoint: String,
        val modelName: String,
        val lanEnabled: Boolean,
    )

    companion object {
        private const val TAG = "ImageApiFgService"
        internal const val CHANNEL_ID = "image_api_server"
        internal const val NOTIFICATION_ID = 0xA9_20
        internal const val REQUEST_CODE_OPEN = 200
        internal const val REQUEST_CODE_STOP = 201

        const val ACTION_START = "com.mobiinfer.demo.action.IMAGE_API_START"
        const val ACTION_STOP = "com.mobiinfer.demo.action.IMAGE_API_STOP"
        const val EXTRA_PORT = "port"
        const val EXTRA_ENDPOINT = "endpoint"
        const val EXTRA_MODEL_NAME = "model_name"
        const val EXTRA_LAN_ENABLED = "lan_enabled"

        internal const val WAKE_LOCK_TAG = "MobiInfer:ImageApiWakeLock"
        internal const val WIFI_LOCK_TAG = "MobiInfer:ImageApiWifiLock"
        internal const val WAKE_LOCK_TIMEOUT_MS = 24L * 60 * 60 * 1000L
        internal const val NOTIFICATION_UPDATE_MIN_INTERVAL_MS = 1500L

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

        fun start(
            context: Context,
            port: Int,
            endpoint: String,
            modelName: String,
            lanEnabled: Boolean,
        ) {
            if (!ModelPrefsStore.isValidLocalApiPort(port)) return
            val appCtx = context.applicationContext
            ensureNotificationChannel(appCtx)
            val intent = Intent(appCtx, ImageApiForegroundService::class.java).apply {
                action = ACTION_START
                putExtra(EXTRA_PORT, port)
                putExtra(EXTRA_ENDPOINT, endpoint)
                putExtra(EXTRA_MODEL_NAME, modelName)
                putExtra(EXTRA_LAN_ENABLED, lanEnabled)
            }
            try {
                ContextCompat.startForegroundService(appCtx, intent)
            } catch (e: Exception) {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                    e is ForegroundServiceStartNotAllowedException
                ) {
                    Log.w(TAG, "Foreground service start blocked by background restriction for Image API", e)
                } else {
                    Log.w(TAG, "Unable to start Image API foreground service: ${e.javaClass.simpleName}: ${e.message}")
                }
            }
        }

        fun stop(context: Context) {
            val appCtx = context.applicationContext
            try {
                appCtx.stopService(Intent(appCtx, ImageApiForegroundService::class.java))
            } catch (e: Exception) {
                Log.w(TAG, "Unable to stop Image API foreground service: ${e.message}")
            }
        }

        private fun ensureNotificationChannel(context: Context) {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
            val nm = ContextCompat.getSystemService(context, NotificationManager::class.java)
                ?: return
            if (nm.getNotificationChannel(CHANNEL_ID) != null) return
            val channel = NotificationChannel(
                CHANNEL_ID,
                context.getString(R.string.image_api_notification_channel_name),
                NotificationManager.IMPORTANCE_LOW,
            ).apply {
                description = context.getString(R.string.image_api_notification_channel_desc)
                setShowBadge(false)
                enableVibration(false)
                setSound(null, null)
            }
            nm.createNotificationChannel(channel)
        }
    }
}
