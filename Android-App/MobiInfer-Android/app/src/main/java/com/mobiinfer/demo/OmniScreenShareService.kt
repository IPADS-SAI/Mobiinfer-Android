package com.mobiinfer.demo

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.Looper
import androidx.annotation.MainThread

/** Holds the foreground service types for one live call or screen capture. */
class OmniScreenShareService : Service() {
    private var ownedRequestId: Int? = null

    override fun onCreate() {
        super.onCreate()
        ownedRequestId = (requests.request ?: cancelledStart)?.id
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val id = intent?.getIntExtra(EXTRA_REQUEST_ID, 0)
        val cancelled = cancelledStart
        if (cancelled != null && id == cancelled.id) {
            ownedRequestId = id
            cancelledStart = null
            promote(cancelled)
            return START_NOT_STICKY
        }
        val current = requests.request
        if (current == null) {
            stopSelf(startId)
            return START_NOT_STICKY
        }
        // A previous session's start or notification action can arrive after a restart.
        if (intent?.getIntExtra(EXTRA_REQUEST_ID, 0) != current.id) return START_NOT_STICKY

        ownedRequestId = current.id
        when (intent.action) {
            ACTION_START_SCREEN_SHARE -> promote(current)
            ACTION_STOP_SCREEN_SHARE -> stopForegroundRequest(current.id) { stopSelf(startId) }
        }
        return START_NOT_STICKY
    }

    private fun stopForegroundRequest(requestId: Int?, stopService: () -> Unit) {
        requests.stopForeground(requestId) {
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopService()
        }
    }

    private fun promote(current: Request) {
        if (requests.foregroundRequest === current) return
        val ready = current.onReady
        current.onReady = null
        val hasMicFgs = try {
            val notification = buildNotification(current)
            val projection = ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
            val microphone = ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
            val hasMic = checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
            when {
                !current.shareScreen && Build.VERSION.SDK_INT >= 30 -> {
                    startForeground(NOTIFICATION_ID, notification, microphone)
                    true
                }
                current.shareScreen && Build.VERSION.SDK_INT >= 34 && hasMic ->
                    promoteProjectionWithMicrophone { types ->
                        startForeground(NOTIFICATION_ID, notification, types)
                    }
                current.shareScreen && Build.VERSION.SDK_INT >= 29 -> {
                    startForeground(NOTIFICATION_ID, notification, projection)
                    false
                }
                else -> {
                    startForeground(NOTIFICATION_ID, notification)
                    false
                }
            }
        } catch (error: RuntimeException) {
            if (requests.request === current) requests.request = null
            if (requests.request == null) stopSelf()
            ready?.invoke(Result.failure(error))
            return
        }
        if (ready == null) {
            // A cancelled start still has to satisfy startForegroundService's promotion contract.
            if (requests.request == null) {
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
            }
            return
        }
        requests.foregroundRequest = current
        ready(Result.success(hasMicFgs))
    }

    override fun onTaskRemoved(rootIntent: Intent?) {
        stopForegroundRequest(ownedRequestId) { stopSelf() }
        super.onTaskRemoved(rootIntent)
    }

    override fun onDestroy() {
        if (requests.foregroundRequest?.id == ownedRequestId) requests.foregroundRequest = null
        if (cancelledStart?.id == ownedRequestId) cancelledStart = null
        try {
            val pending = requests.request
            if (pending != null && pending.id == ownedRequestId) {
                requests.request = null
                val ready = pending.onReady
                pending.onReady = null
                val stopped = pending.onStopped
                pending.onStopped = null
                if (ready != null) ready(Result.failure(IllegalStateException("Call service stopped")))
                else stopped?.invoke()
            }
        } finally {
            super.onDestroy()
        }
    }

    @Suppress("DEPRECATION")
    private fun buildNotification(current: Request): Notification {
        val requestId = current.id
        val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            getSystemService(NotificationManager::class.java).createNotificationChannel(
                NotificationChannel(
                    CHANNEL_ID,
                    getString(R.string.omni_screen_share_channel),
                    NotificationManager.IMPORTANCE_LOW,
                ),
            )
            Notification.Builder(this, CHANNEL_ID)
        } else {
            Notification.Builder(this).setPriority(Notification.PRIORITY_LOW)
        }
        val stopIntent = Intent(this, OmniScreenShareService::class.java)
            .setAction(ACTION_STOP_SCREEN_SHARE)
            .putExtra(EXTRA_REQUEST_ID, requestId)
        val stopAction = PendingIntent.getService(this, requestId, stopIntent, PendingIntent.FLAG_IMMUTABLE)
        val returnIntent = Intent(this, MainActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_REORDER_TO_FRONT)
        val returnAction = PendingIntent.getActivity(this, requestId, returnIntent, PendingIntent.FLAG_IMMUTABLE)
        return builder
            .setSmallIcon(if (current.shareScreen) R.drawable.ic_screen_share else R.drawable.ic_call)
            .setContentTitle(getString(if (current.shareScreen) R.string.omni_screen_share_active else R.string.omni_pill_mode_voice))
            .setContentIntent(returnAction)
            .setCategory(Notification.CATEGORY_SERVICE)
            .setVisibility(Notification.VISIBILITY_PRIVATE)
            .setOngoing(true)
            .setShowWhen(false)
            .addAction(
                Notification.Action.Builder(
                    null,
                    getString(if (current.shareScreen) R.string.omni_screen_share_stop else R.string.omni_pill_hangup),
                    stopAction,
                ).build(),
            )
            .build()
    }

    internal class Request(
        val id: Int,
        val shareScreen: Boolean,
        var onStopped: (() -> Unit)?,
        var onReady: ((Result<Boolean>) -> Unit)?,
    )

    internal class ForegroundRequests {
        var request: Request? = null
        var foregroundRequest: Request? = null

        fun stopForeground(requestId: Int?, stopService: () -> Unit) {
            val current = request ?: return
            if (foregroundRequest !== current || current.id != requestId) return

            foregroundRequest = null
            request = null
            val stopped = current.onStopped
            current.onStopped = null
            stopService()
            stopped?.invoke()
        }
    }

    companion object {
        const val ACTION_STOP_SCREEN_SHARE = "com.mobiinfer.demo.action.STOP_SCREEN_SHARE"

        private const val ACTION_START_SCREEN_SHARE = "com.mobiinfer.demo.action.START_SCREEN_SHARE"
        private const val EXTRA_REQUEST_ID = "screen_share_request_id"
        private const val CHANNEL_ID = "omni_screen_share"
        private const val NOTIFICATION_ID = 0x5343

        // Accessed only on the main thread. Callbacks are cleared on completion or cancellation.
        private var nextRequestId = 0
        private val requests = ForegroundRequests()
        private var cancelledStart: Request? = null

        internal fun promoteProjectionWithMicrophone(start: (Int) -> Unit): Boolean {
            val projection = ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
            val microphone = ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
            return try {
                start(projection or microphone)
                true
            } catch (_: SecurityException) {
                start(projection)
                false
            }
        }

        /**
         * Call after receiving successful capture consent. [onReady] receives success only after
         * foreground promotion, with a Boolean indicating whether the microphone type was promoted.
         * Both callbacks run on the main thread and are scoped to this start.
         */
        @MainThread
        fun startAndAwaitForeground(
            context: Context,
            shareScreen: Boolean = true,
            onStopped: () -> Unit = {},
            onReady: (Result<Boolean>) -> Unit,
        ) {
            check(Looper.myLooper() == Looper.getMainLooper())
            if (requests.request != null || cancelledStart != null) {
                onReady(Result.failure(IllegalStateException("Screen sharing is already requested")))
                return
            }

            val appContext = context.applicationContext
            val current = Request(++nextRequestId, shareScreen, onStopped, onReady)
            val intent = Intent(appContext, OmniScreenShareService::class.java)
                .setAction(ACTION_START_SCREEN_SHARE)
                .putExtra(EXTRA_REQUEST_ID, current.id)
            requests.request = current
            try {
                val component = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    appContext.startForegroundService(intent)
                } else {
                    appContext.startService(intent)
                }
                checkNotNull(component) { "Screen sharing service could not be started" }
            } catch (error: RuntimeException) {
                requests.request = null
                onReady(Result.failure(error))
            }
        }

        @MainThread
        fun stop(context: Context) {
            check(Looper.myLooper() == Looper.getMainLooper())
            val current = requests.request ?: return
            val ready = current.onReady
            val stopped = current.onStopped
            current.onReady = null
            current.onStopped = null
            requests.request = null
            if (ready != null) {
                cancelledStart = current
                ready(Result.failure(IllegalStateException("Screen sharing start was cancelled")))
                return
            }
            val appContext = context.applicationContext
            appContext.stopService(Intent(appContext, OmniScreenShareService::class.java))
            stopped?.invoke()
        }
    }
}
