package com.mobiinfer.demo

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.ComponentName
import android.content.Intent
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.annotation.MainThread
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import kotlinx.coroutines.Job

class GenerationForegroundService : Service() {
    override fun onBind(intent: Intent?): IBinder? = null

    private var latestStartId = 0

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        latestStartId = startId
        if (intent?.action == ACTION_STOP) {
            cancelActiveWork()
            if (!isActive()) stopIfIdle()
            return START_NOT_STICKY
        }

        // A very short job can finish before this command arrives. Promote
        // even in that case to satisfy Android's startForegroundService contract.
        instance = this
        val promoted = runCatchingNonCancellation {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                getSystemService(NotificationManager::class.java)?.createNotificationChannel(
                    NotificationChannel(
                        CHANNEL_ID, getString(R.string.generation_notification_channel),
                        NotificationManager.IMPORTANCE_LOW,
                    )
                )
            }
            val notification = buildNotification()
            val type = LocalApiForegroundPolicy.foregroundServiceTypeForSdk(Build.VERSION.SDK_INT)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                startForeground(NOTIFICATION_ID, notification, type)
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
        }.onFailure { Log.w(TAG, "Couldn't promote generation service", it) }.isSuccess
        if (!promoted || !isActive()) stopServiceInstance()
        return START_NOT_STICKY
    }

    override fun onTaskRemoved(rootIntent: Intent?) {
        // The HTP guard service owns bounded native teardown.
        cancelActiveWork()
        super.onTaskRemoved(rootIntent)
    }

    override fun onDestroy() {
        clearInstance()
        super.onDestroy()
    }

    private fun clearInstance() {
        if (instance === this) {
            instance = null
            policy.foregroundStopped()
        }
    }

    private fun stopIfIdle() {
        if (!isActive()) stopServiceInstance()
    }

    private fun stopServiceInstance() {
        clearInstance()
        runCatchingNonCancellation {
            ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        }.onFailure { Log.w(TAG, "Couldn't remove generation notification", it) }
        stopSelf(latestStartId)
    }

    private fun buildNotification(): Notification {
        val flags = PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        val open = PendingIntent.getActivity(
            this, 0, Intent.makeMainActivity(ComponentName(this, MainActivity::class.java)), flags,
        )
        val stop = PendingIntent.getService(
            this, 0, Intent(this, GenerationForegroundService::class.java).setAction(ACTION_STOP), flags,
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.stat_notify_sync)
            .setContentTitle(getString(R.string.generation_notification_title))
            .setContentText(getString(R.string.generation_notification_text))
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .setContentIntent(open)
            .addAction(android.R.drawable.ic_menu_close_clear_cancel, getString(R.string.generation_notification_stop), stop)
            .build()
    }

    companion object {
        private const val TAG = "GenerationService"
        private const val CHANNEL_ID = "generation_background"
        private const val NOTIFICATION_ID = 0xA9_30
        private const val ACTION_STOP = "com.mobiinfer.demo.action.STOP_GENERATION"
        private val policy = GenerationForegroundServicePolicy()
        private val mainHandler by lazy { Handler(Looper.getMainLooper()) }
        private var instance: GenerationForegroundService? = null

        internal fun isActive(): Boolean = policy.isActive()

        /** Register a lazy job before starting it, including jobs that can hand off to other work. */
        @MainThread
        internal fun track(
            activity: ComponentActivity,
            task: GenerationForegroundServicePolicy.Task,
            job: Job,
            stop: () -> Unit = { job.cancel() },
        ) {
            val wasActive = isActive()
            val token = policy.acquire(task, stop)
            if (!wasActive) HtpLifecycleDefenseManager.onGenerationStateChanged()
            ensureForegroundIfActive(activity)
            // Completion also covers a lazy job cancelled before entering its body.
            job.invokeOnCompletion {
                onMain {
                    if (policy.release(token)) {
                        instance?.stopIfIdle()
                        HtpLifecycleDefenseManager.onGenerationStateChanged()
                    }
                }
            }
        }

        /**
         * Opportunistically promotes the service when active work is running and
         * an earlier start was skipped or failed during a background race.
         * No-op if already promoted or idle.
         */
        @MainThread
        internal fun ensureForegroundIfActive(
            activity: ComponentActivity,
            requireStartedLifecycle: Boolean = true,
        ) {
            if (!isActive() || activity.isFinishing || activity.isDestroyed) return
            if (requireStartedLifecycle && !activity.lifecycle.currentState.isAtLeast(Lifecycle.State.STARTED)) {
                return
            }
            val context = activity.applicationContext
            policy.requestForeground {
                ContextCompat.startForegroundService(
                    context, Intent(context, GenerationForegroundService::class.java)
                )
            }.onFailure { Log.w(TAG, "Couldn't start generation service", it) }
        }

        internal fun cancelActiveWork() = onMain {
            policy.requestStop { Log.w(TAG, "Couldn't cancel generation", it) }
        }

        private fun onMain(block: () -> Unit) {
            if (Looper.myLooper() == Looper.getMainLooper()) block() else mainHandler.post { block() }
        }
    }
}
