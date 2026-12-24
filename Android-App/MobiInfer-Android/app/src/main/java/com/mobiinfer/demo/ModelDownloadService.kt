package com.mobiinfer.demo

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.roundToInt

/**
 * Foreground service that runs [LlamaEngine.downloadModels] outside the
 * Activity's lifecycle. Survives:
 *   - user switching to another app
 *   - the screen turning off (Doze still throttles network somewhat, but the
 *     PARTIAL_WAKE_LOCK keeps the CPU awake long enough to keep the socket
 *     alive; combined with the HTTP Range resume in LlamaEngine that's
 *     enough to make multi-GB downloads reliable)
 *   - Activity being destroyed (we're a service, not bound to it)
 *
 * Coordinates with the UI through [ModelDownloadController] (a simple
 * StateFlow singleton) - we deliberately don't expose a binder so observing
 * the service requires no IPC plumbing in the Activity.
 */
class ModelDownloadService : Service() {

    private val scope = CoroutineScope(Dispatchers.Main.immediate + SupervisorJob())
    private var downloadJob: Job? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private var currentModelId: String? = null
    private var activeStartId: Int? = null
    private var foregroundId: Int? = null
    private var lastProgress = LlamaEngine.Companion.DownloadProgress("", 0L, 0L)

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        ensureNotificationChannel(this)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val action = intent?.action ?: ACTION_START
        // A queued PendingIntent from a paused or finished notification must
        // never cancel a later download, even when the model is the same.
        if (action == ACTION_CANCEL && intent?.hasExtra(EXTRA_NOTIFICATION_ID) == true &&
            intent.getIntExtra(EXTRA_NOTIFICATION_ID, 0) != foregroundId
        ) {
            if (foregroundId == null) stopSelf(startId)
            return START_NOT_STICKY
        }

        if (action == ACTION_PAUSE || action == ACTION_CANCEL) {
            stopDownload(cancel = action == ACTION_CANCEL)
            return START_NOT_STICKY
        }

        val modelId = intent?.getStringExtra(EXTRA_MODEL_ID)
        if (modelId == null) {
            Log.w(TAG, "No model id supplied")
            stopSelf()
            return START_NOT_STICKY
        }

        // One download at a time. Same model -> re-attach; different -> ignore.
        if (downloadJob?.isActive == true) {
            if (currentModelId == modelId) {
                startForegroundWithNotification(getString(R.string.status_downloading))
            } else {
                // Tell the user instead of dropping the request silently: the
                // UI would otherwise show "not downloaded" as if the tap did
                // nothing.
                Log.w(TAG, "Download already running for $currentModelId, ignoring $modelId")
                ModelDownloadController.markBusy(modelId, currentModelId ?: "")
            }
            return START_NOT_STICKY
        }

        // Starting a download is an explicit user action (or the chat asking
        // to fetch the image model), so it lifts a previous pause of *this*
        // model. Scoped to modelId on purpose: pausing A and immediately
        // starting B must not clear A's stop marker, or A's loop keeps running
        // and the pause looks ignored. Placed after the busy check so a request
        // that is dropped does not clear anything either.
        LlamaEngine.resumeRequested(modelId)

        currentModelId = modelId
        activeStartId = startId
        lastProgress = LlamaEngine.Companion.DownloadProgress("", 0L, 0L)
        val notificationId = nextNotificationId.getAndIncrement()
        foregroundId = notificationId
        startForegroundWithNotification(getString(R.string.download_preparing))
        notifications.start(notificationId) { notificationManager()?.cancel(RESULT_NOTIFICATION_ID) }
        acquireWakeLock()
        ModelDownloadController.markStarted(modelId)

        downloadJob = scope.launch {
            var result: String? = null
            try {
                LlamaEngine.downloadModels(applicationContext, modelId) { progress ->
                    scope.launch {
                        if (activeStartId != startId) return@launch
                        lastProgress = progress
                        ModelDownloadController.publishProgress(modelId, progress.message, progress.fraction)
                        notifications.progress(notificationId) {
                            notificationManager()?.notify(notificationId,
                                buildNotification(progress.message, progress.fraction, notificationId))
                        }
                    }
                }
                if (activeStartId == startId) {
                    ModelDownloadController.markCompleted(modelId)
                    result = LocaleManager.localizedContext(this@ModelDownloadService).getString(R.string.download_complete_short)
                }
            } catch (e: CancellationException) {
                // Pause/cancel path already updated the controller; keep .tmp
                // so the next start() resumes via HTTP Range.
                Log.i(TAG, "Download paused/cancelled: $modelId")
            } catch (e: Exception) {
                val locCtx = LocaleManager.localizedContext(this@ModelDownloadService)
                val failure = DownloadCleanupHelper.failureText(
                    e,
                    notification = locCtx.getString(R.string.update_download_failed),
                    outOfSpace = locCtx.getString(R.string.download_failed_out_of_space),
                )
                Log.e(TAG, "Download failed: ${failure.detail}")
                if (activeStartId == startId) {
                    val appError = when {
                        DownloadCleanupHelper.isOutOfSpaceError(e) -> AppError.DownloadOutOfSpace
                        AppErrorFormatter.findAppError(e) == AppError.DownloadLockedByOtherProcess ->
                            AppError.DownloadLockedByOtherProcess
                        else -> AppError.DownloadFailed(failure.detail)
                    }
                    ModelDownloadController.markFailed(modelId, failure.detail, appError)
                    result = failure.notification
                }
            } finally {
                // A paused job can finish after a new start for the same ID.
                // Only the owner may release the new session's resources.
                if (activeStartId == startId) {
                    activeStartId = null
                    currentModelId = null
                    releaseWakeLock()
                    stopForegroundCompat(result)
                    stopSelf()
                }
            }
        }
        return START_NOT_STICKY
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        Log.w(TAG, "Download service timed out (startId=$startId, type=$fgsType)")
        // Stop within the OS grace period, without waiting for blocking network I/O.
        stopDownload(cancel = false)
    }

    private fun stopDownload(cancel: Boolean) {
        val modelId = currentModelId ?: ModelDownloadController.runningModelId()
        Log.i(TAG, "Pause/cancel requested (model=$modelId)")
        // Flag the stop *before* cancelling: the job may already be past
        // every suspension point (inside a blocking socket read), and the
        // flag is what keeps it from resuming or reporting completion.
        if (modelId != null) {
            LlamaEngine.flagDownloadStop(modelId)
        }
        activeStartId = null
        currentModelId = null
        downloadJob?.cancel()
        if (modelId != null) {
            if (cancel) {
                ModelDownloadController.markCancelled(modelId)
            } else {
                ModelDownloadController.markPaused(modelId, LlamaEngine.pausedDownloadProgress(
                    this, lastProgress.downloadedBytes, lastProgress.totalBytes
                ))
            }
        }
        releaseWakeLock()
        stopForegroundCompat()
        stopSelf()
    }

    override fun onDestroy() {
        activeStartId = null
        downloadJob?.cancel()
        releaseWakeLock()
        stopForegroundCompat()
        scope.coroutineContext[Job]?.cancel()
        super.onDestroy()
    }

    private fun startForegroundWithNotification(message: String) {
        val id = checkNotNull(foregroundId)
        val notification = buildNotification(message, null, id)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(id, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } else {
            startForeground(id, notification)
        }
    }

    private fun stopForegroundCompat(result: String? = null) {
        val id = foregroundId ?: return
        foregroundId = null
        stopForeground(STOP_FOREGROUND_REMOVE)
        notifications.stop(id) {
            val manager = notificationManager() ?: return@stop
            manager.cancel(id)
            if (result != null) {
                manager.notify(RESULT_NOTIFICATION_ID, buildNotification(result, null, null))
            }
        }
    }

    private fun notificationManager() = ContextCompat.getSystemService(this, NotificationManager::class.java)

    private fun buildNotification(message: String, fraction: Float?, id: Int?): Notification {
        val openIntent = Intent(this, ModelManagerActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP
        }
        val contentPi = PendingIntent.getActivity(
            this,
            0,
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val builder = NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle(getString(R.string.notification_download_title))
            .setContentText(message)
            .setStyle(NotificationCompat.BigTextStyle().bigText(message))
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setOngoing(id != null)
            .setAutoCancel(id == null)
            .setOnlyAlertOnce(true)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .setContentIntent(contentPi)

        if (id != null) {
            val cancelPi = PendingIntent.getService(
                this,
                id,
                Intent(this, ModelDownloadService::class.java).apply {
                    action = ACTION_CANCEL
                    putExtra(EXTRA_NOTIFICATION_ID, id)
                },
                PendingIntent.FLAG_IMMUTABLE
            )
            builder.addAction(
                android.R.drawable.ic_menu_close_clear_cancel,
                getString(R.string.cancel),
                cancelPi
            )
        }

        // Determinate bar once we know the overall fraction; indeterminate
        // (no bar) for the preparing / terminal states where fraction is null.
        if (fraction != null) {
            builder.setProgress(100, (fraction * 100).roundToInt().coerceIn(0, 100), false)
        }

        return builder.build()
    }

    private fun acquireWakeLock() {
        if (wakeLock?.isHeld == true) return
        val pm = ContextCompat.getSystemService(this, PowerManager::class.java) ?: return
        // PARTIAL_WAKE_LOCK keeps the CPU running with the screen off, but
        // *not* the radio - that's fine, OkHttp/HttpURLConnection only need
        // the CPU awake to drive the socket; the modem stays in low power.
        // 30 minute hard timeout as a safety belt against leaks: a typical
        // download is well under that.
        wakeLock = pm.newWakeLock(
            PowerManager.PARTIAL_WAKE_LOCK,
            "MiniCPMV:ModelDownload"
        ).apply {
            setReferenceCounted(false)
            acquire(30 * 60 * 1000L)
        }
    }

    private fun releaseWakeLock() {
        try {
            wakeLock?.takeIf { it.isHeld }?.release()
        } catch (e: Throwable) {
            Log.w(TAG, "WakeLock release failed: ${e.message}")
        }
        wakeLock = null
    }

    companion object {
        private const val TAG = "ModelDownloadService"
        private const val CHANNEL_ID = "model_download"
        private const val RESULT_NOTIFICATION_ID = 0xD0_C1
        private const val EXTRA_NOTIFICATION_ID = "download_notification_id"
        // Unique across service recreation. Keep progress IDs separate from
        // the reusable, dismissible completion/failure notification.
        private val nextNotificationId = AtomicInteger(kotlin.random.Random.nextInt(0x2000_0000, 0x4000_0000))
        private val notificationWorker = Executors.newSingleThreadScheduledExecutor()
        private val notifications = DownloadNotificationQueue { delayMs, task ->
            notificationWorker.schedule({
                try {
                    task()
                } catch (e: RuntimeException) {
                    Log.w(TAG, "Could not update download notification", e)
                }
            }, delayMs, TimeUnit.MILLISECONDS)
        }

        const val ACTION_START = "com.mobiinfer.demo.action.DOWNLOAD_START"
        const val ACTION_CANCEL = "com.mobiinfer.demo.action.DOWNLOAD_CANCEL"
        const val ACTION_PAUSE = "com.mobiinfer.demo.action.DOWNLOAD_PAUSE"
        const val EXTRA_MODEL_ID = "model_id"

        fun start(context: Context, modelId: String) {
            ensureNotificationChannel(context)
            val intent = Intent(context, ModelDownloadService::class.java).apply {
                action = ACTION_START
                putExtra(EXTRA_MODEL_ID, modelId)
            }
            ContextCompat.startForegroundService(context, intent)
        }

        fun pause(context: Context) {
            val intent = Intent(context, ModelDownloadService::class.java).apply {
                action = ACTION_PAUSE
            }
            context.startService(intent)
        }

        fun cancel(context: Context) {
            val intent = Intent(context, ModelDownloadService::class.java).apply {
                action = ACTION_CANCEL
            }
            // Use startService instead of startForegroundService for the
            // cancel signal to avoid a stray foreground transition.
            context.startService(intent)
        }

        private fun ensureNotificationChannel(context: Context) {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.O) return
            val nm = ContextCompat.getSystemService(context, NotificationManager::class.java)
                ?: return
            if (nm.getNotificationChannel(CHANNEL_ID) != null) return
            val channel = NotificationChannel(
                CHANNEL_ID,
                context.getString(R.string.notification_channel_name),
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = context.getString(R.string.notification_channel_desc)
                setShowBadge(false)
            }
            nm.createNotificationChannel(channel)
        }
    }
}

/**
 * Singleton that decouples the service from any specific Activity. The
 * Activity (or other UI) collects [status] to render progress; the service
 * publishes updates via the package-private [publishProgress] / [markFoo]
 * functions.
 *
 * This lives outside the service so that observers don't need to bind to the
 * service or worry about IPC - the JVM-local StateFlow is enough for our
 * single-process app.
 */
object ModelDownloadController {

    sealed class Status {
        object Idle : Status()
        data class Running(val modelId: String, val message: String, val fraction: Float) : Status()
        data class Paused(val modelId: String, val progress: LlamaEngine.Companion.DownloadProgress) : Status()
        data class Completed(val modelId: String) : Status()
        data class Cancelled(val modelId: String) : Status()
        data class Failed(
            val modelId: String,
            val message: String,
            val error: AppError? = null,
        ) : Status()

        /**
         * A start request was dropped because [runningModelId] is already
         * downloading. Carries both ids so the UI can explain why nothing
         * happened; it is transient and never becomes the running state.
         */
        data class Busy(val modelId: String, val runningModelId: String) : Status()
    }

    private val _status = MutableStateFlow<Status>(Status.Idle)
    val status: StateFlow<Status> = _status.asStateFlow()

    // One-shot "this tap did nothing" notices, kept apart from [status] so they
    // cannot replace the live Running state of the download in progress.
    private val _busyEvents = MutableSharedFlow<Status.Busy>(extraBufferCapacity = 4)
    val busyEvents: SharedFlow<Status.Busy> = _busyEvents.asSharedFlow()

    val isRunning: Boolean
        get() = _status.value is Status.Running

    /** Id of the model currently downloading, or null when idle. */
    fun runningModelId(): String? = (_status.value as? Status.Running)?.modelId

    internal fun markStarted(modelId: String) {
        _status.value = Status.Running(modelId, "", 0f)
    }

    internal fun publishProgress(modelId: String, message: String, fraction: Float) {
        val cur = _status.value
        if (cur is Status.Running && cur.modelId == modelId) {
            _status.value = Status.Running(modelId, message, fraction)
        }
    }

    internal fun markCompleted(modelId: String) {
        _status.value = Status.Completed(modelId)
    }

    internal fun markFailed(modelId: String, reason: String, error: AppError? = null) {
        _status.value = Status.Failed(modelId, reason, error)
    }

    internal fun markPaused(modelId: String, progress: LlamaEngine.Companion.DownloadProgress) {
        _status.value = Status.Paused(modelId, progress)
    }

    internal fun markCancelled(modelId: String) {
        _status.value = Status.Cancelled(modelId)
    }

    /**
     * A start request was dropped because another model is downloading.
     *
     * Deliberately published through a separate channel instead of [status]:
     * overwriting the live [Status.Running] would blank the row and the
     * notification of the download that is actually running.
     */
    internal fun markBusy(modelId: String, runningModelId: String) {
        _busyEvents.tryEmit(Status.Busy(modelId, runningModelId))
    }

    /** Drop a terminal state (Completed/Cancelled/Failed/Paused) back to Idle once acknowledged. */
    fun acknowledge() {
        val cur = _status.value
        if (cur is Status.Completed || cur is Status.Cancelled || cur is Status.Failed || cur is Status.Paused) {
            _status.value = Status.Idle
        }
    }
}
