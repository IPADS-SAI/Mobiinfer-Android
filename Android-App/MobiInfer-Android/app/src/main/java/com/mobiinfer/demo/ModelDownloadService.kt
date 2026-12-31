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
import android.widget.Toast
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.roundToInt

/**
 * Foreground service that runs [ModelDownloader.downloadModels] outside the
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

    private enum class StopMode { KEEP, DISCARD }

    private class Download(val modelId: String, val backend: RuntimeBackend, val notificationId: Int) {
        val notifications = newNotificationQueue()
        var job: Job? = null
        var stopRequested: StopMode? = null
        var installing = false
        var cleaning = false
        var progress = LlamaEngine.Companion.DownloadProgress("", 0L, 0L)
    }

    private val scope = CoroutineScope(Dispatchers.Main.immediate + SupervisorJob())
    private val downloads = linkedMapOf<String, Download>()
    private var wakeLock: PowerManager.WakeLock? = null
    private var foregroundId: Int? = null
    private var lastStartId = 0
    private var closing = false

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        ensureNotificationChannel(this)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        lastStartId = startId
        val action = intent?.action
        val modelId = intent?.getStringExtra(EXTRA_MODEL_ID)
        val backend = intent?.getStringExtra(EXTRA_BACKEND)?.let { name ->
            RuntimeBackend.entries.firstOrNull { it.name == name }
        } ?: LlamaEngine.getActiveBackend()
        if (closing) {
            if (action == ACTION_START && modelId != null && modelId !in downloads) {
                ModelDownloadController.markFailed(modelId, getString(R.string.update_download_failed))
            }
            stopSelfResult(startId)
            return START_NOT_STICKY
        }
        if (action == ACTION_PAUSE || action == ACTION_CANCEL || action == ACTION_DISCARD) {
            val download = modelId?.let(downloads::get)
            val notificationId = intent?.getIntExtra(EXTRA_NOTIFICATION_ID, 0) ?: 0
            // A stale PendingIntent must not stop a resumed download of the same model.
            if (download != null && (notificationId == 0 || notificationId == download.notificationId)) {
                requestStop(download, if (action == ACTION_DISCARD) StopMode.DISCARD else StopMode.KEEP)
            } else if (download == null && action == ACTION_DISCARD && notificationId == 0 && modelId != null) {
                val message = getString(R.string.model_download_discarding)
                if (ModelDownloadController.reserveDiscard(modelId, message)) {
                    val paused = Download(modelId, backend, nextNotificationId.getAndIncrement())
                    paused.stopRequested = StopMode.DISCARD
                    paused.progress = paused.progress.copy(message = message)
                    startForegroundDownload(paused)
                    paused.job = scope.launch { finishDownload(paused, discardDownload(paused)) }
                }
            }
            if (downloads.isEmpty()) stopSelfResult(startId)
            return START_NOT_STICKY
        }
        if (modelId == null) {
            if (downloads.isEmpty()) stopSelfResult(startId)
            return START_NOT_STICKY
        }
        if (downloads.containsKey(modelId)) return START_NOT_STICKY

        val download = Download(modelId, backend, nextNotificationId.getAndIncrement())
        LlamaEngine.resumeRequested(modelId)
        ModelDownloadController.markStarted(modelId)
        startForegroundDownload(download)
        download.job = scope.launch { runDownload(download) }
        return START_NOT_STICKY
    }

    private fun startForegroundDownload(download: Download) {
        downloads[download.modelId] = download
        val first = foregroundId == null
        download.notifications.start(download.notificationId) {
            if (first) notificationManager()?.cancel(RESULT_NOTIFICATION_ID)
        }
        if (first) {
            promoteToForeground(download)
        } else {
            postProgress(download)
        }
        acquireWakeLock()
    }

    private suspend fun runDownload(download: Download) {
        val modelId = download.modelId
        var result: String? = null
        try {
            val model = ModelInfo.findModelFor(modelId, download.backend)
                ?: throw IllegalStateException("Model '$modelId' is not supported on backend ${download.backend}")
            require(!model.isLocal)
            withContext(Dispatchers.IO) {
                StoragePreflight.reserveModelDownload(applicationContext, model).use { reservation ->
                    LlamaEngine.getInstanceOrNull()?.releaseModelForDownload(modelId)
                    ModelDownloader.downloadModels(applicationContext, model, reservation = reservation, beforeInstall = {
                        withContext(Dispatchers.Main.immediate) {
                            if (download.stopRequested != null) throw CancellationException("Model download stopped")
                            download.installing = true
                            markFinalizing(download, getString(R.string.model_download_installing))
                        }
                    }) { progress ->
                        scope.launch {
                            if (downloads[modelId] !== download || download.stopRequested != null || download.installing) {
                                return@launch
                            }
                            download.progress = progress
                            ModelDownloadController.publishProgress(modelId, progress.message, progress.fraction)
                            postProgress(download)
                        }
                    }
                }
            }
            if (download.stopRequested == null) {
                ModelDownloadController.markCompleted(modelId)
                result = LocaleManager.localizedContext(this).getString(R.string.download_complete_short)
            }
        } catch (e: CancellationException) {
            if (download.stopRequested == null) download.stopRequested = StopMode.KEEP
            Log.i(TAG, "Download paused/cancelled: $modelId")
        } catch (e: Exception) {
            val locCtx = LocaleManager.localizedContext(this)
            val failure = DownloadCleanupHelper.failureText(
                e,
                notification = locCtx.getString(R.string.update_download_failed),
                outOfSpace = locCtx.getString(R.string.download_failed_out_of_space),
            )
            Log.e(TAG, "Download failed: ${failure.detail}")
            if (download.stopRequested == null) {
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
            if (downloads[modelId] === download) {
                when (download.stopRequested) {
                    StopMode.DISCARD -> result = discardDownload(download)
                    StopMode.KEEP -> markPaused(download)
                    null -> Unit
                }
                finishDownload(download, result)
            }
        }
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        Log.w(TAG, "Download service timed out (startId=$startId, type=$fgsType)")
        // Android requires the foreground service to stop within its grace period.
        abandonDownloads()
        stopSelf()
    }

    private fun requestStop(download: Download, stop: StopMode) {
        if (download.installing || download.cleaning || download.stopRequested == StopMode.DISCARD ||
            download.stopRequested == stop
        ) return
        download.stopRequested = stop
        val message = when (stop) {
            StopMode.KEEP -> R.string.model_download_stopping
            StopMode.DISCARD -> R.string.model_download_discarding
        }
        markFinalizing(download, getString(message))
        LlamaEngine.flagDownloadStop(download.modelId)
        download.job?.cancel()
    }

    private fun markFinalizing(download: Download, message: String) {
        download.progress = download.progress.copy(message = message)
        ModelDownloadController.markFinalizing(download.modelId, message)
        if (!closing) postProgress(download)
    }

    private fun markPaused(download: Download) {
        val progress = download.progress
        ModelDownloadController.markPaused(
            download.modelId,
            LlamaEngine.pausedDownloadProgress(this, progress.downloadedBytes, progress.totalBytes)
        )
    }

    private suspend fun discardDownload(download: Download): String = withContext(NonCancellable) {
        download.cleaning = true
        val modelId = download.modelId
        val locCtx = LocaleManager.localizedContext(this@ModelDownloadService)
        try {
            val model = requireNotNull(ModelInfo.findModelFor(modelId, download.backend, includeRetired = true))
            val removed = ModelDownloader.discardDownload(applicationContext, model)
            ModelDownloadController.markCancelled(modelId, discardedFiles = removed)
            locCtx.getString(if (removed) R.string.model_download_discarded else R.string.toast_no_files_to_delete)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "Could not discard staged download for $modelId", e)
            val message = locCtx.getString(R.string.model_download_discard_failed)
            ModelDownloadController.markFailed(modelId, message)
            message
        }
    }

    private fun finishDownload(download: Download, result: String?) {
        downloads.remove(download.modelId)
        if (closing) return
        if (foregroundId == download.notificationId) {
            val next = downloads.values.firstOrNull()
            if (next == null) {
                foregroundId = null
                stopForeground(STOP_FOREGROUND_REMOVE)
            } else {
                promoteToForeground(next)
            }
        }
        removeNotification(download, result)
        if (downloads.isEmpty()) {
            releaseWakeLock()
            stopSelfResult(lastStartId)
        }
    }

    private fun abandonDownloads() {
        if (closing) return
        closing = true
        downloads.values.toList().forEach { download ->
            if (download.stopRequested == null) requestStop(download, StopMode.KEEP)
            removeNotification(download, null)
        }
        if (foregroundId != null) {
            foregroundId = null
            stopForeground(STOP_FOREGROUND_REMOVE)
        }
        releaseWakeLock()
    }

    override fun onDestroy() {
        abandonDownloads()
        scope.coroutineContext[Job]?.cancel()
        super.onDestroy()
    }

    private fun notificationFor(download: Download): Notification {
        val progress = download.progress
        return buildNotification(
            progress.message.ifEmpty { getString(R.string.download_preparing) },
            progress.fraction.takeIf { progress.totalBytes > 0 },
            download.notificationId,
            download.modelId,
            canStop = download.stopRequested == null && !download.installing,
        )
    }

    private fun promoteToForeground(download: Download) {
        val id = download.notificationId
        val notification = notificationFor(download)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(id, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } else {
            startForeground(id, notification)
        }
        foregroundId = id
    }

    private fun postProgress(download: Download) {
        val notification = notificationFor(download)
        download.notifications.progress(download.notificationId) {
            notificationManager()?.notify(download.notificationId, notification)
        }
    }

    private fun removeNotification(download: Download, result: String?) {
        download.notifications.stop(download.notificationId) {
            val manager = notificationManager() ?: return@stop
            manager.cancel(download.notificationId)
            if (result != null) {
                manager.notify(RESULT_NOTIFICATION_ID, buildNotification(result, null, null))
            }
        }
    }

    private fun notificationManager() = ContextCompat.getSystemService(this, NotificationManager::class.java)

    private fun buildNotification(
        message: String,
        fraction: Float?,
        id: Int?,
        modelId: String? = null,
        canStop: Boolean = false,
    ): Notification {
        val openIntent = Intent(this, ModelManagerActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP
        }
        val contentPi = PendingIntent.getActivity(
            this,
            0,
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val modelName = ModelInfo.ALL_KNOWN_MODELS.firstOrNull { it.id == modelId }?.displayName
        val builder = NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle(modelName ?: getString(R.string.notification_download_title))
            .setContentText(message)
            .setStyle(NotificationCompat.BigTextStyle().bigText(message))
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setOngoing(id != null)
            .setAutoCancel(id == null)
            .setOnlyAlertOnce(true)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .setContentIntent(contentPi)

        if (id != null && canStop) {
            val pausePi = PendingIntent.getService(
                this,
                id,
                Intent(this, ModelDownloadService::class.java).apply {
                    action = ACTION_PAUSE
                    putExtra(EXTRA_NOTIFICATION_ID, id)
                    putExtra(EXTRA_MODEL_ID, modelId)
                },
                PendingIntent.FLAG_IMMUTABLE
            )
            val cancelPi = PendingIntent.getActivity(
                this,
                id,
                Intent(this, ModelManagerActivity::class.java).apply {
                    flags = Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP
                    putExtra(EXTRA_NOTIFICATION_ID, id)
                    putExtra(EXTRA_STOP_MODEL_ID, modelId)
                },
                PendingIntent.FLAG_IMMUTABLE
            )
            builder.addAction(
                android.R.drawable.ic_media_pause,
                getString(R.string.model_pause),
                pausePi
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
        val lock = wakeLock ?: run {
            val pm = ContextCompat.getSystemService(this, PowerManager::class.java) ?: return
            pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "MiniCPMV:ModelDownload").apply {
                setReferenceCounted(false)
            }.also { wakeLock = it }
        }
        // PARTIAL_WAKE_LOCK keeps the CPU running with the screen off, but
        // *not* the radio - that's fine, OkHttp/HttpURLConnection only need
        // the CPU awake to drive the socket; the modem stays in low power.
        // 30 minute hard timeout as a safety belt against leaks: a typical
        // download is well under that.
        if (lock.isHeld) lock.release()
        lock.acquire(30 * 60 * 1000L)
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
        internal const val EXTRA_NOTIFICATION_ID = "download_notification_id"
        internal const val EXTRA_STOP_MODEL_ID = "stop_model_id"
        private const val EXTRA_BACKEND = "backend"
        // Unique across service recreation. Keep progress IDs separate from
        // the reusable, dismissible completion/failure notification.
        private val nextNotificationId = AtomicInteger(kotlin.random.Random.nextInt(0x2000_0000, 0x4000_0000))
        private val notificationWorker = Executors.newSingleThreadScheduledExecutor()
        private fun newNotificationQueue() = DownloadNotificationQueue { delayMs, task ->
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
        private const val ACTION_DISCARD = "com.mobiinfer.demo.action.DOWNLOAD_DISCARD"
        const val EXTRA_MODEL_ID = "model_id"

        fun start(context: Context, modelId: String, backend: RuntimeBackend = LlamaEngine.getActiveBackend()) {
            if (ModelInfo.findModelFor(modelId, backend)?.isLocal == true) return
            if (!ModelDownloadController.reserveStart(modelId, context.getString(R.string.toast_please_wait_model))) return
            val intent = Intent(context, ModelDownloadService::class.java).apply {
                action = ACTION_START
                putExtra(EXTRA_MODEL_ID, modelId)
                putExtra(EXTRA_BACKEND, backend.name)
            }
            try {
                ensureNotificationChannel(context)
                ContextCompat.startForegroundService(context, intent)
            } catch (e: RuntimeException) {
                Log.e(TAG, "Could not start model download: $modelId", e)
                val message = e.localizedMessage ?: context.getString(R.string.update_download_failed)
                ModelDownloadController.markFailed(modelId, message, AppError.DownloadFailed(message))
            }
        }

        fun pause(context: Context, modelId: String, expectedNotificationId: Int = 0) {
            sendStop(context, ACTION_PAUSE, modelId, expectedNotificationId)
        }

        fun discard(context: Context, model: ModelInfo, expectedNotificationId: Int = 0): Boolean {
            val backend = LlamaEngine.backendFor(model.id)
            if (RuntimeModelCompatibility.transferTarget(model, backend, includeRetired = true) == null) return false
            return discard(context, model.id, expectedNotificationId, backend)
        }

        internal fun discard(
            context: Context,
            modelId: String,
            expectedNotificationId: Int = 0,
            backend: RuntimeBackend,
        ): Boolean = sendStop(context, ACTION_DISCARD, modelId, expectedNotificationId, backend)

        private fun sendStop(
            context: Context,
            command: String,
            modelId: String,
            expectedNotificationId: Int,
            backend: RuntimeBackend? = null,
        ): Boolean {
            val intent = Intent(context, ModelDownloadService::class.java).apply {
                action = command
                putExtra(EXTRA_MODEL_ID, modelId)
                putExtra(EXTRA_NOTIFICATION_ID, expectedNotificationId)
                backend?.let { putExtra(EXTRA_BACKEND, it.name) }
            }
            return try {
                context.startService(intent)
                true
            } catch (e: RuntimeException) {
                Log.e(TAG, "Could not send download stop command for $modelId", e)
                Toast.makeText(context, R.string.toast_please_wait_model, Toast.LENGTH_SHORT).show()
                false
            }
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
 * Activity (or other UI) collects [statuses] to render progress; the service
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
        data class Running(
            val modelId: String,
            val message: String,
            val fraction: Float,
            val canStop: Boolean = true,
        ) : Status()
        data class Paused(val modelId: String, val progress: LlamaEngine.Companion.DownloadProgress) : Status()
        data class Completed(val modelId: String) : Status()
        data class Cancelled(val modelId: String, val discardedFiles: Boolean = true) : Status()
        data class Failed(
            val modelId: String,
            val message: String,
            val error: AppError? = null,
        ) : Status()

    }

    private val _statuses = MutableStateFlow<Map<String, Status>>(emptyMap())
    val statuses: StateFlow<Map<String, Status>> = _statuses.asStateFlow()
    private val deleting = hashSetOf<String>()

    val isRunning: Boolean
        get() = _statuses.value.values.any { it is Status.Running }

    fun statusFor(modelId: String): Status = _statuses.value[modelId] ?: Status.Idle

    fun isRunning(modelId: String): Boolean = statusFor(modelId) is Status.Running

    @Synchronized
    internal fun isChangingModelFiles(modelId: String): Boolean = isRunning(modelId) || modelId in deleting

    @Synchronized
    internal fun reserveStart(modelId: String, blockedMessage: String? = null): Boolean {
        if (modelId in deleting) {
            if (blockedMessage != null) markFailed(modelId, blockedMessage)
            return false
        }
        if (isRunning(modelId)) return false
        markStarted(modelId)
        return true
    }

    @Synchronized
    internal fun reserveDelete(modelId: String): Boolean = !isRunning(modelId) && deleting.add(modelId)

    @Synchronized
    internal fun reserveDiscard(modelId: String, message: String): Boolean {
        if (modelId in deleting || isRunning(modelId)) return false
        setStatus(modelId, Status.Running(modelId, message, 0f, canStop = false))
        return true
    }

    @Synchronized
    internal fun releaseDelete(modelId: String) {
        deleting.remove(modelId)
    }

    internal fun markStarted(modelId: String) {
        setStatus(modelId, Status.Running(modelId, "", 0f))
    }

    internal fun publishProgress(modelId: String, message: String, fraction: Float) {
        _statuses.update { current ->
            val status = current[modelId] as? Status.Running
            if (status?.canStop == true) {
                current + (modelId to status.copy(message = message, fraction = fraction))
            } else current
        }
    }

    internal fun markFinalizing(modelId: String, message: String) {
        _statuses.update { current ->
            val status = current[modelId] as? Status.Running
            if (status != null) {
                current + (modelId to status.copy(message = message, canStop = false))
            } else current
        }
    }

    internal fun markCompleted(modelId: String) {
        setStatus(modelId, Status.Completed(modelId))
    }

    internal fun markFailed(modelId: String, reason: String, error: AppError? = null) {
        setStatus(modelId, Status.Failed(modelId, reason, error))
    }

    internal fun markPaused(modelId: String, progress: LlamaEngine.Companion.DownloadProgress) {
        setStatus(modelId, Status.Paused(modelId, progress))
    }

    internal fun markCancelled(modelId: String, discardedFiles: Boolean = true) {
        setStatus(modelId, Status.Cancelled(modelId, discardedFiles))
    }

    internal fun clearTerminal(modelId: String) {
        _statuses.update { current ->
            if (current[modelId] is Status.Running) current else current - modelId
        }
    }

    private fun setStatus(modelId: String, status: Status) {
        _statuses.update { it + (modelId to status) }
    }
}
