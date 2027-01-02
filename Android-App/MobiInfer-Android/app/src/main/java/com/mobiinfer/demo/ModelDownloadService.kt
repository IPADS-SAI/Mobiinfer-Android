package com.mobiinfer.demo

import android.app.ForegroundServiceStartNotAllowedException
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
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
    private val lifetime = DownloadServiceLifetime(
        budget,
        removeForeground = ::removeForeground,
        stopSelf = { stopSelf(it) },
        cleanup = ::abandonDownloads,
    )
    private val deadline = Runnable { lifetime.onTimeout(lifetime.lastStartId) }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        lifetime.lastStartId = startId
        val action = intent?.action
        val modelId = intent?.getStringExtra(EXTRA_MODEL_ID)
        val ticket = intent?.getIntExtra(EXTRA_TICKET, -1) ?: -1
        val staleStart = action == ACTION_START && !budget.accepts(ticket)
        val blockedDiscard = action == ACTION_DISCARD && budget.blocked && modelId !in downloads
        if (lifetime.closing || staleStart || blockedDiscard) {
            if (lifetime.closing || downloads.isEmpty()) stopSelfResult(startId)
            if (action == ACTION_START && modelId != null && modelId !in downloads) {
                // A fresh user command can reach the old instance between stopSelf and
                // onDestroy. Keep its reservation, but never reuse the retiring scope.
                val deferred = lifetime.deferStart(ticket, intent.getIntExtra(EXTRA_FORWARDED, 0) != 0) {
                    if (budget.accepts(ticket)) {
                        dispatch(applicationContext, modelId, intent, forwarded = true)
                    } else {
                        reportStartFailure(applicationContext, modelId, R.string.model_download_time_limit)
                    }
                }
                if (!deferred) {
                    val reason = if (staleStart) R.string.model_download_time_limit else R.string.update_download_failed
                    reportStartFailure(this, modelId, reason)
                }
            }
            return START_NOT_STICKY
        }
        val backend = intent?.getStringExtra(EXTRA_BACKEND)?.let { name ->
            RuntimeBackend.entries.firstOrNull { it.name == name }
        } ?: LlamaEngine.getActiveBackend()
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
                    if (!startForegroundDownload(paused)) return START_NOT_STICKY
                    paused.job = scope.launch { finishDownload(paused, discardDownload(paused)) }
                }
            }
            if (downloads.isEmpty()) stopSelfResult(startId)
            return START_NOT_STICKY
        }
        if (action != ACTION_START || modelId == null) {
            if (downloads.isEmpty()) stopSelfResult(startId)
            return START_NOT_STICKY
        }
        if (downloads.containsKey(modelId)) return START_NOT_STICKY

        val download = Download(modelId, backend, nextNotificationId.getAndIncrement())
        if (!startForegroundDownload(download)) return START_NOT_STICKY
        LlamaEngine.resumeRequested(modelId)
        ModelDownloadController.markStarted(modelId)
        download.job = scope.launch { runDownload(download) }
        return START_NOT_STICKY
    }

    private fun startForegroundDownload(download: Download): Boolean {
        val first = foregroundId == null
        if (first && !promoteToForeground(download)) {
            // No worker, wake lock or notification owner was published.
            val reason = if (budget.blocked) R.string.model_download_time_limit else R.string.update_download_failed
            reportStartFailure(this, download.modelId, reason)
            return false
        }
        downloads[download.modelId] = download
        download.notifications.start(download.notificationId) {
            if (first) notificationManager()?.cancel(RESULT_NOTIFICATION_ID)
        }
        if (!first) postProgress(download)
        try {
            acquireWakeLock()
        } catch (e: RuntimeException) {
            releaseWakeLock()
            Log.w(TAG, "Continuing download without a wake lock", e)
        }
        return true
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
                            if (lifetime.closing || downloads[modelId] !== download ||
                                download.stopRequested != null || download.installing
                            ) {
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
        lifetime.onTimeout(startId)
        Log.w(TAG, "Download service timed out (startId=$startId, type=$fgsType)")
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
        if (!lifetime.closing) postProgress(download)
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
        if (lifetime.closing) return
        if (foregroundId == download.notificationId) {
            val next = downloads.values.firstOrNull()
            if (next == null) {
                removeForeground()
                budget.stopped(deadline)
            } else if (!promoteToForeground(next)) {
                // Don't overwrite the pause notice from the failed handoff.
                removeNotification(download, if (budget.blocked) null else result)
                return
            }
        }
        removeNotification(download, result)
        if (downloads.isEmpty()) {
            releaseWakeLock()
            stopSelfResult(lifetime.lastStartId)
        }
    }

    private fun removeForeground() {
        foregroundId = null
        try {
            stopForeground(STOP_FOREGROUND_REMOVE)
        } catch (e: RuntimeException) {
            Log.w(TAG, "Could not remove download foreground notification", e)
        }
    }

    private fun abandonDownloads() {
        budget.stopped(deadline)
        var notifyPause = budget.blocked
        try {
            downloads.values.toList().forEach { download ->
                val interrupt = download.stopRequested == null && !download.installing && !download.cleaning
                if (interrupt) requestStop(download, StopMode.KEEP)
                val result = if (notifyPause && interrupt) {
                    notifyPause = false
                    getString(R.string.model_download_time_limit)
                } else null
                removeNotification(download, result)
            }
        } finally {
            releaseWakeLock()
        }
    }

    override fun onDestroy() {
        if (foregroundId != null) removeForeground()
        lifetime.onDestroy()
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

    private fun promoteToForeground(download: Download): Boolean {
        val id = download.notificationId
        try {
            ensureNotificationChannel(this)
            val notification = notificationFor(download)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                startForeground(id, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
            } else {
                startForeground(id, notification)
            }
        } catch (e: RuntimeException) {
            recordStartDenial(e)
            lifetime.stop(lifetime.lastStartId)
            Log.e(TAG, "Could not promote model download", e)
            return false
        }
        if (foregroundId == null && Build.VERSION.SDK_INT >= 35 && !budget.started(deadline)) {
            lifetime.onTimeout(lifetime.lastStartId)
            return false
        }
        foregroundId = id
        return true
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
        private const val EXTRA_TICKET = "download_ticket"
        private const val EXTRA_FORWARDED = "download_forwarded"
        private val handler by lazy { Handler(Looper.getMainLooper()) }
        internal val budget = DownloadForegroundBudget(
            now = SystemClock::elapsedRealtime,
            schedule = { task, delay -> handler.postDelayed(task, delay) },
            cancel = { handler.removeCallbacks(it) },
        )

        private fun recordStartDenial(error: RuntimeException) {
            if (Build.VERSION.SDK_INT >= 35 && error is ForegroundServiceStartNotAllowedException) {
                budget.exhaust()
            }
        }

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

        // All callers run on the main thread, as do service and process lifecycle callbacks.
        fun start(
            context: Context,
            modelId: String,
            backend: RuntimeBackend = LlamaEngine.getActiveBackend(),
        ): Boolean {
            if (ModelInfo.findModelFor(modelId, backend)?.isLocal == true) return false
            if (budget.blocked) {
                Toast.makeText(context, R.string.model_download_time_limit, Toast.LENGTH_LONG).show()
                return false
            }
            if (ModelDownloadController.isRunning(modelId)) return true
            return budget.submit { ticket ->
                val intent = Intent(context, ModelDownloadService::class.java).apply {
                    action = ACTION_START
                    putExtra(EXTRA_MODEL_ID, modelId)
                    putExtra(EXTRA_BACKEND, backend.name)
                    putExtra(EXTRA_TICKET, ticket)
                }
                dispatch(context, modelId, intent)
            }
        }

        // These commands originate in the UI. A regular service start lets us
        // validate the ticket before promotion. A foreground-service start
        // would require promotion even for a stale or closing command.
        private fun dispatch(context: Context, modelId: String, intent: Intent, forwarded: Boolean = false): Boolean {
            fun submit() {
                checkNotNull(context.startService(intent)) { "Model download service unavailable" }
            }
            return try {
                if (forwarded) {
                    // The original submission still owns the reservation.
                    intent.putExtra(EXTRA_FORWARDED, 1)
                    submit()
                    true
                } else {
                    val accepted = ModelDownloadController.reserveStart(modelId, ::submit)
                    if (!accepted) Toast.makeText(context, R.string.toast_please_wait_model, Toast.LENGTH_SHORT).show()
                    accepted
                }
            } catch (e: RuntimeException) {
                recordStartDenial(e)
                Log.e(TAG, "Could not start model download: $modelId", e)
                val reason = if (budget.blocked) R.string.model_download_time_limit else R.string.update_download_failed
                reportStartFailure(context, modelId, reason)
                false
            }
        }

        private fun reportStartFailure(context: Context, modelId: String, reason: Int) {
            // A StateFlow can conflate repeated failures or run after the click
            // handler returns. Report this attempt directly, even for a resume.
            ModelDownloadController.rejectStart(modelId, context.getString(reason))
            Toast.makeText(context, reason, Toast.LENGTH_LONG).show()
        }

        fun pause(context: Context, modelId: String, expectedNotificationId: Int = 0) {
            sendStop(context, ACTION_PAUSE, modelId, expectedNotificationId)
        }

        fun discard(
            context: Context,
            modelId: String,
            expectedNotificationId: Int = 0,
            backend: RuntimeBackend = LlamaEngine.getActiveBackend(),
        ): Boolean = sendStop(context, ACTION_DISCARD, modelId, expectedNotificationId, backend)

        private fun sendStop(
            context: Context,
            command: String,
            modelId: String,
            expectedNotificationId: Int,
            backend: RuntimeBackend? = null,
        ): Boolean {
            if (command == ACTION_DISCARD && budget.blocked && !ModelDownloadController.isRunning(modelId)) {
                Toast.makeText(context, R.string.model_download_time_limit, Toast.LENGTH_LONG).show()
                return false
            }
            val intent = Intent(context, ModelDownloadService::class.java).apply {
                action = command
                putExtra(EXTRA_MODEL_ID, modelId)
                putExtra(EXTRA_NOTIFICATION_ID, expectedNotificationId)
                backend?.let { putExtra(EXTRA_BACKEND, it.name) }
            }
            return try {
                checkNotNull(context.startService(intent)) { "Model download service unavailable" }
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
            // Only retained until the service successfully promotes the transfer.
            val resumePoint: LlamaEngine.Companion.DownloadProgress? = null,
        ) : Status()
        data class Paused(
            val modelId: String,
            val progress: LlamaEngine.Companion.DownloadProgress,
            val resumeRejected: Boolean = false,
        ) : Status()
        data class Completed(val modelId: String) : Status()
        data class Cancelled(val modelId: String, val discardedFiles: Boolean = true) : Status()
        data class Failed(
            val modelId: String,
            val message: String,
            val error: AppError? = null,
            val alreadyReported: Boolean = false,
        ) : Status()

    }

    private val _statuses = MutableStateFlow<Map<String, Status>>(emptyMap())
    val statuses: StateFlow<Map<String, Status>> = _statuses.asStateFlow()
    private val deleting = hashSetOf<String>()
    private val submitting = hashSetOf<String>()

    val isRunning: Boolean
        get() = _statuses.value.values.any { it is Status.Running }

    fun statusFor(modelId: String): Status = _statuses.value[modelId] ?: Status.Idle

    fun isRunning(modelId: String): Boolean = statusFor(modelId) is Status.Running

    @Synchronized
    internal fun isChangingModelFiles(modelId: String): Boolean =
        isRunning(modelId) || modelId in deleting || modelId in submitting

    internal fun reserveStart(
        modelId: String,
        submit: () -> Unit = {},
    ): Boolean {
        synchronized(this) {
            if (modelId in deleting || isRunning(modelId) || !submitting.add(modelId)) return false
        }
        // Keep the file reservation across Binder IPC without holding the
        // controller monitor or publishing Running before dispatch succeeds.
        try {
            submit()
            val resume = (statusFor(modelId) as? Status.Paused)?.progress
            setStatus(modelId, Status.Running(modelId, "", 0f, resumePoint = resume))
            return true
        } finally {
            synchronized(this) { submitting.remove(modelId) }
        }
    }

    @Synchronized
    internal fun reserveDelete(modelId: String): Boolean = !isChangingModelFiles(modelId) && deleting.add(modelId)

    @Synchronized
    internal fun reserveDiscard(modelId: String, message: String): Boolean {
        if (isChangingModelFiles(modelId)) return false
        setStatus(modelId, Status.Running(modelId, message, 0f, canStop = false))
        return true
    }

    @Synchronized
    internal fun releaseDelete(modelId: String) {
        deleting.remove(modelId)
    }

    internal fun rejectStart(modelId: String, message: String) {
        val current = statusFor(modelId)
        if (current is Status.Paused) return
        val resume = (current as? Status.Running)?.resumePoint
        if (resume != null) {
            setStatus(modelId, Status.Paused(modelId, resume, resumeRejected = true))
        } else {
            setStatus(modelId, Status.Failed(modelId, message, alreadyReported = true))
        }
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
