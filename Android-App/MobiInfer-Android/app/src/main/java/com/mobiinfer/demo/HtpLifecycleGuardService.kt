package com.mobiinfer.demo

import android.app.BackgroundServiceStartNotAllowedException
import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.IBinder
import android.os.Handler
import android.os.Looper
import android.util.Log
import androidx.annotation.RequiresApi

/**
 * Lightweight non-foreground lifecycle helper service (`stopWithTask="false"`)
 * whose sole purpose is receiving Android's [onTaskRemoved] callback when the
 * user swipes the app away from Recents.
 *
 * When neither [LocalApiForegroundService] nor [ImageApiForegroundService] is
 * actively running, [onTaskRemoved] triggers a bounded graceful teardown of
 * `LlamaEngine` (and idle `ImageEngine` if initialized) so `htp_iface_stop` +
 * `fastrpc_munmap` + `rpcmem_free` complete BEFORE the OS sends `SIGKILL`,
 * preventing orphaned multi-GB DMA-BUF mappings in the kernel.
 *
 * Started ONLY while the app is foregrounded and stopped cleanly whenever no
 * engine is resident.
 */
class HtpLifecycleGuardService : Service() {
    private var latestStartId = 0

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        isRunning = true
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        latestStartId = startId
        isRunning = true
        return START_NOT_STICKY
    }

    override fun onTaskRemoved(rootIntent: Intent?) {
        Log.i(TAG, "onTaskRemoved received; running HTP/DMA-BUF lifecycle defense")
        CriticalLog.log("htp-defense", "HtpLifecycleGuardService.onTaskRemoved received")
        val removingStart = latestStartId
        Thread({
            try {
                HtpLifecycleDefenseManager.onTaskRemoved()
            } catch (t: Throwable) {
                Log.w(TAG, "HTP/DMA-BUF teardown in onTaskRemoved failed", t)
            } finally {
                Handler(Looper.getMainLooper()).post {
                    if (removingStart == latestStartId) {
                        isRunning = false
                        stopSelf(removingStart)
                    }
                }
            }
        }, "HTP-task-removal").start()
        super.onTaskRemoved(rootIntent)
    }

    override fun onDestroy() {
        isRunning = false
        HtpLifecycleDefenseManager.onGuardServiceDestroyed()
        super.onDestroy()
    }

    companion object {
        private const val TAG = "HtpLifecycleGuardSvc"

        @Volatile
        internal var isRunning: Boolean = false
            private set

        /**
         * Safely starts [HtpLifecycleGuardService] while the app is foregrounded.
         * Never throws on Android background-service restrictions.
         */
        fun startIfAllowed(context: Context): Boolean {
            val appCtx = context.applicationContext
            val intent = Intent(appCtx, HtpLifecycleGuardService::class.java)
            return try {
                appCtx.startService(intent) != null
            } catch (e: IllegalStateException) {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                    Api31ExceptionHelper.isBackgroundServiceStartNotAllowed(e)
                ) {
                    Log.w(TAG, "Skipping HtpLifecycleGuardService start: background start not allowed", e)
                } else {
                    Log.w(TAG, "Skipping HtpLifecycleGuardService start: ${e.message}")
                }
                false
            } catch (e: SecurityException) {
                Log.w(TAG, "Skipping HtpLifecycleGuardService start due to SecurityException: ${e.message}")
                false
            } catch (e: Exception) {
                Log.w(TAG, "Skipping HtpLifecycleGuardService start: ${e.javaClass.simpleName}: ${e.message}")
                false
            }
        }

        fun stop(context: Context) {
            val appCtx = context.applicationContext
            try {
                appCtx.stopService(Intent(appCtx, HtpLifecycleGuardService::class.java))
            } catch (e: Exception) {
                Log.w(TAG, "Unable to stop HtpLifecycleGuardService: ${e.message}")
            } finally {
                isRunning = false
            }
        }

        @RequiresApi(Build.VERSION_CODES.S)
        private object Api31ExceptionHelper {
            fun isBackgroundServiceStartNotAllowed(e: Throwable): Boolean =
                e is BackgroundServiceStartNotAllowedException
        }
    }
}
