package com.mobiinfer.demo

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.util.Log

/**
 * P3 A3 debug-only injection: enqueue a synthetic pressure request and let the
 * context owner consume it at its safe point, exactly like a real trim event.
 *
 *   adb shell am broadcast -a com.mobiinfer.demo.DEBUG_PRESSURE -n com.mobiinfer.demo/.DebugPressureReceiver
 *
 * This exists only in the debug source set; release builds have no such entry.
 * It does no context work itself (same rule as ComponentCallbacks2).
 */
class DebugPressureReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        Log.i(TAG, "debug pressure inject; snapshot=${MoeMemoryPressure.snapshot()}")
        MoeMemoryPressure.debugInject()
    }

    companion object {
        private val TAG = DebugPressureReceiver::class.java.simpleName
    }
}
