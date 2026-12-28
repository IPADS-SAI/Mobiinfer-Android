package com.mobiinfer.demo

import android.app.Service
import android.content.Intent
import android.os.Binder
import android.os.IBinder
import android.os.Parcel
import android.os.Process

/** Bound-only service. Each backend owns one dedicated process and registry. */
abstract class CapabilityProbeService : Service() {
    protected abstract val fixedBackend: ProbeBackend
    private val binder = ProbeBinder()

    private fun ownsProcess(): Boolean = fixedBackend.ownsProcess(
        packageName, (application as? MiniCPMApplication)?.detectedProcessName,
    )

    override fun onBind(intent: Intent?): IBinder? = if (ownsProcess()) binder else null

    override fun onDestroy() {
        super.onDestroy()
        // Only the client ends a binding, after receiving the callback or on
        // timeout/death. Release process-global DSP sessions even if the worker
        // is blocked in the driver. Never exit an unverified or shared process.
        if (ownsProcess()) Process.killProcess(Process.myPid())
    }

    private inner class ProbeBinder : Binder() {
        override fun onTransact(code: Int, data: Parcel, reply: Parcel?, flags: Int): Boolean {
            if (code != TRANSACTION_PROBE) return super.onTransact(code, data, reply, flags)
            data.enforceInterface(DESCRIPTOR)
            val tier0 = data.readString().orEmpty()
            val callback = data.readStrongBinder() ?: return false
            val response = runCatchingNonCancellation {
                val requested = fixedBackend.mask
                check(DeviceCapabilityProbeNative.restrictBackends(requested) == requested)
                CpuFeatures.preloadBestGgmlCpu()
                System.loadLibrary("mobiinfer")
                DeviceCapabilityProbeNative.probeJson(tier0, fixedBackend.name, applicationInfo.nativeLibraryDir)
            }.getOrElse { DeviceCapabilityProfile.errorJson(tier0, fixedBackend.name, "native_probe_exception") }

            val result = Parcel.obtain()
            try {
                result.writeInterfaceToken(DESCRIPTOR)
                result.writeString(response)
                callback.transact(TRANSACTION_RESULT, result, null, IBinder.FLAG_ONEWAY)
            } finally {
                result.recycle()
            }
            return true
        }
    }

    companion object {
        private const val DESCRIPTOR = "com.mobiinfer.demo.CapabilityProbeService"
        private const val TRANSACTION_PROBE = Binder.FIRST_CALL_TRANSACTION
        private const val TRANSACTION_RESULT = Binder.FIRST_CALL_TRANSACTION + 1

        fun request(remote: IBinder, tier0Json: String, onResult: (String?) -> Unit): Boolean {
            val callback = object : Binder() {
                override fun onTransact(code: Int, data: Parcel, reply: Parcel?, flags: Int): Boolean {
                    if (code != TRANSACTION_RESULT) return super.onTransact(code, data, reply, flags)
                    data.enforceInterface(DESCRIPTOR)
                    onResult(data.readString())
                    return true
                }
            }
            val request = Parcel.obtain()
            return try {
                request.writeInterfaceToken(DESCRIPTOR)
                request.writeString(tier0Json)
                request.writeStrongBinder(callback)
                remote.transact(TRANSACTION_PROBE, request, null, IBinder.FLAG_ONEWAY)
            } finally {
                request.recycle()
            }
        }
    }
}

class CapabilityProbeHexagonService : CapabilityProbeService() {
    override val fixedBackend = ProbeBackend.HEXAGON
}

class CapabilityProbeVulkanService : CapabilityProbeService() {
    override val fixedBackend = ProbeBackend.VULKAN
}
