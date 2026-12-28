package com.mobiinfer.demo

import android.app.Service
import android.content.Intent
import android.os.Binder
import android.os.IBinder
import android.os.Parcel

/** One-request non-exported service. Each backend has its own OS process. */
abstract class CapabilityProbeService : Service() {
    protected abstract val fixedBackend: String
    private val binder = ProbeBinder()

    override fun onBind(intent: Intent?): IBinder = binder

    private inner class ProbeBinder : Binder() {
        override fun onTransact(code: Int, data: Parcel, reply: Parcel?, flags: Int): Boolean {
            if (code != TRANSACTION_PROBE || reply == null) return super.onTransact(code, data, reply, flags)
            data.enforceInterface(DESCRIPTOR)
            val tier0 = data.readString().orEmpty()
            val requestedBackend = data.readString().orEmpty()
            val backend = fixedBackend
            if (requestedBackend != backend) return false
            val response = runCatchingNonCancellation {
                val requested = if (backend == ProbeBackend.HEXAGON.name) {
                    CapabilityProbePolicy.HTP
                } else {
                    CapabilityProbePolicy.VULKAN
                }
                check(DeviceCapabilityProbeNative.restrictBackends(requested) == requested)
                CpuFeatures.preloadBestGgmlCpu()
                System.loadLibrary("mobiinfer")
                DeviceCapabilityProbeNative.probeJson(tier0, backend, applicationInfo.nativeLibraryDir)
            }.getOrElse { DeviceCapabilityProfile.errorJson(tier0, backend, "native_probe_exception") }
            reply.writeNoException()
            reply.writeString(response)
            stopSelf()
            return true
        }
    }

    companion object {
        private const val DESCRIPTOR = "com.mobiinfer.demo.CapabilityProbeService"
        private const val TRANSACTION_PROBE = Binder.FIRST_CALL_TRANSACTION

        fun call(remote: IBinder, tier0Json: String, backend: String): String? {
            val request = Parcel.obtain()
            val response = Parcel.obtain()
            return try {
                request.writeInterfaceToken(DESCRIPTOR)
                request.writeString(tier0Json)
                request.writeString(backend)
                if (!remote.transact(TRANSACTION_PROBE, request, response, 0)) return null
                response.readException()
                response.readString()
            } finally {
                request.recycle()
                response.recycle()
            }
        }
    }
}

class CapabilityProbeHexagonService : CapabilityProbeService() {
    override val fixedBackend: String = ProbeBackend.HEXAGON.name
}

class CapabilityProbeVulkanService : CapabilityProbeService() {
    override val fixedBackend: String = ProbeBackend.VULKAN.name
}
