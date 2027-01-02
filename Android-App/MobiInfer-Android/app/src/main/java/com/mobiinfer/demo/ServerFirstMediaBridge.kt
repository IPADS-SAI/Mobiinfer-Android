package com.mobiinfer.demo

/** Routing shared by the still-image and H3 activities. */
object ServerFirstMediaBridge {
    class LoopbackEndpoint(val port: Int, val internalToken: String)

    fun shouldUseServerFirst(enabled: Boolean, endpoint: LoopbackEndpoint?): Boolean =
        enabled && endpoint != null && endpoint.port in 1..65535 && endpoint.internalToken.isNotBlank()
}
