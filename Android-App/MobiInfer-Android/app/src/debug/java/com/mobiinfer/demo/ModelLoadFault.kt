package com.mobiinfer.demo

import java.io.File
import java.io.IOException

/** Private, one-shot debug fixture. An unmatched request must leave the marker alone. */
internal object ModelLoadFault {
    fun check(filesDir: File, id: String, backend: RuntimeBackend, point: String) {
        val marker = File(filesDir, "mobiinfer-fail-load-once")
        try {
            if (!marker.isFile || marker.length() !in 1..256 ||
                marker.readText().trim() != "$id $backend $point" || !marker.delete()
            ) return
        } catch (_: IOException) {
            return
        }
        val stage = if (point == "PREPARE") AppError.LoadStage.PREPARE else AppError.LoadStage.MODEL
        throw NativeLoadException(stage, 1, "Injected one-shot backend unavailable at $point on $backend")
    }
}
