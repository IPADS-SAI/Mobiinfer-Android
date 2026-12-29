package com.mobiinfer.demo

import android.content.Context

/**
 * Keep the exact version that reached the native loader, including explicit
 * single-file loads absent from the catalog. Publish and clear it atomically.
 */
internal class LoadedModelBinding {
    @Volatile var model: ModelInfo? = null
        private set

    fun publish(loaded: ModelInfo) {
        model = loaded
    }

    fun clear() {
        model = null
    }

    /** UI and speculative prewarm use the scan snapshot, without filesystem reads. */
    fun matching(selected: ModelInfo): ModelInfo? =
        model?.takeIf { RuntimeModelCompatibility.sameWeights(it, selected) }

    fun canReuse(context: Context, selected: ModelInfo): Boolean {
        return matching(selected) != null && (!selected.isLocal || ModelStorage.modelsExist(context, selected))
    }
}
