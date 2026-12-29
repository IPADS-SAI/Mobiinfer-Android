package com.mobiinfer.demo.model

import com.mobiinfer.demo.ModelInfo
import com.mobiinfer.demo.RuntimeBackend
import com.mobiinfer.demo.model.definitions.imageModels
import com.mobiinfer.demo.model.definitions.miniCpm5
import com.mobiinfer.demo.model.definitions.miniCpmO55
import com.mobiinfer.demo.model.definitions.miniCpmV47
import com.mobiinfer.demo.model.definitions.qwen35
import com.mobiinfer.demo.model.definitions.qwen4
import com.mobiinfer.demo.model.definitions.qwen4Legacy
import com.mobiinfer.demo.model.definitions.singleModels

/** Declaration order is also the order of cards and tiers in Model Manager. */
internal object ModelCatalog {
    val variants = qwen4 + qwen35 + miniCpm5 + miniCpmV47 + miniCpmO55 + singleModels + imageModels + qwen4Legacy
    private val byId = variants.associateBy { it.id }

    init {
        require(byId.size == variants.size) { "Duplicate model ID" }
        val dirs = mutableSetOf<String>()
        for (variant in variants) {
            for (pkg in variant.packages) {
                val dir = pkg.storageDir ?: variant.id
                require(dirs.add(dir)) { "Overlapping package directory: $dir" }
            }
        }
    }

    operator fun get(id: String): ModelVariant? = byId[id]
}

internal object ModelResolver {
    fun resolve(variant: ModelVariant, backend: RuntimeBackend): ModelInfo? =
        if (backend in variant.byBackend) ModelInfo(variant, backend) else null
}
