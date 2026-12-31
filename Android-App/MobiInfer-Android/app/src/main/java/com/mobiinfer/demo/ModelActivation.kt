package com.mobiinfer.demo

import android.content.Context
import android.os.Build
import android.widget.Toast
import androidx.annotation.StringRes
import com.mobiinfer.demo.capability.CapabilityBackend
import com.mobiinfer.demo.capability.CompatibilityReasonCode
import com.mobiinfer.demo.capability.CompatibilityStatus
import com.mobiinfer.demo.capability.CompatibilityVerdict
import com.mobiinfer.demo.model.StandardGgufPackage

internal fun ModelInfo.currentExecutionPlan() = ModelExecutionCandidates.plan(
    this, LlamaEngine.routingCapabilities(), LlamaEngine.isBackendProbed(),
    Build.VERSION.SDK_INT, Build.SUPPORTED_ABIS.firstOrNull().orEmpty(),
)

internal fun ModelInfo.currentCompatibility(): CompatibilityVerdict = currentExecutionPlan().verdict

@StringRes
internal fun CompatibilityVerdict.notice(): Int? = when {
    CompatibilityReasonCode.BACKEND_DISABLED in reasonCodes -> R.string.model_activation_disabled
    CompatibilityReasonCode.IMAGE_SKEL_MISSING in reasonCodes -> R.string.model_activation_image_library
    CompatibilityReasonCode.HEXAGON_VMEM_BELOW_MIN in reasonCodes -> R.string.model_activation_memory
    CompatibilityReasonCode.WEIGHT_VARIANT_MISMATCH in reasonCodes -> R.string.model_activation_variant
    CompatibilityReasonCode.BACKEND_PROBE_PENDING in reasonCodes -> R.string.model_activation_checking
    status == CompatibilityStatus.PENDING -> R.string.model_activation_temporary
    hardBlocked -> R.string.model_activation_unsupported
    CompatibilityReasonCode.HEXAGON_VMEM_CONSTRAINED in reasonCodes -> R.string.model_activation_tiling
    CompatibilityReasonCode.RAM_TIER_BELOW_MIN in reasonCodes ||
        CompatibilityReasonCode.RAM_TIER_BELOW_RECOMMENDED in reasonCodes -> R.string.model_activation_large_weights
    else -> null
}

internal fun ModelInfo.checkActivation(context: Context): Boolean {
    val verdict = currentCompatibility()
    if (verdict.selectedBackend != null) return true
    Toast.makeText(context, verdict.notice() ?: R.string.model_activation_unsupported, Toast.LENGTH_LONG).show()
    return false
}

internal class ModelActivationException(message: String) : IllegalStateException(message)

internal fun ModelInfo.requireCurrentSelection(context: Context) {
    if (!RuntimeModelCompatibility.sameWeights(this, LlamaEngine.getSelectedModel(context))) {
        throw ModelActivationException(context.getString(R.string.model_activation_variant))
    }
    requireActivation(context)
}

internal fun ModelInfo.requireActivation(context: Context): RuntimeBackend =
    currentCompatibility().requireActivation(context)

internal val CompatibilityVerdict.runtimeBackend: RuntimeBackend?
    get() = when (selectedBackend) {
        CapabilityBackend.HEXAGON -> RuntimeBackend.NPU_HEXAGON
        CapabilityBackend.VULKAN -> RuntimeBackend.GPU_VULKAN
        CapabilityBackend.CPU -> RuntimeBackend.CPU
        else -> null
    }

internal fun CompatibilityVerdict.requireActivation(context: Context): RuntimeBackend =
    runtimeBackend ?: throw ModelActivationException(context.getString(notice() ?: R.string.model_activation_unsupported))

/** Display only. A fallback must never change which files the card manages. */
internal fun ModelInfo.forBackendDisplay(verdict: CompatibilityVerdict, loadedBackend: RuntimeBackend?): ModelInfo {
    if (isLocal || isTts || weights !is StandardGgufPackage) return this
    val displayBackend = loadedBackend ?: verdict.runtimeBackend ?: return this
    return forLoadedBackendDisplay(displayBackend) ?: this
}

/** Keep the loaded quantization and never substitute another package for its badge. */
internal fun ModelInfo.forLoadedBackendDisplay(actual: RuntimeBackend): ModelInfo? =
    if (variant.byBackend[actual] === weights) resolvedForBackend(actual) else null
