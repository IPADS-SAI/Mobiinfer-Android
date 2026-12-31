package com.mobiinfer.demo

import com.mobiinfer.demo.capability.CapabilityBackend
import com.mobiinfer.demo.capability.CompatibilityReasonCode
import com.mobiinfer.demo.capability.CompatibilityStatus
import com.mobiinfer.demo.capability.CompatibilityVerdict
import com.mobiinfer.demo.model.StandardGgufPackage

/** One physical package may have several executable backends, in preference order. */
internal object ModelExecutionCandidates {
    /** Keep the chosen backend and its native fallback policy tied to the same admission checks. */
    class Plan(
        val verdict: CompatibilityVerdict,
        private val vulkanAdmitted: Boolean,
        val admitted: List<RuntimeBackend>,
    ) {
        fun nativeLoadCode(backend: RuntimeBackend): Int {
            check(backend in admitted)
            return if (backend.isHexagonNpu && !vulkanAdmitted) HTP_WITHOUT_VULKAN else backend.nativeLoadCode
        }
    }

    // Stable JNI policy code in android_model_backends, not a RuntimeBackend ordinal.
    private const val HTP_WITHOUT_VULKAN = 3

    fun choose(
        model: ModelInfo,
        runtime: RuntimeCapabilities?,
        probed: Boolean,
        sdkInt: Int,
        abi: String,
        quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
    ): CompatibilityVerdict = plan(model, runtime, probed, sdkInt, abi, quarantine).verdict

    fun plan(
        model: ModelInfo,
        runtime: RuntimeCapabilities?,
        probed: Boolean,
        sdkInt: Int,
        abi: String,
        quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
    ): Plan {
        val checks = evaluate(model, runtime, probed, sdkInt, abi, quarantine)
        val verdict = select(checks)
        // A local import keeps its original activation decision. Only permit native fallback
        // if the scan declared the same files for Vulkan and the device still admits it.
        val vulkanAdmitted = if (model.isLocal && runtime != null &&
            verdict.selectedBackend == CapabilityBackend.HEXAGON && model.weights is StandardGgufPackage
        ) {
            model.variant.byBackend[RuntimeBackend.NPU_HEXAGON] === model.weights &&
                checkAlternative(model, RuntimeBackend.GPU_VULKAN, runtime, sdkInt, abi, quarantine)
                    ?.selectedBackend == CapabilityBackend.VULKAN
        } else checks.any { it.selectedBackend == CapabilityBackend.VULKAN }
        return Plan(verdict, vulkanAdmitted, checks.mapNotNull { it.runtimeBackend }.distinct())
    }

    private fun select(checks: List<CompatibilityVerdict>): CompatibilityVerdict {
        val primary = checks.first()
        if (primary.selectedBackend != null) return primary
        val fallback = checks.firstOrNull { it.selectedBackend != null } ?: return primary
        val reasons = buildList {
            add(CompatibilityReasonCode.USING_FALLBACK_BACKEND)
            if (CompatibilityReasonCode.BACKEND_QUARANTINED in primary.reasonCodes) {
                add(CompatibilityReasonCode.PREFERRED_BACKEND_QUARANTINED)
            }
            addAll(fallback.reasonCodes)
        }
        return fallback.copy(
            status = if (fallback.status == CompatibilityStatus.RECOMMENDED)
                CompatibilityStatus.SUPPORTED_LIMITED else fallback.status,
            overrideAllowed = true,
            reasonCodes = reasons,
        )
    }

    /** Keep the first rejection for the UI if none of the same-package alternatives is usable. */
    fun evaluate(
        model: ModelInfo,
        runtime: RuntimeCapabilities?,
        probed: Boolean,
        sdkInt: Int,
        abi: String,
        quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
    ): List<CompatibilityVerdict> = buildList {
        val primary = RuntimeModelCompatibility.evaluate(model, runtime, probed, sdkInt, abi, quarantine)
        add(primary)
        if (!probed || runtime == null || model.isLocal || model.isTts || model.weights !is StandardGgufPackage) {
            return@buildList
        }
        val first = runtime.backendFor(model.id, quarantine)
        // A stale selection must not bypass the installed-package decision via a CPU sibling.
        if (model.variant.byBackend[first] !== model.weights ||
            CompatibilityReasonCode.WEIGHT_VARIANT_MISMATCH in primary.reasonCodes
        ) return@buildList
        val alternatives = when (first) {
            RuntimeBackend.NPU_HEXAGON -> listOf(RuntimeBackend.GPU_VULKAN, RuntimeBackend.CPU)
            RuntimeBackend.GPU_VULKAN -> listOf(RuntimeBackend.CPU)
            RuntimeBackend.CPU -> return@buildList
        }
        for (backend in alternatives) {
            checkAlternative(model, backend, runtime, sdkInt, abi, quarantine)?.let { add(it) }
        }
    }

    private fun checkAlternative(
        model: ModelInfo,
        backend: RuntimeBackend,
        runtime: RuntimeCapabilities,
        sdkInt: Int,
        abi: String,
        quarantine: RuntimeBackendQuarantine,
    ): CompatibilityVerdict? {
        if (model.variant.byBackend[backend] !== model.weights) return null
        // Keep the probe snapshot, registration mask and quarantine intact for every check.
        return RuntimeModelCompatibility.evaluate(
            model.resolvedForBackend(backend), runtime.copy(activeBackend = backend), true, sdkInt, abi, quarantine,
        )
    }
}
