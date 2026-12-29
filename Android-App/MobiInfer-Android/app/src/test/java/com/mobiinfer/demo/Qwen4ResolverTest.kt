package com.mobiinfer.demo

import com.mobiinfer.demo.model.ExternalMoEPackage
import com.mobiinfer.demo.model.ModelCatalog
import com.mobiinfer.demo.model.ModelResolver
import com.mobiinfer.demo.model.ModelVariant
import com.mobiinfer.demo.model.StandardGgufPackage
import com.mobiinfer.demo.model.definitions.QWEN4_DEFAULT_ID
import com.mobiinfer.demo.model.ModelFamily
import com.mobiinfer.demo.model.ModelSource
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class Qwen4ResolverTest {
    private val hq2 = requireNotNull(ModelCatalog[QWEN4_DEFAULT_ID])

    @Test
    fun resolutionUsesBackendBindingsRegardlessOfPackageOrder() {
        val variant = ModelVariant(hq2.family, hq2.id, hq2.packages.reversed())
        fun resolve(backend: RuntimeBackend) = requireNotNull(ModelResolver.resolve(variant, backend))
        val npu = resolve(RuntimeBackend.NPU_HEXAGON)
        val cpu = resolve(RuntimeBackend.CPU)
        val gpu = resolve(RuntimeBackend.GPU_VULKAN)
        assertTrue(npu.weights is ExternalMoEPackage)
        assertEquals("IQ2_NL_G16", npu.weights.quant)
        assertTrue(cpu.weights is StandardGgufPackage)
        assertSame(cpu.weights, gpu.weights)
        assertEquals("Q2_K", gpu.weights.quant)
        assertEquals("IQ2_NL_G16", gpu.quant) // Legacy expert tag
        val mix = requireNotNull(ModelCatalog["qwen4-35b-a3b-mix23"])
        assertNull(ModelResolver.resolve(mix, RuntimeBackend.GPU_VULKAN))
    }

    @Test
    fun rejectsEmptyOrAmbiguousPackageLists() {
        assertThrows(IllegalArgumentException::class.java) { ModelVariant(hq2.family, hq2.id, emptyList()) }
        assertThrows(IllegalArgumentException::class.java) {
            ModelVariant(hq2.family, hq2.id, hq2.packages + hq2.packages.first())
        }
    }

    @Test
    fun labelsAndBadgeSurviveRenamedDisplayResources() {
        val backend = RuntimeBackend.GPU_VULKAN
        val models = ModelInfo.availableModelsFor(backend) { true }
            .filter { ModelFamilyGroup.familyIdFor(it) == hq2.family.id }
            .map { model ->
                val pkg = model.weights as StandardGgufPackage
                val renamed = model.variant.copy(
                    family = ModelFamily(hq2.family.id, "Renamed"),
                    packages = listOf(pkg.copy(description = ModelDescriptionKey.V47_NPU)),
                )
                ModelInfo(renamed, backend)
            }
        val group = ModelFamilyGroup.group(models).single()
        assertEquals("GPU", group.backendBadge)
        assertEquals(listOf(ModelTierLabelKey.Q2K_FAST, ModelTierLabelKey.Q2K_RETIRED),
            group.tiers.map { ModelFamilyGroup.tierLabelKeyFor(it) })
    }

    @Test
    fun standaloneCopiesPreserveCallerOverrides() {
        val original = ModelInfo.DEFAULT_MODEL.weights as ExternalMoEPackage
        val edited = original.copy(projector = requireNotNull(original.projector).copy(sha256 = "local"))
        val variant = hq2.copy(packages = listOf(edited))
        val resolved = requireNotNull(ModelResolver.resolve(variant, RuntimeBackend.NPU_HEXAGON))
        assertSame(edited, resolved.weights)
        assertEquals("local", resolved.mmprojSha256)
        assertFalse(resolved.isSupportedOn(RuntimeBackend.CPU))
        val standard = hq2.byBackend.getValue(RuntimeBackend.GPU_VULKAN) as StandardGgufPackage
        val mirror = standard.copy(source = ModelSource("mirror"))
        val local = hq2.copy(packages = listOf(edited, mirror))
        assertEquals("mirror", ModelResolver.resolve(local, RuntimeBackend.GPU_VULKAN)?.msRepo)
    }
}
