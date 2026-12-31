package com.mobiinfer.demo

import com.mobiinfer.demo.capability.CapabilityBackend
import com.mobiinfer.demo.capability.CompatibilityReasonCode
import com.mobiinfer.demo.capability.CompatibilityStatus
import com.mobiinfer.demo.model.PackageFile
import com.mobiinfer.demo.model.StandardGgufPackage
import org.junit.Assert.*
import org.junit.Test

class RuntimeModelCompatibilityTest {
    private val htp = BackendCapability(
        status = CapabilityStatus.READY, rawArch = 79, selectedSkel = 79,
        nHvx = 2, smokeOps = listOf("ADD_F32_64x64"),
    )
    private val gpu = BackendCapability(
        status = CapabilityStatus.READY, apiVersion = 1,
        smokeOps = listOf("RMS_NORM_F32_64", "MUL_MAT_VEC_Q4_K_256"),
    )
    private val image = ModelInfo.AVAILABLE_MODELS.first { it.isImage }
    private val bundled = ModelInfo.AVAILABLE_MODELS.first { it.expertsDirectory != null && it.standardVariant != null }
    private val limited = ModelInfo.ALL_KNOWN_MODELS.first { it.expertsDirectory != null && it.standardVariant == null }
    private val text = ModelInfo.AVAILABLE_MODELS.first { !it.isImage && !it.isTts && it.expertsDirectory == null }
    private val quarantine = RuntimeBackendQuarantine()

    private fun runtime(
        backend: RuntimeBackend = RuntimeBackend.NPU_HEXAGON,
        hex: BackendCapability = htp,
        vk: BackendCapability = gpu,
        gb: Long = 16,
        sdk: Int = 35,
        socModel: String = "",
    ): RuntimeCapabilities {
        val device = DeviceCapabilityProfile(
            cacheFingerprint = "active", sdkInt = sdk, abi = "arm64-v8a", socModel = socModel,
            ramBytes = gb * 1_000_000_000L, shippedSkels = listOf(73, 75, 79, 81, 85),
        ).withBackends(mapOf(ProbeBackend.HEXAGON to hex, ProbeBackend.VULKAN to vk))
        val temporary = CapabilityProbePolicy.temporaryFallback(device, backend)
        val retry = temporary && hex.reasonCode != "hexagon_policy_disabled"
        return RuntimeCapabilities(device, CapabilityProbePolicy.ALL, backend, temporary, retry, setOf(79), false)
    }

    private fun verdict(model: ModelInfo, runtime: RuntimeCapabilities?, probed: Boolean = true) =
        RuntimeModelCompatibility.evaluate(model, runtime, probed, 35, "arm64-v8a", quarantine)

    @Test fun cardShowsPlannedOrLoadedBackendWithoutSwitchingPackages() {
        val gpu = RuntimeBackend.GPU_VULKAN
        val cpu = RuntimeBackend.CPU
        val standard = bundled.resolvedForBackend(gpu)
        val planned = verdict(standard, runtime(gpu))
        assertEquals("GPU", standard.forBackendDisplay(planned, null).backendBadge)
        val loaded = standard.forBackendDisplay(planned, cpu)
        assertEquals("CPU", loaded.backendBadge)
        assertSame(standard.weights, loaded.weights)
        quarantine.quarantine(RuntimeBackendQuarantine.Backend.VULKAN, "test")
        val fallback = ModelExecutionCandidates.choose(standard, runtime(gpu), true, 35, "arm64-v8a", quarantine)
        assertEquals("CPU", standard.forBackendDisplay(fallback, null).backendBadge)
        assertSame(standard, standard.forBackendDisplay(planned, RuntimeBackend.NPU_HEXAGON))
        assertSame(bundled, bundled.forBackendDisplay(fallback, cpu))
        assertSame(image, image.forBackendDisplay(planned, cpu))
    }

    @Test fun crownDownloadsWarnOnOlderHtpAndInsufficientRam() {
        val devices = listOf(
            runtime(hex = htp.copy(rawArch = 73, selectedSkel = 73), gb = 16, socModel = "SM8550"),
            runtime(hex = htp.copy(rawArch = 75, selectedSkel = 75), gb = 16, socModel = "SM8650"),
            runtime(gb = 8, socModel = "SM8750"),
            runtime(gb = 10, socModel = "SM8750"),
            runtime(gb = 0, socModel = "SM8750"),
        )
        for (model in crownModels()) {
            for (device in devices) {
                assertEquals(DuplexCapability.CROWN_WARNING, DuplexCapability.resolve(true, device))
                val warning = verdict(model, device)
                assertEquals(CompatibilityStatus.NOT_RECOMMENDED, warning.status)
                assertFalse(warning.hardBlocked)
                assertTrue(warning.overrideAllowed)
                val gate = CapabilityCardBinder.evaluateActionGate(warning)
                    as CapabilityCardBinder.ActionGateDecision.SoftWarningConfirm
                assertEquals(R.string.config_duplex_crown_warning, gate.reasonResIds.first())
            }
        }
    }

    @Test fun crownAcceptsTwelveAndSixteenGbOnV79AndNewer() {
        val generations = mapOf("SM8750" to 79, "SM8850" to 81, "SM8975" to 85)
        for (model in crownModels()) {
            for ((soc, arch) in generations) {
                for (gb in listOf(12L, 16L)) {
                    val device = runtime(hex = htp.copy(rawArch = arch), gb = gb, socModel = soc)
                    assertEquals(DuplexCapability.ELIGIBLE, DuplexCapability.resolve(true, device))
                    assertEquals(CompatibilityStatus.RECOMMENDED, verdict(model, device).status)
                }
            }
        }
        // The advertised 12 GB tier includes devices reporting less usable RAM.
        assertEquals(DuplexCapability.ELIGIBLE, DuplexCapability.resolve(true, runtime(gb = 11)))
    }

    @Test fun duplexTabDistinguishesProbingFromUnsupportedDevices() {
        assertEquals(DuplexCapability.CHECKING, DuplexCapability.resolve(false, null))
        val devices = listOf(
            runtime(RuntimeBackend.CPU, BackendCapability(
                status = CapabilityStatus.NOT_PRESENT, reasonCode = "fastrpc_library_missing",
            ), socModel = "MT6993"),
            runtime(RuntimeBackend.CPU, BackendCapability(
                status = CapabilityStatus.UNSUPPORTED, rawArch = 69, reasonCode = "raw_arch_below_supported_floor",
            ), socModel = "SM8450"),
        )
        for (device in devices) {
            assertEquals(DuplexCapability.UNSUPPORTED, DuplexCapability.resolve(true, device))
            val blocked = verdict(crownModels().first(), device)
            assertTrue(blocked.hardBlocked)
            assertEquals(R.string.config_duplex_requires_npu,
                CapabilityCardBinder.reasonStringRes(blocked.reasonCodes.single()))
        }
    }

    private fun crownModels() = listOf("minicpm-o-5_5-iq3-nl-g16", "minicpm-o-5_5-iq4-nl")
        .map { requireNotNull(ModelInfo.findModelFor(it, RuntimeBackend.NPU_HEXAGON)) }

    @Test fun standardWeightsRemainUsableWithPendingAndFailedHtp() {
        val standard = bundled.resolvedForBackend(RuntimeBackend.GPU_VULKAN)
        assertNotEquals(bundled.effectiveDirName, standard.effectiveDirName)
        for (status in listOf(CapabilityStatus.PENDING, CapabilityStatus.FAILED)) {
            val runtime = runtime(RuntimeBackend.GPU_VULKAN, BackendCapability(status = status))
            assertEquals(CapabilityBackend.VULKAN, verdict(standard, runtime).selectedBackend)
            assertNull(verdict(bundled, runtime).selectedBackend)
            assertEquals(CompatibilityStatus.PENDING, verdict(limited, runtime).status)
            assertFalse(verdict(limited, runtime).overrideAllowed)
        }
    }

    @Test fun admissionRequiresActiveBackendMaskAndSmoke() {
        val npu = runtime()
        assertEquals(CapabilityBackend.HEXAGON, verdict(bundled, npu).selectedBackend)
        assertNull(verdict(text, npu.copy(enabledMask = CapabilityProbePolicy.VULKAN)).selectedBackend)
        assertNull(verdict(text, runtime(hex = htp.copy(nHvx = 0))).selectedBackend)
        val brokenGpu = gpu.copy(failedOps = listOf("MUL_MAT_VEC_Q4_K_256"))
        assertNull(verdict(text, runtime(RuntimeBackend.GPU_VULKAN, vk = brokenGpu)).selectedBackend)
        assertEquals(CapabilityBackend.HEXAGON, verdict(text, runtime(vk = brokenGpu)).selectedBackend)
    }

    @Test fun noProbeExplicitCpuAndPermanentHardwareFailureRemainDistinct() {
        assertEquals(CompatibilityStatus.PENDING, verdict(text, null, probed = false).status)
        val cpu = runtime(RuntimeBackend.CPU).copy(profile = null, enabledMask = 0, retryHtpOnRestart = false)
        assertEquals(CapabilityBackend.CPU, verdict(text, cpu).selectedBackend)
        assertEquals(CapabilityBackend.CPU, verdict(text.copy(localRelativePath = "import.gguf"), cpu).selectedBackend)
        assertTrue(CompatibilityReasonCode.BACKEND_DISABLED in verdict(limited, cpu).reasonCodes)
        val older = runtime(RuntimeBackend.CPU, htp.copy(status = CapabilityStatus.UNSUPPORTED, rawArch = 69,
            selectedSkel = 0, reasonCode = "raw_arch_below_supported_floor"))
        assertTrue(verdict(limited, older).hardBlocked)
        assertTrue(CompatibilityReasonCode.UNSUPPORTED_BACKEND in verdict(limited, older).reasonCodes)
        val voice = (text.weights as StandardGgufPackage).copy(acoustic = PackageFile("voice"))
        val tts = text.copy(variant = text.variant.copy(packages = listOf(voice)))
        assertEquals(CapabilityBackend.CPU, verdict(tts, null, probed = false).selectedBackend)
    }

    @Test fun imageSkelsMemoryAndQuarantineDoNotAffectChat() {
        val active = runtime()
        assertEquals(CapabilityBackend.HEXAGON, verdict(image, active).selectedBackend)
        for (limited in listOf(runtime(gb = 6), runtime(sdk = 28), active.copy(imageSkels = setOf(75)))) {
            assertNull(verdict(image, limited).selectedBackend)
            assertEquals(CapabilityBackend.HEXAGON, verdict(text, limited).selectedBackend)
        }
        val small = verdict(image, runtime(gb = 8))
        assertTrue(small.overrideAllowed)
        assertEquals(CapabilityBackend.HEXAGON, small.selectedBackend)
        quarantine.recordImageInitFailure("image_htp_init_failed")
        assertEquals(CompatibilityStatus.PENDING, verdict(image, active).status)
        assertEquals(CapabilityBackend.HEXAGON, verdict(text, active).selectedBackend)
        quarantine.clearAll()
        assertEquals(CapabilityBackend.HEXAGON, verdict(image, active).selectedBackend)
    }

    @Test fun activeRegistryDoesNotSwitchToAnotherBackendDuringTemporaryIsolation() {
        val healthy = runtime()
        quarantine.quarantine(RuntimeBackendQuarantine.Backend.HEXAGON, "test")
        assertNull(verdict(bundled, healthy).selectedBackend)
        assertNull(verdict(image, healthy).selectedBackend)
        assertEquals(CapabilityBackend.VULKAN, verdict(text, runtime(RuntimeBackend.GPU_VULKAN)).selectedBackend)
    }

    @Test fun standardOnlyInstallUsesVerifiedVulkanWithoutChangingTheDeviceOrOtherModels() {
        val device = runtime()
        val standard = bundled.resolvedForBackend(RuntimeBackend.GPU_VULKAN)
        val selected = device.withInstalledWeights { RuntimeModelCompatibility.sameWeights(it, standard) }
        assertEquals(RuntimeBackend.NPU_HEXAGON, selected.activeBackend)
        assertEquals(standard, selected.installedVariant(bundled))
        assertEquals(CapabilityBackend.VULKAN, verdict(standard, selected).selectedBackend)
        assertNull(verdict(bundled, selected).selectedBackend)
        assertEquals(CapabilityBackend.HEXAGON, verdict(limited, selected).selectedBackend)
        assertEquals(CapabilityBackend.HEXAGON, verdict(image, selected).selectedBackend)
        assertSame(text, selected.installedVariant(text))
        assertEquals(CapabilityBackend.HEXAGON, verdict(bundled, device).selectedBackend)
        assertNull(verdict(standard, device).selectedBackend)
    }

    @Test fun bothPackagesAndNoPackagesKeepThePrimaryAndRefreshDropsStaleRoutes() {
        val device = runtime()
        val routed = device.withInstalledWeights { it.expertsDirectory == null }
        for (primary in listOf(device.withInstalledWeights { true }, routed.withInstalledWeights { false })) {
            assertEquals(RuntimeBackend.NPU_HEXAGON, primary.backendFor(bundled.id))
            assertSame(bundled, primary.installedVariant(bundled))
            assertNull(verdict(routed.installedVariant(bundled), primary).selectedBackend)
        }
        val updated = routed.withInstalledWeights { it.id != bundled.id || it.expertsDirectory == null }
        for (model in ModelInfo.AVAILABLE_MODELS.filter { it.standardVariant != null }) {
            val expected = if (model.id == bundled.id) RuntimeBackend.GPU_VULKAN else RuntimeBackend.NPU_HEXAGON
            assertEquals(expected, updated.backendFor(model.id))
        }
    }

    @Test fun disabledFailedAndQuarantinedVulkanFallBackToCpuOnlyForTheStandardPackage() {
        val standard = bundled.resolvedForBackend(RuntimeBackend.CPU)
        for (device in listOf(
            runtime().copy(enabledMask = CapabilityProbePolicy.HTP),
            runtime(vk = gpu.copy(failedOps = listOf("MUL_MAT_VEC_Q4_K_256"))),
        )) {
            val routed = device.withInstalledWeights { it.expertsDirectory == null }
            assertEquals(standard, routed.installedVariant(bundled))
            assertEquals(CapabilityBackend.CPU, verdict(standard, routed).selectedBackend)
            assertNull(verdict(bundled, routed).selectedBackend)
        }
        val routed = runtime().withInstalledWeights { it.expertsDirectory == null }
        quarantine.quarantine(RuntimeBackendQuarantine.Backend.VULKAN, "test")
        assertEquals(CapabilityBackend.CPU, verdict(standard, routed).selectedBackend)
        assertEquals(CapabilityBackend.HEXAGON, verdict(limited, routed).selectedBackend)
        quarantine.clearAll()
        assertEquals(CapabilityBackend.VULKAN, verdict(standard, routed).selectedBackend)
    }

    @Test fun reprobeCanRevokeVulkanButCannotRegisterItOrChangeThePrimary() {
        val routed = runtime().withInstalledWeights { it.expertsDirectory == null }
        val standard = routed.installedVariant(bundled)
        assertEquals(RuntimeBackend.GPU_VULKAN, standard.backend)
        val failed = routed.withLatestProfile(runtime(vk = gpu.copy(status = CapabilityStatus.FAILED)).profile)
        assertEquals(RuntimeBackend.CPU, failed.installedVariant(standard).backend)
        assertEquals(CapabilityBackend.CPU, verdict(standard, failed).selectedBackend)
        assertEquals(RuntimeBackend.NPU_HEXAGON, failed.activeBackend)
        assertEquals(routed.enabledMask, failed.enabledMask)
        val htpOnly = failed.copy(enabledMask = CapabilityProbePolicy.HTP)
        val recovered = requireNotNull(routed.profile)
        assertEquals(RuntimeBackend.CPU, htpOnly.withLatestProfile(recovered).backendFor(bundled.id))
        assertTrue(CapabilityCardBinder.needsRestartToApply(htpOnly, recovered))
    }

    @Test fun noStorageProbeOrBackendPromotionOnCpuAndVulkanSessions() {
        for (backend in listOf(RuntimeBackend.CPU, RuntimeBackend.GPU_VULKAN)) {
            val device = runtime(backend)
            val unchanged = device.withInstalledWeights { error("unexpected storage probe") }
            assertSame(device, unchanged)
            assertEquals(backend, unchanged.backendFor(bundled.id))
        }
    }

    @Test fun incompleteFilesCannotDisplaceThePrimaryOrSatisfyARequiredProjector() {
        val dir = kotlin.io.path.createTempDirectory("weight-selection").toFile()
        try {
            val source = requireNotNull(bundled.standardVariant)
            fun fixture(bytes: Long?): ModelInfo {
                val weights = source.copy(gguf = source.gguf.copy(bytes = bytes), projector = PackageFile("projector.gguf"))
                return ModelInfo(bundled.variant.copy(packages = listOf(weights)), RuntimeBackend.CPU)
            }
            val model = fixture(4L)
            val gguf = java.io.File(dir, model.ggufFileName)
            assertFalse(ModelStorage.isLoadCandidate(dir, model))
            gguf.writeBytes(ByteArray(4))
            assertFalse(ModelStorage.isLoadCandidate(dir, model))
            java.io.File(dir, "projector.gguf").writeBytes(ByteArray(1))
            assertTrue(ModelStorage.isLoadCandidate(dir, model))
            gguf.writeBytes(ByteArray(3))
            assertFalse(ModelStorage.isLoadCandidate(dir, model))
            gguf.writeBytes(ByteArray(0))
            assertFalse(ModelStorage.isLoadCandidate(dir, fixture(null)))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test fun modelLoadCodesMatchTheNativePolicyWithoutDependingOnEnumOrder() {
        assertEquals(0, RuntimeBackend.CPU.nativeLoadCode)
        assertEquals(1, RuntimeBackend.GPU_VULKAN.nativeLoadCode)
        assertEquals(2, RuntimeBackend.NPU_HEXAGON.nativeLoadCode)
    }

    @Test fun transferActionsRejectStaleDialogsAndAllowTheSameGgufAcrossCpuAndVulkan() {
        val gpu = bundled.resolvedForBackend(RuntimeBackend.GPU_VULKAN)
        val cpu = bundled.resolvedForBackend(RuntimeBackend.CPU)
        assertNull(RuntimeModelCompatibility.transferTarget(bundled, RuntimeBackend.GPU_VULKAN))
        assertNull(RuntimeModelCompatibility.transferTarget(gpu, RuntimeBackend.NPU_HEXAGON))
        assertEquals(cpu, RuntimeModelCompatibility.transferTarget(gpu, RuntimeBackend.CPU))
        assertEquals(gpu, RuntimeModelCompatibility.transferTarget(cpu, RuntimeBackend.GPU_VULKAN))
        assertEquals(bundled, RuntimeModelCompatibility.transferTarget(bundled, RuntimeBackend.NPU_HEXAGON))
    }

    @Test fun aCompletedTransferCannotSendWithNewSelectionWrongWeightsOrAnUnknownId() {
        val backend = RuntimeBackend.GPU_VULKAN
        val standard = bundled.resolvedForBackend(backend)
        fun resume(selected: ModelInfo, id: String?, downloaded: ModelInfo?) =
            RuntimeModelCompatibility.resumeModel(selected, backend, id, downloaded)
        assertEquals(standard, resume(standard, standard.id, standard))
        assertEquals(text, resume(text, null, null))
        assertNull(resume(text, "removed-model", text))
        assertNull(resume(text, bundled.id, standard))
        assertNull(resume(standard, bundled.id, bundled))
        assertNull(resume(limited, limited.id, limited))
        assertNull(resume(standard, null, standard))
    }

    @Test fun aStandardVariantIsBoundToItsOwnPathEvenWhenPreferencesChanged() {
        val candidates = ModelInfo.ALL_KNOWN_MODELS
        val variants = candidates.filter { it.standardVariant != null }
        assertTrue(variants.isNotEmpty())
        fun path(model: ModelInfo) = "/app/models/${model.effectiveDirName}/${model.ggufFileName}"
        for (backend in listOf(RuntimeBackend.CPU, RuntimeBackend.GPU_VULKAN)) {
            val chosen = text.resolvedForBackend(backend)
            for (raw in variants) {
                val file = raw.resolvedForBackend(backend)
                val actual = requireNotNull(MainActivityLifecycleGuard.resolveModelForPath(
                    path(file), chosen, candidates, ::path, activeBackend = backend,
                ))
                assertEquals(file, actual)
                assertNotEquals(chosen.id, actual.id)
                assertEquals(path(file), path(actual))
                assertNull(actual.expertsDirectory)
                assertNotNull(verdict(actual, runtime(backend)).selectedBackend)
                val wrong = requireNotNull(MainActivityLifecycleGuard.resolveModelForPath(
                    path(raw), chosen, candidates, ::path, activeBackend = backend,
                ))
                assertEquals(raw, wrong)
                assertNull(verdict(wrong, runtime(backend)).selectedBackend)
                assertFalse(RuntimeModelCompatibility.sameWeights(raw, file))
                assertTrue(RuntimeModelCompatibility.sameWeights(file, file.copy(variant = file.variant.copy(family = file.family.copy(title = "old label")))))

                // Switching back to HTP must not turn the old standard file
                // into a direct import or a tiled bundle with the same id.
                val stale = requireNotNull(MainActivityLifecycleGuard.resolveModelForPath(
                    path(file), text, candidates, ::path, activeBackend = RuntimeBackend.NPU_HEXAGON,
                ))
                assertTrue(RuntimeModelCompatibility.sameWeights(file, stale))
                assertNull(verdict(stale, runtime()).selectedBackend)
                assertTrue(CompatibilityReasonCode.WEIGHT_VARIANT_MISMATCH in verdict(stale, runtime()).reasonCodes)
                assertEquals(CapabilityBackend.HEXAGON, verdict(raw, runtime()).selectedBackend)
            }
        }
    }

    @Test fun optionalVisionPrewarmRechecksSelectionAdmissionAndPhysicalWeightsBeforeRequest() {
        val binding = LoadedModelBinding().apply { publish(bundled) }
        var selected = text
        val active = runtime()
        var leases = 0
        var requests = 0
        var ready = 0
        var afterLease: () -> Unit = {}
        var beforeRequest: () -> Unit = {}
        var afterRequest: () -> Unit = {}
        val unsafe = sun.misc.Unsafe::class.java.getDeclaredField("theUnsafe").apply {
            isAccessible = true
        }.get(null) as sun.misc.Unsafe
        val context = unsafe.allocateInstance(android.app.Application::class.java) as android.content.Context
        val worker = LlamaVisionPrewarmCoordinator(
            context = context, isDestroyed = { false }, isNativeLoaded = { true },
            isNativeCallTimedOut = { false }, isHexagonNpuMoe = { true }, isLoadedModelMoe = { true },
            isLocalApiUserExposed = { false }, hasDeferredVisionOnServer = { true },
            isVisionLoadedOnServer = { false }, markVisionLoadedOnServer = { ready++ },
            isEngineReady = { true }, loopbackPort = { 8080 }, loopbackToken = { "test" },
            prewarmTarget = {
                binding.matching(selected)?.takeIf { verdict(it, active).selectedBackend != null }
            },
            withLlmLease = { _, _, run ->
                leases++
                afterLease()
                run()
            },
            syncVisionTokenLimits = { beforeRequest() },
            prewarmRequest = { _, _ ->
                requests++
                afterRequest()
                LocalServerChatClient.VisionPrewarmResult("loaded", true, 5)
            },
            isImageStackActiveOrResident = { false },
            readMemoryAvailability = { VisionPrewarmPolicy.MIN_AVAIL_MEM_BYTES to false },
            dispatcher = kotlinx.coroutines.Dispatchers.Unconfined,
            logDebug = {}, logInfo = {}, logRuntime = {}, logWarn = { _, e -> throw e },
        )
        try {
            worker.prewarmAsync("selection changed")
            selected = bundled.resolvedForBackend(RuntimeBackend.CPU)
            worker.prewarmAsync("same id different weights")
            selected = bundled
            quarantine.quarantine(RuntimeBackendQuarantine.Backend.HEXAGON, "test")
            worker.prewarmAsync("quarantined")
            assertEquals(0, leases)
            quarantine.clearAll()
            afterLease = { selected = text }
            worker.prewarmAsync("switch during lease")
            assertEquals(1, leases)
            afterLease = {}
            selected = bundled
            beforeRequest = { quarantine.quarantine(RuntimeBackendQuarantine.Backend.HEXAGON, "test") }
            worker.prewarmAsync("isolation while syncing")
            assertEquals(0, requests)
            quarantine.clearAll()
            beforeRequest = {}
            afterRequest = { binding.publish(bundled.copy()) }
            worker.prewarmAsync("model reloaded while awaiting response")
            assertEquals(1, requests)
            assertEquals(0, ready)
            afterRequest = {}
            worker.prewarmAsync("ready")
            assertEquals(2, requests)
            assertEquals(1, ready)
        } finally {
            worker.shutdown()
        }
    }

    @Test fun localGgufWeightSizeOnlyWarnsAndNeverSwitchesBackend() {
        val localFile = (text.weights as StandardGgufPackage).copy(
            gguf = text.gguf.copy(bytes = 15_000_000_000L), quant = "Q4_K_M",
        )
        val direct = text.copy(
            variant = text.variant.copy(id = "read-only-local", packages = listOf(localFile)),
            localRelativePath = "local.gguf", architecture = "llama",
        )
        for (backend in listOf(RuntimeBackend.CPU, RuntimeBackend.GPU_VULKAN)) {
            val result = verdict(direct, runtime(backend, gb = 6))
            assertEquals(CapabilityBackend.fromWire(backend.name), result.selectedBackend)
            assertTrue(result.overrideAllowed)
            assertFalse(result.hardBlocked)
            assertEquals(R.string.model_activation_large_weights, result.notice())
            assertTrue(requireNotNull(result.safeMaxContextTokens) <= direct.maxContextSize)
        }
    }

    @Test fun displayedReasonsDistinguishCheckingTemporaryDisabledUnsupportedAndLimited() {
        assertEquals(R.string.model_activation_checking, verdict(text, null, probed = false).notice())
        assertEquals(R.string.model_activation_temporary, verdict(limited, runtime(RuntimeBackend.CPU)).notice())
        assertEquals(R.string.model_activation_disabled,
            verdict(limited, runtime(RuntimeBackend.CPU).copy(retryHtpOnRestart = false)).notice())
        assertEquals(R.string.model_activation_unsupported,
            verdict(limited, runtime(RuntimeBackend.CPU).copy(temporaryFallback = false)).notice())
        assertEquals(R.string.model_activation_image_library, verdict(image, runtime().copy(imageSkels = emptySet())).notice())
        assertEquals(R.string.model_activation_memory, verdict(image, runtime(gb = 6)).notice())
        assertEquals(R.string.model_activation_tiling, verdict(image, runtime(gb = 8)).notice())
        assertNull(verdict(text, runtime()).notice())
    }

    @Test fun nonQualcommAndMediaTekReportUnsupportedBackendWhileTransientArchFailureStaysPending() {
        val standard = bundled.resolvedForBackend(RuntimeBackend.GPU_VULKAN)

        val nonQualcomm = runtime(
            backend = RuntimeBackend.GPU_VULKAN,
            hex = BackendCapability(
                status = CapabilityStatus.NOT_PRESENT,
                reasonCode = "fastrpc_library_missing",
                rawArch = 0,
            ),
            socModel = "Tensor G4",
        )
        assertFalse(nonQualcomm.temporaryFallback)
        assertEquals(CapabilityBackend.VULKAN, verdict(standard, nonQualcomm).selectedBackend)
        val nonQualcommNpu = verdict(limited, nonQualcomm)
        assertEquals(CompatibilityStatus.UNAVAILABLE, nonQualcommNpu.status)
        assertTrue(nonQualcommNpu.hardBlocked)
        assertTrue(CompatibilityReasonCode.UNSUPPORTED_BACKEND in nonQualcommNpu.reasonCodes)

        val mediaTek = runtime(
            backend = RuntimeBackend.GPU_VULKAN,
            hex = BackendCapability(
                status = CapabilityStatus.NOT_PRESENT,
                reasonCode = "hexagon_policy_disabled",
                rawArch = 0,
            ),
            sdk = 30,
            socModel = "MT6893",
        )
        assertFalse(mediaTek.temporaryFallback)
        assertEquals(CapabilityBackend.VULKAN, verdict(standard, mediaTek).selectedBackend)
        val mediaTekNpu = verdict(limited, mediaTek)
        assertEquals(CompatibilityStatus.UNAVAILABLE, mediaTekNpu.status)
        assertTrue(mediaTekNpu.hardBlocked)
        assertTrue(CompatibilityReasonCode.UNSUPPORTED_BACKEND in mediaTekNpu.reasonCodes)

        val transientFastRpc = runtime(
            backend = RuntimeBackend.GPU_VULKAN,
            hex = BackendCapability(
                status = CapabilityStatus.FAILED,
                reasonCode = "arch_probe_failed",
                rawArch = 0,
            ),
            socModel = "SM8750",
        )
        assertTrue(transientFastRpc.temporaryFallback)
        assertTrue(transientFastRpc.retryHtpOnRestart)
        val transientNpu = verdict(limited, transientFastRpc)
        assertEquals(CompatibilityStatus.PENDING, transientNpu.status)
        assertFalse(transientNpu.hardBlocked)
        assertTrue(CompatibilityReasonCode.BACKEND_TEMPORARILY_UNAVAILABLE in transientNpu.reasonCodes)

        val runtimePolicyDisabled = runtime(
            backend = RuntimeBackend.GPU_VULKAN,
            hex = BackendCapability(
                status = CapabilityStatus.UNKNOWN,
                reasonCode = "hexagon_policy_disabled",
                rawArch = 0,
            ),
            socModel = "SM8750",
        )
        assertTrue(runtimePolicyDisabled.temporaryFallback)
        assertFalse(runtimePolicyDisabled.retryHtpOnRestart)
        val policyDisabledNpu = verdict(limited, runtimePolicyDisabled)
        assertEquals(CompatibilityStatus.UNAVAILABLE, policyDisabledNpu.status)
        assertTrue(CompatibilityReasonCode.BACKEND_DISABLED in policyDisabledNpu.reasonCodes)
    }
}
