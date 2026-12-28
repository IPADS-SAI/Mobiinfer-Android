package com.mobiinfer.demo

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.IBinder
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.File
import java.io.RandomAccessFile
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.coroutines.resume

/** Sequential, disposable-process Tier 1 probing with a safe retryable fallback. */
class CapabilityProbeCoordinator(
    private val timeoutMs: Long = 3_000L,
    private val probeStep: suspend (Context, String, String) -> String? = { context, backend, tier0 ->
        bindAndProbe(context, backend, tier0)
    },
) {
    private val probeLock = Mutex()
    @Volatile private var currentProfile: DeviceCapabilityProfile? = null

    suspend fun ensure(
        context: Context,
        force: Boolean = false,
        staticProfile: DeviceCapabilityProfile? = null,
        allowed: Int = CapabilityProbePolicy.ALL,
    ): DeviceCapabilityProfile = withContext(Dispatchers.IO) {
        probeLock.withLock {
            val tier0 = staticProfile ?: DeviceCapabilityProfile.staticFor(context)
            val cached = if (force) null else {
                currentProfile?.takeIf { it.matchesDevice(tier0) }
                    ?: readCached(context)?.takeIf { it.matchesDevice(tier0) && isCompleteCache(it) }
            }
            if (allowed == CapabilityProbePolicy.ALL && cached != null && isCompleteCache(cached)) {
                currentProfile = cached
                return@withLock cached
            }

            val started = System.nanoTime()
            val results = linkedMapOf<ProbeBackend, BackendCapability>()
            for (backend in ProbeBackend.entries) {
                results[backend] = when {
                    !CapabilityProbePolicy.enabled(allowed, backend) ->
                        fallbackCapability(backend, "policy_disabled", CapabilityStatus.UNKNOWN)
                    cached != null && cacheable(cached, backend) -> cached.backends.getValue(backend)
                    else -> probeOne(context, tier0, backend)
                }
            }
            val duration = (System.nanoTime() - started) / 1_000_000L
            val profile = tier0.copy(probeDurationMs = duration).withBackends(results)
            if (isCompleteCache(profile)) {
                writeCached(context, profile)
            } else if (force) {
                // Never resurrect a previously successful result after a failed remeasurement.
                cacheFile(context)?.delete()
            }
            currentProfile = profile
            profile
        }
    }

    private suspend fun probeOne(
        context: Context,
        device: DeviceCapabilityProfile,
        backend: ProbeBackend,
    ): BackendCapability = try {
        withTimeoutOrNull(timeoutMs) {
            val raw = probeStep(context, backend.name, device.toJson())
            if (raw == null) fallbackCapability(backend, "binder_died", CapabilityStatus.FAILED)
            else parseBackend(raw, device, backend)
                ?: fallbackCapability(backend, "invalid_result", CapabilityStatus.FAILED)
        } ?: fallbackCapability(backend, "probe_timeout", CapabilityStatus.PENDING)
    } catch (e: CancellationException) {
        throw e
    } catch (_: Exception) {
        fallbackCapability(backend, "probe_exception", CapabilityStatus.FAILED)
    }

    companion object {
        private val default = CapabilityProbeCoordinator()

        suspend fun ensureProfile(context: Context, allowed: Int, force: Boolean = false): DeviceCapabilityProfile =
            default.ensure(context, force, allowed = allowed)

        fun cachedProfile(): DeviceCapabilityProfile? = default.currentProfile

        private suspend fun bindAndProbe(context: Context, backend: String, tier0: String): String? =
            suspendCancellableCoroutine { continuation ->
                val finished = AtomicBoolean(false)
                val ioScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
                var connection: ServiceConnection? = null
                var deathRecipient: IBinder.DeathRecipient? = null
                var boundBinder: IBinder? = null

                fun finish(value: String?) {
                    if (!finished.compareAndSet(false, true)) return
                    deathRecipient?.let { recipient ->
                        runCatching { boundBinder?.unlinkToDeath(recipient, 0) }
                    }
                    connection?.let { runCatching { context.unbindService(it) } }
                    ioScope.cancel()
                    if (continuation.isActive) continuation.resume(value)
                }

                connection = object : ServiceConnection {
                    override fun onServiceConnected(name: ComponentName, service: IBinder) {
                        if (finished.get()) return
                        boundBinder = service
                        deathRecipient = IBinder.DeathRecipient { finish(null) }
                        runCatching { service.linkToDeath(deathRecipient, 0) }
                            .onFailure { finish(null) }
                            .onSuccess {
                                if (finished.get()) {
                                    runCatching { service.unlinkToDeath(deathRecipient, 0) }
                                    return
                                }
                                // Binder transact is deliberately dispatched away from this callback.
                                ioScope.launch {
                                    val response = runCatchingNonCancellation {
                                        CapabilityProbeService.call(service, tier0, backend)
                                    }.getOrNull()
                                    finish(response)
                                }
                            }
                    }

                    override fun onServiceDisconnected(name: ComponentName) = finish(null)
                    override fun onBindingDied(name: ComponentName) = finish(null)
                    override fun onNullBinding(name: ComponentName) = finish(null)
                }
                val serviceClass = when (ProbeBackend.fromWire(backend)) {
                    ProbeBackend.HEXAGON -> CapabilityProbeHexagonService::class.java
                    ProbeBackend.VULKAN -> CapabilityProbeVulkanService::class.java
                    null -> null
                }
                val bound = serviceClass != null && runCatchingNonCancellation {
                    context.bindService(Intent(context, serviceClass), connection, Context.BIND_AUTO_CREATE)
                }.getOrDefault(false)
                if (!bound) finish(null)
                continuation.invokeOnCancellation { finish(null) }
            }

        private fun parseBackend(
            raw: String,
            tier0: DeviceCapabilityProfile,
            backend: ProbeBackend,
        ): BackendCapability? {
            val profile = DeviceCapabilityProfile.fromJson(raw) ?: return null
            if (!profile.matchesDevice(tier0) || profile.backends.keys != setOf(backend)) return null
            val result = profile.backends[backend] ?: return null
            if (result.status == CapabilityStatus.READY &&
                (profile.status != CapabilityStatus.READY || !CapabilityProbePolicy.ready(profile, backend))
            ) return null
            return result
        }

        private fun fallbackCapability(
            backend: ProbeBackend,
            reason: String,
            status: CapabilityStatus,
        ): BackendCapability = BackendCapability(
            status = status,
            reasonCode = "${backend.name.lowercase()}_$reason",
        )

        private fun cacheable(profile: DeviceCapabilityProfile, backend: ProbeBackend): Boolean =
            CapabilityProbePolicy.ready(profile, backend) ||
                (backend == ProbeBackend.HEXAGON && CapabilityProbePolicy.unsupportedHtp(profile))

        private fun isCompleteCache(profile: DeviceCapabilityProfile): Boolean =
            profile.status == CapabilityStatus.READY && ProbeBackend.entries.all { cacheable(profile, it) }

        private fun cacheFile(context: Context): File? = runCatching {
            File(context.noBackupFilesDir, "capability/tier1.json")
        }.getOrNull()

        private fun readCached(context: Context): DeviceCapabilityProfile? = runCatching {
            cacheFile(context)?.takeIf { it.isFile }?.let { DeviceCapabilityProfile.fromJson(it.readText()) }
        }.getOrNull()

        private fun writeCached(context: Context, profile: DeviceCapabilityProfile) {
            val destination = cacheFile(context) ?: return
            runCatching {
                val parent = destination.parentFile ?: return@runCatching
                parent.mkdirs()
                val lockFile = File(parent, "${destination.name}.lock")
                RandomAccessFile(lockFile, "rw").use { lock ->
                    lock.channel.use { channel ->
                        channel.lock().use {
                            val temporary = File(parent, "${destination.name}.${System.nanoTime()}.tmp")
                            RandomAccessFile(temporary, "rw").use { output ->
                                output.setLength(0L)
                                output.write(profile.toJson().toByteArray(Charsets.UTF_8))
                                output.fd.sync()
                            }
                            if (!temporary.renameTo(destination)) {
                                temporary.delete()
                            }
                        }
                    }
                }
            }
        }
    }
}
