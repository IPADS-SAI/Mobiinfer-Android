package com.mobiinfer.demo

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.IBinder
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.File
import java.io.RandomAccessFile

/** Each attempt owns a fresh callback, including retries after a timeout. */
internal class ProbeExchange<T : Any> {
    private val connection = CompletableDeferred<T?>()
    private val result = CompletableDeferred<String?>()

    fun connected(remote: T) { connection.complete(remote) }
    fun disconnected() {
        connection.complete(null)
        result.complete(null)
    }

    suspend fun run(
        bind: () -> Boolean,
        request: (T, (String?) -> Unit) -> Boolean,
        release: () -> Unit,
    ): String? {
        try {
            if (!bind()) return null
            val remote = connection.await() ?: return null
            if (!request(remote) { result.complete(it) }) return null
            return result.await()
        } finally {
            connection.cancel()
            result.cancel()
            release()
        }
    }
}

/** Probes run sequentially on IO to avoid two cold driver initializations competing for memory. */
class CapabilityProbeCoordinator(
    internal val timeoutMs: Long = DEFAULT_TIMEOUT_MS,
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
        hexagonUnsupportedByPolicy: Boolean = false,
    ): DeviceCapabilityProfile = withContext(Dispatchers.IO) {
        probeLock.withLock {
            val tier0 = staticProfile ?: DeviceCapabilityProfile.staticFor(context)
            val mediaTekPolicyDisabled =
                hexagonUnsupportedByPolicy || CapabilityProbePolicy.isMediaTekSoc(tier0.socModel)
            val cached = if (force) null else {
                currentProfile?.takeIf { it.matchesDevice(tier0) }
                    ?: readCached(context)?.takeIf { it.matchesDevice(tier0) && isCompleteCache(it) }
            }
            val allAllowedCached = cached != null && isCompleteCache(cached) &&
                ProbeBackend.entries.all { backend ->
                    CapabilityProbePolicy.enabled(allowed, backend) ||
                        (backend == ProbeBackend.HEXAGON && mediaTekPolicyDisabled &&
                            CapabilityProbePolicy.unsupportedHtp(cached))
                }
            if (allAllowedCached) {
                currentProfile = cached
                return@withLock cached
            }

            val started = System.nanoTime()
            val results = linkedMapOf<ProbeBackend, BackendCapability>()
            for (backend in ProbeBackend.entries) {
                results[backend] = when {
                    !CapabilityProbePolicy.enabled(allowed, backend) ->
                        if (backend == ProbeBackend.HEXAGON && mediaTekPolicyDisabled) {
                            fallbackCapability(backend, "policy_disabled", CapabilityStatus.NOT_PRESENT)
                        } else {
                            fallbackCapability(backend, "policy_disabled", CapabilityStatus.UNKNOWN)
                        }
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
        internal const val DEFAULT_TIMEOUT_MS = 8_000L
        private val default = CapabilityProbeCoordinator()

        suspend fun ensureProfile(
            context: Context,
            allowed: Int,
            force: Boolean = false,
            hexagonUnsupportedByPolicy: Boolean = false,
        ): DeviceCapabilityProfile =
            default.ensure(
                context,
                force,
                allowed = allowed,
                hexagonUnsupportedByPolicy = hexagonUnsupportedByPolicy,
            )

        fun cachedProfile(): DeviceCapabilityProfile? = default.currentProfile

        private suspend fun bindAndProbe(context: Context, backend: String, tier0: String): String? {
            val serviceClass = when (ProbeBackend.fromWire(backend)) {
                ProbeBackend.HEXAGON -> CapabilityProbeHexagonService::class.java
                ProbeBackend.VULKAN -> CapabilityProbeVulkanService::class.java
                null -> return null
            }
            val exchange = ProbeExchange<IBinder>()
            val connection = object : ServiceConnection {
                override fun onServiceConnected(name: ComponentName, service: IBinder) = exchange.connected(service)
                override fun onServiceDisconnected(name: ComponentName) = exchange.disconnected()
                override fun onBindingDied(name: ComponentName) = exchange.disconnected()
                override fun onNullBinding(name: ComponentName) = exchange.disconnected()
            }
            val death = IBinder.DeathRecipient { exchange.disconnected() }
            var linked: IBinder? = null
            return exchange.run(
                bind = { context.bindService(Intent(context, serviceClass), connection, Context.BIND_AUTO_CREATE) },
                request = { remote, callback ->
                    remote.linkToDeath(death, 0)
                    linked = remote
                    CapabilityProbeService.request(remote, tier0, callback)
                },
                release = {
                    try {
                        runCatchingNonCancellation { linked?.unlinkToDeath(death, 0) }
                    } finally {
                        runCatchingNonCancellation { context.unbindService(connection) }
                    }
                },
            )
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

        internal fun cacheable(profile: DeviceCapabilityProfile, backend: ProbeBackend): Boolean =
            CapabilityProbePolicy.ready(profile, backend) ||
                (backend == ProbeBackend.HEXAGON && CapabilityProbePolicy.unsupportedHtp(profile))

        internal fun isCompleteCache(profile: DeviceCapabilityProfile): Boolean =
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
