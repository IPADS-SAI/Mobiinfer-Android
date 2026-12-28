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
import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.nio.channels.FileChannel
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.coroutines.resume

/** Sequential, disposable-process Tier 1 probing with a safe retryable fallback. */
class CapabilityProbeCoordinator(
    private val probeStep: suspend (Context, String, String) -> String? = { context, backend, tier0 ->
        bindAndProbe(context, backend, tier0)
    },
) {
    @Volatile private var currentProfile: DeviceCapabilityProfile? = null

    suspend fun ensure(
        context: Context,
        force: Boolean = false,
        staticProfile: DeviceCapabilityProfile? = null,
    ): DeviceCapabilityProfile = withContext(Dispatchers.IO) {
        val tier0 = staticProfile ?: DeviceCapabilityProfile.staticFor(context)
        if (!force) currentProfile?.takeIf {
            it.cacheFingerprint == tier0.cacheFingerprint && isCompleteCache(it)
        }?.let { return@withContext it }
        if (!force) readCached(context)?.takeIf {
            it.schemaVersion == DeviceCapabilityProfile.SCHEMA_VERSION &&
                it.cacheFingerprint == tier0.cacheFingerprint &&
                isCompleteCache(it)
        }?.let {
            currentProfile = it
            return@withContext it
        }

        val probeStarted = System.nanoTime()
        val results = linkedMapOf<ProbeBackend, BackendCapability>()
        for (backend in ProbeBackend.entries) {
            val started = System.nanoTime()
            val raw = withTimeoutOrNull(STEP_TIMEOUT_MS) {
                probeStep(context, backend.name, tier0.toJson())
            }
            val elapsedMs = (System.nanoTime() - started) / 1_000_000L
            val capability = raw?.let { parseBackend(it, tier0, backend) }
                ?: fallbackCapability(
                    backend,
                    if (elapsedMs >= STEP_TIMEOUT_MS - 100L) "probe_timeout" else "binder_died",
                    if (elapsedMs >= STEP_TIMEOUT_MS - 100L) CapabilityStatus.PENDING else CapabilityStatus.FAILED,
                )
            results[backend] = capability
        }
        val probeDurationMs = (System.nanoTime() - probeStarted) / 1_000_000L
        val profile = tier0.copy(probeDurationMs = probeDurationMs).withBackends(results)
        if (isCompleteCache(profile)) writeCached(context, profile)
        currentProfile = profile
        profile
    }

    companion object {
        private const val STEP_TIMEOUT_MS = 3_000L
        private val default = CapabilityProbeCoordinator()

        suspend fun ensureProfile(context: Context, force: Boolean = false): DeviceCapabilityProfile =
            default.ensure(context, force)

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
                        boundBinder = service
                        deathRecipient = IBinder.DeathRecipient { finish(null) }
                        runCatching { service.linkToDeath(deathRecipient, 0) }
                            .onFailure { finish(null) }
                            .onSuccess {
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
                if (serviceClass == null || !context.bindService(
                        Intent(context, serviceClass),
                        connection!!,
                        Context.BIND_AUTO_CREATE,
                    )
                ) finish(null)
                continuation.invokeOnCancellation { finish(null) }
            }

        private fun parseBackend(
            raw: String,
            tier0: DeviceCapabilityProfile,
            backend: ProbeBackend,
        ): BackendCapability? {
            val profile = DeviceCapabilityProfile.fromJson(raw) ?: return null
            if (profile.schemaVersion != DeviceCapabilityProfile.SCHEMA_VERSION ||
                profile.cacheFingerprint != tier0.cacheFingerprint
            ) return null
            return profile.backends[backend]
        }

        private fun fallbackCapability(
            backend: ProbeBackend,
            reason: String,
            status: CapabilityStatus,
        ): BackendCapability = BackendCapability(
            status = status,
            reasonCode = "${backend.name.lowercase()}_$reason",
        )

        private fun isCompleteCache(profile: DeviceCapabilityProfile): Boolean =
            profile.status != CapabilityStatus.PENDING &&
                ProbeBackend.entries.all { it in profile.backends } &&
                profile.backends.values.none { it.status == CapabilityStatus.PENDING }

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
