package com.mobiinfer.demo

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import org.json.JSONArray
import org.json.JSONObject
import java.security.MessageDigest
import java.io.File

enum class CapabilityStatus(val nativeCode: Int) {
    UNKNOWN(0), READY(1), NOT_PRESENT(2), UNSUPPORTED(3), FAILED(4), PENDING(5);

    companion object {
        fun fromWire(value: String?): CapabilityStatus =
            entries.firstOrNull { it.name == value } ?: UNKNOWN
    }
}

enum class ProbeBackend(val mask: Int, private val processSuffix: String) {
    HEXAGON(CapabilityProbePolicy.HTP, ":probe_htp"),
    VULKAN(CapabilityProbePolicy.VULKAN, ":probe_vk");

    internal fun ownsProcess(packageName: String, actualName: String?): Boolean =
        packageName.isNotBlank() && actualName == packageName + processSuffix

    companion object {
        fun fromWire(value: String?): ProbeBackend? = entries.firstOrNull { it.name == value }
    }
}

data class BackendCapability(
    val status: CapabilityStatus = CapabilityStatus.UNKNOWN,
    val reasonCode: String = "",
    val smokeOps: List<String> = emptyList(),
    val failedOps: List<String> = emptyList(),
    val rawArch: Int = 0,
    val selectedSkel: Int = 0,
    val nHvx: Int = 0,
    val nHmx: Int = 0,
    val vtcmBytes: Long = 0L,
    val capabilitiesMask: Long = 0L,
    val apiVersion: Long = 0L,
    val driverVersion: Long = 0L,
    val vendorId: Int = 0,
    val deviceId: Int = 0,
    val driverId: Int = 0,
    val extensionCount: Int = 0,
)

data class DeviceCapabilityProfile(
    val schemaVersion: Int = SCHEMA_VERSION,
    val source: String = "STATIC",
    val status: CapabilityStatus = CapabilityStatus.UNKNOWN,
    val cacheFingerprint: String,
    val sdkInt: Int,
    val abi: String,
    val socModel: String,
    val ramBytes: Long,
    val shippedSkels: List<Int> = emptyList(),
    val backends: Map<ProbeBackend, BackendCapability> = emptyMap(),
    val reasonCode: String = "",
    val probeDurationMs: Long = 0L,
) {
    internal fun matchesDevice(device: DeviceCapabilityProfile): Boolean =
        schemaVersion == SCHEMA_VERSION && source == "PROBED" &&
            cacheFingerprint.isNotBlank() && cacheFingerprint == device.cacheFingerprint &&
            sdkInt == device.sdkInt && abi == device.abi && socModel == device.socModel &&
            ramBytes == device.ramBytes && shippedSkels == device.shippedSkels

    fun toJson(): String {
        val root = JSONObject()
            .put("schema_version", schemaVersion)
            .put("source", source)
            .put("status", status.name)
            .put("cache_fingerprint", cacheFingerprint)
            .put("sdk_int", sdkInt)
            .put("abi", abi)
            .put("soc_model", socModel)
            .put("ram_bytes", ramBytes)
            .put("shipped_skels", JSONArray(shippedSkels))
            .put("reason_code", reasonCode)
            .put("probe_duration_ms", probeDurationMs)
        val backendJson = JSONObject()
        backends.forEach { (backend, capability) ->
            backendJson.put(backend.name, capability.toJson())
        }
        return root.put("backends", backendJson).toString()
    }

    fun withBackends(updated: Map<ProbeBackend, BackendCapability>): DeviceCapabilityProfile =
        copy(
            source = "PROBED",
            status = aggregateStatus(updated.values),
            backends = updated,
            reasonCode = if (updated.values.any { it.status == CapabilityStatus.READY }) "" else "no_backend_ready",
        )

    companion object {
        const val SCHEMA_VERSION = 2

        fun staticFor(context: Context): DeviceCapabilityProfile {
            val soc = ModelPrefsStore.currentSocModel()
            val abi = Build.SUPPORTED_ABIS.firstOrNull().orEmpty()
            val ram = ActivityManager.MemoryInfo().let { info ->
                (context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager)
                    ?.also { it.getMemoryInfo(info) }
                info.totalMem
            }
            val sdk = Build.VERSION.SDK_INT
            val shippedSkels = shippedSkels(context)
            val fingerprint = fingerprint(context, sdk, abi, soc, ram, shippedSkels)
            return DeviceCapabilityProfile(
                cacheFingerprint = fingerprint,
                sdkInt = sdk,
                abi = abi,
                socModel = soc,
                ramBytes = ram,
                shippedSkels = shippedSkels,
            )
        }

        fun fromJson(raw: String): DeviceCapabilityProfile? = runCatching {
            val root = JSONObject(raw)
            val backends = mutableMapOf<ProbeBackend, BackendCapability>()
            root.optJSONObject("backends")?.let { obj ->
                obj.keys().forEach { key ->
                    val backend = ProbeBackend.fromWire(key) ?: return@forEach
                    backends[backend] = backendCapabilityFromJson(obj.optJSONObject(key))
                }
            }
            DeviceCapabilityProfile(
                schemaVersion = root.optInt("schema_version", 0),
                source = root.optString("source", "STATIC"),
                status = CapabilityStatus.fromWire(root.optString("status", null)),
                cacheFingerprint = root.optString("cache_fingerprint", ""),
                sdkInt = root.optInt("sdk_int", 0),
                abi = root.optString("abi", ""),
                socModel = root.optString("soc_model", ""),
                ramBytes = root.optLong("ram_bytes", 0L),
                shippedSkels = root.optJSONArray("shipped_skels")?.let { array ->
                    buildList { repeat(array.length()) { index -> add(array.optInt(index)) } }
                } ?: emptyList(),
                backends = backends,
                reasonCode = root.optString("reason_code", ""),
                probeDurationMs = root.optLong("probe_duration_ms", 0L),
            )
        }.getOrNull()

        fun errorJson(tier0: String, backend: String, reason: String): String = runCatching {
            val root = JSONObject(tier0)
            root.put("source", "PROBED")
                .put("status", CapabilityStatus.FAILED.name)
                .put("reason_code", reason)
            val backendJson = root.optJSONObject("backends") ?: JSONObject()
            backendJson.put(
                backend,
                BackendCapability(
                    status = CapabilityStatus.FAILED,
                    reasonCode = reason,
                ).toJson(),
            )
            root.put("backends", backendJson).toString()
        }.getOrElse {
            JSONObject()
                .put("schema_version", SCHEMA_VERSION)
                .put("source", "PROBED")
                .put("status", CapabilityStatus.FAILED.name)
                .put("reason_code", reason)
                .put("backends", JSONObject())
                .toString()
        }

        private fun shippedSkels(context: Context): List<Int> = runCatching {
            val dir = context.applicationInfo.nativeLibraryDir?.let { File(it) }
            dir?.listFiles()?.filter { it.isFile }?.mapNotNull { file ->
                Regex("^libggml-htp-v(\\d+)\\.so$")
                    .matchEntire(file.name)?.groupValues?.getOrNull(1)?.toIntOrNull()
            }?.distinct()?.sorted() ?: emptyList()
        }.getOrDefault(emptyList())

        private fun fingerprint(
            context: Context, sdk: Int, abi: String, soc: String, ram: Long, shippedSkels: List<Int>,
        ): String {
            val packageVersion = runCatching {
                @Suppress("DEPRECATION")
                context.packageManager.getPackageInfo(context.packageName, 0).let {
                    it.versionCode.toString() + "@" + it.lastUpdateTime
                }
            }.getOrDefault("")
            val stable = listOf(
                SCHEMA_VERSION, sdk, abi, soc, ram, Build.FINGERPRINT, packageVersion,
                BuildConfig.GIT_COMMIT, shippedSkels.joinToString(","),
            ).joinToString("|")
            return MessageDigest.getInstance("SHA-256")
                .digest(stable.toByteArray(Charsets.UTF_8))
                .joinToString("") { byte -> "%02x".format(byte) }
        }

        private fun aggregateStatus(values: Collection<BackendCapability>): CapabilityStatus = when {
            values.any { it.status == CapabilityStatus.READY } -> CapabilityStatus.READY
            values.any { it.status == CapabilityStatus.PENDING } -> CapabilityStatus.PENDING
            values.isNotEmpty() && values.all { it.status == CapabilityStatus.NOT_PRESENT } -> CapabilityStatus.NOT_PRESENT
            values.any { it.status == CapabilityStatus.FAILED } -> CapabilityStatus.FAILED
            else -> CapabilityStatus.UNKNOWN
        }
    }
}

private fun BackendCapability.toJson(): JSONObject = JSONObject()
    .put("status", status.name)
    .put("reason_code", reasonCode)
    .put("smoke_ops", JSONArray(smokeOps))
    .put("failed_ops", JSONArray(failedOps))
    .put("raw_arch", rawArch)
    .put("selected_skel", selectedSkel)
    .put("n_hvx", nHvx)
    .put("n_hmx", nHmx)
    .put("vtcm_bytes", vtcmBytes)
    .put("capabilities_mask", capabilitiesMask)
    .put("api_version", apiVersion)
    .put("driver_version", driverVersion)
    .put("vendor_id", vendorId)
    .put("device_id", deviceId)
    .put("driver_id", driverId)
    .put("extension_count", extensionCount)

private fun backendCapabilityFromJson(value: JSONObject?): BackendCapability {
    if (value == null) return BackendCapability()
    fun strings(key: String): List<String> {
        val array = value.optJSONArray(key) ?: return emptyList()
        return buildList { repeat(array.length()) { index -> array.optString(index).takeIf(String::isNotEmpty)?.let(::add) } }
    }
    return BackendCapability(
        status = CapabilityStatus.fromWire(value.optString("status", null)),
        reasonCode = value.optString("reason_code", ""),
        smokeOps = strings("smoke_ops"),
        failedOps = strings("failed_ops"),
        rawArch = value.optInt("raw_arch", 0),
        selectedSkel = value.optInt("selected_skel", 0),
        nHvx = value.optInt("n_hvx", 0),
        nHmx = value.optInt("n_hmx", 0),
        vtcmBytes = value.optLong("vtcm_bytes", 0L),
        capabilitiesMask = value.optLong("capabilities_mask", 0L),
        apiVersion = value.optLong("api_version", 0L),
        driverVersion = value.optLong("driver_version", 0L),
        vendorId = value.optInt("vendor_id", 0),
        deviceId = value.optInt("device_id", 0),
        driverId = value.optInt("driver_id", 0),
        extensionCount = value.optInt("extension_count", 0),
    )
}
