package com.mobiinfer.demo.trust

import android.content.Context
import android.content.SharedPreferences
import androidx.core.content.edit
import com.mobiinfer.demo.LocalServerChatClient
import com.mobiinfer.demo.tools.AgentToolsProtocol
import com.mobiinfer.demo.tools.SsrfGuard
import com.mobiinfer.demo.tools.UntrustedContentEnvelope
import java.nio.ByteBuffer
import java.nio.charset.StandardCharsets
import java.security.GeneralSecurityException
import java.security.SecureRandom
import java.util.Locale

/**
 * Signed endpoint-refresh announcement and mDNS TXT codec enabling already-paired
 * MobiInfer peers to survive DHCP IP rotations on Wi-Fi / Tailscale networks
 * without trusting unauthenticated mDNS advertisements.
 *
 * Security invariants:
 * - Unauthenticated mDNS TXT records NEVER alter [PeerTrustStore] endpoints and
 *   NEVER auto-trust unknown DIDs.
 * - Endpoint updates require a [SignedEndpointAnnouncement] signed by the peer's
 *   pinned ECDSA P-256 key, validated within [ReplayWindowGuard]'s clock window
 *   and single-use nonce cache.
 */
data class SignedEndpointAnnouncement(
    val schemaVersion: Int = SCHEMA_VERSION,
    val did: String,
    val endpoints: List<PeerEndpoint>,
    val timestampMs: Long,
    val nonce: String,
    val signatureBase64: String,
) {
    fun toJson(): String = AgentToolsProtocol.serializeJsonValue(
        linkedMapOf(
            "schema_version" to schemaVersion,
            "did" to did,
            "endpoints" to endpoints.map { it.toMap() },
            "timestamp_ms" to timestampMs,
            "nonce" to nonce,
            "signature" to signatureBase64,
        )
    )

    companion object {
        const val SCHEMA_VERSION: Int = 1
        private const val MAX_JSON_BYTES: Int = 16_384
        private val NONCE_HEX_REGEX = Regex("^[0-9a-f]{32}$")

        fun create(
            issuer: LocalAgentIdentity,
            endpoints: List<PeerEndpoint>,
            nowMs: Long = System.currentTimeMillis(),
            random: SecureRandom = SecureRandom(),
        ): SignedEndpointAnnouncement {
            require(endpoints.isNotEmpty() && endpoints.size <= SignedPairingInvite.MAX_ENDPOINTS_PER_PEER) {
                "endpoints must contain 1..${SignedPairingInvite.MAX_ENDPOINTS_PER_PEER} entries"
            }
            val deduped = endpoints.distinctBy { "${it.normalizedScheme}://${it.normalizedHost}:${it.port}" }
            val nonce = UntrustedContentEnvelope.generateNonce(random)
            val transcript = buildTranscript(
                schemaVersion = SCHEMA_VERSION,
                did = issuer.did,
                endpoints = deduped,
                timestampMs = nowMs,
                nonce = nonce,
            )
            val sig = issuer.signTranscript(transcript, random)
            return SignedEndpointAnnouncement(
                schemaVersion = SCHEMA_VERSION,
                did = issuer.did,
                endpoints = deduped,
                timestampMs = nowMs,
                nonce = nonce,
                signatureBase64 = AgentCrypto.base64Encode(sig),
            )
        }

        fun fromJson(rawJson: String): SignedEndpointAnnouncement {
            val bytes = rawJson.toByteArray(StandardCharsets.UTF_8)
            if (bytes.isEmpty() || bytes.size > MAX_JSON_BYTES) {
                throw IllegalArgumentException("Endpoint announcement empty or exceeds size cap")
            }
            val map = LocalServerChatClient.MinimalJson.parse(rawJson.trim()) as? Map<*, *>
                ?: throw IllegalArgumentException("Endpoint announcement must be a JSON object")

            val schema = (map["schema_version"] as? Number)?.toInt()
                ?: throw IllegalArgumentException("Missing schema_version")
            val did = (map["did"] as? String)?.trim()?.lowercase(Locale.ROOT).orEmpty()
            val rawEndpoints = map["endpoints"] as? List<*>
                ?: throw IllegalArgumentException("Missing endpoints")
            val endpoints = rawEndpoints.map { item ->
                val epMap = item as? Map<*, *> ?: throw IllegalArgumentException("Malformed endpoint")
                PeerEndpoint.fromMap(epMap)
            }
            val timestampMs = (map["timestamp_ms"] as? Number)?.toLong()
                ?: throw IllegalArgumentException("Missing timestamp_ms")
            val nonce = (map["nonce"] as? String)?.trim()?.lowercase(Locale.ROOT).orEmpty()
            val sig = (map["signature"] as? String)?.trim().orEmpty()

            if (!NONCE_HEX_REGEX.matches(nonce) || did.isEmpty() || sig.isEmpty()) {
                throw IllegalArgumentException("Malformed announcement fields")
            }

            return SignedEndpointAnnouncement(
                schemaVersion = schema,
                did = did,
                endpoints = endpoints,
                timestampMs = timestampMs,
                nonce = nonce,
                signatureBase64 = sig,
            )
        }

        internal fun buildTranscript(
            schemaVersion: Int,
            did: String,
            endpoints: List<PeerEndpoint>,
            timestampMs: Long,
            nonce: String,
        ): ByteArray {
            val canonicalEndpoints = endpoints.joinToString("|") { ep ->
                "${ep.normalizedScheme}://${ep.normalizedHost}:${ep.port}#${ep.transportHint.name}"
            }
            return AgentCrypto.buildLengthPrefixedTranscript(
                domainTag = "mobiinfer-endpoint-announce-v1",
                parts = listOf(
                    ByteBuffer.allocate(4).putInt(schemaVersion).array(),
                    did.toByteArray(StandardCharsets.UTF_8),
                    canonicalEndpoints.toByteArray(StandardCharsets.UTF_8),
                    ByteBuffer.allocate(8).putLong(timestampMs).array(),
                    nonce.toByteArray(StandardCharsets.UTF_8),
                ),
            )
        }
    }
}

/**
 * Coordinates mDNS (`_mobiinfer-a2a._tcp.`) TXT discovery hints and applies
 * cryptographically verified [SignedEndpointAnnouncement] updates to [PeerTrustStore].
 */
class PeerDiscoveryCoordinator(
    private val trustStore: PeerTrustStore,
    private val replayGuard: ReplayWindowGuard = ReplayWindowGuard(),
    private val clockMs: () -> Long = System::currentTimeMillis,
) {

    data class DiscoveredMdnsHint(
        val did: String,
        val protocolVersion: String,
        val host: String,
        val port: Int,
    )

    /**
     * Returns `true` only if an mDNS TXT hint corresponds to an already-TRUSTED
     * peer whose currently pinned endpoints do not yet contain `(host, port)`,
     * indicating the caller should fetch/verify a [SignedEndpointAnnouncement].
     */
    fun shouldRefreshTrustedPeer(hint: DiscoveredMdnsHint): Boolean {
        if (hint.protocolVersion != SignedPeerEnvelope.PROTOCOL_VERSION) return false
        val record = trustStore.getPeer(hint.did) ?: return false
        if (record.state != PeerTrustState.TRUSTED) return false
        return record.endpoints.none { ep ->
            ep.normalizedHost.equals(hint.host.trim(), ignoreCase = true) && ep.port == hint.port
        }
    }

    /**
     * Verifies [announcement] against the peer's pinned ECDSA key and replay
     * window, then atomically updates the peer's endpoints in [PeerTrustStore].
     */
    fun applyVerifiedEndpointRefresh(
        announcement: SignedEndpointAnnouncement,
        nowMs: Long = clockMs(),
    ): TrustedPeerRecord {
        if (announcement.schemaVersion != SignedEndpointAnnouncement.SCHEMA_VERSION) {
            throw GeneralSecurityException("Unsupported announcement schemaVersion=${announcement.schemaVersion}")
        }
        if (announcement.endpoints.isEmpty() ||
            announcement.endpoints.size > SignedPairingInvite.MAX_ENDPOINTS_PER_PEER
        ) {
            throw GeneralSecurityException("Announcement endpoints count out of bounds")
        }
        if (!replayGuard.isWithinClockWindow(announcement.timestampMs, nowMs)) {
            throw GeneralSecurityException("Endpoint announcement timestamp outside clock window")
        }

        val record = trustStore.getPeer(announcement.did)
            ?: throw GeneralSecurityException("Refusing endpoint update for unknown DID ${announcement.did}")
        if (record.state != PeerTrustState.TRUSTED) {
            throw GeneralSecurityException("Refusing endpoint update for ${record.state.wireName} peer ${record.did}")
        }
        if (replayGuard.isSeen(record.did, announcement.nonce, nowMs)) {
            throw GeneralSecurityException("Replayed endpoint announcement nonce rejected")
        }

        val transcript = SignedEndpointAnnouncement.buildTranscript(
            schemaVersion = announcement.schemaVersion,
            did = record.did,
            endpoints = announcement.endpoints,
            timestampMs = announcement.timestampMs,
            nonce = announcement.nonce,
        )
        val sigBytes = AgentCrypto.base64Decode(announcement.signatureBase64)
        if (!AgentCrypto.verifyEcdsaSha256(record.card.signingPublicKey(), transcript, sigBytes)) {
            throw GeneralSecurityException("Endpoint announcement ECDSA signature verification failed")
        }
        if (!replayGuard.recordVerifiedNonce(record.did, announcement.nonce, nowMs)) {
            throw GeneralSecurityException("Concurrent replay of endpoint announcement rejected")
        }

        return trustStore.updateEndpoints(
            did = record.did,
            endpoints = announcement.endpoints,
            nowMs = nowMs,
        )
    }

    companion object {
        const val MDNS_SERVICE_TYPE: String = "_mobiinfer-a2a._tcp."
        const val MDNS_SERVICE_NAME_PREFIX: String = "MobiInferPeer"
        private const val TXT_KEY_DID: String = "did"
        private const val TXT_KEY_PROTOCOL: String = "proto"
        private val DID_REGEX = Regex("^did:mobi:[0-9a-f]{40}$")

        fun buildMdnsTxtAttributes(did: String): Map<String, String> {
            val normalized = did.trim().lowercase(Locale.ROOT)
            require(DID_REGEX.matches(normalized)) { "Invalid agent DID for mDNS TXT: $did" }
            return linkedMapOf(
                TXT_KEY_DID to normalized,
                TXT_KEY_PROTOCOL to SignedPeerEnvelope.PROTOCOL_VERSION,
            )
        }

        fun parseMdnsTxtHint(
            attributes: Map<String, ByteArray?>,
            resolvedHost: String,
            resolvedPort: Int,
        ): DiscoveredMdnsHint? {
            if (resolvedPort !in 1..65_535) return null
            val cleanHost = resolvedHost.trim().removePrefix("/")
            if (cleanHost.isEmpty()) return null
            val rawDid = attributes[TXT_KEY_DID]
                ?.toString(StandardCharsets.UTF_8)
                ?.trim()
                ?.lowercase(Locale.ROOT)
                ?: return null
            if (!DID_REGEX.matches(rawDid)) return null
            val proto = attributes[TXT_KEY_PROTOCOL]
                ?.toString(StandardCharsets.UTF_8)
                ?.trim()
                .orEmpty()
            if (proto != SignedPeerEnvelope.PROTOCOL_VERSION) return null
            return DiscoveredMdnsHint(
                did = rawDid,
                protocolVersion = proto,
                host = cleanHost,
                port = resolvedPort,
            )
        }
    }
}

/**
 * Isolated app-private preference store for opt-in Peer Agent collaboration.
 *
 * Defaults strictly to OFF (`enabled = false`, `lanListeningEnabled = false`) so
 * MobiInfer incurs zero background listener, mDNS, or prompt overhead until enabled.
 */
data class PeerAgentsConfig(
    val enabled: Boolean = false,
    val lanListeningEnabled: Boolean = false,
    val listenPort: Int = PeerA2aLocalServer.DEFAULT_PORT,
    val allowMeteredNetwork: Boolean = false,
)

object PeerAgentsPrefsStore {
    const val PREFS_NAME: String = "peer_agents_prefs"
    const val KEY_ENABLED: String = "peer_agents_enabled"
    const val KEY_LAN_LISTENING_ENABLED: String = "peer_agents_lan_listening"
    const val KEY_LISTEN_PORT: String = "peer_agents_listen_port"
    const val KEY_ALLOW_METERED: String = "peer_agents_allow_metered"

    internal fun prefs(context: Context): SharedPreferences =
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun load(context: Context): PeerAgentsConfig = load(prefs(context))

    @Synchronized
    fun load(preferences: SharedPreferences): PeerAgentsConfig {
        val rawPort = preferences.getInt(KEY_LISTEN_PORT, PeerA2aLocalServer.DEFAULT_PORT)
        val validPort = if (rawPort in PeerA2aLocalServer.MIN_USER_PORT..PeerA2aLocalServer.MAX_PORT &&
            rawPort !in SsrfGuard.ALWAYS_BLOCKED_LOCAL_PORTS
        ) {
            rawPort
        } else {
            PeerA2aLocalServer.DEFAULT_PORT
        }
        return PeerAgentsConfig(
            enabled = preferences.getBoolean(KEY_ENABLED, false),
            lanListeningEnabled = preferences.getBoolean(KEY_LAN_LISTENING_ENABLED, false),
            listenPort = validPort,
            allowMeteredNetwork = preferences.getBoolean(KEY_ALLOW_METERED, false),
        )
    }

    fun save(context: Context, config: PeerAgentsConfig) = save(prefs(context), config)

    @Synchronized
    fun save(preferences: SharedPreferences, config: PeerAgentsConfig) {
        require(
            config.listenPort in PeerA2aLocalServer.MIN_USER_PORT..PeerA2aLocalServer.MAX_PORT &&
                config.listenPort !in SsrfGuard.ALWAYS_BLOCKED_LOCAL_PORTS
        ) {
            "Peer A2A port ${config.listenPort} is out of range or reserved"
        }
        preferences.edit {
            putBoolean(KEY_ENABLED, config.enabled)
            putBoolean(KEY_LAN_LISTENING_ENABLED, config.lanListeningEnabled)
            putInt(KEY_LISTEN_PORT, config.listenPort)
            putBoolean(KEY_ALLOW_METERED, config.allowMeteredNetwork)
        }
    }
}
