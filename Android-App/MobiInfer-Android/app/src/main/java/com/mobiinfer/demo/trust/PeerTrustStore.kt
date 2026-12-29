package com.mobiinfer.demo.trust

import android.content.Context
import androidx.annotation.WorkerThread
import com.mobiinfer.demo.LocalNetworkAddress
import com.mobiinfer.demo.LocalServerChatClient
import com.mobiinfer.demo.tools.AgentToolsProtocol
import com.mobiinfer.demo.tools.ToolOrchestrator
import com.mobiinfer.demo.tools.UntrustedContentEnvelope
import java.io.File
import java.nio.ByteBuffer
import java.nio.charset.StandardCharsets
import java.security.GeneralSecurityException
import java.security.SecureRandom
import java.util.Locale
import javax.crypto.Cipher
import javax.crypto.spec.GCMParameterSpec

/**
 * Thrown when an incoming pairing attempt or trust update presents different
 * public key material for an already-known agent DID.
 */
class KeyPinMismatchException(message: String) : GeneralSecurityException(message)

enum class PeerTrustState(val wireName: String) {
    TRUSTED("trusted"),
    REVOKED("revoked"),
    ;

    companion object {
        fun fromWireName(raw: String?): PeerTrustState? =
            entries.firstOrNull { it.wireName == raw?.trim()?.lowercase(Locale.ROOT) }
    }
}

/**
 * Pinned network endpoint advertised by a trusted peer agent (e.g., Wi-Fi LAN,
 * USB tethering, Tailscale CGNAT mesh, or Ethernet).
 */
data class PeerEndpoint(
    val scheme: String = "http",
    val host: String,
    val port: Int,
    val transportHint: LocalNetworkAddress.InterfaceKind = LocalNetworkAddress.InterfaceKind.OTHER,
) {
    init {
        val normScheme = scheme.trim().lowercase(Locale.ROOT)
        require(normScheme == "http" || normScheme == "https") {
            "PeerEndpoint scheme must be http or https, got '$scheme'"
        }
        val normHost = ToolOrchestrator.normalizeHost(host)
        require(!normHost.isNullOrEmpty()) { "Invalid PeerEndpoint host: '$host'" }
        require(port in 1..65_535) { "Invalid PeerEndpoint port: $port" }
    }

    val normalizedScheme: String = scheme.trim().lowercase(Locale.ROOT)
    val normalizedHost: String = checkNotNull(ToolOrchestrator.normalizeHost(host))

    val baseUrl: String
        get() {
            val formattedHost = if (normalizedHost.contains(':')) "[$normalizedHost]" else normalizedHost
            return "$normalizedScheme://$formattedHost:$port"
        }

    fun toMap(): Map<String, Any?> = linkedMapOf(
        "scheme" to normalizedScheme,
        "host" to normalizedHost,
        "port" to port,
        "transport" to transportHint.name.lowercase(Locale.ROOT),
    )

    companion object {
        fun fromLanEndpoint(
            endpoint: LocalNetworkAddress.LanEndpoint,
            scheme: String = "http",
        ): PeerEndpoint = PeerEndpoint(
            scheme = scheme,
            host = endpoint.host,
            port = endpoint.port,
            transportHint = endpoint.kind,
        )

        fun fromMap(map: Map<*, *>): PeerEndpoint {
            val scheme = (map["scheme"] as? String)?.trim().orEmpty().ifEmpty { "http" }
            val host = (map["host"] as? String)?.trim().orEmpty()
            val port = (map["port"] as? Number)?.toInt()
                ?: throw IllegalArgumentException("Missing endpoint port")
            val rawTransport = (map["transport"] as? String)?.trim()?.uppercase(Locale.ROOT)
            val kind = LocalNetworkAddress.InterfaceKind.entries
                .firstOrNull { it.name == rawTransport }
                ?: LocalNetworkAddress.InterfaceKind.OTHER
            return PeerEndpoint(
                scheme = scheme,
                host = host,
                port = port,
                transportHint = kind,
            )
        }
    }
}

/**
 * Out-of-band signed pairing invitation (shareable via QR code, NFC/tap-to-pair,
 * or clipboard) binding the issuer's [AgentIdentityCard], reachable [endpoints],
 * offered [grantedScopes], expiration window, and a cryptographic proof-of-possession
 * ECDSA signature.
 */
data class SignedPairingInvite(
    val schemaVersion: Int = SCHEMA_VERSION,
    val issuerCard: AgentIdentityCard,
    val endpoints: List<PeerEndpoint>,
    val grantedScopes: Set<PeerCapabilityScope>,
    val issuedAtMs: Long,
    val expiresAtMs: Long,
    val inviteNonce: String,
    val signatureBase64: String,
) {
    /**
     * Verifies cryptographic proof of key possession, DID self-consistency,
     * expiration bounds, and non-self pairing before user confirmation.
     */
    fun verify(
        nowMs: Long = System.currentTimeMillis(),
        localDid: String? = null,
        maxAllowedTtlMs: Long = MAX_ALLOWED_TTL_MS,
        clockSkewToleranceMs: Long = CLOCK_SKEW_TOLERANCE_MS,
    ) {
        if (schemaVersion != SCHEMA_VERSION) {
            throw GeneralSecurityException("Unsupported pairing invite schemaVersion=$schemaVersion")
        }
        if (nowMs <= 0L || issuedAtMs <= 0L || expiresAtMs <= issuedAtMs) {
            throw GeneralSecurityException("Invalid pairing invite timestamps")
        }
        if (maxAllowedTtlMs !in 1L..MAX_ALLOWED_TTL_MS || clockSkewToleranceMs !in 0L..MAX_ALLOWED_TTL_MS) {
            throw GeneralSecurityException("Invalid pairing invite verification window")
        }
        // Subtract ordered, positive timestamps so neither TTL nor skew can wrap.
        if (expiresAtMs - issuedAtMs > maxAllowedTtlMs) {
            throw GeneralSecurityException("Pairing invite TTL out of allowed range")
        }
        if (issuedAtMs > nowMs && issuedAtMs - nowMs > clockSkewToleranceMs) {
            throw GeneralSecurityException("Pairing invite issuedAtMs is too far in the future")
        }
        if (nowMs > expiresAtMs && nowMs - expiresAtMs > clockSkewToleranceMs) {
            throw GeneralSecurityException("Pairing invite has expired")
        }
        issuerCard.verifySelfConsistency()
        if (localDid != null && AgentCrypto.constantTimeEqualsUtf8(issuerCard.did, localDid)) {
            throw GeneralSecurityException("Refusing self-pairing invite for local DID $localDid")
        }
        if (!NONCE_HEX_REGEX.matches(inviteNonce)) {
            throw GeneralSecurityException("Malformed pairing invite nonce")
        }
        if (endpoints.isEmpty() || endpoints.size > MAX_ENDPOINTS_PER_PEER) {
            throw GeneralSecurityException("Pairing invite must contain 1..$MAX_ENDPOINTS_PER_PEER endpoints")
        }
        if (grantedScopes.isEmpty()) {
            throw GeneralSecurityException("Pairing invite grants zero capability scopes")
        }

        val transcript = signingTranscript(
            schemaVersion = schemaVersion,
            issuerCard = issuerCard,
            endpoints = endpoints,
            grantedScopes = grantedScopes,
            issuedAtMs = issuedAtMs,
            expiresAtMs = expiresAtMs,
            inviteNonce = inviteNonce,
        )
        val sigBytes = AgentCrypto.base64Decode(signatureBase64)
        if (!AgentCrypto.verifyEcdsaSha256(issuerCard.signingPublicKey(), transcript, sigBytes)) {
            throw GeneralSecurityException("Pairing invite ECDSA signature verification failed")
        }
    }

    fun toJson(): String = AgentToolsProtocol.serializeJsonValue(
        linkedMapOf(
            "schema_version" to schemaVersion,
            "issuer_card" to issuerCard.toMap(),
            "endpoints" to endpoints.map { it.toMap() },
            "granted_scopes" to grantedScopes.map { it.wireName }.sorted(),
            "issued_at_ms" to issuedAtMs,
            "expires_at_ms" to expiresAtMs,
            "invite_nonce" to inviteNonce,
            "signature" to signatureBase64,
        )
    )

    companion object {
        const val SCHEMA_VERSION: Int = 1
        const val DEFAULT_TTL_MS: Long = 10L * 60L * 1_000L
        const val MAX_ALLOWED_TTL_MS: Long = 60L * 60L * 1_000L
        const val CLOCK_SKEW_TOLERANCE_MS: Long = 60_000L
        const val MAX_ENDPOINTS_PER_PEER: Int = 8
        private const val MAX_INVITE_JSON_BYTES: Int = 32_768
        private val NONCE_HEX_REGEX = Regex("^[0-9a-f]{32}$")

        fun create(
            issuer: LocalAgentIdentity,
            endpoints: List<PeerEndpoint>,
            grantedScopes: Set<PeerCapabilityScope> = setOf(
                PeerCapabilityScope.PING_STATUS,
                PeerCapabilityScope.CHAT_QUERY,
            ),
            nowMs: Long = System.currentTimeMillis(),
            ttlMs: Long = DEFAULT_TTL_MS,
            random: SecureRandom = SecureRandom(),
        ): SignedPairingInvite {
            require(endpoints.isNotEmpty() && endpoints.size <= MAX_ENDPOINTS_PER_PEER) {
                "endpoints must contain 1..$MAX_ENDPOINTS_PER_PEER entries"
            }
            require(grantedScopes.isNotEmpty()) { "grantedScopes must not be empty" }
            require(nowMs > 0L) { "nowMs must be positive" }
            require(ttlMs in 1L..MAX_ALLOWED_TTL_MS) { "ttlMs out of allowed range" }
            require(Long.MAX_VALUE - nowMs >= ttlMs) { "Invite expiration overflows Long" }

            val deduplicatedEndpoints = endpoints.distinctBy { "${it.normalizedScheme}://${it.normalizedHost}:${it.port}" }
            val nonce = UntrustedContentEnvelope.generateNonce(random)
            val expiresAt = nowMs + ttlMs
            val transcript = signingTranscript(
                schemaVersion = SCHEMA_VERSION,
                issuerCard = issuer.card,
                endpoints = deduplicatedEndpoints,
                grantedScopes = grantedScopes,
                issuedAtMs = nowMs,
                expiresAtMs = expiresAt,
                inviteNonce = nonce,
            )
            val sig = issuer.signTranscript(transcript, random)
            return SignedPairingInvite(
                schemaVersion = SCHEMA_VERSION,
                issuerCard = issuer.card,
                endpoints = deduplicatedEndpoints,
                grantedScopes = grantedScopes,
                issuedAtMs = nowMs,
                expiresAtMs = expiresAt,
                inviteNonce = nonce,
                signatureBase64 = AgentCrypto.base64Encode(sig),
            )
        }

        fun fromJson(rawJson: String): SignedPairingInvite {
            if (rawJson.isBlank() || rawJson.toByteArray(StandardCharsets.UTF_8).size > MAX_INVITE_JSON_BYTES) {
                throw IllegalArgumentException("Pairing invite JSON empty or exceeds size limit")
            }
            val map = LocalServerChatClient.MinimalJson.parse(rawJson.trim()) as? Map<*, *>
                ?: throw IllegalArgumentException("Pairing invite JSON must be an object")

            val schema = (map["schema_version"] as? Number)?.toInt()
                ?: throw IllegalArgumentException("Missing schema_version")
            val cardMap = map["issuer_card"] as? Map<*, *>
                ?: throw IllegalArgumentException("Missing issuer_card")
            val card = AgentIdentityCard.fromMap(cardMap)
            val rawEndpoints = map["endpoints"] as? List<*>
                ?: throw IllegalArgumentException("Missing endpoints")
            val endpoints = rawEndpoints.map { entry ->
                val epMap = entry as? Map<*, *> ?: throw IllegalArgumentException("Invalid endpoint item")
                PeerEndpoint.fromMap(epMap)
            }
            val rawScopes = map["granted_scopes"] as? List<*> ?: emptyList<Any?>()
            val scopes = rawScopes.mapNotNull { PeerCapabilityScope.fromWireName(it as? String) }.toSet()
            val issuedAt = (map["issued_at_ms"] as? Number)?.toLong()
                ?: throw IllegalArgumentException("Missing issued_at_ms")
            val expiresAt = (map["expires_at_ms"] as? Number)?.toLong()
                ?: throw IllegalArgumentException("Missing expires_at_ms")
            val nonce = (map["invite_nonce"] as? String)?.trim()?.lowercase(Locale.ROOT).orEmpty()
            val signature = (map["signature"] as? String)?.trim().orEmpty()

            return SignedPairingInvite(
                schemaVersion = schema,
                issuerCard = card,
                endpoints = endpoints,
                grantedScopes = scopes,
                issuedAtMs = issuedAt,
                expiresAtMs = expiresAt,
                inviteNonce = nonce,
                signatureBase64 = signature,
            )
        }

        private fun signingTranscript(
            schemaVersion: Int,
            issuerCard: AgentIdentityCard,
            endpoints: List<PeerEndpoint>,
            grantedScopes: Set<PeerCapabilityScope>,
            issuedAtMs: Long,
            expiresAtMs: Long,
            inviteNonce: String,
        ): ByteArray {
            val canonicalScopes = grantedScopes.map { it.wireName }.sorted().joinToString(",")
            val canonicalEndpoints = endpoints.joinToString("|") { ep ->
                "${ep.normalizedScheme}://${ep.normalizedHost}:${ep.port}#${ep.transportHint.name}"
            }
            return AgentCrypto.buildLengthPrefixedTranscript(
                domainTag = "mobiinfer-pairing-invite-v1",
                parts = listOf(
                    ByteBuffer.allocate(4).putInt(schemaVersion).array(),
                    issuerCard.did.toByteArray(StandardCharsets.UTF_8),
                    AgentCrypto.base64Decode(issuerCard.signingPublicKeyBase64),
                    AgentCrypto.base64Decode(issuerCard.encryptionPublicKeyBase64),
                    issuerCard.displayName.toByteArray(StandardCharsets.UTF_8),
                    issuerCard.agentVersion.toByteArray(StandardCharsets.UTF_8),
                    canonicalEndpoints.toByteArray(StandardCharsets.UTF_8),
                    canonicalScopes.toByteArray(StandardCharsets.UTF_8),
                    ByteBuffer.allocate(8).putLong(issuedAtMs).array(),
                    ByteBuffer.allocate(8).putLong(expiresAtMs).array(),
                    inviteNonce.toByteArray(StandardCharsets.UTF_8),
                ),
            )
        }
    }
}

/**
 * Pinned trust ledger entry for a paired peer agent.
 */
data class TrustedPeerRecord(
    val card: AgentIdentityCard,
    val state: PeerTrustState,
    val allowedScopes: Set<PeerCapabilityScope>,
    val endpoints: List<PeerEndpoint>,
    val pairedAtMs: Long,
    val updatedAtMs: Long,
    val revocationReason: String? = null,
) {
    val did: String get() = card.did
    val displayName: String get() = card.displayName

    fun isAuthorizedFor(scope: PeerCapabilityScope): Boolean =
        state == PeerTrustState.TRUSTED && scope in allowedScopes

    fun toMap(): Map<String, Any?> = linkedMapOf(
        "card" to card.toMap(),
        "state" to state.wireName,
        "allowed_scopes" to allowedScopes.map { it.wireName }.sorted(),
        "endpoints" to endpoints.map { it.toMap() },
        "paired_at_ms" to pairedAtMs,
        "updated_at_ms" to updatedAtMs,
        "revocation_reason" to revocationReason,
    )

    companion object {
        fun fromMap(map: Map<*, *>): TrustedPeerRecord {
            val cardMap = map["card"] as? Map<*, *>
                ?: throw IllegalArgumentException("Missing peer card")
            val card = AgentIdentityCard.fromMap(cardMap)
            val state = PeerTrustState.fromWireName(map["state"] as? String)
                ?: throw IllegalArgumentException("Invalid peer trust state")
            val rawScopes = map["allowed_scopes"] as? List<*> ?: emptyList<Any?>()
            val scopes = rawScopes.mapNotNull { PeerCapabilityScope.fromWireName(it as? String) }.toSet()
            val rawEndpoints = map["endpoints"] as? List<*> ?: emptyList<Any?>()
            val endpoints = rawEndpoints.map { entry ->
                val epMap = entry as? Map<*, *> ?: throw IllegalArgumentException("Invalid peer endpoint")
                PeerEndpoint.fromMap(epMap)
            }
            val pairedAt = (map["paired_at_ms"] as? Number)?.toLong()
                ?: throw IllegalArgumentException("Missing paired_at_ms")
            val updatedAt = (map["updated_at_ms"] as? Number)?.toLong() ?: pairedAt
            val reason = (map["revocation_reason"] as? String)?.trim()?.takeIf { it.isNotEmpty() }

            return TrustedPeerRecord(
                card = card,
                state = state,
                allowedScopes = scopes,
                endpoints = endpoints,
                pairedAtMs = pairedAt,
                updatedAtMs = updatedAt,
                revocationReason = reason,
            )
        }
    }
}

/**
 * Encrypted, key-pinning persistent trust registry for MobiInfer peer agents.
 *
 * Security invariants:
 * - Encrypted at rest with AES-256-GCM via [TrustWrappingKey] so local file
 *   tampering cannot inject unauthorized trusted peers or alter pinned keys.
 * - Strict key pinning: once a DID is recorded (whether TRUSTED or REVOKED),
 *   its signing and encryption public keys are immutable unless the peer record
 *   is explicitly forgotten by user action ([forgetPeer]).
 * - Revoked peers CANNOT be silently re-paired by replaying a new invite without
 *   first explicitly unrevoking/forgetting them.
 */
class PeerTrustStore(
    private val noBackupDir: () -> File,
    private val wrappingKey: TrustWrappingKey,
) {
    constructor(context: Context) : this(
        noBackupDir = context.applicationContext.let { app -> { app.noBackupFilesDir } },
        wrappingKey = AndroidKeystoreTrustWrappingKey(DEFAULT_KEYSTORE_ALIAS),
    )

    private val lock = Any()
    private var loaded: Boolean = false
    private val peersByDid = LinkedHashMap<String, TrustedPeerRecord>()

    private fun storeDir(): File = File(noBackupDir().canonicalFile, DIRECTORY_NAME)

    @WorkerThread
    fun listPeers(includeRevoked: Boolean = false): List<TrustedPeerRecord> = synchronized(lock) {
        ensureLoadedLocked()
        peersByDid.values.filter { includeRevoked || it.state == PeerTrustState.TRUSTED }
    }

    @WorkerThread
    fun getPeer(did: String): TrustedPeerRecord? = synchronized(lock) {
        ensureLoadedLocked()
        peersByDid[did.trim().lowercase(Locale.ROOT)]
    }

    /**
     * Authorizes [did] for [requiredScope], returning the pinned [TrustedPeerRecord]
     * or throwing [GeneralSecurityException] (fail-closed).
     */
    @WorkerThread
    fun requireAuthorizedPeer(
        did: String,
        requiredScope: PeerCapabilityScope,
    ): TrustedPeerRecord = synchronized(lock) {
        ensureLoadedLocked()
        val normalizedDid = did.trim().lowercase(Locale.ROOT)
        val record = peersByDid[normalizedDid]
            ?: throw GeneralSecurityException("Unknown peer agent DID: $normalizedDid")
        if (record.state != PeerTrustState.TRUSTED) {
            throw GeneralSecurityException("Peer agent $normalizedDid is ${record.state.wireName}")
        }
        if (requiredScope !in record.allowedScopes) {
            throw GeneralSecurityException(
                "Peer agent $normalizedDid is not granted scope '${requiredScope.wireName}'",
            )
        }
        record
    }

    /**
     * Verifies [invite] and pairs the peer with the intersection of
     * [userApprovedScopes] and [SignedPairingInvite.grantedScopes].
     */
    @WorkerThread
    fun pairFromInvite(
        invite: SignedPairingInvite,
        localDid: String,
        userApprovedScopes: Set<PeerCapabilityScope> = invite.grantedScopes,
        nowMs: Long = System.currentTimeMillis(),
    ): TrustedPeerRecord = synchronized(lock) {
        ensureLoadedLocked()
        invite.verify(nowMs = nowMs, localDid = localDid)

        val effectiveScopes = invite.grantedScopes.intersect(userApprovedScopes)
        if (effectiveScopes.isEmpty()) {
            throw GeneralSecurityException("Zero overlapping capability scopes approved for pairing")
        }

        val did = invite.issuerCard.did
        val existing = peersByDid[did]
        if (existing != null) {
            // Strict key pinning check.
            if (!AgentCrypto.constantTimeEqualsUtf8(
                    existing.card.signingPublicKeyBase64,
                    invite.issuerCard.signingPublicKeyBase64,
                ) ||
                !AgentCrypto.constantTimeEqualsUtf8(
                    existing.card.encryptionPublicKeyBase64,
                    invite.issuerCard.encryptionPublicKeyBase64,
                )
            ) {
                throw KeyPinMismatchException("Key pin mismatch for existing DID $did")
            }
            if (existing.state == PeerTrustState.REVOKED) {
                throw GeneralSecurityException(
                    "Peer $did is currently revoked; explicitly forgetPeer before re-pairing",
                )
            }
        }

        val record = TrustedPeerRecord(
            card = invite.issuerCard,
            state = PeerTrustState.TRUSTED,
            allowedScopes = effectiveScopes,
            endpoints = invite.endpoints,
            pairedAtMs = existing?.pairedAtMs ?: nowMs,
            updatedAtMs = nowMs,
            revocationReason = null,
        )
        val snapshot = LinkedHashMap(peersByDid).apply { put(did, record) }
        persistSnapshotLocked(snapshot)
        peersByDid[did] = record
        record
    }

    @WorkerThread
    fun revokePeer(
        did: String,
        reason: String = "Revoked by user",
        nowMs: Long = System.currentTimeMillis(),
    ): TrustedPeerRecord = synchronized(lock) {
        ensureLoadedLocked()
        val normalized = did.trim().lowercase(Locale.ROOT)
        val existing = peersByDid[normalized]
            ?: throw IllegalArgumentException("Cannot revoke unknown peer DID: $normalized")
        val updated = existing.copy(
            state = PeerTrustState.REVOKED,
            allowedScopes = emptySet(),
            updatedAtMs = nowMs,
            revocationReason = reason.trim().take(256).ifEmpty { "Revoked by user" },
        )
        val snapshot = LinkedHashMap(peersByDid).apply { put(normalized, updated) }
        persistSnapshotLocked(snapshot)
        peersByDid[normalized] = updated
        updated
    }

    @WorkerThread
    fun updateScopes(
        did: String,
        newScopes: Set<PeerCapabilityScope>,
        nowMs: Long = System.currentTimeMillis(),
    ): TrustedPeerRecord = synchronized(lock) {
        require(newScopes.isNotEmpty()) { "newScopes must not be empty; use revokePeer to disable access" }
        ensureLoadedLocked()
        val normalized = did.trim().lowercase(Locale.ROOT)
        val existing = peersByDid[normalized]
            ?: throw IllegalArgumentException("Unknown peer DID: $normalized")
        if (existing.state != PeerTrustState.TRUSTED) {
            throw GeneralSecurityException("Cannot grant scopes to ${existing.state.wireName} peer $normalized")
        }
        val updated = existing.copy(
            allowedScopes = newScopes,
            updatedAtMs = nowMs,
        )
        val snapshot = LinkedHashMap(peersByDid).apply { put(normalized, updated) }
        persistSnapshotLocked(snapshot)
        peersByDid[normalized] = updated
        updated
    }

    @WorkerThread
    fun updateEndpoints(
        did: String,
        endpoints: List<PeerEndpoint>,
        nowMs: Long = System.currentTimeMillis(),
    ): TrustedPeerRecord = synchronized(lock) {
        require(endpoints.isNotEmpty() && endpoints.size <= SignedPairingInvite.MAX_ENDPOINTS_PER_PEER) {
            "endpoints must contain 1..${SignedPairingInvite.MAX_ENDPOINTS_PER_PEER} entries"
        }
        ensureLoadedLocked()
        val normalized = did.trim().lowercase(Locale.ROOT)
        val existing = peersByDid[normalized]
            ?: throw IllegalArgumentException("Unknown peer DID: $normalized")
        if (existing.state != PeerTrustState.TRUSTED) {
            throw GeneralSecurityException("Cannot update endpoints for ${existing.state.wireName} peer $normalized")
        }
        val deduped = endpoints.distinctBy { "${it.normalizedScheme}://${it.normalizedHost}:${it.port}" }
        val updated = existing.copy(
            endpoints = deduped,
            updatedAtMs = nowMs,
        )
        val snapshot = LinkedHashMap(peersByDid).apply { put(normalized, updated) }
        persistSnapshotLocked(snapshot)
        peersByDid[normalized] = updated
        updated
    }

    @WorkerThread
    fun forgetPeer(did: String): Boolean = synchronized(lock) {
        ensureLoadedLocked()
        val normalized = did.trim().lowercase(Locale.ROOT)
        if (!peersByDid.containsKey(normalized)) return false
        val snapshot = LinkedHashMap(peersByDid).apply { remove(normalized) }
        persistSnapshotLocked(snapshot)
        peersByDid.remove(normalized)
        true
    }

    private fun ensureLoadedLocked() {
        if (loaded) return
        val list = noBackupDir().list()
        if (list == null || DIRECTORY_NAME !in list) {
            peersByDid.clear()
            loaded = true
            return
        }
        val dir = storeDir()
        if (!dir.isDirectory || dir.canonicalFile != dir) {
            throw CorruptedIdentityException("Trust store directory is invalid or non-canonical")
        }
        val recordFile = File(dir, RECORD_FILE)
        if (!recordFile.isFile || recordFile.canonicalFile != recordFile) {
            throw CorruptedIdentityException("Trust store ledger missing inside existing directory")
        }
        if (recordFile.length() !in (OVERHEAD_BYTES + 2L)..MAX_LEDGER_BYTES) {
            throw CorruptedIdentityException("Trust store ledger size out of bounds: ${recordFile.length()}")
        }
        val key = wrappingKey.loadOrNull()
            ?: throw CorruptedIdentityException("Trust store wrapping key unavailable")

        val raw = recordFile.readBytes()
        if (raw[0].toInt() != RECORD_VERSION) {
            throw CorruptedIdentityException("Unsupported trust ledger version: ${raw[0].toInt()}")
        }
        val plaintext = try {
            val cipher = Cipher.getInstance(AgentCrypto.AES_GCM_TRANSFORMATION)
            val spec = GCMParameterSpec(AgentCrypto.GCM_TAG_BITS, raw, 1, AgentCrypto.GCM_IV_BYTES)
            cipher.init(Cipher.DECRYPT_MODE, key, spec)
            cipher.updateAAD(LEDGER_AAD)
            val offset = 1 + AgentCrypto.GCM_IV_BYTES
            cipher.doFinal(raw, offset, raw.size - offset)
        } catch (e: GeneralSecurityException) {
            throw CorruptedIdentityException("Trust store ledger failed AES-GCM authentication", e)
        }

        try {
            val root = try {
                LocalServerChatClient.MinimalJson.parse(plaintext.toString(StandardCharsets.UTF_8)) as? Map<*, *>
            } catch (e: IllegalArgumentException) {
                throw CorruptedIdentityException("Corrupted trust ledger JSON", e)
            } ?: throw CorruptedIdentityException("Trust ledger root is not an object")

            val rawPeers = root["peers"] as? List<*>
                ?: throw CorruptedIdentityException("Trust ledger missing peers array")
            val parsed = LinkedHashMap<String, TrustedPeerRecord>()
            for (item in rawPeers) {
                val map = item as? Map<*, *>
                    ?: throw CorruptedIdentityException("Malformed peer entry in trust ledger")
                val peer = try {
                    TrustedPeerRecord.fromMap(map)
                } catch (e: Exception) {
                    throw CorruptedIdentityException("Peer record in trust ledger failed validation", e)
                }
                parsed[peer.did] = peer
            }
            peersByDid.clear()
            peersByDid.putAll(parsed)
            loaded = true
        } finally {
            plaintext.fill(0)
        }
    }

    private fun persistSnapshotLocked(snapshot: Map<String, TrustedPeerRecord>) {
        val dir = storeDir()
        val existed = DIRECTORY_NAME in (noBackupDir().list() ?: emptyArray())
        if (!existed) {
            if (!dir.mkdir()) {
                throw CorruptedIdentityException("Failed to create trust store directory")
            }
        } else if (!dir.isDirectory || dir.canonicalFile != dir) {
            throw CorruptedIdentityException("Trust store directory is non-canonical")
        }

        val rootMap = linkedMapOf<String, Any?>(
            "version" to RECORD_VERSION,
            "peers" to snapshot.values.map { it.toMap() },
        )
        val plaintext = AgentToolsProtocol.serializeJsonValue(rootMap).toByteArray(StandardCharsets.UTF_8)
        val pending = File(dir, PENDING_FILE)
        val target = File(dir, RECORD_FILE)
        try {
            val secretKey = wrappingKey.getOrCreate()
            val cipher = Cipher.getInstance(AgentCrypto.AES_GCM_TRANSFORMATION)
            cipher.init(Cipher.ENCRYPT_MODE, secretKey)
            val iv = cipher.iv
            if (iv == null || iv.size != AgentCrypto.GCM_IV_BYTES) {
                throw CorruptedIdentityException("Unexpected GCM IV length")
            }
            cipher.updateAAD(LEDGER_AAD)
            val encrypted = cipher.doFinal(plaintext)

            if (pending.canonicalFile != pending) {
                throw CorruptedIdentityException("Pending trust ledger failed canonical check")
            }
            pending.outputStream().use { out ->
                out.write(RECORD_VERSION)
                out.write(iv)
                out.write(encrypted)
                out.fd.sync()
            }
            if (!pending.renameTo(target)) {
                throw CorruptedIdentityException("Atomic rename of trust ledger failed")
            }
        } finally {
            plaintext.fill(0)
            pending.delete()
            if (!existed && !target.exists()) {
                dir.delete()
            }
        }
    }

    companion object {
        const val DEFAULT_KEYSTORE_ALIAS = "com.mobiinfer.demo.peer_trust.v1"
        private const val DIRECTORY_NAME = "peer_trust"
        private const val RECORD_FILE = "ledger.bin"
        private const val PENDING_FILE = "ledger.tmp"
        private const val RECORD_VERSION = 1
        private const val OVERHEAD_BYTES = 1 + AgentCrypto.GCM_IV_BYTES + AgentCrypto.GCM_TAG_BITS / 8
        private const val MAX_LEDGER_BYTES = 512L * 1024L
        private val LEDGER_AAD = "mobiinfer-peer-trust-ledger-v1".toByteArray(StandardCharsets.UTF_8)
    }
}
