package com.mobiinfer.demo.trust

import com.mobiinfer.demo.LocalServerChatClient
import com.mobiinfer.demo.tools.AgentToolsProtocol
import com.mobiinfer.demo.tools.UntrustedContentEnvelope
import java.nio.ByteBuffer
import java.nio.charset.StandardCharsets
import java.security.GeneralSecurityException
import java.security.SecureRandom
import java.util.Locale

/**
 * Structured inner A2A message payload carried inside the AES-256-GCM ciphertext
 * of a [SignedPeerEnvelope].
 *
 * Metadata fields (`messageId`, `traceId`, `contextId`) align with IPADS-SAI's
 * A2A task/message conventions while remaining lightweight for mobile LAN links.
 */
data class PeerA2aPayload(
    val kind: PayloadKind,
    val text: String,
    val modelHint: String = "",
    val metadata: Map<String, String> = emptyMap(),
) {
    enum class PayloadKind(val wireName: String) {
        QUERY("query"),
        REPLY("reply"),
        STATUS("status"),
        ERROR("error"),
        ;

        companion object {
            fun fromWireName(raw: String?): PayloadKind? =
                entries.firstOrNull { it.wireName == raw?.trim()?.lowercase(Locale.ROOT) }
        }
    }

    fun toJsonBytes(): ByteArray {
        val cleanMeta = LinkedHashMap<String, String>()
        for ((k, v) in metadata) {
            if (cleanMeta.size >= MAX_METADATA_ENTRIES) break
            val key = k.trim().take(64)
            if (key.isNotEmpty()) {
                cleanMeta[key] = v.take(512)
            }
        }
        val json = AgentToolsProtocol.serializeJsonValue(
            linkedMapOf(
                "kind" to kind.wireName,
                "text" to text,
                "model_hint" to modelHint.take(128),
                "metadata" to cleanMeta,
            )
        )
        return json.toByteArray(StandardCharsets.UTF_8)
    }

    companion object {
        private const val MAX_METADATA_ENTRIES = 16

        fun fromJsonBytes(bytes: ByteArray): PeerA2aPayload {
            val parsed = try {
                LocalServerChatClient.MinimalJson.parse(bytes.toString(StandardCharsets.UTF_8)) as? Map<*, *>
            } catch (e: IllegalArgumentException) {
                throw GeneralSecurityException("Malformed A2A payload JSON", e)
            } ?: throw GeneralSecurityException("Decrypted A2A payload is not a JSON object")

            val kind = PayloadKind.fromWireName(parsed["kind"] as? String)
                ?: throw GeneralSecurityException("Invalid A2A payload kind")
            val text = parsed["text"] as? String
                ?: throw GeneralSecurityException("Missing A2A payload text")
            val modelHint = (parsed["model_hint"] as? String).orEmpty().take(128)
            val rawMeta = parsed["metadata"] as? Map<*, *> ?: emptyMap<Any?, Any?>()
            val meta = LinkedHashMap<String, String>()
            for ((k, v) in rawMeta) {
                if (meta.size >= MAX_METADATA_ENTRIES) break
                val key = (k as? String)?.trim()?.take(64).orEmpty()
                val value = (v as? String)?.take(512)
                if (key.isNotEmpty() && value != null) {
                    meta[key] = value
                }
            }
            return PeerA2aPayload(
                kind = kind,
                text = text,
                modelHint = modelHint,
                metadata = meta,
            )
        }
    }
}

/**
 * Bounded, thread-safe timestamp + nonce replay guard.
 *
 * Security invariant: callers MUST call [recordVerifiedNonce] ONLY AFTER the
 * sender's ECDSA signature has passed verification, preventing unauthenticated
 * packet floods from evicting legitimate nonces out of the bounded LRU cache.
 */
class ReplayWindowGuard(
    val maxClockSkewMs: Long = DEFAULT_MAX_CLOCK_SKEW_MS,
    val maxEntries: Int = DEFAULT_MAX_ENTRIES,
) {
    init {
        require(maxClockSkewMs in 1_000L..3_600_000L) { "maxClockSkewMs out of range" }
        require(maxEntries in 64..65_536) { "maxEntries out of range" }
    }

    private val lock = Any()
    private val seenNonces = object : LinkedHashMap<String, Long>(128, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, Long>): Boolean =
            size > maxEntries
    }

    fun isWithinClockWindow(timestampMs: Long, nowMs: Long): Boolean {
        if (timestampMs <= 0L || nowMs <= 0L) return false
        val delta = maxOf(timestampMs, nowMs) - minOf(timestampMs, nowMs)
        return delta in 0L..maxClockSkewMs
    }

    fun isSeen(senderDid: String, nonce: String, nowMs: Long): Boolean = synchronized(lock) {
        pruneExpiredLocked(nowMs)
        seenNonces.containsKey(cacheKey(senderDid, nonce))
    }

    /**
     * Atomically records `(senderDid, nonce)` after cryptographic verification.
     * Returns `false` for an invalid clock or a previously recorded nonce.
     */
    fun recordVerifiedNonce(senderDid: String, nonce: String, nowMs: Long): Boolean = synchronized(lock) {
        if (nowMs <= 0L) return false
        pruneExpiredLocked(nowMs)
        val key = cacheKey(senderDid, nonce)
        if (seenNonces.containsKey(key)) {
            return false
        }
        val retentionMs = maxClockSkewMs * 2L
        seenNonces[key] = if (Long.MAX_VALUE - nowMs < retentionMs) Long.MAX_VALUE else nowMs + retentionMs
        true
    }

    private fun pruneExpiredLocked(nowMs: Long) {
        val iter = seenNonces.entries.iterator()
        while (iter.hasNext()) {
            val entry = iter.next()
            if (entry.value < nowMs) {
                iter.remove()
            }
        }
    }

    private fun cacheKey(senderDid: String, nonce: String): String =
        "${senderDid.lowercase(Locale.ROOT)}|${nonce.lowercase(Locale.ROOT)}"

    companion object {
        const val DEFAULT_MAX_CLOCK_SKEW_MS: Long = 120_000L
        const val DEFAULT_MAX_ENTRIES: Int = 4_096
    }
}

/**
 * Signed, replay-protected, end-to-end encrypted (E2EE) wire
 * envelope for MobiInfer peer-to-peer agent communication over untrusted LANs.
 *
 * Cryptographic construction:
 * 1. Fresh ephemeral P-256 keypair `(esk, epk)` per envelope -> `ECDH(esk, recipient.encryptionPub)`.
 * 2. `HKDF-SHA256(ikm = sharedSecret, salt = nonceBytes, info = domain || senderDid || recipientDid || scope)`.
 * 3. `AES-256-GCM` encryption of [PeerA2aPayload] with canonical envelope header as GCM AAD.
 * 4. Sender's long-term ECDSA P-256 signature over the length-prefixed header + `epk` + `iv` + `ciphertext`.
 */
data class SignedPeerEnvelope(
    val protocolVersion: String = PROTOCOL_VERSION,
    val messageId: String,
    val traceId: String,
    val contextId: String,
    val senderDid: String,
    val recipientDid: String,
    val scope: PeerCapabilityScope,
    val timestampMs: Long,
    val nonce: String,
    val ephemeralPubKeyBase64: String,
    val ivBase64: String,
    val ciphertextBase64: String,
    val signatureBase64: String,
) {
    fun toJson(): String = AgentToolsProtocol.serializeJsonValue(
        linkedMapOf(
            "protocol_version" to protocolVersion,
            "message_id" to messageId,
            "trace_id" to traceId,
            "context_id" to contextId,
            "sender_did" to senderDid,
            "recipient_did" to recipientDid,
            "scope" to scope.wireName,
            "timestamp_ms" to timestampMs,
            "nonce" to nonce,
            "ephemeral_pub_key" to ephemeralPubKeyBase64,
            "iv" to ivBase64,
            "ciphertext" to ciphertextBase64,
            "signature" to signatureBase64,
        )
    )

    companion object {
        const val PROTOCOL_VERSION: String = "mobiinfer.a2a.v1"
    }
}

data class VerifiedPeerMessage(
    val envelope: SignedPeerEnvelope,
    val sender: TrustedPeerRecord,
    val payload: PeerA2aPayload,
)

object PeerEnvelopeCodec {

    const val DEFAULT_MAX_ENVELOPE_BYTES: Int = 262_144
    private const val HEADER_AAD_DOMAIN = "mobiinfer-a2a-aad-v1"
    private const val SIGNATURE_DOMAIN = "mobiinfer-a2a-sig-v1"
    private const val HKDF_INFO_DOMAIN = "mobiinfer-a2a-e2ee-v1"
    private const val MAX_ID_CHARS = 128
    private val NONCE_HEX_REGEX = Regex("^[0-9a-f]{32}$")
    private val SAFE_ID_REGEX = Regex("^[A-Za-z0-9._:-]{1,128}$")

    fun seal(
        sender: LocalAgentIdentity,
        recipientCard: AgentIdentityCard,
        scope: PeerCapabilityScope,
        payload: PeerA2aPayload,
        messageId: String = "msg_${UntrustedContentEnvelope.generateNonce()}",
        traceId: String = "trc_${UntrustedContentEnvelope.generateNonce()}",
        contextId: String = "ctx_${UntrustedContentEnvelope.generateNonce()}",
        nowMs: Long = System.currentTimeMillis(),
        random: SecureRandom = SecureRandom(),
    ): SignedPeerEnvelope {
        require(SAFE_ID_REGEX.matches(messageId)) { "Invalid messageId" }
        require(SAFE_ID_REGEX.matches(traceId)) { "Invalid traceId" }
        require(SAFE_ID_REGEX.matches(contextId)) { "Invalid contextId" }
        recipientCard.verifySelfConsistency()

        val nonce = UntrustedContentEnvelope.generateNonce(random)
        val ephemeralPair = AgentCrypto.generateP256KeyPair(random)
        val ephemeralSpki = ephemeralPair.public.encoded

        val sharedSecret = AgentCrypto.ecdhSharedSecret(
            privateKey = ephemeralPair.private,
            peerPublicKey = recipientCard.encryptionPublicKey(),
        )
        val aesKey = try {
            val hkdfInfo = buildHkdfInfo(
                senderDid = sender.did,
                recipientDid = recipientCard.did,
                scope = scope,
                ephemeralSpki = ephemeralSpki,
            )
            AgentCrypto.hkdfSha256(
                ikm = sharedSecret,
                salt = AgentCrypto.hexToBytes(nonce),
                info = hkdfInfo,
            )
        } finally {
            sharedSecret.fill(0)
        }

        val headerAad = buildHeaderTranscript(
            protocolVersion = SignedPeerEnvelope.PROTOCOL_VERSION,
            messageId = messageId,
            traceId = traceId,
            contextId = contextId,
            senderDid = sender.did,
            recipientDid = recipientCard.did,
            scope = scope,
            timestampMs = nowMs,
            nonce = nonce,
            ephemeralSpki = ephemeralSpki,
        )

        val plaintextBytes = payload.toJsonBytes()
        val encrypted = try {
            AgentCrypto.aesGcmEncrypt(
                keyBytes = aesKey,
                plaintext = plaintextBytes,
                aad = headerAad,
                random = random,
            )
        } finally {
            aesKey.fill(0)
            plaintextBytes.fill(0)
        }

        val sigTranscript = buildSignatureTranscript(
            headerAad = headerAad,
            iv = encrypted.iv,
            ciphertextWithTag = encrypted.ciphertextWithTag,
        )
        val signature = sender.signTranscript(sigTranscript, random)

        return SignedPeerEnvelope(
            protocolVersion = SignedPeerEnvelope.PROTOCOL_VERSION,
            messageId = messageId,
            traceId = traceId,
            contextId = contextId,
            senderDid = sender.did,
            recipientDid = recipientCard.did,
            scope = scope,
            timestampMs = nowMs,
            nonce = nonce,
            ephemeralPubKeyBase64 = AgentCrypto.base64Encode(ephemeralSpki),
            ivBase64 = AgentCrypto.base64Encode(encrypted.iv),
            ciphertextBase64 = AgentCrypto.base64Encode(encrypted.ciphertextWithTag),
            signatureBase64 = AgentCrypto.base64Encode(signature),
        )
    }

    /**
     * Strictly verifies and decrypts an inbound [rawJson] envelope using
     * Verify-Before-Decrypt order:
     * Size Limit -> Schema -> Recipient Match -> Clock Skew -> Trust & Scope ->
     * Replay Pre-Check -> Pinned ECDSA Signature -> Atomic Nonce Commit ->
     * Ephemeral Key Validation -> ECDH/AES-GCM Decrypt.
     */
    fun open(
        rawJson: String,
        recipient: LocalAgentIdentity,
        trustStore: PeerTrustStore,
        replayGuard: ReplayWindowGuard,
        nowMs: Long = System.currentTimeMillis(),
        maxEnvelopeBytes: Int = DEFAULT_MAX_ENVELOPE_BYTES,
    ): VerifiedPeerMessage {
        val wireBytes = rawJson.toByteArray(StandardCharsets.UTF_8)
        if (wireBytes.isEmpty() || wireBytes.size > maxEnvelopeBytes) {
            throw GeneralSecurityException("Envelope size ${wireBytes.size} exceeds cap $maxEnvelopeBytes")
        }

        val envelope = parseEnvelope(rawJson)
        if (envelope.protocolVersion != SignedPeerEnvelope.PROTOCOL_VERSION) {
            throw GeneralSecurityException("Unsupported protocol_version: ${envelope.protocolVersion}")
        }
        if (!AgentCrypto.constantTimeEqualsUtf8(envelope.recipientDid, recipient.did)) {
            throw GeneralSecurityException("Envelope recipient_did mismatch (expected ${recipient.did})")
        }
        if (!replayGuard.isWithinClockWindow(envelope.timestampMs, nowMs)) {
            throw GeneralSecurityException("Envelope timestamp outside allowed clock skew window")
        }

        // Fail-closed trust & capability scope verification before touching crypto.
        val trustedSender = trustStore.requireAuthorizedPeer(
            did = envelope.senderDid,
            requiredScope = envelope.scope,
        )

        if (replayGuard.isSeen(trustedSender.did, envelope.nonce, nowMs)) {
            throw GeneralSecurityException("Replayed envelope nonce rejected")
        }

        val ephemeralSpki = AgentCrypto.base64Decode(envelope.ephemeralPubKeyBase64)
        val iv = AgentCrypto.base64Decode(envelope.ivBase64)
        if (ephemeralSpki.size !in AgentCrypto.P256_SPKI_BYTES || iv.size != AgentCrypto.GCM_IV_BYTES) {
            throw GeneralSecurityException("Invalid ephemeral key or IV length")
        }
        val ciphertext = AgentCrypto.base64Decode(envelope.ciphertextBase64)
        val signature = AgentCrypto.base64Decode(envelope.signatureBase64)

        val headerAad = buildHeaderTranscript(
            protocolVersion = envelope.protocolVersion,
            messageId = envelope.messageId,
            traceId = envelope.traceId,
            contextId = envelope.contextId,
            senderDid = trustedSender.did,
            recipientDid = recipient.did,
            scope = envelope.scope,
            timestampMs = envelope.timestampMs,
            nonce = envelope.nonce,
            ephemeralSpki = ephemeralSpki,
        )
        val sigTranscript = buildSignatureTranscript(
            headerAad = headerAad,
            iv = iv,
            ciphertextWithTag = ciphertext,
        )

        if (!AgentCrypto.verifyEcdsaSha256(trustedSender.card.signingPublicKey(), sigTranscript, signature)) {
            throw GeneralSecurityException("Envelope ECDSA signature verification failed")
        }

        // Commit nonce ONLY after signature verification succeeds.
        if (!replayGuard.recordVerifiedNonce(trustedSender.did, envelope.nonce, nowMs)) {
            throw GeneralSecurityException("Concurrent replay of envelope nonce rejected")
        }

        // Only let the EC provider parse an authenticated peer's ephemeral key.
        val ephemeralPub = AgentCrypto.decodeP256PublicKey(ephemeralSpki)
        val sharedSecret = recipient.deriveEcdhSecret(ephemeralPub)
        val aesKey = try {
            val hkdfInfo = buildHkdfInfo(
                senderDid = trustedSender.did,
                recipientDid = recipient.did,
                scope = envelope.scope,
                ephemeralSpki = ephemeralSpki,
            )
            AgentCrypto.hkdfSha256(
                ikm = sharedSecret,
                salt = AgentCrypto.hexToBytes(envelope.nonce),
                info = hkdfInfo,
            )
        } finally {
            sharedSecret.fill(0)
        }

        val plaintext = try {
            AgentCrypto.aesGcmDecrypt(
                keyBytes = aesKey,
                iv = iv,
                ciphertextWithTag = ciphertext,
                aad = headerAad,
            )
        } finally {
            aesKey.fill(0)
        }

        val payload = try {
            PeerA2aPayload.fromJsonBytes(plaintext)
        } finally {
            plaintext.fill(0)
        }

        return VerifiedPeerMessage(
            envelope = envelope,
            sender = trustedSender,
            payload = payload,
        )
    }

    internal fun parseEnvelope(rawJson: String): SignedPeerEnvelope {
        val map = try {
            LocalServerChatClient.MinimalJson.parse(rawJson.trim()) as? Map<*, *>
        } catch (e: IllegalArgumentException) {
            throw GeneralSecurityException("Malformed envelope JSON", e)
        } ?: throw GeneralSecurityException("Envelope JSON root must be an object")

        val version = (map["protocol_version"] as? String)?.trim().orEmpty()
        val messageId = (map["message_id"] as? String)?.trim().orEmpty()
        val traceId = (map["trace_id"] as? String)?.trim().orEmpty()
        val contextId = (map["context_id"] as? String)?.trim().orEmpty()
        val senderDid = (map["sender_did"] as? String)?.trim()?.lowercase(Locale.ROOT).orEmpty()
        val recipientDid = (map["recipient_did"] as? String)?.trim()?.lowercase(Locale.ROOT).orEmpty()
        val scope = PeerCapabilityScope.fromWireName(map["scope"] as? String)
            ?: throw GeneralSecurityException("Unknown or missing capability scope")
        val timestampMs = (map["timestamp_ms"] as? Number)?.toLong()
            ?: throw GeneralSecurityException("Missing timestamp_ms")
        val nonce = (map["nonce"] as? String)?.trim()?.lowercase(Locale.ROOT).orEmpty()
        val ephPub = (map["ephemeral_pub_key"] as? String)?.trim().orEmpty()
        val iv = (map["iv"] as? String)?.trim().orEmpty()
        val ct = (map["ciphertext"] as? String)?.trim().orEmpty()
        val sig = (map["signature"] as? String)?.trim().orEmpty()

        if (!SAFE_ID_REGEX.matches(messageId) ||
            !SAFE_ID_REGEX.matches(traceId) ||
            !SAFE_ID_REGEX.matches(contextId) ||
            messageId.length > MAX_ID_CHARS
        ) {
            throw GeneralSecurityException("Invalid envelope correlation identifier")
        }
        if (!NONCE_HEX_REGEX.matches(nonce)) {
            throw GeneralSecurityException("Envelope nonce must be 32 lowercase hex characters")
        }
        if (senderDid.isEmpty() || recipientDid.isEmpty() || ephPub.isEmpty() || iv.isEmpty() || ct.isEmpty() || sig.isEmpty()) {
            throw GeneralSecurityException("Envelope missing required cryptographic field")
        }

        return SignedPeerEnvelope(
            protocolVersion = version,
            messageId = messageId,
            traceId = traceId,
            contextId = contextId,
            senderDid = senderDid,
            recipientDid = recipientDid,
            scope = scope,
            timestampMs = timestampMs,
            nonce = nonce,
            ephemeralPubKeyBase64 = ephPub,
            ivBase64 = iv,
            ciphertextBase64 = ct,
            signatureBase64 = sig,
        )
    }

    private fun buildHkdfInfo(
        senderDid: String,
        recipientDid: String,
        scope: PeerCapabilityScope,
        ephemeralSpki: ByteArray,
    ): ByteArray = AgentCrypto.buildLengthPrefixedTranscript(
        domainTag = HKDF_INFO_DOMAIN,
        parts = listOf(
            senderDid.toByteArray(StandardCharsets.UTF_8),
            recipientDid.toByteArray(StandardCharsets.UTF_8),
            scope.wireName.toByteArray(StandardCharsets.UTF_8),
            ephemeralSpki,
        ),
    )

    private fun buildHeaderTranscript(
        protocolVersion: String,
        messageId: String,
        traceId: String,
        contextId: String,
        senderDid: String,
        recipientDid: String,
        scope: PeerCapabilityScope,
        timestampMs: Long,
        nonce: String,
        ephemeralSpki: ByteArray,
    ): ByteArray = AgentCrypto.buildLengthPrefixedTranscript(
        domainTag = HEADER_AAD_DOMAIN,
        parts = listOf(
            protocolVersion.toByteArray(StandardCharsets.UTF_8),
            messageId.toByteArray(StandardCharsets.UTF_8),
            traceId.toByteArray(StandardCharsets.UTF_8),
            contextId.toByteArray(StandardCharsets.UTF_8),
            senderDid.toByteArray(StandardCharsets.UTF_8),
            recipientDid.toByteArray(StandardCharsets.UTF_8),
            scope.wireName.toByteArray(StandardCharsets.UTF_8),
            ByteBuffer.allocate(8).putLong(timestampMs).array(),
            nonce.toByteArray(StandardCharsets.UTF_8),
            ephemeralSpki,
        ),
    )

    private fun buildSignatureTranscript(
        headerAad: ByteArray,
        iv: ByteArray,
        ciphertextWithTag: ByteArray,
    ): ByteArray = AgentCrypto.buildLengthPrefixedTranscript(
        domainTag = SIGNATURE_DOMAIN,
        parts = listOf(headerAad, iv, ciphertextWithTag),
    )
}
