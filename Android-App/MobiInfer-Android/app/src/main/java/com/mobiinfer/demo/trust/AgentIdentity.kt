package com.mobiinfer.demo.trust

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import androidx.annotation.WorkerThread
import com.mobiinfer.demo.LocalServerChatClient
import com.mobiinfer.demo.tools.AgentToolsProtocol
import com.mobiinfer.demo.tools.UntrustedContentEnvelope
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.charset.StandardCharsets
import java.security.GeneralSecurityException
import java.security.KeyFactory
import java.security.KeyPair
import java.security.KeyPairGenerator
import java.security.KeyStore
import java.security.MessageDigest
import java.security.PrivateKey
import java.security.PublicKey
import java.security.SecureRandom
import java.security.Signature
import java.security.interfaces.ECPrivateKey
import java.security.interfaces.ECPublicKey
import java.security.spec.ECFieldFp
import java.security.spec.ECGenParameterSpec
import java.security.spec.ECParameterSpec
import java.security.spec.ECPoint
import java.security.spec.PKCS8EncodedKeySpec
import java.security.spec.X509EncodedKeySpec
import java.util.Locale
import javax.crypto.Cipher
import javax.crypto.KeyAgreement
import javax.crypto.KeyGenerator
import javax.crypto.Mac
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec
import javax.crypto.spec.SecretKeySpec
import kotlin.io.encoding.Base64

/**
 * Capability scopes a peer agent may be granted during explicit user pairing.
 *
 * Follows a strict default-deny, least-privilege model aligned with MobiInfer's
 * fail-closed tool permissions.
 */
enum class PeerCapabilityScope(val wireName: String) {
    /** Read-only health, loaded model ID, and device availability probe. */
    PING_STATUS("ping_status"),

    /** Stateless read-only question/answer query to the peer's local LLM. */
    CHAT_QUERY("chat_query"),

    /** Structured task delegation across paired user-owned or trusted devices. */
    TASK_DELEGATE("task_delegate"),

    /** Opt-in signed and end-to-end encrypted user/agent profile summary exchange. */
    PROFILE_EXCHANGE("profile_exchange"),
    ;

    companion object {
        fun fromWireName(raw: String?): PeerCapabilityScope? {
            if (raw.isNullOrBlank()) return null
            val normalized = raw.trim().lowercase(Locale.ROOT)
            return entries.firstOrNull { it.wireName == normalized }
        }
    }
}

/**
 * Thrown when stored identity or trust records fail integrity/decryption checks.
 * Fail-closed invariant: never silently overwrite or regenerate a corrupted identity.
 */
class CorruptedIdentityException(message: String, cause: Throwable? = null) :
    GeneralSecurityException(message, cause)

/**
 * Public, self-certifying identity card for a MobiInfer local agent instance.
 *
 * Both the ECDSA P-256 signing public key and the static ECDH P-256 encryption
 * public key (X.509 SPKI DER) are cryptographically bound into [did]:
 * `did:mobi:<first 40 lowercase hex chars of SHA-256(domain || len(signSpki) || signSpki || len(encSpki) || encSpki)>`.
 */
data class AgentIdentityCard(
    val schemaVersion: Int = SCHEMA_VERSION,
    val did: String,
    val signingPublicKeyBase64: String,
    val encryptionPublicKeyBase64: String,
    val displayName: String,
    val agentVersion: String = DEFAULT_AGENT_VERSION,
    val capabilities: Set<PeerCapabilityScope> = setOf(
        PeerCapabilityScope.PING_STATUS,
        PeerCapabilityScope.CHAT_QUERY,
    ),
    val createdAtMs: Long,
) {
    fun signingPublicKey(): PublicKey =
        AgentCrypto.decodeP256PublicKey(AgentCrypto.base64Decode(signingPublicKeyBase64))

    fun encryptionPublicKey(): PublicKey =
        AgentCrypto.decodeP256PublicKey(AgentCrypto.base64Decode(encryptionPublicKeyBase64))

    /**
     * Verifies schema version, DID format, valid P-256 public key encodings,
     * and exact cryptographic binding between [did] and both public keys.
     */
    fun verifySelfConsistency() {
        if (schemaVersion != SCHEMA_VERSION) {
            throw GeneralSecurityException("Unsupported identity card schemaVersion=$schemaVersion")
        }
        if (!DID_REGEX.matches(did)) {
            throw GeneralSecurityException("Malformed agent DID: $did")
        }
        if (displayName.isBlank() || displayName.length > MAX_DISPLAY_NAME_CHARS) {
            throw GeneralSecurityException("Invalid displayName length")
        }
        if (displayName.any { UntrustedContentEnvelope.isDangerousControlOrBidi(it) }) {
            throw GeneralSecurityException("displayName contains disallowed control/BiDi characters")
        }
        val signBytes = AgentCrypto.base64Decode(signingPublicKeyBase64)
        val encBytes = AgentCrypto.base64Decode(encryptionPublicKeyBase64)
        val signPub = AgentCrypto.decodeP256PublicKey(signBytes)
        val encPub = AgentCrypto.decodeP256PublicKey(encBytes)
        if (signBytes.contentEquals(encBytes) || signPub.encoded.contentEquals(encPub.encoded)) {
            throw GeneralSecurityException("Signing and encryption keys must be distinct keypairs")
        }
        val expectedDid = computeDid(signPub.encoded, encPub.encoded)
        if (!AgentCrypto.constantTimeEqualsUtf8(did, expectedDid)) {
            throw GeneralSecurityException("Agent DID does not match bound P-256 public keys")
        }
    }

    fun toMap(): Map<String, Any?> = linkedMapOf(
        "schema_version" to schemaVersion,
        "did" to did,
        "signing_public_key" to signingPublicKeyBase64,
        "encryption_public_key" to encryptionPublicKeyBase64,
        "display_name" to displayName,
        "agent_version" to agentVersion,
        "capabilities" to capabilities.map { it.wireName }.sorted(),
        "created_at_ms" to createdAtMs,
    )

    companion object {
        const val SCHEMA_VERSION: Int = 1
        const val DID_PREFIX: String = "did:mobi:"
        const val MAX_DISPLAY_NAME_CHARS: Int = 64
        const val DEFAULT_AGENT_VERSION: String = "MobiInfer-Android/0.6"

        private const val DID_DOMAIN_TAG: String = "mobiinfer-agent-did-v1"
        private val DID_REGEX = Regex("^did:mobi:[0-9a-f]{40}$")

        fun sanitizeDisplayName(raw: String): String {
            val cleaned = buildString(minOf(raw.length, MAX_DISPLAY_NAME_CHARS)) {
                for (ch in raw.trim()) {
                    if (UntrustedContentEnvelope.isDangerousControlOrBidi(ch)) continue
                    if (ch == '\r' || ch == '\n' || ch == '\t') {
                        append(' ')
                    } else {
                        append(ch)
                    }
                    if (length >= MAX_DISPLAY_NAME_CHARS) break
                }
            }.trim()
            return cleaned.ifEmpty { "MobiInfer Agent" }
        }

        fun computeDid(signingSpki: ByteArray, encryptionSpki: ByteArray): String {
            val transcript = AgentCrypto.buildLengthPrefixedTranscript(
                domainTag = DID_DOMAIN_TAG,
                parts = listOf(signingSpki, encryptionSpki),
            )
            val digest = MessageDigest.getInstance("SHA-256").digest(transcript)
            // 160-bit (20-byte / 40-hex-char) collision-resistant fingerprint.
            return DID_PREFIX + AgentCrypto.toLowerHex(digest, byteCount = 20)
        }

        fun fromMap(map: Map<*, *>): AgentIdentityCard {
            val schema = (map["schema_version"] as? Number)?.toInt()
                ?: throw IllegalArgumentException("Missing schema_version")
            val did = (map["did"] as? String)?.trim().orEmpty()
            val signPub = (map["signing_public_key"] as? String)?.trim().orEmpty()
            val encPub = (map["encryption_public_key"] as? String)?.trim().orEmpty()
            val rawName = (map["display_name"] as? String)?.trim().orEmpty()
            val version = (map["agent_version"] as? String)?.trim()?.ifEmpty { DEFAULT_AGENT_VERSION }
                ?: DEFAULT_AGENT_VERSION
            val createdAt = (map["created_at_ms"] as? Number)?.toLong()
                ?: throw IllegalArgumentException("Missing created_at_ms")
            val rawCaps = map["capabilities"] as? List<*> ?: emptyList<Any?>()
            val caps = rawCaps.mapNotNull { PeerCapabilityScope.fromWireName(it as? String) }.toSet()

            val card = AgentIdentityCard(
                schemaVersion = schema,
                did = did,
                signingPublicKeyBase64 = signPub,
                encryptionPublicKeyBase64 = encPub,
                displayName = sanitizeDisplayName(rawName),
                agentVersion = version.take(64),
                capabilities = caps,
                createdAtMs = createdAt,
            )
            card.verifySelfConsistency()
            return card
        }
    }
}

/**
 * Zero-dependency cryptographic primitives using standard JCA P-256 (`secp256r1`),
 * ECDH, RFC 5869 HKDF-SHA256, and AES-256-GCM (supported across Android API 24+
 * and desktop OpenJDK 17 without external libraries).
 */
object AgentCrypto {

    private const val EC_ALGORITHM = "EC"
    private const val P256_CURVE = "secp256r1"
    private const val ECDSA_ALGORITHM = "SHA256withECDSA"
    private const val ECDH_ALGORITHM = "ECDH"
    private const val HMAC_SHA256 = "HmacSHA256"
    private const val AES_ALGORITHM = "AES"
    const val AES_GCM_TRANSFORMATION = "AES/GCM/NoPadding"
    const val GCM_IV_BYTES = 12
    const val GCM_TAG_BITS = 128
    const val AES_256_KEY_BYTES = 32
    internal val P256_SPKI_BYTES = 64..160

    // EC AlgorithmParameters requires API 26. A named-curve key also exposes the
    // provider's exact parameters on API 24–25, without relying on peer input.
    private val p256Params: ECParameterSpec by lazy {
        (generateP256KeyPair().public as ECPublicKey).params
    }

    private val HEX_CHARS = "0123456789abcdef".toCharArray()

    data class EncryptedBlob(
        val iv: ByteArray,
        val ciphertextWithTag: ByteArray,
    )

    fun generateP256KeyPair(random: SecureRandom = SecureRandom()): KeyPair {
        val kpg = KeyPairGenerator.getInstance(EC_ALGORITHM)
        kpg.initialize(ECGenParameterSpec(P256_CURVE), random)
        return kpg.generateKeyPair()
    }

    private fun requireCanonicalP256Params(spec: ECParameterSpec) {
        val expected = p256Params
        if (spec.curve != expected.curve || spec.generator != expected.generator ||
            spec.order != expected.order || spec.cofactor != expected.cofactor
        ) {
            throw GeneralSecurityException("Expected secp256r1 parameters")
        }
    }

    fun decodeP256PublicKey(spkiBytes: ByteArray): PublicKey {
        if (spkiBytes.size !in P256_SPKI_BYTES) {
            throw GeneralSecurityException("Invalid P-256 SPKI length: ${spkiBytes.size}")
        }
        val kf = KeyFactory.getInstance(EC_ALGORITHM)
        val pub = kf.generatePublic(X509EncodedKeySpec(spkiBytes))
        val ecPub = pub as? ECPublicKey
            ?: throw GeneralSecurityException("Decoded key is not an ECPublicKey")
        requireCanonicalP256Params(ecPub.params)
        // KeyFactory implementations vary in whether they validate the point.
        val point = ecPub.w
        if (point == ECPoint.POINT_INFINITY) {
            throw GeneralSecurityException("P-256 point at infinity")
        }
        val curve = p256Params.curve
        val p = (curve.field as ECFieldFp).p
        val x = point.affineX
        val y = point.affineY
        if (x.signum() < 0 || x >= p || y.signum() < 0 || y >= p ||
            (y * y).mod(p) != (x * x * x + curve.a * x + curve.b).mod(p)
        ) {
            throw GeneralSecurityException("Invalid P-256 public point")
        }
        return ecPub
    }

    fun decodeP256PrivateKey(pkcs8Bytes: ByteArray): PrivateKey {
        val kf = KeyFactory.getInstance(EC_ALGORITHM)
        val priv = kf.generatePrivate(PKCS8EncodedKeySpec(pkcs8Bytes))
        val ecPriv = priv as? ECPrivateKey
            ?: throw GeneralSecurityException("Decoded key is not an ECPrivateKey")
        requireCanonicalP256Params(ecPriv.params)
        val scalar = ecPriv.s
        if (scalar.signum() <= 0 || scalar >= p256Params.order) {
            throw GeneralSecurityException("Invalid P-256 private scalar")
        }
        return ecPriv
    }

    fun signEcdsaSha256(
        privateKey: PrivateKey,
        transcript: ByteArray,
        random: SecureRandom = SecureRandom(),
    ): ByteArray {
        val sig = Signature.getInstance(ECDSA_ALGORITHM)
        sig.initSign(privateKey, random)
        sig.update(transcript)
        return sig.sign()
    }

    fun verifyEcdsaSha256(
        publicKey: PublicKey,
        transcript: ByteArray,
        signatureBytes: ByteArray,
    ): Boolean {
        if (signatureBytes.isEmpty() || signatureBytes.size > 128) return false
        return try {
            val sig = Signature.getInstance(ECDSA_ALGORITHM)
            sig.initVerify(publicKey)
            sig.update(transcript)
            sig.verify(signatureBytes)
        } catch (_: GeneralSecurityException) {
            false
        }
    }

    fun ecdhSharedSecret(privateKey: PrivateKey, peerPublicKey: PublicKey): ByteArray {
        val ka = KeyAgreement.getInstance(ECDH_ALGORITHM)
        ka.init(privateKey)
        ka.doPhase(peerPublicKey, true)
        return ka.generateSecret()
    }

    /**
     * RFC 5869 HKDF-SHA256 key derivation.
     */
    fun hkdfSha256(
        ikm: ByteArray,
        salt: ByteArray,
        info: ByteArray,
        outputLength: Int = AES_256_KEY_BYTES,
    ): ByteArray {
        require(outputLength in 1..(255 * 32)) { "Invalid HKDF outputLength=$outputLength" }
        val effectiveSalt = if (salt.isEmpty()) ByteArray(32) else salt
        val extractMac = Mac.getInstance(HMAC_SHA256)
        extractMac.init(SecretKeySpec(effectiveSalt, HMAC_SHA256))
        val prk = extractMac.doFinal(ikm)
        try {
            val expandMac = Mac.getInstance(HMAC_SHA256)
            expandMac.init(SecretKeySpec(prk, HMAC_SHA256))
            val okm = ByteArray(outputLength)
            var t = ByteArray(0)
            var offset = 0
            var counter = 1
            while (offset < outputLength) {
                expandMac.reset()
                expandMac.update(t)
                expandMac.update(info)
                expandMac.update(counter.toByte())
                t = expandMac.doFinal()
                val toCopy = minOf(t.size, outputLength - offset)
                System.arraycopy(t, 0, okm, offset, toCopy)
                offset += toCopy
                counter++
            }
            t.fill(0)
            return okm
        } finally {
            prk.fill(0)
        }
    }

    fun aesGcmEncrypt(
        keyBytes: ByteArray,
        plaintext: ByteArray,
        aad: ByteArray = ByteArray(0),
        random: SecureRandom = SecureRandom(),
    ): EncryptedBlob {
        require(keyBytes.size == AES_256_KEY_BYTES) { "AES-256 key must be 32 bytes" }
        val iv = ByteArray(GCM_IV_BYTES)
        random.nextBytes(iv)
        val cipher = Cipher.getInstance(AES_GCM_TRANSFORMATION)
        val keySpec = SecretKeySpec(keyBytes, AES_ALGORITHM)
        cipher.init(Cipher.ENCRYPT_MODE, keySpec, GCMParameterSpec(GCM_TAG_BITS, iv))
        if (aad.isNotEmpty()) {
            cipher.updateAAD(aad)
        }
        val ct = cipher.doFinal(plaintext)
        return EncryptedBlob(iv = iv, ciphertextWithTag = ct)
    }

    fun aesGcmDecrypt(
        keyBytes: ByteArray,
        iv: ByteArray,
        ciphertextWithTag: ByteArray,
        aad: ByteArray = ByteArray(0),
    ): ByteArray {
        if (keyBytes.size != AES_256_KEY_BYTES) {
            throw GeneralSecurityException("AES-256 key must be 32 bytes")
        }
        if (iv.size != GCM_IV_BYTES) {
            throw GeneralSecurityException("Invalid AES-GCM IV length: ${iv.size}")
        }
        if (ciphertextWithTag.size < GCM_TAG_BITS / 8) {
            throw GeneralSecurityException("Ciphertext shorter than GCM tag")
        }
        val cipher = Cipher.getInstance(AES_GCM_TRANSFORMATION)
        val keySpec = SecretKeySpec(keyBytes, AES_ALGORITHM)
        cipher.init(Cipher.DECRYPT_MODE, keySpec, GCMParameterSpec(GCM_TAG_BITS, iv))
        if (aad.isNotEmpty()) {
            cipher.updateAAD(aad)
        }
        return cipher.doFinal(ciphertextWithTag)
    }

    /**
     * Builds an unambiguous, domain-separated, big-endian 32-bit length-prefixed
     * transcript so concatenation collisions across variable-length fields are impossible.
     */
    fun buildLengthPrefixedTranscript(domainTag: String, parts: List<ByteArray>): ByteArray {
        val domainBytes = domainTag.toByteArray(StandardCharsets.UTF_8)
        val out = ByteArrayOutputStream(domainBytes.size + parts.sumOf { 4 + it.size } + 8)
        writeLengthPrefixed(out, domainBytes)
        val countBuf = ByteBuffer.allocate(4).putInt(parts.size).array()
        out.write(countBuf)
        for (part in parts) {
            writeLengthPrefixed(out, part)
        }
        return out.toByteArray()
    }

    private fun writeLengthPrefixed(out: ByteArrayOutputStream, bytes: ByteArray) {
        val lenBuf = ByteBuffer.allocate(4).putInt(bytes.size).array()
        out.write(lenBuf)
        out.write(bytes)
    }

    /**
     * Computes a symmetric 30-digit human-verifiable Safety Number (6 groups of 5 digits)
     * for two agent DIDs so two users comparing screens or pairing out-of-band can
     * immediately spot a MITM key substitution.
     */
    fun computeSafetyNumber(didA: String, didB: String): String {
        val first = minOf(didA.trim().lowercase(Locale.ROOT), didB.trim().lowercase(Locale.ROOT))
        val second = maxOf(didA.trim().lowercase(Locale.ROOT), didB.trim().lowercase(Locale.ROOT))
        val transcript = buildLengthPrefixedTranscript(
            domainTag = "mobiinfer-safety-number-v1",
            parts = listOf(
                first.toByteArray(StandardCharsets.UTF_8),
                second.toByteArray(StandardCharsets.UTF_8),
            ),
        )
        var hash = MessageDigest.getInstance("SHA-256").digest(transcript)
        // Iterative stretching (1024 rounds) slows brute-force vanity DID collisions.
        val md = MessageDigest.getInstance("SHA-256")
        repeat(1023) {
            md.reset()
            md.update(hash)
            md.update(transcript)
            hash = md.digest()
        }
        val groups = ArrayList<String>(6)
        for (i in 0 until 6) {
            val offset = i * 4
            val word = ((hash[offset].toLong() and 0xFFL) shl 24) or
                ((hash[offset + 1].toLong() and 0xFFL) shl 16) or
                ((hash[offset + 2].toLong() and 0xFFL) shl 8) or
                (hash[offset + 3].toLong() and 0xFFL)
            val chunk = (word % 100_000L).toInt()
            groups.add(String.format(Locale.ROOT, "%05d", chunk))
        }
        return groups.joinToString("-")
    }

    fun base64Encode(bytes: ByteArray): String = Base64.Default.encode(bytes)

    fun base64Decode(encoded: String): ByteArray {
        val clean = encoded.trim()
        if (clean.length % 4 != 0) {
            throw GeneralSecurityException("Invalid Base64 length: ${clean.length}")
        }
        return try {
            // Kotlin's RFC 4648 decoder requires standard padding and zero pad bits.
            Base64.Default.decode(clean)
        } catch (e: IllegalArgumentException) {
            throw GeneralSecurityException("Invalid Base64 encoding", e)
        }
    }

    fun toLowerHex(bytes: ByteArray, byteCount: Int = bytes.size): String {
        val n = minOf(bytes.size, byteCount)
        val chars = CharArray(n * 2)
        for (i in 0 until n) {
            val v = bytes[i].toInt() and 0xFF
            chars[i * 2] = HEX_CHARS[v ushr 4]
            chars[i * 2 + 1] = HEX_CHARS[v and 0x0F]
        }
        return String(chars)
    }

    fun hexToBytes(hex: String): ByteArray {
        val clean = hex.trim()
        if (clean.length % 2 != 0) {
            throw GeneralSecurityException("Odd-length hex string")
        }
        val out = ByteArray(clean.length / 2)
        for (i in out.indices) {
            val hi = Character.digit(clean[i * 2], 16)
            val lo = Character.digit(clean[i * 2 + 1], 16)
            if (hi < 0 || lo < 0) {
                throw GeneralSecurityException("Non-hex character in string")
            }
            out[i] = ((hi shl 4) or lo).toByte()
        }
        return out
    }

    fun constantTimeEqualsUtf8(a: String, b: String): Boolean =
        MessageDigest.isEqual(
            a.toByteArray(StandardCharsets.UTF_8),
            b.toByteArray(StandardCharsets.UTF_8),
        )
}

/**
 * In-memory handle to the local device's long-term agent identity.
 */
class LocalAgentIdentity internal constructor(
    val card: AgentIdentityCard,
    internal val signingPrivateKey: PrivateKey,
    internal val encryptionPrivateKey: PrivateKey,
) {
    val did: String get() = card.did

    fun signTranscript(transcript: ByteArray, random: SecureRandom = SecureRandom()): ByteArray =
        AgentCrypto.signEcdsaSha256(signingPrivateKey, transcript, random)

    fun deriveEcdhSecret(peerEphemeralOrStaticPub: PublicKey): ByteArray =
        AgentCrypto.ecdhSharedSecret(encryptionPrivateKey, peerEphemeralOrStaticPub)

    companion object {
        fun generate(
            displayName: String,
            capabilities: Set<PeerCapabilityScope> = setOf(
                PeerCapabilityScope.PING_STATUS,
                PeerCapabilityScope.CHAT_QUERY,
            ),
            agentVersion: String = AgentIdentityCard.DEFAULT_AGENT_VERSION,
            nowMs: Long = System.currentTimeMillis(),
            random: SecureRandom = SecureRandom(),
        ): LocalAgentIdentity {
            val signingPair = AgentCrypto.generateP256KeyPair(random)
            val encryptionPair = AgentCrypto.generateP256KeyPair(random)
            val signSpki = signingPair.public.encoded
            val encSpki = encryptionPair.public.encoded
            val did = AgentIdentityCard.computeDid(signSpki, encSpki)
            val card = AgentIdentityCard(
                did = did,
                signingPublicKeyBase64 = AgentCrypto.base64Encode(signSpki),
                encryptionPublicKeyBase64 = AgentCrypto.base64Encode(encSpki),
                displayName = AgentIdentityCard.sanitizeDisplayName(displayName),
                agentVersion = agentVersion,
                capabilities = capabilities,
                createdAtMs = nowMs,
            )
            card.verifySelfConsistency()
            return LocalAgentIdentity(
                card = card,
                signingPrivateKey = signingPair.private,
                encryptionPrivateKey = encryptionPair.private,
            )
        }
    }
}

/**
 * Wrapping-key abstraction mirroring `LocalApiKeyStore.WrappingKey` so private
 * identity keys and trust ledgers are wrapped by Android Keystore AES-256-GCM
 * on device while remaining 100% deterministic in offline JVM unit tests.
 */
interface TrustWrappingKey {
    fun getOrCreate(): SecretKey
    fun loadOrNull(): SecretKey?
    fun delete()
}

class AndroidKeystoreTrustWrappingKey(private val alias: String) : TrustWrappingKey {
    private fun keyStore(): KeyStore = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }

    override fun getOrCreate(): SecretKey {
        loadOrNull()?.let { return it }
        val generator = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
        generator.init(
            KeyGenParameterSpec.Builder(
                alias,
                KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT,
            )
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setKeySize(256)
                .build()
        )
        return generator.generateKey()
    }

    override fun loadOrNull(): SecretKey? =
        keyStore().getKey(alias, null) as? SecretKey

    override fun delete() {
        val ks = keyStore()
        if (ks.containsAlias(alias)) {
            ks.deleteEntry(alias)
        }
    }
}

class InMemoryTrustWrappingKey(
    random: SecureRandom = SecureRandom(),
) : TrustWrappingKey {
    private var secretKey: SecretKey? = run {
        val bytes = ByteArray(AgentCrypto.AES_256_KEY_BYTES)
        random.nextBytes(bytes)
        SecretKeySpec(bytes, "AES")
    }

    override fun getOrCreate(): SecretKey {
        secretKey?.let { return it }
        val bytes = ByteArray(AgentCrypto.AES_256_KEY_BYTES)
        SecureRandom().nextBytes(bytes)
        return SecretKeySpec(bytes, "AES").also { secretKey = it }
    }

    override fun loadOrNull(): SecretKey? = secretKey

    override fun delete() {
        secretKey = null
    }
}

/**
 * Atomic, fail-closed persistent storage for the device's [LocalAgentIdentity].
 *
 * Follows `LocalApiKeyStore` and IPADS-SAI's `HdcIdentity` security invariants:
 * - Stored exclusively in `noBackupFilesDir` encrypted with AES-256-GCM via [TrustWrappingKey].
 * - Atomic `.tmp` + `fd.sync()` + `renameTo` replacement.
 * - If the identity directory exists on disk, any missing/corrupted file or GCM
 *   authentication failure throws [CorruptedIdentityException] rather than silently
 *   minting a new DID (which would silently break pinned peer relationships).
 */
class AgentIdentityStore(
    private val noBackupDir: () -> File,
    private val wrappingKey: TrustWrappingKey,
    private val random: SecureRandom = SecureRandom(),
) {
    constructor(context: Context) : this(
        noBackupDir = context.applicationContext.let { app -> { app.noBackupFilesDir } },
        wrappingKey = AndroidKeystoreTrustWrappingKey(DEFAULT_KEYSTORE_ALIAS),
    )

    private val lock = Any()

    private fun identityDir(): File = File(noBackupDir().canonicalFile, DIRECTORY_NAME)

    @WorkerThread
    fun hasStoredIdentity(): Boolean = synchronized(lock) {
        val list = noBackupDir().list() ?: return false
        DIRECTORY_NAME in list
    }

    @WorkerThread
    fun loadOrCreate(
        defaultDisplayName: String = "MobiInfer Agent",
        defaultCapabilities: Set<PeerCapabilityScope> = setOf(
            PeerCapabilityScope.PING_STATUS,
            PeerCapabilityScope.CHAT_QUERY,
        ),
        nowMs: Long = System.currentTimeMillis(),
    ): LocalAgentIdentity = synchronized(lock) {
        if (hasStoredIdentity()) {
            return loadExistingLocked()
        }
        val fresh = LocalAgentIdentity.generate(
            displayName = defaultDisplayName,
            capabilities = defaultCapabilities,
            nowMs = nowMs,
            random = random,
        )
        persistLocked(fresh, replacing = false)
        fresh
    }

    @WorkerThread
    fun loadExisting(): LocalAgentIdentity = synchronized(lock) {
        if (!hasStoredIdentity()) {
            throw CorruptedIdentityException("No stored agent identity exists")
        }
        loadExistingLocked()
    }

    /**
     * Explicit user-initiated identity rotation (mints a new DID and overwrites
     * the local record atomically). Never invoked automatically on load failure.
     */
    @WorkerThread
    fun rotateIdentity(
        displayName: String,
        capabilities: Set<PeerCapabilityScope>,
        nowMs: Long = System.currentTimeMillis(),
    ): LocalAgentIdentity = synchronized(lock) {
        val replacing = hasStoredIdentity()
        val fresh = LocalAgentIdentity.generate(
            displayName = displayName,
            capabilities = capabilities,
            nowMs = nowMs,
            random = random,
        )
        persistLocked(fresh, replacing = replacing)
        fresh
    }

    private fun persistLocked(identity: LocalAgentIdentity, replacing: Boolean) {
        val dir = identityDir()
        if (!replacing) {
            if (!dir.mkdir()) {
                throw CorruptedIdentityException("Failed to create identity directory")
            }
        } else if (!dir.isDirectory || dir.canonicalFile != dir) {
            throw CorruptedIdentityException("Identity directory is invalid or a symlink")
        }

        val signPkcs8 = identity.signingPrivateKey.encoded
        val encPkcs8 = identity.encryptionPrivateKey.encoded
        val payloadMap = linkedMapOf<String, Any?>(
            "card" to identity.card.toMap(),
            "signing_private_pkcs8" to AgentCrypto.base64Encode(signPkcs8),
            "encryption_private_pkcs8" to AgentCrypto.base64Encode(encPkcs8),
        )
        val plaintextBytes = AgentToolsProtocol.serializeJsonValue(payloadMap)
            .toByteArray(StandardCharsets.UTF_8)

        val pending = File(dir, PENDING_FILE)
        val record = File(dir, RECORD_FILE)
        try {
            val secretKey = wrappingKey.getOrCreate()
            val cipher = Cipher.getInstance(AgentCrypto.AES_GCM_TRANSFORMATION)
            cipher.init(Cipher.ENCRYPT_MODE, secretKey)
            val iv = cipher.iv
            if (iv == null || iv.size != AgentCrypto.GCM_IV_BYTES) {
                throw CorruptedIdentityException("Unexpected GCM IV size")
            }
            cipher.updateAAD(RECORD_AAD)
            val encrypted = cipher.doFinal(plaintextBytes)

            if (pending.canonicalFile != pending) {
                throw CorruptedIdentityException("Pending identity file failed canonical check")
            }
            pending.outputStream().use { out ->
                out.write(RECORD_VERSION)
                out.write(iv)
                out.write(encrypted)
                out.fd.sync()
            }
            if (!pending.renameTo(record)) {
                throw CorruptedIdentityException("Atomic rename of identity record failed")
            }
        } finally {
            signPkcs8.fill(0)
            encPkcs8.fill(0)
            plaintextBytes.fill(0)
            pending.delete()
            if (!replacing && !record.exists()) {
                dir.delete()
            }
        }
    }

    private fun loadExistingLocked(): LocalAgentIdentity {
        val dir = identityDir()
        if (!dir.isDirectory || dir.canonicalFile != dir) {
            throw CorruptedIdentityException("Identity directory is missing or non-canonical")
        }
        val record = File(dir, RECORD_FILE)
        if (!record.isFile || record.canonicalFile != record) {
            throw CorruptedIdentityException("Identity record missing; refusing silent regeneration")
        }
        if (record.length() !in (OVERHEAD_BYTES + 16L)..MAX_RECORD_BYTES) {
            throw CorruptedIdentityException("Identity record length out of bounds: ${record.length()}")
        }
        val key = wrappingKey.loadOrNull()
            ?: throw CorruptedIdentityException("Wrapping key unavailable for existing identity")

        val raw = record.readBytes()
        if (raw[0].toInt() != RECORD_VERSION) {
            throw CorruptedIdentityException("Unsupported identity record version: ${raw[0].toInt()}")
        }
        val plaintext = try {
            val cipher = Cipher.getInstance(AgentCrypto.AES_GCM_TRANSFORMATION)
            val spec = GCMParameterSpec(AgentCrypto.GCM_TAG_BITS, raw, 1, AgentCrypto.GCM_IV_BYTES)
            cipher.init(Cipher.DECRYPT_MODE, key, spec)
            cipher.updateAAD(RECORD_AAD)
            val offset = 1 + AgentCrypto.GCM_IV_BYTES
            cipher.doFinal(raw, offset, raw.size - offset)
        } catch (e: GeneralSecurityException) {
            throw CorruptedIdentityException("Failed to authenticate/decrypt stored identity", e)
        }

        try {
            val json = plaintext.toString(StandardCharsets.UTF_8)
            val root = try {
                LocalServerChatClient.MinimalJson.parse(json) as? Map<*, *>
            } catch (e: IllegalArgumentException) {
                throw CorruptedIdentityException("Corrupted identity JSON", e)
            } ?: throw CorruptedIdentityException("Identity JSON root is not an object")

            val cardMap = root["card"] as? Map<*, *>
                ?: throw CorruptedIdentityException("Missing card in stored identity")
            val card = try {
                AgentIdentityCard.fromMap(cardMap)
            } catch (e: Exception) {
                throw CorruptedIdentityException("Stored identity card failed verification", e)
            }

            val signPrivB64 = (root["signing_private_pkcs8"] as? String).orEmpty()
            val encPrivB64 = (root["encryption_private_pkcs8"] as? String).orEmpty()
            val signPrivBytes = AgentCrypto.base64Decode(signPrivB64)
            val encPrivBytes = AgentCrypto.base64Decode(encPrivB64)
            try {
                val signPriv = AgentCrypto.decodeP256PrivateKey(signPrivBytes)
                val encPriv = AgentCrypto.decodeP256PrivateKey(encPrivBytes)
                // Proof-of-keypair match check on load to detect mismatched private/public keys.
                val probe = "mobiinfer-self-check".toByteArray(StandardCharsets.UTF_8)
                val sig = AgentCrypto.signEcdsaSha256(signPriv, probe, random)
                if (!AgentCrypto.verifyEcdsaSha256(card.signingPublicKey(), probe, sig)) {
                    throw CorruptedIdentityException("Signing private key does not match stored public key")
                }
                return LocalAgentIdentity(
                    card = card,
                    signingPrivateKey = signPriv,
                    encryptionPrivateKey = encPriv,
                )
            } finally {
                signPrivBytes.fill(0)
                encPrivBytes.fill(0)
            }
        } finally {
            plaintext.fill(0)
        }
    }

    companion object {
        const val DEFAULT_KEYSTORE_ALIAS = "com.mobiinfer.demo.agent_identity.v1"
        private const val DIRECTORY_NAME = "agent_identity"
        private const val RECORD_FILE = "identity.bin"
        private const val PENDING_FILE = "identity.tmp"
        private const val RECORD_VERSION = 1
        private const val OVERHEAD_BYTES = 1 + AgentCrypto.GCM_IV_BYTES + AgentCrypto.GCM_TAG_BITS / 8
        private const val MAX_RECORD_BYTES = 32_768L
        private val RECORD_AAD = "mobiinfer-agent-identity-store-v1".toByteArray(StandardCharsets.UTF_8)
    }
}
