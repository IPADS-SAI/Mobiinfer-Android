package com.mobiinfer.demo.trust

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.security.GeneralSecurityException

class PeerIdentityValidationTest {
    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun base64UsesStandardAlphabetRequiredPaddingAndZeroPadBits() {
        assertEquals("", AgentCrypto.base64Encode(byteArrayOf()))
        assertEquals("Zg==", AgentCrypto.base64Encode("f".toByteArray()))
        assertEquals("Zm8=", AgentCrypto.base64Encode("fo".toByteArray()))
        assertEquals("Zm9v", AgentCrypto.base64Encode("foo".toByteArray()))
        assertEquals("+/8=", AgentCrypto.base64Encode(byteArrayOf(-5, -1)))
        for (length in 0..64) {
            val bytes = ByteArray(length) { (it * 37).toByte() }
            val encoded = AgentCrypto.base64Encode(bytes)
            assertEquals(4 * ((length + 2) / 3), encoded.length)
            assertArrayEquals(bytes, AgentCrypto.base64Decode(" $encoded\n"))
        }
        val malformed = listOf(
            "A", "Zg", "Zm8", "-/8=", "+_8=", "Z g=", "Z===", "====", "Z=g=", "Zg==Zg==",
            "Zh==", "Zm9=", // nonzero pad bits
        )
        for (invalid in malformed) {
            assertThrows(invalid, GeneralSecurityException::class.java) {
                AgentCrypto.base64Decode(invalid)
            }
        }
    }

    @Test
    fun p256RejectsOther256BitCurvesForBothKeyTypes() {
        // DER fixtures for secp256k1 (OID 1.3.132.0.10), using its generator
        // and scalar one. SunEC can import this curve but cannot generate it.
        val spki = AgentCrypto.hexToBytes(
            "3056301006072a8648ce3d020106052b8104000a03420004" +
                "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798" +
                "483ada7726a3c4655da4fbfc0e1108a8fd17b448a68554199c47d08ffb10d4b8"
        )
        val pkcs8 = AgentCrypto.hexToBytes(
            "303e020100301006072a8648ce3d020106052b8104000a042730250201010420" + "00".repeat(31) + "01"
        )
        assertThrows(GeneralSecurityException::class.java) { AgentCrypto.decodeP256PublicKey(spki) }
        assertThrows(GeneralSecurityException::class.java) { AgentCrypto.decodeP256PrivateKey(pkcs8) }
    }

    @Test
    fun p256RejectsInfinityOffCurveAndOutOfRangeValues() {
        val infinity = AgentCrypto.hexToBytes("3019301306072a8648ce3d020106082a8648ce3d03010703020000")
        assertThrows(GeneralSecurityException::class.java) { AgentCrypto.decodeP256PublicKey(infinity) }

        val spkiPrefix = AgentCrypto.hexToBytes("3059301306072a8648ce3d020106082a8648ce3d03010703420004")
        val pkcs8Prefix = AgentCrypto.hexToBytes("3041020100301306072a8648ce3d020106082a8648ce3d030107042730250201010420")
        for (value in listOf(ByteArray(32), ByteArray(32) { -1 })) {
            assertThrows(GeneralSecurityException::class.java) {
                AgentCrypto.decodeP256PublicKey(spkiPrefix + value + value)
            }
            assertThrows(GeneralSecurityException::class.java) {
                AgentCrypto.decodeP256PrivateKey(pkcs8Prefix + value)
            }
        }
    }

    @Test
    fun identityRejectsSamePublicKeyWithDifferentDerEncoding() {
        val card = LocalAgentIdentity.generate("Alice").card
        val spki = card.signingPublicKey().encoded
        // Some providers accept trailing data but return the canonical SPKI.
        val sameKey = card.copy(
            did = AgentIdentityCard.computeDid(spki, spki),
            encryptionPublicKeyBase64 = AgentCrypto.base64Encode(spki + 0.toByte()),
        )
        assertThrows(GeneralSecurityException::class.java) { sameKey.verifySelfConsistency() }
    }

    @Test
    fun replayWindowRejectsInvalidTimesAndRetainsNoncesAtClockLimit() {
        val guard = ReplayWindowGuard(maxClockSkewMs = 1_000L)
        for (invalid in listOf(Long.MIN_VALUE, -1L, 0L)) {
            assertFalse(guard.isWithinClockWindow(invalid, 1L))
            assertFalse(guard.isWithinClockWindow(1L, invalid))
            assertFalse(guard.recordVerifiedNonce("alice", "nonce", invalid))
        }
        assertFalse(guard.isWithinClockWindow(Long.MAX_VALUE, 1L))
        assertFalse(guard.isWithinClockWindow(1L, Long.MAX_VALUE))
        assertTrue(guard.isWithinClockWindow(1L, 1_001L))
        assertFalse(guard.isWithinClockWindow(1_002L, 1L))
        assertTrue(guard.recordVerifiedNonce("alice", "nonce", Long.MAX_VALUE - 1L))
        assertFalse(guard.recordVerifiedNonce("alice", "nonce", Long.MAX_VALUE))
    }

    @Test
    fun malformedPayloadRaisesVerificationFailure() {
        assertThrows(GeneralSecurityException::class.java) {
            PeerA2aPayload.fromJsonBytes("{".toByteArray())
        }
    }

    @Test
    fun invalidSignatureRejectsBeforeEphemeralKeyParsingAndDoesNotConsumeNonce() {
        val sender = LocalAgentIdentity.generate("Alice")
        val recipient = LocalAgentIdentity.generate("Bob")
        val store = PeerTrustStore({ tempFolder.root }, InMemoryTrustWrappingKey())
        val invite = SignedPairingInvite.create(sender, listOf(PeerEndpoint("http", "192.168.1.10", 8089)))
        store.pairFromInvite(invite, recipient.did)
        val guard = ReplayWindowGuard()
        val envelope = PeerEnvelopeCodec.seal(
            sender, recipient.card, PeerCapabilityScope.CHAT_QUERY,
            PeerA2aPayload(PeerA2aPayload.PayloadKind.QUERY, "hello"),
        )
        val forged = envelope.copy(ephemeralPubKeyBase64 = AgentCrypto.base64Encode(ByteArray(91)))
        val error = assertThrows(GeneralSecurityException::class.java) {
            PeerEnvelopeCodec.open(forged.toJson(), recipient, store, guard)
        }
        assertTrue(error.message.orEmpty().contains("signature"))
        assertEquals("hello", PeerEnvelopeCodec.open(envelope.toJson(), recipient, store, guard).payload.text)
    }
}
