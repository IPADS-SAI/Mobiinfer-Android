# Android Peer Agent Trust, Identity, and Bandwidth Layer

`com.mobiinfer.demo.trust` provides an opt-in, zero-dependency cryptographic trust, identity, and bandwidth-gated communication layer for Android devices running MobiInfer locally. It allows paired local agents on trusted Wi-Fi LANs, USB tethering links, Ethernet, or Tailscale/WireGuard meshes to exchange authenticated, end-to-end encrypted (E2EE) agent-to-agent (A2A) queries whenever sufficient link bandwidth and local NPU/memory headroom are available.

In keeping with the [`llama-server` architectural scope](../tools/server/README-dev.md), multi-agent trust, key management, bandwidth admission, and peer RPC orchestration live outside the C++ `llama-server` engine inside the Android Kotlin layer (`Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/trust/`), preserving 1-to-1 JNI ABI parity and zero runtime overhead when disabled.

---

## 1. Threat Model & Design Invariants

1. **Default-Off, Zero Background Exposure**: `PeerAgentsPrefsStore` defaults `enabled = false` and `lanListeningEnabled = false`. No listener socket, mDNS advertisement, or prompt schema is active unless opted in.
2. **Self-Certifying Dual-Key Identity (`did:mobi:`)**:
   - Each Android installation generates two distinct `secp256r1` (NIST P-256) keypairs: one ECDSA signing keypair (`SHA256withECDSA`) and one static ECDH encryption keypair.
   - Both X.509 SubjectPublicKeyInfo (SPKI) encodings are length-prefixed and bound into the agent identifier:
     `did:mobi:<first 40 lowercase hex chars of SHA-256("mobiinfer-agent-did-v1" || len(signSpki) || signSpki || len(encSpki) || encSpki)>`.
   - Substituting either public key invalidates `AgentIdentityCard.verifySelfConsistency()`.
   - `AgentCrypto.computeSafetyNumber(didA, didB)` derives a symmetric 30-digit (`6 × 5` decimal groups, 1,024-round SHA-256 stretched) human-verifiable Safety Number for out-of-band pairing verification.
3. **Fail-Closed Keystore Persistence**:
   - `AgentIdentityStore` and `PeerTrustStore` encrypt private keys and pinned trust ledgers at rest inside `Context.getNoBackupFilesDir()` using 256-bit `AES/GCM/NoPadding` backed by `AndroidKeyStore` (`AndroidKeystoreTrustWrappingKey`) and atomic `.tmp` + `FileDescriptor.sync()` + `renameTo` writes.
   - If an identity or ledger directory exists on disk, any missing record, version mismatch, or GCM authentication tag failure throws `CorruptedIdentityException` rather than silently generating a replacement keypair.
4. **Explicit Pairing, Least-Privilege Scopes, and Strict Key Pinning**:
   - Pairing requires a `SignedPairingInvite` (shareable out-of-band via QR code or clipboard) signed by the issuer's ECDSA private key with a bounded TTL (`<= 60` minutes) and 128-bit nonce.
   - Granted capabilities are intersected with user-approved scopes (`ping_status`, `chat_query`, `task_delegate`, `profile_exchange`).
   - Once a `did:mobi:...` peer is recorded, its public keys are pinned; presenting different key material raises `KeyPinMismatchException`. Revoked peers cannot be silently re-paired by replaying an invite without explicit `forgetPeer`.
5. **Forward-Secret E2EE Over Untrusted LANs (`mobiinfer.a2a.v1`)**:
   - Every `SignedPeerEnvelope` generates a fresh ephemeral P-256 keypair `(esk, epk)`, computes `ECDH(esk, recipient.encryptionPub)`, derives a 256-bit content key via RFC 5869 `HKDF-SHA256` (salted with the 128-bit message nonce and domain-bound to `senderDid`, `recipientDid`, `scope`, and `epk`), encrypts `PeerA2aPayload` with `AES/GCM/NoPadding` using the length-prefixed header transcript as GCM AAD, and signs `header || iv || ciphertextWithTag` using the sender's ECDSA signing key.
   - Inbound processing strictly follows **Verify-Before-Decrypt**: byte cap (`<= 256 KiB`) -> JSON parse -> `recipientDid` match -> clock window (`±120 s`) -> `PeerTrustStore` scope authorization -> `ReplayWindowGuard` pre-check -> pinned ECDSA signature verification -> atomic nonce commit -> ECDH/HKDF/AES-GCM decryption. Unauthenticated packets never insert entries into the bounded LRU nonce cache.
6. **SSRF & Prompt-Injection Containment**:
   - Android's `network_security_config.xml` remains globally locked to `cleartextTrafficPermitted="false"`. `PeerEndpointGuard` and `SocketPeerWireTransport` connect directly by IP literal (`Socket` / `SSLSocket`, zero second DNS lookup, zero system proxy, zero HTTP redirects) strictly to RFC 1918 LAN (`10/8`, `172.16/12`, `192.168/16`), RFC 6598 Tailscale CGNAT (`100.64/10`), ULA (`fc00::/7`), or public `https` endpoints explicitly pinned on an authorized `TrustedPeerRecord`, while unconditionally blocking loopback (`127/8`, `::1`), link-local metadata (`169.254/16`, `fe80::/10`), multicast, and MobiInfer's own listener ports (`8080`, `8081`).
   - Both inbound peer prompts and outbound peer replies delivered to the local LLM are wrapped in `UntrustedContentEnvelope` (`<untrusted_data source="peer:..." nonce="...">...</untrusted_data>`) and latch `ToolLoopState.taintedByUntrustedData = true` inside `ToolOrchestrator`.

---

## 2. Bandwidth & Local Device Health Admission (`PeerBandwidthGate`)

Before transmitting an outbound A2A request (or accepting an inbound inference request), `PeerBandwidthGate` evaluates network link capacity and local device health:

| Traffic Class | Default Min Downstream | Default Min Upstream | Max RTT | Max Envelope Size | Permitted on Metered |
|---|---:|---:|---:|---:|---|
| `CONTROL_HANDSHAKE` (`ping_status`) | `128 kbps` | `64 kbps` | `600 ms` | `8 KiB` | Default `false` |
| `TEXT_A2A_QUERY` (`chat_query`, `task_delegate` ≤ 16 KiB) | `1,500 kbps` | `512 kbps` | `250 ms` | `64 KiB` | Default `false` |
| `BULK_CONTEXT_SYNC` (`profile_exchange`, > 16 KiB payloads) | `12,000 kbps` | `4,000 kbps` | `120 ms` | `256 KiB` | Never |

Additional automatic deferral conditions:
- **Transport & Metering**: Blocks `OFFLINE`, `ROAMING`, `CELLULAR` (unless explicitly overridden in policy), and metered Wi-Fi hotspots.
- **Congestion EWMA**: Blends OS `NetworkCapabilities` link estimates conservatively (`min(osEstimate, measuredEwma)`) with live per-peer exponentially weighted moving-average (`alpha = 0.35`) throughput and RTT measurements recorded after each A2A round-trip.
- **Foreground UX & Hardware Protection**: Defers peer traffic (or responds `HTTP 503` with `Retry-After` on inbound queries) when unplugged battery `< 15%`, thermally throttled, actively generating a foreground user reply on the local NPU/GPU, or when MoE elastic paging `memoryPressureTier > 1`.

---

## 3. Signed Dynamic Endpoint Refresh (`PeerDiscoveryCoordinator`)

Because mobile Wi-Fi networks frequently reassign DHCP IPv4 addresses:
- Peers may advertise `_mobiinfer-a2a._tcp.` mDNS TXT hints (`did=did:mobi:...`, `proto=mobiinfer.a2a.v1`).
- Unauthenticated mDNS hints **never** auto-trust unknown DIDs or mutate stored endpoints directly; instead, `PeerDiscoveryCoordinator.applyVerifiedEndpointRefresh` requires a `SignedEndpointAnnouncement` signed by the peer's pinned ECDSA key within `ReplayWindowGuard`'s clock/nonce window before updating `PeerTrustStore`.

---

## 4. HTTP Wire Endpoints (`PeerA2aLocalServer`)

Default opt-in port: `8089` (`127.0.0.1` loopback or `0.0.0.0` when LAN listening is enabled; `8080` and `8081` remain reserved for Chat Local API and Image Local API):

- `GET /health` -> `200 OK` (`{"status":"ok","protocol":"mobiinfer.a2a.v1"}`)
- `GET /v1/mobi/identity` -> `200 OK` (public `AgentIdentityCard` JSON)
- `POST /v1/mobi/a2a` -> `200 OK` (sealed `SignedPeerEnvelope` JSON reply), `403 Forbidden` (untrusted DID, missing scope, invalid signature, clock skew, or replayed nonce), `413 Payload Too Large`, or `503 Service Unavailable` with `Retry-After` header when local device health defers execution.

---

## 5. Agent Tool Integration (`ask_peer_agent`)

When a `peerAgentToolProvider` is supplied to `AgentToolsEngine`:
- `AgentToolsProtocol` registers the `ask_peer_agent` function schema (`peer_did`, `query`, optional `scope`) and lists paired peer display names and `did:mobi:...` identifiers in the tool prompt section.
- Every `ask_peer_agent` invocation is classified as `MUTATING_OR_SENSITIVE` (`ToolConsentPrompter` user approval required per call), respects `ToolOrchestrator`'s `<= 3` rounds / `<= 3` calls / `45 s` turn budget, and surfaces bandwidth deferrals cleanly in tool diagnostics.
