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
   - `AgentIdentityCard.verifySelfConsistency()` requires distinct signing and encryption keys, including after re-encoding. Imported keys must match the `secp256r1` curve, generator, order and cofactor. Public points must be finite, in range and on the curve. Private scalars must lie between 1 and the group order minus one.
   - Binary fields use standard RFC 4648 Base64 with required padding and zero pad bits.
   - `AgentCrypto.computeSafetyNumber(didA, didB)` derives a symmetric 30-digit (`6 × 5` decimal groups, 1,024-round SHA-256 stretched) human-verifiable Safety Number for out-of-band pairing verification.
3. **Fail-Closed Keystore Persistence**:
   - `AgentIdentityStore` and `PeerTrustStore` encrypt private keys and pinned trust ledgers at rest inside `Context.getNoBackupFilesDir()` using 256-bit `AES/GCM/NoPadding` backed by `AndroidKeyStore` (`AndroidKeystoreTrustWrappingKey`) and atomic `.tmp` + `FileDescriptor.sync()` + `renameTo` writes.
   - If an identity or ledger directory exists on disk, any missing record, version mismatch, or GCM authentication tag failure throws `CorruptedIdentityException` rather than silently generating a replacement keypair.
4. **Explicit Pairing, Least-Privilege Scopes, and Strict Key Pinning**:
   - Pairing requires a `SignedPairingInvite` (shareable out-of-band via QR code or clipboard) signed by the issuer's ECDSA private key with a bounded TTL (`<= 60` minutes) and 128-bit nonce.
   - Granted capabilities are intersected with user-approved scopes (`ping_status`, `chat_query`, `task_delegate`, `profile_exchange`).
   - Once a `did:mobi:...` peer is recorded, its public keys are pinned; presenting different key material raises `KeyPinMismatchException`. Revoked peers cannot be silently re-paired by replaying an invite without explicit `forgetPeer`.
5. **End-to-end encryption over untrusted LANs (`mobiinfer.a2a.v1`)**
   - Every `SignedPeerEnvelope` generates a fresh ephemeral P-256 keypair `(esk, epk)`, computes `ECDH(esk, recipient.encryptionPub)`, derives a 256-bit content key via RFC 5869 `HKDF-SHA256` (salted with the 128-bit message nonce and domain-bound to `senderDid`, `recipientDid`, `scope`, and `epk`), encrypts `PeerA2aPayload` with `AES/GCM/NoPadding` using the length-prefixed header transcript as GCM AAD, and signs `header || iv || ciphertextWithTag` using the sender's ECDSA signing key.
   - The recipient uses a long-term ECDH key. Compromise of that key can expose previously recorded messages.
   - The receiver checks the envelope size (up to 256 KiB), recipient, timestamp (±120 seconds), sender authorization, scope and nonce. It verifies the pinned ECDSA signature over the signed bytes before committing the nonce, parsing the ephemeral EC key or decrypting the payload. Invalid signatures consume no replay-cache entries.
   - Only `query` payloads reach the inbound handler. The sender checks the reply against the requested DID, `contextId`, `traceId` and scope. A successful `ping_status` requires a `status` payload. Other scopes require `reply`. A matching `error` returns a generic failure and keeps the remote error text out of the tool result.
6. **SSRF & Prompt-Injection Containment**:
   - `PeerEndpointGuard` checks every resolved address of a pinned endpoint. It rejects reserved ports 8080 and 8081 on all interfaces and compares configured local listeners by normalized hostname and IPv4 or IPv6 address. Loopback, link-local metadata addresses and multicast are blocked in production.
   - `SocketPeerWireTransport` connects directly to the checked IP without redirects or another DNS lookup. HTTP is limited to private LAN, Tailscale CGNAT and IPv6 ULA addresses. Public endpoints require HTTPS with certificate verification against the original hostname. The app-wide `network_security_config.xml` continues to set `cleartextTrafficPermitted="false"`.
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
- The default policy blocks offline, roaming, cellular and metered networks. Android API 24–27 checks legacy roaming status only for cellular connections. API 28 and later use `NET_CAPABILITY_NOT_ROAMING`.
- The gate updates each peer's exponentially weighted moving averages (EWMA, α = 0.35) for throughput and RTT only after authentication and request correlation, including a matching signed `error`. Invalid or mismatched responses leave the estimates unchanged. TCP connect time estimates RTT. Throughput uses the read time of response bodies of at least 2 KiB. Both measurements exclude the wait for model generation. Transports without timing data skip sampling.
- When peer telemetry alone blocks a request, the next eligible request can probe the link after 10 seconds for high RTT or 15 seconds for low throughput. One probe per peer may run at a time. A verified, correlated timing sample replaces the old averages. Probes use the normal consent, device and current network checks.
- **Foreground UX & Hardware Protection**: Defers peer traffic (or responds `HTTP 503` with `Retry-After` on inbound queries) when unplugged battery `< 15%`, thermally throttled, actively generating a foreground user reply on the local NPU/GPU, or when MoE elastic paging `memoryPressureTier > 1`.

---

## 3. Signed Dynamic Endpoint Refresh (`PeerDiscoveryCoordinator`)

Because mobile Wi-Fi networks frequently reassign DHCP IPv4 addresses:
- Peers may advertise `_mobiinfer-a2a._tcp.` mDNS TXT hints (`did=did:mobi:...`, `proto=mobiinfer.a2a.v1`).
- The coordinator checks the peer’s pinned ECDSA signature, timestamp and nonce before applying a `SignedEndpointAnnouncement`. The trust store rechecks the peer’s `TRUSTED` state under its lock so revocation also blocks an update already in progress.

---

## 4. HTTP Wire Endpoints (`PeerA2aLocalServer`)

The listener defaults to port `8089` on `127.0.0.1`. Enabling LAN listening binds `0.0.0.0`. Ports `8080` and `8081` are reserved for the Chat and Image Local APIs.

- `GET /health` -> `200 OK` (`{"status":"ok","protocol":"mobiinfer.a2a.v1"}`)
- `GET /v1/mobi/identity` -> `200 OK` (public `AgentIdentityCard` JSON)
- `POST /v1/mobi/a2a` returns a sealed reply on success. The listener returns `403 Forbidden` for failed verification or a non-query payload, `413 Payload Too Large` for an oversized envelope and `503 Service Unavailable` with `Retry-After` when the device is busy or the handler times out.

The client and listener reject duplicate or non-decimal `Content-Length` values. The listener requires a length for POST and returns `400 Bad Request` for malformed framing. One monotonic deadline covers both headers and body (15 seconds by default). Sending a byte at a time cannot extend it. On expiry the server attempts `408 Request Timeout` and closes the connection. A full worker queue causes immediate connection closure.

The A2A handler has a separate 30-second timeout by default. The client allows 35 seconds for a response read. All endpoint attempts share the remaining tool turn budget. Implementations must cooperate with coroutine cancellation.

---

## 5. Agent Tool Integration (`ask_peer_agent`)

When a `peerAgentToolProvider` is supplied to `AgentToolsEngine`:
- `AgentToolsProtocol` registers the `ask_peer_agent` function schema (`peer_did`, `query`, optional `scope`). The prompt lists up to eight peers as `"Name" [did=did:mobi:…]`. Labels are sanitized, limited to 32 characters and included in the prompt cache key so a visible rename refreshes the prompt.
- Every `ask_peer_agent` invocation is classified as `MUTATING_OR_SENSITIVE` (`ToolConsentPrompter` user approval required per call), respects `ToolOrchestrator`'s `<= 3` rounds / `<= 3` calls / `45 s` turn budget, and surfaces bandwidth deferrals cleanly in tool diagnostics.
