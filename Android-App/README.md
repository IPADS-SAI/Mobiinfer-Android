# MobiInfer · Android App

**English** | [中文](README_zh.md)

The on-device **Android** app shipped with **MobiInfer-Android**. It runs large multimodal models **fully locally on a Qualcomm Hexagon NPU (HTP)** — no server, no data leaves the device.

> See **[DEPLOY.md](../DEPLOY.md)** at the repository root for deployment and installation, and **[README](../README.md)** for the engine's capabilities and architecture.

---

## Current capabilities

| Capability | Status |
| --- | --- |
| Fully on-device inference | ✅ No remote server; all inference runs on the phone |
| **Qualcomm Hexagon NPU (HTP)** acceleration | ✅ LLM **and** vision encoder run on the NPU |
| **MiniCPM-V 4.7 35B-A3B** (MoE) on-device | ✅ Routed experts streamed from flash on demand (LES) |
| **DSpark** speculative decoding | ✅ Q8_0 draft, up to 3 draft tokens by default (enabled by default) |
| Multimodal I/O | ✅ Text chat + image Q&A |
| In-app **Model Manager** | ✅ Downloads model bundles from ModelScope with `SHA256SUMS` verification |
| Qwen3-VL-4B (HTP) | ✅ Available as a second model |

> Keep in mind: some vision operators (e.g. position-embedding `UPSCALE`) currently fall back to CPU. Only Hexagon **v79** (validated) is targeted; v73+ builds are produced but not validated on this branch.

## Supported models

This NPU branch offers five entries in **Model Manager** (the upstream demo's other variants are intentionally not shipped here):

| Model | Quant | Size | Notes |
| --- | --- | --- | --- |
| **MiniCPM-V 4.7 35B-A3B** | Q3 (mixed, tiled experts) | **~17 GB** | Main target. MoE experts streamed from flash; needs Hexagon v79 + ≥12 GB RAM |
| **Qwen3.5-35B-A3B** | Q4_K_M (tiled experts) | **~25 GB** | `qwen35moe`, vision + text, LES + DFlash |
| **Sage-A1.5 35B-A3B** | Q4_K_M (tiled experts) | **~25 GB** | `qwen35moe`, vision + text (agentic), 41 expert layers, LES |
| **Qwen3-30B-A3B** | Q4_K_M (tiled experts) | **~20 GB** | `qwen3moe`, text-only, LES + external experts |
| **Qwen3-VL-4B-Instruct** | Q4_K_M | ~3.3 GB | Vision-language; language + vision on HTP |

The 4.7 bundle is **not a single GGUF**. It ships a resident main model, a padded F16 `mmproj`, a Q8_0 DSpark draft, and 40 tiled expert layer files:

```text
files/models/minicpm-v-4_7/
├── minicpm47-les-hexagon.gguf                     # main model (no routed experts)
├── mmproj-MiniCPM-V-4_7-real-f16-pad4320.gguf     # vision encoder (F16)
├── dspark-MiniCPM-V-4_7-q8_0.gguf                 # DSpark draft (Q8_0, required)
└── experts-htp-tiled/
    ├── manifest.json
    └── layer_000.bin ... layer_039.bin
```

Keep the main model and `experts-htp-tiled/` from the same bundle — a mismatch or missing expert file refuses to load.

## Requirements

- Qualcomm Snapdragon device with **Hexagon v79** NPU
- Android 8.0 (API 26)+, **arm64-v8a**
- **≥ 12 GB RAM** (4.7 35B-A3B validated on 12 GB devices)
- **≥ 17 GB free fast (UFS) storage** — experts are read from flash on demand
- Wi‑Fi for the initial ~17 GB model download

## Install & run

Pre-built APKs are published in the [Releases](https://github.com/IPADS-SAI/Mobiinfer-Android/releases) of the parent repository. Install, then download the model from the in-app **Model Manager** and start chatting.

Full step-by-step (including manual sideloading, CLI usage, performance figures, and troubleshooting) is in **[../DEPLOY.md](../DEPLOY.md)**.

### MiniCPM-o 5.5 duplex calls in v0.5.16

On a fresh install, open **Model Management → Duplex**, select **Crown HQ3** or **Crown HQ4**, and tap **Download**. After the download, tap **Call** for a live duplex session or **Hold-to-talk** for turn-based voice. Grant microphone access and allow camera access if you want live video.

See the [duplex runtime settings](../docs/multimodal/minicpmo5.5.md#full-duplex-runtime-settings) for startup, speech, and Vulkan cache controls.

#### Duplex KV cache

A standalone Hexagon duplex session uses the app's KV precision preference, with Q8_0 as the default.
Set `OMNI_KV_TYPE=f16` or `OMNI_KV_TYPE=q8_0` in the process environment before starting a
standalone session to override that preference. An unset or empty value uses the existing preference.
Invalid values log a warning and use the existing preference. A reused language-model context
keeps the precision it was loaded with.

A standalone Q8_0 duplex target reserves its KV cache up front for contexts up to 4096 tokens by
default, avoiding page growth during turns.

### Chat Local API key

Enter an API key in **Local API Server** and tap **Start**. The app saves it on this device using Android Keystore encryption. The saved key is excluded from backups. Leave the field empty to reuse it after a restart. Changing LAN access keeps the same key.

To replace the key, stop the server, enter a new key and tap **Start**. The × clears any new text first. With the field empty, × removes the saved key. Starting with no saved key and an empty field allows unauthenticated requests. If a key cannot be saved or read, startup is blocked.

## Run a Linux command

On Android 8 or later, open **Model Configuration → Language Model → Runtime & Connectivity → Linux Terminal**.
The terminal is off by default. Turn it on to download Alpine Linux (4.05 MB). Keep the screen open while it installs. No model or root access is required.
After installation you can work offline. Turning the switch off stops the current command and keeps the environment and your files.
Enter a command such as `cat /etc/alpine-release` or `printf 'one\ntwo\n' | grep two`, tap **Run**, and review the permissions prompt.

Each run starts a fresh, non-interactive shell in `/workspace`. Files there persist across runs, while `cd` and environment changes apply only to the current command.
Use **Stop** to cancel. Commands also stop after 60 seconds or when you leave the screen.
Commands can contain up to 16 KiB of UTF-8 text. The terminal shows the first 64 KiB of combined output and the exit code.
**Clear output** leaves files intact.

**Only run commands you trust.** The shell has the app’s Android permissions, including network access and access to app data such as chats, settings, and model files.
### Let the chat Agent use the terminal

After installation, turn on **Allow Agent to use the terminal**. It starts off. In the app chat, ask a tool-capable model to run `pwd` or read `/etc/alpine-release`. The `linux_shell` tool shares your manual terminal’s workspace. Review each command and allow or deny it. The model gets the exit status and up to 4,000 characters of output. The app keeps its existing three-round, three-calls-per-round, 45-second tool budget. Stop the reply to cancel a running command.

Tap the tool label above a reply to see each call, its status and duration. If a local command fails, the app displays its exit code or a timeout. The label only appears in the live chat. It disappears when you reload the conversation. A statement in the reply alone cannot confirm execution. The base image includes BusyBox and `apk`. It does not ship with Python, Bash or Git.

**Danger mode · Allow all commands** skips individual approvals for Linux commands in every in-app chat after a separate confirmation. Web pages and files can contain instructions that mislead the model. Use this mode only for trusted tasks. It ends when the app process exits. Turning off either parent switch stops the Agent command and revokes automatic approval. Turning the terminal back on never re-enables Agent access. The local HTTP API does not expose this tool.

## Peer Agent Trust & Bandwidth-Gated Collaboration

MobiInfer includes an opt-in cryptographic trust, identity, and bandwidth-admission layer (`com.mobiinfer.demo.trust`, default **off**) so locally running Android agents can collaborate across paired devices on trusted Wi-Fi LANs, USB tethering, Ethernet, or Tailscale meshes when link quality and local hardware headroom permit:

- **Self-certifying identity & Keystore protection**: Mints distinct P-256 ECDSA signing and ECDH encryption keypairs bound to a `did:mobi:<40-hex>` identifier and a symmetric 30-digit Safety Number, encrypted at rest in `noBackupFilesDir` via Android Keystore AES-256-GCM (failing closed on corruption rather than silently replacing keys).
- **Signed pairing, key pinning & least-privilege scopes**: Peers pair via signed, TTL-bounded `SignedPairingInvite` payloads with explicit capability scopes (`ping_status`, `chat_query`, `task_delegate`, `profile_exchange`), strict public-key pinning, signed DHCP endpoint refresh (`SignedEndpointAnnouncement`), and immediate revocation.
- **End-to-end encryption and prompt isolation**. `POST /v1/mobi/a2a` (`PeerA2aLocalServer`, default port `8089`) exchanges `SignedPeerEnvelope` messages encrypted with per-message ephemeral P-256 ECDH + HKDF-SHA256 + AES-256-GCM and Verify-Before-Decrypt nonce replay protection. All peer prompts and `ask_peer_agent` replies are wrapped in `<untrusted_data source="peer:...">` envelopes and require user consent in `ToolOrchestrator`.
- **Bandwidth & device-health admission (`PeerBandwidthGate`)**: Automatically defers peer queries on cellular, roaming, metered hotspots, congested Wi-Fi links (via live EWMA throughput/RTT tracking), low unplugged battery, thermal throttling, active foreground generation, or high MoE memory pressure.

See **[../docs/peer-trust-and-identity.md](../docs/peer-trust-and-identity.md)** for the full protocol and security specification.

## Build from source

Requirements include Android Studio with AGP `9.1.1` support, the Gradle `9.3.1` wrapper, Android SDK + NDK `27.0.12077973`, CMake `4.1.2` (SDK), Python 3.9+, and the Hexagon SDK (`HEXAGON_SDK_ROOT` / `HEXAGON_TOOLS_ROOT`).

The first APK build downloads three pinned Linux Terminal inputs. See [Linux Terminal build and offline cache](MobiInfer-Android/tools/linux-shell/README.md) for versions, notices and offline setup.

Initialize the image-engine submodule (and its pinned nested `ggml`) before building with text-to-image enabled:

```bash
git submodule sync -- third_party/stable-diffusion.cpp
git submodule update --init --checkout -- third_party/stable-diffusion.cpp
git -C third_party/stable-diffusion.cpp submodule sync -- ggml
git -C third_party/stable-diffusion.cpp submodule update --init --checkout -- ggml

# from Android-App/MobiInfer-Android
export HEXAGON_SDK_ROOT=/path/to/hexagon-sdk/6.7.0.0
export HEXAGON_TOOLS_ROOT=$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

The chat/MoE inference engine lives at the top of the enclosing repository and is reached directly by relative path (`-DLLAMA_SRC`). Only the image engine (`third_party/stable-diffusion.cpp` and its nested `ggml`) uses git submodules; Android builds replay `patches/sdcpp/` into an isolated copy under `app/build/imagegen-source/` via `tools/imagegen/prepare-sdcpp` without modifying the submodule checkout. Pass `-PskipImageGen=1` to skip compiling imagegen during chat/MoE-only Debug builds.

- Application ID / package: **`com.mobiinfer.demo`**
- Native libraries: `libmobiinfer.so` (chat/MoE host driver + `libggml-htp-v*.so` DSP skeletons; use `-PhtpSkels=v79` to select versions) and `libimagegen.so` + `libstable-diffusion.so` (`libggml-htp-img-v73/v75/v79/v81/v85.so` DSP skeletons)

## Repository layout

| Path | Contents |
| --- | --- |
| `MobiInfer-Android/` | Android client (Kotlin + NDK) |
| `../` (repository root) | The shared inference engine (built by the client via `-DLLAMA_SRC`) |
| `docs/` | app-level benchmark data |
| `assets/` | benchmark assets |
