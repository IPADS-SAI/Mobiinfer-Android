<div align="center">

<h1 align="center">
  <img src="Android-App/MobiInfer-Android/app/src/main/res/mipmap-xxxhdpi/ic_launcher.webp" width="64" height="64" alt="MobiInfer App icon" />
  MobiInfer · Android
</h1>


**Running a 35B-class MoE locally on a phone**

[![Release](https://img.shields.io/badge/release-v0.5.7-blue)](https://github.com/IPADS-SAI/Mobiinfer-Android/releases)
[![Platform](https://img.shields.io/badge/platform-Android%20%7C%20Snapdragon%20%26%20Universal-3DDC84)](#)
[![Backend](https://img.shields.io/badge/backend-Hexagon%20NPU%20%7C%20Vulkan%20GPU%20%7C%20CPU-blue)](#)
[![Base](https://img.shields.io/badge/built%20on-llama.cpp--omni-orange)](#)
[![License](https://img.shields.io/badge/license-Apache--2.0%20%2B%20commercial%20terms-lightgrey)](LICENSE)

[中文](README.md) | English

</div>

---

## News

- [2026.12.17] 🚀 Released **MobiInfer-Android v0.5.7**:
  - **Verified Qwen4-35B-A3B Hexagon NPU speedups (`O_DIRECT=1`)**:
    - **Snapdragon 8 Elite Gen 6 (16 GB, Hexagon v85)**: `Q2_K` (`W=192`) prefill up to **767.8 tok/s** (`pp4096`) / greedy spec **61.2 tok/s**; `Q3_K Compact` (`W=140`) prefill **606.0 tok/s** / interactive spec **58.1 tok/s** (greedy **54.2 tok/s**); `Q4_0` (`W=104`) prefill **417.7 tok/s** / interactive spec **43.3 tok/s** (greedy **39.0 tok/s**); 128K `Q8_0` KV `pp8192 = 626.2 tok/s` / `pp16384 = 570.6 tok/s`
    - **Snapdragon 8 Elite Gen 5 (16 GB, Hexagon v81)**: `Q2_K` (`W=192`) interactive spec **76.7 tok/s** / coding **58.3 tok/s** / `pp4096 = 509.3 tok/s`; `Q3_K Compact` (`W=128`) interactive spec **52.6 tok/s** / `pp4096 = 381.1 tok/s`; `Q4_0` (`W=96`) interactive spec **38.6 tok/s** / greedy spec **35.8 tok/s**; 128K `Q8_0` KV `pp8192 = 511.5 tok/s` (`9.0 GiB` free RAM)
  - **2.5 GiB Disk KV Snapshot & Multi-Turn Cache Reuse**: **3.5×–10.5×** faster long-context session restore plus **100% prefix cache reuse** across multi-turn `<think>`-stripped conversations
  - **Local API, Storage & Global UX Hardening**: fixed streaming crash when Thinking Mode is enabled on the Local API server and added a server-side Thinking Mode toggle; added retired-model (`Q4_K`) visibility/reclaim and generic orphaned model storage cleanup; added automatic system-language detection (ZH/EN), global multi-mirror OTA failover with concurrent fastest-mirror probing, and 1-tap Markdown conversation & redacted diagnostic report export
- [2026.12.16] 🚀 **Qwen4-35B-A3B Speed Breakthrough, Q4_0 Tier & Split-Screen UX**:
  - High-accuracy **Qwen4-35B-A3B Q2_K (`Fast-LES-Q4_0`) + universal re-aligned DFlash2 Q4_0 draft** reaches **65.1–71.2 tok/s** decode on everyday structured tasks and **570–597 tok/s** on 1K–10K long-context prefill (`+71%–95%`)
  - Unlocked **32K–128K** Sliced QSA ultra-long context (on-demand paged + native Q8_0 KV) and 0-spill HVX `Q2_K` / `Q3_K` / `Q4_0` kernels saturating LPDDR5X bandwidth
  - Published the **[Qwen4-35B-A3B Q4_0 Hexagon](https://www.modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q4_0)** tier (~32.8 GB) on ModelScope; enabled **Elastic Expert Cache by default**, added **zero-twitch native Markdown tables**, and sustained **45.4 tok/s** in 16 GB split-screen coexistence alongside Genshin Impact with **0% game jank**
- [2026.12.11] 🌍 **`main` branch (upcoming release) — Universal Android Backend & Qwen4 DFlash2 `m2v13` Upgrade**:
  - Added automatic **Vulkan Mobile GPU / ARM KleidiAI CPU fallback** (`Hexagon NPU → Vulkan GPU → ARM CPU`, Android 7.0+ `arm64-v8a`); non-Snapdragon phones automatically switch to un-tiled standard GGUF ModelScope repos (`Qwen4` / `Qwen3.5` / `Qwen3-VL-4B`), using file-backed `mmap` for large models that exceed physical-RAM thresholds to avoid full anonymous weight copies
  - Upgraded the default **Qwen4-35B-A3B (Q2_K)** DFlash2 draft to **`m2v13-selQ8-Q4_0`** (6.1K bilingual on-policy Q2_K corpus + `Q4_0` STE QAT joint 81/81 training): **+5.37 pp micro / +6.23 pp macro** acceptance and **+13.0%** multi-domain decode speedup over `m2v10` on vivo Snapdragon 8 Elite Gen 5 (up to **79.2%** acceptance on C++ coding), delivered as an in-place 284 MB draft update (packaged APK coming in the next release)
- [2026.12.10] 🚀 Released **MobiInfer-Android v0.4.9**: **Qwen4-35B-A3B (Q2_K)** becomes the default mainline model (**34.1 tok/s** decode, **253–509 tok/s** long-context prefill on Snapdragon 8 Elite Gen 5), adding **Elastic Expert Cache** and **Adaptive DMA Pacing**; Qwen3.5-35B-A3B (Q2_K imatrix) decode reaches **29.8 tok/s**
- [2026.12.04] 📦 Released **MobiInfer-Android v0.4.8**: Qwen4-35B-A3B inference on device plus DFlash2 speculative decoding
- [2026.12.04] 🔥 **Day-0 support for Qwen4-35B-A3B** with in-app downloads and local inference on the Hexagon NPU
- [2026.11.24] 📦 Released **MobiInfer-Android v0.4.7**: Qwen3.5-35B-A3B in three tiers, down to 15.1 GB
- [2026.11.23] 🚀 Released **MobiInfer-Android v0.4.6**: the Q2 tiled expert pack takes 35B-A3B decode to 31.1 tok/s
- [2026.11.11] 🚀 Released **MobiInfer-Android v0.4.5**: MiniCPM-V 4.7 decodes at 23.3 tok/s and runs alongside other apps
- [2026.11.02] 🎨 On-device text-to-image with **MOSS-Image**: 9B TE + fp16 5B DiT running on the Hexagon NPU

<details>
<summary>Earlier updates</summary>

- [2026.10.29] 🛠️ Released **MobiInfer-Android v0.3.1-alpha** with a revised Hexagon memory layout, load-timeout handling, a v73 skel, and better diagnostics for mapping failures.
- [2026.10.22] 🔥 **Day-0 support** for InternScience's latest **Sage-A1.5 35B-A3B**, with 41 expert layers streamed from an HTP-tiled bundle.
- [2026.10.19] 🛠️ Added support for Qwen3-30B-A3B / Qwen3.5-MoE-35B-A3B, with MoE experts using external slots and LES.
- [2026.10.17] 🚀 Released **MobiInfer-Android v0.1** with model management, one-tap downloads, and on-device NPU inference.

</details>

---

## Introduction

> **35B-A3B MoE on Snapdragon Hexagon NPU, plus automatic Vulkan Mobile GPU / ARM CPU fallback on Android 7.0+ (`arm64-v8a`) devices (upcoming release)**

MobiInfer-Android brings the complete **Qualcomm Hexagon NPU backend** together with automatic **Vulkan Mobile GPU** and **ARM KleidiAI CPU** fallback: on Snapdragon flagships it runs the full **on-device large-MoE** pipeline (external flash experts streamed into the NPU on demand, lookahead scheduling, **DFlash2 / DSpark speculative sampling**, and **elastic expert cache**); on non-Snapdragon Android 7.0+ (`arm64-v8a`) devices it automatically switches to un-tiled standard GGUF ModelScope repositories with Vulkan GPU or file-backed `mmap` CPU inference.

The repo provides the [Android APK](https://github.com/IPADS-SAI/Mobiinfer-Android/releases) and source (`Android-App/`); install it and run directly on the phone.

**Supported devices**


| SoC | Phone models |
|--|--|
| Snapdragon 8 Elite | OnePlus 13, Redmi K80 Pro, Xiaomi 15 / Xiaomi 15 Ultra, realme GT7 Pro, iQOO 13, Red Magic 11S Pro, HONOR Magic7 series, iQOO Neo10 Pro+ |
| Snapdragon 8 Gen 5 | OnePlus Ace 6T, iQOO Z11 Turbo, vivo S50 Pro mini, Redmi K100 Pro, realme GT8, Lenovo Legion Y70, STEPX Neo Pioneer Edition |
| Snapdragon 8 Elite Gen 5 | Xiaomi 17 series (including Pro / Pro Max / Ultra), OnePlus 15, realme GT8 Pro, Redmi K90 Pro Max, iQOO 15, HONOR Magic8 series, Samsung Galaxy S26 series, Red Magic gaming phones, vivo X300 series |
| Other Android phones (Dimensity / Exynos / Tensor, etc., Android 7.0+ `arm64-v8a`) | Automatic **Vulkan Mobile GPU → ARM CPU** fallback on `main` using standard un-tiled GGUF repos (defaults to Qwen3-VL-4B, also supports standard Qwen4 / Qwen3.5 35B-A3B) |

---

## Highlights

- 🚀 **3-tier heterogeneous backend dispatch**
  Automatic **Hexagon NPU (HTP HVX/HMX) → Vulkan Mobile GPU → ARM KleidiAI CPU** probing and fallback, with Flash-Attention, Gated Delta Net, DMA queues, and multi-device split

- 🧠 **On-device large-MoE expert offload**
  Expert weights in external flash, streamed into the HTP on demand

- ⚡ **LES (Lookahead Expert Scheduling)**
  Cross-layer prediction prefetches the next layer's experts; hits compute first, misses load in parallel

- 🎯 **DFlash2 / DSpark speculative sampling**
  Block-parallel DFlash / DFlash2 drafts and semi-autoregressive DSpark, quantized on-device and coordinated with expert scheduling

- 🔄 **Elastic Expert Cache & Anti-Jank**
  Per-layer independent slab arenas shrink and regrow dynamically under Android memory pressure (reclaiming GBs in ~10 ms), paired with adaptive DMA pacing for smooth UI frame rates

- 📦 **Expert packing toolchain**
  Packs expert weights and emits the HTP tiled layout.

- 💾 **Weight access optimization**
  Layer-wise mixed-precision quantization + contiguous expert repacking to reduce scattered flash reads.

---

## Supported models

| Model | Scale | Weight size | Notes |
|---|---|---|---|
| **[Qwen4-35B-A3B](https://www.modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q2k)** ([Q3_K Compact](https://www.modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q3k-compact) / [Q4_0](https://www.modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q4_0) / [Standard GGUF](https://www.modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-q2k)) | 35B total / 3B active | ~25.0G / ~28.4G / ~32.8G (std ~23.8G) | Default Snapdragon mainline model, Q2_K (default `Fast-LES-Q4_0`) / Q3_K Compact / Q4_0, 40 tiled expert layers + universal re-aligned DFlash2 Q4_0 draft + LES, up to 128K context; auto-switches to Q2_K standard GGUF off-Snapdragon |
| **[Qwen3.5-35B-A3B](https://www.modelscope.cn/models/fengerhu1/Qwen3.5-35B-A3B-gguf-hexagon-q2k)** ([Standard GGUF](https://www.modelscope.cn/models/fengerhu1/Qwen3.5-35B-A3B-gguf-q2k)) | 35B total / 3B active | ~14.9G / ~20.2G / ~24.9G (std ~13.2G) | Vision + text, Q2_K / Q3_K_M / Q4_K_M (imatrix), LES + DSpark (Q4_0); auto-switches to standard GGUF off-Snapdragon |
| **[MiniCPM-V 4.7 35B-A3B](https://www.modelscope.cn/models/fengerhu1/MiniCPM-V-4.7-35B-A3B-gguf-hexagon)** | 35B total / 3B active | ~12.1G / ~19.3G | Multimodal (vision + text), Q2_K (text) / Q3, LES + DSpark |
| **[Qwen3-30B-A3B](https://www.modelscope.cn/models/fengerhu1/Qwen3-30B-A3B-gguf-hexagon)** | 30B total / 3B active | ~20.3G | Text, LES + external experts |
| **[Sage-A1.5 35B-A3B](https://www.modelscope.cn/models/fengerhu1/Sage-A1.5-gguf-hexagon)** | 35B total / 3B active | ~24.9G | Vision + text (agentic), LES + DSpark (Q4_0) |
| **[Qwen3 series](https://www.modelscope.cn/models/Qwen/Qwen3-4B-GGUF)** | 0.6 / 1.7 / 4 B | 0.64 / 1.83 / 2.5 G | `qwen3`, text |
| **[Qwen3-VL series](https://www.modelscope.cn/models/Qwen/Qwen3-VL-4B-Instruct-GGUF)** | 2 / 4 B | ~1.9 / 3.3 G | `qwen3vl`, vision + text |
| DFlash / DFlash2 / DSpark series | — | ~0.23–0.43 G | Speculative sampling (`dflash` / `dflash2` / `dspark`) |
| **[MOSS-Image FP16 / Q4](https://www.modelscope.cn/models/fengerhu1/moss-image-hexagon)** | 5B DiT + 9B TE | ~3.6–9.6 G | text-to-image, fp16 / Q4_K_M, shares the text encoder with chat |

Architecture coverage includes `qwen4`, `qwen35moe`, `qwen3`/`qwen3moe`/`qwen3next`, `qwen3vl`/`qwen3vlmoe`, `dflash`, `minicpm` families, and other common architectures within llama.cpp.

---

## Performance

> 📱 **Snapdragon 8 Elite Gen 6 (Hexagon v85)** · **Snapdragon 8 Elite Gen 5 (Hexagon v81)** · **Snapdragon 8 Elite (Hexagon v79)** (all Qwen4 numbers verified with `O_DIRECT=1`, 0 SSR).

| Model | Configuration | SoC | Workload / Context | Prefill (token/s) | Decode (token/s) |
|---|---|---|---|---:|---:|
| **Qwen4-35B-A3B** | Q2_K (`Fast-LES-Q4_0` + DFlash2 Q4_0, `W=192`) | 8 Elite Gen 6 (NPU) | `pp4096` / greedy spec | **767.8** | **61.2** |
| **Qwen4-35B-A3B** | Q3_K Compact + DFlash2 Q4_0 (`W=140`) | 8 Elite Gen 6 (NPU) | Interactive / greedy spec | **606.0** | **58.1** / 54.2 |
| **Qwen4-35B-A3B** | Q4_0 + DFlash2 Q4_0 (`W=104`) | 8 Elite Gen 6 (NPU) | Interactive / greedy spec | **417.7** | **43.3** / 39.0 |
| **Qwen4-35B-A3B** | Q2_K (128K `Q8_0` KV) | 8 Elite Gen 6 (NPU) | `pp8192` / `pp16384` | **626.2** / **570.6** | — |
| **Qwen4-35B-A3B** | Q2_K (`Fast-LES-Q4_0` + DFlash2 Q4_0, `W=192`) | 8 Elite Gen 5 (NPU) | Interactive / coding spec | **509.3** | **76.7** / 58.3 |
| **Qwen4-35B-A3B** | Q3_K Compact + DFlash2 Q4_0 (`W=128`) | 8 Elite Gen 5 (NPU) | `pp4096` / interactive spec | **381.1** | **52.6** |
| **Qwen4-35B-A3B** | Q4_0 + DFlash2 Q4_0 (`W=96`) | 8 Elite Gen 5 (NPU) | Interactive / greedy spec | — | **38.6** / 35.8 |
| **Qwen4-35B-A3B** | Q2_K (128K `Q8_0` KV, 9.0 GiB free RAM) | 8 Elite Gen 5 (NPU) | `pp8192` | **511.5** | — |
| **Qwen4-35B-A3B** | Q2_K, 4 GB low-RAM tier (lossless slimming) | 8 Elite Gen 5 (NPU) | 4 GB budget | — | **24.3** |
| **Qwen4-35B-A3B** | Q2_K, 16 GB Genshin Impact split-screen (Elastic Cache + DMA pacing) | 8 Elite Gen 5 (NPU) | Coexistence (0% game jank) | — | **45.4** |
| **Qwen3.5-35B-A3B** | Q2_K tiled (imatrix), LES + DFlash | 8 Elite Gen 5 (NPU) | General inference | — | **29.8** |
| **Qwen3.5-35B-A3B** | Q2_K standard GGUF (12.3 GiB, file-backed `mmap` fallback) | 16 GB phone (CPU) | General inference | 3.9 | **0.68–1.51** |
| MiniCPM-V 4.7 35B-A3B | Q2_K tiled, LES + DSpark | 8 Elite Gen 5 (NPU) | 41 tok | 24.57 | **31.1–31.2** |
| MiniCPM-V 4.7 35B-A3B | Q3 tiled, LES + DSpark | 8 Elite (NPU) | 41 tok | 22.02 | 17.98 |
| Qwen3-VL-4B-Instruct | Q4_K_M (Hexagon NPU / Vulkan GPU / ARM CPU) | 8 Elite Gen 5 | General inference | 355.3 / — / 42.9 | **22.57** / **19.4–22.4** / **8.41** |
| Qwen3-VL-4B-Instruct | Q4_K_M | 8 Elite (NPU) | 512 tok | 1013.74 | 18.13 |

> Notes: Zero-spill HVX kernels combined with 2.5 GiB disk KV snapshots (**3.5×–10.5×** faster restore) and **100% prefix cache reuse** after multi-turn `<think>` stripping significantly accelerate long-document and multi-turn chat; Qwen4 Elastic Expert Cache reclaims **1.85–5.60 GiB** in ~**10 ms** under OS memory pressure with 100% bit-exact output; 16 GB split-screen coexistence alongside Genshin Impact sustains **45.4 tok/s** with **0% game jank**.

---

## Text-to-image performance

> 📱 Snapdragon 8 Elite (Hexagon HTP), MOSS-Image FP16. End-to-end, including prompt encoding and the VAE decode.

| Resolution | Steps | End to end | Per step | Unit efficiency |
|---|---|---:|---:|---:|
| 256 × 256 | 4 | **10 s** | 2.5 s | 38.1 s/(Mpx·step) |
| 768 × 1024 | 8 | **100.1 s** | 12.5 s | **15.9 s/(Mpx·step)** |

---

## Quick Start

Three steps: **install the app → download the model → run.** The app ships with optimal Hexagon NPU defaults (auto-sized expert window per device RAM + DFlash2 / DSpark speculative decoding + **Elastic Expert Cache enabled by default**) — no extra setup. You can also adjust memory budget, context length (up to 128K), and **Adaptive DMA Pacing** in Settings.

### 1. Install the app

Download the latest Android APK from [Releases](https://github.com/IPADS-SAI/Mobiinfer-Android/releases) and install it. On first install, allow installation from this source (Settings → Apps → Install unknown apps).

```bash
adb install -r MobiInfer-Android-<version>.apk
```

### 2. Download the model weights (~24.8 GB)

Open the app → **Model Manager** → select the default **Qwen4-35B-A3B (Q2_K, NPU)** → **Download**. The app pulls the full bundle (main model + DFlash2 Q4_0 draft + 40-layer tiled experts, ~**24.8 GB**) from ModelScope and verifies every file against `SHA256SUMS`. Use Wi‑Fi and keep ~25 GB free (for vision/multimodal or a smaller footprint, you can also pick **Qwen3.5-35B-A3B** or **MiniCPM-V 4.7**).

### 3. Run

Once the download completes, select the model in **Model Manager** and start chatting — text or image.

---

## Key flags

| Flag | Purpose |
|---|---|
| `--moe-experts PATH` | Expert directory/manifest path (MoE with expert-major routing) |
| `--moe-slot-bank N` | Number of resident routed-expert slots per layer |
| `--moe-k-prefill N` | top-k for the prompt eval stage |
| `--moe-k-decode N` / `--moe-k-decode-cycle 8,4` | top-k for the generation stage (cyclable) |
| `--device HTP0,...` | Select Hexagon devices/sessions (Hexagon is equivalent to GPU under `-ngl` semantics) |
| `--split-mode layer\|tensor` | Cross-session layer split / cross-physical-core tensor split |
| `-ngl N` / `--load-mode` | Number of layers to offload / load mode (`auto`/`none`/`mmap`/`mlock`/`dio`) |
| `speculative.type = dspark` | Enable DSpark speculative sampling |

Hexagon environment variables (`GGML_HEXAGON_DEVICES` / `GGML_HEXAGON_POWER_MODE` / `GGML_HEXAGON_PROFILE` / `GGML_HEXAGON_OPFILTER`, etc.) are documented in the Snapdragon backend docs.

---

## Layout

```
Android-App/               Android app source
ggml/src/ggml-hexagon/     Hexagon backend host side (scheduling, multi-device, DMA) + htp/ (DSP-side HVX/HMX kernels)
src/llama-moe-slot.*       MoE expert slot runtime: prefetch, scheduling, I/O thread pool, diagnostic counters
src/llama-moe-experts.*    External expert manifest and loading
src/models/qwen35moe.cpp   Qwen3.5/3.6 MoE (incl. MiniCPM-V 4.7 35B-A3B)
src/models/dflash.cpp      DFlash / DSpark draft model
common/speculative.cpp     Speculative sampling (DSpark adaptation)
tools/moe/                 Expert extract / strip / pack tools
docs/backend/snapdragon/   Snapdragon build, run, multi-device docs
docs/les/                  LES lookahead expert scheduling docs (CN/EN)
```

---

## Credits & License

- [llama.cpp](https://github.com/ggml-org/llama.cpp) and [llama.cpp-omni](https://github.com/OpenBMB/llama.cpp-omni)
- [MiniCPM-V-Apps](https://github.com/OpenBMB/MiniCPM-V-Apps) — Android app upstream
- [Qualcomm Snapdragon Toolchain](https://github.com/snapdragon-toolchain)
- MiniCPM-V model family

Licensed under the Apache License 2.0 with additional terms for commercial use:
commercial use requires a separate commercial cooperation agreement with the
copyright holder — contact fengerhu1@sjtu.edu.cn. See [LICENSE](LICENSE).
Third-party components (llama.cpp and others) remain under their own licenses —
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
