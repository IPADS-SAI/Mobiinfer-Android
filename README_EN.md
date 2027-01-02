<div align="center">

<h1 align="center">
  <img src="Android-App/MobiInfer-Android/app/src/main/res/mipmap-xxxhdpi/ic_launcher.webp" width="64" height="64" alt="MobiInfer App icon" />
  MobiInfer · Android
</h1>

<a href="https://trendshift.io/repositories/314691?utm_source=repository-badge&amp;utm_medium=badge&amp;utm_campaign=badge-repository-314691" target="_blank" rel="noopener noreferrer"><img src="https://trendshift.io/api/badge/repositories/314691" alt="IPADS-SAI/Mobiinfer-Android | Trendshift" width="250" height="55"/></a>

**Running a 35B-class MoE locally on a phone**

[![Release](https://img.shields.io/badge/release-v0.5.13-blue)](https://github.com/IPADS-SAI/Mobiinfer-Android/releases)
[![Platform](https://img.shields.io/badge/platform-Android%20%7C%20Snapdragon%20%26%20Universal-3DDC84)](#)
[![Backend](https://img.shields.io/badge/backend-Hexagon%20NPU%20%7C%20Vulkan%20GPU%20%7C%20CPU-blue)](#)
[![Base](https://img.shields.io/badge/built%20on-llama.cpp--omni-orange)](#)
[![License](https://img.shields.io/badge/license-Apache--2.0%20%2B%20commercial%20terms-lightgrey)](LICENSE)

[中文](README.md) | English

</div>

---

## News

- [2026.12.30] 🔥 Released **MobiInfer-Android v0.5.15**: **Day-0 support for MiniCPM-o 5.5 on-device full-duplex voice/video & screen-share**.
- [2026.12.27] 🚀 Released **MobiInfer-Android v0.5.13**: Launched 5 NPU-optimized **H-Quant** Qwen4 tiers with **DFlashSpine** speculative decoding, plus comprehensive memory reclamation and stability improvements.
- [2026.12.25] 🚀 Released **MobiInfer-Android v0.5.12**: Foldable/tablet layouts, vision prewarm & HD OCR presets, **Krea 2** image generation & standalone ImageGen API, runtime FastRPC Hexagon HTP probing, NPU-native `IQ{2,3,5}_NL_G16` quants (`IQ4_NL` at `Q4_0` parity), and stability hardening.
- [2026.12.20] 🔥 Released **MobiInfer-Android v0.5.9**: Added **Uncensored** mode and **MiniCPM5-15B-A2.5B**, reaching **100+ tok/s** decode on Snapdragon 8 Elite Gen 5.
- [2026.12.17] 🚀 Released **MobiInfer-Android v0.5.7**: Snapdragon 8 Elite Gen 6 `Q2_K` long-context prefill up to **767.8 tok/s**; Snapdragon 8 Elite Gen 5 decode up to **76.7** (`Q2_K`), **52.6** (`Q3_K`), and **38.6 tok/s** (`Q4_0`).

<details>
<summary>More releases & earlier milestones (v0.5.11 / v0.4.x & earlier)</summary>

- [2026.12.23] 🚀 Released **MobiInfer-Android v0.5.11**: Major long-context speedup (Hexagon FA/QSA/GDN fusions, lossless SWA, adaptive speculative decoding, auto Q8_0 KV) and long-context/multimodal restore fixes.
- [2026.12.21] 🚀 Released **MobiInfer-Android v0.5.10**: Add mobile multimodal LLM API, crash log upload, and HTP fallback protection; fix output truncation bug.
- [2026.12.16] 🚀 **Major Qwen4-35B-A3B speedup**: **`Q2_K` decode reaches up to 60+ tok/s, and 1K–10K long-context prefill reaches 500+ tok/s**
- [2026.12.11] 🌍 Universal Android backend support and Qwen4 DFlash2 draft upgrade
- [2026.12.10] 🚀 Released **MobiInfer-Android v0.4.9**: Qwen4-35B-A3B (Q2_K) becomes the default mainline model, reaching 34.1 tok/s decode and 253–509 tok/s long-context prefill on Snapdragon 8 Elite Gen 5; adds **Elastic Expert Cache** and **Adaptive DMA Pacing**; Qwen3.5-35B-A3B (Q2_K imatrix) decode improves to **29.8 tok/s**
- [2026.12.04] 🔥 **Day-0 support for Qwen4-35B-A3B** with in-app model downloads and local Hexagon NPU inference.
- [2026.11.24] 📦 Released **MobiInfer-Android v0.4.7**: Qwen3.5-35B-A3B available in three quantization tiers, starting at 15.1 GB
- [2026.11.23] 🚀 Released **MobiInfer-Android v0.4.6**: Q2 tiled expert bundles push 35B-A3B decode to 31.1 tok/s
- [2026.11.11] 🚀 Released **MobiInfer-Android v0.4.5**: MiniCPM-V 4.7 decodes at 23.3 tok/s and runs alongside other apps
- [2026.11.02] 🎨 On-device text-to-image with **MOSS-Image**: 9B TE + fp16 5B DiT running on the Hexagon NPU
- [2026.10.29] 🛠️ Released **MobiInfer-Android v0.3.1-alpha** with a revised Hexagon memory layout, load-timeout handling, a v73 skel, and better diagnostics for mapping failures.
- [2026.10.22] 🔥 **Day-0 support** for InternScience's latest **Sage-A1.5 35B-A3B**, with 41 expert layers streamed from an HTP-tiled bundle.
- [2026.10.19] 🛠️ Added support for Qwen3-30B-A3B / Qwen3.5-MoE-35B-A3B, with MoE experts using external slots and LES.
- [2026.10.17] 🚀 Released **MobiInfer-Android v0.1** with model management, one-tap downloads, and on-device NPU inference.

</details>

---

## Introduction

> Run 35B-A3B class MoE models locally on a Snapdragon phone's Hexagon NPU.

MobiInfer-Android brings a complete **Qualcomm Hexagon NPU backend**, enabling the full **on-device large-MoE** pipeline on Snapdragon phones (lookahead expert prefetch scheduling, DFlash2 / DSpark speculative sampling, and **Elastic Expert Cache**).

The repository provides both the [Android APK](https://github.com/IPADS-SAI/Mobiinfer-Android/releases) and source code (`Android-App/`); install it and run directly on your phone.

**Supported devices**

- **Snapdragon Hexagon NPU** supports Snapdragon 8 Elite, 8 Elite Gen 5 and 8 Elite Gen 6. The NPU benchmarks below apply to the listed devices.
- **MediaTek Dimensity (experimental)** uses standard GGUF weights. When the app detects MediaTek, it skips the Hexagon probe and selects Vulkan or CPU based on the device and model. The app does not integrate NeuroPilot. Performance and stability on MT6991 remain unverified.

<table align="center">
  <tr>
    <td align="center" valign="top">
      <video src="https://github.com/user-attachments/assets/a480de5e-ef97-4c89-9f45-7c6cbf2c29e1" width="180" controls muted loop playsinline></video>
    </td>
    <td align="center" valign="top">
      <video src="https://github.com/user-attachments/assets/03cb02a2-f94d-418e-ae91-20e0b6da3f31" width="180" controls muted loop playsinline></video>
    </td>
  <td align="center" valign="top">
      <video src="https://github.com/user-attachments/assets/da4f4f45-72dd-4cc4-a52f-5d443cd8384f" width="180" controls muted loop playsinline></video>
    </td>
  </tr>
</table>

<table align="center">
  <tr>
    <td align="center" valign="top">
        <video src="https://github.com/user-attachments/assets/da65ec01-2c91-4e8c-ab42-48664abcd0fa" width="180" controls muted loop playsinline></video>
    </td>
  </tr>
</table>

<table align="center">
  <tr>
    <td width="280" align="center">
      <a href="https://github.com/user-attachments/assets/04808bb8-9cc6-42f6-bc0f-78fcf0fc454e"><img src="https://github.com/user-attachments/assets/04808bb8-9cc6-42f6-bc0f-78fcf0fc454e" width="100%" alt="In-app text-to-image" /></a>
    </td>
    <td width="280" align="center">
      <a href="https://github.com/user-attachments/assets/da987639-8818-4434-8b31-c8fbf861dcaa"><img src="https://github.com/user-attachments/assets/da987639-8818-4434-8b31-c8fbf861dcaa" width="100%" alt="Poster generated by MOSS-Image" /></a>
    </td>
  </tr>
</table>

---

## Highlights

- 🧠 **On-device large-MoE expert offload**
  Expert weights reside in external flash and stream into the HTP on demand

- ⚡ **Lookahead expert prefetch scheduling**
  Cross-layer prediction prefetches the next layer's experts; hits compute first while misses load in parallel

- 🎯 **DFlash2 / DSpark speculative sampling**
  Block-parallel DFlash / DFlash2 drafts and semi-autoregressive DSpark, quantized on-device and coordinated with expert scheduling

- 🔄 **Elastic Expert Cache & anti-jank**
  Per-layer independent slab expert pools shrink and regrow dynamically under Android memory pressure (reclaiming GBs in ~10 ms), paired with adaptive DMA pacing for smooth UI frame rates

- 📦 **Expert packing toolchain**
  Packs expert weights and emits the HTP tiled layout.

- 💾 **Weight access optimization**
  Layer-wise mixed-precision quantization + contiguous expert repacking to reduce scattered flash reads.

---

## Supported models

| Model | Scale | Weight size | Notes |
|---|---|---|---|
| **Qwen4-35B-A3B** ([Q2_K](https://www.modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q2k) / [Q3_K Compact](https://www.modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q3k-compact) / [Q4_0](https://www.modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q4_0)) | 35B total / 3B active | ~25.0G / ~28.4G / ~32.8G | Default mainline model, supports 1M context, DFlash2 |
| **Qwen3.5-35B-A3B** ([Q2_K](https://www.modelscope.cn/models/fengerhu1/Qwen3.5-35B-A3B-gguf-hexagon-q2k) / [Q3_K_M](https://www.modelscope.cn/models/fengerhu1/Qwen3.5-35B-A3B-gguf-hexagon-q3km) / [Q4_K_M](https://www.modelscope.cn/models/fengerhu1/Qwen3.5-35B-A3B-gguf-hexagon)) | 35B total / 3B active | ~14.9 GB / ~20.2 GB / ~24.9 GB | Vision + text, LES + DSpark (Q4_0) |
| **[Qwen3-30B-A3B](https://www.modelscope.cn/models/fengerhu1/Qwen3-30B-A3B-gguf-hexagon)** | 30B total / 3B active | ~20.3G | Text, LES + external experts |
| **[Sage-A1.5 35B-A3B](https://www.modelscope.cn/models/fengerhu1/Sage-A1.5-gguf-hexagon)** | 35B total / 3B active | ~24.9G | Vision + text (agentic), LES + DSpark (Q4_0) |
| **[Qwen3 series](https://www.modelscope.cn/models/Qwen/Qwen3-4B-GGUF)** | 0.6 / 1.7 / 4 B | 0.64 / 1.83 / 2.5 G | `qwen3`, text |
| **[Qwen3-VL series](https://www.modelscope.cn/models/Qwen/Qwen3-VL-4B-Instruct-GGUF)** | 2 / 4 B | ~1.9 / 3.3 G | `qwen3vl`, vision + text |
| DFlash / DFlash2 / DSpark series | — | ~0.23–0.43 G | Speculative sampling (`dflash` / `dflash2` / `dspark`) |
| **[MOSS-Image FP16 / Q4](https://www.modelscope.cn/models/fengerhu1/moss-image-hexagon)** | 5B DiT + 9B TE | ~3.6–9.6 G | Text-to-image, fp16 / Q4_K_M, shares the text encoder with chat |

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
| **Qwen4-35B-A3B** | Q2_K (`Fast-LES-Q4_0` + DFlash2 Q4_0, `W=192`) | 8 Elite Gen 5 (NPU) | Interactive / Chinese coding | **509.3** | **76.7** / 58.3 |
| **Qwen4-35B-A3B** | Q3_K Compact + DFlash2 Q4_0 (`W=128`) | 8 Elite Gen 5 (NPU) | `pp4096` / interactive spec | **381.1** | **52.6** |
| **Qwen4-35B-A3B** | Q4_0 + DFlash2 Q4_0 (`W=96`) | 8 Elite Gen 5 (NPU) | Interactive / greedy spec | — | **38.6** / 35.8 |
| **Qwen4-35B-A3B** | Q2_K (128K `Q8_0` KV, 9.0 GiB free RAM) | 8 Elite Gen 5 (NPU) | `pp8192` | **511.5** | — |
| **Qwen4-35B-A3B** | Q2_K, 4 GB low-RAM tier (lossless slimming) | 8 Elite Gen 5 (NPU) | 4 GB budget | — | **24.3** |
| **Qwen4-35B-A3B** | Q2_K, 16 GB Genshin Impact split-screen (Elastic Cache + DMA pacing) | 8 Elite Gen 5 (NPU) | Split-screen coexistence (0% game jank) | — | **45.4** |
| **Qwen3.5-35B-A3B** | Q2_K tiled (imatrix), LES + DFlash | 8 Elite Gen 5 (NPU) | General inference | — | **29.8** |
| **Qwen3.5-35B-A3B** | Q2_K standard GGUF (12.3 GiB, file-backed `mmap` fallback) | 16 GB phone (CPU) | General inference | 3.9 | **0.68–1.51** |
| MiniCPM-V 4.7 35B-A3B | Q2_K tiled, LES + DSpark | 8 Elite Gen 5 (NPU) | 41 tok | 24.57 | **31.1–31.2** |
| MiniCPM-V 4.7 35B-A3B | Q3 tiled, LES + DSpark | 8 Elite (NPU) | 41 tok | 22.02 | 17.98 |
| Qwen3-VL-4B-Instruct | Q4_K_M (Hexagon NPU / Vulkan GPU / ARM CPU) | 8 Elite Gen 5 | General inference | 355.3 / — / 42.9 | **22.57** / **19.4–22.4** / **8.41** |
| Qwen3-VL-4B-Instruct | Q4_K_M | 8 Elite (NPU) | 512 tok | 1013.74 | 18.13 |

> Notes: Zero-spill HVX kernels combined with 2.5 GiB disk KV snapshots (**3.5×–10.5×** faster restore) and **100% prefix cache reuse** after multi-turn `<think>` stripping significantly accelerate long-document and multi-turn chat (see [Prefill & KV Reuse Diagnostics Reference](docs/prefill-kv-reuse-diagnostics.md)); Elastic Expert Cache reclaims **1.85–5.60 GiB** in ~**10 ms** under OS memory pressure with 100% bit-exact output; 16 GB split-screen coexistence alongside Genshin Impact sustains **45.4 tok/s** with **0% game jank**.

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

### 2. Download model weights

Open **Model Manager**, choose a model for your device and tap **Download**. Use Wi-Fi and leave extra space beyond the displayed download size.

- **Snapdragon Hexagon** users can select a Qwen4-35B-A3B NPU bundle. The app downloads the main model, draft and per-layer experts from ModelScope and checks them against `SHA256SUMS`. Available quantizations vary by release.
- **Dimensity** users should try a short chat with the default **Qwen3-VL-4B (Q4_K_M)** first. Selecting Qwen4-35B-A3B downloads a [standard Q2_K GGUF](https://modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-q2k/files) (about 23.8 GB, text only). On a 16 GB phone the file exceeds the Vulkan memory budget, so the app normally uses CPU with file mapping (`mmap`). Inference may be slow.
- **Hugging Face mirror** If direct downloads from `huggingface.co` are slow or unreachable, open **Hugging Face Mirror** at the top of Model Manager to use `https://hf-mirror.com` or a custom HTTPS mirror endpoint (default: official `https://huggingface.co`). When enabled, all models with Hugging Face sources (weights, `mmproj`/drafts, bundle manifests and shards, `extraFiles`, HF direct URLs and residual adapters) download through that mirror first and only fall back to ModelScope or other sources when it fails. Models without Hugging Face download sources are unaffected.

### 3. Run

Select the downloaded model and start chatting. Vision models also accept images. To check the backend actually used, look in the diagnostic log after loading for an entry such as `Ready: … on CPU` or `Ready: … on GPU_VULKAN`. When reporting compatibility issues, include the phone model, app version, model name, actual backend, context length and benchmark results. Remove private content.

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
