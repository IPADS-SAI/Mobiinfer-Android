# MiniMax-H3 on-device stack: provenance and third-party notice

This document records exactly which upstream projects and weights the Android
MiniMax-H3 video + audio path uses. The phone bundle is a **community-derived
MiniMax-H3 build**, not the official unmodified MiniMax-H3 checkpoint.

## What is official, derived, or community-built

| Layer | Artifact used on phone | Source | License | Status |
|---|---|---|---|---|
| Model architecture | MiniMax-H3 FL2VA | https://huggingface.co/MiniMaxAI/MiniMax-H3 | MiniMax H3 Community License | Official architecture |
| DiT checkpoint | `minimax_h3_fl2va_pruned-Q4_K_M.gguf` (pruned 20B, Q4_K_M) | https://huggingface.co/leejet/MiniMax-H3-GGUF | Follows MiniMax-H3 license | Community GGUF conversion + pruning + Q4 quantization; official repo has no `pruned` file |
| Video / audio VAE | `minimax_h3_video_vae_fp16.safetensors`, `minimax_h3_audio_vae_fp32.safetensors` | https://huggingface.co/Comfy-Org/MiniMax-H3 | Follows MiniMax-H3 license | Official VAE weights repackaged/converted to fp16/fp32 safetensors by Comfy-Org |
| Few-step adapter | `pi_h3_1_5_2step_adapter.safetensors` | https://huggingface.co/Lakonik/pi-H3 | MiniMax H3 Community License | Community pi-H3 1.5 2-step distillation adapter (adaln overlay + LoRA); not official MiniMax weights |
| Text encoder | `Qwen3VL-4B-Instruct-Q4_K_M.gguf`, `mmproj-Qwen3VL-4B-Instruct-F16.gguf` | https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF | Apache-2.0 | Official Qwen3-VL-4B GGUF; official H3 uses Qwen3-VL-32B + ClipProj |
| Text-encoder connector | `mmh3-4b-ClipProj-v3.1.safetensors` | https://huggingface.co/NicoLab28/ClipProj-MiniMax-H3 | MIT | Community ClipProj v3.1 adapter for the 4B text encoder |
| Inference runtime | stable-diffusion.cpp pinned at `be48649` + ggml + MobiInfer Hexagon HTP path | https://github.com/leejet/stable-diffusion.cpp (MIT), ggml (MIT), MobiInfer-Android (Apache-2.0) | MIT / Apache-2.0 | Local patches 102-106 add 4B ClipProj, pi-H3 overlay/LoRA, HTP numerical fixes and memory cuts |
| Hexagon runtime | Qualcomm Hexagon SDK / HTP skel v79 | Qualcomm SDK in the existing MobiInfer build environment | Qualcomm SDK terms | Existing MobiInfer backend dependency; not newly introduced |

No weights were fine-tuned, retrained, or edited by this work. The checked-in
files are used as downloaded and their MD5/SHA values are recorded in the
desktop build notes.

## How close this is to official MiniMax-H3

Closer to official would mean the full official FL2VA 33B transformer plus the
official Qwen3-VL-32B text encoder and the official sampling schedule. That
does not fit a 12 GB phone / 4 GB HTP budget and would take far longer than the
10-minute 6.6 s clip budget. The phone path therefore keeps:

- official architecture and official FL2VA VAE weights (repackaged for sdcpp),
- a smaller official-family Qwen3-VL-4B text encoder with a community ClipProj
  connector,
- a community 20B pruned, Q4_K_M quantized DiT,
- a community pi-H3 1.5 2-step adapter.

Consumers of this feature must not describe it as "official MiniMax-H3
weights". A precise description is: "MiniMax-H3 community pruned 20B Q4 +
pi-H3 1.5 2-step adapter (video + stereo audio) on Hexagon HTP". Weights are
not bundled in the APK or repository; users must review and accept the MiniMax
H3 Community License before downloading, and the license's non-commercial /
territory / no-training restrictions apply.
