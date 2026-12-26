# MobiInfer-Android 路线图（Roadmap · 双语版）

> **版本基准**：`v0.5.12` 已发布 → `v0.6.x` 演进中  
> **归属目录**：`docs/contributing/roadmap/ROADMAP.md`（与同目录 `tasks.toml` 社区任务清单联动）  
> **阅读导航**：[中文版](#中文版-roadmap) · [English Version](#english-version-roadmap)

---

<a id="中文版-roadmap"></a>
## 中文版 Roadmap

### 1. 项目愿景与核心定位

**MobiInfer-Android** 致力于让 30B+ 级稀疏大模型（MoE）、全双工实时多模态模型与生成式影像模型在消费级移动设备上实现**真正日常可用的高性能离线运行**——兼顾极致速度、内存安全、超长上下文、跨芯片硬件加速与长期可维护性。

#### 四条不可妥协的工程原则
1. **100% 无损系统级优化**：不采用破坏精度的专家裁剪（Tail-Miss Pruning）或冷热混精度捷径；提速全部来自纯系统、原生算子、Pure-NPU 量化与无损投机解码。
2. **Pure-NPU 量化优先**：全面采用面向移动端 NPU 原生设计的量化谱系（`IQ2_NL_G16` / `Mix23` / `IQ3_NL_G16` / `IQ4_NL` / `IQ5_NL_G16`），以 `IQ4_NL` 取代传统 `Q4_0` 与高开销 K-Quant。
3. **真机验证与确定性**。发布前在多代手机上验证。固定设备、模型文件、量化、输入和后端，比较贪心输出的 token ID 序列哈希。跨量化另测任务质量。核对 DSP 日志，确认没有子系统重启（SSR）。日志缺失时标记为未验证。
4. **架构持续降熵**：高频演进的同时保持模块化边界清晰、配置入口统一、回归测试自动覆盖。

---

### 2. 已实现的能力（含 `v0.5.12` 发布后的 `dev` 改动）

| 能力域 | 已落地核心成果 |
|---|---|
| **Pure-NPU MoE 推理** | `Qwen4-35B-A3B` 提供 `IQ2_NL_G16`、`Mix23`、`IQ3_NL_G16`、`IQ4_NL` 和 `IQ5_NL_G16` 档位，支持弹性专家缓存、分块分页和 Hexagon HVX/HMX 算子 |
| **投机解码** | `DFlashSpine` 复用目标模型的 KV 和 GDN 状态，无需独立的草稿 KV 缓存。[`Qwen3.5MoE` 运行时接入](https://github.com/IPADS-SAI/Mobiinfer-Android/pull/663) 已合入 `dev`，实际权重的端侧速度待测 |
| **长上下文** | 支持流式 KV 卸载、QSA 块缓存和符合条件的纯文本前缀快照。系统提示使用 `.kvsnap`，会话前缀使用 `snap_*.bin`。部分 Qwen4 配置可选最高 1M 的实验性上下文，实际容量取决于机型和负载 |
| **多模态与工具** | 支持图像理解、MiniCPM-V 4.7 视频抽帧、MOSS-Image 和 Krea 2 文生图、自适应 VAE 分块、MCP 和免 Key 联网搜索。Android 提供 OpenAI 兼容聊天接口 `/v1/chat/completions` 和独立生图服务 `/v1/images/generations` |
| **工程与验证** | 常规 CI 运行主机、JVM 和 APK 检查。独立 L1 套件按架构检查五种 HTP 目标的 ABI 和 ELF。另有真机回归脚本和版本间速度对比工具 |

---

### 3. 三阶段演进路线（`v0.6.x → v0.7.x → v0.8+`）

```mermaid
flowchart LR
    P1["Phase 1: v0.6.x<br/>全机型稳盘与架构降熵<br/>(近期 2-3 周)"] --> P2["Phase 2: v0.7.x<br/>MoE / DFlashSpine / 长上下文<br/>与多芯片硬件加速<br/>(中期 1-2 个月)"]
    P2 --> P3["Phase 3: v0.8+<br/>全双工实时交互 / 视频生成<br/>与全平台端侧 AI 底座<br/>(远期 2-4 个月)"]
```

#### Phase 1：`v0.6.x` — 全机型稳盘、核心体验收口与架构降熵（近期：2–3 周）
> **目标**：集中消灭影响真实用户的稳定性与兼容性痛点，筑牢模块化架构与回归护栏。

- **设备能力档案与隔离探测（Issue #632）**
  - 在独立 `:probe` 进程执行 FastRPC / HTP / Vulkan / NPU 能力探测（带超时、Binder 死亡检测与负缓存），彻底防止异常驱动拉垮主应用。
  - 统一驱动 LLM / VLM / ImageGen / Local API 的机型档位推荐与显式风险提示。
- **高频稳定性与老旗舰兼容攻坚**
  - 修复后台恢复 `LOW_MEMORY` 退出（`#588`）、Local API 图片输入（`#574`）、多轮跨会话记忆与恢复体验（`#407`）。
  - 攻克骁龙 8 Gen 3（`SM8650 / HTP v75`）性能与兼容问题（`#422`、`#412`）、HyperOS 视觉输入兼容（`#377`）、文生图 FP16 灰图回归（`#436`）。
- **代码清洗与自动化回归**
  - 拆解核心巨石文件（`speculative`、`llama-kv-cache`、`common/arg`、`llama_jni`/`moe_runtime`、`LlamaEngine`/`MainActivity`、`htp-fusion`/`htp-kparams`），统一配置/属性桥接并消除非确定性隐患。
  - 建立快速真机回归，覆盖文本、投机、多图、灰白图、取消恢复和 Android UI。验证快照时先退出并重启进程，检查实际恢复命中，再用不含旧答案的追问验证历史。分别记录通过、失败、跳过和未测。

---

#### Phase 2：`v0.7.x` — 端侧 MoE、零 KV 投机、长上下文与跨芯片加速（中期：1–2 个月）
> **目标**：把核心系统壁垒拉向极限，并正式打破“单一芯片栈”边界，向主流移动芯片矩阵拓展。

- **`DFlashSpine` Pure-NPU 家族化与延迟再压缩**
  - 交付大规模无泄漏训练的 **`Qwen3.5-35B-A3B` `DFlashSpine`（Pure-NPU `IQ4_NL`，0 `Q4_0`）** 手机端落地，使 Qwen3.5 同样获得 1K–16K 长上下文零衰减加速。
  - 进一步压低 Qwen4 `DFlashSpine` 在 `HTP v81 / v85` 上的草稿耗时（目标 `t_dft <= 6.0 ms`），实现短上下文与长上下文全段领先；同步演进多并发批量 `DFlashSpine` 服务端能力。
- **`32K–256K` 日常流畅长上下文**
  - 在 16 GB 手机上用 32K 到 256K 的实际输入测试 QSA 块缓存、脏页写回和增量预填充。记录能保存的最长纯文本前缀、超出预算后的恢复行为、保存耗时和冷启动首字延迟。目标是秒级保存和恢复。
- **多芯片平台硬件加速布局（高通之外的三条主线）**
  - **联发科天玑（MediaTek Dimensity NPU / APU + GPU，`#643`）**：先打通稳定 Vulkan/CPU 档位与内存护栏，进而探索/接入 **天玑 NPU（APU / NeuroPilot）** 后端，把 Pure-NPU 量化与 MoE 弹性窗口带到天玑旗舰芯片。
  - **华为麒麟芯片（HiSilicon Kirin NPU / Vulkan，`#464`）**：先彻底修稳麒麟 Vulkan 视觉与大模型推理兼容路径，同步探索麒麟 NPU（CANN / NPU Delegate）与 HarmonyOS / Android 适配路线。
  - **苹果平台（Apple Silicon — iOS / iPadOS / macOS）**：复用核心 C++ MoE 弹性调度、流式 KV 与 `DFlashSpine` 引擎，对接 **Metal GPU + Apple Neural Engine (ANE)**，探索统一内存架构下的端侧 MoE / 投机解码与跨端应用体验。

---

#### Phase 3：`v0.8+` — 全双工实时模型、端侧视频生成与全模态 Agent 底座（远期：2–4 个月）
> **目标**：覆盖“实时音视频全双工 + 端侧图像/视频生成 + 离线多模态 Agent”的完整下一代端侧 AI 体验。

- **全双工实时多模态模型（Full-Duplex Streaming Models）**
  - 打通端侧**全双工实时流式音视频推理**（边听边看边说、低延迟打断/抢话、音频编码与 LLM/TTS 并行流水线调度），并在移动端受限内存下实现稳定的上下文滑窗与多轮实时交互。
- **端侧图像与视频生成模型（ImageGen HMX & On-Device Video Generation）**
  - 评估 [#618](https://github.com/IPADS-SAI/Mobiinfer-Android/issues/618#issuecomment-8092269458) 中的 FP8 权重加载回退保护和通用 DiT 算子融合。在 512² 至 1024² 分辨率比较同种子画质、峰值内存和整张出图耗时，再决定是否启用。
  - 探索并落地**端侧轻量视频生成模型（Video Generation / DiT-Video）**：结合 NPU 量化、分块时空注意力（Tiled Spatio-Temporal Attention）、弹性权重分页与自适应 VAE 3D Tiling，在旗舰手机上跑通离线文生视频 / 图生视频。
- **统一多模态内存编排与端侧 Agent 工作站**
  - 构建覆盖 LLM / VLM / 全双工语音 / 文生图 / 视频生成的统一内存租约与优雅回收机制，实现零泄漏秒级切模。
  - 扩展 OpenAI 兼容接口，接入并验证 Anthropic Messages，完善多模态、工具调用和并发控制。结合 MCP 和离线文档检索，支持手机端 Coding Agent 与个人助理。

---

### 4. 跨芯片硬件支持规划矩阵

| 芯片平台 | 当前状态 | 近期目标 (`v0.6.x`) | 中远期目标 (`v0.7.x – v0.8+`) |
|---|---|---|---|
| **高通骁龙（Hexagon NPU）** | [公开支持](../../../README.md) v79、v81、v85。v73、v75 需按模型验证低 VMEM 路径 | 验证 v75 性能和兼容性，隔离 `:probe` 探测 | `t_dft <= 6 ms`、DiT 融合、全双工与视频生成加速 |
| **联发科 天玑 (Dimensity NPU / GPU)** | 社区呼声高（`#643`），当前以通用 CPU/Vulkan 为主 | 明确天玑标准 GGUF 档位、Vulkan/CPU 稳跑与防 OOM | 探索并落地 **天玑 NPU（APU / NeuroPilot）** 后端与 MoE 加速 |
| **华为 麒麟 (Kirin NPU / Vulkan)** | 存在 Vulkan 视觉兼容问题（`#464`） | 根治麒麟 Vulkan 崩溃与 C-ABI 异常隔离 | 探索麒麟 NPU 加速路线与完整 LLM/VLM 稳定支持 |
| **苹果 Apple Silicon (iOS / macOS)** | 规划阶段 | 保持核心 C++ 引擎（MoE/KV/`DFlashSpine`）跨平台无 Android 耦合 | 对接 **Metal + ANE**，验证 iPhone/iPad/Mac 端侧 MoE 与多模态运行 |

---

### 5. 明确不做的事项（Non-Goals）

- **不做有损精度的 MoE 速度作弊**（如丢弃未命中专家、冷热专家不同精度混跑）。
- **不再为传统 `Q4_0` 新建草稿或主权重体系**（统一优先 Pure-NPU `IQ4_NL` / `IQ3_NL_G16` / `IQ2_NL_G16`）。
- **不做脱离真机验证的“仅仿真器/仅桌面”纸面优化**（具体已证伪死胡同与硬件红线详见 `docs/mobiinfer-negative-results.md`）。

---
---

<a id="english-version-roadmap"></a>
## English Version Roadmap

### 1. Vision & Positioning

**MobiInfer-Android** aims to make 30B+ sparse Mixture-of-Experts (MoE) LLMs, real-time full-duplex multimodal models, and generative image/video models **genuinely practical for everyday offline use on consumer mobile devices**—combining peak throughput, strict memory safety, long context, multi-vendor hardware acceleration, and long-term maintainability.

#### Four Non-Negotiable Engineering Principles
1. **100%-Lossless Systems Optimization**: Never trade accuracy for synthetic speedups (no tail-miss expert pruning, no hot/cold mixed-precision shortcuts). Speedups come purely from systems engineering, native accelerator kernels, Pure-NPU quantization, and lossless speculative decoding.
2. **Pure-NPU Quantization First**: Standardize on native NPU-friendly quantization (`IQ2_NL_G16`, `Mix23`, `IQ3_NL_G16`, `IQ4_NL`, `IQ5_NL_G16`), preferring `IQ4_NL` over legacy `Q4_0` and overhead-heavy K-Quants.
3. **Device validation and determinism.** Test release candidates on multiple phone generations. Pin the device, model files, quantization, input and backend when comparing hashes of greedy token IDs. Evaluate quality separately across quantizations. Check DSP logs for zero subsystem restarts (SSR). Mark missing logs as unverified.
4. **Continuous Architecture De-Entropy**: Maintain clean module boundaries, unified configuration surfaces, and fast automated regression suites as velocity scales.

---

### 2. Implemented features, including changes on `dev` since `v0.5.12`

| Area | Shipped / Landed Highlights |
|---|---|
| **Pure-NPU MoE inference** | `Qwen4-35B-A3B` offers `IQ2_NL_G16`, `Mix23`, `IQ3_NL_G16`, `IQ4_NL` and `IQ5_NL_G16` variants with elastic expert caching, chunk paging and Hexagon HVX/HMX kernels |
| **Speculative decoding** | `DFlashSpine` reuses target KV and GDN state without a separate draft KV cache. [Qwen3.5MoE runtime support](https://github.com/IPADS-SAI/Mobiinfer-Android/pull/663) has landed on `dev`. Phone benchmarks with real weights are pending |
| **Long context** | Streaming KV offload, QSA block caching and disk snapshots for eligible text prefixes. System prompts use `.kvsnap`. Session prefixes use `snap_*.bin`. Some Qwen4 configurations offer an experimental 1M context setting. Usable capacity varies by device and workload |
| **Multimodal features and tools** | Image understanding, sampled video frames with MiniCPM-V 4.7, MOSS-Image and Krea 2 generation with adaptive VAE tiling, MCP and keyless web search. Android exposes OpenAI-compatible chat at `/v1/chat/completions` and a separate image service at `/v1/images/generations` |
| **Engineering and validation** | Regular CI covers host, JVM and APK checks. The standalone L1 suite checks ABI and architecture-specific ELF patterns across five HTP targets. Device regression scripts and tools for speed comparisons across releases are also available |

---

### 3. Three-Phase Roadmap (`v0.6.x → v0.7.x → v0.8+`)

#### Phase 1: `v0.6.x` — Stability, Compatibility & Architecture Hygiene (Near Term: 2–3 Weeks)
> **Goal**: Close the highest-impact stability and device-compatibility pain points while strengthening modular boundaries and automated regression gates.

- **Device Capability Profile & Isolated Probing (Issue #632)**
  - Run FastRPC / HTP / Vulkan / NPU capability checks in an isolated `:probe` process with timeouts, Binder-death handling, and negative caching.
  - Drive consistent backend selection, tier recommendations, and override warnings across LLM, VLM, ImageGen, and Local API.
- **High-Impact Stability & Legacy-Flagship Fixes**
  - Resolve `LOW_MEMORY` resume exits (`#588`), Local API image input issues (`#574`), and multi-turn memory/restore UX (`#407`).
  - Address Snapdragon 8 Gen 3 (`SM8650 / HTP v75`) performance & compatibility (`#422`, `#412`), HyperOS vision input (`#377`), and ImageGen FP16 solid-grey regressions (`#436`).
- **Code Hygiene & Automated Regression**
  - Continue decomposing core monoliths (`speculative`, `llama-kv-cache`, `common/arg`, `llama_jni`/`moe_runtime`, `LlamaEngine`/`MainActivity`, `htp-fusion`/`htp-kparams`), unifying env/property registries, and eliminating non-deterministic edge cases.
  - Build a fast device suite covering text, speculation, multiple images, grey or white outputs, cancellation, recovery and Android UI. For snapshots, restart the process, confirm a restore hit and ask a follow-up without resending the answer. Report passed, failed, skipped and untested cases separately.

---

#### Phase 2: `v0.7.x` — Edge MoE, Zero-KV Speculative, Long Context & Multi-SoC Acceleration (Mid Term: 1–2 Months)
> **Goal**: Push MobiInfer's systems moat further and expand hardware acceleration beyond a single SoC family.

- **`DFlashSpine` Pure-NPU Expansion & Draft Latency Reduction**
  - Ship large-scale, zero-leakage **`Qwen3.5-35B-A3B` `DFlashSpine` (`IQ4_NL`, zero `Q4_0`)** weights on real devices, bringing flat 1K–16K long-context speedups to Qwen3.5.
  - Drive Qwen4 `DFlashSpine` draft latency down to `t_dft <= 6.0 ms` on `HTP v81 / v85` for universal short- and long-context wins, while advancing batched multi-sequence serving.
- **Everyday-Smooth `32K–256K` Long Context**
  - Test QSA block caching, dirty write-back and incremental prefill on 16 GB phones with actual inputs from 32K to 256K. Record the longest text prefix that fits, recovery above budget, save time and cold-start time to first token. Aim to save and restore in seconds.
- **Multi-Vendor Silicon Expansion (Beyond Qualcomm Snapdragon)**
  - **MediaTek Dimensity NPU / APU + GPU (`#643`)**: Ship reliable Vulkan/CPU defaults and OOM guards first, then explore and integrate a **MediaTek Dimensity NPU (APU / NeuroPilot)** backend for Pure-NPU MoE acceleration.
  - **Huawei Kirin NPU / Vulkan (`#464`)**: Stabilize Kirin Vulkan VLM/LLM paths and evaluate Kirin NPU (CANN / NPU delegate) and HarmonyOS/Android integration.
  - **Apple Silicon (iOS / iPadOS / macOS)**: Keep the core C++ MoE/streaming-KV/`DFlashSpine` engine cleanly portable and target **Metal GPU + Apple Neural Engine (ANE)** under Apple's unified memory architecture.

---

#### Phase 3: `v0.8+` — Full-Duplex Models, Video Generation & Unified On-Device Agent Platform (Long Term: 2–4 Months)
> **Goal**: Deliver next-generation offline AI—combining real-time full-duplex interaction, on-device image/video generation, and multimodal agents.

- **Full-Duplex Real-Time Multimodal Models**
  - Bring end-to-end **full-duplex streaming audio/video inference** to mobile (simultaneous listen/see/speak, low-latency barge-in/interruption, pipelined audio/vision/LLM/TTS scheduling, and bounded sliding-window memory).
- **ImageGen HMX & On-Device Video Generation Models**
  - Evaluate FP8 weight-loading fallback safeguards and general DiT fusion as discussed in [#618](https://github.com/IPADS-SAI/Mobiinfer-Android/issues/618#issuecomment-8092269458). Compare fixed-seed quality, peak memory and end-to-end generation time at 512² to 1024² before enabling changes.
  - Prototype and ship **on-device lightweight Video Generation (DiT-Video)** combining NPU quantization, tiled spatio-temporal attention, elastic weight paging, and adaptive 3D VAE tiling for offline text-to-video / image-to-video on flagship phones.
- **Unified Multimodal Memory Orchestration & Offline Agent Workstation**
  - Coordinate memory leases and graceful teardown across LLM, VLM, Full-Duplex, ImageGen, and VideoGen for leak-free mode switching.
  - Expand OpenAI-compatible APIs, add and verify Anthropic Messages support, and improve multimodal input, tools and concurrency. Connect MCP and offline document retrieval to coding and personal assistants.

---

### 4. Multi-SoC Hardware Support Matrix

| Silicon Platform | Current Status | Near Term (`v0.6.x`) | Mid / Long Term (`v0.7.x – v0.8+`) |
|---|---|---|---|
| **Qualcomm Snapdragon (Hexagon NPU)** | [Published support](../../../README_EN.md) covers v79, v81 and v85. The low-VMEM path on v73 and v75 needs per-model validation | Verify v75 performance and compatibility, isolate `:probe` | `t_dft <= 6 ms`, DiT fusion, full-duplex and video generation acceleration |
| **MediaTek Dimensity (NPU / GPU)** | High community demand (`#643`); CPU/Vulkan today | Clear Dimensity GGUF tiers, stable Vulkan/CPU & OOM guards | **Dimensity NPU (APU / NeuroPilot)** backend & Pure-NPU MoE offload |
| **Huawei Kirin (NPU / Vulkan)** | Vulkan VLM stability bugs (`#464`) | Fix Kirin Vulkan crashes & C-ABI exception containment | Kirin NPU acceleration exploration & full LLM/VLM stability |
| **Apple Silicon (iOS / macOS)** | Planned | Keep core C++ MoE/KV/`DFlashSpine` engine OS-agnostic | **Metal + ANE** backend for iPhone/iPad/Mac unified-memory MoE & multimodal |

---

### 5. Explicit Non-Goals

- **No accuracy-degrading MoE shortcuts** (e.g., tail-miss expert pruning or hot/cold mixed-precision routing).
- **No new `Q4_0` draft or weight lines** where Pure-NPU `IQ4_NL` / `IQ3_NL_G16` / `IQ2_NL_G16` strictly dominate.
- **No simulator-only or unverified desktop-only performance claims** (see `docs/mobiinfer-negative-results.md` for falsified dead ends and hardware invariants).
