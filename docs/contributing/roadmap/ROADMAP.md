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
3. **真机实证与确定性门禁**：所有性能结论与版本候选必须经过多代真机实测、贪婪输出比特一致（SHA-256）校验与 `0 SSR` 门禁。
4. **架构持续降熵**：高频演进的同时保持模块化边界清晰、配置入口统一、回归测试自动覆盖。

---

### 2. 已达成的里程碑（截至 `v0.5.12 → v0.6.0-dev`）

| 能力域 | 已落地核心成果 |
|---|---|
| **Pure-NPU MoE 推理** | 跑通 `Qwen4-35B-A3B` 全系列 Pure-NPU 量化（`IQ2_NL_G16`、`Mix23`、`IQ3_NL_G16`、`IQ4_NL`、`IQ5_NL_G16`），支持弹性窗口、分块分页（Chunk Paging）与近 LPDDR5X 物理带宽的 Hexagon HVX/HMX 算子 |
| **零 KV 投机解码 (`DFlashSpine`)** | 落地零草稿 KV 缓存的 `DFlashSpine`（复用目标 KV + GDN 状态与常驻 Markov 选择器），显著缓解长上下文接受长度崩塌；已完成 `Qwen3.5MoE` 引擎接入 |
| **超长上下文 (`32K–1M`)** | 落地分离式流式 KV Offload、QSA 块稀疏缓存（LRU + 脏页写回）与高速 `.kvsnap` 会话持久化 |
| **多模态与端侧工具生态** | 支持图像/视频理解（含 HTP0 Dense mmproj 与 Graph Cache）、端侧文生图（ImageGen / Krea 2 + 自适应 VAE Tiling）、OpenAI/Anthropic Local API、MCP 与免 Key 联网搜索 |
| **工程质量基础设施** | 五架构（`v73–v85`）HTP 三重 ELF 反汇编硬门禁、静态护栏 CI、版本间速度回归账本与系统化代码清洗 |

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
  - 固化快速真机回归套件（文本/投机确定性 + 长上下文 KV 快照 + VLM + ImageGen 灰图检测 + Android UI 测试）与速度账本。

---

#### Phase 2：`v0.7.x` — 端侧 MoE、零 KV 投机、长上下文与跨芯片加速（中期：1–2 个月）
> **目标**：把核心系统壁垒拉向极限，并正式打破“单一芯片栈”边界，向主流移动芯片矩阵拓展。

- **`DFlashSpine` Pure-NPU 家族化与延迟再压缩**
  - 交付大规模无泄漏训练的 **`Qwen3.5-35B-A3B` `DFlashSpine`（Pure-NPU `IQ4_NL`，0 `Q4_0`）** 手机端落地，使 Qwen3.5 同样获得 1K–16K 长上下文零衰减加速。
  - 进一步压低 Qwen4 `DFlashSpine` 在 `HTP v81 / v85` 上的草稿耗时（目标 `t_dft <= 6.0 ms`），实现短上下文与长上下文全段领先；同步演进多并发批量 `DFlashSpine` 服务端能力。
- **`32K–256K` 日常流畅长上下文**
  - 在 QSA LRU + 脏页写回（UFS WriteBooster 对齐）基础上优化冷读取、增量 Prefill 与 `.kvsnap` 秒级保存/恢复。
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
  - 落地文生图 **Native HMX FP16** 算子支持（`#618`），大幅缩短 `512²–1024²` 生成耗时。
  - 探索并落地**端侧轻量视频生成模型（Video Generation / DiT-Video）**：结合 NPU 量化、分块时空注意力（Tiled Spatio-Temporal Attention）、弹性权重分页与自适应 VAE 3D Tiling，在旗舰手机上跑通离线文生视频 / 图生视频。
- **统一多模态内存编排与端侧 Agent 工作站**
  - 构建覆盖 LLM / VLM / 全双工语音 / 文生图 / 视频生成的统一内存租约与优雅回收机制，实现零泄漏秒级切模。
  - 深化 OpenAI / Anthropic 兼容 Local API（多模态、工具调用、并发控制）、MCP 生态与离线文档/个人知识库 RAG，支持手机端直接驱动 Coding Agent 与个人离线助理。

---

### 4. 跨芯片硬件支持规划矩阵

| 芯片平台 | 当前状态 | 近期目标 (`v0.6.x`) | 中远期目标 (`v0.7.x – v0.8+`) |
|---|---|---|---|
| **高通 Snapdragon (Hexagon NPU)** | 旗舰主力（`v73–v85` Pure-NPU MoE + `DFlashSpine`） | 补齐 `v75` 8 Gen 3 兼容/性能与 `:probe` 隔离探测 | `t_dft <= 6 ms`、ImageGen Native HMX FP16、全双工 & 视频生成 NPU 加速 |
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
3. **Real-Silicon Proof & Determinism Gates**: Every performance claim and release candidate must pass multi-generation real-device checks, greedy SHA-256 parity verification, and a `0 SSR` gate.
4. **Continuous Architecture De-Entropy**: Maintain clean module boundaries, unified configuration surfaces, and fast automated regression suites as velocity scales.

---

### 2. Milestones Delivered (`v0.5.12 → v0.6.0-dev`)

| Area | Shipped / Landed Highlights |
|---|---|
| **Pure-NPU MoE Inference** | Full Pure-NPU quantization ladder for `Qwen4-35B-A3B` (`IQ2_NL_G16`, heterogeneous `Mix23`, `IQ3_NL_G16`, `IQ4_NL`, `IQ5_NL_G16`) with elastic residency windows, chunk paging, and near-roofline LPDDR5X Hexagon HVX/HMX kernels |
| **Zero-KV Speculative (`DFlashSpine`)** | Zero-draft-KV `DFlashSpine` architecture reading target KV + GDN states with resident Markov selectors, mitigating long-context acceptance collapse; `Qwen3.5MoE` engine support landed |
| **Long Context (`32K–1M`)** | Split streaming KV offload, QSA block-sparse cache (LRU + dirty write-back), and accelerated `.kvsnap` session persistence |
| **Multimodal & Local Agent Stack** | Image/video understanding (with dense HTP0 mmproj & graph cache), on-device ImageGen (Krea 2 + adaptive VAE tiling), OpenAI/Anthropic Local API, MCP tools, and keyless web search |
| **Engineering Guardrails** | 5-arch (`v73–v85`) HTP triple ELF disassembly hard gates, CI static guards, version-over-version speed ledger, and systematic codebase cleanup |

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
  - Maintain a fast real-device regression suite (text/speculative parity, long-context KV snapshots, VLM, ImageGen grey-image detection, Android UI tests) alongside the release speed ledger.

---

#### Phase 2: `v0.7.x` — Edge MoE, Zero-KV Speculative, Long Context & Multi-SoC Acceleration (Mid Term: 1–2 Months)
> **Goal**: Push MobiInfer's systems moat further and expand hardware acceleration beyond a single SoC family.

- **`DFlashSpine` Pure-NPU Expansion & Draft Latency Reduction**
  - Ship large-scale, zero-leakage **`Qwen3.5-35B-A3B` `DFlashSpine` (`IQ4_NL`, zero `Q4_0`)** weights on real devices, bringing flat 1K–16K long-context speedups to Qwen3.5.
  - Drive Qwen4 `DFlashSpine` draft latency down to `t_dft <= 6.0 ms` on `HTP v81 / v85` for universal short- and long-context wins, while advancing batched multi-sequence serving.
- **Everyday-Smooth `32K–256K` Long Context**
  - Build on QSA LRU + dirty write-back (UFS WriteBooster-aligned) to accelerate cold reads, incremental prefill, and fast `.kvsnap` save/restore on 16 GB phones.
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
  - Implement **Native HMX FP16** acceleration for on-device ImageGen (`#618`) to sharply cut `512²–1024²` generation latency.
  - Prototype and ship **on-device lightweight Video Generation (DiT-Video)** combining NPU quantization, tiled spatio-temporal attention, elastic weight paging, and adaptive 3D VAE tiling for offline text-to-video / image-to-video on flagship phones.
- **Unified Multimodal Memory Orchestration & Offline Agent Workstation**
  - Coordinate memory leases and graceful teardown across LLM, VLM, Full-Duplex, ImageGen, and VideoGen for leak-free mode switching.
  - Expand OpenAI/Anthropic-compatible Local API, MCP tooling, offline document/knowledge RAG, and Coding Agent workflows.

---

### 4. Multi-SoC Hardware Support Matrix

| Silicon Platform | Current Status | Near Term (`v0.6.x`) | Mid / Long Term (`v0.7.x – v0.8+`) |
|---|---|---|---|
| **Qualcomm Snapdragon (Hexagon NPU)** | Primary flagship (`v73–v85` Pure-NPU MoE + `DFlashSpine`) | `v75` 8 Gen 3 perf/compat + isolated `:probe` | `t_dft <= 6 ms`, ImageGen Native HMX FP16, Full-Duplex & VideoGen NPU acceleration |
| **MediaTek Dimensity (NPU / GPU)** | High community demand (`#643`); CPU/Vulkan today | Clear Dimensity GGUF tiers, stable Vulkan/CPU & OOM guards | **Dimensity NPU (APU / NeuroPilot)** backend & Pure-NPU MoE offload |
| **Huawei Kirin (NPU / Vulkan)** | Vulkan VLM stability bugs (`#464`) | Fix Kirin Vulkan crashes & C-ABI exception containment | Kirin NPU acceleration exploration & full LLM/VLM stability |
| **Apple Silicon (iOS / macOS)** | Planned | Keep core C++ MoE/KV/`DFlashSpine` engine OS-agnostic | **Metal + ANE** backend for iPhone/iPad/Mac unified-memory MoE & multimodal |

---

### 5. Explicit Non-Goals

- **No accuracy-degrading MoE shortcuts** (e.g., tail-miss expert pruning or hot/cold mixed-precision routing).
- **No new `Q4_0` draft or weight lines** where Pure-NPU `IQ4_NL` / `IQ3_NL_G16` / `IQ2_NL_G16` strictly dominate.
- **No simulator-only or unverified desktop-only performance claims** (see `docs/mobiinfer-negative-results.md` for falsified dead ends and hardware invariants).
