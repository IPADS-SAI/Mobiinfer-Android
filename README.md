<div align="center">

<h1 align="center">
  <img src="Android-App/MobiInfer-Android/app/src/main/res/mipmap-xxxhdpi/ic_launcher.webp" width="64" height="64" alt="MobiInfer App 图标" />
  MobiInfer · Android
</h1>

<a href="https://trendshift.io/repositories/314691?utm_source=repository-badge&amp;utm_medium=badge&amp;utm_campaign=badge-repository-314691" target="_blank" rel="noopener noreferrer"><img src="https://trendshift.io/api/badge/repositories/314691" alt="IPADS-SAI/Mobiinfer-Android | Trendshift" width="250" height="55"/></a>

**在手机上本地运行 35B 级 MoE 大模型**

[![Release](https://img.shields.io/badge/release-v0.5.16-blue)](https://github.com/IPADS-SAI/Mobiinfer-Android/releases)
[![Platform](https://img.shields.io/badge/platform-Android%20%7C%20Snapdragon%20%26%20Universal-3DDC84)](#)
[![Backend](https://img.shields.io/badge/backend-Hexagon%20NPU%20%7C%20Vulkan%20GPU%20%7C%20CPU-blue)](#)
[![Base](https://img.shields.io/badge/built%20on-llama.cpp--omni-orange)](#)
[![License](https://img.shields.io/badge/license-Apache--2.0%20%2B%20commercial%20terms-lightgrey)](LICENSE)

中文 | [English](README_EN.md)


</div>

---

## 最新动态

- **v0.5.16**：首次安装后，在 **模型管理（Model Management）→ 双工（Duplex）** 下载 **Crown HQ3** 或 **Crown HQ4**，再选择 **通话（Call）** 或 **按住说话（Hold-to-talk）**。源码构建使用 AGP 9.1.1 和 Gradle 9.3.1。双工环境变量见 [MiniCPM-o 5.5 开发指南](docs/multimodal/minicpmo5.5.md#full-duplex-runtime-settings)。

- [2026.12.30] 🔥 发布 **MobiInfer-Android v0.5.15**：**Day-0 适配 MiniCPM-o 5.5 端侧全双工音视频通话与共享屏幕对话**。
- [2026.12.27] 🚀 发布 **MobiInfer-Android v0.5.13**：上线 Qwen4 自研 **H-Quant 五档精度**与 **DFlashSpine** 投机解码，全面优化内存回收与稳定性。
- [2026.12.25] 🚀 发布 **MobiInfer-Android v0.5.12**：新增折叠屏/大屏适配、看图预热与高清 OCR 切换、Krea 2 文生图与独立生图 API；改用 FastRPC 动态识别 Hexagon NPU 架构，新增 `IQ{2,3,5}_NL_G16` 量化并让 `IQ4_NL` 追平 `Q4_0`，大幅加固全机型稳定性。
- [2026.12.20] 🔥 发布 **MobiInfer-Android v0.5.9**：新增**无限制**模式与 **MiniCPM5-15B-A2.5B** 支持，骁龙 8 Elite Gen 5 Decode 最高 **100+ tok/s**。
- [2026.12.17] 🚀 发布 **MobiInfer-Android v0.5.7**：骁龙 8 Elite Gen 6 `Q2_K` 长上下文 Prefill 最高达 **767.8 tok/s**；骁龙 8 Elite Gen 5 Decode 最高达 **76.7 tok/s**（`Q2_K`）、**52.6 tok/s**（`Q3_K`）、**38.6 tok/s**（`Q4_0`）。

<details>
<summary>更多历史版本与里程碑（v0.5.11 / v0.4.x 及更早）</summary>

- [2026.12.23] 🚀 发布 **MobiInfer-Android v0.5.11**：长上下文全面提速（Hexagon FA/QSA/GDN 融合、无损 SWA、自适应投机解码与 Q8_0 KV 自动切换），修复长上下文与多模态恢复问题。
- [2026.12.21] 🚀 发布 **MobiInfer-Android v0.5.10**：新增手机多模态LLM API服务，新增闪退日志上传和 HTP 失败降级保护，修复输出过长截断bug。
- [2026.12.16] 🚀 **Qwen4-35B-A3B 全面提速**：**Q2_K 量化版本 Decode 速度最高可达 60+ tok/s，支持 1K–10K 长上下文 Prefill 速度达 500+ tok/s**
- [2026.12.11] 🌍 全平台 Android 后端与 Qwen4 DFlash2 草稿升级
- [2026.12.10] 🚀 发布 **MobiInfer-Android v0.4.9**：Qwen4-35B-A3B（Q2_K）成为默认主线模型，骁龙 8 Elite Gen5 解码达 34.1 tok/s、长上下文 Prefill 达 253–509 tok/s；新增**弹性专家缓存**与**自适应 DMA 防掉帧**；Qwen3.5-35B-A3B（Q2_K imatrix）解码提升至 **29.8 tok/s**
- [2026.12.04] 🔥 **Day-0 适配 Qwen4-35B-A3B**，可在 App 内下载模型并使用 Hexagon NPU 本地推理。
- [2026.11.24] 📦 发布 **MobiInfer-Android v0.4.7**，Qwen3.5-35B-A3B 三档精度可选，最小 15.1 GB
- [2026.11.23] 🚀 发布 **MobiInfer-Android v0.4.6**，Q2 tiled 专家包让 35B-A3B 解码达到 31.1 tok/s
- [2026.11.11] 🚀 发布 **MobiInfer-Android v0.4.5**，MiniCPM-V 4.7 解码 23.3 tok/s，可与其他 App 并行推理
- [2026.11.02] 🎨 支持 **MOSS-Image 端侧文生图**，9B TE + fp16 5B DiT 在 Hexagon NPU 上运行
- [2026.10.29] 🛠️ 发布 **MobiInfer-Android v0.3.1-alpha**，改进 Hexagon 内存布局与加载超时处理，补充 v73 skel，并增强映射失败和调试日志诊断。
- [2026.10.22] 🔥 **Day-0 适配** InternScience 最新 **Sage-A1.5 35B-A3B** 在手机上的运行，支持 41 层专家从 HTP tiled 包流式加载。
- [2026.10.19] 🛠️ 支持 Qwen3-30B-A3B / Qwen3.5-MoE-35B-A3B，MoE 专家可走外置槽位与 LES。
- [2026.10.17] 🚀 发布 **MobiInfer-Android v0.1**，支持模型管理、一键下载和端侧 NPU 推理。

</details>

---

## 介绍

> 用骁龙手机 Hexagon NPU 跑 35B-A3B 级 MoE；

MobiInfer-Android 引入完整的 **Qualcomm Hexagon NPU 后端**，在骁龙手机上打通**端侧大 MoE 模型**完整路径（专家预取调度、DFlash2 / DSpark 投机采样与**弹性专家缓存**）

仓库提供[Android 应用安装包](https://github.com/IPADS-SAI/Mobiinfer-Android/releases)和源码（`Android-App/`），安装后即可在手机上直接使用。

**支持的设备**

- **骁龙 Hexagon NPU** 支持骁龙 8 Elite、8 Elite Gen 5 和 8 Elite Gen 6。下方的 NPU 跑分仅适用于相应设备。
- **联发科天玑（实验性）** 使用标准 GGUF。应用识别到联发科设备后会跳过 Hexagon 探测，根据设备和模型选择 Vulkan GPU 或 CPU。目前未接入 NeuroPilot，尚无 MT6991 的性能和稳定性保证。

<table align="center">
  <tr>
    <td align="center" valign="top">
      <video src="https://github.com/user-attachments/assets/a480de5e-ef97-4c89-9f45-7c6cbf2c29e1" width="180" controls muted loop playsinline></video>
    </td>
    <td align="center" valign="top">
      <video src="https://github.com/user-attachments/assets/03cb02a2-f94d-418e-ae91-20e0b6da3f31" width="180" controls muted loop playsinline></video>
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
      <a href="https://github.com/user-attachments/assets/04808bb8-9cc6-42f6-bc0f-78fcf0fc454e"><img src="https://github.com/user-attachments/assets/04808bb8-9cc6-42f6-bc0f-78fcf0fc454e" width="100%" alt="App 内文生图" /></a>
    </td>
    <td width="280" align="center">
      <a href="https://github.com/user-attachments/assets/da987639-8818-4434-8b31-c8fbf861dcaa"><img src="https://github.com/user-attachments/assets/da987639-8818-4434-8b31-c8fbf861dcaa" width="100%" alt="MOSS-Image 生成的海报" /></a>
   
  </tr>
</table>

---

## 核心

- 🧠 **端侧大 MoE 专家卸载**
  专家权重外置闪存、按需流式加载进 HTP

- ⚡ **预取专家调度**
  跨层预测下一层专家并提前预取，命中先算、未命中并行加载

- 🎯 **DFlash2 / DSpark 投机采样**
  DFlash / DFlash2 块并行草稿与半自回归 DSpark，端侧量化适配并与专家调度协同

- 🔄 **弹性专家缓存与防掉帧**
  逐层独立 Slab 专家池支持响应 Android 内存压力实时缩容/扩容（~10 ms 释放 GB 级内存），叠加自适应 DMA 节流平滑 UI 帧率

- 📦 **专家打包工具链**
  打包专家权重，输出 HTP tiled 布局。

- 💾 **权重存取优化**
  逐层混合精度量化 + 专家连续重排，减少闪存分散读。

---

## 支持的模型

| 模型 / Model | 规模 / Scale | 权重大小 | 说明 / Notes |
|---|---|---|---|
| **Qwen4-35B-A3B**（[Q2_K](https://www.modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q2k) / [Q3_K Compact](https://www.modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q3k-compact) / [Q4_0](https://www.modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q4_0)） | 35B 总参 / 3B 激活 | ~25.0G / ~28.4G / ~32.8G | 默认主线模型， 支持1M 上下文，Dflash2 |
| **Qwen3.5-35B-A3B**（[Q2_K](https://modelscope.cn/models/fengerhu1/Qwen3.5-35B-A3B-gguf-hexagon-q2k) / [Q3_K_M](https://modelscope.cn/models/fengerhu1/Qwen3.5-35B-A3B-gguf-hexagon-q3km) / [Q4_K_M](https://modelscope.cn/models/fengerhu1/Qwen3.5-35B-A3B-gguf-hexagon)） | 35B 总参 / 3B 激活 | ~14.9 GB / ~20.2 GB / ~24.9 GB | 视觉 + 文本，LES + DSpark（Q4_0） |
| **[Qwen3-30B-A3B](https://www.modelscope.cn/models/fengerhu1/Qwen3-30B-A3B-gguf-hexagon)** | 30B 总参 / 3B 激活 | ~20.3G | 文本，LES + 外置专家 |
| **[Sage-A1.5 35B-A3B](https://www.modelscope.cn/models/fengerhu1/Sage-A1.5-gguf-hexagon)** | 35B 总参 / 3B 激活 | ~24.9G | 视觉 + 文本（agentic），LES + DSpark（Q4_0） |
| **[Qwen3系列](https://www.modelscope.cn/models/Qwen/Qwen3-4B-GGUF)** | 0.6 / 1.7 / 4 B | 0.64 / 1.83 / 2.5 G | `qwen3`，文本 |
| **[Qwen3-VL系列](https://www.modelscope.cn/models/Qwen/Qwen3-VL-4B-Instruct-GGUF)** | 2 / 4 B | ~1.9 / 3.3 G | `qwen3vl`，视觉 + 文本|
| DFlash / DFlash2 / DSpark 系列 | — | ~0.23–0.43 G | 投机采样（`dflash` / `dflash2` / `dspark`） |
| **[MOSS-Image FP16 / Q4](https://www.modelscope.cn/models/fengerhu1/moss-image-hexagon)** | 5B DiT + 9B TE | ~3.6–9.6 G | 文生图，fp16 / Q4_K_M，与对话共用文本编码器 |


模型架构覆盖 `qwen4`、`qwen35moe`、`qwen3`/`qwen3moe`/`qwen3next`、`qwen3vl`/`qwen3vlmoe`、`dflash`、`minicpm` 系列，以及 llama.cpp 其余常见架构。

---


## 性能数据

> 📱 **Snapdragon 8 Elite Gen 6（Hexagon v85）** · **Snapdragon 8 Elite Gen 5（Hexagon v81）** · **Snapdragon 8 Elite（Hexagon v79）**（以下 Qwen4 实测均开启 `O_DIRECT=1`，0 SSR）

| 模型 | 配置 | SoC | 场景 / 上下文 | Prefill (token/s) | Decode (token/s) |
|---|---|---|---|---:|---:|
| **Qwen4-35B-A3B** | Q2_K（Fast-LES-Q4_0 + DFlash2 Q4_0，`W=192`） | 8 Elite Gen 6 (NPU) | `pp4096` / 贪心投机 | **767.8** | **61.2** |
| **Qwen4-35B-A3B** | Q3_K Compact + DFlash2 Q4_0（`W=140`） | 8 Elite Gen 6 (NPU) | 交互投机 / 贪心投机 | **606.0** | **58.1** / 54.2 |
| **Qwen4-35B-A3B** | Q4_0 + DFlash2 Q4_0（`W=104`） | 8 Elite Gen 6 (NPU) | 交互投机 / 贪心投机 | **417.7** | **43.3** / 39.0 |
| **Qwen4-35B-A3B** | Q2_K（128K `Q8_0` KV） | 8 Elite Gen 6 (NPU) | `pp8192` / `pp16384` | **626.2** / **570.6** | — |
| **Qwen4-35B-A3B** | Q2_K（Fast-LES-Q4_0 + DFlash2 Q4_0，`W=192`） | 8 Elite Gen 5 (NPU) | 交互投机 / 中文代码 | **509.3** | **76.7** / 58.3 |
| **Qwen4-35B-A3B** | Q3_K Compact + DFlash2 Q4_0（`W=128`） | 8 Elite Gen 5 (NPU) | `pp4096` / 交互投机 | **381.1** | **52.6** |
| **Qwen4-35B-A3B** | Q4_0 + DFlash2 Q4_0（`W=96`） | 8 Elite Gen 5 (NPU) | 交互投机 / 贪心投机 | — | **38.6** / 35.8 |
| **Qwen4-35B-A3B** | Q2_K（128K `Q8_0` KV，剩余 9.0 GiB 内存） | 8 Elite Gen 5 (NPU) | `pp8192` | **511.5** | — |
| **Qwen4-35B-A3B** | Q2_K，4 GB 低内存档位（无损瘦身） | 8 Elite Gen 5 (NPU) | 4 GB 预算 | — | **24.3** |
| **Qwen4-35B-A3B** | Q2_K，16 GB 与《原神》分屏并发（弹性缓存 + DMA 限流） | 8 Elite Gen 5 (NPU) | 分屏共存（0% 游戏掉帧） | — | **45.4** |
| **Qwen3.5-35B-A3B** | Q2_K tiled (imatrix)，LES + DFlash | 8 Elite Gen 5 (NPU) | 通用推理 | — | **29.8** |
| **Qwen3.5-35B-A3B** | Q2_K 标准 GGUF（12.3 GiB，文件映射纯 `mmap` 回退） | 16 GB 手机 (CPU) | 通用推理 | 3.9 | **0.68–1.51** |
| MiniCPM-V 4.7 35B-A3B | Q2_K tiled，LES + DSpark | 8 Elite Gen 5 (NPU) | 41 tok | 24.57 | **31.1–31.2** |
| MiniCPM-V 4.7 35B-A3B | Q3 tiled，LES + DSpark | 8 Elite (NPU) | 41 tok | 22.02 | 17.98 |
| Qwen3-VL-4B-Instruct | Q4_K_M（Hexagon NPU / Vulkan GPU / ARM CPU） | 8 Elite Gen 5 | 通用推理 | 355.3 / — / 42.9 | **22.57** / **19.4–22.4** / **8.41** |
| Qwen3-VL-4B-Instruct | Q4_K_M | 8 Elite (NPU) | 512 tok | 1013.74 | 18.13 |

> 说明：0-spill HVX 内核结合 2.5 GiB 磁盘 KV 快照（恢复提速 **3.5×–10.5×**）与多轮 `<think>` 剥离 **100% 前缀缓存复用**，显著提升长文档与多轮对话响应速度（详见[Prefill 与 KV 复用诊断说明](docs/prefill-kv-reuse-diagnostics.md)）；弹性专家缓存可在系统内存承压时约 **10 ms** 瞬时回收 **1.85–5.60 GiB** 专家池并保持 100% 逐位一致输出；16 GB 手机与《原神》分屏并发推理仍维持 **45.4 tok/s** 且游戏侧 **0% 掉帧**。

---

## 文生图性能

> 📱 Snapdragon 8 Elite（Hexagon HTP），MOSS-Image FP16，端到端耗时含文本编码与 VAE 解码。

| 分辨率 | 步数 | 端到端耗时 | 每步 | 单位效率 |
|---|---|---:|---:|---:|
| 256 × 256 | 4 | **10 s** | 2.5 s | 38.1 s/(Mpx·step) |
| 768 × 1024 | 8 | **100.1 s** | 12.5 s | **15.9 s/(Mpx·step)** |

---

## 快速开始

三步：**装 App → 下模型 → 开跑**。App 默认已配置为 Hexagon NPU 最优参数（自动按设备内存选择窗口配置 + DFlash2 / DSpark 投机采样 + **默认开启弹性专家缓存**），开箱即用；也可在设置页调整内存预算、上下文长度（最高 128K）与**自适应 DMA 防掉帧**。


### 1. 安装 App

从 [Releases](https://github.com/IPADS-SAI/Mobiinfer-Android/releases) 下载最新 Android APK 并安装（首次需在「设置 → 应用 → 安装未知应用」中允许来源）。


```bash
adb install -r MobiInfer-Android-<version>.apk
```

### 2. 下载模型权重

打开 **模型管理**，选择与设备匹配的模型并点击 **下载**。建议使用 Wi-Fi，并按页面显示的下载大小预留额外空间。

- **骁龙 Hexagon** 可选择 Qwen4-35B-A3B 的 NPU 整包。应用从 ModelScope 下载主模型、草稿模型和分层专家权重，并按 `SHA256SUMS` 校验。不同版本提供的量化档位可能不同。
- **天玑** 建议先用默认的 **Qwen3-VL-4B (Q4_K_M)** 测试短对话。选择 Qwen4-35B-A3B 时，应用会下载 [Q2_K 标准单文件](https://modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-q2k/files)（约 23.8 GB，仅文本）。在 16 GB 手机上，该文件超过 Vulkan 的内存预算，通常由 CPU 通过文件映射（`mmap`）读取，推理可能很慢。
- **Hugging Face 镜像** 若直连 `huggingface.co` 较慢或不可用，可在模型管理页顶部的 **Hugging Face 镜像** 设置中选择 `hf-mirror.com` 或填写自定义 HTTPS 镜像端点（默认使用官方源 `huggingface.co`）。开启镜像后，所有含 Hugging Face 下载源的模型（含主权重、`mmproj`/草稿、bundle 分片与清单、`extraFiles`、HF 直链及残差适配器）会优先通过该镜像下载，仅在镜像失败时才回退 ModelScope 等备选源；无 Hugging Face 下载源的模型不受影响。

### 3. 开跑

下载完成后，选中模型并开始对话。支持视觉输入的模型还可以附图提问。要确认实际使用的后端，请在模型加载完成后查看诊断日志中的 `Ready: … on CPU` 或 `Ready: … on GPU_VULKAN` 等记录。反馈兼容性问题时，请附上机型、应用版本、模型、实际后端、上下文长度和性能自测结果，隐去私人内容。

### 交流与问题反馈
MobiInfer正在持续迭代中，欢迎大家加入**内测微信群**向我们反馈问题，也欢迎大家交流端侧技术。

<img width="450" height="680" alt="image" src="https://github.com/user-attachments/assets/390f8f47-2312-4228-871b-9fb71e28e210" />

---

## 致谢与许可

- [llama.cpp](https://github.com/ggml-org/llama.cpp) 与 [llama.cpp-omni](https://github.com/OpenBMB/llama.cpp-omni)
- [MiniCPM-V-Apps](https://github.com/OpenBMB/MiniCPM-V-Apps) — Android App 上游 / Android app upstream
- [Qualcomm Snapdragon Toolchain](https://github.com/snapdragon-toolchain)
- MiniCPM-V 系列模型 / MiniCPM-V model family

遵循 Apache License 2.0，并附商用附加条款：商用须与版权方另行签订商业合作协议，
联系方式 fengerhu1@sjtu.edu.cn。详见 [LICENSE](LICENSE)；本项目基于 llama.cpp 等第三方组件，
其许可证与归属声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
