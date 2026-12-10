<div align="center">

<h1 align="center">
  <img src="Android-App/MobiInfer-Android/app/src/main/res/mipmap-xxxhdpi/ic_launcher.webp" width="64" height="64" alt="MobiInfer App 图标" />
  MobiInfer · Android
</h1>


**在手机上本地运行 35B 级 MoE 大模型**

[![Release](https://img.shields.io/badge/release-v0.4.8-blue)](https://github.com/IPADS-SAI/Mobiinfer-Android/releases)
[![Platform](https://img.shields.io/badge/platform-Android%20%7C%20Snapdragon-3DDC84)](#)
[![Backend](https://img.shields.io/badge/backend-Hexagon%20NPU%20(HTP)-blue)](#)
[![Base](https://img.shields.io/badge/built%20on-llama.cpp--omni-orange)](#)
[![License](https://img.shields.io/badge/license-Apache--2.0%20%2B%20commercial%20terms-lightgrey)](LICENSE)

中文 | [English](README_EN.md)

</div>

---

## 最新动态

- [2026.12.10] 🚀 **Qwen4-35B-A3B（Q2_K）成为默认主线模型**：骁龙 8 Elite Gen5 实测解码达 **34.1 tok/s**、长上下文 Prefill 达 **253–509 tok/s**；新增**弹性专家缓存**（内存承压时 ~10 ms 回收 GB 级内存）与**自适应 DMA 防掉帧**；Qwen3.5-35B-A3B（Q2_K imatrix）解码提升至 **29.8 tok/s**
- [2026.12.04] 🔥 **Day-0 适配 Qwen4-35B-A3B**，可在 App 内下载模型并使用 Hexagon NPU 本地推理
- [2026.11.24] 📦 发布 **MobiInfer-Android v0.4.7**，Qwen3.5-35B-A3B 三档精度可选，最小 15.1 GB
- [2026.11.23] 🚀 发布 **MobiInfer-Android v0.4.6**，Q2 tiled 专家包让 35B-A3B 解码达到 31.1 tok/s
- [2026.11.11] 🚀 发布 **MobiInfer-Android v0.4.5**，MiniCPM-V 4.7 解码 23.3 tok/s，可与其他 App 并行推理
- [2026.11.02] 🎨 支持 **MOSS-Image 端侧文生图**，9B TE + fp16 5B DiT 在 Hexagon NPU 上运行

<details>
<summary>更早的更新</summary>

- [2026.10.29] 🛠️ 发布 **MobiInfer-Android v0.3.1-alpha**，改进 Hexagon 内存布局与加载超时处理，补充 v73 skel，并增强映射失败和调试日志诊断。
- [2026.10.22] 🔥 **Day-0 适配** InternScience 最新 **Sage-A1.5 35B-A3B** 在手机上的运行，支持 41 层专家从 HTP tiled 包流式加载。
- [2026.10.19] 🛠️ 支持 Qwen3-30B-A3B / Qwen3.5-MoE-35B-A3B，MoE 专家可走外置槽位与 LES。
- [2026.10.17] 🚀 发布 **MobiInfer-Android v0.1**，支持模型管理、一键下载和端侧 NPU 推理。

</details>

---

## 介绍

> **一台骁龙手机，用 NPU 跑 35B-A3B 级 MoE 大模型**

MobiInfer-Android 引入完整的 **Qualcomm Hexagon NPU 后端**，打通了**端侧大 MoE 模型**的完整链路：专家权重常驻闪存、按需流式加载到 NPU、用前瞻调度掩盖 I/O 延迟，再叠加 **DFlash2 / DSpark 投机采样**与**弹性专家缓存**进一步提速并兼顾系统内存。

仓库提供[Android 应用安装包](https://github.com/IPADS-SAI/Mobiinfer-Android/releases)和源码（`Android-App/`），安装后即可在手机上直接使用。

**支持的设备**


| 搭载芯片 | 手机型号 |
|--|--|
| 骁龙8 Elite | 一加13、红米K80 Pro、小米15 / 小米15 Ultra、真我GT7 Pro、iQOO 13、红魔11S Pro、荣耀Magic7系列、iQOO Neo10 Pro+ |
| 骁龙8 Gen5 | 一加Ace 6T、iQOO Z11 Turbo、vivo S50 Pro mini、Redmi K100 Pro、真我GT8、联想拯救者Y70、STEPX Neo 先行版 |
| 骁龙8 Elite Gen5 | 小米17系列（含Pro/Pro Max/Ultra）、一加15、真我GT8 Pro、红米K90 Pro Max、iQOO 15、荣耀Magic8系列、三星Galaxy S26系列、红魔游戏手机、vivo X300系列 |

<p align="center">
  <a href="https://github.com/user-attachments/assets/04808bb8-9cc6-42f6-bc0f-78fcf0fc454e"><img src="https://github.com/user-attachments/assets/04808bb8-9cc6-42f6-bc0f-78fcf0fc454e" width="23%" alt="App 内文生图" /></a>
  <a href="https://github.com/user-attachments/assets/da987639-8818-4434-8b31-c8fbf861dcaa"><img src="https://github.com/user-attachments/assets/da987639-8818-4434-8b31-c8fbf861dcaa" width="23%" alt="MOSS-Image 生成的海报" /></a>
  <img src="Android-App/assets/screenshoot/index.jpg" width="23%" alt="MobiInfer 首页" />
  <img src="Android-App/assets/screenshoot/setting.jpg" width="23%" alt="MobiInfer 设置页" />
</p>

---

## 核心

- 🚀 **原生 Hexagon NPU 后端**
  HVX/HMX 张量核、Flash-Attention、Gated Delta Net、DMA 队列与多设备切分

- 🧠 **端侧大 MoE 专家卸载**
  专家权重外置闪存、按需流式加载进 HTP

- ⚡ **LES 前瞻专家调度**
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
| **[Qwen4-35B-A3B](https://www.modelscope.cn/models/fengerhu1/Qwen4-35B-A3B-gguf-hexagon-q2k)** | 35B 总参 / 3B 激活 | ~24.8G / ~28.3G | 默认主线模型，文本，Q2_K（默认）/ Q3_K Compact，40 层 tiled 专家 + LES + DFlash2 |
| **[Qwen3.5-35B-A3B](https://www.modelscope.cn/models/fengerhu1/Qwen3.5-35B-A3B-gguf-hexagon-q2k)** | 35B 总参 / 3B 激活 | ~15.1G / ~20.4G / ~25.1G | 视觉 + 文本，Q2_K / Q3_K_M / Q4_K_M（imatrix），LES + DFlash |
| **[MiniCPM-V 4.7 35B-A3B](https://www.modelscope.cn/models/fengerhu1/MiniCPM-V-4.7-35B-A3B-gguf-hexagon)** | 35B 总参 / 3B 激活 | ~12.1G / ~19.3G | 多模态（视觉 + 文本），Q2_K（纯文本）/ Q3，LES + DSpark |
| **[Qwen3-30B-A3B](https://www.modelscope.cn/models/fengerhu1/Qwen3-30B-A3B-gguf-hexagon)** | 30B 总参 / 3B 激活 | ~20.3G | 文本，LES + 外置专家 |
| **[Sage-A1.5 35B-A3B](https://www.modelscope.cn/models/fengerhu1/Sage-A1.5-gguf-hexagon)** | 35B 总参 / 3B 激活 | ~24.6G | 视觉 + 文本（agentic），LES + 外置专家 |
| **[Qwen3系列](https://www.modelscope.cn/models/Qwen/Qwen3-4B-GGUF)** | 0.6 / 1.7 / 4 B | 0.64 / 1.83 / 2.5 G | `qwen3`，文本 |
| **[Qwen3-VL系列](https://www.modelscope.cn/models/Qwen/Qwen3-VL-4B-Instruct-GGUF)** | 2 / 4 B | ~1.9 / 3.3 G | `qwen3vl`，视觉 + 文本|
| DFlash / DFlash2 / DSpark 系列 | — | ~0.23–0.43 G | 投机采样（`dflash` / `dflash2` / `dspark`） |
| **[MOSS-Image FP16 / Q4](https://www.modelscope.cn/models/fengerhu1/moss-image-hexagon)** | 5B DiT + 9B TE | ~3.6–9.6 G | 文生图，fp16 / Q4_K_M，与对话共用文本编码器 |


模型架构覆盖 `qwen4`、`qwen35moe`、`qwen3`/`qwen3moe`/`qwen3next`、`qwen3vl`/`qwen3vlmoe`、`dflash`、`minicpm` 系列，以及 llama.cpp 其余常见架构。

---


## 性能数据

> 📱 **Snapdragon 8 Elite Gen5（Hexagon v81）**：Qwen4-35B-A3B（Q2_K + DFlash2 Q4_0）与 Qwen3.5-35B-A3B（Q2_K imatrix + DFlash）在 vivo 16 GB 样机（App 开箱默认配置、单 HTP0、纯文本）实测；MiniCPM-V 4.7 在 iQOO 15 Ultra / vivo 样机实测。
> 📱 **Snapdragon 8 Elite（Hexagon v79）**：OnePlus 13（HTP0 + HTP1），纯文本实测，128-token 输出。

| 模型 | 配置 | SoC | Prompt长度 | Prefill (token/s) | Decode (token/s) |
|---|---|---|---|---:|---:|
| **Qwen4-35B-A3B** | Q2_K tiled，LES + DFlash2 (Q4_0) | 8 Elite Gen5 | 77 | 60.1 | **34.1** |
| **Qwen4-35B-A3B** | 同上，开启弹性专家缓存（Dynamic Window + Slab） | 8 Elite Gen5 | 77 | — | **33.3–34.5** |
| **Qwen4-35B-A3B** | Q2_K tiled，LES + HMX 分块 Prefill（冷启动） | 8 Elite Gen5 | 1224 | **253.1** | — |
| **Qwen4-35B-A3B** | Q2_K tiled，HMX 分块 Prefill（长上下文） | 8 Elite Gen5 | 3340 | **462.9–509.0** | — |
| **Qwen3.5-35B-A3B** | Q2_K tiled (imatrix)，LES + DFlash | 8 Elite Gen5 | — | — | **29.8** |
| MiniCPM-V 4.7 35B-A3B | Q2_K tiled，LES + DSpark | 8 Elite Gen5 | 41 | 24.57 | **31.1–31.2** |
| MiniCPM-V 4.7 35B-A3B | 同上，App 前台运行时 | 8 Elite Gen5 | 41 | — | 29.2 |
| MiniCPM-V 4.7 35B-A3B | Q3 tiled，H+2 跨层流水 + O_DIRECT + DSpark3 | 8 Elite Gen5 | 260 | 38.5 | 23.3 |
| MiniCPM-V 4.7 35B-A3B | 同上，其他 App 前台运行时 | 8 Elite Gen5 | 260 | — | 21.3–21.8 |
| MiniCPM-V 4.7 35B-A3B | Q3，LES + DSpark | 8 Elite | 41 | 22.02 | 17.98 |
| MiniCPM-V 4.7 35B-A3B | Q3，LES + DSpark | 8 Elite | 512 | 94.28 | 13.65 |
| Qwen3-VL-4B-Instruct | Q4_K_M | 8 Elite | 512 | 1013.74 | 18.13 |

> 说明：Qwen4 弹性专家缓存可在系统内存紧张时约 **10 ms** 瞬时回收 **1.85–5.60 GiB** 专家池并保持 100% 逐位一致输出；MiniCPM-V 4.7 并发口径为微信、桌面、系统常驻服务运行中复测（未 force-stop），DSpark 接受率 83%。

---

## 文生图性能

> 📱 Snapdragon 8 Elite（Hexagon HTP），MOSS-Image FP16，端到端耗时含文本编码与 VAE 解码。

| 分辨率 | 步数 | 端到端耗时 | 每步 | 单位效率 |
|---|---|---:|---:|---:|
| 256 × 256 | 4 | **10 s** | 2.5 s | 38.1 s/(Mpx·step) |
| 768 × 1024 | 8 | **100.1 s** | 12.5 s | **15.9 s/(Mpx·step)** |

---

## 快速开始

三步：**装 App → 下模型 → 开跑**。App 默认已配置为 Hexagon NPU 最优参数（自动按设备内存选择窗口配置 + DFlash2 / DSpark 投机采样），开箱即用；也可在设置页开启**弹性专家缓存**与**自适应 DMA 防掉帧**。


### 1. 安装 App

从 [Releases](https://github.com/IPADS-SAI/Mobiinfer-Android/releases) 下载最新 Android APK 并安装（首次需在「设置 → 应用 → 安装未知应用」中允许来源）。


```bash
adb install -r MobiInfer-Android-<version>.apk
```

### 2. 下载模型权重 (~24.8 GB)

打开 App → **模型管理 / Model Manager** → 默认推荐选择 **Qwen4-35B-A3B (Q2_K, NPU)** → **下载 / Download**。App 会从 ModelScope 拉取整包（主模型 + DFlash2 Q4_0 草稿 + 40 层 tiled 专家，约 **24.8 GB**），并按 `SHA256SUMS` 逐一校验。建议 Wi‑Fi，预留约 25 GB 可用空间（如需视觉多模态或更小体积，也可选 **Qwen3.5-35B-A3B** 或 **MiniCPM-V 4.7**）。


### 3. 开跑

下载完成后，在 **模型管理** 中选中该模型进入对话，直接输入文字，或附图提问。


---

## 常用开关

| 开关 / Flag | 作用 / Purpose |
|---|---|
| `--moe-experts PATH` | 专家目录 / 清单路径（专家主体路由的 MoE） |
| `--moe-slot-bank N` | 每层常驻路由专家槽位数 |
| `--moe-k-prefill N` | prompt eval 阶段的 top-k |
| `--moe-k-decode N` / `--moe-k-decode-cycle 8,4` | 生成阶段的 top-k（可周期切换） |
| `--device HTP0,...` | 选择 Hexagon 设备 / 会话（Hexagon 在 `-ngl` 语义上等同 GPU） |
| `--split-mode layer\|tensor` | 跨会话层切分 / 跨物理核张量切分 |
| `-ngl N` / `--load-mode` | 卸载层数 / 加载模式（`auto`/`none`/`mmap`/`mlock`/`dio`） |
| `speculative.type = dspark` | 启用 DSpark 投机采样 |

Hexagon 环境变量（`GGML_HEXAGON_DEVICES` / `GGML_HEXAGON_POWER_MODE` / `GGML_HEXAGON_PROFILE` / `GGML_HEXAGON_OPFILTER` 等）见骁龙后端文档。

---

## 仓库结构

```
Android-App/               安卓App源码
ggml/src/ggml-hexagon/     Hexagon 后端宿主侧（调度、多设备、DMA）+ htp/（DSP 侧 HVX/HMX 内核）
src/llama-moe-slot.*       MoE 专家槽位运行时：预取、调度、I/O 线程池、诊断计数
src/llama-moe-experts.*    外置专家清单与加载
src/models/qwen35moe.cpp   Qwen3.5/3.6 MoE（含 MiniCPM-V 4.7 35B-A3B）
src/models/dflash.cpp      DFlash / DSpark 草稿模型
common/speculative.cpp     投机采样（DSpark 适配）
tools/moe/                 专家提取 / 剥离 / 打包工具
docs/backend/snapdragon/   骁龙构建、运行、多设备文档
docs/les/                  LES 前瞻专家调度说明（中英）
```


---

## 致谢与许可

- [llama.cpp](https://github.com/ggml-org/llama.cpp) 与 [llama.cpp-omni](https://github.com/OpenBMB/llama.cpp-omni)
- [MiniCPM-V-Apps](https://github.com/OpenBMB/MiniCPM-V-Apps) — Android App 上游 / Android app upstream
- [Qualcomm Snapdragon Toolchain](https://github.com/snapdragon-toolchain)
- MiniCPM-V 系列模型 / MiniCPM-V model family

遵循 Apache License 2.0，并附商用附加条款：商用须与版权方另行签订商业合作协议，
联系方式 fengerhu1@sjtu.edu.cn。详见 [LICENSE](LICENSE)；本项目基于 llama.cpp 等第三方组件，
其许可证与归属声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
