# MobiInfer · Android App

[English](README.md) | **中文**

**MobiInfer-Android** 自带的端侧 **Android** App。可**完全本地**在高通 **Hexagon NPU（HTP）** 上运行大型多模态模型——无服务器，数据不出设备。

> 部署与安装见仓库根目录的 **[部署指南 / DEPLOY.md](../DEPLOY.md)**；引擎能力与架构见 **[README](../README.md)**。

---

## 当前能力

| 能力 | 状态 |
| --- | --- |
| 完全端侧推理 | ✅ 无远程服务器，全部在手机上运行 |
| **高通 Hexagon NPU（HTP）**加速 | ✅ 语言模型 **和** 视觉编码器都跑在 NPU |
| **MiniCPM-V 4.7 35B-A3B**（MoE）端侧运行 | ✅ 路由专家按需从闪存流式加载（LES） |
| **DSpark** 投机采样 | ✅ Q8_0 草稿，默认最多 3 个草稿 token（默认启用） |
| 多模态输入 | ✅ 文本对话 + 图片问答 |
| App 内 **模型管理** | ✅ 从 ModelScope 下载整包并按 `SHA256SUMS` 校验 |
| Qwen3-VL-4B（HTP） | ✅ 作为第二个模型提供 |

> 注意：部分视觉算子（如位置编码插值 `UPSCALE`）当前回落到 CPU。本分支仅以 Hexagon **v79**（已验证）为目标；v73+ 虽可构建但未在此分支验证。

## 支持的模型

本 NPU 分支在 **模型管理** 中提供两个条目（上游 demo 的其它变体已刻意不在此提供）：

| 模型 | 量化 | 体积 | 说明 |
| --- | --- | --- | --- |
| **MiniCPM-V 4.7 35B-A3B** | Q3（混合，tiled 专家） | **~17 GB** | 主线目标。MoE 专家从闪存流式加载；需 Hexagon v79 + ≥12 GB 内存 |
| **Qwen3-VL-4B-Instruct** | Q4_K_M | ~3.3 GB | 视觉语言模型；语言 + 视觉均在 HTP |

4.7 整包**不是单个 GGUF**，而是常驻主模型 + padding 过的 F16 `mmproj` + Q8_0 DSpark 草稿 + 40 层 tiled 专家文件：

```text
files/models/minicpm-v-4_7/
├── minicpm47-les-hexagon.gguf                     # 主模型（不含路由专家）
├── mmproj-MiniCPM-V-4_7-real-f16-pad4320.gguf     # 视觉编码器（F16）
├── dspark-MiniCPM-V-4_7-q8_0.gguf                 # DSpark 草稿（Q8_0，必需）
└── experts-htp-tiled/
    ├── manifest.json
    └── layer_000.bin ... layer_039.bin
```

主模型与 `experts-htp-tiled/` 必须来自同一整包；不匹配或专家文件缺失会导致加载失败。

## 环境要求

- 高通骁龙设备，**Hexagon v79** NPU
- Android 8.0 (API 26)+，**arm64-v8a**
- **≥ 12 GB 内存**（4.7 35B-A3B 已验证于 12 GB 设备）
- **≥ 17 GB 可用快速（UFS）存储**——专家按需从闪存读取
- 首次下载约 17 GB 模型建议 Wi‑Fi

## 安装与运行

预编译 APK 发布在父仓库的 [Releases](https://github.com/IPADS-SAI/Mobiinfer-Android/releases)。安装后，在 App 内 **模型管理** 下载模型，即可开始对话。

完整步骤（含手动侧载、命令行运行、性能数据、故障排查）见 **[../DEPLOY.md](../DEPLOY.md)**。

### 聊天模型的本地 API 密钥

在**本地 API 服务**中输入密钥并点**启动**，应用会用 Android Keystore 加密保存密钥，并将其排除在备份之外。重启后留空即可沿用。切换局域网访问时密钥保持不变。

要更换密钥，请先停止服务，再输入新密钥并点**启动**。输入框右侧的 × 会先清除新输入的内容，框内为空时点 × 才会删除已保存的密钥。没有保存记录且输入框为空时，服务允许未认证的请求。如果无法保存或读取密钥，服务不会启动。

## 运行 Linux 命令

在 Android 8 及以上设备上，打开 **模型配置 → 语言模型 → 运行与连接 → Linux 终端**。
终端默认关闭。打开开关才会下载 Alpine Linux（4.05 MB），安装期间请停留在这个页面。无需下载模型，也无需手机 root。
安装完成后可以离线使用。关闭开关会停止当前命令，已安装的环境和工作区文件会保留。
输入 `cat /etc/alpine-release` 或 `printf 'one\ntwo\n' | grep two`，点 **运行**，阅读并确认权限提示。

每次运行都会在 `/workspace` 启动新的非交互式 Shell。该目录中的文件会保留，`cd` 和环境变量变更只对当前命令有效。
点 **停止** 即可取消。命令运行 60 秒或离开此页后也会自动停止。
每条命令最多 16 KiB（UTF-8），终端显示合并后的标准输出与错误输出的前 64 KiB，以及退出码。
**清空输出** 会保留文件。

**只运行你信任的命令。** 终端具有本应用的 Android 权限，可以访问网络以及聊天记录、设置和模型文件等应用数据。

### 让聊天中的 Agent 使用终端

安装完成后，可以打开默认关闭的 **允许 Agent 使用终端**。在应用内聊天时，试着让支持工具调用的模型执行 `pwd` 或读取 `/etc/alpine-release`。`linux_shell` 工具与手动终端共用工作目录。你可以逐条检查命令并决定允许或拒绝。模型会收到退出状态和最多 4,000 个字符的输出。每次对话请求仍受现有工具限制，每轮最多 3 次调用，最多 3 轮，工具总计最多 45 秒。停止回复也会中止正在运行的命令。

点开回复上方的工具标签，可以查看每次调用的状态和耗时。命令失败时，应用会显示退出码或超时提示。重新加载历史对话后，工具标签会消失。仅凭模型写的“已执行”无法确认命令跑过。基础镜像带有 BusyBox 和 `apk`，没有预装 Python、Bash 或 Git。

**危险模式 · 全部允许** 需要单独确认。启用后，所有应用内聊天中的 Linux 命令都会自动执行。网页和文件中的内容可能诱导模型执行有害命令，请只在任务可信时开启。应用进程结束后，危险模式自动关闭。关闭 Agent 权限或终端总开关会中止 Agent 命令并撤销自动执行权限。重新开启终端时，Agent 权限仍然关闭。本地 HTTP API 不提供此工具。

## 端侧智能体互信与带宽感知协同

MobiInfer 内置默认**关闭**的端侧智能体密码学身份、互信配对与带宽准入层（`com.mobiinfer.demo.trust`），支持多台 Android 设备在可信 Wi-Fi 局域网、USB 共享网络、以太网或 Tailscale 组网下，于带宽充足且本机算力空闲时进行点对点本地 Agent 协同：

- **自认证身份与 Keystore 保护**：生成独立的 P-256 ECDSA 签名密钥对与 ECDH 加密密钥对，共同绑定为 `did:mobi:<40位十六进制>` 标识及对称 30 位安全校验码（Safety Number）；私钥与信任账本通过 Android Keystore AES-256-GCM 加密保存在 `noBackupFilesDir`，损坏时严格失败关闭，绝不静默重置身份。
- **签名配对、公钥钉扎与最小权限作用域**：通过带有效期的签名邀请（`SignedPairingInvite`）完成显式配对，按作用域（`ping_status`、`chat_query`、`task_delegate`、`profile_exchange`）最小化授权，强制钉扎对端公钥、支持签名校验的 DHCP 动态地址刷新（`SignedEndpointAnnouncement`）与即时吊销。
- **前向安全端到端加密与提示词注入隔离**：`POST /v1/mobi/a2a`（`PeerA2aLocalServer`，默认端口 `8089`）采用逐消息临时 P-256 ECDH + HKDF-SHA256 + AES-256-GCM 端到端加密与“先验签后解密”防重放窗口；所有对端输入与 `ask_peer_agent` 工具返回均封装在 `<untrusted_data source="peer:...">` 信封内，并在 `ToolOrchestrator` 中要求用户显式确认。
- **带宽与设备健康度准入（`PeerBandwidthGate`）**：默认拦截蜂窝网络、漫游与计费热点流量，结合实时 EWMA 吞吐率/RTT 采样识别弱网拥塞，并在低电量、发热降频、前台用户正在生成回复或 MoE 内存承压时自动延后跨端请求（或返回 `HTTP 503`）。

完整协议与安全规范见 **[../docs/peer-trust-and-identity.md](../docs/peer-trust-and-identity.md)**。

## 从源码构建

依赖：Android Studio（Giraffe+）、Android SDK + NDK `27.0.12077973`、CMake `4.1.2`（SDK）、Python 3.9 或更高版本、Hexagon SDK（`HEXAGON_SDK_ROOT` / `HEXAGON_TOOLS_ROOT`）。

首次打包会下载并校验 Linux 终端的三份依赖。版本、许可和离线缓存步骤见 [Linux 终端构建说明](MobiInfer-Android/tools/linux-shell/README.md)。

启用文生图构建前，请先初始化图像引擎子模块及其锁定的内层 `ggml`：

```bash
git submodule sync -- third_party/stable-diffusion.cpp
git submodule update --init --checkout -- third_party/stable-diffusion.cpp
git -C third_party/stable-diffusion.cpp submodule sync -- ggml
git -C third_party/stable-diffusion.cpp submodule update --init --checkout -- ggml

# 在 Android-App/MobiInfer-Android 下
export HEXAGON_SDK_ROOT=/path/to/hexagon-sdk/6.7.0.0
export HEXAGON_TOOLS_ROOT=$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/21.0.04
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

聊天 / MoE 推理引擎位于父仓库根目录，通过相对路径（`-DLLAMA_SRC`）直接引用。只有图像引擎（`third_party/stable-diffusion.cpp` 及其内层 `ggml`）使用 git 子模块；构建时 `tools/imagegen/prepare-sdcpp` 会将 `patches/sdcpp/` 重放到 `app/build/imagegen-source/` 下的独立副本，不改动子模块工作树。仅调试聊天 / MoE 时可传 `-PskipImageGen=1` 跳过图像引擎编译。

- Application ID / 包名：**`com.mobiinfer.demo`**
- 原生库：`libmobiinfer.so`（聊天/MoE 宿主驱动 + `libggml-htp-v*.so` DSP skel；可用 `-PhtpSkels=v79` 选择版本）及 `libimagegen.so` + `libstable-diffusion.so`（`libggml-htp-img-v73/v75/v79/v81/v85.so` DSP skel）

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| 路径 | 内容 |
| --- | --- |
| `MobiInfer-Android/` | Android 客户端（Kotlin + NDK） |
| `../`（仓库根目录） | 共享推理引擎（客户端通过 `-DLLAMA_SRC` 构建） |
| `docs/` | App 级基准数据 |
| `assets/` | 基准测试素材 |
