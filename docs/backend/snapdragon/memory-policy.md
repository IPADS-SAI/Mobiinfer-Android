# Hexagon 图像推理内存预算与作用域隔离架构设计

本文档定义外挂图像推理引擎（`stable-diffusion.cpp` 及其内嵌 `ggml-hexagon` 后端）在 Qualcomm Hexagon HTP 架构上的内存分块、容量上报、参数解析与进程内作用域隔离设计。

本文是 [Hexagon 后端开发指南](developer.md) 在内存管理与多引擎共存方向上的架构补充；所有配置披露项与生命周期语义均遵循 [MobiInfer 运行时兼容性与性能准入规范](../../mobiinfer-runtime-contract.md)。

---

## 1. 背景与根因分析

当移动应用在同一进程内同时承载 LLM 聊天推理引擎（主仓库 `libmobiinfer.so`）与扩散图像推理引擎（外挂 `libimagegen.so`）时，二者各自静态/独立链接了一份 `ggml-hexagon` 后端，但在底层共享同一个 Linux 进程环境与 Qualcomm FastRPC / SMMU 驱动栈。

在跨代际 Hexagon 平台上运行大参数量文本编码器与扩散主干（DiT）时，原实现存在三类相互叠加的结构性根因：

### 1.1 32-bit FastRPC / SMMU 紧窗口下的大单块碎片冲突
- 早期与中代 Hexagon 架构（`arch < 79`）的单个 HTP 会话及其内核 SMMU `compute_cb` IOVA 地址空间受限于 32-bit 窗口（典型可用上限约 `3.0–3.8 GiB`）。
- 后端默认的静态权重单块上限（`opt_mbuf_static = 1024 MiB`）允许单个 `rpcmem` 权重缓冲区达到数百 MiB 乃至 `1 GiB`。当多块大权重与运行时共享内存、算子暂存缓冲交错映射时，32-bit 连续虚拟地址空洞被快速割裂，导致内核 `dma_buf_map_attachment` 返回 `EINVAL` 或 `fastrpc_mmap` 失败，即使系统物理内存（RAM）仍然充足。

### 1.2 容量上报常数与硬件虚拟地址窗口脱节
- `ggml_backend_hexagon_device_get_memory()` 在未显式设置 `opt_mbuf_total` 时固定上报 `4608 MiB`（`4.5 GiB`），完全无视当前 DSP 的实际架构版本与 `opt_vmem` 上限（例如 `v73` 默认 `opt_vmem = 3000 MiB`、`v75` 默认 `opt_vmem = 3200 MiB`）。
- 上层容量管理器（capacity manager）据此认为设备拥有 `4.5 GiB` 连续可用空间，从而在文本编码或扩散加载阶段持续将超过 32-bit 窗口承载力的权重与计算缓冲塞入同一会话，最终触发底层 SMMU 映射失败。

### 1.3 同进程跨引擎环境变量串配置
- 两套独立链接的 `ggml-hexagon` 后端共同读取进程级全局环境变量 `GGML_HEXAGON_MBUF`。
- 主聊天引擎在初始化时为满足大内存长上下文 KV 缓存需求，会写入进程全局的 `GGML_HEXAGON_MBUF`（例如 `512M,1536M,4G`）。一旦进程内先初始化过聊天引擎再启动图像引擎，图像引擎的静态单块上限会被静默抬升至 `1536 MiB`、总容量被强制改写为 `4096 MiB`：
  - 在 32-bit 紧窗口架构（`arch < 79`）上，过大的单块与总预算会进一步放大 SMMU 映射失败概率；
  - 在支持扩展寻址的高代际架构（`arch >= 81`）上，总预算又被反过来从 `4608 MiB` 压低至 `4096 MiB`，诱发 DiT 尾层权重每步反复驱逐与重传。

---

## 2. Hexagon 架构代际硬件约束矩阵

内存策略不应绑定特定终端机型，而应锚定在 Qualcomm Hexagon ISA / HTP 架构版本的**三条普适代际分界线**上：`arch < 75`、`arch < 79`、`arch > 79`。这三条分界线与主引擎现有的 `opt_vmem`、`kTightVmemArchThreshold = 79`、`opt_dma64` 判定保持严格同源。

| 架构约束维度 | `arch < 75` (`v73`) | `75 <= arch < 79` (`v75`) | `79 <= arch < 81` (`v79`) | `arch >= 81` (`v81 / v85`) | 硬件与后端依据 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DMA 扩展寻址 (`opt_dma64`)** | 关闭（32-bit 寻址） | 关闭（32-bit 寻址） | 关闭（32-bit 寻址） | **开启（36/40-bit 扩展映射）** | `opt_dma64 = (arch > 79)`；权重改走 `FASTRPC_MAP_FD_DELAYED_EXTENDED` |
| **单会话 DSP VA 上限 (`opt_vmem`)** | `3000 MiB` | `3200 MiB` (`HTP_OP_MAX_VMEM_DEFAULT`) | `3200 MiB` | `3200 MiB`（仅约束非扩展 32-bit 映射） | 后端默认 `vmem` 与运行时映射表边界 |
| **SMMU `compute_cb` 窗口特性** | 32-bit 紧窗口；延迟映射与立即映射共用窄 IOVA 空间 | 32-bit 紧窗口（`< 79`）；大块易受连续空洞碎片影响 | 宽延迟映射窗口（`>= 79`）；立即映射仍受 32-bit 上限约束 | 宽窗口 + 权重彻底移出 32-bit VA 空间 | 代际分水岭 `kTightVmemArchThreshold = 79` |
| **多会话支持 (`ndev`)** | 强制单会话（`ndev = 1`） | 支持多会话，单会话仍为紧窗口 | 支持多会话与扩展电源特性 | 支持多会话与扩展映射 | `arch < 75` 强制 `ndev = 1` |
| **外挂后端映射槽位数 (`HTP_MAX_MMAPS`)** | **64** | **64** | **64** | **64** | 外挂 `sdcpp` 中 `htp-ctx.h` 当前固定为 64（不同于主库的 512） |
| **FastRPC 失败后会话行为** | **会话可能毒化** | **会话可能毒化** | **会话可能毒化** | **会话可能毒化** | 详见 2.1 节，不可依赖“试探至失败再回退” |

### 2.1 为什么不能用“运行时撞墙探测”替代架构分档
- 后端代码中虽存在通过循环分配 pinned buffer 直至失败来测量上限的辅助逻辑（`ggml_hexagon_measure_max_vmem`），但在真机 FastRPC 会话探针中观察到**会话毒化现象**：一旦同一进程内发生过一次 `fastrpc_mmap` 映射失败（`err = 0x1` / SMMU 失败），即便随后完整执行 `fastrpc_munmap` 与 `rpcmem_free` 释放全部已有缓冲，后续在同一会话内重新映射也会在远低于正常上限的位置提前失败。
- 因此，内存窗口保护必须遵循**事前预防原则**：通过架构版本驱动的确定性默认配置将单块与总预算约束在安全区间内，而非事后捕获映射失败再降级重试。

---

## 3. 参数数学边界与架构默认档位推导

### 权重分组和文本编码预算

- `95-hexagon-weight-budget.patch` 将静态权重分组限制传入直接分配缓冲区的 `ModelManager`。分组按动态、静态两种上限中更小的值执行，计算缓冲区的上限不变。单张量必须连续存放，超过分组目标时单独分配并记录大小。例如 MOSS 的词嵌入需要 606.25 MiB。下文分块数量为估算值。
- 应用的 `SD_TE_CUT_STRIDE=24` 是首选值。Qwen3.5-9B Q4 的 24 层分段约需 3403 MiB。Hexagon 上报总容量小于 3584 MiB 时，每段最多取 12 层，保留调用方设置的更小值。该检查也适用于通过 `SD_HEXAGON_MBUF` 调低预算的设备。
- 原有 `imagegen_params` 的布局不变。原生调用方可通过 `imagegen_init_v2(params, moe, runtime_cfg)` 显式传参（原有 `imagegen_init_with_mbuf()` 保留作兼容转发）。更改已注册后端的配置需要重启进程。

### 3.1 `mbuf_static` 的双边夹逼约束（`arch < 79`）
在 32-bit 紧窗口架构下，单个静态权重缓冲区的上限 `mbuf_static` 同时受到两个方向的硬约束：

1. **上界约束（抗 32-bit 连续地址空间碎片）**：
   单块越大，分配器在剩余 32-bit VA 空间中找不到连续空洞的概率越高，导致尾部几百 MiB 地址空间无法利用。
2. **下界约束（不击穿外挂后端 `HTP_MAX_MMAPS = 64` 槽位上限）**：
   每增加一个独立 `rpcmem` 权重分块，就会消耗一个 DSP 映射表槽位。总槽位消耗必须满足：
   $$N_{\text{slots}} \approx \left\lceil \frac{M_{\text{weights}}}{\text{mbuf\_static}} \right\rceil + N_{\text{compute\_and\_ctrl}} \ll \text{HTP\_MAX\_MMAPS} \ (= 64)$$
   其中 $N_{\text{compute\_and\_ctrl}}$ 包含 opqueue 共享内存、fence、动态计算缓冲及中间激活缓冲（通常占 6–12 个槽位）。

在 32-bit 立即映射（`FASTRPC_MAP_FD`）独立进程对比基准下，不同分块粒度在单一 HTP 会话内的最大可映射总量与槽位占用呈现清晰的拐点：

| 单块粒度 | 最大连续可映射块数 | 可映射总容量 | 相对 ~500 MiB 大块增益 | 占 `HTP_MAX_MMAPS (64)` 比例 | 评估 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `606 MiB` | 6 | `3.552 GiB` | +4.1% | 9.4% | 碎片损耗明显 |
| `512 MiB` | 7 | `3.500 GiB` | +2.5% | 10.9% | 碎片损耗明显 |
| `499 MiB` | 7 | `3.413 GiB` | 基准 | 10.9% | 典型大权重块，利用率最低 |
| `300 MiB` | 12 | `3.516 GiB` | +3.0% | 18.8% | 收益有限 |
| `256 MiB` | 14 | `3.500 GiB` | +2.5% | 21.9% | 收益有限 |
| **`128 MiB`** | **31** | **`3.875 GiB`** | **+13.5% (+473 MiB)** | **48.4%** | **唯一同时满足最大容量与一半槽位余量的甜点** |
| `64 MiB` | 62 | `3.875 GiB` | +13.5% (+473 MiB) | 96.9% | 无额外容量收益，逼近 64 槽位上限 |

因此，在 32-bit 紧窗口架构（`arch < 79`）下，**`mbuf_static = 128 MiB`** 是兼顾连续空间利用率与槽位安全余量的最优默认值。

### 3.2 `default_reported_total` 与 `opt_vmem` / `dma64` 的对齐
当未显式指定 `mbuf_total`（即 `opt_mbuf_total == 0`）时，后端通过 `device_get_memory()` 向容量管理器上报的默认设备预算 `default_reported_total` 按以下原则推导：

- **`arch < 75` (`v73`)**：`opt_vmem = 3000 MiB`，扣除 opqueue / fence / 计算图暂存缓冲所需安全余量（约 `696 MiB`），默认上报 **`2304 MiB` (`2.25 GiB`)**，`mbuf_dyn = 256 MiB`，`mbuf_static = 128 MiB`。
- **`75 <= arch < 79` (`v75`)**：`opt_vmem = 3200 MiB`，扣除约 `640 MiB` 安全余量，默认上报 **`2560 MiB` (`2.50 GiB`)**，`mbuf_dyn = 256 MiB`，`mbuf_static = 128 MiB`。
- **`79 <= arch < 81` (`v79`)**：延迟映射 SMMU 窗口显著放宽，但未启用 `DMA64`（32-bit 活跃映射仍受 `opt_vmem = 3200 MiB` 约束）；默认上报 **`4096 MiB` (`4.00 GiB`)**，`mbuf_dyn = 512 MiB`，`mbuf_static = 512 MiB`，在保持 DiT 权重高常驻率的同时避免无界膨胀（如特定长图/高分辨率场景有压力，可通过覆写项快速校准）。
- **`arch >= 81` (`v81 / v85`)**：已启用 `DMA64` 扩展寻址，权重脱离 32-bit VA 争用；保持 **`4608 MiB` (`4.50 GiB`)**、`mbuf_dyn = 512 MiB`、`mbuf_static = 1024 MiB`，与既有行为**完全等价（零回归）**。

### 3.3 架构默认档位总表（单一真相源）

| 架构区间 | 代表架构版本 | `mbuf_dyn` | `mbuf_static` | `default_reported_total` | `default_vmem` | `default_dma64` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `arch < 75` | `v73` | `256 MiB` | `128 MiB` | `2304 MiB` | `3000 MiB` | `false` |
| `75 <= arch < 79` | `v75` | `256 MiB` | `128 MiB` | `2560 MiB` | `3200 MiB` | `false` |
| `79 <= arch < 81` | `v79` | `512 MiB` | `512 MiB` | `4096 MiB` | `3200 MiB` | `false` |
| `arch >= 81` | `v81 / v85` | `512 MiB` | `1024 MiB` | `4608 MiB` | `3200 MiB` | `true` |

> **性能影响说明**：
> - `arch >= 81` 参数一字未改，推理时延与驻留策略零变化；
> - `arch < 79` 将多张量分组目标降至 `128 MiB` 仅在模型加载阶段略微增加 `rpcmem_alloc` 与 `fastrpc_mmap` 调用次数（从 ~6 次增至 ~20–30 次，总计增加数毫秒级一次性开销）；推理热路径的算子内 DMA 搬运按张量行/分块粒度执行，不受外部 `rpcmem` 缓冲区切分影响。

### 3.4 动态计算缓冲 VMEM 上界、按 VAE 族自适应分块与空批优雅降级

在 `arch >= 81`（启用 `DMA64` 扩展寻址）设备上，静态权重通过扩展映射脱离 32-bit VA 空间，因此 `reported_total` 可设为 `4608 MiB` 或 `6144 MiB`；但**动态计算缓冲与算子中间激活仍映射在单会话 32-bit 非扩展 VMEM 窗口内**（`opt_vmem` 默认 `3200 MiB`，批处理上限 `b_vmem_max = opt_vmem - shm_size`）。当上层估算的 `mbuf_dyn` 逼近或越过 `opt_vmem`，或 3D Causal VAE（如 `wan_vae`）整图计算图被 `ggml_dyn_tallocr` 拆分为多个 `<= mbuf_dyn`、总和 `<= reported_total` 的分块时，单个横跨多块的算子会在空批检查时触发 `extra_vmem > b_vmem_max`。

外挂补丁 `102-hexagon-vmem-graceful-fail-and-vae-kind.patch`、`103-hexagon-submit-recovery.patch`、`104-hexagon-mmap-concurrency-and-reuse-safety.patch` 与 `tools/imagegen/image_policy.h`、`image_jni.cpp` 协同提供多层防线（仅作用于外挂图像后端，不改变主仓库聊天引擎）：

1. **后端 VMEM 硬夹紧**：`ggml_hexagon_resolve_memory_policy(..., effective_vmem)` 强制将 `mbuf_dyn` 夹紧至 `effective_vmem`（默认 `profile.default_vmem`，显式 `SD_HEXAGON_VMEM` 时取其值），并在触发夹紧时记录告警且在 `source` 中附加 `+fallback`。
2. **按模型 VAE 族的自适应空间分块**：新增只读 C ABI `sd_get_vae_kind_name()` / `imagegen_vae_kind()`，在每次 `nativeGenerate` 时从实时 `imagegen_ctx` 查询当前模型的 VAE 族（不跨模型进程级锁存），经 `imagegen_policy::resolve_vae_tiling_policy()` 结合 `min(mbuf_dyn, effective_vmem - 256 MiB)` 安全上界与可用 RAM 决议分块档位：
   - **2D VAE (`flux2` / `flux` / `kl`)**：沿用原有整图与分块阈值，保持既有行为不变；
   - **3D Causal VAE (`wan` 及 `hunyuan` / `ltxav` / `minimax_h3` / `mage` 等保守 3D 族)**：采用匹配 3D 卷积峰值激活内存的分级表（默认在 1024px 上优先落入 384px/576px 安全分块区间，避免触碰 32-bit VMEM 边界）。
3. **非终止空批超限、单次自动分块恢复与归一化前非有限值守卫**：
   - 外挂 `ggml-hexagon.cpp` 中 `ggml_hexagon_session::enqueue_op()` 在空批检查（`ggml_hexagon_eval_batch_fit()`，依次校验 `ops -> bufs -> tens -> vmem`）失败或缓冲映射/克隆失败时，不再调用 `GGML_ABORT`，而是输出含算子名、原因与 `vmem/bufs/tens/ops` 数值的结构化 `ERROR` 日志，调用 `op_batch->reset()` 清除空批头（含 `MDEV_GROUP`）且**保持 `sess->last_error` 不被污染**；
   - `ggml_backend_hexagon_graph_compute()` 随后调用 `sess->flush_sync()` 排空此前已下发批次，并返回 `GGML_STATUS_ALLOC_FAILED`（仅当 DSP 实际出错时返回 `GGML_STATUS_FAILED`），保证外层 `synchronize()` 不二次中止且当前 HTP 会话可直接复用；
   - `VAE::decode()` 在收到 `output.empty() && last_compute_status() == GGML_STATUS_ALLOC_FAILED` 时，自动调用 `runner_end()` 释放超限计算工作区，并在不丢弃已去噪 latent 的前提下，**最多执行一次**更小粒度的 `256px / overlap=0.25` 空间分块重试（仅当回退块尺寸严格小于上一次尝试时触发，对非分配类 `GGML_STATUS_FAILED` 不重试）；
   - **归一化钳位前原始 VAE 非有限值守卫**：在 `scale_tensor_to_0_1()` 将 `NaN` 钳位成纯白（`1.0`）之前，于 `VAE::validate_raw_decode_output()` 同时覆盖直出（direct）、时间分块与空间分块单块（per-tile fail-fast）路径；一旦检出任意 `NaN` / `±Inf` 原始值，立即记录非有限计数与首个索引、置 `GGML_STATUS_FAILED` 并返回失败（不触发无意义回退重试），杜绝静默输出纯白/偏色废图；合法有限近纯色图正常放行。
4. **提交/栅栏恢复与 DSP 64 槽位映射表安全加固**：
   - `103-hexagon-submit-recovery.patch` 抽离 `ggml-hexagon-submit.h` 统一栅栏记录/等待/规约恢复语义，并在 `wait_fence()` 校验空或过期的生产者事件指针/序号；
   - `104-hexagon-mmap-concurrency-and-reuse-safety.patch` 修复外挂 DSP `htp/main.c` 64 槽位映射表沿用 32 位位掩码（`uint32_t m_reuse` 与 `1 << i` 在 `i >= 32` 触发未定义行为并在 32-bit VMEM 驱逐时误释放在用映射）的结构性缺陷，改用 `htp/htp-mmap.h` 统一 `uint64_t` 位图与 `qurt_mutex_t` 锁保护并校验复用 `fd` 的 `size`/`flags` 一致性；同时将 Hexagon 权重缓冲排除出 `ModelManager::params_buffer_pool_`（由 `rpcmem_pool` 唯一托管），并在 `GGMLRunner` 重分配/收缩计算工作区前执行 `cut_cache_.fence()`，消除 `SD_DEFER_CUT_SYNC=1` 下的异步拷贝悬空读。

---

## 4. 系统架构与外挂补丁分层设计

由于 `stable-diffusion.cpp` 在本仓库中以只读子模块 + `patches/sdcpp/` 外挂补丁队列形式管理（构建时重放至隔离副本），核心设计目标是：**将硬件真相源收敛在单一纯逻辑模块内，同时把对上游大文件的补丁侵入压缩到极薄接口层**。

### 4.1 整体分层与数据流

```text
+-------------------------------------------------------------------------+
| Android App / Kotlin 层 (ImageEngine.kt)                                |
|  - 职责：解析 SoC -> 已打包 skel 版本 (hexagonArch)，配置运行时路径        |
|  - 不调用通用 nativeSetenv，不写任何进程全局 GGML_HEXAGON_* 环境变量       |
+------------------------------------+------------------------------------+
                                     | JNI: nativeConfigureRuntime /
                                     |      nativeInit / nativeInitEx
                                     v
+-------------------------------------------------------------------------+
| JNI 胶水层 (image_jni.cpp)                                               |
|  - 幂等合并 ADSP_LIBRARY_PATH（不覆盖主引擎路径），按 filesDir 写日志      |
|  - 读取调试属性 debug.mobiinfer.sd_hexagon_mbuf（若设置）                  |
|  - 组装版本化 imagegen_runtime_config_v1，经 imagegen_init_v2() 透传       |
|  - 严禁写进程全局 GGML_HEXAGON_*，初始化参数全部经结构体传入（零 setenv） |
+------------------------------------+------------------------------------+
                                     | C API: imagegen_init_v2(&params, moe, &rt_cfg)
                                     v
+-------------------------------------------------------------------------+
| 外挂补丁增量层 (patches/sdcpp/90, 95, 96, 102, 103, 104)                   |
|                                                                         |
|  [A] 公共 C API 透传与版本化配置 / VAE 族查询                             |
|      imagegen_init_v2() -> sd_set_hexagon_mbuf() / sd_set_runtime_options()|
|                         -> ggml_backend_hexagon_set_runtime_options()    |
|      imagegen_vae_kind() -> sd_get_vae_kind_name()（按实时上下文查询）    |
|      （保留 imagegen_params 与 legacy imagegen_init* 100% 二进制兼容）     |
|                                                                         |
|  [B] 独立纯头文件：                                                       |
|      - ggml-hexagon-mem-policy.h（架构内存档位、VMEM 夹紧与批适配评估）    |
|      - ggml-hexagon-sd-config.h（全量 SD_HEXAGON_* 强校验解析 +            |
|        屏蔽所有进程全局 GGML_HEXAGON_*）                                  |
|      - ggml-hexagon-submit.h（提交/栅栏/allreduce 恢复与过期事件校验）     |
|      - htp/htp-mmap.h（DSP 64 槽位 uint64_t 复用位图与复用 fd 校验）      |
|                                                                         |
|  [C] ggml-hexagon.cpp / htp / VAE 极薄 Hook 与运行时安全守卫              |
|      1. 线程安全覆盖层 + ggml_hexagon_init() 一次性决议并夹紧 mbuf_dyn     |
|      2. htp_iface_open() 后执行 htp_iface_abi_version() 握手校验           |
|      3. enqueue_op() 空批超限返回 false + flush_sync() -> ALLOC_FAILED   |
|      4. VAE::decode() 归一化前非有限值守卫 + ALLOC_FAILED 单次 256px 回退 |
|      5. DSP mmap_mutex 串行化 + Workspace 缩扩前 cut_cache_.fence()      |
|      6. ggml_backend_hexagon_device_get_memory():                        |
|         返回 opt_mbuf_total ? opt_mbuf_total : opt_mbuf_default_total    |
+-------------------------------------------------------------------------+
```

### 4.2 关键架构取舍

1. **为什么以独立新增 patch 落地，而不修改既有大补丁**：
   - `patches/sdcpp/20-ggml-hexagon.patch` 体积较大且承担基础后端移植；在 `patches/sdcpp/series` 末尾追加独立补丁（例如 `90-ggml-hexagon-memory-policy.patch`），并将全部查表/解析/回退逻辑放进新增独立头文件 `ggml-hexagon-mem-policy.h`，可使对 `ggml-hexagon.cpp` 的改动收敛在 ~25 行，显著降低未来同步上游 `sdcpp` / `ggml` 时的 rebase 冲突面。
2. **为什么决策表下沉到 `ggml-hexagon` 初始化阶段而非 Kotlin/JNI 层**：
   - 当运行在映射表未收录的新 SoC 上时，Kotlin 层会传入 `null` 以委托 `ggml_hexagon_init()` 通过 `htpdrv_get_arch()` 在运行时向 DSP 探测真实架构版本。只有把架构查表放在 `opt_arch` 确定之后，未知 SoC 与非 Android 调用方（如 `sd-cli`、主机/设备端独立测试程序）才能统一享受到相同的安全窗口保护。
   - 同时与 `opt_vmem`、`opt_dma64`、`opt_ndev` 的架构分界逻辑共处同一初始化点，避免跨语言维护两份容易漂移的常量表。
3. **复刻既有 `hexagon_arch` 作用域隔离范式**：
   - 既有实现已通过 `ggml_backend_hexagon_set_arch()` / `sd_set_hexagon_arch()` 实现了 `GGML_HEXAGON_ARCH` 的跨引擎隔离；本次以完全对称的 `ggml_backend_hexagon_set_mbuf()` / `sd_set_hexagon_mbuf()` 机制隔离 `mbuf`，接口风格与线程安全语义保持一致。

---

## 5. 配置契约与作用域隔离规范

### 5.1 配置项披露表

| 配置入口 | 类型与格式 | 作用域 | 读取时机 | 默认值 | 合法范围与非法值回退 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `imagegen_init_v2()` / `imagegen_runtime_config_v1` | 追加式版本化 C 结构体（含 `abi_version`、`struct_bytes`、`hexagon_mbuf`、三态 `hexagon_hostbuf` / `hexagon_conv2d` / `hexagon_parallel_load` / `profile_segments` / `hexagon_oppoll` / `hexagon_profile` / `hexagon_batch_stats`，以及 `capacity_margin_mb` / `te_cut_stride`） | 仅当前进程内的外挂 `libimagegen` 后端实例 | `imagegen_init_v2()` 在 `new_sd_ctx()` 之前注入 `sd_set_hexagon_mbuf()` 与 `sd_set_runtime_options()` | `imagegen_runtime_config_v1_init()` 默认全部置为未覆写 | 校验 `abi_version` 与 `struct_bytes >= 8`；`capacity_margin_mb` 限 `1..65536`、`te_cut_stride` 限 `1..256`、`hexagon_oppoll` 限 `0..10000000`、`hexagon_profile` 限 `0..3`；非法值告警并回退默认 |
| `imagegen_init_v2()` / `sd_set_hexagon_mbuf()`（含兼容入口 `imagegen_init_with_mbuf()`） | C 字符串 `"dyn,static,total"`（支持 `B`/`K`/`M`/`G` 后缀，无后缀默认按 MiB 解析；任一字段留空表示保持架构默认；`total=0` 表示使用架构默认上报值） | 仅当前进程内的外挂 `libimagegen` 后端实例 | `ggml_hexagon_init()`（后端首次注册前须完成设置） | `NULL`（未覆写） | 非法 token、负值、非数字后缀或超出下限（`< 16 MiB`，`total=0` 除外）均记录 `WARN` 并回退至该字段的架构默认值；当 `mbuf_total > 0` 且 `mbuf_dyn` 或 `mbuf_static` 大于 `mbuf_total` 时记录 `WARN` 并裁剪至 `mbuf_total`；`mbuf_dyn` 额外夹紧至不超过当前会话 `effective_vmem`（默认架构 `default_vmem` 或有效 `SD_HEXAGON_VMEM`） |
| `debug.mobiinfer.sd_hexagon_mbuf` | Android 系统调试属性，格式同上 | Android App 图像引擎调试覆写（由 `image_jni.cpp` 读入并转交 `imagegen_init_v2()`） | 每次 `nativeInit` / `nativeInitEx` 传入参数前 | 未设置 | 空字符串视为未设置；非法值同上由解析器回退并告警 |
| `SD_HEXAGON_*` | 图像引擎专属进程环境变量（如 `SD_HEXAGON_MBUF`、`SD_HEXAGON_VMEM`、`SD_HEXAGON_OPPOLL`、`SD_HEXAGON_HOSTBUF`、`SD_HEXAGON_CONV2D` 等） | 仅外挂 `sdcpp` 图像后端读取（供 CLI / 离线测试或 `ScopedEnvGuard` 调试使用；主聊天引擎不读取） | `ggml_hexagon_init()` 一次性解析并缓存（热路径零 `getenv`） | 按架构与功能默认 | 所有数值均经有界解析（`SD_HEXAGON_VMEM >= 512 MiB`，拒绝负值回绕与静默归零），非法值记录 `WARN` 并保持默认 |
| `GGML_HEXAGON_*` | 进程环境变量（主聊天引擎既有配置族） | **仅主仓库聊天引擎**；外挂图像后端**全量显式忽略** | 主引擎 `ggml-hexagon-config` | — | 图像后端不读取、不写入、不修改该变量族；初始化时若检测到进程中存在上述变量会打印一条 `INFO` 提示已忽略 |

### 5.2 覆盖优先级（由高到低）

```text
1. 显式参数覆写：imagegen_init_v2() / sd_set_hexagon_mbuf()
   （在 Android App 中，由 image_jni.cpp 从 debug.mobiinfer.sd_hexagon_mbuf 注入）
        ↓ （未提供或为空）
2. 图像引擎专属环境变量：SD_HEXAGON_MBUF
        ↓ （未提供或为空）
3. 架构默认档位：ggml_hexagon_arch_memory_profile(opt_arch)
```

**部分覆写语义（Partial Override）**：
- 允许调用方只覆写三元组中的某一两项，例如 `",256M,"` 表示仅将 `mbuf_static` 调整为 `256 MiB`，而 `mbuf_dyn` 与 `default_reported_total` 仍沿用当前架构默认值。
- 当三元组中 `total` 显式设为非零值（如 `"256M,128M,2048M"`）时，`opt_mbuf_total` 与 `device_get_memory()` 均采用该显式值；当 `total` 省略或为 `0` 时，`opt_mbuf_total = 0`（保持底层动态分配不设硬截断语义），`device_get_memory()` 返回架构默认的 `default_reported_total`。

### 5.3 生命周期与重载边界
- `ggml_hexagon_init()` 在 `libimagegen.so` 后端首次初始化时执行一次并锁定本次会话生效的 `opt_mbuf_*`；若在后端初始化后再次调用 `sd_set_hexagon_mbuf()` 传入不同值，后端将记录一条 `WARN` 提示需重启进程生效。
- 若进程环境中存在主引擎写入的 `GGML_HEXAGON_MBUF`，图像后端初始化时将输出一条 `INFO` 日志明确提示已忽略该全局变量并指引使用 `SD_HEXAGON_MBUF` 或 `sd_set_hexagon_mbuf()`。
- `image_jni.cpp` 在每次 `nativeInit` / `nativeInitEx` 调用 `imagegen_init_v2()` 时显式传入覆写配置结构体（或空串），避免上一次失败或旧调用的参数残留。

### 5.4 结构化可观测日志规范与 Host↔DSP ABI 握手
在 `ggml_hexagon_init()` 完成配置与内存策略决议后，固定输出一条单行信息日志（以及在存在字段回退或忽略遗留全局变量时输出对应的 `WARN`/`INFO` 日志）：

```text
ggml-hex: mem-policy arch=v75 dma64=0 vmem=3200M mbuf_dyn=256M mbuf_static=128M mbuf_total=0M reported_total=2560M hostbuf=1 conv2d=1 parallel_load=1 source=arch_default
```

在每个 HTP 会话 `htp_iface_open()` 成功后、分配任何 opqueue/缓冲前，Host 端立即调用 `htp_iface_abi_version()` 与 DSP 侧 `libggml-htp-img-v*.so` 进行线协议版本握手（`HTP_IMG_IFACE_ABI_VERSION`）；若版本不匹配或调用失败则记录明确错误并立即关闭会话，防止 Host/DSP 结构体错位引发静默损坏或 CDSP SSR。

其中 `source` 明确标示最终生效来源之一：
- `arch_default`：完全采用架构默认档位；
- `env:SD_HEXAGON_MBUF`：由图像引擎专属环境变量覆写；
- `param_override`：由 `sd_set_hexagon_mbuf` / `imagegen_init_v2()` 覆写；
- `param_override+fallback` / `env:SD_HEXAGON_MBUF+fallback`：部分字段非法并已回退至架构默认。

---

## 6. 验证矩阵

### 6.1 主机单元测试（零设备依赖，CI 必跑）
直接引入 `ggml-hexagon-mem-policy.h` 覆盖以下断言：
1. **全架构分档查表**：`v68/v73`（`< 75`）、`v75/v78`（`75..78`）、`v79/v80`（`79..80`）、`v81/v85`（`>= 81`）输出与第 3.3 节总表逐字段一致。
2. **优先级与部分覆写**：验证 `param_override > SD_HEXAGON_MBUF > arch_default`；验证 `",256M,"`、`"512M,,3G"`、`"256M,128M,0"` 等部分字段与单位解析（`K`/`M`/`G`/纯字节/空白裁剪）。
3. **跨引擎环境变量隔离**：在进程环境预置 `GGML_HEXAGON_MBUF=512M,1536M,4G` 且未设置 `SD_HEXAGON_MBUF` 时，验证解析器完全忽略 `GGML_HEXAGON_MBUF`，各架构仍严格命中自身默认档位。
4. **异常输入与边界回退**：空字符串、负数、超短下限（如 `1M`）、非法字符（如 `"abc,128M,xyz"`）、溢出值均不崩溃，合法字段生效、非法字段回退架构默认并产生结构化告警。
5. **VMEM 夹紧与批适配评估**：验证 `mbuf_dyn > effective_vmem` 触发夹紧与 `+fallback` 标记；验证 `ggml_hexagon_eval_batch_fit()` 的 `ops -> bufs -> tens -> vmem` 判定顺序及 `size_t` 饱和防溢出。
6. **3D VAE 分块、单次故障恢复与归一化前非有限值守卫**：`tools/imagegen/test_image_policy.cpp` 验证 `Flux2Or2d` 零回归与 `Wan3d` / `Conservative3d` 在不同 RAM/`vmem` 组合下的分块选择；`tools/imagegen/test_vae_decode_fallback.cpp`（Host CMake 目标 `test-vae-decode-fallback`，10 组用例）通过故障注入验证 `VAE::decode()` 在 `GGML_STATUS_ALLOC_FAILED` 时单次自动缩块至 `256px/0.25` 恢复、已 `<= 256px` 或遇 `GGML_STATUS_FAILED` 时不重试，并覆盖直出/分块路径在 `scale_tensor_to_0_1()` 之前拦截 `NaN`/`±Inf`（含 511 尾行混合态）与放行合法有限近纯色图。
7. **提交栅栏恢复与 DSP 64 槽位映射表安全**：`ggml/src/ggml-hexagon/tests/run-memory-policy-test.sh` 同时编译运行 `test-submit-recovery`（覆盖空/过期事件、提交失败回滚）与 `test-htp-mmap`（直接引入生产头文件 `htp/htp-mmap.h`，验证 64 槽位 `uint64_t m_reuse` 驱逐保护覆盖 `32..63`、复用 `fd` `size`/`flags` 失配剔除及 `munmap_fd` 语义）。

### 6.2 Android 构建与真机验证
1. **补丁重放校验**：确认 `patches/sdcpp/series` 与 `patches/sdcpp/source.lock` 校验通过，Android Debug/Release 构建成功产出 `libimagegen.so`。
2. **同进程跨引擎串配置验证（聊天 → 生图 → 聊天）**：先加载聊天模型（触发主引擎设置 `GGML_HEXAGON_MBUF`），再启动图像生成并检查 `pipeline.log` / `logcat` 中的 `mem-policy` 日志，确认图像引擎未受 `1536M` 污染，且切回聊天后主引擎行为不变。
3. **高代际零回归验证（`v79 / v81 / v85`）**：在现有真机上验证默认档位下生图输出正确、步耗时无回退；并通过 `adb shell setprop debug.mobiinfer.sd_hexagon_mbuf 256M,128M,2560M` 在真机端验证低架构分块档位下完整文本编码 → 去噪 → VAE 解码全链路无报错、图像质量等价。
4. **低架构真机补测项（`v73 / v75`）**：在具备 `v75`（32-bit 紧窗口）真机环境时，重点验证文本编码阶段不再出现 SMMU 映射失败与会话毒化，并校准 `default_reported_total` 的实际安全裕度。

---

## 7. 演进边界与非目标

- **本次非目标**：
  - 不在本文与对应实现中引入特定厂商系统（OEM）层面的内存限制策略；若后续需要叠加系统级内存上限，应在独立策略层通过 `min()` 交集组合，不破坏本架构默认表。
  - 不修改主仓库聊天引擎（`ggml/src/ggml-hexagon/`）既有的 `GGML_HEXAGON_MBUF` 语义与默认行为。
- **后续演进方向**：
  - 若未来模型规模继续增长导致外挂后端 `HTP_MAX_MMAPS = 64` 槽位趋紧，可同步主仓库的多字位图方案将其扩容至 `512`，进一步拓宽小分块配置的可行域。
  - 在 `ImageEngine.resolveHexagonArch` 的 SoC 识别表中持续补齐新发布芯片与既有架构版本的映射（未知芯片默认回退 DSP 运行时自动探测，仍可安全命中本文架构档位表）。
