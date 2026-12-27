# MobiInfer-Android 在骁龙 Hexagon NPU 上运行 25GB 级 MoE 的实现解析

> 本文基于仓库源码与现有文档整理，说明 35B-A3B 级 MoE（默认 Qwen4-35B-A3B Q2_K，整包约 24.8–25.5 GB）如何在 12–16 GB 内存的骁龙 Android 手机上通过 Hexagon HTP 完成本地推理。文中结论按 `Observed`（源码/常量直接可见）与 `Inferred`（由源码常量与文档实测值推导）标注；性能数字为仓库文档记录的实机结果，非本文复现。

---

## 1. 核心结论

`Observed` 项目**没有**把 25GB 权重整包加载进手机内存，也**没有**使用 QNN / TFLite / ExecuTorch，而是基于 llama.cpp-omni 实现了两条自研链路的组合：

1. **推理后端**：`ggml/src/ggml-hexagon/` 直接通过 FastRPC 打开 DSP 上的 `libggml-htp-v<arch>.so` skeleton，用 `dspqueue` 下发算子批次，在 Hexagon HTP 上以 HVX / HMX 原生内核执行量化矩阵乘与融合算子。
2. **模型承载方式**：LES（Lookahead Expert Scheduling）专家卸载——把 40 层路由专家（9.84–18 GiB）从 GGUF 剥离，离线打包成 HTP tiled 分片放 UFS 闪存；dense/attention/GDN/router/PLE/MTP 常驻 HTP；推理时按 token 路由用 `O_DIRECT + readv` 把未命中 decode window 的专家流式 DMA 进 HTP 缓冲，配合跨层预测预取、投机采样、弹性窗口与 DMA 节流隐藏 UFS 延迟。

物理本质：35B 总参、每 token 仅激活 3B；25GB 中 10.7 GiB 是按 token id 查表的 PLE 查找表、9.84 GiB 是按需读取的路由专家，每 token 真正参与计算的专家权重约 315 MiB（Q2_K 档）。

---

## 2. 模型规模与 25GB 的构成

`Observed` 默认主线模型 `qwen4-35b-a3b-q2k` 在 `Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ModelInfo.kt:548` 声明 `totalBytes = 25_504_863_028`（25.505 GB 十进制 / 23.753 GiB），`expertsDirectory = "experts-htp-tiled"`、`expertsLayerCount = 40`；`docs/release-notes-0.4.9.md:5` 与 `README.md:113` 分别标为 ~24.8 GB / ~25.0G，属同一档位不同版本或口径。

架构参数（`docs/gguf-imatrix-quantization-guide.md:105`）：40 个 trunk 层（75% GDN 线性注意力 + 25% full attention）、每层 256 路由专家、top-8、1 个共享专家、4 流 hyper-connections，外加 PLE 表 `per_layer_token_embd.weight` 与 MTP 层 `blk.40`。

| 组成 | 大小 | 量化 | 驻留位置 |
|---|---:|---|---|
| PLE n-gram 表 `per_layer_token_embd.weight` | 10.7 GiB | `Q4_0` | 常驻，按 token id 单行查表 |
| 40 层路由专家 `ffn_{gate,up,down}_exps` | 9.84 GiB（252.0 MiB/层） | `imatrix Q2_K` | **外置 UFS**，按需流式加载 |
| dense 主干（hc/attn/GDN/共享专家） | ~494 MB | `Q4_0` | 常驻 HTP/DRAM，每 token 全读 |
| `output.weight`（lm_head） | 219.3 MB | `Q6_K` | 常驻 |
| DFlash2 草稿 | ~0.23–0.43 GB | `Q8_0` / `Q4_0` | 常驻 |
| KV cache（可选 128K 快照） | 最高 2.5 GiB | `Q8_0` | 分页 / 磁盘快照 |

`Inferred` 单 token 逻辑专家访问量 = `40 × 8 = 320` 个专家槽。Q2_K 单专家约 6.3 MiB/层（252 MiB ÷ 40），即约 **315 MiB/token**；GSQ-RCO-Q3_K 口径约 1.18–1.30 MiB/专家，约 377–413 MiB/token。UFS 实际读取量 = `misses × bytes_per_expert`，由 decode window 容量与路由局部性决定。`ggml/src/ggml-hexagon/htp-bw-controller.h:44-46` 记录 Qwen4 Q2_K 单独 MoE UFS→RAM 流带宽约 7.5 GB/s，据此反推 34.1 tok/s 时约 220 MB/token。

---

## 3. 离线转换链：GGUF → 常驻基模 + HTP tiled 专家包

一键入口 `tools/moe/convert_gguf_hexagon.py`，执行 `extract → verify → strip → pack --compact-q3k`：

```sh
python3 tools/moe/convert_gguf_hexagon.py \
    --model /path/to/Model-Q3_K.gguf \
    --out-dir /path/to/output-bundle \
    --lib-dir build-host/bin \
    --compact-q3k
```

产物结构：

```text
output-bundle/
├── models/Model-Q3_K-les.gguf      # 常驻：dense/attn/norm/router/PLE/MTP
└── experts-htp-compact/
    ├── layer_000.bin ... layer_039.bin
    └── manifest.json               # layout、SHA-256、逐专家 CRC32、expert_order
```

### 3.1 打包器与 DSP 同源

`Observed` `tools/moe/host_pack.cpp` 把 `ggml/src/ggml-hexagon/htp-repack.cpp` 编成主机 shim `libggml-hexagon.so`，`pack_hexagon.py:119-129` 通过 ctypes 调 `ggml_backend_pack_moe_expert[_compact]`，保证离线布局与运行时 DSP skeleton 零漂移（`tools/moe/HEXAGON.md:45-55`）。

### 3.2 tile 与量化布局

`Observed` `ggml/src/ggml-hexagon/htp/htp-tensor.h:11-37`：DDR 共享缓冲 128B cache line 粒度，HMX tile 32×32，各类型 tile 字节数 Q4_0=576、Q8_0=1088、Q2_K=336、Q3_K=512、Q4_K=640、Q5_K=768、Q6_K=896、F16=2048。因此 Q2_K/Q4_0/Q8_0/Q2_0 打包膨胀 **1.000×**，Q4_K 1.111×、Q6_K 1.067×。

`Q3_K_COMPACT`（`htp/q3k-compact.h:7-24`）：保持原始 110B superblock，按 32 行 slab 连续排布（3520B/group = 3072B quants + 64B fp16 scale + 384B packed scale，仅在 slab 末尾 128B 对齐），把标准 Q3_K tiled 的 1.164× 膨胀压回 1.000×，省约 14% HTP RAM，需匹配版本的 DSP skeleton；`GGML_HEXAGON_MOE_HMX_PIPELINE=1` 是其唯一验证路径（`tools/moe/HEXAGON.md:57-74`）。

逐层混合精度由 `llama-quantize` 的 `--tensor-type` 正则完成（`docs/gguf-imatrix-quantization-guide.md:116-124`）：从 F16 一次量化，dense 保 `Q4_0`，`output.weight` 用 `Q6_K`，PLE 钉 `Q4_0`，路由专家用 imatrix 加权的 `Q2_K`。多域 imatrix 标定 150–300 chunks × 512 tokens（200×512=102K tokens 达 99.61%–100% 专家覆盖），相比朴素全 Q2_K，WikiText-2 PPL 12.74 → 9.09。

### 3.3 完整性与布局重排

- `manifest.json` 写 `backend_layout`（`hexagon-tiled-v1` / `hexagon-tiled-q3k-compact-v1`）、每文件 SHA-256、逐专家 IEEE CRC32（`hexagon_conversion.expert_checksums`）；运行时 `src/llama-moe-slot-io.cpp:2155-2171` 每次 readv 后比对 CRC32，错配即中止 graph。
- `tools/moe/reorder_experts_hotcold.py` 用激活频率 + 共激活矩阵生成 `dpsk-pack-order-v1` 置换（hot head + 贪心 NN/2-opt TSP），逻辑专家 ID 不变，仅改文件物理偏移，让同批路由的专家在 UFS 上连续，减少分散读。

---

## 4. Hexagon NPU 后端：FastRPC + dspqueue + HMX/HVX

`ggml/src/ggml-hexagon/` 是主机与 DSP 同一源码树的两次交叉编译产物。

### 4.1 会话与通信

- 主机 `ggml-hexagon.cpp:3642-3673` 通过 `libcdsprpc.so` 打开 `libggml-htp-v<arch>.so?htp_iface_skel_handle_invoke&_modver=1.0`；ABI 版本 `HTP_IFACE_ABI_VERSION 7`（`htp/htp-ops.h:228`）与响应 magic `OPS3`（`ggml-hexagon.cpp:3062`）双重握手。
- 控制面：`htp/htp_iface.idl` 的 FastRPC（start/mmap/capabilities/slab_table）；数据面：一条双向复用 `dspqueue_buffer` 的 `dspqueue`，主机写 `htp_opbatch_req`（32B 头 + buf/tensor/op 描述数组），DSP `process_ops()` 取走并把 `htp_opbatch_rsp`（含 DMA 统计、miss 节点索引）写回同一 buffer（`htp/main.c:2595-2714`）。
- 编译期构建 `v73 / v75 / v79 / v81 / v85` 五个 skel（`ggml/src/ggml-hexagon/CMakeLists.txt:155-159`）；运行时 `htpdrv_get_arch` 探测真实 arch，无对应 skel 时选 ≤ 目标 arch 的最大可用版本（`ggml-hexagon.cpp:6951-6984`）。支持设备：8 Elite（v79）、8 Elite Gen 5（v81）、8 Elite Gen 6（v85）、8s Gen 4（v73 low-vmem）。
- App 侧 `llama_jni.cpp:801-833` 设 `ADSP_LIBRARY_PATH` 为 native lib dir，探测 HTP 会话数并设 `GGML_HEXAGON_DEVICES=1|2`（8 Elite 双 CDSP 走 HTP0+HTP1，新单 CDSP 只走 HTP0）。

### 4.2 算子执行与融合

- HVX 路径：`htp/matmul-ops.c:3116-3207` 为 Q2_K/Q3_K/Q4_0/Q8_0/Q4_K/Q5_K/Q6_K/IQ3_XXS/MXFP4/Q1_0/Q2_0/F16 提供原生 `tiled_vec_dot_<type>_32x{1,2,4}` 内核；HMX 路径在 VTCM 中反量化成 FP16 tile 后喂张量核（`htp/matmul-ops.c:4337-4357`）。`htp/htp-mm-dispatch.h:59-105`：v81+ 默认 `m<=3` 走 HVX、`m>=4` 走 HMX；MoE `MUL_MAT_ID` 在 `ne12 <= htp_moe_hvx_first_window(n_hvx)` 时优先 HVX。
- **0-spill HVX**：手工控制展开度与软件流水，使峰值活跃 HVX 向量寄存器严格 ≤32、谓词寄存器不溢出（`htp/hvx-mm-kernels-tiled.h:3537-3545`、`htp/hvx-div.h:179-188`），避免栈溢出带来的额外 DDR 访问与 qf32/qf16 标签丢失。
- **算子融合**：`htp-fusion.cpp` 把 `SWIGLU+MUL_MAT_ID`、`HC_POST+RMS_NORM`、`CONCAT+SSM_CONV`、`SOFT_MAX+TOP_K+GET_ROWS+ROWNORM`（MoE Router）、`SUM_ROWS+CLAMP+DIV` 等融合成单 op，由 `GGML_HEXAGON_OPFUSION` 位掩码控制。
- **VMEM 约束**：单 HTP session 约 3.5 GB 32-bit 虚拟地址窗口，靠 `FASTRPC_MAP_FD_DELAYED` + `prep_op_bufs()` 动态 map/unmap 支持大模型（`docs/backend/snapdragon/developer.md:35-45`）。

---

## 5. 运行时闭环：专家从 UFS 流式进 HTP

### 5.1 三层 ID 与寻址公式

`Observed` `src/llama-moe-compute.h:6-16` 硬隔离三套 ID：`moe_logical_id`（router/LRU/lookahead）、`moe_file_pos`（磁盘偏移与 CRC 索引）、`moe_slot_id`（窗口张量维度）。`src/llama-moe-experts.cpp:553-612` 把 manifest 的 `position -> logical` 求逆为 `logical -> position`。

`src/llama-moe-slot-io.cpp:2014-2181` 的 `read_expert_directv()` 是核心：

```text
expert_pos = state.expert_to_pos[logical_expert]
packed_offset = expert_pos * tiled.stride
readv_span(packed_fd, packed_offset, packed_iov, ...)   # 一次读 gate/up/down 多 family
CRC32 校验 tiled.index->checksums[expert_pos]
posix_fadvise(..., POSIX_FADV_DONTNEED)                 # 可选丢页缓存
```

连续物理 position 时 `read_run_directv()`（`:2327-2456`）合并成一次 `readv`；预取与 prefill 走 `src/llama-moe-prefill-io.h:42-160` 的排序合并 + LPT 调度，单 run 最多 8 专家 / 8 MiB，要求 4KiB 对齐。

### 5.2 O_DIRECT 与 I/O 线程池

- `LLAMA_MOE_O_DIRECT` 默认 1，启动时 `probe_o_direct()` 做 4KiB 对齐探测；`readv_span_direct()` 有三条路径：4KiB 对齐零拷贝直写目标 VMA（遇 GKI ION/dma-heap VM_PFNMAP 的 -EFAULT 回落）→ 多线程切 4KiB 片并行 pread + scatter → 4KiB scratch bounce（`src/llama-moe-slot-io.cpp:1725-1887`）。
- App 强制 `io_threads = 8`（`moe_runtime.cpp:1015`），`moe_io_pool` 持久化 worker 绑非 Prime 性能核；`LLAMA_MOE_EXPERT_IO_BUDGET` 做并发 permit 限流。

### 5.3 HTP slot-map 与 decode window

- `htp/htp-moe-slot-map.h`：每层一张 `int16_t expert_to_slot[256]`（-1 = 未驻留，40 层共 20 KiB）。全命中留在 HTP0 计算；任一 miss 返回 `HTP_STATUS_MOE_MISS` 早停，主机只补算该层并从 `miss_idx+1` 恢复（`ggml-hexagon.cpp:4703-4784`）。
- `LLAMA_MOE_DECODE_WINDOW` 未设默认 80（`src/llama-model.cpp:2432`），`auto` = `bank / 层数`，`0` = 关闭窗口。16GB+ Qwen4 Q2_K 使用非均匀逐层窗口 `kQwen4Q2k16gDefaultLayerWindows`（`moe_config.h:40-48`，40 层共 6880 槽 = 40×172，按路由熵把前 22 层扩到 184–204、后段收窄到 132–148）；12GB 档 W=64；24GB 手机 `W == 256` 走全驻留 identity fastpath，零 per-step UFS 读。
- 预读深度按 W 取值（`moe_memory.h:559-564`）：W≥172→16、≥120→12、≥64→8、其余 0；并受 `bank >= 2*depth+8` 约束（`src/llama-moe-config.h:36-41`）。

---

## 6. LES 前瞻预取与 DFlash2/DSpark 投机采样

### 6.1 LES：无损跨层预测

`docs/les/lookahead-expert-scheduling.zh.md:5-30`：预测**仅用于预取与调度，实际计算仍遵循模型原有 token 级路由；预测未命中也会正常加载并参与计算，无需额外训练**。两条预测通道（`src/llama-moe-lookahead-momentum.h`）：

- **Logit 残差动量**：`z_adj_L(t) = z_pred_L(t) + γ·(z_true_L(t−1) − z_pred_L(t−1))`，利用 router 线性性，按 `pos % 16` 环形缓冲适配投机部分接受/回滚；`γ_gdn=0.50`、`γ_full=0.75`、`row_decay=0.75`。
- **L0 token LUT**：48 KiB 直接映射表（4096×12B，Knuth hash），在 L0 执行时即提前发 L0 的 UFS 读；高驻留（W≥192 或 L0 驻留率≥85%）时自动关闭避免回归。

`LLAMA_MOE_LOOKAHEAD_HORIZON` 默认 2、上限 8；多行置信投票过滤（`src/llama-moe-prefetch-schedule.h:93-260`，rank 权重 `{16,12,9,7,5,4,3,2}`）避免投机验证时产生 40–60 个低价值预取；`demand_priority_gate`（`src/llama-moe-io-admission.h:270-489`）在 demand miss 期间挂起背景预取 worker，让出全部 UFS 带宽；自适应深度（`src/llama-moe-adaptive-prefetch.h`）按命中率与预取效用逐级降档。

### 6.2 投机采样与专家调度耦合

`common/speculative.cpp` 实现 `draft-dflash` / `draft-dspark`：小草稿模型一次吐 3–5 个候选 token，目标模型一次并行验证 `verify_rows = n_max + 1`（`moe_memory.h:865`）。耦合点：

1. 验证批宽直接抬高 chunk paging 的 `need_base = min(verify_rows × n_expert_used, n_expert) + prefetch`（`moe_memory.h:347`）。
2. `LLAMA_MOE_WINDOW_MAX_ROWS = chunk_paging_on ? verify_rows : 8`（`moe_runtime.cpp:2273`）。
3. Qwen4 DFlash2 自动启用 `LLAMA_Q4_DFLASH_SYNC_SCOPE=7`、`LLAMA_Q4_FUSED_RS_VERIFY=2`、`LLAMA_Q4_RS_HOST_BUFFER=1`、`LLAMA_Q4_TARGET_SYNC_SCOPE=3`（`moe_runtime.cpp:1964-1984`）。
4. 低比特目标会导致草稿接受长度掉 15%–30%，需 on-policy STE QAT 对齐（`docs/draft-quant-drift-alignment-guide.md`）。

---

## 7. 弹性专家缓存与自适应 DMA 防掉帧

### 7.1 弹性回收

`Observed` `moe_runtime.cpp:1071-1080` 在弹性模式设 `LLAMA_MOE_OWNERSHIP_GROUP=1`、`LLAMA_MOE_CHUNK_PAGING=1`。专家池切成 K=2..8 个可回收 chunk，满足 `2*K+2 <= HTP_OP_MAX_INPUTS=10` 的 `MUL_MAT_ID_SLAB_NX` 融合；按 `MemAvailable` 水位（`moe_config.h:306-324`：≥14GiB RAM 为 1200/1550 MiB，≥10GiB 为 950/1450，否则 600/1000）触发 `llama_moe_pressure_step()` 缩容/扩容，`llama-moe-chunk-pager.cpp:744-796` 的滞回状态机保证释放优先于增长。

`LLAMA_MOE_CHUNK_EVICT_WEIGHTS`（`moe_config.h:50-66`）按 40 层实测路由熵/UFS miss 权重决定先扔哪些层（Qwen4 L00=236、L39=216、L25=128）。实测约 10 ms 释放 1.85–5.60 GiB，输出 100% 逐位一致。

> 注意：`LLAMA_MOE_AUTO_WINDOW` / `LLAMA_MOE_AUTO_*` 在当前代码树仅由 `tools/server/server-runtime-config.h` 解析汇总，无实际消费点；`docs/runtime-env-reference.md:151-157` 指向的 `server-context.cpp` 行号已过期。真正生效的是 App 侧 `moe_runtime.cpp` + `llama-moe-slot-pressure.cpp` + `llama-moe-chunk-pager.cpp` 环路。

### 7.2 DMA 防掉帧

`ggml/src/ggml-hexagon/htp-bw-controller.h:19-49, 328-517`：`GGML_HEXAGON_DMA_PACE_MODE` 0=关 / 1=AP 引导 / 2=DSP 自主 / 3=混合；主机只看 decode 批，累计 ≥4 MiB 且 ≥64 pops 后读 sysfs `vddrbw_throughput` 与 DSP DMA64 `wait_cycles/KiB`，施密特触发器判 DDR 压力级，下发 token-bucket 限速并把 CPU 轮询切阻塞。App 前台默认 mode 0（零速度回退），后台/分屏切 mode 3（`llama_jni.cpp:974-984`）。

---

## 8. 实测性能与设备矩阵

`Observed` 引自 `README.md:128-151` 与 `docs/release-notes-0.4.9.md`，Qwen4 实测均开启 `O_DIRECT=1`、0 SSR：

| 设备 | 配置 | Prefill | Decode |
|---|---|---:|---:|
| 8 Elite Gen 6（v85） | Qwen4 Q2_K + DFlash2 Q4_0，`W=192` | 767.8 tok/s | 61.2 tok/s |
| 8 Elite Gen 5（v81） | Qwen4 Q2_K + DFlash2 Q4_0，`W=192` | 509.3 tok/s | 76.7 tok/s |
| 8 Elite Gen 5 | Qwen4 Q3_K Compact，`W=128` | 381.1 tok/s | 52.6 tok/s |
| 8 Elite Gen 5 | Qwen4 Q4_0，`W=96` | — | 38.6 tok/s |
| 8 Elite Gen 5 | Qwen4 Q2_K，4 GB 低内存档 | — | 24.3 tok/s |
| 8 Elite Gen 5 | 16GB +《原神》分屏（弹性缓存 + DMA 限流） | — | 45.4 tok/s（游戏 0% 掉帧） |
| 16GB 手机 CPU 回退 | Qwen3.5 Q2_K 标准 GGUF，纯 mmap | 3.9 tok/s | 0.68–1.51 tok/s |

NPU + LES 相对纯 CPU mmap 回退的 decode 差距约 20–50×，来源即"专家卸载 + HTP 本地内核"。另有 0-spill 4 行 HVX `32x4` 点积内核、2.5 GiB 磁盘 KV 快照（恢复提速 3.5×–10.5×）与多轮 `<think>` 剥离 100% 前缀缓存复用。

---

## 9. 关键开关速查

| 类别 | 变量 / 参数 | 作用 |
|---|---|---|
| 专家包 | `LLAMA_MOE_HTP_PACKED_DIR`、`--moe-experts`、`--moe-slot-bank` | 专家目录与 bank 容量 |
| 窗口 | `LLAMA_MOE_DECODE_WINDOW`、`LLAMA_MOE_LAYER_WINDOWS`、`LLAMA_MOE_CHUNK_PAGING` | 逐层窗口与非均匀 chunk paging |
| I/O | `LLAMA_MOE_O_DIRECT`、`LLAMA_MOE_IO_THREADS`、`LLAMA_MOE_IO_POOL`、`LLAMA_MOE_VERIFY_CRC` | 直读、线程、CRC 校验 |
| 预取 | `LLAMA_MOE_LOOKAHEAD_PREFETCH[_DEPTH]`、`LLAMA_MOE_LOOKAHEAD_HORIZON`、`LLAMA_MOE_L0_LUT_PREFETCH` | LES 深度与跨层距离 |
| 投机 | `--spec-type draft-dflash|draft-dspark`、`LLAMA_Q4_FUSED_RS_VERIFY` | 草稿与融合验证 |
| Hexagon | `ADSP_LIBRARY_PATH`、`GGML_HEXAGON_ARCH`、`GGML_HEXAGON_DEVICES`、`GGML_HEXAGON_OPPOLL`、`GGML_HEXAGON_DMA64`、`GGML_HEXAGON_OPFUSION`、`GGML_HEXAGON_MOE_HMX_PIPELINE`、`GGML_HEXAGON_DMA_PACE_MODE` | skel 选择、会话、融合与 DMA 节流 |

---

## 10. 关键文件索引

| 主题 | 文件 |
|---|---|
| 总览与设备支持 | `README.md`、`docs/gguf-hexagon-conversion-guide.md` |
| 转换与打包 | `tools/moe/convert_gguf_hexagon.py`、`tools/moe/pack_hexagon.py`、`tools/moe/host_pack.cpp`、`tools/moe/reorder_experts_hotcold.py`、`ggml/src/ggml-hexagon/htp-repack.cpp` |
| NPU 后端 | `ggml/src/ggml-hexagon/ggml-hexagon.cpp`、`ggml/src/ggml-hexagon/htp/htp-tensor.h`、`ggml/src/ggml-hexagon/htp/q3k-compact.h`、`ggml/src/ggml-hexagon/htp-bw-controller.h`、`ggml/src/ggml-hexagon/htp/main.c` |
| 专家卸载与调度 | `src/llama-moe-experts.cpp`、`src/llama-moe-compute.h`、`src/llama-moe-slot-io.cpp`、`src/llama-moe-slot.cpp`、`src/llama-moe-slot-pressure.cpp`、`src/llama-moe-chunk-pager.cpp`、`src/llama-moe-lookahead-momentum.h` |
| App 运行配置 | `Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp`、`moe_config.h`、`moe_memory.h`、`llama_jni.cpp` |
| 量化与 LES 原理 | `docs/gguf-imatrix-quantization-guide.md`、`docs/les/lookahead-expert-scheduling.zh.md`、`docs/draft-quant-drift-alignment-guide.md` |
