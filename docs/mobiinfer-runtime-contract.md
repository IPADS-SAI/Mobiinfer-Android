# MobiInfer 运行时兼容性与性能准入提案

本文用于评审保持行为不变的重构。A 指改动前的构建，B 指只包含待评审改动的构建。对外部调用方，给定相同模型、输入、配置与设备，B 应保留 A 的结果、错误、资源生命周期和性能边界。需要改变行为时，单独说明受影响的调用方、迁移方式和回退方案。

文中的接口与配置语义描述现有实现。性能容差是供评审的建议值，需先在目标设备上校准。本文不会新增公共接口、启用实验功能或改变构建默认值。

[代码清理计划](mobiinfer-cleanup-plan.md)将以下约定对应到各入口的回归用例、分批改动和回退检查。

## 1. 确定本次要保护的行为

| 变更范围 | 最小验证范围 |
|---|---|
| 仅文档或测试工具 | 验证链接、命令、输入、结果计算和失败样例 |
| 原生接口、参数解析、协议 | 旧调用方编译和运行、有效输入、边界值、错误与取消路径 |
| 共享推理、专家缓存、调度或后端 | 上述受影响入口、固定输入的正确性、首轮与暖轮、内存压力、推理独跑和[五类共跑](../bench/coexistence/README.md) |
| 特定产品能力 | 另测受影响的图像、语音、视频、多轮对话、应用生命周期或服务请求。共享逻辑要覆盖开关两种状态 |

先用 A 建立能重复的测试，再改实现。按每个可受影响的入口记录可观察行为。无调用点或未在某台设备上运行，均不足以证明一个接口可以删除。

### 原生调用方

[公开头文件](../include/llama.h)定义函数签名、枚举值和结构布局。用目标架构的旧调用方与新库验证二进制兼容性，再以新头重新编译。保留对象所有权、缓冲区寿命、同步点、返回单位和失败后的可用状态。下表列出混合专家模型（MoE）容易出现静默变化的行为。共享池（bank）按槽位存放专家，解码窗口宽度表示每层独立保留的槽位数。

| 能力和入口 | 可观察约束 |
|---|---|
| 加载模型和外置专家 | `moe_experts_path` 与 `moe_slot_bank` 要配套，校验模型和清单。保留 `llama_load_mode` 的枚举值及字符串往返 |
| `llama_set_moe_lookahead_prefetch_depth` 与对应 getter | 深度 0 关闭预取，最大 16，受槽位约束。调整时保留同步和计算图更新行为 |
| `llama_moe_park_expert_memory`、`llama_moe_prewarm_experts` | 验证空闲释放、无预热表时的行为及下一次解码。预热期间不得有在途解码 |
| 提示词尾批 | 以 `llama_set_moe_prefill_final` 标识最后一个提示词批次，用 `llama_moe_prefill_warm_rows` 检查预热行数，覆盖拆分微批次 |
| `llama_moe_resize_window`、`llama_moe_resize_window_layers` | 0 宽度退至共享池。成功返回 0，失败返回 −1。核验 `llama_moe_window_width`、`llama_moe_window_generation` 和失败后能否继续生成 |
| `llama_moe_pressure_step` | 阈值和需求按 MB 传入，冷却时间用 ms。返回正字节数表示释放，负值表示新增。0 也可能表示忙、未启用或参数无效 |
| 窗口、池、分块与计数器 | 区分 `llama_moe_window_bytes`、`llama_moe_pool_bytes`、`llama_moe_pressure_full_bytes` 和已映射字节。保留两种 mapped bytes 查询名。`llama_moe_chunk_resident_chunks` 不支持时可返回 −1。比较 `llama_moe_total_unique` 和 `llama_moe_total_miss` 的同区间增量 |
| `llama_set_n_expert_used`、`llama_n_expert_used` | 每个 token 选择的专家数为 0 时使用模型元数据。检查负值归零、上限裁剪和运行中变更 |

[实验头](../src/llama-ext.h)与安装头分开核验。同名函数已在公开头声明时按公开接口处理。改动多模态库时检查 [mtmd](../tools/mtmd/mtmd.h) 和 [Omni](../tools/omni/omni.h) 的实际安装及链接。Hexagon 后端还支持[按名字查找扩展](../ggml/src/ggml-hexagon/ggml-hexagon.cpp)（包括 `ggml_backend_synchronize_checked` 与对称的多副本事件同步扩展 `ggml_backend_event_synchronize_checked`）。主处理器和 DSP 间要验证协议版本、消息大小、64 位防溢出边界、未知版本拒绝及错误回传（DSP 异常/映射/VTCM 失败经 `htp_opbatch_rsp` 显式回传错误码，不直接 `abort()`；MoE 纯 C custom-op 回调在返回纯 C 调度前捕获 C++ 异常、锁存 step error、安全屏蔽槽位并回滚未提交槽位映射）。 Vulkan 后端同样通过[按名字查找扩展](../ggml/src/ggml-vulkan/ggml-vulkan.cpp)导出 `ggml_backend_synchronize_checked`，并将驱动异常、同步失败与预分配超限收敛在 C-ABI 边界内转为 `GGML_STATUS_FAILED`（`VK_ERROR_DEVICE_LOST` 后粘滞快败，避免继续等待阻塞或触发进程中止）。

### 产品入口

- **CLI**。按[实际构建目标](../tools/server/CMakeLists.txt)保存各自的 `--help`、退出码、标准输出和标准错误。确认[参数注册](../common/arg.cpp)的范围、别名、默认值与最终生效值。共享解析器里出现某个参数，不能证明每个程序都实现了对应功能。
- **独立服务**。[Omni](../tools/server/server-omni.cpp) 覆盖 `GET /health`、`POST /v1/stream/` 下的 `omni_init`、`prefill`、`decode`、`update_session_config`、`POST /sessions/:session_id/close` 和 `/backend` WebSocket。[TTS](../tools/server/server-voxcpm2.cpp) 覆盖 `GET /health`、`GET /v1/audio/speech/models`、`POST /v1/voxcpm2/init`、`POST /v1/audio/speech` 及其 `/stream` 后缀。检查字段类型、默认值、内容类型、事件顺序、结束标记、断连和错误码。服务能力按各自可执行文件声明。
- **Android**。[聊天引擎](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/LlamaEngine.kt)、图像和语音引擎通过应用内部 JNI 调用原生层。允许同步调整两端，保留用户可见的加载、流式生成、取消、失败恢复、卸载和模型切换语义。检查进入后台时的聊天取消和分屏时的资源策略。脚本模拟无法覆盖这些生命周期事件。
  - **逐请求 Prefill 与 KV 复用诊断（向后兼容增量契约）**：参见[Prefill 与 KV 复用诊断参考](prefill-kv-reuse-diagnostics.md)。保持 UI `Prefill tok/s` 口径（`eval_tokens × 1000 / prefill_ms`）与原有 `[kv-snapshot] HIT restored ...` / `SAVED ...` / `configured:` 日志前缀不变；嵌入式 `/v1/chat/completions` 仅在显式 opt-in（`mobi_progress` / `return_progress` / `stream_options.include_usage`）时在最终响应附加 `mobi_diagnostics`（及恢复耗时 `> 0` 时的 `timings.prompt_restore_ms`）；Android 内部新增只读 JNI `nativeReadLastRequestDiagnostics()`（覆盖 Legacy MoE JNI 与 Dense Direct-JNI）与 `[request]` / `[kv-snapshot]` 结构化运行日志。
  - **崩溃报告防伪来源头（脱敏契约）**：[CrashReportStore](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/CrashReportStore.kt) 报告头与待上传持久化记录附带严格脱敏的 `Build Commit`（12 位小写十六进制或 `unknown`）与 `APK Signing Cert (SHA-256)`（16 位无冒号小写十六进制短摘要；配置 `-PofficialSigningCertSha256` 时标注 `official`/`unofficial`，不携带任何隐私或本地路径字段）。

## 2. 配置和能力如何披露

每个改动涉及的能力都要说明下列事项。记录脱敏后的值，敏感配置只写是否提供。未观测到的字段写“未知”。

| 项目 | 需要提供的信息 |
|---|---|
| 入口与适用范围 | 公开 API、CLI、独立服务、应用内部、实验或诊断。需要的构建选项、模型格式、后端和设备 |
| 请求与生效值 | 参数或环境名、来源、默认、单位、合法范围、覆盖顺序、读取时机、作用域和重载要求 |
| 实际执行 | 设备探测、加载的后端、真正命中的路径与次数、回退原因。请求开启与实际执行分别记录 |
| 代价与失败 | 时间和内存指标、资源上限、错误返回、取消、回滚以及恢复后能否继续使用 |

### 配置从哪里来

1. CLI 先处理已注册的环境变量，再应用命令行选项。带反向别名的布尔选项还要测试 `LLAMA_ARG_NO_*` 仅存在、为空和为 `0` 的情况。`--moe-experts` 与 `--moe-slot-bank` 分别对应 `LLAMA_ARG_MOE_EXPERTS`、`LLAMA_ARG_MOE_SLOT_BANK`。
2. Android [JNI 初始化](../Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp)会写进程环境。[加载逻辑](../Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp)清理受管项，组合设备、模型默认值、应用偏好、模型目录的 `runtime.json` 和相应的 `debug.mobiinfer.*` 属性，再执行架构、容量和布局校验。某些属性会清除环境，某些会保留原值。每项分别测未设置、空值、0、非法值、越界、冲突、热切换和重新加载。
3. 区分进程首次读取、模型加载、上下文创建和批次边界。进程级配置用新进程对照。另在同一进程以模型甲→乙→甲检查配置残留。记录请求值、解析值和执行值的差异。

### 典型配置边界

以下是排查入口。原生默认值、应用偏好和[基准固定值](../bench/coexistence/mobiinfer_cli.sh)分别记录。完整参数名与支持范围以目标版本的代码和实际运行结果为准。

| 入口 | 行为与应测边界 |
|---|---|
| [模型加载](../src/llama-model.cpp) | `LLAMA_MOE_DECODE_WINDOW` 通常默认 80，0 使用共享池，`auto` 按槽位与层数折算。`LLAMA_MOE_DYNAMIC_WINDOW` 原生默认关，受模型架构、外置专家和上下文数量限制 |
| 预取 | `LLAMA_MOE_LOOKAHEAD_PREFETCH` 原生默认关。开启时 `LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH` 默认 8，上限 16。共享池小于 `2 × 深度 + 8` 时有效深度可归零。`LLAMA_MOE_LOOKAHEAD_HORIZON` 另控提前距离 |
| [读盘和缓存](../src/llama-moe-slot.cpp) | `LLAMA_MOE_IO_THREADS` 首次读取后缓存，默认 4，范围 1–64，非法值回 4。`LLAMA_MOE_O_DIRECT` 要检查直接读和缓冲回退。`LLAMA_MOE_EXPERT_READY`、`LLAMA_MOE_PREFETCH_REFRESH` 需验证实际命中及不兼容组合 |
| 分块与弹性 | `LLAMA_MOE_CHUNK_PAGING` 未设时可能自动选择，显式 0 禁用自动选择，显式 1 可能因布局不兼容失败。检查实际映射量和恢复。`LLAMA_MOE_AUTO_WINDOW` 的[服务上下文策略](../tools/server/server-context.cpp)与 APK 压力回调独立验证 |
| Hexagon | `ADSP_LIBRARY_PATH`、`GGML_HEXAGON_ARCH`、`GGML_HEXAGON_DEVICES` 影响库和会话选择。确认主机库与 DSP 动态库配套。`GGML_HEXAGON_DMA_PACE_MODE` 的 0/1/2/3 对应关、主机、DSP 自动、混合。运行时 setter 作用于进程。`GGML_HEXAGON_DMA_PACE_FORCE` 大于 0 时，模式 0 仍可能[执行调速](../ggml/src/ggml-hexagon/htp-bw-controller.h) |
| Android | `debug.mobiinfer.force_backend` 影响探测。tiled 专家包要求匹配的 HTP 后端，标准 GGUF 的 Vulkan/CPU 回退单测。`debug.mobiinfer.dma_pace_mode` 可固定模式。`runtime.json` 的 `ctx_size`、`io_threads`、`prefetch`、`ready`、`refresh` 等键要与应用默认和原生裁剪交叉验证 |

## 3. 正确性和性能怎么判

**先验证等价性。** 固定模型、分词器、对话模板、输入、seed 和贪心设置，核对 token 序列、正文、停止原因和状态恢复后的续写。验证取消、坏输入、读盘或分配失败后的回滚。崩溃、挂起、串配置、意外后端回退和固定输入输出分叉均阻止通过。正文哈希只覆盖可见文本。涉及状态或 token 的变更需额外采集对应证据。

**冻结比较条件。** 保存源码版本、编译参数、库与权重哈希、设备和系统版本、供电、温控、有效配置、线程与缓存初态。首轮使用新上下文，暖轮在同一进程复用，单独汇报。新进程不代表系统页缓存已清空。内存策略改动至少选两个设备可承受的驻留档位，报告实际池、映射和回收字节，覆盖升压、持续、撤压和反复恢复。

**执行对照。** 按[回放说明](../bench/coexistence/README.md)先做同版本 A/A，再做 A/B。每套五类模拟各独跑一次作为诊断，推理独跑与五类共跑分别执行两组 `A B B A`。每个场景每臂四个独立进程，共 53 个样本。一次共跑包含一条完整的 20 秒轨迹。启动、暖轮、故障、服务和生命周期测试另计。

| 待校准的指标 | 建议允许的最大回退 | 统计口径 |
|---|---:|---|
| 提示词处理和生成速率 | 各下降 3% | 固定输入与输出长度，单位 token/s。CLI 速率按整次请求报告 |
| 首 token 延迟和单步解码 P95 | 各增加 5% | 提交至首个可见片段。单步从设备计时计算，先求每进程 P95 |
| 加载时间、峰值 RSS、映射字节 | 各增加 5%，并满足设备预算 | 分项报告，避免将彼此重叠的内存统计直接相加 |
| 每类模拟帧工作时间 P99 | 增加 5% | 每个回放窗口内先求 P99 |
| 每类模拟帧超时率 | 增加 1 个百分点 | 超过该轨迹帧预算的模拟帧数除以总模拟帧数。另报总帧、严重超时和分阶段数据 |

按每组及所有进程分别取两臂中位数。速率和耗时的相对变化为 `(B/A − 1) × 100%`，A 为 0 时列出绝对差并复核。超时率按百分点相减，例如 2% 到 3% 增加 1 个百分点。保留样本数、变异系数（样本标准差除以均值）和原始记录。A/A 超预算先排查噪声，禁止事后放宽容差。

- **通过**要求证据完整，各组与全组的每个适用指标均在预算内。五类分别判断，吞吐提升不能抵消模拟帧回退。
- **回退**指某项在每组和全组中均超预算。若组间相互矛盾，追加两个完整组并保留旧样本，仍有冲突则待复核。
- **待复核**包括缺少有效对照、采集失败、负载未覆盖、温控不同、异常未解释或缺少必要指标。基准仅采集整次请求和模拟负载，首 token、单步耗时、峰值内存、暖轮及设备侧时间线等需另测。只有能证明基线没有对应能力时才标不适用。

遇到意外收益或回退，先对照迟到拍数、实际读量、DDR 完成率和模拟帧数，排除少做工作造成的假提升。再核对专家缺失、预取命中、读盘等待、DSP 往返或草稿接受计数，单独关闭嫌疑机制并复测。评审记录应列出场景、指标、单位、A、B、差值、样本数、波动、判定与证据位置。
