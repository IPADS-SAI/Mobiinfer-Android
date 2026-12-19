# 外置 MoE 专家统一接口计划

[统一接口与设备配置跟踪任务 #150](https://github.com/IPADS-SAI/Mobiinfer-Android/issues/150) · 设计提案。这次只改文档。当前代码尚不读取下文的 `moe_profile`，现有配置与文件格式继续生效。

目标是让使用已有路由语义和权重布局的新模型，只需提供模型适配和等价测试，就能使用外置专家。模型描述路由和权重，后端声明可执行的操作，设备和模型包对应的配置给出经过验证的参数。新增适配器无需修改缓存淘汰、预取调度、读盘线程池或后端算子。新的数学运算或存储格式单独评审。

[运行时清理计划](mobiinfer-cleanup-plan.md)和 [#28](https://github.com/IPADS-SAI/Mobiinfer-Android/issues/28) 覆盖既有行为。[#129](https://github.com/IPADS-SAI/Mobiinfer-Android/pull/129) 已合入，可复用其加载、解码和槽位回归。本文按[接口评审](https://github.com/IPADS-SAI/Mobiinfer-Android/pull/134#issuecomment-7738282026)和[参数建议](https://github.com/IPADS-SAI/Mobiinfer-Android/pull/134#issuecomment-7738982226)修订，源码链接固定到 [main 的 e280998](https://github.com/IPADS-SAI/Mobiinfer-Android/commit/e2809984b78902458acdf7f4b02a54b31320bd5e)。

## 当前架构与影响面

建议先核实模型包身份、参数来源和内存预算，再逐个迁移适配器，最后调整共享视图的所有权。设备配置可以先复用现有的读盘、淘汰和 DSP 算子。以下调用链来自固定版本的源码，设备上的实际选路和性能需要另行验证。

```text
加载    模型管理 → JNI → MoeRuntime → server_context → 模型与上下文
推理    服务队列 → 模型图 → 路由与视图选择 → 槽位映射 → CPU / Hexagon 计算
缺失    槽位映射或 DSP 回调 → 查驻留表 → 从外置分片读取并安装 → 返回槽位 ID
```

| 时机 | 现有调用链 | 重构边界 |
|---|---|---|
| 加载 | [`LlamaEngine.load`][app-load] 传递主模型和专家路径、预算及上下文长度。[JNI][jni-load] 选择后端，[`MoeRuntime`][jni-runtime] 接管外置模型。Android [直接编入共享服务代码][cmake] | 标准 GGUF 保留自己的后端与 [KV 配置入口][kv-json]。外置 HTP 专家包仍需匹配后端 |
| 参数传递 | `MoeRuntime` 同时填充 [`common_params`][params] 和[进程环境][env-writes]。[服务加载][server-load]通过 [`common`][model-params] 把专家路径及 bank 容量交给模型 | [CLI][cli] 与 Android 共用核心。Android 的配置文件查找和参数范围留在 Android 入口 |
| 执行 | [`post_task`][submit] 提交推理。模型图选择视图。常规映射通过 [`map_custom`][callback] 进入 [`process`][process]，缺失时读取专家。部分驻留 DSP 路径由 [`on_miss`][dsp-miss] 回到 CPU | 加载时只能确定合法候选。层内实际行数、当前驻留和表是否有效决定本次路径，不能把最终路径写死在设备配置里 |
| 请求之间 | [`update_slots`][update-slots] 调用压力处理及可选自动扩缩。[服务端草稿约束][spec-pressure]还会参考映射量 | 同一配置下允许实际物理驻留量和草稿长度变化。设备配置只提供经过验证的初值与上限 |

`e280998` 的 `moe_runtime.cpp` 引用了 59 个不同的 `LLAMA_MOE_*` 名称（按双引号字符串去重）。构造函数在[读取 JSON 前就写入部分环境变量][early-env]，模型[直接读取窗口设置][model-window]，槽位运行时在[构造时另取快照][snapshot]。迁移时先拆开探测、决策和写入，按原顺序验证所有读取方，再逐项移除重复传递。

### 各入口的现有约束

| 入口 | 现状和迁移边界 |
|---|---|
| [`moe_experts` 加载检查][loader] | 外置路径与槽位容量成对提供，仅准入 Qwen3、Qwen3.5、Qwen4 的对应 MoE 架构。校验清单中专家数与 Top-K，bank 至少覆盖模型上限。完整 GGUF 继续走原图 |
| [Qwen3 的 `ffn_gate_inp` 前瞻][q3] | 自行构建三组权重和解码视图，保留静态窗口与手写的单层前瞻 |
| [Qwen3.5][q35] 和 [Qwen4][q4] 的 [`load_routed_expert_tensors`][load-routed] | 共用路由专家加载器。分别保留分离或融合的 Gate/Up、共享专家、注意力、残差以及主干和 MTP 的分界 |
| [`moe_phase_reuse`、`moe_shared_pf_dec_pool`、`moe_dynamic_window`][modes] | 动态窗口限外置 Qwen3.5/Qwen4，与阶段复用互斥。共享池还要求动态窗口为正、bank 等于专家总数且不超过 256 |
| [`chunk_paging_init_config`][paging-default] | `default_global` 另查架构、打包目录、动态窗口、W80、预取 8 和其他兼容条件。显式请求单独校验 |
| Android [`probe_experts_bundle`][probe] 和 [`prefill_accel_arch`][android-arch] | Qwen3.5、Qwen4 包恰有 41 个分片且含 `layer_040.bin` 时，现有估算把最后一个分片视为预测层，按 40 层估算内存。保留低虚拟地址空间限制，以及 Qwen3.5 在非低地址空间、未显式指定时的 `prefill_prefetch_all_rows=0` |
| Android [`arch_supports_elastic`][elastic] | 尚有空架构兼容分支。当前 `probe.is_hybrid_gdn` 直接沿用弹性判断。迁移前分开记录 GDN 层、可弹性扩缩的布局和实际 HTP 拓扑，防止纯注意力模型套用 GDN 内存估算 |
| [`llama_context`][ctx]、[`moe_claim_dynamic_context`][claim] 和 [`acquire_moe_shared_bank`][acquire] | 非 MTP 上下文持有运行时。动态内存区会把视图写回模型，动态窗口和共享池分别保留独占检查 |

## 统一接口

保留模型的路由数学和槽位 ID 张量边界。以下名称表示内部职责，实现优先复用现有类型。首版不增加公开 C 接口、环境变量、GGUF 键或清单版本。

```text
模型适配 → MoEModelSpec ──┐
专家清单 → ExpertLayout ──┼→ 准入、预算与布局 → ExecutionPlan → ContextBindings
设备探测 → BackendCaps ───┤                        ↑
配置与显式覆盖 ──────────┘                   请求值、来源、有效值、原因

模型 Router → 逻辑 ID、权重 → 查驻留表 → 必要时读取并安装 → 槽位 ID → 专家计算
```

| 数据与所有者 | 职责与约束 |
|---|---|
| 模型持有 `MoEModelSpec` | 有序路由层号、合法前瞻目标、每层专家数、Top-K 上限、分组、归一化、缩放与共享专家支路。模型图负责路由、激活和共享专家合并 |
| 模型持有 `ExpertLayout` | 每层权重族、融合方式、专家轴、形状、量化分组、分片偏移与步长、重排表及可用性。仅接纳验证过的打包组合，包括对 `compact_q3k` 的实际支持检查 |
| 后端提供 `BackendCaps` | 取实际可用设备、缓冲区类型、量化和打包支持、间接寻址、部分写入、分块上限、直接读对齐要求。HTP1 缺失时按实际单 HTP 解析，双 HTP 分层使用不同缓冲区时关闭当前分块分页 |
| 加载器解析配置，上下文持有 `ExecutionPlan` | 加载时确定可分配范围、虚拟步长、映射与物理预算、可选执行路径及限制。上下文在范围内绑定当前视图、有效 Top-K、行数上限、预取暂存和每层物理配额。按层实际行数和驻留情况选路 |
| 上下文持有 `ContextBindings` | 维护视图、驻留映射、代数、受保护槽位、在途读和取消。建图与调度使用同一代快照，卸载时排空并释放 |

## 每台设备、每个模型包一份配置

### 文件归属与模型包身份

当前 `MoeRuntime` 从[主 GGUF 的父目录][gguf-dir]读取 [`runtime.json`][runtime-json]。专家目录由应用从模型包根目录另行拼接。下表给出登记路径推导出的查找位置，实际发布包是否含有该文件需要查对应版本的清单。

| Android 登记项 | 配置查找位置（相对包根目录） | 专家目录 |
|---|---|---|
| [Qwen4 Q2_K][bundle-q4]、[Qwen3.5 Q4_K_M][bundle-q35]、[Qwen3 Q4_K_M][bundle-q3] | `models/runtime.json` | `experts-htp-tiled/` |
| [MiniCPM-V 4.7 Q2_K][bundle-v47] | `dense/runtime.json` | `experts/` |

[下载器][download]按 `SHA256SUMS` 逐项下载和校验。若清单包含 `runtime.json`，直接修改会改变摘要，后续更新也可能覆盖本机参数。若清单不含该文件，不能依赖清单下载流程分发它。

**P1 需补齐身份来源。** 现有 JNI 参数缺少模型 ID 和不可变的包修订。[专家清单与草稿的更新检查][bundle-update]只能提供部分证据。应用需把安装时验证的主权重、专家清单与包版本关联起来，再结合[实际选择的草稿][draft-path]和可用后端做匹配。草稿可以缺省、替换或不启用。无法独立确认组合时跳过设备配置。

**P2 建议采用应用私有副本。** 发布工具为一个设备与模型包组合生成一份只含 `moe_profile` 的配置。应用从私有目录读取它，在内存中合入 `runtime.json` 的副本，沿用同一解析器。包内没有 `runtime.json` 时，保留文件缺省的语义，未指定的字段沿用当前入口的默认值。每次加载都从原始输入重新合并，保留无关字段和顶层显式值。若部署方已管理独立的本地副本，也可以直接把块放进该副本。每次部署只选一个设备配置来源，不叠加两份，也不回写受校验的包文件。

本方案不引入 AutoTune。预取、线程数和草稿深度会共同改变内存与读盘开销，单条提示词的最优值也可能随负载改变。发布前对选定组合做对照，设备端只匹配和校验，不在启动时试跑、搜索参数或根据会话指标改写文件。

### 提议的 v1 示例

下列标识和数值仅演示结构，没有性能含义。`package_revision` 必须标识主模型、外置专家的格式与重排版本、所配草稿模型的确切组合。`profile_id` 只用于定位发布记录。

```json
{
  "moe_profile": {
    "version": 1,
    "profile_id": "example-a-r1",
    "match": {
      "device": "example-product-a",
      "soc": "example-soc",
      "ram_tier_gib": 16,
      "backend": "hexagon",
      "htp_sessions": 1,
      "model_id": "example-moe",
      "quant": "Q2_K",
      "package_revision": "example-main3-pack2-draft1",
      "runtime_compat": "example-runtime-v1",
      "mode": "text",
      "context_size": 4096,
      "budget_mb": 6144
    },
    "settings": {
      "prefetch": 4,
      "lookahead_horizon": 2,
      "io_threads": 4,
      "draft_n_max": 3,
      "spec_io_adaptive": false
    }
  }
}
```

### 生成、匹配与撤回

1. **离线生成。** 发布方记录设备产品、SoC、物理内存档、后端和实际 HTP 会话数，绑定模型 ID、量化、包修订、运行时兼容版本、使用模式、上下文长度和预算。记录配置版本、适用构建、对照和测量条件。工具只校验指定值，相同输入生成相同文件。无对照的组合继续使用默认配置。
2. **匹配实际加载目标。** 将当前构造函数中读取配置、探测元数据和写入环境的步骤拆开。设备、部署时登记的包标识、模型元数据、用户预算和实际后端必须独立于 `match` 取得。缺少可信包修订时跳过，不信任配置自报的身份，不扫描整份权重，不收集序列号。只有全部字段精确匹配才采用，禁止只凭 SoC 或文件名套用。
3. **每次加载都按字段解析。** 保持各入口原有显式参数之间的顺序，包括 Android 调试覆盖、旧版顶层 JSON 和 CLI 各自支持的参数。配置仅填补未指定项，其后才取现有默认值。区分缺省、`0`、`false` 和空串。例如顶层 `prefetch=0` 关闭预取，[`layer_windows=""`][layer-windows] 表示等宽。保留现有环境变量语义，CLI 不自动读取 Android 文件。
4. **先校验再分配。** `moe_profile` 版本未知、类型错误、存在未知字段、标识不符或可选块导致布局或预算不合法时，整块弃用并记录一次原因。只在尚未写入环境、分配资源或提交计划时用原规则解析一次。可选私有文件无法解析时同样跳过。原有 `runtime.json` 的语法错误、显式配置错误、坏包、缺失权重、分配和 I/O 失败仍按原规则报告。输出配置 ID、每项请求值、来源、有效值和限制原因。
5. **按加载周期生效。** 选定的配置快照在模型存活期间只读。会话中预算或模式改变时，沿用现有安全扩缩容规则。若离开匹配范围，停止套用原配置的容量请求，按当前预算重新计算。需要改变布局或线程池的切换先重载，不能沿用超预算的计划。移除私有文件或部署副本中的可选块后重载，即可恢复旧配置。

### 重试、重载和压力变化

| 触发条件 | 现有行为 | 拟议处理 |
|---|---|---|
| 启用草稿后加载失败 | 仅在[符合重试条件且时间预算允许时][retry]清除投机类型和草稿路径，再次创建服务 | 重新匹配无草稿组合，重算验证行数和内存。若旧块依赖原草稿，整块丢弃。不得从上次尝试的已合并值继续解析 |
| 预加载视觉投影或首次发图 | [延迟加载路径][vision-reload]先停止文本服务并释放实例，再设置视觉投影路径、重新规划和启动。[`apply_vision_memory_budget`][vision] 遇到手动缓存或预取覆盖会提前返回 | [预加载][vision-eager]和重载都要按实际模式匹配。设备值不设置 `custom_cache_override` 或 `custom_prefetch_override`。按原有手动覆盖语义处理用户输入，计入投影、[GDN 状态][gdn]和分页 KV 开销。不能安全收缩时停止该次加载并报告原因 |
| 内存压力 | [解码在途时推迟压力处理][pressure]。窗口降为零会[禁用预取刷新][drop-refresh]，重新扩容后也不能假定刷新自动恢复 | 保留控制器的安全边界和当前状态。每步不重读文件，重新加载时再按实际目标解析 |

### 参数边界

v1 的 `settings` 只接受下表第二列中的字段，至少指定一项。首版沿用 Android 参数名，严格检查 JSON 类型。其余参数先保留原入口和默认值，新增字段须单独说明约束并验证。发布工具同时报告被顶层配置覆盖的字段，避免比较两份实际相同的配置。

| 分组 | v1 请求值 | 有效值和现有运行时行为 |
|---|---|---|
| 前瞻预取 | `prefetch` 整数 0–16、`lookahead_horizon` 整数 1–4 | 仅对新块使用这个范围。保留 [`normalize_prefetch_depth`][normalize]、[小窗口的默认缩减条件][low-w]和未命中上限。深度和预留槽有耦合，避免再引入独立的 `prefetch_slots`。自适应节流、H1_FRONT、刷新、投票和排名过滤继续受实际行数及已有开关控制 |
| 专家缓存 | `cache_slots` 整数 8–256，限预算内 | [`moe_plan_memory` 的调用点][budget]先给出基线。显式预取会调整缓存以保持总量，显式缓存值又可覆盖这个结果。对新块要重验合计字节、bank、层宽和分页下限。保留 LRU、LFU、LRFU 及半衰期、同量化组再平衡与冷却规则 |
| I/O 与计算重叠 | `io_threads` 整数 1–32 | 沿用 [Android 范围][ranges]。设备决定 `O_DIRECT` 及 4096 字节对齐条件、`pread` 或 `libaio` 的可用性。保留合并读、按需读优先、后台预取竞争时禁用子专家拆读，以及解码重叠模式和行数门限 |
| 投机解码 | `draft_n_max` 整数 1–15、`spec_io_adaptive` 布尔值，限适用的草稿路径 | 正值在[相应 Android 分支][draft]设置基础值和上限，I/O 自适应另有开关。省略时沿用当前行为。保留接受阈值、命中旁路、滞回、冷却和窗口限制。配置上限不保证每一步都生成同样多的草稿 |

### 联合校验

- **前瞻和刷新。** Android 允许 `lookahead_horizon` 为 0–4，原生环境读取会裁剪到 1–8。即使 v1 中的 1 通过字段校验，[`init_prefetch_refresh`][refresh] 在刷新开启时仍要求跨度大于 1、预取和读取均有效等条件。[`prefetch=0` 会关闭刷新][refresh-off]。校验合并后的有效组合。若仅设备配置引入冲突，整块回退，原有显式参数错误仍按旧规则报告。
- **缓存和预取。** 用[已有 Qwen4 非弹性用例][budget-test]说明 `moe_plan_memory` 之后的局部计算。基线为 148 个缓存槽加 12 个预取槽。仅把预取设为 4 会得到 156 个缓存槽。再显式请求 160 个缓存槽，总量会变成 164。后续[分页几何][geometry]仍可能调整布局。需要按最终字节和分块下限复核，不能仅凭这一步判定实际超预算。
- **线程和投机。** Android 的 [I/O 线程初值][threads]为 8，原生环境入口接受 1–64，缺省或非法值取 4。保持各入口原有规则。Android 规划分页时，启用投机且草稿上限为正才按 [`draft_n_max + 1` 裁剪到 1–8 行][verify-rows]，否则按 1 行。实际每步还受当前窗口和控制器约束。

**配置与控制器分工。** 任何配置都不能改变模型路由数学、Top-K 上限或强制绕过后端准入。加载时确定线程池、缓存及预取布局和策略参数。队列排空后的安全边界允许已有扩缩容、物理分块迁移、图失效和重新预留。每步只由现有控制器在上限内决定实际预取、读盘准入和草稿长度。保留 [`llama_moe_env_config::from_env`][env] 快照和 Android [`ScopedEnvGuard`][guard] 的恢复语义，逐步以类型化参数替代传递环境变量，槽位文件不新增裸 `getenv`。热路径不解析 JSON、不查字符串、不为配置增加分配或同步。

**窗口与投机。** [现有 I/O 控制器][spec-use]仅在开关启用、单序列且遥测可用时参与决策。[`compute_win_cap`][win-cap] 先裁剪调用方上限。启用窗口限制且宽度和 `window_max_rows` 均为正时，再取与 `max(0, window_max_rows - 1)` 的较小值，为验证行保留一行。行数为 0 时沿用调用方上限。按实际验证行数选择前瞻过滤与解码视图。多序列、树形草稿和关闭控制器的路径分别保留各自语义。

**观测。** 复用 [`llama_moe_window_max_rows` 与 `llama_moe_get_io_telemetry`][telemetry]。同一上下文按步取唯一专家、未命中、等待纳秒和读取字节的差值，窗口宽度与行数取当前值。按需读与预取命中、浪费分开统计，结合现有跟踪中的步耗时和每专家字节数解释变化。计数重置后重建基线，缺失指标标为不可用。观测仅用于诊断和发布前对照。

## 执行约束

### 同一专家的三个编号

假设第 6 层路由结果为 `[5, 7]`。专家 5 已在槽 1，专家 7 位于分片位置 2，本次装入槽 3。普通窗口应输出 `[1, 3]`。路由权重、预取预测、驻留键和[已验证 CRC 位图][verified]使用层号与逻辑 ID。读盘按分片基址、权重族偏移、文件位置和步长定位。[`materialized_experts` 与 `expert_checksums[*].crc32`][checksums] 按文件位置索引。矩阵乘法消费当前代的槽位 ID。允许合并 I/O，保留输出顺序和重复项。

[`expert_order.direction`][order] 默认为 `position_to_logical`，运行时求逆。`logical_to_position` 可直接使用。无表时用恒等映射，非法排列拒绝加载。让[打包工具][pack]、[按需读取][demand-read]、[直接预取][direct]和延迟安装对非自逆排列得到同一专家。稀疏包缺项沿用原有处理，禁止误读同编号的文件位置。覆盖 [#132](https://github.com/IPADS-SAI/Mobiinfer-Android/pull/132) 的路径。

### 容量、分页和前瞻

- **容量。** 外置包必需权重、形状、计数与偏移在使用前校验，错误应标出层号和原因。仅有外置包时不可假设主 GGUF 保留了完整专家。槽位容量与分页基线始终按 `hparams.n_expert_used` 上限验证。[`set_n_expert_used`][topk] 负数归零、零恢复默认、超限裁剪，值变化时同步并设置 `sched_need_reserve`，不随 Top-K 重分配 bank。
- **虚拟布局。** 分离的 Gate、Up、Down 与融合的 Gate-Up 加 Down 分开验证。[`validate_paging_mode` 与 `plan_paging_layout`][paging] 当前要求三个分离族、同源缓冲区、`ownership_group=1`，并排斥矩阵拆分和 K8 层拆分。启用层的初始虚拟窗口等宽且可整分，`W / chunk_slots = k8_backings` 在 2 到 `HTP_OP_MAX_INPUTS - 2`（当前为 8）之间。
- **物理驻留。** [`rebalance_free` 和 `rebalance_alloc`][rebalance] 在同量化组内按安全边界迁移物理块，每层驻留量 `W_l` 可以不同，虚拟步长不变。[`paging_live_union`][union] 启用时按保证可用的基线和活跃专家并集做准入，必要时预取让位，预算允许时可保留预取基线。禁止把行数统一写成固定扣掉 8 个槽的公式。
- **前瞻。** 当前 [`build_expert_lookahead`][ahead] 按 `il + k` 遍历，遇到无路由器的层即停止。Qwen3 单独预测下一层，[`H1_FRONT`][front] 也依赖早期层号。U5 使用显式目标映射，对模型允许的跨稠密层预测指定目标，未声明时跳过并给出原因。普通前瞻和首层预触发都要验证目标，禁止误用相邻层或跨入 MTP。

### 每层选路与失效

先按 [`use_moe_decode_window`][window] 检查层内实际行数和视图可用性。小批验证可能走解码窗口，最后一层可能只剩一行。`ExecutionPlan` 预先记录合法路径，建图保持[现有分支顺序][routes]。

1. `prefill_split_overlap` 在符合条件的预填充双 bank 路径执行两阶段计算，保留恒等槽位映射。
2. 全驻留 DSP 通过 `GGML_OP_GET_ROWS` 查槽位表。
3. 部分驻留 DSP 通过 `HTP_OP_MOE_MAP_SLOTS` 映射，实际缺失才返回 CPU 补齐，再从矩阵乘法继续。
4. `decode_split_overlap` 重叠 Phase A 的命中专家计算和 Phase B 的缺失读取。要求解码窗口、无专家矩阵拆分、SiLU、三族分离、无偏置和缩放、无 LoRA、无 FFN 前加权，并排除 STEP35。保留 [Phase B 的 `acquire_demand`][demand] 和分阶段掩码。
5. 常规 `build_slot_ids_tensor` 保留可选矩阵拆分。无槽位的层沿用原图。

复用图时匹配[窗口代数和 DSP 代数][graph-key]。槽位表重置或清理必须标记旧表失效，撤销已发布快路径时按 [`invalidate_all_dsp_fastpath`][invalidate] 推进 `dsp_fastpath_gen`。保护使用中的槽和先前写入的行，全部就绪后发布。短读、调度失败或取消时撤销未提交的绑定，排空在途任务，拒绝旧代通知。扩缩失败保留旧视图或执行已验证的共享池回退。停止接收请求并排空后再解除视图和释放资源，构造失败也遵守相同顺序。

### 绑定与释放顺序

[`publish_dec_pointers`][publish] 把动态视图写回模型层，第二个上下文不能提前复用这组指针。构造中途失败时也要[解除已发布的绑定][unwind]。取消解码要[清理辅助状态][abort]，只有成功步才推进分页。正常卸载时，[Android 停止服务并等待工作线程退出][shutdown]，销毁服务后再恢复进程环境。槽位运行时在[停止预取和释放内存区之后][release]才归还模型的动态上下文独占权。

## 分批交付

U0–U5 跟踪统一接口，P0–P5 跟踪设备配置。两条线共用基线与验收证据。先比较配置决策，再迁移适配器，最后改动视图绑定。每批保留独立回退点。

| 批次 | 改动与验收 | 回退点 |
|---|---|---|
| U0 / P0 基线 | 记录三种架构、普通 GGUF、外置包和不兼容组合的每层选路、逻辑 ID、槽位及拒绝原因。保留无配置时 Android 与 CLI 各自的默认值和显式覆盖 | 仅增加基线 |
| U1 / P1 描述 | 提取模型、清单、后端信息与配置字段来源。确认包修订、草稿和实际 HTP 拓扑，分离探测与写入。分开验证 GDN 和弹性能力。覆盖分离、融合、混合量化、稀疏包、双向重排、坏计数和偏移 | 停止构建新描述 |
| U2 / P2–P3 决策 | 生成一份目标配置，在测试中对照新旧计划及失败原因。验证配置匹配、逐字段覆盖、非法块整体回退、窗口上限前后一行及恰好等于上限。Top-K 依次设 0、小值、模型上限、超限、负值和 0，检查裁剪、容量与图预留 | 保留原决策，撤回可选块 |
| U3 / P4 适配 | 依次迁移 Qwen3.5、Qwen4、Qwen3。比较完整权重与同源外置权重、普通与重排包、冷启动与热请求。按模型核对五条路径中能到达的分支及不满足条件时的回退 | 单独回退对应适配器 |
| U4 / P4 绑定 | 验证视觉重载、无草稿重试、物理配额迁移、压力下扩缩、取消、读错、过期回调、第二上下文和换设备配置重载。检查无越代写入、环境泄漏或错误图复用，失败后能继续推理 | 恢复旧绑定和图缓存判据，保留独占检查 |
| U5 / P5 发布 | 先验证一组设备与模型的配置命中及撤回。用第四个小型适配器覆盖稠密与稀疏层交错及 H1_FRONT。检查公共调度、I/O、分页和后端没有新增模型名分支，再进行设备验收 | 撤回目标配置或移除测试适配器。新增生产模型另行评审 |

## 实现与配置发布的验收

- 主机 Debug 和 Release 分别构建，按[已注册用例][tests]选取相关回归。完整接口迁移使用 `ctest --test-dir "$BUILD" --output-on-failure -R '^test-(moe-.*|llama-archs|load-mode-params|model-load-cancel|decode-shared-abort|save-load-state|chunk-pager-rebalance|spec-io-adaptive|gdn-deferred-commit)$'`。其中 `model-load-cancel`、`decode-shared-abort`、`save-load-state` 依赖 `test-download-model`，离线先预置模型或明确记录跳过。涉及服务端自动窗口时另跑已启用的 `test-server-e2e-smoke` 和 `test-server-paged-kv`。
- 先复用已有的[刷新约束][refresh-test]、[窗口裁剪][cap-test]、[重排往返][reorder-test]和 [CPU 分阶段计算等价][split-test]用例。它们无法代替实际设备上的 DSP 缺失恢复验证。
- P2–P4 的专项检查覆盖包更新后身份失配、HTP1 不可用、设备文件损坏、显式零值、跨度与刷新冲突、无草稿重试和文本转视觉。检查包内文件不变，日志能区分命中、被覆盖和整块回退。移除配置重载后应恢复原有决策且无旧环境或视图残留。
- P5 先在同一设备与模型上，用固定提示词对照命中配置与等价的旧入口参数，再与默认配置比较收益。核对实际生效值和选路，避免把回退误记为命中。单个组合的结果只用于该组合。
- 同一输入、量化、后端和 seed 下，核对逻辑路由、token、停止原因、恢复续写和逐步 logits。浮点误差按后端事先约定。检查分阶段负 ID、重复专家、多行验证、预取命中与未命中。用旧客户端和重建客户端验证安装头、公开符号和可观察行为。
- 手机按[性能准入提案](mobiinfer-runtime-contract.md)在两个驻留预算先做同版本 A/A，再做 A/B。每个预算单独匹配配置，固定构建、温控及提示词，区分冷启动与热请求。记录加载耗时、首 token 延迟、设备单步 P95、吞吐、实际 I/O、峰值 RSS 和映射量，补充 `ΔMemAvailable` 或 DMA-BUF/ION 增量，避免遗漏或重复计算 HTP 共享内存。读取字节与等待时间不足以推断带宽和计算占用。完整迁移保留五类前台回放。
- 仅发布数值正确、预算合规且对照支持目标收益的组合。效果落在噪声内、缺少有效对照或目标后端不符时沿用默认值。出现错误专家、错误续写、生命周期异常或可复现的超预算回退时，撤回对应配置或批次，保留输入、构建标识与失败样本。

[loader]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-model.cpp#L1272-L1288
[q3]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/models/qwen3moe.cpp#L332-L349
[q35]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/models/qwen35moe.cpp#L152
[q4]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/models/qwen4exp.cpp#L278
[load-routed]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-model.cpp#L3267-L3275
[modes]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-model.cpp#L2287-L2309
[paging-default]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot-pool.cpp#L404-L417
[probe]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L706-L741
[android-arch]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L1425-L1443
[elastic]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L1444-L1498
[ctx]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-context.cpp#L60
[claim]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot.cpp#L34
[acquire]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot.cpp#L1354
[runtime-json]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L940-L956
[layer-windows]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/minicpm47_moe_config.h#L57-L82
[normalize]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-config.h#L37-L54
[low-w]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot.cpp#L503-L519
[budget]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L1619-L1639
[ranges]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L1143-L1165
[draft]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L1580-L1600
[env]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-env.cpp#L294-L350
[guard]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/android_env_guard.h#L27-L51
[spec-use]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/common/speculative.cpp#L2667-L2691
[win-cap]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/common/speculative-adaptive.h#L728-L739
[telemetry]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/include/llama.h#L1124-L1135
[verified]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot-impl.h#L1925-L1931
[checksums]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/tools/moe/reorder_experts_hotcold.py#L781-L796
[order]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-experts.cpp#L392-L419
[pack]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/tools/moe/experts.py#L119-L149
[direct]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot-pressure.cpp#L1605-L1629
[topk]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-context.cpp#L1876-L1899
[paging]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot-pool.cpp#L114-L179
[rebalance]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-chunk-pager.h#L437-L447
[union]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot-pool.cpp#L528-L559
[ahead]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-graph.cpp#L1543-L1564
[front]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot.cpp#L373-L388
[window]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-graph.cpp#L1187-L1198
[routes]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-graph.cpp#L1842-L1906
[graph-key]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-graph.h#L799-L803
[invalidate]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot.cpp#L2432-L2464
[tests]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/tests/CMakeLists.txt#L278-L282
[vision]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L2189-L2215
[gdn]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/minicpm47_memory.h#L490-L514
[demand]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot.cpp#L5489-L5512
[app-load]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/LlamaEngine.kt#L1757-L1781
[jni-load]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp#L1001-L1041
[jni-runtime]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp#L1167-L1177
[cmake]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/CMakeLists.txt#L38-L82
[kv-json]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp#L1430-L1459
[params]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L1683-L1696
[env-writes]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L2071-L2088
[server-load]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/tools/server/server-context.cpp#L1201-L1216
[model-params]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/common/common.cpp#L1557-L1564
[cli]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/common/arg.cpp#L2304-L2339
[submit]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L2802-L2824
[callback]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot.cpp#L1480-L1524
[process]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot.cpp#L4925-L4964
[dsp-miss]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/ggml/src/ggml-hexagon/ggml-hexagon.cpp#L4549-L4588
[update-slots]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/tools/server/server-context.cpp#L3067-L3073
[spec-pressure]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/tools/server/server-context.cpp#L3246-L3293
[early-env]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L914-L951
[model-window]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-model.cpp#L2340-L2377
[snapshot]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot-impl.h#L884-L893
[gguf-dir]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L824-L847
[bundle-q4]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ModelInfo.kt#L433-L445
[bundle-q35]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ModelInfo.kt#L556-L568
[bundle-q3]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ModelInfo.kt#L628-L636
[bundle-v47]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ModelInfo.kt#L498-L510
[download]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/LlamaEngine.kt#L1319-L1365
[bundle-update]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ModelStorage.kt#L293-L309
[draft-path]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L1316-L1349
[retry]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L2341-L2356
[vision-reload]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L2642-L2678
[vision-eager]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L2268-L2287
[pressure]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-context.cpp#L6848-L6866
[drop-refresh]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot-arena.cpp#L1575-L1589
[refresh]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot-prefill.cpp#L303-L315
[refresh-off]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L1654-L1668
[budget-test]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/tests/test-moe-memory-plan.cpp#L113-L125
[geometry]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L1920-L1951
[threads]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L850-L861
[verify-rows]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L1871-L1883
[demand-read]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot-io.cpp#L2042-L2061
[publish]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot-arena.cpp#L113-L135
[unwind]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot.cpp#L21-L53
[abort]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-context.cpp#L3147-L3165
[shutdown]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp#L2170-L2187
[release]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/src/llama-moe-slot.cpp#L872-L889
[refresh-test]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/tests/test-moe-config.cpp#L665-L694
[cap-test]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/tests/test-spec-io-adaptive.cpp#L105-L128
[reorder-test]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/tools/moe/test_reorder_experts_hotcold.py#L105-L152
[split-test]: https://github.com/IPADS-SAI/Mobiinfer-Android/blob/e2809984b78902458acdf7f4b02a54b31320bd5e/tests/test-moe-decode-split.cpp#L333-L350
