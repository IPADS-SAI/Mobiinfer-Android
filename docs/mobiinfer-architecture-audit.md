# MobiInfer 架构审计与演进路线图

> **状态**: 活跃维护（Living Document）  
> **审计基线**: `main @ 750fcc23`（`release/v0.5.11`，2026-12-23）  
> **覆盖范围**: 全栈静态架构审计（MoE、量化体系、设备/SoC 抽象、Hexagon NPU、核心推理与混合内存、多模态/Omni、Android 安全与生命周期、原生 `.so` 二进制/ABI、CI 与自动化修 Bug 就绪度）

---

## 1. 文档定位、关联关系与维护规范

### 1.1 与现有治理文档的关系

仓库内已有两份高质量的增量重构治理文档，本文件与其形成**互补而非替代**关系：

- [mobiinfer-runtime-contract.md](mobiinfer-runtime-contract.md)：定义保持行为不变重构时的兼容性与性能准入判据。
- [mobiinfer-cleanup-plan.md](mobiinfer-cleanup-plan.md)：记录 B00–B12 与 Batch #4 Class 1 的增量清理进度（已完成环境变量读点 `583 → 64` 收口、`MainActivity.kt` 首轮拆分及 `test-moe-fixture-{a,b}` 接入）。
- **本文档（`mobiinfer-architecture-audit.md`）**：补齐上述两份文档尚未覆盖的 **6 大系统性盲区**，作为全仓架构债务登记表与分阶段目标蓝图：
  1. **CI/CD 与测试孤岛缺失**：仓库零 `.github/workflows/`，`pr-watch` 默认不构建且 `t1=skipped` 自动合入，`run-regression-suite.sh` 正则漏测关键用例；`mobiinfer-cleanup-plan.md` 第 128 行仍引用已删除的 `test-moe-slot-state`。
  2. **量化子系统完全缺位**：未覆盖 `Q2_0` 静默忽略 imatrix、`Q1_0` 缺形状回退与非原子计数器、`quant_rule_lint.py` 漂移、`pack_hexagon.py` 缺失 `IQ3_XXS`/`IQ4_NL`/`MXFP4` 以及 `< 300 MiB` 字节猜量化档位。
  3. **环境变量仅收口了“读”，未消灭“写”总线**：Android 侧仍通过 `ScopedEnvGuard`/`setenv()` 与 `ImageEngine.nativeSetenv` 跨库传参（存在 POSIX `environ` 数据竞争与跨引擎污染），且既有文档仍残留过时的 `LLAMA_MOE_IO_THREADS` 进程级缓存描述。
  4. **设备/SoC/OEM 策略缺乏统一 HAL**：4 套 SoC 映射、3 套 VMEM 阈值（`79`/`73`/`75`）、Xiaomi 品牌分支与 `SM8850+11200+4096` 魔法数耦合仍在持续增生。
  5. **安全、ABI/ODR 与 DSP 内存安全隐患未纳管**：未涵盖双 `ggml` 符号冲突、`g_logger_state` ODR 碰撞、DSP `work_queue` 双执行竞态、`ggml_can_fuse` 栈溢出、DSpine2 旋转 KV 错算、JNI UAF 及本地 HTTP 服务安全面。
  6. **缺乏防反弹护栏**：`MainActivity.kt` 在 `#279/#286` 精简至 3,272 行后已反弹至 **4,177 行（+905 LOC）**；`src/llama-moe-slot-impl.h`（2,714 行）仍把 6 个拆分 `.cpp` 绑定在同一上帝结构体上。

### 1.2 状态图例与维护规则

- **状态图例**：`[ ]` Open（待处理） · `[~]` In Progress（进行中，附 PR/分支） · `[x]` Fixed（已合入 `main`，附 PR 号与验证命令）
- **严格维护规范（禁止退化为只增不减的流水账）**：
  1. **随 PR 同步更新**：任何解决本表条目的 PR，应在同 PR 中把对应 ID 状态更新为 `[x] (#PR)`；若行号因重构漂移，直接覆盖为当前 `main` 的最新锚点，不保留历史行号堆叠。
  2. **定期归档已闭环条目**：每个 minor 版本发布前，将全部 `[x]` 条目从第 4 节移出至版本发布说明，并在顶部更新 `审计基线` Commit SHA，确保登记表始终只反映活体债务。
  3. **禁止直接写入未验证猜测**：新增条目必须具备确切源码路径、符号名、复现机理与验收门禁。

---

## 2. 核心结论与根因归因

### 2.1 三项初始直觉的实证核验（基于 `main @ 750fcc23`）

| 评估维度 | 结论 | 实时代码依据（`750fcc23`） |
|---|---|---|
| **MoE 接口是否已初步形成** | **模型/契约/测试层已见雏形；运行时/配置/后端边界仍未成型** | **进步**：`src/models/moe-registry.inc` + `llama-moe-model-spec.h` 统一了 4 个 MoE 架构注册；`llama-moe-env.{h,cpp}` 消除了核心 `static const getenv` 缓存；新增 `test-moe-fixture-{a,b}` 主机集成测试。<br>**短板**：`src/*moe*` 膨胀至 **45,725 LOC**（71 文件）；6 个 `slot-*.cpp` 共用 2,714 行 `llama-moe-slot-impl.h` 上帝结构体；存在 **202 个 `LLAMA_MOE_*`** 环境变量、**32 处无类型 `get_proc_address` RPC** 与 **67 处 bare `catch (...)`**。 |
| **量化策略是否混乱且无统一接入方式** | **完全属实，且已出现活跃的正确性/契约分裂** | 量化横跨 **7 个割裂层**，新增一个 `ggml_type` 需改 **36+ 文件**。PR `#297` 在 Hexagon 新增了 `IQ3_XXS` 内核，但 `pack_hexagon.py` 未同步且官方文档明确告知不支持；`quantize_q2_0` 静默丢弃 `quant_weights`；`Q1_0` 缺形状回退；`quant_rule_lint.py` 4 处违背 `llama-quant.cpp`；运行时仍凭 `< 300 MiB` 字节阈值猜量化档位。 |
| **手机型号与设备适配是否混乱** | **完全属实，且 OEM/SoC 补丁仍在增生** | 尽管 PR `#405` 解耦了 `HEXAGON_SDK_ROOT` 并扩充至 57 个 Android JVM 测试，APK 内仍并存 **4 套 SoC 识别逻辑**、**3 套冲突 VMEM 阈值（`79`/`73`/`75`）**、PR `#419` 新增 `isXiaomiDevice()` 品牌分支、`SM8850+11200+4096` 跨语言耦合、`ImageEngine` 7 处 `nativeSetenv` 污染及 `vendor/sdcpp-hexagon` 4 处 `opt_arch == 79` 降级 bug。 |

### 2.2 全栈 38 项已验证问题的根因归因

| 根因类别 | 数量 / 占比 | 典型代表 | 治理含义 |
|---|---:|---|---|
| **纯架构缺陷 (`架构`)** | **26 / 38 (68.4%)** | 双 `ggml` 符号导出、`g_logger_state` ODR、无 CI、4 套 SoC 表、双 KV 快照、32 处无类型 RPC、Android 嵌入 7 个 `tools/server/*.cpp`、无统一量化注册表 | 不能靠“头痛医头”点修，必须重划模块边界与契约 |
| **架构放大问题 (`半架构`)** | **6 / 38 (15.8%)** | DSpine2 忽略 Hadamard 旋转 KV、GDN FP16 回滚遇 `ON_DEVICE` 静默跳恢复、`g_moe_runtime` 未加锁 UAF、图融合 `ggml_can_fuse` 栈溢出、DOCX UTF-16 绕过、视觉 `tight_vmem` 逐帧清空 | 局部疏漏因缺乏类型约束、失败显式化与跨层不变量而被放大为静默错算或安全漏洞 |
| **局部实现 Bug (`局部Bug`)** | **6 / 38 (15.8%)** | DSP `work_queue_thread` 双执行竞态、HMX FlashAttn 空指针/`1/0 -> NaN`、Release 剥离专家 ID 越界检查、Server `ret == 2` 死循环、`quantize_q2_0` 忽略权重、`llama_set_moe_prefill_final` 缺空指针检查 | 可独立小 PR 立刻止血（Tier 0） |

**反复导致上述 84.2%（32/38）架构及架构放大问题的 5 条缺失原则**：
1. **缺少单一事实源（SSOT）**：量化类型表、SoC 列表、VMEM 阈值、模型配置与 KV 快照各写多份，修改一处必然漂移。
2. **缺少强类型跨边界契约**：用 `setenv()`、字符串 `get_proc_address`、文件名匹配和字节数阈值替代版本化结构体。
3. **缺少进程/二进制/状态隔离**：双 `ggml` 与僵死 `omni` 共享动态链接符号空间；LLM/ImageGen/TTS 共享进程环境与 4 GiB CDSP VA；主线程与原生线程无统一锁/所有权协议。
4. **以身份（品牌/文件名/型号）替代能力探测**：用 `isXiaomiDevice()`、`qwen4-les-hexagon.gguf`、`SM8850` 代替驱动与元数据探测。
5. **缺少自动化硬护栏（CI + 防反弹）**：零 GitHub Actions、fail-open `pr-watch`、正则漏测与无 LOC/ABI 门禁导致重构收益迅速回弹。

### 2.3 自动化修 Bug 就绪度评分（Live `main @ 750fcc23`：**4.5 / 10**）

| 维度 | 评分 | 当前可用基座 | 阻断自动修 Bug 闭环的核心缺口 |
|---|---:|---|---|
| **离线主机测试** | **6/10** | 134 个 `tests/test-*.cpp`（含 `test-moe-fixture-{a,b}`）、57 个 Android JVM 测试（15,128 LOC）、`scripts/run-regression-suite.sh` | 7 个测试孤岛未打通；`tests/CMakeLists.txt` 缺 `host-fast`/`online` 标签；`DEFAULT_CTEST_REGEX` 静默漏掉 `test-dflash-swa-sink` 与全部量化测试；4 个 `.cpp` + 10 个 `.py` + 28 个 Hexagon 主机测试未入 CTest |
| **CI/CD 与合入闸门** | **2/10** | `CMakeLists.txt` 支持 ASan/TSan/UBSan；`pr-watch` 有 T0 静态检查骨架 | **零 `.github/workflows/`**；`pr-watch` 默认 `RUN_BUILD_CHECK=0`、`MERGE_POLICY=auto` 且 `t1=skipped` 直接放行合入 |
| **配置与状态隔离** | **5/10** | 核心读点收口为 64 处（`llama-moe-env`、`ggml-hexagon-config`） | Android 仍通过 `setenv()`/`ScopedEnvGuard`/`ImageEngine.nativeSetenv` 改全局 `environ`；`llama_jni.cpp` 全局指针无统一 `shared_ptr` 守卫 |
| **可观测性与错误契约** | **3/10** | `RuntimeLogBuffer`、`CriticalLog`、`CrashReportStore` | 10 套割裂日志；Release 崩溃包**零原生日志**；API 24–29 无原生崩溃采集；66 个 JNI 出口无统一错误码体系 |
| **代码可导航与抗膨胀** | **4/10** | `docs/mobiinfer-cleanup-plan.md` 与 `runtime-env-reference.md` | 6 份矛盾 Agent 规范；`MainActivity.kt` 反弹至 4,177 行；`llama-context.cpp` 8,750 行、`matmul-ops.c` 10,632 行；291 MB `vendor/sdcpp-hexagon` 干扰检索 |

---

## 3. 现状边界泄漏 vs 目标分层架构

```mermaid
flowchart LR
    subgraph NOW["现状架构 (main @ 750fcc23): 隐式总线与跨层泄漏"]
        UI1["Android UI / Prefs (4套SoC表 + isXiaomi + SM8850)"]
        JNI1["llama_jni / moe_runtime (setenv总线 + 文件名/300MiB猜档位 + 未加锁指针)"]
        HTTP1["Embedded cpp-httplib (7个tools/server文件 + 空Key/CORS反射 + 2线程DoS)"]
        CORE1["llama_context / dspine / slot-impl.h (2714行上帝结构体 + 32字符串RPC)"]
        HEX1["ggml-hexagon (名称启发式 + 缺bounds检查 + 融合状态污染)"]
        SD1["vendor/sdcpp-hexagon (GGML_MAX_NAME=160 默认导出 + libomni ODR冲突)"]

        UI1 -->|"127.0.0.1 Base64 HTTP"| HTTP1
        UI1 -->|"Main线程直调无锁JNI"| JNI1
        JNI1 -->|"ScopedEnvGuard setenv()"| CORE1
        HTTP1 --> CORE1
        CORE1 -->|"32x get_proc_address"| HEX1
        HEX1 -.->|"反向读 LLAMA_MOE_* / Qcur-3"| CORE1
        SD1 -.->|"全局符号/CDSP VA/nativeSetenv碰撞"| HEX1
    end

    subgraph TGT["目标架构: 单一事实源 + 强类型契约 + 隔离边界"]
        APP2["Android UI & NativeModalityCoordinator"]
        DEV2["DeviceCapabilityProfile HAL (探测 + 显式Quirk表)"]
        ENG2["libllama_engine 无头引擎 (直连JNI, HTTP仅外部可选)"]
        MOE2["MoE + 量化注册表 (llama_moe_config + quant-registry + manifest元数据)"]
        ABI2["ggml_backend_moe_ops 版本化ABI + 纯后端ggml-hexagon"]
        IMG2["符号隔离 libstable-diffusion.so (-fvisibility=hidden -Bsymbolic)"]

        APP2 --> DEV2
        APP2 -->|"直连JNI + MobiError"| ENG2
        DEV2 -->|"只读Profile"| ENG2
        DEV2 -->|"只读Profile"| IMG2
        ENG2 -->|"强类型Config"| MOE2
        MOE2 -->|"单入口vtable"| ABI2
    end
```

---

## 4. 结构化问题登记表（Live `main @ 750fcc23`）

> 共登记 **38** 项已逐行复核的活体缺陷（**23 P0 / 15 P1**；`架构` 26、`半架构` 6、`局部Bug` 6）。所有相对链接均指向仓内真实文件。

### 4.1 原生二进制、ABI/ODR 与构建供应链 (`BIN`)

| ID | 级别 | 根因 | 问题与代码锚点 | 失效机理 / 影响 | 修复方向与验收门禁 | 状态/PR |
|---|---|---|---|---|---|---|
| `BIN-01` | **P0** | 架构 | 双 `ggml` 默认可见性导出 + `+96B` ABI 错位：[tools/imagegen/CMakeLists.txt](../tools/imagegen/CMakeLists.txt) (`L45-46,89-91`)、[vendor/sdcpp-hexagon/CMakeLists.txt](../vendor/sdcpp-hexagon/CMakeLists.txt) (`L284-286,328,337`)、[vendor/sdcpp-hexagon/ggml/src/CMakeLists.txt](../vendor/sdcpp-hexagon/ggml/src/CMakeLists.txt) (`L638-647`)、[ggml/include/ggml.h](../ggml/include/ggml.h) (`L229`) | `SD_BUILD_SHARED_GGML_LIB=OFF` 置 `BUILD_SHARED_LIBS=OFF`，绕过 vendored `ggml` 隐藏可见性；`libstable-diffusion.so` 以 `-DGGML_MAX_NAME=160`（根 `ggml` 为 `64`）全局导出 `ggml_*`，同进程符号互插致 `ggml_tensor` 越界/崩溃 | 对 vendored `ggml` 强制 `-fvisibility=hidden`，`libstable-diffusion.so` 加 `-Wl,--exclude-libs,ALL -Wl,-Bsymbolic` 与 `--version-script` 仅导出 `sd_*`；CI 用 `nm -D` 断言零 `ggml_*` 导出 | `[ ]` |
| `BIN-02` | **P0** | 架构 | `omni` 与 `mtmd` 全局 `g_logger_state` ODR 冲突 + 链接无用 `omni`：[tools/omni/omni-impl.h](../tools/omni/omni-impl.h) (`L155-161`)、[tools/omni/vision.cpp](../tools/omni/vision.cpp) (`L33`)、[tools/mtmd/clip-impl.h](../tools/mtmd/clip-impl.h) (`L443-449`)、[tools/mtmd/clip.cpp](../tools/mtmd/clip.cpp) (`L39`)、[Android-App/.../cpp/CMakeLists.txt](../Android-App/MobiInfer-Android/app/src/main/cpp/CMakeLists.txt) (`L76`) | `omni_logger_state`（首字段 `verbosity_thold=4`）与 `clip_logger_state`（首字段函数指针）同名全局导出，且 `moe_server_core` 将无引用的 `omni` 链在 `mtmd` 之前（另带重复 `stbi_*`/`ma_*`），ELF 互插可跳转地址 `0x4` 触发 `SIGSEGV` | 从 `moe_server_core` 移除 `omni` 与 `voxcpm2_runtime`；重命名为 `g_omni_logger_state`/`g_clip_logger_state` 并隐藏符号；`stb_image`/`miniaudio` 改私有链接；CI 增加静态链接与符号冲突检查 | `[ ]` |
| `BIN-03` | **P0** | 架构 | `buildGgmlCpu_v86` 永久陈旧缓存 + API/工具链割裂：[Android-App/.../build.gradle.kts](../Android-App/MobiInfer-Android/app/build.gradle.kts) (`L85,148,355-361,373,449-453,562,599`) | `buildGgmlCpu_v86` 仅声明 `inputs.property("flexiblePageSizes", true)`，缺失源码 `inputs.dir`，改动 `ggml` 后 Gradle 永久标记 `UP-TO-DATE`；`buildImageGen` 用 `android-29` 而 `minSdk=24`；单 APK 混用 3 套 Hexagon Tools 默认版本 | 为 `buildGgmlCpu_v86` 补齐 `ggml/` 与 `cpp/` `inputs.dir`；统一 `ANDROID_PLATFORM=android-24` 与单一 `HEXAGON_TOOLS_ROOT` 解析；以 `LLAMA_BUILD_MTMD` 替代 `-DLLAMA_BUILD_TOOLS=ON` | `[ ]` |
| `BIN-04` | **P1** | 架构 | 291 MB 非 submodule `vendor/sdcpp-hexagon`（含 27.8 MB `.rodata` 词表）+ 上游分叉锁死与单人供应链：[vocab.cpp](../vendor/sdcpp-hexagon/src/tokenizers/vocab/vocab.cpp) (`L1-9`)、[ModelInfo.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ModelInfo.kt) (`L53-55,99-103`)、[CrashReportUploader.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/CrashReportUploader.kt) (`L20`) | 8 套分词器表无条件编入 `libstable-diffusion.so` 且因 `useLegacyPackaging=true` 全量解压；17/19 模型挂在个人账号 `fengerhu1/*` 且直连 GGUF 缺 SHA-256；更新与崩溃上报走个人域名；14 个无用 `ggml` 后端（~160K LOC）与 106 MB 静态资产拖慢检索与同步 | 给 `vocab.cpp` 加编译宏按需裁剪；迁模型与上报域名至组织命名空间并强制客户端 SHA-256；将 `vendor/sdcpp-hexagon` 外置为 submodule/预构建 AAR；隔离 MobiInfer 扩展头 | `[ ]` |

### 4.2 Hexagon NPU 后端、融合器与 DSP 协议/内核 (`DSP`)

| ID | 级别 | 根因 | 问题与代码锚点 | 失效机理 / 影响 | 修复方向与验收门禁 | 状态/PR |
|---|---|---|---|---|---|---|
| `DSP-01` | **P0** | 局部Bug | `work_queue_thread` 双重执行与提前释放 barrier 竞态：[work-queue.c](../ggml/src/ggml-hexagon/htp/work-queue.c) (`L58-143`) | 当 Op 1 使用 `n < n_threads` 时，`work_queue_run` 不等待空闲 worker 即推进 `idx_read` 并发布 Op 2（`seqn=2`）；在 `L72`（`prev_seqn=1`）后短暂阻塞的 worker 会在 `L75` 读到 Op 2 并执行一次，随后回到 `L61` 见 `seqn(2)!=prev_seqn(1)` 再次执行 Op 2 并二次递减 `barrier`，主线程提前回收栈上任务参数与 VTCM | worker 维护独立 `my_seq` 索引环槽（`my_seq & idx_mask`）或按槽 `task->seq` 推进 `prev_seqn`，杜绝同一槽重复执行；补主机多线程压力单测（TSan） | `[ ]` |
| `DSP-02` | **P0** | 局部Bug | HMX FlashAttention `n_active_blocks == 0` 空指针解引用 + `1/0 -> NaN`：[flash-attn-ops.c](../ggml/src/ggml-hexagon/htp/flash-attn-ops.c) (`L4076-4078,5256-5312,5466-5616`)、[hvx-inverse.h](../ggml/src/ggml-hexagon/htp/hvx-inverse.h) (`L94-114`) | 全 `-inf` mask 块跳过推入 K/V DMA、弹出 Q DMA 后队列为空，`L5295` 未检 `n_active_blocks > 0` 即 `dma_queue_pop` 返回 `NULL` 给 `fa_phase_k_interleave` 致 cDSP 崩溃；`fa_build_d_diag_inv_l` 未用 `hvx_vec_inverse_f32_guard`，`l==0` 产生 `Inf*0=NaN` | 在 KV 循环前显式处理 `n_active_blocks == 0`（无 sink 则输出清零并跳过 KV/norm）；改用 `hvx_vec_inverse_f32_guard`；补全 `-inf` mask 单元回归测试 | `[ ]` |
| `DSP-03` | **P0** | 半架构 | 图融合引擎三联缺陷（失败破坏 `prev`、指针匹配丢 transpose、`ggml_can_fuse` 栈溢出）：[htp-fusion.cpp](../ggml/src/ggml-hexagon/htp-fusion.cpp) (`L28-30,981-1009,1490-1525`)、[htp-opnode.h](../ggml/src/ggml-hexagon/htp-opnode.h) (`L14`)、[ggml-impl.h](../ggml/src/ggml-impl.h) (`L714-727`) | (a) `fuse_unary_mul_glu` 在 `htp_kparams_solve` 之前原地改写 `prev`，失败后污染 `ops[n_ops-1]`；(b) `htp_same_tensor_data` 仅比指针导致跳过 `TRANSPOSE/PERMUTE`；(c) `HTP_OP_MAX_FUSED=36` 传入 `ggml_can_fuse` 写爆 `int idxs[32]` 栈数组（Release 下 `assert` 被剥离，连续 `>=32` 个标量/归一化节点即触发） | 所有 `fuse_*` 改事务式提交（局部副本求解成功再覆盖）；`htp_match_consumer` 校验精确张量或 `(shape,stride,type)`；`htp_fusion_max` 限制 `min(HTP_OP_MAX_FUSED, 31)` 并补 ASan 单测 | `[ ]` |
| `DSP-04` | **P1** | 架构 | Host↔DSP 协议边界缺失与 `t->extra` 截断/原地改图：[main.c](../ggml/src/ggml-hexagon/htp/main.c) (`L714,2241-2260,2398-2401`)、[htp-common.h](../ggml/src/ggml-hexagon/htp-common.h) (`L68-78`)、[htp-fusion.cpp](../ggml/src/ggml-hexagon/htp-fusion.cpp) (`L1686-1688,1717`)、[ggml-hexagon.cpp](../ggml/src/ggml-hexagon/ggml-hexagon.cpp) (`L2545-2820,5829`) | `process_opbatch` 尺寸错配静默 `return` 不回包致 Host 挂死 30s；`proc_op_req` 未边界检查 `src_idx < n_tens`；`htp_tensor::size/nb` 32 位截断；`ggml_hexagon_tensor_clear_flags` 无条件将 64 位 `t->extra` 截断为 `uint32_t`；`htp_fusion_elide_gdn_get_rows` 原地篡改调用方 `ggml_cgraph` | wire 索引全量边界检查且错误必回 `htp_opbatch_rsp`（禁 `abort()`）；`supports_op` 校验 `<= UINT32_MAX`；将融合标记迁至每图 side-table，禁止在 `graph_compute` 中篡改输入 `ggml_cgraph` | `[ ]` |
| `DSP-05` | **P1** | 局部Bug | Release skel `-DNDEBUG=1` 剥离专家 ID 越界检查 -> DSP 堆越界写：[htp/CMakeLists.txt](../ggml/src/ggml-hexagon/htp/CMakeLists.txt) (`L77-79`)、[matmul-ops.c](../ggml/src/ggml-hexagon/htp/matmul-ops.c) (`L2855,9882-9888,9925,10013`) | Release DSP 库编译带 `-DNDEBUG=1`，`scan_expert_ids_n` 等处的 `assert(i02 >= 0 && i02 < n_as)` 被完全移除，非法路由/槽位 ID 直接越界写 `ctx->ddr_spad_base` 中的 `counts`/`matrix_rows` | 将 `matmul-ops.c` 所有运行时专家/槽位 ID `assert` 替换为显式边界判断并返回 `HTP_STATUS_INVAL_PARAMS`；补负/越界 ID 单元测试 | `[ ]` |
| `DSP-06` | **P1** | 架构 | 后端反向依赖模型命名与跨会话 `dcache_clean_at_idle` 竞态：[htp-repack.h](../ggml/src/ggml-hexagon/htp-repack.h) (`L25`)、[htp-kparams.cpp](../ggml/src/ggml-hexagon/htp-kparams.cpp) (`L303-307,752-754`)、[ggml-hexagon.cpp](../ggml/src/ggml-hexagon/ggml-hexagon.cpp) (`L3317-3355,4208-4268`)、[main.c](../ggml/src/ggml-hexagon/htp/main.c) (`L2425-2430`) | `htp-repack.h` 靠 `strncmp(name, "cache_", 6)` 避免原地破坏性 repack 可变 KV；`htp-kparams.cpp` 仍硬编码 `"Qcur-3 ("`/`"indexer_k-3"`（注：受默认关闭的 `opt_q4_*_numerics==2` 门控，但属上层侵入）；`ggml-hexagon` 读取 `LLAMA_MOE_*`；`dcache_clean_at_idle` 为每会话变量但 cDSP L2 跨会话共享 | 禁止对非 `WEIGHTS` buffer 原地 repack；移除 `ggml-hexagon` 中全部 `LLAMA_MOE_*` 与层名探针；`dcache_clean_at_idle` 改为 PD 级原子 epoch | `[ ]` |

### 4.3 核心推理、KV/GDN 混合内存与投机解码 (`CORE`)

| ID | 级别 | 根因 | 问题与代码锚点 | 失效机理 / 影响 | 修复方向与验收门禁 | 状态/PR |
|---|---|---|---|---|---|---|
| `CORE-01` | **P0** | 半架构 | DSpine2 CLSM 读取器忽略 Hadamard 旋转 Q8_0 KV 且未查 `is_evicted()`：[dspine.cpp](../src/models/dspine.cpp) (`L856-905,1725-1743`)、[llama-kv-cache.cpp](../src/llama-kv-cache.cpp) (`L482-500`) | 移动默认 `-ctk q8_0 -ctv q8_0` 会开启 `attn_rot_k/v=true` 存储旋转态 $HK,HV$；`llm_build_dspine` 直接 `ggml_get_rows` 取 `k_raw/v_raw` 与未旋转 `K_blk/V_blk` 拼接送入 FlashAttn，输出静默正交基垃圾；`dspine_draft_step` 未查 `is_evicted()`，空闲驱逐后触发断言/空指针 | 提供 `llama_clsm_read_view` 接口统一校验 `!is_evicted() && !is_flash_streaming()`、按 `seq_id` 选流并显式处理/旋转匹配 `attn_rot_k/v`；补 Q8_0 旋转 KV 对拍单测 | `[ ]` |
| `CORE-02` | **P0** | 半架构 | GDN FP16 回滚平面遇 `ON_DEVICE` 触发 `0 == 0` 静默跳过恢复：[llama-memory-recurrent.cpp](../src/llama-memory-recurrent.cpp) (`L1451-1455`)、[llama-context.cpp](../src/llama-context.cpp) (`L6018-6048`)、[common.cpp](../common/common.cpp) (`L2122-2171`) | `rs_idx > 0` 后若触发 `ON_DEVICE` 检查点，`state_write_data` 抛异常 -> `state_seq_get_size/data` 捕获并返回 `0` -> `update_tgt` 校验 `0 == 0` 静默通过且 `data_tgt` 为空 -> 拒绝回滚时 `load_tgt` 见 `data_tgt.empty()` 直接返回，KV 已截断而 GDN 未恢复，持续污染输出 | 遇 FP16 回滚平面时自动升格至 slot 0 或回退主机序列化而非抛异常；`common_prompt_checkpoint::update_tgt/dft` 将 `ckpt_size == 0` 判为硬失败；补 `RS+ON_DEVICE` 集成单测 | `[ ]` |
| `CORE-03` | **P0** | 局部Bug | Server `ret == 2`（abort）死循环 + `s_copy()` 提前清零 `rs_idx`：[server-context.cpp](../tools/server/server-context.cpp) (`L5358-5414`)、[llama-memory-recurrent.cpp](../src/llama-memory-recurrent.cpp) (`L1894-1917`) | `llama_decode` 返回 `2`（取消）时 `L5383` 为 `// TODO: handle ret == 2`，`err` 为空导致在 `n_batch=1` 死循环并饿死取消队列；`s_copy()` 在 `graph_compute` 前即清零 `mem->rs_idx[seq] = 0`，若计算被取消或回滚，回滚槽位指针永久丢失 | `server-context.cpp` 显式处理 `ret == 2` 清理活跃 slot 并跳出循环；将 `rs_idx[seq] = 0` 延迟到 `on_compute_success()`；补取消/回滚回归测试 | `[ ]` |
| `CORE-04` | **P0** | 架构 | 双 KV 快照存储分裂 + Hadamard 基指纹盲区 + Flash 恢复全层堆内存 OOM：[llama-kv-snapshot-store.cpp](../src/llama-kv-snapshot-store.cpp) (`L290-358`)、[moe_kvsnap.cpp](../Android-App/MobiInfer-Android/app/src/main/cpp/moe_kvsnap.cpp) (`L265-282`)、[llama-kv-cache.cpp](../src/llama-kv-cache.cpp) (`L4174-4232`)、[llama-context-config.h](../src/llama-context-config.h) (`L213`) | `llama_kv_snapshot_store` 与 `moe_kvsnap` 两套 SHA-256 磁盘存储并存；两者均未把 `attn_rot_k/v` 写入指纹/状态头，切换旋转设置后静默错用基向量；Flash 流式恢复先在堆上分配全层 `k_bufs(layers.size())`（1–4 GiB）击穿内存；核心默认 `kv_offload_idle_compact=true` 静默量化非 Android 端 FP32 GDN | 统一收敛到 `llama_kv_snapshot_store` 并移除 `moe_kvsnap.cpp`；状态头与指纹纳入 `attn_rot_k/v`、`v_trans` 与 RoPE 参数；改逐层流式写入 `flash_streamer`；默认 `kv_offload_idle_compact=false` | `[ ]` |
| `CORE-05` | **P1** | 架构 | 投机解码蔓延 + Qwen4 覆盖 `params.n_rs_seq` + 13 个 `q4-*` 探针编入生产 Release：[llama-context.cpp](../src/llama-context.cpp) (`L95-109,161-235`)、[common/speculative.cpp](../common/speculative.cpp) (`L3556-3957`)、[ggml-q4-split-timing.h](../ggml/src/ggml-q4-split-timing.h) (`L36-46`)、[q4-rs-dump.h](../src/q4-rs-dump.h) (`L26,35,59`)、[server-context.cpp](../tools/server/server-context.cpp) (`L3811-3940`) | 11 套投机策略（8.7K LOC / 66 环境变量），`draft-dspine` 在非延迟多槽或恢复后漏清旧状态；`llama-context.cpp:104` 在 `LLAMA_QWEN4_RS` 未设时覆盖调用方 `params.n_rs_seq` 为 `0`；`ggml-q4-split-timing.h` 在 core `ggml` 硬编码 `/data/user/0/com.mobiinfer.demo/files/q4-splits.tsv`（受 `LLAMA_Q4_IO_TIMING` 门控但无条件编译）；Route-A 多模态批处理出错不回滚 `slot.prompt.tokens` | 仅在 `runtime_cfg.qwen4_rs_set` 时覆盖 `n_rs_seq`；全部 `q4-*` 探针收敛至 `-DMOBI_ENABLE_DEV_PROBES=OFF`（Release 默认关）并清除 `ggml/` 内包路径；Route-A 改为先暂存后提交；拆分 `speculative.cpp` 统一 `speculative_strategy` 接口 | `[ ]` |

### 4.4 MoE 专家槽位引擎与 C API (`MOE`)

| ID | 级别 | 根因 | 问题与代码锚点 | 失效机理 / 影响 | 修复方向与验收门禁 | 状态/PR |
|---|---|---|---|---|---|---|
| `MOE-01` | **P0** | 架构 | 进程全局 `setenv()`/`ScopedEnvGuard` 仍作 Android↔`libllama` 配置总线：[llama-moe-env.h](../src/llama-moe-env.h) (`L1-332`)、[llama-moe-env.cpp](../src/llama-moe-env.cpp) (`L1-60`)、[android_env_guard.h](../Android-App/MobiInfer-Android/app/src/main/cpp/android_env_guard.h) (`L1-45`)、[moe_config.h](../Android-App/MobiInfer-Android/app/src/main/cpp/moe_config.h) (`L1-35,112-128`) | 尽管读点已收口至 `llama-moe-env.cpp`，Android 仍通过 90 处 env 写入调用修改进程全局 `environ`（202 个 `LLAMA_MOE_*` 键），与后台 `libomp`/`cpp-httplib`/ART 线程 `getenv()` 并发触发 POSIX UB，且无法同进程隔离双上下文配置 | 将 `llama_moe_env_config` 升格为公开只读结构体 `llama_moe_config` 经 `llama_model_params`/`llama_context_params` 传入；Android 删除 `ScopedEnvGuard` 写总线，仅 CLI 保留 `from_env()` 适配器 | `[ ]` |
| `MOE-02` | **P0** | 架构 | `llama-moe-slot-impl.h`（2,714 行）共享上帝结构体 + 32 处无类型字符串 RPC + 67 处 `catch (...)`：[llama-moe-slot-impl.h](../src/llama-moe-slot-impl.h)、[llama-moe-slot.cpp](../src/llama-moe-slot.cpp)、[llama-moe-slot-arena.cpp](../src/llama-moe-slot-arena.cpp)、[llama-moe-slot-io.cpp](../src/llama-moe-slot-io.cpp) | 7 文件拆分未解耦数据结构（6 个 `.cpp` 共 24.5K LOC 全共享 `impl` 私有成员并堆叠 8+ 缓存/分页/实验模式）；32 处手写 `using ..._fn` 强转 `get_proc_address` 无共享头文件，签名漂移编译期不可见；67 处 `catch (...)` 掩盖故障 | 定义单一版本化 `ggml/include/ggml-moe-ops.h` vtable 取代 32 处字符串 RPC；拆分为 `moe_backing_store`/`moe_io_engine`/`moe_prefetch_controller`/`moe_graph_bridge` 并清退废弃 `slab_experiment`/`fixedva` 模式；收紧 `catch (...)` 为显式错误码 | `[ ]` |
| `MOE-03` | **P1** | 局部Bug | MoE C API 空指针/重复声明 + 非线程安全 `static scratch` + 库内 `SIGSEGV` 劫持：[llama-context.cpp](../src/llama-context.cpp) (`L6878-6880`)、[include/llama.h](../include/llama.h) (`L1038-1041`)、[src/llama-ext.h](../src/llama-ext.h) (`L100`)、[llama-moe-slot-io.cpp](../src/llama-moe-slot-io.cpp) (`L61-65,2240`) | `llama_set_moe_prefill_final` 漏判 `if (ctx)`；`llama_moe_chunk_*mapped_bytes` 重复别名、`llama_moe_pressure_step` 双重声明；`slot-io.cpp:2240` `static std::vector<uint8_t> scratch` 无锁（注：仅在 `mode == 1` dummy I/O 路径触发，邻行 `L2525` 已是 `thread_local`）；库内注册 `SIGSEGV/SIGABRT` 调用非信号安全函数并 `_exit`，覆盖 ART 崩溃处理器 | 补 `if (ctx)`、去重 C API 声明、将 `L2240` 改为 `thread_local`、将信号处理器移出 `libllama` 改为可执行程序 opt-in；在 ASan/TSan 下运行全部 38 个 `test-moe*` | `[ ]` |
| `MOE-04` | **P1** | 架构 | 精确 GGUF 文件名硬编码 + `minicpm5_moe` 预测器侵入通用槽位运行时：[moe_runtime.cpp](../Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp) (`L1081-1084,1595-1596`)、[minicpm5-moe.cpp](../src/models/minicpm5-moe.cpp) (`L195-205`)、[llama-moe-slot.h](../src/llama-moe-slot.h) (`L133-134`) | `qwen4`/`qwen35`/`sage` 仅凭精确 basename（`qwen4-les-hexagon.gguf` 等）识别（`minicpm5` 额外 OR 了 `expert_arch`），重命名即静默丢失全部优化；`minicpm5_moe` 将模型私有预测器张量挂载到通用 `llama_moe_slot_runtime` | 全部模型特性由 GGUF `arch`/元数据 + `moe_profile.json` 驱动，删掉 4 处 basename 判断；将 `predictor_state` 迁回模型/上下文扩展状态 | `[ ]` |

### 4.5 量化策略与接入体系 (`QUANT`)

| ID | 级别 | 根因 | 问题与代码锚点 | 失效机理 / 影响 | 修复方向与验收门禁 | 状态/PR |
|---|---|---|---|---|---|---|
| `QUANT-01` | **P0** | 局部Bug | `quantize_q2_0` 静默忽略 imatrix + `Q1_0` 缺形状回退与非原子计数器：[ggml-quants.c](../ggml/src/ggml-quants.c) (`L2104,2157,2205-2218`)、[llama-quant.cpp](../src/llama-quant.cpp) (`L362-406`) | `quantize_q2_0` 在 `quant_weights != nullptr` 分支仍调用无权重 `quantize_row_q2_0_ref`，在 GGUF 中写入伪 imatrix 元数据；`tensor_type_fallback` 无 `GGML_TYPE_Q1_0`（`QK1_0=128>32`），不整除张量直接抛异常；`q1_0_negative_weight_count` 非原子递增在 `--threads > 1` 下数据竞争 | 修复/显式拒绝 `Q2_0` 的 `--imatrix`（或评估下线已结论收益不佳的 `Q2_0`）；为 `Q1_0` 补充回退类型并将计数器改为 `_Atomic`；纳入 `test-quant-type-selection` 与 TSan | `[ ]` |
| `QUANT-02` | **P0** | 架构 | `pack_hexagon.py` 缺失 `IQ3_XXS`/`IQ4_NL`/`MXFP4` + 36 文件手工接入面：[pack_hexagon.py](../tools/moe/pack_hexagon.py) (`L24-35`)、[htp-repack.h](../ggml/src/ggml-hexagon/htp-repack.h) (`L12-21`)、[docs/gguf-imatrix-quantization-guide.md](../docs/gguf-imatrix-quantization-guide.md) (`L17,31`) | `htp_is_tiled_weight_type` 已支持 `IQ3_XXS`/`IQ4_NL`/`MXFP4`（PR `#297`），但 `pack_hexagon.py::QUANT_TYPES` 漏掉三者且文档宣称不支持；新增一种量化格式需同步修改 36+ 处分散字典与 `switch` | 建立单一量化能力注册表或由 `libggml-hexagon` 导出 `ggml_backend_hexagon_supported_pack_types()` 供打包器动态查询；新增 CTest 一致性校验断言 `htp-repack.h == pack_hexagon.py` | `[ ]` |
| `QUANT-03` | **P0** | 架构 | `quant_rule_lint.py` 规则引擎与 `llama-quant.cpp` 4 处漂移：[quant_rule_lint.py](../tools/moe/quant_rule_lint.py) (`L676,687-688,854-863`)、[llama-quant.cpp](../src/llama-quant.cpp) (`L303,325-327,392-397,1317`)、[quantize.cpp](../tools/quantize/quantize.cpp) (`L513-514`) | `llama-quant` 默认 `quantize_output_tensor=true`（仅 `--leave-output-tensor` 关闭），而 `quant_rule_lint.py` 反向返回 `False`，错算每个模型的 `output.weight`；同时缺失 `clsm_s_down.weight`/`_enorm.weight`/`_hnorm.weight` 3 条 DSpine2 排除规则及 `qk_k<=32` 回退 | 退役 Python 侧重复规则实现，改调 C++ 真相 `llama-quantize --dry-run --json`（复用已有 `llama_quant_compute_types`）作为唯一校验与体积预估后端 | `[ ]` |
| `QUANT-04` | **P0** | 架构 | 运行时以 `< 300 MiB` 字节阈值猜量化档位 + 遗留死亡管线与个人路径：[moe_memory.h](../Android-App/MobiInfer-Android/app/src/main/cpp/moe_memory.h) (`L704-707`)、[moe_runtime.cpp](../Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp) (`L1736`)、[quant_arm.py](../tools/moe/quant_arm.py) (`L65-67`)、[hot_cold_plan.py](../tools/moe/hot_cold_plan.py) (`L139`)、[build_partial_q4k_plan.py](../tools/moe/build_partial_q4k_plan.py) (`L104`) | `is_q2k_layer` 用 `avg_layer_bytes / layer0_bytes < 300 MiB` 推断 Q2_K，任何 15B 级别 MoE（如 `MiniCPM5-15B-A2.5B` Q4_K）均被误判为 Q2_K 触发错误 `ubatch`/预取预算；`tools/moe/` 残留无人消费的 `hotcold-v1` 及硬编码 `moe-exp`/Termux 路径 | 在 `pack_hexagon.py` 生成的 `manifest.json` 写入显式 `quant_tier`/`bytes_per_expert`/`layout`，`moe_memory.h` 与 `moe_runtime.cpp` 彻底删除 `300 MiB` 猜测；清理或归档死亡脚本与个人路径 | `[ ]` |

### 4.6 设备、SoC/OEM 适配与 Hexagon 能力抽象 (`DEV`)

| ID | 级别 | 根因 | 问题与代码锚点 | 失效机理 / 影响 | 修复方向与验收门禁 | 状态/PR |
|---|---|---|---|---|---|---|
| `DEV-01` | **P0** | 架构 | 4 套冲突 SoC 映射 + 3 套冲突 VMEM 阈值（`79`/`73`/`75`）+ vendored `opt_arch == 79`：[ImageEngine.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ImageEngine.kt) (`L90-115`)、[ChatAdapter.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ChatAdapter.kt) (`L495-503`)、[LlamaEngine.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/LlamaEngine.kt) (`L101-108`)、[MoeProfile.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/MoeProfile.kt) (`L455-458`)、[llama_jni.cpp](../Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp) (`L348,1374`)、[ggml-hexagon-config.cpp](../ggml/src/ggml-hexagon/ggml-hexagon-config.cpp) (`L396,767`)、[vendor/sdcpp-hexagon/.../ggml-hexagon.cpp](../vendor/sdcpp-hexagon/ggml/src/ggml-hexagon/ggml-hexagon.cpp) (`L9533-9545,10539`) | `ImageEngine`（10 芯片）、`ChatAdapter`（5 芯片）、`LlamaEngine`（仅 MediaTek）、`MoeProfile`（4 级回退）口径不一；VMEM 阈值在 `79`/`73`/`75` 间互相打架；`sdcpp-hexagon` 4 处 MOSS 融合写死 `opt_arch == 79`，v81/v85 静默失效 | 引入 `common/device-profile.{h,cpp}` 统一探测与决策（单一 `htp_vmem_tier` 阈值、共用 `ggml_hexagon_select_skel_arch`、展示名独立于运行策略）；修复 `opt_arch >= 79`；补多 SoC 黄金主机测试矩阵 | `[ ]` |
| `DEV-02` | **P1** | 架构 | OEM 品牌硬编码增生（`isXiaomiDevice`）+ 跨语言 `SM8850+11200+4096` 魔法数耦合：[ModelPrefsStore.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ModelPrefsStore.kt) (`L152-228`)、[moe_runtime.cpp](../Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp) (`L1880-1884`)、[MainActivity.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/MainActivity.kt) (`L467-470`) | PR `#419` 在 Kotlin Prefs 内联 `xiaomi/redmi/poco/blackshark` 分支禁用弹性缩放；Kotlin 写 `11200 MB` 而 C++ 精确匹配 `SM8850 && budget==11200 && ctx==4096` 才给 `prefetch=8`，任一滑块微调即静默断链 | 将所有 OEM/驱动 workaround 收敛至 `DeviceQuirk` 声明式表（注明原因与退场条件），删除业务层散落的品牌/SoC `if`；默认预取深度按实测 RAM/带宽档位计算而非魔法数精确相等 | `[ ]` |
| `DEV-03` | **P1** | 架构 | `ImageEngine.kt` 7 处 `nativeSetenv` 跨引擎污染 + `build.py` 漏 `v85` + `DEPLOY.md` 漂移：[ImageEngine.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ImageEngine.kt) (`L307,325-334`)、[scripts/snapdragon/build.py](../scripts/snapdragon/build.py) (`L56,143`)、[DEPLOY.md](../DEPLOY.md) | 虽已隔离 `GGML_HEXAGON_ARCH`，`ImageEngine` 仍向全局环境写入 `GGML_HEXAGON_HOSTBUF=1`、`CONV2D=1`、`ADSP_LIBRARY_PATH`，污染同进程 `LlamaEngine`（尤其 v79 需 `HOSTBUF=0`）；`build.py` 缺 `v85`；`DEPLOY.md` 仍写 API 26+/SDK 6.6/MiniCPM 4.7 | 将全部生图配置改为 `imagegen_params` 结构体传入，移除 `nativeSetenv`；将支持架构 `v73..v85` 抽为单一清单供 Gradle/CMake/`build.py` 共用；同步刷新 `DEPLOY.md` | `[ ]` |

### 4.7 Android 安全、并发生命周期与数据持久化 (`APP`)

| ID | 级别 | 根因 | 问题与代码锚点 | 失效机理 / 影响 | 修复方向与验收门禁 | 状态/PR |
|---|---|---|---|---|---|---|
| `APP-01` | **P0** | 架构 | 内嵌 HTTP 服务高危安全面与 2 线程 DoS：[local_api_status.h](../Android-App/MobiInfer-Android/app/src/main/cpp/local_api_status.h) (`L205-231`)、[server-http.cpp](../tools/server/server-http.cpp) (`L282-334`)、[moe_runtime.cpp](../Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp) (`L2926-2970`)、[LlamaEngine.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/LlamaEngine.kt) (`L2994-3015`)、[ModelManagerActivity.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ModelManagerActivity.kt) (`L595-625`) | (a) 允许空 `local_api_key` 在 `0.0.0.0` + mDNS 明文开放全网调用；(b) 开启 LAN（`loopback_only=false`）时跳过 Host/Origin 校验且任意反射 `Origin` + `Access-Control-Allow-Credentials: true`，手机浏览器任意网页可跨域窃取 `127.0.0.1` 推理；(c) 空 Key 下 loopback 恶意 App 伪造 `X-MobiInfer-Client: app` 隐身劫持槽位；(d) 固定 `max_threads=2` 下 2 条慢连接即可永久卡死 App 自身聊天 | 应用内聊天改走直连 JNI，关闭外部 API 时不监听端口；开启外部 API 强制生成高熵随机 Key（禁空 Key）；删除任意 `Origin` 反射，始终对 loopback 校验 Host；禁止无 `internal_token` 时信任 `X-MobiInfer-Client`；限制单 IP 连接数与 payload 上限 | `[ ]` |
| `APP-02` | **P0** | 半架构 | `llama_jni.cpp` 未加锁解引用 `g_moe_runtime` 致原生堆 UAF：[llama_jni.cpp](../Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp) (`L426-427,1685-1691,4156-4161,4218-4246`)、[LlamaEngine.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/LlamaEngine.kt) (`L2369-2383`) | `unload_native_state()` 在 `llamaDispatcher` 持 `g_moe_runtime_mtx` 移走并析构 `g_moe_runtime`，而主线程直调的 `setEnableThinkingNative` 及 `nativePressureStep`/`nativeMoeStats` 等入口均未加锁读取 `g_moe_runtime`，切换/卸载模型时并发触发 UAF / `SIGSEGV` | 将 `g_moe_runtime` 改为 `std::shared_ptr<MoeRuntime>`，所有 JNI 入口统一经 `acquire_moe_runtime()` 持锁取快照；UI 变更统一走 `llamaDispatcher` 并检查 `_nativeCallTimedOut` | `[ ]` |
| `APP-03` | **P0** | 架构 | `llamaDispatcher` 挂起重入 + `onDestroy` 误杀 Local API + 嵌入 7 个 `tools/server/*.cpp`：[LlamaEngine.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/LlamaEngine.kt) (`L3129-3220,3675-3701,3734-3784`)、[MainActivity.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/MainActivity.kt) (`L2431,4124-4166`)、[Android-App/.../cpp/CMakeLists.txt](../Android-App/MobiInfer-Android/app/src/main/cpp/CMakeLists.txt) (`L62-76`) | `sendUserPrompt` 在 loopback SSE 挂起期间释放 `llamaDispatcher`，并发 `stopLocalApi()` 见 `isReady==false` 直接停掉底层回环服务器；按返回键退出 `MainActivity` 无视活跃 `LocalApiForegroundService` 强杀引擎；Android 为复用多轮/投机逻辑被迫直编 7 个 HTTP 服务器源文件 | 推理与生命周期切换用不可重入协程 `Mutex` 串行；将 `LlamaEngine` 生命周期上收至 Application/Service 协调器；抽离无 HTTP 依赖的 `libllama_engine` 供桌面 server 与 Android 共用 | `[ ]` |
| `APP-04` | **P1** | 半架构 | DOCX 无 BOM UTF-16 绕过 XXE 防护 + PDF CMap 堆炸弹 + Release `LOGi` 泄露 Prompt：[DocumentTextExtractor.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/DocumentTextExtractor.kt) (`L490-528,630-650,1569-1595`)、[logging.h](../Android-App/MobiInfer-Android/app/src/main/cpp/logging.h) (`L11,40`)、[llama_jni.cpp](../Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp) (`L2805-2809`)、[DiagnosticReportBuilder.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/DiagnosticReportBuilder.kt) (`L132`) | 无 BOM UTF-16 通过严格 UTF-8 解码含 `\0` 字节，绕过正则 `<!DOCTYPE/ENTITY>` 检测后由 Expat 自动识别展开（Billion Laughs）；PDF CMap 缺全局条目上限可致 OOM；Release 构建 `LOGi` 在直接 JNI 视觉路径打印完整 `formatted_user_prompt` 并被诊断包采集（违背“不含用户 Prompt”声明），`moe_runtime.cpp:3797` 永久明文追加 `benchmark.jsonl` | 改用 `XmlPullParser`（禁 `PROCESS_DOCDECL`，遇 `DOCDECL`/`ENTITY_REF` 硬拒绝）并增加 XML §F.1 编码嗅探；设全局 CMap 上限；全量禁止在 `LOGi`/`benchmark.jsonl` 记录用户 Prompt/回复正文，仅记字节/token 统计 | `[ ]` |
| `APP-05` | **P1** | 架构 | `messages.json` 非原子 1 Hz 覆写丢历史 + 下载校验前 rename TOCTOU / 跨镜像拼接：[ConversationStore.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ConversationStore.kt) (`L238-246,436,526`)、[LlamaEngine.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/LlamaEngine.kt) (`L923-940,1031-1041,1196-1201,1381-1395,1573`)、[ModelStorage.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ModelStorage.kt) (`L357`) | 流式每秒 `file.writeText` 原地覆写 `messages.json`，LMKD 杀进程即截断 JSON，下次启动静默清空整段历史；模型下载先 rename `.tmp` 到正式路径再校验大文件 SHA-256，且跨镜像 `Range` 续传无 `If-Range`/ETag 绑定可拼出损坏文件 | `messages.json` 改 `.tmp + fsync + atomic rename` 并移除每秒全目录扫描；严格做到**先校验 `.tmp` 哈希再原子 rename**；断点续传绑定源 URL/ETag 并加 `SHA256SUMS` 长度上限与安全重定向 | `[ ]` |

### 4.8 多模态、Omni、视觉与生图/语音 (`MM`)

| ID | 级别 | 根因 | 问题与代码锚点 | 失效机理 / 影响 | 修复方向与验收门禁 | 状态/PR |
|---|---|---|---|---|---|---|
| `MM-01` | **P0** | 架构 | 跨模态 RAM 与 CDSP 4 GiB VA 争抢 + 异步卸载竞态：[ImageStackLifecycleCoordinator.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ImageStackLifecycleCoordinator.kt) (`L190-215`)、[SystemPrompts.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/imagegen/SystemPrompts.kt) (`L99-114`)、[TtsActivity.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/TtsActivity.kt) (`L183-233,654-662`) | `fitsAlongsideLanguageModel` 仅查 `availMem >= file + 512MB`，忽略 6.4 GB VAE 解码峰值与 CDSP 4 GiB 共享 VA，且生图硬编码 `HTP0` 破坏非骁龙机；LLM ↔ TTS 切换时旧模型异步销毁与新模型加载并发触发双峰值 LMKD 强杀 | 建立进程级 `NativeModalityCoordinator` 互斥锁，强制等待旧模态彻底释放（含 CDSP 会话关闭）后再初始化下一模态；生图后端按 `DeviceCapabilityProfile` 选择 | `[ ]` |
| `MM-02` | **P1** | 半架构 | 视觉 `tight_vmem` 逐帧清空 63/64 视频帧 + ImageGen 死回调/无法取消/JNI 线程泄漏：[llama_jni.cpp](../Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp) (`L2627-2639,2816-2836`)、[imagegen.cpp](../tools/imagegen/imagegen.cpp) (`L69,198-226,395-402,489-498`)、[image_jni.cpp](../Android-App/MobiInfer-Android/app/src/main/cpp/image_jni.cpp) (`L39,69-77,273`)、[ImageProgressUi.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/ImageProgressUi.kt) (`L64-92`) | `tight_vmem` 下每帧 `prefillImage()` 触发 `reclaim_vision_context()` 抹掉前一帧，64 帧视频只剩最后一帧；`imagegen.cpp:201` 提前 `return` 使全部加载进度回调成死代码，`ImageProgressUi.onStep` 恒返回 `true` 致生图不可取消，`attach_env` 无 `DetachCurrentThread`，VAE tiling 在 `/proc/meminfo` 失败时 fail-open | 视觉 KV 回收仅在每轮开始触发并补 `n_ctx` 预算检查；修复 `step_cb` 顺序、接入原子取消标志与 RAII `ScopedJniAttach`；VAE tiling 改为 fail-closed 并清理 `image_jni.cpp` 硬编码 `/data/user/0` 日志 | `[ ]` |
| `MM-03` | **P1** | 架构 | VoxCPM2 丢弃采样率 + 32K FP32 KV 浪费 ~1.3 GiB + 3 套割裂 TTS 栈与 45K `tools/omni` 债务：[omni_jni.cpp](../Android-App/MobiInfer-Android/app/src/main/cpp/omni_jni.cpp) (`L32-73,144,166,173`)、[voxcpm2_llm.cpp](../tools/omni/voxcpm2/voxcpm2_llm.cpp) (`L42`)、[voxcpm2_runtime.cpp](../tools/omni/voxcpm2/voxcpm2_runtime.cpp) (`L299,390`)、[voxcpm2_transformer.cpp](../tools/omni/voxcpm2/voxcpm2_transformer.cpp) (`L741-742`)、[omni.cpp](../tools/omni/omni.cpp) (`L3864-3955,4832-4853,5967-5985`) | `omni_jni.cpp:173` 传 `nullptr` 丢弃 `sampleRate` 致 44.1/48 kHz 克隆音频 3× 变速失真，`readWavF32` 假设固定 44 字节头；`max_steps=200` 却硬分配 32K FP32 KV（~1.3 GiB）并每 token 重开 `ifstream`；`tools/omni` 含进程全局线程标志、队列泄漏及库内 `fork()/system()` | 修复 chunk-aware WAV 解析并透传 `sampleRate`；移动端 VoxCPM2 KV 缩至 2048/F16、mmap 词表、接入流式取消；将 `voxcpm2` 独立抽至 `tools/voxcpm2/` 并退役僵死 `tools/tts` 与无用 `omni` 耦合 | `[ ]` |

### 4.9 CI/CD、测试孤岛、可观测性与代码卫生 (`AUTO`)

| ID | 级别 | 根因 | 问题与代码锚点 | 失效机理 / 影响 | 修复方向与验收门禁 | 状态/PR |
|---|---|---|---|---|---|---|
| `AUTO-01` | **P0** | 架构 | 零 `.github/workflows/` + fail-open `scripts/pr-watch/`：[config.env](../scripts/pr-watch/config.env) (`L17,25,30`)、[merge-ready.sh](../scripts/pr-watch/merge-ready.sh) (`L36`)、[review-one.sh](../scripts/pr-watch/review-one.sh) (`L188,209`) | 仓库无任何 GitHub Actions；`pr-watch` 默认 `RUN_BUILD_CHECK=0`、`MERGE_POLICY=auto`、`ALLOW_FORK_MERGE=true`，`merge-ready.sh:36` 允许 `t1=skipped` 自动合入；开启后离线 `bwrap ctest` 又未排除联网用例必然假失败 | 新增 `.github/workflows/ci.yml`（L0 主机 Debug + ASan/UBSan + Android `:app:testDebugUnitTest`）；`pr-watch` 改为调 `run-regression-suite.sh --tier L0`、`RUN_BUILD_CHECK=1` 且 `t1 == "pass"` 强拦截 | `[ ]` |
| `AUTO-02` | **P0** | 架构 | 7 个测试孤岛 + `DEFAULT_CTEST_REGEX` 静默漏测关键用例：[run-regression-suite.sh](../scripts/run-regression-suite.sh) (`L21`)、[tests/CMakeLists.txt](../tests/CMakeLists.txt) (`L139,286,509-520`) | `tests/CMakeLists.txt` 无 `host-fast`/`online`/`model` 标签；`run-regression-suite.sh:21` 正则漏掉 `test-dflash-swa-sink`、`test-quantize-q1-0-weighted`、`test-quantize-fns`、`test-alloc`、`test-llama-archs`；另有 4 个 `.cpp`、10 个 `.py`、2 个 Android C++、28 个 Hexagon 主机测试和 14 个 `tools/moe/` 测试游离于 CTest 之外 | 为 `tests/CMakeLists.txt` 全量加 `LABELS`（`host-fast`/`online`/`model`），用 `ctest -L host-fast` 替代易过期正则；补齐全部未注册 C++/Python/Hexagon/Android 主机测试到 L0 | `[ ]` |
| `AUTO-03` | **P1** | 架构 | 10 套日志渠道、Release 崩溃包零原生日志与无类型 JNI 错误码：[llama_jni.cpp](../Android-App/MobiInfer-Android/app/src/main/cpp/llama_jni.cpp) (`L747-781`)、[CrashReportStore.kt](../Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/CrashReportStore.kt) (`L152`)、[moe_runtime.cpp](../Android-App/MobiInfer-Android/app/src/main/cpp/moe_runtime.cpp) (`L2651`) | `llama_log_set` 仅写 logcat 和 256 字节缓冲，`runtime.log` 无人读取，Release 崩溃报告采集 `includeLogcat=false` 导致现场日志全黑；API 24–29 无原生崩溃捕获；66 个 JNI 接口混用 `-1/false/null/RuntimeException` 吞掉根因分类 | 在 `llama_log_set` 与 `common_log_main()` 挂载有界原生环形缓冲区并接入诊断/崩溃包（含 `[*-cfg]` 脱敏摘要与 skel 指纹）；统一 JNI `MobiError { domain, code, detail }`；补 API 24–29 信号捕获 | `[ ]` |
| `AUTO-04` | **P1** | 架构 | 上帝文件反弹失控 + 6 份矛盾 Agent 规范 + 僵死子系统与根目录杂物：[mobiinfer-cleanup-plan.md](../docs/mobiinfer-cleanup-plan.md) (`L107,128`)、[AGENTS.md](../AGENTS.md)、[Android-App/AGENTS.md](../Android-App/AGENTS.md)、[CLAUDE.md](../CLAUDE.md)、[tools/server/server.cpp](../tools/server/server.cpp) | `MainActivity.kt` 从 3,272 反弹至 4,177 行（+905）；6 份 Agent 文档在仓库名、DCO、`CLAUDE.md` 追踪、分支规范上互相冲突；6.8K 行未编译 `server.cpp`、800 文件双 WebUI、根目录 6 份实验报告（`PPL_TUNING_*.md` 等）与 `benches/` 持续污染仓库与 Agent 上下文 | 在 CI 增加大文件 LOC 棘轮检查（禁净增）；合并为唯一根 `AGENTS.md`（删除冲突文档）；清理死 `server.cpp`/双 WebUI，将实验笔记归档至 `docs/experiments/`，并同步更新 `mobiinfer-cleanup-plan.md` | `[ ]` |

---

## 5. 四大目标架构设计蓝图

### 蓝图 1：统一量化能力注册表与声明式配方体系（收敛 `QUANT-01..04`）

1. **单一量化能力注册表（`quant/quant-registry.json` 或 `.def`）**：
   - 集中声明每种 `ggml_type` 的 `block_size`、`type_size`、`supports_imatrix`、`requires_imatrix`、`shape_fallback_type`、Hexagon 瓦片/紧凑布局支持及算子矩阵（`MUL_MAT` / `MUL_MAT_ID` / `GET_ROWS` / `HVX_32X4` / `HMX`）。
   - `tools/moe/pack_hexagon.py` 改为通过 `libggml-hexagon` 导出的 `ggml_backend_hexagon_supported_pack_types()` 动态查询支持类型，配合 CTest 一致性测试永久杜绝 `IQ3_XXS` 式前后端脱节。
2. **声明式配方 `quant-recipe-v1` + C++ 唯一校验器**：
   - 将 `quant_arm.py` JSON、`--tensor-type-file` 与 `convert_gguf_hexagon.py` 统一到同一 Schema；退役 `quant_rule_lint.py` 重复规则代码，直接调用 `llama-quantize --dry-run --json`（复用 `llama_quant_compute_types`）。
3. **显式 `manifest.json` 量化画像**：
   - 打包时持久化 `quant_tier`、`dominant_expert_type`、`bytes_per_expert`、`pack_layout`、`arch` 与推荐运行参数，使 `moe_memory.h` 与 `moe_runtime.cpp` 彻底删除 `< 300 MiB` 字节猜测与 4 处 GGUF 文件名硬编码。

### 蓝图 2：强类型配置结构体与版本化后端 ABI（收敛 `MOE-01..04`、`DSP-04/06`）

1. **终止 `setenv()` 进程总线**：
   - 基于现有 `llama-moe-env.{h,cpp}` 与 `ggml-hexagon-config.{h,cpp}`，将 `llama_moe_config` 与 `ggml_hexagon_config` 提升为带 `struct_size`/`abi_version` 的 C 结构体，通过 `llama_model_params`/`llama_context_params` 显式传递。
   - 环境变量解析仅保留为 CLI 的 `*_config_from_env()` 适配层；Android JNI 移除 `ScopedEnvGuard` 写总线与 `ImageEngine.nativeSetenv`。
2. **单一版本化后端扩展 vtable（`ggml/include/ggml-moe-ops.h`）**：
   - 以单一 proc `"ggml_backend_get_moe_ops"` 返回版本化函数表 `struct ggml_backend_moe_ops`，替换 32 处无类型 `ggml_backend_reg_get_proc_address` 强转；`ggml-hexagon` 不再反向读取任何 `LLAMA_MOE_*` 或模型层名。
3. **解耦 `llama-moe-slot-impl.h`**：
   - 按 `moe_backing_store`（仅保留验证通过的 chunk-paging / 共享池实现，清退实验模式）、`moe_io_engine`、`moe_prefetch_controller`、`moe_graph_bridge` 四块独立封装，并把 `minicpm5_moe` 预测器状态移出通用槽位运行时。

### 蓝图 3：主机可测的三段式 Device Capability Profile HAL（收敛 `DEV-01..03`）

1. **Stage 1 — `IDeviceProbe -> RawDeviceFacts`**：启动时一次性采集只读事实（`android_api`、OEM/SoC 遥测字段、`Context.filesDir`、CPU 簇频率与全核 ISA 交集、物理内存、通过 `ggml-hexagon` 单一入口查询的 FastRPC `htp_arch`/`nsp_domains`/`max_vmem`/`skel_caps`、磁盘已有 `libggml-htp*.so` 及 Vulkan 堆信息），删除 `llama_jni.cpp` 重复的 FastRPC 结构体拷贝与全部 `/data/user/0/...` 路径字面量。
2. **Stage 2 — 纯函数策略求解器 `resolve_device_profile(RawDeviceFacts, Overrides) -> DeviceCapabilityProfile`**：零 Android/OS 调用，100% 可在 Linux 主机执行黄金矩阵测试（覆盖 SM8450..SM8975、Xiaomi HyperOS、MediaTek、Exynos、API 28 空 `SOC_MODEL` 与探针崩溃回退）。统一输出单一 `htp_vmem_tier`、LLM 与 ImageGen 共用的 skel 选择结果、默认内存预算与预取深度。
3. **Stage 3 — 隔离式 `DeviceQuirk` 注册表与纯展示映射**：将真正必要的驱动/系统规避（如 SM8750 双会话、Xiaomi HyperOS mmap 限制、v79 `HOSTBUF=0`、v81 DFlash2 split fence）收敛为带退场条件的命名 Quirk 枚举；芯片营销名仅存于 UI 展示映射表，绝不参与运行逻辑分支。

### 蓝图 4：无头引擎、模态协调、符号隔离与自动化修 Bug 闭环（收敛 `BIN-01..03`、`APP-01..05`、`MM-01..03`、`AUTO-01..04`）

1. **无头 `libllama_engine` + 可选外部 HTTP**：把多轮 KV 复用、检查点、投机验证与会话快照从 `tools/server/server-context.cpp` 抽离为无 HTTP/JSON 依赖的 `libllama_engine`。Android 应用内聊天直连 JNI 消除 Base64 7–10× 复制与 2 线程 DoS；用户主动开启外部 Local API 时才启动强制随机 Key、禁用任意 `Origin` 反射的 HTTP 服务。
2. **进程级 `NativeModalityCoordinator` 与二进制符号隔离**：统一串行管理 LLM / ImageGen / TTS 加载与 CDSP 会话释放；`libstable-diffusion.so` 强制隐藏全部 `ggml_*` 符号；从 `moe_server_core` 剥离无用 `omni` 与 `voxcpm2_runtime`。
3. **自动化修 Bug 闭环（CI + 原生可观测性）**：以 `.github/workflows/ci.yml` + `ctest -L host-fast`（Debug + ASan/TSan）+ `:app:testDebugUnitTest` + fail-closed `pr-watch` + 文件 LOC 棘轮构成确定性红绿门禁；以原生日志环形缓冲 + 脱敏 `[*-cfg]` 快照 + `MobiError` 结构体打通现场崩溃到离线复现单测的闭环。

---

## 6. 分阶段 PR 落地清单（Tier 0 → Tier 3）

每个 PR 严格控制单一主题、可独立回退，并绑定可执行验收门禁：

### Tier 0 — 紧急止血（安全、崩溃、ABI/ODR、静默错算，1 周内）

| PR 切片 | 覆盖 ID | 改动边界 | 验收门禁 |
|---|---|---|---|
| `PR-T0-1` | `BIN-01`, `BIN-02`, `BIN-03` | `libstable-diffusion.so` 隐藏可见性 + version script；`moe_server_core` 移除 `omni`/`voxcpm2_runtime` + 重命名 `g_logger_state`；`buildGgmlCpu_v86` 补 `inputs.dir` + 统一 `android-24` | `nm -D libstable-diffusion.so` 零 `ggml_*`；APK 无 `libomni.so` 符号冲突；修改 `ggml-cpu` 后 Gradle 触发重建 |
| `PR-T0-2` | `DSP-01`, `DSP-02`, `DSP-03`, `DSP-05` | 修 `work_queue_thread` 双执行竞态；修 HMX FA `n_active_blocks==0` 与 `inverse_f32_guard`；事务化 `fuse_unary_mul_glu` + 限 `htp_fusion_max <= 31`；`matmul-ops.c` 专家 ID 显式边界检查 | 新增主机 TSan/ASan 单测覆盖 `work_queue`、`ggml_can_fuse(36)` 与越界专家 ID；L1 5-arch ELF 审计全绿 |
| `PR-T0-3` | `CORE-01`, `CORE-02`, `CORE-03`, `MOE-03` | DSpine2 校验 `attn_rot_k/v` 与 `is_evicted()`；GDN FP16 回滚平面遇 `ON_DEVICE` 升格/回退且禁 `0==0` 静默通过；`server-context.cpp` 处理 `ret==2`；`rs_idx=0` 延后至 `on_compute_success`；修 `llama_set_moe_prefill_final` 空指针与 `slot-io.cpp:2240` `thread_local` | 新增主机单测覆盖 Q8_0 旋转 KV + DSpine2、`RS+ON_DEVICE` 检查点、`abort(ret==2)` 取消不卡死；`test-moe-fixture-{a,b}` ASan/TSan 通过 |
| `PR-T0-4` | `APP-01`, `APP-02`, `APP-04`, `APP-05` | 外部 Local API 强制随机 Key、删任意 CORS `Origin` 反射、禁无 token 信任 `X-MobiInfer-Client`；`g_moe_runtime` 改 `shared_ptr` 持锁获取；DOCX 改 `XmlPullParser` + CMap 上限；删 `LOGi` 明文 Prompt；`messages.json` 原子写入 + 下载先校验后 rename | Android JVM 单测全绿（含新增 UTF-16 XXE、CORS/Auth、原子存储、并发卸载用例） |
| `PR-T0-5` | `QUANT-01`, `QUANT-02`, `DEV-01` (点修) | 修/拒绝 `quantize_q2_0` imatrix；补 `Q1_0` 回退与原子计数；`pack_hexagon.py` 补 `IQ3_XXS`/`IQ4_NL`/`MXFP4`；修 `vendor/sdcpp-hexagon` 4 处 `opt_arch >= 79` | `test-quantize-q1-0-weighted`、`test-quant-type-selection`（含 Q1_0/Q2_0）与 `test_pack_hexagon.py` 全绿 |

### Tier 1 — 自动化门禁与测试统一（1–2 周）

| PR 切片 | 覆盖 ID | 改动边界 | 验收门禁 |
|---|---|---|---|
| `PR-T1-1` | `AUTO-02` | `tests/CMakeLists.txt` 全面标注 `host-fast`/`online`/`model`；注册遗漏的 4 `.cpp` + 10 `.py` + 2 Android C++ + 28 Hexagon 主机测试；`run-regression-suite.sh` 改用 `ctest -L host-fast` | 无网环境一键跑通 `scripts/run-regression-suite.sh --tier L0 --configure-host`，包含 `test-dflash-swa-sink` 与全部量化测试 |
| `PR-T1-2` | `AUTO-01`, `AUTO-04` (护栏) | 新增 `.github/workflows/ci.yml`（L0 Debug + ASan/UBSan + `:app:testDebugUnitTest` + 大文件 LOC 棘轮）；`scripts/pr-watch/` 默认 `RUN_BUILD_CHECK=1` 且 `t1 == "pass"` 强门禁 | PR 触发 CI 自动跑绿；故意引入编译/单测失败可被 `pr-watch` 与 CI 阻断 |
| `PR-T1-3` | `AUTO-03`, `CORE-05` (探针) | 原生日志环形缓冲接入 `CrashReportStore`/`DiagnosticReportBuilder` + `MobiError`；将 13 个 `q4-*` 探针收敛至 `-DMOBI_ENABLE_DEV_PROBES=OFF`（Release 默认关）并清除 `ggml/` 内 `/data/user/0` 路径 | Release APK 符号表无 `q4-rs-probe` 与 `/data/user/0` 路径；诊断包包含脱敏原生日志尾与 `[*-cfg]` 摘要 |

### Tier 2 — 契约收口与四大子系统统一（2–4 周）

| PR 切片 | 覆盖 ID | 改动边界 | 验收门禁 |
|---|---|---|---|
| `PR-T2-1` | `QUANT-02`, `QUANT-03`, `QUANT-04`, `MOE-04` | 落地量化注册表 + `llama-quantize --dry-run --json` 替代 `quant_rule_lint.py`；`manifest.json` 写入显式 `quant_tier`/`arch`；删除 `is_q2k_layer (< 300 MiB)` 与 4 处 GGUF basename 硬编码 | 合成 GGUF 端到端 `quantize -> dry-run -> pack -> CRC -> moe_plan_memory` 主机测试全绿；`MiniCPM5-15B-A2.5B` 不再误判 Q2_K |
| `PR-T2-2` | `MOE-01`, `MOE-02`, `DEV-03` | 落地 `llama_moe_config` / `ggml_hexagon_config` / `imagegen_params` 强类型传参，移除 Android `ScopedEnvGuard` 写总线与 `ImageEngine.nativeSetenv`；落地 `ggml/include/ggml-moe-ops.h` vtable 取代 32 处字符串 RPC | 全仓 Android JNI/Kotlin 零 `setenv()` 跨引擎配置写入；`test-moe-fixture-{a,b}` 双上下文并发隔离通过 TSan |
| `PR-T2-3` | `DEV-01`, `DEV-02`, `DEV-03` | 落地 `common/device-profile.{h,cpp}` 与 `DeviceQuirk` 注册表，统一 4 套 SoC 表、单一 VMEM 阈值、`isXiaomiDevice()`、`SM8850` 配置及 `scripts/snapdragon/build.py`（补 `v85`） | `test-device-profile` 覆盖 10+ 机型/SoC/OEM/API 组合主机矩阵全绿 |
| `PR-T2-4` | `MM-01`, `MM-02`, `MM-03`, `CORE-04` | 落地 `NativeModalityCoordinator`；修视觉帧回收、ImageGen 死回调/取消/JNI detach、VoxCPM2 采样率与 2048/F16 KV；合并 `moe_kvsnap` 至 `llama_kv_snapshot_store` 并流式恢复 Flash KV + 纳入 Hadamard 指纹 | 模态切换/视频多帧/生图取消/语音克隆/Flash KV 恢复回归测试通过，VoxCPM2 内存下降 `> 1 GiB` |

### Tier 3 — 深度结构解耦与仓库瘦身（4–8 周）

| PR 切片 | 覆盖 ID | 改动边界 | 验收门禁 |
|---|---|---|---|
| `PR-T3-1` | `APP-03`, `APP-01` (彻底解耦) | 从 `tools/server/` 抽离无头 `libllama_engine`，Android 应用内聊天改走直连 JNI（彻底告别 loopback HTTP 与 7–10× Base64 复制），仅外部 Local API 复用 HTTP 适配层 | `Android-App/.../cpp/CMakeLists.txt` 不再直编 `tools/server/*.cpp`；应用内聊天零回环 socket 开销 |
| `PR-T3-2` | `MOE-02`, `DSP-04`, `DSP-06`, `CORE-05` | 拆分 `llama-moe-slot-impl.h` 为 4 个封装子系统并清退废弃缓存实验模式；DSP 融合改单遍 DAG pass + 协议索引/错误回包加固；拆分 `common/speculative.cpp` | `test-moe-*`、L0/L1 与 L2/L3 设备共存基准 A/B 无性能回退 |
| `PR-T3-3` | `BIN-04`, `AUTO-04`, `MM-03` (瘦身) | 外置 291 MB `vendor/sdcpp-hexagon` 并按需裁剪词表；独立 `tools/voxcpm2/` 退役僵死 `tools/tts`/`server.cpp`/双 WebUI；合并 6 份 Agent 文档为唯一根 `AGENTS.md`；归档根目录实验报告 | 仓库体积与索引文件显著下降；全仓 Markdown 链接与 L0 CI 全绿 |
