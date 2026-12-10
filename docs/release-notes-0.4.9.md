## MobiInfer-Android 0.4.9

Qwen4-35B-A3B（Q2_K）成为默认主线模型，Hexagon NPU 解码突破 34 tok/s、长上下文 Prefill 达 253–509 tok/s，并新增弹性专家缓存与自适应 DMA 防掉帧。

- **Qwen4-35B-A3B（Q2_K，~24.8 GB）设为默认推荐模型**：新增 Q2_K + imatrix 专家包与 on-policy 对齐的 DFlash2 `Q4_0` 草稿模型，并新增 Q3_K Compact 档位（兼容旧版 Q3_K 更新/删除），支持增量草稿校验更新。
- **Hexagon NPU 全面提速**：
  - 骁龙 8 Elite Gen5 开箱实测 Qwen4-35B-A3B（Q2_K）解码 **34.1 tok/s**，77t 冷启动 Prefill **60.1 tok/s**，1.2K 冷启动 Prefill **253.1 tok/s**，3.3K 长上下文 Prefill **462.9–509.0 tok/s**；
  - 新增 0-spill 4 行 HVX `32x4` 点积内核、`SWIGLU+MUL_MAT_ID` / `HC_POST+RMS_NORM` / `CONCAT+SSM_CONV` 100% 融合覆盖、小 M HMX 双缓冲流水与两阶段 Prefill/Decode 专家池复用；
  - Qwen3.5-35B-A3B（Q2_K imatrix）解码提升至 **29.8 tok/s**，MiniCPM-V 4.7（Q2_K）保持 **31.1–31.2 tok/s**。
- **弹性专家缓存与防掉帧**（设置页可开关）：
  - **弹性专家缓存（Dynamic Window + Per-Layer Slab）**：响应 Android `onTrimMemory` 与系统内存水位，在约 **10 ms** 内瞬时回收 **1.85–5.60 GiB** 专家缓存并在空闲时自动恢复，全容量解码 **33.3–34.5 tok/s**、输出 100% 逐位一致；
  - **自适应 DMA 防掉帧**：高负载推理时动态节流 DMA 搬运，降低 UI 掉帧。

Qwen4-35B-A3B (Q2_K) is now the default mainline model, pushing Hexagon NPU decode past 34 tok/s and long-context prefill to 253–509 tok/s, while adding Elastic Expert Cache and Adaptive DMA Pacing.

- **Qwen4-35B-A3B (Q2_K, ~24.8 GB) as default model**: ships Q2_K + imatrix tiled experts with an on-policy aligned DFlash2 `Q4_0` draft, plus a Q3_K Compact tier (with clean upgrade/delete support for legacy Q3_K downloads) and incremental draft SHA-256 update detection.
- **Hexagon NPU throughput upgrades**:
  - On Snapdragon 8 Elite Gen 5 out of the box, Qwen4-35B-A3B (Q2_K) reaches **34.1 tok/s** decode, **60.1 tok/s** 77-token cold prefill, **253.1 tok/s** 1.2K cold prefill, and **462.9–509.0 tok/s** 3.3K long-context prefill;
  - Adds 0-spill 4-row HVX `32x4` dot kernels, 100% HTP fusion coverage for `SWIGLU+MUL_MAT_ID`, `HC_POST+RMS_NORM`, and `CONCAT+SSM_CONV`, small-M HMX pipelining, and tail-placed 2-bank phase reuse;
  - Qwen3.5-35B-A3B (Q2_K imatrix) decode improves to **29.8 tok/s**; MiniCPM-V 4.7 (Q2_K) sustains **31.1–31.2 tok/s**.
- **Elastic Expert Cache & Anti-Jank** (configurable in Settings):
  - **Elastic Expert Cache (Dynamic Window + Per-Layer Slab)** reacts to Android `onTrimMemory` and system RAM pressure to reclaim **1.85–5.60 GiB** in ~**10 ms** and regrow automatically with 100% bit-exact output (**33.3–34.5 tok/s** at full pool);
  - **Adaptive DMA Pacing** dynamically paces expert DMA transfers to keep UI frame rates smooth during heavy inference.
