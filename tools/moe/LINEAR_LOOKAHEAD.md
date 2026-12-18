# Qwen4Exp 跨层专家预取的线性预测器训练

这个可选实验只改变候选预取。实际专家仍由原路由选择。默认关闭，无需重新训练主模型或 DFlash2 草稿模型。模型限定为 40 层、2048 隐藏维、256 专家的 Qwen4Exp。使用与训练相同的模型版本、量化和专家顺序，加载器只检查架构和形状，无法发现专家重排。

## 准备输入

从仓库根目录运行。需要 Python 3、NumPy 和 PyTorch 2.x。完整训练时将一个层对的训练和验证数据放入显存，本次使用 A100 80 GB。以下两类外部输入和训练权重不随仓库分发。普通专家计数日志缺少 hidden 和路由分数，无法用于此训练。

1. 准备基线投影文件 banks.bin。依次放提前两层、提前一层两个 bank。每个 bank 先写小端 FP32 偏置 [38,256]，再写小端 FP16 权重 [38,256,2048]，均按 C 顺序，第一维是从 0 开始的源层。没有已拟合的投影时，可以填目标层原始 router 矩阵和零偏置作为起点，需重新验证指标。
2. 先按请求去重和分组，再切分 train、val、test。同一会话和相近问题放同一组。参考实验按请求去重，分别使用 2000、200、500 条，温度 0，最多生成 256 token，DFlash2 每块最多 5 个草稿 token。测试集仅用于最终评估。
3. 用外部采集器在目标模型的 verify 前向中保存每个请求的轨迹。跳过 prefill，保留被拒绝的候选行。按块顺序拼接，共 N 行、B 块。目标层按 2、9、16、22、29、38 排列。每个请求单独用 numpy.savez 写入对应目录，字段如下。

| 字段 | 类型及形状 | 内容 |
|---|---|---|
| h | FP16 [6,N,4096] | 每个目标层前两层、前一层的 router_input 顺序拼接，取投影前的原值 |
| y | FP32 [6,N,256] | 同行的目标层真实路由 logits，取 softmax 和 Top-8 之前的值 |
| meta | int64 [B,2] | 每块的首位置和行数，行数为 1 到 6，行数之和为 N |

相邻块首位置之差给出前一块推进的行数。验证时只读前一块最后推进位置的残差。请求开头清零历史，不能直接使用上一块最后一个候选。

## 训练与导出

```sh
python3 tools/moe/train_moe_linear.py banks.bin traces/train traces/val checkpoints
python3 tools/moe/export_moe_linear.py banks.bin checkpoints linear.bin
wc -c linear.bin
sha256sum linear.bin
```

小样本可给训练命令加 --device cpu。导出使用新文件名，防止覆盖已有权重。共 12 个检查点，linh_L_0.pt 提前两层，linh_L_1.pt 提前一层。

每个层对冻结基线，训练一个 2048 到 256 的仿射残差。预测为 W₀h + b₀ + g·(W₁ RMSNorm(h) + b₁)。RMSNorm 不含可学习权重。原输入的幅度随行变化，两个矩阵不能直接相加。训练时 g 取 1，损失为真实 Top-8 上的平均负对数概率（预测 logits 乘 2.5）加 0.3 倍全专家均方误差。AdamW 使用 4096 行一批、权重衰减 0.03，四轮学习率依次为 0.001、0.0007、0.00035、0.00015。验证时在 0、0.125、0.25、0.5、0.75、1 中选择 Top-8 平均重合率最高的 g，加入 0.35 × 0.75^行号 的历史残差。

linear.bin 为 50,343,944 字节。文件头为 ASCII MOELIN01，后接 12 组折叠偏置和 12 对矩阵，均为小端 FP32。按上表目标层顺序，每层先近后远，每对先写 W₀ 再写 gW₁。偏置为 b₀ + gb₁。检查导出时用同一批 h 对比两种公式的 logits，本次 12 组在一个测试请求上最大绝对误差小于 0.000002。

## 启用与评估

在支持 MoE 窗口预取的进程启动前设置以下环境变量，保持现有窗口和草稿配置。关闭时取消 LLAMA_MOE_SPEC_PROJECTION 后重新加载模型。

```sh
export LLAMA_MOE_SPEC_PROJECTION=/path/to/linear.bin
export LLAMA_MOE_LOOKAHEAD_HORIZON=2
export LLAMA_MOE_LOOKAHEAD_MOMENTUM=1
export LLAMA_MOE_LOOKAHEAD_MOMENTUM_ROW_DECAY=0.75
```

确认日志出现 linear MoE lookahead projections loaded。仅在 momentum 前瞻路径、双距离和最多 16 行时使用新投影。远近门限为 0.12 和 0.06，远端上限为 4 且受自适应总预算限制。其余层保持原路径。新增权重约 48 MiB，命中该路径时额外计算归一化和一次矩阵乘法。

在相同请求顺序、窗口和初始缓存下分别测开关两组。Miss Recall 为预取命中的缺失专家数除以预取前真实缺失数，精度为命中数除以预取数，总读取为预取加按需读取。另核对输出 token、吞吐、内存和温度。

500 条测试请求的六层离线闭环回放中，已有双距离投影与新线性残差的 W48 Miss Recall 分别为 45.31% 和 48.23%，W64 为 45.40% 和 48.43%。对照使用训练用基线 bank，仓库默认配置使用原始 router。回放结果不能直接推算手机开关对比或端到端加速。
