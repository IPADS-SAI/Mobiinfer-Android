# 推理与前台负载共存测试

这个基准回答两个问题。固定一段资源争用，换一版推理引擎后，生成速度如何变化？同时运行的模拟帧会多错过多少次截止时间？两项分别报告，按[运行时兼容性与性能准入提案](../../docs/mobiinfer-runtime-contract.md)逐场景判断。

本目录含全部合成轨迹、C++ 回放器、Android 启动脚本、采集程序和测试。Linux 自检无需手机、模型、网络或第三方 Python 包。Android 对照另需真实的模型和两份运行时。程序不会启动其他应用或更改系统前后台状态。

评审核心代码改动时，可按[代码清理计划](../../docs/mobiinfer-cleanup-plan.md)补测回放未覆盖的配置、故障恢复和应用生命周期。

## 先在 Linux 上检查

在仓库根目录打开 Bash。需要 Python 3.10+、支持 C++17 的 `c++` 和能执行程序、支持 `O_DIRECT` 的本地文件系统。下文使用同一个 Bash 会话。

```bash
set -eu
repo=$PWD
cd bench/coexistence
out=$(mktemp -d /var/tmp/coexist.XXXXXXXX)
echo "$out"
python3 -B run_mobiinfer.py plan > "$out/plan.json"
python3 -B -m unittest -v test_mobiinfer.py
python3 -B run_mobiinfer.py smoke --out "$out/smoke"
cat "$out/smoke/collection.json"
```

`plan` 只输出完整矩阵和输入哈希。`smoke` 现场编译回放器，创建 16 MiB 临时读文件，每类运行一次，约 100 秒。CPU 占空比、匿名内存、DDR 和文件读取目标乘 0.02，帧工作量和时序保持原值。成功时 `samples` 为 5，`admission` 为 `unscored`。自检仅验证采集链路。

## 每个样本做什么

[五份 CSV](templates/) 每份 200 行数据，从 0 到 19,900 ms，每 100 ms 更新一次，完整回放 20 秒。表中为各列独立峰值。

| 轨迹 | 阶段 | 每帧预算 ms | 内存 MiB | DDR GB/s | 读取 MB/s |
|---|---|---:|---:|---:|---:|
| [浏览器](templates/01_browser_burst.csv) | 加载、滚动、停读 | 8.33 | 1350 | 17.99 | 480 |
| [社交信息流](templates/02_social_feed_scroll.csv) | 快滑、减速绘制、停留 | 8.33 | 1450 | 16 | 330 |
| [视频](templates/03_video_stream.csv) | 播放、分段预读 | 16.67 | 1150 | 12 | 180 |
| [重载 3D 游戏](templates/04_heavy_3d_game.csv) | 战斗、场景切换 | 16.67 | 3600 | 37 | 1100 |
| [相机](templates/05_camera_burst_record.csv) | 预览、HDR 连拍 | 16.67 | 2600 | 40 | 520 |

- `ts_ms` 是相对起点的毫秒数。`mem_mib` 按 16 MiB 块分配并触页。`cpu_prime_pct` 和 `cpu_perf_pct` 是各簇累计占用，100% 相当于一个核。最多使用两个超大核和四个性能核做占空比模拟，每个线程上限 98%。
- `ddr_gbps` 按复制的读写总字节统计，`ufs_read_mbps` 按实际随机读返回的字节统计。GB/s 与 MB/s 用十进制，MiB 用二进制。两线程合计传输单位分别为 4 MiB 和 512 KiB。驱动启用 `--carry-quota 1`，仅将不足一单位的余量结转到下一拍。已下发但来不及完成的任务过期作废。关闭该选项可诊断逐拍向上取整的偏差。
- 每帧执行按 `frame_work_cpu_ms` 校准的整数运算和 `frame_work_ddr_mib` 指定的搬运。工作时长超过 `frame_budget_ms` 算超时，超过两倍算严重超时。按完成时的 `phase` 归类。`gpu_busy_pct` 只保留为元数据。没有真实渲染、硬解、相机采集、录像写盘或 Android 调度组切换。软件搬运字节也不能代替硬件总线计数。

## Android 对照的准备工作

[启动脚本](mobiinfer_cli.sh)提供一套具体配置，面向 **arm64 Android 14+、SM8850、Hexagon v81**。CPU 6、7 为超大核，0–5 为性能核。固定 HTP0、256 个专家槽位的共享池、每层 80 个解码槽位、DSpark 最多 4 个草稿 token、上下文 2048、贪心和 seed 42。模型、提示词和运行参数在两臂相同。换芯片或模型需调整配置并单独建立基线。

1. 准备 Linux x86_64 主机、ADB、Android NDK 27、CMake、Ninja 和支持 v81 的 Hexagon SDK 与工具链。设置 `ANDROID_NDK_HOME`、`HEXAGON_SDK_ROOT`、`HEXAGON_TOOLS_ROOT`、`SERIAL`。用 `adb devices` 核对设备序列号。测试时独占设备，记录供电、温控和可用内存。游戏场景会在模型以外额外申请约 3.6 GiB，内存不足可能导致系统终止进程。
2. `BASE_SRC` 和 `CANDIDATE_SRC` 分别指向主机上的基线和候选源码根目录。用相同的工具链和编译参数构建。下例使用 Hexagon SDK 6.7 的 `android_aarch64` 目录。已有构建可直接按下例的 `bin/` 和 `lib/` 布局准备。
3. 按[部署文档](../../DEPLOY.md)取得 ModelScope 的 `fengerhu1/MiniCPM-V-4.7-35B-A3B-gguf-hexagon` Q3 NPU 整包，`MODEL_SRC` 指向含 `SHA256SUMS` 的主机目录。主模型 `minicpm47-les-hexagon.gguf`、`dspark-MiniCPM-V-4_7-q8_0.gguf`、`experts-htp-tiled/manifest.json` 和全部 40 层专家文件必须匹配。设备需为模型包、两份运行时和独立读文件预留空间。

以下命令从两个源码目录分别构建 CLI 及 DSP 库，并在设备创建独立测试目录。模型只传一次。也可将 `model` 指向设备上已校验且 ADB shell 可读的整包目录。

```bash
ndk_bin=$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/linux-x86_64
"$ndk_bin/bin/aarch64-linux-android34-clang++" -std=c++17 -O2 -pthread \
    -static-libstdc++ app_workload_replayer.cpp -o "$out/app_workload_replayer"
build_runtime() {
    src=$1
    dest=$2
    build=$dest-build
    cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
        -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-34 -DANDROID_STL=c++_shared \
        -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_OPENCL=OFF \
        -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 -DGGML_HEXAGON=ON \
        -DHEXAGON_SDK_ROOT="$HEXAGON_SDK_ROOT" -DHEXAGON_TOOLS_ROOT="$HEXAGON_TOOLS_ROOT" \
        -DGGML_HEXAGON_PREBUILT_LIB_DIR=android_aarch64 -DPREBUILT_LIB_DIR=android_aarch64 \
        -DGGML_HEXAGON_HTP_BUILD_TYPE=Release -DGGML_HEXAGON_HTP_DEBUG=OFF \
        -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON \
        -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF
    cmake --build "$build" --target llama-cli htp-v81
    mkdir -p "$dest/bin" "$dest/lib"
    cp -L "$build/bin/llama-cli" "$dest/bin/"
    cp -L "$build/bin/"*.so "$build/ggml/src/ggml-hexagon/libggml-htp-v81.so" \
        "$ndk_bin/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" "$dest/lib/"
}
build_runtime "$BASE_SRC" "$out/A"
build_runtime "$CANDIDATE_SRC" "$out/B"
(cd "$MODEL_SRC" && sha256sum -c SHA256SUMS)
device=$(adb -s "$SERIAL" shell -T mktemp -d /data/local/tmp/coexist.XXXXXXXX)
echo "$device"
adb -s "$SERIAL" push "$out/app_workload_replayer" mobiinfer_cli.sh "$device/"
adb -s "$SERIAL" push templates "$out/A" "$out/B" "$device/"
adb -s "$SERIAL" shell -T chmod 755 "$device/app_workload_replayer" \
    "$device/A/bin/llama-cli" "$device/B/bin/llama-cli"
model=$device/model
adb -s "$SERIAL" push "$MODEL_SRC" "$model"
adb -s "$SERIAL" shell -T "cd $model && sha256sum -c SHA256SUMS"
adb -s "$SERIAL" shell -T "dd if=/dev/urandom of=$device/reads.bin bs=1048576 count=256 && sync"
```

## 先校准，再比较

恢复相同的起始温度和供电状态。先让 A、B 都指向基线做 A/A，检查同版本波动。首条模拟独跑校准一次每毫秒的循环次数，整轮共用。读文件须在支持直接读的目标存储上，保持文件、机型和 CPU 分组相同。检查运行日志确认加载了预期的 HTP 库和专家包。

```bash
common=(--serial "$SERIAL" --device-dir "$device" --ufs-file "$device/reads.bin"
        --model-dir "$model" --a "$device/A" --tokens 768)
python3 -B run_mobiinfer.py run "${common[@]}" --b "$device/A" --out "$out/aa"
```

A/A 稳定后，设备恢复到相同起始状态，再用候选构建做 A/B。

```bash
fixed=$(python3 -c 'import csv,sys; print(next(csv.DictReader(open(sys.argv[1])))["iters_per_ms"])' "$out/aa/samples.csv")
python3 -B run_mobiinfer.py run "${common[@]}" --b "$device/B" \
    --iters-per-ms "$fixed" --out "$out/ab"
```

每轮有 53 个样本。五类模拟各独跑一次。推理独跑和五类共跑分别做两组 `A B B A`，每个位置启动独立推理进程。共 45 个回放窗口，净回放时间 15 分钟，另计加载、生成和冷却。各输出目录必须是新目录。失败时保留已写入的文件。

共跑在观察到首段正文后启动回放。回放前、中、后都要有正文，整次生成的解码时间至少 20 秒。若最快的进程提前结束，增加 `--tokens` 并重跑两轮，长度要能放入上下文。采集器识别当前单轮 CLI 的进度动画结束符和耗时行。格式改变、程序报错、正文摘要或输入长度不同、帧阶段缺失、绑核失败、直接读回退和空负载均会中止。采集器不复位设备缓存，不重启设备。手动中断后先确认设备上对应子进程已结束。

## 结果如何解读

| 输出 | 内容 |
|---|---|
| `plan.json` | 样本顺序、轨迹哈希、校准参数及设备端关键文件哈希 |
| `samples.csv` | 每样本的整次请求速率、正文 SHA-256、模拟帧、读量、DDR 和迟到拍数 |
| `comparison.csv` | 按场景、分组及全组列出两臂中位数、差值、相对变化、样本数与变异系数。超时率读 `B-A` 的百分点值。只在完整设备对照后生成 |
| 各样本目录 | `stdout`、`stderr`、`stream.json` 记录推理输出和主机接收时间。`frames.jsonl` 记录每秒负载及最终阶段汇总，`replay.log` 记录回放错误 |
| `collection.json` | 完整采集后才写入。`unscored` 表示尚需按规范核查正确性、设备状态和性能 |

`decode_tps` 来自整次 CLI 生成，包含回放前后时段。提示词处理发生在回放之前。ADB 分段与 token 没有一一对应关系，输出覆盖不能证明设备每秒都在解码。若要报告窗口内吞吐或某阶段收益，另外采集同一设备时钟下的 token 时间戳。报告模拟帧超时率时同时列出总帧数、严重超时和 P99，未执行的帧不进分母。日志可能含设备序列号、目录和生成内容，公开分享前先脱敏。
