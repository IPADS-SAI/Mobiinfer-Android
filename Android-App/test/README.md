# Android 真机测试脚本

## 普通聊天页的单次加载回退

使用 debuggable 调试包，在支持 Vulkan 的手机上选好已完整安装的 Qwen3-VL-4B 标准包。先卸载内存中的模型，保留磁盘权重。下次加载时，用应用私有目录中的一次性文件模拟首选后端的错误。下例适用于默认包名。

```bash
adb shell run-as com.mobiinfer.demo sh -c '"echo qwen3-vl-4b-instruct GPU_VULKAN MODEL > files/mobiinfer-fail-load-once"'
```

在普通聊天页发送“请记住代号是青松，只回复收到”，完成后追问“代号是什么”。检查输入与回答各出现一次，第二轮保留代号，回答能正常结束。日志应依次包含 `Injected one-shot` 对应的错误、`Model load fallback` 的阶段和 `released=true`、`Model loaded on CPU`。加载期间不应出现中间错误页。再次卸载内存中的模型并重新加载，确认恢复首选后端。

标记格式为 `模型ID 首选后端 阶段`。只有首选后端具备同包替代方案时才检查它。可将 `MODEL` 换为 `PREPARE` 或 `BEFORE_LOAD`，分别在投影器处理后、调用原生加载前模拟失败。`MODEL` 在模型成功载入后触发；它和 `PREPARE` 均要求实际后端与请求一致。错误仅用于验证回退流程，不能视为真实驱动故障。匹配后删除标记，未匹配时手动移除该文件。正式版不读取此文件。

## 验证已安装权重与实际推理后端

在安装了调试版和测试 APK 的空闲手机上，预先选好模型，关闭本地 API，并保持屏幕解锁。测试读取当前选择，依次检查硬件探测、权重匹配、加载结果和文本生成。下列参数只用于断言，不会强制选择后端或下载权重。

例如，在支持 Hexagon 且 Vulkan 通过检测的手机上，当前 Qwen4 档位只有标准 GGUF 时，计划后端是 Vulkan。如果大模型触发原有内存门槛，实际后端应为 CPU。

```bash
adb shell am instrument -w -r \
  -e class com.mobiinfer.demo.InstalledWeightRoutingTest#loadSelectedWeights \
  -e expectModelId qwen4-35b-a3b-iq2-nl-g16 \
  -e expectProbe NPU_HEXAGON -e expectPlanned GPU_VULKAN -e expectLoaded CPU \
  com.mobiinfer.demo.test/androidx.test.runner.AndroidJUnitRunner
```

两套权重都完整时，三个后端参数均应为 `NPU_HEXAGON`。可用 `prompt`、`tokens` 和 `minDecode` 指定提示词、生成上限和最低解码数量。使用隔离安装包时，按实际测试包名替换最后一行。

同一份 Qwen3-VL-4B 标准 GGUF 可有多个执行候选。以 Vulkan 为首选时，Vulkan 被禁用或隔离后，预期计划后端为 CPU。以 Hexagon 为首选时，如果 Vulkan 未通过准入，单次加载会排除 Vulkan，且后续模型仍按各自的候选独立选择。外置专家分片始终要求实际命中 Hexagon。

要在 Hexagon 手机上单独验证“仅有标准包”的路由，可运行以下测试。它复用手机的实际探测结果，在内存中模拟安装状态，并额外检查禁用或隔离 Vulkan 后是否回到 CPU。它不会移动权重、修改已保存的选择或加载模型。若设备启动时未启用 Vulkan 或未通过检测，把预期值改为 `CPU`。

```bash
adb shell am instrument -w -r \
  -e class com.mobiinfer.demo.InstalledWeightRoutingTest#routeStandardOnlyOnHexagon \
  -e expectStandardOnly GPU_VULKAN \
  com.mobiinfer.demo.test/androidx.test.runner.AndroidJUnitRunner
```

## 原神与 MobiInfer 分屏及 Perfetto 采集

在已解锁的竖屏设备上安装国服原神和 MobiInfer，并确保原神已登录、资源已下载，MobiInfer 已选好模型。主机需要 Python 3 和 ADB。

```bash
python3 Android-App/test/genshin_split_screen.py -P 5037 -s <SERIAL> --chip-text Fibonacci
```

中文界面可省略 `--chip-text`，默认找「斐波那契」。默认原神在上方约 40%，MobiInfer 在下方约 60%。运行器尝试同时发送推理请求和点击原神的进入区域，并在 `build/genshin_test/` 保存 Perfetto trace、截图、日志和报告。可通过 `--gate-wait` 延长进世界前的等待，或用 `--help` 查看其他参数。

固定等待和点击无法确认角色已进大世界。请用输出截图确认。如果原神停在登录或启动页，本次采样不能代表大世界负载。
