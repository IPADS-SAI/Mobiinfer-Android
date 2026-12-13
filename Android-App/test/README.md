# Android 真机测试脚本

## 原神与 MobiInfer 分屏及 Perfetto 采集

在已解锁的竖屏设备上安装国服原神和 MobiInfer，并确保原神已登录、资源已下载，MobiInfer 已选好模型。主机需要 Python 3 和 ADB。

```bash
python3 Android-App/test/genshin_split_screen.py -P 5038 -s 10AG9L1QAA003LR --chip-text Fibonacci
```

中文界面可省略 `--chip-text`，默认找「斐波那契」。默认原神在上方约 40%，MobiInfer 在下方约 60%。运行器尝试同时发送推理请求和点击原神的进入区域，并在 `build/genshin_test/` 保存 Perfetto trace、截图、日志和报告。可通过 `--gate-wait` 延长进世界前的等待，或用 `--help` 查看其他参数。

固定等待和点击无法确认角色已进大世界。请用输出截图确认。如果原神停在登录或启动页，本次采样不能代表大世界负载。
