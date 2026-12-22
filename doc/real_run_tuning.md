# 真机运行与调参

服务端在 192.168.20.20，客户端在 118。代码在 `scripts/xtrainer/run_real.py` 和 `deploy/xtrainer/start_pose.py`。

## 1. 命令

服务端（20，`/Volume/Tactile-Encoder`，环境变量见 [train_5090.md](train_5090.md) 第 2 节）。`--host 0.0.0.0` 会对局域网开放端口：

```bash
python scripts/xtrainer/serve_policy.py --checkpoint outputs/train/pi05_touch_stop/checkpoints/last/pretrained_model \
  --host 0.0.0.0 --port 8000 --train-task "Tighten the cup lid."
```

客户端（118，仓库根目录）。先退出采集 TUI，它会占用机械臂、相机和串口。经 ssh 运行时用 `ssh -t`，否则按键不可用：

```bash
python scripts/xtrainer/run_real.py --host 192.168.20.20 --port 8000 --task "Tighten the cup lid." --execute \
  --max-steps 1000 --log-control --stop-threshold 0.8 --stop-hold-s 0.5 \
  --rtc-request-every 2 --joint-ema-alpha 0.5 --gripper-ema-alpha 0.7 --max-joint-step 0.08
```

## 2. 启动流程和按键

1. 自动回复位姿态。不在复位姿态时，先张开夹爪，再经过抬高的中间点回去，和采集 TUI 的路径一样。
2. 提示后放好杯子，按**回车**，以 0.15 rad/s 移到录制的预设位姿（约 5 秒，`--move-speed` 可调，上限 0.35）。
3. 到位后锁定关节 1 到 5，等夹爪稳定。确认胶面没碰到东西，再按**回车**，取 GelSight 参考帧并开始推理。
4. 移动和推理期间按**空格**或 **q**：停住手臂，夹爪不动，然后结束并下使能。Ctrl+C 作用相同。这是软件停止，**不能代替急停**。
5. 停止头触发：手臂保持，夹爪张开，结束。

移动时实际位置偏离指令 4° 以上，或锁定的关节偏离 3° 以上，会停下并报错。

位姿写在 [configs/xtrainer/screw_start_pose.json](../configs/xtrainer/screw_start_pose.json)，来自 TUI 的 `pose-1217-173945`。

- **关节 1 到 5** 与训练数据 94 条 episode 的锁定值完全相同。
- **关节 6 没有用预设里的 79.1°**。训练数据里关节 6 最低 81.6°，开头在 88.1° 到 147.4° 之间，所以默认用开头的中位数 118.8°。要换就加 `--start-j6-deg`。

**发给模型的关节 1 到 5 状态也固定为锁定值。** 它们在训练数据里一点都不变，归一化范围是零，编码器差 0.01° 就会变成极端输入。所以不要用 `--no-start-pose` 跑这个检查点。

## 3. 参数依据

数据来自 21 Hz 训练集（94 条）和触觉检查点的离线预测。

| 量 | 数值 | 含义 |
| --- | --- | --- |
| 采集时关节 6 实际位置落后指令 | 约 3 帧（143 ms） | 本来就有滞后，滤波会再加 |
| 关节 6 指令每帧变化 | 中位 0.35°，p99 4.5°，p99.9 6.4°（0.112 rad），最大 14.3° | 限幅的参考 |
| 模型动作块内的抖动 | 人工示教的 0.61 倍 | 块内已经够平滑，不需要强滤波 |
| 夹爪每帧变化 | p99 0.43 | 开合很快，滤波不能太强 |

关节 6 的滤波和限幅，在训练动作上回放：

| `--joint-ema-alpha` | 多出的滞后 | 误差 p99 | 剩余抖动 |
| --- | --- | --- | --- |
| 0.25（代码默认） | 3 帧 | 9.8° | 33% |
| 0.35 | 2 帧 | 6.7° | 41% |
| 0.5 | 1 帧 | 3.9° | 52% |
| 0.7 | 不到 1 帧 | 1.8° | 68% |

| `--max-joint-step`（rad/帧） | 受影响的帧 | 均方根误差 |
| --- | --- | --- |
| 0.05 | 13% | 1.3° |
| 0.08 | 1.1% | 0.26° |
| 0.12 | 不到 0.25% | 小于 0.13° |

## 4. 尝试顺序

先跑 A，每次只改一项，每组至少 3 次。

| 组 | joint α | gripper α | max-joint-step | request-every | 什么时候用 |
| --- | --- | --- | --- | --- | --- |
| **A 起步** | 0.5 | 0.7 | 0.08 | 2 | 第一次运行 |
| **B 跟手** | 0.7 | 0.7 | 0.12 | 2 | A 平稳，但转动落后或夹爪和旋转配合不上 |
| **C 平滑** | 0.35 | 0.5 | 0.08 | 2 | A 有抖动或顿挫 |
| **D 不滤波** | `--no-ema` | 无 | 0.12 | 2 | 判断问题来自滤波还是模型 |
| **E 少切换** | 同最好的一组 | 同左 | 同左 | 4 | 换动作块时跳动 |

- **限幅用 `--max-joint-step`，不要用 `--max-joint-delta`。** 后者有时相对实测位置计算，而实测位置在快转时会落后十度左右，正常动作也会被截掉。`--max-delta-per-step` 会连夹爪一起限住，也不要用。
- **换块跳动**：看日志 `RTC seam` 里的 `revised_next_target_delta_rad`。经常超过 0.08 时先试 E，再考虑把服务端 `configs/xtrainer/deploy.yaml` 的 `execution_horizon` 从 10 改到 16。
- **请求间隔 = `request-every` + 延迟折合的帧数。** 延迟 3 帧（143 ms）、K = 2 时约 5 帧一次。看日志 `Stop head` 里的 `request_interval_s`，保持在 0.38 s（8 帧）以内，离线评估只覆盖到这里。
- **停止头**：先固定 θ = 0.8、T = 0.5 s。提前停就把 T 加到 0.6；不要减小 T，原因见[评估报告](pi05_touch_vs_no_touch_report.md) 4.3 节。

采集时 ServoJ 用 0.03 s、控制器默认增益，这里用 1/21 s、`gain=500`，跟踪表现可能不同，所以上面的数值只是起点，以真机日志为准。
