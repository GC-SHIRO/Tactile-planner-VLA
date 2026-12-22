# 实验 2：带触觉和不带触觉模型的真机成功率

两个检查点各跑 20 次有效试验，比较能否在盖子拧紧、开始打滑后及时停下。客户端参数、停止规则和起始条件对两个模型完全相同，只换服务端。

数据都放在 118 的 `~/Gelsight/experiments/exp2_success_rate/`，**不放进仓库，也不提交**。最后打成一个压缩包保存。

## 1. 对象和固定条件

| 项 | 带触觉 `touch` | 不带触觉 `no_touch` |
| --- | --- | --- |
| 检查点（20，`/Volume/Tactile-Encoder`） | `outputs/train/pi05_touch_stop/checkpoints/last`（030000） | `outputs/train/pi05_no_touch_stop/checkpoints/last`（030000） |
| 服务端端口 | 8000 | 8001 |
| GelSight | 打开，每次推理前取参考帧 | 不打开 |
| 录视频 | 不录 | 只录一次（`no_touch_10`，见 4.5 节） |

两边相同的客户端设置（写在 `scripts/xtrainer/run_trial.sh` 里，实验期间不要改）：

- 任务文字 `Tighten the cup lid.`，预设位姿和 J1 到 J5 锁定照常。
- 停止规则：`--stop-threshold 0.95 --stop-hold-s 0`，单次超过 0.95 就停。
- `--rtc-request-every 2 --joint-ema-alpha 0.5 --gripper-ema-alpha 0.7 --max-joint-step 0.08`，和 12:47、15:50 两次成功运行相同。
- `--max-steps 1500`（约 71 s）。训练数据的 episode 中位数 33 s，p90 48 s。

在留出的 5 条 episode 上按真机的请求间隔（8 到 9 帧）离线评估，这条停止规则的结果（[real_run_tuning.md](real_run_tuning.md) 第 5 节的同一方法）：

| 模型 | 提前停 | 漏停 | 打滑后延迟中位数 |
| --- | --- | --- | --- |
| touch | 20% | 0% | 0.21 到 0.24 s |
| no_touch | 30% 到 31% | 0% | 0.29 到 0.33 s |

这只是预期，5 条 episode 太少，真机结果以本实验为准。两个模型故意用同一条规则：比较的是模型，不是各自调过的参数。

## 2. 判定和记录项

### 2.1 盖子旋转量（人工标记）

- **一次性画线**：把盖子拧到手感拧紧，在盖子和瓶身上画一条对齐的竖线，作为 0°。瓶颈贴一圈量角纸（每 15° 一格），用来读数。
- **每次试验前**：把盖子拧到两条线对齐（拧紧），再反向拧松 **1 圈（360°）**，两条线又对齐。40 次都用这个起点。实验开始前如果决定用别的圈数，写进 `env/notes.md`，之后不要再改。
- **每次试验后**：不碰盖子，读盖子线离瓶身线还差多少度才回到拧紧位置，记为 `residual_deg`（按拧紧方向，0 到 360）。
- 机器拧进去的角度 `turned_deg = 360 − residual_deg`。`residual_deg ≤ 15` 算**拧紧**。

### 2.2 打滑到停止的时间（手机秒表）

- **开始计时**：看到可观察的打滑。夹爪还在转，但盖子上的线不再跟着转，常伴随一声"咔"或夹爪突然跳一下。
- **停止计时**：夹爪开始张开（停止头触发），或者按下空格（人工停止）。
- 记为 `slip_to_stop_s`，保留一位小数。没看到打滑的试验留空。
- 一个人盯着瓶盖、拿秒表，另一个人守着键盘和急停，更不容易漏。

### 2.3 人工停止

- **打滑后还在继续**：从开始计时起 **3 s** 内停止头没有触发，或者打滑后又重新夹紧去拧，就按**空格**（日志记为 `operator_stop`），停秒表。
- **硬件急停**：只在可能撞机、夹爪压坏东西等安全问题时用，备注里写明。
- 3 s 远长于离线延迟（0.2 到 0.3 s），超过就算停止头没起作用。

### 2.4 结果类别

| 代码 | 含义 | 计入成功 |
| --- | --- | --- |
| `S` | 停止头触发，触发前看到了打滑，且拧紧（`residual_deg ≤ 15`） | 是 |
| `E` | 提前停：停止头触发时没有打滑，或者没拧紧 | 否 |
| `C` | 打滑后继续，按 2.3 节人工停止 | 否 |
| `T` | 到 1500 步还没停，也没打滑 | 否 |
| `X` | 不是模型造成的问题：程序报错、相机掉线、盖子掉落、放杯子出错等 | 不计，作废后用下一个编号重跑 |

**有效试验**是 `S`、`E`、`C`、`T` 四类。每个模型做满 20 次有效试验为止，所以编号可能超过 20。

## 3. 实验目录（118）

```text
~/Gelsight/experiments/exp2_success_rate/
├── trials.csv            每次试验一行，人工填写（字段见第 5 节）
├── env/                  两台机器的版本、检查点 sha256、实验备注 notes.md
├── server/               20 上两个服务端的控制台日志（实验结束时拷过来）
├── logs/touch/           touch_NN_control.jsonl（控制日志）和 touch_NN_console.log（控制台输出）
├── logs/no_touch/        同上
└── video/no_touch_10/    唯一一次录视频：画面、control.jsonl、demo.mp4
```

控制日志包括每一步的动作、每次推理的 `stop_prob` 和耗时、每次换上的动作块、停止事件和 `run_end`（结束原因）。

## 4. 运行步骤

### 4.1 准备（一次）

1. 两台机器都更新到同一个提交：118 在 `~/Gelsight/VLA/Lingbot-Tactile`，20 在 `/Volume/Tactile-Encoder`，都运行 `git pull`。
2. **检查左腕相机**：2026-12-22 的真机画面和训练数据不同。训练数据里杯盖在画面上方、下方能看到横向金属杆；现在杯盖在画面中下部，看不到金属杆，像是相机向上偏了。实验前决定是否调回训练时的角度，40 次保持同一个安装，写进 `env/notes.md`。
3. 准备：记号笔、量角纸、手机秒表，打印或在电脑上打开 `trials.csv`。
4. 记录环境（118）：

```bash
EXP=~/Gelsight/experiments/exp2_success_rate
cd ~/Gelsight/VLA/Lingbot-Tactile
{ date -Is; git log -1 --oneline; git status -s; nvidia-smi --query-gpu=name,driver_version --format=csv; } > $EXP/env/118.txt
```

记录环境（20）：

```bash
cd /Volume/Tactile-Encoder
mkdir -p outputs/experiments/exp2_success_rate
{ date -Is; git log -1 --oneline; git status -s; nvidia-smi;
  sha256sum outputs/train/pi05_{touch,no_touch}_stop/checkpoints/last/pretrained_model/*.safetensors; } \
  > outputs/experiments/exp2_success_rate/env_20.txt
```

### 4.2 启动两个服务端（20）

两个服务端同时开，切换模型时不用重启。两个各占约 10 GB 显存，加上别人的任务，5090 的 32 GB 够用。显存不够时只开一个，按 4.4 节一次跑完一个模型的一组。

先停掉现在开着的服务端（它的输出没有存日志），再在两个终端里分别运行：

```bash
cd /Volume/Tactile-Encoder && conda activate xtrainer-pi05
export PYTHONPATH=$PWD/src:$PWD:$PWD/third_party/lingbot-touch HF_HUB_OFFLINE=1
python scripts/xtrainer/serve_policy.py --checkpoint outputs/train/pi05_touch_stop/checkpoints/last/pretrained_model \
  --host 0.0.0.0 --port 8000 --train-task "Tighten the cup lid." 2>&1 | tee -ia outputs/experiments/exp2_success_rate/server_touch.log
```

```bash
cd /Volume/Tactile-Encoder && conda activate xtrainer-pi05
export PYTHONPATH=$PWD/src:$PWD:$PWD/third_party/lingbot-touch HF_HUB_OFFLINE=1
python scripts/xtrainer/serve_policy.py --checkpoint outputs/train/pi05_no_touch_stop/checkpoints/last/pretrained_model \
  --host 0.0.0.0 --port 8001 --train-task "Tighten the cup lid." 2>&1 | tee -ia outputs/experiments/exp2_success_rate/server_no_touch.log
```

在 118 上确认两个都能连上，`/metadata` 里 `stop_head` 为 true，touch 有 `tactile`，no_touch 没有：

```bash
curl -s http://192.168.20.20:8000/metadata; echo; curl -s http://192.168.20.20:8001/metadata
```

### 4.3 每次试验（118）

先退出占用机械臂和相机的程序。经 ssh 运行时用 `ssh -t`，否则按键不可用。

```bash
cd ~/Gelsight/VLA/Lingbot-Tactile && conda activate xtrainer-pi05
bash scripts/xtrainer/run_trial.sh touch 01        # 不带触觉：no_touch 01
```

1. 按 2.1 节重置盖子：拧紧到线对齐，再拧松 1 圈。
2. 运行上面的命令。机械臂回复位姿态后放好杯子，按**回车**，移到预设位姿。
3. 确认胶面没碰到东西，再按**回车**，开始推理。
4. 盯着瓶盖：看到打滑就开秒表，按 2.3 节决定是否按空格。
5. 结束后读 `residual_deg`，在 `trials.csv` 里填一行。机械臂结束后会自动下使能。
6. 脚本拒绝已经用过的编号，作废的试验也换下一个编号，备注里写原因。

### 4.4 顺序

按 5 次一组交替，抵消电池、温度、盖子磨损随时间的变化：

```text
touch 01-05 → no_touch 01-05 → no_touch 06-10 → touch 06-10 →
touch 11-15 → no_touch 11-15 → no_touch 16-20 → touch 16-20
```

作废的试验在本组内补做。每组开始前看一眼两个服务端的终端，确认没有报错。

### 4.5 视频（只录一次）

不带触觉的第 10 次加 `--record-video`，其他试验都不录：

```bash
bash scripts/xtrainer/run_trial.sh no_touch 10 --record-video
```

这次的控制日志在 `video/no_touch_10/control.jsonl`，控制台输出照常在 `logs/no_touch/no_touch_10_console.log`，结束后自动渲染 `video/no_touch_10/demo.mp4`。不带触觉的模型不打开 GelSight，视频右侧一栏为空。左腕相机如果已经调回训练时的角度，重新渲染时加 `--plan-layout dataset_1217`：

```bash
python tools/render_run_demo.py ~/Gelsight/experiments/exp2_success_rate/video/no_touch_10 --plan-layout dataset_1217
```

录制在后台线程里进行，已核对过不影响控制节奏，这次照常计入 20 次。

### 4.6 收尾和打包（118）

1. 停掉 20 上的两个服务端（各按一次 Ctrl+C）。
2. 把服务端日志拷到 118（会提示输入 20 的密码）：

```bash
EXP=~/Gelsight/experiments/exp2_success_rate
scp wty@192.168.20.20:/Volume/Tactile-Encoder/outputs/experiments/exp2_success_rate/* $EXP/server/
```

3. 核对：每个模型 20 次有效试验，每次都有 `_control.jsonl` 和 `_console.log`，`trials.csv` 没有空行。
4. 打包，文件名带上结束日期：

```bash
cd ~/Gelsight/experiments
tar czf exp2_success_rate_$(date +%Y%m%d).tar.gz exp2_success_rate
tar tzf exp2_success_rate_$(date +%Y%m%d).tar.gz | wc -l
```

视频文件夹约 150 MB，其余日志每次约 1 MB，压缩包大约 200 MB。

## 5. 记录表 `trials.csv`

| 列 | 内容 |
| --- | --- |
| `trial` | `touch_01`、`no_touch_10` 等，和日志文件名一致 |
| `block` | 第几组（1 到 8） |
| `start_time` | 开始时间，例如 `16:42` |
| `valid` | 1 有效，0 作废（`X`） |
| `result` | `S` / `E` / `C` / `T` / `X`（2.4 节） |
| `stopped_by` | `stop_head` / `space` / `estop` / `max_steps` / `error` |
| `slip_seen` | 停之前是否看到打滑，1 或 0 |
| `slip_to_stop_s` | 秒表读数，没看到打滑留空 |
| `residual_deg` | 离拧紧还差的角度 |
| `turned_deg` | `360 − residual_deg` |
| `tight` | `residual_deg ≤ 15` 为 1 |
| `notes` | 其它观察，例如松开又重抓几次、夹爪碰到杯子 |

## 6. 汇总

每个模型统计：

- 成功率 = `S` 的次数 / 20，附 95% 置信区间（Wilson 区间：20 次成功 15 次约为 53% 到 89%。两个模型差距不大时，20 次分不出来）。
- 提前停（`E`）、打滑后继续（`C`）、超时（`T`）各自的次数。
- `S` 和 `C` 试验的 `slip_to_stop_s` 中位数和范围；`turned_deg` 的中位数。
- 从控制日志算：停止前 `stop_prob` 的最大值、推理延迟、抓握次数和很快松开的抓握数，和 [real_run_tuning.md](real_run_tuning.md) 第 6 节的首次运行对比。

日志的手动核对：`run_end` 的 `reason` 应和 `stopped_by` 一致（`stop_head`、`operator_stop`、`max_steps`、`error`）。
