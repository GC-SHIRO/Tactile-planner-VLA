# X-Trainer Pi05 · LeRobot（左臂 + GelSight 触觉版）

在 Dobot X-Trainer 上，只用左臂和一块 GelSight Mini 触觉传感器，完成 Pi05 的数据转换、微调与真机部署。当前任务是拧杯盖：让模型从触觉上及时识别"已经拧紧"并停下。
模型与训练基于 LeRobot 的 PyTorch 实现。触觉编码器是冻结的 [LingBot-Touch](third_party/lingbot-touch/UPSTREAM.md)。通信、相机与机械臂控制沿用 [X-Trainer-XVLA](https://github.com/GC-SHIRO/X-Trainer-XVLA)。

流程：硬件检查 → 遥操作采集 → LeRobot v3 数据集（带触觉） → Pi05 微调 → 策略服务 → 真机执行。

设计与进度见：

- [doc/tactile_integration_report.md](doc/tactile_integration_report.md)：触觉接入报告：结构、时间线、关键决定、核对结果、已知问题（回溯从这里开始）
- [doc/tactile_next_plan.md](doc/tactile_next_plan.md)：剩余工作（实验 2、真机上发现的问题、合并到 main）
- [doc/train_5090.md](doc/train_5090.md)：5090 训练机上的命令（准备、冒烟、正式训练、评估）
- [doc/pi05_touch_vs_no_touch_report.md](doc/pi05_touch_vs_no_touch_report.md)：带触觉和不带触觉的训练与离线评估报告（英文）
- [doc/real_run_tuning.md](doc/real_run_tuning.md)：真机启动、按键、锁轴和调参
- [doc/exp2_summary.md](doc/exp2_summary.md)：**实验总结**：带触觉和不带触觉的对比，包括设计、评判标准、中间过程、结果和分析
- [doc/exp2_success_rate.md](doc/exp2_success_rate.md)：实验 2，带触觉和不带触觉模型各 20 次的真机成功率测试（步骤、判定、记录表、打包）
- [doc/figures/exp1/](doc/figures/exp1/README.md)：第一次成功的真机运行（2026-12-22 12:47）的动作、停止头、顿挫修复前后和延迟图
- [doc/pi05_stop_head.md](doc/pi05_stop_head.md)：Pi05 停止头（用 lm_head 输出停止信号）的设计，已实现并在真机上使用
- [doc/gelsight_marker_encoding.md](doc/gelsight_marker_encoding.md)：GelSight 画面怎样编码成每个标记点的 (dx, dy, Z)

接入契约原文（观测和动作、GelSight 契约、数据流、任务 0–7）已完成并归档到 [doc/archive/tactile_integration.md](doc/archive/tactile_integration.md)，代码注释里的"第 N 节 / 任务 N"指它。双臂折纸盒任务（14 维、三路相机、planner 切换子任务）的文档也在 [doc/archive/](doc/archive/README.md)，代码已从本分支删除，main 分支上仍然有效（见 8.3 节）。

## 1. 入口与数据约定

| 环节 | 入口 |
| --- | --- |
| 采集 | 独立仓库 [X-Trainer-Data-tui](https://github.com/GC-SHIRO/X-Trainer-Data-tui) |
| 环境安装 | `tools/install_xtrainer_env.sh`，另加 LingBot-Touch（第 2 节） |
| 基座下载 | `tools/download_pi05_weights_{hf,modelscope}.sh` |
| 数据转换（含触觉） | `scripts/xtrainer/convert_raw_to_lerobot{,_turbo}.py` |
| 给已有数据集加触觉 | `scripts/xtrainer/add_tactile_to_dataset.py` |
| 阶段标签 | `tools/dataset_fixes/slip_onset.py`、`tools/dataset_fixes/phase_labels_slip.py`、`tools/planner/phase_labels_to_lerobot.py` |
| 训练 | `scripts/xtrainer/train_pi05.py --tactile` |
| 推理服务 | `scripts/xtrainer/serve_policy.py` |
| 真机客户端 | `scripts/xtrainer/run_real.py`（完整命令见 8.1 节） |
| 运行视频 | `run_real.py --record-video`，重新渲染用 `tools/render_run_demo.py` |
| 硬件检查 | `scripts/xtrainer/check_real_hardware.py --gelsight` |

这一版的固定契约（训练、服务、真机三处一致）：

- **状态与动作都是 7 维**：0–5 是左臂关节（弧度），6 是左夹爪（0–1）。Pi05 内部补到 32 维（`max_state_dim`、`max_action_dim` 保持 32），输出时裁回 7 维。
- **相机只有两路**：`observation.images.top` 和 `observation.images.left_wrist`。数据集里多一路或少一路，训练和服务都会拒绝。
- **触觉**：字段 `observation.tactile.gelsight`，float32，每帧 `[63, 3]`，即 7×9 个标记点的 `[dx_mm, dy_mm, Z']`，参考帧是每条 episode（或每一轮）的第 0 帧。训练和推理都取最近 16 帧窗口，送进冻结的 LingBot-Touch（`magnetic` 模态，三轴），压成 8 个 token，放在图像 token 和语言 token 之间。GelSight 的 RGB 画面不作为第三路相机。契约（坐标朝向、零点、单位、窗口）写死在 [configs/xtrainer/tactile.json](configs/xtrainer/tactile.json)，数据集和检查点都会记录它的 sha256。
- **控制频率 21 Hz**，`chunk_size = 50`，`n_obs_steps = 1`。单臂 GelSight 录制约 42 Hz，转换时隔一帧取一帧降到 21 Hz，不只是改 `fps` 标签。

训练与部署必须保持相同的相机视角与朝向、关节顺序、夹爪方向、控制频率和触觉契约。

## 2. 环境安装

面向 Ubuntu x86_64（推荐 24.04），需预装 Conda；GPU 模式使用 CUDA 12.8 的 PyTorch wheel。
脚本创建 `xtrainer-pi05` 环境：Python 3.12、PyTorch 2.8.0、TorchVision 0.23.0、TorchCodec 0.7.0。

```bash
bash tools/install_xtrainer_env.sh            # --cpu-only / --source official / --env-name NAME
conda activate xtrainer-pi05                  # --skip-system-packages / --dry-run
python tools/check_environment.py --require-cuda
```

除训练依赖外，还安装 FFmpeg、WebSocket、RealSense 和串口。已有环境补装客户端依赖：`pip install -r deploy/xtrainer/real/requirements.txt`。
本路线用 [tools/constraints-pi05.txt](tools/constraints-pi05.txt) 固定版本；`uv.lock` 属于另一条 uv 路线，不要与 Conda/pip 混用。
后续命令都在该环境中、从仓库根目录执行。

**LingBot-Touch**（训练和推理都要）：源码原样放在 `third_party/lingbot-touch`，不要修改。它锁定的 torch、numpy 版本和本环境冲突，所以不带依赖安装：

```bash
pip install --no-deps --no-build-isolation -e third_party/lingbot-touch
```

模型包不在仓库里：用有权限的账号从 ModelScope 或 Hugging Face 下载 `lingbot-touch-tiny` 的 `config.json` 和 `encoder.pt`，放进 `checkpoints/lingbot-touch-tiny/`。两个文件必须成对，不能改名。训练和服务都会核对它们的 sha256（值在 `tactile.json` 里）。详见 [doc/archive/tactile_integration.md](doc/archive/tactile_integration.md) 第 3 节。

## 3. 下载 Pi05 基座与 tokenizer

使用 [lerobot/pi05_base](https://huggingface.co/lerobot/pi05_base)，另下载 PaliGemma tokenizer，写入 `models/pi05-base`：

```bash
bash tools/download_pi05_weights_hf.sh                      # 需要镜像时加 --endpoint https://hf-mirror.com
bash tools/download_pi05_weights_modelscope.sh              # 或用 ModelScope
```

- 可选参数：`--output-dir`、`--revision`、`--tokenizer-revision`，ModelScope 还有 `--model-id`、`--tokenizer-model-id`。
- 下载中断后重跑即可续传。需要授权的资源先运行 `hf auth login`，或设置 `HF_TOKEN` / `MODELSCOPE_API_TOKEN`。
- 下载器会把 tokenizer 的绝对路径写进 `config.json` 和 `policy_preprocessor.json`。移动模型目录后要重新运行下载器。

## 4. 采集与硬件检查

采集按 X-Trainer-Data-tui 的 README 进行。单臂 GelSight 录制的格式如下：

```text
collect_data/<episode_id>/
├── meta.json                     # format: xtrainer-single-arm-gelsight/1
├── observation/<frame_id>.pkl    # joint_positions = 状态，control = 动作（7 维）
├── topImg/  leftImg/  gel1Img/<frame_id>.jpg
```

- 录制约 42 Hz，帧号从 1 开始。存盘前，采集端已经把 `top` 转了 180°并四边各裁 20%，转换时按原样写入。
- GelSight Mini 实际只有约 18.8 Hz 不同的画面，其余是重复帧。原始数据没有 GelSight 的采集时间戳。
- 采集时关节 1 到 5 锁定（`axis_lock.json`），只有关节 6 和夹爪在动。

硬件检查（加 `--execute` 会实际移动关节和夹爪）：

```bash
python scripts/xtrainer/check_real_hardware.py --execute --gelsight
```

`--gelsight` 先打开 GelSight，检查点阵（7×9）和编码耗时，检查时胶面不要接触任何东西；然后关掉 GelSight，再测关节和夹爪。RealSense 默认 90 fps，和采集时一致，打不开时加 `--camera-fps 30`。完整参数见 `--help`。

## 5. 数据集

### 5.1 从原始数据转换

```bash
python scripts/xtrainer/convert_raw_to_lerobot_turbo.py \
  --raw-root ~/Gelsight/datasets/Cup_top_1216/collect_data --output /data/xtrainer/cup_v3 \
  --repo-id xtrainer/cup --task "Tighten the cup lid." --fps 21 --stride 2 \
  --tactile --exclude 20261217191640
```

- 每条 episode 按 `meta.json` 识别格式。`xtrainer-single-arm-gelsight/1` 转成 7 维，只有 `top`、`left_wrist` 两路视频，不写 GelSight 视频。没有 `meta.json` 的旧录制仍按双臂 14 维转换，这一版的训练不接受这种数据。同一次转换里混合不同格式会直接报错。
- `--stride 2 --fps 21` 每条 episode 取原始第 0、2、4… 帧。`--tactile` 从 `gel1Img` 计算触觉列，规则和真机端相同（第 0 帧为参考，一步跟踪）。`--exclude` 去掉审核未通过的原始目录，名字写错会报错。
- 输出旁边会写 `xtrainer_sources.json`，记录每条 episode 对应的原始目录和帧范围，阶段标签工具靠它找原始数据。
- `--output` 必须是一个新目录。缺图、帧号不连续、维度不对、点阵不是 63 个点都会报错。只处理可信来源的 pickle。
- 普通版 `convert_raw_to_lerobot.py` 的参数相同，单线程，可以加 `--images` 改存图片。turbo 版还有 `--workers`、`--prefetch`、`--tactile-workers`、`--vcodec`。

### 5.2 给已有数据集加触觉

已有带 GelSight 视频的 21 Hz 数据集（比如加过阶段标签的），用下面的命令派生出训练用的版本：去掉 GelSight 视频，加触觉列，另外两路视频硬链接到源数据集。

```bash
PYTHONPATH=src python scripts/xtrainer/add_tactile_to_dataset.py \
  --src ~/Gelsight/dataset_lerobot/Cup_top_1216_phases_21hz_v3 \
  --raw ~/Gelsight/datasets/Cup_top_1216/collect_data \
  --out ~/Gelsight/dataset_lerobot/Cup_top_1216_phases_21hz_v3_tactile --workers 16
```

硬链接的视频不要就地修改，否则两个数据集会一起变。

### 5.3 阶段标签（v3：从打滑起算）

每帧的 `phase_index` 是两状态：0 = `continue`（继续拧），1 = `done`（已拧紧，张开夹爪并停止）。规则：在最后一次抓握里，GelSight 0.5 秒残差（整幅灰度图与 21 帧前的平均绝对差，42 Hz）跳过开头 10 帧后第一次达到 12.55 的那一帧起，到结尾都是 `done`，之前都是 `continue`。每条 episode 只有 `0…0 1…1` 两段。

- 为什么不用更早的点：残差分析显示倒数第二次抓握和更早的抓握在触觉上分不开（AUC 约 0.55 到 0.6），只有最后一次抓握里的打滑清楚（AUC 0.89）。
- 校准结果：94 条里 92 条在最后一次抓握里找到起点；同一规则在更早的抓握里触发的有 15 条（16%），阈值在 12.45 到 12.70 之间结果变化不大。源 episode 41、43 找不到起点，起点取最后一次抓握开始后第 10 帧，标了 `onset_fallback: true`。
- 21 Hz 下第 t 帧对应 42 Hz 第 2t 帧，所以 done 从 `ceil(onset / 2)` 开始。done 共 2,712 帧，每条中位数 27 帧（约 1.3 秒）。

工具：

- `tools/dataset_fixes/slip_onset.py`：残差信号、起点检测、参数扫描（`calibrate`）。
- `tools/dataset_fixes/phase_labels_slip.py`：人工审核过的四阶段标签 + GelSight 原图 → v3 标签。`phases.yaml` 和之前的两状态版逐字节相同（`phases_sha256` 是 `1ece5e3d…`）。
- `tools/planner/phase_labels_to_lerobot.py` 把标签写进数据集，生成 `phase_index` 列和 `meta/phase_labels.json`，未通过审核的 episode 会被删除；`tools/dataset_fixes/lerobot_v3_downsample.py` 把 42 Hz 降到 21 Hz。

完整过程见 [doc/archive/phase_labels_v3_dataset_handoff.md](doc/archive/phase_labels_v3_dataset_handoff.md)（实际只执行了生成和基本校验，见归档说明）。Pi05 的任务文字固定为 `Tighten the cup lid.`，`phase_index` 用来训练停止头，见 [doc/pi05_stop_head.md](doc/pi05_stop_head.md)。

### 5.4 现有数据（118，`~/Gelsight/`）

| 路径 | 内容 |
| --- | --- |
| `datasets/Cup_top_1216/collect_data` | 原始录制，约 42 Hz |
| `dataset_lerobot/Cup_top_1216` | 42 Hz LeRobot 版，95 条，无标签 |
| `dataset_lerobot/Cup_top_1216_phase_labels` | 四阶段标签，人工审核并锁定（94 条通过，第 3 条未通过） |
| `dataset_lerobot/Cup_top_1216_phase_labels_v3` | v3 标签（含 `SLIP_ONSET.json`：参数、逐条起点、阈值敏感性） |
| `dataset_lerobot/Cup_top_1216_phases_21hz_v3` | **标准数据集**：21 Hz，94 条，67,650 帧，v3 标签，三路视频（含 GelSight） |
| `dataset_lerobot/Cup_top_1216_phases_21hz_v3_tactile` | **训练用**：同上，去掉 GelSight 视频，加触觉列 |

源数据和标签只读，新数据一律另建目录。之前的两状态 v2 已于 2026-12-21 删除。v3 的三份在 Hugging Face 上公开：`ShiroAkiyama/cup_top_1216_phase_labels_v3`、`ShiroAkiyama/cup_top_1216_phases_21hz_v3`、`ShiroAkiyama/cup_top_1216_phases_21hz_v3_tactile`。

## 6. Pi05 训练

配置见 [configs/xtrainer/train_pi05.yaml](configs/xtrainer/train_pi05.yaml)：全参数微调，开启 gradient checkpointing，batch 4，chunk 50。
启动前脚本会检查：v3.0 元信息、7 维状态和动作及关节名、恰好 `top` 和 `left_wrist` 两路相机、`q01/q99` 统计量；加 `--tactile` 时还要求数据集带 `observation.tactile.gelsight`。所以要用 `_tactile` 数据集训练，带 GelSight 视频的标准数据集会被拒绝。
基座优先用本地的 `models/pi05-base`（同时读取其中的 `tokenizer/`），其次用 `--policy-path` 指定的路径。离线运行时设置 `HF_HUB_OFFLINE=1`。

```bash
D=~/Gelsight/dataset_lerobot/Cup_top_1216_phases_21hz_v3_tactile
# 只打印命令，用于检查
python scripts/xtrainer/train_pi05.py --dataset-root $D --tactile --dry-run
# 冒烟测试
python scripts/xtrainer/train_pi05.py --dataset-root $D --tactile \
  --batch-size 1 --steps 50 --output-dir outputs/train/pi05_touch_smoke
# 正式训练；不加 --tactile 就是同一份数据上不带触觉的对照
python scripts/xtrainer/train_pi05.py --dataset-root $D --tactile \
  --batch-size 4 --steps 30000 --output-dir outputs/train/pi05_touch
# 带停止头（LoRA，留出 5 条 episode 做离线评估，见 6.2 节）；对照组去掉 --tactile，其余相同
python scripts/xtrainer/train_pi05.py --dataset-root $D --tactile --stop-head --holdout-episodes 5,23,41,67,88 \
  --batch-size 4 --steps 30000 --output-dir outputs/train/pi05_touch_stop
# 断点续训：指向 train_config.json 或它所在的 pretrained_model 目录，并保留整个检查点目录
python scripts/xtrainer/train_pi05.py --dataset-root $D \
  --resume outputs/train/pi05_touch/checkpoints/last/pretrained_model
```

- `--tactile` 的所有设置（模型包路径和 sha256、窗口、模态、标记点位置、缩放、朝向）都从 `--tactile-contract`（默认 `configs/xtrainer/tactile.json`）读，不要在命令行另外改。编码器冻结，不进优化器，也不存进 `model.safetensors`。
- 续训时，是否带触觉、是否带停止头都由检查点决定，不能再加 `--tactile` / `--stop-head`。
- `--stop-head`：同时训练停止头（[doc/pi05_stop_head.md](doc/pi05_stop_head.md)），数据集要有 `phase_index` 列（v3 两态标签，int64，取值 0/1）。它会自动带上 `--policy.stop_head=true`、两个停止词的 token id（`continue` = 6551，`stop` = 7282；本地 tokenizer 存在时启动前核对）以及 LoRA（`--peft.method_type=LORA --peft.r=64 --peft.lora_alpha=64`，`--lora-r` 可改）。LoRA 目标模块由策略决定：开停止头时除了默认的动作专家 q/v 和投影层，再加上 PaliGemma 语言模型各层注意力的 q/k/v/o，`--dry-run` 打印的就是完整命令。`--stop-loss-weight`（λ，默认 0.5）和 `--stop-pos-weight`（stop 类权重，默认 1）也在这里给。
- 118 只有 12 GB 显存，放不下全量训练，要在显存更大的机器上训练。

### 6.1 LoRA 或冻结主干

`train_pi05.py` 不转发额外参数。需要其他训练方式时，先用 `--dry-run` 打印命令，在末尾追加参数后直接运行 `python -m lerobot.scripts.lerobot_train ...`。

- **LoRA**：追加 `--peft.method_type=LORA --peft.r=64 ...`。不开停止头时，默认目标模块只有动作专家的 q/v 和投影层，不扩大到 PaliGemma 和 SigLIP（见 [doc/archive/tactile_integration.md](doc/archive/tactile_integration.md) 第 2 节）。开停止头（`--stop-head`）时 LoRA 由脚本自动加上，并且覆盖 PaliGemma 语言模型的注意力层，停止信号要靠主干学出来。SigLIP 始终不加。LoRA 检查点不需要合并，可以直接部署（见第 7 节 `--base-model`）。
- **冻结视觉语言主干、只训练动作专家**：追加 `--policy.train_expert_only=true --policy.optimizer_lr=1e-4`。
  训练预设本身就会读取 `optimizer_lr`，不需要关闭预设；关闭后必须自己配置 optimizer 和 scheduler，否则会报错。
  确认是否生效：日志里打印的可训练参数量应比全参数训练少一个量级左右。

### 6.2 停止头离线评估

训练时用 `--holdout-episodes 3,17,40-42` 留出几条 episode（写进 `--dataset.exclude_episodes`），评估脚本默认就读这几条：

```bash
python scripts/xtrainer/eval_stop_head.py --checkpoint outputs/train/pi05_touch_stop/checkpoints/last/pretrained_model \
  --dataset-root $D --output-dir outputs/eval/touch        # LoRA 检查点加 --base-model models/pi05-base
python scripts/xtrainer/eval_stop_head.py --compare outputs/eval/touch outputs/eval/no_touch
```

输出 `probs.npz`（每帧的 stop_prob、标签、夹爪状态）、`summary.json`（逐帧 AUC 和最好的参数组合）、`grid.csv`（θ × T × 请求间隔的网格：打滑后多久停、漏停率、在倒数第二次抓握里和更早误停的比例）和 `curves/` 下每条 episode 的曲线。抓握按夹爪状态 < 0.8 划分。`--probs probs.npz` 只重算网格，不跑模型。

### 6.3 动作误差和触觉消融

```bash
python scripts/xtrainer/eval_offline.py --checkpoint outputs/train/pi05_touch_stop/checkpoints/last/pretrained_model \
  --dataset-root $D --output-dir outputs/eval_offline/touch   # LoRA 检查点加 --base-model models/pi05-base
python scripts/xtrainer/eval_offline.py --compare outputs/eval_offline/touch outputs/eval_offline/no_touch
```

默认同样读留出的 episode。每 5 帧取一帧，打滑后（`phase_index` 为 1）的帧全取（`--stride`、`--done-stride`），汇总时按步长加权。误差是预测动作和录制动作之差的绝对值，单位是 rad 和夹爪开度，分别统计前 8、16、50 步（`--horizons`）。

带触觉的检查点每帧跑四次，只换触觉窗口，去噪噪声相同：

| 条件 | 触觉窗口 |
|---|---|
| `own` | 原来的窗口 |
| `zero` | 全零。真实数据里没有这种输入，只能说明模型读了触觉 |
| `swap` | 另一条 episode 的窗口，夹爪开合状态相同 |
| `flip` | 另一条 episode 的窗口，`phase_index` 相反，夹爪闭合 |

`hold` 是保持当前姿态不动的误差，作参照。`change_*` 是预测相对 `own` 的变化，`episodes_worse_*` 是误差比 `own` 大的 episode 数。没训练过的模型换掉触觉后预测也会变，所以要看误差是否变大，不能只看 `change_*`。

输出 `predictions.npz`（全部预测）、`errors.csv`（每个关节）和 `summary.json`。`--predictions predictions.npz` 只重算统计，不跑模型。`--compare` 要求各次评估的帧和种子相同，否则报错；`episodes_worse_*` 以第一个目录为基准。

## 7. 策略服务（GPU 机器）

```bash
python scripts/xtrainer/serve_policy.py \
  --checkpoint outputs/train/pi05_touch/checkpoints/last/pretrained_model \
  --host 0.0.0.0 --port 8000 --actions-per-chunk 50
# 检查点是在别的机器上训练的：加 --tactile-bundle checkpoints/lingbot-touch-tiny（两个 sha256 照样核对）
# 部署 LoRA 检查点时加 --base-model models/pi05-base（默认使用 adapter_config.json 里记录的路径）
curl http://127.0.0.1:8000/healthz       # 也可访问 /metadata
python scripts/xtrainer/serve_mock_policy.py --host 0.0.0.0 --port 8000 --tactile-window 16   # 只测通信，不加载权重
```

- 默认值见 [configs/xtrainer/deploy.yaml](configs/xtrainer/deploy.yaml)（`policy.tactile_bundle` 对应 `--tactile-bundle`）。不传 `--host` 时只监听本机。
- 检查点必须是两路相机、7 维输出、单帧输入；启用了历史记忆的会被拒绝。迁移检查点时要连 tokenizer 一起迁移。
- 触觉检查点要求每次请求都带 `tactile.gelsight`，float32 `[16, 63, 3]`，缺字段、形状或类型不对、有非有限值都会拒绝；不带触觉的检查点收到触觉也会拒绝。`/metadata` 会公布相机、触觉窗口和左臂复位姿态。
- 协议为 WebSocket + MessagePack，没有认证和 TLS，只能在可信局域网内使用。一个服务端只接一个机器人客户端。
- **停止头检查点**（`train_pi05.py --stop-head`）：每次响应多一个 `stop_prob`（任务已完成的概率），`/metadata` 声明 `stop_head`、两个 token id 和 `train_tasks`（训练用的任务文字）。`train_tasks` 从检查点 `train_config.json` 记录的数据集读；数据集不在这台机器上时用 `--train-task "Tighten the cup lid."` 给出。模拟服务端用 `serve_mock_policy.py --stop-after N --train-task ...`：前 N 次请求返回 0，之后返回 1。

**Guided RTC**（默认开启，`policy.rtc.enabled: false` 可关闭）：

- 不需要专门训练。`actions_per_chunk` 必须等于检查点的 chunk 大小（通常是 50）。
- 客户端根据服务端的元信息自动切换到 RTC 模式，此时 `--action-horizon` 不起作用。
- 队列剩余不多于 max(15, 估计延迟 + 5) 步时，发出下一次请求。
- 队列耗尽、结果过期或衔接不足时，报错停止并保持在当前位置，不会自动重连，需要重启。
- Ctrl+C 不会取消服务端已经在算的请求。
- 验收至少要包含两次真实的 Pi05 预测（第二次带非空衔接）。单元测试不能证明真机可用。

## 8. 真机客户端

### 8.1 完整运行命令（拧杯盖，触觉 + 停止头，录制视频）

服务端（192.168.20.20）：

```bash
cd /Volume/Tactile-Encoder
conda activate xtrainer-pi05
export PYTHONPATH=$PWD/src:$PWD:$PWD/third_party/lingbot-touch HF_HUB_OFFLINE=1
python scripts/xtrainer/serve_policy.py \
  --checkpoint outputs/train/pi05_touch_stop/checkpoints/last/pretrained_model \
  --host 0.0.0.0 --port 8000 --train-task "Tighten the cup lid."
```

客户端（192.168.20.118，经 ssh 登录时用 `ssh -t`，先退出占用机械臂和相机的程序）：

```bash
cd ~/Gelsight/VLA/Lingbot-Tactile
conda activate xtrainer-pi05
export PYTHONPATH=$PWD/src:$PWD:$PWD/third_party/lingbot-touch HF_HUB_OFFLINE=1
curl http://192.168.20.20:8000/healthz
python scripts/xtrainer/run_real.py --host 192.168.20.20 --port 8000 --task "Tighten the cup lid." --execute \
  --max-steps 1000 --record-video --stop-threshold 0.95 --stop-hold-s 0 \
  --rtc-request-every 2 --joint-ema-alpha 0.5 --gripper-ema-alpha 0.7 --max-joint-step 0.08
```

按键：回复位姿态后放好杯子，按**回车**移到预设位姿；确认胶面没有接触，再按**回车**开始推理；**空格**或 **q** 随时停止（不能代替急停）。

机械臂下使能后自动渲染视频。每次运行的画面、控制日志和 `demo.mp4` 在 `outputs/xtrainer/runs/<UTC>/`。重新渲染最近一次：

```bash
python tools/render_run_demo.py "$(ls -d outputs/xtrainer/runs/*/ | tail -1)"
```

参数含义和调参见 [doc/real_run_tuning.md](doc/real_run_tuning.md)。

### 8.2 参数说明

```bash
python scripts/xtrainer/run_real.py --host 127.0.0.1 --port 8000 \
  --task "Tighten the cup lid." --control-hz 21 --action-horizon 32 --max-steps 1000 \
  --execute [--bin-gripper] [--gelsight-device /dev/videoN]
```

- 加 `--execute` 才会使能并移动机器人。执行前清空工作区，确认急停可用。
- 只连左臂、左夹爪、`top` 和 `left_wrist` 两路相机。`--task` 要和训练数据的任务文字逐字一致。
- **GelSight 由服务端决定**：服务端是触觉检查点时，客户端才打开 GelSight Mini（`--gelsight-device` 可以是 `/dev/videoN`、OpenCV 序号或名字里的序列号，默认用唯一接着的那台）。服务端要触觉而本机没有 GelSight，会在使能机械臂之前报错。
- **参考帧**：每一轮到预设位姿（`--no-start-pose` 时是复位姿态）后，等左夹爪真正张开并稳定，再等 1 s，然后取 GelSight 参考帧，之后才开始推理。这时胶面不能接触任何东西。第一次观测的窗口是 16 份全零，和每条训练 episode 的开头相同。
- 读 GelSight 的方式和采集端一致（MJPG、裁边、缩放到 320×240、q95 JPEG 编解码），`--gelsight-jpeg-quality 0` 跳过 JPEG 这一步，`--tactile-contract` 要和训练时相同。
- `--control-hz` 必须与数据集一致（21），否则动作会被加速或放慢。非 RTC 模式下，服务端预测 50 步，客户端执行前 32 步后再取一次观测。
- `--bin-gripper` 把低于 0.5 的夹爪值当作闭合，逐步关到 0。默认开启关节和夹爪的 EMA 滤波（`--joint-ema-alpha 0.25`，`--no-ema` 关闭）；关节变化限制默认关闭（`--max-joint-delta`、`--max-gripper-delta`）。
- RealSense 默认 90 fps（`--camera-fps`），和采集时一致。臂 IP、夹爪串口和相机序列号都可以在命令行设置。`--log-control` 只记录控制轨迹，`--record-video` 同时录画面并渲染视频。完整参数见 `--help`。
- **停止头**（服务端声明 `stop_head` 时）：每次请求的 `stop_prob`、观测时间和计时都写进日志（`--log-control` 时写 `stop_check` 事件）。加 `--stop-threshold θ --stop-hold-s T` 后，`stop_prob` 从第一次 ≥ θ 起按观测时间连续保持 T 秒就停止：夹爪平滑张开到 1，手臂保持，结束这一轮。不加 `--stop-threshold` 只记录不停止。`--task` 不在服务端公布的 `train_tasks` 里时，带 `--stop-threshold` 会报错。请求间隔要缩短：顺序模式把 `--action-horizon` 降到 8 左右；RTC 模式用 `--rtc-request-every K`（执行满 K 步就请求下一块）。θ、T 和间隔用离线评估定（第 6.2 节）。
- **启动位姿和锁轴**（默认开启）：先回复位姿态，按回车慢速移到录制的预设位姿并锁定关节 1 到 5，再按回车开始推理；空格或 q 随时停止。推理时只有关节 6 和夹爪会动。按键、位姿来源和滤波限幅的尝试值见 [doc/real_run_tuning.md](doc/real_run_tuning.md)。`--no-start-pose` 关闭这一流程，不要用于锁轴数据训练的检查点。

### 8.3 Planner

这一版**没有 planner**：停止信号由 Pi05 的停止头输出（用 lm_head，见 [doc/pi05_stop_head.md](doc/pi05_stop_head.md)），`run_real.py` 据此执行机械停止。

双臂折纸盒任务的代码已从本分支删除（2026-12-22），在 main 分支上仍然完整：planner 闭环 `run_real_planner.py`、planner 的 SFT、训练和评估工具（`tools/planner/` 里除 `phase_labels_to_lerobot.py` 以外的文件）、子任务标注网站 `tools/subtask_annotator/`、右手视频翻转 `tools/transform_xtrainer_dataset_images.py` 和 `tools/rename_checkpoint_cameras.py`。对应文档在 [doc/archive/](doc/archive/README.md)。

## 9. 排查与测试

| 问题 | 检查 |
| --- | --- |
| CUDA 不可用 / TorchCodec 导入失败 | `nvidia-smi`、是否误装了 CPU wheel、Torch 配套版本、FFmpeg |
| tokenizer 下载返回 401/403 | 模型页面授权与登录状态 |
| `tactile_jepa_inference` 导入失败 | 第 2 节 LingBot-Touch 的 `--no-deps` 安装 |
| 找不到模型包或 sha256 不对 | `checkpoints/lingbot-touch-tiny/` 里的 `config.json`、`encoder.pt` 是否成对、未改名；服务端用 `--tactile-bundle` 指向本机路径 |
| 数据集被拒绝 | v3 元信息、7 维向量、恰好两路相机（带 GelSight 视频的要先用 5.2 节派生）、`--tactile` 时的触觉列、`q01/q99` |
| GelSight 打不开或点阵不是 63 个 | 设备号、胶面是否接触了东西、`check_real_hardware.py --gelsight` |
| 真机动作异常 | 任务文字、`--control-hz`、相机朝向、参考帧时是否有接触、状态和动作顺序 |

```bash
python -m pytest tests/xtrainer -q      # 不需要硬件：通信、协议、转换、触觉读出、训练入口
```

依赖 LingBot-Touch 的测试在没装它时自动跳过。完整的 Linux 安装、权重下载、GPU 训练和真机表现仍需在目标环境中验收。

## 10. 来源与许可证

- [LeRobot](https://github.com/huggingface/lerobot)：基线提交 `3991580a5673f5f0219a4e8835a5f973eeccf9a7`
- [LingBot-Touch](third_party/lingbot-touch/UPSTREAM.md)：上游提交 `dec8025`，原样复制在 `third_party/lingbot-touch`
- [X-Trainer-XVLA](https://github.com/GC-SHIRO/X-Trainer-XVLA)、[X-Trainer-Pi0.5-JAX](https://github.com/Dobot-Edu/X-Trainer-Pi0.5-JAX)：流程、通信与驱动参考

代码许可证见 [LICENSE](LICENSE)，预训练权重和 LingBot-Touch 模型包以对应仓库的条款为准。工具参数见 [tools/README.md](tools/README.md)。
