# X-Trainer Pi05 · LeRobot

在 Dobot X-Trainer 双臂平台上完成 Pi05 的数据转换、微调与真机部署，并可选配一个 VLM 任务规划器（planner）切换子任务。
模型与训练基于 LeRobot 的 PyTorch 实现；通信、相机与机械臂控制沿用 [X-Trainer-XVLA](https://github.com/GC-SHIRO/X-Trainer-XVLA)。

流程：硬件检查 → 遥操作采集 → LeRobot v3 数据集 → Pi05 微调 → 策略服务 → 真机执行（可选 planner）。
折纸盒长任务的端到端操作见 [doc/fold_box_pipeline.md](doc/fold_box_pipeline.md)。

## 1. 入口与数据约定

| 环节 | 入口 |
| --- | --- |
| 采集 | 独立仓库 [X-Trainer-Data-tui](https://github.com/GC-SHIRO/X-Trainer-Data-tui) |
| 环境安装 | `tools/install_xtrainer_env.sh` |
| 基座下载 | `tools/download_pi05_weights_{hf,modelscope}.sh` |
| 数据转换 | `scripts/xtrainer/convert_raw_to_lerobot{,_turbo}.py` |
| 子任务标注 | `tools/subtask_annotator/`（见其 [README](tools/subtask_annotator/README.md)） |
| 训练 | `scripts/xtrainer/train_pi05.py` |
| 推理服务 | `scripts/xtrainer/serve_policy.py` |
| 真机客户端 | `scripts/xtrainer/run_real.py` |
| 真机 + planner | `scripts/xtrainer/run_real_planner.py` |
| planner 训练 | `tools/planner/`（见 [doc/planner_training.md](doc/planner_training.md)） |

这一版是 Vision-Direct，只使用左臂。状态和动作是 7 维：0–5 左臂关节（弧度）、6 左夹爪（0–1）。
相机字段是 `observation.images.top`、`observation.images.left_wrist`、`observation.images.gelsight`。
GelSight 是 320×240 的 RGB，方向保持传感器输出。训练与部署必须保持相同的相机视角、关节顺序、夹爪方向和控制频率。
Pi05 内部把状态和动作补到 32 维（`max_state_dim`、`max_action_dim` 保持 32），输出时裁回 7 维。

## 2. 环境安装

面向 Ubuntu x86_64（推荐 24.04），需预装 Conda；GPU 模式使用 CUDA 12.8 的 PyTorch wheel。
脚本创建 `xtrainer-pi05` 环境：Python 3.12、PyTorch 2.8.0、TorchVision 0.23.0、TorchCodec 0.7.0。

```bash
bash tools/install_xtrainer_env.sh            # --cpu-only / --source official / --env-name NAME
conda activate xtrainer-pi05                  # --skip-system-packages / --dry-run
python tools/check_environment.py --require-cuda
```

除训练依赖外，还安装 FFmpeg、WebSocket、RealSense、串口，以及 planner 客户端用的 `openai`、`prompt_toolkit`。
已有环境补装客户端依赖：`pip install -r deploy/xtrainer/real/requirements.txt`。
本路线用 [tools/constraints-pi05.txt](tools/constraints-pi05.txt) 固定版本；`uv.lock` 属于另一条 uv 路线，不要与 Conda/pip 混用。
后续命令都在该环境中、从仓库根目录执行。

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

采集按 X-Trainer-Data-tui 的 README 进行，输出格式如下：

```text
collect_data/<episode_id>/
├── observation/<frame_id>.pkl   # joint_positions = 状态，control = 动作
├── topImg/  leftImg/<frame_id>.jpg
├── gel1Img/<frame_id>.jpg       # GelSight，320×240 RGB，目录名可用 --gel-dir 改
└── rightImg/<frame_id>.jpg      # 这一版不使用
```

> 这一版的控制和训练频率统一为 **21 Hz**。转换时必须显式传真实的采集频率 `--fps`（采集程序约 21 Hz）；真机 `--control-hz` 默认也是 21。
> 采集频率不是 21 Hz 的数据（例如 42 Hz 的 `cup_top_1216`）先按 5.3 降采样到 21 Hz。早期按 30 转换的数据集只需要修正时间轴（Box_280 已改）。

本仓库的硬件检查脚本：`python scripts/xtrainer/check_real_hardware.py --help`。加 `--execute` 会实际移动关节和夹爪。

## 5. 转换为 LeRobot v3

```bash
python scripts/xtrainer/convert_raw_to_lerobot.py \
  --raw-root /data/xtrainer/collect_data --output /data/xtrainer/dataset_v3 \
  --repo-id xtrainer/pi05 --task "fold the box" --fps 21
```

- `--output` 必须是一个新目录。默认输出视频，加 `--images` 改为存图片。一次转换只对应一个任务描述。
- `--fps` 必填，填原始帧的真实采集频率；填错会让时间轴被拉长或压缩，后续重采样也无法发现。
- GelSight 默认从 `gel1Img/` 读取，用 `--gel-dir` 指定其他目录名；每帧必须是 320×240。
- 缺少图像、帧号不连续或维度不对时会报错。只处理可信来源的 pickle。

**Turbo 版**（数据量大时使用）。它多线程读图、在内存中直接编码 H.264，只能输出视频；其余与普通版相同：

```bash
python scripts/xtrainer/convert_raw_to_lerobot_turbo.py \
  --raw-root /data/xtrainer/raw --output /data/xtrainer/dataset_v3 \
  --repo-id xtrainer/pi05 --task "fold the box" --fps 21 \
  --workers 4 --prefetch 16 --encoder-threads 2       # 内存不足时调小 --prefetch / --encoder-queue-size
```

### 5.1 右手相机朝向纠正

采集程序存盘时把顶视和右手画面转了 180°。下面的脚本把**右手视频**再转 180°（只改图像，不改状态、动作或字段名），生成一份新的数据集：

```bash
python tools/transform_xtrainer_dataset_images.py \
  --input-root /data/xtrainer/dataset_v3 --output-root /data/xtrainer/dataset_v3_corrected [--dry-run]
```

- 需要 `ffmpeg`、`ffprobe`（支持 libx264）。只支持 v3.0 视频数据集。
- 纠正记录写入 `meta/xtrainer_camera_orientation.json`，同一数据集不会被重复翻转。
- 这一版不使用右手相机，真机客户端也没有 `--rotate-right-wrist` 参数。双臂旧检查点（如 Box_280）需要用 `main` 分支部署。

### 5.2 子任务标注（planner 用）

[tools/subtask_annotator/subtasks.yaml](tools/subtask_annotator/subtasks.yaml) 是子任务的唯一定义来源。
其中的 `text` 同时用作数据集 task、Pi05 的 prompt 和 planner 的输出，三处必须逐字一致；开始标注后不要再改。
标注流程见 [doc/fold_box_pipeline.md](doc/fold_box_pipeline.md) 第 3 节。

### 5.3 把数据集降采样到 21 Hz

`tools/dataset_fixes/lerobot_v3_resample_fps.py` 按真实时间取样，不把时间轴拉长。输出帧对应 `0, 1/21, 2/21, ...` 秒，每帧取源数据里最近的一帧，并重新编码视频。`cup_top_1216` 是 42 Hz，1171 帧会变成 586 帧（隔一帧取一帧）。

```bash
hf download ShiroAkiyama/cup_top_1216 --repo-type dataset --local-dir /data/xtrainer/cup_top_1216
python tools/dataset_fixes/lerobot_v3_resample_fps.py \
  --input /data/xtrainer/cup_top_1216 --output /data/xtrainer/cup_top_1216_21hz \
  --fps 21 --repo-id ShiroAkiyama/cup_top_1216_21hz
```

- 只支持降采样。目标频率高于源频率时直接报错，因为升采样只会重复帧。
- 工具相信 `meta/info.json` 里的 fps 就是真实采集频率；转换时 `--fps` 填错，这里无法发现。
- `--output` 必须是新目录。编码为 H.264、CRF 18。三路画面都会重编码，时间和磁盘占用都比较大。
- 只改时间戳、不丢帧的旧脚本是 `tools/dataset_fixes/lerobot_v3_refps.py`（写死 30→21），只用于"按 30 转换、实际 21 Hz"的旧数据集。

## 6. Pi05 训练

配置见 [configs/xtrainer/train_pi05.yaml](configs/xtrainer/train_pi05.yaml)：全参数微调，开启 gradient checkpointing，batch 4，chunk 50。
启动前脚本会检查：v3.0 元信息、7 维状态和动作及关节顺序、`top` / `left_wrist` / `gelsight` 三路相机，以及 GelSight 的 240×320 形状和 `q01/q99` 统计量。
基座优先用本地的 `models/pi05-base`（同时读取其中的 `tokenizer/`），其次用 `--policy-path` 指定的路径。离线运行时设置 `HF_HUB_OFFLINE=1`。

```bash
# 只打印命令，用于检查
python scripts/xtrainer/train_pi05.py --dataset-root /data/xtrainer/dataset_v3 --dry-run
# 冒烟测试
python scripts/xtrainer/train_pi05.py --dataset-root /data/xtrainer/dataset_v3 \
  --batch-size 1 --steps 50 --output-dir outputs/train/pi05_smoke
# 正式训练
python scripts/xtrainer/train_pi05.py --dataset-root /data/xtrainer/dataset_v3 \
  --batch-size 4 --steps 30000 --output-dir outputs/train/xtrainer_pi05
# 断点续训：指向 train_config.json 或它所在的 pretrained_model 目录，并保留整个检查点目录
python scripts/xtrainer/train_pi05.py --dataset-root /data/xtrainer/dataset_v3 \
  --resume outputs/train/xtrainer_pi05/checkpoints/last/pretrained_model
```

### 6.1 LoRA 或冻结主干

`train_pi05.py` 不转发额外参数。需要其他训练方式时，先用 `--dry-run` 打印命令，在末尾追加参数后直接运行 `python -m lerobot.scripts.lerobot_train ...`。

- **LoRA**（折盒任务实际使用的方式）：追加 `--peft.method_type=LORA --peft.r=64 ...`。
  LoRA 要同时覆盖 VLM 和动作专家，模型才能区分不同的子任务 prompt。
  完整命令见 [doc/fold_box_pipeline.md](doc/fold_box_pipeline.md) 第 5 节。LoRA 检查点不需要合并，可以直接部署（见第 7 节 `--base-model`）。
- **冻结视觉语言主干、只训练动作专家**：追加 `--policy.train_expert_only=true --policy.optimizer_lr=1e-4`。
  训练预设本身就会读取 `optimizer_lr`，不需要关闭预设；关闭后必须自己配置 optimizer 和 scheduler，否则会报错。
  确认是否生效：日志里打印的可训练参数量应比全参数训练少一个量级左右。

## 7. 策略服务（GPU 机器）

```bash
python scripts/xtrainer/serve_policy.py \
  --checkpoint outputs/train/xtrainer_pi05/checkpoints/last/pretrained_model \
  --host 0.0.0.0 --port 8000 --actions-per-chunk 50
# 部署 LoRA 检查点时加 --base-model models/pi05-base（默认使用 adapter_config.json 里记录的路径）
curl http://127.0.0.1:8000/healthz       # 也可访问 /metadata
python scripts/xtrainer/serve_mock_policy.py --host 0.0.0.0 --port 8000   # 只测通信，不加载权重
```

- 默认值见 [configs/xtrainer/deploy.yaml](configs/xtrainer/deploy.yaml)。不传 `--host` 时只监听本机。
- 检查点必须是 `top`、`left_wrist`、`gelsight` 这个顺序、7 维输出、单帧输入；启用了历史记忆的会被拒绝。迁移检查点时要连 tokenizer 一起迁移。
- 协议为 WebSocket + MessagePack，没有认证和 TLS，只能在可信局域网内使用。一个服务端只接一个机器人客户端。

**Guided RTC**（默认开启，`policy.rtc.enabled: false` 可关闭）：

- 不需要专门训练。`actions_per_chunk` 必须等于检查点的 chunk 大小（通常是 50）。
- 客户端根据服务端的元信息自动切换到 RTC 模式，此时 `--action-horizon` 不起作用。
- 队列剩余不多于 max(15, 估计延迟 + 5) 步时，发出下一次请求。
- 队列耗尽、结果过期或衔接不足时，报错停止并保持在当前位置，不会自动重连，需要重启。
- Ctrl+C 不会取消服务端已经在算的请求。
- 验收至少要包含两次真实的 Pi05 预测（第二次带非空衔接）。单元测试不能证明真机可用。

## 8. 真机客户端

```bash
python scripts/xtrainer/run_real.py --host 127.0.0.1 --port 8000 \
  --task "Tighten the cup lid." --control-hz 21 --action-horizon 32 --max-steps 1000 \
  --execute [--gel-camera 0] [--bin-gripper]
```

- 加 `--execute` 才会使能并移动左臂。执行前清空工作区，确认急停可用。这一版不下发右臂和右夹爪。
- `--control-hz` 默认 21。必须与训练数据的 fps 一致，否则动作会被加速或放慢。非 RTC 模式下，服务端预测 50 步，客户端执行前 32 步后再取一次观测。
- `--gel-camera` 是 GelSight 的 OpenCV 设备号或设备路径，设备必须直接输出 320×240，尺寸不符时报错而不是缩放；画面转成 RGB，不额外旋转。`--bin-gripper` 把低于 0.5 的左夹爪值当作闭合，逐步关到 0。
- 默认开启关节和夹爪的 EMA 滤波（`--joint-ema-alpha 0.25`，`--no-ema` 关闭）；关节变化限制默认关闭（`--max-joint-delta`、`--max-gripper-delta`）。
- 臂 IP、夹爪串口和相机序列号都通过命令行设置。`--log-control` 记录控制轨迹。完整参数见 `--help`。

### 8.1 带 planner 的交互运行

planner（vLLM，OpenAI 兼容接口）每 `interval_s`（1.5 s）看一次顶部相机和 GelSight，顺序固定为 top 然后 gelsight，决定当前子任务；新的子任务文本会在 Pi05 下一次请求时替换 task。左手腕部图像只给 Pi05。
历史 3 步加上当前观测一共 8 张图，vLLM 要加 `--limit-mm-per-prompt '{"image": 8}'`。所有 prompt 设置都在 [tools/planner/planner_prompt.yaml](tools/planner/planner_prompt.yaml) 中，修改后需要重新生成数据并重训。旧的单相机 planner 检查点不能直接用。

```bash
# 1) 只开相机和 planner，不连机械臂和 Pi05：人手或遥操作折盒，观察 planner 的判断
#    同时用采集 TUI 遥操作时，那边要加 --no-cameras（RealSense 同一时间只能被一个程序打开）
python scripts/xtrainer/run_real_planner.py --planner-only --planner-log \
  --planner-api-base http://192.168.20.20:8000/v1
# 2) 真机：run_real.py 的参数照常可用
python scripts/xtrainer/run_real_planner.py --execute --host 192.168.20.20 --port 8001 \
  --planner-api-base http://192.168.20.20:8000/v1 --bin-gripper --planner-log
```

| 命令 | 作用 |
| --- | --- |
| `g` | 开始或继续。新一轮先等 planner 给出第一个子任务，再启动 Pi05 |
| `s` / Ctrl+C | 停止，机械臂停在原位，终端不退出 |
| `r` | 复位并开始新一轮（复位过程不能打断，需要时按急停） |
| `p` | 暂停或恢复 planner，暂停期间 Pi05 继续执行当前子任务 |
| `0`–`7` | 手动指定子任务，同时暂停 planner |
| `h` / `v` / `q` | 列出子任务 / 显示或隐藏控制日志 / 退出 |

planner 参数：`--planner-model`（默认 `planner`）、`--planner-prompt`、`--planner-interval`（默认用 yaml 里的值）、`--planner-timeout 10`、`--planner-max-errors 3`（连续出错这么多次就停臂，0 表示不停）、`--plain`（不显示状态栏）。

- **一轮怎么结束**：`--max-steps` 默认 4014，等于 Box_280 最长 episode 的帧数。
  planner 很少主动回答 `done`，所以靠步数结束。换数据集后要按新的最长 episode 重新设置。
- **日志**：`--planner-log` 或 `--planner-log-dir DIR` 写到 `outputs/xtrainer/planner_runs/<时间>/`，包括：
  - `events.jsonl`：每次查询和每条命令
  - `planner.jsonl`：完整的 prompt 和回复
  - `frames/`：planner 每次看到的图
  - `run.log`
- **会话行为**：每次 `g` 都会重新连接 Pi05；人工干预之后才到达的 planner 回复会被丢弃。终端不能代替物理急停。

## 9. 排查与测试

| 问题 | 检查 |
| --- | --- |
| CUDA 不可用 / TorchCodec 导入失败 | `nvidia-smi`、是否误装了 CPU wheel、Torch 配套版本、FFmpeg |
| tokenizer 下载返回 401/403 | 模型页面授权与登录状态 |
| 数据集被拒绝 | v3 元信息、7 维向量、`top` / `left_wrist` / `gelsight`、GelSight 为 240×320、`q01/q99` |
| 真机动作异常 | 任务文本、GelSight 设备号、`--control-hz` 是否为 21、状态和动作顺序 |
| planner 连接报代理错误 | 终端设置了 `all_proxy` 时用 `env -u all_proxy ...` |

```bash
python -m pytest tests/xtrainer -q      # 不需要硬件：通信、协议、转换、训练入口、planner 会话逻辑
```

完整的 Linux 安装、权重下载、GPU 训练和真机表现仍需在目标环境中验收。

## 10. 来源与许可证

- [LeRobot](https://github.com/huggingface/lerobot)：基线提交 `3991580a5673f5f0219a4e8835a5f973eeccf9a7`
- [X-Trainer-XVLA](https://github.com/GC-SHIRO/X-Trainer-XVLA)、[X-Trainer-Pi0.5-JAX](https://github.com/Dobot-Edu/X-Trainer-Pi0.5-JAX)：流程、通信与驱动参考

代码许可证见 [LICENSE](LICENSE)，预训练权重以对应模型仓库的条款为准。工具参数见 [tools/README.md](tools/README.md)。
