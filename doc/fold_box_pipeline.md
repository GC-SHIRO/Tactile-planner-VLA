# 折纸盒长任务：从环境到真机部署全流程

> 本文记录的是双臂 14 维、三路 RealSense 的 Box_280 流程，对应 `main` 分支。当前 Vision-Direct 版本只用左臂，相机是 top、left_wrist、gelsight，`--rotate-right-wrist` 等双臂参数已经去掉，见 [vision_direct.md](vision_direct.md) 和 README。

本文按顺序走一遍完整流程：每一步做什么、用什么命令、做完怎么检查。参数细节和设计原因不在这里重复，见：

- [README.md](../README.md)：Pi05 环境、转换、训练、服务、真机客户端的完整参数
- [planner_training.md](planner_training.md)：planner 训练的细节
- [fold_box_plan.md](fold_box_plan.md)：方案和设计原因
- [tools/subtask_annotator/README.md](../tools/subtask_annotator/README.md)：标注工具

## 0. 总览

```
遥操作采集 → raw 转 LeRobot v3 → 子任务标注 ─┬→ Pi05 LoRA 训练（VLA，执行子任务）──┐
                                              └→ Qwen3.5-4B LoRA 训练（VLM planner，选子任务）─┴→ 真机联调
```

部署时 planner 每 1.5 s 看一次顶部相机，决定当前子任务；子任务文本作为 task 发给 Pi05，Pi05 输出动作。

**机器分工**

| 机器 | 用途 | conda 环境 | 仓库 / 数据 |
|---|---|---|---|
| dobot@192.168.20.118 | 采集、标注、真机客户端 | `xtrainer`（采集）、`xtrainer-pi05`（转换、标注、客户端） | `~/Xtrainer/X-Trainer-Data-tui`、`~/X-Trainer-Pi05-Lerobot`、`~/dataset/Box_280` |
| wty@192.168.20.20（RTX 5090） | planner 训练与 vLLM 服务、Pi05 策略服务 | `qwen35-train`、`qwen35-serve`、`xtrainer-pi05` | `~/X-Trainer-Pi05-Lerobot`、`~/dataset/Box_280`（只有 top）、`~/planner/` |
| dell211@192.168.20.107（RTX 4090） | Pi05 训练 | `xtrainer-pi05` | `~/X-Trainer-Pi05-Lerobot`、`/Volume/datasets/Box_280`、`/Volume/outputs/` |

**两个仓库**

- [X-Trainer-Data-tui](https://github.com/GC-SHIRO/X-Trainer-Data-tui)：采集（主臂遥操作 + 三相机录制）
- [X-Trainer-Pi05-Lerobot](https://github.com/GC-SHIRO/X-Trainer-Pi05-Lerobot)（`feature-TaskPlanner` 分支）：其余全部

代码在本地改、提交、push，各台机器 `git pull`。训练进行中的机器先不要 pull。

## 1. 环境部署

### 1.1 采集环境（118，`xtrainer`）

按 X-Trainer-Data-tui 的 README 安装和标定（找串口、对零位、检查相机序列号）。日常只用终端界面：

```bash
cd ~/Xtrainer/X-Trainer-Data-tui && conda activate xtrainer
python experiments/run_tui.py          # 按 c 连接
```

### 1.2 VLA 环境（`xtrainer-pi05`，三台机器都要）

```bash
bash tools/install_xtrainer_env.sh
conda activate xtrainer-pi05
python tools/check_environment.py --require-cuda      # 118 只跑客户端，可不加 --require-cuda
```

真机客户端还需要 planner 客户端依赖（新装的环境已包含）：`pip install -r deploy/xtrainer/real/requirements.txt`。

### 1.3 VLM 环境（.20）

训练和部署的 torch 版本冲突，分成两个环境，安装命令见 [planner_training.md](planner_training.md) 第 3 节：

- `qwen35-train`：torch 2.11 + 本仓库 + `fla-core[cuda]`，用来生成数据、训练、合并、跑评估客户端
- `qwen35-serve`：只装 vLLM（自带 torch 2.14）

### 1.4 常见坑

- 终端里设了 `all_proxy=socks://...` 时，planner 客户端连局域网地址会自动忽略代理；连公网地址仍会报 `Unknown scheme for proxy URL`，那时需要 `env -u all_proxy ...`。
- .20 的 GPU 同时跑 vLLM、Pi05 服务和别人的训练，启动前先 `nvidia-smi` 看显存。
- .107 的根分区容易被写满，数据和输出都放 `/Volume`。

## 2. 数据采集与转换

### 2.1 采集

在 118 上用 `run_tui.py` 录制，A 键长按同步、B 键开始/停止录制，输出 raw 的 `collect_data/<episode>/`。采集程序的实际频率约 **21 Hz**。

### 2.2 raw → LeRobot v3

```bash
conda activate xtrainer-pi05
python scripts/xtrainer/convert_raw_to_lerobot_turbo.py \
  --raw-root <collect_data 目录> --output ~/dataset/<新数据集> \
  --repo-id xtrainer/box --task "fold the box" --fps 21
```

- `--fps` 必须是 21，与真机 `--control-hz` 一致。
- 采集程序存盘时把 top 和右手画面转了 180°。Box_280 没做 README 5.2 的右手纠正，所以部署时客户端要加 `--rotate-right-wrist`（见第 7 节）。新数据集如果做了 5.2 纠正，就不加。

检查：`meta/info.json` 里 `fps` 为 21，三路相机都在，episode 数与采集一致。

## 3. 子任务标注

### 3.1 子任务清单

[tools/subtask_annotator/subtasks.yaml](../tools/subtask_annotator/subtasks.yaml) 定义 0–8 号子任务（`text` 和完成状态 `end_state`）。**`text` 就是 VLA 的 task 文本，也是 planner 的输出，三处必须逐字一致，开始标注后不要再改。**

### 3.2 标注网站（118）

```bash
ROOT=~/dataset/Box_280; SUB=tools/subtask_annotator/subtasks.yaml
python tools/subtask_annotator/annotator.py --root $ROOT --subtasks $SUB init
python tools/subtask_annotator/annotator.py --root $ROOT --subtasks $SUB serve --host 0.0.0.0 --port 8765
```

组员浏览器打开 `http://192.168.20.118:8765`，数字键 0–8 设置当前子任务。远程访问带宽不够时先生成低码率预览视频，见标注工具 README 的 3b。

### 3.3 检查与收尾

```bash
python tools/subtask_annotator/annotator.py --root $ROOT --subtasks $SUB verify        # 进度和一致性
python tools/subtask_annotator/annotator.py --root $ROOT --subtasks $SUB finalize      # 先看计划
python tools/subtask_annotator/annotator.py --root $ROOT --subtasks $SUB finalize --yes
```

没标注的 episode 先用 `lerobot-edit-dataset` 删掉（它会重建 tasks，删完要再跑一次 `init` 把没用到的子任务加回来），再 `finalize`。`finalize` 删除原始 task，子任务按清单顺序编号为 task_index 0–8。

### 3.4 当前数据集

`~/dataset/Box_280`（118）：244 条 episode，427,494 帧，21 fps，9 个 task。其中 8 号在数据里没有出现。

## 4. 下载模型

| 模型 | 用途 | 命令 | 位置 |
|---|---|---|---|
| Pi05 基座 + tokenizer | VLA 训练和服务 | `bash tools/download_pi05_weights_hf.sh`（或 `_modelscope.sh`） | 仓库内 `models/pi05-base` |
| Qwen3.5-4B | planner | `hf download Qwen/Qwen3.5-4B --local-dir ~/models/Qwen3.5-4B` | .20 `~/models/Qwen3.5-4B` |

## 5. VLA 训练（Pi05 LoRA，.107）

把完整数据集（三路相机）拷到 `/Volume/datasets/Box_280`，在 tmux 里启动：

```bash
python -m lerobot.scripts.lerobot_train \
  --config_path=configs/xtrainer/train_pi05.yaml \
  --dataset.root=/Volume/datasets/Box_280 --dataset.repo_id=xtrainer/box_280 \
  --policy.path=$PWD/models/pi05-base --policy.text_tokenizer_name=$PWD/models/pi05-base/tokenizer \
  --policy.input_features={} --policy.rtc_config=null \
  --policy.optimizer_lr=1e-4 --policy.scheduler_decay_steps=80157 \
  --batch_size=16 --steps=80157 --save_freq=26719 \
  --output_dir=/Volume/outputs/pi05_box_lora_3epoch \
  --peft.method_type=LORA --peft.r=64 --peft.lora_alpha=64 \
  --peft.target_modules='(.*\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)|.*\.gemma_expert\.model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)|model\.(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out))'
```

- LoRA 同时覆盖 VLM（language_model）和动作专家（gemma_expert），以及动作和时间的投影层。VLM 也要训，模型才能区分不同子任务的 prompt。
- 80157 步 = 3 个 epoch，每个 epoch 存一次 checkpoint；4090 上约 4.5 s/步，总共约 100 小时。
- loss 平稳后真机效果往往还在变，所以每个 checkpoint 都要在真机上试，用成功率挑，不看 loss。
- 训练中途就该检验模型是否在听 prompt：同一画面换不同子任务文本，动作应该明显不同（见 [fold_box_plan.md](fold_box_plan.md) 4.4）。
- 断点续训见 README 第 8 节。

把要部署的 checkpoint 拷到 .20：

```bash
rsync -a dell211@192.168.20.107:/Volume/outputs/pi05_box_lora_3epoch/checkpoints/<step>/pretrained_model \
  ~/X-Trainer-Pi05-Lerobot/outputs/pi05_box_lora_3epoch/checkpoints/<step>/
```

## 6. VLM planner 训练（Qwen3.5-4B LoRA，.20）

planner 的全部设置（相机、间隔 1.5 s、历史 3、允许的子任务 0–7、system prompt）都在 [tools/planner/planner_prompt.yaml](../tools/planner/planner_prompt.yaml)。训练数据、评估和部署都读这一个文件，改了就要重新生成数据并重训。

.20 只需要数据集的 meta、data 和 top 视频，从 118 拷过来的命令见 [planner_training.md](planner_training.md) 第 4 节。

### 6.1 生成 SFT 数据

```bash
conda activate qwen35-train
python tools/planner/make_planner_sft.py --root ~/dataset/Box_280 --out ~/planner/sft_v2
```

- 按部署时的查询节奏（1.5 s + 延迟）回放每条 episode，用部署代码自己的 `VlmPlanner` 拼 prompt，保证训练和推理的输入完全一致。
- 10% 的 episode 留作验证集（24 条），划分写在 `manifest.json`。
- done 规则：episode 最后 1 s 算"已完成"画面，这段时间里不再生成"进行中"样本，每轮从中取 3 帧作为 done 样本（`--done-tail-s 1.0 --done-samples 3`）。

检查：输出的统计里训练集约 2.7 万条样本，done 约占 7%，没有回退切换。

### 6.2 LoRA 训练

```bash
python tools/planner/train_planner_lora.py --model ~/models/Qwen3.5-4B \
  --data ~/planner/sft_v2 --out ~/planner/runs/v2 --epochs 1
```

- 2169 步，约 7.5 小时，显存约 18.6 GB；每 500 步验证一次，最好的一次存到 `runs/v2/best`。
- 曲线：`tensorboard --logdir ~/planner/runs/v2/tb`。
- v2 结果：best 为第 1500 步，验证准确率 0.942，done 样本 18/18 全对。

### 6.3 合并

```bash
python tools/planner/train_planner_lora.py merge --model ~/models/Qwen3.5-4B \
  --lora ~/planner/runs/v2/best --out ~/planner/runs/v2/merged
```

必须用这个脚本合并。它直接在 safetensors 层面把 LoRA 加回原权重，保留原有的参数名和 dtype。用 transformers 的 `merge_and_unload` + `save_pretrained` 保存的模型，vLLM 加载会失败。

### 6.4 部署、parity 与离线评估

```bash
# 终端 1（qwen35-serve，建议 tmux vllm）
vllm serve ~/planner/runs/v2/merged --served-model-name planner --port 8000 \
  --max-model-len 8192 --limit-mm-per-prompt '{"image": 8}' --gpu-memory-utilization 0.6

# 终端 2（qwen35-train）
python tools/planner/eval_planner.py parity --data ~/planner/sft_v2 --model ~/models/Qwen3.5-4B \
  --api-base http://localhost:8000/v1 --n 5
python tools/planner/eval_planner.py --root ~/dataset/Box_280 --split ~/planner/sft_v2/manifest.json \
  --prompt tools/planner/planner_prompt.yaml --api-base http://localhost:8000/v1 --out ~/planner/eval/v2
```

- parity 必须输出 `parity OK`，说明部署时的 prompt 和训练时完全一致，否则不要往下走。
- 评估在 24 条验证 episode 上按真实节奏回放，planner 用它自己的历史。v2 结果：

| 指标 | v2 |
|---|---|
| 准确率 | 0.848 |
| 切换延迟 | 中位数 1.88 s，最大 6.1 s |
| 漏切 / 早切 / 回退 | 15 / 69 / 0 |
| done | 22/24 条触发，最早在结束前 8.35 s；没有在最后一步之前触发 |
| 延迟 | p50 0.60 s，p95 0.71 s |

错误基本集中在步骤交界处（前后差一次查询），这类误差可以接受。

## 7. 部署与联调

### 7.1 启动服务（.20）

```bash
# planner：见 6.4 终端 1，端口 8000

# Pi05（xtrainer-pi05）：LoRA checkpoint 不合并，直接叠在基座上服务，端口 8001
python scripts/xtrainer/serve_policy.py \
  --checkpoint outputs/pi05_box_lora_3epoch/checkpoints/<step>/pretrained_model \
  --base-model models/pi05-base --host 0.0.0.0 --port 8001
curl http://127.0.0.1:8001/healthz
```

### 7.2 只测 planner：人工遥操作（118）

先确认 planner 判断得对，再接 Pi05。两个终端：

```bash
# 终端 1：只遥操作，不占相机（这个模式不能录制）
cd ~/Xtrainer/X-Trainer-Data-tui && conda activate xtrainer
python experiments/run_tui.py --no-cameras

# 终端 2：只开相机和 planner，不连机械臂和 Pi05
cd ~/X-Trainer-Pi05-Lerobot && conda activate xtrainer-pi05
python scripts/xtrainer/run_real_planner.py --planner-only --planner-log
```

RealSense 相机同一时间只能被一个程序打开，所以终端 1 必须加 `--no-cameras`。终端 2 输入 `g` 开始，按采集时的节奏折盒子，看 planner 每次的判断和切换。

### 7.3 真机全流程（118）

```bash
python scripts/xtrainer/run_real_planner.py --execute \
  --host 192.168.20.20 --port 8001 \
  --planner-api-base http://192.168.20.20:8000/v1 \
  --rotate-right-wrist --bin-gripper --planner-log
```

- `--rotate-right-wrist`：Box_280 训练的模型必须加，见 2.2。
- 交互命令：`g` 开始、`s` 停止、`r` 复位并开始新一轮、`p` 暂停或恢复 planner、`0`–`7` 人工指定子任务、`q` 退出。完整说明见 README 10.1。
- 一轮的结束方式：执行满 `--max-steps`（默认 4014 步，即训练集最长 episode 的长度）自动停止；planner 回答 done 时也会停。
- `--planner-log` 把每次查询的画面和回复存到 `outputs/xtrainer/planner_runs/<时间>/`，出问题时拿来复盘。

### 7.4 安全

- 终端不是急停，物理急停要随时在手边。
- 复位（`r`）过程中不能用 `s` 打断，需要时直接拍急停。
- 第一次上新 checkpoint 前清空工作区，先用 `--max-steps` 设一个小值试跑。

## 8. 已知限制与排查

| 现象 | 原因 / 处理 |
|---|---|
| planner 不会回退到前面的步骤 | 训练数据里没有回退。VLA 某一步失败时，用数字键人工指定子任务，再按 `p` 恢复 planner |
| 某几段 planner 一直慢一步或快一步 | 纸盒抬到俯视画面外，或压左右耳的动作太小看不清。只用俯视一路相机的固有限制 |
| done 提前几秒触发 | 离线评估中最早在结束前约 8 s。真机上如果提前停了，直接 `g` 继续 |
| `Unknown scheme for proxy URL` | 终端设了 socks 代理，见 1.4 |
| planner 报连接错误 | .20 的 vLLM 没起或显存不够；`curl http://192.168.20.20:8000/v1/models` 检查 |
| 相机打不开（busy） | 有别的程序占着相机，例如没加 `--no-cameras` 的采集程序 |
| Pi05 动作明显变快或变慢 | `--control-hz` 与数据 fps 不一致，两者都应是 21 |
| 右手画面方向不对，动作混乱 | 漏了或多加了 `--rotate-right-wrist`；用 `tools/capture_policy_cameras.py` 把实时画面和训练帧并排对比 |

## 9. 速查

| 内容 | 位置 |
|---|---|
| 最终数据集 | 118 `~/dataset/Box_280`；.107 `/Volume/datasets/Box_280`；.20 `~/dataset/Box_280`（只有 top） |
| Pi05 checkpoint | .107 `/Volume/outputs/pi05_box_lora_3epoch/checkpoints/`；部署用的拷到 .20 `outputs/pi05_box_lora_3epoch/checkpoints/` |
| planner | .20 `~/planner/sft_v2`、`~/planner/runs/v2/{best,merged}`、`~/planner/eval/v2` |
| tmux | 118：`0` 标注网站、`tunnel` 端口转发；.20：`vllm`、`eval`、`tb`；.107：`pi05_box_lora` |
| 端口 | 8765 标注网站；8000 planner（vLLM）；8001 Pi05 策略服务 |
