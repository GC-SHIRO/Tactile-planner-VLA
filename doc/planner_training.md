# Planner VLM 训练手册（Qwen3.5-4B，wty@192.168.20.20）

方案背景见 [fold_box_plan.md](fold_box_plan.md) 第 5 节。
标 **【我】** 的步骤是写脚本，由 Claude 完成；其余步骤你自己在 20 上操作。

## 0. 已确认的环境（2026-12-07，只读检查）

| 项目 | 情况 |
|---|---|
| 机器 | kira-ltg，RTX 5090 32GB（驱动 595，支持 CUDA 13），32 核，125GB 内存，`/home` 剩余 1.1T |
| conda | `~/miniconda3`（不在 PATH 里，要先 `source ~/miniconda3/bin/activate`） |
| 现有环境 | `lingbotvla`、`vllm-qwen`（这个环境里没有 torch，不能用）。**两个都不动**，新建环境 |
| 网络 | 可以直连 huggingface.co 和 pypi.org，不需要镜像 |
| 模型 | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)：`image-text-to-text`，结构是 `Qwen3_5ForConditionalGeneration`，能直接输入图像。权重 9.3GB。语言模型 32 层，其中 24 层是线性注意力（Gated DeltaNet），8 层是普通注意力。视觉编码器的 patch 是 16，2×2 合并，所以 640×480 的图大约对应 300 个 token |
| 版本要求 | transformers ≥5.5 已支持 `qwen3_5`；vLLM 最新版（0.34）支持，但要求 torch 2.14，和仓库要求的 torch <2.12 冲突，所以**训练和部署分成两个环境** |
| 数据 | 20 上只有 `Straw_100`，**Box_280 需要从 118 拷过来**。top 相机的视频 5.9G，三路相机一共 23G |
| 默认思考模式 | Qwen3.5 默认会先输出一段思考。训练和部署都要关掉：`enable_thinking: false` |

## 1. 已定的参数（训练和部署必须一致，定了不改）

| 参数 | 值 |
|---|---|
| 相机 | 只用 top：`observation.images.top`，640×480，原图直接输入，不缩放 |
| `--autosteer_interval_s` | 1.5 |
| `--planner.history` | 3 |
| autosteer goal | `fold the box`（subtasks.yaml 里的 `goal`） |
| `--planner.instructions` | subtasks.yaml 里 id 0–7 的 `text`。**不包括 8**：数据里没有出现过，放进清单只会多一个错误选项 |
| `--planner.system_prompt` | 写在 `tools/planner/planner_prompt.yaml`【我】，包含每一步的 `end_state` |
| 推理参数 | `chat_template_kwargs={"enable_thinking": false}`，`temperature=0` |

5/6 的顺序是固定的（先压右耳再压左耳），7/8 只有 7，所以 planner 学到的就是 0→7 这一条顺序。

## 2. 目录约定（20 上）

```
~/X-Trainer-Pi05-Lerobot          仓库。20 上现在还没有，第 4 步由我传 git bundle 过去后 clone 出来
~/dataset/Box_280                 只放 meta/、data/、videos/observation.images.top/
~/models/Qwen3.5-4B               原始模型
~/planner/sft_v1/                 生成的训练数据：frames/、train.jsonl、val.jsonl、manifest.json
~/planner/runs/v1/                LoRA checkpoint；merged/ 是合并后用来部署的完整模型
~/planner/eval/                   离线评估结果
```

## 3. 建环境

先激活 conda：

```bash
source ~/miniconda3/bin/activate
```

### 3a. 训练环境 `qwen35-train`

用途：生成数据（要用仓库里 `VlmPlanner` 的代码拼 prompt）、LoRA 训练、合并 LoRA、离线评估的客户端。

**20 上目前没有这个仓库**，要等第 4 步我把 bundle 传过去、clone 出来以后才能装。先做 3b 和第 4 步里的数据、模型。

```bash
conda create -n qwen35-train python=3.12 -y
conda activate qwen35-train
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
cd ~/X-Trainer-Pi05-Lerobot
pip install -e ".[annotations,training,peft-dep]"        # transformers 5.5.x、peft、accelerate、openai、av
pip install "fla-core[cuda]==0.6.1"                       # 线性注意力层的 triton kernel，不装会退回很慢的纯 torch 实现
pip install tensorboard                                   # 训练曲线；不装也能训练，只是不写 TensorBoard
```

`fla-core[cuda]` 要用这个包，**不要装 `flash-linear-attention`**：后者要求 transformers ≥5.6.2，和仓库要求的版本冲突。

检查：

```bash
python -c "import torch;print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability())"
python -c "import transformers,peft,fla;from transformers import Qwen3_5ForConditionalGeneration;print(transformers.__version__, peft.__version__)"
python -c "from lerobot.rollout.planner import VlmPlanner;print('planner ok')"
```

### 3b. 部署环境 `qwen35-serve`

用途：只跑 vLLM。

```bash
conda create -n qwen35-serve python=3.12 -y
conda activate qwen35-serve
pip install vllm                    # 会自动装它需要的 torch 2.14（cu130）
python -c "import vllm, torch; print(vllm.__version__, torch.__version__, torch.cuda.is_available())"
```

## 4. 同步仓库、拷数据、下载模型

**仓库**【我】：

- 把脚本写好、提交后，打一个 git bundle 传到 20。
- 第一次在 20 上：`git clone <bundle> ~/X-Trainer-Pi05-Lerobot`。
- 之后每次更新：`git pull <bundle> main`。
- `subtasks.yaml` 目前只在 118 上，我会一起提交进仓库，以后它是唯一的来源。

**数据**：在 20 上执行，从 118 拉。需要能 ssh 到 118，没配免密的话中间会提示输入密码。

```bash
mkdir -p ~/dataset/Box_280/videos
rsync -a --info=progress2 dobot@192.168.20.118:dataset/Box_280/meta dobot@192.168.20.118:dataset/Box_280/data ~/dataset/Box_280/
rsync -a --info=progress2 dobot@192.168.20.118:dataset/Box_280/videos/observation.images.top ~/dataset/Box_280/videos/
du -sh ~/dataset/Box_280/*          # videos 约 5.9G
```

只拷了 top 一路，所以这份数据**不能用 `LeRobotDataset` 加载**：`info.json` 里还列着另外两路相机。planner 的脚本直接读 parquet 和 mp4，不受影响。

**模型**：

```bash
conda activate qwen35-train
hf download Qwen/Qwen3.5-4B --local-dir ~/models/Qwen3.5-4B
ls ~/models/Qwen3.5-4B              # 应该有 2 个 safetensors、chat_template.jinja、preprocessor_config.json
```

## 5. 原始模型冒烟测试（顺便作为对照组）

先确认 vLLM 能加载 Qwen3.5、关闭思考模式后能直接输出 JSON。

```bash
conda activate qwen35-serve
vllm serve ~/models/Qwen3.5-4B --served-model-name planner --port 8000 \
    --max-model-len 8192 --limit-mm-per-prompt '{"image": 8}' --gpu-memory-utilization 0.6
```

另开一个终端：

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "planner", "temperature": 0,
  "chat_template_kwargs": {"enable_thinking": false},
  "messages": [{"role": "user", "content": "Reply as JSON: {\"answer\": \"<one word>\"}. What color is the sky?"}]
}' | python -m json.tool
```

预期 `content` 里直接就是 JSON，没有 `<think>`。

不要加 `--reasoning-parser`：关了思考模式之后，有些版本会把整段输出当成"思考"，导致 `content` 为空。

测完 Ctrl-C 关掉，把显存留给训练。

## 6. 生成训练数据【我写 `tools/planner/make_planner_sft.py`】

你执行：

```bash
conda activate qwen35-train
cd ~/X-Trainer-Pi05-Lerobot
# 先看一眼 system prompt、指令清单（不需要 GPU）
python tools/planner/planner_common.py
# 小试 2 条 episode，检查生成的样本
python tools/planner/make_planner_sft.py --root ~/dataset/Box_280 --out /tmp/sft_test --episodes 0 1
# 全量（约 3 万张 PNG，十几 G，CPU 解码）
python tools/planner/make_planner_sft.py --root ~/dataset/Box_280 --out ~/planner/sft_v1
```

`planner_prompt.yaml` 是 planner 所有参数的唯一来源（相机、history、间隔、指令清单、system prompt、robot_type），
训练数据、评估、部署都从它读。改了它就要重新生成数据、重新训练。

脚本会做这些事：

1. **划分**：按 episode 划分，固定随机种子，约 220 条训练、24 条验证。名单写进 `manifest.json`。
2. **采样查询时刻**：
   - 每条 episode 从一个随机起点开始，每隔 `1.5 + U(0.3, 1.0)` 秒取一个查询时刻。后面的随机量模拟推理延迟和"等机器人动起来"的时间。
   - 训练集每条 episode 采 3 遍，每遍起点不同，相当于数据增强。
   - 验证集只采 1 遍。
3. **拼 prompt**：每个查询时刻直接调用仓库里的 `VlmPlanner.build_messages`，和部署时是同一段代码。
   - 历史是前 3 个查询时刻的（top 图像，当时的标签）。
   - "Current instruction" 是上一个查询时刻的标签。第一次查询时它等于 goal，代码会自动显示成 "No planner subtask has been issued yet"。
   - 历史里每一步"当时的判断"按下面的模板填，因为部署时这里出现的是模型自己的输出。
4. **目标输出**（单行 JSON，中文不转义）：

   | 情况 | `previous_command` | `instruction` | `scene` 模板 |
   |---|---|---|---|
   | 第一次查询 | `none` | 当前标签 | "任务开始，还没有执行任何步骤" |
   | 标签和上一次相同 | `in progress` | 当前标签 | "当前步骤尚未完成，还没有达到：<当前步骤的 end_state>" |
   | 标签变了 | `completed` | 当前标签 | "上一步已完成：<上一步的 end_state>" |
   | episode 最后一帧 | `completed` | `done` | "最后一步已完成：<end_state>，所有步骤都已完成" |

   - `scene` 写得短一些，可以降低延迟。
   - 标签变化可能跨过不止一步（查询间隔内有一个很短的子任务）。这种情况仍然是 `completed`，`instruction` 用当前标签，同时在统计里单独记数。
5. **图像**：用到的帧解码成 PNG，存到 `frames/`，每帧只存一份。部署时也是把原始帧编码成 PNG 发给模型。
6. **输出**：
   - `train.jsonl` / `val.jsonl`：每行是 messages（图像字段是文件路径）和目标 JSON。
   - 统计信息：样本数、各类 `previous_command` 的比例、平均 token 数。

预估样本量：总时长约 2 万秒，平均每 2 秒一个查询。训练集采 3 遍约 2.7 万条，验证集约 1000 条。每条 4 张图，约 2.5k token。

## 7. LoRA 训练【我写 `tools/planner/train_planner_lora.py`】

```bash
conda activate qwen35-train
cd ~/X-Trainer-Pi05-Lerobot
# 先小试：确认显存、速度、loss 在下降
python tools/planner/train_planner_lora.py --model ~/models/Qwen3.5-4B --data ~/planner/sft_v1 \
    --out ~/planner/runs/smoke --max-steps 50
# 正式跑（建议放在 tmux 里）
python tools/planner/train_planner_lora.py --model ~/models/Qwen3.5-4B --data ~/planner/sft_v1 \
    --out ~/planner/runs/v1
```

| 设置 | 值 |
|---|---|
| 训练哪些参数 | 视觉编码器冻结。语言模型的全部线性层加 LoRA，包括线性注意力层的投影 |
| LoRA | r=32，alpha=64，dropout=0.05 |
| 精度和显存 | bf16，打开 gradient checkpointing |
| batch | 1 × 梯度累积 16 |
| 学习率 | 1e-4，cosine，3% warmup |
| epoch | 2 |
| max_len | 4096 |
| 输入格式 | 用模型自带的 `chat_template.jinja` 渲染，`add_generation_prompt=True, enable_thinking=False`，后面接目标 JSON 和 `<|im_end|>`。和 vLLM 推理时的 prompt 逐 token 一致 |
| loss | 只在目标 JSON 上计算 |
| `in progress` 的比例 | 大约占 80%。`completed` / `done` / `none` 样本过采样 2 倍 |
| 保存和验证 | 每 500 步在验证集上算一次 loss，并做一次贪心解码，统计 `instruction` 和 `previous_command` 的准确率。保留最好的 2 个 checkpoint |

耗时先看小试的速度再估，预计几个小时。

### TensorBoard

训练脚本把曲线写到 `<out>/tb`（加 `--no-tb` 关闭），同时照旧写 `<out>/metrics.jsonl`。另开一个 tmux 窗口：

```bash
conda activate qwen35-train
tensorboard --logdir ~/planner/runs --bind_all --port 6006
```

浏览器打开 `http://192.168.20.20:6006`。`--logdir` 指向 `runs/`，smoke 和 v1 会作为两条曲线并排显示。

| 标签 | 内容 |
|---|---|
| `train/loss`、`train/lr`、`train/grad_norm` | 每 10 步一个点（`--log-every`）。grad_norm 是裁剪前的值 |
| `train/tok_per_s`、`train/mem_gb`、`train/eta_min` | 速度、峰值显存、预计剩余分钟 |
| `eval/val_loss`、`eval/instruction_acc`、`eval/previous_command_acc`、`eval/bad_json` | 每次验证一个点 |
| `eval_in_progress/*`、`eval_completed/*`、`eval_done/*`、`eval_none/*` | 按样本类型拆开的准确率，重点看 `completed` 和 `done` |
| TEXT 页：`eval/examples`、`run_config` | 每次验证的 3 条模型输出和目标对照；本次训练的全部参数 |

训练完合并 LoRA，生成用来部署的完整模型：

```bash
python tools/planner/train_planner_lora.py merge --model ~/models/Qwen3.5-4B \
    --lora ~/planner/runs/v1/best --out ~/planner/runs/v1/merged
```

合并时会把 processor、`chat_template.jinja` 一起复制过去。

### 抽样对照图（`tools/planner/compare_samples.py`）

随机抽几条样本，把模型回答和期望回答画在一张图里。原始模型（不训练）总会参与对比，`--lora 名字=目录` 可以再加一个或多个训练好的 adapter。不需要 vLLM，直接用 transformers 加载，显存约 10G，所以要等训练停下来再跑。

```bash
# 原始模型 vs 期望，验证集随机 10 条
python tools/planner/compare_samples.py --model ~/models/Qwen3.5-4B --data ~/planner/sft_v1 \
    --out ~/planner/compare/base
# 原始模型 vs smoke adapter，每种 kind 都抽到
python tools/planner/compare_samples.py --model ~/models/Qwen3.5-4B --data ~/planner/sft_v1 \
    --lora smoke=~/planner/runs/smoke/best --balanced --out ~/planner/compare/smoke
```

输出 `compare.png`（每条样本一行：当前帧和历史帧缩略图，期望回答，各模型回答，`previous_command` 和 `instruction` 对的标绿、错的标红）和 `results.json`（原始回答文本）。`--seed` 换一批样本，`--ids` 指定样本，`--device cpu` 可以在 GPU 被占时用 CPU 跑（很慢）。

## 8. 离线评估【我写 `tools/planner/eval_planner.py`】

```bash
# 终端 1：部署合并后的模型
conda activate qwen35-serve
vllm serve ~/planner/runs/v1/merged --served-model-name planner --port 8000 \
    --max-model-len 8192 --limit-mm-per-prompt '{"image": 8}' --gpu-memory-utilization 0.6

# 终端 2：在 24 条验证 episode 上回放
conda activate qwen35-train
python tools/planner/eval_planner.py --root ~/dataset/Box_280 --split ~/planner/sft_v1/manifest.json \
    --prompt tools/planner/planner_prompt.yaml --api-base http://localhost:8000/v1 --out ~/planner/eval/v1
```

**先做一次 prompt 一致性检查**（vLLM 起着的时候），确认本地渲染的 token 数和 vLLM 的 `prompt_tokens` 完全相等：

```bash
python tools/planner/eval_planner.py parity --data ~/planner/sft_v1 --model ~/models/Qwen3.5-4B \
    --api-base http://localhost:8000/v1 --n 5
```

输出 `parity OK` 才说明训练时看到的 prompt 和部署时完全一样；不一致就不要往下走，先找我。

评估方法：

- 直接实例化部署时用的 `VlmPlanner`，走同一套 OpenAI 客户端。
- 按录制视频的时间轴，每 1.5 秒加上实测延迟查询一次。
- 历史里放的是模型自己之前的输出，不是标签，和真机运行时一样。
- 视频本身是录好的，机器人不会因为 planner 慢了而停下来等。所以切换延迟这一项是偏保守的估计。

输出指标：

- 每次查询的 `instruction` 准确率，以及各子任务的混淆矩阵。
- 切换延迟：相对真实边界，晚了几个查询周期。
- 误切换和来回抖动的次数；提前跳步的次数。
- `done` 的时机：是否过早。
- 单次推理延迟：p50 / p95，目标 < 1 秒。
- 每条 episode 一个时间轴图：标签和预测上下对比。

**对照组**：把第 5 步的原始模型也跑一遍，用 `--out ~/planner/eval/base`。

## 9. 部署联调（等 VLA 训练好以后）

**注意：现在的 `scripts/xtrainer/run_real.py` 是 WebSocket 客户端，没有接 planner。**
`--autosteer_interval_s`、`--planner.*` 是 lerobot rollout 的参数。真机接 planner 需要另外做一次集成（到时候再定方案），
要求只有一条：prompt 里的 `Robot:` 是 `xtrainer`，每次观测按 `observation.images.top`、`observation.images.gelsight` 的顺序给图，和 `planner_prompt.yaml` 一致。`python tools/planner/planner_common.py` 会打印出完整的部署参数。


- 20 上用 vLLM 部署 `~/planner/runs/v1/merged`，参数同第 8 步。
- 真机 `run_real` 加上下面的参数（system_prompt 和 instructions 从 `planner_prompt.yaml` 读）：
  - `--autosteer_interval_s=1.5`
  - `--planner.api_base=http://192.168.20.20:8000/v1`
  - `--planner.model_id=planner`
  - `--planner.auto_serve=false`
  - `--planner.history=3`
  - `--planner.camera_keys=["observation.images.top", "observation.images.gelsight"]`
  - `--planner.temperature=0`
  - `--planner.chat_template_kwargs='{"enable_thinking": false}'`
  - `--planner.log_path=...`
- 第一次联调必须核对两点：
  - 运行时每次观测先放 `observation.images.top`，再放 `observation.images.gelsight`。左手腕部图像不发给 planner。
  - 两张图都是 HWC uint8。顶视是 640×480，GelSight 是 320×240。

  这两点决定 prompt 里的 "Camera: …" 那一行，以及模型看到的图，和训练时是否一致。

## 10. 已知风险

- **只有一种顺序**：数据里的顺序永远是 0→7，模型可能主要靠"上一步是什么"来推断下一步，而不是看图。验证时重点看两项：
  - 切换是不是总在同一个延迟上，和画面无关；
  - 机器人失败、需要重试时，planner 会不会继续往下跳。
- **没有失败样本**：`failed` 从来没出现过，所以真机上一步没做成时，planner 大概率会说 `in progress` 一直等下去。如果需要处理失败，以后用真机日志补数据。
- **画质不完全一样**：训练用的是 h264 解码出来的帧，部署用的是相机原始帧，画质略有差别。一般影响不大。如果离线效果好、真机效果差，先查这一点。
- **`done` 的边界**：子任务 7 的标签一直持续到 episode 结束，只有最后一帧标成 `done`。如果真机上 `done` 出得太晚或者一直不出，把最后约 1 秒的查询都标成 `done`，再训一次。
