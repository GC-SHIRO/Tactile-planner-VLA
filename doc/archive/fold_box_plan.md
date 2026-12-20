# 折纸盒长任务方案

pi05 + 外部 VLM planner + 子任务 prompt 切换

## 0. 背景与目标

- **任务**：机器人折纸盒，单条 episode 约 1–3 分钟（平均约 80 秒）。步骤基本固定：两只耳朵（5/6）先后不固定，盖盖子（7/8）两种做法二选一。
- **数据**：LeRobot v3 格式，280 条 episode，480,794 帧（约 6.4 小时），视频编码为 h264。
  实际采集频率约 21 Hz（不是转换时默认的 30），数据集 fps 已改为 21；部署时 `--control-hz` 默认值也改为 21。
  ep225 的 right_wrist 视频少 1 帧，已删掉该 episode 最后一帧。详见 tools/subtask_annotator/README.md。
- **核心问题**：pi05 只有一个 flow-matching 动作头，没有记忆，也不会自己拆分子任务。折纸过程中很多中间状态长得很像，模型容易跳步、重复或卡住。
- **方案**：把整个任务切成固定的子任务序列。
  - pi05 用"子任务 prompt"训练，只负责执行当前这一步。
  - 外部微调过的 VLM（Qwen-VL 或 Gemma 3）作为 planner，判断当前该执行哪一步，并切换 prompt。
  - 两边共用**同一份子任务标注**，标注只需要做一次。

```
相机图像 ──► Planner (Qwen-VL / Gemma3, OpenAI 兼容 API，每 1–2 s 一次)
                │  输出：当前子任务文本（来自封闭清单）
                ▼
           engine.set_task(子任务)
                │
相机 + 状态 ──► pi05 (LoRA, 覆盖 VLM + action expert) + guided RTC ──► 机器人
```

---

## 1. 子任务清单（最先完成，所有后续工作都依赖它）

建一个 `subtasks.yaml`，作为子任务定义的唯一来源。标注网站、数据转换脚本、planner 的 `instructions` 和 `system_prompt` 都从这个文件读取。

```yaml
goal: fold the box
subtasks:
  - id: 0
    text: "fold the box. step: flatten the sheet"     # 写入数据集的 task 字符串
    end_state: "纸张完全展平，四角贴合桌面"              # 视觉上可辨认的结束状态
  - id: 1
    text: "fold the box. step: fold left flap"
    end_state: "..."
  # ...
```

约定：
- **每一步的长度**：一般 10–40 秒，总共 10–20 步。每一步的结束状态必须在画面上能清楚分辨出来。
- **文本格式**：全部小写，**不使用下划线**。原因是 [processor_pi05.py:83](../../src/lerobot/policies/pi05/processor_pi05.py#L83) 会把 `_` 替换成空格。
- **冻结时间**：清单定下来之后才开始标注。标注过程中如果要增删步骤，所有已标注的数据都要重新检查。
- **`end_state`**：同时用作标注规范和 planner 的 `system_prompt` 素材。

---

## 2. 数据标注网站（局域网，多人协作）

部署在存放数据的那台机器上，组员通过浏览器访问。实现和用法见 [tools/subtask_annotator/](../../tools/subtask_annotator/README.md)。

**原则：先复制一份数据集，网站直接就地修改这份副本。除数据集本身外不另存任何东西（没有数据库，也没有 segments 文件）。** 原始数据集不动，作为备份。

### 2.1 功能

- **Episode 列表**：显示每条 episode 的状态和当前占用人。
- **状态**：不单独存储，每次从数据集本身推出来（见 2.4）。
  - `未标注`：这条 episode 里还有帧是原始 task。
  - `编辑中`：有人持有内存锁。
  - `已完成`：所有帧都已是子任务 task。
  - 不设"已检查"状态，交叉检查靠组内人工约定。
- **占用锁**：只保存在服务进程的内存里，不落盘。进入编辑时加锁，锁带超时（例如 30 分钟无操作自动释放），避免有人关掉页面后数据一直被锁住。其他人可以看到"xxx 正在编辑"。服务重启后锁全部清空，这是可以接受的。
- **编辑页**：
  - 多路相机同步播放。
  - 可以拖动进度条，也可以逐帧前进或后退。
  - 在当前帧上"打边界"，然后从下拉框里给每一段选择子任务（只能从 `subtasks.yaml` 里选，不能自由输入）。
  - 时间轴上用色块显示已切分的段落。

### 2.2 视频定位

v3 格式会把多个 episode 拼进同一个 mp4 文件，所以网页不能直接按 episode 打开视频：
- 从 `meta/episodes/**/*.parquet` 读出每条 episode 的视频文件路径，以及 `from_timestamp` / `to_timestamp`。
- 播放器按这两个时间戳定位，只播放对应区间。
- 页面上显示的帧号是 **episode 内的帧号**，即 `round((t - from_timestamp) * fps)`。
- h264 编码的视频可以在浏览器里直接播放。

### 2.3 切分规则

- **连续覆盖，不留空隙**：每一帧必须属于且只属于一个子任务。
- **边界只用帧号记录**，不用时间戳。边界帧归属于下一段。
- **不剪静止帧**，这一轮不做。
- **顺序**：正常情况下按清单顺序递增。如果 episode 里有失败后重做的过程，如实标成回退即可，网页会提示但允许保存。

### 2.4 写入数据集（就地修改）

数据集本身就是唯一的存储：一条 episode 的切分结果就是它各帧的 `task_index`，网页打开时也是从这里读回边界。

**初始化（启动网站前做一次）**：
- 把 `subtasks.yaml` 里的子任务**追加**到 `meta/tasks.parquet`，排在原始 task 后面。比如原始 task 是 `task_index=0`，子任务依次是 `1..N`。
- 更新 `meta/info.json` 的 `total_tasks`。
- 这样标注过程中，原始 task 和子任务可以同时存在，数据集始终是能正常加载的状态。

**每次保存一条 episode**：
1. 校验：段落连续覆盖全部帧，子任务都在清单里。
2. 改 `data/**/*.parquet`：按 `episode_index` 和 `frame_index` 重写这条 episode 的 `task_index` 列。
3. 改 `meta/episodes/**/*.parquet`：把这条 episode 的 `tasks` 列表改成它实际用到的子任务文本。
4. 写文件时先写临时文件，再原子替换，防止写到一半中断把文件写坏。

**并发**：v3 的一个 parquet 文件里装着多条 episode，两个人同时保存可能写同一个文件。所以服务端所有写操作必须**串行化**（一把全局写锁），每次都"读最新文件 → 只改自己那条 episode → 写回"。

**全部完成后的收尾（一次性脚本）**：
- 确认已经没有帧还在用原始 task。
- 从 `meta/tasks.parquet` 里删掉原始 task，把子任务的 `task_index` 重新编号为 `0..N-1`，同步重写所有 data parquet 的 `task_index` 列，更新 `total_tasks`。
  - 不删也能训练，但 planner 的 `training_vocabulary`（[planner.py:283](../../src/lerobot/rollout/planner.py#L283)）会把 `tasks.parquet` 里的所有字符串都当成可用指令，原始 task 留着会混进去。
- 视频不受影响。`stats.json` 里 `task_index` 的统计量会过期，但训练只归一化 state/action，不用重算。
- 清掉 HF datasets 的缓存，用 `LeRobotDataset` 加载，随机抽帧检查 `item["task"]` 是否和标注一致（读取路径见 [dataset_reader.py:529](../../src/lerobot/datasets/dataset_reader.py#L529)）。

注意：仓库自带的 `modify_tasks`（[dataset_tools.py:1472](../../src/lerobot/datasets/dataset_tools.py#L1472)）只能按整条 episode 设置 task，**不能逐帧设置**，所以写入逻辑要自己实现。
---

## 3. （已合并到 2.4）

标注直接写入数据集副本，不再有单独的转换步骤。

---

## 4. pi05 训练（LoRA，覆盖 VLM 和 action expert）

### 4.1 为什么要覆盖 VLM

- 原来全程只有一个 prompt，VLM 没有理由去关注语言输入。换成按子任务切换 prompt 后，flow loss 会逼着 VLM 把"当前 prompt"和"该做的动作"对应起来。
- 默认的 PEFT 目标只包括 action expert 的 q/v 和几个投影层（见 [modeling_pi05.py:1606-1620](../../src/lerobot/policies/pi05/modeling_pi05.py#L1606-L1620)），**不包括 VLM**，所以必须手动指定 `target_modules`。
- 训练时的 prompt 由 [processor_pi05.py:88](../../src/lerobot/policies/pi05/processor_pi05.py#L88) 自动拼成 `Task: <子任务文本>, State: <离散化状态>;\nAction: `，不需要改代码。

### 4.2 建议参数

```bash
--policy.path=lerobot/pi05_base
--policy.dtype=bfloat16
--policy.gradient_checkpointing=true
--peft.method_type=LORA
--peft.r=64                 # 显存允许时可以提到 128
--peft.lora_alpha=64        # 等于 r 或 2r
--peft.target_modules='(.*\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)|.*\.gemma_expert\.model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)|model\.(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out))'
```

- **不要加进 LoRA 的**：视觉塔（SigLIP）先不加；`lm_head` 和 `embed_tokens` 是权重绑定的，不要加。
- **启动后先检查**：打印可训练参数名，确认 `language_model` 和 `gemma_expert` 的层都被选中，并且 `vision_tower` 没有被选中。
- **学习率**：LoRA 通常比全参训练用更高的学习率。建议从 `1e-4` 开始，再和 `2.5e-5` 对比，以实验结果为准。用 warmup 加 cosine decay。
- **步数**：先跑 3–5 万步，定期保存 checkpoint。
- **RTC**：推理时用 guided 模式，**训练时不需要任何配合**，`rtc_training_max_delay` 保持 0。
- **MEM 视觉记忆**：这一轮不开。

### 4.3 硬件

- **首选单卡 5090（32GB）**：按估算，bf16 权重约 7GB，加上 LoRA 和激活，开 gradient checkpointing 后够用。PyTorch 要用支持 CUDA 12.8 及以上的版本。
- **退路是多卡 3090 用 DDP**：LoRA 只同步 adapter 的梯度，通信量很小，没有 NVLink 也可以。
- 如果 batch 太小，用梯度累积来补。

### 4.4 训练中途必须做的检验：模型是否在听 prompt

取几帧画面，分别喂"正确的子任务 prompt"和"错误的子任务 prompt"，比较预测出的动作。
- 动作几乎没有差别，说明模型只靠视觉在出动作、忽略了 prompt，那么 planner 再准也没用。这时要先排查标注质量、LoRA 是否覆盖了 VLM、训练步数是否足够。
- 这个检验成本很低，每存一次 checkpoint 都可以跑一遍。

---

## 5. Planner（微调过的 Qwen-VL / Gemma 3）

### 5.1 用的是仓库自带的外部 planner

- 实现在 [rollout/planner.py](../../src/lerobot/rollout/planner.py) 的 `VlmPlanner`。
- 它通过 **OpenAI 兼容的 API** 调用 VLM。模型部署在哪台机器上不在本计划范围内，只要求能提供这个接口。
- 每一轮的输入：系统提示、请求文本（包括允许的指令清单）、最近 N 组"(观测图像，当时下发的指令，模型当时的判断)"，以及当前图像。
- 每一轮的输出是一个 JSON：`{"scene": ..., "previous_command": "completed|in progress|failed|none", "instruction": ...}`。
  - `previous_command == "in progress"` 时，指令保持不变，不发给 VLA。
  - `instruction` 不在清单里时直接报错。
  - `instruction == "done"` 表示整个任务完成。

### 5.2 建议值

| 参数 | 建议值 | 说明 |
|---|---|---|
| `--autosteer_interval_s` | **1–2** | 默认是 10。计时从"上一条回复被应用"开始，所以实际周期 = interval + planner 推理延迟 |
| `--planner.history` | **3–4** | 历史帧越多，推理越慢 |
| `--planner.camera_key` | 一路主相机 | 只发一路图像，降低延迟 |
| `--planner.instructions` | `subtasks.yaml` 里全部 `text` | 必须和训练数据里的 task 字符串**完全一致** |
| `--planner.system_prompt` | 自己写，包含每一步的 `end_state` | 内置规则是按抓放任务写的，不适合折纸 |
| `--planner.chat_template_kwargs` | `{"enable_thinking": false}` | Qwen3 系列关闭思考模式，否则延迟很高 |
| `--planner.temperature` | 0–0.2 | |
| `--planner.auto_serve` | false | 服务单独部署 |

**预期的端到端切换延迟（估算，需要实测）**：从上一步实际完成，到机器人按新指令动作，大约 3–5 秒。其中 planner 发现这一步完成需要 1 个周期（2–4 秒），VLA 用上新 prompt 需要 ≤0.7 秒加一次推理时间。

### 5.3 微调数据生成：必须和推理时的 prompt 格式完全一致

目标是让 planner"看到对应画面时，说出一致的语句"。做法是直接用已标注的数据集生成训练样本，**并且复用 `VlmPlanner.build_messages` 来拼消息**，保证训练和推理的格式没有任何偏差。

生成脚本 `make_planner_sft.py`：
1. 对每条 episode，按 `autosteer_interval_s` 的间隔采样查询时刻 `t_0, t_1, …`。可以加一点随机抖动，模拟推理延迟的波动。
2. 对每个查询时刻 `t_k`：
   - `L(t)` 表示 t 时刻的子任务标签。
   - **历史**：取前 `history` 个查询时刻的（图像，`L(t_j)`）。同时用标签生成对应的判断（assessment），填进 planner 的 `_assessments`，因为推理时这些判断也会出现在 prompt 里。
   - **目标输出**：
     - `instruction = L(t_k)`
     - `previous_command`：第一次查询为 `none`；`L(t_k) == L(t_{k-1})` 时为 `in progress`；否则为 `completed`。
     - `scene`：用固定模板，或者用子任务的 `end_state` 改写。
   - episode 末尾补一条样本，`instruction = "done"`。
3. 图像分辨率、相机选择、`system_prompt`、`instructions` 清单都要和部署时完全一样。
4. 按 episode 划分训练集和验证集，例如留出 10% 的 episode。**不要按帧随机划分**，否则相邻帧会同时出现在训练集和验证集里。

微调本身用常规的 VLM SFT 工具做（LoRA 即可），然后用 vLLM 起 OpenAI 兼容服务。

### 5.4 上真机前的离线评估

在留出的 episode 上模拟 autosteer 的循环，统计三项指标：
- 每次查询的子任务判断准确率。
- 切换延迟：相对真实边界，晚了几个查询周期。
- 误切换：在不该切换的地方切了，或者来回抖动。

---

## 6. VLA 切换：直接用现有机制，不改代码

- **引擎**：`--inference.type=rtc`，RTC 用 guided 模式（[configuration_rtc.py:70](../../src/lerobot/policies/rtc/configuration_rtc.py#L70)）。
- **建议值**：
  - `--inference.queue_threshold=30`（默认值）
  - `--inference.rtc.execution_horizon=10`（默认值）
  - `--fps` 和数据集保持一致
- **切换流程**：
  1. planner 应用新指令，调用 `set_task`，`task_version` 加 1（[rtc.py:308](../../src/lerobot/inference/rtc.py#L308)）。
  2. 队列剩余动作降到 `queue_threshold` 以下时，RTC 线程发起下一次请求，这时会读取最新的 prompt（[rtc.py:572-574](../../src/lerobot/inference/rtc.py#L572-L574)）。
  3. 用旧 prompt 算出、还没进队列的 chunk 会被丢弃（[rtc.py:644](../../src/lerobot/inference/rtc.py#L644)）。
  4. 新 chunk 替换队列，guided RTC 把它和旧 chunk 剩余的动作平滑衔接。在这之前，机器人一直在执行旧队列，**不会硬停**。
- **Position hold**：如果机器人开启了 position hold，切换瞬间恰好有旧推理在跑时，机器人会原地停住，等新 chunk 再动。折纸场景**不建议开**，从静止起步和训练数据里的动作分布不一致。
- **对数据的要求**：切换有 3–5 秒延迟，这段时间机器人还在执行上一步的 prompt。所以训练数据里，每一步完成后的一小段，模型的行为要是安全的（停住或者小幅调整），而不是把这一步重做一遍。标注边界时要注意这一点。
- **人工兜底**：交互模式（`--interactive=true`）下可以随时用 `/subtask <文本>` 手动接管，用 `/autosteer off` 关闭 planner（[rollout/interactive.py](../../src/lerobot/rollout/interactive.py)）。

---

## 7. 评估：以真机成功率为准，不看 loss

1. **pi05 是否在听 prompt**：见 4.4，每个 checkpoint 都跑。
2. **Planner 离线准确率**：见 5.4。
3. **真机分阶段测试**：
   - 先用 `/subtask` **手动**按顺序切换，单独测 pi05，统计每个子任务的成功率。
   - 再开 `/autosteer`，测整套系统。
   - 两组结果对比，就能区分失败是出在执行（pi05）还是判断（planner）。
4. **补数据**：针对失败最多的那一步，补采 30–50 条数据。新数据用同一个标注网站标完，再走同一套转换和训练流程。

---

## 8. 执行顺序

| # | 事项 | 依赖 | 产出 |
|---|---|---|---|
| 1 | 定子任务清单和标注规范 | — | `subtasks.yaml` |
| 2 | 复制数据集，初始化子任务，搭标注网站 | 1 | 数据集副本 + 局域网网页 |
| 3 | 先每人标 2–3 条，对齐边界标准 | 2 | 修订后的标注规范 |
| 4 | 全量标注和交叉检查（直接写入副本） | 3 | 已标注的数据集副本 |
| 5 | 收尾：删除原始 task、重新编号、验证 | 4 | 新数据集 |
| 6 | pi05 LoRA 训练，跑 prompt 遵循检验 | 5 | pi05 checkpoint |
| 7 | 生成 planner 微调数据，微调，离线评估 | 4 | planner 模型和服务 |
| 8 | 真机测试：先手动切换，再 autosteer | 6, 7 | 分阶段成功率 |
| 9 | 针对薄弱步骤补数据，迭代 | 8 | — |

第 6 步和第 7 步互不依赖，可以并行。

---

## 9. 已知风险

- **pi05 不听 prompt**：靠 4.4 的检验尽早发现。
- **Planner 和 pi05 对"当前画面"的理解不一致**：两者用同一份标注训练，可以缓解，但不能完全消除。靠 7.3 的手动和自动对比来定位问题。
- **切换延迟带来的"重做"行为**：见第 6 节"对数据的要求"。
- **标注一致性**：多人标注时边界容易漂移，靠第 3 步的对齐和交叉检查来控制。
- **本文中的显存和延迟数字都是估算**，以实测为准。
