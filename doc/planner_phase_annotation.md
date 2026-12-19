# Planner 阶段标注：数据契约、Astra 提示词、人工审阅

状态：契约 v1 已确定（2026-12-18），工具尚未实现。

## 0. 目的和分工

给 planner 的训练数据标注"夹爪阶段"。一条演示按时间切成若干连续的段，每段属于四个阶段之一：

| key | 名称 | 夹爪 | 含义 |
|---|---|---|---|
| `grasp_incomplete` | 抓握中-未完成 | 闭合 | 夹爪正在抓握，这次抓握要完成的动作还没完成 |
| `grasp_complete` | 抓握中-已完成 | 闭合 | 夹爪正在抓握，这次抓握的动作已经完成，还没松开 |
| `release_continue` | 已释放-继续 | 张开 | 夹爪松开，根据历史可判断整体任务还没完成，要继续 |
| `release_end` | 已释放-结束 | 张开 | 夹爪松开，根据历史可判断整体任务已经完成，结束 |

段数不固定，顺序不固定，同一阶段可以出现多次。

分工：

1. 工具从数据集导出每条 episode 的**输入包**（拼图和夹爪区间）。
2. **Astra 标注**：读第 5 节的提示词和输入包，输出一份 JSON。
3. 工具导入 JSON 并校验，失败的用修复提示词让 Astra 重出。
4. **人工审阅**：在网页里逐条核对、微调边界，然后批准或驳回。
5. 只有批准过的 episode 会转换成 planner 训练样本。

标注不修改数据集：`task_index` 留给 Pi05 训练，阶段标注另存成文件，数据集只读。

## 1. 阶段定义：`tools/phase_annotator/phases.yaml`

这是阶段定义的唯一来源。标注网页、Astra 提示词、训练数据转换、planner 系统提示都从这里读。

```yaml
schema: planner_phase/v1

# 任务描述，会填进 Astra 提示词和 planner 系统提示。按实际任务改写。
goal: "<Pi05 的任务文本，例如 pick up the cup>"
step_done_criteria: "<一次抓握算完成时画面上能看到什么，例如 杯子被夹稳并离开桌面>"
task_done_criteria: "<整体任务完成时画面上能看到什么，例如 杯子放到目标位置，夹爪离开杯子>"

# 夹爪开合由关节数据判定。方向和阈值必须先在数据上核实（第 7 节第 1 步），不能猜。
gripper:
  state_index: 6          # observation.state 第 7 维，范围 [0, 1]
  closed_when: above      # above：值大于阈值算闭合；below：小于阈值算闭合
  threshold: 0.5
  hysteresis: 0.05        # 防止阈值附近来回跳
  min_duration_s: 0.3     # 短于这个时长的开合区间并入相邻区间

phases:
  - id: 0
    key: grasp_incomplete
    name: 抓握中-未完成
    gripper: closed
    thought: "夹爪正在抓握，当前动作还没有完成，继续执行"
    previous_command: in progress
    instruction: keep
  - id: 1
    key: grasp_complete
    name: 抓握中-已完成
    gripper: closed
    thought: "夹爪正在抓握，当前动作已经完成，接下来松开夹爪"
    previous_command: in progress
    instruction: keep
  - id: 2
    key: release_continue
    name: 已释放-继续
    gripper: open
    thought: "夹爪已松开，结合历史任务还没有完成，继续执行"
    previous_command: in progress
    instruction: keep
  - id: 3
    key: release_end
    name: 已释放-结束
    gripper: open
    thought: "夹爪已松开，结合历史任务已经全部完成，结束"
    previous_command: completed
    instruction: done
```

规则：

- **`id`、`key` 开始标注后不能改。** 只能在末尾追加阶段。
- **`thought` 就是预先定义的思维结果。** 它原样作为训练目标里的 `scene` 字段，四条必须互不相同。这样评估时按字符串完全一致就能算出每个阶段的准确率。
- **`instruction` 的取值：**
  - `keep`：当前的 Pi05 任务文本，也就是这条 episode 的 task；
  - `done`：结束；
  - 也可以写一条 Pi05 训练过的 task 文本。
- **`previous_command` 取值是 `none` / `in progress` / `completed` / `failed` 之一。**
  - planner 判断的"上一条命令"是整个任务，任务没结束就是 `in progress`。
  - 这和 `VlmPlanner.parse_reply` "in progress 时保持当前指令" 的逻辑一致，`src/lerobot/rollout/planner.py` 不用改。
- **运行时只有 `release_end` 会让机器人停下。** 其余三类都是继续当前任务，它们的区别只体现在 `thought` 里。
- **改动 `phases.yaml` 的影响：** 改了 `thought`、`previous_command` 或 `instruction`，要重新生成训练数据、重新训练。改了 `goal` 或两条 criteria，已经出的 Astra 标注要重新审阅。

## 2. 标注文件契约

每条 episode 一个文件，原子写入（先写 `.tmp` 再替换）。目录结构：

```
<labels-dir>/
  phases.yaml                    导入时复制一份，和标注放在一起
  astra_raw/episode_000012.json  Astra 的原始输出，导入后不再改，用来统计 Astra 的准确率
  labels/episode_000012.json     当前标注：导入时由原始输出生成，审阅时修改
```

`labels/episode_000012.json`：

```json
{
  "schema": "planner_phase/v1",
  "dataset": {"name": "cup_top_1216_21hz", "fps": 21, "episode": 12, "length": 586},
  "phases_sha256": "…",
  "segments": [
    {"start": 0,   "end": 60,  "phase": "release_continue", "confidence": 0.95, "evidence": "开始时夹爪张开，还没接触物体"},
    {"start": 60,  "end": 200, "phase": "grasp_incomplete", "confidence": 0.9,  "evidence": "夹爪闭合，杯子还在桌面"},
    {"start": 200, "end": 260, "phase": "grasp_complete",   "confidence": 0.7,  "evidence": "第 203 帧杯子离开桌面"},
    {"start": 260, "end": 470, "phase": "release_continue", "confidence": 0.8,  "evidence": "松开后杯子没到目标位置"},
    {"start": 470, "end": 586, "phase": "release_end",      "confidence": 0.9,  "evidence": "杯子在目标位置，夹爪离开"}
  ],
  "excluded": false,
  "exclude_reason": "",
  "origin": {"source": "astra", "model": "<Astra 的模型名或版本>", "prompt_version": "phase_prompt/v1",
             "created_at": "2026-12-18T10:00:00+08:00"},
  "review": {"status": "pending", "reviewer": "", "reviewed_at": "", "comment": ""}
}
```

字段说明：

- **`segments`**：
  - 每段是左闭右开的帧区间 `[start, end)`，帧号从 0 开始；
  - 各段首尾相接，盖满 `[0, length)`；
  - `confidence`、`evidence` 是 Astra 给的，审阅时可以保留或删掉，训练用不到；
  - 人工改过的段，网页会把它的 `confidence` 清空，并写上 `"edited": true`。
- **`review.status`** 有三种：`pending`（待审）、`approved`（批准）、`rejected`（驳回，需要重标）。只有 `approved` 且 `excluded: false` 的 episode 才进入训练数据。
- **`excluded`**：这条演示本身有问题时设为 true，比如任务失败或画面异常。Astra 只能建议排除，最终由人决定。

## 3. 校验规则

**硬性规则：不满足就拒绝导入或保存。**

- 第一段从 0 开始，最后一段在 `length` 结束，相邻两段首尾相接，每段至少 1 帧。
- `phase` 必须是 `phases.yaml` 里的 key。
- `phases_sha256` 必须与当前的 `phases.yaml` 一致。
- 相邻两段阶段相同时，自动合并，不报错。

**软性规则：只提示，网页上标黄，`verify` 会列出来。**

- 某段短于 0.5 秒。
- 夹爪不一致：`grasp_*` 段里超过 30% 的帧夹爪张开，或 `release_*` 段里超过 30% 的帧夹爪闭合。
- `release_end` 之后还有别的段。
- 整条 episode 没有 `release_end`，这样它不会产生 done 样本。
- Astra 给的 `confidence` 低于 0.6。

## 4. 转换契约：标注变成 planner 训练样本

转换脚本是 `tools/planner/make_planner_phase_sft.py`，提示词配置是 `tools/planner/planner_phase_prompt.yaml`。

输出格式和 `make_planner_sft.py` 相同（`frames/`、`train.jsonl`、`val.jsonl`、`manifest.json`），`train_planner_lora.py`、`compare_samples.py` 可以直接读。

- **查询时刻**：沿用现有采样，每隔 `interval_s` 加 `latency_s` 范围内的随机延迟查一次。图像按 `camera_keys` 的顺序：先 top，后 gelsight，并带上最近 `history` 次历史。
- **目标输出**：每个查询看它所在的帧落在哪一段，得到阶段 p：

  ```json
  {"scene": "<p.thought>", "previous_command": "<p.previous_command>", "instruction": "<任务文本或 done>"}
  ```

- **第一次查询**：`previous_command` 一律是 `none`，`scene` 仍用该段的 `thought`。
- **历史**：每次过去的查询包含两样东西：当时发出的命令（任务文本），以及当时的判断（目标里的 `scene` 和 `previous_command`）。
- **边界附近的查询**：落在段边界 ±`--boundary-guard-s`（默认 0.25 秒）以内的丢掉，因为这里的标注本身就有误差。
- **done 样本**：落在 `release_end` 段里的帧，每遍额外采 `--done-samples` 个 done 样本，历史和最后一次普通查询相同。
- **第一个 done 之后的时间线丢掉**，因为部署时到这里已经停下了。丢掉的段数记在 `manifest.json` 的统计里。
- **样本字段**：原有的 `kind` 字段含义不变（`none` / `in progress` / `done`），另外新增 `phase` 字段，取值是阶段的 key。
- **前提**：每条 episode 只有一种 Pi05 task 文本，`keep` 就取这一条。遇到一条 episode 里有多种 task 的数据集，脚本直接报错退出。
- **planner 系统提示**：列出 `goal`、两条完成标准和四个阶段，并要求 `scene` 必须原样取其中一条 `thought`。

## 5. Astra 标注

### 5.1 输入包

每条 episode 一个目录，用 `phase_annotator.py export-inputs` 生成：

```
astra_inputs/episode_000012/
  request.json        渲染好的系统提示、单条提示，以及图像文件按顺序的列表
  sheet_00.png        拼图
  sheet_01.png
  …
```

**拼图怎么做：**
- 每隔 `--step` 帧取一帧，默认 7 帧，在 21 Hz 下约每秒 3 帧。最后一帧总会取到。
- 每格左边是 top 图，右边是 gelsight 图。左上角印着帧号和夹爪值，比如 `f=203 g=0.82 闭`。
- 每张拼图 4×4 格，按时间从左到右、从上到下排列。

**夹爪区间怎么算：** 按 `phases.yaml` 的 `gripper` 设置，从 `observation.state` 计算，精确到帧，以文字形式写进单条提示。这是关节数据，比看图准。

### 5.2 系统提示词（`prompt_version: phase_prompt/v1`）

```text
你是机器人演示视频的阶段标注员。

【机器人】一只机械臂，末端是二指夹爪，夹爪内侧装有 GelSight 触觉传感器。每张拼图的每一格，左边是工作区俯视图（top），右边是 GelSight 触觉图：夹爪夹到东西时，触觉图上会出现明显的接触纹理或形变；没夹东西时基本是均匀的底色。

【任务】把一条演示按时间切成连续的段，每段标成下面四个阶段之一：
- grasp_incomplete（抓握中-未完成）：夹爪闭合，这次抓握要完成的动作还没完成。
- grasp_complete（抓握中-已完成）：夹爪闭合，这次抓握要完成的动作已经完成（单步完成标准见用户消息），但夹爪还没松开。
- release_continue（已释放-继续）：夹爪张开，根据到目前为止发生的事情，整体任务还没完成，机器人还要继续。
- release_end（已释放-结束）：夹爪张开，根据到目前为止发生的事情，整体任务已经完成（整体完成标准见用户消息），之后不再有新的动作。

【规则】
1. 夹爪是开是合，以用户消息里给出的"夹爪区间"为准，不要只凭画面判断。闭合区间里只能标 grasp_*，张开区间里只能标 release_*。区间边界的帧号要原样使用。
2. 一个闭合区间可以整段是 grasp_incomplete，也可以切成 grasp_incomplete → grasp_complete。切点是单步完成标准第一次在画面上清楚可见的那一帧。如果之后画面显示物体滑脱、需要重新调整，可以再切回 grasp_incomplete，并在 evidence 里说明。
3. 一个张开区间通常整段是同一个阶段：
   - 后面还有闭合区间的张开区间，一律是 release_continue，包括演示开头还没抓东西的那一段。
   - 最后一个张开区间：如果整体完成标准已经满足，标 release_end；如果机器人张着夹爪还在推、压、调整，就切成 release_continue → release_end，切点是整体完成在画面上清楚可见的那一帧。
   - 如果到演示结束整体任务都没有完成，最后一段标 release_continue，并把 suggest_exclude 设为 true。
4. 判断一个阶段时，只能使用这一刻以及之前画面里能看到的信息。不要因为后面发生了什么，就改变对这一刻的判断。唯一的例外是规则 3 的第一条。
5. 段数和顺序都不固定，同一阶段可以出现多次。不要按固定模板去套。
6. 不在夹爪区间边界上的切点，只能用拼图上印着的帧号。拿不准时取较晚的那一帧，并降低 confidence。
7. 每段给出 confidence（0 到 1）和一句 evidence。evidence 要写你在哪一帧看到了什么，便于人工核对。

【输出】只输出一个 JSON 对象，不要输出别的任何文字，不要使用代码块标记：
{"episode": <整数>, "segments": [{"start": <整数>, "end": <整数>, "phase": "<四个 key 之一>", "confidence": <0~1>, "evidence": "<一句话>"}], "suggest_exclude": <true|false>, "episode_note": "<可以为空>"}
要求：segments 按时间顺序排列；第一段 start 为 0；最后一段 end 等于总帧数；每段的 start 等于上一段的 end。
```

### 5.3 单条提示词模板

花括号里的内容由 `export-inputs` 自动填入。

```text
任务：{goal}
单步完成标准：{step_done_criteria}
整体完成标准：{task_done_criteria}

episode {episode}，共 {length} 帧（帧号 0 到 {length_minus_1}），{fps} Hz，时长 {duration_s} 秒。

夹爪区间（根据关节数据计算，精确到帧，左闭右开）：
{gripper_intervals}

接下来是 {n_sheets} 张拼图，每隔 {step} 帧取一帧，每格左上角印着帧号和夹爪值。
请按系统提示的规则标注，并只输出 JSON。
```

`{gripper_intervals}` 每行一个区间，例如：

```text
- [0, 60) 张开
- [60, 260) 闭合
- [260, 330) 张开
- [330, 470) 闭合
- [470, 586) 张开
```

### 5.4 修复提示词

导入时校验失败，就把错误列表发回给 Astra，最多重试 2 次。还不通过的，导入成空白待标注，由人从头标。

```text
你上一次的输出没有通过校验，问题如下：
{errors}
请只修正这些问题，其余判断保持不变，重新输出完整的 JSON，不要输出别的任何文字。
```

`{errors}` 是校验器给出的具体错误，每行一条，例如：
- `第 3 段 start=205 不等于第 2 段 end=200`
- `第 4 段 phase=grasp_complete，但 [260, 330) 是张开区间`

### 5.5 Astra 的准确率统计

`verify --astra-report` 拿 `astra_raw/` 和已批准的 `labels/` 做比较，输出：

- 逐帧的阶段一致率，以及 4×4 混淆矩阵；
- 段边界偏差：每个人工边界离最近的 Astra 边界有几帧，看中位数和 p90；
- 被驳回或排除的比例；
- 各个 confidence 区间内的实际一致率，用来判断以后低于多少分的段必须人工细看。

前 20 条 episode 全部人工细审，之后看这份统计再决定抽审的比例。

## 6. 人工审阅流程

网页基于现有的 `tools/subtask_annotator`，新工具是 `tools/phase_annotator/phase_annotator.py serve`。

- **列表页**：
  - 按审阅状态筛选（待审 / 已批准 / 已驳回 / 已排除），按最低 confidence 排序；
  - 显示是谁审的，以及有几条软性提示。
- **编辑页**：
  - 视频（top + gelsight）、时间轴、夹爪开合曲线上下对齐；
  - 段的颜色表示阶段；低 confidence 的段画斜线，带软性提示的段标黄；
  - 右侧表格列出每段的阶段、起止帧、confidence 和 Astra 的 evidence，点一行就跳到这一段的起点；
  - 右侧固定显示四条 `thought` 和两条完成标准，审阅时对照着看。
- **操作**：

  | 快捷键 | 作用 |
  |---|---|
  | `1`–`4` | 把当前段设成对应阶段 |
  | `B` | 在当前帧切分 |
  | 拖动竖线 | 微调边界 |
  | `Delete` | 删除边界 |
  | `A` | 批准并跳到下一条待审 |
  | `R` | 驳回（填写原因） |
  | `X` | 排除（填写原因） |
  | `Ctrl+S` | 保存但不改审阅状态 |

- **编辑锁**：沿用原有机制，打开就加锁，30 分钟无操作自动释放。
- **审阅时的重点**：
  1. 每个闭合区间里，grasp_complete 的起点是否就是动作完成的那一帧；
  2. 最后一个张开区间，判成继续还是结束是否正确；
  3. 带软性提示的地方；
  4. evidence 写的内容在画面里是否真的看得到。

## 7. 实现计划

1. **核实夹爪方向**：`phase_annotator.py gripper-stats` 统计 `state[6]` 的分布，抽几帧对照画面，确定 `closed_when` 和 `threshold`，写进 `phases.yaml`，同时填好 `goal` 和两条完成标准。
2. **抽公共代码**：从 `subtask_annotator/annotator.py` 拆出读元数据、提供视频、生成预览的部分，放到共用模块。原 annotator 行为不变，测试照旧通过。
3. **做 `tools/phase_annotator/`**，包含以下命令：
   - `export-inputs`：生成第 5.1 节的输入包；
   - `import`：校验 Astra 输出，写入 `astra_raw/` 和 `labels/`，并输出修复用的错误列表；
   - `serve`：第 6 节的审阅网页；
   - `verify`：检查进度、软性提示，加 `--astra-report` 输出准确率统计；
   - `export`：把所有已批准的标注合并成一个 `phase_labels.jsonl`；
   - `preview`：生成低码率预览视频。
4. **写 `make_planner_phase_sft.py`** 和 `planner_phase_prompt.yaml`，按第 4 节生成样本。
5. **小改训练和评估**：
   - `train_planner_lora.py` 现在只把非 `in progress` 的样本过采样，换成新数据后两个少见阶段（抓握中-已完成、已释放-继续）不会被加权，所以改成按 `phase` 平衡过采样；
   - 验证时加每个阶段的准确率（按 `scene` 完全一致计算）；
   - `eval_planner.py` 加阶段模式：画阶段时间轴对比图，统计 done 出得早还是晚。
6. **写测试**，覆盖：
   - 硬性和软性校验；
   - 夹爪区间计算（迟滞、短区间合并）；
   - Astra 输出的导入和修复；
   - 段和查询时刻的对应、边界附近丢弃、第一个 done 之后截止；
   - 输出和现有格式兼容。
7. **试跑**：在 3 条 episode 的副本上走一遍 `export-inputs → Astra → import → 审阅 2 条 → verify → 转换 → compare_samples`，再全量标注。

## 8. 已知风险

- **夹爪信号和"抓住"不是一回事。** 夹爪闭合了但没夹到东西（空抓）时，关节数据仍然判为闭合，会被标成 grasp_*。这种情况下 GelSight 是均匀底色，审阅时要留意，并在 evidence 里写明。如果空抓经常出现，以后再考虑加一个阶段。
- **只有 `release_end` 影响运行时的行为。** 另外三类只用来训练 planner 的推理。如果离线评估中 done 的时机已经准确，这三类标错几帧，对真机几乎没有影响。
- **拼图采样间隔会限制切点精度。** 默认每 7 帧取一帧，Astra 给出的切点最多差约 0.33 秒，需要人工审阅时微调。夹爪区间的边界来自关节数据，不受这个限制。
- **Astra 的判断依赖两条完成标准。** 标准写得含糊，grasp_complete 和 release_end 的切点就会飘。第一批审阅时，如果发现同一类错误反复出现，先改完成标准，再让 Astra 重标，比逐条手改更省事。
