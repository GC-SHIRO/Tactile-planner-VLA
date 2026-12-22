# Pi05 停止头：用 PaliGemma 的 lm_head 输出停止信号

状态：**已实现并在真机上使用**。代码 `29bc300`（2026-12-21）；两组检查点 12-22 训练完成，离线结果见 [pi05_touch_vs_no_touch_report.md](pi05_touch_vs_no_touch_report.md)；真机上用单次 `stop_prob ≥ 0.95` 触发（[real_run_tuning.md](real_run_tuning.md) 第 5 节）。下面第 2、3 节是设计说明，和代码一致。

## 1. 为什么要做

- 机器人要做机械停止（张开夹爪、结束运行），就需要一个**明确的停止信号**。
- 夹爪张开本身不能当信号：每次换手都会张开，"换手"和"拧完"在动作上看起来一样。
- 之前考虑过让 Qwen planner 判停。残差分析表明，Qwen 能看到的只有最后一次抓握里的打滑；而且由 Qwen 判停的话，Pi05 学到的触觉表征就用不上了。所以本轮不用 planner，改由 **Pi05 自己输出停止信号**。

核心假设：**触觉能在视觉和动作分辨不出来的时候，帮助 VLA 完成任务。** 停止头正好能直接检验它：同一个模型、同一个头，带触觉和不带触觉各训一个，比较它们能不能在正确的时刻喊停。

## 2. 方法

### 2.1 头从哪里来

- Pi05 的主干是 PaliGemma。`lm_head` 和输入词嵌入共用权重：加载检查点时，`lm_head.weight` 会拷进 `language_model.embed_tokens.weight`（`modeling_pi05.py` 的 `_fix_pytorch_state_dict_keys`）。
- 停止头**不加新参数**：`logits = h_last @ embed_tokens.weight.T`，只取两个固定词的 logits，用 float32 算。
- 前缀顺序：图像、8 个 GelSight token、（开 MEM 时的状态 token）、语言。前缀内部全是双向注意力（`att_masks` 全 0），所以最后一个有效语言 token 能看到触觉 token 和图像。
- 语言部分的实际内容：当前配置 `use_proprioceptive_memory: false`，处理器会把离散化的状态写进 prompt，实际是 `Task: <数据集 task>, State: <32 个整数>;\nAction: `，右侧补齐到 200 个 token。**State 保持现状不去掉**：带触觉和不带触觉两组都有本体状态，对比仍然公平。
- 数据集的 task 文字不随阶段变（`phase_labels_to_lerobot.py` 保留原 `task_index`），prompt 不会泄露标签。
- `h_last` 取最后一个有效语言 token 的隐状态。下标要换算到整个前缀里：`lang_start + masks.sum(-1) - 1`，其中 `lang_start = prefix_len - tokens.shape[1]`（语言段在前缀末尾，图像和触觉 token 数固定）。用经过最终 RMSNorm 之后的值，和 PaliGemma 原本的 `lm_head` 输入一致：
  - 训练时两路一起跑，前缀输出经过 `compute_final_norms`；
  - 推理时只跑前缀，用 `language_model.forward` 的 `last_hidden_state`，单元测试里核对它确实已过 norm，并和训练路径的值对齐。

### 2.2 训练

- 标签：每帧的 `phase_index`（0 = continue，1 = done），int64，shape `[1]`，算交叉熵前 squeeze。规则用 v3：done 从最后一次抓握里打滑起算，一直到结尾（见 `archive/phase_labels_v3_dataset_handoff.md`）。数据集用 `Cup_top_1216_phases_21hz_v3_tactile`。
- 两个词：`continue` = 6551，`stop` = 7282（不带前导空格；prompt 以 `Action: ` 结尾，最后一个 token 是 `▁`，所以接不带空格的词）。各自是单个 token，`train_pi05.py` 在本地 tokenizer 存在时会再核对一次。LoRA 下嵌入冻结，选常用词也不会改动它们的嵌入；优先选语义贴近的词，让预训练的 lm_head 一开始就有区分度。
- 损失：`L = L_flow + λ · CE(softmax([z_continue, z_stop]), phase_index)`。
  - 交叉熵设 `ignore_index=-1`（`--keep-unapproved` 生成的数据里有 -1）。
  - done 帧约占 10%，交叉熵加类别权重，或者按帧对 done 段过采样。
  - λ 先取 0.1 到 1，用留出 episode 上的 AUC 来选。
- 改动位置：
  - `PI05Pytorch.forward`：现在丢掉了前缀的隐状态（`(_, suffix_out), _ = ...`），而且外面包着 `_apply_checkpoint` 的 `forward_func` 只返回 `suffix_out`。两处都改成同时返回前缀输出。
  - `PI05Policy.forward`：从 batch 里取 `phase_index`，算出交叉熵加到总损失上，并在日志里单独记录。`reduction="none"`（RA-BC）的路径也要按样本加交叉熵。
- 训练模式：**在 RTX 5090（32 GB）上用 LoRA，LoRA 要覆盖主干语言模型**。
  - 全参数微调放不下：约 3.3B 参数，权重、梯度、AdamW 状态加起来已超过 27 GB，还没算激活；openpi 给的数字是全参 > 70 GB、LoRA > 22.5 GB。
  - 默认的 `_get_default_peft_targets` 只给 `gemma_expert` 的 q/v 加 LoRA，不碰主干，交叉熵就只能更新触觉读出层。用 `--peft.target_modules` 在命令行覆盖，不用改代码：

    ```
    --peft.method_type=LORA --peft.r=64 \
    --peft.target_modules='(.*\.language_model\..*\.self_attn\.(q|k|v|o)_proj|.*\.gemma_expert\..*\.self_attn\.(q|v)_proj|model\.(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out))'
    ```

    `modules_to_save` 仍取默认值，触觉读出层（`model.tactile_readout`）整块训练和保存。实现上，`stop_head=True` 时 `PI05Policy._get_default_peft_targets` 直接返回这组目标模块，`train_pi05.py --stop-head` 只需带上 `--peft.method_type=LORA --peft.r=64 --peft.lora_alpha=64`，`--dry-run` 能看到。
  - 这推翻了原先"LoRA 不扩大到主干"的约定（`archive/tactile_integration.md` 第 2 节），停止头开启时以本文为准；README 6.1 节和归档文档第 2 节都已注明这个例外。
  - LoRA 下词嵌入是冻结的，两个停止词的嵌入行不会被交叉熵改动。
  - 不用 `train_expert_only=true`：它冻结整个 VLM，LoRA 也加不到主干上。
  - 不做 knowledge insulation 对照组。（代码里它只是 `PaliGemmaWithExpertModel` 的类属性，没有接进配置，本轮不动。）
- 数据检查：`train_pi05.py` 的 `validate_dataset` 加一项，开启停止头时要求数据集有 `phase_index` 列，且取值只有 {0, 1}（允许 -1 时单独说明）。

### 2.3 推理和停止

- `sample_actions` 在算前缀键值缓存时，同时取出 `h_last`，算出 `stop_prob = softmax([z_continue, z_stop])[1]`。前缀本来就要算，额外开销只有一次向量乘矩阵。`predict_action_chunk` 要把 `stop_prob` 一起带出来。
- 推理服务（`deploy/xtrainer/pi05_policy.py` 的 `infer`）：每次请求的响应里，除了 `action`，再加一个 `stop_prob`（float）。服务端 metadata 声明 `stop_head: true` 和训练时用的两个 token id。
- **请求间隔要缩短**。控制频率是 21 Hz，现在顺序模式默认 `--action-horizon 32`（约 1.5 秒一次请求），RTC 模式在剩余动作 ≤ `max(15, delay+5)` 时才请求（chunk 50 步，约 1.7 秒一次）。而打滑到释放只有约 1 秒，按现在的频率根本来不及喊停。开停止头时：
  - 顺序模式：`--action-horizon` 缩到 8 左右（约 0.4 秒一次请求），具体值看服务端推理延迟定；
  - RTC 模式：`--action-horizon` 不生效（执行长度用 metadata 的 `chunk_size`），发请求的条件写死为剩余 ≤ `max(15, delay+5)`（`rtc_runner.py`）。新增运行时参数 `run_real.py --rtc-request-every K`：拿到上一块后执行满 K 步就发请求，和原条件取先到者；不传时行为和现在完全一样。同一时间只有一个请求在路上，所以实际间隔不会短于服务端推理延迟；
  - 日志里记录每次请求的实际间隔。
- **停止判断按时间窗算，不按请求次数**：
  - 规则：`stop_prob` 从第一次 ≥ `θ` 起，**连续保持 ≥ `θ` 达到 `T` 秒**就触发；中间任何一次请求 < `θ` 就清零重新计时。时间用请求所用观测的采集时间戳，不用响应到达的时间。
  - `θ`（`--stop-threshold`）和 `T`（`--stop-hold-s`）由命令行给出，默认值用离线评估定。`T = 0` 表示单次请求超过阈值就停。
  - 这样喊停延迟只取决于 `T` 和请求间隔，换 horizon 时阈值的含义不变。
- 触发后执行**机械停止**：停止执行动作块，夹爪平滑张开到 1，手臂原地保持，结束这一轮并写日志。
- 停止判断和日志写进 `deploy/xtrainer/rtc_runner.py` 的 `execute_chunks`（执行循环在这里），`run_real.py` 只负责解析参数并传进去。
- 每次请求的 `stop_prob`、观测时间戳、当前计时都写进控制日志，方便事后画曲线。
- 服务端没有声明 `stop_head` 时，行为和现在完全一样，直到 `max_steps` 或人工中止。
- `run_real.py` 的 `--task` 默认是 `pick up the object`，真机运行时必须和数据集的 task **逐字相同**，否则前缀和训练时不一样，`stop_prob` 不可信。开停止头时建议启动时比对 metadata 里的训练 task，不一致就报错。

## 3. 评估

离线评估：在留出的 episode 上回放，记录 `stop_prob`。

- 逐帧 AUC：done 对 continue（所有帧都算，衡量头本身的区分能力）。
- 喊停时刻：**按真机的请求间隔抽帧**（例如每 8 帧一次），用和真机相同的时间窗规则（`θ`、`T`）找第一次触发的时刻，减去打滑起点 `onset`，统计提前或延迟多少秒。只用逐帧结果会比真机乐观。
- 误停：在最后一次抓握之前就触发的 episode 比例，分别统计"在倒数第二次抓握里触发"和"更早触发"。
- 在 `θ` × `T` × 请求间隔的网格上扫一遍，选出真机默认值。
- 对照：带触觉和不带触觉两个检查点，用同样的评估跑一遍。预期不带触觉的分不开"转到头松开"和"打滑松开"，误停率高，或者要等到夹爪张开后才喊停。注意 prompt 里有 State，不带触觉的模型能直接读到夹爪开度，"等夹爪张开才喊停"会更容易出现。

真机（B3）：两个检查点各跑若干次，记录是否按时停止、有没有提前停、停止时盖子是否拧紧。

## 4. 实施步骤

第 1 到 5 步已实现（2026-12-21），单元测试见 `tests/xtrainer/test_stop_head.py`、`test_stop_runtime.py`、`test_eval_stop_head.py`。在 118 上用真实 `pi05_base`（CPU、float32）核对过：训练路径的 logits、只跑前缀的 `predict_stop_prob` 和 `predict_action_chunk_with_stop` 三者给出的 `stop_prob` 完全相同。未训练的基座在这个 prompt 下偏向 `stop`（约 0.6 到 0.8），所以停止头必须训练后才能用。

1. 用分词器选定两个词并确认 token id；写进配置（`PI05Config` 加 `stop_head: bool`、`stop_token_ids`、`stop_loss_weight`、`stop_pos_weight`）。
2. 模型：前缀隐状态取出（含梯度检查点路径）、`h_last` 下标换算、最终 norm、两类 logits；训练损失（含 `reduction="none"`、`ignore_index`）；推理时返回 `stop_prob`。加单元测试：形状、补齐位置取对、训练和推理两条路径的 `h_last` 一致、关闭停止头时输出和现在完全一样。
3. `train_pi05.py`：`--stop-head` 开关（自动带上覆盖主干的 LoRA 参数）、`phase_index` 校验、`--dry-run` 能打印完整命令。同步改 README 6.1 节和 `archive/tactile_integration.md` 第 2 节的 LoRA 约定。
4. 推理服务和执行循环：响应里的 `stop_prob`、metadata；`execute_chunks` 里的时间窗停止判断、RTC 的按步数请求条件和日志；`run_real.py` 的 `--stop-threshold`、`--stop-hold-s`、`--rtc-request-every` 和 task 比对。用 `serve_mock_policy.py` 模拟 `stop_prob` 做端到端测试。
5. 离线评估脚本：读检查点和留出 episode，按第 3 节输出统计、网格扫描结果和曲线图。
6. 训练（A2）：带触觉和不带触觉，都开停止头，在 5090 上用 LoRA（覆盖主干），两组 LoRA 设置相同。v3 数据集已完成（2026-12-21）。

**第 6 步已完成（2026-12-22）**：`pi05_touch_stop`、`pi05_no_touch_stop` 在 5090 上各训 30,000 步。之后在真机上把停止规则改成单次触发，原因是请求间隔约 0.43 s，按时间窗要连续命中三次才停（见 [real_run_tuning.md](real_run_tuning.md) 第 5、6 节）。

## 5. 风险

- LoRA 的容量可能不够让主干学会读出停止信号。先看留出集 AUC；不够时依次试：加大 `r`、把语言模型的 MLP（`gate_proj|up_proj|down_proj`）也加进 target。显存超了就开梯度检查点（yaml 已开）或减 batch。
- done 段比较短（打滑到释放约 1 秒，再加释放过程），正样本少。需要看留出集上的 AUC 和误停率，必要时调整类别权重。
- 缩短请求间隔会增加推理服务的负载；如果服务端延迟跟不上（RTC 下 `delay` 变大），要在请求间隔和喊停延迟之间取舍。
- 前缀里的语言 token 是固定的任务文字加状态，停止头的判断全靠图像、触觉和状态经过注意力汇总到这个位置。如果效果差，可以在 prompt 末尾加一个专门的问句（比如 `Done?`），作为读出位置。这会改变 prompt，需要重新训练。
