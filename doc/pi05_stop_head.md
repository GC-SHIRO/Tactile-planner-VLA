# Pi05 停止头：用 PaliGemma 的 lm_head 输出停止信号

状态：设计稿（2026-12-21），代码未写。

## 1. 为什么要做

- 机器人要做机械停止（张开夹爪、结束运行），就需要一个**明确的停止信号**。
- 夹爪张开本身不能当信号：每次换手都会张开，"换手"和"拧完"在动作上看起来一样。
- 之前考虑过让 Qwen planner 判停。残差分析表明，Qwen 能看到的只有最后一次抓握里的打滑；而且由 Qwen 判停的话，Pi05 学到的触觉表征就用不上了。所以本轮不用 planner，改由 **Pi05 自己输出停止信号**。

核心假设：**触觉能在视觉和动作分辨不出来的时候，帮助 VLA 完成任务。** 停止头正好能直接检验它：同一个模型、同一个头，带触觉和不带触觉各训一个，比较它们能不能在正确的时刻喊停。

## 2. 方法

### 2.1 头从哪里来

- Pi05 的主干是 PaliGemma。`lm_head` 和输入词嵌入共用权重：加载检查点时，`lm_head.weight` 会拷进 `language_model.embed_tokens.weight`（`modeling_pi05.py` 的 `_fix_pytorch_state_dict_keys`）。
- 停止头**不加新参数**：`logits = h_last @ embed_tokens.weight.T`，只取两个固定词的 logits。
- 前缀顺序：图像、8 个 GelSight token、语言（`Task: Tighten the cup lid.;\nAction: `，右侧补齐）。前缀内部是双向注意力，所以最后一个有效语言 token 能看到触觉 token 和图像。
- `h_last` 取的是最后一个有效语言 token（`masks.sum(-1) - 1`）的隐状态，要用经过最终 RMSNorm 之后的值，和 PaliGemma 原本的 `lm_head` 输入一致。

### 2.2 训练

- 标签：每帧的 `phase_index`（0 = continue，1 = done）。规则用 v3：done 从最后一次抓握里打滑起算，一直到结尾（见 `phase_labels_v3_dataset_handoff.md`）。数据集用 `Cup_top_1216_phases_21hz_v3_tactile`。
- 两个词：continue 和 stop 各对应一个 token id，具体选哪两个词在实现时用分词器确认，必须各自是单个 token。备选是两个罕见 token，这样不会影响常用词的嵌入。
- 损失：`L = L_flow + λ · CE(softmax([z_continue, z_stop]), phase_index)`。
  - done 帧约占 10%，交叉熵加类别权重，或者按帧对 done 段过采样。
  - λ 先取 0.1 到 1，用留出 episode 上的 AUC 来选。
- 改动位置：`PI05Pytorch.forward` 现在丢掉了前缀的隐状态（`(_, suffix_out), _ = ...`），改成把前缀输出一起返回；`PI05Policy.forward` 从 batch 里取 `phase_index`，算出交叉熵加到总损失上，并在日志里单独记录。
- 训练模式：
  - `train_expert_only=true` 会冻结整个 VLM，交叉熵的梯度只能更新触觉读出层，停止头会很弱。**要用全参数训练，或者给主干开 LoRA。**
  - 代码里有 `knowledge_insulation` 开关：动作专家只读脱离梯度的 VLM 键值，VLM 只由交叉熵训练，flow 损失不回传。这和 π0.5 原论文的训练方式一致，可以作为对照组。默认关闭。
- 数据检查：`train_pi05.py` 的 `validate_dataset` 加一项，开启停止头时要求数据集有 `phase_index` 列，且取值只有 {0, 1}。

### 2.3 推理和停止

- `sample_actions` 在算前缀键值缓存时，同时取出 `h_last`，算出 `stop_prob = softmax([z_continue, z_stop])[1]`。前缀本来就要算，额外开销只有一次向量乘矩阵。
- 推理服务：每次请求的响应里，除了 `action`，再加一个 `stop_prob`（float）。服务端 metadata 声明 `stop_head: true` 和训练时用的两个 token id。
- `run_real.py`：
  - 连续 `N` 次请求的 `stop_prob ≥ θ`，就触发**机械停止**：停止执行动作块，夹爪平滑张开到 1，手臂原地保持，结束这一轮并写日志。
  - `θ` 和 `N` 由命令行给出，默认值用离线评估定。
  - 每次的 `stop_prob` 写进控制日志，方便事后画曲线。
  - 服务端没有声明 `stop_head` 时，行为和现在完全一样，直到 `max_steps` 或人工中止。

## 3. 评估

离线评估：在留出的 episode 上逐帧回放，记录 `stop_prob`。

- 逐帧 AUC：done 对 continue。
- 喊停时刻：按 `θ` 和 `N` 规则第一次触发的帧，减去打滑起点 `onset`，统计提前或延迟多少秒。
- 误停：在最后一次抓握之前就触发的 episode 比例，分别统计"在倒数第二次抓握里触发"和"更早触发"。
- 对照：带触觉和不带触觉两个检查点，用同样的评估跑一遍。预期不带触觉的分不开"转到头松开"和"打滑松开"，误停率高，或者要等到夹爪张开后才喊停。

真机（B3）：两个检查点各跑若干次，记录是否按时停止、有没有提前停、停止时盖子是否拧紧。

## 4. 实施步骤

1. 用分词器选定两个词并确认 token id；写进配置（`PI05Config` 加 `stop_head: bool`、`stop_token_ids`、`stop_loss_weight`、`stop_pos_weight`）。
2. 模型：前缀隐状态取出、最终 norm、两类 logits；训练损失；推理时返回 `stop_prob`。加单元测试：形状、补齐位置取对、关闭停止头时输出和现在完全一样。
3. `train_pi05.py`：`--stop-head` 开关、`phase_index` 校验、`--dry-run` 能打印完整命令。
4. 推理服务和 `run_real.py`：响应里的 `stop_prob`、metadata、停止逻辑和日志。用 `serve_mock_policy.py` 模拟 `stop_prob` 做端到端测试。
5. 离线评估脚本：读检查点和留出 episode，输出第 3 节的统计和曲线图。
6. 训练（A2）：带触觉和不带触觉，都开停止头。等 v3 数据集完成，训练机器由用户指定。

第 1 到 5 步不依赖 v3 数据，可以先做；第 6 步要等 v3。

## 5. 风险

- 两个词的嵌入行会被交叉熵更新，因为 lm_head 和输入嵌入共用权重。影响面很小；如果在意，可以选罕见 token，或者把这两行单独冻结。
- done 段比较短（打滑到释放约 1 秒，再加释放过程），正样本少。需要看留出集上的 AUC 和误停率，必要时调整类别权重。
- 前缀里的语言 token 是固定的任务文字，停止头的判断全靠图像和触觉 token 经过注意力汇总到这个位置。如果效果差，可以在 prompt 末尾加一个专门的问句（比如 `Done?`），作为读出位置。这会改变 prompt，需要重新训练。
