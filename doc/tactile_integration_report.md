# 触觉接入报告：X-Trainer Pi05 + GelSight（LingBot-Touch）

截至 2026-12-22，`tactile-encoder` 分支（仓库 `GC-SHIRO/Tactile-planner-VLA`；main 停在 `a9571dd`）。第 1 到 8 节写于 12-21 的 `29bc300`，12-22 的训练和真机阶段在第 2.6 节和第 3 节末尾补充，第 5、7 节已同步更新。

这份报告用来回溯：这次接入做了什么、为什么这样做、核对过哪些东西、还有哪些已知问题。接口契约原文见 [archive/tactile_integration.md](archive/tactile_integration.md)，还没做的事见 [tactile_next_plan.md](tactile_next_plan.md)。

## 1. 目标和结论

**目标**：让 X-Trainer 上的 Pi05（LeRobot PyTorch 实现）读到左夹爪上一块 GelSight Mini 的触觉，做拧杯盖任务，并能从触觉上识别"已经拧紧"、及时停下。核心假设：在视觉和动作分辨不出来的时候，触觉能帮 VLA 完成任务。

**目前的状态**：

- **代码已完成**：数据转换、触觉编码、Pi05 前缀里的触觉 token、训练入口、推理服务、真机客户端，以及 Pi05 停止头（训练、推理、真机机械停止、离线评估）。
- **单元和集成测试**：118 上 `tests/xtrainer` 全部通过（模拟硬件，不需要 CUDA）。
- **数据已就绪**：v3 标签的训练集 `Cup_top_1216_phases_21hz_v3_tactile`，94 条 episode、67,650 帧。
- **训练完成（12-22）**：带触觉和不带触觉的两组检查点，都带停止头。离线评估里带触觉的停止头 AUC 0.9993，不带触觉的 0.9929，见 [pi05_touch_vs_no_touch_report.md](pi05_touch_vs_no_touch_report.md)。
- **真机跑通（12-22）**：带触觉的检查点在真机上完成拧杯盖，并由停止头自己停下（12:47 和 15:50 两次）。
- **正在做**：实验 2，两组模型各 20 次真机试验比较成功率（[exp2_success_rate.md](exp2_success_rate.md)）。核心假设要等它的结果。

## 2. 最后的系统结构

### 2.1 观测和动作

| 项 | 内容 |
|---|---|
| 状态和动作 | 左臂 7 维：`left_joint1..6.pos`（弧度）、`left_gripper.pos`（0 到 1，1 表示张开），float32 |
| 相机 | `observation.images.top`、`observation.images.left_wrist` |
| 触觉 | `observation.tactile.gelsight`，每帧 `(63, 3)` = `[dx_mm, dy_mm, Z']`，已去零点、未除量程 |
| 频率 | 21 Hz。原始数据约 42 Hz，转换时取 episode 内的偶数帧 |
| 任务文字 | `Tighten the cup lid.`，训练和真机必须逐字相同 |

### 2.2 GelSight 编码（`deploy/xtrainer/real/hardware/gelsight_markers.py`）

- 处理方式和采集端一致：MJPG 原图四边各裁 1/7，缩放到 320×240，再做一次 q95 JPEG 编解码。点阵是 9×7 个标记点，点距 1.8 mm；左上角是坏角，那个点保留。
- 参考帧是每条 episode 的第 0 帧，单帧，不做多帧平均。之后每帧都从参考帧一步跟踪出 dx、dy。
- Z 是标记点周围（去掉标记点像素后）的 `‖I−I0‖` 均值，用软阈值去零点：基线 2.43，坏角额外加 2.32，死区 1.5（坏角 3.0）。
- 契约在 `configs/xtrainer/tactile.json`：
  - 朝向：原图顺时针转 90° 是正视图，`rotation = [[0,1,0],[-1,0,0],[0,0,1]]`；
  - 接法：`magnetic` 模态，`measurement = xyz`，radius 10.2 mm；
  - 量程 `scales_xyz = [1, 1, 36]`，时间窗 16 帧；
  - 模型包 `lingbot-touch-tiny`，两个 sha256 都写死。
- 编码细节和统计见 [gelsight_marker_encoding.md](gelsight_marker_encoding.md)。

### 2.3 Pi05 里的触觉

- **编码器**：LingBot-Touch tiny，冻结，原样复制在 `third_party/lingbot-touch`（上游 `dec8025`）。它不注册成 `PI05Pytorch` 的子模块，所以不进优化器，也不存进 `model.safetensors`。训练和服务加载时都核对两个 sha256。
- **读出**（`src/lerobot/policies/pi05/tactile.py`）：8 个可学习 query 对编码器的 latent（504 个 token = 8 个时间片 × 63 个点）做 cross-attention，key 加上按 `time_id` 索引的时间嵌入，再投影到 PaliGemma 宽度。
- **前缀**：图像 token，然后 8 个触觉 token，然后语言 token。前缀内部全是双向注意力。语言部分是 `Task: …, State: <32 个离散值>;\nAction: `，右侧补齐到 200 个 token。
- **训练数据**：时间窗由 `tactile_observation_delta_indices = range(-15, 1)` 交给 dataloader，episode 开头不够 16 帧时重复最早一帧。归一化跳过触觉列，量程只在 `prepare_sensor_input` 里除一次。
- **推理**：客户端在 21 Hz 控制循环里维护 16 帧环形缓冲，每次请求带 `[16, 63, 3]`。编码器在服务端运行。

### 2.4 停止头（[pi05_stop_head.md](pi05_stop_head.md)）

- **怎么读出**：PaliGemma 的 `lm_head` 和输入词嵌入共用权重。取前缀里最后一个有效语言 token 经过最终 RMSNorm 后的隐状态，乘以两个词的嵌入行：`continue` = 6551，`stop` = 7282。`stop_prob = softmax([z_c, z_s])[1]`。不加新参数。
- **训练**：`L = L_flow + λ·CE`，标签取 `phase_index`（−1 不计），stop 类可加权。用 LoRA r=64，目标模块覆盖语言模型注意力层的 q/k/v/o、动作专家的 q/v 和投影层，触觉读出层整块训练。
- **推理**：`stop_prob` 在算前缀 KV 缓存时顺带算出，额外开销只有一次向量乘矩阵。服务端响应里带 `stop_prob`，metadata 里声明 `stop_head`、两个 token id 和 `train_tasks`。
- **真机停止**：`stop_prob ≥ θ` 按观测时间连续保持 T 秒就触发。触发后夹爪每步张开 0.05 直到 1，手臂保持不动，结束这一轮。
  - 请求间隔要缩短：顺序模式把 `--action-horizon` 降到 8 左右，RTC 模式用 `--rtc-request-every K`。
  - 任务文字不在 `train_tasks` 里时，带 `--stop-threshold` 会直接报错。

### 2.5 入口

| 环节 | 入口 |
|---|---|
| 原始数据 → LeRobot（带触觉） | `scripts/xtrainer/convert_raw_to_lerobot.py` / `_turbo.py`，参数 `--stride 2 --fps 21 --tactile` |
| 给已有数据集加触觉 | `scripts/xtrainer/add_tactile_to_dataset.py` |
| 阶段标签 | `tools/dataset_fixes/slip_onset.py`、`phase_labels_slip.py`，`tools/planner/phase_labels_to_lerobot.py` |
| 训练 | `scripts/xtrainer/train_pi05.py --tactile --stop-head --holdout-episodes …` |
| 停止头离线评估 | `scripts/xtrainer/eval_stop_head.py` |
| 推理服务 | `scripts/xtrainer/serve_policy.py`，不加载模型的模拟服务端是 `serve_mock_policy.py` |
| 真机 | `scripts/xtrainer/run_real.py --execute`，参数 `--stop-threshold`、`--stop-hold-s`、`--rtc-request-every` |

### 2.6 真机运行（12-22）

- **启动流程**（`deploy/xtrainer/start_pose.py`）：先回复位姿态，按回车慢速移到录制的预设位姿（关节 1 到 5 与训练数据的锁定值相同），锁定关节 1 到 5，再按回车取 GelSight 参考帧、开始推理。空格或 q 随时停止。
- **锁轴**：动作里的关节 1 到 5 一律替换成锁定值；发给模型的状态也固定为锁定值，因为这几个关节在训练数据里不变，归一化范围是零，编码器的一点噪声都会变成极端输入。
- **执行**：guided RTC，`execution_horizon` 16。每步先发动作、再取观测。停止头单次 `stop_prob ≥ 0.95` 就触发，夹爪张开，手臂保持。
- **记录**：`--record-video` 按 21 Hz 录左腕、顶部和 GelSight 画面，结束后渲染 demo 视频（三路画面、GelSight 箭头、当前动作块的计划动作、关节 6 / 夹爪 / stop 概率曲线）。录制在后台线程，出错不影响控制。
- 命令见 README 8.1 节，参数依据和调参见 [real_run_tuning.md](real_run_tuning.md)。

## 3. 时间线

| 日期 | 提交 | 内容 |
|---|---|---|
| 12-16 | `f4cae83` | 基座：X-Trainer Pi05 加 VLM planner，双臂折纸盒任务 |
| 12-18 | `b13a903` `2bc9d23` `c1553a7` | 接入计划；GelSight 标记点编码和可视化 |
| 12-19 | `30e327b` `5c9f1ed` | GelSight 契约草稿，朝向修正，21 Hz 数据集核对 |
| 12-19 | `ce13b91` | LeRobot v3 降采样工具（42 → 21 Hz） |
| 12-19 | `8e1b048` `72fbcd1` | 任务 1、2：配置开关、读出模块；Z 的零点和量程（**main 合并到这里**，`a9571dd`） |
| 12-19 | `aabbd3d` `b92ba50` | 复制 LingBot-Touch，固定 tiny 模型包，选定 magnetic + xyz |
| 12-19 | `4310210` | 任务 3：触觉 token 插进 Pi05 前缀 |
| 12-20 | `2501678` | 任务 4、5：触觉窗口进训练 |
| 12-20 | `e29266a` | 任务 6：左臂推理服务和真机客户端 |
| 12-20 | `38e3b32` | A1：单臂原始数据转换；A3：滑移统计；下一阶段计划 |
| 12-20 | `12de36a` `3b4cefa` `54933ea` | 两状态 v2 标签，文档归档，README 改写 |
| 12-21 | `be4f625` `d8a0959` | planner 本轮搁置；设计停止头 |
| 12-21 | `107fbb3` `11c35cf` `5e09230` | v3 打滑起点标签；停止头设计对照代码核对 |
| 12-21 | `29bc300` | 停止头实现：训练、服务、真机停止、离线评估 |
| 12-21 | `a82dd9a` `ed5c139` `09cbc41` | 本报告；动作误差和触觉消融评估；删掉双臂动作拆分和三路相机 |
| 12-22 | `108b24d` `7589fd2` | 5090 训练命令；两组检查点训练完成，离线评估报告 |
| 12-22 | `d458923` | 真机：预设位姿、锁定关节 1 到 5、操作员停止 |
| 12-22 | `1f9b5ae` | 修顿挫（RTC 过渡段加长、先发动作后观测），停止头改单次触发；**第一次真机成功**（12:47） |
| 12-22 | `21a2910` `1982fe3` `1823a2b` | 运行录像和 demo 视频；发现腕部相机角度和训练时不同，重新标定视频里的箭头 |
| 12-22 | `72de489` | 实验 2 流程：两组模型各 20 次真机试验 |
| 12-22 | 本次整理 | 删掉本分支用不到的双臂折纸盒代码（main 上仍在），文档更新 |

## 4. 关键决定和理由

| 决定 | 理由 |
|---|---|
| 只接左臂、两路相机，状态和动作取 7 维 | 采集时只用左臂；关节 1 到 5 是锁住的（`axis_lock.json`），只有关节 6 和夹爪在动 |
| GelSight 编码成标记点 `(63, 3)`，不当作第三路相机 | LingBot-Touch 不接受 RGB 输入；标记点位移直接反映剪切和扭转 |
| 三轴走 `magnetic`，不用"只送 Z 走 `visuotactile`" | 在 94 条 episode 上用冻结 latent 做线性探针：一次拧紧是否结束 AUC 0.960 对 0.946；关节 6 转速 R² 0.759 对 0.665。只送 Z 会丢掉剪切 |
| 参考帧取单帧，每条 episode 重新采 | 8 帧平均会把无接触基线从 2.4 拉到 1.95；传感器预热时会漂移（前约 25 分钟红色通道下降约 6.3 个灰度级） |
| 保留重复帧 | GelSight 实际只有约 18.8 Hz 不同的图像，真机上同样会重复；训练和推理要一致 |
| 触觉量从原始 JPEG 计算，不从视频算 | 少一次 h264 压缩；两种来源得到的零点和量程常数不一样，不能混用 |
| 降到 21 Hz 时真正抽帧 | 只改 `fps` 标签会把时间轴拉长一倍 |
| 本轮不用 planner，停止信号由 Pi05 的停止头给出 | 少一个模型、少一次往返；停止判断和动作共用同一个前缀 |
| 标签用 v3，done 从最后一次抓握的打滑起算 | 残差分析：倒数第二次抓握和更早的抓握在触觉上分不开（AUC 约 0.55 到 0.6），最后一次抓握里的打滑能清楚识别（0.89） |
| 停止头用 lm_head，不加新层 | 预训练的词嵌入本身就有区分度，没有新参数要初始化 |
| LoRA 扩到语言模型注意力层 | 默认 LoRA 只加在动作专家上，交叉熵就只能更新触觉读出层；全参数微调在 32 GB 上放不下 |
| 停止规则按时间窗算，不按请求次数 | 换请求间隔时阈值的含义不变；单次误判不会触发停止 |

## 5. 核对和验证

- **契约核对**：
  - 朝向用坏角位置和拧紧时的剪切方向两条依据核对；
  - 无接触时，非坏角点的 Z 非零只占 0.03%；接触帧里 85.9% 的点非零；
  - 缩放后非零点的中位数 0.306、p99 0.758，与 LingBot 的 Sharpa 样本（0.343、0.729）接近。
- **21 Hz 数据集**：动作、状态、标签与源数据的偶数帧逐帧相同；抽查 13 条 episode，三路视频第 k 帧都对应源数据第 2k 帧。
- **A1 转换（2026-12-20）**：用 turbo 版对 Cup_top_1216 全量转换（约 15 分钟），与派生数据集对比：
  - 94 条、67,650 帧，状态、动作、触觉三列逐位相同，下标、时间戳和统计量也相同；
  - 两路视频的平均差 1.8 到 2.3 个灰度级，小于相邻帧之间的差，帧没有错位；
  - 结果直接通过 `validate_dataset(tactile=True)`。
- **真机和数据集一致**：客户端的触觉窗口与派生数据集逐位相同；GelSight 读取方式已对照采集端代码核对。还没有在真机上测过。
- **滑移统计（A3 第 1 步）**：94 条 episode、846 次抓握。
  - 735 次抓握松开后增量跟踪回到原位，这些抓握里一步跟踪出错的帧占 0.72%；
  - 83 次偏了一个点距，其中 62 次是最后一次抓握，原因是周期点阵混叠；
  - 约 7.8% 的帧 dx、dy 无法确认可信。
- **v3 标签**：94 条里 92 条在最后一次抓握里找到了打滑起点，另外 2 条用后备规则并做了标记；done 共 2,712 帧，每条中位数约 1.3 秒。
- **停止头（2026-12-21）**：
  - 单元测试用真实的 PaliGemma 结构缩小成一层来跑：训练路径和推理路径读到的隐状态一致（经过了最终 norm），补齐位置取对，梯度检查点路径给出相同结果，关掉停止头时输出和损失逐位不变。
  - 用真实的 `pi05_base`（118 CPU、float32）核对：训练 logits、只跑前缀的 `predict_stop_prob`、`predict_action_chunk_with_stop` 三者给出的 `stop_prob` 完全相同（差 0.0）。
  - 端到端测试：真实环境类 + 模拟硬件 + 模拟服务端。第 4 次请求触发停止，夹爪张开到 1，关节不动，之后不再发请求。
  - 在 118 上对 v3 数据集跑 `--dry-run`：命令里带上了 LoRA、停止头参数和留出的 episode。
- **真机（2026-12-22）**：
  - 第一次运行有顿挫、停止头从不触发。日志显示：`execution_horizon` 10 和延迟 9 到 10 步几乎相等，新动作块在第 10 步突变；先观测后发动作，使 11.6% 的指令晚发；时间窗规则要连续命中三次。修好后迟发为 0，关节 6 单帧最大跳动从 7.7° 降到 2.1°。
  - 12:47 那次 604 步、28.7 s 由停止头停下，停止前 `stop_prob` 都低于 0.0001，最后一次 0.9996。15:50 那次 796 步、37.9 s，同样由停止头停下；开着录制，指令间隔中位 47.6 ms、最长 50.2 ms，没有迟发。图在 [figures/exp1/](figures/exp1/)。

## 6. 数据和模型位置（118，`dobot@192.168.20.118`）

| 内容 | 位置 |
|---|---|
| 原始录制（只读） | `~/Gelsight/datasets/Cup_top_1216/collect_data`（95 条，单臂格式） |
| 42 Hz 源数据集 | `~/Gelsight/dataset_lerobot/Cup_top_1216` |
| v3 标签 | `~/Gelsight/dataset_lerobot/Cup_top_1216_phase_labels_v3` |
| v3 标准数据集（21 Hz） | `~/Gelsight/dataset_lerobot/Cup_top_1216_phases_21hz_v3` |
| **训练用** | `~/Gelsight/dataset_lerobot/Cup_top_1216_phases_21hz_v3_tactile` |
| Hugging Face | `ShiroAkiyama/cup_top_1216_*_v3`，三份都已公开 |
| Pi05 基座和 tokenizer | `~/Pi05/X-Trainer-Pi05-Lerobot/models/pi05-base` |
| LingBot-Touch 模型包 | `~/Gelsight/VLA/Lingbot-Tactile/checkpoints/lingbot-touch-tiny` |
| 仓库克隆 | `~/Gelsight/VLA/Lingbot-Tactile`（保持干净；测试在 `/tmp` 的副本里跑） |

## 7. 已知问题和限制

- **滑移段的 dx、dy 不可信**：约 7.8% 的帧，基本都在最后一次拧紧里。这一段正是停止头最关心的，但 Z 仍可用。这个问题按决定暂时搁置（计划 A3）。
- **GelSight 时间戳**：原始数据没有记录采集时间戳，触觉比对应的控制帧晚 0 到约 100 ms 不等，无法事后校正。以后采集应该记下时间戳。
- **部分手输入**：只有一块胶、一个手指槽，另外四个手指槽为空。LingBot-Touch 的指南说部分手输入的效果要单独验证；`magnetic` 模态也不是按传感原理选的，而是线性探针的结果。
- **任务文字敏感**：前缀里有任务文字，`run_real.py --task` 必须是 `Tighten the cup lid.`。`--task` 的默认值仍是 `pick up the object`。
- **prompt 里有离散化的状态**：不带触觉的对照组也能直接读到夹爪开度，所以它可能会"等夹爪张开才喊停"，对比时要考虑这一点。
- **腕部相机角度和训练时不同**：15:50 的录像里，杯盖在左腕画面的中下部，上方能看到杯身和桌面；训练数据 94 条里杯盖都在画面上方，下方能看到金属杆。顶部相机一致，所以是腕部相机在支架上偏了。模型的左腕输入因此偏离训练分布。12:47 那次没有录像，不知道当时是否已经偏了。
- **犹豫的抓握**：真机上不少抓握只持续几帧就松开（15:50 那次 16 次里 5 次），训练数据里约 0.1%。和腕部相机的偏差有没有关系还没查。
- **服务端 GPU 被共用**：20 上有别人的训练时，推理从约 227 ms 变成 278 ms，延迟多一步。
- **单次触发的误停风险**：离线按 9 帧间隔评估，单次 ≥ 0.95 在留出 episode 上有 20% 误停（全部来自第 88 条）；改成连续两次（0.35 s）降到 2%。
- **`configs/xtrainer/tactile.json` 的 `doc` 字段**仍指向旧路径 `doc/tactile_integration.md#4`（现在是 `doc/archive/tactile_integration.md`）。故意没改：数据集的 `meta/tactile.json` 记录了这个契约文件的 sha256（`e1819bc5…`），改一个字就对不上了。

## 8. 文档索引

- 现行：[tactile_next_plan.md](tactile_next_plan.md)（下一步）、[pi05_stop_head.md](pi05_stop_head.md)（停止头设计）、[pi05_touch_vs_no_touch_report.md](pi05_touch_vs_no_touch_report.md)（训练和离线评估）、[real_run_tuning.md](real_run_tuning.md)（真机和调参）、[exp2_success_rate.md](exp2_success_rate.md)（实验 2）、[gelsight_marker_encoding.md](gelsight_marker_encoding.md)（编码）、[gelsight_depth_route.md](gelsight_depth_route.md)（深度路线设想）、README（操作）。
- 归档：[archive/tactile_integration.md](archive/tactile_integration.md)（接入契约和任务 0 到 7）、v2 和 v3 标签的交接文档和执行汇报、折纸盒任务的文档。见 [archive/README.md](archive/README.md)。
