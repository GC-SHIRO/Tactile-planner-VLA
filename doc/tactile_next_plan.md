# 触觉接入：下一阶段计划

接 `tactile_integration.md`。任务 0 到 6 已经完成，推理服务和真机客户端在 `e29266a`：单左臂 7 维、`top` 和 `left_wrist` 两路相机、GelSight 16 帧窗口。真机端的窗口和当时的派生数据集逐位相同（现在训练用 `Cup_top_1216_phases_21hz_v3_tactile`，触觉列由同一脚本从原始图生成），接口也已对照采集端核对过，只是 GelSight 和相机还没有上机测。

本文件把剩下的工作分成两类：A 类不需要人在机器旁，现在就能做；B 类要上真机。

## A. 现在可以做

### A1. 转换脚本支持单臂格式

原 `tactile_integration.md` 任务 4 剩下的部分（8.2 节）。

改 `scripts/xtrainer/convert_raw_to_lerobot.py` 和 `convert_raw_to_lerobot_turbo.py`，让它们读单臂格式 `xtrainer-single-arm-gelsight/1`：

- `observation.state` 和 `action` 为 7 维；原始 pickle 里已经是 7 维就直接用，旧的 14 维录制取前 7 维。
- 图像只有 `top` 和 `left_wrist`，按原始 JPEG 原样写入（采集端存盘前已经把 `top` 转了 180°、四边各裁 20%）。不写 GelSight 视频。
- 只取 episode 内的偶数帧，`fps` 写 21。
- 开关 `--tactile`：从原始 `gel1Img` JPEG 计算 `observation.tactile.gelsight`，复用 `gelsight_markers.py`，规则和 `add_tactile_to_dataset.py` 相同（参考帧是第 0 帧，一步跟踪，`to_stored`）。缺帧、点数不是 63、出现非有限值，都直接报错。
- 阶段标签 `phase_index` 不在转换里做，仍用 `tools/planner/phase_labels_to_lerobot.py` 单独加。

完成标准：

- 在 118 上对 Cup_top_1216 的原始数据转换一遍（输出到 /tmp 或新目录，源数据只读）。除阶段标签外，结果与 `Cup_top_1216_phases_21hz_v3_tactile` 的动作、状态、触觉逐帧相同。两路视频解码后逐帧对得上：h264 有损，按容差比较。
- 结果能直接通过 `train_pi05.py --tactile` 的数据集校验。
- 原来的双臂 14 维格式要么照常工作，要么明确报错，不能悄悄转成错的。
- 测试：用合成的小份原始数据（几帧 pickle 加合成点阵 JPEG）覆盖 7 维、两路相机、抽帧、触觉列和各种报错；`test_turbo_conversion.py` 按新契约更新。

已完成：

- 两个脚本按每条 episode 的 `meta.json` 识别格式：`xtrainer-single-arm-gelsight/1` 走单臂（7 维、两路相机、检查 `arm`、`dof` 和各目录图片数与帧数一致）；没有 `meta.json` 的旧录制仍按双臂 14 维、三路相机转换；同一次转换里格式混合、或未知格式，直接报错。
- 新参数：`--stride N`（每条 episode 取原始第 0、N、2N… 帧）、`--tactile`（只在单臂格式下可用）、`--contract`、`--exclude <原始目录名>`（名字不存在会报错，防止拼错）。turbo 版另有 `--tactile-workers`（用 spawn 进程池按 episode 预先算触觉）和 `--vcodec`。
- 输出旁边写 `xtrainer_sources.json`（每条 episode 对应的原始目录、保留的原始帧号范围、stride、排除项、触觉契约 sha256），阶段标签工具读它来对应 `raw_dir`。
- 顺手修了 turbo 版原有的问题：写死的 `vcodec="libx264"` 不被当前 LeRobot 接受，真跑会在第一帧报错（原测试把编码器配置 mock 掉了，没发现）。现在默认 `h264`，并加了测试用真实的 `RGBEncoderConfig` 检查默认值。
- 在 118 上用 turbo 版对 Cup_top_1216 全量转换（`--stride 2 --fps 21 --tactile --exclude 20261217191640`，约 15 分钟，输出在 /tmp，核对后已删除），与 `Cup_top_1216_phases_21hz_tactile` 对比（旧的四阶段版，已删除；它的动作、状态、触觉和后来的 `Cup_top_1216_phases_21hz_v2_tactile`（已删除）逐位相同）：
  - 94 条、67,650 帧，`fps`、版本、`robot_type` 相同；特征只差 `phase_index`（阶段标签单独加）。
  - `observation.state`、`action`、触觉三列逐位相同；`episode_index`、`frame_index`、`index`、`timestamp` 相同；统计量相同；episode 与原始目录的对应和 `phase_labels.json` 一致。
  - 两路视频抽 3 条 episode、每条 25 帧：与派生数据集的平均差 1.8–2.3 个灰度级，都小于与相邻帧的差，帧没有错位。派生数据集的视频经过 42 Hz、21 Hz 两次 h264，这次只编码一次。
  - 直接通过 `train_pi05.py` 的 `validate_dataset(tactile=True)`。
- 测试在 `tests/xtrainer/test_single_arm_conversion.py`；118 上全部测试 363 个通过。

### A2. 训练带触觉的检查点

训练入口（`train_pi05.py --tactile`）和数据集都已就绪，之前审查时只启动到第 0 步。

1. 定训练机器：118 是 12 GB 的笔记本 4080，放不下 Pi05 全量训练。需要你给出训练机器和显存，以及要不要按基线检查点的设置（步数、batch、学习率）训练。
2. 冒烟：在训练机器上跑几百步，看损失下降、读出模块的梯度不为零、编码器没有梯度，检查点里记录了 `tactile_bundle` 和两个 sha256。
3. 正式训练。同一份数据再训练一个不带触觉的对照检查点（同样的步数和超参），否则无法判断触觉有没有用。
4. 离线评估（不需要真机）：留出若干 episode，比较
   - 带触觉与不带触觉两个检查点的动作误差，重点看关节 6 和夹爪，以及按 `phase_index` 分段的误差（拧紧阶段最关心）；
   - 同一个触觉检查点，窗口清零或换成别的 episode 的窗口时误差变多少（说明模型真的在用触觉）。
   这需要新写一个评估脚本，比如 `scripts/xtrainer/eval_offline.py`，读 LeRobot 数据集，走和服务端相同的 `PI05XTrainerPolicy` 路径。
5. 部署前检查：训练机上的检查点拷到 118，用 `serve_policy.py --tactile-bundle` 在 118 上加载，对接 `serve_mock_policy` 用过的那套客户端测试跑通。

### A3. 滑移段的跟踪（暂时搁置）

现在每帧都是从参考帧一步跟踪。打滑时标记点可能偏离参考位置超过半个点距（约 0.9 mm），按最近点匹配会配到相邻的点上，这一段的 dx、dy 不可信；Z 仍可用。

第 1 步的统计已经做了（`tools/gelsight_visualize/slip_stats.py`，只读数据）。做法：在全部原始 GelSight 帧上逐帧增量跟踪（跳过逐字节重复的帧，传感器实际约 25 张/秒），每次夹爪松开、无接触时检查增量跟踪是否回到原位，再从一步跟踪的结果重新起步；回到原位的抓握里，增量跟踪可信，用它来检查一步跟踪。94 条 episode、846 次抓握的结果：

- 735 次抓握松开后增量跟踪回到原位。这些抓握里一步跟踪出错的帧只占 0.72%（不算最后一次抓握是 0.45%）。抓握以外的帧出错 0.33%。
- 83 次抓握松开后增量跟踪偏了一个点距（94% 恰好在 0.75 到 1.25 个点距之间），其中 62 次是最后一次抓握。说明两张传感器图像之间点阵移动超过半个点距，周期点阵出现混叠：一步跟踪、逐帧增量跟踪都跟不住，稠密光流也会遇到同样的混叠。
- 另有 28 次抓握（26 次是最后一次）松开后 episode 就结束了，无法检查。
- 94 条 episode 的最后一次抓握里，只有 6 次能确认跟踪正常。dx、dy 无法确认可信的帧约 5,300 帧（7.8%），基本都在最后一次拧紧。

结论：靠跟踪补救不了，可行的方向是检测并标记滑移（或在这些帧里不用 dx、dy）。按你的决定，这个问题暂时不处理，训练先用现在的数据。

### A4. 深度路线的离线可行性

按 `gelsight_depth_route.md`：先只做离线实验，用 Cup_top_1216 的原始 GelSight 帧（或 SDK）重建深度图，看无接触基线、接触时的数值范围和预热漂移，判断能不能按 `visuotactile` 的输入方式采样。主线不等它。

### A5. 清理旧代码

- 14 维的 `split_xtrainer_arm_action`（`dobot_xtrainer.py`，只在 `test_dobot_protocol.py` 里用）。
- 三路相机的 `build_xtrainer_cameras` 和 `RIGHT_WRIST_CAMERA_SERIAL`（`realsense_camera.py`），还被 `tools/capture_policy_cameras.py` 和已经停用的 `run_real_planner.py` 引用。`capture_policy_cameras.py` 要改成两路相机，或者明确它只适用于旧的双臂版本。

优先级低，等 A1 之后做，避免和转换脚本的改动混在一起。

### A6. Planner 兼容：准备商议稿

原 8.3 节。先写一份不改代码的讨论稿，列出选项，商议后再写成任务：

- planner 的输入：只看 `top` 和 `left_wrist`；还是也看 GelSight（RGB 图、标记点编码画成的图、或者文字化的接触状态）。
- 子任务和阶段：`subtasks.yaml` 与数据集 `phase_index` 的对应；planner 切换子任务时触觉窗口和参考帧是否重置（夹爪不一定张开，不能随便重采参考帧）。
- `run_real_planner.py` 怎样接新的 `run_real.py`：7 维、两路相机、触觉窗口、复位与等夹爪流程。
- 验证方式：先离线回放阶段切换，再上真机。

进展（2026-12-20）：

- 已定：停止信号由 planner（Qwen）发出，planner 和 Pi05 视为一个整体；planner 的指令直接替换 Pi05 的任务文字；planner 的推理只保留触觉表征，不写描述。
- 阶段标签改成两状态：`continue`（0）和 `done`（1）。规则：倒数第二次抓握的后半段、最后一次抓握和最后释放标为 `done`，两次抓握之间夹爪张开的那段仍是 `continue`。脚本是 `tools/dataset_fixes/phase_labels_two_state.py`，过程见 `archive/phase_labels_v2_dataset_handoff.md`。（这一版已被下面的 v3 取代，v2 数据集和脚本都已删除。）
- 数据集已重建并核对：`Cup_top_1216_phase_labels_v2`、`Cup_top_1216_phases_21hz_v2`（标准）、`Cup_top_1216_phases_21hz_v2_tactile`（训练用）。旧的四阶段 21 Hz 数据集已删除。
- 待商议：planner 的触觉输入（倾向 GelSight 灰度残差图）、Pi05 逐帧任务文字的生成、planner SFT 数据、评估（停得早或晚）、`run_real_planner.py` 适配。

进展（2026-12-21）：**本轮不启用 planner，停止信号改由 Pi05 自己输出。**

- 残差分析：倒数第二次抓握和更早的抓握在触觉上分不开（AUC 约 0.55 到 0.6），只有最后一次抓握里的打滑能清楚识别（0.5 秒残差 AUC 0.89）。据此标签改为 v3，done 从最后一次抓握打滑开始，交接文档见 `archive/phase_labels_v3_dataset_handoff.md`。
- 停止信号：用 PaliGemma 的 lm_head 在前缀末尾输出 continue / stop，用 v3 的 `phase_index` 训练；`run_real.py` 在 `stop_prob` 连续超过阈值时执行机械停止（张开夹爪、结束运行）。设计见 `pi05_stop_head.md`。Pi05 的任务文字固定为 `Tighten the cup lid.`。
- 核心假设"触觉能在视觉和动作分辨不出来的时候，帮助 VLA 完成任务"，用带触觉和不带触觉的停止头对照来检验（A2、B3）。
- v3 数据已生成并核对：`Cup_top_1216_phase_labels_v3`、`Cup_top_1216_phases_21hz_v3`（标准）、`Cup_top_1216_phases_21hz_v3_tactile`（训练用），94 条、67,650 帧，done 2,712 帧；三份都已公开上传 Hugging Face（`ShiroAkiyama/cup_top_1216_*_v3`）。v2 的三个目录已删除。脚本是 `tools/dataset_fixes/slip_onset.py` 和 `phase_labels_slip.py`，参数和结果见 README 5.3。

### A7. 合并到 main

`tactile-encoder` 现在比 main 多了任务 3 之后的所有提交（main 上次手动合并到 a9571dd）。什么时候合并、要不要先等真机测试通过，由你决定。

## B. 需要真机（等你在机器旁）

### B1. 硬件检查

- GelSight 接上后运行 `python scripts/xtrainer/check_real_hardware.py --execute --gelsight`：检查点阵和编码耗时，然后关掉 GelSight，再测关节和夹爪。
- RealSense 现在默认 90 fps，和采集时一致；打不开就加 `--camera-fps 30` 并记下来。
- 采一段无接触画面，确认 62 个非坏角点的 Z 中位数约 2.4（契约基线），超过 3 说明参考帧或预热有问题。

### B2. 复位姿态和锁轴

原 8.1 节。复位姿态改到数据集 episode 开头的分布（约 [-1.52, -0.50, -0.78, -0.34, 1.53, 2.07] rad），并决定推理时是否像采集时一样锁住关节 1 到 5（只执行关节 6 和夹爪，或者对 1 到 5 限幅）。代码可以先写好、用测试覆盖，参数要在真机上确认安全后再定。

### B3. 首次闭环

先用 `serve_mock_policy.py --tactile-window 16` 跑一遍完整流程（复位、等夹爪、参考帧、窗口），检查日志里每步的编码耗时和窗口；然后换成 A2 的触觉检查点，低速、限幅，先空夹再夹杯盖。带触觉和不带触觉两个检查点各跑若干次做对比。

## 顺序

- A1 已完成，A3 第 1 步统计已完成，A3 其余部分暂时搁置。planner（A6）本轮不启用，改做 Pi05 停止头，代码已完成（2026-12-21，训练、推理服务、真机停止、离线评估，见 doc/pi05_stop_head.md 第 4 节）；v3 数据集已就绪；A2 只等训练机器。
- A5 可以随时做。
- 回到机器旁：B1，然后 B2，最后 B3（需要 A2 的检查点）。
