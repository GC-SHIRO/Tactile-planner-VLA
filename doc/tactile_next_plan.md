# 触觉接入：下一阶段计划

更新于 2026-12-21（`tactile-encoder` 分支 `29bc300`）。

到这里为止完成的工作、核对结果和时间线见 [触觉接入报告](tactile_integration_report.md)；接口契约见归档的 [archive/tactile_integration.md](archive/tactile_integration.md) 第 1 到 5 节。本文只列还没做的事。A 类不需要人在机器旁；B 类要上真机。

## 已完成（详情见报告）

- 任务 0 到 6：GelSight 契约、Pi05 触觉配置和读出模块、插进前缀、训练数据和入口、推理服务和真机客户端。
- A1：原始数据转换脚本支持单臂格式（`--stride`、`--tactile`、`--exclude`）。全量转换的结果与派生数据集逐位相同。
- A3 第 1 步：滑移段跟踪的统计。其余部分按你的决定搁置，见下文 A3。
- A6：本轮不启用 planner，停止信号改由 Pi05 自己输出。v3 标签数据集已经生成，并上传了 Hugging Face。
- Pi05 停止头：设计文档 [pi05_stop_head.md](pi05_stop_head.md) 的第 1 到 5 步全部完成，包括训练入口、推理服务、真机机械停止和离线评估脚本。
- 动作误差和触觉消融脚本 `scripts/xtrainer/eval_offline.py`，见 A2 第 5 步。

## A. 现在可以做

### A2. 训练和评估（训练机 192.168.20.20）

**第 1 到 5 步已完成（2026-12-22）**，结果和局限见 [训练与离线评估报告](pi05_touch_vs_no_touch_report.md)。还剩第 6 步。首次真机运行（2026-12-22）测得延迟约 7 帧，停止头改为单次 ≥ 0.95 触发，见 [real_run_tuning.md](real_run_tuning.md) 第 5、6 节。

可直接粘贴的命令见 [train_5090.md](train_5090.md)。

数据集用 `Cup_top_1216_phases_21hz_v3_tactile`（118 `~/Gelsight/dataset_lerobot/`，Hugging Face `ShiroAkiyama/cup_top_1216_phases_21hz_v3_tactile`）。在 RTX 5090（32 GB）上训练，用 LoRA：全参数微调放不下（见 `pi05_stop_head.md` 2.2）。

1. **定超参**：步数、batch、学习率先用 `train_pi05.yaml` 的默认值（30000 步、batch 4、训练预设）；λ（`--stop-loss-weight`，默认 0.5）和 stop 类权重（`--stop-pos-weight`，默认 1）也要定。done 帧只占约 4%，类别权重可能要加大。留出的 episode 也要定，README 示例用的是 `5,23,41,67,88`。这些由你确认。
2. **冒烟**：几百步，确认以下几项：
   - 两个损失（`flow_loss`、`stop_loss`）都在下降，`stop_acc` 不是一直停在多数类上；
   - 语言模型注意力层的 LoRA 和触觉读出层都有梯度，编码器没有梯度；
   - 显存放得下。放不下就减 batch，梯度检查点已经开着；
   - 检查点里记下了 `tactile_bundle`、两个 sha256、`stop_head`、`stop_token_ids` 和 `dataset.exclude_episodes`。
3. **正式训练两组**：一组带触觉（`--tactile --stop-head`），一组不带（只加 `--stop-head`）。两组的步数、超参、LoRA 设置和留出 episode 都相同。
4. **停止头离线评估**（脚本已就绪）：两个检查点都跑一遍 `scripts/xtrainer/eval_stop_head.py`，再用 `--compare` 并排比较。看逐帧 AUC、打滑后多久停、漏停率、误停率，从网格里选出真机用的 θ、T 和请求间隔。
5. **动作误差和触觉消融**（脚本已就绪）：两个检查点都跑一遍 `scripts/xtrainer/eval_offline.py`，再用 `--compare` 并排比较，用法见 README 6.3。
   - 比较两个检查点时看关节 6 和夹爪的误差，重点是 `done` 段（打滑以后）和 `continue_closed` 段（夹紧但还没打滑）；
   - 触觉检查点会自动再跑 `zero`、`swap`、`flip` 三种消融。**只看预测变了多少不够**：没训练过的模型换掉触觉窗口，预测也会变。要看换掉以后误差是不是在多数 episode 上变大，以及 `flip` 时 `stop_prob` 是不是跟着触觉窗口走；
   - 留出的 episode 只有 5 条左右，差别小的时候不要下结论。
6. **部署前检查**：把检查点拷到 118，用 `serve_policy.py --tactile-bundle ... --base-model ...` 加载（LoRA 检查点要指定基座）。确认 `/metadata` 里有 `stop_head: true` 和 `train_tasks: ["Tighten the cup lid."]`，再拿真实观测各请求两次，其中一次带 RTC 衔接。

### A3. 滑移段的跟踪（搁置）

最后一次拧紧时，两张 GelSight 图之间标记点的位移常常超过半个点距（约 0.9 mm），周期点阵出现混叠，一步跟踪和逐帧跟踪都跟不住。约 7.8% 的帧 dx、dy 无法确认可信，基本都在最后一次拧紧里；Z 仍然可用。统计见报告第 5 节，脚本是 `tools/gelsight_visualize/slip_stats.py`。可行的方向是检测并标记滑移，或者在这些帧里不用 dx、dy。按你的决定，训练先用现在的数据。

### A4. 深度路线的离线可行性

按 [gelsight_depth_route.md](gelsight_depth_route.md)，先只做离线实验，主线不等它。

### A5. 清理旧代码（已完成）

删掉了 14 维的 `split_xtrainer_arm_action`、三路相机的 `build_xtrainer_cameras` 和右手相机配置。`tools/capture_policy_cameras.py` 改成两路相机，和 `run_real.py` 共用 `build_cameras`；实机还没跑过，放到 B1 一起检查。已停用的 `run_real_planner.py` 只去掉了对这些旧代码的引用，仍然不能运行。

### A6. Planner（本轮不做）

停止信号已经改由 Pi05 的停止头输出。如果以后要恢复 planner 闭环，在下面这些已有结论的基础上再商议：

- planner 和 Pi05 视为一个整体，planner 的指令直接替换 Pi05 的任务文字；
- planner 的触觉输入倾向用 GelSight 灰度残差图；
- `run_real_planner.py` 要改成 7 维、两路相机、触觉窗口，复位后先等夹爪张开；
- 残差分析表明，倒数第二次抓握和更早的抓握在触觉上分不开（AUC 约 0.55 到 0.6），所以只靠触觉的停止判断只能落在最后一次抓握的打滑上。

### A7. 合并到 main

`tactile-encoder` 比 main（`a9571dd`）多了任务 3 之后的全部提交。什么时候合并、要不要等真机测试通过，由你决定。

## B. 需要真机（等你在机器旁）

### B1. 硬件检查

- 接上 GelSight 后运行 `python scripts/xtrainer/check_real_hardware.py --execute --gelsight`：先检查点阵和编码耗时，再关掉 GelSight 测关节和夹爪。
- RealSense 默认 90 fps，和采集时一致；打不开就加 `--camera-fps 30` 并记下来。
- 运行 `python tools/capture_policy_cameras.py --dataset <v3 数据集>`，把两路相机的实时画面和训练帧并排存成图，确认方向和裁剪一致。
- 采一段无接触画面，确认 62 个非坏角点的 Z 中位数约为 2.4（契约里的基线）。超过 3 说明参考帧或预热有问题。

### B2. 复位姿态和锁轴

**代码已完成（2026-12-22），等真机确认。** 启动时先回复位姿态，按键后慢速移到录制的预设位姿，锁定关节 1 到 5，再按键开始推理；空格或 q 随时停止。用法和调参见 [real_run_tuning.md](real_run_tuning.md)。真机上要确认：路径不碰东西、到位准确、按键停止有效。

### B3. 首次闭环

1. 用模拟服务端走一遍完整流程，不加载模型：`serve_mock_policy.py --tactile-window 16 --stop-after 20 --train-task "Tighten the cup lid."`，客户端加 `--task "Tighten the cup lid." --stop-threshold 0.5 --log-control`。确认复位、等夹爪、参考帧、触觉窗口都正常，第 21 次请求时夹爪平滑张开、手臂不动、运行结束，日志里有 `stop_check` 和 `stop_triggered`。
2. 换成 A2 的触觉检查点，低速、限幅，先空夹再夹杯盖。θ、T 和请求间隔用 A2 第 4 步选出的值：顺序模式把 `--action-horizon` 降到 8 左右，RTC 模式加 `--rtc-request-every`。
3. 带触觉和不带触觉的检查点各跑若干次，记录是否按时停、有没有提前停、停下时盖子是否拧紧。这就是核心假设的真机检验。

## 顺序

- 现在：A2 第 6 步（部署前检查，测推理延迟）。
- 回到机器旁：B1，然后 B2，最后 B3（B3 需要 A2 的检查点和选好的 θ、T）。
