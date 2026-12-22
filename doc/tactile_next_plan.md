# 触觉接入：下一阶段计划

更新于 2026-12-22（实验 2 进行中）。

完成的工作、核对结果和时间线见 [触觉接入报告](tactile_integration_report.md)；接口契约见归档的 [archive/tactile_integration.md](archive/tactile_integration.md) 第 1 到 5 节。本文只列还没做的事。

## 已完成（详情见报告）

- 任务 0 到 6：GelSight 契约、Pi05 触觉配置和读出模块、插进前缀、训练数据和入口、推理服务和真机客户端。
- A1 单臂原始数据转换；A3 第 1 步滑移统计；A5 旧代码清理（双臂折纸盒代码 2026-12-22 从本分支删除，main 上仍在）。
- Pi05 停止头：实现、训练两组检查点（带触觉、不带触觉）、离线评估（[报告](pi05_touch_vs_no_touch_report.md)）。
- 真机：预设位姿和锁轴、操作员停止、顿挫修复、单次触发停止、运行录像和 demo 视频。带触觉的检查点两次由停止头自己停下（12:47、15:50）。

## 1. 正在做：实验 2

两组检查点各 20 次真机试验，比较能否在拧紧、开始打滑后及时停下。流程、判定和记录表见 [exp2_success_rate.md](exp2_success_rate.md)，数据在 118 的 `~/Gelsight/experiments/exp2_success_rate/`，不进仓库。

做完后：

- 写结果报告放进 `doc/`，图放 `doc/figures/exp2/`；数据按实验文档打包保存。
- 报告里要交代下面第 2 节的相机问题：实验期间腕部相机的角度和训练时不同。

## 2. 真机上发现的问题

- **腕部相机角度**：15:50 的录像里，杯盖在左腕画面的中下部；训练数据里杯盖都在画面上方，下方能看到金属杆。要把相机调回训练时的角度，再用 `python tools/capture_policy_cameras.py --dataset <v3 数据集>` 和训练帧并排确认。调回后，demo 视频的箭头要用 `--plan-layout dataset_1217`，或者重新标定（[real_run_tuning.md](real_run_tuning.md)）。
- **犹豫的抓握**：不少抓握只持续几帧就松开（15:50 那次 16 次里 5 次，训练数据里约 0.1%）。先看相机调回后是否改善，再考虑滤波参数（[real_run_tuning.md](real_run_tuning.md) 第 4 节）。
- **停止规则**：单次 ≥ 0.95 离线有 20% 误停（全部来自第 88 条）。真机上经常没拧紧就停，就改成 `--stop-hold-s 0.35`。
- **服务端 GPU**：20 上有别人的任务时推理变慢约 50 ms。正式实验前看一眼 `nvidia-smi`。
- **硬件检查没有留下记录**：GelSight 无接触时的 Z 基线（契约里约 2.4，超过 3 说明参考帧或预热有问题）和 RealSense 90 fps，真机上已经在用，但没有单独记下数值。可以从录像的 `reference.png` 和 `frames/gelsight/` 离线补算。

## 3. 实验结束后

- **合并到 main 并打标签**：`tactile-encoder` 比 main（`a9571dd`）多了任务 3 之后的全部提交。合并后打一个标签作为结题版本。
- **机器清理**：20 上的冒烟检查点 `outputs/train/smoke_*`（约 570 MB）可以删；118 上 `outputs/xtrainer/runs/` 里的录像挪进实验目录归档。

## 4. 搁置

- **A3 滑移段跟踪**：最后一次拧紧时标记点位移常超过半个点距，周期点阵混叠，约 7.8% 的帧 dx、dy 不可信，Z 仍然可用。可行方向是检测并标记滑移，或在这些帧里不用 dx、dy。脚本 `tools/gelsight_visualize/slip_stats.py`。
- **A4 深度路线**：按 [gelsight_depth_route.md](gelsight_depth_route.md) 先做离线实验，主线不等它。
- **A6 Planner**：本轮不用，停止信号由停止头给出。代码和文档在 main 分支和 [archive/](archive/README.md)。恢复时的已有结论：planner 指令直接替换 Pi05 的任务文字；触觉输入倾向用 GelSight 灰度残差图；倒数第二次抓握和更早的抓握在触觉上分不开（AUC 约 0.55 到 0.6），只靠触觉的停止判断只能落在最后一次抓握的打滑上。
