# 归档文档

这里放已经完成、或在 `tactile-encoder` 分支上已经不适用的文档。只作历史记录，不要按里面的命令操作。现行文档见上一级 `doc/`。

| 文件 | 归档原因 | 归档日期 |
|---|---|---|
| `phase_labels_v2_dataset_handoff.md` | **已完成**。这份交接文档交代了两状态标签 v2 数据集怎么重建。数据集已经生成（`Cup_top_1216_phase_labels_v2`、`Cup_top_1216_phases_21hz_v2`），后来又补了 `Cup_top_1216_phases_21hz_v2_tactile`。第 7 节第 7 条要求对 21 Hz 数据集跑 `validate_dataset`，这条写错了：这项校验只适用于触觉派生数据集。 | 2026-12-20 |
| `Cup_top_1216_v2_dataset_report.md` | **已完成**。这是接手的 agent 对上一份交接的执行汇报。复查情况：top 视频补帧后，与标准数据集逐帧对齐。报告里的 `validate_dataset` 失败，是因为它用了 118 上旧克隆里的双臂版训练脚本，换成当前版本后，触觉派生数据集能通过。汇报中提到的旧数据集 `Cup_top_1216_phases_21hz`（以及 `_tactile`）已于同日删除，Hugging Face 上 `ShiroAkiyama/cup_top_1216_phases_21hz` 有一份公开副本。 | 2026-12-20 |
| `phase_labels_v3_dataset_handoff.md` | **已完成（简化执行）**。v3 标签（done 从最后一次抓握的打滑起算）的交接文档。第 1、2 步按文档做完（参数 θ=12.55、persist 1、skip 10 帧、lag 21；源 episode 41、43 取 `a1 + skip` 并标 `onset_fallback`）。关卡 B 之后改成简化流程：第 4 步只做了帧数、两段结构、`ceil(onset/2)` 切点、视频帧数和 `validate_dataset` 检查，没有和 v2 逐列比对；第 5 步的文档更新由另一会话完成。v2 的三个目录已删除，v3 三份公开上传 Hugging Face。上传后 Hugging Face 上的 v2 两个仓库和 `ShiroAkiyama/cup_top_1216_phases_21hz` 已不能公开访问，上一行说的公开副本不再可用。 | 2026-12-21 |
| `fold_box_plan.md` | **本分支失效**。这是折纸盒长任务的方案：双臂 14 维、三路相机、子任务 prompt 切换。本分支已经改成左臂 7 维、两路相机加 GelSight，`train_pi05.py` 只接受这种数据，`run_real_planner.py` 已于 2026-12-22 从本分支删除。main 分支上仍然有效。 | 2026-12-20 |
| `fold_box_pipeline.md` | **本分支失效**。这是折纸盒任务从环境到真机的全流程，原因同上：其中的转换、训练、部署命令都按双臂写，在本分支跑不通。2026-12-22 起，文中的 planner、子任务标注和右手视频翻转工具已从本分支删除，只在 main 上。 | 2026-12-20 |
| `tactile_integration.md` | **已完成**。左臂 + GelSight 触觉接入的开工清单：契约（第 1 到 5 节）和任务 0 到 7。任务 0 到 6 全部实现（`4310210` 到 `e29266a`），第 8 节的后续工作并入 `../tactile_next_plan.md`。第 1 到 5 节仍和代码一致，代码注释里的"第 N 节 / 任务 N"指它，所以链接都已改到本目录；`configs/xtrainer/tactile.json` 的 `doc` 字段例外，仍是旧路径（改它会改变契约文件的 sha256，与数据集 `meta/tactile.json` 记录的对不上）。实现结果和核对数据见 `../tactile_integration_report.md`。 | 2026-12-21 |
| `planner_training.md` | **已完成**。这是折纸盒任务的 planner 训练手册（Qwen3.5-4B LoRA，在 .20 上），Box 任务的 planner 已经训练完。杯盖任务本轮不用 planner，停止信号改由 Pi05 停止头输出（见 `../tactile_next_plan.md` A6）。以后恢复 planner 时，第 3、4 节的环境（`qwen35-train`、`qwen35-serve`）和目录约定可以参考，但指令清单和 prompt 要重新定。文中的 `tools/planner/` 训练和评估脚本已于 2026-12-22 从本分支删除，要从 main 取回。 | 2026-12-20 |

文件移进来时，文中的相对链接已改成从本目录出发（`../../`）。
