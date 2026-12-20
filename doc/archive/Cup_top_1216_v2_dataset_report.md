# Cup_top_1216 两状态标签 v2 数据集重建汇报

- **完成日期**：2026-12-20
- **任务**：依据已确认的两状态规则重建 `Cup_top_1216`，生成 42 Hz 标签、21 Hz LeRobot 数据集，并上传 Hugging Face。
- **远端主机**：`dobot@192.168.20.118`
- **远端仓库**：`~/Gelsight/VLA/Lingbot-Tactile`（执行前后均保持干净，未修改、未提交）

## 1. 任务规则

- `continue = 0`：继续拧紧。
- `done = 1`：已拧紧，张开夹爪并停止。
- 每条 episode 的倒数第二次抓握记为 G2，最后一次抓握记为 G1。
- G2 后半段和 G1 全程（包括最后释放）标为 `done`。
- G2 与 G1 之间夹爪张开的区间仍标为 `continue`，避免模型学到“停下后再次抓取”。

## 2. 执行步骤与关键结果

### 2.1 脚本版本检查

- 本地 `phase_labels_two_state.py` SHA256：
  `41a87b28cb590232c107439d255365d759f90b74e03bc450edfb526c1065898d`
- `/tmp/te_p2/phase_labels_two_state.py` SHA256 与本地版本一致。
- 远端已提交脚本：
  - `phase_labels_to_lerobot.py` SHA256：`4a3e6ed9bfa78822cfa48dc46d44e20b9572c5b47fa6f08f3da40417146cd17c`
  - `lerobot_v3_downsample.py` SHA256：`6808d8084d2e5ac543723f669b40770f3430d2525eda3dacf7ddd468a3b46b44`
- 两个批准的新输出目录在开工前均不存在。

### 2.2 v1 标签转换为 v2

执行：

```bash
$PY /tmp/v2_build/phase_labels_two_state.py \
  --src ~/Gelsight/dataset_lerobot/Cup_top_1216_phase_labels \
  --out ~/Gelsight/dataset_lerobot/Cup_top_1216_phase_labels_v2
```

结果：

- episode：94
- `done_frames`：13,429
- `done` 时长：最小 2.2381 s，中位数 3.3810 s，最大 5.6429 s
- 新 `phases_sha256`：
  `1ece5e3d5f6734606ac1e49392284f9d8720eacc9c2aec6a0482829ca1ccf615`

### 2.3 生成 42 Hz 带标签数据集

结果：

- episode：94
- 总帧数：135,260
- fps：42
- `phase_index` 计数：`0 -> 121,831`，`1 -> 13,429`
- 未通过原始审核的 source episode `3` 已排除。
- 42 Hz 中间数据只放在 `/tmp/v2_build/`，没有写入 `~/Gelsight/dataset_lerobot/`。

### 2.4 降采样为 21 Hz

结果：

- episode：94
- 总帧数：67,650
- fps：21
- 每条 episode 长度与标准数据集逐条一致。

降采样后发现 `observation.images.top/chunk-000/file-004.mp4` 的编码帧数少 1 帧。经比对确认是视频编码边界处漏帧，数据表本身为 67,650 行且其它两路视频正常。已在输出数据集内补回对应帧并重新编码，修复后重新完成全部视频校验。

## 3. 验证结果

| 检查项 | 结果 |
|---|---|
| fps、episode 数、总帧数 | **通过**：21 Hz、94 episodes、67,650 帧 |
| episode 长度逐条一致 | **通过** |
| `observation.state`、`action`、`timestamp`、`frame_index`、`episode_index`、`task_index` | **通过**，逐帧 bit-identical（逐字节/逐值完全相同） |
| episode 映射、原始录制目录、移除 episode | **通过**；`removed_source_episodes = [3]` |
| `phases_sha256` | **通过**；值为 `1ece5e3d5f6734606ac1e49392284f9d8720eacc9c2aec6a0482829ca1ccf615` |
| `phase_index` 取值和四段模式 | **通过**；每条均为 `0 -> 1 -> 0 -> 1`，最后一帧为 `1` |
| 21 Hz 切点换算 | **通过**；94 条 episode 全部满足 `ceil(42 Hz cut / 2)` |
| 第二段 `done` 起点与标准数据集最后一次闭合段起点 | **通过**；94 条全部一致 |
| top / left_wrist / gelsight 视频解码 | **通过**；三路均为 67,650 帧 |
| 视频与标准数据集抽样 MAE | **通过**；平均 MAE 约 `0.0313`，最大约 `0.6786` 灰度级（MAE 即平均绝对误差，越接近 0 越相同） |

### 关于 `train_pi05.py::validate_dataset`

已按要求直接调用该函数，但该检查在数据集原有接口约定处失败：

```text
ValueError: Expected exactly these cameras:
['observation.images.left_wrist', 'observation.images.right_wrist', 'observation.images.top'];
got ['observation.images.gelsight', 'observation.images.left_wrist', 'observation.images.top']
```

这是 `train_pi05.py` 与本任务数据集定义之间的既有不兼容，不是本次 v2 标签重建引入的错误：该校验硬编码要求 `right_wrist`，而本数据集实际使用触觉相机 `gelsight`。同时，该函数还硬编码要求 14 维动作/状态，而本数据集实际为左臂 7 维。根据交接约束，本次没有修改训练脚本，也没有伪造校验输入来掩盖失败。

## 4. 输出目录与文件哈希

### v2 标签目录

本地远端路径：`~/Gelsight/dataset_lerobot/Cup_top_1216_phase_labels_v2`

- 大小：约 128 KiB
- `phases.yaml` SHA256：`1ece5e3d5f6734606ac1e49392284f9d8720eacc9c2aec6a0482829ca1ccf615`
- `phase_labels_approved.jsonl` SHA256：`7b14ce7601f4bf17489e3ace6fbc709cea361ded0ba90c531bf84b4049fb7b4e`
- `TWO_STATE.json` SHA256：`fc84ec34109b71164992bf77eb15b7622d3a442b390888379b87c8aee0c56b00`

### 21 Hz v2 数据集目录

本地远端路径：`~/Gelsight/dataset_lerobot/Cup_top_1216_phases_21hz_v2`

- 大小：约 2.7 GiB（`du -sh`）
- `meta/phase_labels.json` SHA256：`7a6db08d0b69b0424c39723f5683efff5d77b681d8637e12f15dde857e8a40d1`

## 5. Hugging Face 上传

已使用 `ShiroAkiyama` 账号成功创建并上传两个 dataset 仓库：

1. [cup_top_1216_phase_labels_v2](https://huggingface.co/datasets/ShiroAkiyama/cup_top_1216_phase_labels_v2)
   - commit：`6558b59ebfde57f20b93a141582542c9d935fdf1`
   - 文件数：4 个仓库文件（不含自动生成的 `.gitattributes` 以外的目录项说明）

2. [cup_top_1216_phases_21hz_v2](https://huggingface.co/datasets/ShiroAkiyama/cup_top_1216_phases_21hz_v2)
   - commit：`b36ce37eac51868a2efddf5ec26d9fd2f4e365b9`
   - 已包含 parquet、meta 和三路视频文件。

## 6. 清理情况

- `/tmp/v2_build/`：已删除并确认不存在。
- 远端 `Lingbot-Tactile` git 工作区：保持 clean。
- 未修改任何输入数据集、原始录制数据、标准 v1 数据集或已有 tactile 派生数据集。
- 本次没有生成新的图像/视频预览文件，因此没有新增内容需要复制到 Windows 工作区 `figure/`。

## 7. 结论

两状态 v2 标签和 21 Hz 数据集已经生成，除 `train_pi05.py` 的既有相机/维度硬编码不兼容外，交接文档要求的数据内容、标签切点、元数据、视频和逐帧数据一致性检查均已通过；两个结果已上传 Hugging Face。
