# 交接：用两状态标签（v2）重建 Cup_top_1216 数据集

写给接手处理数据集的 agent。读完这一份就能开工，不需要回看之前的对话。

## 1. 背景

- 任务是拧杯盖：左臂单臂，左夹爪上装了一块 GelSight Mini。目标是让 Pi05 VLA 加上 Qwen planner，能从触觉上及时识别"已经拧紧"并停下。
- 原来的阶段标签（`planner_phase/v1`，4 个阶段）是按夹爪开合自动生成的，含义有歧义，所以改成**两状态**：`continue`（继续拧）和 `done`（已拧紧，张开夹爪并停止）。
- v2 标签直接由 v1 标签机械推导，不需要人工判断。用户已经看过预览视频和差分图，确认规则没问题。

## 2. 规则（已由用户确认）

每条 episode 内，把夹爪闭合区间（v1 里连续的 `grasp_incomplete` 和 `grasp_complete`）记为一次抓握。G2 = 倒数第二次抓握，G1 = 最后一次抓握。

| 帧范围 | 标签 |
|---|---|
| `[0, mid(G2))` | continue (0) |
| `[mid(G2), end(G2))`，即 G2 的后半段 | **done (1)** |
| `[end(G2), start(G1))`，G2 和 G1 之间夹爪张开的那段 | continue (0) |
| `[start(G1), length)`，G1 全程加上最后释放 | **done (1)** |

- `mid(G2) = start + (end - start) // 2`，按 42 Hz 帧号计算。
- G2 和 G1 之间张开的那段**必须是 continue**。原因：Pi05 没有记忆，如果张开的夹爪被标成"停"之后又去抓，会学成"听到停还继续抓"。
- 依据：示教员是在 GelSight 上看到盖子打滑时停的，而实际上倒数第二次拧到一半时盖子就已经紧了（用户在录像上核对过）。
- 两个状态对应的指令：planner 输出它，同时它也会替换 Pi05 的任务文字（后面的步骤才用到，本次不做）。
  - continue: `Tighten the cup lid: not tightened yet, keep tightening`
  - done: `Tighten the cup lid: tightened, open the gripper and stop`

## 3. 机器、环境和路径

- 数据都在 118 上（`ssh dobot@192.168.20.118`），Python 用 `~/miniconda3/envs/xtrainer-pi05/bin/python`。
- 代码仓库：github.com/GC-SHIRO/Tactile-planner-VLA，分支 `tactile-encoder`。118 上的克隆在 `~/Gelsight/VLA/Lingbot-Tactile`，**保持干净，不要在里面改文件或生成输出**。需要改脚本或放临时文件时，复制到 `/tmp/<你的目录>` 里做。
- 用到的脚本：

| 脚本 | 状态 | 作用 |
|---|---|---|
| `tools/dataset_fixes/phase_labels_two_state.py` | 已提交（`tactile-encoder` 分支 12de36a） | v1 标签转 v2 标签 |
| `tools/planner/phase_labels_to_lerobot.py` | 已提交 | 把标签写进 LeRobot 数据集，生成 `phase_index` 列 |
| `tools/dataset_fixes/lerobot_v3_downsample.py` | 已提交 | 42 Hz 降到 21 Hz |
| `scripts/xtrainer/add_tactile_to_dataset.py` | 已提交 | 生成触觉派生数据集（第 7 节，可选） |

- 后面三个脚本需要 lerobot 源码，运行时设 `PYTHONPATH=<仓库副本>/src`，可以直接用克隆里的 `src`，只读不改。
- 磁盘：`/` 剩余约 173 GB。输出 21 Hz 数据集约 2.7 GB，中间的 42 Hz 带标签数据集约 4.5 GB。

## 4. 输入（全部只读，绝对不能改）

| 路径（`~/Gelsight/` 下） | 内容 |
|---|---|
| `dataset_lerobot/Cup_top_1216` | 42 Hz 源数据集，95 条 episode，含 `xtrainer_sources.json` |
| `dataset_lerobot/Cup_top_1216_phase_labels` | v1 标签，已锁定、人工审核过：94 条通过，ep3 未通过；`phases.yaml` 的 sha256 是 `c8cd2a17…` |
| `dataset_lerobot/Cup_top_1216_phases_21hz` | 现行标准数据集（v1 标签），94 条 episode，67,650 帧，21 Hz，用来对照 |
| `dataset_lerobot/Cup_top_1216_phases_21hz_tactile` | 由标准数据集派生的触觉数据集，不要动 |
| `datasets/Cup_top_1216/collect_data/` | 原始录制，不要动 |

## 5. 输出（用户已批准新建这两个目录）

| 路径（`~/Gelsight/dataset_lerobot/` 下） | 内容 |
|---|---|
| `Cup_top_1216_phase_labels_v2` | v2 标签：`phases.yaml`、`phase_labels_approved.jsonl`、`TWO_STATE.json` |
| `Cup_top_1216_phases_21hz_v2` | 21 Hz 数据集，`phase_index ∈ {0, 1}` |

- 中间的 42 Hz 带标签数据集放在 `/tmp` 下，验证通过后删掉。不要放进 `~/Gelsight`。
- 两个输出目录在开工前必须不存在。如果已经存在，停下来问用户，不要覆盖。
- **不要推送到 Hugging Face**（不要加 `--push`）。`--repo-id` 只是本地元数据里记录的名字。

## 6. 步骤

```bash
PY=~/miniconda3/envs/xtrainer-pi05/bin/python
REPO=~/Gelsight/VLA/Lingbot-Tactile          # 只读使用
W=/tmp/v2_build && mkdir -p $W
DS=~/Gelsight/dataset_lerobot
# 克隆停在较早的提交上（还没有转换脚本）。不要在克隆里 git pull，从 GitHub 取单个文件放到 $W：
git -C $REPO fetch -q origin tactile-encoder && git -C $REPO show FETCH_HEAD:tools/dataset_fixes/phase_labels_two_state.py > $W/phase_labels_two_state.py

# 1) v1 标签转 v2 标签
$PY $W/phase_labels_two_state.py --src $DS/Cup_top_1216_phase_labels --out $DS/Cup_top_1216_phase_labels_v2

# 2) 把 v2 标签写进 42 Hz 数据集（ep3 未通过审核，会被删掉）
PYTHONPATH=$REPO/src $PY $REPO/tools/planner/phase_labels_to_lerobot.py \
    --root $DS/Cup_top_1216 --labels $DS/Cup_top_1216_phase_labels_v2 \
    --output $W/Cup_top_1216_phases_v2 --repo-id ShiroAkiyama/cup_top_1216_phases_v2

# 3) 降到 21 Hz，约 7 分钟，建议后台运行并写日志
PYTHONPATH=$REPO/src nohup $PY $REPO/tools/dataset_fixes/lerobot_v3_downsample.py \
    --root $W/Cup_top_1216_phases_v2 --output $DS/Cup_top_1216_phases_21hz_v2 \
    --repo-id ShiroAkiyama/cup_top_1216_phases_21hz_v2 > $W/downsample.log 2>&1 &
```

- 118 克隆的提交较早。先用 `git -C $REPO diff HEAD FETCH_HEAD -- tools/planner/phase_labels_to_lerobot.py tools/dataset_fixes/lerobot_v3_downsample.py src/` 确认这两个脚本和 lerobot 源码没有变化；有变化就把 `FETCH_HEAD` 的版本用 `git show` 取到 `$W` 下运行，不要在克隆里 checkout 或 pull（`git fetch` 只更新远程引用，不动工作区，可以执行）。
- 第 1 步的预期输出：94 条 episode，`done_frames` 13429，done 时长 2.24 / 3.38 / 5.64 秒（最小 / 中位 / 最大），新的 `phases_sha256` = `1ece5e3d5f6734606ac1e49392284f9d8720eacc9c2aec6a0482829ca1ccf615`。数字对不上就停下来汇报。
- 第 3 步可以先用 `--limit 2 --output /tmp/...` 试跑一次。

## 7. 验证（必须全部通过）

对比 `Cup_top_1216_phases_21hz_v2` 和标准数据集 `Cup_top_1216_phases_21hz`：

1. `fps` = 21，episode 数 = 94，总帧数 = 67,650，每条 episode 的长度逐条相同。
2. `observation.state`、`action`、`timestamp`、`frame_index`、`episode_index`、`task_index` 逐帧完全相同（bit-identical）。
3. `meta/phase_labels.json` 里的 episode 映射（新编号到源编号、原始录制目录）和标准数据集一致。`phases_sha256` 是上面那个新值，`removed_source_episodes` 是 `[3]`。
4. `phase_index` 只取 0 和 1。每条 episode 恰好是 `0…0 1…1 0…0 1…1` 四段，最后一帧是 1。
5. 切点对得上：21 Hz 第 t 帧对应 42 Hz 第 2t 帧，所以 42 Hz 下从第 s 帧开始的段，在 21 Hz 下从 `ceil(s / 2)` 开始。拿 `Cup_top_1216_phase_labels_v2/phase_labels_approved.jsonl` 里每条的 3 个切点，换算后和 `phase_index` 的变化位置逐条比对，94 条全部一致。另外逐条检查：第二段 done 的起点，等于标准数据集里最后一段闭合（v1 `phase_index` ∈ {0,1}）的起点。
6. 视频：三路视频（top、left_wrist、gelsight）可以解码，帧数和数据行数一致，抽几帧和标准数据集比较，MAE 应当很小（两边都是同一源重新编码，预计 0 到 3 灰度级）。
7. 用 `scripts/xtrainer/train_pi05.py` 里的数据集校验（`validate_dataset`）跑一遍，不能报错。

## 8. 可选：触觉派生数据集（**先问用户，同意后再做**）

如果用户要 v2 版的触觉数据集，命令如下：

```bash
PYTHONPATH=$REPO/src:$REPO $PY $REPO/scripts/xtrainer/add_tactile_to_dataset.py \
  --src $DS/Cup_top_1216_phases_21hz_v2 --raw ~/Gelsight/datasets/Cup_top_1216/collect_data \
  --out $DS/Cup_top_1216_phases_21hz_v2_tactile --workers 16
```

验证方法：`observation.tactile.gelsight` 应当和现有的 `Cup_top_1216_phases_21hz_tactile` 逐帧完全相同，因为触觉只取决于原始图片，和标签无关。

## 9. 限制

- 上面列出的只读输入一律不改。除了第 5 节的两个目录（以及用户同意后第 8 节的目录），`~/Gelsight` 下不新建也不删除任何东西。
- 不碰机器人硬件、相机和正在运行的进程（采集 TUI `run_tui.py`、ROS 节点等）。
- 不在 118 上执行 `pip install` 或任何下载。缺依赖就把命令交给用户，由用户自己执行。
- 不推送 Hugging Face，不提交、不推送 git，除非用户明确要求。
- 不修改 `tools/phase_annotator/`。不修改上面任何脚本的逻辑。如果脚本有问题，停下来汇报。
- 生成的图和视频复制一份到 Windows 工作区的 `figure/` 下。
- 完成后删除 `/tmp/v2_build`。`/tmp/te_p2` 是之前预览留下的，也可以一起删。

## 10. 完成后汇报

- 每一步的命令和关键输出（episode 数、帧数、sha256）。
- 第 7 节每一项的结果，失败的附上具体数字。
- 两个输出目录的大小，`/tmp` 清理的情况。
