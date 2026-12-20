# 交接：用"打滑起点"标签（v3）重建 Cup_top_1216 数据集

写给接手处理数据集的 agent。读完这一份就能开工，不需要回看之前的对话。

整个任务分 5 步，中间有 **3 个关卡**，每个关卡都要停下来，把结果交给用户确认后再往下走：

| 步骤 | 内容 | 关卡 |
|---|---|---|
| 1 | 写打滑起点检测器，在 94 条上校准阈值，统计误触发率 | **关卡 A**：用户确认阈值和参数 |
| 2 | 生成 v3 标签 | |
| 3 | 预览视频 | **关卡 B**：用户确认起点位置 |
| 4 | 重建 21 Hz 数据集和触觉数据集，全部校验 | **关卡 C**：用户确认删除和上传的清单 |
| 5 | 删除 v2、上传 Hugging Face、更新文档 | |

## 1. 背景

- 任务是拧杯盖：左臂单臂，左夹爪上装了一块 GelSight Mini（带点阵）。目标是让 Pi05 VLA 加上 Qwen planner，能从触觉上及时识别"已经拧紧"并停下。
- 每帧的标签只有两个状态：`continue`（0，继续拧）和 `done`（1，已拧紧，张开夹爪并停止）。
- 上一版 v2 的规则是"倒数第二次抓握（G2）的后半段 + 最后一次抓握（G1）+ 最后释放 = done"。问题是：planner 只能看触觉，而残差分析表明 **G2 和更早的抓握在触觉上分不开**（各种残差特征的 AUC 只有 0.55 到 0.6），只有 G1 里的打滑能清楚看到（0.5 秒残差 G1 对 G3 的 AUC 0.89；逐帧差的峰值在 100% 的 episode 里都是 G1 高于 G3）。标签如果要求 planner 识别它看不到的东西，训练出来只会乱猜。
- 所以 v3 改成：**done 从 G1 里打滑开始的那一帧算起**，一直到结尾。示教员本来就是在 GelSight 上看到打滑时停的，这个标签和示教行为一致。
- v3 比 v2 简单：每条 episode 只有两段 `0…0 1…1`，不再有"G2 和 G1 之间张开那段要改回 continue"的问题（done 段从 G1 里开始，之后不会再抓）。

## 2. 规则

术语：把 v1 标签里连续的 `grasp_incomplete` 和 `grasp_complete` 合并为一次抓握，即夹爪闭合区间 `[a, b)`，帧号按 42 Hz。G1 = 最后一次抓握 `[a1, b1)`，`b1` 是最后释放开始的帧。现成的合并函数见 `tools/dataset_fixes/phase_labels_two_state.py` 的 `closed_intervals`。

**残差信号**（第 1 步要实现并校准）：

```
gray(k)  = GelSight 原始图第 k 帧（42 Hz）转灰度，float32
s(k)     = mean | gray(k) - gray(k - L) |          # 整幅图的平均，L = 21 帧 = 0.5 秒
```

- 图片路径：`<raw>/<raw_dir>/gel1Img/{k+1}.jpg`，`raw_dir` 来自 `Cup_top_1216/xtrainer_sources.json` 里该 episode 的条目。`k - L < 0` 时取第 0 帧。参考实现见第 9 节。
- 不遮挡坏角（夹爪右下方有一块坏的区域，用户决定先不处理），用整幅图。

**打滑起点** `onset`：在 G1 里，跳过开头 `skip` 帧之后，`s(k)` 第一次连续 `n` 帧达到阈值 `θ` 的那一帧：

```
onset = min { k ∈ [a1 + skip, b1) : s(k), s(k+1), …, s(k+n-1) 都 ≥ θ }
```

- `skip` 的作用是避开刚夹紧时的接触瞬变（夹紧那一下图像变化很大，会被误认成打滑）。
- `θ`、`n`、`skip` 三个参数由第 1 步校准，**关卡 A 由用户拍板**。

**标签**：

| 帧范围（42 Hz） | 标签 |
|---|---|
| `[0, onset)` | continue (0) |
| `[onset, length)`，即打滑起点到 G1 结束，再加最后释放 | **done (1)** |

- 指令和 v2 完全相同，`phases.yaml` 也要和 v2 **逐字节相同**（`phases_sha256` 仍是 `1ece5e3d5f6734606ac1e49392284f9d8720eacc9c2aec6a0482829ca1ccf615`），这样下游代码完全不用改：
  - continue: `Tighten the cup lid: not tightened yet, keep tightening`
  - done: `Tighten the cup lid: tightened, open the gripper and stop`
- 做法：新脚本直接 `from phase_labels_two_state import phases_yaml` 复用，不要复制一份再改。
- 如果某条在 G1 里找不到起点：**不要自己编规则补**，列出来在关卡 A 交给用户决定（比如退回到 `a1 + skip`，或者剔除这条）。

## 3. 机器、环境和路径

- 数据都在 118 上（`ssh dobot@192.168.20.118`）。Python 用 `~/miniconda3/envs/xtrainer-pi05/bin/python`，里面有 numpy、opencv、pyyaml、pyarrow，**没有 sklearn**，统计用 numpy 自己写。
- 代码仓库：github.com/GC-SHIRO/Tactile-planner-VLA，分支 `tactile-encoder`。
  - 新代码写在 Windows 工作区 `E:\X-Trainer\VTLAs\Tactile-Encoder`（这个分支的 worktree）里。
  - 118 上的克隆 `~/Gelsight/VLA/Lingbot-Tactile` **保持干净**：只允许 `git fetch`，不要 pull、checkout，也不要在里面改文件或生成输出。
  - 在 118 上运行时，用 `git archive` 把分支最新版导出到 `/tmp` 下，再把你新写的、还没提交的脚本 `scp` 进去（见第 6 节开头）。
- 本地 Windows 的 python 有 matplotlib，可以在本地画图；118 上能不能画图先检查，不能就把数据拉回本地画。
- 磁盘：118 的 `/` 剩余一百多 GB。中间的 42 Hz 带标签数据集约 4.5 GB，21 Hz 数据集约 2.7 GB，触觉数据集约 43 MB（视频是硬链接）。

## 4. 输入（全部只读，绝对不能改）

| 路径（118 `~/Gelsight/` 下） | 内容 |
|---|---|
| `dataset_lerobot/Cup_top_1216` | 42 Hz 源数据集，95 条 episode，含 `xtrainer_sources.json` |
| `dataset_lerobot/Cup_top_1216_phase_labels` | v1 四阶段标签，人工审核并锁定：94 条通过，ep3 未通过；`phases.yaml` 的 sha256 是 `c8cd2a17…`。只用它来取抓握区间 |
| `datasets/Cup_top_1216/collect_data/` | 原始录制（GelSight 原图 `gel1Img/` 在这里） |
| `dataset_lerobot/Cup_top_1216_phase_labels_v2`、`Cup_top_1216_phases_21hz_v2`、`Cup_top_1216_phases_21hz_v2_tactile` | 当前的 v2，第 4 步拿来对照，**第 5 步经用户确认后才删** |

## 5. 输出

**代码**（写在 Windows 工作区，先不提交）：

| 文件 | 作用 |
|---|---|
| `tools/dataset_fixes/slip_onset.py` | 残差信号 `s(k)` 和起点检测函数；命令行模式做第 1 步的校准和统计。残差函数以后 planner 也要用，所以保持成一个独立、无副作用的函数 |
| `tools/dataset_fixes/phase_labels_slip.py` | v1 标签 + 原始图 → v3 标签（第 2 步）。参数 `θ`、`n`、`skip`、`L` 从命令行传，默认值等关卡 A 定了再写进去 |

两个脚本的 docstring 写清规则和用法，风格参照 `phase_labels_two_state.py`。

**118 上的新目录**（用户已批准新建；开工前必须不存在，已存在就停下来问用户，不要覆盖）：

| 路径（`~/Gelsight/dataset_lerobot/` 下） | 内容 |
|---|---|
| `Cup_top_1216_phase_labels_v3` | `phases.yaml`、`phase_labels_approved.jsonl`、`SLIP_ONSET.json` |
| `Cup_top_1216_phases_21hz_v3` | 新的**标准数据集**：21 Hz，三路视频（含 GelSight），`phase_index ∈ {0, 1}` |
| `Cup_top_1216_phases_21hz_v3_tactile` | 新的**训练用**数据集：去掉 GelSight 视频，加触觉列 |

- 中间的 42 Hz 带标签数据集、校准输出等临时文件放在 `/tmp/v3_build` 下，不放进 `~/Gelsight`。
- 生成的图和视频复制一份到 Windows 工作区的 `figure/v3_labels/` 下（`figure/` 不提交）。

## 6. 步骤

环境变量（后面的命令都用这几个）：

```bash
PY=~/miniconda3/envs/xtrainer-pi05/bin/python
DS=~/Gelsight/dataset_lerobot
RAW=~/Gelsight/datasets/Cup_top_1216/collect_data
CLONE=~/Gelsight/VLA/Lingbot-Tactile          # 只 fetch，不动工作区
W=/tmp/v3_build && mkdir -p $W/repo
git -C $CLONE fetch -q origin tactile-encoder
git -C $CLONE archive FETCH_HEAD | tar -x -C $W/repo
REPO=$W/repo                                   # 以后都在这份副本里运行
# 把本地新写的脚本拷进去（在 Windows 上执行）：
#   scp tools/dataset_fixes/slip_onset.py tools/dataset_fixes/phase_labels_slip.py dobot@192.168.20.118:/tmp/v3_build/repo/tools/dataset_fixes/
```

### 第 1 步：校准检测器 → 关卡 A

1. 对 94 条通过审核的 episode，算出每帧的 `s(k)`（42 Hz 全部帧都算，16 进程并行，参考第 9 节）。把结果存成一个文件（比如 `$W/s.npz`，按 episode 存 `s` 和抓握区间），后面扫参数只读这个文件，不用重新读图。
2. 画一张**对齐曲线图**：把 G1、G2、G3 的 `s(k)` 按抓握开始对齐（横轴是距抓握开始的秒数，0 到 3 秒），画中位数和 25% 到 75% 分位带；再画一张按 G1 结束（`b1`）对齐的。用这张图选 `skip`：接触瞬变消退之后的位置。
3. 在网格上扫参数：`skip` ∈ {0.25, 0.5, 0.75} 秒，`n` ∈ {1, 2, 3, 5} 帧，`θ` 取 G3 后半段 `s` 分布的若干个分位点（比如 80%、90%、95%、99%）再加几个固定值。每组参数统计：
   - **覆盖率**：有多少条在 G1 里找到了起点（目标接近 100%）。
   - **起点位置**：`onset - a1` 和 `b1 - onset` 的最小 / 中位 / 最大秒数。`b1 - onset` 就是 done 段在释放前的长度，太短（比如小于 0.3 秒）说明起点找得太晚。
   - **误触发率**：把同样的规则（每次抓握都跳过开头 `skip` 帧、连续 `n` 帧超过 `θ`）用在 G1 **之前**的每一次抓握上，有多少条 episode 在更早的抓握里就触发了。分别列出"在 G2 触发"和"在 G3 及更早触发"的条数。这个数是 planner 提前喊停的下限：规则自己都分不开的，planner 也很难分开。
   - 另外只做记录、不作为标准：张开夹爪的区间（两次抓握之间，以及最后释放）里 `s` 超过 `θ` 的条数。张开和松开时图像变化本来就大，planner 需要另外处理，这里只给个数。
4. 选一组推荐参数，标准依次是：覆盖率 ≥ 95%，误触发率尽量低，`b1 - onset` 不要太短。**如果没有任何一组能让误触发率低于 20%，停下来汇报，不要往下做**，说明打滑信号也不够可靠，方案需要重新讨论。
5. **关卡 A 汇报内容**：
   - 对齐曲线图和参数扫描表（只列有代表性的二三十行即可）；
   - 推荐参数及理由；
   - 推荐参数下逐条的 `onset`、`onset - a1`、`b1 - onset`，以及误触发的 episode 列表；
   - 找不到起点的 episode 列表，每条附一张 `s(k)` 曲线（标出抓握区间和阈值线），请用户决定怎么处理。

### 第 2 步：生成 v3 标签

用户确认参数后，写 `phase_labels_slip.py`：

- 输入：`--src` v1 标签目录、`--dataset` 42 Hz 源数据集（取 `xtrainer_sources.json`）、`--raw` 原始录制目录、`--out` 输出目录，加上 4 个参数。也可以加 `--signal $W/s.npz` 复用第 1 步算好的信号，但默认要能自己从图片算。
- 检查：输入 `phases_sha256` 和 v1 的 `phases.yaml` 一致；每条以 `release_end` 结尾、至少有一次抓握，和 `phase_labels_two_state.py` 相同。输出目录已存在就报错退出。
- 每行输出：两段 segment `[0, onset) continue`、`[onset, length) done`；`phases_sha256` 是新 `phases.yaml` 的；`origin` 记 `source: "slip_onset_from_gelsight"`、v1 的 sha256、四个参数值、`onset` 帧号、原来的 `origin` 和 `edited`。字段格式照 `phase_labels_two_state.py` 的 `convert_row`，保证 `tools/planner/phase_labels_to_lerobot.py` 不改就能读。
- `SLIP_ONSET.json`：生成时间、工具路径、规则说明、参数、episode 数、done 总帧数、done 时长的最小 / 中位 / 最大秒数、逐条的 `onset` / `a1` / `b1`，以及找不到起点的 episode 按用户决定怎么处理的记录。

```bash
$PY $REPO/tools/dataset_fixes/phase_labels_slip.py \
    --src $DS/Cup_top_1216_phase_labels --dataset $DS/Cup_top_1216 --raw $RAW \
    --out $DS/Cup_top_1216_phase_labels_v3 --theta <θ> --persist <n> --skip <skip> --lag 21
```

检查：`phases.yaml` 的 sha256 必须是 `1ece5e3d…`（和 v2 相同）；94 条；每条的 `onset` 和第 1 步推荐参数下算出的一致。

### 第 3 步：预览视频 → 关卡 B

- 挑 6 条：`onset - a1` 最小和最大的各 1 条、`b1 - onset` 最短的 1 条、有误触发的 1 条（如果有）、随机 2 条。如果有找不到起点、按用户规则补的，也各挑 1 条。
- 每条做一个视频：左边 top 相机，中间 GelSight 原图，右边 GelSight 残差图（`128 + 4·(gray(k) - gray(k - L))`，截断到 0 到 255）；下方一条时间轴，画 `s(k)` 曲线、阈值线、抓握区间，以及 continue / done 色带，竖线标当前帧。
- 视频从 G1 开始前 2 秒播到结尾，原速播一遍，再以 1/3 速度重放 `onset` 前后各 1 秒。42 Hz 原图生成，输出 mp4。
- 拷到 Windows `figure/v3_labels/`，交给用户看起点对不对。**用户确认后再往下做。**

### 第 4 步：重建数据集并校验 → 关卡 C

```bash
# 1) 把 v3 标签写进 42 Hz 数据集（ep3 未通过审核，会被删掉）
PYTHONPATH=$REPO/src $PY $REPO/tools/planner/phase_labels_to_lerobot.py \
    --root $DS/Cup_top_1216 --labels $DS/Cup_top_1216_phase_labels_v3 \
    --output $W/Cup_top_1216_phases_v3 --repo-id ShiroAkiyama/cup_top_1216_phases_v3

# 2) 降到 21 Hz，约 7 分钟，后台运行并写日志；可以先用 --limit 2 输出到 /tmp 试跑
PYTHONPATH=$REPO/src nohup $PY $REPO/tools/dataset_fixes/lerobot_v3_downsample.py \
    --root $W/Cup_top_1216_phases_v3 --output $DS/Cup_top_1216_phases_21hz_v3 \
    --repo-id ShiroAkiyama/cup_top_1216_phases_21hz_v3 > $W/downsample.log 2>&1 &

# 3) 触觉派生数据集，约 1 分钟
PYTHONPATH=$REPO/src:$REPO $PY $REPO/scripts/xtrainer/add_tactile_to_dataset.py \
    --src $DS/Cup_top_1216_phases_21hz_v3 --raw $RAW \
    --out $DS/Cup_top_1216_phases_21hz_v3_tactile --workers 16
```

**校验（必须全部通过）**，对照 v2：

1. `Cup_top_1216_phases_21hz_v3`：`fps` = 21，94 条 episode，总帧数 67,650，每条长度和 v2 逐条相同。
2. `observation.state`、`action`、`timestamp`、`frame_index`、`episode_index`、`task_index` 和 v2 逐帧完全相同（bit-identical）。
3. `meta/phase_labels.json`：episode 映射（新编号到源编号、原始录制目录）和 v2 一致，`phases_sha256` 是 `1ece5e3d…`，`removed_source_episodes` 是 `[3]`。
4. `phase_index` 只取 0 和 1，每条恰好是 `0…0 1…1` 两段，最后一帧是 1。
5. 切点：21 Hz 第 t 帧对应 42 Hz 第 2t 帧，所以 42 Hz 下从 `onset` 开始的 done，在 21 Hz 下从 `ceil(onset / 2)` 开始。94 条逐条和 `SLIP_ONSET.json` 比对，全部一致。另外逐条检查：v3 的 done 起点不早于 v2 第二段 done 的起点（即 G1 开始），不晚于 G1 结束。
6. 视频：三路视频都能解码，帧数等于数据行数。逐个视频文件和 v2 比 sha256：标签不影响视频，预计完全相同。
   - 已知问题：上一次降采样时 `observation.images.top/chunk-000/file-004.mp4` 少编了 1 帧，当时在输出里补帧重新编码修好了（v2 的这个文件就是修好后的）。如果这次又出现，用 v2 的同名文件替换，再核对帧数和 sha256，并在汇报里写明。
   - 其他任何视频和 v2 不同，停下来汇报，不要自己修。
7. `Cup_top_1216_phases_21hz_v3_tactile`：`observation.tactile.gelsight` 和 v2_tactile 逐帧完全相同；其余列和 `_21hz_v3` 相同；视频是指向 `_21hz_v3` 的硬链接（不是指向 v2，否则删 v2 时会出问题，用 `stat` 看 inode 确认）。
8. 用 `$REPO/scripts/xtrainer/train_pi05.py` 里的 `validate_dataset` 校验 `_v3_tactile`，不带触觉和带触觉两种都要通过。带 GelSight 视频的 `_21hz_v3` 会被拒绝，这是预期行为，不用校验它。
9. `phase_index` 各取值的帧数，和 v2（0: 60942，1: 6708）一起列出来。

**关卡 C 汇报内容**：上面 9 项的结果；然后列出第 5 步要删除的完整路径和大小、要上传的 Hugging Face 仓库名，请用户确认：

- 上传仓库的可见性（v2 的两个仓库目前是公开的）；
- Hugging Face 上 v2 的两个仓库（`ShiroAkiyama/cup_top_1216_phase_labels_v2`、`ShiroAkiyama/cup_top_1216_phases_21hz_v2`）是否一起删掉。

### 第 5 步：删除 v2、上传、更新文档

用户在关卡 C 确认后：

1. **上传 Hugging Face**（数据集类型），仓库名：
   - `ShiroAkiyama/cup_top_1216_phase_labels_v3` ← `Cup_top_1216_phase_labels_v3`
   - `ShiroAkiyama/cup_top_1216_phases_21hz_v3` ← `Cup_top_1216_phases_21hz_v3`
   - `ShiroAkiyama/cup_top_1216_phases_21hz_v3_tactile` ← `Cup_top_1216_phases_21hz_v3_tactile`
   - 用 `huggingface-cli upload <repo> <目录> . --repo-type dataset`，可见性按用户的决定。118 上没有登录凭据或没有这个命令时，把命令交给用户执行，不要自己安装或登录。
   - 上传后检查文件数和总大小与本地一致。
2. **删除 118 上的 v2**（只删这三个，删前再 `ls` 确认一次路径）：
   - `$DS/Cup_top_1216_phase_labels_v2`
   - `$DS/Cup_top_1216_phases_21hz_v2`
   - `$DS/Cup_top_1216_phases_21hz_v2_tactile`
   - 删完再跑一次第 4 步第 6、7 项里的视频解码和硬链接检查，确认 v3 不受影响。
   - Hugging Face 上 v2 仓库按关卡 C 的回答处理。
3. **更新文档**（在 Windows 工作区里改，先不提交）：
   - `README.md` 5.3 节：规则改成"done 从最后一次抓握里打滑开始"，写上参数，链接改到本文档；5.4 节表格换成 v3 三个目录。
   - `doc/tactile_next_plan.md` 的 A6 段：加一段 v3 的进展，日期写当天。
   - 全仓库搜 `_v2`、`phase_labels_v2`、`phases_21hz_v2`，凡是指向数据集路径的改成 v3。`doc/archive/` 下的文件不改。
   - 把 `tools/dataset_fixes/phase_labels_two_state.py` 的 docstring 开头加一句"已被 phase_labels_slip.py 取代"，代码不改（`phase_labels_slip.py` 还要从它导入 `phases_yaml`）。
   - 本文档完成后移到 `doc/archive/`，在 `doc/archive/README.md` 的索引里加一行，修好文档里的相对链接（归档目录下要多一层 `../`）。
4. 清理：删除 118 上的 `/tmp/v3_build`。`/tmp/res_chk` 是之前残差分析留下的，也一起删。

## 7. 限制

- 第 4 节的只读输入一律不改。`~/Gelsight` 下除了第 5 节的三个新目录，以及关卡 C 确认后删除的 v2 三个目录，不新建也不删除任何东西。
- 每个关卡都必须等用户明确确认。删除和上传只在关卡 C 确认之后做。
- 不碰机器人硬件、相机和正在运行的进程（采集 TUI `run_tui.py`、ROS 节点等）。
- 不在 118 上执行 `pip install`、下载或登录。缺什么就把命令交给用户执行。
- 不提交、不推送 git，除非用户明确要求。新代码和文档改动做完后列出 diff 等用户决定。
- 不修改 `tools/phase_annotator/`、`configs/xtrainer/tactile.json`（它的 sha256 记在数据集里），也不修改 `phase_labels_to_lerobot.py`、`lerobot_v3_downsample.py`、`add_tactile_to_dataset.py` 的逻辑。脚本有问题就停下来汇报。
- 用户的邮箱等个人信息不要写进任何外部请求或上传的文件。

## 8. 最后汇报

- 每一步的命令和关键输出（episode 数、帧数、sha256、参数）。
- 第 4 步 9 项校验的结果，失败的附具体数字。
- Hugging Face 三个仓库的链接和可见性；删除了哪些目录；新目录的大小；`/tmp` 清理情况。
- 新增和修改的文件列表（代码、文档），以及 `figure/v3_labels/` 下的图和视频。

## 9. 参考：残差的读取方式

下面是之前残差分析里读图和算残差的写法（去掉了统计部分），`s(k)` 按这个口径实现，结果才能和之前的数字对得上：

```python
CLOSED = ("grasp_incomplete", "grasp_complete")
v1 = {row["dataset"]["episode"]: row for row in phase_labels_approved_jsonl}       # 键是源 episode 编号
raw_dir = {int(e["episode_index"]): e["raw_dir"]
           for e in json.load(open(DS / "Cup_top_1216/xtrainer_sources.json"))["episodes"]}

def gray(raw_ep_dir, k):   # 42 Hz 第 k 帧
    img = cv2.imread(str(Path(raw_ep_dir) / "gel1Img" / f"{max(k, 0) + 1}.jpg"))
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

s_k = np.abs(gray(d, k) - gray(d, k - 21)).mean()
```

- 之前的分析在每次抓握后半段上，0.5 秒残差 G1 对 G3 的 AUC 是 0.89；G2 对 G3 只有 0.56。第 1 步的对齐曲线应当能看出同样的趋势，差很多就先查读图口径。
- 之前统计的抓握时长中位数：G1 约 1.6 秒，G2 到 G4 约 2.1 秒。G1 比较短，所以 `skip` 不能太大。
