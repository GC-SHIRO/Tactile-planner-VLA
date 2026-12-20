# 子任务标注工具

局域网网页，多人一起给 LeRobot v3 数据集切分子任务。方案背景见 [doc/archive/fold_box_plan.md](../../doc/archive/fold_box_plan.md) 第 1、2 节。

**直接就地修改数据集。只能在副本上用。** 除数据集本身外不存任何东西：标注结果就是每帧的 `task_index`；编辑锁只在服务进程内存里。

## 依赖

`pyarrow`、`pandas`、`PyYAML`，lerobot 环境里都有。Python 3.10+。前端是原生 JS，不需要构建。

## 流程

以下命令按当前部署写（dobot@192.168.20.118，仓库 `~/X-Trainer-Pi05-Lerobot`，conda 环境 `xtrainer-pi05`），
在仓库根目录执行：

```bash
conda activate xtrainer-pi05
cd ~/X-Trainer-Pi05-Lerobot
ROOT=~/dataset/Box_280                         # 标注用的副本，会被就地修改
SUB=tools/subtask_annotator/subtasks.yaml      # 子任务清单

# 0. 复制数据集（原始数据不动）。Box_280 本身就是副本，备份见下方“数据集状态”
# cp -a <原始数据集> $ROOT

# 1. 写好子任务清单：可从两个示例改（区别只在 text 是英文还是中文，开始标注后不要再换）
# cp tools/subtask_annotator/subtasks.example.en.yaml $SUB   # 英文 text（推荐）
# cp tools/subtask_annotator/subtasks.example.zh.yaml $SUB   # 中文 text

# 2. 把子任务追加到 tasks.parquet（可重复执行，只追加缺少的）
python tools/subtask_annotator/annotator.py --root $ROOT --subtasks $SUB init

# 3. 启动网站，组员用 http://192.168.20.118:8765 访问（建议在 tmux 里跑）
python tools/subtask_annotator/annotator.py --root $ROOT --subtasks $SUB serve --host 0.0.0.0 --port 8765

# 3b. 远程访问（经公网服务器转发）带宽不够时：先生成低码率预览视频，再带 --preview-dir 启动
#     预览版放在数据集外面，帧数和每帧时间戳与原视频逐一校验一致；默认 360p / crf 28，体积约原来的 1/15
python tools/subtask_annotator/annotator.py --root $ROOT --subtasks $SUB preview --out ~/dataset/Box_280_preview
python tools/subtask_annotator/annotator.py --root $ROOT --subtasks $SUB serve --port 8765 --preview-dir ~/dataset/Box_280_preview

# 4. 随时查看进度、检查一致性
python tools/subtask_annotator/annotator.py --root $ROOT --subtasks $SUB verify

# 5. 全部标完后收尾：删掉原始 task，子任务按清单顺序重新编号为 0..N-1
python tools/subtask_annotator/annotator.py --root $ROOT --subtasks $SUB finalize        # 先看计划
python tools/subtask_annotator/annotator.py --root $ROOT --subtasks $SUB finalize --yes  # 执行
```

### 数据集状态（Box_280）

- 280 条 episode，480,794 帧，3 路相机（top / left_wrist / right_wrist），h264。
- **fps 已从 30 改为 21**（原始数据实测采集约 21 Hz）。只改了时间轴：`timestamp` 列、视频分段起止时间、
  timestamp 统计量、`info.json`；mp4 无损重封装为 21fps，每帧时间戳精确为 k/21，帧内容不变。
- **ep225 删掉了最后一帧**（right_wrist 视频比数据少 1 帧）：length 2274 → 2273，之后各帧全局 index 减 1，
  stats.json 重新汇总。top / left_wrist 视频里多出的那一帧留在 mp4 中，不再被引用。
- 用到的脚本：`tools/dataset_fixes/lerobot_v3_refps.py`、`tools/dataset_fixes/lerobot_v3_drop_last_frame.py`。
- 备份：`~/dataset/Box_280_fps30_bak`（改 fps 前的完整数据集，26G）、
  `~/dataset/Box_280_pre_ep225fix`（删帧前的 data + meta）。确认无误后可删除。

收尾后：

1. 清掉 HF datasets 缓存（lerobot 加载 parquet 时会缓存成 arrow，不清会读到旧的 task）。
2. 在训练环境里抽帧检查：

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("local/fold_box_subtask", root="/data/fold_box_subtask")
for i in [0, 1000, 50000, len(ds) - 1]:
    print(i, ds[i]["episode_index"].item(), ds[i]["frame_index"].item(), ds[i]["task"])
```

## 网页用法

- **列表页**：每条 episode 的状态（未标注 / 编辑中 / 已完成）、编辑人。每 10 秒自动刷新。
- **编辑页**：
  - 打开时自动加编辑锁；别人正在编辑的 episode 只能只读查看。
  - 锁 30 分钟无操作自动释放；离开页面、关闭标签页时会主动释放。
  - 没标过的 episode 是一整段、未选子任务。播放或拖动到某一步结束的位置，按 **B** 切分；新段也是未选状态。
  - 子任务由标注员自己选：按数字键 **0–9** 把当前帧所在的段设成对应 id，或者在右侧表格的下拉框里选。
    网页不假设顺序（比如 5/6 先后不固定、7/8 二选一），只提示：时长不到 1 秒的段、相邻两段子任务相同。
  - 时间轴上的竖线可以拖动微调；点击选中后按 **Delete** 删除（并入前一段）。
  - 右侧表格可以改每段的子任务、跳转、把起点设成当前帧。
  - **Ctrl+S** 保存。每段都必须选了子任务才能保存。

快捷键：空格 播放/暂停；←/→ 一帧；Shift+←/→ 一秒；B 切分；0–9 选子任务；Delete 删除边界；Ctrl+S 保存。

## 写入了什么

保存一条 episode 时（服务端全局串行，先写 `.tmp` 再原子替换）：

- `data/**/*.parquet`：这条 episode 所有帧的 `task_index`
- `meta/episodes/**/*.parquet`：这条 episode 的 `tasks` 列表（按出现顺序）

`init` / `finalize` 还会改 `meta/tasks.parquet` 和 `meta/info.json` 的 `total_tasks`。视频不动。

注意：`stats.json` 和 `meta/episodes` 里 `task_index` 这一列的统计量会过期。训练时不会用到 `task_index` 的统计量（只归一化 state/action），可以忽略。

## 已知限制 / 迁移时要核对

- 还没在真实数据上跑过。第一次用时先在一个小副本（几条 episode）上走完整流程：`init → serve 标 2 条 → verify → finalize → LeRobotDataset 抽帧`。
- 读取的 `meta/episodes` 列名：`episode_index`、`length`、`data/chunk_index`、`data/file_index`、`videos/<key>/{chunk_index,file_index,from_timestamp,to_timestamp}`。缺列会在启动时报错。
- 浏览器对 mp4 的精确跳帧可能差 1 帧，对子任务边界来说影响不大。
- `serve` 运行期间不要跑 `init` / `finalize`；改了 subtasks.yaml 要重启服务。
- 写入时如果有别的进程（比如训练）正打开同一个 parquet，Windows 上原子替换会失败；Linux 上没问题。
