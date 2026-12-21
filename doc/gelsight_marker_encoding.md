# GelSight 标记点编码：RGB → 每点 (dx, dy, Z)

本文记录把 GelSight Mini 的 RGB 画面编码成"每个标记点三个数"的做法。它是 [触觉接入计划](archive/tactile_integration.md)（已归档，实现结果见 [触觉接入报告](tactile_integration_report.md)）里"触觉量"的来源。数据集转换（`scripts/xtrainer/add_tactile_to_dataset.py`、`convert_raw_to_lerobot.py --tactile`）、真机客户端（`deploy/xtrainer/real/hardware/tactile.py`）和这些工具用的是同一份实现（`deploy/xtrainer/real/hardware/gelsight_markers.py`）。本文里的"计划第 N 节"指归档的那份计划。

编码本身在 `deploy/xtrainer/real/hardware/gelsight_markers.py`：标记点检测、点阵拟合（`check_reference` 要求 7×9、63 个点）、跟踪、Z，以及按 `tactile.json` 换成存储单位的 `load_contract` / `to_stored`。只依赖 numpy 和 opencv。工具在 `tools/gelsight_visualize/`：

| 文件 | 作用 | 依赖 |
| --- | --- | --- |
| `markers.py` | 解码数据集视频；编码部分从上面的共用模块转出 | numpy、opencv、av、pandas |
| `extract.py` | 命令行：随机抽样或整条 episode，输出 `.npz` | 同上（`xtrainer-pi05` 环境） |
| `plot_samples.py` | 抽样结果画成网格图 | numpy、matplotlib |
| `render_video.py` | 整条 episode 渲染成视频 | numpy、matplotlib、ffmpeg（libx264） |

解码和画图分成两步，是因为 `xtrainer-pi05` 环境里没有 matplotlib。中间文件是 `.npz`，与 numpy 版本无关。

## 1. 数据来源

数据集是 `dobot@192.168.20.118:~/Gelsight/dataset_lerobot/Cup_top_1216`（LeRobot v3.0，95 条 episode，7 维左臂，`fps=42`）。GelSight 画面在 `observation.images.gelsight` 视频里。现在的标准数据集是 `Cup_top_1216_phases_21hz_v3`（加了两状态 v3 标签、剔除 episode 3、已降到 21 Hz；之前的四阶段 `Cup_top_1216_phases_21hz` 和两状态 v2 帧完全相同，都已删除），本文的统计和图仍来自 `Cup_top_1216`，编码流程对两者相同。

这一路画面经过了三步处理：

1. **采集**（`X-Trainer-Data-tui/dobot_control/cameras/gelsight_camera.py`）：GelSight Mini 是免驱 USB 摄像头，输出 MJPG 3280×2464。四边各裁 1/7（同 gsrobotics 的 `resize_crop_mini`），缩放到 320×240，存成质量 95 的 JPEG。控制循环不限速（约 42 Hz），每次录制取最新一帧。
2. **转换**（`~/Gelsight/convert/convert_screw_to_lerobot.py`）：JPEG 重新编码成 h264 视频（yuv420p，crf 18）。
3. **抽帧**：按计划用 21 Hz，也就是只取 episode 内的偶数帧号（`STEP = 2`）。

这三步带来两个已知问题：

- **重复帧**：按原始 JPEG 的哈希统计，GelSight 实际只有约 18.8 Hz 不同的图像，每张在 42 Hz 下重复 2 到 3 次。降到 21 Hz 后（偶数帧，各版 21 Hz 数据集相同），15.1% 的 GelSight 帧与上一帧完全相同（每条 episode 12% 到 17.5%），另有约 5% 的不同图像落在奇数帧上被丢掉。重复帧的位移变化为 0，逐帧跟踪可以直接处理。
- **两次有损压缩**：JPEG 之后又转 h264，这抬高了 Z 的噪声底线。

## 2. 编码流程

### 2.1 参考帧和点位（每条 episode 一次）

每条 episode 的第 0 帧当作无接触参考帧 `I0`。

标记点是暗斑。灰度图减去大尺度高斯背景，比背景暗 18 以上的像素判为标记点，开运算后取连通域：

```python
grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
background = cv2.GaussianBlur(grey, (0, 0), BG_SIGMA)          # BG_SIGMA = 12
mask = ((background - grey) > DARK_DELTA).astype(np.uint8)       # DARK_DELTA = 18
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
keep = [i for i in range(1, n) if 25 <= stats[i, cv2.CC_STAT_AREA] <= 500]
```

坏角里的反光会被误检成一个额外的斑点。所以接着拟合点阵：

1. 把斑点的 x、y 坐标各自聚类成列和行，间隔大于 12 px 就分成新的一组，少于 3 个斑点的组丢掉。
2. 每个"行×列"格点只保留离它最近、且距离小于 10 px 的那个斑点。

结果是 9 列 × 7 行 = 63 个点，点序先行后列，从左上角开始。坏角里那个真实的左上角标记点 (row 0, col 0) 保留，反光斑点被去掉。

```python
xs, ys = _cluster(blobs[:, 0]), _cluster(blobs[:, 1])
for p in blobs:
    col, row = int(np.abs(xs - p[0]).argmin()), int(np.abs(ys - p[1]).argmin())
    err = float(np.hypot(xs[col] - p[0], ys[row] - p[1]))
    if err < LATTICE_TOL and ((row, col) not in best or err < best[(row, col)][0]):
        best[(row, col)] = (err, p)
```

点阵间距 `pitch_px` 取相邻行、列间距的中位数。这批数据里是 **32.1 px**，标记点的实际间距是 **1.8 mm**，所以：

```
mm_per_px = 1.8 / 32.1 ≈ 0.056 mm/px
```

这个换算只对胶面平面方向（dx、dy）有效。

### 2.2 每一帧：(dx, dy)

用金字塔 LK 光流（窗口 31，3 层）把 63 个参考中心从 `I0` 跟踪到当前帧。跟踪结果在 6 px 内有检测到的斑点时，吸附到斑点质心上：

```python
tracked, status, _ = cv2.calcOpticalFlowPyrLK(g0, g1, ref.centers.astype(np.float32).reshape(-1, 1, 2), None,
                                              winSize=(31, 31), maxLevel=3, ...)
if d[j] < SNAP_RADIUS:            # SNAP_RADIUS = 6
    p = cur_blobs[j]
values[i, :2] = p - ref.centers[i]
```

`dx, dy` 的单位是像素，x 向右、y 向下，乘以 `mm_per_px` 就是毫米。它反映胶面的切向位移，也就是剪切、滑移和扭转。跟踪失败时值为 NaN。

### 2.3 每一帧：Z

逐像素计算 RGB 差的模长 `‖I − I0‖`。参考帧和当前帧的标记点像素都要排除（膨胀 3 px），否则标记点一移动就会产生假的亮度差。然后以参考中心为中心取 33×33 的格子，剩下像素的平均值就是 Z：

```python
diff = np.linalg.norm(rgb.astype(np.float32) - ref.frame.astype(np.float32), axis=2)
excluded = cv2.dilate(np.maximum(ref_mask, cur_mask), np.ones((7, 7), np.uint8)) > 0
cell = diff[y0:y1, x0:x1][~excluded[y0:y1, x0:x1]]
values[i, 2] = cell.mean()
```

Z 的单位是灰度级，理论范围 0 到约 441，没有物理单位。GelSight 靠侧向彩色照明成像，颜色变化编码的主要是**表面坡度**，不是压入深度。

### 2.4 输出

每帧得到 `values`，形状 `(63, 3)`，含义是 `[dx_px, dy_px, Z]`，点序同 2.1。

`.npz` 里的字段：

- 逐帧：`episode`、`frame`、`rgb`、`values`、`diff`（float16，标记点像素为 NaN）、`centers`、`cells`、`pitch_px`
- 常量：`src_fps`、`step`、`pitch_mm`

## 3. 在 Cup_top_1216 上看到的结果

抽样：随机种子 0，episode 5、33、49、53、65，每条在 21 Hz 网格上取 2 个时刻。另外渲染了 episode 53 的整条视频。

| 状态 | 位移 | Z |
| --- | --- | --- |
| 无接触 | 0.2 到 0.4 px（约 0.01 到 0.02 mm） | 中位数约 2.7，是噪声底线 |
| 接触 | 平均 3 到 10 px（约 0.2 到 0.6 mm），方向整齐 | 中位数约 14，接触带 25 到 30 |

episode 53 全程是 9 个"抓—拧—松"循环，每个约 4 s：

- **Z 基本就是接触开关**：一接触就从约 2.7 跳到约 14，接触期间几乎是平的，松开立刻回落。
- **位移随拧的过程逐渐累积**：峰值从约 0.2 mm 涨到约 0.6 mm，松开时归零。

所以在这个任务里，(dx, dy) 带的是拧的过程信息，Z 主要只区分接不接触。

## 4. 已知限制

1. **深压时跟踪错配**：跟踪是从 `I0` 一步到位。episode 33 第 1606 帧胶面被压得很深，有几个点被错配到相邻标记点，最大位移读成 47 px。正式转换应改为在 42 Hz 下逐帧累积跟踪，并在无接触时回零，避免累积漂移。
2. **坏角**：只影响左上角那个点的 Z，它比噪声底线高 2 到 3 倍（约 5 到 10），对位移几乎没有影响。整个数据集里这个角的状态一致，可以给这个点单独减一个固定的 Z 偏置，训练和真机用同一个值。
3. **Z 混入剪切**：纯剪切时胶面整体平移也会改变明暗，例如 episode 33 第 622 帧，整片 Z 都升到约 14。所以 Z 不能单独当作法向量使用。
4. **参考帧依赖第 0 帧**：如果某条 episode 开头已经接触，或者光照有漂移，整条的零点都会偏。之前说"95 条首帧一致（平均偏差约 1 个灰度级）"不对。传感器预热时图像会漂移：用第 0 条 episode 的首帧当参考，后面各条首帧的 Z 会逐渐上升，第 16 条约 6，之后稳定在 7 到 7.5。原因是前约 25 分钟红色通道下降了约 6.3 个灰度级。数据集每条 episode 都用自己的首帧当参考，所以不受影响；真机必须每条 episode 重新采参考帧，见计划第 4 节"零点"一行。
5. **压缩噪声**：从 `collect_data` 的原始 JPEG 直接提取可以少一次压缩，但那里的帧率是 42 Hz，同样要隔帧取。
6. **滑移**：每条 episode 的最后一次拧紧大多会滑移。两张 GelSight 图之间标记点可能移动超过半个点距（约 0.9 mm），按最近点匹配会配到相邻的点上，这一段的 dy 读成约 −7 到 −12 px（12 条抽查 episode 全部如此）。逐帧跟踪也解决不了这种跳变，需要稠密光流补充或把它标记为滑移。这一段的 Z 仍可用。
7. **拧紧时的剪切方向**：从接触稳定到转到最大角度，标记点平均位移 dx、dy 都为正、大小相近，方向约 45°（114 次拧紧里 90% 以上如此）。dy 是拧紧扭矩带来的横向剪切，随瓶盖越拧越紧而增大；dx 是沿手指朝根部的分量，来源还没有解释清楚。

## 5. 与 LingBot-Touch 的关系

LingBot-Touch 的视觉触觉分支预训练时只见过标量 Z（XY 为 0），而这个任务的主要信息在 (dx, dy)。建议的做法：

- 数据集按 `(63, 3)` 存 `[dx_mm, dy_mm, Z]`。
- 对比了两种接法：只送 Z 走 `visuotactile`，以及送三轴走 `magnetic`。结果选三轴走 `magnetic`，它在判断一次拧紧是否结束、阶段分类和预测关节 6 转速上都比只送 Z 好，转速这一项差距最大（R² 0.759 对 0.665）。数字和做法见计划第 4 节"信号"一行，脚本是 `tools/gelsight_visualize/modality_probe.py`。
- 量程：dx、dy 可以按毫米定一个固定值（例如 ±1 mm 对应 ±1）；Z 只能按数据定（例如取接触帧的 p99）。

对齐到 LingBot-Touch 的参数（LingBot-Touch 官方没有 GelSight 适配，这些是我们自己定的）见 `configs/xtrainer/tactile.json` 草稿和计划第 4 节。要点：

- **朝向**：原始图像顺时针转 90° 为正视图，正视图的上（原图 −x）指向夹爪尖端，右（原图 −y）是从上往下看的顺时针方向。图像没有镜像，不需要左手镜像，只用一个纯旋转：规范 x = 原图 +y、规范 y = 原图 −x、z = 相机视线方向，信号 `[X, Y, Z] = [dy_mm, −dx_mm, Z]`。依据是坏角位置（原图左上角，实物上正对胶面、指尖朝下时在右下方）和拧紧时标记点往原图 +y 移动。
- **点位**：用 1.8 mm 名义点阵，按模态取指尖半径 12.2 mm（`visuotactile`）或 10.2 mm（`magnetic`），使点间距与对应的 96 点参考布局一致。
- **无关项**：手指槽和平移不影响 latent（RoPE 是相对编码，单指时手指编号之差恒为 0）。

## 6. Z 的零点和量程

`tools/gelsight_visualize/z_stats.py` 在 `Cup_top_1216_phases_21hz`（四阶段标签，帧与现在的 v3 相同）全部 94 条 episode、67,650 帧上统计 Z，从原始 JPEG（`--source raw`）和数据集视频各算一遍。在 118 上用 16 个进程，约 1 分钟跑完；另一次独立复算的结果完全一致。

- **帧的选取**：无接触帧是阶段 2/3、夹爪大于 0.9、离阶段切换至少 10 帧、并排除第 0 帧，共 14,687 帧；接触帧是阶段 0/1、夹爪小于 0.5、同样留 10 帧余量，共 13,555 帧。余量取 10 帧，是因为 Z 在阶段切换后要滞后才反应：松开时中位数 4 帧，抓握时中位数 5 帧，最多 9 帧。
- **Z 不依赖跟踪**：Z 只用参考中心和两帧各自检测到的标记点掩码，深压和滑移时的跟踪错配不影响 Z。
- **重复帧**：去掉 15.1% 的重复帧后，所有数字变化都不超过 0.03。

| 项 | 原始 JPEG | 数据集视频 |
| --- | --- | --- |
| 无接触基线（62 个非坏角点合并后的中位数） | 2.43 | 3.01 |
| 坏角点基线 / 偏置 | 4.74 / 2.32 | 5.13 / 2.12 |
| 死区（软阈值，坏角点单独 3.0） | 1.5 | 1.5 |
| 无接触非零比例（63 个点都用死区 1.5） | 0.07% | 0.17% |
| 接触帧非零比例 | 85.9% | 85.0% |
| 接触非零点 p99 → `s_z` | 25.2 → 36 | 24.0 → 34 |

契约采用原始 JPEG 这一列：转换用的就是这些图像，它们在 episode 之间也更稳定（各点基线在 episode 之间的标准差 0.08，视频是 0.23）。视频多一次有损压缩，噪声底线高约 0.6。各点基线在 1.86 到 2.98 之间，差异真实且稳定，但都落在死区之内，所以用一个全局基线加坏角偏置。坏角点噪声更大：死区 1.5 时它在无接触帧里有 2.3% 非零，其余 62 个点只有 0.03%；它的残差 p99.9 约 2.96，所以单独取 3.0。

## 7. 复现

在远端机器上，从本仓库根目录运行：

```bash
R=~/Gelsight/dataset_lerobot/Cup_top_1216
conda activate xtrainer-pi05
python tools/gelsight_visualize/extract.py samples --root $R --out /tmp/gel/samples.npz --seed 0
python tools/gelsight_visualize/extract.py episode --root $R --out /tmp/gel/ep53.npz --episode 53
conda deactivate
python3 tools/gelsight_visualize/plot_samples.py /tmp/gel/samples.npz /tmp/gel/samples.png
python3 tools/gelsight_visualize/render_video.py /tmp/gel/ep53.npz /tmp/gel/ep53_gelsight_21hz.mp4
```

- `samples` 可以用 `--episodes 5 33` 固定 episode，用 `--n-episodes`、`--n-times` 改数量。
- `render_video.py` 的颜色和灰度上限默认是 `--zmax 35`、`--diff-max 60`，全程固定，帧与帧之间可以直接比较。
- 整条 episode 的 `.npz` 约 300 MB（826 帧）。
- `extract.py` 从 `meta/info.json` 读录制帧率：42 Hz 的 `Cup_top_1216` 隔帧取，21 Hz 的 `Cup_top_1216_phases_21hz_v3` 每帧都取。
- Z 统计要用四阶段 `phase_index`（阶段 2/3 = 已松开）。118 上的 `Cup_top_1216_phases_21hz` 已删除，复算时要先用 `tools/planner/phase_labels_to_lerobot.py` 和 `tools/dataset_fixes/lerobot_v3_downsample.py` 从 `Cup_top_1216_phase_labels` 重建（Hugging Face 上的副本已不再公开），两状态的 v3 没有阶段 2/3，不能直接用：`python tools/gelsight_visualize/z_stats.py --root ~/Gelsight/dataset_lerobot/Cup_top_1216_phases_21hz --raw ~/Gelsight/datasets/Cup_top_1216/collect_data --cache /tmp/gel_z --out /tmp/gel_z/summary.json --source raw --workers 16`。
- 点阵和坏角的参数是针对这块胶写死的（`gelsight_markers.py` 顶部的常量）。换胶后要重新确认间距 1.8 mm 和坏角位置。

生成带触觉的数据集（从仓库根目录运行，约 1 分钟）：

```bash
PYTHONPATH=src python scripts/xtrainer/add_tactile_to_dataset.py \
    --src ~/Gelsight/dataset_lerobot/Cup_top_1216_phases_21hz_v3 \
    --raw ~/Gelsight/datasets/Cup_top_1216/collect_data \
    --out ~/Gelsight/dataset_lerobot/Cup_top_1216_phases_21hz_v3_tactile --workers 16
```

- 只读源数据集。输出目录已存在、或与源相同，直接拒绝。
- 第 t 帧对应原始 JPEG `gel1Img/{2t+1}.jpg`，参考帧是第 0 帧，编码后用 `to_stored` 换成 `[dx_mm, dy_mm, Z']`（已去零点、未除量程）。缺图、点阵不是 7×9、有跟丢的点（NaN）、帧数对不上，都直接报错并删掉写了一半的输出，不跳过。
- 输出比源数据集多一列 `observation.tactile.gelsight`（float32，`[63, 3]`，parquet 里是 HF `Array2D`），去掉 `observation.images.gelsight` 视频。另两路视频是源文件的硬链接，不要原地改这些 mp4，否则两个数据集一起变。统计量用 LeRobot 自己的 `compute_episode_stats` / `aggregate_stats` 计算，按 3 个通道汇总，形状是 `(3,)`，不是每点一份。来源记录在 `meta/tactile.json`（契约 sha256、源路径、每条 episode 的 `pitch_px`）。
- 2026-12-19 在 118 上生成：94 条 episode、67,650 帧，没有跟丢的点；编码 48 秒，总共 54 秒；新增占用约 44 MB。与改动前的 `z_stats.py --source raw` 缓存加契约零点逐位相同（全部 94 条）。按第 6 节的帧选取，无接触帧非坏角点非零 0.032%，接触帧非零 85.9%，接触非零点 p99 25.2，与契约一致。
