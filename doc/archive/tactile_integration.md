# 触觉接入：最小修改任务

> **已归档（2026-12-21）**：任务 0 到 6 全部完成，第 8 节的后续工作已并入 [tactile_next_plan.md](../tactile_next_plan.md)。本文保留作设计记录：第 1 到 5 节的契约（观测和动作、保持不动的部分、依赖、GelSight 契约、数据流）仍然和代码一致，代码注释里的"第 N 节 / 任务 N"指的就是这里。实现结果、核对数据和时间线见 [触觉接入报告](../tactile_integration_report.md)。

基座是未改过的 X-Trainer Pi05。这一版只接左臂：顶部相机、左手相机、一块 GelSight。触觉编码器只用 `Ref repo/lingbot-touch` 的冻结推理接口。本文是开工清单，不是实现。

GelSight 的另一条接法是 Vision-Direct（`vision-direct` 分支的 `doc/vision_direct.md`）：RGB 直接作为图像进入 planner 和 Pi05，不用本文件的编码器。两条计划互斥，一个检查点只走其中一条。

GelSight RGB 怎样变成触觉量，见 [GelSight 标记点编码](../gelsight_marker_encoding.md)：每个控制帧得到 63 个标记点的 `[dx, dy, Z]`。本文引用它的结论，不重复其细节。

第一批数据是 `dobot@192.168.20.118:~/Gelsight`：原始录制在 `datasets/Cup_top_1216/collect_data`（95 条，单臂格式 `xtrainer-single-arm-gelsight/1`），已转好的 LeRobot v3 在 `dataset_lerobot/Cup_top_1216`（GelSight 以视频 `observation.images.gelsight` 存储，`fps=42`）。

标准数据集是 `dataset_lerobot/Cup_top_1216_phases_21hz_v3`：在 `Cup_top_1216` 上加了两状态标签 `phase_index`（0 继续、1 结束，done 从最后一次抓握的打滑起算，见 README 5.3 和 `archive/phase_labels_v3_dataset_handoff.md`），剔除了审核未通过的源 episode 3，按偶数帧降到 21 Hz。共 94 条、67,650 帧，三路视频 `top`、`left_wrist`、`gelsight`。它取代了四阶段标签的 `Cup_top_1216_phases_21hz`（2026-12-20 删除）和两状态 v2（2026-12-21 删除），各版除 `phase_index` 外逐帧相同，本文的统计都是在四阶段版上做的，对 v3 同样成立。旧数据集已经逐项核对：动作、状态和阶段标签与源数据的偶数帧逐帧相同，视频帧数与元数据一致，抽查的 13 条 episode 三路视频第 k 帧都对应源第 2k 帧。采集时关节 1 到 5 锁定（`axis_lock.json`），只有关节 6 和夹爪在动；每次抓握关节 6 都在增大（841 次全部如此），也就是拧紧方向。动作比状态领先，关节 6 约 3 帧，夹爪约 1 帧。

## 1. 这一版的观测和动作

状态和动作都是左臂 7 维，取自原来的 14 维布局的前 7 维：

| 下标 | 名称 |
| --- | --- |
| 0–5 | `left_joint1.pos` … `left_joint6.pos`（弧度） |
| 6 | `left_gripper.pos`（0–1） |

图像只有两路，字段名沿用基座：

- `observation.images.top`
- `observation.images.left_wrist`

触觉只有一块 GelSight Mini（带 9×7 标记点阵），数据集字段是 `observation.tactile.gelsight`，每帧形状 `(63, 3)`，含义 `[dx_mm, dy_mm, Z]`。送进编码器时三轴都用，走 `magnetic` 模态，见第 4 节"信号"一行。右臂、右手相机、第二块触觉都不进入这一版的数据、训练和真机协议。

Pi05 前缀的顺序是：两路相机的 SigLIP token，然后是 GelSight 读出的 token，然后是语言 token（任务文本 + 离散化后的 7 维状态）。这与 `embed_prefix` 现有的 图像 → `proprio_history_proj` → 语言 顺序一致（MEM 关闭时中间一段为空）。动作专家只看这个前缀。

GelSight 的接法：

1. 对这一块传感器调用一次冻结的 LingBot-Touch，得到 `EncoderOutput`，其中 `latent` 为 `[B,N,C]`，`address.time_id`、`address.finger_id` 为 `[N]`。
2. 用 K 个可学习 query 做 cross-attention，压成 K 个向量，再线性投影到 PaliGemma 宽度（与 `proprio_history_proj` 的 `paligemma_config.width` 相同）。key 侧加上按 `address.time_id` 索引的可学习时间嵌入：编码器的 RoPE 只作用在它内部，`latent` 本身不带显式时间位置。
3. 把这 K 个向量 cast 到前缀嵌入的 dtype，放进 `PI05Pytorch.embed_prefix`，`att_mask` 用 0，和图像 token 处在同一个前缀块里。

K 做成配置，默认 8。GelSight 的 RGB 帧留在传感器侧，按标记点编码解出 `(63, 3)`；它不是第三路 SigLIP 相机。LingBot-Touch 的 `prepare_sensor_input` 只接受 `measurement="z"` 或 `"xyz"`，明确不接受 RGB。状态维数改为 7 之后，仍然放进 prompt 的离散化状态，不把 GelSight 数值拼进这条状态。

`use_tactile` 默认 `false`，只表示读出模块不加载。相机集合、7 维状态和动作是这一版 X-Trainer 脚本的固定契约，不随这个开关变回三相机或 14 维。

## 2. 保持不动

- 控制频率 21 Hz，`chunk_size = 50`，`n_obs_steps = 1`。现有数据按约 42 Hz 录制，转换时隔一帧取一帧降到 21 Hz（见第 5 节），不是只改 `fps` 标签。
- `use_visual_memory`、`use_proprioceptive_memory`、`use_relative_actions`、`empty_cameras`、RTC 训练（`rtc_training_max_delay = 0`）都保持关闭。推理侧的 guided RTC 按 `configs/xtrainer/deploy.yaml` 保持开启，只把它的动作前缀改成 7 维（见任务 6）。
- Planner、`subtasks.yaml`、子任务文本、`run_real_planner.py` 的逻辑。这一版不支持 planner 闭环，见任务 6 的处理方式。
- PaliGemma、动作专家、SigLIP 的结构。`train_pi05.yaml` 默认是全参微调；如果用 `--peft`，LoRA 目标模块不扩大到这些主干上。例外是停止头（[pi05_stop_head.md](../pi05_stop_head.md)）：`train_pi05.py --stop-head` 用 LoRA，并把 PaliGemma 语言模型的注意力层 q/k/v/o 加进目标模块，SigLIP 仍然不加。
- LingBot-Touch 的权重和源码。只调用 `load_encoder`、`prepare_sensor_input`（需要几何变换时再加 `normalize_positions`）。编码器不注册成 `PI05Pytorch` 的子模块，避免它进入优化器和 `model.safetensors`。
- 基座里右臂、右手相机的实现文件先留在仓库里（`realsense_camera.py`、`dobot_xtrainer.py`、`check_real_hardware.py`）。这一版的转换、训练校验、策略服务和 `run_real.py` 不打开它们。`dobot_xtrainer.py` 不用改：真机动作由 `environment.py` 自己切片后调用 `move_joints`，14 维的 `split_xtrainer_arm_action` 只在测试里用到。
- `XTRAINER_RESET_POSE`（14 维）不改，另加左臂常量，见任务 6。

## 3. 依赖与模型包

LingBot-Touch 的源码原样复制在本仓库的 `third_party/lingbot-touch`（上游提交 `dec8025`，只去掉了论文 PDF，见该目录的 `UPSTREAM.md`），不要修改其中的文件。它锁定 `torch==2.11.0`、`numpy==2.4.4`，本仓库要求 `numpy<2.3.0`，直接安装会冲突。做法固定为不带依赖的可编辑安装，沿用本仓库已有的 torch 和 numpy，在仓库根目录运行：

```bash
pip install --no-deps --no-build-isolation -e third_party/lingbot-touch
```

`--no-build-isolation` 让构建直接用环境里的 setuptools（它要求 81.0.0），不再联网下载。只在训练和推理用的 118 环境里安装；没装时，依赖它的测试会自动跳过。

它装进来的两个顶层包是 `tactile_jepa_inference` 和 `data_interfaces`。本仓库里不要再新建同名模块。任务 0 必须在本仓库环境（当前的 numpy）下跑通，不能只在 lingbot-touch 自己的环境里验证。

模型包不在源码仓库里，要用有权限的账号从 ModelScope 或 Hugging Face 下载 `lingbot-touch-tiny` 的 `config.json` 和 `encoder.pt`，放进 `checkpoints/lingbot-touch-tiny/`（相对本仓库根目录）。两者必须成对，不能改名或改架构。

## 4. 还要写死的 GelSight 契约

GelSight 按传感原理属于视觉触觉。LingBot-Touch 自带的视觉触觉样例是 Sharpa 五指、每指 200 个标量点，预训练的视觉触觉布局是指尖球面上的 200、96、32 点，信号只有 Z（XY 恒为 0）。一块 GelSight 对不上这个样例。通用接口允许 `F=1`：调用方传 `finger_names=[<槽名>]` 和形状 `[1,M]` 的 `coverage_mask`，`prepare_sensor_input` 会自动把另外四指补成全零、`coverage_mask=False` 的空槽。不能把同一块胶的读数复制进去。LingBot-Touch 的指南明确写了：部分手输入的下游效果要单独验证。

在改模型之前，先写一份 `configs/xtrainer/tactile.json`（草稿已在仓库里，`null` 字段是未定项）。缺任何一项就不要开始任务 4 以后的工作。"状态"一列标出哪些已由 [标记点编码](../gelsight_marker_encoding.md) 定下。

LingBot-Touch 官方没有 GelSight 的适配。仓库、论文、Hugging Face 模型卡、项目主页和 GitHub issues 都没有给出 GelSight、DIGIT 或带标记点的平面胶的接法。论文只在相关工作里提到 GelSight；视觉触觉预训练数据来自 Sharpa Wave 的指尖形变图。模型卡只说明视觉触觉信号以"解码后的标量形变或强度放进 Z、XY 为 0"的方式输入，原始 RGB 不是输入。所以下面的对齐是我们自己定的，依据是它的通用接口和 XHand 适配器的做法。

| 项 | 要确定的内容 | 状态 |
| --- | --- | --- |
| 安装位置 | 槽名取 `index`。只有一块胶时所有 token 的手指编号相同，RoPE 只看编号之差，所以选哪个槽都不改变 latent，这一项只是记账 | 已定 |
| 左右手 | 这块胶装在左手。LingBot-Touch 要求 `canonical_right`，`normalize_positions` 强制 `det(rotation)=+1`，不处理镜像。原始图像没有镜像：图像的 x、y 和相机视线方向本身构成右手系，按下面的朝向转过去就是物理上的右手系，所以不需要像 XHand 左手那样镜像（`axis_signs = [-1, 1, 1]`）。点序不变 | 已定 |
| 朝向 | 原始图像顺时针转 90° 为正视图：正视图的上（原图 −x）指向夹爪尖端，即规范 +y；正视图的右（原图 −y）是从上往下看的顺时针方向。z 取相机视线方向（从胶内朝向物体）。规范 x = y × z = 原图 +y，即从上往下看的逆时针切向。依据有两条：坏角在原图左上角（x、y 都小），正对胶面、指尖朝下时它在右下方，所以原图 x 小的一侧是指尖、y 小的一侧是顺时针侧；拧紧时标记点往原图 +y 移动，胶面受力与手指运动方向相反，所以原图 +y 是从上往下看的逆时针方向。采集端没有翻转图像 | 已定，已用数据核对 |
| 布局 | M = 63，即 9×7 标记点；点序先行后列，从图像左上角开始；`coverage_mask` 全为 `True`。坏角里的左上角点 (row 0, col 0) 保留，不设 `False` | 已定 |
| 重采样 | 不重采样，直接用 63 个标记点。`prepare_pretraining_reference_input` 的 240×240 形变图通路要求五指齐全，这一版不能用 | 已定 |
| 几何 | `sensor_xyz` 用名义点阵：`u = (col − 4) × 1.8 mm`（沿原图 x），`v = (row − 3) × 1.8 mm`（沿原图 y），`z = 0`（平面胶，中心在中间那个标记点）。不镜像，直接用四键标定：`rotation = [[0,1,0],[-1,0,0],[0,0,1]]`（z 不动、面内转 90°，行列式 +1，把 `(u, v, 0)` 变成 `(v, −u, 0)`），`coordinate_origin = 0`、`offset_xyz = 0`（RoPE 是相对编码，平移不影响 latent），`radius` 按模态取：`visuotactile` 12.2 mm、`magnetic` 10.2 mm，使点间距等于 `visuotactile_096`（0.147）或 `magnetic_096`（0.177）的中位最近邻间距。结果：规范 x 范围 ±0.44 / ±0.53，y 范围 ±0.59 / ±0.71，落在参考指腹之内。不要把局部贴片拉伸成整个指尖 | 已定，`radius` 随模态 |
| 信号 | 每点 `[dx_mm, dy_mm, Z]`；送进编码器时按朝向换成 `[X, Y, Z] = [dy_mm, −dx_mm, Z]`，与位置用同一个旋转。dx、dy 是标记点相对参考帧的位移，x 向右、y 向下（图像坐标），反映剪切和扭转。Z 是标记点周围去掉标记点像素后的 `‖I−I0‖` 均值（灰度级），反映接触，构造上非负。送进编码器有两种接法，要用实验决定：只送 Z 走 `visuotactile`（`measurement="z"`，分布内但丢掉剪切），或三轴走 `magnetic`（`measurement="xyz"`，形态接近但违反"按传感原理选模态"）。三轴走 `visuotactile` 不考虑：该分支预训练时 XY 恒为 0。`tools/gelsight_visualize/modality_probe.py` 在全部 94 条 episode 上比较了两种接法：用冻结 latent 做线性探针，按 episode 分 5 折交叉验证。三轴走 `magnetic` 在每个有区分度的任务上都最好。判断一次拧紧是否结束（夹爪闭合时阶段 1 对阶段 0），AUC 0.960，只送 Z 是 0.946，直接用原始信号是 0.954；四个阶段分类的平衡准确率 0.866，另两者是 0.849 和 0.853；预测接下来 3 帧关节 6 的转速，R² 0.759，另两者是 0.665 和 0.639。接触与否三者都是 0.9997。前两项的差距不大，转速这一项差距明显，原因是只送 Z 就丢掉了剪切，而扭转主要体现在剪切里 | 已定：`magnetic` + `xyz`，`radius` 10.2 mm |
| 零点 | 参考帧 `I0` 是单独一帧原始图像，不取多帧平均（8 帧平均会把无接触基线从 2.4 拉到 1.95，常数就对不上了）。数据集里是每条 episode 的第 0 帧；真机上是每条 episode 开始时、夹爪张开无接触、传感器预热之后采的一帧。不能只在上电时采一次：传感器预热时图像会漂移（前约 25 分钟红色通道下降约 6.3 个灰度级），沿用上电时的参考帧，每个点会比基线高约 4.5。运行时在已知无接触的时刻检查 62 个点的 Z 中位数，应约为 2.4，超过 3 就重新采参考帧。Z 去零点用软阈值：`Z' = max(Z − 2.43 − 2.32·[i=0] − d_i, 0)`，`d_i` 一般取 1.5，坏角点取 3.0（它噪声更大，一条 episode 内还会上漂约 0.95）。常数取自原始 JPEG，和转换用的是同一批图像；用 h264 视频算会得到另一组值（基线 3.01、坏角偏置 2.12、`s_z` 34），两套不能混用。真机端要用同样的裁剪和缩放，为了完全一致再做一次 q95 的 JPEG 编解码。结果：非坏角点在无接触帧里非零的只有 0.03%，接触帧里 85.9% 的点非零 | 已定（`z_stats.py --source raw`） |
| 量程 | `scales_xyz = [1, 1, 36]`：dx、dy 按 ±1 mm 对应 ±1；Z 取接触帧非零点的 p99（25.2）除以 0.7，即 36。缩放后所有非零点中位数 0.306、p99 0.758（Sharpa 样本 0.343、0.729）。只有 0.05% 的点会被裁剪，几乎都是行程末尾和最后松开时的滑移尖峰。全部点里约 45% 非零，Sharpa 约 8%：夹爪 53% 的时间是闭合的，瓶盖盖住了大半个胶面。这是任务本身带来的密度差异，不是标定错误，不要靠加大死区去掩盖 | 已定 |
| 归一化 | 只在策略里调用 `prepare_sensor_input` 时发生一次：除以 `scales_xyz`，然后 Z 裁到 `[0,1]`、XY 裁到 `[-1,1]`。这一步不减零点，所以数据集和真机 payload 里存的都是"已去零点、未除量程"的物理量。监控裁剪比例 | 已定 |
| 时间窗 | T 能被 `tubelet_size` 整除。先用 Tiny（tubelet 为 2），T=16。T 按 21 Hz 控制帧计数，约 0.76 s | 已定 |
| 模型包 | `checkpoints/lingbot-touch-tiny/` 里成对的 `config.json` 和 `encoder.pt`，以及 `encoder.pt` 的 sha256 | 待下载 |

`pos_xyz`（已转换到 canonical 空间）和 `coverage_mask` 是传感器常量，放进 `tactile.json` 和策略 config，不按帧存储。

token 数是 `N = (T / tubelet_size) × coverage_mask.sum()`，这一版为 `8 × 63 = 504`。这些 token 留在读出模块里，前缀只增加 K 个向量。

数据集里始终存 `(63, 3)`，模态和 `measurement` 只影响策略里怎样调用 `prepare_sensor_input`。所以选 Z-only 还是三轴不需要重新转换数据。

## 5. 数据流

采集端不在本仓库（`X-Trainer-Data-tui`）。它的做法：GelSight Mini 作为 V4L2 摄像头输出 MJPG 3280×2464；四边各裁 1/7，缩放到 320×240；控制循环（约 42 Hz，不限速）每次录制取最新一帧，存成 JPEG。按原始 JPEG 的哈希统计，GelSight 实际只有约 18.8 Hz 不同的图像，每张在 42 Hz 下重复 2 到 3 次；顶部和腕部相机每帧都不同。降到 21 Hz 后，67,650 帧 GelSight 里有 10,231 帧（15.1%）与上一帧完全相同，不同的图像 57,419 张；原始数据里另有 3,134 张不同图像落在奇数帧上，没有进数据集。原始数据没有记录 GelSight 的采集时间戳，无法事后按真实时间重采样，以后采集应该记下。

重复帧的影响和处理：

- 帧数和对齐不受影响，每个控制帧都有一份 GelSight。
- 每帧触觉比该控制帧晚 0 到约 100 ms 不等，比动作领先状态的量（关节 6 约 143 ms）还小。
- LingBot-Touch 的时间窗按等间隔假设，预训练数据是均匀的 30 Hz。重复帧会让部分 tubelet 两帧相同、时间差为 0，这是分布差异的一部分。
- 真机同样是约 19 Hz 的相机、21 Hz 取最新帧，会出现同样的重复。所以训练和推理都保留重复帧，不去重、不插值，否则两边不一致。

每一帧：

- `observation.state` 和 `action`：`float32`，形状 `(7,)`，关节名见第 1 节。
- `observation.images.top`、`observation.images.left_wrist`：RGB。
- `observation.tactile.gelsight`：`float32`，形状 `(63, 3)`，`[dx_mm, dy_mm, Z]`，已去零点、未除量程，带 `names`。

GelSight 必须按录制帧对齐采样：每个控制帧一份。原始录制约 42 Hz，转换时只保留 episode 内的偶数帧，并把 `fps` 写成 21。只把 `--fps 21` 传给转换脚本而不抽帧，会把 42 Hz 的帧当成 21 Hz，时间轴拉长一倍。

触觉量在转换时从原始 JPEG 计算，不从已转好的 LeRobot 视频计算，这样少一次 h264 压缩。标记点跟踪要在 42 Hz 下逐帧累积，再取偶数帧；无接触时回零，避免漂移。一步从参考帧跟到当前帧，在深压时会错配（Cup_top_1216 的 episode 33 第 1606 帧就出现过）。逐帧跟踪也不能解决滑移：每条 episode 的最后一次拧紧大多会滑移，两张 GelSight 图之间标记点可能移动超过半个点距（约 0.9 mm），按最近点匹配就会配到相邻的点上。现在这一段的 dx、dy 读成很大的负值，不可信；Z 仍可用。要用稠密光流补充，或者把这种跳变标记为滑移。

时间窗不在转换时复制 T 份。`PI05Config` 增加 `tactile_observation_delta_indices`：`use_tactile` 时为 `range(-(T-1), 1)`，否则为 `None`。`src/lerobot/datasets/factory.py` 的 `resolve_delta_timestamps` 现在把图像和状态以外的 `observation.*` 键都交给 `observation_delta_indices`（`None`），需要在那里为 `observation.tactile.gelsight` 单独加一个分支。`observation_delta_indices` 保持 `None`。

训练时 dataloader 堆出 `[B,T,...]` 的窗口，再由策略按 `tactile.json` 放进唯一的手指槽。episode 开头不够 T 帧时，`delta_window` 会把下标夹到 episode 起点，也就是重复最早一帧，并给出 `observation.tactile.gelsight_is_pad`。这是时间填充，不改 `coverage_mask`，读出模块也不用 `_is_pad`，保证训练和推理一致。

推理不走数据集。真机客户端在 21 Hz 控制循环里取 GelSight 的最新一帧，用与转换相同的标记点编码算出 `(63, 3)`，push 进长度 T 的环形缓冲（每个控制帧一次，不按 GelSight 原生帧率），执行动作块期间也持续 push。跟踪方式与派生数据集一致：参考帧是这一轮开头那一帧，之后每帧从参考帧一步跟踪（逐帧累积要等转换端也改了才能换）。每次请求带上 `[T, 63, 3]` 窗口，以及两张当前图像和 7 维状态。编码发生在策略服务上，和一次 `predict_action_chunk` 放在一起，不放进 21 Hz 的动作播放循环。

`AddBatchDimensionProcessorStep` 只给 state 和图像加 batch 维，不会处理 GelSight。约定由 `PI05Policy` 统一处理：GelSight 输入是 4 维 `[B,T,63,3]` 时按已带 batch 处理，3 维时补上 batch 维；然后插入手指维 `F=1`，Z-only 接法只取第 3 个通道。

`dataset_to_policy_features` 会把 `observation.tactile.gelsight` 收成 `FeatureType.STATE`。`NormalizerProcessorStep` 的 `normalize_observation_keys` 默认是 `None`，意思是全部归一化，而 `make_default_policy_processor_steps` 不接受这个参数。所以 `processor_pi05.py` 要显式设成"全部输入特征减去 `observation.tactile.gelsight`"，这个集合会随预处理器 JSON 一起保存。7 维状态仍走原来的 quantile，并进入离散化 prompt。两路相机仍走原来的图像处理。

## 6. 任务

按顺序做。前一项的完成标准没过，不开始下一项。

### 任务 0：冻结 GelSight 契约

已完成：标记点编码和可视化（`tools/gelsight_visualize/`，见 [GelSight 标记点编码](../gelsight_marker_encoding.md)），确定了布局、点位、信号定义、参考帧和时间窗。

剩下的：

1. 按第 3 节安装依赖、下载模型包。
2. Z 的基线、死区、`s_z` 和坏角偏置已用 `tools/gelsight_visualize/z_stats.py` 在全部 94 条 episode 上统计并写进 `tactile.json`，结果经过另一次独立复算核对。手指槽、朝向和四键标定已经写进草稿，朝向已用坏角位置和拧紧时的剪切方向核对过，不需要镜像。真机上要先录一段无接触数据，核对实时画面的噪声底线。
3. 用 Cup_top_1216 的真实窗口 `[T, 63, 3]`，在本仓库环境里对两种接法各跑一次 `prepare_sensor_input(..., finger_names=[<槽名>], ...)` 和 `load_encoder(...).encode`：`visuotactile` 加 `measurement="z"`，以及 `magnetic` 加 `measurement="xyz"`。打印 `latent.shape`、`address.time_id.shape`、`address.finger_id.shape`。T、M、手指槽和有限值都要与契约一致。准备好的 `coverage_mask` 只有一个手指槽为 `True`，`finger_id` 只出现这一个槽号。记录裁剪比例。
4. 用线性探针比较两种接法的 latent（接触/无接触、拧的进度），定下 `tactile_modality`。已完成，结果是 `magnetic` + `xyz`，见第 4 节"信号"一行。模型包 `lingbot-touch-tiny` 的两个 sha256、`latent_dim` 768 和 `tubelet_size` 2 已写进 `tactile.json`，和 Hugging Face 上的文件核对过。同一窗口连续两次编码结果逐位相同。

完成标准：同一条样本连续两次 encode 结果一致；`encoder.pt` 的 sha256 和选定的模态已写进契约。

### 任务 1：配置开关

改 `src/lerobot/policies/pi05/configuration_pi05.py` 和 `configs/xtrainer/train_pi05.yaml`。

X-Trainer 这一版的策略配置写明 7 维状态和动作、两路相机。增加 `use_tactile: false`，以及打开时才读取的字段：

- `tactile_bundle`
- `tactile_bundle_sha256`
- `tactile_modality`（`visuotactile` 或 `magnetic`，由任务 0 的对比决定）
- `tactile_queries`
- `tactile_window`
- `tactile_finger`
- `tactile_pos_xyz`
- `tactile_coverage_mask`
- `tactile_scales_xyz`
- `tactile_measurement`（`z` 时只取数据里的 Z 通道，`xyz` 时三个通道都用）

还要增加 `tactile_observation_delta_indices` 属性。`tactile_bundle` 允许部署时覆盖路径，但加载时必须校验 sha256。

完成标准：配置能表达第 1 节的观测集合。`use_tactile=false` 时不要求 GelSight 特征。

已完成。实现时比上面的清单多了四个字段，打开触觉时都必填：

- `tactile_bundle_config_sha256`：模型包 `config.json` 的 sha256。只校验 `encoder.pt` 不够：改 `num_heads` 或 RoPE 参数不改变权重形状，LingBot 自己的加载器照样接受。
- `tactile_latent_dim`、`tactile_tubelet_size`：读出模块的形状必须只靠策略配置就能还原，`from_pretrained` 和 LoRA 加载 base 时不用打开模型包；加载编码器时再拿这两个值和模型包核对。`tactile_window` 必须能被 `tactile_tubelet_size` 整除。
- `tactile_signal_rotation`：把存储的 `[dx, dy, Z]` 转到规范坐标的 3×3 旋转，和生成 `tactile_pos_xyz` 用的是同一个，只转 XY 平面。配置本身无法核对两者是否来自同一份标定，要由生成它们的代码保证。

`(tactile_modality, tactile_measurement)` 只允许 `(visuotactile, z)` 和 `(magnetic, xyz)`。测试在 `tests/xtrainer/test_tactile_config.py`，包括训练实际走的路径：`--policy.path` 加命令行覆盖。

### 任务 2：读出模块，先不接进 Pi05

新增 `src/lerobot/policies/pi05/tactile.py`。

- 编码器由调用方加载，放在模块外面，`eval()`，前向包在 `torch.no_grad()` 里。`TargetEncoder` 本身已冻结，调用方不用再改它。
- 读出模块接收一块 GelSight 的一次 `EncoderOutput`。query 只对 `latent` 做 cross-attention，key 加 `address.time_id` 的时间嵌入。
- 输出形状 `[B, K, width]`。
- `C` 用编码器的 `target_dim`，不写死。

完成标准：用任务 0 的样本，读出形状正确，编码器参数没有梯度。

已完成（`src/lerobot/policies/pi05/tactile.py`，测试 `tests/xtrainer/test_tactile_readout.py`）：

- `TactileReadout(latent_dim, width, num_time_ids, num_queries=8, num_heads=8)`：K 个 query 做一层 cross-attention。key 是 `LayerNorm(latent)` 加时间嵌入，value 是 `LayerNorm(latent)`，然后接残差、LayerNorm、Linear 到 `width`。latent 会被 detach，并转成模块的 dtype。
- `load_tactile_encoder(...)`：在导入 LingBot 之前先校验两个 sha256，加载后核对 `target_dim` 和 `tubelet_size`，返回冻结、处于 eval 的编码器。
- `read_bundle_config(...)`：只用 json 解析 `config.json`，不加载权重。
- `build_tactile_input(...)`：先用 `rotation` 把信号转到规范坐标，再插入手指维，调用 `prepare_sensor_input`。时间轴从旧到新。
- `scaled_clip_fraction(...)`：统计缩放后会被裁剪的比例。
- `encode_tactile(...)`：在 `no_grad` 下编码。

导入这个模块不会导入 LingBot，没装 LingBot 时依赖它的测试会自动跳过。

### 任务 3：插进前缀

改 `src/lerobot/policies/pi05/modeling_pi05.py`。

- `embed_prefix` 增加可选的触觉嵌入。有则插在图像循环之后、语言 token 之前，`att_mask` 为 0，dtype 与其他前缀嵌入一致。
- `forward` 和 `sample_actions` 把这个参数传下去。
- `PI05Policy.forward` / `predict_action_chunk` 在 batch 里有 GelSight 且 `use_tactile` 时才编码：补 batch 维，然后 `prepare_sensor_input`，然后 `encode`，再读出。
- 编码器挂在 `PI05Policy` 上时不能直接 `self.x = encoder`，那样会被 `nn.Module` 注册成子模块。用 `object.__setattr__` 或普通容器持有。`policy.to(device)` 不会移动它，要在策略里显式管理它的 device。
- `get_optim_params` 覆盖不到编码器参数。
- `_prepare_pretrained_state_dict` 对读出模块的全部参数键做 `setdefault`，做法同现有的 `model.proprio_history_proj.*`。`from_pretrained` 默认 `strict=True`，不这样做的话，从 `pi05_base` 首次加载、以及 LoRA 部署时加载 base 都会因缺键失败。

完成标准：打开触觉时，从 `pi05_base` 能加载成功，前缀长度增加 K。动作内部仍补到 `max_action_dim`，输出裁回 7 维。

已完成，测试在 `tests/xtrainer/test_tactile_pi05.py`（用一个小的替身代替 PaliGemma）：

- **前缀和读出模块**：前缀顺序是图像、K 个触觉 token（`att_mask` 0）、MEM 状态、语言。读出模块在 `PI05Pytorch.tactile_readout`，只靠策略配置构建。
- **冻结编码器**：
  - 由 `PI05Policy.tactile_encoder` 在第一次使用时加载并校验两个 sha256，用 `object.__setattr__` 持有，不是子模块，所以不进 `state_dict`、优化器和 EMA。部署机上 `tactile_bundle` 路径错了，要到第一次推理（warmup）才会报错。
  - 编码器在 batch 所在的设备上运行，并且总是用 fp32，不受训练时 bf16 autocast 的影响，保证训练和部署的特征一致。
- **输入形状**：推理可以只给一个 `[T, 63, 3]` 窗口，由策略补 batch 维；窗口数和观测 batch 不一致时报错。
- **校验只做一次**：latent 的有限值检查和 `time_id` 范围检查，每个 batch 在策略里做一次。读出模块内部不再重复，避免梯度检查点重算时再次同步，也避免 `torch.compile` 断图。
- **加载和 LoRA**：`_prepare_pretrained_state_dict` 为读出模块的键做 `setdefault`；LoRA 时 `modules_to_save` 包含 `model.tactile_readout`。
- **真实模型冒烟**（118，CPU，`lerobot/pi05_base` 加上 `lingbot-touch-tiny`）：
  - 打开触觉时，strict 加载没有缺键；前缀从 532 个 token 变成 540 个（K=8）。
  - 读出模块新增 395 万参数。
  - 动作块是 `(1, 50, 7)`，都是有限值。把 Z 清零，同一个噪声下动作最多变化 0.85。

任务 3 之外还有两处没接上，会挡住第一次真实训练：

1. `datasets/factory.py` 的 `resolve_delta_timestamps` 还没对 GelSight 用 `tactile_observation_delta_indices`，这属于任务 4。现在训练 batch 拿到的是 `[B, 63, 3]`，策略会直接报错，不会默默用错数据训练。（已在任务 4 修好。）
2. 默认归一化（`normalize_observation_keys=None`）会对 GelSight 做 QUANTILES 归一化，这属于任务 5。LeRobot 对这个特征只按通道存统计量，QUANTILES 会把没有接触的 Z' = 0 变成 -1，并改掉剪切的尺度，编码器看到的就不是它预训练时的信号，而且不报错。任务 5 必须把它排除。（已在任务 5 修好。）

### 任务 4：数据集

改：

- `scripts/xtrainer/convert_raw_to_lerobot.py`
- `scripts/xtrainer/convert_raw_to_lerobot_turbo.py`
- `src/lerobot/datasets/factory.py`
- `scripts/xtrainer/train_pi05.py` 的特征校验

两个转换脚本要支持单臂格式 `xtrainer-single-arm-gelsight/1`。远端的 `~/Gelsight/convert/convert_screw_to_lerobot.py` 已经能读这个格式，但它不在本仓库，而且把 GelSight 写成了视频。标记点编码从 `tools/gelsight_visualize/markers.py` 移到转换和部署共用的位置（例如 `deploy/xtrainer/real/hardware/tactile.py` 里的纯函数部分），工具脚本改为引用它。

转换结果：

- `observation.state` 和 `action` 为 7 维，关节名见第 1 节。这批原始 pickle 的 `joint_positions` 和 `control` 已经是 7 维，直接使用；旧的 14 维录制才取前 7 维。夹爪校验只看下标 6。
- 图像恰好是 `top` 和 `left_wrist`，不再写 `observation.images.gelsight` 视频。
- 只保留偶数帧，`fps` 写 21。
- 是否写 `observation.tactile.gelsight` 按整个数据集决定（命令行开关），因为 LeRobot 的 features 在 `create` 时就固定了。打开后任何一帧缺字段、形状不对或有非有限值，都直接报错，不跳过。标记点数不是 63（点阵拟合失败）也直接报错。

`train_pi05.py` 按这个集合校验，`validate_resume` 同步改成 7 维、两路相机。多出来的 `right_wrist`，或状态仍是 14 维，都判为不符合这一版。

`resolve_delta_timestamps` 对 `observation.tactile.gelsight` 使用 `tactile_observation_delta_indices`。

完成标准：转换后的 `meta/info.json` 仍是 v3.0，`fps` 为 21，帧数约为原来的一半。抽一帧得到的触觉窗口是 `[T, 63, 3]`，开头帧的填充是最早一帧的重复。用 `tools/gelsight_visualize` 对同一 episode 画图，与转换结果一致。

已完成（数据部分）：标准数据集已经固定，不重新转换，改为从它派生一份带触觉的数据集。

- 标记点编码移到 `deploy/xtrainer/real/hardware/gelsight_markers.py`（只依赖 numpy 和 opencv），`tools/gelsight_visualize` 改为引用它。和改动前的代码对比，真实帧上的结果逐位相同。
- `scripts/xtrainer/add_tactile_to_dataset.py` 从原始 JPEG 计算触觉，生成 `~/Gelsight/dataset_lerobot/Cup_top_1216_phases_21hz_v3_tactile`（训练用）：多一列 `observation.tactile.gelsight`（float32，`[63, 3]`），去掉 GelSight 视频，`top`、`left_wrist` 视频是硬链接；`fps`、版本和帧数不变。参考帧仍是每条 episode 的第 0 帧，一步跟踪，没有改成上面说的逐帧累积。
- 用 LeRobot 的 `LeRobotDataset` 核对过：特征只剩两路相机加触觉；16 帧窗口是 `[16, 63, 3]`，episode 开头用最早一帧填充，`_is_pad` 正确；数值与 `z_stats.py` 缓存加契约零点逐位相同；两路视频和其他列与源数据集一致；源数据集没有变化。测试在 `tests/xtrainer/test_gelsight_markers.py` 和 `tests/xtrainer/test_add_tactile_dataset.py`。
- 两个转换脚本支持单臂格式这一条后来在 `tactile_next_plan.md` A1 完成。统计量是 LeRobot 按通道算的 `(3,)`，GelSight 仍必须排除在归一化之外（任务 5）。
- `resolve_delta_timestamps` 对 `observation.tactile.gelsight` 用 `tactile_observation_delta_indices`（16 帧）。配置里的 `tactile_observation_key` 给出这个键，`rename_map` 也照常生效。打开触觉而数据集没有这个字段时直接报错。测试在 `tests/xtrainer/test_tactile_training_data.py`。

### 任务 5：训练入口和归一化

改 `scripts/xtrainer/train_pi05.py`、`src/lerobot/policies/pi05/processor_pi05.py`。

- 预处理器的 `normalize_observation_keys` 显式设成不含 `observation.tactile.gelsight` 的集合（默认 `None` 会归一化全部）。
- prompt 里的离散化状态是 7 个数。
- 用 `--peft` 并打开触觉时，把读出模块加进 `_get_default_peft_targets` 的 `modules_to_save`。LoRA 适配器里没有它的预训练权重，不整模块保存就会在加载时丢掉。这与现有 `model.proprio_history_proj` 的处理相同。全参微调时不需要这一步。

完成标准：打开触觉后，可训练参数只比关闭时多出读出模块。检查点不包含 `encoder.pt`，加载时编码器仍从 `tactile_bundle` 读取，并通过 sha256 校验。

已完成：

- 归一化：Pi05 预处理器的归一化步骤只拿到去掉 `observation.tactile.gelsight` 之后的特征，所以不会碰触觉；状态和动作照旧。保存后重新加载的预处理器同样跳过它。这比设 `normalize_observation_keys` 更直接，效果相同。
- prompt 里的状态来自 7 维 `observation.state`，不需要另外改。PEFT 的 `modules_to_save` 在任务 3 已经加上。
- `train_pi05.py` 改成单左臂版本：7 维状态，只接受 `top`、`left_wrist` 两路相机（带 `right_wrist` 或 GelSight 视频的数据集会被拒绝），可选的 `observation.tactile.gelsight` 必须是 float32 `[63, 3]`。`validate_resume` 同样改成 7 维，并检查打开触觉的检查点有这个输入。
- 新增 `--tactile`：从 `tactile.json` 生成全部 `tactile_*` 字段（63 个点的坐标由点阵、旋转和所选模态的半径算出，与模态对比时用的一致），在启动训练前核对模型包的两个 sha256，数据集没有触觉字段就报错。`--resume` 不接受 `--tactile`，以检查点自己的配置为准。
- 在 118 上用真实数据核对过（CPU，`pi05_base` + `lingbot-touch-tiny` + 派生数据集）：取样得到 `[2, 16, 63, 3]`，episode 开头那条填充 15 帧；预处理后触觉逐位不变，状态落在 [-1, 1]；前向损失 0.571，是有限值；编码器输出 `(2, 504, 768)`。这次用固定 token 代替分词器；118 上 `~/Pi05/X-Trainer-Pi05-Lerobot/models/pi05-base` 带有 `tokenizer/`，用 `--policy-path` 指向它（或在仓库里放 `models/pi05-base`）时 `train_pi05.py` 会自动使用，独立审查用它跑通了真实分词和训练启动。
- `train_pi05.py --tactile --dry-run` 在派生数据集上生成的命令已检查；在原标准数据集上会因为 GelSight 视频被拒绝。
- 独立审查后修了：
  - `--resume` 时 lerobot_train 会用配置里的全部特征重建归一化步骤，原来保存的统计量里还有触觉，会被重新归一化。现在归一化步骤的统计量里也去掉触觉，没有统计量的键原样通过；补了模拟续训重载的测试。
  - 续训一个打开触觉的检查点时，启动脚本也检查数据集有触觉字段。
  - 半径只按 `radius_mm_by_modality` 取，和模态对比一致，换模态时不用再改 `calibration.radius_mm`。
  - 派生脚本拒绝把输出放在源数据集里面；原始帧对应关系的测试改成每张原始图位移都不同，错位一帧就会失败。
- 还没处理：检查点里的 `tactile_bundle` 是训练机上的绝对路径，换机器部署时要能覆盖它（任务 6，sha256 校验保证不会用错文件）。派生数据集 `meta/tactile.json` 里的 `git_commit` 为空，因为是从未提交的副本生成的；`contract_sha256` 已记录。

### 任务 6：策略服务和真机

改以下文件。GelSight 读取和标记点编码放到新文件 `deploy/xtrainer/real/hardware/tactile.py`：按采集端的方式打开 V4L2 摄像头（MJPG，裁 1/7，缩放到 320×240），每一轮开始时（复位姿态之后、夹爪张开无接触）采参考帧，之后每个控制帧取最新一帧、从参考帧一步跟踪、输出 `(63, 3)`。

- `deploy/xtrainer/pi05_policy.py`
- `deploy/xtrainer/real/constants.py`
- `deploy/xtrainer/real/environment.py`
- `scripts/xtrainer/run_real.py`
- `scripts/xtrainer/serve_mock_policy.py`

- payload 的 `state` 是 7 维有限值。
- `images` 恰好包含 `top` 和 `left_wrist`。
- `use_tactile=true` 时 payload 还包含 `tactile.gelsight`，形状与训练窗口一致（`[T, 63, 3]`）。缺字段或形状不对就拒绝。
- 客户端环形缓冲与训练的 delta 对齐：每个控制帧 push 一次，不足 T 帧时重复最早一帧。
- 返回的动作是 `(actions_per_chunk, 7)`。`metadata` 的 `action_dim`、`state_dim` 为 7。
- RTC 前缀 `prev_chunk_left_over` 的校验改成 7 维。
- `constants.py` 新增 `XTRAINER_LEFT_RESET_POSE = XTRAINER_RESET_POSE[:7]`，用于 `metadata` 的 `reset_pose` 和 warmup。原来的 14 维常量不动。
- `environment.py` 只连左臂、左夹爪和两路相机：`_read_state` 返回 7 维，`_validate_action` 和 `_limit_action` 按 7 维（关节 `0:6`、夹爪 `6`），`apply_action` 只发左臂和左夹爪，`IMAGE_KEYS` 只含两路。
- `run_real.py` 的 `ACTION_DIM`、`_validate_server_metadata`、`policy_images`、`build_environment`、参数解析里的右臂和右相机都去掉。
- `warmup` 用全零触觉窗口只为了走通形状；正式请求不用这份零窗口。

`run_real_planner.py` 通过 `import run_real as rr` 复用了 `policy_images`、`build_environment`、`_validate_server_metadata`、`run_control_loop`，改完 `run_real.py` 后它不能再按 14 维、三相机工作。这一版不支持 planner 闭环：在 `run_real_planner.py` 入口加一个显式报错，说明它不适用于左臂触觉版本。这是它唯一的改动，planner 逻辑不改。

完成标准：服务对一条任务 0 的窗口返回有限的 7 维动作块（RTC 开关两种情况都要测）。

已完成：

- `deploy/xtrainer/real/hardware/tactile.py`：
  - `GelSightCamera` 照采集端（X-Trainer-Data-tui，Cup_top_1216 录制时的版本）读 Mini：MJPG 原始 JPEG 按 1/4 解码，四边各裁 1/7，缩放到 320×240，再按质量 95 做一次 JPEG 编解码，因为训练信号是从采集端存下的 JPEG 算的。这些在读取线程里做，控制循环只拿处理好的最新一帧；帧超过 0.5 s 没更新或读取线程出错就报错。
  - `TactileWindow` 用共用的标记点编码，参考帧为这一轮第一帧，从参考帧一步跟踪，`to_stored` 换成存储单位，环形缓冲长度等于训练窗口，不满时重复最早一帧。任何点丢失直接报错。
- `environment.py` 只连左臂、左夹爪、`top`、`left_wrist` 和可选的 GelSight，状态和动作 7 维。每个控制步只编码一帧 GelSight：`get_observation` 编码一帧（返回的窗口以这一步结尾），同一步之后的 `apply_action` 不再编码；执行动作块、没有观测的步由 `apply_action` 编码。`start_tactile_episode()` 取参考帧。新增 `hold()`：只读关节和夹爪、不读相机和 GelSight，`rtc_runner` 收尾时用它停住，避免传感器出错时停不下来。
- `rtc_runner.py` 的关节和夹爪下标改成左臂（0–5、6）。
- `pi05_policy.py`：7 维、两路相机；触觉检查点要求 payload 带 `tactile.gelsight`，float32 `[16, 63, 3]`，缺失、形状、类型或非有限值都拒绝；不带触觉的检查点收到触觉也拒绝。`metadata` 带 `cameras` 和 `tactile`（窗口、点数、通道），`reset_pose` 是 `XTRAINER_LEFT_RESET_POSE`。加载时就检查模型包并加载编码器。`serve_policy.py --tactile-bundle`（或 `deploy.yaml` 的 `policy.tactile_bundle`）覆盖检查点里记录的训练机路径，两个 sha256 照样核对。warmup 用全零窗口只走形状。
- `run_real.py`：去掉右臂、右手相机和 `--rotate-right-wrist`；按服务端 `metadata.tactile` 决定是否打开 GelSight（`--gelsight-device`，默认唯一一台 Mini；`--gelsight-jpeg-quality`；`--tactile-contract`）。复位姿态之后取参考帧，再开始推理。服务端要触觉而环境没有 GelSight 时，在使能机械臂之前报错。
- `serve_mock_policy.py --tactile-window 16` 模拟触觉检查点；`check_real_hardware.py` 改成左臂，`--gelsight` 检查点阵和编码耗时；`run_real_planner.py` 入口显式报错。
- 在 118 上核对：
  - 用原始 JPEG 回放 episode 0 和 47（共 1,501 帧），真机端每一步的 16 帧窗口与派生数据集逐位相同。编码每帧中位 4.9 ms，读取线程处理每帧约 13 ms（不占控制循环）。
  - 用 `pi05_base` 加新读出模块存了一个触觉检查点，经 `PI05XTrainerPolicy` 在 CPU 上服务：真实数据集的一帧和窗口返回 `(50, 7)` 有限动作；RTC 打开时第二块带前缀也是有限的 `(50, 7)`；把窗口清零动作最多变 0.42；缺触觉和窗口长度不对都被拒绝。
  - `run_real.run` 用真实环境类（模拟硬件、真实触觉窗口、合成点阵图）对接触觉模拟服务端跑通 10 步，服务端收到的窗口逐位等于客户端算的。
- 独立审查后修了：
  - 参考帧之前等夹爪真正张开：夹爪指令不阻塞，复位后立刻取参考帧可能还夹着东西或胶面还在回弹。现在等左夹爪读数到复位姿态的开度并稳定，再等 1 s 才取；超时报错。触觉检查点的 `reset_pose` 缺失或夹爪没张开（< 0.9）时直接拒绝。
  - 参考帧本身作为第 0 帧放进窗口（编码后正好全零），第一次观测的窗口是 16 份全零，和每条训练 episode 的第一行完全相同。
  - `check_real_hardware.py --gelsight` 检查完点阵就关掉 GelSight，后面的关节和夹爪测试不再编码，夹紧时丢点不会打断复原。
  - GelSight 打开失败时释放摄像头；读取线程没停下时不强行释放；`--gelsight-jpeg-quality` 范围检查。触觉模拟服务端也给出左臂 `reset_pose`。
- 上机前对照采集端（X-Trainer-Data-tui，`dobot_settings.ini` 与 `collector.py`）核对过接口：
  - GelSight：同样按 V4L2 名称找 Mini、MJPG、`BUFFERSIZE 1`、`CONVERT_RGB 0`、预热 10 帧、1/4 解码；裁边用 ini 里的 `border = 0.142857`（不是 1/7：820×616 时裁 87 行，1/7 会裁 88 行），缩放到 320×240，q95 JPEG，不旋转不裁剪。
  - RealSense：序列号 top `409122273405`、left `412622272997`，640×480。top 先裁 20% 再转 180° 与采集端的先转再裁逐像素相同（已实测）。采集端以 90 fps 开彩色流（同时开深度），`run_real.py` 和 `check_real_hardware.py` 的 `--camera-fps` 默认值从 30 改成 90，曝光上限与录制一致。
  - 没对齐、影响小：RGB 相机录制时存成 q95 JPEG 再转 h264，真机端没做这一步 JPEG 编解码。
  - `test_gelsight_runtime.py` 固定了这些默认值。
- 复位姿态暂时保留采集端的初始姿态（-90, 0, -90, 0, 90, 90 度）。数据集里各条 episode 实际从约 [-1.52, -0.50, -0.78, -0.34, 1.53, 2.07] rad 开始，改进放到第 8 节，和锁轴一起做。
- 没做：GelSight 当时没接在 118 上，真实摄像头读取没有上机测；以后接上先跑 `check_real_hardware.py --execute --gelsight`。两个原始数据转换脚本支持单臂格式放到第 8 节。

### 任务 7：测试

放在 `tests/xtrainer/`。不加载完整 PaliGemma 的测试用随机张量测读出和 mask。需要权重的测试在缺少 `encoder.pt` 时失败并说明路径。

新增测试至少覆盖：

- 读出形状 `[B, K, width]`；
- 编码器无梯度，且不出现在 `state_dict` 和优化器参数里；
- 准备好的 `coverage_mask` 只有一个手指槽；
- 标记点编码：在一张合成点阵图上得到 63 个点，平移后 (dx, dy) 等于平移量，无变化时 Z 接近 0；
- 归一化不改 GelSight 数值；
- prompt 里的状态是 7 维；
- 从缺少读出键的 state dict 加载不报错；
- 推理时 batch 维的补齐；
- 数据集校验接受两路相机加 GelSight，并拒绝 `right_wrist` 和 14 维状态；
- `run_real_planner.py` 入口显式报错。

现有测试按 14 维、三相机断言，要随契约一起改：`test_training_contract.py`、`test_pi05_integration.py`、`test_real_environment.py`、`test_turbo_conversion.py`、`test_websocket_transport.py`、`test_run_real_planner.py`、`test_rtc_runner_timing.py`。`test_dobot_protocol.py` 测的是保留不动的硬件文件，不改。

## 7. 实现顺序

任务 0 已经定下点阵、信号定义和参考帧，手指槽、朝向和四键标定也已写进 `tactile.json` 草稿并用数据核对过，Z 的基线、死区、量程和坏角偏置也已统计写入，模型包和模态也已定下（`lingbot-touch-tiny`，`magnetic` + `xyz`），剩下的只有滑移段的跟踪。用 GelSight SDK 深度图走 `visuotactile` 的设想记在 `doc/gelsight_depth_route.md`，主线不等它。代码可以从任务 1、2 同时开始，任务 3 依赖 2，任务 4、5 依赖 0 和 3，任务 6 依赖 5 的检查点字段，任务 7 跟着每一项写。

GelSight 的读取方式已由采集端确定（V4L2 摄像头，见第 5 节），不需要等 SDK。标记点编码是转换和真机共用的同一份代码；它在 42 Hz 下逐帧跟踪的版本，要在任务 4 之前写好并用可视化工具核对。

## 8. 下一部分

下一阶段的完整计划（含训练、滑移跟踪和需要真机的部分）见 [tactile_next_plan.md](../tactile_next_plan.md)。

### 8.1 复位姿态和锁轴

这一版保留现在的 `XTRAINER_LEFT_RESET_POSE`（采集端初始姿态），先上机跑通。之后要做：

- 复位姿态改到数据集 episode 开头的分布（约 [-1.52, -0.50, -0.78, -0.34, 1.53, 2.07] rad），需要在真机上确认路径安全。
- 锁轴：采集时关节 1 到 5 锁定（`axis_lock.json`），只有关节 6 和夹爪在动。真机推理是否同样锁住关节 1 到 5（只执行关节 6 和夹爪，或者对 1 到 5 的动作限幅），和复位姿态一起定。
- 两项都改 `constants.py`、`run_real.py`、`environment.py`，以及对应的测试；服务端 `metadata.reset_pose` 跟着变。

### 8.2 转换脚本支持单臂格式（任务 4 剩余）

两个原始数据转换脚本支持单臂格式 `xtrainer-single-arm-gelsight/1`：7 维、`top` 和 `left_wrist` 两路相机，GelSight 从原始 JPEG 直接算 `observation.tactile.gelsight`（复用 `gelsight_markers.py`，和 `add_tactile_to_dataset.py` 同一套逐帧规则），按偶数帧降到 21 Hz。远端 `~/Gelsight/convert/convert_screw_to_lerobot.py` 能读这个格式，但不在本仓库，并且把 GelSight 写成视频，只作参考。完成标准：对 Cup_top_1216 的原始数据转换一遍，结果与 `Cup_top_1216_phases_21hz_v3_tactile` 的动作、状态和触觉逐帧相同（阶段标签除外）。

### 8.3 Planner 兼容（待商议）

这一版 `run_real_planner.py` 入口直接报错。要让 Qwen planner 和左臂触觉版 Pi05 一起闭环，需要先商定：

- planner 看哪些输入：是否也看 GelSight（RGB、标记点编码或不看），以及相机从三路变两路后的提示词；
- 子任务和阶段：`subtasks.yaml` 与数据集 `phase_index` 的对应关系，切换子任务时触觉窗口和参考帧是否重置；
- `run_real_planner.py` 怎样复用新的 `run_real.py`（7 维、两路相机、触觉窗口、复位与等夹爪流程）；
- 测试与真机验证方式。

详情商议后再写成任务。
