# 触觉接入：最小修改任务

基座是未改过的 X-Trainer Pi05。这一版只接左臂：顶部相机、左手相机、一块 GelSight。触觉编码器只用 `Ref repo/lingbot-touch` 的冻结推理接口。本文是开工清单，不是实现。

GelSight 的另一条接法是 [Vision-Direct](vision_direct.md)：RGB 直接作为图像进入 planner 和 Pi05，不用本文件的编码器。两条计划互斥，一个检查点只走其中一条。

## 1. 这一版的观测和动作

状态和动作都是左臂 7 维，取自原来的 14 维布局的前 7 维：

| 下标 | 名称 |
| --- | --- |
| 0–5 | `left_joint1.pos` … `left_joint6.pos`（弧度） |
| 6 | `left_gripper.pos`（0–1） |

图像只有两路，字段名沿用基座：

- `observation.images.top`
- `observation.images.left_wrist`

触觉只有一块 GelSight，模态是 `visuotactile`。数据集字段是 `observation.tactile.gelsight`。右臂、右手相机、第二块触觉都不进入这一版的数据、训练和真机协议。

Pi05 前缀的顺序是：两路相机的 SigLIP token，然后是 GelSight 读出的 token，然后是语言 token（任务文本 + 离散化后的 7 维状态）。这与 `embed_prefix` 现有的 图像 → `proprio_history_proj` → 语言 顺序一致（MEM 关闭时中间一段为空）。动作专家只看这个前缀。

GelSight 的接法：

1. 对这一块传感器调用一次冻结的 LingBot-Touch，得到 `EncoderOutput`，其中 `latent` 为 `[B,N,C]`，`address.time_id`、`address.finger_id` 为 `[N]`。
2. 用 K 个可学习 query 做 cross-attention，压成 K 个向量，再线性投影到 PaliGemma 宽度（与 `proprio_history_proj` 的 `paligemma_config.width` 相同）。key 侧加上按 `address.time_id` 索引的可学习时间嵌入：编码器的 RoPE 只作用在它内部，`latent` 本身不带显式时间位置。
3. 把这 K 个向量 cast 到前缀嵌入的 dtype，放进 `PI05Pytorch.embed_prefix`，`att_mask` 用 0，和图像 token 处在同一个前缀块里。

K 做成配置，默认 8。GelSight 的 RGB 帧留在传感器侧，用来解出触觉量；它不是第三路 SigLIP 相机。LingBot-Touch 的 `prepare_sensor_input` 只接受 `measurement="z"` 或 `"xyz"`，明确不接受 RGB。状态维数改为 7 之后，仍然放进 prompt 的离散化状态，不把 GelSight 数值拼进这条状态。

`use_tactile` 默认 `false`，只表示读出模块不加载。相机集合、7 维状态和动作是这一版 X-Trainer 脚本的固定契约，不随这个开关变回三相机或 14 维。

## 2. 保持不动

- 控制频率 21 Hz，`chunk_size = 50`，`n_obs_steps = 1`。
- `use_visual_memory`、`use_proprioceptive_memory`、`use_relative_actions`、`empty_cameras`、RTC 训练（`rtc_training_max_delay = 0`）都保持关闭。推理侧的 guided RTC 按 `configs/xtrainer/deploy.yaml` 保持开启，只把它的动作前缀改成 7 维（见任务 6）。
- Planner、`subtasks.yaml`、子任务文本、`run_real_planner.py` 的逻辑。这一版不支持 planner 闭环，见任务 6 的处理方式。
- PaliGemma、动作专家、SigLIP 的结构。`train_pi05.yaml` 默认是全参微调；如果用 `--peft`，LoRA 目标模块不扩大到这些主干上。
- LingBot-Touch 的权重和源码。只调用 `load_encoder`、`prepare_sensor_input`（需要几何变换时再加 `normalize_positions`）。编码器不注册成 `PI05Pytorch` 的子模块，避免它进入优化器和 `model.safetensors`。
- 基座里右臂、右手相机的实现文件先留在仓库里（`realsense_camera.py`、`dobot_xtrainer.py`、`check_real_hardware.py`）。这一版的转换、训练校验、策略服务和 `run_real.py` 不打开它们。`dobot_xtrainer.py` 不用改：真机动作由 `environment.py` 自己切片后调用 `move_joints`，14 维的 `split_xtrainer_arm_action` 只在测试里用到。
- `XTRAINER_RESET_POSE`（14 维）不改，另加左臂常量，见任务 6。

## 3. 依赖与模型包

LingBot-Touch 锁定 `numpy==2.4.4`，本仓库要求 `numpy<2.3.0`，直接安装会冲突。做法固定为不带依赖的可编辑安装，沿用本仓库已有的 torch 和 numpy：

```powershell
pip install --no-deps -e "E:\X-Trainer\VTLAs\Ref repo\lingbot-touch"
```

它装进来的两个顶层包是 `tactile_jepa_inference` 和 `data_interfaces`。本仓库里不要再新建同名模块。任务 0 必须在本仓库环境（当前的 numpy）下跑通，不能只在 lingbot-touch 自己的环境里验证。

模型包不在源码仓库里，要用有权限的账号从 ModelScope 或 Hugging Face 下载 `lingbot-touch-tiny` 的 `config.json` 和 `encoder.pt`，放进 `checkpoints/lingbot-touch-tiny/`（相对本仓库根目录）。两者必须成对，不能改名或改架构。

## 4. 还要写死的 GelSight 契约

GelSight 属于视觉触觉，走 `visuotactile`。LingBot-Touch 自带的视觉触觉样例是 Sharpa 五指、每指 200 个标量点，预训练的视觉触觉布局是指尖球面上的 200、96、32 点。一块 GelSight 对不上这个样例。通用接口允许 `F=1`：调用方传 `finger_names=[<槽名>]` 和形状 `[1,M]` 的 `coverage_mask`，`prepare_sensor_input` 会自动把另外四指补成全零、`coverage_mask=False` 的空槽。不能把同一块胶的读数复制进去。LingBot-Touch 的指南明确写了：部分手输入的下游效果要单独验证。

在改模型之前，先写一份 `configs/xtrainer/tactile.json`。缺任何一项就不要开始任务 4 以后的工作。

| 项 | 要确定的内容 |
| --- | --- |
| 安装位置 | 这块胶对应 `thumb, index, middle, ring, pinky` 中的哪一个名字。只占这一个槽 |
| 左右手 | 这块胶装在左手。LingBot-Touch 要求 `canonical_right`，`normalize_positions` 强制 `det(rotation)=+1`，不处理镜像。契约里写明左手点坐标到 canonical-right 的镜像方式（哪一轴取反），并在旋转标定之前做 |
| 布局 | 点数 M、点序、`coverage_mask`。真实点即使信号为 0 也是 `True` |
| 重采样 | 是否重采样到预训练布局 200、96、32 之一。需要时提供人工核对过的 `FixedSpatialSampler` 的 `indices` 和 `weights`；点数相同不代表对应关系正确。`prepare_pretraining_reference_input` 的 240×240 形变图通路要求五指齐全，这一版不能用 |
| 几何 | 已是 `canonical_spherical`，或带一份四键标定（`rotation`、`coordinate_origin`、`radius`、`offset_xyz`）的 `sensor_xyz`。标定来自胶面几何和参考模板，不从当前读数拟合。GelSight 是平面胶，不要把局部贴片拉伸成整个指尖 |
| 信号 | 从 GelSight 解出的量是标量还是三轴，正方向，零点（去偏置、去漂移），以及固定量程 `scales_xyz`。标量放 Z、XY 置 0 |
| 归一化 | 只在策略里调用 `prepare_sensor_input` 时发生一次：除以 `scales_xyz`，然后 Z 裁到 `[0,1]`、XY 裁到 `[-1,1]`。这一步不减零点，所以数据集和真机 payload 里存的都是"已去零点、未除量程"的物理量，而且 Z 必须非负，否则负值会被裁成 0。监控裁剪比例 |
| 时间窗 | T 能被 `tubelet_size` 整除。先用 Tiny（tubelet 为 2），T=16。T 按录制帧计数，21 Hz 下约 0.76 s |
| 模型包 | `checkpoints/lingbot-touch-tiny/` 里成对的 `config.json` 和 `encoder.pt`，以及 `encoder.pt` 的 sha256 |

`pos_xyz`（已转换到 canonical 空间）和 `coverage_mask` 是传感器常量，放进 `tactile.json` 和策略 config，不按帧存储。

token 数是 `N = (T / tubelet_size) × coverage_mask.sum()`；所有点都有效时为 `(T / tubelet_size) × M`。这些 token 留在读出模块里，前缀只增加 K 个向量。

## 5. 数据流

采集端不在本仓库。本仓库只消费约定好的字段。

每一帧：

- `observation.state` 和 `action`：`float32`，形状 `(7,)`，关节名见第 1 节。
- `observation.images.top`、`observation.images.left_wrist`：RGB。
- `observation.tactile.gelsight`：`float32`，单帧，已去零点、未除量程的触觉量，形状在契约里定死（标量时为 `(M,)`，三轴时为 `(M, 3)`），带 `names`。

GelSight 必须按录制帧对齐采样：每个控制帧一份。转换时显式传 `--fps 21`，两个转换脚本的默认值 30 与真实频率不符。

时间窗不在转换时复制 T 份。`PI05Config` 增加 `tactile_observation_delta_indices`：`use_tactile` 时为 `range(-(T-1), 1)`，否则为 `None`。`src/lerobot/datasets/factory.py` 的 `resolve_delta_timestamps` 现在把图像和状态以外的 `observation.*` 键都交给 `observation_delta_indices`（`None`），需要在那里为 `observation.tactile.gelsight` 单独加一个分支。`observation_delta_indices` 保持 `None`。

训练时 dataloader 堆出 `[B,T,...]` 的窗口，再由策略按 `tactile.json` 放进唯一的手指槽。episode 开头不够 T 帧时，`delta_window` 会把下标夹到 episode 起点，也就是重复最早一帧，并给出 `observation.tactile.gelsight_is_pad`。这是时间填充，不改 `coverage_mask`，读出模块也不用 `_is_pad`，保证训练和推理一致。

推理不走数据集。真机客户端保留长度 T 的环形缓冲，在 21 Hz 控制循环里每个控制帧 push 一次（不按 GelSight 原生帧率），执行动作块期间也持续 push。每次请求带上一块 GelSight 的 `[T,...]` 窗口，以及两张当前图像和 7 维状态。编码发生在策略服务上，和一次 `predict_action_chunk` 放在一起，不放进 21 Hz 的动作播放循环。

`AddBatchDimensionProcessorStep` 只给 state 和图像加 batch 维，不会处理 GelSight。约定由 `PI05Policy` 统一处理：GelSight 输入是 3 维（标量）或 4 维（三轴）时按已带 batch 处理，少一维时补上 batch 维。

`dataset_to_policy_features` 会把 `observation.tactile.gelsight` 收成 `FeatureType.STATE`。`NormalizerProcessorStep` 的 `normalize_observation_keys` 默认是 `None`，意思是全部归一化，而 `make_default_policy_processor_steps` 不接受这个参数。所以 `processor_pi05.py` 要显式设成"全部输入特征减去 `observation.tactile.gelsight`"，这个集合会随预处理器 JSON 一起保存。7 维状态仍走原来的 quantile，并进入离散化 prompt。两路相机仍走原来的图像处理。

## 6. 任务

按顺序做。前一项的完成标准没过，不开始下一项。

### 任务 0：冻结 GelSight 契约

按第 3 节安装依赖、下载模型包。写出 `configs/xtrainer/tactile.json`，不填假标定。用一块 GelSight 的真实样本，在本仓库环境里跑通 `prepare_sensor_input(..., modality="visuotactile", finger_names=[<槽名>], measurement=..., scales_xyz=...)` 和 `load_encoder(...).encode`，打印 `latent.shape`、`address.time_id.shape`、`address.finger_id.shape`。T、M、手指槽和有限值都要与契约一致。准备好的 `coverage_mask` 只有一个手指槽为 `True`，`finger_id` 只出现这一个槽号。记录裁剪比例。

完成标准：同一条样本连续两次 encode 结果一致；`encoder.pt` 的 sha256 已写进契约。

### 任务 1：配置开关

改 `src/lerobot/policies/pi05/configuration_pi05.py` 和 `configs/xtrainer/train_pi05.yaml`。

X-Trainer 这一版的策略配置写明 7 维状态和动作、两路相机。增加 `use_tactile: false`，以及打开时才读取的字段：

- `tactile_bundle`
- `tactile_bundle_sha256`
- `tactile_modality`（固定 `visuotactile`）
- `tactile_queries`
- `tactile_window`
- `tactile_finger`
- `tactile_pos_xyz`
- `tactile_coverage_mask`
- `tactile_scales_xyz`
- `tactile_measurement`

还要增加 `tactile_observation_delta_indices` 属性。`tactile_bundle` 允许部署时覆盖路径，但加载时必须校验 sha256。

完成标准：配置能表达第 1 节的观测集合。`use_tactile=false` 时不要求 GelSight 特征。

### 任务 2：读出模块，先不接进 Pi05

新增 `src/lerobot/policies/pi05/tactile.py`。

- 编码器由调用方加载，放在模块外面，`eval()`，前向包在 `torch.no_grad()` 里。`TargetEncoder` 本身已冻结，调用方不用再改它。
- 读出模块接收一块 GelSight 的一次 `EncoderOutput`。query 只对 `latent` 做 cross-attention，key 加 `address.time_id` 的时间嵌入。
- 输出形状 `[B, K, width]`。
- `C` 用编码器的 `target_dim`，不写死。

完成标准：用任务 0 的样本，读出形状正确，编码器参数没有梯度。

### 任务 3：插进前缀

改 `src/lerobot/policies/pi05/modeling_pi05.py`。

- `embed_prefix` 增加可选的触觉嵌入。有则插在图像循环之后、语言 token 之前，`att_mask` 为 0，dtype 与其他前缀嵌入一致。
- `forward` 和 `sample_actions` 把这个参数传下去。
- `PI05Policy.forward` / `predict_action_chunk` 在 batch 里有 GelSight 且 `use_tactile` 时才编码：补 batch 维，然后 `prepare_sensor_input`，然后 `encode`，再读出。
- 编码器挂在 `PI05Policy` 上时不能直接 `self.x = encoder`，那样会被 `nn.Module` 注册成子模块。用 `object.__setattr__` 或普通容器持有。`policy.to(device)` 不会移动它，要在策略里显式管理它的 device。
- `get_optim_params` 覆盖不到编码器参数。
- `_prepare_pretrained_state_dict` 对读出模块的全部参数键做 `setdefault`，做法同现有的 `model.proprio_history_proj.*`。`from_pretrained` 默认 `strict=True`，不这样做的话，从 `pi05_base` 首次加载、以及 LoRA 部署时加载 base 都会因缺键失败。

完成标准：打开触觉时，从 `pi05_base` 能加载成功，前缀长度增加 K。动作内部仍补到 `max_action_dim`，输出裁回 7 维。

### 任务 4：数据集

改：

- `scripts/xtrainer/convert_raw_to_lerobot.py`
- `scripts/xtrainer/convert_raw_to_lerobot_turbo.py`
- `src/lerobot/datasets/factory.py`
- `scripts/xtrainer/train_pi05.py` 的特征校验

转换结果：

- `observation.state` 和 `action` 为 7 维，关节名见第 1 节。原始 pickle 仍是 14 维，取前 7 维，夹爪校验只看下标 6。
- 图像恰好是 `top` 和 `left_wrist`。
- 是否写 `observation.tactile.gelsight` 按整个数据集决定（命令行开关），因为 LeRobot 的 features 在 `create` 时就固定了。打开后任何一帧缺字段、形状不对或有非有限值，都直接报错，不跳过。

`train_pi05.py` 按这个集合校验，`validate_resume` 同步改成 7 维、两路相机。多出来的 `right_wrist`，或状态仍是 14 维，都判为不符合这一版。

`resolve_delta_timestamps` 对 `observation.tactile.gelsight` 使用 `tactile_observation_delta_indices`。

完成标准：转换后的 `meta/info.json` 仍是 v3.0，`fps` 为 21。抽一帧得到的触觉窗口长度是 T，开头帧的填充是最早一帧的重复。

### 任务 5：训练入口和归一化

改 `scripts/xtrainer/train_pi05.py`、`src/lerobot/policies/pi05/processor_pi05.py`。

- 预处理器的 `normalize_observation_keys` 显式设成不含 `observation.tactile.gelsight` 的集合（默认 `None` 会归一化全部）。
- prompt 里的离散化状态是 7 个数。
- 用 `--peft` 并打开触觉时，把读出模块加进 `_get_default_peft_targets` 的 `modules_to_save`。LoRA 适配器里没有它的预训练权重，不整模块保存就会在加载时丢掉。这与现有 `model.proprio_history_proj` 的处理相同。全参微调时不需要这一步。

完成标准：打开触觉后，可训练参数只比关闭时多出读出模块。检查点不包含 `encoder.pt`，加载时编码器仍从 `tactile_bundle` 读取，并通过 sha256 校验。

### 任务 6：策略服务和真机

改以下文件。GelSight 读取放到新文件 `deploy/xtrainer/real/hardware/tactile.py`。

- `deploy/xtrainer/pi05_policy.py`
- `deploy/xtrainer/real/constants.py`
- `deploy/xtrainer/real/environment.py`
- `scripts/xtrainer/run_real.py`
- `scripts/xtrainer/serve_mock_policy.py`

- payload 的 `state` 是 7 维有限值。
- `images` 恰好包含 `top` 和 `left_wrist`。
- `use_tactile=true` 时 payload 还包含 `tactile.gelsight`，形状与训练窗口一致（`[T,M]` 或 `[T,M,3]`）。缺字段或形状不对就拒绝。
- 客户端环形缓冲与训练的 delta 对齐：每个控制帧 push 一次，不足 T 帧时重复最早一帧。
- 返回的动作是 `(actions_per_chunk, 7)`。`metadata` 的 `action_dim`、`state_dim` 为 7。
- RTC 前缀 `prev_chunk_left_over` 的校验改成 7 维。
- `constants.py` 新增 `XTRAINER_LEFT_RESET_POSE = XTRAINER_RESET_POSE[:7]`，用于 `metadata` 的 `reset_pose` 和 warmup。原来的 14 维常量不动。
- `environment.py` 只连左臂、左夹爪和两路相机：`_read_state` 返回 7 维，`_validate_action` 和 `_limit_action` 按 7 维（关节 `0:6`、夹爪 `6`），`apply_action` 只发左臂和左夹爪，`IMAGE_KEYS` 只含两路。
- `run_real.py` 的 `ACTION_DIM`、`_validate_server_metadata`、`policy_images`、`build_environment`、参数解析里的右臂和右相机都去掉。
- `warmup` 用全零触觉窗口只为了走通形状；正式请求不用这份零窗口。

`run_real_planner.py` 通过 `import run_real as rr` 复用了 `policy_images`、`build_environment`、`_validate_server_metadata`、`run_control_loop`，改完 `run_real.py` 后它不能再按 14 维、三相机工作。这一版不支持 planner 闭环：在 `run_real_planner.py` 入口加一个显式报错，说明它不适用于左臂触觉版本。这是它唯一的改动，planner 逻辑不改。

完成标准：服务对一条任务 0 的窗口返回有限的 7 维动作块（RTC 开关两种情况都要测）。

### 任务 7：测试

放在 `tests/xtrainer/`。不加载完整 PaliGemma 的测试用随机张量测读出和 mask。需要权重的测试在缺少 `encoder.pt` 时失败并说明路径。

新增测试至少覆盖：

- 读出形状 `[B, K, width]`；
- 编码器无梯度，且不出现在 `state_dict` 和优化器参数里；
- 准备好的 `coverage_mask` 只有一个手指槽；
- 归一化不改 GelSight 数值；
- prompt 里的状态是 7 维；
- 从缺少读出键的 state dict 加载不报错；
- 推理时 batch 维的补齐；
- 数据集校验接受两路相机加 GelSight，并拒绝 `right_wrist` 和 14 维状态；
- `run_real_planner.py` 入口显式报错。

现有测试按 14 维、三相机断言，要随契约一起改：`test_training_contract.py`、`test_pi05_integration.py`、`test_real_environment.py`、`test_turbo_conversion.py`、`test_websocket_transport.py`、`test_run_real_planner.py`、`test_rtc_runner_timing.py`。`test_dobot_protocol.py` 测的是保留不动的硬件文件，不改。

## 7. 实现顺序

任务 0 剩下的是 GelSight 的点阵、手指槽、左右手镜像、几何和量程。代码可以从任务 1、2 同时开始，任务 3 依赖 2，任务 4、5 依赖 0 和 3，任务 6 依赖 5 的检查点字段，任务 7 跟着每一项写。

GelSight 的设备驱动在 SDK 和标定明确之后再写。在那之前，转换脚本和策略服务都吃已经解好的数组。
