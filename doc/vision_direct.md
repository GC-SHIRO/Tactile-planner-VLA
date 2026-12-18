# Vision-Direct

基座是未改过的 X-Trainer Pi05。机器范围与 [触觉接入](tactile_integration.md) 相同：只接左臂，观测是顶部相机、左手相机、一块 GelSight。区别是 GelSight 的 RGB 直接作为一路图像，同时进入 Pi05 和 planner。不用 LingBot-Touch，不做标量形变，不增加读出模块。

两条计划互斥。一个检查点只走其中一条。

## 1. 观测和动作

状态和动作仍是左臂 7 维：

| 下标 | 名称 |
| --- | --- |
| 0–5 | `left_joint1.pos` … `left_joint6.pos`（弧度） |
| 6 | `left_gripper.pos`（0–1） |

图像三路，都是 RGB，字段名如下。Pi05 的前缀按这个顺序编码：

| 顺序 | 字段 | 谁看 |
| --- | --- | --- |
| 1 | `observation.images.top` | Pi05 和 planner |
| 2 | `observation.images.left_wrist` | 只进 Pi05 |
| 3 | `observation.images.gelsight` | Pi05 和 planner |

右臂、右手相机不进入这一版的数据、训练和真机协议。没有 `observation.tactile.gelsight`。

GelSight 帧按传感器输出的方向原样保存，不旋转。分辨率是 320×240（宽×高），数据集里的形状是 `[240, 320, 3]`。原始目录由转换参数 `--gel-dir` 指定，默认 `gel1Img`，与 `topImg`、`leftImg` 同级，帧号与 `observation/*.pkl` 对齐。Pi05 侧和其他相机一样，由现有的 `resize_with_pad` 补到 224 并归一化到 `[-1, 1]`，再送进 SigLIP。Planner 侧不缩放，沿用现在 top 相机「原图进 Qwen」的做法。

## 2. 怎么进 Pi05

`PI05Pytorch._preprocess_images` 已经会把 `config.image_features` 里的每一路做成一组 SigLIP token，并放进 `embed_prefix`。Vision-Direct 只增加第三路图像特征，不改前缀结构。

一帧 GelSight 对应一块和 top、left_wrist 相同长度的图像 token。三块都使用 `att_mask = 0`，和语言 token 在同一个前缀块里。动作专家看得到这三路图像。7 维状态仍然只出现在离散化后的 prompt 里。

`use_visual_memory`、`use_proprioceptive_memory`、`empty_cameras` 保持关闭。GelSight 是当前这一帧，不堆 T=16 的时间窗。

## 3. 怎么进 planner

现在的 planner 由 `tools/planner/planner_prompt.yaml` 的 `camera_key: observation.images.top` 限制为只发一路图像。`VlmPlanner.observation_blocks` 会跳过其他键。系统提示写的是 “You see the workspace from the top camera.” 历史长度是 3，所以一次请求是 4 张图（当前 1 张 + 历史 3 张）。vLLM 的图像上限是 5。

Vision-Direct 把每次观测改成两张图，顺序固定为 top，然后 gelsight。`observation_blocks` 已有 `Camera: {key}` 的文字标题，保留它，用来区分两路。历史 3 步加上当前观测，一次请求是 8 张图。

因此要改四处，并且重新做 SFT、重新训练 planner。旧的 planner 检查点不能直接沿用，因为提示文本和图像张数都写进了训练样本。

- `planner_prompt.yaml`：`camera_key` 改成有序列表 `camera_keys`，值为 `observation.images.top`、`observation.images.gelsight`。系统提示改成同时看到顶部工作区和 GelSight 接触面。子任务列表和 `subtasks.yaml` 不改。
- `src/lerobot/rollout/planner.py`：按 `camera_keys` 的顺序取图，不再用单个 `camera_key` 过滤。
- `tools/planner/make_planner_sft.py` 和 `planner_common.py`：每个历史步和当前步都导出这两路帧，并按同一顺序填进 prompt。
- 部署 vLLM 的 `--limit-mm-per-prompt` 把 `image` 从 5 提高到至少 8。`--max-model-len 8192` 保持不变：640×480 的 top 图大约 300 个视觉 token，320×240 的 GelSight 约为它的四分之一，一次请求 4 张 top 加 4 张 GelSight 约 1500 个视觉 token，加上文本仍在 8192 以内。

左手相机不发给 planner。Planner 用顶视判断步骤，用 GelSight 判断接触；腕部图像只服务于 Pi05 的动作。

## 4. 保持不动

- 控制频率 21 Hz，`chunk_size = 50`，`n_obs_steps = 1`。数据集的 fps、`run_real.py --control-hz` 的默认值都是 21。转换脚本的 `--fps` 必填，填原始帧的真实采集频率。采集频率更高的数据（如 42 Hz）用 `tools/dataset_fixes/lerobot_v3_resample_fps.py` 降采样到 21 Hz；该工具拒绝升采样。
- `use_relative_actions`、RTC 训练保持关闭。推理侧 guided RTC 仍按 `configs/xtrainer/deploy.yaml`，动作前缀是 7 维。
- PaliGemma、动作专家、SigLIP、Qwen 视觉编码器的结构。
- 子任务文本。只改 planner 的系统提示和它实际收到的图像。
- LingBot-Touch 不安装、不加载。

## 5. 任务

### 任务 0：冻结 GelSight 图像契约

已定：`--gel-dir` 手动传入目录名，默认 `gel1Img`。每帧 320×240 RGB，方向是传感器自己的输出。不记录形变量或点阵。

完成标准：抽一集，三路图像帧数相同，GelSight 全是 HWC uint8、形状 `[240, 320, 3]`。

### 任务 1：数据集

改 `scripts/xtrainer/convert_raw_to_lerobot.py` 和 `convert_raw_to_lerobot_turbo.py`。

转换结果：

- `observation.state` 和 `action` 为 7 维，关节名见第 1 节。
- 图像恰好是 `top`、`left_wrist`、`gelsight`，dtype 与另外两路相同（默认 video）。
- `meta/info.json` 里这三路的书写顺序就是 Pi05 的编码顺序。

`scripts/xtrainer/train_pi05.py` 按这个集合校验。出现 `right_wrist`、缺少 `gelsight`，或状态仍是 14 维，都判为不符合。

完成标准：转换后的数据集仍是 LeRobot v3.0。三路视频都能按帧号对齐解码。

### 任务 2：Pi05 训练和服务

配置见 `configs/xtrainer/train_pi05.yaml`。不增加触觉开关，也不增加新模块。

`deploy/xtrainer/pi05_policy.py` 的 `images` 恰好包含这三路，每路都是非空 HWC uint8 RGB。返回动作是 `(actions_per_chunk, 7)`。JPEG 传输沿用 `image_codec.py`，GelSight 和其他相机走同一条编码。

完成标准：一次推理的前缀比两路相机多出一组 SigLIP token，动作是有限的 7 维。

### 任务 3：真机图像

在 `deploy/xtrainer/real/` 增加 GelSight 的 RGB 读取，输出键 `observation.images.gelsight`。`environment.py` 和 `scripts/xtrainer/run_real.py` 打开 top、left_wrist、gelsight，不打开 right_wrist，不下发右臂动作。

GelSight 设备必须直接输出 320×240；尺寸不符时读取报错，不做缩放，避免真机画面和训练数据的处理方式不同。

完成标准：同一次观测里三张图的时间差在一个控制周期内，GelSight 的分辨率与任务 0 一致。

### 任务 4：Planner 数据、训练和在线请求

按第 3 节改提示、取图顺序和 SFT 导出，然后重新训练 planner。`run_real_planner.py` 的在线查询把 top 和 gelsight 放进同一次 `obs`，顺序与训练一致。日志里的查询帧两张都留下。

`tools/planner/eval_planner.py` 用同一对相机键离线回放。

完成标准：一条训练样本里，每个 “Observation” 和 “Current observation” 下面都是先 top、后 gelsight。在线请求的图像张数是 `(history + 1) × 2`。Planner 回复仍是原来的子任务 JSON，Pi05 只消费其中的任务文本。

### 任务 5：测试

放在 `tests/xtrainer/`。

至少覆盖：数据集相机集合恰好是这三路；Pi05 payload 拒绝缺 GelSight 或把它当成 float 触觉向量；planner 的 `observation_blocks` 在 `camera_keys` 下按 top、gelsight 的顺序输出，并且不包含 `left_wrist`。

## 6. 实现顺序

任务 0 只确定图像文件怎么摆。任务 1 和 3 可以接着做。任务 2 依赖任务 1 的数据集。任务 4 依赖任务 1 里已经对齐的 top 和 gelsight 视频，与 Pi05 的权重无关。任务 5 跟着每一项写。
