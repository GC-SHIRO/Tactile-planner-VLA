# 5090 训练命令（wty@192.168.20.20）

训练两组检查点：带触觉、不带触觉，都开停止头，其余设置相同。命令按顺序粘贴即可。参数含义见 [README](../README.md) 第 6 节，训练后的判断标准见 [tactile_next_plan.md](tactile_next_plan.md) A2。

## 0. 机器现状（2026-12-21 检查）

| 项目 | 情况 |
| --- | --- |
| GPU | RTX 5090，32 GB，检查时空闲。机器有多人使用，开跑前先看 `nvidia-smi` |
| 磁盘 | `/home` 剩 839 GB，`/Volume` 剩 3.0 TB |
| conda 环境 | `xtrainer-pi05` 已有，torch 2.8.0+cu128、transformers 5.5.4、peft 0.22.0，**不用重装** |
| Pi05 基座 | `/Volume/Tactile-planner-VLA/models/pi05-base` 已有，sha256 和 118 上的一致 |
| 缺的 | 本分支代码、v3 触觉数据集（2.5 GB）、LingBot-Touch 模型包（21 MB） |

**注意**：`xtrainer-pi05` 环境里的 `lerobot` 指向 `/Volume/Tactile-planner-VLA`，那里是 `vision-direct` 分支，没有触觉和停止头。所以本分支另外克隆一份，并且**每次开新终端都要先执行第 2 节**，用 `PYTHONPATH` 指到本分支的代码。不要在那个目录里切换分支。

## 1. 准备（只做一次）

```bash
git clone -b tactile-encoder https://github.com/GC-SHIRO/Tactile-planner-VLA.git /Volume/Tactile-Encoder
cd /Volume/Tactile-Encoder
mkdir -p models checkpoints outputs/logs
ln -s /Volume/Tactile-planner-VLA/models/pi05-base models/pi05-base
rsync -aL --info=progress2 dobot@192.168.20.118:Gelsight/VLA/Lingbot-Tactile/checkpoints/lingbot-touch-tiny checkpoints/
rsync -a --info=progress2 dobot@192.168.20.118:Gelsight/dataset_lerobot/Cup_top_1216_phases_21hz_v3_tactile ~/dataset/
```

两条 `rsync` 会要 118 的密码。118 连不上时，数据集也可以从 Hugging Face 下载（先执行第 2 节）：

```bash
HF_HUB_OFFLINE=0 hf download ShiroAkiyama/cup_top_1216_phases_21hz_v3_tactile --repo-type dataset --local-dir ~/dataset/Cup_top_1216_phases_21hz_v3_tactile
```

## 2. 每次开终端先执行

```bash
cd /Volume/Tactile-Encoder
conda activate xtrainer-pi05
export PYTHONPATH=$PWD/src:$PWD:$PWD/third_party/lingbot-touch
export HF_HUB_OFFLINE=1
export D=$HOME/dataset/Cup_top_1216_phases_21hz_v3_tactile
```

检查代码路径，必须打印 `/Volume/Tactile-Encoder/src/lerobot`：

```bash
python -c "import lerobot; print(lerobot.__path__[0])"
python tools/check_environment.py --require-cuda
python scripts/xtrainer/train_pi05.py --dataset-root $D --tactile --stop-head --holdout-episodes 5,23,41,67,88 --dry-run
```

最后一条只打印训练命令，同时核对数据集字段、模型包 sha256 和停止词。报错就先不要往下跑。

## 3. 冒烟（每组约 5 分钟）

```bash
nvidia-smi
python scripts/xtrainer/train_pi05.py --dataset-root $D --tactile --stop-head --holdout-episodes 5,23,41,67,88 --batch-size 8 --steps 300 --output-dir outputs/train/smoke_touch 2>&1 | tee outputs/logs/smoke_touch.log
python scripts/xtrainer/train_pi05.py --dataset-root $D --stop-head --holdout-episodes 5,23,41,67,88 --batch-size 8 --steps 300 --output-dir outputs/train/smoke_no_touch 2>&1 | tee outputs/logs/smoke_no_touch.log
```

加载基座要 2 到 3 分钟，这段时间没有进度条，属正常。之后每 50 步打印一行。看汇总：

```bash
grep -aoE "step:[0-9K]+ |grdn:[0-9.]+|mem_gb:[0-9.]+|flow_loss:[0-9.]+|stop_loss:[0-9.]+|stop_acc:[0-9.]+|stop_label_mean:[0-9.]+" outputs/logs/smoke_touch.log | paste - - - - - - -
```

通过的标准：

- `flow_loss` 和 `stop_loss` 都在下降，没有 NaN。
- `num_learnable_params`：带触觉约 24.1 M，不带约 20.2 M。差的部分是触觉读出层。
- `grdn`（裁剪前的梯度范数）：不带触觉约为 1。**带触觉时开头有几百**，应该降下来。实测 batch 8 在 60 步内从 97 降到 7，batch 4 在 60 步后还有约 200。300 步后如果仍在 100 以上，先不要开始正式训练。
- `stop_acc` 高不代表学会了停止：`done` 帧只占约 4%，全猜"继续"也有约 96%。停得准不准要看第 5 节的 AUC。

输出目录已存在时会报错。重跑前换一个 `--output-dir`，或者先删掉旧的冒烟目录。

## 4. 正式训练

放在 tmux 里跑，断开 SSH 不受影响。进入 tmux 后先执行一次第 2 节。

```bash
tmux new -s train
```

两组依次训练：

```bash
python scripts/xtrainer/train_pi05.py --dataset-root $D --tactile --stop-head --holdout-episodes 5,23,41,67,88 --batch-size 8 --steps 30000 --output-dir outputs/train/pi05_touch_stop 2>&1 | tee outputs/logs/pi05_touch_stop.log ; python scripts/xtrainer/train_pi05.py --dataset-root $D --stop-head --holdout-episodes 5,23,41,67,88 --batch-size 8 --steps 30000 --output-dir outputs/train/pi05_no_touch_stop 2>&1 | tee outputs/logs/pi05_no_touch_stop.log
```

按 `Ctrl+B` 再按 `D` 离开，`tmux attach -t train` 回来。

| batch | 每步耗时 | 峰值显存 | 30000 步 | 相当于 |
| --- | --- | --- | --- | --- |
| 8（上面用的） | 0.76 s | 12.8 GB | 约 6.3 小时一组 | 约 3.7 遍数据 |
| 4（`train_pi05.yaml` 默认） | 0.43 s | 11.6 GB | 约 3.6 小时一组 | 约 1.9 遍数据 |

耗时和显存是在这台机器上用真实数据跑 60 步量的，带触觉；总时长是按每步耗时推算的。两组必须用同样的 batch、步数和留出 episode，否则不能比较。

每 5000 步存一次检查点，每个约 310 MB。中断后续训（步数、触觉、停止头都从检查点读，不要再加这些参数）：

```bash
python scripts/xtrainer/train_pi05.py --dataset-root $D --resume outputs/train/pi05_touch_stop/checkpoints/last/pretrained_model 2>&1 | tee -a outputs/logs/pi05_touch_stop.log
```

## 5. 训练后评估

默认读检查点里记录的 5 条留出 episode。

```bash
for n in touch no_touch; do
  python scripts/xtrainer/eval_stop_head.py --checkpoint outputs/train/pi05_${n}_stop/checkpoints/last/pretrained_model --dataset-root $D --output-dir outputs/eval/$n
  python scripts/xtrainer/eval_offline.py --checkpoint outputs/train/pi05_${n}_stop/checkpoints/last/pretrained_model --dataset-root $D --output-dir outputs/eval_offline/$n
done
python scripts/xtrainer/eval_stop_head.py --compare outputs/eval/touch outputs/eval/no_touch
python scripts/xtrainer/eval_offline.py --compare outputs/eval_offline/touch outputs/eval_offline/no_touch
```

结果怎么看见 README 6.2 和 6.3 节。

## 常见问题

- **不认识 `use_tactile` 或 `stop_head` 之类的报错**：多半用到了 `vision-direct` 的代码，回到第 2 节重新设 `PYTHONPATH`。
- **找不到 `tactile_jepa_inference`**：同上，`PYTHONPATH` 里少了 `third_party/lingbot-touch`。
- **显存不足**：先用 `nvidia-smi` 看是不是别人在用 GPU，再考虑降 batch。
- **更新代码**：`git pull`，不需要重装环境。
