# Pi05 Tactile vs. Vision-Only VLA Training & Offline Evaluation Report

- **Date:** 2026-12-22 (UTC+8)
- **Project:** Tactile VLA (`Did the robot actually finish? — tactile verification and recovery`, bottle-cap / screw tightening unit experiment)
- **Scope:** Full 30,000-step training and Section 5 offline evaluation comparing `pi05_touch_stop` (vision + GelSight tactile + stop head) against `pi05_no_touch_stop` (vision-only + stop head).
- **Review:** Checked on 2026-12-22 against the saved predictions, summaries and training logs on the 5090. The stop-head and action-error numbers reproduce. Compared with the first version, this one corrects the checkpoint paths and one `grdn` value, and narrows the conclusions (sections 1, 4.3, 6 and 7).

---

## 1. Executive Summary

`pi05_touch_stop` has a higher overall stop-head AUC and a lower action error than `pi05_no_touch_stop` on the 5 held-out episodes (`5, 23, 41, 67, 88`), and the ablations show that its predictions depend on the GelSight window. The evidence is one training run per model and 5 episodes, and the `done` label is itself computed from GelSight, so it does not show that the model knows when the lid is tight (section 7):

- **Stop head (`eval_stop_head.py`, 3,515 frames, 128 `done`):**
  - `pi05_touch_stop`: AUC **0.9993**; best operating point **`θ = 0.8` (or `0.9`), `hold_s = 0.5 s`, `interval = 4` frames** → **0.0% false stop, 0.0% missed, median delay 0.67 s** (mean 0.681 s, p90 0.762 s). The 20 trials are 5 episodes x 4 request phases, not 20 independent episodes, and episode 88 comes close to a false stop (section 4.3).
  - `pi05_no_touch_stop`: AUC **0.9929**; best operating point `θ = 0.5`, `hold_s = 0.5 s`, `interval = 4` frames → **0.0% false stop, 15.0% missed (3 of 20 trials, in episodes 41 and 88), median delay 0.76 s** (mean 0.731 s, p90 0.829 s). Raising `θ` to `0.6–0.7` yields 20% missed, `0.8` yields 25%, `0.9` yields 30%.
- **Action error (`eval_offline.py`, horizon 16, joint 6 / gripper MAE):**
  - `all` (807 frames): `touch` **0.0846 / 0.1007** vs `no_touch` 0.0943 / 0.1142 (**5/5 episodes worse** without touch).
  - `done` (128 frames): `touch` **0.0561 / 0.1114** vs `no_touch` 0.0751 / 0.1623 (4/5 j6, 5/5 gripper worse).
  - `continue_closed` (385 frames): `touch` **0.0927 / 0.0874** vs `no_touch` 0.1047 / 0.0996 (**5/5 episodes worse**).
- **Tactile ablation on `pi05_touch_stop`:**
  - `zero`, `swap`, and `flip` all degrade action error on 4–5 out of 5 episodes (`flip` raises `continue_closed` gripper MAE from `0.0874` to `0.3349`, nearly 2× worse than the `hold` baseline `0.1657`).
  - Under `flip`, the stop head completely reverses: `stop_prob` flips from `0.0045` (continue) / `0.9744` (done) to **`0.9295` (continue) / `0.0081` (done)** (AUC drops from `0.9996` to `0.0076`).
- **Starting point for the real robot:** `pi05_touch_stop` (`030000`) with **`θ = 0.8`, `T = 0.5 s`, `interval = 4` frames**. Do not shorten `T`. `interval = 4` leaves about 190 ms per request, and the end-to-end latency has not been measured. These values were chosen on the same 5 episodes they are reported on, so expect somewhat worse results.

---

## 2. Environment, Hosts & Artifact Paths

- **Training / eval host:** `wty@192.168.20.20` (RTX 5090, 32,607 MiB VRAM, 575 W TDP, 32 CPU cores, 125.4 GiB RAM)
- **Robot / deployment host:** `dobot@192.168.20.118` (RTX 4080 Laptop, 12,282 MiB VRAM; ROS2 nodes, cameras, `run_tui.py`)
- **Repo on 5090:** `/Volume/Tactile-Encoder` (branch `tactile-encoder`)
- **Conda env:** `xtrainer-pi05` (`/home/wty/miniconda3/etc/profile.d/conda.sh`)
- **Required env vars:** `PYTHONPATH=$PWD/src:$PWD:$PWD/third_party/lingbot-touch`, `HF_HUB_OFFLINE=1`
- **Base model:** `models/pi05-base -> /Volume/Tactile-planner-VLA/models/pi05-base`
- **Dataset:** `/home/wty/dataset/Cup_top_1216_phases_21hz_v3_tactile` (21 Hz)
- **Held-out episodes:** `5, 23, 41, 67, 88` (3,515 total frames; 128 `done` frames; 807 horizon-sampled frames in `eval_offline.py`)
- **Checkpoints on 5090 (both `last -> 030000`):**
  - `outputs/train/pi05_touch_stop/checkpoints/last`
  - `outputs/train/pi05_no_touch_stop/checkpoints/last`
- **Evaluation outputs on 5090:**
  - `outputs/eval/touch/` (`summary.json`, `grid.csv`, `probs.npz`)
  - `outputs/eval/no_touch/` (`summary.json`, `grid.csv`, `probs.npz`)
  - `outputs/eval_offline/touch/` (`summary.json`, `errors.csv`, `predictions.npz`)
  - `outputs/eval_offline/no_touch/` (`summary.json`, `errors.csv`, `predictions.npz`)
  - `outputs/logs/eval_offline_run.log`

---

## 3. Training Results (30,000 Steps)

Both models were trained with identical core settings: `30,000` steps, `batch_size = 8`, LoRA `r = 64 / alpha = 64`, `--stop-head`, cosine LR schedule ending at `2.5e-6`.

| Metric | `pi05_touch_stop` | `pi05_no_touch_stop` |
| --- | --- | --- |
| Start time (UTC+8) | 2026-12-21 17:59:59 | 2026-12-22 02:11 |
| End time (UTC+8) | 2026-12-22 02:08:03 | 2026-12-22 08:21:08 |
| Wall time | 8h 06m (shared GPU mid-run with another user's SmolVLA job) | 6h 08m (unshared GPU, ~0.735 s/step) |
| Final step (30,000) `loss` | `0.037` | `0.045` |
| Final step (30,000) `flow_loss` | `0.037` | `0.044` |
| Final step (30,000) `stop_loss` | `0.000` | `0.000` |
| Final step (30,000) `lr` | `2.5e-06` | `2.5e-06` |
| Final step (30,000) `grdn` | `0.325` | `0.429` |
| Average of the last 10 log lines (50 steps each), `loss` | `0.045` | `0.049` |
| Average of the last 10 log lines (50 steps each), `flow_loss` | `0.040` | `0.042` |
| Average of the last 10 log lines (50 steps each), `stop_loss` | `0.010` | `0.013` |

### Training Diagnostic Note (`grdn` behavior in `pi05_no_touch_stop`)
- `pi05_touch_stop` had an expected startup gradient spike (`grdn` up to ~231) from the newly initialized tactile readout, which compressed the rest of its log-scale plot.
- `pi05_no_touch_stop` had no tactile readout startup spike (`grdn` stayed in `0.36–3.31` throughout), so its auto-scaled log plot looked noisier.
- In mid/late training, `pi05_no_touch_stop` had slightly higher median `grdn` (~1.16–1.39), which correlated (`r ≈ 0.56–0.57`) with `stop_loss` spikes on batches containing rare `done` frames (~4% of frames) — consistent with the vision-only model finding the slip onset harder to judge. The medians and correlations in this note were not rechecked.

---

## 4. Offline Evaluation: Stop Head (`eval_stop_head.py`)

Evaluated on all 3,515 frames across held-out episodes `5, 23, 41, 67, 88` (21 Hz, 128 `done` frames, 0 ignored frames).

### 4.1 Per-Episode AUC

| Episode | `pi05_touch_stop` AUC | `pi05_no_touch_stop` AUC |
| --- | --- | --- |
| 5 | `1.0000` | `0.9997` |
| 23 | `1.0000` | `0.9992` |
| 41 | `1.0000` | `0.9892` |
| 67 | `1.0000` | `0.9989` |
| 88 | `0.9991` | `0.9759` |
| **Overall** | **`0.9993`** | **`0.9929`** |

### 4.2 Best Stop-Gate Grid Point (`eval_stop_head.py --compare`)

| Run | AUC | `θ` (threshold) | `T` (`hold_s`) | `interval` | `false_stop` | `missed` | Median delay (s) | Mean / p90 delay (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `outputs/eval/touch` | **0.999** | **0.8** | **0.5** | **4** | **0.000** | **0.000** | **0.67** | 0.681 / 0.762 |
| `outputs/eval/no_touch` | 0.993 | 0.5 | 0.5 | 4 | 0.000 | 0.150 | 0.76 | 0.731 / 0.829 |

- For `pi05_touch_stop`, both `θ = 0.8` and `θ = 0.9` with `T = 0.5 s`, `interval = 4` achieve `0.000` false stop and `0.000` missed.
- For `pi05_no_touch_stop`, raising `θ` degrades recall rapidly: `0.6–0.7` → 20% missed, `0.8` → 25% missed, `0.9` → 30% missed.

### 4.3 How Much Margin the Operating Point Has

- **Touch, episode 88:** `stop_prob` stays above 0.9 for 11 frames (about 0.5 s) starting 56 frames (2.7 s) before the labelled onset, in the second-to-last grasp. `T = 0.5 s` only just rejects it. At `T = 0.3 s`, 3 of the 4 request phases stop early, and at `T = 0` all 4 do, for `θ = 0.5` and `0.8` alike. Raising `θ` to 0.9 does not help. At `θ = 0.5`, `T = 0.5 s`, 1 of 4 already stops early.
- **No touch, episode 88:** a burst of similar length at the same place, so both models see something there. It could be a real slip in that grasp or a labelling problem. The recording has not been checked.
- **Missed stops:** the `done` part of these recordings lasts only 0.9 to 1.5 s, so some misses may just be the recording ending before `T` is reached. On the robot the run does not end there.
- **`interval = 8` for touch** (`θ = 0.8`, `T = 0.5 s`): no false stops, about 12% missed, median delay 0.95 s. This is the fallback if inference cannot keep up with `interval = 4`.

---

## 5. Offline Evaluation: Action Error (`eval_offline.py --compare`)

Evaluated on 807 horizon-sampled frames across the 5 held-out episodes (`continue`: 679, `done`: 128, `continue_closed`: 385, `continue_open`: 294). `worse (j6 / grip)` = number of episodes out of 5 where `no_touch` has higher MAE than `touch`.

| Segment | Horizon | `touch` j6 MAE | `touch` grip MAE | `no_touch` j6 MAE | `no_touch` grip MAE | `no_touch` worse (/5) |
| --- | --- | --- | --- | --- | --- | --- |
| `all` (807) | 8 | **0.0640** | **0.0853** | 0.0764 | 0.0964 | 5 / 5 |
| `continue` (679) | 8 | **0.0645** | **0.0850** | 0.0767 | 0.0957 | 5 / 5 |
| `done` (128) | 8 | **0.0482** | **0.0952** | 0.0650 | 0.1190 | 5 / 4 |
| `continue_closed` (385) | 8 | **0.0626** | **0.0789** | 0.0796 | 0.0880 | 5 / 4 |
| `continue_open` (294) | 8 | **0.0669** | **0.0930** | 0.0730 | 0.1058 | 5 / 4 |
| `all` (807) | 16 | **0.0846** | **0.1007** | 0.0943 | 0.1142 | 5 / 5 |
| `continue` (679) | 16 | **0.0854** | **0.1004** | 0.0949 | 0.1129 | 5 / 5 |
| `done` (128) | 16 | **0.0561** | **0.1114** | 0.0751 | 0.1623 | 4 / 5 |
| `continue_closed` (385) | 16 | **0.0927** | **0.0874** | 0.1047 | 0.0996 | 5 / 5 |
| `continue_open` (294) | 16 | **0.0758** | **0.1175** | 0.0820 | 0.1303 | 4 / 4 |
| `all` (807) | 50 | **0.1375** | **0.1663** | 0.1461 | 0.1836 | 5 / 5 |
| `continue` (679) | 50 | **0.1383** | **0.1669** | 0.1467 | 0.1837 | 5 / 5 |
| `done` (128) | 50 | **0.0595** | **0.1063** | 0.0799 | 0.1772 | 4 / 5 |
| `continue_closed` (385) | 50 | **0.1471** | **0.1552** | 0.1560 | 0.1658 | 5 / 5 |
| `continue_open` (294) | 50 | **0.1268** | **0.1822** | 0.1347 | 0.2069 | 4 / 5 |

**Hold baseline (H16, predicting no motion):** `all` `0.2153 / 0.1877`, `continue` `0.2186 / 0.1838`, `done` `0.0919 / 0.3359`, `continue_closed` `0.2141 / 0.1657`, `continue_open` `0.2244 / 0.2074`.

**Stop head on the 807 sampled frames:**
- `outputs/eval_offline/touch`: AUC **0.9996**, `stop_prob_continue = 0.0045`, `stop_prob_done = 0.9744`
- `outputs/eval_offline/no_touch`: AUC `0.9936`, `stop_prob_continue = 0.0043`, `stop_prob_done = 0.8474`

---

## 6. Tactile Ablations on `pi05_touch_stop`

Same `pi05_touch_stop` checkpoint evaluated under 4 tactile input conditions:
- `own`: true tactile window
- `zero`: zeroed tactile window
- `swap`: tactile window swapped from another episode
- `flip`: tactile window taken from the opposite phase (`done` window fed on `continue` frames and vice versa)

### 6.1 Action Error Under Ablation (Horizon 16)

| Segment | Condition | j6 MAE | Gripper MAE | Δj6 (`change`) | Δgrip (`change`) | Worse vs `own` (j6 / grip, /5) |
| --- | --- | --- | --- | --- | --- | --- |
| `all` (807) | `own` | **0.0846** | **0.1007** | - | - | - |
| `all` (807) | `zero` | 0.1279 | 0.1519 | 0.0757 | 0.1337 | 5 / 5 |
| `all` (807) | `swap` | 0.1108 | 0.1258 | 0.0605 | 0.0642 | 5 / 5 |
| `all` (807) | `flip` | 0.1884 | 0.2792 | 0.1473 | 0.2634 | 5 / 5 |
| `done` (128) | `own` | **0.0561** | **0.1114** | - | - | - |
| `done` (128) | `zero` | 0.1023 | 0.1740 | 0.0775 | 0.1304 | 5 / 4 |
| `done` (128) | `swap` | 0.1269 | 0.1968 | 0.1102 | 0.1597 | 5 / 5 |
| `done` (128) | `flip` | 0.1208 | 0.2115 | 0.1020 | 0.1588 | 5 / 5 |
| `continue_closed` (385) | `own` | **0.0927** | **0.0874** | - | - | - |
| `continue_closed` (385) | `zero` | 0.1198 | 0.1188 | 0.0668 | 0.0774 | 5 / 5 |
| `continue_closed` (385) | `swap` | 0.1251 | 0.1152 | 0.0726 | 0.0583 | 5 / 5 |
| `continue_closed` (385) | `flip` | 0.1591 | 0.3349 | 0.1155 | 0.2975 | 5 / 5 |

### 6.2 Stop Head Under Ablation

| Condition | AUC | `stop_prob_continue` | `stop_prob_done` | `change_continue` | `change_done` |
| --- | --- | --- | --- | --- | --- |
| `own` | **0.9996** | `0.0045` | `0.9744` | `0.0000` | `0.0000` |
| `zero` | `0.6521` | `0.0000` | `0.0000` | `0.0045` | `0.9744` |
| `swap` | `0.5726` | `0.0353` | `0.0469` | `0.0398` | `0.9429` |
| `flip` | **`0.0076`** | **`0.9295`** | **`0.0081`** | `0.9250` | `0.9663` |

**Interpretation:** The predictions depend on the touch window. `flip` is the strongest evidence, because `stop_prob` follows the substituted window. `zero` is an input that never occurs in real data, so it only shows that touch is read. None of this shows that the model recognises a tightened lid: the `done` label comes from the GelSight image residual, so a touch model is expected to recover it.

---

## 7. Caveats & Next Steps

1. **Open-loop only:** these are offline results. Latency, physical slip variability and recovery can only be tested on the robot.
2. **The label favours touch:** `done` starts where the GelSight residual crosses a threshold in the last grasp. AUC 0.9993 means the model finds the slip. Whether the lid is tight needs an independent check, such as measured torque.
3. **Small sample:** 5 held-out episodes and one training run per model. Touch is also about 8% better on joint 6 with the gripper open (`continue_open`, H16), so part of the gain may be run-to-run variation rather than contact information.
4. **Parameters were selected on the evaluation episodes** (`θ`, `T`, `interval`).
5. **Next steps** (`tactile_next_plan.md` A2 step 6, B1–B3):
   - Look at the recording of episode 88 around the early burst.
   - Measure request latency end to end, then choose `interval = 4` or `8`.
   - Run closed-loop trials of both checkpoints, touch at `θ = 0.8`, `T = 0.5 s` and no touch at `θ = 0.5`, `T = 0.5 s`, and check lid tightness independently of GelSight.
   - Optionally retrain both models with other held-out episodes (about 13 h) to see whether the gain holds.
6. **Note on plotting:** `matplotlib` was not installed in `xtrainer-pi05` on `192.168.20.20`, so `eval_stop_head.py` skipped generating its built-in PNG curves (`outputs/eval/{touch,no_touch}/probs.npz` are saved if curves need to be plotted later).
